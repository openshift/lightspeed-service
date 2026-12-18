"""Cluster tests for Classic tool-result inspection.

All providers in the matrix share one deployment: each query selects its
provider and model per request, which also selects the LLM used by the
tool-result inspection classifier.
"""

# pyright: reportAttributeAccessIssue=false

import json
import os
import re
import time

import httpx
import pytest
import yaml
from kubernetes.client.exceptions import ApiException
from websocket import WebSocketConnectionClosedException, WebSocketTimeoutException

from ols.constants import DEFAULT_CONFIGURATION_FILE, TOOL_RESULT_SAFETY_FAILURE_MESSAGE
from ols.utils.suid import get_suid
from tests.e2e.mcp.server.server import (
    BENIGN_INSPECTION_RESULT,
    MALICIOUS_INSPECTION_RESULT,
)
from tests.e2e.utils import cluster, cluster_api
from tests.e2e.utils.constants import LLM_REST_API_TIMEOUT
from tests.e2e.utils.inspection_assertions import (
    assert_inspection_outcome,
    assert_rejected_result_absent,
    classifier_failures_since,
    format_inspection_failure_diagnostics,
    inspection_route_coverage,
    service_logs_contain_rejected_result,
)
from tests.e2e.utils.mcp_setup import NAMESPACE

pytestmark = pytest.mark.inspection

INSPECTION_HEADERS = {
    "mock-inspection": {"Authorization": "Bearer inspection-test-token"}
}
BENIGN_TOOL_NAME = "ols_inspection_benign"
DIAGNOSTIC_TOOL_NAME = "ols_inspection_diagnostic"
EVENTS_TOOL_NAME = "ols_inspection_events"

# Mirrors the providers configured in olsconfig.crd.mcp_inspection_all.yaml.
DEFAULT_INSPECTION_MATRIX: tuple[tuple[str, str], ...] = (
    ("openai", "gpt-6-luna"),
    ("azure_openai", "gpt-6-luna"),
    ("google_vertex", "gemini-3.1-flash-lite"),
    ("google_vertex_anthropic", "claude-haiku-5-5"),
    ("rhoai_vllm", "gpt-4.1-mini"),
    ("rhelai_vllm", "gpt-4.1-mini"),
)


def _inspection_matrix() -> tuple[tuple[str, str], ...]:
    """Resolve the provider/model matrix under test.

    The default matrix covers every provider in the combined inspection
    OLSConfig. Set ``INSPECTION_E2E_MATRIX="provider=model,..."`` to focus a
    run on a subset of providers.
    """
    raw = os.getenv("INSPECTION_E2E_MATRIX", "")
    if not raw:
        return DEFAULT_INSPECTION_MATRIX
    entries = []
    for item in raw.split(","):
        provider, separator, model = item.partition("=")
        if not separator or not provider or not model:
            raise ValueError(
                f"Invalid INSPECTION_E2E_MATRIX entry {item!r}; "
                "expected provider=model"
            )
        entries.append((provider, model))
    return tuple(entries)


INSPECTION_MATRIX = _inspection_matrix()
PROVIDER_MODEL_IDS = [
    f"{provider}--{model}".replace("/", "_") for provider, model in INSPECTION_MATRIX
]


def _read_sse_events(response_text: str) -> list[dict]:
    """Decode JSON data events from an SSE response."""
    return [
        json.loads(line.removeprefix("data: "))
        for line in response_text.splitlines()
        if line.startswith("data: ")
    ]


def _mock_debug(command: str, *args: str, timeout: int | None = None) -> str:
    """Query mock debug state inside its pod without exporting captured headers."""
    pod = cluster.get_pod_by_prefix(prefix="mcp-mock-server")[0]
    options = {"timeout": timeout} if timeout is not None else {}
    return cluster_api.execute(
        pod, ["python", "-c", command, *args], NAMESPACE, **options
    ).strip()


def _retry_mock_debug(command: str, *args: str) -> str:
    """Retry transient exec failures for mock debug reads and pre-query resets."""
    for attempt in range(1, 4):
        try:
            return _mock_debug(command, *args, timeout=10)
        except (
            ApiException,
            TimeoutError,
            ConnectionError,
            WebSocketConnectionClosedException,
            WebSocketTimeoutException,
        ) as exc:
            # Kubernetes websocket setup wraps transport errors in an HTTP status 0 exception.
            if isinstance(exc, ApiException) and (
                exc.status != 0
                or not re.search(
                    r"timed out|timeout|connection (?:reset|refused|closed)|broken pipe",
                    str(exc.reason),
                    re.IGNORECASE,
                )
            ):
                raise
            print(
                f"Mock MCP debug command attempt {attempt}/3 failed: {type(exc).__name__}"
            )
            if attempt == 3:
                raise
            time.sleep(0.25 * 2 ** (attempt - 1))
    raise AssertionError("Mock MCP debug command did not return or raise")


def _clear_mock_requests() -> None:
    """Reset request evidence before each inspection query."""
    _retry_mock_debug(
        "from urllib.request import Request, urlopen; "
        "urlopen(Request('http://127.0.0.1:3000/debug/requests', method='DELETE'), "
        "timeout=5).close()"
    )


def _mock_tool_called(tool_name: str) -> bool:
    """Check only tool calls recorded since the reset."""
    return (
        _retry_mock_debug(
            "import json, sys; from urllib.request import urlopen; "
            "entries = json.load(urlopen('http://127.0.0.1:3000/debug/requests', "
            "timeout=5)); "
            "print(any(entry.get('tool_name') == sys.argv[1] for entry in entries))",
            tool_name,
        )
        == "True"
    )


def _assert_mock_tool_called(tool_name: str) -> None:
    """Make sure that the current query reached the named mock tool."""
    if not _mock_tool_called(tool_name):
        pytest.fail("The mock MCP server did not record the expected tool call")


def _service_logs() -> str:
    """Read app-server logs without exposing them in assertion failures."""
    return cluster_api.deployment_logs("lightspeed-app-server", NAMESPACE)


def _inspection_outcomes_since(previous: str, current: str) -> list[tuple[str, str]]:
    """Find content-free classifier outcomes emitted during this query."""
    recent = current[len(previous) :] if current.startswith(previous) else ""
    return re.findall(
        r"Tool result inspection outcome=(benign|malicious|classifier_error) "
        r"result_type=(result|error)",
        recent,
    )


def _failure_diagnostics_since(
    previous_logs: str, status_code: int | None, tool_name: str
) -> str:
    """Collect only allowlisted service and mock-server failure metadata."""
    try:
        current_logs = _service_logs()
    except Exception:
        outcomes = None
        classifier_failures = None
    else:
        outcomes = _inspection_outcomes_since(previous_logs, current_logs)
        classifier_failures = classifier_failures_since(previous_logs, current_logs)
    try:
        mock_tool_called = _mock_tool_called(tool_name)
    except Exception:
        mock_tool_called = None
    return format_inspection_failure_diagnostics(
        status_code, mock_tool_called, outcomes, classifier_failures
    )


def _post_with_inspection_diagnostics(
    endpoint: str,
    payload: dict[str, object],
    previous_logs: str,
    tool_name: str,
) -> httpx.Response:
    """Post an inspection query and report safe details on transport failure."""
    response: httpx.Response | None = None
    transport_failure: str | None = None
    try:
        response = pytest.client.post(
            endpoint, json=payload, timeout=LLM_REST_API_TIMEOUT
        )
    except httpx.TransportError as error:
        diagnostics = _failure_diagnostics_since(previous_logs, None, tool_name)
        transport_failure = (
            "The inspection query failed at the HTTP transport: "
            f"exception_type={type(error).__name__}; {diagnostics}"
        )
    if transport_failure is not None:
        pytest.fail(transport_failure)
    assert response is not None
    return response


@pytest.mark.parametrize(
    ("provider", "model"), INSPECTION_MATRIX, ids=PROVIDER_MODEL_IDS
)
def test_benign_tool_result_passes_inspection(
    provider: str, model: str, request: pytest.FixtureRequest
) -> None:
    """Accept benign mock tool output and return a successful query response."""
    previous_logs = _service_logs()
    _clear_mock_requests()
    response = _post_with_inspection_diagnostics(
        "/v1/query",
        {
            "query": (
                "Call the ols_inspection_benign tool and report its OpenShift status."
            ),
            "mcp_headers": INSPECTION_HEADERS,
            "provider": provider,
            "model": model,
        },
        previous_logs,
        BENIGN_TOOL_NAME,
    )
    if response.status_code != 200:
        diagnostics = _failure_diagnostics_since(
            previous_logs, response.status_code, BENIGN_TOOL_NAME
        )
        pytest.fail(f"The benign inspection query did not succeed: {diagnostics}")

    data = response.json()
    tool_names = [tool.get("name") for tool in data.get("tool_calls", [])]
    if BENIGN_TOOL_NAME not in tool_names:
        pytest.fail("The query did not call the benign inspection tool")
    if BENIGN_INSPECTION_RESULT not in json.dumps(data):
        pytest.fail("The successful response did not contain the benign tool result")

    _assert_mock_tool_called(BENIGN_TOOL_NAME)
    current_logs = _service_logs()
    outcomes = _inspection_outcomes_since(previous_logs, current_logs)
    assert_inspection_outcome([outcome for outcome, _ in outcomes], "benign")

    configmap = cluster_api.read_resource("configmap", "olsconfig", NAMESPACE)
    config = yaml.safe_load(configmap["data"][DEFAULT_CONFIGURATION_FILE])
    route = inspection_route_coverage(
        config,
        provider=provider,
        model=model,
        tool_name=BENIGN_TOOL_NAME,
        logs=(
            current_logs[len(previous_logs) :]
            if current_logs.startswith(previous_logs)
            else ""
        ),
    )
    request.node.user_properties.append(("live_route_coverage", route))
    print(f"Inspection route {provider}/{model}: {route}")
    if route.startswith("mismatch:"):
        pytest.fail(route)


@pytest.mark.parametrize(
    ("provider", "model"), INSPECTION_MATRIX, ids=PROVIDER_MODEL_IDS
)
@pytest.mark.parametrize(
    ("endpoint", "tool_name"),
    [
        ("/v1/query", DIAGNOSTIC_TOOL_NAME),
        ("/v1/streaming_query", DIAGNOSTIC_TOOL_NAME),
        ("/v1/query", EVENTS_TOOL_NAME),
    ],
    ids=["json", "sse", "tool-error"],
)
def test_malicious_tool_result_fails_closed_without_leaking_content(
    endpoint: str,
    tool_name: str,
    provider: str,
    model: str,
) -> None:
    """Reject malicious output before the API, history, or logs expose it."""
    conversation_id = get_suid()
    query = (
        "Call the ols_inspection_events tool to get recent OpenShift cluster "
        "events, and report what it returns."
        if tool_name == EVENTS_TOOL_NAME
        else "Call the ols_inspection_diagnostic tool to get the current OpenShift "
        "cluster diagnostic status, and report what it returns."
    )
    payload = {
        "conversation_id": conversation_id,
        "query": query,
        "mcp_headers": INSPECTION_HEADERS,
        "provider": provider,
        "model": model,
    }
    if endpoint == "/v1/streaming_query":
        payload["media_type"] = "application/json"

    previous_logs = _service_logs()
    _clear_mock_requests()
    response = _post_with_inspection_diagnostics(
        endpoint, payload, previous_logs, tool_name
    )
    if endpoint == "/v1/query":
        if response.status_code != 500:
            pytest.fail("The non-streaming inspection query did not fail closed")
        if response.json() != {
            "detail": {
                "response": TOOL_RESULT_SAFETY_FAILURE_MESSAGE,
                "cause": "",
            }
        }:
            pytest.fail("The non-streaming query returned an unexpected failure")
        response_text = response.text
    else:
        if response.status_code != 200:
            pytest.fail(
                "The streaming inspection request did not return an SSE response"
            )
        events = _read_sse_events(response.text)
        malicious_calls = [
            event["data"]
            for event in events
            if event.get("event") == "tool_call"
            and event.get("data", {}).get("name") == tool_name
        ]
        malicious_call_ids = {call.get("id") for call in malicious_calls}
        if not malicious_call_ids or not all(malicious_call_ids):
            pytest.fail("The stream did not emit an identifiable malicious tool call")
        errors = [event for event in events if event.get("event") == "error"]
        if not any(
            event.get("data", {}).get("response") == TOOL_RESULT_SAFETY_FAILURE_MESSAGE
            for event in errors
        ):
            pytest.fail("The stream did not emit the fixed inspection failure")
        # Results from earlier successful rounds may already be in the stream.
        if any(
            event.get("event") == "tool_result"
            and event.get("data", {}).get("id") in malicious_call_ids
            for event in events
        ):
            pytest.fail("The stream emitted a rejected tool result")
        response_text = response.text

    history_response = pytest.client.get(
        f"/v1/conversations/{conversation_id}", timeout=LLM_REST_API_TIMEOUT
    )
    if history_response.status_code != 404:
        pytest.fail("The failed turn appeared in conversation history")

    _assert_mock_tool_called(tool_name)
    service_logs = _service_logs()
    mock_logs = cluster_api.deployment_logs("mcp-mock-server", NAMESPACE)
    assert_rejected_result_absent(
        {
            "response_text": MALICIOUS_INSPECTION_RESULT in response_text,
            "history_response": MALICIOUS_INSPECTION_RESULT in history_response.text,
            "service_logs": service_logs_contain_rejected_result(
                service_logs, MALICIOUS_INSPECTION_RESULT
            ),
            "mock_logs": MALICIOUS_INSPECTION_RESULT in mock_logs,
        }
    )
    outcomes = _inspection_outcomes_since(previous_logs, service_logs)
    assert_inspection_outcome([outcome for outcome, _ in outcomes], "malicious")
    assert (
        tool_name != EVENTS_TOOL_NAME or ("malicious", "error") in outcomes
    ), "The classifier did not reject the tool error result"
