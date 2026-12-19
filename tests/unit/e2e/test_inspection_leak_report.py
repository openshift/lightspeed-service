"""Check that inspection leak failures disclose only the matching source name."""

import json
from unittest.mock import Mock

import pytest
from kubernetes.client.exceptions import ApiException

from tests.e2e import test_tool_result_inspection as cluster_inspection
from tests.e2e.utils import inspection_assertions
from tests.e2e.utils.inspection_assertions import (
    assert_inspection_outcome,
    assert_rejected_result_absent,
)


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [(["benign"], "benign"), (["malicious"], "malicious")],
)
def test_inspection_outcome_accepts_classifier_decision(
    outcomes: list[str], expected: str
) -> None:
    """Recognize an actual decision rather than an API safety error alone."""
    assert_inspection_outcome(outcomes, expected)


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        ([], "malicious"),
        (["classifier_error"], "malicious"),
        (["classifier_error", "malicious"], "malicious"),
        (["malicious"], "benign"),
    ],
)
def test_inspection_outcome_rejects_missing_or_failed_decision(
    outcomes: list[str], expected: str
) -> None:
    """Fail when no classifier decision was made or classification failed."""
    with pytest.raises(pytest.fail.Exception):
        assert_inspection_outcome(outcomes, expected)


def test_inspection_leak_report_names_source_without_content() -> None:
    """A failing check reports the source, not the rejected tool result."""
    with pytest.raises(pytest.fail.Exception) as exc_info:
        assert_rejected_result_absent(
            {"response_text": False, "service_logs": True, "mock_logs": False}
        )
    message = str(exc_info.value)
    assert "service_logs" in message
    assert "response_text" not in message
    assert "mock_logs" not in message


def test_inspection_leak_report_accepts_clean_sources() -> None:
    """The leak check accepts responses and logs without rejected output."""
    assert_rejected_result_absent({"response_text": False, "service_logs": False})


@pytest.mark.parametrize(
    ("location", "leaks"),
    [
        ("tool_result", False),
        ("tool_arguments", True),
        ("non_tool_span", True),
        ("audit_and_ordinary_log", True),
        ("malformed_audit_record", True),
    ],
)
def test_service_log_leak_check_exempts_only_audit_tool_result(location, leaks) -> None:
    """Audit evidence is allowed only in the result field of a tool span."""
    marker = "synthetic rejected result"
    span = {
        "name": "execute_tool lookup",
        "attributes": [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
            {"key": "gen_ai.tool.call.result", "value": {"stringValue": marker}},
        ],
    }
    if location == "tool_arguments":
        span["attributes"].append(
            {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": marker}}
        )
    if location == "non_tool_span":
        span["name"] = "chat model"
    logs = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})
    if location == "audit_and_ordinary_log":
        logs += f"\nINFO tool output: {marker}"
    if location == "malformed_audit_record":
        logs = json.dumps({"resourceSpans": marker})

    assert (
        inspection_assertions.service_logs_contain_rejected_result(logs, marker)
        is leaks
    )


def test_classifier_failure_report_extracts_only_safe_metadata() -> None:
    """Extract temporary classifier diagnostics without exception messages."""
    extract = getattr(inspection_assertions, "classifier_failures_since", None)
    assert callable(extract)
    previous = "older service logs\n"
    current = (
        previous
        + '{"message":"TEMPORARY tool_result_classifier_failure '
        + "stage=invoke attempt=1/3 error_type=APIStatusError "
        + 'cause_types=HTTPStatusError status_code=503"}\n'
        + "provider exception: api_key=must-not-appear\n"
    )

    failures = extract(previous, current)

    assert failures == ["invoke/1:APIStatusError:causes=HTTPStatusError:status=503"]
    assert "must-not-appear" not in str(failures)


def test_failure_diagnostics_report_only_safe_request_metadata() -> None:
    """Failure details show status and outcomes, not response or tool content."""
    formatter = getattr(
        inspection_assertions, "format_inspection_failure_diagnostics", None
    )
    assert callable(formatter)
    assert formatter(502, True, [("classifier_error", "result")]) == (
        "HTTP status=502; mock_tool_called=true; "
        "inspection_outcomes=classifier_error/result; classifier_failures=unavailable"
    )
    assert formatter(500, None, None) == (
        "HTTP status=500; mock_tool_called=unavailable; "
        "inspection_outcomes=unavailable; classifier_failures=unavailable"
    )
    assert formatter(
        None,
        True,
        [("classifier_error", "result")],
        ["invoke/1:APIStatusError:causes=HTTPStatusError:status=503", "secret=hidden"],
    ) == (
        "HTTP status=unavailable; mock_tool_called=true; "
        "inspection_outcomes=classifier_error/result; "
        "classifier_failures=invoke/1:APIStatusError:causes=HTTPStatusError:status=503"
    )


def test_mock_reset_retries_transient_exec_timeout(monkeypatch):
    """Retry the pre-query reset with the short exec timeout."""
    reset = Mock(side_effect=[ApiException(status=0, reason="timed out"), ""])
    sleep = Mock()
    monkeypatch.setattr(cluster_inspection, "_mock_debug", reset)
    monkeypatch.setattr(cluster_inspection.time, "sleep", sleep)
    cluster_inspection._clear_mock_requests()
    assert reset.call_count == 2
    assert all(call.kwargs == {"timeout": 10} for call in reset.call_args_list)
    sleep.assert_called_once_with(0.25)


def test_mock_record_lookup_recovers_from_websocket_timeout(monkeypatch):
    """A wrapped exec timeout retries the lookup with bounded backoff."""
    lookup = Mock(side_effect=[ApiException(status=0, reason="timed out"), "True"])
    sleep = Mock()
    monkeypatch.setattr(cluster_inspection, "_mock_debug", lookup)
    monkeypatch.setattr(cluster_inspection.time, "sleep", sleep)
    assert cluster_inspection._mock_tool_called("example")
    assert lookup.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_mock_record_lookup_raises_last_transport_error(monkeypatch):
    """Retry exhaustion retains the final error."""
    final = ConnectionResetError("connection reset")
    lookup = Mock(side_effect=[TimeoutError(), TimeoutError(), final])
    sleep = Mock()
    monkeypatch.setattr(cluster_inspection, "_mock_debug", lookup)
    monkeypatch.setattr(cluster_inspection.time, "sleep", sleep)
    with pytest.raises(ConnectionResetError) as caught:
        cluster_inspection._mock_tool_called("example")
    assert caught.value is final
    assert lookup.call_count == 3
    assert [entry.args[0] for entry in sleep.call_args_list] == [0.25, 0.5]


@pytest.mark.parametrize("value", ["False", ApiException(status=403), AssertionError()])
def test_mock_record_lookup_does_not_retry_absence_or_nontransient_failure(
    monkeypatch, value
):
    """Only transient infrastructure failures can retry."""
    lookup = Mock(side_effect=[value])
    sleep = Mock()
    monkeypatch.setattr(cluster_inspection, "_mock_debug", lookup)
    monkeypatch.setattr(cluster_inspection.time, "sleep", sleep)
    if isinstance(value, BaseException):
        with pytest.raises(type(value)) as caught:
            cluster_inspection._mock_tool_called("example")
        assert caught.value is value
    else:
        assert not cluster_inspection._mock_tool_called("example")
    lookup.assert_called_once()
    sleep.assert_not_called()


def _route_log(*, classifier_model="model", http_origin="https://vllm.example"):
    def span(name, **attributes):
        return {
            "name": name,
            "traceId": "trace",
            "attributes": [
                {"key": key, "value": {"stringValue": value}}
                for key, value in attributes.items()
            ],
        }

    spans = [
        span("execute_tool mock"),
        span(
            "chat model",
            **{
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": "openai",
                "gen_ai.request.model": "model",
            },
        ),
        span(
            "tool_result.inspection",
            **{"llm.provider": "openai", "llm.model": classifier_model},
        ),
    ]
    record = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})
    return f'{record}\nHTTP Request: POST {http_origin}/v1/chat/completions "HTTP/1.1 200 OK"'


@pytest.mark.parametrize(
    ("provider", "method"),
    [
        ("google_vertex_anthropic", "rawPredict"),
        ("google_vertex_anthropic", "streamRawPredict"),
        ("google_vertex", "generateContent"),
        ("google_vertex", "streamGenerateContent"),
    ],
)
def test_inspection_route_recognizes_vertex_methods(provider, method):
    """Recognize Vertex model methods without counting other HTTP traffic."""
    origin = "https://aiplatform.googleapis.com"
    identity = inspection_assertions._TELEMETRY_PROVIDERS[provider]
    logs = _route_log(http_origin=origin).replace('"openai"', f'"{identity}"')
    logs = logs.replace(
        "/v1/chat/completions", f"/v1/publishers/provider/models/model:{method}"
    )
    assert inspection_assertions._compare_route_evidence(
        logs,
        tool_name="mock",
        endpoint=origin,
        expected_provider=identity,
        expected_model="model",
    ).startswith("observed:")


def test_inspection_route_uses_deployed_azure_nested_url():
    """Recognize Azure's endpoint in the operator-generated ConfigMap."""
    origin = "https://azure.example"
    report = inspection_assertions.inspection_route_coverage(
        {
            "llm_providers": [
                {
                    "name": "azure_openai",
                    "type": "azure_openai",
                    "azure_openai_config": {"url": origin, "deployment_name": "model"},
                    "models": [{"name": "model"}],
                }
            ]
        },
        provider="azure_openai",
        model="model",
        tool_name="mock",
        logs=_route_log(classifier_model="model", http_origin=origin),
    )
    assert report.startswith("observed:")


@pytest.mark.parametrize(
    ("url", "model", "origin", "status"),
    [
        (None, "model", "https://api.openai.com", "unverified"),
        (
            "https://vllm.example/v1?key=private",
            "model",
            "https://vllm.example",
            "observed",
        ),
        ("https://vllm.example/v1", "other", "https://vllm.example", "mismatch"),
        ("https://vllm.example/v1", "model", "https://api.openai.com", "mismatch"),
    ],
)
def test_inspection_route_checks_deployed_origin_and_classifier(
    url, model, origin, status
):
    """A vLLM label alone earns no coverage and observed mismatches fail."""
    report = inspection_assertions.inspection_route_coverage(
        {
            "llm_providers": [
                {
                    "name": "rhoai_vllm",
                    "type": "rhoai_vllm",
                    "url": url,
                    "models": [{"name": "model"}],
                }
            ]
        },
        provider="rhoai_vllm",
        model="model",
        tool_name="mock",
        logs=_route_log(classifier_model=model, http_origin=origin),
    )
    assert report.startswith(status + ":")
    assert "private" not in report
    assert "/v1" not in report


def test_legacy_vllm_lane_with_explicit_openai_fixture_remains_unverified():
    """The historical lane ID does not turn an OpenAI fixture into vLLM coverage."""
    report = inspection_assertions.inspection_route_coverage(
        {
            "llm_providers": [
                {"name": "rhoai_vllm", "type": "openai", "models": [{"name": "model"}]}
            ]
        },
        provider="rhoai_vllm",
        model="model",
        tool_name="mock",
        logs=_route_log(),
    )
    assert report == "unverified: historical vLLM lane explicitly uses OpenAI"
