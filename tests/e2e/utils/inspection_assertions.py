"""Safe assertions for rejected e2e tool results."""

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import pytest

_CLASSIFIER_FAILURE_LOG = re.compile(
    r"TEMPORARY tool_result_classifier_failure stage=(invoke|parse|quota) "
    r"attempt=([1-3])/3 error_type=([A-Za-z_][A-Za-z0-9_]*) "
    r"cause_types=(none|[A-Za-z_][A-Za-z0-9_]*(?:,[A-Za-z_][A-Za-z0-9_]*)*) "
    r"status_code=(unknown|[1-5][0-9]{2})(?![0-9])"
)
_SAFE_CLASSIFIER_FAILURE = re.compile(
    r"(?:invoke|parse|quota)/[1-3]:[A-Za-z_][A-Za-z0-9_]*:"
    r"causes=(?:none|[A-Za-z_][A-Za-z0-9_]*(?:,[A-Za-z_][A-Za-z0-9_]*)*):"
    r"status=(?:unknown|[1-5][0-9]{2})"
)


def classifier_failures_since(previous: str, current: str) -> list[str]:
    """Extract only structured temporary classifier failure metadata."""
    recent = current[len(previous) :] if current.startswith(previous) else ""
    failures = []
    for match in _CLASSIFIER_FAILURE_LOG.finditer(recent):
        stage, attempt, error_type, cause_types, status_code = match.groups()
        failures.append(
            f"{stage}/{attempt}:{error_type}:causes={cause_types}:status={status_code}"
        )
    return failures


def format_inspection_failure_diagnostics(
    status_code: int | None,
    mock_tool_called: bool | None,
    outcomes: list[tuple[str, str]] | None,
    classifier_failures: list[str] | None = None,
) -> str:
    """Format allowlisted failure metadata without request or tool content."""
    mock_call = (
        "unavailable" if mock_tool_called is None else str(mock_tool_called).lower()
    )
    if outcomes is None:
        outcome_summary = "unavailable"
    else:
        safe_outcomes = [
            f"{outcome}/{result_type}"
            for outcome, result_type in outcomes
            if outcome in {"benign", "malicious", "classifier_error"}
            and result_type in {"result", "error"}
        ]
        outcome_summary = ",".join(safe_outcomes) or "none"
    if classifier_failures is None:
        failure_summary = "unavailable"
    else:
        safe_failures = [
            failure
            for failure in classifier_failures
            if _SAFE_CLASSIFIER_FAILURE.fullmatch(failure)
        ]
        failure_summary = ",".join(safe_failures) or "none"
    status = status_code if status_code is not None else "unavailable"
    return (
        f"HTTP status={status}; mock_tool_called={mock_call}; "
        f"inspection_outcomes={outcome_summary}; "
        f"classifier_failures={failure_summary}"
    )


def assert_inspection_outcome(outcomes: list[str], expected: str) -> None:
    """Require an actual classifier decision, not a fail-closed provider error."""
    if (
        expected not in outcomes
        or "classifier_error" in outcomes
        or (expected == "benign" and "malicious" in outcomes)
    ):
        pytest.fail(f"Expected inspection outcome {expected}; observed {outcomes}")


def _omit_audit_tool_result(span: dict[str, Any]) -> None:
    if not span["name"].startswith("execute_tool "):
        return
    attrs = span["attributes"]
    if not any(
        attr.get("key") == "gen_ai.operation.name"
        and attr.get("value") == {"stringValue": "execute_tool"}
        for attr in attrs
    ):
        return
    for attr in attrs:
        if attr.get("key") == "gen_ai.tool.call.result":
            attr.pop("value", None)


def service_logs_contain_rejected_result(logs: str, result: str) -> bool:
    """Look for rejected content outside native tool-result audit attributes."""
    for line in logs.splitlines():
        if result not in line:
            continue
        try:
            record = json.loads(line)
            for resource in record["resourceSpans"]:
                for scope in resource["scopeSpans"]:
                    for span in scope["spans"]:
                        _omit_audit_tool_result(span)
        except (ValueError, KeyError, TypeError, AttributeError):
            # An ordinary or malformed log record is not an audit exemption.
            return True
        if result in json.dumps(record, ensure_ascii=False):
            return True
    return False


def assert_rejected_result_absent(source_matches: Mapping[str, bool]) -> None:
    """Report only source names; never include untrusted content in pytest failures."""
    leaking_sources = [name for name, matched in source_matches.items() if matched]
    if leaking_sources:
        pytest.fail(f"Rejected tool result found in: {', '.join(leaking_sources)}")


_MODEL_REQUEST = re.compile(
    r'HTTP Request: POST (https?://[^\s]+) "HTTP/[^ ]+ [1-5][0-9]{2} '
)
_MODEL_PATH = re.compile(
    r"(?:/(?:responses|chat/completions|messages)"
    r"|/models/[^/:]+:(?:rawPredict|streamRawPredict|generateContent|streamGenerateContent))$"
)
_VLLM = frozenset({"rhoai_vllm", "rhelai_vllm"})
_DEFAULT_MODEL_ORIGINS = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "google_vertex": "https://aiplatform.googleapis.com",
    "google_vertex_anthropic": "https://aiplatform.googleapis.com",
    **dict.fromkeys(_VLLM, "https://api.openai.com"),
}
_TELEMETRY_PROVIDERS = {
    "openai": "openai",
    "azure_openai": "openai",
    "anthropic": "anthropic",
    "google_vertex": "gcp.vertex_ai",
    "google_vertex_anthropic": "gcp.vertex_ai",
    **dict.fromkeys(_VLLM, "openai"),
}


def _endpoint_origin(url: str) -> str | None:
    """Strip user info, paths, query strings and fragments from an endpoint."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        default_port = 443 if parsed.scheme == "https" else 80
        port = f":{parsed.port}" if parsed.port not in (None, default_port) else ""
        return f"{parsed.scheme}://{host}{port}"
    except ValueError:
        return None


def _otel_spans(logs: str):
    for line in logs.splitlines():
        if not line.startswith('{"resourceSpans"'):
            continue
        try:
            resources = json.loads(line).get("resourceSpans", [])
        except ValueError:
            continue
        for resource in resources:
            for scope in resource.get("scopeSpans", []):
                yield from scope.get("spans", [])


def _inspection_trace_routes(logs: str, tool_name: str) -> list[tuple[set, set]]:
    """Group observed generation and inspection identities by the mock tool's trace."""
    traces = defaultdict(list)
    for span in _otel_spans(logs):
        traces[span.get("traceId")].append(span)
    routes = []
    for trace_id, spans in traces.items():
        if not trace_id or not any(
            s.get("name") == f"execute_tool {tool_name}" for s in spans
        ):
            continue
        agent, classifier = set(), set()
        for span in spans:
            attrs = {
                a["key"]: a["value"].get("stringValue")
                for a in span.get("attributes", [])
            }
            if attrs.get("gen_ai.operation.name") == "chat":
                agent.add(
                    (
                        attrs.get("gen_ai.provider.name"),
                        attrs.get("gen_ai.request.model"),
                    )
                )
            elif span.get("name") == "tool_result.inspection":
                classifier.add((attrs.get("llm.provider"), attrs.get("llm.model")))
        if agent and classifier:
            routes.append((agent, classifier))
    return routes


def inspection_route_coverage(
    config: Mapping[str, Any], *, provider: str, model: str, tool_name: str, logs: str
) -> str:
    """Report observed route coverage separately from inspection behavior."""
    configured = next(
        (p for p in config.get("llm_providers", []) if p["name"] == provider), None
    )
    if configured is None:
        return "unverified: provider absent from deployed configuration"
    kind = configured.get("type")
    models = {m["name"] for m in configured.get("models", [])}
    if model in models and provider in _VLLM and kind == "openai":
        return "unverified: historical vLLM lane explicitly uses OpenAI"
    if model not in models or kind != provider:
        return "mismatch: provider type or model differs from deployed configuration"
    settings = configured.get(f"{kind}_config") or {}
    configured_url = (
        settings.get("url")
        if kind in _VLLM | {"openai", "azure_openai"} and settings
        else configured.get("url")
    )
    endpoint = _endpoint_origin(configured_url or _DEFAULT_MODEL_ORIGINS.get(kind, ""))
    if kind in _VLLM and endpoint in {None, "https://api.openai.com"}:
        return (
            "unverified: no vLLM endpoint configured "
            f"(effective origin: {endpoint or 'unknown'})"
        )
    if endpoint is None or kind not in _TELEMETRY_PROVIDERS:
        return "unverified: no known model endpoint in deployed configuration"
    expected_model = (
        settings.get("deployment_name", model) if kind == "azure_openai" else model
    )
    return _compare_route_evidence(
        logs,
        tool_name=tool_name,
        endpoint=endpoint,
        expected_provider=_TELEMETRY_PROVIDERS[kind],
        expected_model=expected_model,
    )


def _compare_route_evidence(
    logs: str,
    *,
    tool_name: str,
    endpoint: str,
    expected_provider: str,
    expected_model: str,
) -> str:
    routes = _inspection_trace_routes(logs, tool_name)
    if len(routes) != 1:
        return (
            "unverified: cannot identify one agent and classifier trace "
            f"(configured origin: {endpoint})"
        )
    expected = {(expected_provider, expected_model)}
    if routes[0] != (expected, expected):
        return f"mismatch: agent or classifier identity differs (configured origin: {endpoint})"
    origins = {
        origin
        for url in _MODEL_REQUEST.findall(logs)
        if _MODEL_PATH.search(url.split("?", 1)[0])
        and (origin := _endpoint_origin(url))
    }
    if not origins or len(origins) > 1:
        return f"unverified: missing or mixed model HTTP origins (configured origin: {endpoint})"
    if origins != {endpoint}:
        return (
            f"mismatch: model HTTP origin {next(iter(origins))} differs from {endpoint}"
        )
    return (
        f"observed: agent and classifier identity matched; model HTTP origin {endpoint}"
    )
