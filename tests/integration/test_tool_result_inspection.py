"""Verify how OLS exposes Base inspection failures over HTTP."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed

from ols import config, constants


@pytest.mark.parametrize(
    "endpoint,media_type",
    [
        ("/v1/query", constants.MEDIA_TYPE_JSON),
        ("/v1/streaming_query", constants.MEDIA_TYPE_JSON),
        ("/v1/streaming_query", constants.MEDIA_TYPE_TEXT),
    ],
)
def test_inspection_failure_has_neutral_response(endpoint, media_type, monkeypatch):
    """Do not leak the inspection cause or report successful completion."""
    config.reload_from_yaml_file("tests/config/config_for_integration_tests.yaml")
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    async def batch_query(*, request, on_event=None):
        assert request.tool_output_inspection_enabled
        raise ToolResultSafetyInspectionFailed() from RuntimeError("private detail")

    async def streaming_query(*, request):
        yield await batch_query(request=request)

    monkeypatch.setattr(
        "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
        AsyncMock(return_value=[]),
    )
    route = (config.ols_config.default_provider, config.ols_config.default_model)
    monkeypatch.setattr(
        config,
        "agent_executors",
        {
            route: Mock(
                batch_query=batch_query,
                streaming_query=streaming_query,
            )
        },
    )
    response = TestClient(app).post(
        endpoint, json={"query": "list namespaces", "media_type": media_type}
    )
    expected = {
        "response": (
            "Lightspeed stopped the operation because a tool result failed "
            "the safety inspection."
        ),
        "cause": "",
    }
    if endpoint == "/v1/query":
        assert response.status_code == 500
        assert response.json() == {"detail": expected}
    elif media_type == constants.MEDIA_TYPE_JSON:
        assert response.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1] == {"event": "error", "data": expected}
        assert not any(event["event"] == "end" for event in events)
    else:
        assert response.status_code == 200
        assert expected["response"] in response.text
    assert "private detail" not in response.text
