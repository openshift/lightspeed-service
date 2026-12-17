"""Verify the OLS SSE contract for Base tool-approval events."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from lightspeed_agent_core.execution_types import (
    ApprovalRequestedEvent,
    ResultEvent,
    StreamTextEvent,
    ToolCallEvent,
    ToolResultEvent,
)

from ols import config, constants


@pytest.mark.parametrize("approval_count", [0, 1, 2])
def test_streaming_tool_approval_events(approval_count, monkeypatch):
    """Forward only the approval prompts Base emits, preserving their order."""
    config.reload_from_yaml_file("tests/config/config_for_integration_tests.yaml")
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    async def streaming_query(*, request):
        assert request.owner_id == constants.DEFAULT_USER_UID
        for index in range(2):
            call_id = f"call-{index}"
            name = f"tool-{index}"
            yield ToolCallEvent(name=name, call_id=call_id, input="{}")
            if index < approval_count:
                yield ApprovalRequestedEvent(
                    approval_id=f"approval-{index}",
                    call_id=call_id,
                    tool_name=name,
                    tool_description="Test tool",
                    tool_args={},
                    tool_annotation={"readOnlyHint": False},
                )
            yield ToolResultEvent(call_id=call_id, output="result")
        yield StreamTextEvent(text="done")
        yield ResultEvent(text="done")

    route = (config.ols_config.default_provider, config.ols_config.default_model)
    monkeypatch.setattr(
        config, "agent_executors", {route: Mock(streaming_query=streaming_query)}
    )
    monkeypatch.setattr(
        "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
        AsyncMock(return_value=[]),
    )
    response = TestClient(app).post(
        "/v1/streaming_query",
        json={
            "query": "List resources",
            "media_type": constants.MEDIA_TYPE_JSON,
        },
    )
    assert response.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    names = [event["event"] for event in events]
    expected = ["start"]
    for index in range(2):
        expected.append("tool_call")
        if index < approval_count:
            expected.append("approval_required")
        expected.append("tool_result")
    assert names == [*expected, "token", "end"]
    approvals = [
        event["data"] for event in events if event["event"] == "approval_required"
    ]
    assert approvals == [
        {
            "approval_id": f"approval-{index}",
            "tool_name": f"tool-{index}",
            "tool_description": "Test tool",
            "tool_args": {},
            "tool_annotation": {"readOnlyHint": False},
        }
        for index in range(approval_count)
    ]
