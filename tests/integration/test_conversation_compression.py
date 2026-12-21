"""Verify OLS persistence of conversation history selected by Base."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from lightspeed_agent_core.execution_types import (
    HistoryCompressionEndEvent,
    HistoryCompressionStartEvent,
    ResultEvent,
    StreamTextEvent,
)

from ols import config, constants
from ols.app.models.models import CacheEntry
from ols.utils import suid


@pytest.mark.parametrize("endpoint", ["/v1/query", "/v1/streaming_query"])
@pytest.mark.parametrize(
    "compact, truncated", [(True, False), (False, False), (False, True)]
)
def test_persist_selected_history(endpoint, compact, truncated, monkeypatch):
    """Replace only changed prior turns, then append the current turn once."""
    config.reload_from_yaml_file("tests/config/config_for_compression_tests.yaml")
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    cache = config.conversation_cache
    owner = constants.DEFAULT_USER_UID
    conversation = suid.get_suid()
    cache.insert_or_append(
        owner,
        conversation,
        CacheEntry(
            query=HumanMessage(content="old question"),
            response=AIMessage(content="old answer"),
        ),
    )
    delete = Mock(wraps=cache.delete)
    monkeypatch.setattr(cache, "delete", delete)

    async def batch_query(*, request, on_event=None):
        assert request.prompt == "current question"
        assert request.history == [("old question", "old answer")]
        return ResultEvent(
            text="answer",
            compacted_history=[("summary", "")] if compact else None,
            truncated_history=[] if truncated else None,
        )

    async def streaming_query(*, request):
        if compact:
            yield HistoryCompressionStartEvent()
            yield HistoryCompressionEndEvent(duration_ms=2)
        result = await batch_query(request=request)
        yield StreamTextEvent(text=result.text)
        yield result

    route = (config.ols_config.default_provider, config.ols_config.default_model)
    monkeypatch.setattr(
        config,
        "agent_executors",
        {route: Mock(batch_query=batch_query, streaming_query=streaming_query)},
    )
    monkeypatch.setattr(
        "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
        AsyncMock(return_value=[]),
    )
    response = TestClient(app).post(
        endpoint,
        json={
            "query": "current question",
            "conversation_id": conversation,
            "media_type": constants.MEDIA_TYPE_JSON,
        },
    )
    assert response.status_code == 200
    if endpoint == "/v1/streaming_query":
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1]["data"]["truncated"] is truncated
        assert [event["event"] for event in events] == [
            "start",
            *(
                ["history_compression_start", "history_compression_end"]
                if compact
                else []
            ),
            "token",
            "end",
        ]
    else:
        assert response.json()["response"] == "answer"
        assert response.json()["truncated"] is truncated
    entries = cache.get(owner, conversation)
    assert [(entry.query.content, entry.response.content) for entry in entries] == [
        ("summary", "") if compact else ("old question", "old answer"),
        ("current question", "answer"),
    ]
    assert delete.call_count == int(compact)
