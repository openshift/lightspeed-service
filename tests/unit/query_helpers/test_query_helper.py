"""Unit tests for query helper class."""

from collections.abc import AsyncIterator
from unittest.mock import Mock

import pytest
from lightspeed_agent_core.execution_types import (
    ContinuationRequestedEvent,
    ProviderQueryOptions,
    RagChunk,
    ResultEvent,
    StreamTextEvent,
)
from lightspeed_agent_core.executor import MissingResultError
from lightspeed_agent_core.telemetry import tracing
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from ols import config
from ols.app.models.models import StreamChunkType
from ols.constants import QueryMode
from ols.src.prompts.prompts import (
    QUERY_SYSTEM_INSTRUCTION,
    TROUBLESHOOTING_SYSTEM_INSTRUCTION,
)
from ols.src.query_helpers.agent_stream import stream_agent
from ols.src.query_helpers.query_helper import QueryHelper


def test_defaults_used():
    """Test that the defaults are used when no inputs are provided."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")

    qh = QueryHelper()

    assert qh.provider == config.ols_config.default_provider
    assert qh.model == config.ols_config.default_model
    assert qh.generic_llm_params == {}


def test_inputs_are_used():
    """Test that the inputs are used when provided."""
    test_provider = "test_provider"
    test_model = "test_model"
    qh = QueryHelper(provider=test_provider, model=test_model)

    assert qh.provider == test_provider
    assert qh.model == test_model


def test_ask_mode_uses_query_system_instruction():
    """Test that ASK mode selects QUERY_SYSTEM_INSTRUCTION as the system prompt."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")
    config.ols_config.system_prompt = None

    qh = QueryHelper(mode=QueryMode.ASK)

    assert qh._system_prompt == QUERY_SYSTEM_INSTRUCTION


def test_troubleshooting_mode_uses_troubleshooting_instruction():
    """Test that TROUBLESHOOTING mode selects TROUBLESHOOTING_SYSTEM_INSTRUCTION."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")
    config.ols_config.system_prompt = None

    qh = QueryHelper(mode=QueryMode.TROUBLESHOOTING)

    assert qh._system_prompt == TROUBLESHOOTING_SYSTEM_INSTRUCTION


def test_config_system_prompt_takes_precedence_over_mode():
    """Test that a config-level system prompt overrides the mode default."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")
    config.ols_config.system_prompt = "custom prompt from config"

    qh = QueryHelper(mode=QueryMode.TROUBLESHOOTING)

    assert qh._system_prompt == "custom prompt from config"

    config.ols_config.system_prompt = None


def test_default_mode_is_ask():
    """Test that omitting mode defaults to ASK behavior."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")
    config.ols_config.system_prompt = None

    qh_default = QueryHelper()
    qh_ask = QueryHelper(mode=QueryMode.ASK)

    assert qh_default._system_prompt == qh_ask._system_prompt


def test_mode_stored_as_instance_attribute():
    """Test that mode is stored as self._mode on QueryHelper."""
    config.reload_from_yaml_file("tests/config/valid_config.yaml")

    qh_ask = QueryHelper(mode=QueryMode.ASK)
    assert qh_ask._mode == QueryMode.ASK

    qh_ts = QueryHelper(mode=QueryMode.TROUBLESHOOTING)
    assert qh_ts._mode == QueryMode.TROUBLESHOOTING

    qh_default = QueryHelper()
    assert qh_default._mode == QueryMode.ASK


def _request():
    return ProviderQueryOptions(
        prompt="question",
        system_prompt="instructions",
        max_turns=2,
        cwd=".",
        owner_id="user",
    )


@pytest.mark.asyncio
async def test_stream_forwards_continuation_without_replaying_result():
    """Only the text delta becomes an answer chunk."""
    request = _request()

    async def events():
        yield ContinuationRequestedEvent(request_id="pause")
        yield StreamTextEvent(text="answer")
        yield ResultEvent(
            text="answer",
            input_tokens=8,
            truncated_history=[],
            used_rag=[RagChunk("used text", "https://example.com/used", "Used")],
        )

    executor = Mock(streaming_query=Mock(return_value=events()))
    chunks = [
        chunk
        async for chunk in stream_agent(
            executor=executor, request=request, model="model"
        )
    ]
    executor.streaming_query.assert_called_once_with(request=request)
    assert [chunk.type for chunk in chunks] == [
        StreamChunkType.CONTINUATION_REQUIRED,
        StreamChunkType.TEXT,
        StreamChunkType.END,
    ]
    assert chunks[0].data == {"request_id": "pause"}
    assert chunks[1].text == "answer"
    assert chunks[2].data["token_counter"].input_tokens == 8
    assert chunks[2].data["truncated"] is True
    assert chunks[2].data["compacted_history"] is None
    assert [chunk.text for chunk in chunks[2].data["rag_chunks"]] == ["used text"]


@pytest.mark.asyncio
async def test_stream_agent_creates_content_free_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base runs under a correlated invocation without exposing request content."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "get_tracer", lambda: provider.get_tracer("base"))
    tracer = provider.get_tracer("service")

    async def events() -> AsyncIterator[StreamTextEvent | ResultEvent]:
        with tracer.start_as_current_span("chat resolved-model"):
            pass
        yield StreamTextEvent(text="private answer")
        yield ResultEvent(text="private answer", input_tokens=8, output_tokens=3)

    executor = Mock(streaming_query=Mock(return_value=events()))
    with tracer.start_as_current_span("request.lifecycle") as request_span:
        chunks = []
        async for chunk in stream_agent(
            executor=executor,
            request=_request(),
            model="resolved-model",
            conversation_id="conversation",
        ):
            assert trace.get_current_span() is request_span
            chunks.append(chunk)

    child, invocation, parent = exporter.get_finished_spans()
    assert child.parent == invocation.context
    assert invocation.parent == parent.context
    assert invocation.name == "invoke_agent"
    assert invocation.attributes == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": "resolved-model",
        "gen_ai.conversation.id": "conversation",
        "gen_ai.usage.input_tokens": 8,
        "gen_ai.usage.output_tokens": 3,
    }
    assert [chunk.type for chunk in chunks] == [
        StreamChunkType.TEXT,
        StreamChunkType.END,
    ]


@pytest.mark.asyncio
async def test_stream_without_result_marks_invocation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream that exhausts without a result records MissingResultError on the span."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "get_tracer", lambda: provider.get_tracer("base"))

    async def events() -> AsyncIterator[StreamTextEvent]:
        yield StreamTextEvent(text="partial")

    executor = Mock(streaming_query=Mock(return_value=events()))
    with pytest.raises(MissingResultError):
        async for _chunk in stream_agent(
            executor=executor, request=_request(), model="resolved-model"
        ):
            pass

    (invocation,) = exporter.get_finished_spans()
    assert invocation.name == "invoke_agent"
    assert invocation.attributes["error.type"] == "MissingResultError"
    assert invocation.status.status_code is StatusCode.ERROR
