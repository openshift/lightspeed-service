"""Test single-round execution independently of the service."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing

import pytest
from langchain_core.messages.ai import AIMessageChunk

from ols.core.events import StreamChunkType, StreamedChunk
from ols.core.execution import (
    RoundLLMResult,
    RoundOutcome,
    RoundPhases,
    collect_model_stream,
    run_execution_loop,
    run_round,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_stop", "final", "has_tools", "outcome"),
    [
        (True, False, True, RoundOutcome.MODEL_STOP),
        (False, True, True, RoundOutcome.FINAL),
        (False, False, False, RoundOutcome.NO_TOOLS),
        (False, False, True, RoundOutcome.NEXT_ROUND),
    ],
)
async def test_run_round_orders_events(
    model_stop: bool, final: bool, has_tools: bool, outcome: RoundOutcome
) -> None:
    """Model events precede tools, and only eligible rounds run tools."""
    state = RoundLLMResult()
    text = StreamedChunk(type=StreamChunkType.TEXT, text="working")
    tool = StreamedChunk(type=StreamChunkType.TOOL_RESULT)

    async def collect() -> AsyncGenerator[StreamedChunk, None]:
        yield text
        state.should_stop = model_stop
        if has_tools:
            state.tool_call_chunks.append(AIMessageChunk(content=""))

    async def process() -> AsyncGenerator[StreamedChunk | RoundOutcome, None]:
        yield tool

    events = [
        event
        async for event in run_round(
            result=state,
            final_round=final,
            collect_model=collect,
            process_tools=process,
        )
    ]
    assert events == (
        [text, tool, outcome] if outcome is RoundOutcome.NEXT_ROUND else [text, outcome]
    )


@pytest.mark.asyncio
async def test_closing_round_closes_active_model_stream() -> None:
    """Closing a partially consumed round cleans up its active phase."""
    closed = False

    async def collect() -> AsyncGenerator[StreamedChunk, None]:
        nonlocal closed
        try:
            yield StreamedChunk(type=StreamChunkType.TEXT)
        finally:
            closed = True

    async with aclosing(
        run_round(
            result=RoundLLMResult(),
            final_round=True,
            collect_model=collect,
            process_tools=collect,
        )
    ) as events:
        await anext(events)
    assert closed


@pytest.mark.asyncio
async def test_collect_model_stream_drains_after_stop() -> None:
    """Drain the provider without emitting or retaining chunks after stop."""
    drained = False
    first = AIMessageChunk(content="answer")
    state = RoundLLMResult()

    async def provider() -> AsyncGenerator[AIMessageChunk, None]:
        nonlocal drained
        yield first
        yield AIMessageChunk(content="", response_metadata={"finish_reason": "stop"})
        yield AIMessageChunk(content="trailing data")
        drained = True

    events = [
        event
        async for event in collect_model_stream(
            stream=provider(),
            result=state,
            model_name="test",
            final_round=False,
            timeout_seconds=5,
        )
    ]
    assert [event.text for event in events] == ["answer"]
    assert state.should_stop
    assert state.all_chunks == [first]
    assert drained


@pytest.mark.asyncio
async def test_collect_model_stream_timeout_closes_provider() -> None:
    """A timed-out provider is cleaned up before the error reaches the service."""
    closed = False

    async def provider() -> AsyncGenerator[AIMessageChunk, None]:
        nonlocal closed
        try:
            await asyncio.Event().wait()
            yield AIMessageChunk(content="unreachable")
        finally:
            closed = True

    with pytest.raises(TimeoutError):
        await anext(
            collect_model_stream(
                stream=provider(),
                result=RoundLLMResult(),
                model_name="test",
                final_round=False,
                timeout_seconds=0,
            )
        )
    assert closed


@pytest.mark.asyncio
async def test_execution_loop_reserves_last_round_for_synthesis() -> None:
    """A final model round does not execute tools even if the model requests them."""
    prepared: list[tuple[int, bool]] = []
    outcomes: list[tuple[int, RoundOutcome]] = []

    def prepare(index: int, final: bool) -> RoundPhases:
        prepared.append((index, final))
        state = RoundLLMResult()

        async def collect() -> AsyncGenerator[StreamedChunk, None]:
            state.tool_call_chunks.append(AIMessageChunk(content=""))
            yield StreamedChunk(type=StreamChunkType.TEXT, text=f"round {index}")

        async def process() -> AsyncGenerator[StreamedChunk, None]:
            assert not final
            yield StreamedChunk(type=StreamChunkType.TOOL_RESULT)

        return RoundPhases(result=state, collect_model=collect, process_tools=process)

    events = [
        event
        async for event in run_execution_loop(
            max_rounds=2,
            has_tools=lambda: True,
            prepare_round=prepare,
            on_round_outcome=lambda index, outcome: outcomes.append((index, outcome)),
            preparation_failure_text="failure",
        )
    ]
    assert prepared == [(1, False), (2, True)]
    assert outcomes == [(1, RoundOutcome.NEXT_ROUND), (2, RoundOutcome.FINAL)]
    assert [event.type for event in events] == [
        StreamChunkType.TEXT,
        StreamChunkType.TOOL_RESULT,
        StreamChunkType.TEXT,
    ]
