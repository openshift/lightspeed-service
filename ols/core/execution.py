"""Orchestrate one model and tool execution round."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import StrEnum

from langchain_core.messages.ai import AIMessageChunk

from ols.core.events import StreamChunkType, StreamedChunk
from ols.core.streaming import normalize_stream_content

logger = logging.getLogger(__name__)


@dataclass
class RoundLLMResult:
    """Mutable accumulator for one LLM collection round.

    Populated by ``_collect_round_llm_chunks`` while it yields streamed chunks.
    """

    tool_call_chunks: list[AIMessageChunk] = field(default_factory=list)
    all_chunks: list[AIMessageChunk] = field(default_factory=list)
    should_stop: bool = False
    collected_text: list[str] = field(default_factory=list)
    collected_thinking: list[str] = field(default_factory=list)


async def collect_model_stream(
    *,
    stream: AsyncGenerator[AIMessageChunk | str, None],
    result: RoundLLMResult,
    model_name: str,
    final_round: bool,
    timeout_seconds: float,
) -> AsyncGenerator[StreamedChunk, None]:
    """Collect one model stream, draining stop markers without exposing trailing data."""
    chunk_counter = 0
    async with asyncio.timeout(timeout_seconds), aclosing(stream):
        async for chunk in stream:
            # Fake-LLM (load tests) returns plain strings; emit and exit.
            if isinstance(chunk, str):
                yield StreamedChunk(type=StreamChunkType.TEXT, text=chunk)
                break

            # Once finish_reason="stop" is seen we keep draining
            # the generator instead of breaking out — breaking would
            # trigger a GeneratorExit traceback inside LangChain's
            # astream internals.
            if result.should_stop:
                continue

            # LLM signaled completion — mark stop and keep draining.
            if chunk.response_metadata.get("finish_reason") == "stop":  # type: ignore [attr-defined]
                result.should_stop = True
                continue

            result.all_chunks.append(chunk)

            # Collect tool-call chunks separately for later assembly.
            if getattr(chunk, "tool_call_chunks", None):
                result.tool_call_chunks.append(chunk)
            else:
                for kind, text in normalize_stream_content(
                    chunk.content,
                    chunk_counter=chunk_counter,
                    model_name=model_name,
                    final_round=final_round,
                ):
                    if kind == "text":
                        result.collected_text.append(text)
                        chunk_type = StreamChunkType.TEXT
                    else:
                        result.collected_thinking.append(text)
                        chunk_type = StreamChunkType.REASONING
                    yield StreamedChunk(type=chunk_type, text=text)

            chunk_counter += 1


class RoundOutcome(StrEnum):
    """How the caller should proceed after a round."""

    STOP = "stop"
    MODEL_STOP = "llm_stream_stop"
    FINAL = "final_round"
    NO_TOOLS = "model_finished_without_tools"
    NEXT_ROUND = "after_tool_execution"


async def run_round(
    *,
    result: RoundLLMResult,
    final_round: bool,
    collect_model: Callable[[], AsyncGenerator[StreamedChunk, None]],
    process_tools: Callable[[], AsyncGenerator[StreamedChunk | RoundOutcome, None]],
) -> AsyncGenerator[StreamedChunk | RoundOutcome, None]:
    """Stream one model round and its inspected tool events, then report its outcome."""
    async with aclosing(collect_model()) as model_events:
        async for event in model_events:
            yield event

    if result.should_stop:
        yield RoundOutcome.MODEL_STOP
    elif final_round:
        yield RoundOutcome.FINAL
    elif not result.tool_call_chunks:
        yield RoundOutcome.NO_TOOLS
    else:
        async with aclosing(process_tools()) as tool_events:
            async for tool_event in tool_events:
                yield tool_event
                if tool_event is RoundOutcome.STOP:
                    return
        yield RoundOutcome.NEXT_ROUND


@dataclass(frozen=True, slots=True, kw_only=True)
class RoundPhases:
    """Prepared model and tool phases for a single execution round."""

    result: RoundLLMResult
    collect_model: Callable[[], AsyncGenerator[StreamedChunk, None]]
    process_tools: Callable[[], AsyncGenerator[StreamedChunk | RoundOutcome, None]]


async def run_execution_loop(
    *,
    max_rounds: int,
    has_tools: Callable[[], bool],
    prepare_round: Callable[[int, bool], RoundPhases | None],
    on_round_outcome: Callable[[int, RoundOutcome], None],
    preparation_failure_text: str,
) -> AsyncGenerator[StreamedChunk, None]:
    """Drive prepared rounds until completion, allowing a final tools-disabled turn."""
    for index in range(1, max_rounds + 1):
        final_round = not has_tools() or index == max_rounds
        logger.debug("Tool calling round %s (final: %s)", index, final_round)
        phases = prepare_round(index, final_round)
        if phases is None:
            yield StreamedChunk(
                type=StreamChunkType.TEXT, text=preparation_failure_text
            )
            return
        async with aclosing(
            run_round(
                result=phases.result,
                final_round=final_round,
                collect_model=phases.collect_model,
                process_tools=phases.process_tools,
            )
        ) as events:
            async for event in events:
                if isinstance(event, StreamedChunk):
                    yield event
                    continue
                if event is RoundOutcome.STOP:
                    return
                on_round_outcome(index, event)
                if event is not RoundOutcome.NEXT_ROUND:
                    return
