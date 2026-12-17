"""Adapt Base chat events to the OLS stream contract."""

import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from lightspeed_agent_core.execution_types import (
    ApprovalRequestedEvent,
    ContinuationRequestedEvent,
    HistoryCompressionEndEvent,
    HistoryCompressionStartEvent,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    SkillLoadStartedEvent,
    StreamReasoningEvent,
    StreamTextEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor, MissingResultError

from ols.app.models.models import RagChunk, StreamChunkType, StreamedChunk, TokenCounter


async def stream_agent(  # noqa: C901
    *,
    executor: AgentExecutor,
    request: ProviderQueryOptions,
    rag_chunks: list[RagChunk],
    truncated: bool,
    streaming: bool = True,
) -> AsyncGenerator[StreamedChunk, None]:
    """Stream the Base executor without replaying the terminal answer."""
    tool_names: dict[str, str] = {}
    async with aclosing(
        _query_events(executor=executor, request=request, streaming=streaming)
    ) as events:
        async for event in events:
            match event:
                case StreamTextEvent(text=text):
                    yield StreamedChunk(type=StreamChunkType.TEXT, text=text)
                case StreamReasoningEvent(thinking=thinking):
                    yield StreamedChunk(type=StreamChunkType.REASONING, text=thinking)
                case ToolCallEvent():
                    tool_names[event.call_id] = event.name
                    yield StreamedChunk(
                        type=StreamChunkType.TOOL_CALL,
                        data={
                            "id": event.call_id,
                            "name": event.name,
                            "args": json.loads(event.input) if event.input else {},
                            "type": "tool_call",
                        },
                    )
                case ToolResultEvent():
                    data: dict[str, Any] = {
                        "id": event.call_id,
                        "name": tool_names.pop(event.call_id, "unknown"),
                        "status": "error" if event.error_type else "success",
                        "content": (
                            event.content_blocks
                            if event.content_blocks is not None
                            else event.output
                        ),
                        "type": "tool_result",
                    }
                    if event.redacted:
                        data.update(
                            redacted=True,
                            redacted_count=event.redacted_count,
                            redaction_counts=event.redaction_counts,
                        )
                    yield StreamedChunk(type=StreamChunkType.TOOL_RESULT, data=data)
                case ApprovalRequestedEvent():
                    yield StreamedChunk(
                        type=StreamChunkType.APPROVAL_REQUIRED,
                        data={
                            "approval_id": event.approval_id,
                            "tool_name": event.tool_name,
                            "tool_description": event.tool_description,
                            "tool_args": event.tool_args,
                            "tool_annotation": event.tool_annotation,
                        },
                    )
                case ContinuationRequestedEvent(request_id=request_id):
                    yield StreamedChunk(
                        type=StreamChunkType.CONTINUATION_REQUIRED,
                        data={"request_id": request_id},
                    )
                case SkillLoadStartedEvent(name=name, call_id=call_id):
                    yield StreamedChunk(
                        type=StreamChunkType.SKILL_LOAD_STARTED,
                        data={"name": name, "call_id": call_id},
                    )
                case HistoryCompressionStartEvent(status=status):
                    yield StreamedChunk(
                        type=StreamChunkType.HISTORY_COMPRESSION_START,
                        data={"status": status},
                    )
                case HistoryCompressionEndEvent(status=status, duration_ms=duration_ms):
                    yield StreamedChunk(
                        type=StreamChunkType.HISTORY_COMPRESSION_END,
                        data={"status": status, "duration_ms": duration_ms},
                    )
                case ResultEvent():
                    yield StreamedChunk(
                        type=StreamChunkType.END,
                        data={
                            "rag_chunks": [
                                *rag_chunks,
                                *(
                                    RagChunk(**doc)
                                    for doc in event.referenced_documents
                                ),
                            ],
                            "truncated": truncated,
                            "compacted_history": (
                                event.compacted_history
                                if event.compacted_history != request.history
                                else None
                            ),
                            "token_counter": TokenCounter(
                                input_tokens=event.input_tokens or 0,
                                output_tokens=event.output_tokens or 0,
                                reasoning_tokens=event.reasoning_tokens or 0,
                            ),
                        },
                    )
                    return

    raise MissingResultError("Base stream ended without a terminal result")


async def _query_events(
    *, executor: AgentExecutor, request: ProviderQueryOptions, streaming: bool
) -> AsyncGenerator[ProviderEvent, None]:
    """Choose the executor entry point and retain batch tool metadata."""
    if streaming:
        async with aclosing(executor.streaming_query(request=request)) as events:
            async for event in events:
                yield event
        return

    tool_events: list[ProviderEvent] = []

    def collect_tool_event(event: ProviderEvent) -> None:
        if isinstance(event, (ToolCallEvent, ToolResultEvent)):
            tool_events.append(event)

    result = await executor.batch_query(request=request, on_event=collect_tool_event)
    for event in tool_events:
        yield event
    yield StreamTextEvent(text=result.text)
    yield result
