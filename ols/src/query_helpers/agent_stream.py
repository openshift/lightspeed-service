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
from lightspeed_agent_core.telemetry.tracing import (
    observe_invocation,
    record_invocation_usage,
)
from opentelemetry import context as otel_context
from opentelemetry.trace import StatusCode

from ols.app.models.models import RagChunk, StreamChunkType, StreamedChunk, TokenCounter


def tool_call_data(event: ToolCallEvent, tool_names: dict[str, str]) -> dict[str, Any]:
    """Serialize a tool call and remember its name for the result."""
    tool_names[event.call_id] = event.name
    return {
        "id": event.call_id,
        "name": event.name,
        "args": json.loads(event.input) if event.input else {},
        "type": "tool_call",
    }


def tool_result_data(
    event: ToolResultEvent, tool_names: dict[str, str]
) -> dict[str, Any]:
    """Serialize a tool result using the matching call name."""
    data: dict[str, Any] = {
        "id": event.call_id,
        "name": tool_names.pop(event.call_id, "unknown"),
        "status": "error" if event.error_type else "success",
        "content": (
            event.content_blocks if event.content_blocks is not None else event.output
        ),
        "type": "tool_result",
    }
    if event.redacted:
        data.update(
            redacted=True,
            redacted_count=event.redacted_count,
            redaction_counts=event.redaction_counts,
        )
    return data


def result_rag_chunks(result: ResultEvent) -> list[RagChunk]:
    """Map Base's admitted RAG and tool citations to Service response sources."""
    return [
        *(
            RagChunk(
                chunk.text, chunk.doc_url or "unknown", chunk.doc_title or "unknown"
            )
            for chunk in result.used_rag
        ),
        *(RagChunk(**doc) for doc in result.referenced_documents),
    ]


async def stream_agent(  # noqa: C901
    *,
    executor: AgentExecutor,
    request: ProviderQueryOptions,
    model: str,
    conversation_id: str | None = None,
) -> AsyncGenerator[StreamedChunk, None]:
    """Stream the Base executor without replaying the terminal answer."""
    tool_names: dict[str, str] = {}
    async with aclosing(
        _observed_query_events(
            executor=executor,
            request=request,
            model=model,
            conversation_id=conversation_id,
        )
    ) as events:
        async for event in events:
            match event:
                case StreamTextEvent(text=text):
                    yield StreamedChunk(type=StreamChunkType.TEXT, text=text)
                case StreamReasoningEvent(thinking=thinking):
                    yield StreamedChunk(type=StreamChunkType.REASONING, text=thinking)
                case ToolCallEvent():
                    yield StreamedChunk(
                        type=StreamChunkType.TOOL_CALL,
                        data=tool_call_data(event, tool_names),
                    )
                case ToolResultEvent():
                    yield StreamedChunk(
                        type=StreamChunkType.TOOL_RESULT,
                        data=tool_result_data(event, tool_names),
                    )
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
                            "rag_chunks": result_rag_chunks(event),
                            "truncated": event.truncated_history is not None,
                            "compacted_history": event.compacted_history,
                            "token_counter": TokenCounter(
                                input_tokens=event.input_tokens or 0,
                                output_tokens=event.output_tokens or 0,
                                reasoning_tokens=event.reasoning_tokens or 0,
                            ),
                        },
                    )
                    return

    raise MissingResultError("Base stream ended without a terminal result")


async def _observed_query_events(
    *,
    executor: AgentExecutor,
    request: ProviderQueryOptions,
    model: str,
    conversation_id: str | None,
) -> AsyncGenerator[ProviderEvent, None]:
    """Keep the invocation current during Base execution, not during SSE handling."""
    with observe_invocation(
        model,
        correlation=(
            {"gen_ai.conversation.id": conversation_id} if conversation_id else None
        ),
    ) as (span, context):
        events = executor.streaming_query(request=request)
        seen_result = False
        try:
            while True:
                token = otel_context.attach(context)
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    # stream_agent raises MissingResultError once the generator
                    # ends; record it here while the span is still open.
                    if not seen_result:
                        span.set_attribute("error.type", MissingResultError.__name__)
                        span.set_status(StatusCode.ERROR)
                    break
                finally:
                    otel_context.detach(token)
                if isinstance(event, ResultEvent):
                    seen_result = True
                    record_invocation_usage(
                        span,
                        input_tokens=event.input_tokens,
                        output_tokens=event.output_tokens,
                        reasoning_tokens=event.reasoning_tokens,
                    )
                yield event
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(StatusCode.ERROR)
            raise
        finally:
            token = otel_context.attach(context)
            try:
                await events.aclose()
            except Exception as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(StatusCode.ERROR)
                raise
            finally:
                otel_context.detach(token)
