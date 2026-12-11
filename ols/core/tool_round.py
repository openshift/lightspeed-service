"""Execute a round of resolved calls and release inspected tool results."""

import json
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.ai import AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools.structured import StructuredTool

from ols.core.events import StreamChunkType, StreamedChunk
from ols.core.tools import (
    ToolCallDefinition,
    ToolResultInspector,
    _wrap_tool_output,
    enforce_tool_token_budget,
    execute_tool_calls_stream,
)
from ols.utils.audit_logger import AuditContext
from ols.utils.token_handler import TokenBudgetTracker, TokenCategory

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from ols.src.tools.offloaded_content import OffloadManager

logger = logging.getLogger(__name__)
MIN_TOOL_EXECUTION_TOKENS = 100


def _enrich_with_tool_metadata(
    data: dict[str, Any],
    tool: StructuredTool | None,
) -> None:
    """Add MCP server metadata to a tool_call or tool_result dict in-place.

    Adds ``server_name`` and ``tool_meta`` when available so the UI can
    associate events with their originating MCP server and preload
    resources (e.g. MCP Apps iframes).
    """
    if tool is None:
        return
    tool_metadata = tool.metadata or {}
    server_name = tool_metadata.get("mcp_server")
    if server_name:
        data["server_name"] = server_name
    tool_meta = tool_metadata.get("_meta")
    if tool_meta:
        data["tool_meta"] = tool_meta


def tool_result_chunk_for_message(
    *,
    tracker: TokenBudgetTracker,
    tool_call_message: ToolMessage,
    raw_tool_call_message: ToolMessage | None = None,
    tool_name: str,
    tool: StructuredTool | None,
    round_index: int,
) -> tuple[int, StreamedChunk]:
    """Convert a ToolMessage into a streamed tool_result chunk.

    Returns:
        A tuple of (token_count_for_tool_content, streamed_tool_result_chunk).
    """
    content_token_count = tool_call_message.additional_kwargs.get("token_count")
    if content_token_count is None:
        model_content = str(tool_call_message.content)
        if tool_call_message.name is not None:
            model_content = _wrap_tool_output(model_content, tool_call_message.name)
        content_token_count = tracker.count_tokens(model_content)

    event_message = raw_tool_call_message or tool_call_message
    was_truncated = event_message.additional_kwargs.get("truncated", False)
    base_status = event_message.status
    tool_status = "truncated" if was_truncated else base_status
    has_meta = bool(
        isinstance(tool.metadata, dict) and tool.metadata.get("_meta")
        if tool is not None
        else False
    )

    logger.debug(
        json.dumps(
            {
                "event": "tool_result",
                "tool_id": tool_call_message.tool_call_id,
                "tool_name": tool_name,
                "status": tool_status,
                "truncated": was_truncated,
                "has_meta": has_meta,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    tool_result_data: dict[str, Any] = {
        "id": tool_call_message.tool_call_id,
        "name": tool_name,
        "status": tool_status,
        "content": event_message.content,
        "type": StreamChunkType.TOOL_RESULT.value,
        "round": round_index,
    }
    if event_message.additional_kwargs.get("redacted"):
        for key in ("redacted", "redacted_count", "redaction_counts"):
            tool_result_data[key] = event_message.additional_kwargs[key]
    structured_content = event_message.additional_kwargs.get("structured_content")
    if structured_content:
        tool_result_data["structured_content"] = structured_content
    ref_docs = event_message.additional_kwargs.get("referenced_documents")
    if ref_docs:
        tool_result_data["referenced_documents"] = ref_docs
    _enrich_with_tool_metadata(tool_result_data, tool)

    return content_token_count, StreamedChunk(
        type=StreamChunkType.TOOL_RESULT, data=tool_result_data
    )


async def execute_tool_round(  # noqa: C901  # pylint: disable=too-many-branches,too-many-statements
    *,
    round_index: int,
    tool_calls: list[dict[str, object]],
    tool_call_definitions: list[ToolCallDefinition],
    skipped_tool_messages: list[ToolMessage],
    all_chunks: list[AIMessageChunk],
    all_tools_dict: dict[str, StructuredTool],
    messages: ChatPromptTemplate,
    tracker: TokenBudgetTracker,
    streaming: bool,
    audit_ctx: AuditContext | None,
    inspect_result: ToolResultInspector,
    on_inspection_failure: Callable[[list[Exception]], None],
    offload_manager: "OffloadManager | None" = None,
) -> AsyncGenerator[StreamedChunk, None]:
    """Execute resolved calls and only publish results after the inspection gate."""
    if not tool_call_definitions and not skipped_tool_messages:
        logger.warning(
            "No executable tools resolved from tool calls in round %s", round_index
        )
        return

    if all_chunks:
        accumulated = all_chunks[0]
        for c in all_chunks[1:]:
            accumulated += c  # type: ignore [assignment]
        ai_tool_call_message = AIMessage(
            content=accumulated.content,
            tool_calls=tool_calls,
            additional_kwargs=accumulated.additional_kwargs,
        )
    else:
        ai_tool_call_message = AIMessage(content="", type="ai", tool_calls=tool_calls)
    messages.append(ai_tool_call_message)

    ai_content_text = (
        json.dumps(ai_tool_call_message.content)
        if isinstance(ai_tool_call_message.content, list)
        else str(ai_tool_call_message.content)
    )
    ai_message_tokens = tracker.count_tokens(ai_content_text + json.dumps(tool_calls))
    tracker.charge(TokenCategory.AI_ROUND, ai_message_tokens)

    tool_id_to_name: dict[str, str] = {
        str(tc.get("id", "")): str(tc.get("name", "unknown")) for tc in tool_calls
    }

    for tool_call in tool_calls:
        enriched: dict[str, Any] = {**tool_call}
        tool_name = str(tool_call.get("name", "unknown"))
        resolved_tool = all_tools_dict.get(tool_name)
        _enrich_with_tool_metadata(enriched, resolved_tool)
        logger.debug(
            json.dumps(
                {
                    "event": "tool_call",
                    "tool_name": tool_name,
                    "arguments": tool_call.get("args", {}),
                    "tool_id": tool_call.get("id", "unknown"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        yield StreamedChunk(type=StreamChunkType.TOOL_CALL, data=enriched)

    tool_calls_messages: list[ToolMessage] = []
    tool_id_to_audit_span: dict[str, Span] = {}
    inspection_errors: list[Exception] = []
    remaining = tracker.tools_round_budget
    try:
        if tool_call_definitions:
            if remaining < MIN_TOOL_EXECUTION_TOKENS:
                logger.warning(
                    "Skipping %d tool call(s) in round %s due to low remaining tool budget "
                    "(remaining=%d, minimum_required=%d)",
                    len(tool_call_definitions),
                    round_index,
                    remaining,
                    MIN_TOOL_EXECUTION_TOKENS,
                )
                for tool_id, _tool_args, tool in tool_call_definitions:
                    tool_calls_messages.append(
                        ToolMessage(
                            content=(
                                f"Tool '{tool.name}' call skipped: remaining tool token budget "
                                f"({remaining}) is below minimum required "
                                f"({MIN_TOOL_EXECUTION_TOKENS}). "
                                "Do not retry this exact tool call."
                            ),
                            status="error",
                            tool_call_id=tool_id,
                        )
                    )
            else:
                async with aclosing(
                    execute_tool_calls_stream(
                        tool_call_definitions,
                        remaining,
                        streaming=streaming,
                        offload_manager=offload_manager,
                        audit_ctx=audit_ctx,
                        inspect_result=inspect_result,
                    )
                ) as execution_events:
                    async for execution_event in execution_events:
                        match execution_event.event:
                            case StreamChunkType.APPROVAL_REQUIRED:
                                yield StreamedChunk(
                                    type=StreamChunkType.APPROVAL_REQUIRED,
                                    data=execution_event.data,
                                )
                            case StreamChunkType.TOOL_RESULT:
                                tool_calls_messages.append(execution_event.data)
                                if execution_event.inspection_error is not None:
                                    inspection_errors.append(
                                        execution_event.inspection_error
                                    )
                                if execution_event.audit_span is not None:
                                    tool_id_to_audit_span[
                                        execution_event.data.tool_call_id
                                    ] = execution_event.audit_span
                            case _:
                                logger.warning(
                                    "Ignoring unexpected tool execution event: %s",
                                    execution_event,
                                )

        if inspection_errors:
            on_inspection_failure(inspection_errors)
            raise inspection_errors[0]
        raw_tool_messages_by_id = {
            message.tool_call_id: message
            for message in skipped_tool_messages + tool_calls_messages
        }
        all_tool_messages = skipped_tool_messages + tool_calls_messages
        if remaining > 0:
            all_tool_messages = enforce_tool_token_budget(
                all_tool_messages, remaining, tracker.token_handler
            )
    finally:
        for audit_span in tool_id_to_audit_span.values():
            if audit_span.is_recording():
                audit_span.end()

    model_tool_messages = [
        (
            message.model_copy(
                update={
                    "content": _wrap_tool_output(str(message.content), message.name)
                }
            )
            if message.name is not None
            else message
        )
        for message in all_tool_messages
    ]
    messages.extend(model_tool_messages)

    for tool_call_message in all_tool_messages:
        tool_name = tool_id_to_name.get(tool_call_message.tool_call_id, "unknown")
        content_token_count, tool_result_chunk = tool_result_chunk_for_message(
            tracker=tracker,
            tool_call_message=tool_call_message,
            raw_tool_call_message=raw_tool_messages_by_id.get(
                tool_call_message.tool_call_id
            ),
            tool_name=tool_name,
            tool=all_tools_dict.get(tool_name),
            round_index=round_index,
        )
        tracker.charge(TokenCategory.TOOL_RESULT, content_token_count)
        yield tool_result_chunk
