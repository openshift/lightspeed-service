"""FastAPI endpoint for the OLS streaming query.

This module defines the endpoint and supporting functions for handling
streaming queries.
"""

import json
import logging
import time
from contextlib import ExitStack, nullcontext
from typing import Any, AsyncGenerator, Generator, Optional, Union

from anyio import CancelScope
from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from langchain_core.exceptions import ContextOverflowError
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from starlette.types import Send

from ols import config, constants
from ols.app.endpoints.ols import (
    calc_tokens,
    generate_response,
    get_available_quotas,
    log_processing_durations,
    process_request,
    store_conversation_history,
    store_transcript,
)
from ols.app.models.models import (
    Attachment,
    ErrorResponse,
    ForbiddenResponse,
    LLMRequest,
    RagChunk,
    ReferencedDocument,
    StreamChunkType,
    StreamedChunk,
    SummarizerResponse,
    TokenCounter,
    UnauthorizedResponse,
)
from ols.constants import MEDIA_TYPE_TEXT
from ols.src.auth.auth import get_auth_dependency
from ols.src.query_helpers.history_support import persist_compacted_history
from ols.utils import errors_parsing
from ols.utils.audit_logger import AuditContext
from ols.utils.token_handler import PromptTooLongError

logger = logging.getLogger(__name__)


class _ClosingStreamingResponse(StreamingResponse):
    """Close the response iterator in the task that streamed it."""

    async def stream_response(self, send: Send) -> None:
        """Close the stream when a send fails or the client disconnects."""
        try:
            await super().stream_response(send)
        finally:
            if isinstance(self.body_iterator, AsyncGenerator):
                with CancelScope(shield=True):
                    await self.body_iterator.aclose()


router = APIRouter(tags=["streaming_query"])
auth_dependency = get_auth_dependency(config.ols_config, virtual_path="/ols-access")


LLM_TOKEN_EVENT = "token"  # noqa: S105
LLM_REASONING_EVENT = "reasoning"
LLM_TOOL_CALL_EVENT = "tool_call"
LLM_TOOL_RESULT_EVENT = "tool_result"
LLM_HISTORY_COMPRESSION_START_EVENT = StreamChunkType.HISTORY_COMPRESSION_START.value
LLM_HISTORY_COMPRESSION_END_EVENT = StreamChunkType.HISTORY_COMPRESSION_END.value


query_responses: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "Query is valid and stream/events from endpoint is returned",
        "model": str,
    },
    401: {
        "description": "Missing or invalid credentials provided by client",
        "model": UnauthorizedResponse,
    },
    403: {
        "description": "Client does not have permission to access resource",
        "model": ForbiddenResponse,
    },
    500: {
        "description": "Query can not be validated, LLM is not accessible or other internal error",
        "model": ErrorResponse,
    },
}


@router.post("/streaming_query", responses=query_responses)
def conversation_request(
    llm_request: LLMRequest,
    auth: Any = Depends(auth_dependency),
    user_id: Optional[str] = None,
) -> StreamingResponse:
    """Handle conversation requests for the OLS endpoint.

    Args:
        llm_request: The incoming request containing query details.
        auth: The authentication context, provided by dependency injection.
        user_id: Optional user ID used only when no-op auth is enabled.

    Returns:
        StreamingResponse: The streaming response generated for the query.
    """
    processed_request = process_request(auth, llm_request)

    summarizer_response: Union[
        AsyncGenerator[StreamedChunk, None], SummarizerResponse, Generator
    ]

    client_headers = llm_request.mcp_headers

    try:
        summarizer_response = generate_response(
            processed_request.conversation_id,
            llm_request,
            processed_request.user_id,
            processed_request.skip_user_id_check,
            streaming=True,
            user_token=processed_request.user_token,
            client_headers=client_headers,
            audit_ctx=processed_request.audit_ctx,
        )

        return _ClosingStreamingResponse(
            response_processing_wrapper(
                summarizer_response,
                processed_request.user_id,
                processed_request.conversation_id,
                llm_request,
                processed_request.attachments,
                processed_request.query_without_attachments,
                llm_request.media_type,
                processed_request.timestamps,
                processed_request.skip_user_id_check,
                audit_ctx=processed_request.audit_ctx,
            ),
            status_code=status.HTTP_200_OK,
            media_type=llm_request.media_type,
        )
    except Exception as setup_error:
        if processed_request.audit_ctx:
            processed_request.audit_ctx.logger.request_failed(
                error=type(setup_error).__name__,
            )
        raise


def format_stream_data(d: dict[str, object]) -> str:
    """Format outbound data in the Event Stream Format."""
    data = json.dumps(d)
    return f"data: {data}\n\n"


def stream_start_event(conversation_id: str) -> str:
    """Yield the start of the data stream.

    Args:
        conversation_id: The conversation ID (UUID).
    """
    return format_stream_data(
        {
            "event": "start",
            "data": {
                "conversation_id": conversation_id,
            },
        }
    )


def stream_event(  # noqa: C901  # pylint: disable=R0911
    data: dict[str, object], event_type: str, media_type: str
) -> str:
    """Build an item to yield based on media type.

    Args:
        data: The data to yield.
        event_type: The type of event (e.g. token, tool request, tool execution).
        media_type: Media type of the response (e.g. text or JSON).

    Returns:
        str: The formatted string or JSON to yield.
    """
    if media_type == MEDIA_TYPE_TEXT:
        text_output = ""
        match event_type:
            case "token":
                text_output = str(data["token"])
            case "reasoning":
                text_output = str(data["reasoning"])
            case "tool_call":
                text_output = f"\nTool call: {json.dumps(data)}\n"
            case "approval_required":
                text_output = f"\nApproval request: {json.dumps(data)}\n"
            case "continuation_required":
                text_output = f"\nStop or continue: {json.dumps(data)}\n"
            case "skill_load_started":
                text_output = f"\nLoading skill: {data.get('name', 'unknown')}\n"
            case "tool_result":
                text_output = f"\nTool result: {json.dumps(data)}\n"
            case "skill_selected":
                text_output = f"\nSkill selected: {data.get('name', 'unknown')}\n"
            case "history_compression_start":
                text_output = f"\nHistory compression start: {json.dumps(data)}\n"
            case "history_compression_end":
                text_output = f"\nHistory compression end: {json.dumps(data)}\n"
            case _:
                logger.error("Unknown event type: %s", event_type)
        return text_output
    return format_stream_data({"event": event_type, "data": data})


def stream_end_event(
    ref_docs: list[dict],
    truncated: bool,
    media_type: str,
    token_counter: TokenCounter,
    available_quotas: dict[str, int],
) -> str:
    """Yield the end of the data stream.

    Args:
        ref_docs: Referenced documents.
        truncated: Indicates if the history was truncated.
        media_type: Media type of the response (e.g. text or JSON).
        token_counter: Token counter for the whole stream.
        available_quotas: Quotas available for configured quota limiters.
    """
    if media_type == constants.MEDIA_TYPE_JSON:
        return format_stream_data(
            {
                "event": "end",
                "data": {
                    "referenced_documents": ref_docs,
                    "truncated": truncated,
                    "input_tokens": calc_tokens(token_counter, "input_tokens"),
                    "output_tokens": calc_tokens(token_counter, "output_tokens"),
                    "reasoning_tokens": calc_tokens(token_counter, "reasoning_tokens"),
                },
                "available_quotas": available_quotas,
            }
        )
    ref_docs_string = "\n".join(
        f'{item["doc_title"]}: {item["doc_url"]}' for item in ref_docs
    )
    return f"\n\n---\n\n{ref_docs_string}" if ref_docs_string else ""


def build_referenced_docs(rag_chunks: list[RagChunk]) -> list[dict]:
    """Build a list of unique referenced documents."""
    referenced_documents = ReferencedDocument.from_rag_chunks(rag_chunks)
    return [
        {
            "doc_title": document.doc_title,
            "doc_url": document.doc_url,
        }
        for document in referenced_documents
    ]


def prompt_too_long_error(error: PromptTooLongError, media_type: str) -> str:
    """Return error representation for long prompts.

    Args:
        error: The exception raised for long prompts.
        media_type: Media type of the response (e.g. text or JSON).

    Returns:
        str: The error message formatted for the media type.
    """
    logger.error("Prompt is too long: %s", error)
    if media_type == MEDIA_TYPE_TEXT:
        return f"Prompt is too long: {error}"
    return format_stream_data(
        {
            "event": "error",
            "data": {
                "status_code": 413,
                "response": "Prompt is too long",
                "cause": str(error),
            },
        }
    )


def generic_llm_error(error: Exception, media_type: str) -> str:
    """Return error representation for generic LLM errors.

    Args:
        error: The exception raised during processing.
        media_type: Media type of the response (e.g. text or JSON).

    Returns:
        str: The error message formatted for the media type.
    """
    if isinstance(error, ToolResultSafetyInspectionFailed):
        if media_type == MEDIA_TYPE_TEXT:
            return constants.TOOL_RESULT_SAFETY_FAILURE_MESSAGE
        return format_stream_data(
            {
                "event": "error",
                "data": {
                    "response": constants.TOOL_RESULT_SAFETY_FAILURE_MESSAGE,
                    "cause": "",
                },
            }
        )
    logger.error(
        "Error while obtaining answer for user question (streaming): error_type=%s",
        type(error).__name__,
    )
    logger.exception(error)
    status_code, response, cause = errors_parsing.parse_generic_llm_error(error)
    logger.error(
        "Parsed LLM error (streaming): status_code=%d, response_text=%s, cause=%s",
        status_code,
        response,
        cause[:500] if cause else "none",
    )

    response, cause = errors_parsing.handle_known_errors(response, cause)

    if media_type == MEDIA_TYPE_TEXT:
        return f"{response}: {cause}"
    return format_stream_data(
        {
            "event": "error",
            "data": {
                "response": response,
                "cause": cause,
            },
        }
    )


def store_data(
    user_id: str,
    conversation_id: str,
    llm_request: LLMRequest,
    response: str,
    tool_calls: list[dict[str, object]],
    tool_results: list[dict[str, object]],
    attachments: list[Attachment],
    query_without_attachments: str,
    rag_chunks: list[RagChunk],
    history_truncated: bool,
    timestamps: dict[str, float],
    skip_user_id_check: bool,
) -> None:
    """Store conversation history and transcript if enabled.

    Args:
        user_id: The user ID (UUID).
        conversation_id: The conversation ID (UUID).
        llm_request: The original request.
        response: The generated response.
        tool_calls: list of tool requests made in the query.
        tool_results: list of tool results from the query.
        attachments: list of attachments included in the query.
        query_without_attachments: Query content excluding attachments.
        rag_chunks: list of RAG (Retrieve-And-Generate) chunks used in the response.
        history_truncated: Indicates if the conversation history was truncated.
        timestamps: Dictionary tracking timestamps for various stages.
        skip_user_id_check: Skip user_id usid check.
    """
    store_conversation_history(
        user_id,
        conversation_id,
        llm_request,
        response,
        attachments,
        timestamps,
        skip_user_id_check,
        tool_calls=tool_calls,
        tool_results=tool_results,
    )

    if not config.ols_config.user_data_collection.transcripts_disabled:
        store_transcript(
            user_id,
            conversation_id,
            query_without_attachments,
            llm_request,
            response,
            rag_chunks,
            history_truncated,
            tool_calls,
            tool_results,
            attachments,
        )
    timestamps["store transcripts"] = time.time()


async def response_processing_wrapper(  # noqa: C901  # pylint: disable=R0912,R0915
    generator: AsyncGenerator[StreamedChunk, None],
    user_id: str,
    conversation_id: str,
    llm_request: LLMRequest,
    attachments: list[Attachment],
    query_without_attachments: str,
    media_type: str,
    timestamps: dict[str, float],
    skip_user_id_check: bool,
    audit_ctx: Optional[AuditContext] = None,
) -> AsyncGenerator[str, None]:
    """Process the response from the generator and handle metadata and errors.

    Args:
        generator: The async generator providing summarizer responses.
        user_id: The user ID (UUID).
        conversation_id: The conversation ID (UUID).
        llm_request: The original request.
        attachments: list of attachments included in the query.
        query_without_attachments: Query content excluding attachments.
        media_type: Media type of the response (e.g. text or JSON).
        timestamps: Dictionary tracking timestamps for various stages.
        skip_user_id_check: Skip user_id usid check.
        audit_ctx: Audit context for structured event logging.

    Yields:
        str: The response items or error messages.
    """
    exit_stack = ExitStack()
    if audit_ctx:
        exit_stack.enter_context(audit_ctx.span("request.lifecycle"))

    try:
        if audit_ctx:
            audit_ctx.logger.request_started(
                mode=llm_request.mode,
                query=llm_request.query,
                attachments=[a.model_dump() for a in attachments],
                provider=llm_request.provider,
                model=llm_request.model,
                capture_content=audit_ctx.capture_content,
            )
        if media_type == constants.MEDIA_TYPE_JSON:
            yield stream_start_event(conversation_id)

        response: str = ""
        rag_chunks: list[RagChunk] = []
        tool_calls: list[dict[str, object]] = []
        tool_results: list[dict[str, object]] = []
        history_truncated: bool = False
        compacted_history: tuple[tuple[str, str], ...] | None = None
        idx: int = 0
        was_reasoning: bool = False
        token_counter: Optional[TokenCounter] = None

        try:
            async for item in generator:
                if not isinstance(item, StreamedChunk):
                    msg = f"Expecting StreamedChunk, but got {type(item)}: {item}"
                    logger.error(msg)
                    raise ValueError(msg)
                match item.type:
                    case StreamChunkType.TOOL_CALL:
                        tool_calls.append(item.data)
                        yield stream_event(
                            data=item.data,
                            event_type=LLM_TOOL_CALL_EVENT,
                            media_type=media_type,
                        )
                    case (
                        StreamChunkType.APPROVAL_REQUIRED
                        | StreamChunkType.CONTINUATION_REQUIRED
                    ):
                        yield stream_event(
                            data=item.data,
                            event_type=item.type.value,
                            media_type=media_type,
                        )
                    case StreamChunkType.TOOL_RESULT:
                        tool_results.append(item.data)
                        yield stream_event(
                            data=item.data,
                            event_type=LLM_TOOL_RESULT_EVENT,
                            media_type=media_type,
                        )
                    case (
                        StreamChunkType.SKILL_SELECTED
                        | StreamChunkType.SKILL_LOAD_STARTED
                    ):
                        yield stream_event(
                            data=item.data,
                            event_type=item.type.value,
                            media_type=media_type,
                        )
                    case StreamChunkType.HISTORY_COMPRESSION_START:
                        yield stream_event(
                            data=item.data,
                            event_type=LLM_HISTORY_COMPRESSION_START_EVENT,
                            media_type=media_type,
                        )
                    case StreamChunkType.HISTORY_COMPRESSION_END:
                        yield stream_event(
                            data=item.data,
                            event_type=LLM_HISTORY_COMPRESSION_END_EVENT,
                            media_type=media_type,
                        )
                    case StreamChunkType.REASONING:
                        if (
                            item.text and item.text.strip()
                        ):  # Only process non-empty, non-whitespace text
                            # Add separator only when switching FROM text/other TO reasoning
                            if (
                                response
                                and was_reasoning is False
                                and not response.endswith("\n\n")
                            ):
                                # Ensure exactly \n\n by stripping any trailing newlines
                                response = response.rstrip("\n") + "\n\n"
                            response += item.text
                        was_reasoning = True
                        yield stream_event(
                            data={"id": idx, "reasoning": item.text},
                            event_type=LLM_REASONING_EVENT,
                            media_type=media_type,
                        )
                        idx += 1
                    case StreamChunkType.TEXT:
                        if was_reasoning and media_type == MEDIA_TYPE_TEXT:
                            yield "\n\n"
                        if (
                            item.text and item.text.strip()
                        ):  # Only process non-empty, non-whitespace text
                            # Add separator only when switching FROM reasoning TO text (for storage)
                            if (
                                was_reasoning
                                and response
                                and not response.endswith("\n\n")
                            ):
                                # Ensure exactly \n\n by stripping any trailing newlines
                                response = response.rstrip("\n") + "\n\n"
                            response += item.text
                        was_reasoning = False
                        yield stream_event(
                            data={"id": idx, "token": item.text},
                            event_type=LLM_TOKEN_EVENT,
                            media_type=media_type,
                        )
                        idx += 1
                    case StreamChunkType.END:
                        rag_chunks = item.data["rag_chunks"]
                        history_truncated = item.data["truncated"]
                        compacted_history = item.data.get("compacted_history")
                        token_counter = item.data["token_counter"]
                    case _:
                        msg = (
                            "Yielded unknown item type from streaming generator, "
                            f"item: {item}"
                        )
                        logger.error(msg)
                        raise ValueError(msg)
        except (PromptTooLongError, ContextOverflowError) as summarizer_error:
            if isinstance(summarizer_error, ContextOverflowError):
                summarizer_error = PromptTooLongError(
                    "The input exceeds the model's context window"
                )
            if audit_ctx:
                audit_ctx.logger.request_failed(error="prompt_too_long")
            yield prompt_too_long_error(summarizer_error, media_type)
            return
        except Exception as summarizer_error:
            if audit_ctx:
                audit_ctx.logger.request_failed(
                    error=type(summarizer_error).__name__,
                )
            yield generic_llm_error(summarizer_error, media_type)
            return

        timestamps["generate response"] = time.time()

        try:
            store_cm = audit_ctx.span("request.store") if audit_ctx else nullcontext()
            with store_cm:
                if compacted_history is not None:
                    persist_compacted_history(
                        user_id=user_id,
                        conversation_id=conversation_id,
                        skip_user_id_check=skip_user_id_check,
                        history=compacted_history,
                    )
                store_data(
                    user_id,
                    conversation_id,
                    llm_request,
                    response,
                    tool_calls,
                    tool_results,
                    attachments,
                    query_without_attachments,
                    rag_chunks,
                    history_truncated,
                    timestamps,
                    skip_user_id_check,
                )

            input_tokens = calc_tokens(token_counter, "input_tokens")
            output_tokens = calc_tokens(token_counter, "output_tokens")

            available_quotas = get_available_quotas(config.quota_limiters, user_id)

            if audit_ctx:
                referenced_documents = ReferencedDocument.from_rag_chunks(rag_chunks)
                reasoning_tokens = calc_tokens(token_counter, "reasoning_tokens")
                audit_ctx.logger.request_completed(
                    total_turns=getattr(token_counter, "llm_calls", 1),
                    total_input_tokens=input_tokens,
                    total_output_tokens=output_tokens + reasoning_tokens,
                    referenced_documents=[
                        doc.doc_url for doc in referenced_documents if doc.doc_url
                    ],
                )

            yield stream_end_event(
                build_referenced_docs(rag_chunks),
                history_truncated,
                media_type,
                token_counter,
                available_quotas,
            )

            timestamps["add references"] = time.time()

            log_processing_durations(timestamps)
        except Exception as finalization_error:
            if audit_ctx:
                audit_ctx.logger.request_failed(
                    error=type(finalization_error).__name__,
                )
            logger.exception(
                "Finalization failed after streaming response: %s",
                finalization_error,
            )
            msg = "An internal error occurred after the response was generated."
            if media_type == MEDIA_TYPE_TEXT:
                yield msg
            else:
                yield format_stream_data(
                    {"event": "error", "data": {"response": msg, "cause": ""}}
                )
    finally:
        try:
            await generator.aclose()
        finally:
            exit_stack.close()
