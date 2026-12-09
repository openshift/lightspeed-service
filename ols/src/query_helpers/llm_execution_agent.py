"""Tool calling agent with iterative tool execution loop."""

import json
import logging
import time
from contextlib import aclosing, nullcontext
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional, TypeAlias, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.messages.ai import AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools.structured import StructuredTool
from langchain_openai import ChatOpenAI
from opentelemetry.trace import Span, SpanKind, StatusCode, get_current_span, use_span

from ols import constants
from ols.app.metrics import TokenMetricUpdater
from ols.app.metrics.token_counter import GenericTokenCounter
from ols.app.models.config import ModelConfig
from ols.app.models.models import RagChunk
from ols.core.events import StreamChunkType, StreamedChunk
from ols.core.execution import (
    RoundLLMResult,
    RoundOutcome,
    RoundPhases,
    collect_model_stream,
    run_execution_loop,
)
from ols.core.metrics import gen_ai_client_operation_duration_seconds
from ols.core.streaming import tool_calls_from_tool_calls_chunks
from ols.core.tool_round import execute_tool_round
from ols.core.tools import (
    TOOL_RESULT_BUDGET_EXCEEDED_MESSAGE,
    ToolResultBudgetExceededError,
)
from ols.src.tools.tool_result_inspection import (
    INJECTION_CATEGORIES,
    ToolResultClassifier,
    ToolResultInspectionError,
    ToolResultRejectedError,
    chunk_text,
)
from ols.utils.audit_logger import AuditContext
from ols.utils.token_handler import TokenBudgetTracker, TokenCategory

if TYPE_CHECKING:
    from ols.src.tools.offloaded_content import OffloadManager

logger = logging.getLogger(__name__)

FINAL_SYNTHESIS_INSTRUCTION = (
    "Tool investigation is exhausted. Do not call tools again.\n"
    "Summarize available evidence; clearly state what remains uncertain if evidence is partial."
)
FINAL_SYNTHESIS_FAILURE = (
    "I could not complete an answer from the available evidence. Please retry."
)
ToolCallDefinition: TypeAlias = tuple[str, dict[str, object], StructuredTool]


def log_tool_loop_iteration(
    tracker: TokenBudgetTracker,
    round_index: int,
    max_rounds: int,
    outcome: str,
) -> None:
    """Log token budget after one tool-loop LLM iteration (and optional tools)."""
    logger.info(
        "Tool loop iteration %s/%s outcome=%s. %s",
        round_index,
        max_rounds,
        outcome,
        tracker.summary(round_index),
    )


class LLMExecutionAgent:
    """Agent that drives the iterative LLM + tool-calling loop."""

    def __init__(
        self,
        bare_llm: BaseChatModel,
        model: str,
        provider: str,
        provider_type: str,
        model_config: ModelConfig,
        streaming: bool,
        token_budget_tracker: TokenBudgetTracker,
        audit_ctx: Optional[AuditContext] = None,
        tool_result_classifier: ToolResultClassifier | None = None,
    ) -> None:
        """Initialize the tool calling agent.

        Args:
            bare_llm: The configured LLM instance.
            model: Model name (used for logging and granite workarounds).
            provider: Provider name (used for logging).
            provider_type: Provider type string (used for metrics).
            model_config: Model configuration (token budgets).
            streaming: Whether the request uses the streaming endpoint.
            token_budget_tracker: Shared per-request token budget tracker.
            audit_ctx: Audit context for structured event logging.
            tool_result_classifier: Optional classifier for model-visible tool results.
        """
        self.bare_llm = bare_llm
        self.model = model
        self.provider = provider
        self.provider_type = provider_type
        self.model_config = model_config
        self.streaming = streaming
        self._tracker = token_budget_tracker
        self._audit_ctx = audit_ctx
        self._tool_result_classifier = tool_result_classifier

    async def execute(
        self,
        messages: ChatPromptTemplate,
        llm_input_values: dict[str, str],
        max_rounds: int,
        all_mcp_tools: list[StructuredTool],
        rag_chunks: list[RagChunk],
        truncated: bool,
        *,
        tool_definitions_tokens: int | None = None,
        offload_manager: "OffloadManager | None" = None,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Run the LLM + tool-calling loop with metrics tracking.

        Args:
            messages: The prepared prompt template.
            llm_input_values: Input values for the prompt.
            max_rounds: Maximum number of tool calling rounds.
            all_mcp_tools: All resolved MCP tools available for the request.
            rag_chunks: RAG chunks used for the response (passed through to END).
            truncated: Whether conversation history was truncated.
            tool_definitions_tokens: When set, charge this value for tool definitions
                without re-tokenizing; must match a prior count of the same payload.
            offload_manager: Optional manager for offloading large tool outputs.

        Yields:
            StreamedChunk objects representing parts of the response,
            ending with a StreamChunkType.END chunk.
        """
        with TokenMetricUpdater(
            llm=self.bare_llm,
            provider=self.provider_type,
            model=self.model,
        ) as token_counter:
            async with aclosing(
                self._iterate_with_tools(
                    messages=messages,
                    max_rounds=max_rounds,
                    token_counter=token_counter,
                    llm_input_values=llm_input_values,
                    all_mcp_tools=all_mcp_tools,
                    tool_definitions_tokens=tool_definitions_tokens,
                    offload_manager=offload_manager,
                )
            ) as loop_events:
                async for chunk in loop_events:
                    if chunk.type == StreamChunkType.TOOL_RESULT:
                        rag_chunks.extend(chunk.data.pop("referenced_documents", []))
                    yield chunk
        yield StreamedChunk(
            type=StreamChunkType.END,
            data={
                "rag_chunks": rag_chunks,
                "truncated": truncated,
                "token_counter": token_counter.token_counter,
            },
        )

    @staticmethod
    def _dedupe_tools_by_name(
        all_mcp_tools: list[StructuredTool],
    ) -> tuple[dict[str, StructuredTool], set[str]]:
        """Build a name→tool map and disable ambiguous duplicate names."""
        all_tools_dict: dict[str, StructuredTool] = {}
        duplicate_tool_names: set[str] = set()
        for tool in all_mcp_tools:
            if tool.name in all_tools_dict:
                duplicate_tool_names.add(tool.name)
            else:
                all_tools_dict[tool.name] = tool
        for tool_name in duplicate_tool_names:
            all_tools_dict.pop(tool_name, None)
        if duplicate_tool_names:
            logger.error(
                "Duplicate MCP tool names detected and disabled: %s",
                sorted(duplicate_tool_names),
            )
        return all_tools_dict, duplicate_tool_names

    def _charge_tool_definitions_tokens(
        self,
        all_mcp_tools: list[StructuredTool],
        tool_definitions_tokens: int | None,
    ) -> None:
        """Charge ``TOOL_DEFINITIONS`` when the request includes MCP tools."""
        if not all_mcp_tools:
            return
        if tool_definitions_tokens is not None:
            defs_tokens = tool_definitions_tokens
        else:
            tool_definitions_text = json.dumps(
                [
                    {"name": t.name, "description": t.description, "schema": t.args}
                    for t in all_mcp_tools
                ]
            )
            defs_tokens = self._tracker.count_tokens(tool_definitions_text)
        self._tracker.charge(TokenCategory.TOOL_DEFINITIONS, defs_tokens)
        logger.debug("Tool definitions consume %d tokens", defs_tokens)

    def _emit_turn_audit(
        self,
        round_result: "RoundLLMResult",
        turn_index: int,
        token_counter: GenericTokenCounter,
        prev_input_tokens: int,
        prev_output_tokens: int,
    ) -> tuple[int, int]:
        """Emit audit span events for a completed LLM turn."""
        if not self._audit_ctx:
            return prev_input_tokens, prev_output_tokens
        cur_input = token_counter.token_counter.input_tokens
        cur_output = (
            token_counter.token_counter.output_tokens
            + token_counter.token_counter.reasoning_tokens
        )
        capture = self._audit_ctx.capture_content
        thinking = "".join(round_result.collected_thinking)
        text = "".join(round_result.collected_text)
        if thinking:
            self._audit_ctx.logger.llm_thinking(
                content=thinking, capture_content=capture
            )
        if text:
            self._audit_ctx.logger.llm_text(content=text, capture_content=capture)
        self._audit_ctx.logger.llm_turn(
            turn_index=turn_index,
            input_tokens=cur_input - prev_input_tokens,
            output_tokens=cur_output - prev_output_tokens,
        )
        return cur_input, cur_output

    def _prepare_round_request(
        self,
        messages: ChatPromptTemplate,
        all_mcp_tools: list[StructuredTool],
        is_final_round: bool,
    ) -> tuple[ChatPromptTemplate, list[StructuredTool], bool] | None:
        """Prepare round prompt and tools, or return None if synthesis exceeds budget."""
        synthesize = (
            is_final_round
            and bool(all_mcp_tools)
            and self.provider_type == constants.PROVIDER_GOOGLE_VERTEX
        )
        if not synthesize:
            return messages, all_mcp_tools, False

        instruction_tokens = self._tracker.count_tokens(FINAL_SYNTHESIS_INSTRUCTION)
        if instruction_tokens > self._tracker.remaining:
            logger.warning("Insufficient context budget for final synthesis")
            return None

        self._tracker.charge(TokenCategory.PROMPT, instruction_tokens)
        round_messages = messages.model_copy(deep=True)
        round_messages.append(HumanMessage(content=FINAL_SYNTHESIS_INSTRUCTION))
        return round_messages, [], True

    async def _iterate_with_tools(  # noqa: C901
        self,
        messages: ChatPromptTemplate,
        max_rounds: int,
        llm_input_values: dict[str, str],
        token_counter: GenericTokenCounter,
        all_mcp_tools: list[StructuredTool],
        *,
        tool_definitions_tokens: int | None = None,
        offload_manager: "OffloadManager | None" = None,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Iterate through multiple rounds of LLM invocation with tool calling.

        Args:
            messages: The initial messages
            max_rounds: Maximum number of tool calling rounds
            llm_input_values: Input values for the LLM
            token_counter: Counter for tracking token usage
            all_mcp_tools: All resolved MCP tools available for the request.
            tool_definitions_tokens: When set, charge this value for tool definitions
                without re-tokenizing; must match a prior count of the same payload.
            offload_manager: Optional manager for offloading large tool outputs.

        Yields:
            StreamedChunk objects representing parts of the response
        """
        all_tools_dict, duplicate_tool_names = self._dedupe_tools_by_name(all_mcp_tools)
        self._charge_tool_definitions_tokens(all_mcp_tools, tool_definitions_tokens)

        prev_input_tokens = 0
        prev_output_tokens = 0

        def prepare_round(i: int, is_final_round: bool) -> RoundPhases | None:
            round_request = self._prepare_round_request(
                messages, all_mcp_tools, is_final_round
            )
            if round_request is None:
                return None
            round_messages, round_tools, synthesize = round_request
            round_result = RoundLLMResult()
            turn_span = (
                self._audit_ctx.span(
                    f"chat {self.model}",
                    kind=SpanKind.CLIENT,
                    **{
                        "gen_ai.operation.name": "chat",
                        "gen_ai.request.model": self.model,
                        "gen_ai.provider.name": self.provider,
                    },
                    turn_index=i,
                )
                if self._audit_ctx
                else nullcontext()
            )

            async def collect_model() -> AsyncGenerator[StreamedChunk, None]:
                nonlocal prev_input_tokens, prev_output_tokens
                with turn_span:
                    async with aclosing(
                        self._collect_round_response(
                            messages=round_messages,
                            llm_input_values=llm_input_values,
                            all_mcp_tools=round_tools,
                            is_final_round=is_final_round,
                            token_counter=token_counter,
                            round_index=i,
                            result=round_result,
                            synthesize=synthesize,
                        )
                    ) as chunks:
                        async for chunk in chunks:
                            yield chunk

                    prev_input_tokens, prev_output_tokens = self._emit_turn_audit(
                        round_result,
                        i,
                        token_counter,
                        prev_input_tokens,
                        prev_output_tokens,
                    )

            async def process_tools() -> (
                AsyncGenerator[StreamedChunk | RoundOutcome, None]
            ):
                try:
                    async with aclosing(
                        self._process_tool_calls_for_round(
                            round_index=i,
                            tool_call_chunks=round_result.tool_call_chunks,
                            all_chunks=round_result.all_chunks,
                            all_tools_dict=all_tools_dict,
                            duplicate_tool_names=duplicate_tool_names,
                            messages=messages,
                            offload_manager=offload_manager,
                        )
                    ) as tool_events:
                        async for streamed_chunk in tool_events:
                            yield streamed_chunk

                    self._register_offload_retrieval_tools(
                        offload_manager=offload_manager,
                        all_mcp_tools=all_mcp_tools,
                        all_tools_dict=all_tools_dict,
                    )
                except ToolResultInspectionError:
                    raise
                except ToolResultBudgetExceededError:
                    log_tool_loop_iteration(
                        self._tracker, i, max_rounds, "tool_result_budget_exceeded"
                    )
                    yield StreamedChunk(
                        type=StreamChunkType.TEXT,
                        text=TOOL_RESULT_BUDGET_EXCEEDED_MESSAGE,
                    )
                    yield RoundOutcome.STOP
                    return
                except Exception:
                    log_tool_loop_iteration(
                        self._tracker, i, max_rounds, "tool_execution_failed"
                    )
                    logger.exception("Error executing tool calls in round %s", i)
                    yield StreamedChunk(
                        type=StreamChunkType.TEXT,
                        text="I could not complete this request. Please try again.",
                    )
                    yield RoundOutcome.STOP
                    return

            return RoundPhases(
                result=round_result,
                collect_model=collect_model,
                process_tools=process_tools,
            )

        async with aclosing(
            run_execution_loop(
                max_rounds=max_rounds,
                has_tools=lambda: bool(all_mcp_tools),
                prepare_round=prepare_round,
                on_round_outcome=lambda index, outcome: log_tool_loop_iteration(
                    self._tracker, index, max_rounds, outcome.value
                ),
                preparation_failure_text=FINAL_SYNTHESIS_FAILURE,
            )
        ) as events:
            async for event in events:
                yield event

    @staticmethod
    def _register_offload_retrieval_tools(
        *,
        offload_manager: "OffloadManager | None",
        all_mcp_tools: list[StructuredTool],
        all_tools_dict: dict[str, StructuredTool],
    ) -> None:
        """Register service retrieval tools after a tool round offloads results."""
        if (
            offload_manager is not None
            and offload_manager.has_offloaded_content
            and not offload_manager.retrieval_tools_registered
        ):
            retrieval_tools = offload_manager.build_retrieval_tools()
            for rt in retrieval_tools:
                all_mcp_tools.append(rt)
                all_tools_dict[rt.name] = rt
            offload_manager.mark_retrieval_tools_registered()
            logger.info(
                "Registered offload retrieval tools: %s",
                [rt.name for rt in retrieval_tools],
            )

    async def _invoke_llm(
        self,
        messages: ChatPromptTemplate,
        llm_input_values: dict[str, str],
        tools_map: list[StructuredTool],
        is_final_round: bool,
        token_counter: GenericTokenCounter,
    ) -> AsyncGenerator[AIMessageChunk, None]:
        """Invoke the LLM with optional tools.

        Args:
            messages: The prompt template with messages
            llm_input_values: Input values for the prompt
            tools_map: Map of available tools
            is_final_round: Flag indicating if this is the final round of tool calling
            token_counter: Counter for tracking token usage

        Yields:
            AIMessageChunk objects from the LLM response stream
        """
        logger.debug("provided %s tools", len(tools_map))
        # strict=False is a ChatOpenAI-specific workaround for
        # langchain-ai/langchain#35837 (Responses API defaults strict=True).
        # Passing it to non-OpenAI providers (e.g. ChatAnthropicVertex) causes
        # the kwarg to leak into the underlying SDK call which rejects it.
        strict_kwargs: dict[str, Any] = (
            {"strict": False} if isinstance(self.bare_llm, ChatOpenAI) else {}
        )
        if not tools_map:
            llm = self.bare_llm
        elif is_final_round:
            # Responses API dumps tool args as text when tools are unbound;
            # tool_choice="none" prevents this.
            tool_choice: str | dict[str, str] = "none"
            if self.provider_type in (
                constants.PROVIDER_ANTHROPIC,
                constants.PROVIDER_GOOGLE_VERTEX_ANTHROPIC,
            ):
                tool_choice = {"type": "none"}
            llm = self.bare_llm.bind_tools(
                tools_map, tool_choice=tool_choice, **strict_kwargs
            )  # type: ignore [assignment]
        else:
            llm = self.bare_llm.bind_tools(tools_map, **strict_kwargs)  # type: ignore [assignment]

        # create and execute the chain
        chain = messages | llm
        llm_start_time = time.monotonic()
        try:
            # RunnableSequence.astream is an async generator despite its iterator annotation.
            model_stream = cast(
                "AsyncGenerator[AIMessageChunk, None]",
                chain.astream(
                    input=llm_input_values, config={"callbacks": [token_counter]}
                ),
            )
            async with aclosing(model_stream):
                async for chunk in model_stream:
                    yield chunk
        except Exception:
            logger.error(
                "LLM invocation failed: provider=%s, model=%s, elapsed=%.2fs",
                self.provider,
                self.model,
                time.monotonic() - llm_start_time,
            )
            raise
        else:
            logger.debug(
                "LLM invocation completed: provider=%s, model=%s, elapsed=%.2fs",
                self.provider,
                self.model,
                time.monotonic() - llm_start_time,
            )
        finally:
            elapsed = time.monotonic() - llm_start_time
            gen_ai_client_operation_duration_seconds.labels(
                gen_ai_request_model=self.model,
                gen_ai_provider_name=self.provider_type,
                gen_ai_operation_name="chat",
            ).observe(elapsed)

    def _resolve_tool_call_definitions(
        self,
        tool_calls: list[dict[str, object]],
        all_tools_dict: dict[str, StructuredTool],
        duplicate_tool_names: set[str],
    ) -> tuple[
        list[ToolCallDefinition],
        list[ToolMessage],
    ]:
        """Resolve LLM tool calls into executable definitions and skipped outcomes."""
        tool_call_definitions: list[ToolCallDefinition] = []
        skipped_tool_messages: list[ToolMessage] = []

        # Resolve each LLM-emitted tool call to the execution triple:
        # (tool_call_id, parsed_args, resolved StructuredTool).
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_id = str(tool_call.get("id", "unknown"))
            if not isinstance(tool_name, str):
                skipped_tool_messages.append(
                    ToolMessage(
                        content=(
                            "Tool call skipped: missing or invalid tool name. "
                            "Do not retry this exact tool call."
                        ),
                        status="error",
                        tool_call_id=tool_id,
                    )
                )
                continue
            if tool_name in duplicate_tool_names:
                logger.error(
                    "Tool '%s' is ambiguous (duplicate name across servers)",
                    tool_name,
                )
                skipped_tool_messages.append(
                    ToolMessage(
                        content=(
                            f"Tool '{tool_name}' call skipped: ambiguous tool name "
                            "across servers. Do not retry this exact tool call."
                        ),
                        status="error",
                        tool_call_id=tool_id,
                    )
                )
                continue
            resolved_tool = all_tools_dict.get(tool_name)
            if resolved_tool is None:
                logger.error("Tool '%s' was requested but is unavailable", tool_name)
                skipped_tool_messages.append(
                    ToolMessage(
                        content=(
                            f"Tool '{tool_name}' call skipped: tool is unavailable. "
                            "Do not retry this exact tool call."
                        ),
                        status="error",
                        tool_call_id=tool_id,
                    )
                )
                continue
            raw_args = tool_call.get("args", {})
            if raw_args is None:
                tool_args: dict[str, object] = {}
            elif isinstance(raw_args, dict):
                tool_args = {str(key): value for key, value in raw_args.items()}
            else:
                logger.error(
                    "Tool '%s' requested with invalid args type '%s'; skipping call",
                    tool_name,
                    type(raw_args).__name__,
                )
                skipped_tool_messages.append(
                    ToolMessage(
                        content=(
                            f"Tool '{tool_name}' call skipped: invalid args type "
                            f"'{type(raw_args).__name__}'. Do not retry this exact tool call."
                        ),
                        status="error",
                        tool_call_id=tool_id,
                    )
                )
                continue
            tool_call_definitions.append(
                (
                    tool_id,
                    tool_args,
                    resolved_tool,
                )
            )

        return tool_call_definitions, skipped_tool_messages

    async def _collect_round_response(
        self,
        messages: ChatPromptTemplate,
        llm_input_values: dict[str, str],
        all_mcp_tools: list[StructuredTool],
        is_final_round: bool,
        token_counter: GenericTokenCounter,
        round_index: int,
        result: RoundLLMResult,
        synthesize: bool,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Collect a response and recover synthesis failures before any usable answer."""
        has_answer = False
        try:
            async with aclosing(
                self._collect_round_llm_chunks(
                    messages=messages,
                    llm_input_values=llm_input_values,
                    all_mcp_tools=all_mcp_tools,
                    is_final_round=is_final_round,
                    token_counter=token_counter,
                    round_index=round_index,
                    result=result,
                )
            ) as chunks:
                async for chunk in chunks:
                    if chunk.type == StreamChunkType.TEXT and chunk.text.strip():
                        has_answer = True
                    yield chunk
        except Exception:
            if not synthesize or has_answer:
                raise
            logger.exception("Final synthesis invocation failed")
            result.should_stop = True

        if synthesize and not has_answer:
            logger.error("Final synthesis returned no text")
            yield StreamedChunk(type=StreamChunkType.TEXT, text=FINAL_SYNTHESIS_FAILURE)

    async def _collect_round_llm_chunks(
        self,
        messages: ChatPromptTemplate,
        llm_input_values: dict[str, str],
        all_mcp_tools: list[StructuredTool],
        is_final_round: bool,
        token_counter: GenericTokenCounter,
        round_index: int,
        result: RoundLLMResult,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Collect one round of LLM chunks, yielding streamed output.

        Populates ``result`` with tool-call chunks, all chunks, and the
        stop flag while yielding ``StreamedChunk`` objects to the caller.
        """
        try:
            async with aclosing(
                collect_model_stream(
                    stream=self._invoke_llm(
                        messages,
                        llm_input_values,
                        tools_map=all_mcp_tools,
                        is_final_round=is_final_round,
                        token_counter=token_counter,
                    ),
                    result=result,
                    model_name=self.model,
                    final_round=is_final_round,
                    timeout_seconds=constants.TOOL_CALL_ROUND_TIMEOUT,
                )
            ) as events:
                async for event in events:
                    yield event
        except TimeoutError:
            logger.error(
                "Timed out waiting for LLM chunks in round %s after %s seconds",
                round_index,
                constants.TOOL_CALL_ROUND_TIMEOUT,
            )
            yield StreamedChunk(
                type=StreamChunkType.TEXT,
                text=(
                    "I could not complete this request in time. " "Please try again."
                ),
            )
            result.should_stop = True

    async def _inspect_tool_result(
        self,
        message: ToolMessage,
        tool: StructuredTool,
        audit_span: Span | None,
    ) -> ToolResultInspectionError | None:
        """Inspect one executed result at the execution boundary."""
        max_tokens = 0
        overlap_tokens = 0
        if self._tool_result_classifier is not None and not (
            self._is_inspection_exempt_tool(tool.name, tool)
        ):
            classifier_budget = (
                self.model_config.context_window_size
                - self.model_config.parameters.max_tokens_for_response
                - 512
            )
            if classifier_budget <= 0:
                return ToolResultInspectionError(
                    "insufficient classifier context budget"
                )
            max_tokens = classifier_budget
            overlap_tokens = min(256, max_tokens - 1)
        return await self._inspect_single_tool_message(
            message=message,
            tool_name=tool.name,
            tool=tool,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            audit_span=audit_span,
        )

    async def _inspect_single_tool_message(
        self,
        *,
        message: ToolMessage,
        tool_name: str,
        tool: StructuredTool | None,
        max_tokens: int,
        overlap_tokens: int,
        audit_span: Span | None,
    ) -> ToolResultInspectionError | None:
        """Inspect one result and audit it only after a passing decision."""
        content = (
            message.content
            if isinstance(message.content, str)
            else json.dumps(message.content, ensure_ascii=False)
        )
        if self._is_inspection_exempt_tool(tool_name, tool):
            self._audit_tool_result(message, audit_span, content)
            return None
        if self._tool_result_classifier is None:
            self._audit_tool_result(message, audit_span, content)
            return None

        result_span_context = (
            use_span(audit_span, end_on_exit=False)
            if audit_span is not None
            else nullcontext()
        )
        with result_span_context:
            chunk_count = len(
                chunk_text(
                    content,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    token_handler=self._tracker.token_handler,
                )
            )
            result_type = "error" if message.status == "error" else "result"
            parent_span = get_current_span()
            span_context = (
                self._audit_ctx.span(
                    "tool_result.inspection",
                    runtime="classic",
                    **{
                        "inspection.runtime": "classic",
                        "inspection.result_type": result_type,
                        "inspection.chunk_count": chunk_count,
                        "inspection.enabled": True,
                        "tool.name": tool_name,
                        "llm.provider": self.provider_type,
                        "llm.model": self.model,
                    },
                )
                if self._audit_ctx
                else nullcontext()
            )
            inspection_error: ToolResultInspectionError | None = None
            with span_context as inspection_span:
                try:
                    await self._tool_result_classifier.inspect(
                        tool_name,
                        result_type,
                        content,
                        max_tokens=max_tokens,
                        token_handler=self._tracker.token_handler,
                        overlap_tokens=overlap_tokens,
                    )
                except ToolResultRejectedError as error:
                    inspection_error = error
                    category = (
                        error.category
                        if error.category in INJECTION_CATEGORIES
                        else "unknown"
                    )
                    logger.info(
                        "Tool result inspection outcome=malicious result_type=%s "
                        "category=%s",
                        result_type,
                        category,
                    )
                    if self._audit_ctx:
                        inspection_span.set_attribute("inspection.outcome", "malicious")
                        inspection_span.set_attribute(
                            "inspection.category", error.category
                        )
                        inspection_span.set_status(StatusCode.ERROR, "malicious")
                        parent_span.set_status(StatusCode.ERROR, "malicious")
                except ToolResultInspectionError as error:
                    inspection_error = error
                    logger.info(
                        "Tool result inspection outcome=classifier_error result_type=%s",
                        result_type,
                    )
                    if self._audit_ctx:
                        inspection_span.set_attribute(
                            "inspection.outcome", "classifier_error"
                        )
                        inspection_span.set_status(StatusCode.ERROR, "classifier_error")
                        parent_span.set_status(StatusCode.ERROR, "classifier_error")
                else:
                    logger.info(
                        "Tool result inspection outcome=benign result_type=%s",
                        result_type,
                    )
                    if self._audit_ctx:
                        inspection_span.set_attribute("inspection.outcome", "benign")

            if inspection_error is not None:
                return inspection_error

        self._audit_tool_result(message, audit_span, content)
        return None

    def _record_round_inspection_failure(
        self, inspection_errors: list[Exception]
    ) -> None:
        """Record why the round failed on the current audit span."""
        if self._audit_ctx:
            for error in inspection_errors:
                if not isinstance(error, ToolResultInspectionError):
                    continue
                error_type = (
                    "malicious"
                    if isinstance(error, ToolResultRejectedError)
                    else "classifier_error"
                )
                get_current_span().set_status(StatusCode.ERROR, error_type)

    @staticmethod
    def _is_inspection_exempt_tool(tool_name: str, tool: StructuredTool | None) -> bool:
        """Return whether a registered first-party tool is exempt from inspection."""
        metadata = tool.metadata or {} if tool is not None else {}
        return (
            tool_name == constants.OPENSHIFT_DOCS_TOOL_NAME
            and metadata.get(constants.OLS_INTERNAL_TOOL_METADATA_KEY)
            == constants.OPENSHIFT_DOCS_TOOL_NAME
            and not metadata.get("mcp_server")
        )

    def _audit_tool_result(
        self,
        message: ToolMessage,
        audit_span: Span | None,
        content: str,
    ) -> None:
        """Record a result only after its inspection succeeds."""
        if self._audit_ctx is None or audit_span is None:
            return
        span_context = use_span(audit_span, end_on_exit=False)
        with span_context:  # pylint: disable=not-context-manager
            self._audit_ctx.logger.tool_result(
                output_length=len(content),
                success=message.status == "success",
                duration_ms=message.additional_kwargs.get("duration_ms"),
                output_content=content,
            )

    async def _process_tool_calls_for_round(
        self,
        *,
        round_index: int,
        tool_call_chunks: list[AIMessageChunk],
        all_chunks: list[AIMessageChunk],
        all_tools_dict: dict[str, StructuredTool],
        duplicate_tool_names: set[str],
        messages: ChatPromptTemplate,
        offload_manager: "OffloadManager | None" = None,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Resolve, execute, and stream one round of tool calls."""
        tool_calls = tool_calls_from_tool_calls_chunks(tool_call_chunks)
        tool_call_definitions, skipped_tool_messages = (
            self._resolve_tool_call_definitions(
                tool_calls,
                all_tools_dict,
                duplicate_tool_names,
            )
        )
        async with aclosing(
            execute_tool_round(
                round_index=round_index,
                tool_calls=tool_calls,
                tool_call_definitions=tool_call_definitions,
                skipped_tool_messages=skipped_tool_messages,
                all_chunks=all_chunks,
                all_tools_dict=all_tools_dict,
                messages=messages,
                tracker=self._tracker,
                streaming=self.streaming,
                audit_ctx=self._audit_ctx,
                inspect_result=self._inspect_tool_result,
                on_inspection_failure=self._record_round_inspection_failure,
                offload_manager=offload_manager,
            )
        ) as events:
            async for event in events:
                yield event
