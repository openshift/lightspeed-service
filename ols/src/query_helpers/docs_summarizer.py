"""Documentation summarizer with tool-calling support."""

import asyncio
import json
import logging
from contextlib import ExitStack, aclosing, nullcontext
from tempfile import TemporaryDirectory
from typing import Any, AsyncGenerator, Coroutine, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
)
from langchain_core.tools.structured import StructuredTool
from lightspeed_agent_core.execution_types import ProviderQueryOptions
from lightspeed_agent_core.providers.token_usage import InvocationUsage
from llama_index.core.retrievers import BaseRetriever

from ols import config, constants
from ols.app.models.models import (
    CacheEntry,
    RagChunk,
    StreamChunkType,
    StreamedChunk,
    SummarizerResponse,
)
from ols.src.auth.k8s import CLUSTER_VERSION_UNAVAILABLE, K8sClientSingleton
from ols.src.prompts.prompt_generator import GeneratePrompt
from ols.src.query_helpers.agent_stream import stream_agent
from ols.src.query_helpers.query_helper import QueryHelper
from ols.src.quota.quota_limiter import consume_tokens
from ols.src.tools.rhokp import (
    get_openshift_docs_tool,
    initialize_rhokp_mcp,
)
from ols.utils.audit_logger import AuditContext
from ols.utils.mcp_utils import ClientHeaders, build_mcp_config, get_mcp_tools
from ols.utils.token_handler import (
    PromptTooLongError,
    TokenBudgetTracker,
    TokenCategory,
    TokenHandler,
)

logger = logging.getLogger(__name__)


def run_async_safely(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async function safely."""
    try:
        return asyncio.run(coro)
    except RuntimeError as e:
        if "already running" in str(e).lower():
            logger.warning("Using existing event loop as one is already running")
            return asyncio.get_event_loop().run_until_complete(coro)
        raise


class DocsSummarizer(QueryHelper):
    """A class for summarizing documentation context."""

    def __init__(
        self,
        *args: object,
        user_token: Optional[str] = None,
        client_headers: ClientHeaders | None = None,
        streaming: bool = False,
        audit_ctx: Optional[AuditContext] = None,
        **kwargs: object,
    ) -> None:
        """Initialize the DocsSummarizer.

        Args:
            user_token: Optional user authentication token for tool access
            client_headers: Optional client-provided MCP headers for authentication
            streaming: Whether this summarizer is used for the streaming endpoint
            audit_ctx: Audit context for structured event logging
            *args: Additional positional arguments passed to the parent class
            **kwargs: Additional keyword arguments passed to the parent class
        """
        super().__init__(*args, **kwargs)
        self._audit_ctx = audit_ctx
        self.streaming = streaming
        if self.provider is None or self.model is None:
            raise ValueError("No provider and model configured for this query")
        self._route = (self.provider, self.model)
        self.provider_config = config.llm_config.providers[self.provider]
        self.model_config = self.provider_config.models[self.model]
        self._cluster_version = (
            K8sClientSingleton.get_cluster_version()
            if self._mode == constants.QueryMode.TROUBLESHOOTING
            else CLUSTER_VERSION_UNAVAILABLE
        )

        self.client_headers = client_headers or {}
        self.user_token = user_token
        self.mcp_servers = build_mcp_config(
            config.mcp_servers.servers, self.user_token, self.client_headers
        )
        self._openshift_docs_mcp = config.ols_config.openshift_docs_mcp
        docs_mcp_tool_active = self._openshift_docs_mcp is not None
        self._openshift_docs_tool_prompt_guidance = docs_mcp_tool_active
        ref = config.config.ols_config.reference_content
        self._byok_active = ref is not None and bool(ref.indexes)
        self._tool_calling_enabled = bool(self.mcp_servers) or docs_mcp_tool_active
        tool_result_inspection_enabled = (
            config.ols_config.guardrails.tool_result_inspection.enabled
        )
        logger.info(
            "Tool-result inspection enabled=%s, tool_calling_enabled=%s",
            tool_result_inspection_enabled,
            self._tool_calling_enabled,
        )
        if self.mcp_servers:
            logger.info("MCP servers provided: %s", list(self.mcp_servers.keys()))
        elif docs_mcp_tool_active:
            logger.info(
                "Tool calling enabled for RHOKP MCP OpenShift documentation search"
            )
        else:
            logger.debug("No MCP servers provided, tool calling is disabled")

        self._tracker = TokenBudgetTracker(
            token_handler=TokenHandler(),
            context_window_size=self.model_config.context_window_size,
            max_response_tokens=self.model_config.parameters.max_tokens_for_response,
            max_tool_tokens=self.model_config.max_tokens_for_tools,
            round_cap_fraction=config.ols_config.tool_round_cap_fraction,
        )
        self._tracker.set_tool_loop_max_rounds(self._get_max_iterations())

    async def _resolve_tools_for_request(
        self, mcp_tools_query: str
    ) -> tuple[list[StructuredTool], list[str]]:
        """Load MCP tools and return the trusted RHOKP registration separately."""
        trusted_names: list[str] = []
        if self._openshift_docs_mcp is not None:
            await initialize_rhokp_mcp(self._openshift_docs_mcp)
        tools = await get_mcp_tools(
            mcp_tools_query, self.user_token, self.client_headers
        )
        if self._openshift_docs_mcp is not None:
            reserved_tool_name = constants.OPENSHIFT_DOCS_TOOL_NAME
            generic_search_tools = [
                tool for tool in tools if tool.name == reserved_tool_name
            ]
            if generic_search_tools:
                logger.warning(
                    "Ignoring %d generic MCP tool(s) named '%s'; the name is "
                    "reserved for RHOKP documentation search",
                    len(generic_search_tools),
                    reserved_tool_name,
                )
                tools = [tool for tool in tools if tool.name != reserved_tool_name]
            docs_tool = get_openshift_docs_tool(self._openshift_docs_mcp)
            tools.append(docs_tool)
            trusted_names.append(docs_tool.name)
        return tools, trusted_names

    async def _prepare_prompt_context(
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever] = None,
    ) -> list[RagChunk]:
        """Prepare RAG context for prompt construction.

        Args:
            query: The query to be answered.
            rag_retriever: The retriever to get RAG data/context.

        Returns:
            RAG chunks truncated to fit the prompt budget.
        """
        temp_prompt, temp_prompt_input = GeneratePrompt(
            query,
            ["sample"],
            [AIMessage("sample")],
            self._system_prompt,
            self._tool_calling_enabled,
            self._mode,
            self._cluster_version,
            openshift_docs_tool_guidance=self._openshift_docs_tool_prompt_guidance,
            byok_active=self._byok_active,
        ).generate_prompt(self.model)
        prompt_tokens = self._tracker.count_tokens(
            temp_prompt.format(**temp_prompt_input)
        )
        if prompt_tokens > self._tracker.prompt_budget:
            raise PromptTooLongError(
                f"Prompt length {prompt_tokens} exceeds "
                f"LLM available context window limit "
                f"{self._tracker.prompt_budget} tokens"
            )
        self._tracker.charge(TokenCategory.PROMPT, prompt_tokens)

        if rag_retriever:
            rag_span = (
                self._audit_ctx.span("request.rag")
                if self._audit_ctx
                else nullcontext()
            )
            with rag_span as span:
                retrieved_nodes = rag_retriever.retrieve(query)
                logger.info(
                    "Retrieved %d document nodes for RAG context",
                    len(retrieved_nodes),
                )

                for i, node in enumerate(retrieved_nodes[:5]):
                    logger.info(
                        "Retrieved doc #%d: title='%s', url='%s', index='%s', score=%.4f",
                        i + 1,
                        node.metadata.get("title", "unknown"),
                        node.metadata.get("docs_url", "unknown"),
                        node.metadata.get("index_origin", "unknown"),
                        node.get_score(raise_error=False),
                    )

                rag_chunks = self._tracker.token_handler.truncate_rag_context(
                    retrieved_nodes, self._tracker.history_budget
                )
                rag_tokens = sum(
                    self._tracker.count_tokens(chunk.text) for chunk in rag_chunks
                )
                self._tracker.charge(TokenCategory.RAG, rag_tokens)

                if self._audit_ctx and span:
                    self._audit_ctx.logger.rag_retrieved(
                        chunk_count=len(rag_chunks),
                        scores=[
                            node.get_score(raise_error=False)
                            for node in retrieved_nodes[: len(rag_chunks)]
                        ],
                        source_documents=[
                            chunk.doc_url or "unknown" for chunk in rag_chunks
                        ],
                    )
        else:
            logger.warning("Proceeding without RAG content. Check start up messages.")
            rag_chunks = []

        return rag_chunks

    def _serialized_tool_definitions_text(
        self, all_mcp_tools: list[StructuredTool]
    ) -> str:
        """Return JSON serialization of MCP tool definitions for token counting."""
        if not all_mcp_tools:
            return ""
        return json.dumps(
            [
                {"name": t.name, "description": t.description, "schema": t.args}
                for t in all_mcp_tools
            ]
        )

    async def generate_response(  # pylint: disable=too-many-branches,too-many-statements
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        skip_user_id_check: bool = False,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Generate a response for the given query.

        Args:
            query: The query to be answered
            rag_retriever: Retriever for RAG context
            user_id: User ID for retrieving conversation history
            conversation_id: Conversation ID for retrieving history
            skip_user_id_check: Whether to skip user ID validation

        Yields:
            StreamedChunk objects representing parts of the response
        """
        rag_chunks = await self._prepare_prompt_context(query, rag_retriever)

        history: list[BaseMessage] = []
        truncated = False
        compressed = False
        history_span = (
            self._audit_ctx.span("request.history")
            if self._audit_ctx
            else nullcontext()
        )
        with history_span as span:
            entries = (
                config.conversation_cache.get(
                    user_id, conversation_id, skip_user_id_check
                )
                if user_id and conversation_id
                else None
            )
            history = CacheEntry.cache_entries_to_history(entries or [])

            if self._audit_ctx and span:
                self._audit_ctx.logger.history_retrieved(
                    turn_count=len(history) // 2,
                    compressed=compressed,
                    truncated=truncated,
                )

        all_mcp_tools, trusted_names = await self._resolve_tools_for_request(query)
        tool_definitions_text = self._serialized_tool_definitions_text(all_mcp_tools)
        tool_definitions_tokens = (
            self._tracker.count_tokens(tool_definitions_text)
            if tool_definitions_text
            else 0
        )
        if (
            self._tracker.total_used + tool_definitions_tokens
            > self._tracker.prompt_budget
        ):
            if tool_definitions_tokens > 0:
                raise PromptTooLongError(
                    f"Tool definitions ({tool_definitions_tokens} tokens) with current "
                    f"request ({self._tracker.total_used} tokens) exceed prompt budget "
                    f"({self._tracker.prompt_budget} tokens)"
                )
            raise PromptTooLongError(
                f"Prompt ({self._tracker.total_used} tokens) exceeds "
                f"budget ({self._tracker.prompt_budget} tokens)"
            )

        system_prompt = GeneratePrompt(
            query=query,
            rag_context=[chunk.text for chunk in rag_chunks],
            history=history,
            system_instruction=self._system_prompt,
            tool_call=self._tool_calling_enabled,
            mode=self._mode,
            cluster_version=self._cluster_version,
            openshift_docs_tool_guidance=self._openshift_docs_tool_prompt_guidance,
            byok_active=self._byok_active,
        ).generate_system_prompt(self.model)
        scratch_dir = config.executor_scratch_dir
        with ExitStack() as workspace_stack:
            workspace = "."
            if scratch_dir is not None:
                workspace = workspace_stack.enter_context(
                    TemporaryDirectory(prefix="query-", dir=scratch_dir)
                )
            usage = InvocationUsage(route_model=self.model)
            options = ProviderQueryOptions(
                usage=usage,
                system_prompt=system_prompt,
                prompt=query,
                history=tuple(
                    (human.content, assistant.content)
                    for human, assistant in zip(history[::2], history[1::2])
                    if isinstance(human, HumanMessage)
                    and isinstance(assistant, AIMessage)
                    and isinstance(human.content, str)
                    and isinstance(assistant.content, str)
                ),
                cwd=workspace,
                owner_id=user_id,
                max_turns=self._get_max_iterations(),
                reasoning_config=self.model_config.parameters.reasoning_config,
                tools=all_mcp_tools,
                trusted_mcp_tools=trusted_names,
                tool_output_inspection_enabled=(
                    config.ols_config.guardrails.tool_result_inspection.enabled
                ),
            )
            try:
                async with aclosing(
                    stream_agent(
                        executor=config.get_agent_executor(self._route),
                        request=options,
                        rag_chunks=rag_chunks,
                        truncated=truncated,
                        streaming=self.streaming,
                    )
                ) as events:
                    async for event in events:
                        yield event
            finally:
                input_tokens, output_tokens = usage.input_tokens, usage.output_tokens
                if input_tokens or output_tokens:
                    # Metrics route authentication is bound after config is loaded.
                    # pylint: disable-next=import-outside-toplevel
                    from ols.app import metrics

                    metrics.llm_token_sent_total.labels(
                        provider=self.provider, model=self.model
                    ).inc(input_tokens)
                    metrics.llm_token_received_total.labels(
                        provider=self.provider, model=self.model
                    ).inc(output_tokens)
                    if user_id:
                        consume_tokens(
                            quota_limiters=config.quota_limiters,
                            token_usage_history=config.token_usage_history,
                            user_id=user_id,
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            provider=self.provider,
                            model=self.model,
                        )

    def _get_max_iterations(self) -> int:
        """Return configured max rounds for tool-calling loop.

        The result is the greater of the explicit ``max_iterations`` config
        value and the mode-specific default.  This ensures the config can raise
        the cap but never lower it below the mode's built-in minimum.  When the
        config value is None (not set in YAML), the mode default is used as-is.
        """
        mode_default = constants.MAX_ITERATIONS_BY_MODE.get(
            self._mode, constants.DEFAULT_MAX_ITERATIONS
        )
        explicit = config.ols_config.max_iterations
        if explicit is not None:
            return max(explicit, mode_default)
        return mode_default

    def create_response(
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        skip_user_id_check: bool = False,
    ) -> SummarizerResponse:
        """Create a synchronous response for the given query.

        This method wraps the asynchronous generate_response method to provide
        a synchronous interface.

        Args:
            query: The query to be answered
            rag_retriever: Retriever for RAG context
            user_id: User ID for retrieving conversation history
            conversation_id: Conversation ID for retrieving history
            skip_user_id_check: Whether to skip user ID validation

        Returns:
            A SummarizerResponse object containing the complete response
        """

        async def drain_generate_response() -> SummarizerResponse:
            """Inner async function to collect all response chunks."""
            chunks = []
            response_end: dict[str, Any] = {}
            tool_calls = []
            tool_results = []
            async for chunk in self.generate_response(
                query, rag_retriever, user_id, conversation_id, skip_user_id_check
            ):
                match chunk.type:
                    case StreamChunkType.END:
                        response_end = chunk.data
                    case StreamChunkType.TOOL_CALL:
                        tool_calls.append(chunk.data)
                    case StreamChunkType.TOOL_RESULT:
                        tool_results.append(chunk.data)
                    case StreamChunkType.SKILL_SELECTED:
                        continue
                    case StreamChunkType.REASONING:
                        pass
                    case StreamChunkType.TEXT:
                        chunks.append(chunk.text)
                    case (
                        StreamChunkType.HISTORY_COMPRESSION_START
                        | StreamChunkType.HISTORY_COMPRESSION_END
                    ):
                        continue
                    case _:
                        msg = f"Unknown chunk type: {chunk.type}"
                        logger.warning(msg)
                        raise ValueError(msg)

            return SummarizerResponse(
                response="".join(chunks),
                rag_chunks=response_end.get("rag_chunks", []),
                history_truncated=response_end.get("truncated", False),
                token_counter=response_end.get("token_counter", None),
                tool_calls=tool_calls,
                tool_results=tool_results,
                compacted_history=response_end.get("compacted_history"),
            )

        return run_async_safely(drain_generate_response())
