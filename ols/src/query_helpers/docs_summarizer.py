"""Documentation summarizer with tool-calling support."""

import asyncio
import logging
from contextlib import ExitStack, aclosing, asynccontextmanager, nullcontext
from tempfile import TemporaryDirectory
from typing import AsyncGenerator, Optional

from langchain_core.tools.structured import StructuredTool
from lightspeed_agent_core.execution_types import (
    ProviderEvent,
    ProviderQueryOptions,
    RagChunk,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.providers.token_usage import InvocationUsage
from lightspeed_agent_core.telemetry.tracing import (
    observe_invocation,
    record_invocation_usage,
)
from llama_index.core.retrievers import BaseRetriever
from opentelemetry import context as otel_context
from opentelemetry.trace import StatusCode

from ols import config, constants
from ols.app.models.models import (
    StreamedChunk,
    SummarizerResponse,
    TokenCounter,
)
from ols.src.auth.k8s import CLUSTER_VERSION_UNAVAILABLE, K8sClientSingleton
from ols.src.prompts.prompt_generator import GeneratePrompt, format_retrieved_chunk
from ols.src.query_helpers.agent_stream import (
    result_rag_chunks,
    stream_agent,
    tool_call_data,
    tool_result_data,
)
from ols.src.query_helpers.query_helper import QueryHelper
from ols.src.quota.quota_limiter import consume_tokens
from ols.src.tools.rhokp import (
    get_openshift_docs_tool,
    initialize_rhokp_mcp,
)
from ols.utils.audit_logger import AuditContext
from ols.utils.mcp_utils import ClientHeaders, build_mcp_config, get_mcp_tools

logger = logging.getLogger(__name__)


class DocsSummarizer(QueryHelper):
    """A class for summarizing documentation context."""

    def __init__(
        self,
        *args: object,
        user_token: Optional[str] = None,
        client_headers: ClientHeaders | None = None,
        audit_ctx: Optional[AuditContext] = None,
        **kwargs: object,
    ) -> None:
        """Initialize the DocsSummarizer.

        Args:
            user_token: Optional user authentication token for tool access
            client_headers: Optional client-provided MCP headers for authentication
            audit_ctx: Audit context for structured event logging
            *args: Additional positional arguments passed to the parent class
            **kwargs: Additional keyword arguments passed to the parent class
        """
        super().__init__(*args, **kwargs)
        self._audit_ctx = audit_ctx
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
        """Retrieve and rank RAG context; Base fits it into the prompt."""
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

                rag_chunks = []
                for node in retrieved_nodes:
                    if (
                        node.get_score(raise_error=False)
                        < constants.RAG_SIMILARITY_CUTOFF
                    ):
                        break
                    rag_chunks.append(
                        RagChunk(
                            text=format_retrieved_chunk(node.get_text()),
                            doc_url=node.metadata.get("docs_url", "unknown"),
                            doc_title=node.metadata.get("title", "unknown"),
                        )
                    )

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

    @asynccontextmanager
    async def _prepare_request(
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        skip_user_id_check: bool = False,
    ) -> AsyncGenerator[ProviderQueryOptions, None]:
        """Prepare an executor request and keep its workspace alive during execution."""
        rag_chunks = await self._prepare_prompt_context(query, rag_retriever)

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
            history = [
                (entry.query.content.strip(), entry.response.content.strip())
                for entry in entries or []
                if entry.response is not None
                and isinstance(entry.query.content, str)
                and isinstance(entry.response.content, str)
            ]

            if self._audit_ctx and span:
                self._audit_ctx.logger.history_retrieved(
                    turn_count=len(entries or []),
                    compressed=False,
                    truncated=False,
                )

        all_mcp_tools, trusted_names = await self._resolve_tools_for_request(query)
        system_prompt = GeneratePrompt(
            query=query,
            system_instruction=self._system_prompt,
            tool_call=self._tool_calling_enabled,
            mode=self._mode,
            cluster_version=self._cluster_version,
            openshift_docs_tool_guidance=self._openshift_docs_tool_prompt_guidance,
            byok_active=self._byok_active,
        ).generate_system_prompt(
            self.model, has_history=bool(history), has_rag=bool(rag_chunks)
        )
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
                history=history,
                rag=rag_chunks,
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
                yield options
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

    async def generate_response(
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        skip_user_id_check: bool = False,
    ) -> AsyncGenerator[StreamedChunk, None]:
        """Generate response chunks for the given query."""
        async with self._prepare_request(
            query, rag_retriever, user_id, conversation_id, skip_user_id_check
        ) as options:
            async with aclosing(
                stream_agent(
                    executor=config.get_agent_executor(self._route),
                    request=options,
                    model=config.get_resolved_model(self._route),
                    conversation_id=conversation_id,
                )
            ) as events:
                async for event in events:
                    yield event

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
        """Execute a Base batch query from the synchronous HTTP handler."""
        return asyncio.run(
            self._batch_response(
                query, rag_retriever, user_id, conversation_id, skip_user_id_check
            )
        )

    async def _batch_response(
        self,
        query: str,
        rag_retriever: Optional[BaseRetriever],
        user_id: Optional[str],
        conversation_id: Optional[str],
        skip_user_id_check: bool,
    ) -> SummarizerResponse:
        tool_events: list[ToolCallEvent | ToolResultEvent] = []

        def collect_tool_event(event: ProviderEvent) -> None:
            if isinstance(event, (ToolCallEvent, ToolResultEvent)):
                tool_events.append(event)

        async with self._prepare_request(
            query, rag_retriever, user_id, conversation_id, skip_user_id_check
        ) as options:
            executor = config.get_agent_executor(self._route)
            with observe_invocation(
                config.get_resolved_model(self._route),
                correlation=(
                    {"gen_ai.conversation.id": conversation_id}
                    if conversation_id
                    else None
                ),
            ) as (span, context):
                token = otel_context.attach(context)
                try:
                    result = await executor.batch_query(
                        request=options, on_event=collect_tool_event
                    )
                except Exception as exc:
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_status(StatusCode.ERROR)
                    raise
                finally:
                    otel_context.detach(token)
                record_invocation_usage(
                    span,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    reasoning_tokens=result.reasoning_tokens,
                )
            tool_names: dict[str, str] = {}
            tool_calls = []
            tool_results = []
            for event in tool_events:
                if isinstance(event, ToolCallEvent):
                    tool_calls.append(tool_call_data(event, tool_names))
                else:
                    tool_results.append(tool_result_data(event, tool_names))

            return SummarizerResponse(
                response=result.text,
                rag_chunks=result_rag_chunks(result),
                history_truncated=result.truncated_history is not None,
                token_counter=TokenCounter(
                    input_tokens=result.input_tokens or 0,
                    output_tokens=result.output_tokens or 0,
                    reasoning_tokens=result.reasoning_tokens or 0,
                ),
                tool_calls=tool_calls,
                tool_results=tool_results,
                compacted_history=result.compacted_history,
            )
