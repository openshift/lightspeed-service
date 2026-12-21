"""Unit tests for DocsSummarizer PR2 class."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.globals import get_debug, set_debug
from langchain_core.messages import AIMessage, HumanMessage
from lightspeed_agent_core.execution_types import RagChunk, ResultEvent
from lightspeed_agent_core.telemetry import tracing
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ols import config
from ols.app.models.config import (
    LoggingConfig,
    MCPServerConfig,
    OpenShiftDocsMCPSettings,
)
from ols.app.models.models import CacheEntry
from ols.constants import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_ITERATIONS_TROUBLESHOOTING,
    QueryMode,
)

# needs to be setup before importing docs_summarizer
config.ols_config.authentication_config.module = "k8s"

from ols.src.query_helpers.docs_summarizer import (  # noqa: E402
    DocsSummarizer,
    QueryHelper,
)
from ols.utils.logging_configurator import configure_logging  # noqa: E402
from ols.utils.mcp_utils import build_mcp_config, gather_mcp_tools  # noqa: E402
from tests.mock_classes.mock_retrievers import MockRetriever  # noqa: E402
from tests.mock_classes.mock_tools import mock_tools_map  # noqa: E402


@pytest.fixture(scope="function", autouse=True)
def _setup():
    """Set up config for tests."""
    config.reload_from_yaml_file("tests/config/valid_config_without_mcp.yaml")


def test_is_query_helper_subclass():
    """Test that DocsSummarizer is a subclass of QueryHelper."""
    assert issubclass(DocsSummarizer, QueryHelper)


def test_if_system_prompt_was_updated():
    """Test if system prompt was overridden from the configuration."""
    summarizer = DocsSummarizer()
    assert summarizer._system_prompt == config.ols_config.system_prompt


def test_tool_calling_enabled_when_docs_mcp_configured_without_generic_mcp():
    """Enable tool loop when the dedicated docs MCP is configured."""
    settings = OpenShiftDocsMCPSettings(
        url="https://lightspeed-rhokp.test.svc:8443/mcp"
    )
    with patch.object(config.ols_config, "openshift_docs_mcp", settings):
        summarizer = DocsSummarizer()
    assert summarizer._tool_calling_enabled is True


def test_tool_calling_disabled_without_mcp_and_without_docs_mcp():
    """Tool calling stays off when neither generic nor docs MCP is configured."""
    summarizer = DocsSummarizer()
    assert summarizer._tool_calling_enabled is False


def test_debug_app_logging_does_not_enable_global_langchain_prompt_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not dump classifier prompts through LangChain's global DEBUG callbacks."""
    set_debug(False)
    monkeypatch.setattr(
        config.ols_config.logging_config, "app_log_level", logging.DEBUG
    )
    try:
        DocsSummarizer()
        assert get_debug() is False
    finally:
        set_debug(False)


def test_tool_result_inspection_logging(caplog):
    """Log the effective tool-result inspection and tool-calling state."""
    caplog.set_level(logging.INFO)

    with patch.object(
        config.ols_config.guardrails.tool_result_inspection,
        "enabled",
        True,
    ):
        DocsSummarizer()

    assert (
        "Tool-result inspection enabled=True, tool_calling_enabled=False" in caplog.text
    )


def test_byok_active_true_when_reference_content_configured():
    """Verify _byok_active is True when BYOK indexes are configured."""
    summarizer = DocsSummarizer()
    assert summarizer._byok_active


def test_byok_active_false_when_no_reference_content():
    """Verify _byok_active is False when no BYOK indexes are configured."""
    original = config.config.ols_config.reference_content
    try:
        config.config.ols_config.reference_content = None
        summarizer = DocsSummarizer()
        assert not summarizer._byok_active
    finally:
        config.config.ols_config.reference_content = original


def test_summarize_retrieval_logging(caplog):
    """Basic test to ensure retrieval details are visible in logs."""
    logging_config = LoggingConfig(app_log_level="debug")
    configure_logging(logging_config)
    logger = logging.getLogger("ols")
    logger.handlers = [caplog.handler]

    summarizer = DocsSummarizer()
    question = "What's the ultimate question with answer 42?"
    rag_chunks = asyncio.run(
        summarizer._prepare_prompt_context(question, MockRetriever())
    )
    assert len(rag_chunks) == 1
    assert "Retrieved 1 document nodes for RAG context" in caplog.text


@pytest.mark.asyncio
async def test_resolve_tools_appends_docs_mcp_tool_without_generic_tools():
    """Append the dedicated docs tool when generic MCP returns no tools."""
    settings = OpenShiftDocsMCPSettings(
        url="https://lightspeed-rhokp.test.svc:8443/mcp"
    )
    docs_tool = MagicMock()
    with (
        patch.object(config.ols_config, "openshift_docs_mcp", settings),
        patch(
            "ols.src.query_helpers.docs_summarizer.initialize_rhokp_mcp",
            new_callable=AsyncMock,
        ) as m_init,
        patch(
            "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
            new_callable=AsyncMock,
            return_value=[],
        ) as m_get,
        patch(
            "ols.src.query_helpers.docs_summarizer.get_openshift_docs_tool",
            return_value=docs_tool,
        ) as m_get_docs_tool,
    ):
        summarizer = DocsSummarizer()
        tools, trusted_names = await summarizer._resolve_tools_for_request("query")

    assert tools == [docs_tool]
    assert trusted_names == [docs_tool.name]
    m_init.assert_awaited_once_with(settings)
    m_get.assert_awaited_once()
    m_get_docs_tool.assert_called_once_with(settings)


@pytest.mark.asyncio
async def test_resolve_tools_reserves_search_for_docs_mcp():
    """Keep RHOKP search when a generic MCP server also exposes ``search``."""
    settings = OpenShiftDocsMCPSettings(
        url="https://lightspeed-rhokp.test.svc:8443/mcp"
    )
    generic_search = MagicMock(name="search")
    generic_search.name = "search"
    other_tool = MagicMock(name="get_pods")
    other_tool.name = "get_pods"
    docs_tool = MagicMock(name="search")
    docs_tool.name = "search"
    with (
        patch.object(config.ols_config, "openshift_docs_mcp", settings),
        patch(
            "ols.src.query_helpers.docs_summarizer.initialize_rhokp_mcp",
            new_callable=AsyncMock,
        ) as m_init,
        patch(
            "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
            new_callable=AsyncMock,
            return_value=[generic_search, other_tool],
        ),
        patch(
            "ols.src.query_helpers.docs_summarizer.get_openshift_docs_tool",
            return_value=docs_tool,
        ),
    ):
        summarizer = DocsSummarizer()
        tools, trusted_names = await summarizer._resolve_tools_for_request("query")

    assert tools == [other_tool, docs_tool]
    assert trusted_names == [docs_tool.name]
    m_init.assert_awaited_once_with(settings)


@pytest.mark.asyncio
async def test_gather_mcp_tools_failure_isolation(caplog):
    """Test gather_mcp_tools isolates failures from individual MCP servers."""
    caplog.set_level(10)
    mcp_servers = {
        "working_server": {
            "transport": "streamable_http",
            "url": "http://working-server:8080/mcp",
        },
        "broken_server": {
            "transport": "streamable_http",
            "url": "http://non-exist:8888/mcp",
        },
    }

    async def mock_get_tools(server_name=None):
        if server_name == "working_server":
            return mock_tools_map
        raise ConnectionError("Failed to connect to http://non-exist:8888/mcp")

    with patch("ols.utils.mcp_utils.MultiServerMCPClient") as mock_client_cls:
        mock_client_instance = AsyncMock()
        mock_client_instance.get_tools.side_effect = mock_get_tools
        mock_client_cls.return_value = mock_client_instance

        tools = await gather_mcp_tools(mcp_servers)
        assert len(tools) == 1
        assert tools[0].name == "get_namespaces_mock"
        assert "Loaded 1 tools from MCP server 'working_server'" in caplog.text
        assert "Failed to get tools from MCP server 'broken_server'" in caplog.text


def test_build_mcp_config_transport_is_streamable_http():
    """Test build_mcp_config sets transport to streamable_http for all servers."""
    server1 = MCPServerConfig(name="server1", url="http://server1:8080/mcp")
    server1._resolved_headers = {}
    server2 = MCPServerConfig(name="server2", url="http://server2:9090/mcp", timeout=30)
    server2._resolved_headers = {}

    mcp_config = build_mcp_config([server1, server2], None, None)

    assert mcp_config["server1"]["transport"] == "streamable_http"
    assert mcp_config["server2"]["transport"] == "streamable_http"


def test_get_max_iterations_ask_mode_no_override():
    """Test _get_max_iterations returns ASK default when config has no override."""
    config.ols_config.max_iterations = None
    summarizer = DocsSummarizer(mode=QueryMode.ASK)
    assert summarizer._get_max_iterations() == DEFAULT_MAX_ITERATIONS


def test_get_max_iterations_troubleshooting_mode_no_override():
    """Test _get_max_iterations returns TROUBLESHOOTING default when config has no override."""
    config.ols_config.max_iterations = None
    summarizer = DocsSummarizer(mode=QueryMode.TROUBLESHOOTING)
    assert summarizer._get_max_iterations() == DEFAULT_MAX_ITERATIONS_TROUBLESHOOTING


def test_get_max_iterations_config_override_above_default():
    """Test _get_max_iterations uses config value when it exceeds the mode default."""
    config.ols_config.max_iterations = 40
    try:
        for mode in (QueryMode.ASK, QueryMode.TROUBLESHOOTING):
            summarizer = DocsSummarizer(mode=mode)
            assert summarizer._get_max_iterations() == 40
    finally:
        config.ols_config.max_iterations = None


def test_get_max_iterations_config_override_below_default():
    """Test _get_max_iterations uses mode default when it exceeds the config value."""
    config.ols_config.max_iterations = 10
    try:
        summarizer = DocsSummarizer(mode=QueryMode.ASK)
        assert summarizer._get_max_iterations() == DEFAULT_MAX_ITERATIONS

        summarizer = DocsSummarizer(mode=QueryMode.TROUBLESHOOTING)
        assert (
            summarizer._get_max_iterations() == DEFAULT_MAX_ITERATIONS_TROUBLESHOOTING
        )
    finally:
        config.ols_config.max_iterations = None


def test_batch_request_keeps_cached_history_separate(monkeypatch):
    """Send prior turns separately and carry changed history back to the endpoint."""
    summarizer = DocsSummarizer()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    monkeypatch.setattr(tracing, "get_tracer", lambda: tracer)

    async def complete(**_kwargs: object) -> ResultEvent:
        with tracer.start_as_current_span("chat"):
            return ResultEvent(
                text="answer",
                input_tokens=8,
                compacted_history=[("summary", "")],
                used_rag=[RagChunk("trimmed text", "https://example.com/used", "Used")],
            )

    batch_query = AsyncMock(side_effect=complete)
    monkeypatch.setattr(
        config,
        "agent_executors",
        {(summarizer.provider, summarizer.model): MagicMock(batch_query=batch_query)},
    )
    with (
        patch.object(
            config.conversation_cache,
            "get",
            return_value=[
                CacheEntry(
                    query=HumanMessage(content="old question"),
                    response=AIMessage(content="old answer"),
                )
            ],
        ),
        patch.object(
            summarizer,
            "_prepare_prompt_context",
            new_callable=AsyncMock,
            return_value=[RagChunk("trimmed text plus more"), RagChunk("unused text")],
        ),
    ):
        answer = summarizer.create_response(
            "current question", user_id="user", conversation_id="conversation"
        )

    request = batch_query.await_args.kwargs["request"]
    assert request.prompt == "current question"
    assert request.history == [("old question", "old answer")]
    assert "old question" not in request.system_prompt
    assert answer.response == "answer"
    assert answer.compacted_history == [("summary", "")]
    assert [chunk.text for chunk in request.rag] == [
        "trimmed text plus more",
        "unused text",
    ]
    assert "trimmed text" not in request.system_prompt
    assert [chunk.text for chunk in answer.rag_chunks] == ["trimmed text"]
    child, invocation = exporter.get_finished_spans()
    assert child.parent == invocation.context
    assert invocation.name == "invoke_agent"
    assert invocation.attributes == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": summarizer.model,
        "gen_ai.conversation.id": "conversation",
        "gen_ai.usage.input_tokens": 8,
    }


@pytest.mark.parametrize(
    "reasoning", [None, {}, {"thinking_enabled": False, "extra": {"value": 0}}]
)
def test_query_forwards_reasoning_config_unchanged(monkeypatch, reasoning):
    """Base, not Service, interprets the per-model reasoning dictionary."""
    summarizer = DocsSummarizer()
    monkeypatch.setattr(summarizer.provider_config, "type", "google_vertex_anthropic")
    monkeypatch.setattr(
        summarizer.model_config.parameters, "reasoning_config", reasoning
    )
    batch_query = AsyncMock(return_value=ResultEvent(text="answer"))
    monkeypatch.setattr(
        config,
        "agent_executors",
        {summarizer._route: MagicMock(batch_query=batch_query)},
    )
    summarizer.create_response("question")
    assert batch_query.await_args.kwargs["request"].reasoning_config == reasoning
