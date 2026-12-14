"""RHOKP MCP client for OpenShift documentation search."""

import asyncio
import logging
import os

from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from lightspeed_agent_core.providers.rhokp_mcp import (
    get_openshift_docs_tool as wrap_rhokp_search,
)

from ols import constants
from ols.app.models.config import OpenShiftDocsMCPSettings

logger = logging.getLogger(__name__)


_ROSA_PRODUCT_ENV = "OLS_ROSA_PRODUCT"
_CLUSTER_VERSION_ENV = "OCP_CLUSTER_VERSION"
_RHOKP_TOOL_NAME = "search"
_RHOKP_READINESS_RETRIES = 36
_RHOKP_READINESS_BACKOFF_S = 5
_RHOKP_HTTP_TIMEOUT_S = 60.0
_RHOKP_SEARCH_TOOLS: dict[str, BaseTool] = {}


async def _get_rhokp_search_tool(client: MultiServerMCPClient) -> BaseTool:
    """Retry tool discovery until RHOKP MCP exposes its search tool."""
    last_error: Exception | None = None
    for attempt in range(1, _RHOKP_READINESS_RETRIES + 1):
        try:
            tools = await client.get_tools(server_name="rhokp")
            search_tool = next(
                (tool for tool in tools if tool.name == _RHOKP_TOOL_NAME), None
            )
            if search_tool is None:
                raise RuntimeError("RHOKP MCP search tool is unavailable")
            return search_tool
        except Exception as error:
            last_error = error
            logger.warning(
                "RHOKP MCP not ready (attempt %d/%d): %s",
                attempt,
                _RHOKP_READINESS_RETRIES,
                error,
            )
            if attempt < _RHOKP_READINESS_RETRIES:
                await asyncio.sleep(_RHOKP_READINESS_BACKOFF_S)

    raise RuntimeError(
        f"RHOKP MCP search tool unavailable after {_RHOKP_READINESS_RETRIES} attempts"
    ) from last_error


async def initialize_rhokp_mcp(settings: OpenShiftDocsMCPSettings) -> None:
    """Wait for RHOKP MCP during service startup and cache its search tool."""
    url = str(settings.url)
    if url in _RHOKP_SEARCH_TOOLS:
        return

    client = MultiServerMCPClient(
        {
            "rhokp": {
                "transport": "streamable_http",
                "url": url,
                "timeout": _RHOKP_HTTP_TIMEOUT_S,
            }
        }
    )
    _RHOKP_SEARCH_TOOLS[url] = await _get_rhokp_search_tool(client)
    logger.info("RHOKP MCP search tool is ready")


def get_openshift_docs_tool(settings: OpenShiftDocsMCPSettings) -> StructuredTool:
    """Wrap the admitted RHOKP tool with Base and retain OLS metadata."""
    tool = wrap_rhokp_search(
        search_tool=_RHOKP_SEARCH_TOOLS[str(settings.url)],
        cluster_version=os.environ.get(_CLUSTER_VERSION_ENV, ""),
        rosa_product=os.environ.get(_ROSA_PRODUCT_ENV, "").strip(),
        max_results=settings.max_results,
    )
    tool.metadata = {
        **(tool.metadata or {}),
        constants.OLS_INTERNAL_TOOL_METADATA_KEY: constants.OPENSHIFT_DOCS_TOOL_NAME,
        "tools_token_budget": 0,
        "annotations": {"readOnlyHint": True},
    }
    return tool
