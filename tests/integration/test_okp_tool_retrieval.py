"""Verify wrapped RHOKP citations at the JSON and SSE boundaries."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from lightspeed_agent_core.execution_types import ResultEvent, StreamTextEvent

from ols import config, constants
from ols.app.models.config import OpenShiftDocsMCPSettings
from ols.src.tools import rhokp


@pytest.mark.parametrize("endpoint", ["/v1/query", "/v1/streaming_query"])
@pytest.mark.parametrize("use_tool", [True, False])
def test_rhokp_citations(endpoint, use_tool, monkeypatch):
    """Only a called RHOKP tool contributes citations, and only at completion."""
    config.reload_from_yaml_file("tests/config/config_for_integration_tests.yaml")
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    url = "https://docs.redhat.com/en/documentation/openshift_container_platform/4.19/html/virtualization"
    settings = OpenShiftDocsMCPSettings(
        url="https://lightspeed-rhokp.test.svc:8443/mcp"
    )
    monkeypatch.setattr(config.ols_config, "openshift_docs_mcp", settings)
    monkeypatch.setenv("OCP_CLUSTER_VERSION", "4.19.0")
    monkeypatch.delenv("OLS_ROSA_PRODUCT", raising=False)
    remote_tool = Mock(
        ainvoke=AsyncMock(
            return_value={
                "results": [
                    {
                        "title": "OpenShift Virtualization",
                        "text": "Documentation",
                        "online_source_url": url,
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(rhokp, "_RHOKP_SEARCH_TOOLS", {str(settings.url): remote_tool})
    monkeypatch.setattr(
        "ols.src.query_helpers.docs_summarizer.initialize_rhokp_mcp", AsyncMock()
    )
    monkeypatch.setattr(
        "ols.src.query_helpers.docs_summarizer.get_mcp_tools",
        AsyncMock(return_value=[]),
    )

    async def batch_query(*, request, on_event=None):
        (tool,) = request.tools
        assert request.trusted_mcp_tools == [tool.name]
        references = ()
        if use_tool:
            output = await tool.ainvoke(
                {
                    "type": "tool_call",
                    "id": "docs",
                    "name": tool.name,
                    "args": {"query": request.prompt},
                }
            )
            references = tuple(output.artifact["referenced_documents"])
        return ResultEvent(text="answer", referenced_documents=references)

    async def streaming_query(*, request):
        result = await batch_query(request=request)
        yield StreamTextEvent(text=result.text)
        yield result

    route = (config.ols_config.default_provider, config.ols_config.default_model)
    monkeypatch.setattr(
        config,
        "agent_executors",
        {route: Mock(batch_query=batch_query, streaming_query=streaming_query)},
    )
    response = TestClient(app).post(
        endpoint,
        json={
            "query": "openshift virtualization",
            "media_type": constants.MEDIA_TYPE_JSON,
        },
    )
    assert response.status_code == 200
    if endpoint == "/v1/streaming_query":
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1]["event"] == "end"
        assert not any(event["event"] == "result" for event in events)
        references = events[-1]["data"]["referenced_documents"]
    else:
        references = response.json()["referenced_documents"]
    assert [(doc["doc_url"], doc["doc_title"]) for doc in references] == (
        [(url, "OpenShift Virtualization")] if use_tool else []
    )
    if use_tool:
        remote_tool.ainvoke.assert_awaited_once_with(
            {
                "query": "openshift virtualization",
                "products": [
                    {"product": "openshift_container_platform", "versions": ["4.19"]}
                ],
                "rows": settings.max_results,
            }
        )
    else:
        remote_tool.ainvoke.assert_not_awaited()
