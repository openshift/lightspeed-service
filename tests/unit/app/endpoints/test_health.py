"""Unit tests for health endpoints handlers."""

import concurrent.futures
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi import HTTPException
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from lightspeed_agent_core.execution_types import (
    DeepAgentsFilesystemPolicy,
    ResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.providers.model_config import ModelParameters
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute

from ols import config
from ols.app.endpoints.health import (
    index_is_ready,
    liveness_probe_get_method,
    llm_is_ready,
    readiness_probe_get_method,
)
from ols.app.models.config import InMemoryCacheConfig
from ols.app.models.models import LivenessResponse, ReadinessResponse
from ols.src.cache.in_memory_cache import InMemoryCache


def mock_cache():
    """Fixture with constructed and initialized in memory cache object."""
    mc = InMemoryCacheConfig({"max_entries": "10"})
    mc_kls = Mock(InMemoryCache)
    c = mc_kls(mc)
    c.initialize_cache(mc)
    return c


@pytest.fixture
def readiness_executor(monkeypatch):
    """Install a scripted startup executor and reset the readiness cache."""
    from ols.app.endpoints import health

    batch_query = AsyncMock(return_value=ResultEvent(text="message"))
    monkeypatch.setattr(config.ols_config, "default_provider", "test-provider")
    monkeypatch.setattr(config.ols_config, "default_model", "test-model")
    monkeypatch.setattr(
        config,
        "agent_executors",
        {("test-provider", "test-model"): Mock(batch_query=batch_query)},
    )
    monkeypatch.setattr(health, "llm_is_ready_persistent_state", False)
    monkeypatch.setattr(health, "llm_is_ready_timestamp", 0)
    return batch_query


def test_readiness_probe_uses_default_executor(readiness_executor):
    """A successful provider response makes the service ready."""
    with patch("ols.config._conversation_cache", new=mock_cache()):
        assert readiness_probe_get_method() == ReadinessResponse(
            ready=True, reason="service is ready"
        )
    assert readiness_executor.await_count == 1
    assert readiness_executor.await_args.kwargs["request"].prompt == "Hello there!"


@pytest.mark.usefixtures("readiness_executor")
def test_readiness_probe_completes_real_base_graph(monkeypatch, tmp_path):
    """A single model call still needs more than one graph step."""

    class ScriptedModel(FakeMessagesListChatModel):
        """Support Base's tool binding without calling a provider."""

        def bind_tools(self, tools, **kwargs):
            return self

    model = ScriptedModel(
        responses=[
            AIMessage(content="Hello!"),
            AIMessage(content="Unexpected second call"),
        ]
    )
    executor = AgentExecutor(
        mode="chat",
        model_route=ResolvedModelRoute(
            route="openai",
            model="test-model",
            create_model=lambda _parameters, _reasoning: model,
            model_parameters=ModelParameters(model="test-model"),
            telemetry_provider="openai",
            structured_output_method="function_calling",
        ),
        filesystem=DeepAgentsFilesystemPolicy(
            startup_input_dir=tmp_path,
            artifacts_dir=tmp_path,
            inherit_shell_env=False,
            allow_host_tools=False,
            skills_dir=Path(__file__).resolve().parents[4] / "skills",
        ),
    )
    monkeypatch.setattr(
        config, "agent_executors", {("test-provider", "test-model"): executor}
    )

    assert llm_is_ready()
    assert model.i == 1


@pytest.mark.parametrize(
    "failure", [ValueError("invalid credentials"), concurrent.futures.TimeoutError()]
)
def test_readiness_probe_provider_failure(readiness_executor, failure):
    """Provider error and deadline expiry both mark the service unready."""
    readiness_executor.side_effect = failure
    assert not llm_is_ready()


def test_readiness_probe_rejects_unexpected_result(readiness_executor):
    """An unexpected executor result cannot make readiness green."""
    readiness_executor.return_value = {"not": "a result"}
    assert not llm_is_ready()


@pytest.mark.parametrize("ttl, expected_calls", [(-1, 1), (10, 1), (1, 2)])
def test_readiness_probe_cache(readiness_executor, monkeypatch, ttl, expected_calls):
    """Reuse a successful result until the configured cache lifetime expires."""
    monkeypatch.setattr(config.ols_config, "expire_llm_is_ready_persistent_state", ttl)
    with patch("ols.app.endpoints.health.time.time", side_effect=[100, 102]):
        assert llm_is_ready()
        assert llm_is_ready()
    assert readiness_executor.await_count == expected_calls


def test_readiness_probe_get_method_index_is_ready():
    """Test the readiness_probe function when index is loaded."""
    with (
        patch("ols.config._conversation_cache", create=True, new=mock_cache()),
        patch("ols.app.endpoints.health.llm_is_ready_persistent_state", new=True),
    ):
        # simulate that the index is loaded
        config._rag_index_loader = Mock(vector_indexes=["idx"])
        config.ols_config.reference_content = Mock(indexes=["idx_cfg"])
        assert index_is_ready()
        response = readiness_probe_get_method()
        assert response == ReadinessResponse(ready=True, reason="service is ready")

        # simulate that the index is not loaded, but it shouldn't as there
        # is no reference content in config
        config._rag_index_loader = None
        config.ols_config.reference_content = None
        assert index_is_ready()
        response = readiness_probe_get_method()
        assert response == ReadinessResponse(ready=True, reason="service is ready")

        # reference_content present but no indexes — should still be ready
        config._rag_index_loader = None
        config.ols_config.reference_content = Mock(indexes=None)
        assert index_is_ready()

        config.ols_config.reference_content = Mock(indexes=[])
        assert index_is_ready()


def test_readiness_probe_get_method_index_not_ready():
    """Test the readiness_probe function when index is not loaded."""
    with patch("ols.app.endpoints.health.llm_is_ready_persistent_state", new=True):
        config._rag_index_loader = Mock(vector_indexes=None)
        config.ols_config.reference_content = Mock(indexes=["idx_cfg"])

        assert not index_is_ready()
        with pytest.raises(HTTPException, match="Service is not ready"):
            readiness_probe_get_method()


def test_readiness_probe_get_method_cache_not_ready():
    """Test the readiness_probe function when cache is not ready."""
    # simulate that the cache is not ready
    with patch("ols.config._conversation_cache", new=None) as mocked_cache:
        with pytest.raises(HTTPException, match="Service is not ready"):
            readiness_probe_get_method()

    with patch(
        "ols.config._conversation_cache", create=True, new=mock_cache()
    ) as mocked_cache:
        mocked_cache.ready.return_value = False
        with pytest.raises(HTTPException, match="Service is not ready"):
            readiness_probe_get_method()


def test_liveness_probe_get_method():
    """Test the liveness_probe function."""
    # the tested function returns constant right now
    # i.e. it does not depend on application state
    response = liveness_probe_get_method()
    assert response == LivenessResponse(alive=True)
