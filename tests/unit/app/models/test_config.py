"""Unit tests for data models."""

import copy
import errno
import logging
import os
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError

import ols.utils.tls as tls
from ols import constants
from ols.app.models.config import (
    AuthenticationConfig,
    Config,
    ConversationCacheConfig,
    DevConfig,
    InMemoryCacheConfig,
    LLMProviders,
    LoggingConfig,
    MCPServerConfig,
    MCPServers,
    ModelConfig,
    ModelParameters,
    OLSConfig,
    PostgresConfig,
    ProviderConfig,
    ProxyConfig,
    QueryFilter,
    QuotaHandlersConfig,
    ReferenceContent,
    ReferenceContentIndex,
    SkillsConfig,
    TLSConfig,
    TLSSecurityProfile,
    UserDataCollection,
)
from ols.utils.checks import InvalidConfigurationError


@pytest.fixture
def mcp_server_config_http():
    """MCP server config map fixture."""
    return {
        "name": "foo",
        "url": "http://localhost:8080",
    }


@pytest.fixture
def mcp_server_config_http_with_auth():
    """MCP server config map fixture with authorization."""
    return {
        "name": "bar",
        "url": "http://localhost:8081",
        "headers": {"Authorization": "kubernetes"},
    }


@pytest.fixture
def mcp_server_config_http_with_timeout():
    """MCP server config map fixture with timeout."""
    return {
        "name": "gru",
        "url": "http://localhost:8082",
        "timeout": 30,
    }


def test_mcp_server_config(
    mcp_server_config_http,
    mcp_server_config_http_with_auth,
    mcp_server_config_http_with_timeout,
):
    """Test the MCPServerConfig model."""
    mcp_server_config = MCPServerConfig(**mcp_server_config_http)
    assert mcp_server_config.name == "foo"
    assert mcp_server_config.url == "http://localhost:8080"

    # Mock k8s authentication for kubernetes placeholder test
    with mock.patch("ols.config") as mock_config:
        mock_auth_config = mock.Mock()
        mock_auth_config.module = "k8s"
        mock_ols_config = mock.Mock()
        mock_ols_config.authentication_config = mock_auth_config
        mock_config.ols_config = mock_ols_config

        mcp_server_config = MCPServerConfig(**mcp_server_config_http_with_auth)
        assert mcp_server_config.name == "bar"
        assert mcp_server_config.url == "http://localhost:8081"

    mcp_server_config = MCPServerConfig(**mcp_server_config_http_with_timeout)
    assert mcp_server_config.name == "gru"
    assert mcp_server_config.url == "http://localhost:8082"


def test_mcp_server_config_required_name():
    """Test the MCPServerConfig model for missing name."""
    with pytest.raises(
        ValidationError,
        match=r"(?s)name.*Field required",
    ):
        MCPServerConfig(url="http://localhost:8080")  # pyright: ignore[reportCallIssue]


def test_mcp_server_config_required_url():
    """Test the MCPServerConfig model for missing URL."""
    with pytest.raises(
        ValidationError,
        match=r"(?s)url.*Field required",
    ):
        MCPServerConfig(name="test")  # pyright: ignore[reportCallIssue]


def test_mcp_server_config_equality(mcp_server_config_http):
    """Test the MCPServerConfig model."""
    mcp_server_config_1 = MCPServerConfig(**mcp_server_config_http)
    mcp_server_config_2 = MCPServerConfig(**mcp_server_config_http)
    mcp_server_config_3 = MCPServerConfig(
        **{
            "name": "some_other_name",
            "url": "http://localhost:9090",
        }
    )

    # compare the same configurations
    assert mcp_server_config_1 == mcp_server_config_2

    # compare different configurations
    assert mcp_server_config_1 != mcp_server_config_3

    # compare with value of different type
    other_value = "foo"
    assert mcp_server_config_1 != other_value


def test_mcp_servers(
    mcp_server_config_http,
    mcp_server_config_http_with_auth,
    mcp_server_config_http_with_timeout,
):
    """Test the MCPServers model."""
    mcp_servers = MCPServers()
    assert not mcp_servers.servers

    # Mock k8s authentication for kubernetes placeholder test
    with mock.patch("ols.config") as mock_config:
        mock_auth_config = mock.Mock()
        mock_auth_config.module = "k8s"
        mock_ols_config = mock.Mock()
        mock_ols_config.authentication_config = mock_auth_config
        mock_config.ols_config = mock_ols_config

        mcp_servers = MCPServers(
            servers=[
                mcp_server_config_http,
                mcp_server_config_http_with_auth,
                mcp_server_config_http_with_timeout,
            ]
        )
    assert len(mcp_servers.servers) == 3
    assert mcp_servers.servers[0].name == "foo"
    assert mcp_servers.servers[1].name == "bar"
    assert mcp_servers.servers[2].name == "gru"


def test_mcp_servers_duplicity():
    """Test the MCPServers model."""
    mcp_server_config = MCPServerConfig(
        name="foo",
        url="http://localhost:8080",
    )

    with pytest.raises(ValidationError, match="Duplicate server name: 'foo'"):
        MCPServers(servers=[mcp_server_config, mcp_server_config])


def test_mcp_servers_invalid_input():
    """Test the MCPServers model."""
    with pytest.raises(ValidationError, match="Input should be a valid list"):
        MCPServers(servers={"name": "foo"})  # pyright: ignore[reportArgumentType]

    with pytest.raises(ValidationError, match="Input should be a valid list"):
        MCPServers(servers={})  # pyright: ignore[reportArgumentType]


def test_mcp_servers_equality(mcp_server_config_http, mcp_server_config_http_with_auth):
    """Test the MCPServers model."""
    mcp_servers_1 = MCPServers(
        servers=[
            mcp_server_config_http,
            mcp_server_config_http_with_auth,
        ]
    )
    mcp_servers_2 = MCPServers(
        servers=[
            mcp_server_config_http,
            mcp_server_config_http_with_auth,
        ]
    )
    mcp_servers_3 = MCPServers(
        servers=[
            mcp_server_config_http,
        ]
    )

    # compare the same configurations
    assert mcp_servers_1 == mcp_servers_2

    # compare different configurations
    assert mcp_servers_1 != mcp_servers_3

    # compare with value of different type
    other_value = "foo"
    assert mcp_servers_1 != other_value


def test_model_parameters():
    """Test the ModelParameters model."""
    default_params = ModelParameters()
    assert (
        default_params.max_tokens_for_response
        == constants.DEFAULT_MAX_TOKENS_FOR_RESPONSE
    )
    assert default_params.reasoning_config is None

    parameters = ModelParameters(max_tokens_for_response=10, unknown_param="hello")

    assert parameters.max_tokens_for_response == 10
    assert not hasattr(parameters, "unknown_param")

    reasoning_params = ModelParameters(
        reasoning_config={
            "effort": "high",
            "summary": "detailed",
            "verbosity": "medium",
        }
    )
    assert reasoning_params.reasoning_config == {
        "effort": "high",
        "summary": "detailed",
        "verbosity": "medium",
    }

    # max_tokens_for_response needs to be positive integer
    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        ModelParameters(max_tokens_for_response=-1)

    assert (
        ModelParameters(
            tool_budget_ratio=constants.TOOL_BUDGET_RATIO_MIN
        ).tool_budget_ratio
        == constants.TOOL_BUDGET_RATIO_MIN
    )
    assert ModelParameters(tool_budget_ratio=0.6).tool_budget_ratio == 0.6
    with pytest.raises(InvalidConfigurationError, match="tool_budget_ratio"):
        ModelParameters(tool_budget_ratio=0.0)
    with pytest.raises(InvalidConfigurationError, match="tool_budget_ratio"):
        ModelParameters(tool_budget_ratio=0.05)
    with pytest.raises(InvalidConfigurationError, match="tool_budget_ratio"):
        ModelParameters(tool_budget_ratio=0.61)


def test_model_parameters_temperature_is_optional_and_preserves_zero() -> None:
    """Preserve an explicit sampling temperature without inventing a default."""
    assert ModelParameters().temperature is None
    assert ModelParameters(temperature=0).temperature == 0.0
    assert ModelParameters(temperature=0.7).temperature == 0.7


def test_model_parameters_temperature_rejects_negative_and_nonfinite_values() -> None:
    """Reject temperatures that cannot be sent as finite sampling values."""
    for temperature in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            ModelParameters(temperature=temperature)


@pytest.mark.parametrize("temperature", [None, 0.0, 0.7])
@pytest.mark.parametrize("legacy_flag", [False, True])
def test_model_parameters_ignores_removed_temperature_supported(
    caplog, temperature, legacy_flag
) -> None:
    """Warn about the obsolete flag without changing the requested temperature."""
    parameters = ModelParameters.model_validate(
        {"temperature_supported": legacy_flag, "temperature": temperature}
    )
    assert parameters.temperature == temperature
    assert "temperature_supported" not in parameters.model_dump()
    assert (
        "Ignoring deprecated models[].parameters.temperature_supported" in caplog.text
    )


def test_model_config_preserves_configured_temperature() -> None:
    """Read temperature from a model's parameters in the provider configuration."""
    provider = ProviderConfig(
        {
            "name": "openai",
            "type": "openai",
            "models": [{"name": "gpt-6-luna", "parameters": {"temperature": 0.25}}],
        }
    )
    assert provider.models["gpt-6-luna"].parameters.temperature == 0.25


def test_config_accepts_mcp_with_minimum_tool_budget_ratio():
    """Full config load with MCP requires tool_budget_ratio within configured bounds."""
    Config(
        {
            "llm_providers": [
                {
                    "name": "p1",
                    "type": "openai",
                    "url": "http://url1",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "m1",
                            "url": "http://murl1/",
                            "credentials_path": "tests/config/secret/apitoken",
                            "parameters": {
                                "tool_budget_ratio": constants.TOOL_BUDGET_RATIO_MIN,
                                "max_tokens_for_response": 100,
                            },
                        }
                    ],
                }
            ],
            "ols_config": {
                "default_provider": "p1",
                "default_model": "m1",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {"max_entries": 100},
                },
            },
            "mcp_servers": [{"name": "foo", "url": "http://localhost:8080/mcp"}],
        }
    )


def test_model_config():
    """Test the ModelConfig model."""
    assert ModelConfig(name="test_name").name == "test_name"


@pytest.mark.parametrize("options", [{"use_responses_api": False}, "invalid"])
def test_model_config_ignores_legacy_options(options, caplog):
    """Base chooses the API; legacy model options are not validated or stored."""
    model = ModelConfig(name="test_name", options=options)
    assert model.model_dump() == ModelConfig(name="test_name").model_dump()
    assert "Ignoring deprecated models[].options" in caplog.text


def test_model_config_ignores_legacy_routing_fields(tmp_path, caplog):
    """Legacy model URLs and secret paths cannot affect config loading."""
    missing = str(tmp_path / "missing-secret")
    model = ModelConfig(name="test_name", url="not-a-url", credentials_path=missing)
    assert model.model_dump() == ModelConfig(name="test_name").model_dump()
    assert "models[].url" in caplog.text
    assert "models[].credentials_path" in caplog.text
    assert missing not in caplog.text
    assert "not-a-url" not in caplog.text


def test_model_config_equality():
    """Test the ModelConfig equality check."""
    model_config_1 = ModelConfig(name="a")
    model_config_2 = ModelConfig(name="a")

    # compare the same model configs
    assert model_config_1 == model_config_2

    # compare different model configs
    model_config_2.name = "some non-default name"
    assert model_config_1 != model_config_2

    # compare with value of different type
    other_value = "foo"
    assert model_config_1 != other_value


def test_model_config_validation_empty_model():
    """Test the ModelConfig model validation when model is empty."""
    with pytest.raises(InvalidConfigurationError, match="model name is missing"):
        ModelConfig()


def test_model_config_higher_response_token():
    """Context window must exceed max_tokens_for_response plus tool budget (zero without MCP)."""
    with pytest.raises(
        InvalidConfigurationError,
        match=(
            r"Model 'm1': context window size 2 must be greater than "
            r"max_tokens_for_response \(2\) \+ tool budget \(0\)"
        ),
    ):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "p1",
                        "type": "openai",
                        "url": "http://url1",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "m1",
                                "url": "http://murl1/",
                                "credentials_path": "tests/config/secret/apitoken",
                                "context_window_size": 2,
                                "parameters": {"max_tokens_for_response": 2},
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "default_provider": "p1",
                    "default_model": "m1",
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {"max_entries": 100},
                    },
                },
            }
        )


def test_provider_config():
    """Test the ProviderConfig model."""
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "openai",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    assert provider_config.name == "test_name"
    assert provider_config.type == "openai"
    assert provider_config.url == "test_url"
    assert provider_config.credentials == "secret_key"
    assert provider_config.project_id == "test_project_id"
    assert len(provider_config.models) == 1
    assert provider_config.models["test_model_name"].name == "test_model_name"
    assert (
        provider_config.models["test_model_name"].context_window_size
        == constants.DEFAULT_CONTEXT_WINDOW_SIZE
    )
    assert (
        provider_config.models["test_model_name"].parameters.max_tokens_for_response
        == constants.DEFAULT_MAX_TOKENS_FOR_RESPONSE
    )
    assert provider_config.openai_config is None
    assert provider_config.azure_config is None
    assert provider_config.watsonx_config is None

    provider_config = ProviderConfig()
    assert provider_config.name is None
    assert provider_config.url is None
    assert provider_config.credentials is None
    assert provider_config.project_id is None
    assert len(provider_config.models) == 0

    assert provider_config.openai_config is None
    assert provider_config.azure_config is None
    assert provider_config.watsonx_config is None

    with pytest.raises(InvalidConfigurationError) as excinfo:
        ProviderConfig(
            {
                "name": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "models": [],
            }
        )
    assert "no models configured for provider" in str(excinfo.value)

    with pytest.raises(InvalidConfigurationError) as excinfo:
        ProviderConfig(
            {
                "name": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "models": [
                    {
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )
    assert "model name is missing" in str(excinfo.value)


def test_provider_config_improper_path_to_secret():
    """Test that exception is thrown when path to secret is wrong."""
    with pytest.raises(FileNotFoundError):
        ProviderConfig(
            {
                "name": "openai",
                "url": "test_url",
                "credentials_path": "foo",
                "models": [
                    {
                        "name": "WatsonX",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # now let's ignore LLM secrets-related errors
    ProviderConfig(
        {
            "name": "openai",
            "url": "test_url",
            "credentials_path": "foo",
            "models": [
                {
                    "name": "WatsonX",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        },
        ignore_llm_secrets=True,
    )


def test_provider_config_ignores_legacy_tls_profile(caplog):
    """Legacy provider TLS settings are not validated or reported as active."""
    data = {"name": "test", "type": "openai", "models": [{"name": "model"}]}
    provider = ProviderConfig({**data, "tlsSecurityProfile": "invalid-legacy-value"})
    assert provider.model_dump() == ProviderConfig(data).model_dump()
    assert "Ignoring deprecated llm_providers[].tlsSecurityProfile" in caplog.text
    assert "invalid-legacy-value" not in caplog.text


def test_that_url_is_required_provider_parameter():
    """Test that provider-specific URL is required attribute."""
    # provider type is set to "azure_openai"
    with pytest.raises(ValidationError, match="url"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "azure_openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deploment-name",
                "azure_openai_config": {
                    "tenant_id": "tenant-ID",
                    "client_id": "client-ID",
                    "client_secret_path": "tests/config/secret/apitoken",
                    "credentials_path": "tests/config/secret/apitoken",
                    "deployment_name": "deployment-name",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # provider type is set to "openai"
    with pytest.raises(ValidationError, match="url"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "credentials_path": "tests/config/secret/apitoken",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # provider type is set to "openai" and config missing url
    with pytest.raises(ValidationError, match="url"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "credentials_path": "tests/config/secret/apitoken",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # provider type is set to "watsonx"
    with pytest.raises(ValidationError, match="url"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "watsonx",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "watsonx_config": {
                    "credentials_path": "tests/config/secret/apitoken",
                    "project_id": "*project id*",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_that_credentials_is_required_provider_parameter():
    """Test that provider-specific credentials is required attribute for any provider but Azure."""
    # provider type is set to "openai"
    with pytest.raises(ValidationError, match="credentials"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "url": "http://localhost",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # provider type is set to "openai" and config missing credentials
    with pytest.raises(ValidationError, match="credentials"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "url": "http://localhost",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )

    # provider type is set to "watsonx"
    with pytest.raises(ValidationError, match="credentials"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "watsonx",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "watsonx_config": {
                    "project_id": "*project id*",
                    "url": "http://localhost",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_provider_config_azure_openai_specific():
    """Test if Azure OpenAI-specific config is loaded and validated."""
    # provider type is set to "azure_openai" and Azure OpenAI-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "azure_openai",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "deployment_name": "deploment-name",
            "azure_openai_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret_azure_tenant_id_client_id_client_secret",
                "deployment_name": "deployment-name",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    # Default azure api version
    assert provider_config.api_version == constants.DEFAULT_AZURE_API_VERSION

    # Azure OpenAI-specific configuration must be present
    assert provider_config.azure_config is not None
    assert str(provider_config.azure_config.url) == "http://localhost/"
    assert (
        provider_config.azure_config.tenant_id == "00000000-0000-0000-0000-000000000001"
    )
    assert (
        provider_config.azure_config.client_id == "00000000-0000-0000-0000-000000000002"
    )
    assert provider_config.azure_config.deployment_name == "deployment-name"
    assert provider_config.azure_config.client_secret == "client secret"  # noqa: S105
    assert provider_config.azure_config.api_key is None

    # configuration for other providers must not be set
    assert provider_config.openai_config is None
    assert provider_config.rhoai_vllm_config is None
    assert provider_config.rhelai_vllm_config is None
    assert provider_config.watsonx_config is None


def test_provider_config_apitoken_only():
    """Test if Azure OpenAI-specific config is loaded and validated."""
    # provider type is set to "azure_openai" and Azure OpenAI-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "azure_openai",
            "url": "test_url",
            "api_version": "2024-02-15",
            "azure_openai_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deployment-name",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                }
            ],
        }
    )
    # Azure version is set from config
    assert provider_config.api_version == "2024-02-15"

    # Azure OpenAI-specific configuration must be present
    assert provider_config.azure_config is not None
    assert str(provider_config.azure_config.url) == "http://localhost/"
    assert provider_config.azure_config.tenant_id is None
    assert provider_config.azure_config.client_id is None
    assert provider_config.azure_config.client_secret is None

    assert provider_config.azure_config.deployment_name == "deployment-name"
    assert provider_config.azure_config.api_key is not None

    # configuration for other providers must not be set
    assert provider_config.openai_config is None
    assert provider_config.rhoai_vllm_config is None
    assert provider_config.rhelai_vllm_config is None
    assert provider_config.watsonx_config is None


def test_provider_config_azure_openai_unknown_parameters():
    """Test if unknown Azure OpenAI parameters are detected."""
    # provider type is set to "azure_openai" and Azure OpenAI-specific configuration is there
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "azure_openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deploment-name",
                "azure_openai_config": {
                    "unknown_parameter": "unknown value",
                    "url": "http://localhost",
                    "tenant_id": "tenant-ID",
                    "client_id": "client-ID",
                    "client_secret_path": "tests/config/secret/apitoken",
                    "credentials_path": "tests/config/secret/apitoken",
                    "deployment_name": "deployment-name",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_provider_config_openai_specific():
    """Test if OpenAI-specific config is loaded and validated."""
    # provider type is set to "openai" and OpenAI-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "openai",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "openai_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    # OpenAI-specific configuration must be present
    assert provider_config.openai_config is not None
    assert str(provider_config.openai_config.url) == "http://localhost/"
    assert provider_config.openai_config.api_key == "secret_key"

    # configuration for other providers must not be set
    assert provider_config.rhoai_vllm_config is None
    assert provider_config.rhelai_vllm_config is None
    assert provider_config.azure_config is None
    assert provider_config.watsonx_config is None


def test_provider_config_openai_unknown_parameters():
    """Test if unknown OpenAI parameters are detected."""
    # provider type is set to "openai" and OpenAI-specific configuration is there
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deploment-name",
                "openai_config": {
                    "unknown_parameter": "unknown value",
                    "url": "http://localhost",
                    "tenant_id": "tenant-ID",
                    "client_id": "client-ID",
                    "client_secret_path": "tests/config/secret/apitoken",
                    "credentials_path": "tests/config/secret/apitoken",
                    "deployment_name": "deployment-name",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


@pytest.mark.parametrize("hot_reload", [False, True])
@pytest.mark.parametrize("specific", [False, True])
@pytest.mark.parametrize("temperature", [None, 0.0, 0.25])
def test_new_queries_refresh_executor_credentials(
    tmp_path, monkeypatch, hot_reload, specific, temperature
):
    """Rebuild only opted-in executors, keeping the pending-response stores shared."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel

    from ols.src.llms import agent_executors  # pylint: disable=import-outside-toplevel

    generic = tmp_path / "generic"
    generic.write_text("generic-before", encoding="utf-8")
    override = tmp_path / "override"
    override.write_text("specific-before", encoding="utf-8")
    data = {
        "name": "provider",
        "type": "openai",
        "credentials_path": str(generic),
        "models": [{"name": "model"}],
    }
    if temperature is not None:
        data["models"][0]["parameters"] = {"temperature": temperature}
    if specific:
        data["openai_config"] = {
            "url": "https://api.openai.com/v1",
            "credentials_path": str(override),
        }
    provider = ProviderConfig(data, credential_hot_reload=hot_reload)
    monkeypatch.setattr(
        type(agent_executors.config),
        "llm_config",
        property(lambda _config: SimpleNamespace(providers={"provider": provider})),
    )
    monkeypatch.setattr(agent_executors, "AgentExecutor", SimpleNamespace)
    monkeypatch.setattr(agent_executors.config, "agent_executor_factories", {})
    executors = agent_executors.initialize_agent_executors()
    monkeypatch.setattr(agent_executors.config, "agent_executors", executors)
    route = ("provider", "model")
    first = agent_executors.config.get_agent_executor(route)
    generic.write_text("generic-after", encoding="utf-8")
    override.write_text("specific-after", encoding="utf-8")
    second = agent_executors.config.get_agent_executor(route)
    reply_executor = next(iter(executors.values()))
    prefix = "specific" if specific else "generic"
    assert (
        first.model_family.temperature == second.model_family.temperature == temperature
    )
    assert first.model_family.api_key == f"{prefix}-before"
    assert (
        second.model_family.api_key == f"{prefix}-{'after' if hot_reload else 'before'}"
    )
    assert (second is not first) == hot_reload
    assert (
        second.approval_store is first.approval_store is reply_executor.approval_store
    )
    assert (
        second.continuation_store
        is first.continuation_store
        is reply_executor.continuation_store
    )

    generic.unlink()
    override.unlink()
    after_read_failure = agent_executors.config.get_agent_executor(route)
    assert after_read_failure.model_family.api_key == second.model_family.api_key


def test_azure_hot_reload_keeps_latest_api_key(tmp_path):
    """A read failure after rotation must not restore the startup key."""
    secret = tmp_path / "key"
    secret.write_text("before", encoding="utf-8")
    provider = ProviderConfig(
        {
            "name": "azure",
            "type": "azure_openai",
            "azure_openai_config": {
                "url": "https://azure.example",
                "deployment_name": "model",
                "credentials_path": str(secret),
            },
            "models": [{"name": "model"}],
        },
        credential_hot_reload=True,
    )
    secret.write_text("after", encoding="utf-8")
    assert provider.get_azure_config().api_key == "after"
    secret.unlink()
    assert provider.get_azure_config().api_key == "after"


def test_azure_hot_reload_keeps_complete_entra_generation(tmp_path):
    """Use the last complete Entra credentials if any rotated file is missing."""
    fields = ("tenant_id", "client_id", "client_secret")
    for generation in ("before", "after"):
        folder = tmp_path / generation
        folder.mkdir()
        for field in fields:
            if generation == "before" or field != "client_secret":
                (folder / field).write_text(f"{generation}-{field}", encoding="utf-8")
    mount = tmp_path / "..data"
    mount.symlink_to("before", target_is_directory=True)
    for field in fields:
        (tmp_path / field).symlink_to(f"..data/{field}")
    provider = ProviderConfig(
        {
            "name": "azure",
            "type": "azure_openai",
            "azure_openai_config": {
                "url": "https://azure.example",
                "deployment_name": "model",
                "credentials_path": str(tmp_path),
            },
            "models": [{"name": "model"}],
        },
        credential_hot_reload=True,
    )
    next_mount = tmp_path / "..data-next"
    next_mount.symlink_to("after", target_is_directory=True)
    next_mount.replace(mount)
    azure = provider.get_azure_config()
    assert tuple(getattr(azure, field) for field in fields) == tuple(
        f"before-{field}" for field in fields
    )
    (tmp_path / "after" / "client_secret").write_text(
        "after-client_secret", encoding="utf-8"
    )
    azure = provider.get_azure_config()
    assert tuple(getattr(azure, field) for field in fields) == tuple(
        f"after-{field}" for field in fields
    )


@pytest.mark.parametrize("provider_type", ["rhoai_vllm", "rhelai_vllm", "openai"])
@pytest.mark.parametrize(
    "url", [None, "https://api.openai.com/v1", "https://vllm.example/v1"]
)
def test_openai_family_requires_explicit_vllm_endpoint(provider_type, url):
    """Only an actual OpenAI provider may use the public OpenAI default."""
    from ols.src.llms.agent_executors import (
        _openai_family,
    )  # pylint: disable=import-outside-toplevel

    provider = ProviderConfig(
        {
            "name": "test-provider",
            "type": provider_type,
            "url": url,
            "credentials_path": "tests/config/secret/apitoken",
            "models": [{"name": "test-model"}],
        }
    )
    if provider_type != "openai" and url != "https://vllm.example/v1":
        with pytest.raises(ValueError, match="requires an explicit vLLM endpoint"):
            _openai_family(provider, "test-model")
    else:
        expected_url = str(provider.url) if provider.url else None
        assert _openai_family(provider, "test-model").base_url == expected_url


@pytest.mark.parametrize("provider_type", ["rhoai_vllm", "rhelai_vllm"])
def test_vllm_route_uses_provider_specific_endpoint(provider_type):
    """Apply the fail-closed check to the effective provider-specific URL."""
    from ols.src.llms.agent_executors import (
        _openai_family,
    )  # pylint: disable=import-outside-toplevel

    provider = ProviderConfig(
        {
            "name": "test-provider",
            "type": provider_type,
            "url": "https://api.openai.com/v1",
            "credentials_path": "tests/config/secret/apitoken",
            "models": [{"name": "test-model"}],
            f"{provider_type}_config": {
                "url": "https://vllm.example/v1",
                "credentials_path": "tests/config/secret/apitoken",
            },
        }
    )
    assert _openai_family(provider, "test-model").base_url == "https://vllm.example/v1"


def test_provider_config_rhoai_vllm_specific():
    """Test if RHOAI VLLM-specific config is loaded and validated."""
    # provider type is set to "rhoai_vllm" and RHOAI VLLM-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "rhoai_vllm",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "rhoai_vllm_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    # OpenAI-specific configuration must be present
    assert provider_config.rhoai_vllm_config is not None
    assert str(provider_config.rhoai_vllm_config.url) == "http://localhost/"
    assert provider_config.rhoai_vllm_config.api_key == "secret_key"
    # configuration for other providers must not be set
    assert provider_config.openai_config is None
    assert provider_config.azure_config is None
    assert provider_config.watsonx_config is None


def test_provider_config_rhoai_vllm_unknown_parameters():
    """Test if unknown RHOAI-VLLM parameters are detected."""
    # provider type is set to "rhoai_vllm" and RHOAI VLLM-specific configuration is there
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "rhoai_vllm",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deploment-name",
                "rhoai_vllm_config": {
                    "unknown_parameter": "unknown value",
                    "url": "http://localhost",
                    "tenant_id": "tenant-ID",
                    "client_id": "client-ID",
                    "client_secret_path": "tests/config/secret/apitoken",
                    "credentials_path": "tests/config/secret/apitoken",
                    "deployment_name": "deployment-name",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_provider_config_rhelai_vllm_specific():
    """Test if RHELAI VLLM-specific config is loaded and validated."""
    # provider type is set to "rhelai_vllm" and RHELAI VLLM-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "rhelai_vllm",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "rhelai_vllm_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    # RHELAI VLLM-specific configuration must be present
    assert provider_config.rhelai_vllm_config is not None
    assert str(provider_config.rhelai_vllm_config.url) == "http://localhost/"
    assert provider_config.rhelai_vllm_config.api_key == "secret_key"
    # configuration for other providers must not be set
    assert provider_config.rhoai_vllm_config is None
    assert provider_config.openai_config is None
    assert provider_config.azure_config is None
    assert provider_config.watsonx_config is None


def test_provider_config_rhelai_vllm_unknown_parameters():
    """Test if unknown RHELAI-VLLM parameters are detected."""
    # provider type is set to "rhelai_vllm" and RHELAI VLLM-specific configuration is there
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "rhelai_vllm",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "deployment_name": "deploment-name",
                "rhelai_vllm_config": {
                    "unknown_parameter": "unknown value",
                    "url": "http://localhost",
                    "tenant_id": "tenant-ID",
                    "client_id": "client-ID",
                    "client_secret_path": "tests/config/secret/apitoken",
                    "credentials_path": "tests/config/secret/apitoken",
                    "deployment_name": "deployment-name",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_provider_config_watsonx_specific():
    """Test if Watsonx-specific config is loaded and validated."""
    # provider type is set to "watsonx" and Watsonx-specific configuration is there
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "watsonx",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "watsonx_config": {
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "*project id*",
            },
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )
    # Watsonx-specific configuration must be present
    assert provider_config.watsonx_config is not None
    assert str(provider_config.watsonx_config.url) == "http://localhost/"
    assert provider_config.watsonx_config.project_id == "*project id*"
    assert provider_config.watsonx_config.api_key == "secret_key"

    # configuration for other providers must not be set
    assert provider_config.rhoai_vllm_config is None
    assert provider_config.rhelai_vllm_config is None
    assert provider_config.azure_config is None
    assert provider_config.openai_config is None

    assert provider_config.api_version is None


def test_provider_config_watsonx_unknown_parameters():
    """Test if unknown Watsonx parameters are detected."""
    # provider type is set to "watsonx" and Watsonx-specific configuration is there
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "watsonx",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "watsonx_config": {
                    "unknown_parameter": "unknown value",
                    "url": "http://localhost",
                    "credentials_path": "tests/config/secret/apitoken",
                    "project_id": "*project id*",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_improper_provider_specific_config():
    """Test if check for improper provider-specific config is performed."""
    with pytest.raises(
        InvalidConfigurationError,
        match="provider type watsonx selected, but configuration is set for different provider",
    ):
        # provider type is set to "watsonx" but OpenAI-specific configuration is there
        ProviderConfig(
            {
                "name": "test_name",
                "type": "watsonx",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "url": "http://localhost",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


def test_multiple_provider_specific_configs():
    """Test if check for multiple provider-specific configs is performed."""
    with pytest.raises(
        InvalidConfigurationError,
        match="multiple provider-specific configurations found, but just one is expected for provider watsonx",  # noqa: E501
    ):
        # two provider-specific configurations is in the configuration
        ProviderConfig(
            {
                "name": "test_name",
                "type": "watsonx",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "openai_config": {
                    "url": "http://localhost",
                },
                "watsonx_config": {
                    "url": "http://localhost",
                },
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            }
        )


providers = (
    constants.PROVIDER_OPENAI,
    constants.PROVIDER_OPENAI,
    constants.PROVIDER_AZURE_OPENAI,
    constants.PROVIDER_WATSONX,
    constants.PROVIDER_RHOAI_VLLM,
    constants.PROVIDER_RHELAI_VLLM,
)


@pytest.mark.parametrize("provider_name", providers)
def test_provider_model_default_tokens_limit(provider_name):
    """Test if the token limits are set as default when not set."""
    # provider config with attributes 'blended' for all providers
    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": provider_name,
            "url": "test_url",
            "deployment_name": "test",
            "project_id": 42,
            "models": [
                {
                    "name": "test_model_name",
                }
            ],
        }
    )
    # expected token limit for given model, default is used if not set.
    expected_limit = constants.DEFAULT_CONTEXT_WINDOW_SIZE

    assert (
        provider_config.models["test_model_name"].context_window_size == expected_limit
    )


def test_provider_config_explicit_tokens():
    """Test the ProviderConfig model when explicit tokens are specified."""
    context_window_size = 8192

    provider_config = ProviderConfig(
        {
            "name": "test_name",
            "type": "openai",
            "url": "test_url",
            "credentials_path": "tests/config/secret/apitoken",
            "project_id": "test_project_id",
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.url/",
                    "credentials_path": "tests/config/secret/apitoken",
                    "context_window_size": context_window_size,
                }
            ],
        }
    )
    assert (
        provider_config.models["test_model_name"].context_window_size
        == context_window_size
    )


def test_provider_config_improper_context_window_size_value():
    """Test the ProviderConfig model when improper context window size is specified."""
    with pytest.raises(
        ValidationError,
        match="Input should be greater than 0",
    ):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                        "context_window_size": -1,
                    }
                ],
            }
        )


def test_provider_config_improper_context_window_size_type():
    """Test the ProviderConfig model when improper context window size is specified."""
    with pytest.raises(
        ValidationError,
        match="Input should be a valid integer, unable to parse string as an integer",
    ):
        ProviderConfig(
            {
                "name": "test_name",
                "type": "openai",
                "url": "test_url",
                "credentials_path": "tests/config/secret/apitoken",
                "project_id": "test_project_id",
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                        "context_window_size": "not-a-number",
                    }
                ],
            }
        )


def test_provider_config_equality():
    """Test the ProviderConfig equality check."""
    provider_config_1 = ProviderConfig()
    provider_config_2 = ProviderConfig()

    # compare the same provider configs
    assert provider_config_1 == provider_config_2

    # compare different model configs
    provider_config_2.name = "some non-default name"
    assert provider_config_1 != provider_config_2

    # compare with value of different type
    other_value = "foo"
    assert provider_config_1 != other_value


def test_provider_config_validation_proper_config():
    """Test the ProviderConfig model validation."""
    provider_config = ProviderConfig(
        {
            "name": "openai",
            "url": "http://test.url",
            "credentials_path": "tests/config/secret/apitoken",
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.model.url",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )

    provider_config.validate_yaml()


def test_provider_config_validation_improper_url():
    """Test the ProviderConfig model validation for improper URL."""
    provider_config = ProviderConfig(
        {
            "name": "openai",
            "url": "httpXXX://test.url",
            "credentials_path": "tests/config/secret/apitoken",
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.model.url",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )

    with pytest.raises(InvalidConfigurationError, match="provider URL is invalid"):
        provider_config.validate_yaml()


def test_provider_config_validation_missing_name():
    """Test the ProviderConfig model validation for missing name."""
    provider_config = ProviderConfig(
        {
            "type": "openai",
            "url": "httpXXX://test.url",
            "credentials_path": "tests/config/secret/apitoken",
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.model.url",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )

    with pytest.raises(InvalidConfigurationError, match="provider name is missing"):
        provider_config.validate_yaml()


def test_provider_config_validation_no_credentials_path():
    """Test the ProviderConfig model validation when path to credentials is not provided."""
    provider_config = ProviderConfig(
        {
            "name": "openai",
            "url": "http://test.url",
            "credentials_path": None,
            "models": [
                {
                    "name": "test_model_name",
                    "url": "http://test.model.url",
                    "credentials_path": "tests/config/secret/apitoken",
                }
            ],
        }
    )

    provider_config.validate_yaml()
    assert provider_config.credentials is None


def test_llm_providers():
    """Test the LLMProviders model."""
    llm_providers = LLMProviders(
        [
            {
                "name": "test_provider_name",
                "type": "openai",
                "url": "test_provider_url",
                "credentials_path": "tests/config/secret/apitoken",
                "models": [
                    {
                        "name": "test_model_name",
                        "url": "http://test.url/",
                        "credentials_path": "tests/config/secret/apitoken",
                    }
                ],
            },
        ]
    )
    assert len(llm_providers.providers) == 1
    assert (
        llm_providers.providers["test_provider_name"].name == "test_provider_name"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["test_provider_name"].type == "openai"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["test_provider_name"].url == "test_provider_url"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["test_provider_name"].credentials == "secret_key"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        len(llm_providers.providers["test_provider_name"].models) == 1
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["test_provider_name"]
        .models["test_model_name"]
        .name  # pyright: ignore[reportIndexIssue]
        == "test_model_name"
    )

    llm_providers = LLMProviders()
    assert len(llm_providers.providers) == 0

    with pytest.raises(InvalidConfigurationError) as excinfo:
        LLMProviders(
            [
                {
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [],
                },
            ]
        )
    assert "provider name is missing" in str(excinfo.value)


def test_llm_providers_type_defaulting():
    """Test that provider type is defaulted from provider name."""
    llm_providers = LLMProviders(
        [
            {
                "name": "openai",
                "models": [
                    {
                        "name": "m1",
                        "url": "https://test_model_url",
                    }
                ],
            },
        ]
    )
    assert len(llm_providers.providers) == 1
    assert (
        llm_providers.providers["openai"].name == "openai"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["openai"].type == "openai"
    )  # pyright: ignore[reportIndexIssue]

    llm_providers = LLMProviders(
        [
            {
                "name": "openai",
                "type": "openai",
                "models": [
                    {
                        "name": "m1",
                        "url": "https://test_model_url",
                    }
                ],
            },
        ]
    )
    assert len(llm_providers.providers) == 1
    assert (
        llm_providers.providers["openai"].name == "openai"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["openai"].type == "openai"
    )  # pyright: ignore[reportIndexIssue]


def test_llm_providers_type_validation():
    """Test that only known provider types are allowed."""
    with pytest.raises(InvalidConfigurationError) as excinfo:
        LLMProviders(
            [
                {
                    "name": "invalid_provider",
                },
            ]
        )
    assert "invalid provider type: invalid_provider" in str(excinfo.value)

    with pytest.raises(InvalidConfigurationError) as excinfo:
        LLMProviders(
            [
                {"name": "openai", "type": "invalid_type"},
            ]
        )
    assert "invalid provider type: invalid_type" in str(excinfo.value)


def test_llm_providers_watsonx_required_projectid():
    """Test that project_id is required for Watsonx provider."""
    with pytest.raises(InvalidConfigurationError) as excinfo:
        LLMProviders(
            [
                {
                    "name": "watsonx",
                },
            ]
        )
    assert "project_id is required for Watsonx provider" in str(excinfo.value)

    with pytest.raises(InvalidConfigurationError) as excinfo:
        LLMProviders(
            [
                {
                    "name": "test_watsonx",
                    "type": "watsonx",
                },
            ]
        )
    assert "project_id is required for Watsonx provider" in str(excinfo.value)

    llm_providers = LLMProviders(
        [
            {
                "name": "watsonx",
                "project_id": "XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX",
                "models": [
                    {
                        "name": "m1",
                        "url": "https://test_model_url",
                    }
                ],
            },
        ]
    )
    assert len(llm_providers.providers) == 1
    assert (
        llm_providers.providers["watsonx"].name == "watsonx"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["watsonx"].type == "watsonx"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers[
            "watsonx"
        ].project_id  # pyright: ignore[reportIndexIssue]
        == "XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX"
    )

    llm_providers = LLMProviders(
        [
            {
                "name": "openai",
                "type": "watsonx",
                "project_id": "XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX",
                "models": [
                    {"name": "test_model_name", "url": "http://test_model_url/"}
                ],
            },
        ]
    )
    assert len(llm_providers.providers) == 1
    assert (
        llm_providers.providers["openai"].name == "openai"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers["openai"].type == "watsonx"
    )  # pyright: ignore[reportIndexIssue]
    assert (
        llm_providers.providers[
            "openai"
        ].project_id  # pyright: ignore[reportIndexIssue]
        == "XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX"
    )


def test_llm_providers_equality():
    """Test the LLMProviders equality check."""
    provider_config_1 = LLMProviders()
    provider_config_2 = LLMProviders()

    # compare same providers
    assert provider_config_1 == provider_config_2

    # compare different providers
    provider_config_2.providers = [ProviderConfig()]
    assert provider_config_1 != provider_config_2

    # compare with value of different type
    other_value = "foo"
    assert provider_config_1 != other_value


def test_valid_values():
    """Test valid values."""
    # test default values
    logging_config = LoggingConfig()
    assert logging_config.app_log_level == logging.INFO
    assert logging_config.lib_log_level == logging.WARNING
    assert logging_config.uvicorn_log_level == logging.WARNING
    assert not logging_config.suppress_metrics_in_log
    assert not logging_config.suppress_auth_checks_warning_in_log

    # test custom values
    logging_config = LoggingConfig(
        app_log_level="debug",
        lib_log_level="debug",
        uvicorn_log_level="debug",
    )
    assert logging_config.app_log_level == logging.DEBUG
    assert logging_config.lib_log_level == logging.DEBUG
    assert logging_config.uvicorn_log_level == logging.DEBUG

    logging_config = LoggingConfig()
    assert logging_config.app_log_level == logging.INFO


def test_invalid_values():
    """Test invalid values."""
    # value is not string
    with pytest.raises(
        InvalidConfigurationError,
        match="'5' log level must be string, got <class 'int'>",
    ):
        LoggingConfig(app_log_level=5)

    # value is not valid log level
    with pytest.raises(
        InvalidConfigurationError,
        match="'dingdong' is not valid log level, valid levels are",
    ):
        LoggingConfig(app_log_level="dingdong")

    # value is not valid log level
    with pytest.raises(
        InvalidConfigurationError,
        match="'foo' is not valid log level, valid levels are",
    ):
        LoggingConfig(uvicorn_log_level="foo")


def test_tls_security_profile_default_values():
    """Test the TLSSecurityProfile model."""
    tls_security_profile = TLSSecurityProfile()
    assert tls_security_profile.profile_type is None
    assert tls_security_profile.min_tls_version is None
    assert tls_security_profile.ciphers is None


def test_tls_security_profile_correct_values():
    """Test the TLSSecurityProfile model."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": "VersionTLS13",
            "ciphers": [
                "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
                "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
            ],
        }
    )
    assert tls_security_profile.profile_type == "Custom"
    assert tls_security_profile.min_tls_version == "VersionTLS13"
    assert "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256" in tls_security_profile.ciphers
    assert "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384" in tls_security_profile.ciphers


tls_types = (
    tls.TLSProfiles.INTERMEDIATE_TYPE,
    tls.TLSProfiles.MODERN_TYPE,
    tls.TLSProfiles.CUSTOM_TYPE,
)


tls_versions = (
    tls.TLSProtocolVersion.VERSION_TLS_12,
    tls.TLSProtocolVersion.VERSION_TLS_13,
)


@pytest.mark.parametrize("tls_type", tls_types)
@pytest.mark.parametrize("min_tls_version", tls_versions)
def test_tls_security_profile_validate_yaml(tls_type, min_tls_version):
    """Test the TLSSecurityProfile model validation."""
    tls_security_profile = TLSSecurityProfile()
    tls_security_profile.validate_yaml()

    tls_security_profile = TLSSecurityProfile(
        {
            "type": tls_type,
            "minTLSVersion": min_tls_version,
            "ciphers": [],
        }
    )
    tls_security_profile.validate_yaml()


def test_tls_security_profile_validate_rejected_old_type():
    """Test that OldType profile is rejected per prod-sec requirements."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": "OldType",
            "minTLSVersion": "VersionTLS12",
            "ciphers": [],
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match="does not meet minimum security requirements",
    ):
        tls_security_profile.validate_yaml()


@pytest.mark.parametrize(
    "tls_version",
    (tls.TLSProtocolVersion.VERSION_TLS_10, tls.TLSProtocolVersion.VERSION_TLS_11),
)
def test_tls_security_profile_validate_rejected_tls_version(tls_version):
    """Test that TLS versions below 1.2 are rejected per prod-sec requirements."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": tls_version,
            "ciphers": [],
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match="is below the required minimum",
    ):
        tls_security_profile.validate_yaml()


def test_tls_security_profile_validate_invalid_yaml_type():
    """Test the TLSSecurityProfile model validation."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": "Foo",
            "minTLSVersion": "VersionTLS13",
            "ciphers": [
                "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
                "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
            ],
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match="Invalid TLS profile type 'Foo'",
    ):
        tls_security_profile.validate_yaml()


def test_tls_security_profile_validate_invalid_yaml_min_tls_version():
    """Test the TLSSecurityProfile model validation."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": "foo",
            "ciphers": [
                "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
                "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
            ],
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match="Invalid minimal TLS version 'foo'",
    ):
        tls_security_profile.validate_yaml()


tls_types_without_custom = (
    tls.TLSProfiles.INTERMEDIATE_TYPE,
    tls.TLSProfiles.MODERN_TYPE,
)


@pytest.mark.parametrize("tls_type", tls_types_without_custom)
def test_tls_security_profile_validate_invalid_yaml_ciphers(tls_type):
    """Test the TLSSecurityProfile model validation."""
    tls_security_profile = TLSSecurityProfile(
        {
            "type": tls_type,
            "minTLSVersion": "VersionTLS13",
            "ciphers": [
                "foo",
                "bar",
            ],
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match="Unsupported cipher 'foo' found in configuration",
    ):
        tls_security_profile.validate_yaml()


def test_tls_security_profile_equality():
    """Test equality or inequality of two security profiles."""
    profile1 = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": "VersionTLS13",
            "ciphers": [],
        }
    )
    profile2 = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": "VersionTLS13",
            "ciphers": [],
        }
    )
    assert profile1 == profile2

    profile3 = TLSSecurityProfile(
        {
            "type": "Custom",
            "minTLSVersion": "VersionTLS12",
            "ciphers": [],
        }
    )
    assert profile1 != profile3


def test_tls_config_default_values():
    """Test the TLSConfig model."""
    tls_config = TLSConfig()
    assert tls_config.tls_certificate_path is None
    assert tls_config.tls_key_path is None
    assert tls_config.tls_key_password is None


def test_tls_config_correct_values():
    """Test the TLSConfig model."""
    tls_config = TLSConfig(
        {
            "tls_certificate_path": "tests/config/empty_cert.crt",
            "tls_key_path": "tests/config/key",
            "tls_key_password_path": "tests/config/password",
        }
    )
    assert tls_config.tls_certificate_path == "tests/config/empty_cert.crt"
    assert tls_config.tls_key_path == "tests/config/key"
    assert tls_config.tls_key_password == "* this is password *"  # noqa: S105
    tls_config.validate_yaml(False)


def test_tls_config_incorrect_password_path():
    """Test the TLSConfig model."""
    with pytest.raises(FileNotFoundError, match="No such file"):
        TLSConfig(
            {
                "tls_certificate_path": "tests/config/empty_cert.crt",
                "tls_key_path": "tests/config/key",
                "tls_key_password_path": "this/file/does/not/exist",
            }
        )
    with pytest.raises(IsADirectoryError, match="Is a directory"):
        TLSConfig(
            {
                "tls_certificate_path": "tests/config/empty_cert.crt",
                "tls_key_path": "tests/config/key",
                "tls_key_password_path": "/",
            }
        )


def test_tls_config_incorrect_certificate_path():
    """Test the TLSConfig model with incorrect path to certificate."""
    config = TLSConfig(
        {
            "tls_certificate_path": "/",
            "tls_key_path": "tests/config/key",
            "tls_key_password_path": "tests/config/password",
        }
    )
    with pytest.raises(InvalidConfigurationError, match="is not a file"):
        config.validate_yaml()

    config2 = TLSConfig(
        {
            "tls_certificate_path": "/nonexistent/path/cert.pem",
            "tls_key_path": "tests/config/key",
            "tls_key_password_path": "tests/config/password",
        }
    )
    with pytest.raises(InvalidConfigurationError, match="is not a file"):
        config2.validate_yaml()


def test_tls_config_no_data_provided():
    """Test the TLSConfig model."""
    tls_config = TLSConfig(None)
    with pytest.raises(
        InvalidConfigurationError,
        match=r"Can not enable TLS without ols_config.tls_config.tls_certificate_path",
    ):
        tls_config.validate_yaml(False)


def test_tls_config_no_tls_key_path():
    """Test the TLSConfig model if tls_key_path is not specified."""
    tls_config = TLSConfig(
        {
            "tls_certificate_path": "tests/config/empty_cert.crt",
            "tls_key_password_path": "tests/config/password",
        }
    )
    with pytest.raises(
        InvalidConfigurationError,
        match=r"Can not enable TLS without ols_config.tls_config.tls_key_path",
    ):
        tls_config.validate_yaml(False)


def test_postgres_config_default_values():
    """Test the PostgresConfig model."""
    postgres_config = PostgresConfig()
    assert postgres_config.host == constants.POSTGRES_CACHE_HOST
    assert postgres_config.port == constants.POSTGRES_CACHE_PORT
    assert postgres_config.dbname == constants.POSTGRES_CACHE_DBNAME
    assert postgres_config.user == constants.POSTGRES_CACHE_USER
    assert postgres_config.max_entries == constants.POSTGRES_CACHE_MAX_ENTRIES


def test_postgres_config_correct_values():
    """Test the PostgresConfig model when correct values are used."""
    postgres_config = PostgresConfig(
        host="other_host",
        port=1234,
        dbname="my_database",
        user="admin",
        ssl_mode="allow",
        max_entries=42,
    )

    # explicitly set values
    assert postgres_config.host == "other_host"
    assert postgres_config.port == 1234
    assert postgres_config.dbname == "my_database"
    assert postgres_config.user == "admin"
    assert postgres_config.ssl_mode == "allow"
    assert postgres_config.max_entries == 42


def test_postgres_config_wrong_port():
    """Test the PostgresConfig model."""
    with pytest.raises(
        ValidationError, match="The port needs to be between 0 and 65536"
    ):
        PostgresConfig(
            host="other_host",
            port=9999999,
            dbname="my_database",
            user="admin",
            ssl_mode="allow",
        )


def test_postgres_config_equality():
    """Test the PostgresConfig equality check."""
    postgres_config_1 = PostgresConfig()
    postgres_config_2 = PostgresConfig()

    # compare the same Postgres configs
    assert postgres_config_1 == postgres_config_2

    # compare different Postgres configs
    postgres_config_2.host = "12.34.56.78"
    assert postgres_config_1 != postgres_config_2

    # compare with value of different type
    other_value = "foo"
    assert postgres_config_1 != other_value


def test_postgres_config_with_password():
    """Test the PostgresConfig model."""
    postgres_config = PostgresConfig(
        host="other_host",
        port=1234,
        dbname="my_database",
        user="admin",
        password_path="tests/config/postgres_password.txt",  # noqa: S106
        ssl_mode="allow",
        max_entries=42,
    )
    # check if password was read correctly from file
    assert postgres_config.password == "postgres_password"  # noqa: S105


def test_memory_cache_config():
    """Test the MemoryCacheConfig model."""
    memory_cache_config = InMemoryCacheConfig(
        {
            "max_entries": 100,
        }
    )
    assert memory_cache_config.max_entries == 100

    memory_cache_config = InMemoryCacheConfig()
    assert memory_cache_config.max_entries is None


def test_memory_cache_config_improper_entries():
    """Test the MemoryCacheConfig model if improper max_entries is used."""
    with pytest.raises(
        InvalidConfigurationError,
        match="invalid max_entries for memory conversation cache",
    ):
        InMemoryCacheConfig(
            {
                "max_entries": -100,
            }
        )


def test_memory_config_equality():
    """Test the MemoryConfig equality check."""
    memory_config_1 = InMemoryCacheConfig()
    memory_config_2 = InMemoryCacheConfig()

    # compare the same memory configs
    assert memory_config_1 == memory_config_2

    # compare different memory configs
    memory_config_2.max_entries = 123456
    assert memory_config_1 != memory_config_2

    # compare with value of different type
    other_value = "foo"
    assert memory_config_1 != other_value


def test_conversation_cache_config():
    """Test the ConversationCacheConfig model."""
    conversation_cache_config = ConversationCacheConfig(
        {
            "type": "memory",
            "memory": {
                "max_entries": 100,
            },
        }
    )
    assert conversation_cache_config.type == "memory"
    assert conversation_cache_config.memory.max_entries == 100

    conversation_cache_config = ConversationCacheConfig(
        {
            "type": "postgres",
            "postgres": {
                "host": "1.2.3.4",
                "port": 1234,
                "dbname": "testdb",
                "user": "user",
                "ssl_mode": "allow",
            },
        }
    )
    assert conversation_cache_config.type == "postgres"
    assert conversation_cache_config.postgres.host == "1.2.3.4"
    assert conversation_cache_config.postgres.port == 1234
    assert conversation_cache_config.postgres.dbname == "testdb"
    assert conversation_cache_config.postgres.user == "user"
    assert conversation_cache_config.postgres.ssl_mode == "allow"

    conversation_cache_config = ConversationCacheConfig()
    assert conversation_cache_config.type is None
    assert conversation_cache_config.memory is None
    assert conversation_cache_config.postgres is None

    with pytest.raises(
        InvalidConfigurationError,
        match="memory conversation cache type is specified, but memory configuration is missing",
    ):
        ConversationCacheConfig({"type": "memory"})

    with pytest.raises(
        InvalidConfigurationError,
        match="Postgres conversation cache type is specified, but Postgres configuration is missing",  # noqa: E501
    ):
        ConversationCacheConfig({"type": "postgres"})


def test_conversation_cache_config_validation():
    """Test the ConversationCacheConfig validation."""
    conversation_cache_config = ConversationCacheConfig()

    # not specified cache type case
    conversation_cache_config.type = None
    with pytest.raises(
        InvalidConfigurationError, match="missing conversation cache type"
    ):
        conversation_cache_config.validate_yaml()

    # unknown cache type case
    conversation_cache_config.type = "unknown"
    with pytest.raises(
        InvalidConfigurationError, match="unknown conversation cache type: unknown"
    ):
        conversation_cache_config.validate_yaml()


def test_conversation_cache_config_equality():
    """Test the ConversationCacheConfig equality check."""
    conversation_cache_config_1 = ConversationCacheConfig()
    conversation_cache_config_2 = ConversationCacheConfig()

    # compare the same conversation_cache configs
    assert conversation_cache_config_1 == conversation_cache_config_2

    # compare different conversation_cache configs
    conversation_cache_config_2.type = "some non-default type"
    assert conversation_cache_config_1 != conversation_cache_config_2

    # compare with value of different type
    other_value = "foo"
    assert conversation_cache_config_1 != other_value


def test_ols_config(tmpdir):
    """Test the OLSConfig model."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "logging_config": {
                "logging_level": "INFO",
            },
        }
    )
    assert ols_config.default_provider == "test_default_provider"
    assert ols_config.default_model == "test_default_model"
    assert ols_config.max_iterations is None
    assert ols_config.conversation_cache.type == "memory"
    assert ols_config.conversation_cache.memory.max_entries == 100
    assert ols_config.logging_config.app_log_level == logging.INFO
    assert ols_config.user_data_collection == UserDataCollection()
    assert ols_config.reference_content is None
    assert ols_config.authentication_config == AuthenticationConfig(
        module=constants.DEFAULT_AUTHENTICATION_MODULE
    )
    assert ols_config.system_prompt_path is None
    assert ols_config.system_prompt is None
    assert ols_config.tls_security_profile == TLSSecurityProfile()
    assert (
        ols_config.tool_round_cap_fraction == constants.DEFAULT_TOOL_ROUND_CAP_FRACTION
    )


@pytest.mark.parametrize("data", [None, {}])
def test_ols_config_tool_output_redaction_defaults_to_enabled(data):
    """Enable tool-output redaction when the operator setting is omitted."""
    assert OLSConfig(data).tool_output_redaction is True


@pytest.mark.parametrize("enabled", [True, False])
def test_ols_config_tool_output_redaction_accepts_operator_key(enabled):
    """Preserve the boolean published by the operator, including explicit opt-out."""
    ols_config = OLSConfig({"tool_output_redaction": enabled})

    assert ols_config.tool_output_redaction is enabled
    assert ols_config.model_dump()["tool_output_redaction"] is enabled


@pytest.mark.parametrize("value", [None, "false", "true", "invalid", 0, 1, [], {}])
def test_ols_config_tool_output_redaction_rejects_non_boolean(value):
    """Reject malformed settings rather than silently disable protection."""
    with pytest.raises(
        InvalidConfigurationError, match="tool_output_redaction must be a boolean"
    ):
        OLSConfig({"tool_output_redaction": value})


def test_ols_config_tool_result_inspection_defaults_to_disabled():
    """Disable tool-result inspection when the guardrail is omitted."""
    ols_config = OLSConfig()

    assert ols_config.guardrails.tool_result_inspection.enabled is False


def test_ols_config_tool_result_inspection_accepts_explicit_false():
    """Allow administrators to disable tool-result inspection explicitly."""
    ols_config = OLSConfig(
        {"guardrails": {"tool_result_inspection": {"enabled": False}}}
    )

    assert ols_config.guardrails.tool_result_inspection.enabled is False


def test_ols_config_tool_result_inspection_accepts_operator_key():
    """Read the generated snake-case guardrail configuration key."""
    ols_config = OLSConfig(
        {"guardrails": {"tool_result_inspection": {"enabled": True}}}
    )

    assert ols_config.guardrails.tool_result_inspection.enabled is True


def test_ols_config_openshift_docs_mcp_parses_url():
    """Parse the dedicated OpenShift documentation MCP endpoint."""
    ols_config = OLSConfig(
        {
            "openshift_docs_mcp": {
                "url": "https://lightspeed-rhokp.test.svc:8443/mcp",
                "max_results": 12,
            }
        }
    )

    assert str(ols_config.openshift_docs_mcp.url) == (
        "https://lightspeed-rhokp.test.svc:8443/mcp"
    )
    assert ols_config.openshift_docs_mcp.max_results == 12


def test_ols_config_openshift_docs_mcp_defaults_max_results():
    """Use the existing retrieval result limit when MCP max results are omitted."""
    ols_config = OLSConfig(
        {
            "openshift_docs_mcp": {
                "url": "https://lightspeed-rhokp.test.svc:8443/mcp",
            }
        }
    )

    assert ols_config.openshift_docs_mcp.max_results == 5


def test_ols_config_rejects_docs_mcp_max_results_over_mcp_limit():
    """Reject a docs MCP result limit above its supported maximum of 20."""
    with pytest.raises(ValidationError):
        OLSConfig(
            {
                "openshift_docs_mcp": {
                    "url": "https://lightspeed-rhokp.test.svc:8443/mcp",
                    "max_results": 21,
                }
            }
        )


def test_ols_config_rejects_invalid_docs_mcp_url():
    """Reject a non-HTTP OpenShift documentation MCP endpoint URL."""
    with pytest.raises(ValidationError):
        OLSConfig(
            {
                "conversation_cache": {
                    "type": "memory",
                    "memory": {"max_entries": 10},
                },
                "openshift_docs_mcp": {
                    "url": "ftp://lightspeed-rhokp.test.svc:8443/mcp"
                },
            }
        )


def test_ols_config_rejects_http_docs_mcp_url():
    """Require HTTPS for the service-CA-protected RHOKP MCP endpoint."""
    with pytest.raises(ValidationError):
        OLSConfig(
            {
                "openshift_docs_mcp": {
                    "url": "http://lightspeed-rhokp.test.svc:8443/mcp",
                }
            }
        )


def test_config_reserves_tool_budget_for_docs_mcp_without_generic_mcp():
    """Reserve a tool budget when the built-in docs MCP is configured."""
    data = {
        "llm_providers": [
            {
                "name": "openai",
                "type": "openai",
                "url": "http://localhost",
                "credentials_path": "tests/config/secret/apitoken",
                "models": [
                    {
                        "name": "m1",
                        "context_window_size": 10000,
                        "parameters": {"tool_budget_ratio": 0.5},
                    }
                ],
            }
        ],
        "ols_config": {
            "default_provider": "openai",
            "default_model": "m1",
            "conversation_cache": {"type": "memory", "memory": {"max_entries": 10}},
            "authentication_config": {"module": "foo"},
            "openshift_docs_mcp": {
                "url": "https://lightspeed-rhokp.test.svc:8443/mcp",
            },
        },
        "dev_config": {"disable_tls": True},
    }
    cfg = Config(data)
    model = cfg.llm_providers.providers["openai"].models["m1"]
    assert model.max_tokens_for_tools == 5000


def test_ols_config_tool_round_cap_fraction():
    """tool_round_cap_fraction is on OLSConfig and uses TOOL_ROUND_CAP_FRACTION bounds."""
    base = {
        "default_provider": "test_default_provider",
        "default_model": "test_default_model",
        "conversation_cache": {
            "type": "memory",
            "memory": {"max_entries": 100},
        },
    }
    ols_min = OLSConfig(
        {**base, "tool_round_cap_fraction": constants.TOOL_ROUND_CAP_FRACTION_MIN}
    )
    assert ols_min.tool_round_cap_fraction == constants.TOOL_ROUND_CAP_FRACTION_MIN
    ols_max = OLSConfig(
        {**base, "tool_round_cap_fraction": constants.TOOL_ROUND_CAP_FRACTION_MAX}
    )
    assert ols_max.tool_round_cap_fraction == constants.TOOL_ROUND_CAP_FRACTION_MAX

    with pytest.raises(InvalidConfigurationError, match="tool_round_cap_fraction"):
        OLSConfig({**base, "tool_round_cap_fraction": 0.29})

    with pytest.raises(InvalidConfigurationError, match="tool_round_cap_fraction"):
        OLSConfig({**base, "tool_round_cap_fraction": 0.81})


def test_ols_config_with_custom_max_iterations():
    """Test OLSConfig max_iterations override."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "max_iterations": 7,
        }
    )
    assert ols_config.max_iterations == 7


def test_ols_config_with_auth_config(tmpdir):
    """Test the OLSConfig model."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "logging_config": {
                "logging_level": "INFO",
            },
            "authentication_config": {"module": "foo"},
        }
    )
    assert ols_config.default_provider == "test_default_provider"
    assert ols_config.default_model == "test_default_model"
    assert ols_config.conversation_cache.type == "memory"
    assert ols_config.conversation_cache.memory.max_entries == 100
    assert ols_config.logging_config.app_log_level == logging.INFO
    assert ols_config.user_data_collection == UserDataCollection()
    assert ols_config.reference_content is None
    assert ols_config.authentication_config == AuthenticationConfig(module="foo")
    assert ols_config.system_prompt_path is None
    assert ols_config.system_prompt is None
    assert ols_config.tls_security_profile == TLSSecurityProfile()


def test_ols_config_with_tls_security_profile(tmpdir):
    """Test the OLSConfig model."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "logging_config": {
                "logging_level": "INFO",
            },
            "tlsSecurityProfile": {
                "type": "Custom",
                "minTLSVersion": "VersionTLS13",
                "ciphers": [
                    "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
                    "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
                ],
            },
        }
    )
    assert ols_config.default_provider == "test_default_provider"
    assert ols_config.default_model == "test_default_model"
    assert ols_config.conversation_cache.type == "memory"
    assert ols_config.conversation_cache.memory.max_entries == 100
    assert ols_config.logging_config.app_log_level == logging.INFO
    assert ols_config.user_data_collection == UserDataCollection()
    assert ols_config.reference_content is None
    assert ols_config.authentication_config == AuthenticationConfig(
        module=constants.DEFAULT_AUTHENTICATION_MODULE
    )
    assert ols_config.system_prompt_path is None
    assert ols_config.system_prompt is None
    assert ols_config.tls_security_profile is not None
    assert ols_config.tls_security_profile.profile_type == "Custom"
    assert ols_config.tls_security_profile.min_tls_version == "VersionTLS13"
    assert (
        "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"
        in ols_config.tls_security_profile.ciphers
    )
    assert (
        "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384"
        in ols_config.tls_security_profile.ciphers
    )


def test_tls_profile_propagated_to_postgres_cache():
    """Test that TLS profile propagates to conversation_cache.postgres."""
    ols_config = OLSConfig(
        {
            "conversation_cache": {
                "type": "postgres",
                "postgres": {
                    "host": "localhost",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "ssl_mode": "require",
                },
            },
            "tlsSecurityProfile": {
                "type": "IntermediateType",
                "minTLSVersion": "VersionTLS12",
            },
        }
    )
    assert ols_config.conversation_cache.postgres.tls_security_profile is not None
    assert (
        ols_config.conversation_cache.postgres.tls_security_profile
        is ols_config.tls_security_profile
    )


def test_tls_profile_propagated_to_quota_storage():
    """Test that TLS profile propagates to quota_handlers.storage."""
    ols_config = OLSConfig(
        {
            "conversation_cache": {
                "type": "memory",
                "memory": {"max_entries": 100},
            },
            "quota_handlers": {
                "storage": {
                    "host": "",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "password_path": "tests/config/postgres_password.txt",
                    "ssl_mode": "disable",
                },
                "limiters": [
                    {
                        "name": "u",
                        "type": "user_limiter",
                        "initial_quota": 1000,
                        "quota_increase": 10,
                        "period": "5 minutes",
                    },
                ],
                "scheduler": {"period": 100},
            },
            "tlsSecurityProfile": {
                "type": "ModernType",
                "minTLSVersion": "VersionTLS13",
            },
        }
    )
    assert ols_config.quota_handlers.storage.tls_security_profile is not None
    assert (
        ols_config.quota_handlers.storage.tls_security_profile
        is ols_config.tls_security_profile
    )


def test_tls_profile_propagated_to_both_postgres_targets():
    """Test that TLS profile propagates to both postgres and quota storage."""
    ols_config = OLSConfig(
        {
            "conversation_cache": {
                "type": "postgres",
                "postgres": {
                    "host": "localhost",
                    "port": 5432,
                    "dbname": "cache_db",
                    "user": "cache_user",
                    "ssl_mode": "require",
                },
            },
            "quota_handlers": {
                "storage": {
                    "host": "",
                    "port": 5432,
                    "dbname": "quota_db",
                    "user": "quota_user",
                    "password_path": "tests/config/postgres_password.txt",
                    "ssl_mode": "disable",
                },
                "limiters": [
                    {
                        "name": "u",
                        "type": "user_limiter",
                        "initial_quota": 1000,
                        "quota_increase": 10,
                        "period": "5 minutes",
                    },
                ],
                "scheduler": {"period": 100},
            },
            "tlsSecurityProfile": {
                "type": "Custom",
                "minTLSVersion": "VersionTLS13",
                "ciphers": ["TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"],
            },
        }
    )
    profile = ols_config.tls_security_profile
    assert ols_config.conversation_cache.postgres.tls_security_profile is profile
    assert ols_config.quota_handlers.storage.tls_security_profile is profile


def test_tls_profile_not_propagated_when_profile_type_is_none():
    """Test that propagation is skipped when profile_type is None."""
    ols_config = OLSConfig(
        {
            "conversation_cache": {
                "type": "postgres",
                "postgres": {
                    "host": "localhost",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "ssl_mode": "require",
                },
            },
            "tlsSecurityProfile": {},
        }
    )
    assert ols_config.tls_security_profile.profile_type is None
    assert ols_config.conversation_cache.postgres.tls_security_profile is None


def test_tls_profile_not_propagated_without_profile():
    """Test that propagation is skipped when no TLS profile is configured."""
    ols_config = OLSConfig(
        {
            "conversation_cache": {
                "type": "postgres",
                "postgres": {
                    "host": "localhost",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "ssl_mode": "require",
                },
            },
        }
    )
    assert ols_config.conversation_cache.postgres.tls_security_profile is None


def get_ols_configs():
    """Construct two instances of OLSConfig class."""
    ols_config_1 = OLSConfig()
    ols_config_2 = OLSConfig()
    return ols_config_1, ols_config_2


def test_ols_config_equality(subtests):
    """Check the equality operator of OLSConfig class."""
    # default configurations
    ols_config_1, ols_config_2 = get_ols_configs()

    # compare the same configs
    assert ols_config_1 == ols_config_2

    # compare two objects with different content (attributes)

    # system_prompt attribute (str)
    with subtests.test(msg="Different attribute: system_prompt"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.system_prompt = "new system prompt"
        assert ols_config_1 != ols_config_2

    # system_prompt_path attribute (str)
    with subtests.test(msg="Different attribute: system_prompt_path"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.system_prompt_path = "foo"
        assert ols_config_1 != ols_config_2

    # default_provider attribute (str)
    with subtests.test(msg="Different attribute: default_provider"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.default_provider = "my_own_provider"
        assert ols_config_1 != ols_config_2

    # default_model attribute (str)
    with subtests.test(msg="Different attribute: default_model"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.default_model = "my_own_model"
        assert ols_config_1 != ols_config_2

    # max_iterations attribute (int)
    with subtests.test(msg="Different attribute: max_iterations"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.max_iterations = 7
        assert ols_config_1 != ols_config_2

    # max_workers attribute (int)
    with subtests.test(msg="Different attribute: max_workers"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.max_workers = 42
        assert ols_config_1 != ols_config_2

    # expire_llm_is_ready_persistent_state attribute (int)
    with subtests.test(msg="Different attribute: expire_llm_is_ready_persistent_state"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.expire_llm_is_ready_persistent_state = 42
        assert ols_config_1 != ols_config_2

    # logging_config attribute (LoggingConfig)
    with subtests.test(msg="Different attribute: logging_config"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.logging_config = LoggingConfig()
        assert ols_config_1 != ols_config_2

    # reference_content attribute (ReferenceContent)
    with subtests.test(msg="Different attribute: reference_content"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.reference_content = ReferenceContent()
        assert ols_config_1 != ols_config_2

    # authentication_config attribute (AuthenticationConfig)
    with subtests.test(msg="Different attribute: authentication_config"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.authentication_config = AuthenticationConfig(
            skip_tls_verification=True
        )
        assert ols_config_1 != ols_config_2

    # tls_config attribute (TLSConfig)
    with subtests.test(msg="Different attribute: tls_config"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.tls_config = TLSConfig(
            {
                "tls_certificate_path": "tests/config/empty_cert.crt",
                "tls_key_path": "tests/config/key",
                "tls_key_password_path": "tests/config/password",
            }
        )
        assert ols_config_1 != ols_config_2

    # conversation_cache attribute (ConversationCacheConfig)
    with subtests.test(msg="Different attribute: conversation_cache_config"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.conversation_cache = ConversationCacheConfig()
        assert ols_config_1 != ols_config_2

    # tls_security_profile attribute (TLSSecurityProfile)
    with subtests.test(msg="Different attribute: conversation_cache_config"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.tls_security_profile = TLSSecurityProfile()
        assert ols_config_1 != ols_config_2

    # quota handler attribute (QuotaHandlersConfig)
    with subtests.test(msg="Different attribute: quota_handlers"):
        ols_config_1, ols_config_2 = get_ols_configs()
        ols_config_1.quota_handlers = QuotaHandlersConfig()
        assert ols_config_1 != ols_config_2

    # compare OLSConfig with other object
    assert ols_config_1 != "foo"
    assert ols_config_2


def test_config():
    """Test the Config model of the Global service configuration."""
    config = Config(
        {
            "llm_providers": [
                {
                    "name": "test_provider_name",
                    "type": "openai",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
                {
                    "name": "rhelai_provider_name",
                    "type": "rhelai_vllm",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
                {
                    "name": "rhoai_provider_name",
                    "type": "rhoai_vllm",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
            ],
            "ols_config": {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "app_log_level": "error",
                },
                "authentication_config": {"module": "foo"},
                "expire_llm_is_ready_persistent_state": 2,
            },
            "dev_config": {"disable_tls": "true"},
        }
    )
    assert len(config.llm_providers.providers) == 3
    assert (
        config.llm_providers.providers[
            "test_provider_name"
        ].name  # pyright: ignore[reportIndexIssue]
        == "test_provider_name"
    )
    assert (
        config.llm_providers.providers["test_provider_name"].url
        == "test_provider_url"  # pyright: ignore[reportIndexIssue]
    )
    assert (
        config.llm_providers.providers["test_provider_name"].credentials
        == "secret_key"  # pyright: ignore[reportIndexIssue]
    )
    assert (
        len(config.llm_providers.providers["test_provider_name"].models) == 1
    )  # pyright: ignore[reportIndexIssue]
    assert (
        config.llm_providers.providers[
            "test_provider_name"
        ]  # pyright: ignore[reportIndexIssue]
        .models["test_model_name"]
        .name
        == "test_model_name"
    )
    assert config.ols_config.default_provider == "test_default_provider"
    assert config.ols_config.default_model == "test_default_model"
    assert config.ols_config.conversation_cache.type == "memory"
    assert config.ols_config.conversation_cache.memory.max_entries == 100
    assert config.ols_config.logging_config.app_log_level == logging.ERROR
    assert config.ols_config.system_prompt_path is None
    assert config.ols_config.system_prompt is None
    assert config.ols_config.authentication_config is not None
    assert config.ols_config.authentication_config.module is not None
    assert config.ols_config.authentication_config.module == "foo"
    assert config.ols_config.expire_llm_is_ready_persistent_state == 2

    for provider in config.llm_providers.providers.values():
        for model in provider.models.values():
            assert model.max_tokens_for_tools == 0


def test_config_equality():
    """Check the equality operator of Config class."""
    config = Config(
        {
            "llm_providers": [
                {
                    "name": "test_provider_name",
                    "type": "openai",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
                {
                    "name": "rhelai_provider_name",
                    "type": "rhelai_vllm",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
                {
                    "name": "rhoai_provider_name",
                    "type": "rhoai_vllm",
                    "url": "test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url/",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
            ],
            "ols_config": {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "app_log_level": "error",
                },
                "authentication_config": {"module": "foo"},
                "expire_llm_is_ready_persistent_state": 2,
            },
            "dev_config": {"disable_tls": "true"},
        }
    )
    assert config != "foo"
    assert config == config

    config2 = copy.deepcopy(config)
    assert config == config2

    config2.ols_config.expire_llm_is_ready_persistent_state = 3
    assert config != config2


def test_config_improper_missing_model():
    """Test the Config model of the Global service configuration when model is missing."""
    with pytest.raises(InvalidConfigurationError, match="default_model is missing"):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "test_provider_name",
                        "type": "openai",
                        "url": "http://test_provider_url",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "test_model_name",
                                "url": "http://test_model_url",
                                "credentials_path": "tests/config/secret/apitoken",
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 1000,
                        },
                    },
                    "default_provider": "test_default_provider",
                },
                "dev_config": {"disable_tls": "true"},
            }
        ).validate_yaml()


def test_config_improper_missing_provider():
    """Test the Config model of the Global service configuration when provider is missing."""
    with pytest.raises(InvalidConfigurationError, match="default_provider is missing"):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "test_provider_name",
                        "type": "openai",
                        "url": "http://test_provider_url",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "test_model_name",
                                "url": "http://test_model_url",
                                "credentials_path": "tests/config/secret/apitoken",
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 1000,
                        },
                    },
                    "default_model": "test_default_model",
                },
                "dev_config": {"disable_tls": "true"},
            }
        ).validate_yaml()


def test_config_improper_provider():
    """Test the Config model of the Global service configuration when improper provider is set."""
    with pytest.raises(
        InvalidConfigurationError,
        match="default_provider specifies an unknown provider test_default_provider",
    ):
        Config(
            {
                "llm_providers": [],
                "ols_config": {
                    "default_provider": "test_default_provider",
                    "default_model": "test_default_model",
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 100,
                        },
                    },
                    "logging_config": {
                        "app_log_level": "error",
                    },
                },
                "dev_config": {"disable_tls": "true"},
            }
        ).validate_yaml()


def test_config_improper_model():
    """Test the Config model of the Global service configuration when improper model is set."""
    with pytest.raises(
        InvalidConfigurationError,
        match="default_model specifies an unknown model test_default_model",
    ):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "test_provider_name",
                        "type": "openai",
                        "url": "http://test_provider_url",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "test_model_name",
                                "url": "http://test_model_url",
                                "credentials_path": "tests/config/secret/apitoken",
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "default_provider": "test_provider_name",
                    "default_model": "test_default_model",
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 100,
                        },
                    },
                    "logging_config": {
                        "app_log_level": "error",
                    },
                },
                "dev_config": {"disable_tls": "true"},
            }
        ).validate_yaml()


def test_logging_config_equality():
    """Test the LoggingConfig equality check."""
    logging_config_1 = LoggingConfig()
    logging_config_2 = LoggingConfig()

    # compare the same logging configs
    assert logging_config_1 == logging_config_2

    # compare different logging configs
    logging_config_2.app_log_level = 42
    assert logging_config_1 != logging_config_2

    # compare with value of different type
    other_value = "foo"
    assert logging_config_1 != other_value


def test_reference_content_index_constructor():
    """Test the ReferenceContentIndex constructor."""
    reference_content_index = ReferenceContentIndex(
        {
            "product_docs_index_id": "id",
            "product_docs_index_path": "/path/",
        }
    )
    assert reference_content_index.product_docs_index_id == "id"
    assert reference_content_index.product_docs_index_path == "/path/"


def test_reference_content_index_equality():
    """Test the ReferenceContentIndex equality check."""
    reference_content_index_1 = ReferenceContentIndex()
    reference_content_index_2 = ReferenceContentIndex()

    # compare the same configs
    assert reference_content_index_1 == reference_content_index_2

    # compare different configs
    reference_content_index_2.product_docs_index_id = "id"
    assert reference_content_index_1 != reference_content_index_2

    reference_content_index_2 = ReferenceContentIndex()
    reference_content_index_2.product_docs_index_path = "/path/"
    assert reference_content_index_1 != reference_content_index_2

    # compare with value of different type
    other_value = "foo"
    assert reference_content_index_1 != other_value


def test_reference_content_index_yaml_validation():
    """Test the ReferenceContentIndex YAML validation method."""
    reference_content_index = ReferenceContentIndex()
    # should not raise an exception
    reference_content_index.validate_yaml()

    # existing docs index path with set up index ID
    reference_content_index.product_docs_index_path = "."
    reference_content_index.product_docs_index_id = "foo"
    reference_content_index.validate_yaml()

    # existing docs index path, but no index ID
    reference_content_index.product_docs_index_path = "."
    reference_content_index.product_docs_index_id = None
    reference_content_index.validate_yaml()

    # no docs index path, but with index id
    reference_content_index.product_docs_index_path = None
    reference_content_index.product_docs_index_id = "foo"
    with pytest.raises(InvalidConfigurationError):
        reference_content_index.validate_yaml()

    # non-existing docs index path
    reference_content_index.product_docs_index_path = "foo"
    with pytest.raises(InvalidConfigurationError):
        reference_content_index.validate_yaml()

    # docs index does not point to a proper directory
    # but to special file
    reference_content_index.product_docs_index_path = "/dev/null"
    with pytest.raises(InvalidConfigurationError):
        reference_content_index.validate_yaml()

    # docs index point to a proper directory, that is not
    # readable by the service
    with mock.patch(
        "os.stat", side_effect=PermissionError(errno.EACCES, "Permission denied")
    ):
        reference_content_index.product_docs_index_path = "/root"
        with pytest.raises(InvalidConfigurationError):
            reference_content_index.validate_yaml()


def test_reference_content_constructor():
    """Test the ReferenceContent constructor."""
    reference_content = ReferenceContent(
        {
            "indexes": [
                {
                    "product_docs_index_id": "id",
                    "product_docs_index_path": "/path/1/",
                },
            ],
        }
    )
    assert reference_content.indexes[0] == ReferenceContentIndex(
        {"product_docs_index_id": "id", "product_docs_index_path": "/path/1/"}
    )


def test_reference_content_equality():
    """Test the ReferenceContent equality check."""
    reference_content_1 = ReferenceContent()
    reference_content_2 = ReferenceContent()

    # compare the same configs
    assert reference_content_1 == reference_content_2

    # compare different configs
    reference_content_2.indexes = [
        ReferenceContentIndex(
            {"product_docs_index_id": "foo", "product_docs_index_path": "."},
        ),
    ]
    assert reference_content_1 != reference_content_2

    # compare with value of different type
    other_value = "foo"
    assert reference_content_1 != other_value


def test_reference_content_yaml_validation():
    """Test the ReferenceContent YAML validation method."""
    reference_content = ReferenceContent()
    # should not raise an exception
    reference_content.validate_yaml()

    # valid indexes
    reference_content.indexes = [
        ReferenceContentIndex(
            {"product_docs_index_id": "foo", "product_docs_index_path": "."}
        )
    ]
    reference_content.validate_yaml()

    # invalid indexes
    reference_content.indexes = [
        ReferenceContentIndex(
            {"product_docs_index_id": "foo", "product_docs_index_path": "/dev/null"}
        )
    ]
    with pytest.raises(InvalidConfigurationError):
        reference_content.validate_yaml()


def test_reference_content_yaml_validation_nonexistent_dir(tmp_path):
    """Test that validation raises for a non-existent index directory."""
    inexistent_dir = tmp_path / "non_existing_dir"
    reference_content = ReferenceContent()
    reference_content.indexes = [
        ReferenceContentIndex(
            {"product_docs_index_id": "foo", "product_docs_index_path": inexistent_dir}
        )
    ]
    with pytest.raises(
        InvalidConfigurationError,
        match=r"Reference content index path '.+' does not exist",
    ):
        reference_content.validate_yaml()


def test_config_no_query_filter_node():
    """Test the Config model when query filter is not set at all."""
    config = Config(
        {
            "llm_providers": [
                {
                    "name": "openai",
                    "url": "http://test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                }
            ],
            "ols_config": {
                "default_provider": "openai",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "app_log_level": "error",
                },
            },
            "dev_config": {
                "disable_tls": "true",
            },
        }
    )
    assert config.ols_config.query_filters is None


def test_config_no_query_filter():
    """Test the Config model when query filter list is empty."""
    config = Config(
        {
            "llm_providers": [
                {
                    "name": "openai",
                    "url": "http://test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test_model_url",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                }
            ],
            "ols_config": {
                "default_provider": "openai",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "query_filters": [],
                "logging_config": {
                    "app_log_level": "error",
                },
            },
            "dev_config": {
                "disable_tls": "true",
            },
        }
    )
    assert len(config.ols_config.query_filters) == 0


def test_config_improper_query_filter():
    """Test the Config model with improper query filter (no name) is set."""
    with pytest.raises(
        InvalidConfigurationError,
        match="name, pattern and replace_with need to be specified",
    ):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "openai",
                        "url": "http://test_provider_url",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "test_model_name",
                                "url": "http://test_model_url",
                                "credentials_path": "tests/config/secret/apitoken",
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "default_provider": "openai",
                    "default_model": "test_default_model",
                    "query_filters": [
                        {
                            "pattern": "test_regular_expression",
                            "replace_with": "test_replace_with",
                        }
                    ],
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 100,
                        },
                    },
                    "logging_config": {
                        "app_log_level": "error",
                    },
                },
                "dev_config": {
                    "disable_tls": "true",
                },
            }
        ).validate_yaml()


def test_config_with_multiple_query_filter():
    """Test the Config model with multiple query filter is set."""
    config = Config(
        {
            "llm_providers": [
                {
                    "name": "openai",
                    "url": "http://test_provider_url",
                    "credentials_path": "tests/config/secret/apitoken",
                    "models": [
                        {
                            "name": "test_model_name",
                            "url": "http://test.io",
                            "credentials_path": "tests/config/secret/apitoken",
                        }
                    ],
                },
            ],
            "ols_config": {
                "default_provider": "openai",
                "default_model": "test_model_name",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "app_log_level": "error",
                },
                "query_filters": [
                    {
                        "name": "filter1",
                        "pattern": r"(?:\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})",
                        "replace_with": "redacted",
                    },
                    {
                        "name": "filter2",
                        "pattern": r"(?:https?://)?(?:www\.)?[\w\.-]+\.\w+",
                        "replace_with": "",
                    },
                ],
            },
            "dev_config": {
                "disable_tls": "true",
            },
        }
    )
    assert config.ols_config.query_filters[0].name == "filter1"
    assert (
        config.ols_config.query_filters[0].pattern
        == r"(?:\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})"
    )
    assert config.ols_config.query_filters[0].replace_with == "redacted"
    assert config.ols_config.query_filters[1].name == "filter2"
    assert (
        config.ols_config.query_filters[1].pattern
        == r"(?:https?://)?(?:www\.)?[\w\.-]+\.\w+"
    )
    assert config.ols_config.query_filters[1].replace_with == ""


def test_config_invalid_regex_query_filter():
    """Test the Config model with invalid query filter pattern."""
    with pytest.raises(
        InvalidConfigurationError,
        match="pattern is invalid",
    ):
        Config(
            {
                "llm_providers": [
                    {
                        "name": "openai",
                        "url": "http://test_provider_url",
                        "credentials_path": "tests/config/secret/apitoken",
                        "models": [
                            {
                                "name": "test_model_name",
                                "url": "http://test_model_url",
                                "credentials_path": "tests/config/secret/apitoken",
                            }
                        ],
                    }
                ],
                "ols_config": {
                    "default_provider": "openai",
                    "default_model": "test_default_model",
                    "query_filters": [
                        {
                            "name": "test_name",
                            "pattern": "[",
                            "replace_with": "test_replace_with",
                        }
                    ],
                    "conversation_cache": {
                        "type": "memory",
                        "memory": {
                            "max_entries": 100,
                        },
                    },
                    "logging_config": {
                        "app_log_level": "error",
                    },
                },
                "dev_config": {
                    "disable_tls": "true",
                },
            }
        ).validate_yaml()


def test_query_filter_constructor():
    """Test checks made by QueryFilter constructor."""
    # no input
    query_filter = QueryFilter(None)
    assert query_filter.name is None
    assert query_filter.pattern is None
    assert query_filter.replace_with is None

    # proper input
    query_filter = QueryFilter(
        {"name": "NAME", "pattern": "PATTERN", "replace_with": "REPLACE_WITH"}
    )
    assert query_filter.name == "NAME"
    assert query_filter.pattern == "PATTERN"
    assert query_filter.replace_with == "REPLACE_WITH"

    # missing inputs
    with pytest.raises(
        InvalidConfigurationError,
        match="name, pattern and replace_with need to be specified",
    ):
        QueryFilter({"pattern": "PATTERN", "replace_with": "REPLACE_WITH"})
    with pytest.raises(
        InvalidConfigurationError,
        match="name, pattern and replace_with need to be specified",
    ):
        QueryFilter({"name": "NAME", "replace_with": "REPLACE_WITH"})
    with pytest.raises(
        InvalidConfigurationError,
        match="name, pattern and replace_with need to be specified",
    ):
        QueryFilter({"name": "NAME", "pattern": "PATTERN"})


def test_query_filter_validation():
    """Test method to validate query filter settings."""

    def get_query_filter():
        """Construct new fully-configured filter from scratch."""
        return QueryFilter(
            {"name": "NAME", "pattern": "PATTERN", "replace_with": "REPLACE_WITH"}
        )

    query_filter = get_query_filter()
    query_filter.name = None
    with pytest.raises(InvalidConfigurationError, match="name is missing"):
        query_filter.validate_yaml()

    query_filter = get_query_filter()
    query_filter.pattern = None
    with pytest.raises(InvalidConfigurationError, match="pattern is missing"):
        query_filter.validate_yaml()

    query_filter = get_query_filter()
    query_filter.replace_with = None
    with pytest.raises(InvalidConfigurationError, match="replace_with is missing"):
        query_filter.validate_yaml()


def get_query_filters():
    """Construct two instances of QueryFilter class."""
    query_filter_1 = QueryFilter()
    query_filter_2 = QueryFilter()
    return query_filter_1, query_filter_2


def test_query_filter_equality(subtests):
    """Test the QueryFilter equality check."""
    # compare two objects with the same content
    query_filter_1, query_filter_2 = get_query_filters()
    assert query_filter_1 == query_filter_2

    # compare with value of different type
    other_value = "foo"
    assert query_filter_1 != other_value

    # compare two objects with different content
    with subtests.test(msg="Different attribute: name"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.name = "foo"
        query_filter_2.name = "bar"
        assert query_filter_1 != query_filter_2

    # compare two objects with different content
    with subtests.test(msg="Different attribute: pattern"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.pattern = "foo.*"
        query_filter_2.pattern = "bar.*"
        assert query_filter_1 != query_filter_2

    # compare two objects with different content
    with subtests.test(msg="Different attribute: replace_with"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.replace_with = "-foo-"
        query_filter_2.replace_with = "-bar-"
        assert query_filter_1 != query_filter_2


def test_query_filter_equality_null_values(subtests):
    """Test the QueryFilter equality check."""
    # compare two objects with different content
    with subtests.test(msg="Different attribute: name"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.name = None
        query_filter_2.name = "bar"
        assert query_filter_1 != query_filter_2

    # compare two objects with different content
    with subtests.test(msg="Different attribute: pattern"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.pattern = None
        query_filter_2.pattern = "bar.*"
        assert query_filter_1 != query_filter_2

    # compare two objects with different content
    with subtests.test(msg="Different attribute: replace_with"):
        query_filter_1, query_filter_2 = get_query_filters()
        query_filter_1.replace_with = None
        query_filter_2.replace_with = "-bar-"
        assert query_filter_1 != query_filter_2


def test_authentication_config_validation_proper_config():
    """Test method to validate authentication config."""
    # default module
    AuthenticationConfig(
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
        k8s_ca_cert_path="tests/config/empty_cert.crt",
    )
    # custom module
    AuthenticationConfig(
        module=constants.DEFAULT_AUTHENTICATION_MODULE,
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
        k8s_ca_cert_path="tests/config/empty_cert.crt",
    )


def test_authentication_config_wrong_module():
    """Test method to validate authentication config when wrong module is specified."""
    #  no module
    cfg = AuthenticationConfig(
        module=None,
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
        k8s_ca_cert_path="tests/config/empty_cert.crt",
    )
    with pytest.raises(
        InvalidConfigurationError, match="Authentication module is not setup"
    ):
        cfg.validate_yaml()

    # empty module
    cfg = AuthenticationConfig(
        module="",
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
        k8s_ca_cert_path="tests/config/empty_cert.crt",
    )
    with pytest.raises(
        InvalidConfigurationError, match="invalid authentication module"
    ):
        cfg.validate_yaml()

    # custom module
    cfg = AuthenticationConfig(
        module="foo",
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
        k8s_ca_cert_path="tests/config/empty_cert.crt",
    )
    with pytest.raises(
        InvalidConfigurationError, match="invalid authentication module"
    ):
        cfg.validate_yaml()


def test_authentication_config_k8s_cluster_api():
    """Test method to validate authentication config."""
    # k8s_cluster_api is optional
    AuthenticationConfig(
        skip_tls_verification=True,
    )

    # but when provided, it needs to be valid URL pattern
    AuthenticationConfig(
        skip_tls_verification=True,
        k8s_cluster_api="http://cluster.org/foo",
    )

    with pytest.raises(
        ValidationError,
        match="Input should be a valid URL, input is empty",
    ):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_cluster_api="",
        )

    with pytest.raises(
        ValidationError,
        match="Input should be a valid URL, relative URL without a base",
    ):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_cluster_api="this-is-not-valid-url",
        )

    with pytest.raises(
        ValidationError,
        match="Input should be a valid URL, relative URL without a base",
    ):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_cluster_api="None",
        )


def test_authentication_config_validation_k8s_ca_cert_path():
    """Test method to validate authentication config when cert path is empty."""
    # k8s_ca_cert_path is optional
    AuthenticationConfig(
        skip_tls_verification=True,
    )

    # but when provided, it needs to be a valid file path
    AuthenticationConfig(
        skip_tls_verification=True,
        k8s_ca_cert_path=__file__,  # just use some existing file path here
    )

    with pytest.raises(ValidationError, match="Path does not point to a file"):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_ca_cert_path="",
        )

    with pytest.raises(ValidationError, match="Path does not point to a file"):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_ca_cert_path="/dev/null/foo",  # that file can not exists
        )
    with pytest.raises(ValidationError, match="Path does not point to a file"):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_ca_cert_path="/dev/null",
        )

    with pytest.raises(ValidationError, match="Path does not point to a file"):
        AuthenticationConfig(
            skip_tls_verification=True,
            k8s_ca_cert_path="None",
        )


def test_user_data_config__feedback(tmpdir):
    """Tests the UserDataCollection model, feedback part."""
    # valid configuration
    user_data = UserDataCollection(
        feedback_disabled=False, feedback_storage=tmpdir.strpath
    )
    assert user_data.feedback_disabled is False
    assert user_data.feedback_storage == tmpdir.strpath

    # enabled needs feedback_storage
    with pytest.raises(
        ValueError,
        match="feedback_storage is required when feedback is enabled",
    ):
        UserDataCollection(feedback_disabled=False)

    # disabled doesn't need feedback_storage
    user_data = UserDataCollection(feedback_disabled=True)
    assert user_data.feedback_disabled is True
    assert user_data.feedback_storage is None


def test_user_data_config__transcripts(tmpdir):
    """Tests the UserDataCollection model, transripts part."""
    # valid configuration
    user_data = UserDataCollection(
        transcripts_disabled=False, transcripts_storage=tmpdir.strpath
    )
    assert user_data.transcripts_disabled is False
    assert user_data.transcripts_storage == tmpdir.strpath

    # enabled needs transcripts_storage
    with pytest.raises(
        ValueError,
        match="transcripts_storage is required when transcripts capturing is enabled",
    ):
        UserDataCollection(transcripts_disabled=False)

    # disabled doesn't need transcripts_storage
    user_data = UserDataCollection(transcripts_disabled=True)
    assert user_data.transcripts_disabled is True
    assert user_data.transcripts_storage is None


def test_user_data_config__config_status(tmpdir):
    """Tests the UserDataCollection model, config_status part."""
    parent_dir = os.path.dirname(tmpdir.strpath)

    # config status is inferred from feedback/transcripts settings
    # when feedback is enabled, config_status should be enabled too
    user_data = UserDataCollection(
        feedback_disabled=False, feedback_storage=tmpdir.strpath
    )
    assert user_data.config_status_enabled is True
    assert user_data.config_status_storage == os.path.join(parent_dir, "config_status")

    # when transcripts is enabled, config_status should be enabled too
    user_data = UserDataCollection(
        transcripts_disabled=False, transcripts_storage=tmpdir.strpath
    )
    assert user_data.config_status_enabled is True
    assert user_data.config_status_storage == os.path.join(parent_dir, "config_status")

    # when both feedback and transcripts are enabled
    user_data = UserDataCollection(
        feedback_disabled=False,
        feedback_storage=tmpdir.strpath,
        transcripts_disabled=False,
        transcripts_storage=f"{tmpdir.strpath}/transcripts",
    )
    assert user_data.config_status_enabled is True
    # should use feedback_storage as base
    assert user_data.config_status_storage == os.path.join(parent_dir, "config_status")

    # when both are disabled, config_status should be disabled too
    user_data = UserDataCollection()
    assert user_data.config_status_enabled is False
    assert user_data.config_status_storage is None


def test_dev_config_defaults():
    """Test the DevConfig model with default values."""
    dev_config = DevConfig()
    assert dev_config.pyroscope_url is None
    assert dev_config.enable_dev_ui is False
    assert not dev_config.llm_params
    assert dev_config.disable_auth is False
    assert dev_config.disable_tls is False
    assert dev_config.k8s_auth_token is None
    assert dev_config.run_on_localhost is False
    assert dev_config.enable_system_prompt_override is False
    assert dev_config.uvicorn_port_number is None


def get_dev_configs():
    """Construct two instances of DevConfig class."""
    dev_config_1 = DevConfig()
    dev_config_2 = DevConfig()
    return dev_config_1, dev_config_2


def test_dev_config_equality(subtests):
    """Test the DevConfig equality check."""
    # compare two objects with the same content
    dev_config_1, dev_config_2 = get_dev_configs()
    assert dev_config_1 == dev_config_2

    # compare with value of different type
    other_value = "foo"
    assert dev_config_1 != other_value

    # compare two objects with different content
    with subtests.test(msg="Different attritubte: enable_dev_ui"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.enable_dev_ui = True
        dev_config_2.enable_dev_ui = False
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: llm_params"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.llm_params = {}
        dev_config_2.llm_params = {"foo": "bar"}
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: disable_auth"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.disable_auth = True
        dev_config_2.disable_auth = False
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: disable_tls"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.disable_tls = True
        dev_config_2.disable_tls = False
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: enable_system_prompt_override"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.enable_system_prompt_override = True
        dev_config_2.enable_system_prompt_override = False
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: run_on_localhost"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.run_on_localhost = True
        dev_config_2.run_on_localhost = False
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: pyroscope_url"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.pyroscope_url = None
        dev_config_2.pyroscope_url = "http://test.com"
        assert dev_config_1 != dev_config_2

    with subtests.test(msg="Different attritubte: k8s_auth_token"):
        dev_config_1, dev_config_2 = get_dev_configs()
        dev_config_1.k8s_auth_token = None
        dev_config_2.k8s_auth_token = "***token***"  # noqa: S105
        assert dev_config_1 != dev_config_2


def test_dev_config_bool_inputs():
    """Test the DevConfig model with boolean inputs."""
    true_values = {"1", "on", "t", "true", "y", "yes"}
    false_values = {"0", "off", "f", "false", "n", "no"}

    for value in true_values:
        dev_config = DevConfig(enable_dev_ui=value)
        assert dev_config.enable_dev_ui is True

    for value in false_values:
        dev_config = DevConfig(enable_dev_ui=value)
        assert dev_config.enable_dev_ui is False


def test_ols_config_with_system_prompt(tmpdir):
    """Test the OLSConfig model with system prompt."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "logging_config": {
                "logging_level": "INFO",
            },
            "system_prompt_path": "tests/config/system_prompt.txt",
        }
    )
    assert ols_config.default_provider == "test_default_provider"
    assert ols_config.default_model == "test_default_model"
    assert ols_config.conversation_cache.type == "memory"
    assert ols_config.conversation_cache.memory.max_entries == 100
    assert ols_config.logging_config.app_log_level == logging.INFO
    assert ols_config.user_data_collection == UserDataCollection()
    assert ols_config.reference_content is None
    assert ols_config.authentication_config == AuthenticationConfig(
        module=constants.DEFAULT_AUTHENTICATION_MODULE
    )
    assert ols_config.system_prompt_path is None
    assert ols_config.system_prompt == "This is test system prompt!"


def test_ols_config_with_non_existing_system_prompt(tmpdir):
    """Test the OLSConfig model with system prompt path specification that does not exist."""
    with pytest.raises(
        FileNotFoundError,
        match=r"No such file or directory: 'tests/config/non_existing_file.txt'",
    ):
        OLSConfig(
            {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "logging_level": "INFO",
                },
                "system_prompt_path": "tests/config/non_existing_file.txt",
            }
        )


def test_ols_config_with_non_readable_system_prompt(tmpdir):
    """Test the OLSConfig model with system prompt path specification that is not readable."""
    with pytest.raises(
        IsADirectoryError,
        match="Is a directory: 'tests/config/'",
    ):
        OLSConfig(
            {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "logging_config": {
                    "logging_level": "INFO",
                },
                "system_prompt_path": "tests/config/",
            }
        )


def test_ols_config_with_quota_handlers_section():
    """Test OLSConfig model with quota handlers section specified."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "quota_handlers": {
                "storage": {
                    "host": "",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "password_path": "tests/config/postgres_password.txt",
                    "ssl_mode": "disable",
                },
                "limiters": [
                    {
                        "name": "user_monthly_limits",
                        "type": "user_limiter",
                        "initial_quota": 1000,
                        "quota_increase": 10,
                        "period": "5 minutes",
                    },
                    {
                        "name": "cluster_monthly_limits",
                        "type": "cluster_limiter",
                        "initial_quota": 2000,
                        "quota_increase": 100,
                        "period": "5 minutes",
                    },
                ],
                "scheduler": {
                    "period": 100,
                },
            },
        }
    )
    assert ols_config.quota_handlers is not None
    assert ols_config.quota_handlers.scheduler is not None
    assert ols_config.quota_handlers.storage is not None
    assert ols_config.quota_handlers.limiters is not None


def test_ols_config_with_quota_handlers_section_without_storage():
    """Test OLSConfig model with quota handlers section specified but w/o storage part."""
    with pytest.raises(
        InvalidConfigurationError,
        match="Missing storage configuration for quota limiters",
    ):
        OLSConfig(
            {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "quota_handlers": {
                    "limiters": [
                        {
                            "name": "user_monthly_limits",
                            "type": "user_limiter",
                            "initial_quota": 1000,
                            "quota_increase": 10,
                            "period": "5 minutes",
                        },
                        {
                            "name": "cluster_monthly_limits",
                            "type": "cluster_limiter",
                            "initial_quota": 2000,
                            "quota_increase": 100,
                            "period": "5 minutes",
                        },
                    ],
                    "scheduler": {
                        "period": 100,
                    },
                },
            }
        )


def test_ols_config_with_quota_handlers_section_without_scheduler():
    """Test OLSConfig model with quota handlers section specified but w/o scheduler part."""
    with pytest.raises(
        InvalidConfigurationError,
        match="Missing scheduler configuration for quota limiters",
    ):
        OLSConfig(
            {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "quota_handlers": {
                    "storage": {
                        "host": "",
                        "port": 5432,
                        "dbname": "test",
                        "user": "tester",
                        "password_path": "postgres_password.txt",
                        "ssl_mode": "disable",
                    },
                    "limiters": [
                        {
                            "name": "user_monthly_limits",
                            "type": "user_limiter",
                            "initial_quota": 1000,
                            "quota_increase": 10,
                            "period": "5 minutes",
                        },
                        {
                            "name": "cluster_monthly_limits",
                            "type": "cluster_limiter",
                            "initial_quota": 2000,
                            "quota_increase": 100,
                            "period": "5 minutes",
                        },
                    ],
                },
            }
        )


def test_ols_config_with_quota_handlers_section_without_limiters():
    """Test OLSConfig model with quota handlers section specified w/o limiters section."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "quota_handlers": {
                "storage": {
                    "host": "",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "password_path": "tests/config/postgres_password.txt",
                    "ssl_mode": "disable",
                },
                "scheduler": {
                    "period": 100,
                },
            },
        }
    )
    assert ols_config.quota_handlers is not None
    assert ols_config.quota_handlers.scheduler is not None
    assert ols_config.quota_handlers.storage is not None
    assert ols_config.quota_handlers.limiters is not None


def test_ols_config_with_quota_handlers_section_empty_limiters():
    """Test OLSConfig model with quota handlers section specified with empty limiters section."""
    ols_config = OLSConfig(
        {
            "default_provider": "test_default_provider",
            "default_model": "test_default_model",
            "conversation_cache": {
                "type": "memory",
                "memory": {
                    "max_entries": 100,
                },
            },
            "quota_handlers": {
                "limiters": [],
                "storage": {
                    "host": "",
                    "port": 5432,
                    "dbname": "test",
                    "user": "tester",
                    "password_path": "tests/config/postgres_password.txt",
                    "ssl_mode": "disable",
                },
                "scheduler": {
                    "period": 100,
                },
            },
        }
    )
    assert ols_config.quota_handlers is not None
    assert ols_config.quota_handlers.scheduler is not None
    assert ols_config.quota_handlers.storage is not None
    assert ols_config.quota_handlers.limiters is not None


def test_ols_config_with_quota_handlesr_missing_name():
    """Test OLSConfig model with quota handlers section specified."""
    with pytest.raises(
        InvalidConfigurationError,
        match="limiter name is missing",
    ):
        OLSConfig(
            {
                "default_provider": "test_default_provider",
                "default_model": "test_default_model",
                "conversation_cache": {
                    "type": "memory",
                    "memory": {
                        "max_entries": 100,
                    },
                },
                "quota_handlers": {
                    "storage": {
                        "host": "",
                        "port": 5432,
                        "dbname": "test",
                        "user": "tester",
                        "password_path": "tests/config/postgres_password.txt",
                        "ssl_mode": "disable",
                    },
                    "limiters": [
                        {
                            "type": "user_limiter",
                            "initial_quota": 1000,
                            "quota_increase": 10,
                            "period": "5 minutes",
                        },
                        {
                            "type": "cluster_limiter",
                            "initial_quota": 2000,
                            "quota_increase": 100,
                            "period": "5 minutes",
                        },
                    ],
                    "scheduler": {
                        "period": 100,
                    },
                },
            }
        )


def test_proxy_config_default_values():
    """Test the ProxyConfig model default values."""
    proxy_config = ProxyConfig()
    os_proxy = os.getenv("https_proxy")
    if os_proxy is None:
        os_proxy = os.getenv("HTTPS_PROXY")
    assert proxy_config.proxy_url == os_proxy
    assert proxy_config.proxy_ca_cert_path is None
    expected_no_proxy = [h for h in os.getenv("no_proxy", "").split(",") if h]
    assert proxy_config.no_proxy_hosts == expected_no_proxy


def test_proxy_config_correct_values():
    """Test the ProxyConfig model customized values."""
    proxy_config = ProxyConfig(
        {
            "proxy_url": "http://proxy.example.com:1234",
            "proxy_ca_cert_path": "tests/config/empty_cert.crt",
            "no_proxy_hosts": ["localhost", "127.0.0.1", "example.com"],
        }
    )
    assert str(proxy_config.proxy_ca_cert_path) == "tests/config/empty_cert.crt"
    assert str(proxy_config.proxy_url) == "http://proxy.example.com:1234"
    assert proxy_config.no_proxy_hosts == ["localhost", "127.0.0.1", "example.com"]
    proxy_config.validate_yaml()


def test_proxy_config_invalid_url():
    """Test the ProxyConfig model with invalid URL."""
    with pytest.raises(
        InvalidConfigurationError,
        match=r"Proxy URL is invalid.+",
    ):
        ProxyConfig(
            {
                "proxy_url": "invalid-url",
                "proxy_ca_cert_path": "tests/config/empty_cert.crt",
            }
        ).validate_yaml()


def test_proxy_config_invalid_ca_cert_path():
    """Test the ProxyConfig model with invalid CA certificate path."""
    with pytest.raises(
        InvalidConfigurationError,
        match=r"Proxy CA certificate 'invalid/path/to/cert.crt' is not a file",
    ):
        ProxyConfig(
            {
                "proxy_url": "http://proxy.example.com:1234",
                "proxy_ca_cert_path": "invalid/path/to/cert.crt",
            }
        ).validate_yaml()


def test_proxy_config_correct_values_env_var(monkeypatch):
    """Test the ProxyConfig model customized values."""
    https_proxy = "http://proxy.example.com:1234"
    no_proxy = "localhost,127.0.0.1,example.com"
    monkeypatch.setenv("https_proxy", https_proxy)
    monkeypatch.setenv("no_proxy", no_proxy)
    proxy_config = ProxyConfig()
    assert proxy_config.proxy_url == https_proxy
    assert proxy_config.proxy_ca_cert_path is None
    assert proxy_config.no_proxy_hosts == no_proxy.split(",")
    proxy_config.validate_yaml()

    # CA alone in config should be valid with URL in env var.
    proxy_config = ProxyConfig(
        {
            "proxy_ca_cert_path": "tests/config/empty_cert.crt",
        }
    )
    proxy_config.validate_yaml()
    assert str(proxy_config.proxy_ca_cert_path) == "tests/config/empty_cert.crt"
    assert proxy_config.proxy_url == https_proxy


def test_proxy_config_no_proxy_env_var_with_certificates(monkeypatch):
    """Test the ProxyConfig model with no_proxy_hosts and certificates."""
    no_proxy = "localhost,127.0.0.1,example.com"
    monkeypatch.setenv("no_proxy", no_proxy)
    proxy_config = ProxyConfig(
        {
            "proxy_url": "http://proxy.example.com:1234",
            "proxy_ca_cert_path": "tests/config/empty_cert.crt",
        }
    )
    proxy_config.validate_yaml()
    assert proxy_config.no_proxy_hosts == no_proxy.split(",")
    assert str(proxy_config.proxy_ca_cert_path) == "tests/config/empty_cert.crt"
    assert str(proxy_config.proxy_url) == "http://proxy.example.com:1234"


def test_skills_config_defaults():
    """Test SkillsConfig with default values."""
    cfg = SkillsConfig()
    assert cfg.skills_dir == "skills"
    assert cfg.alpha == 0.8
    assert cfg.threshold == 0.35


def test_skills_config_custom_values():
    """Test SkillsConfig with custom values."""
    cfg = SkillsConfig(skills_dir="/opt/skills", alpha=0.5, threshold=0.4)
    assert cfg.skills_dir == "/opt/skills"
    assert cfg.alpha == 0.5
    assert cfg.threshold == 0.4


def test_skills_config_validation():
    """Test SkillsConfig field validation boundaries."""
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        SkillsConfig(alpha=-0.1)
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        SkillsConfig(alpha=1.1)


def test_provider_config_get_credentials_returns_cached_when_no_path() -> None:
    """Test get_credentials() returns cached value when no path is configured."""
    provider_config = ProviderConfig()
    provider_config.credentials = "cached-key"
    assert provider_config.get_credentials() == "cached-key"


def test_provider_config_get_credentials_rereads_from_disk(tmp_path: Path) -> None:
    """Test get_credentials() re-reads credential file when hot-reload is enabled."""
    secret_file = tmp_path / "apitoken"
    secret_file.write_text("original-key")

    provider_config = ProviderConfig(
        {
            "name": "test_provider",
            "type": "openai",
            "url": "http://test.url",
            "credentials_path": str(secret_file),
            "models": [
                {
                    "name": "test_model",
                    "url": "http://test.url/",
                    "credentials_path": str(secret_file),
                }
            ],
        },
        credential_hot_reload=True,
    )

    assert provider_config.get_credentials() == "original-key"

    secret_file.write_text("rotated-key")
    assert provider_config.get_credentials() == "rotated-key"


def test_provider_config_get_credentials_falls_back_on_read_failure(
    tmp_path: Path,
) -> None:
    """Test get_credentials() falls back to cached value when file disappears."""
    secret_file = tmp_path / "apitoken"
    secret_file.write_text("original-key")

    provider_config = ProviderConfig(
        {
            "name": "test_provider",
            "type": "openai",
            "url": "http://test.url",
            "credentials_path": str(secret_file),
            "models": [
                {
                    "name": "test_model",
                    "url": "http://test.url/",
                    "credentials_path": str(secret_file),
                }
            ],
        },
        credential_hot_reload=True,
    )

    assert provider_config.get_credentials() == "original-key"

    secret_file.write_text("rotated-key")
    assert provider_config.get_credentials() == "rotated-key"

    secret_file.unlink()
    assert provider_config.get_credentials() == "rotated-key"


def test_provider_config_get_credentials_with_directory(tmp_path: Path) -> None:
    """Test get_credentials() when credentials_path is a directory."""
    secret_file = tmp_path / "apitoken"
    secret_file.write_text("dir-key")

    provider_config = ProviderConfig(
        {
            "name": "test_provider",
            "type": "openai",
            "url": "http://test.url",
            "credentials_path": str(tmp_path),
            "models": [
                {
                    "name": "test_model",
                    "url": "http://test.url/",
                    "credentials_path": str(secret_file),
                }
            ],
        },
        credential_hot_reload=True,
    )

    assert provider_config.get_credentials() == "dir-key"

    secret_file.write_text("new-dir-key")
    assert provider_config.get_credentials() == "new-dir-key"
