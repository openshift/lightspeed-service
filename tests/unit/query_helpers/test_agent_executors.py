"""Tests for the OLS-to-Base executor configuration."""

import pytest
from lightspeed_agent_core.providers.model_config import ResolvedModelFamily

from ols.app.models.config import ProviderConfig, ProxyConfig
from ols.src.llms.agent_executors import _bedrock_family, _proxy_routing


@pytest.mark.parametrize(
    ("model", "expected_model", "use_gateway", "expected_family"),
    [
        ("openai.gpt-6-luna", "openai.gpt-6-luna", True, "anthropic"),
        (
            "anthropic.claude-haiku-5-5",
            "us.anthropic.claude-haiku-5-5",
            False,
            "anthropic",
        ),
        ("amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0", True, "openai"),
        (
            "global.anthropic.claude-haiku-5-5",
            "global.anthropic.claude-haiku-5-5",
            False,
            "anthropic",
        ),
    ],
)
def test_bedrock_routes_preserve_credentials_and_endpoint(
    model, expected_model, use_gateway, expected_family, tmp_path
):
    """Gateway models keep the configured URL; Claude uses regional Runtime."""
    url = "https://bedrock-mantle.us-east-1.api.aws"
    token_file = tmp_path / "apitoken"
    token_file.write_text("test-bearer", encoding="utf-8")
    provider = ProviderConfig(
        data={
            "name": "bedrock",
            "type": "bedrock",
            "url": url,
            "credentials_path": str(token_file),
            "models": [{"name": model}],
        }
    )
    family = _bedrock_family(provider, model)
    assert family.hosting == "bedrock"
    assert family.model == expected_model
    assert family.name == expected_family
    assert family.base_url == (url if use_gateway else None)
    assert family.provider.region == "us-east-1"
    assert family.api_key == "test-bearer"
    assert "test-bearer" not in repr(family)


def test_bedrock_route_preserves_iam_and_role():
    """Leave authentication precedence to Base, passing the IAM pair and role."""
    provider = ProviderConfig(
        data={
            "name": "bedrock",
            "type": "bedrock",
            "url": "https://bedrock-mantle.us-east-1.api.aws",
            "models": [{"name": "openai.gpt-6-luna"}],
        }
    )
    iam_value = "test-secret"
    provider.aws_access_key_id = "test-access"
    provider.aws_secret_access_key = iam_value
    provider.role_arn = "test-role"

    family = _bedrock_family(provider, "openai.gpt-6-luna")
    assert family.credentials.access_key_id == "test-access"
    assert family.credentials.secret_access_key == iam_value
    assert family.credentials.role_arn == "test-role"
    assert "test-secret" not in repr(family)


@pytest.mark.parametrize(
    ("provider_type", "url", "bypass", "expected"),
    [
        ("openai", None, ["api.openai.com"], False),
        ("openai", None, ["vllm.internal"], True),
        ("rhoai_vllm", "https://vllm.internal/v1", ["VLLM.INTERNAL"], False),
        ("rhoai_vllm", "https://vllm.internal.example/v1", ["vllm.internal"], True),
        ("anthropic", "https://gateway.example/v1", ["gateway.example"], False),
    ],
)
def test_proxy_routing_respects_selected_model_endpoint(
    provider_type, url, bypass, expected
):
    """Pass proxy URL and CA only for routes not on the host bypass list."""
    family = ResolvedModelFamily(
        name="openai", hosting="openai", expected_envs=(), base_url=url
    )
    proxy = ProxyConfig(
        {
            "proxy_url": "https://proxy.example:3129",
            "proxy_ca_cert_path": "/ca.pem",
            "no_proxy_hosts": bypass,
        }
    )
    routing = _proxy_routing(proxy, provider_type, family)
    if expected:
        assert routing.proxy_url == proxy.proxy_url
        assert str(routing.proxy_ca_cert_path) == "/ca.pem"
    else:
        assert routing is None
    proxy.proxy_url = None
    assert _proxy_routing(proxy, provider_type, family) is None
