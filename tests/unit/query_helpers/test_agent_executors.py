"""Tests for the OLS-to-Base executor configuration."""

import pytest

from ols.app.models.config import ProviderConfig
from ols.src.llms.agent_executors import _bedrock_family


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
