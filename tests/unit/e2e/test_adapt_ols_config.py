"""Test e2e configuration changes through the cluster API."""

from copy import deepcopy
from io import StringIO
from unittest.mock import Mock

import pytest
import yaml
from kubernetes.client import ApiException
from openshift.dynamic.exceptions import ConflictError, ForbiddenError

from ols.constants import DEFAULT_CONFIGURATION_FILE
from tests.e2e import conftest as e2e_conftest
from tests.e2e.utils import adapt_ols_config, cluster_api, olsconfig_cr


@pytest.mark.parametrize("providers", [["openai"], ["openai", "watsonx"]])
def test_apply_olsconfig_inspection_does_not_leak(
    monkeypatch: pytest.MonkeyPatch, providers: list[str]
) -> None:
    """Set inspection independently on each application of a template."""
    template = {
        "apiVersion": "ols.openshift.io/v1alpha1",
        "kind": "OLSConfig",
        "metadata": {"name": "cluster"},
        "spec": {"ols": {}},
    }
    monkeypatch.setattr(
        olsconfig_cr,
        "open",
        lambda *_a, **_k: StringIO(yaml.safe_dump(template)),
        raising=False,
    )
    create = Mock()
    monkeypatch.setattr(cluster_api, "create_resource", create)
    for suffix, expected in (
        ("mcp_inspection", True),
        ("mcp_inspection_gpt_6_luna", True),
        ("default", False),
        ("mcp_inspection", True),
        ("default", False),
    ):
        monkeypatch.setenv("OLS_CONFIG_SUFFIX", suffix)
        adapt_ols_config.apply_olsconfig(providers)
        assert (
            create.call_args.args[0]["spec"]["ols"]["guardrails"][
                "toolResultInspection"
            ]["enabled"]
            is expected
        )


@pytest.mark.parametrize(
    "suffix,expected",
    [
        ("mcp_inspection", ["inspection", "ordinary"]),
        ("mcp_inspection_gpt_6_luna", ["inspection", "ordinary"]),
        ("default", ["ordinary"]),
    ],
)
def test_collection_keeps_inspection_tests_only_for_inspection_suffix(
    monkeypatch: pytest.MonkeyPatch, suffix: str, expected: list[str]
) -> None:
    """Select inspection-marked tests only for the matching suite."""
    monkeypatch.setenv("OLS_CONFIG_SUFFIX", suffix)
    inspection, ordinary = Mock(), Mock()
    inspection.name, ordinary.name = "inspection", "ordinary"
    inspection.get_closest_marker.side_effect = lambda marker: (
        object() if marker == "inspection" else None
    )
    ordinary.get_closest_marker.return_value = None
    items = [inspection, ordinary]
    e2e_conftest.pytest_collection_modifyitems(items)
    assert [item.name for item in items] == expected


@pytest.mark.parametrize(
    "providers,suffix",
    [
        (["openai"], "mcp_inspection"),
        (
            [
                "openai",
                "azure_openai",
                "bedrock",
                "google_vertex",
                "google_vertex_anthropic",
                "watsonx",
                "rhoai_vllm",
                "rhelai_vllm",
            ],
            "mcp_inspection_all",
        ),
    ],
)
def test_apply_olsconfig_uses_inspection_template(
    monkeypatch: pytest.MonkeyPatch, providers: list[str], suffix: str
) -> None:
    """Apply the real single- or multi-provider inspection template."""
    create = Mock()
    monkeypatch.setattr(cluster_api, "create_resource", create)
    monkeypatch.setenv("OLS_CONFIG_SUFFIX", suffix)
    adapt_ols_config.apply_olsconfig(providers)
    spec = create.call_args.args[0]["spec"]
    assert spec["ols"]["guardrails"]["toolResultInspection"]["enabled"] is True
    assert spec["ols"]["toolsApprovalConfig"]["approvalType"] == "never"
    assert [provider["name"] for provider in spec["llm"]["providers"]] == providers


def test_apply_olsconfig_substitutes_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Substitute the model endpoint in the evaluation template."""
    create = Mock()
    monkeypatch.setattr(cluster_api, "create_resource", create)
    monkeypatch.setenv("OLS_CONFIG_SUFFIX", "default")
    monkeypatch.setenv("KSVC_URL", "https://model.example.test")
    adapt_ols_config.apply_olsconfig(["rhoai_vllm_lseval"])
    spec = create.call_args.args[0]["spec"]
    assert spec["llm"]["providers"][0]["url"] == "https://model.example.test/v1"
    assert spec["ols"]["guardrails"]["toolResultInspection"]["enabled"] is False


@pytest.mark.parametrize("changed", [False, True])
def test_switch_default_provider(
    monkeypatch: pytest.MonkeyPatch, changed: bool
) -> None:
    """Update OLSConfig and let the operator roll the app server."""
    monkeypatch.setattr(
        cluster_api,
        "read_resource",
        Mock(
            return_value={
                "spec": {
                    "ols": {"defaultProvider": "openai", "defaultModel": "gpt-6-luna"}
                }
            }
        ),
    )
    patch, wait = Mock(), Mock()
    monkeypatch.setattr(cluster_api, "patch_resource", patch)
    monkeypatch.setattr(adapt_ols_config, "wait_for_olsconfig", wait)
    if changed:
        adapt_ols_config.switch_default_provider("bedrock", "openai.gpt-6-luna")
        patch.assert_called_once_with(
            "olsconfig",
            "cluster",
            {
                "spec": {
                    "ols": {
                        "defaultProvider": "bedrock",
                        "defaultModel": "openai.gpt-6-luna",
                    }
                }
            },
        )
        wait.assert_called_once_with()
    else:
        adapt_ols_config.switch_default_provider("openai", "gpt-6-luna")
        patch.assert_not_called()
        wait.assert_not_called()


@pytest.mark.parametrize("providers", [["openai"], ["openai", "watsonx"]])
def test_apply_olsconfig_rejects_existing_configuration(
    monkeypatch: pytest.MonkeyPatch, providers: list[str]
) -> None:
    """Never claim success when an existing CR prevents the requested configuration."""
    monkeypatch.setenv("OLS_CONFIG_SUFFIX", "default")
    client = Mock()
    client.resources.get.return_value.create.side_effect = ConflictError(
        ApiException(status=409)
    )
    monkeypatch.setattr(cluster_api, "get_client", lambda: client)
    with pytest.raises(ConflictError):
        adapt_ols_config.apply_olsconfig(providers)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("update timed out"), ForbiddenError(ApiException(status=403))],
)
def test_reconcile_stops_when_olsconfig_update_fails(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Surface an unsuccessful in-place update without scaling the operator."""
    scale = Mock()
    monkeypatch.setattr(cluster_api, "scale_deployment", scale)
    monkeypatch.setattr(
        adapt_ols_config, "retry_until_timeout_or_success", Mock(return_value=True)
    )
    apply = Mock(side_effect=failure)
    monkeypatch.setattr(adapt_ols_config, "apply_olsconfig", apply)
    with pytest.raises(type(failure)):
        adapt_ols_config._reconcile_olsconfig_with_operator(["openai", "watsonx"])
    apply.assert_called_once_with(["openai", "watsonx"], operation="replace_spec")
    scale.assert_not_called()


def test_disable_responses_api_targets_only_ollama_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses API is disabled only for ollama models via a data-only patch."""
    original = {
        "metadata": {"name": "olsconfig", "resourceVersion": "42"},
        "data": {
            "unrelated": "keep-me",
            DEFAULT_CONFIGURATION_FILE: yaml.safe_dump(
                {
                    "llm_providers": [
                        {
                            "name": "ollama",
                            "type": "openai",
                            "url": "http://ollama-service.ollama.svc.cluster.local:11434/v1",
                            "models": [{"name": "gemma3:1b"}],
                        },
                        {
                            "name": "openai",
                            "type": "openai",
                            "models": [{"name": "gpt-4o"}],
                        },
                    ],
                }
            ),
        },
    }
    monkeypatch.setattr(
        cluster_api, "read_resource", Mock(return_value=deepcopy(original))
    )
    patch = Mock()
    monkeypatch.setattr(cluster_api, "patch_resource", patch)
    monkeypatch.setattr(
        cluster_api,
        "apply_resource",
        Mock(side_effect=AssertionError("Unexpected apply")),
    )
    adapt_ols_config.disable_responses_api_for_ollama()
    assert patch.call_args.args[:2] == ("configmap", "olsconfig")
    body = patch.call_args.args[2]
    assert set(body) == {"data"}
    assert set(body["data"]) == {DEFAULT_CONFIGURATION_FILE}
    config = yaml.safe_load(body["data"][DEFAULT_CONFIGURATION_FILE])
    ollama_model = config["llm_providers"][0]["models"][0]
    assert ollama_model["name"] == "gemma3:1b"
    assert ollama_model["options"] == {"use_responses_api": False}
    # other providers keep the Responses API default
    other_model = config["llm_providers"][1]["models"][0]
    assert other_model == {"name": "gpt-4o"}


def test_disable_responses_api_fails_fast_without_ollama_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configmap without an ollama provider fails fast instead of no-op."""
    original = {
        "data": {
            DEFAULT_CONFIGURATION_FILE: yaml.safe_dump(
                {
                    "llm_providers": [
                        {"name": "openai", "type": "openai", "models": [{"name": "x"}]}
                    ]
                }
            )
        }
    }
    monkeypatch.setattr(cluster_api, "read_resource", Mock(return_value=original))
    patch = Mock()
    monkeypatch.setattr(cluster_api, "patch_resource", patch)
    with pytest.raises(RuntimeError, match="No 'ollama' provider found"):
        adapt_ols_config.disable_responses_api_for_ollama()
    patch.assert_not_called()


def test_disable_responses_api_fails_fast_on_missing_configmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing ConfigMap surfaces as a RuntimeError, not a raw KeyError."""
    monkeypatch.setattr(
        cluster_api,
        "read_resource",
        Mock(side_effect=ApiException(status=404, reason="Not Found")),
    )
    with pytest.raises(RuntimeError, match="Failed to disable Responses API"):
        adapt_ols_config.disable_responses_api_for_ollama()


@pytest.mark.parametrize("disconnected", ["true", ""])
def test_adapt_ols_config_ollama_responses_api_handling(
    monkeypatch: pytest.MonkeyPatch, disconnected: str
) -> None:
    """Disconnected runs patch the ConfigMap and restart the app-server."""
    monkeypatch.setattr(adapt_ols_config, "disconnected", disconnected)
    reconcile = Mock()
    monkeypatch.setattr(adapt_ols_config, "_reconcile_olsconfig_with_operator", reconcile)
    disable = Mock()
    monkeypatch.setattr(adapt_ols_config, "disable_responses_api_for_ollama", disable)
    restart = Mock()
    monkeypatch.setattr(adapt_ols_config, "_restart_app_server_rollout", restart)
    monkeypatch.setattr(
        adapt_ols_config,
        "_setup_access_and_tokens",
        Mock(return_value=("token", "metrics_token")),
    )
    monkeypatch.setattr(adapt_ols_config, "setup_route", Mock(return_value="https://ols"))
    monkeypatch.setattr(
        adapt_ols_config, "wait_for_ols", Mock(return_value=True)
    )
    adapt_ols_config.adapt_ols_config()
    reconcile.assert_called_once()
    if disconnected:
        disable.assert_called_once()
        restart.assert_called_once()
    else:
        disable.assert_not_called()
        restart.assert_not_called()


def test_restart_app_server_rollout_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart that never completes raises instead of proceeding."""
    deployment = {"spec": {"template": {"metadata": {"annotations": {}}}}}
    monkeypatch.setattr(
        cluster_api, "read_resource", Mock(return_value=deployment)
    )
    patch = Mock()
    monkeypatch.setattr(cluster_api, "patch_resource", patch)
    monkeypatch.setattr(
        adapt_ols_config, "retry_until_timeout_or_success", Mock(return_value=False)
    )
    with pytest.raises(RuntimeError, match="Timed out waiting"):
        adapt_ols_config._restart_app_server_rollout()
    patch.assert_called_once()
