"""Initialize OLS chat executors once per serving process."""

import logging
import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from lightspeed_agent_core.connectivity.tls import ProxyRouting
from lightspeed_agent_core.execution_types import (
    ChatExecutionConfig,
    ContinuationResponse,
    DeepAgentsFilesystemPolicy,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.interaction.pending_response import (
    InMemoryPendingResponseStore,
)
from lightspeed_agent_core.interaction.tool_approval import ApprovalType
from lightspeed_agent_core.providers.model_config import (
    AnthropicCredentialSource,
    AzureApiKeyCredentialSource,
    AzureCredentialSource,
    AzureEntraCredentialSource,
    AzureProviderParameters,
    BedrockCredentialSource,
    BedrockProviderParameters,
    ResolvedModelFamily,
    VertexCredentialSource,
    VertexProviderParameters,
)

from ols import config, constants
from ols.app.models.config import AzureOpenAIConfig, ProviderConfig, ProxyConfig

logger = logging.getLogger(__name__)


def _azure_family(
    name: str, provider: ProviderConfig, model_name: str
) -> ResolvedModelFamily:
    azure = provider.get_azure_config()
    url = azure.url if azure else provider.url
    deployment = (
        azure.deployment_name if azure else provider.deployment_name
    ) or model_name
    key = (azure.api_key if azure else None) or provider.get_credentials()
    credentials: AzureCredentialSource
    match (key, azure):
        case (str() as api_key, _) if api_key:
            credentials = AzureApiKeyCredentialSource(api_key=api_key)
        case (
            _,
            AzureOpenAIConfig(
                tenant_id=str() as tenant,
                client_id=str() as client,
                client_secret=str() as secret,
            ),
        ) if (
            tenant and client and secret
        ):
            credentials = AzureEntraCredentialSource(
                tenant_id=tenant,
                client_id=client,
                client_secret=secret,
            )
        case _:
            raise ValueError(
                f"Azure provider {name!r} requires API key or Entra credentials"
            )
    return ResolvedModelFamily(
        name="openai",
        expected_envs=(),
        hosting="azure",
        model=deployment,
        base_url=str(url) if url else None,
        credentials=credentials,
        provider=AzureProviderParameters(api_version=provider.api_version or ""),
    )


def _vertex_family(
    name: str, provider: ProviderConfig, model_name: str
) -> ResolvedModelFamily:
    is_claude = provider.type == constants.PROVIDER_GOOGLE_VERTEX_ANTHROPIC
    vertex = (
        provider.google_vertex_anthropic_config
        if is_claude
        else provider.google_vertex_config
    )
    credential_path = provider.credentials_path
    if credential_path is None:
        raise ValueError(f"Vertex provider {name!r} requires credentials_path")
    path = Path(credential_path)
    if path.is_dir():
        path = path / constants.API_TOKEN_FILENAME
    return ResolvedModelFamily(
        name="anthropic" if is_claude else "google",
        expected_envs=(),
        hosting="vertex",
        model=model_name,
        base_url=str(provider.url) if provider.url else None,
        provider=VertexProviderParameters(
            project=vertex.project if vertex else provider.project_id,
            region=(
                vertex.location if vertex else ("us-east5" if is_claude else "global")
            ),
        ),
        credentials=VertexCredentialSource(credentials_file=path),
    )


def _bedrock_family(provider: ProviderConfig, model_name: str) -> ResolvedModelFamily:
    url = str(provider.url) if provider.url else ""
    hostname = urlsplit(url).hostname or ""
    parts = hostname.split(".")
    if len(parts) < 3 or not parts[1]:
        raise ValueError("Bedrock requires a URL with an AWS region in the hostname")
    region = parts[1]
    anthropic = model_name.startswith("anthropic.") or ".anthropic." in model_name
    mantle = model_name.startswith("openai.")
    if model_name.startswith("anthropic."):
        # Preserve the inference profile used by the legacy OLS provider.
        model_name = f"{region.split('-')[0]}.{model_name}"
    access_key, secret_key, role_arn = provider.get_aws_credentials()
    return ResolvedModelFamily(
        name="anthropic" if anthropic or mantle else "openai",
        expected_envs=(),
        hosting="bedrock",
        model=model_name,
        base_url=None if anthropic else url,
        api_key=provider.get_credentials(),
        provider=BedrockProviderParameters(region=region),
        credentials=BedrockCredentialSource(
            access_key_id=access_key or "",
            secret_access_key=secret_key or "",
            role_arn=role_arn,
        ),
    )


def _openai_family(provider: ProviderConfig, model_name: str) -> ResolvedModelFamily:
    """Resolve OpenAI-style routes without letting vLLM fall back to public OpenAI."""
    settings = {
        constants.PROVIDER_OPENAI: provider.openai_config,
        constants.PROVIDER_RHOAI_VLLM: provider.rhoai_vllm_config,
        constants.PROVIDER_RHELAI_VLLM: provider.rhelai_vllm_config,
    }[provider.type or ""]
    url = settings.url if settings else provider.url
    if provider.type in {constants.PROVIDER_RHOAI_VLLM, constants.PROVIDER_RHELAI_VLLM}:
        endpoint = urlsplit(str(url)) if url else None
        if (
            endpoint is None
            or endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.hostname.rstrip(".") == "api.openai.com"
        ):
            raise ValueError(
                f"Provider {provider.name!r} ({provider.type}) requires an explicit vLLM endpoint"
            )
    return ResolvedModelFamily(
        name="openai",
        expected_envs=(),
        hosting="openai",
        model=model_name,
        base_url=str(url) if url else None,
        api_key=provider.get_api_key(settings),
    )


def _validate_provider_types(providers: dict[str, ProviderConfig]) -> None:
    for name, provider in providers.items():
        match provider.type:
            case (
                # TODO(OLS-5147): Wire Base Watsonx support and restore Watsonx CI.
                constants.PROVIDER_WATSONX
                # TODO: Retire the fake provider config; inject test doubles instead.
                | constants.PROVIDER_FAKE
            ):
                message = f"Provider {name!r} ({provider.type}) is not supported in this cutover"
                logger.error("%s", message)
                raise ValueError(message)


def _model_endpoint(provider_type: str | None, family: ResolvedModelFamily) -> str:
    """Find the model URL for bypass checks without changing SDK routing."""
    if family.base_url:
        return family.base_url
    match provider_type, family.provider:
        case constants.PROVIDER_OPENAI, _:
            return "https://api.openai.com/v1"
        case constants.PROVIDER_ANTHROPIC, _:
            return os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        case constants.PROVIDER_BEDROCK, BedrockProviderParameters(region=region):
            return os.getenv("ANTHROPIC_BEDROCK_BASE_URL") or (
                f"https://bedrock-runtime.{region}.amazonaws.com"
            )
        case (
            constants.PROVIDER_GOOGLE_VERTEX
            | constants.PROVIDER_GOOGLE_VERTEX_ANTHROPIC,
            VertexProviderParameters(region=region),
        ):
            override = (
                os.getenv("ANTHROPIC_VERTEX_BASE_URL")
                if provider_type == constants.PROVIDER_GOOGLE_VERTEX_ANTHROPIC
                else None
            )
            prefix = "" if region in (None, "global") else f"{region}-"
            return override or f"https://{prefix}aiplatform.googleapis.com"
    return ""


def _proxy_routing(
    proxy: ProxyConfig | None, provider_type: str | None, family: ResolvedModelFamily
) -> ProxyRouting | None:
    """Apply the Service proxy unless the model destination is bypassed."""
    if proxy is None or not proxy.proxy_url:
        return None
    if proxy.no_proxy_hosts:
        host = urlsplit(_model_endpoint(provider_type, family)).hostname
        if host and any(
            host.rstrip(".").lower() == entry.strip().strip("[]").rstrip(".").lower()
            for entry in proxy.no_proxy_hosts
        ):
            return None
    return ProxyRouting(
        proxy_url=proxy.proxy_url,
        proxy_ca_cert_path=(
            Path(proxy.proxy_ca_cert_path) if proxy.proxy_ca_cert_path else None
        ),
    )


def initialize_agent_executors() -> dict[tuple[str, str], AgentExecutor]:
    """Build the executors used by chat requests and their reply handlers."""
    providers = config.llm_config.providers
    _validate_provider_types(providers)
    approval_store = InMemoryPendingResponseStore[bool]()
    continuation_store = InMemoryPendingResponseStore[ContinuationResponse]()
    approval = config.ols_config.tools_approval
    chat_config = ChatExecutionConfig(
        approval_type=approval.approval_type if approval else ApprovalType.NEVER,
        approval_timeout_seconds=approval.approval_timeout if approval else 600,
    )
    # OLS provides tools explicitly and does not grant host filesystem or shell access.
    package_root = Path(__file__).resolve().parents[2]
    skills_dir = package_root / "skills"
    filesystem = DeepAgentsFilesystemPolicy(
        startup_input_dir=Path("."),
        artifacts_dir=config.executor_scratch_dir or Path("."),
        inherit_shell_env=False,
        # TODO: Enable host tools after moving execution into isolated per-conversation pods.
        allow_host_tools=False,
        skills_dir=(
            skills_dir if skills_dir.is_dir() else package_root.parent / "skills"
        ),
    )

    def create_executor(route: tuple[str, str]) -> AgentExecutor:
        name, model_name = route
        provider = providers[name]
        model = provider.models[model_name]
        match provider.type:
            case (
                constants.PROVIDER_OPENAI
                | constants.PROVIDER_RHOAI_VLLM
                | constants.PROVIDER_RHELAI_VLLM
            ):
                family = _openai_family(provider, model_name)
            case constants.PROVIDER_ANTHROPIC:
                anthropic = provider.anthropic_config
                url = (anthropic.url if anthropic else None) or provider.url
                family = ResolvedModelFamily(
                    name="anthropic",
                    expected_envs=(),
                    hosting="anthropic",
                    model=model_name,
                    base_url=str(url) if url else None,
                    credentials=AnthropicCredentialSource(
                        api_key=provider.get_api_key(anthropic) or "",
                    ),
                )
            case (
                constants.PROVIDER_GOOGLE_VERTEX
                | constants.PROVIDER_GOOGLE_VERTEX_ANTHROPIC
            ):
                family = _vertex_family(name, provider, model_name)
            case constants.PROVIDER_AZURE_OPENAI:
                family = _azure_family(name, provider, model_name)
            case constants.PROVIDER_BEDROCK:
                family = _bedrock_family(provider, model_name)
            case _:
                raise ValueError(
                    f"No Base route mapping for provider {name!r} ({provider.type})"
                )
        output_tokens = model.parameters.max_tokens_for_response
        resolved = replace(
            family,
            temperature=model.parameters.temperature,
            proxy_routing=_proxy_routing(
                config.ols_config.proxy_config, provider.type, family
            ),
        )
        config.agent_executor_models[route] = resolved.model or model_name
        return AgentExecutor(
            mode="chat",
            model_family=resolved,
            filesystem=filesystem,
            context_window=model.context_window_size,
            max_output_tokens=output_tokens,
            tool_output_redaction_enabled=config.ols_config.tool_output_redaction,
            chat_config=chat_config,
            approval_store=approval_store,
            continuation_store=continuation_store,
        )

    executors = {}
    config.agent_executor_factories = {}
    config.agent_executor_models = {}
    for name, provider in providers.items():
        for model_name in provider.models:
            route = (name, model_name)
            executors[route] = create_executor(route)
            if provider.credential_hot_reload:
                config.agent_executor_factories[route] = partial(create_executor, route)
    return executors
