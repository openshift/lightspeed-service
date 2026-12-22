# LLM Provider Implementation Guide

Service maps `llm_providers` configuration to Base `ResolvedModelFamily` objects
in `ols/src/llms/agent_executors.py`. Base owns provider SDK construction, API
selection, and model execution. See the [provider architecture](../../.ai/spec/how/llm-providers.md)
and [configuration reference](../../.ai/spec/what/config.md) for supported routes.

## Adding or changing a route

1. Confirm that Base supports the model family and hosting backend. Add SDK or
   transport behavior in Base, not in a new Service provider class.
2. Define the Service configuration and credential source in
   `ols/app/models/config.py`, then map them in `ols/src/llms/agent_executors.py`.
   Provider-level settings supply endpoints and credentials. RHOAI and RHELAI
   vLLM require an explicit endpoint and cannot default to public OpenAI.
3. Test the Service config-to-executor handoff, including explicit endpoints,
   credential precedence, defaults, and overrides. Use deployed tests to verify
   the effective route; a lane name alone does not establish coverage.

## LiteLLM: validated configurations

LiteLLM is a proxy, not a separate Service provider type. Select the existing
provider type and base URL for the protocol Service uses to reach the proxy:

| Service provider type | Base URL | Protocol | Validated upstream model |
| --- | --- | --- | --- |
| `openai` | `https://<proxy>/v1` | OpenAI Chat Completions (`/v1/chat/completions`) | `gpt-6-luna` |
| `anthropic` | `https://<proxy>` | Native Anthropic Messages (`/v1/messages`) | `claude-sonnet-5-5` |

Configure the Service model name to match the alias exposed by LiteLLM. CI uses
`ci-openai` and `ci-claude`; those names are examples, not requirements.

Both configurations passed live Konflux tests for tool calling, RAG, and
conversation history over HTTP and SSE. These results cover only the models and
routes above. Sandbox also validated Gemini behind LiteLLM through the
OpenAI-compatible Chat Completions route. That is Sandbox evidence; this
Service run did not test Gemini.

[OLS-3549](https://issues.redhat.com/browse/OLS-3549) reports that
`response_format` can suppress tool calls. The LiteLLM tests did not exercise
`response_format` together with tools, so do not assume that combination works.

## Execution settings

- `models[].parameters.temperature` is optional. Service forwards explicit values,
  including `0.0`, and Base leaves the provider default when it is unset. The old
  `temperature_supported` flag is ignored with a warning.
- Service forwards reasoning configuration to Base, which maps it to the selected
  provider API. The former `models[].options.use_responses_api` switch is ignored;
  Base chooses the API.
- `ols_config.proxy_config` applies to model requests. Service omits the explicit
  proxy if no URL is configured or the destination matches `no_proxy_hosts` by
  exact hostname, case-insensitively. The optional `proxy_ca_cert_path` is a PEM
  file for the HTTPS proxy connection only, not for the model endpoint. Credential
  discovery and refresh and MCP requests are outside this proxy configuration.
  Vertex Gemini's explicit proxy support uses the default `httpx` backend.
- Legacy model-level URL, credential path, and options, and provider-level
  `tlsSecurityProfile`, are ignored with a warning. Use provider-level endpoint
  and credential settings. Service-level TLS and outbound endpoint verification
  remain supported.
