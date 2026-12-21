# LLM Providers — Architecture

`ols/src/llms/agent_executors.py` maps configured OLS routes to Base model families. At startup it builds one `AgentExecutor` per configured provider/model and supplies the model's input/output limits, filesystem policy, and shared interaction stores. Base constructs the provider client and handles provider-specific execution and response decoding. With credential hot reload enabled, OLS refreshes mounted credentials and rebuilds the selected executor for new queries, retaining shared interaction stores.

## Supported route mappings in the Base cutover

| OLS route | Base mapping |
| --- | --- |
| OpenAI, RHOAI vLLM, RHELAI vLLM | OpenAI-compatible route with the configured URL and credentials |
| Anthropic | Direct Anthropic route |
| Google Vertex AI (Gemini or Claude) | Vertex-hosted route |
| Azure OpenAI | Azure route, using API key or Entra ID as configured |
| AWS Bedrock | Native Claude or OpenAI-compatible route, as selected by the Base model family |

Watsonx ([OLS-5147](https://redhat.atlassian.net/browse/OLS-5147)) has no active runtime mapping. The old fake provider is not a runtime route; tests inject scripted executors or models. A configured route without a mapping is rejected during executor initialization.

The HTTP layer still validates requested provider/model names and returns `422` for invalid requests. Readiness uses a real batch call on the default route, with its existing timeout and result cache. Validate model routing and authentication against real providers separately from mocked transport tests.

OLS forwards configured temperature (including `0.0`) and leaves it unset otherwise.
It passes an explicit proxy to Base only when a proxy URL is configured and the
model endpoint hostname is not bypassed. Base owns API selection and the outbound
model transport; Service does not apply this proxy configuration to credential
refresh or MCP traffic.
