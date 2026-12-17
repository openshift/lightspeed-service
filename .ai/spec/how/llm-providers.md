# LLM Providers — Architecture

`ols/src/llms/agent_executors.py` maps configured OLS routes to Base model families. At startup it builds one `AgentExecutor` per configured provider/model and supplies the model's input/output limits, filesystem policy, and shared interaction stores. Base constructs the provider client and handles provider-specific execution and response decoding. OLS does not keep a separate provider registry or construct a chat model per request.

## Supported route mappings in the Base cutover

| OLS route | Base mapping |
| --- | --- |
| OpenAI, RHOAI vLLM, RHELAI vLLM | OpenAI-compatible route with the configured URL and credentials |
| Anthropic | Direct Anthropic route |
| Google Vertex AI (Gemini or Claude) | Vertex-hosted route |
| Azure OpenAI | Azure route, using API key or Entra ID as configured |

Bedrock ([OLS-5148](https://redhat.atlassian.net/browse/OLS-5148)) and Watsonx ([OLS-5147](https://redhat.atlassian.net/browse/OLS-5147)) have no active mapping in this cutover. The old fake provider is not a runtime route; tests inject scripted executors or models. A configured route without a mapping is rejected during executor initialization.

The HTTP layer still validates requested provider/model names and returns `422` for invalid requests. Readiness uses a real batch call on the default route, with its existing timeout and result cache. Validate model routing and authentication against real providers separately from mocked transport tests.
