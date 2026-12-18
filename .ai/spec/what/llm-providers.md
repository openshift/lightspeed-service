# LLM Provider System

OLS selects a configured provider/model route and Base performs the model invocation. Clients may omit the route to select the service defaults. A requested provider must exist and the requested model must be configured for that provider; invalid selections return HTTP `422`.

The Base cutover supports OpenAI, direct Anthropic, Azure OpenAI (API key or Entra ID), Vertex AI Gemini and Claude, and the OpenAI-compatible RHOAI and RHELAI vLLM routes. A configured provider type without a Base mapping is rejected at startup. AWS Bedrock is also supported. Watsonx and the fake provider are not runtime routes.

OLS loads route configuration and credentials at startup. Each configured provider/model gets a shared executor and its configured input/output limits. When credential hot reload is enabled, OLS rebuilds the selected executor for a new query without replacing in-flight executors or shared interaction stores. Base owns provider-specific invocation, tool binding, and result handling. The service exposes reasoning where the provider reports it; it does not synthesize provider usage that was unavailable.

See [Provider architecture](../how/llm-providers.md) for route mappings and [Configuration](config.md) for the configuration surface. Configuration schema support by itself does not imply that a provider or option is wired into this cutover.
