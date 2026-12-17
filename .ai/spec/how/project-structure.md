# Project Structure — Architecture

| Path | Responsibility |
| --- | --- |
| `runner.py`, `ols/app/main.py` | Load service configuration and create the FastAPI app; lifespan initializes executor routes, probes scratch, and manages service resources. |
| `ols/app/endpoints/` | Authenticated HTTP endpoints, streaming SSE, approval and continuation decisions, health, and conversation APIs. |
| `ols/app/models/` | API and configuration models, including OLS stream chunks and cached conversation entries. |
| `ols/app/metrics/` | OLS Prometheus metrics and aliases to Base's shared GenAI collectors. |
| `ols/src/llms/agent_executors.py` | Maps service routes to Base and initializes one executor per configured provider/model. |
| `ols/src/query_helpers/` | Prepares prompts, attachments, history, retrieval guidance, and tools; adapts Base events to OLS's response contracts. |
| `ols/src/tools/` | MCP discovery, admission, RHOKP integration, and optional tool filtering. |
| `ols/src/auth/`, `ols/src/cache/`, `ols/src/quota/` | Authentication, conversation storage, and service-level quota. |
| `ols/utils/config.py` | Process-wide `AppConfig`, validated configuration and runtime resources, including executors and interaction stores. |
| `skills/` | Service-provided skill definitions and reference files, packaged in the wheel and image. |
| `tests/unit/`, `tests/integration/`, `tests/e2e/` | Local behavior, service HTTP contracts, and deployed integration coverage respectively. |

## Execution boundary

[Base](https://github.com/openshift/lightspeed-agent-base) is a dependency, not a local provider package. It owns model clients, model and tool execution, safety inspection, and interaction state transitions. OLS retains HTTP and SSE, identity, admission, prompt assembly, conversation persistence, readiness, and quota. See [Query pipeline](query-pipeline.md) and [provider routing](llm-providers.md).

Executors and interaction stores are process-local. Approval and continuation replies must reach the process that holds the pending request. Conversation-cache persistence does not make those live stores shared across workers.

Scratch is optional and per request. The service does not enable host tools, and its previous disk-offload implementation is no longer present. See [Skills](../what/skills.md) for the separate skills directory.
