# Observability

The service exposes Prometheus metrics, records conversation transcripts and user feedback to persistent storage, logs HTTP request/response details with header redaction, and optionally integrates with Pyroscope for continuous profiling.

## Behavioral Rules

### Prometheus Metrics

1. The service exposes the following Prometheus metrics, all prefixed with `ols_`:

   | Metric name | Type | Labels | Description |
   |---|---|---|---|
   | `ols_rest_api_calls_total` | Counter | `path`, `status_code` | Total REST API calls. Excludes `/metrics` endpoint. |
   | `ols_response_duration_seconds` | Histogram | `path` | Duration of request handling. Includes all registered routes. |
   | `ols_llm_calls_total` | Counter | `provider`, `model` | Total LLM invocations. |
   | `ols_llm_calls_failures_total` | Counter | _(none)_ | Total failed LLM calls across all providers. |
   | `ols_llm_token_sent_total` | Counter | `provider`, `model` | Cumulative input tokens sent to LLMs. |
   | `ols_llm_token_received_total` | Counter | `provider`, `model` | Cumulative output tokens received from LLMs. |
   | `ols_llm_reasoning_token_total` | Counter | `provider`, `model` | Cumulative reasoning summary tokens received from LLMs. |
   | `ols_provider_model_configuration` | Gauge | `provider`, `model` | Configured provider/model combinations. Value `1` for the default, `0` for others. |
   | `gen_ai.client.token.usage` | Histogram | `gen_ai.operation.name`, `gen_ai.token.type` (input/output), `gen_ai.request.model`, `gen_ai.provider.name` | Per-request (agent-request aggregate, not per-LLM-round) token usage distribution per OTel GenAI semantic conventions. Bucket boundaries: [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536] (power-of-4 progression capped at 65536 — buckets above this exceed any current model's per-request token count and would create unused time series). Unit: `{token}`. Reasoning tokens are tracked separately via `gen_ai.usage.reasoning_tokens` span attribute on `chat` spans, not as a `gen_ai.token.type` value. |
   | `gen_ai.client.operation.duration` | Histogram | `gen_ai.request.model`, `gen_ai.provider.name`, `gen_ai.operation.name` | LLM inference call duration. Bucket boundaries: [1, 2.5, 5, 10, 15, 30, 45, 60, 90, 120, 180] (custom range for streaming LLM calls that routinely take 30–120s; OTel advisory boundaries max at ~82s which loses granularity for long-running inferences). Unit: `s`. |
   | `gen_ai.execute_tool.duration` | Histogram | `gen_ai.tool.name` | Tool execution duration. Bucket boundaries: [0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 45, 60, 90, 120] (custom range covering sub-second local tools through long-running MCP calls). Unit: `s`. |

   The `gen_ai.*` histogram metrics follow OTel GenAI Semantic Conventions v1.41. They complement the existing `ols_*` counter metrics: `gen_ai.client.token.usage` provides per-request distribution analysis (p50/p95/p99) while `ols_llm_token_sent_total`/`ols_llm_token_received_total` provide cumulative totals. Both are emitted.

2. The `_created` timestamp metadata on all counters must be suppressed (via `disable_created_metrics()`).

3. The `ols_rest_api_calls_total` counter must NOT be incremented for requests to the `/metrics` path.

4. The `ols_response_duration_seconds` histogram must be recorded for all registered application routes, including `/metrics`.

5. The `ols_provider_model_configuration` gauge must be populated at startup from the configuration, before the first Prometheus scrape can occur. The default provider/model pair gets value `1`; all other configured pairs get `0`. If multiple provider entries resolve to the same `(provider_type, model_name)` key, a pair already set to `1` must not be overwritten with `0`.

### Metrics Endpoint

6. The metrics endpoint must be served at `GET /metrics`.

7. The response must use Prometheus text exposition format (`text/plain; version=0.0.4; charset=utf-8`).

8. Access to the metrics endpoint requires a separate permission scope, authorized via the virtual path `/ols-metrics-access`. A user authorized for the main API (`/ols-access`) is not automatically authorized to read metrics.

### Token Counting

9. For each LLM interaction, the service must count input tokens, output tokens, and reasoning tokens using a tokenizer (tiktoken `cl100k_base`).

10. Input tokens are counted when the LLM call starts (from the prompt strings). Output tokens are counted as each text token is yielded. Reasoning tokens are counted separately from output tokens when the LLM emits structured content blocks with `type: "reasoning"` containing `summary` sub-blocks.

11. The number of LLM calls within a single user request must be tracked (relevant for agentic tool-calling loops that invoke the LLM multiple times).

12. Upon completion of an LLM interaction, token counts must be accumulated into the Prometheus counters `ols_llm_token_sent_total`, `ols_llm_token_received_total`, `ols_llm_reasoning_token_total`, and `ols_llm_calls_total`, all labeled by `provider` and `model`.

13. Token counts must also be available per-request for quota enforcement and optionally recorded in the usage history database.

### Tool-Result Inspection Telemetry

13a. [PLANNED: OLS-3928] Service telemetry MUST conform to `openshift/ols/.ai/spec/what/tool-result-inspection.md`.

13b. Each Classic inspection MUST create the contract's `tool_result.inspection` span and attach it to the parent request trace.

13c. The service can add controlled tool, provider, and model identifiers to the contract-defined inspection attributes.

13d. Existing generic LLM instrumentation can observe classifier calls. The service MUST add no feature-specific Prometheus metric.

### Transcript Recording

14. The service must optionally record conversation transcripts as JSON files in a configurable directory.

15. Today, OLS records `ask` when the client omits `mode`. [PLANNED: OLS-5221] Include `metadata.mode` only if the client sent `mode` on this request. Copy the supplied value exactly. Never infer it from a previous turn or the model’s response.

    Each transcript file must contain: metadata (provider, model, user ID, conversation ID, ISO 8601 timestamp), the redacted user query, the LLM response, RAG chunks (as dicts), a truncation flag, merged tool calls and results, and attachments.

16. Transcripts are organized under `{transcripts_storage}/{user_id}/{conversation_id}/{suid}.json`. The user directory is the user ID as-is, except when it cannot serve as a single filesystem path component: its UTF-8 encoding exceeds 255 bytes, path normalization would rewrite it (e.g. `.` or `..`), it contains `/`, or it starts with the reserved `sha256-` prefix; such IDs are replaced by the directory `sha256-<hex SHA-256 digest of the user ID>`, which is deterministic and keeps transcripts associated with the original user ID.

17. Transcript recording is independently enabled or disabled. When disabled, no files are written and a debug log message is emitted. [PLANNED: OLS-1805 -- enhance transcripts with per-request token usage data]

### User Feedback

18. The service must accept user feedback via `POST /v1/feedback`. The request must include `conversation_id`, `user_question`, `llm_response`, and at least one of `sentiment` (integer, must be `-1` or `1`) or `user_feedback` (free-text string).

19. Feedback is stored as individual JSON files in the configured feedback storage directory, each named `{suid}.json` and containing `user_id`, `timestamp`, and all feedback fields.

20. Feedback collection is independently enabled or disabled. When disabled, the `POST` endpoint returns HTTP 403.

21. The feedback status endpoint `GET /v1/feedback/status` must report whether feedback collection is enabled. This endpoint must NOT require authentication.

### Request/Response Logging

22. The service must log HTTP request and response details at DEBUG level, including client host/port, headers, and body content.

23. The following request headers must be redacted (replaced with `XXXXX`) in log output: `authorization`, `proxy-authorization`, `cookie`.

24. The following response headers must be redacted in log output: `www-authenticate`, `proxy-authenticate`, `set-cookie`.

25. When `suppress_metrics_in_log` is enabled and the request path is `/metrics`, the request/response logging middleware must skip logging entirely.

### Continuous Profiling

26. The service must optionally integrate with Pyroscope for continuous CPU profiling. When configured, it registers with the Pyroscope server using application name `lightspeed-service`, with `oncpu=True` and `gil_only=True`.

27. Pyroscope integration is activated only when a URL is provided in `dev_config.pyroscope_url` and the server is reachable. When not configured, no profiling code is loaded and no overhead is incurred.

## Configuration Surface

| Config field path | Type | Default | Purpose |
|---|---|---|---|
| `ols_config.logging_config.app_log_level` | string (log level name) | `info` | Log level for `ols.*` loggers |
| `ols_config.logging_config.lib_log_level` | string (log level name) | `warning` | Log level for root/third-party loggers |
| `ols_config.logging_config.uvicorn_log_level` | string (log level name) | `warning` | Log level for Uvicorn HTTP server |
| `ols_config.logging_config.suppress_metrics_in_log` | bool | `false` | Suppress `/metrics` requests from debug logs |
| `ols_config.user_data_collection.feedback_disabled` | bool | `true` | Disable user feedback collection |
| `ols_config.user_data_collection.feedback_storage` | string (path) | _(none)_ | Directory for feedback JSON files (required when enabled) |
| `ols_config.user_data_collection.transcripts_disabled` | bool | `true` | Disable transcript recording |
| `ols_config.user_data_collection.transcripts_storage` | string (path) | _(none)_ | Directory for transcript JSON files (required when enabled) |
| `dev_config.pyroscope_url` | string (URL) | _(none)_ | Pyroscope server URL; omit to disable profiling |

## Constraints

1. Existing metrics use the `ols_` prefix. New OTel semantic convention metrics use their standard prefix: `gen_ai.` for GenAI metrics, `mcp.` for MCP metrics (planned). No other prefix is permitted.
2. The six redacted header names (`authorization`, `proxy-authorization`, `cookie`, `www-authenticate`, `proxy-authenticate`, `set-cookie`) are defined as frozen sets and must not be logged in plaintext under any log level.
3. Enabling feedback or transcripts without providing the corresponding `*_storage` path is a validation error at startup.
4. Sentiment values are restricted to exactly `-1` or `1`; any other integer is rejected with a validation error.
5. The feedback `POST` endpoint requires authentication (via `/ols-access`); the feedback `GET /status` endpoint does not.
6. The metrics endpoint permission scope (`/ols-metrics-access`) is independent of the main API scope (`/ols-access`).

## Planned Changes

- [PLANNED: OLS-1279] Subsumed by `gen_ai.client.operation.duration` histogram which measures isolated LLM call duration. The existing `ols_response_duration_seconds` measures total HTTP request handling time (different scope).
- [PLANNED: OLS-1805] Transcripts should be enhanced to include per-request token usage (input, output, reasoning token counts).
- [PLANNED] Streaming metrics `gen_ai.client.operation.time_to_first_chunk` and `gen_ai.client.operation.time_per_output_chunk` (Histogram, unit `s`) for OLS when streaming is the default path.
- [PLANNED] MCP metrics `mcp.client.operation.duration` and `mcp.client.session.duration` (Histogram, unit `s`) pending sufficient usage data.
- [PLANNED: OLS-3928] Add tool-result inspection spans and controlled logs without new Prometheus metrics.
