# Query Pipeline — Architecture

OLS owns the HTTP and SSE contracts. [Lightspeed Agent Base](https://github.com/openshift/lightspeed-agent-base) owns model invocation, the tool loop, tool-result inspection, history compaction, and approval and continuation state machines.

## Startup

`ols/app/main.py` initializes executors through `ols/src/llms/agent_executors.py`. There is one executor per configured `(provider, model)` route in `config.agent_executors`, with shared approval and continuation stores per process. Readiness probes the default executor through `batch_query()`; neither endpoint creates executors on demand.

## Request flow

1. `ols/app/endpoints/ols.py` and `streaming_ols.py` authenticate the caller, validate the requested route, and check quota. `DocsSummarizer` prepares the user prompt, attachments, system instructions, RHOKP guidance, admitted tools, and structured prior turns as `ProviderQueryOptions`.
2. `/v1/query` calls Base `batch_query()`. `/v1/streaming_query` calls Base `streaming_query()`. `ols/src/query_helpers/agent_stream.py` maps Base events to OLS chunks. The streaming endpoint owns SSE framing; it does not replay the final result as a second answer.
3. Both paths use `InvocationUsage` for request-level quota accounting, including reported usage on failure or disconnect. A successful terminal result supplies the response token counts and citations. Usage never reported by the provider cannot be recovered on cancellation.
4. If Base returns changed compacted prior history, OLS persists it before appending the current turn once. No history rewrite occurs for an unchanged or absent compacted history. Conversation storage remains OLS-owned.

## Interaction and filesystem boundaries

Approval and Stop/Continue decisions are submitted through authenticated endpoints and delivered to the original request via Base's owner-bound stores. The decision must reach the process holding the pending request. The original stream reports the outcome.

`ols_config.executor_scratch_dir` is optional. When configured, OLS validates the writable root at startup and gives each request a temporary subdirectory for its lifetime, including pauses. Without it, OLS creates no temporary directory. OLS does not enable host shell tools or disk offload. Native [skills](../what/skills.md) use a separate directory with a compatible Base version.
