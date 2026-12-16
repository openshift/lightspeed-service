# Chat on the Shared Execution Core

[PLANNED: OLS-4671] Not implemented. The service stops running its own tool-calling loop and runs Stage 7 of the query pipeline on the shared DeepAgents execution core library (`lightspeed-agent-core`, placeholder name). Cross-repo contract (authoritative for integration and shared behavior): workspace `.ai/spec/what/unified-execution-core.md`; decision: workspace `.ai/spec/decisions/0053-shared-deepagents-execution-core.md`.

This file defines the service-side rules. Where it conflicts with existing rules in other service specs, this file wins for the post-cutover state, and those rules carry `[PLANNED: OLS-4671]` markers pointing here.

## Behavioral Rules

### Responsibilities

1. After cutover the service MUST NOT contain an agent loop. Stage 7 (LLM generation with tool calling) MUST call the core. The service keeps:
   - stages 1–2 (validation, redaction, attachments)
   - retrieval: BYOK RAG chunks (top-k, score cutoff, multi-index merge, URL deduplication), skill matching, tool filtering
   - prompt composition
   - quota, existing conversation history management and endpoints (rule 6a), transcripts and feedback
   - the REST/SSE API
   - the pending-decision store and the decision endpoint
2. The service MUST build the core agent with the chat profile:
   - Tools: the MCP tools it resolved and filtered for the request, plus `search_openshift_documentation` when OKP/Solr is configured.
   - Backend: an in-memory request-scoped backend. No `execute`, `write_file` or `edit_file`; no subagents; no DeepAgents skills middleware.
   - Prompt and messages: the composed system prompt, retrieved RAG context, matched skill content and conversation history prepared by the service as today (rule 6a).
3. The service MUST pass the model's context window (`context_window_size`) to the core for models without a LangChain model profile, so DeepAgents' default thresholds can be computed. No other context-management settings are passed.
4. Provider construction moves to the core's model router. The service maps each configured `llm_providers[]` entry to a core route. The `olsconfig.yaml` provider schema does not change, and every currently supported provider type MUST map to a route.

### Removed behavior

5. The service MUST remove:
   - token-budget truncation of RAG chunks; preserve the budget calculation and configuration needed for existing history preparation
   - the prompt-length check before the provider call (`PromptTooLongError` raised by the token handler)
   - the tool budget, per-round cap and tiered truncation
   - the large-output offload (`offloaded_content.py`, `cleanup_offload_storage()`)
   - the Classic tool-calling loop (`DocsSummarizer` / `LLMExecutionAgent` orchestration)
6. DeepAgents eviction and summarization manage context within each run.
6a. **Conversation history.** Keep the existing cache, endpoints, stored turn format, history budgeting, truncation, compression and related settings. Pass the prepared history into a fresh DeepAgents run. Do not use a DeepAgents checkpointer or write its summaries, intermediate tool messages or graph state back to the cache.
7. **Config compatibility:** `ols_config.tool_round_cap_fraction` and `ols_config.offload_storage_path` remain accepted and validated, have no effect, and log a one-time deprecation warning when set. `ols_config.history_compression_enabled` and the `tool_budget_ratio` reserve used to calculate the history budget remain effective.

### Streaming

8. The service MUST map core events to the existing SSE contract (`what/api.md`) without changing event names, payloads, plain-text formats, or ordering rules.
9. Keep the existing service history-compression events. Map the core's in-run summary events to the same `history_compression_start` (`status: started`) and `history_compression_end` (`status: completed`, `duration_ms`) payloads. Start is emitted before the summary model call; the completion event is emitted only on success. Route summary failures through existing stream error handling (workspace rule 17).
10. `skill_selected` stays a service event from skill matching.
11. Streamed reasoning continues to be accumulated into the stored plain-string response.

### Context overflow

12. Map unrecoverable overflow from either DeepAgents or the provider to the existing `ContextWindowExceeded` handling: HTTP 413 for `/v1/query` and the streaming `error` event, with the same “Prompt is too long” body and plain-text form.
12a. Keep existing service history preparation, but do not add an assembled-prompt preflight size check or trim RAG chunks to a token budget. The parity gate measures overflow rates and evaluation impact.

### Tool execution

13. The service MUST enable the core's tool retries with the current policy (`what/tools.md` rules 11–13).
14. Inspection, wrapping and redaction use the core (sandbox implementation):
    - Each result is inspected individually.
    - Any failure immediately stops the whole run, including when parallel siblings pass inspection, emits the fixed inspection-failure `error` event and ends the stream (HTTP 500 for `/v1/query`). A sibling result that was already accepted and streamed is not retracted; rejected or pending results are not streamed and no further agent or finalization call runs.
    - The all-or-nothing concurrent-round rule (`what/tools.md` rule 18c) is superseded.
    - Rejected content MUST NOT enter SSE, history, or transcripts. A completed native tool span may keep the raw (sanitized) result even if inspection later rejects it. This requires compliance sign-off before cutover.
15. **Run timeout:** the service passes `TOOL_CALL_ROUND_TIMEOUT` multiplied by the effective turn limit to the core's cooperative run timeout, restarted on each Continue. The clock pauses while awaiting approval or continuation decisions. When the timeout is reached, the service returns today's user-facing timeout message.

### Approval

16. The service MUST supply the core's `ApprovalMiddleware` with an approver implementing today's approval contract (`what/tools.md` rules 27–31):
    - `approval_required`
    - `POST /v1/tool-approvals/decision` with `approval_id`
    - 404/409 semantics
    - `tools_approval.approval_timeout`
    - pending-state cleanup

    The approval strategy (`never`, `always`, `tool_annotations`) is evaluated per call. LangGraph human-in-the-loop interrupts and checkpointers MUST NOT be used.

### Turn limit and continuation

17. The service supplies the effective step-block size (`what/agent-modes.md` rule 12). Turns are native LangGraph steps, not model calls. Chat pauses before the fixed recursion ceiling; a completed run returns normally without a continuation decision.
18. When the live graph reaches its current pause threshold with work remaining:
    - The service MUST register a pending continuation and emit `continuation_required` with `continuation_id`, `turns_used` and `turn_limit`.
    - The wait is bounded by `tools_approval.approval_timeout`. On expiry the run takes the Stop path (rule 21).
    - A disconnect cancels the request. Pending continuations are cleaned up when resolved, expired or cancelled.
18a. **Pauses are single-stream.** Approval and continuation waits exist only inside the live request. They do not survive a disconnect or a pod restart and cannot be resumed later.
18b. **Non-streaming.** `/v1/query` cannot prompt the user. At the turn limit it MUST take the Stop path immediately, without registering a continuation.
19. The decision arrives on `POST /v1/tool-approvals/decision` with `continuation_id` and `approved`: `true` means Continue, `false` means Stop.
20. **Continue** advances the pause threshold by one step block and resumes the same graph in the same stream. The step count and hard ceiling do not reset. Both decision paths use the core's shared sandbox progress capture (workspace rule 32a); Continue does not rebuild the graph from that capture.
21. **Stop** makes one quota-gated final model call with tool calling disabled, using the existing per-provider mechanisms (`what/agent-modes.md` rule 13) and the sandbox's captured progress. The answer states what may be incomplete. If quota is exhausted, skip the call and return the existing quota error (rule 22a).
    - If tool calls are still returned, they are ignored and the stream ends with a fixed turn-limit message.
    - The final answer streams as `token`/`reasoning` events followed by `end`.

### Usage and observability

22. Quota MUST be deducted from the core's usage for all model calls of the request: agent turns, the Stop final answer, summarization, and inspection classifier calls.
22a. **Quota enforcement.** The existing soft cap (`what/quota.md` rules 3–4e) applies to every model call: the service supplies a quota gate that the core calls before each model call, and debits after each call rather than once per request. When the gate reports exhausted quota, the run stops with the existing quota error. Continue grants turns, not quota; with quota exhausted, the Stop final answer is skipped and the quota error is returned.
23. GenAI spans come from the core and are exported only when OTLP export is configured. Prometheus metrics, transcripts and feedback stay in the service.

### Dependency

24. The service MUST consume the core as a hash-pinned HTTPS direct-URL requirement to the GitHub release sdist, with only the provider extras the service supports. It MUST add the core's build backend to `.konflux/requirements-build.txt`.

## Constraints

1. No `olsconfig.yaml`, OLSConfig, or operator change is required. The only API additions are `continuation_required` and `continuation_id`.
2. Cutover is a single release with no feature flag. lightspeed-console ships the continuation prompt in the same release.
3. Cutover is blocked until the workspace parity gate passes (workspace `unified-execution-core.md` rules 39–42).

## Planned Changes

| Ticket | Summary |
|---|---|
| OLS-4671 | Run Stage 7 on the shared DeepAgents execution core; keep service history handling; remove in-run tool budget, offload and the Classic loop; add turn-limit continuation |
