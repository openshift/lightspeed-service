# Query Processing

## Request preparation

OLS authenticates the caller, validates the conversation ID and any requested provider/model, and checks available quota before execution. Invalid provider/model selections return `422`. OLS applies configured redaction to query and attachment content before forwarding it. Valid attachments are formatted into the current user prompt; the original query without attachments is preserved separately for transcript storage.

OLS assembles the system prompt, retrieval guidance, admitted tools, and conversation context for the selected startup executor. Previous conversation turns are structured separately from the current prompt. Native [skills](skills.md), when supported by the pinned Base version, are discovered and read on demand rather than selected or injected by OLS.

## Execution and response

- `POST /v1/query` waits for a Base batch result and returns the established JSON response.
- `POST /v1/streaming_query` sends SSE with the existing text/JSON framing. OLS forwards applicable text, reasoning, tool calls/results, approval prompts, continuation prompts, skill loads, and compaction events. A successful terminal result completes the stream without replaying the answer.
- Base owns the model/tool loop, response token limits, tool-result inspection, and compaction. OLS passes the full configured context window and response cap to Base. Base fits the assembled initial request: required instructions, query, attachments, tools and skill metadata first, then RAG in retrieval order, then prior turns. Required content is never truncated. Overflow maps to HTTP 413 or an SSE error without a success end event. OLS does not enforce a separate prompt or per-round execution budget.
- A tool-result safety inspection failure is surfaced as a neutral public error, without exposing the inspected content or classifier details. OLS does not send a successful terminal event for a failed stream.
- Approval and continuation decisions go to authenticated endpoints and resume or finalize the original run; their results are not returned as a new query response.

## History and accounting

On completion, OLS persists any changed compacted prior history returned by Base and appends the current turn once. An unchanged or absent compacted history does not cause a rewrite. The response exposes usage from the terminal result. OLS debits recorded invocation usage once on unwind, including reported usage on failure or disconnect. Per-model-call quota gating is a separate follow-up (OLS-5061).

See [Query pipeline](../how/query-pipeline.md) for the implementation and [Conversation history](conversation-history.md) for storage behavior.
