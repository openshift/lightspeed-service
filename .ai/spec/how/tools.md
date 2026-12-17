# Tools — Architecture

## OLS admission

OLS resolves MCP server configuration and request headers, discovers tools, and applies the inclusion and filtering rules before invoking Base. Authenticated caller identity and request-supplied MCP headers are handled by OLS, not by the model. Optional Tools RAG filters generic tool definitions. RHOKP discovery and readiness are OLS-owned; `ols/src/tools/rhokp.py` applies the cluster and ROSA filters and wraps the admitted documentation tool via Base.

Only the name of the actually wrapped RHOKP tool is registered as trusted. A generic tool with a colliding name does not become trusted. Trusted classification bypass does not bypass redaction or tool-result wrapping.

## Base execution and safety

`DocsSummarizer` passes admitted tools and their policies to the startup-created executor. Base owns the model/tool loop, tool calls and results, approval pauses, and tool-result safety. OLS translates Base events at `ols/src/query_helpers/agent_stream.py` and returns a neutral public error if Base reports that inspection failed. The service does not run its own classifier or expose inspection diagnostics in responses.

## Interaction

`ols/app/endpoints/tool_approvals.py` authenticates decisions and calls the shared approval and continuation stores. Approval requests and Stop/Continue requests are owner-bound and scoped to the request holding the pause. Unknown or wrong-owner identifiers return `404`; an already-resolved decision returns `409`. The original SSE stream carries the execution outcome. Continue resumes the existing run; Stop requests finalization rather than replaying the query.

## Skills and scratch

Read-only skill discovery is separate from host filesystem and shell tools; see [Skills](../what/skills.md). OLS passes query-scoped scratch when configured, but does not enable host tools or disk offload. There are no OLS disk-offload search/read tools in this execution path.
