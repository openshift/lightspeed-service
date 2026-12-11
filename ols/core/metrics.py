"""Prometheus collectors for agent execution."""

from prometheus_client import Histogram

gen_ai_client_token_usage = Histogram(
    "gen_ai_client_token_usage",
    "Per-request token usage distribution (OTel GenAI semantic conventions)",
    [
        "gen_ai_operation_name",
        "gen_ai_token_type",
        "gen_ai_request_model",
        "gen_ai_provider_name",
    ],
    buckets=(1, 4, 16, 64, 256, 1024, 4096, 16384, 65536),
)

gen_ai_client_operation_duration_seconds = Histogram(
    "gen_ai_client_operation_duration_seconds",
    "LLM inference call duration (OTel GenAI semantic conventions)",
    ["gen_ai_request_model", "gen_ai_provider_name", "gen_ai_operation_name"],
    buckets=(1, 2.5, 5, 10, 15, 30, 45, 60, 90, 120, 180),
)

gen_ai_execute_tool_duration_seconds = Histogram(
    "gen_ai_execute_tool_duration_seconds",
    "Tool execution duration (OTel GenAI semantic conventions)",
    ["gen_ai_tool_name"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 45, 60, 90, 120),
)
