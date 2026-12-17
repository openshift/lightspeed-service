"""REST API routers."""

from fastapi import FastAPI

from ols.app.endpoints import (
    authorized,
    conversations,
    feedback,
    health,
    mcp_apps,
    mcp_client_headers,
    ols,
    streaming_ols,
    tool_approvals,
)
from ols.app.metrics import metrics


def include_routers(app: FastAPI) -> None:
    """Include FastAPI routers for different endpoints.

    Args:
        app: The `FastAPI` app instance.
    """
    app.include_router(ols.router, prefix="/v1")
    app.include_router(streaming_ols.router, prefix="/v1")
    app.include_router(mcp_client_headers.router, prefix="/v1")
    app.include_router(mcp_apps.router, prefix="/v1")
    app.include_router(tool_approvals.router, prefix="/v1")
    app.include_router(tool_approvals.continuation_router, prefix="/v1")
    app.include_router(feedback.router, prefix="/v1")
    app.include_router(conversations.router, prefix="/v1")
    app.include_router(health.router)
    app.include_router(metrics.router)
    app.include_router(authorized.router)
