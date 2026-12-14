"""Handlers for tool approval decision endpoints."""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from lightspeed_agent_core.execution_types import (
    ContinuationResponse,
    ToolApprovalResponse,
)
from lightspeed_agent_core.interaction.pending_response import ResponseSetResult
from pydantic import BaseModel

from ols import config
from ols.app.models.models import (
    ErrorResponse,
    ForbiddenResponse,
    ToolApprovalDecisionRequest,
    UnauthorizedResponse,
)
from ols.src.auth.auth import get_auth_dependency

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tool-approvals", tags=["tool-approvals"])
auth_dependency = get_auth_dependency(config.ols_config, virtual_path="/ols-access")

submit_approval_responses: dict[int | str, dict[str, Any]] = {
    200: {"description": "Approval decision applied successfully"},
    401: {
        "description": "Missing or invalid credentials provided by client",
        "model": UnauthorizedResponse,
    },
    403: {
        "description": "Client does not have permission to access resource",
        "model": ForbiddenResponse,
    },
    404: {
        "description": "Approval request not found",
        "model": ErrorResponse,
    },
    409: {
        "description": "Approval request already resolved",
        "model": ErrorResponse,
    },
}


@router.post(
    "/decision",
    status_code=status.HTTP_200_OK,
    responses=submit_approval_responses,
)
async def submit_tool_approval_decision(
    request: ToolApprovalDecisionRequest,
    auth: tuple[str, str, bool, str] = Depends(auth_dependency),
) -> None:
    """Submit user decision for a pending tool approval request."""
    user_id, _, _, _ = auth

    executor = next(iter(config.agent_executors.values()), None)
    result = (
        executor.submit_interaction_response(
            request_id=request.approval_id,
            owner_id=user_id,
            response=(
                ToolApprovalResponse.APPROVE
                if request.approved
                else ToolApprovalResponse.REJECT
            ),
        )
        if executor is not None
        else ResponseSetResult.NOT_FOUND
    )
    match result:
        case ResponseSetResult.APPLIED:
            return
        case ResponseSetResult.NOT_FOUND:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "response": "Approval request not found",
                    "cause": f"No pending approval for approval_id {request.approval_id}",
                },
            )
        case ResponseSetResult.ALREADY_RESOLVED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "response": "Approval request already resolved",
                    "cause": f"Approval {request.approval_id} was already resolved",
                },
            )


class ContinuationDecisionRequest(BaseModel):
    """Decision for a paused query."""

    request_id: str
    decision: ContinuationResponse


continuation_router = APIRouter(prefix="/continuations", tags=["continuations"])


@continuation_router.post(
    "/decision",
    responses={
        404: {"description": "Continuation request not found", "model": ErrorResponse},
        409: {
            "description": "Continuation request already resolved",
            "model": ErrorResponse,
        },
    },
)
async def submit_continuation_decision(
    request: ContinuationDecisionRequest,
    auth: tuple[str, str, bool, str] = Depends(auth_dependency),
) -> None:
    """Acknowledge a Stop or Continue decision on the original stream."""
    executor = next(iter(config.agent_executors.values()), None)
    result = (
        executor.submit_interaction_response(
            request_id=request.request_id, owner_id=auth[0], response=request.decision
        )
        if executor is not None
        else ResponseSetResult.NOT_FOUND
    )
    if result is ResponseSetResult.NOT_FOUND:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "response": "Continuation request not found",
                "cause": f"No pending continuation for request_id {request.request_id}",
            },
        )
    if result is ResponseSetResult.ALREADY_RESOLVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "response": "Continuation request already resolved",
                "cause": f"Continuation {request.request_id} was already resolved",
            },
        )
