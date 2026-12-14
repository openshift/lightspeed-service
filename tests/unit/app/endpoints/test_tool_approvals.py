"""Verify OLS decision handlers against Base's pending-response stores."""

from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from lightspeed_agent_core.execution_types import (
    ContinuationResponse,
    DeepAgentsFilesystemPolicy,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.interaction.pending_response import (
    InMemoryPendingResponseStore,
)
from lightspeed_agent_core.providers.model_config import ModelParameters
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute

from ols import config
from ols.app.models.models import ToolApprovalDecisionRequest

config.ols_config.authentication_config.module = "k8s"

from ols.app.endpoints import tool_approvals  # noqa: E402


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision", [True, False, ContinuationResponse.CONTINUE, ContinuationResponse.STOP]
)
async def test_submit_interaction_decision(decision, monkeypatch, tmp_path):
    """Wrong owners cannot resolve a pending request; the owner can resolve it once."""
    approval_store = InMemoryPendingResponseStore()
    continuation_store = InMemoryPendingResponseStore()
    create_model = Mock(
        side_effect=AssertionError("Decision handlers must not create a model")
    )
    executor = AgentExecutor(
        mode="chat",
        filesystem=DeepAgentsFilesystemPolicy(
            startup_input_dir=tmp_path,
            artifacts_dir=tmp_path,
            inherit_shell_env=False,
            allow_host_tools=False,
        ),
        model_route=ResolvedModelRoute(
            route="test",
            model="test",
            create_model=create_model,
            model_parameters=ModelParameters(model="test"),
            telemetry_provider="test",
            structured_output_method="json_schema",
        ),
        approval_store=approval_store,
        continuation_store=continuation_store,
    )
    monkeypatch.setattr(config, "agent_executors", {("test", "test"): executor})
    if isinstance(decision, bool):
        store = approval_store
        request = ToolApprovalDecisionRequest(approval_id="pending", approved=decision)
        handler = tool_approvals.submit_tool_approval_decision
    else:
        store = continuation_store
        request = tool_approvals.ContinuationDecisionRequest(
            request_id="pending", decision=decision
        )
        handler = tool_approvals.submit_continuation_decision
    owner = ("owner", "username", False, "token")
    with pytest.raises(HTTPException) as unknown:
        await handler(request, owner)
    assert unknown.value.status_code == 404

    store.register(request_id="pending", owner_id="owner")
    with pytest.raises(HTTPException) as wrong_owner:
        await handler(request, ("other-user", "username", False, "token"))
    assert wrong_owner.value.status_code == 404

    await handler(request, owner)
    with pytest.raises(HTTPException) as duplicate:
        await handler(request, owner)
    assert duplicate.value.status_code == 409
    assert await store.wait(request_id="pending", timeout_seconds=1) is decision
    create_model.assert_not_called()
