"""Unit tests for approval module."""

import asyncio

import pytest

from ols.app.models.config import ApprovalType
from ols.core import approval as approval_module
from ols.core.approval import (
    InMemoryPendingApprovalStore,
    PendingApprovalStoreBase,
    create_pending_approval_store,
    get_approval_decision,
    is_approval_enabled,
    need_validation,
    normalize_tool_annotation,
    register_pending_approval,
    set_approval_decision,
)


@pytest.fixture(scope="function")
def pending_store() -> PendingApprovalStoreBase:
    """Create an isolated approval store."""
    return create_pending_approval_store()


def test_create_pending_approval_store_returns_in_memory_store() -> None:
    """Test factory currently returns in-memory implementation."""
    assert isinstance(create_pending_approval_store(), InMemoryPendingApprovalStore)


@pytest.mark.asyncio
async def test_pending_approval_store_crud(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test add/get/delete lifecycle for in-memory approval store."""
    store = pending_store
    approval_id = "approval-1"

    pending = store.add(approval_id, "test-user")
    assert pending.approval_id == approval_id
    assert pending.user_id == "test-user"
    assert store.get(approval_id) is pending
    assert store.delete(approval_id) is True
    assert store.get(approval_id) is None
    assert store.delete(approval_id) is False


@pytest.mark.asyncio
async def test_get_approval_decision_returns_true_when_approved(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test approval decision waiter returns True when approved."""
    store = pending_store
    approval_id = "approval-2"
    register_pending_approval(approval_id, "test-user", store=pending_store)

    wait_task = asyncio.create_task(
        get_approval_decision(approval_id, 1, store=pending_store)
    )
    await asyncio.sleep(0)

    assert (
        set_approval_decision(approval_id, "test-user", True, store=pending_store)
        == "applied"
    )
    assert await wait_task == "approved"
    assert store.get(approval_id) is None


@pytest.mark.asyncio
async def test_get_approval_decision_returns_rejected_when_denied(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test approval decision waiter returns rejected when denied."""
    store = pending_store
    approval_id = "approval-rejected"
    register_pending_approval(approval_id, "test-user", store=pending_store)

    wait_task = asyncio.create_task(
        get_approval_decision(approval_id, 1, store=pending_store)
    )
    await asyncio.sleep(0)

    assert (
        set_approval_decision(approval_id, "test-user", False, store=pending_store)
        == "applied"
    )
    assert await wait_task == "rejected"
    assert store.get(approval_id) is None


@pytest.mark.asyncio
async def test_get_approval_decision_returns_false_on_timeout(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test approval decision waiter returns False when timeout occurs."""
    store = pending_store
    approval_id = "approval-timeout"
    register_pending_approval(approval_id, "test-user", store=pending_store)

    result = await get_approval_decision(
        approval_id, timeout_seconds=0, store=pending_store
    )
    assert result == "timeout"
    assert store.get(approval_id) is None


@pytest.mark.asyncio
async def test_get_approval_decision_returns_false_on_wait_error(
    pending_store: PendingApprovalStoreBase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test approval decision waiter fails closed on unexpected wait errors."""

    async def _raise_runtime_error(*args: object, **kwargs: object) -> None:
        awaitable = args[0]
        awaitable.close()
        raise RuntimeError("wait failure")

    monkeypatch.setattr(approval_module.asyncio, "wait_for", _raise_runtime_error)

    store = pending_store
    approval_id = "approval-error"
    register_pending_approval(approval_id, "test-user", store=pending_store)

    result = await get_approval_decision(
        approval_id, timeout_seconds=1, store=pending_store
    )
    assert result == "error"
    assert store.get(approval_id) is None


@pytest.mark.asyncio
async def test_get_approval_decision_returns_error_when_row_missing(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test waiter returns error when approval row is missing."""
    approval_id = "approval-missing"
    assert (
        await get_approval_decision(approval_id, timeout_seconds=1, store=pending_store)
        == "error"
    )


@pytest.mark.asyncio
async def test_set_approval_decision_states(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test set_approval_decision return states."""
    store = pending_store

    assert (
        set_approval_decision("missing", "test-user", True, store=pending_store)
        == "not_found"
    )

    pending = store.add("approval-3", "test-user")
    assert (
        set_approval_decision("approval-3", "test-user", False, store=pending_store)
        == "applied"
    )
    assert pending.decision is False
    assert (
        set_approval_decision("approval-3", "test-user", True, store=pending_store)
        == "already_resolved"
    )


@pytest.mark.asyncio
async def test_set_approval_decision_user_mismatch(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """Test user_id mismatch returns not_found to prevent enumeration."""
    store = pending_store
    store.add("approval-owned", "owner-user")

    assert (
        set_approval_decision("approval-owned", "other-user", True, store=pending_store)
        == "not_found"
    )

    pending = store.get("approval-owned")
    assert pending is not None
    assert pending.decision is None


def test_normalize_tool_annotation_variants() -> None:
    """Test annotation normalization for nested and direct payloads."""
    assert normalize_tool_annotation(None) == {}
    assert normalize_tool_annotation({}) == {}
    assert normalize_tool_annotation({"annotations": {"readOnlyHint": True}}) == {
        "readOnlyHint": True
    }
    assert normalize_tool_annotation({"readOnlyHint": False}) == {"readOnlyHint": False}


@pytest.mark.parametrize(
    ("streaming", "approval_type", "expected"),
    [
        (False, ApprovalType.ALWAYS, True),
        (True, ApprovalType.NEVER, False),
        (True, ApprovalType.ALWAYS, True),
        (True, ApprovalType.TOOL_ANNOTATIONS, True),
        (True, ApprovalType.ALWAYS.value, True),
    ],
)
def test_is_approval_enabled(
    streaming: bool, approval_type: ApprovalType | str, expected: bool
) -> None:
    """Test approval enablement policy."""
    assert is_approval_enabled(streaming, approval_type) is expected


def test_need_validation_policies() -> None:
    """Test per-tool validation policy combinations."""
    # Non-streaming still validates when approval is enabled.
    assert need_validation(False, ApprovalType.ALWAYS, None) is True

    # Streaming + ALWAYS always validates.
    assert need_validation(True, ApprovalType.ALWAYS, None) is True

    # Streaming + TOOL_ANNOTATIONS defaults to validate when annotation missing.
    assert need_validation(True, ApprovalType.TOOL_ANNOTATIONS, None) is True
    assert need_validation(True, ApprovalType.TOOL_ANNOTATIONS, {}) is True

    # readOnlyHint=True skips validation.
    assert (
        need_validation(
            True,
            ApprovalType.TOOL_ANNOTATIONS,
            {"annotations": {"readOnlyHint": True}},
        )
        is False
    )
    assert (
        need_validation(
            True,
            ApprovalType.TOOL_ANNOTATIONS,
            {"readOnlyHint": True},
        )
        is False
    )

    # Non-boolean readOnlyHint does not disable validation.
    assert (
        need_validation(
            True,
            ApprovalType.TOOL_ANNOTATIONS,
            {"readOnlyHint": "true"},
        )
        is True
    )


@pytest.mark.asyncio
async def test_cancelled_approval_wait_removes_pending_entry(
    pending_store: PendingApprovalStoreBase,
) -> None:
    """A disconnected caller leaves no pending approval behind."""
    approval_id = "cancelled-approval"
    register_pending_approval(approval_id, "test-user", store=pending_store)
    task = asyncio.create_task(
        get_approval_decision(approval_id, 60, store=pending_store)
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pending_store.get(approval_id) is None
