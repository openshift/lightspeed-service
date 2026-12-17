"""Exercise OLS HTTP decision routes with Base's real pending stores."""

from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from lightspeed_agent_core.execution_types import ContinuationResponse
from lightspeed_agent_core.executor import AgentExecutor

from ols import config
from ols.constants import DEFAULT_USER_UID
from ols.src.llms import agent_executors


@pytest.fixture
def client_and_stores(monkeypatch, tmp_path):
    """Start OLS normally and retain the stores passed to its real executors."""
    source = Path("tests/config/config_for_integration_tests.yaml")
    scratch = tmp_path / "ols-scratch"
    scratch.mkdir()
    config_file = tmp_path / "ols.yaml"
    config_file.write_text(
        source.read_text(encoding="utf-8").replace(
            "\nols_config:\n", f"\nols_config:\n  executor_scratch_dir: {scratch}\n", 1
        ),
        encoding="utf-8",
    )
    config.reload_from_yaml_file(str(config_file))
    # This HTTP test only needs the default route; the shared fixture also
    # contains legacy providers used by configuration tests.
    name = config.ols_config.default_provider
    monkeypatch.setattr(
        config.llm_config, "providers", {name: config.llm_config.providers[name]}
    )
    from ols.app.main import app  # pylint: disable=import-outside-toplevel

    constructor = Mock(wraps=AgentExecutor)
    monkeypatch.setattr(agent_executors, "AgentExecutor", constructor)
    with TestClient(app) as client:
        stores = constructor.call_args_list[0].kwargs
        assert stores["filesystem"].artifacts_dir == scratch.resolve()
        skills_dir = stores["filesystem"].skills_dir
        assert (skills_dir / "node-not-ready" / "SKILL.md").is_file()
        assert not stores["filesystem"].allow_host_tools
        assert not list(scratch.iterdir())
        yield client, stores


@pytest.mark.parametrize(
    "decision", [True, False, ContinuationResponse.STOP, ContinuationResponse.CONTINUE]
)
def test_decision_routes(client_and_stores, decision):
    """An authenticated POST resolves exactly one pending decision."""
    client, stores = client_and_stores
    if isinstance(decision, bool):
        path = "/v1/tool-approvals/decision"
        payload = {"approval_id": "pending", "approved": decision}
        store = stores["approval_store"]
    else:
        path = "/v1/continuations/decision"
        payload = {"request_id": "pending", "decision": decision.value}
        store = stores["continuation_store"]

    missing = client.post(path, json=payload)
    assert missing.status_code == 404
    assert client.portal is not None
    if not isinstance(decision, bool):
        assert missing.json() == {
            "detail": {
                "response": "Continuation request not found",
                "cause": "No pending continuation for request_id pending",
            }
        }
        client.portal.call(
            partial(store.register, request_id="pending", owner_id="another-user")
        )
        wrong_owner = client.post(path, json=payload)
        assert wrong_owner.status_code == 404
        assert wrong_owner.json() == missing.json()
        # Use a fresh ID for the authenticated owner's decision.
        payload["request_id"] = "owned"
    request_id = payload.get("request_id", "pending")
    client.portal.call(
        partial(store.register, request_id=request_id, owner_id=DEFAULT_USER_UID)
    )
    reply = client.post(path, json=payload)
    assert reply.status_code == 200
    assert reply.json() is None
    duplicate = client.post(path, json=payload)
    assert duplicate.status_code == 409
    if not isinstance(decision, bool):
        assert duplicate.json() == {
            "detail": {
                "response": "Continuation request already resolved",
                "cause": "Continuation owned was already resolved",
            }
        }
    assert (
        client.portal.call(
            partial(store.wait, request_id=request_id, timeout_seconds=1)
        )
        is decision
    )
