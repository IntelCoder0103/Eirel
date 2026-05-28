"""Tests for the graph-checkpoint internal router + manifest env injection.

The owner_api tests in this codebase call FastAPI handlers directly
rather than using TestClient — so do these. Auth (the
``require_internal_service_token`` dependency) is exercised via the
real FastAPI app in a focused TestClient test at the bottom.
"""
from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from shared.common.database import Database
from shared.common.models import (
    ConversationThread,
    GraphCheckpoint,
    ManagedDeployment,
    ManagedMinerSubmission,
)
from control_plane.owner_api.dependencies import CheckpointAuth
from control_plane.owner_api.routers.checkpoints import (
    CheckpointWriteRequest,
    delete_thread_checkpoints,
    read_checkpoint_history,
    read_latest_checkpoint,
    write_checkpoint,
)

# Trusted (internal-token) caller — bypasses the per-deployment binding,
# matching the orchestrator's cross-deployment access.
_TRUSTED = CheckpointAuth(deployment_id=None)


# -- Fixtures ---------------------------------------------------------------


def _make_db(tmp_path) -> Database:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'ckpt.db'}")
    db.create_all()
    return db


def _seed_deployment(session, *, deployment_id: str = "deploy-1") -> str:
    """Seed a minimal submission + deployment row pair so the router accepts writes."""
    submission_id = str(uuid4())
    session.add(
        ManagedMinerSubmission(
            id=submission_id,
            miner_hotkey="5HotkeyMiner",
            submission_seq=1,
            family_id="general_chat",
            status="deployed",
            artifact_id=str(uuid4()),
            manifest_json={"runtime": {"kind": "graph"}},
            archive_sha256="0" * 64,
            submission_block=0,
        )
    )
    session.add(
        ManagedDeployment(
            id=deployment_id,
            submission_id=submission_id,
            miner_hotkey="5HotkeyMiner",
            family_id="general_chat",
            deployment_revision=str(uuid4()),
            image_ref="img:test",
            endpoint="http://miner.test:8080",
            status="active",
            health_status="healthy",
            placement_status="placed",
        )
    )
    session.commit()
    return deployment_id


def _make_request(*, db, namespace: str | None = None) -> SimpleNamespace:
    """Fake FastAPI Request carrying app.state.services + the namespace header."""
    services = SimpleNamespace(db=db)
    headers = {}
    if namespace is not None:
        headers["X-Eirel-Checkpoint-Namespace"] = namespace
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=services)),
        headers=headers,
    )


def _b64_state(state: dict) -> str:
    return base64.b64encode(json.dumps(state).encode("utf-8")).decode("ascii")


# -- write_checkpoint -------------------------------------------------------


async def test_write_checkpoint_persists_and_anchors_thread(tmp_path):
    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)

    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    body = CheckpointWriteRequest(
        checkpoint_id="cp-1",
        parent_id=None,
        node="planner",
        state=_b64_state({"messages": [{"role": "user", "content": "hi"}]}),
        pending_writes=[],
        metadata={"step": 1},
    )
    response = await write_checkpoint(req, "thread-1", body, auth=_TRUSTED)
    assert response.checkpoint_id == "cp-1"
    assert response.thread_id == "thread-1"
    assert response.node == "planner"

    with db.sessionmaker() as session:
        row = session.query(GraphCheckpoint).first()
        assert row is not None
        assert row.thread_id == "thread-1"
        assert row.deployment_id == deployment_id
        assert row.family_id == "general_chat"
        assert row.checkpoint_namespace == f"miner-{deployment_id}"
        assert row.blob_size_bytes > 0
        anchor = session.get(ConversationThread, "thread-1")
        assert anchor is not None
        assert anchor.last_checkpoint_id == "cp-1"
        assert anchor.deployment_id == deployment_id


async def test_write_checkpoint_is_idempotent_on_replay(tmp_path):
    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)

    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    body = CheckpointWriteRequest(
        checkpoint_id="cp-1",
        parent_id=None,
        node="planner",
        state=_b64_state({"x": 1}),
    )
    first = await write_checkpoint(req, "thread-replay", body, auth=_TRUSTED)
    second = await write_checkpoint(req, "thread-replay", body, auth=_TRUSTED)
    assert first.checkpoint_id == second.checkpoint_id
    with db.sessionmaker() as session:
        rows = session.query(GraphCheckpoint).all()
        assert len(rows) == 1


async def test_write_checkpoint_rejects_oversized_blob(tmp_path):
    from fastapi import HTTPException

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)
    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    huge = _b64_state({"x": "y" * (260 * 1024)})  # 256+ KB
    body = CheckpointWriteRequest(
        checkpoint_id="cp-x", parent_id=None, node="big", state=huge,
    )
    with pytest.raises(HTTPException) as excinfo:
        await write_checkpoint(req, "thread-big", body, auth=_TRUSTED)
    assert excinfo.value.status_code == 413


async def test_write_checkpoint_rejects_missing_namespace_header(tmp_path):
    from fastapi import HTTPException

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        _seed_deployment(session)
    req = _make_request(db=db, namespace=None)
    body = CheckpointWriteRequest(
        checkpoint_id="cp-x", parent_id=None, node="x",
        state=_b64_state({"x": 1}),
    )
    with pytest.raises(HTTPException) as excinfo:
        await write_checkpoint(req, "thread-no-ns", body, auth=_TRUSTED)
    assert excinfo.value.status_code == 400


async def test_write_checkpoint_rejects_unknown_deployment(tmp_path):
    from fastapi import HTTPException

    db = _make_db(tmp_path)
    req = _make_request(db=db, namespace="miner-ghost")
    body = CheckpointWriteRequest(
        checkpoint_id="cp-x", parent_id=None, node="x",
        state=_b64_state({"x": 1}),
    )
    with pytest.raises(HTTPException) as excinfo:
        await write_checkpoint(req, "thread-x", body, auth=_TRUSTED)
    assert excinfo.value.status_code == 404


# -- read_latest / read_history ---------------------------------------------


async def test_read_latest_returns_most_recent(tmp_path):
    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)
    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    for i in range(3):
        body = CheckpointWriteRequest(
            checkpoint_id=f"cp-{i}",
            parent_id=f"cp-{i-1}" if i else None,
            node=f"n{i}",
            state=_b64_state({"step": i}),
        )
        await write_checkpoint(req, "thread-h", body, auth=_TRUSTED)

    latest = await read_latest_checkpoint(req, "thread-h", auth=_TRUSTED)
    assert latest.checkpoint_id == "cp-2"
    decoded = json.loads(base64.b64decode(latest.state.encode("ascii")).decode("utf-8"))
    assert decoded == {"step": 2}


async def test_read_history_orders_newest_first(tmp_path):
    import asyncio

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)
    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    for i in range(3):
        await write_checkpoint(
            req, "thread-h",
            CheckpointWriteRequest(
                checkpoint_id=f"cp-{i}", parent_id=None, node=f"n{i}",
                state=_b64_state({"i": i}),
            ),
            auth=_TRUSTED,
        )
        # Ensure created_at is monotonically distinct on fast hardware —
        # the schema's default=utcnow can collide at sub-millisecond
        # resolution, making ORDER BY created_at non-deterministic.
        await asyncio.sleep(0.01)
    history = await read_checkpoint_history(
        req, "thread-h", limit=10, checkpoint_id=None, auth=_TRUSTED,
    )
    assert [item.checkpoint_id for item in history.items] == ["cp-2", "cp-1", "cp-0"]


async def test_delete_thread_purges_rows_and_anchor(tmp_path):
    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        deployment_id = _seed_deployment(session)
    req = _make_request(db=db, namespace=f"miner-{deployment_id}")
    for i in range(2):
        await write_checkpoint(
            req, "thread-d",
            CheckpointWriteRequest(
                checkpoint_id=f"cp-{i}", parent_id=None, node=f"n{i}",
                state=_b64_state({"i": i}),
            ),
            auth=_TRUSTED,
        )
    res = await delete_thread_checkpoints(req, "thread-d", auth=_TRUSTED)
    assert res == {"deleted": 2, "thread_id": "thread-d"}
    with db.sessionmaker() as session:
        assert session.query(GraphCheckpoint).count() == 0
        assert session.get(ConversationThread, "thread-d") is None


# -- Per-deployment binding (cross-tenant isolation) ------------------------


async def test_bound_miner_cannot_write_another_deployments_namespace(tmp_path):
    from fastapi import HTTPException

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        _seed_deployment(session, deployment_id="deploy-A")
        _seed_deployment(session, deployment_id="deploy-B")

    # Token bound to deploy-A, aimed at deploy-B's namespace → 403.
    auth_a = CheckpointAuth(deployment_id="deploy-A")
    req = _make_request(db=db, namespace="miner-deploy-B")
    body = CheckpointWriteRequest(
        checkpoint_id="cp-x", parent_id=None, node="x", state=_b64_state({"x": 1}),
    )
    with pytest.raises(HTTPException) as excinfo:
        await write_checkpoint(req, "thread-cross", body, auth=auth_a)
    assert excinfo.value.status_code == 403

    # Same token on its OWN namespace → allowed.
    req_own = _make_request(db=db, namespace="miner-deploy-A")
    resp = await write_checkpoint(req_own, "thread-own", body, auth=auth_a)
    assert resp.checkpoint_id == "cp-x"


async def test_bound_miner_cannot_read_or_delete_another_deployments_thread(tmp_path):
    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        _seed_deployment(session, deployment_id="deploy-A")
        _seed_deployment(session, deployment_id="deploy-B")

    # deploy-B writes a checkpoint on its thread (trusted write to set it up).
    req_b = _make_request(db=db, namespace="miner-deploy-B")
    await write_checkpoint(
        req_b, "thread-b",
        CheckpointWriteRequest(
            checkpoint_id="cp-b", parent_id=None, node="n", state=_b64_state({"x": 1}),
        ),
        auth=CheckpointAuth(deployment_id="deploy-B"),
    )

    # deploy-A (bound) tries to read deploy-B's thread → scoped out → 404.
    from fastapi import HTTPException

    auth_a = CheckpointAuth(deployment_id="deploy-A")
    req = _make_request(db=db)
    with pytest.raises(HTTPException) as excinfo:
        await read_latest_checkpoint(req, "thread-b", auth=auth_a)
    assert excinfo.value.status_code == 404

    hist = await read_checkpoint_history(req, "thread-b", limit=10, checkpoint_id=None, auth=auth_a)
    assert hist.items == []

    # deploy-A's delete touches none of deploy-B's rows.
    res = await delete_thread_checkpoints(req, "thread-b", auth=auth_a)
    assert res["deleted"] == 0
    with db.sessionmaker() as session:
        assert session.query(GraphCheckpoint).count() == 1  # deploy-B's row intact


# -- Auth wiring (real app) -------------------------------------------------


async def test_router_accepts_minted_token_and_rejects_foreign_namespace(tmp_path, monkeypatch):
    """End-to-end: a per-deployment token authorizes its own namespace and
    is rejected against another deployment's namespace."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from shared.common.checkpoint_token import mint_checkpoint_token
    from control_plane.owner_api.routers.checkpoints import router

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        _seed_deployment(session, deployment_id="deploy-A")
        _seed_deployment(session, deployment_id="deploy-B")

    app = FastAPI()
    app.state.services = SimpleNamespace(
        db=db,
        settings=SimpleNamespace(
            checkpoint_service_token="sign-key",
            internal_service_token="the-secret",
        ),
    )
    app.include_router(router)

    token_a = mint_checkpoint_token(deployment_id="deploy-A", signing_key="sign-key")
    body = {"checkpoint_id": "cp-1", "parent_id": None, "node": "x", "state": _b64_state({"x": 1})}
    with TestClient(app) as client:
        # Own namespace → authorized + written.
        resp = client.post(
            "/v1/internal/checkpoints/thread-a",
            json=body,
            headers={
                "Authorization": f"Bearer {token_a}",
                "X-Eirel-Checkpoint-Namespace": "miner-deploy-A",
            },
        )
        assert resp.status_code == 200
        # Another deployment's namespace → 403 (bound token mismatch).
        resp = client.post(
            "/v1/internal/checkpoints/thread-b",
            json=body,
            headers={
                "Authorization": f"Bearer {token_a}",
                "X-Eirel-Checkpoint-Namespace": "miner-deploy-B",
            },
        )
        assert resp.status_code == 403


async def test_router_requires_internal_service_token(tmp_path, monkeypatch):
    """Cross-check: the real router rejects unauthenticated calls."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("EIREL_INTERNAL_SERVICE_TOKEN", "the-secret")
    from fastapi import FastAPI
    from control_plane.owner_api.routers.checkpoints import router

    db = _make_db(tmp_path)
    with db.sessionmaker() as session:
        _seed_deployment(session)

    app = FastAPI()
    # require_checkpoint_write_token reads both
    # settings.checkpoint_service_token and settings.internal_service_token;
    # mirror that shape. With no scoped token set, the broad internal token
    # still authorizes checkpoint writes (the compatibility fallback).
    app.state.services = SimpleNamespace(
        db=db,
        settings=SimpleNamespace(
            checkpoint_service_token="",
            internal_service_token="the-secret",
        ),
    )
    app.include_router(router)

    body = {
        "checkpoint_id": "cp-1",
        "parent_id": None,
        "node": "x",
        "state": _b64_state({"x": 1}),
    }
    with TestClient(app) as client:
        # No token → 401/403.
        resp = client.post("/v1/internal/checkpoints/thread-auth", json=body)
        assert resp.status_code in (401, 403)
        # Wrong token → still rejected.
        resp = client.post(
            "/v1/internal/checkpoints/thread-auth",
            json=body,
            headers={"Authorization": "Bearer wrong"},
        )
        assert resp.status_code in (401, 403)
        # Right token — fails because no namespace, but auth passed.
        resp = client.post(
            "/v1/internal/checkpoints/thread-auth",
            json=body,
            headers={"Authorization": "Bearer the-secret"},
        )
        assert resp.status_code == 400  # missing namespace header
