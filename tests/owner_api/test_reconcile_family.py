from __future__ import annotations

from datetime import timedelta

import pytest

from shared.common.config import Settings, reset_settings
from shared.common.database import Database
from shared.common.models import (
    DeploymentScoreRecord,
    EpochTargetSnapshot,
    EvaluationRun,
    ManagedDeployment,
    ManagedMinerSubmission,
    TaskEvaluation,
    TaskMinerResult,
)
from shared.common.artifacts import create_artifact_store
from control_plane.owner_api.managed import ManagedOwnerServices
from control_plane.owner_api.deployment.runtime_manager import ManagedDeploymentRuntimeManager
from infra.miner_runtime.runtime_manager import RuntimeManagerError
from tests.conftest import make_submission_archive, FIXTURES_ROOT
from tests.owner_api._fake_backend import _FakeBackend


def _utcnow():
    from control_plane.owner_api._helpers import utcnow
    return utcnow()


def _make_run(session, *, sequence: int = 1, status: str = "open") -> EvaluationRun:
    now = _utcnow()
    run = EvaluationRun(
        id=f"run-{sequence}",
        sequence=sequence,
        status=status,
        benchmark_version="test_v1",
        rubric_version="test_v1",
        judge_model="test-judge",
        min_scores_json={},
        started_at=now,
        ends_at=now + timedelta(days=7),
        metadata_json={},
    )
    session.add(run)
    session.flush()
    if status == "open":
        next_run = EvaluationRun(
            id=f"run-{sequence + 1}",
            sequence=sequence + 1,
            status="scheduled",
            benchmark_version="test_v1",
            rubric_version="test_v1",
            judge_model="test-judge",
            min_scores_json={},
            started_at=run.ends_at,
            ends_at=run.ends_at + timedelta(days=7),
            metadata_json={},
        )
        session.add(next_run)
        session.flush()
    return run


def _archive(version: str = "1.0.0") -> bytes:
    return make_submission_archive(version, family_id="general_chat")


def _register_neuron(session, hotkey: str) -> None:
    from shared.common.models import RegisteredNeuron
    if session.get(RegisteredNeuron, hotkey) is None:
        session.add(RegisteredNeuron(hotkey=hotkey, uid=0))
        session.flush()


def _submit(services, session, *, hotkey: str, block: int = 100, version: str = "1.0.0"):
    _register_neuron(session, hotkey)
    return services.submissions.create_submission(
        session,
        miner_hotkey=hotkey,
        submission_block=block,
        archive_bytes=_archive(version),
        base_url="http://test",
    )


@pytest.fixture
def make_services(tmp_path, monkeypatch):
    monkeypatch.setenv("EIREL_ACTIVE_FAMILIES", "general_chat")
    monkeypatch.setenv("EIREL_LAUNCH_MODE", "1")

    def factory(*, backend=None, restart_budget: int | None = None):
        if restart_budget is not None:
            monkeypatch.setenv("OWNER_RUNTIME_RESTART_BUDGET", str(restart_budget))
        if backend is None:
            backend = _FakeBackend()
        reset_settings()
        settings = Settings()
        db = Database(settings.database_url)
        db.create_all()
        runtime_mgr = ManagedDeploymentRuntimeManager(backend=backend)
        artifact_store = create_artifact_store(settings)
        return ManagedOwnerServices(
            db=db,
            settings=settings,
            runtime_manager=runtime_mgr,
            artifact_store=artifact_store,
        )

    yield factory
    reset_settings()


async def _deploy(services, *, hotkey: str, version: str = "1.0.0", block: int = 100) -> str:
    with services.db.sessionmaker() as session:
        sub, dep = _submit(services, session, hotkey=hotkey, version=version, block=block)
        target_run_id = sub.introduced_run_id
    dep_id = dep.id
    with services.db.sessionmaker() as session:
        run = session.get(EvaluationRun, target_run_id)
        services.runs.start_queued_deployments(session, run=run)
        session.commit()
    await services.deployments.ensure_current_run_and_reconcile()
    return dep_id


def _add_score_record(session, *, deployment: ManagedDeployment, run_id: str = "run-1"):
    record = DeploymentScoreRecord(
        run_id=run_id,
        family_id=deployment.family_id,
        deployment_id=deployment.id,
        submission_id=deployment.submission_id,
        miner_hotkey=deployment.miner_hotkey,
        deployment_revision=deployment.deployment_revision,
        raw_score=0.8,
        is_eligible=True,
    )
    session.add(record)
    session.flush()
    return record


# -- test_reconcile_family_drains_unhealthy_active -------------------


async def test_reconcile_family_drains_unhealthy_active(make_services):
    services = make_services(restart_budget=0)

    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKDrain_" + "D" * 39
    dep_id = await _deploy(services, hotkey=hk)

    with services.db.sessionmaker() as session:
        dep = session.get(ManagedDeployment, dep_id)
        assert dep.status == "deployed_for_eval"
        assert dep.health_status == "healthy"
        dep.is_active = True
        dep.health_status = "unhealthy"
        session.commit()

    await services.reconcile_family_deployments(family_id="general_chat")

    with services.db.sessionmaker() as session:
        dep = session.get(ManagedDeployment, dep_id)
        assert dep.is_active is False
        assert dep.status in ("unhealthy", "standby_cold")


# -- test_reconcile_family_promotes_standby_when_active_retires ------


async def test_reconcile_family_promotes_standby_when_active_retires(make_services):
    services = make_services()

    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk_a = "5HKActiv_" + "A" * 39
    hk_b = "5HKStdby_" + "B" * 39
    dep_a_id = await _deploy(services, hotkey=hk_a, version="1.0.0", block=100)
    dep_b_id = await _deploy(services, hotkey=hk_b, version="1.0.0", block=101)

    with services.db.sessionmaker() as session:
        dep_a = session.get(ManagedDeployment, dep_a_id)
        dep_b = session.get(ManagedDeployment, dep_b_id)
        _add_score_record(session, deployment=dep_a)
        _add_score_record(session, deployment=dep_b)
        dep_a.is_active = True
        dep_a.status = "active"
        dep_b.is_active = False
        session.commit()

    with services.db.sessionmaker() as session:
        dep_a = session.get(ManagedDeployment, dep_a_id)
        dep_a.status = "retired"
        dep_a.is_active = False
        dep_a.health_status = "retired"
        dep_a.retired_at = _utcnow()
        session.commit()

    await services.reconcile_family_deployments(family_id="general_chat")

    with services.db.sessionmaker() as session:
        dep_b = session.get(ManagedDeployment, dep_b_id)
        assert dep_b.is_active is True


# -- test_candidate_keep_excludes_fully_evaluated_pod ---------------
#
# Regression: a fully-evaluated ("done") pod that the drain pass parked
# in standby_cold must not be resurrected by the runtime keep-set.
# Pinning every open-snapshot member used to restart it, re-occupying
# the slot so pending_capacity miners were never admitted.


def _snap_member(hk: str, dep_id: str, sub_id: str) -> dict:
    return {"hotkey": hk, "metadata": {"deployment_id": dep_id, "submission_id": sub_id}}


async def test_candidate_keep_excludes_fully_evaluated_pod(make_services):
    services = make_services()
    fam = "general_chat"

    with services.db.sessionmaker() as session:
        # done pod: fully evaluated, already drained to standby_cold.
        session.add(ManagedDeployment(
            id="dep-done", submission_id="sub-done", miner_hotkey="hk-done",
            family_id=fam, deployment_revision="rev-done", image_ref="img",
            endpoint="http://done", status="standby_cold",
            health_status="standby_cold",
        ))
        # live pod: still owes tasks, actively serving eval.
        session.add(ManagedDeployment(
            id="dep-live", submission_id="sub-live", miner_hotkey="hk-live",
            family_id=fam, deployment_revision="rev-live", image_ref="img",
            endpoint="http://live", status="deployed_for_eval",
            health_status="healthy",
        ))
        session.add(EpochTargetSnapshot(
            run_id="run-1", family_id=fam, benchmark_version="v1",
            rubric_version="v1", judge_model="j", status="open",
            frozen_validator_stakes_json={},
            members_json=[
                _snap_member("hk-done", "dep-done", "sub-done"),
                _snap_member("hk-live", "dep-live", "sub-live"),
            ],
        ))
        for t in range(2):
            session.add(TaskEvaluation(
                run_id="run-1", family_id=fam, task_id=f"t{t}",
                task_index=t, status="pending",
            ))
        # hk-done has a result for every task → done.
        for t in ("t0", "t1"):
            session.add(TaskMinerResult(
                task_evaluation_id=f"te-{t}", run_id="run-1", family_id=fam,
                task_id=t, miner_hotkey="hk-done", miner_response_json={},
                miner_citations_json=[], agreement_verdict="agree",
                agreement_score=1.0, miner_latency_seconds=0.0,
                latency_seconds=0.0, proxy_cost_usd=0.0, judge_cost_usd=0.0,
            ))
        session.commit()

        keep = services.deployments._candidate_runtime_ids_to_keep(
            session, family_id=fam,
        )

    assert "dep-done" not in keep  # parked done pod stays parked
    assert "dep-live" in keep      # still-owing pod keeps running


# -- eager build verification --------------------------------------------
#
# A submission must get a build+boot+handshake verdict without waiting to win
# a capacity slot, and the verification runtime must be torn down immediately
# so it never occupies an eval slot.


async def test_verify_build_records_built_verdict(make_services):
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKBuild_" + "B" * 39
    with services.db.sessionmaker() as session:
        sub, _dep = _submit(services, session, hotkey=hk)
        session.commit()
        sub_id = sub.id

    await services.verify_submission_build(submission_id=sub_id)

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        assert sub.build_status == "built"
        assert sub.build_error is None
        assert sub.build_checked_at is not None
    # The verify runtime is torn down — it never holds an eval slot.
    assert f"verify-{sub_id}" in services.runtime_manager.backend.stopped


async def test_verify_build_records_failure_reason(make_services):
    backend = _FakeBackend(
        ensure_error=RuntimeManagerError("image build failed: missing requirements.txt")
    )
    services = make_services(backend=backend)
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKBFail_" + "F" * 39
    with services.db.sessionmaker() as session:
        sub, _dep = _submit(services, session, hotkey=hk)
        session.commit()
        sub_id = sub.id

    await services.verify_submission_build(submission_id=sub_id)

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        assert sub.build_status == "build_failed"
        assert "image build failed" in (sub.build_error or "")
        assert sub.build_checked_at is not None
    # Torn down even when the build fails.
    assert f"verify-{sub_id}" in backend.stopped


async def test_verify_build_defers_at_peak_and_retry_recovers(make_services):
    """Floor-case path: a cluster with zero usable runtime slots can't
    hold the K-1 verify reservation, so a fresh verify defers with a
    clear reason (not silently leaves the miner in the dark). When
    capacity returns, ``retry_pending_build_verifications`` — the
    documented ops escape hatch for the floor case — produces the
    verdict without the miner having to resubmit. The reconcile loop
    no longer auto-retries (the K-1 reservation handles normal-sized
    clusters), so the test invokes the sweep directly."""
    backend = _FakeBackend(available_pods=0)  # no pod slots → no capacity
    services = make_services(backend=backend)
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKPeak0_" + "P" * 39
    with services.db.sessionmaker() as session:
        sub, _dep = _submit(services, session, hotkey=hk)
        session.commit()
        sub_id = sub.id

    await services.verify_submission_build(submission_id=sub_id)

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        # Deferred, not failed — the miner is not at fault for cluster load.
        assert sub.build_status == "pending"
        assert "deferred" in (sub.build_error or "")
        assert sub.build_checked_at is None  # nothing actually built yet
    # No verify runtime was started, so nothing to tear down.
    assert f"verify-{sub_id}" not in backend.stopped

    # Capacity returns. The retry sweep produces the verdict on the
    # oldest pending submission without requiring resubmit.
    backend._available_pods = 16
    await services.retry_pending_build_verifications(family_id="general_chat")

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        assert sub.build_status == "built"
        assert sub.build_error is None       # deferred reason cleared
        assert sub.build_checked_at is not None
    assert f"verify-{sub_id}" in backend.stopped  # torn down after verdict


def _seed_node(session, *, name: str, cpu_millis: int = 1000) -> None:
    from shared.common.models import RuntimeNodeSnapshot
    session.add(RuntimeNodeSnapshot(
        node_name=name,
        pool_name="miner",
        labels_json={},
        ready=True,
        schedulable=True,
        verified=True,
        allocatable_cpu_millis=cpu_millis,
        allocatable_memory_bytes=64 * 1024**3,
        allocatable_pod_count=cpu_millis // 1000,
    ))


async def test_derive_pool_capacity_reserves_one_slot_for_verify(make_services):
    """K = max(0 or 1, total_eval_capacity - 1).

    Boundary cases pin the contract:
        0 slots → (0, 0)   — nothing to reserve from
        1 slot  → (1, 0)   — floor case: keep eval running, no reservation
        2 slots → (1, 1)   — reservation kicks in
        N slots → (N-1, 1) — steady-state behavior on real clusters
    """
    from sqlalchemy import text
    services = make_services()
    per_sub = int(services.settings.owner_runtime_submission_cpu_millis)
    headroom = int(services.settings.owner_runtime_capacity_cpu_headroom_millis)
    cases = [
        (0, (0, 0)),
        (1, (1, 0)),
        (2, (1, 1)),
        (8, (7, 1)),
    ]
    for slot_count, expected in cases:
        cpu = slot_count * per_sub + headroom if slot_count > 0 else 0
        with services.db.sessionmaker() as session:
            session.execute(text("DELETE FROM runtime_node_snapshots"))
            session.commit()
            if slot_count > 0:
                _seed_node(session, name="n1", cpu_millis=cpu)
                session.commit()
            got = services.deployments._derive_pool_capacity(session)
        assert got == expected, (
            f"slots={slot_count}: expected K,reserved={expected}, got {got}"
        )


async def test_submissions_for_hotkey_scopes_to_caller(make_services):
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk_a = "5HKMineA_" + "A" * 39
    hk_b = "5HKMineB_" + "B" * 39
    with services.db.sessionmaker() as session:
        _submit(services, session, hotkey=hk_a, version="1.0.0", block=100)
        _submit(services, session, hotkey=hk_a, version="1.1.0", block=101)
        _submit(services, session, hotkey=hk_b, version="1.0.0", block=102)
        session.commit()

    with services.db.sessionmaker() as session:
        mine = services.submissions_for_hotkey(session, miner_hotkey=hk_a)

    assert {s.miner_hotkey for s in mine} == {hk_a}  # never another hotkey's
    assert len(mine) == 2
    assert mine[0].submission_seq > mine[1].submission_seq  # newest first
