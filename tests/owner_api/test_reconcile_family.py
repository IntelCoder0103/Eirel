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
        # The dashboard / CLI / leaderboard read submission.status, so
        # verify failure must propagate there too (it used to only set
        # build_status, leaving submission.status stale at "building" or
        # "received").
        assert sub.status == "build_failed"
    # Torn down even when the build fails.
    assert f"verify-{sub_id}" in backend.stopped


def test_new_submissions_shows_received_and_build_failed_for_target_run(make_services):
    """The 'New Submissions' tab shows only submissions tied to the next
    intake run with status in {received, build_failed}. Mid-eval states
    (pending_capacity / building / deployed_for_eval) are intentionally
    excluded — miners track those via `eirel status`. Retired is excluded
    as terminal. Submissions tied to OLDER runs are excluded so the tab
    stays current."""
    from control_plane.owner_api.dashboard.queries import fetch_queued_submissions

    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        # submission_target_run() picks the next scheduled run (sequence 2
        # in _make_run's fixture) when sequence 1 is open. The submit
        # helper writes introduced_run_id from that.
        session.commit()

    hk_recv = "5HKNewR_" + "R" * 40
    hk_fail = "5HKNewF_" + "F" * 40
    hk_pend = "5HKNewP_" + "P" * 40
    hk_bld = "5HKNewB_" + "B" * 40
    hk_dep = "5HKNewD_" + "D" * 40
    hk_rtrd = "5HKNewT_" + "T" * 40

    with services.db.sessionmaker() as session:
        sub_recv, _ = _submit(services, session, hotkey=hk_recv, block=100)
        sub_fail, _ = _submit(services, session, hotkey=hk_fail, block=101)
        sub_pend, _ = _submit(services, session, hotkey=hk_pend, block=102)
        sub_bld, _ = _submit(services, session, hotkey=hk_bld, block=103)
        sub_dep, _ = _submit(services, session, hotkey=hk_dep, block=104)
        sub_rtrd, _ = _submit(services, session, hotkey=hk_rtrd, block=105)
        # sub_recv left as 'received' (create_submission default).
        sub_fail.status = "build_failed"
        sub_fail.build_status = "build_failed"
        sub_pend.status = "pending_capacity"
        sub_bld.status = "building"
        sub_dep.status = "deployed_for_eval"
        sub_rtrd.status = "retired"
        session.commit()
        ids = {
            "recv": sub_recv.id, "fail": sub_fail.id, "pend": sub_pend.id,
            "bld": sub_bld.id, "dep": sub_dep.id, "rtrd": sub_rtrd.id,
        }

    with services.db.sessionmaker() as session:
        result = fetch_queued_submissions(session, services=services)

    new_ids = {item.submission_id for item in result.submissions}
    # Included: received + build_failed for the target intake run.
    assert ids["recv"] in new_ids
    assert ids["fail"] in new_ids
    # Excluded: mid-eval states (miners track via `eirel status`).
    assert ids["pend"] not in new_ids
    assert ids["bld"] not in new_ids
    assert ids["dep"] not in new_ids
    # Excluded: terminal retired.
    assert ids["rtrd"] not in new_ids


def test_new_submissions_excludes_older_runs(make_services):
    """A submission tied to a CLOSED run (older introduced_run_id) must
    not appear in the New Submissions tab — that tab is scoped to the
    next intake run only. Stale closed-run rows from a missed eval drop
    off naturally."""
    from control_plane.owner_api.dashboard.queries import fetch_queued_submissions

    services = make_services()
    # Open run = run-1 (sequence 1), with run-2 (sequence 2) scheduled.
    # submission_target_run() returns run-2 because run-1 is open.
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk_old = "5HKOldRun_" + "X" * 38
    with services.db.sessionmaker() as session:
        sub_old, _ = _submit(services, session, hotkey=hk_old, block=200)
        # Stamp it as belonging to an older closed run.
        sub_old.introduced_run_id = "run-1"
        sub_old.status = "received"
        session.commit()
        sub_old_id = sub_old.id

    with services.db.sessionmaker() as session:
        result = fetch_queued_submissions(session, services=services)

    new_ids = {item.submission_id for item in result.submissions}
    assert sub_old_id not in new_ids


async def test_verify_build_success_leaves_submission_status_for_eval_pipeline(make_services):
    """Verify success is informational — it must NOT short-circuit the
    eval-pipeline state machine by flipping submission.status to
    'deployed_for_eval' or similar. The eval pipeline owns that
    transition (ensure_deployment_runtime success branch)."""
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKBuOK_" + "K" * 40
    with services.db.sessionmaker() as session:
        sub, _dep = _submit(services, session, hotkey=hk)
        session.commit()
        sub_id = sub.id
        initial_status = sub.status  # "received" from create_submission

    await services.verify_submission_build(submission_id=sub_id)

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        assert sub.build_status == "built"
        # status untouched — eval pipeline still owns that transition.
        assert sub.status == initial_status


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


def test_sanitize_build_error_maps_known_k8s_failure_to_friendly_hint():
    from control_plane.owner_api.operations.submission_manager import (
        _sanitize_build_error,
    )

    raw = (
        "miner-d6e35d46-c94a-4759-9691-68341e9458d2 entered CrashLoopBackOff: "
        "back-off 5m0s restarting failed container=miner-d6e35d46-c94a-4759"
        "-9691-68341e9458d2 pod=miner-d6e35d46-c94a-4759-9691-68341e9458d2"
        "-56f598c6d6-fqb5g_eirel-miners(927b0c0e-277a-40cb-890f-2bc5a2efa561)"
    )
    sanitized = _sanitize_build_error(raw)
    # No identifier from the raw text leaks through.
    assert sanitized is not None
    for needle in ("miner-d6e35d46", "eirel-miners", "fqb5g", "927b0c0e", "container="):
        assert needle not in sanitized
    # The friendly hint actually helps the miner debug.
    assert "entrypoint" in sanitized.lower() or "exit" in sanitized.lower()


def test_sanitize_build_error_maps_runtime_readiness_phrasing_to_readiness_hint():
    """The runtime manager writes 'did not become ready within 60.0s' on
    handshake timeout. Until we added that token to _BUILD_ERROR_HINTS,
    this raw phrasing fell through to the generic fallback and the miner
    got no useful signal. Pin the mapping so it can't regress."""
    from control_plane.owner_api.operations.submission_manager import (
        _sanitize_build_error,
    )

    raw = (
        "miner-verify-8cdfa20e-7568-4eee-bc9d-f793b7bae5ad did not become "
        "ready within 60.0s"
    )
    sanitized = _sanitize_build_error(raw)
    assert sanitized is not None
    # Maps to the readiness hint, not the generic "Build failed" fallback.
    lowered = sanitized.lower()
    assert "0.0.0.0" in lowered  # actionable: bind address
    assert "/healthz" in lowered  # actionable: health route
    assert "60s" in lowered  # explicit budget so miner knows the target
    # No identifier from the raw text leaks through.
    assert "miner-verify" not in sanitized
    assert "8cdfa20e" not in sanitized


def test_sanitize_build_error_preserves_our_own_deferred_message():
    from control_plane.owner_api.operations.submission_manager import (
        _sanitize_build_error,
    )

    msg = "deferred: no runtime capacity available — will retry"
    assert _sanitize_build_error(msg) == msg


def test_sanitize_build_error_unknown_pattern_returns_generic():
    from control_plane.owner_api.operations.submission_manager import (
        _sanitize_build_error,
    )

    raw = "some new failure mode mentioning pod=miner-abc123_eirel-system node=eirel-7"
    sanitized = _sanitize_build_error(raw)
    assert sanitized is not None
    # Falls back to a generic message rather than leaking the raw text.
    for needle in ("pod=", "miner-abc123", "eirel-system", "eirel-7"):
        assert needle not in sanitized


def test_miner_submission_payload_strips_operator_internals(make_services):
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKLeak_" + "L" * 40
    with services.db.sessionmaker() as session:
        sub, dep = _submit(services, session, hotkey=hk)
        # Plant the kind of internals that operator views legitimately
        # carry but a miner must not see.
        dep.endpoint = "http://12.34.56.78:8000/runtime/abc"
        dep.assigned_node_name = "eirel-2"
        dep.image_ref = "managed://general_chat/536c0bf0deadbeef"
        dep.deployment_revision = "536c0bf0deadbeef"
        dep.judge_model = "secret-judge"
        dep.benchmark_version = "general_chat_v1"
        dep.rubric_version = "general_chat_rubric_v1"
        dep.health_details_json = {
            "build": "failed",
            "assigned_node_name": "eirel-2",
            "reason": (
                "pod=miner-d6e35d46_eirel-miners(927b0c0e-...) "
                "CrashLoopBackOff on node eirel-2"
            ),
        }
        sub.build_error = (
            "miner-d6e35d46 entered CrashLoopBackOff pod=miner-x_eirel-miners"
        )
        sub.build_status = "build_failed"
        session.commit()
        sub_id, dep_id = sub.id, dep.id

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        dep = session.get(ManagedDeployment, dep_id)
        miner_view = services.submission_payload(sub, dep, for_miner=True)

    miner_dep = miner_view["deployment"]
    # Operator-only fields are dropped from the miner deployment view.
    for forbidden in (
        "endpoint", "assigned_node_name", "image_ref", "deployment_revision",
        "judge_model", "benchmark_version", "rubric_version", "health_details",
        "requested_cpu_millis", "assigned_cpu_millis", "assigned_memory_bytes",
        "placement_error",
    ):
        assert forbidden not in miner_dep, f"miner view leaks {forbidden!r}"

    # Useful fields the miner DOES need stay intact.
    for kept in ("id", "submission_id", "family_id", "status", "health_status",
                 "placement_status", "is_active", "is_eligible", "active_set_rank"):
        assert kept in miner_dep

    # build_error is sanitized — raw k8s identifiers never reach the miner.
    sanitized_err = miner_view["build_error"]
    assert sanitized_err is not None
    for needle in ("miner-d6e35d46", "eirel-miners", "pod=miner-x"):
        assert needle not in sanitized_err


def test_miner_submission_payload_full_view_unchanged_for_operators(make_services):
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKOp_" + "O" * 42
    with services.db.sessionmaker() as session:
        sub, dep = _submit(services, session, hotkey=hk)
        dep.endpoint = "http://internal:30020/runtime/xyz"
        dep.assigned_node_name = "eirel-2"
        session.commit()
        sub_id, dep_id = sub.id, dep.id

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        dep = session.get(ManagedDeployment, dep_id)
        op_view = services.submission_payload(sub, dep)  # default = operator

    # The operator view keeps everything — pool / dashboards rely on it.
    op_dep = op_view["deployment"]
    assert op_dep["endpoint"] == "http://internal:30020/runtime/xyz"
    assert op_dep["assigned_node_name"] == "eirel-2"


def test_progress_payload_omits_per_task_ids_and_operator_fields(make_services):
    services = make_services()
    with services.db.sessionmaker() as session:
        _make_run(session)
        session.commit()

    hk = "5HKProg_" + "P" * 40
    with services.db.sessionmaker() as session:
        sub, dep = _submit(services, session, hotkey=hk)
        dep.endpoint = "http://internal:30020/runtime/abc"
        dep.assigned_node_name = "eirel-2"
        dep.judge_model = "secret-judge"
        session.commit()
        sub_id = sub.id

    with services.db.sessionmaker() as session:
        sub = session.get(ManagedMinerSubmission, sub_id)
        progress = services.submission_progress_payload(session, submission=sub)

    # Per-task IDs would leak the hidden task taxonomy — must not appear.
    assert "tasks" not in progress
    assert "task_events" not in progress
    # Operator-internal failure split is collapsed into capability_counts.
    assert "failure_classification_counts" not in progress
    # Aggregate capability counts ARE allowed (no per-task identifier).
    assert "capability_counts" in progress
    # Deployment view in progress is the sanitized one.
    miner_dep = progress["deployment"]
    for forbidden in ("endpoint", "assigned_node_name", "judge_model"):
        assert forbidden not in miner_dep
