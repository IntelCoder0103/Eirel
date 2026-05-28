"""Per-job tool token: binding + forgery resistance."""
from __future__ import annotations

from shared.common.job_token import generate_job_token, verify_job_token


def test_round_trip():
    tok = generate_job_token("sign-key", "task-eval=t1;deployment=dep-1")
    assert verify_job_token("sign-key", "task-eval=t1;deployment=dep-1", tok) is True


def test_token_for_one_job_rejected_for_another():
    # The crux: a token minted for job A must not authorize job B — this is
    # what stops a miner from calling tools under another miner's job tag.
    tok_a = generate_job_token("sign-key", "task-eval=t1;deployment=dep-A")
    assert verify_job_token("sign-key", "task-eval=t1;deployment=dep-B", tok_a) is False


def test_wrong_signing_key_rejected():
    tok = generate_job_token("sign-key", "job-1")
    assert verify_job_token("other-key", "job-1", tok) is False


def test_empty_inputs_rejected():
    assert verify_job_token("", "job-1", "x") is False
    assert verify_job_token("k", "", "x") is False
    assert verify_job_token("k", "job-1", "") is False


def test_matches_legacy_tool_service_algorithm():
    # owner-api mints with this helper; the tool services historically used
    # the same HMAC-SHA256(key, job_id) hex. Pin the algorithm so they agree.
    import hmac
    import hashlib

    expected = hmac.new(b"k", b"job-1", hashlib.sha256).hexdigest()
    assert generate_job_token("k", "job-1") == expected
