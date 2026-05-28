"""Per-job tool credential.

Tool services (web_search / url_fetch / sandbox / rag) charge cost and
record attestation rows keyed by the ``X-Eirel-Job-Id`` header. A miner
holding a shared master tool token could call under ANOTHER miner's job
tag — draining that miner's budget and polluting its attested ledger.

Instead, owner-api mints a token bound to the job tag it stamps on each
miner-bound request:

    token = hmac_sha256(signing_key, job_id)

The signing key (``Settings.tool_job_signing_key``) is shared only
between owner-api and the tool services — never injected into a miner
pod. owner-api hands the miner a fresh token per request (bound to that
request's job tag), so a miner can only ever authenticate as its own
current job.
"""
from __future__ import annotations

import hmac
import hashlib


def generate_job_token(signing_key: str, job_id: str) -> str:
    """Derive the per-job tool token. Matches the legacy per-tool
    implementations byte-for-byte (HMAC-SHA256 hex)."""
    return hmac.new(
        signing_key.encode("utf-8"),
        job_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_job_token(signing_key: str, job_id: str, token: str) -> bool:
    """Constant-time check that ``token`` is bound to ``job_id``."""
    if not signing_key or not job_id or not token:
        return False
    return hmac.compare_digest(generate_job_token(signing_key, job_id), token)


__all__ = ["generate_job_token", "verify_job_token"]
