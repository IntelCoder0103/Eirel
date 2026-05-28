"""Per-deployment checkpoint credential.

Graph miners write their own checkpoints back to owner-api. A single
shared bearer would let any graph miner read/write/delete another miner's
checkpoint namespace (the namespace is a miner-supplied header). Instead,
owner-api mints a token that binds the credential to one deployment:

    token = "<deployment_id>.<hmac_sha256(signing_key, deployment_id)>"

The signing key (``Settings.checkpoint_service_token``) never leaves
owner-api — only the minted per-deployment token is injected into the pod.
A miner cannot mint a token for a deployment it doesn't own (no key), so
the checkpoints router can enforce that the token's bound deployment
matches the namespace/row being touched.
"""
from __future__ import annotations

import hmac
import hashlib


def _sign(deployment_id: str, signing_key: str) -> str:
    return hmac.new(
        signing_key.encode("utf-8"),
        deployment_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def mint_checkpoint_token(*, deployment_id: str, signing_key: str) -> str:
    """Mint a per-deployment checkpoint bearer token.

    Returns an empty string when inputs are missing — an empty token means
    "no per-deployment credential", which the router treats as unauthorized.
    """
    if not deployment_id or not signing_key:
        return ""
    return f"{deployment_id}.{_sign(deployment_id, signing_key)}"


def verify_checkpoint_token(token: str, *, signing_key: str) -> str | None:
    """Return the bound ``deployment_id`` if the token is validly signed,
    else None. Constant-time signature comparison."""
    if not token or not signing_key:
        return None
    deployment_id, _, signature = token.rpartition(".")
    if not deployment_id or not signature:
        return None
    expected = _sign(deployment_id, signing_key)
    if hmac.compare_digest(signature, expected):
        return deployment_id
    return None


__all__ = ["mint_checkpoint_token", "verify_checkpoint_token"]
