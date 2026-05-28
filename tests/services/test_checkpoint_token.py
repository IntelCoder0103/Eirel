"""Per-deployment checkpoint token: binding + forgery resistance."""
from __future__ import annotations

from shared.common.checkpoint_token import (
    mint_checkpoint_token,
    verify_checkpoint_token,
)


def test_mint_verify_round_trip():
    tok = mint_checkpoint_token(deployment_id="dep-1", signing_key="k")
    assert verify_checkpoint_token(tok, signing_key="k") == "dep-1"


def test_wrong_signing_key_rejected():
    tok = mint_checkpoint_token(deployment_id="dep-1", signing_key="k")
    assert verify_checkpoint_token(tok, signing_key="other") is None


def test_forged_deployment_id_rejected():
    # A miner holding dep-1's token cannot swap in dep-2 without the key:
    # the signature no longer matches the (tampered) deployment_id.
    tok = mint_checkpoint_token(deployment_id="dep-1", signing_key="k")
    _, _, sig = tok.rpartition(".")
    forged = f"dep-2.{sig}"
    assert verify_checkpoint_token(forged, signing_key="k") is None


def test_empty_inputs_are_unauthorized():
    assert mint_checkpoint_token(deployment_id="", signing_key="k") == ""
    assert mint_checkpoint_token(deployment_id="d", signing_key="") == ""
    assert verify_checkpoint_token("", signing_key="k") is None
    assert verify_checkpoint_token("d.sig", signing_key="") is None
    assert verify_checkpoint_token("nodot", signing_key="k") is None


def test_distinct_deployments_get_distinct_tokens():
    a = mint_checkpoint_token(deployment_id="dep-a", signing_key="k")
    b = mint_checkpoint_token(deployment_id="dep-b", signing_key="k")
    assert a != b
    # ...and neither verifies as the other's deployment.
    assert verify_checkpoint_token(a, signing_key="k") == "dep-a"
    assert verify_checkpoint_token(b, signing_key="k") == "dep-b"
