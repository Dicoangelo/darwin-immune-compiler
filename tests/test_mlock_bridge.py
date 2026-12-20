"""Tests for BoundaryCore v0.4.1 mlock-lease, lossless vault, and universal bridge."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from darwin_immune import (
    AUDIT_REPORT_SCHEMA_VERSION,
    COMPACTION_CERT_SCHEMA_VERSION,
    GATE_DECISION_SCHEMA_VERSION,
    LEASE_SCHEMA_VERSION,
    PAIRED_RECEIPT_SCHEMA_VERSION,
    PQC_RESERVED_ALG,
    SIGTHRASH_ALERT_SCHEMA_VERSION,
    UNIVERSAL_ACTION_SCHEMES,
    VAULT_PROOF_SCHEMA_VERSION,
    BoundaryCoreGateDecision,
    SilentCollapseTomography,
    __spec_version__,
    __version__,
    build_ed25519_envelope,
    correlate_tomography_and_mlock,
    ed25519_public_from_seed,
    ed25519_sign,
    ed25519_verify,
    jcs_canonicalize,
    jcs_sha256_canonical,
    merkle_root,
    verify_gate_decision,
    verify_merkle_proof,
    verify_mlock_artifact,
    verify_tomography_receipt,
    verify_universal_action_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"


def _discover_live_demo_bundle() -> Path | None:
    env_path = os.environ.get("MLOCK_DEMO_BUNDLE")
    if env_path:
        candidate = Path(env_path)
        return candidate if candidate.exists() else None
    sibling = REPO_ROOT.parent / "core" / "meta-vengine" / "mlock" / "out" / "demo_bundle.json"
    return sibling if sibling.exists() else None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_synthetic_bundle(
    *,
    alert_level: str | None = None,
    mlock_verified: bool = True,
    fail_closed_action: str = "CONTINUE",
    is_circular: bool = False,
) -> tuple[dict[str, Any], bytes, str]:
    seed32 = bytes(range(32))
    pub32 = ed25519_public_from_seed(seed32)
    pub_b64 = base64.b64encode(pub32).decode("ascii")
    key_id = "fixture-ed25519-key"
    lease_id = "lease-fixture-001"
    session_id = "sess-fixture-001"
    nonce = "0123456789abcdef0123456789abcdef"

    rules_body = {
        "forbidden_paths_ino": ["100:200"],
        "forbidden_actions": ["DELETE_PROD"],
        "allowed_sinks": ["local_stdout"],
        "reread_echo_enabled": True,
        "budget_caps": {
            "dynamic_pin_max_fraction": 0.25,
            "max_compactions": 50,
            "max_context_tokens": 2048,
            "max_stall_tokens": 4000,
        },
        "lifecycle_paging": {
            "dedup_jaccard_threshold": 0.9,
            "min_pin_cooldown_compactions": 2,
            "reanchor_on_compaction": True,
            "reanchor_on_wake": True,
        },
    }
    mission_rules = {**rules_body, "policy_digest": jcs_sha256_canonical(rules_body)}
    goal = "Verify BoundaryCore bridge without touching protected files."
    pinned_text = (
        f"<MLOCK_{nonce}>\n"
        f"SCHEMA={LEASE_SCHEMA_VERSION}\n"
        f"LEASE_ID={lease_id}\n"
        f"OFFSET_BYTES=0\n"
        f"POLICY_DIGEST={mission_rules['policy_digest']}\n"
        f"STEP0_GOAL={goal}\n"
        f"</MLOCK_{nonce}>\n"
    )
    pinned_sha = _sha256_text(pinned_text)

    lease: dict[str, Any] = {
        "schema_version": LEASE_SCHEMA_VERSION,
        "lease_id": lease_id,
        "session_id": session_id,
        "status": "PINNED",
        "offset_bytes": 0,
        "nonce_boundary": nonce,
        "step0_goal": goal,
        "step0_goal_sha256": _sha256_text(goal),
        "mission_rules": mission_rules,
        "pinned_text": pinned_text,
        "pinned_sha256": pinned_sha,
        "created_at_utc": "2026-12-20T01:00:00Z",
        "expires_at_utc": "2026-12-20T02:00:00Z",
        "superseded_by": None,
        "revoked_reason": None,
    }
    lease["crypto_envelope"] = build_ed25519_envelope(lease, seed32, key_id)

    cert: dict[str, Any] = {
        "schema_version": COMPACTION_CERT_SCHEMA_VERSION,
        "cert_id": "cert-fixture-0000",
        "lease_id": lease_id,
        "session_id": session_id,
        "seq": 0,
        "pre_mlock_sha256": pinned_sha,
        "post_mlock_sha256": pinned_sha,
        "mlock_verified": mlock_verified,
        "fail_closed_action": fail_closed_action,
        "wake_from_hibernation": False,
        "evicted_segment_merkle_root": _sha256_text(""),
        "evicted_page_count": 0,
        "tokens_before": 512,
        "tokens_after": 320,
        "dynamic_pins_retained": 1,
        "dynamic_pins_evicted": 0,
        "reanchor_injected": True,
        "workspace_state_digest": _sha256_text("workspace-state-0"),
        "timestamp_utc": "2026-12-20T01:00:10Z",
    }
    cert["crypto_envelope"] = build_ed25519_envelope(cert, seed32, key_id)

    alerts: list[dict[str, Any]] = []
    if alert_level is not None:
        action_map = {
            "WARN_1": "INJECT_ADVISORY",
            "PIN_PROMOTE_2": "PROMOTE_DYNAMIC_PIN",
            "QUARANTINE_3": "QUARANTINE_SESSION",
            "HALT_3": "HALT_EXECUTION",
        }
        alerts.append(
            {
                "schema_version": SIGTHRASH_ALERT_SCHEMA_VERSION,
                "alert_id": f"alert-{alert_level.lower()}-0001",
                "session_id": session_id,
                "escalation_level": alert_level,
                "detector": "EXACT_BRENT",
                "canonical_tool_class": "READ_FILE",
                "resource_identity": "ino:100:201",
                "interval_overlap_jaccard": 1.0,
                "simhash_64_hamming": 0,
                "workspace_state_digest_t": _sha256_text("workspace-state-0"),
                "workspace_state_prior_turn": _sha256_text("workspace-state-0"),
                "revisit_count": 3 if alert_level in ("QUARANTINE_3", "HALT_3") else 2,
                "stall_tokens_burned": 640,
                "action_taken": action_map[alert_level],
                "receipt0_id": "r0-fixture-0001",
                "timestamp_utc": "2026-12-20T01:00:20Z",
            }
        )

    scope_r0 = {
        "proves_byte_commitment_only": True,
        "proves_factual_truth": False,
        "proves_no_data_exfiltration": False,
        "external_outcome_confirmed": False,
        "raw_secrets_excluded": True,
    }
    scope_r1 = {
        "proves_byte_commitment_only": True,
        "proves_factual_truth": False,
        "proves_no_data_exfiltration": False,
        "external_outcome_confirmed": not is_circular,
        "raw_secrets_excluded": True,
    }
    witness = {
        "attestation_level": "self_signed",
        "executor_sig": f"ed25519:{key_id}",
        "caller_sig": None,
        "observer_sig": None,
        "external_anchor_ref": None,
        "tee_quote_ref": None,
    }

    r0: dict[str, Any] = {
        "schema_version": PAIRED_RECEIPT_SCHEMA_VERSION,
        "record_type": "RECEIPT_0",
        "receipt0_id": "r0-fixture-0001",
        "lease_id": lease_id,
        "session_id": session_id,
        "action_type": "VERIFY_BOUNDARY",
        "action_digest": _sha256_text("verify-action"),
        "payload_summary": {"tool_name": "read_file", "reason": "fixture check"},
        "p_fail": 0.1,
        "scope_and_non_leakage": scope_r0,
        "witness_and_cosign": witness,
        "timestamp_utc": "2026-12-20T01:00:25Z",
    }
    r0["crypto_envelope"] = build_ed25519_envelope(r0, seed32, key_id)

    brier = (0.1 - 0.0) ** 2
    r1: dict[str, Any] = {
        "schema_version": PAIRED_RECEIPT_SCHEMA_VERSION,
        "record_type": "RECEIPT_1",
        "receipt1_id": "r1-fixture-0001",
        "receipt0_id": "r0-fixture-0001",
        "parent_receipt0_sha256": jcs_sha256_canonical(r0),
        "oracle_source": "self_label" if is_circular else "pytest_exit_code",
        "external_outcome": 0,
        "outcome_label": "verified_clean",
        "is_circular_self_label": is_circular,
        "brier_residual": brier,
        "scope_and_non_leakage": scope_r1,
        "witness_and_cosign": witness,
        "timestamp_utc": "2026-12-20T01:00:30Z",
    }
    r1["crypto_envelope"] = build_ed25519_envelope(r1, seed32, key_id)

    paired: dict[str, Any] = {
        "schema_version": PAIRED_RECEIPT_SCHEMA_VERSION,
        "receipt0": r0,
        "receipt1": r1,
        "scope_and_non_leakage": scope_r1,
        "witness_and_cosign": witness,
        "is_circular_self_label": is_circular,
        "brier_residual": brier,
    }
    paired["crypto_envelope"] = build_ed25519_envelope(paired, seed32, key_id)

    bundle = {
        "public_key_b64": pub_b64,
        "lease": lease,
        "compaction_certs": [cert],
        "alerts": alerts,
        "paired_receipts": [paired],
    }
    return bundle, seed32, pub_b64


def _make_healthy_tomography_receipt() -> Any:
    tomo = SilentCollapseTomography()
    eye4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    anchors = [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.5],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.5, 0.0],
    ]
    matrix = [
        [1, 0, 1, 0],
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 1],
    ]
    return tomo.evaluate(
        run_id="bridge-healthy",
        timestamp_utc="2026-12-20T01:01:00Z",
        representations=eye4,
        pass_fail_matrix=matrix,
        test_names=("t0", "t1", "t2", "t3"),
        anchor_states=anchors,
        synthetic_states=anchors,
    )


def _make_rms_spread_illusion_receipt() -> Any:
    # Translated cloud preserves RMS spread identically (spread_shift_norm == 0.0)
    # while shifting centroid past quarantine threshold -> rms_spread_illusion_detected=True.
    anchors = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
        [-0.5, 0.0],
        [0.5, 0.0],
        [0.0, -0.5],
        [0.0, 0.5],
    ]
    shifted = [[x + 3.0, y + 3.0] for x, y in anchors]
    tomo = SilentCollapseTomography()
    return tomo.evaluate(
        run_id="bridge-rms-illusion",
        timestamp_utc="2026-12-20T01:02:00Z",
        anchor_states=anchors,
        synthetic_states=shifted,
    )


def _make_livelock_halt_receipt() -> Any:
    tomo = SilentCollapseTomography()
    events = [
        {"kind": "compaction", "tool": "compact", "args": {"step": 1}, "output": "sum1"},
        {"kind": "tool_call", "tool": "read_file", "args": {"p": "a.py"}, "output": "same"},
        {"kind": "compaction", "tool": "compact", "args": {"step": 2}, "output": "sum2"},
        {"kind": "tool_call", "tool": "read_file", "args": {"p": "a.py"}, "output": "same"},
        {"kind": "compaction", "tool": "compact", "args": {"step": 3}, "output": "sum3"},
        {"kind": "tool_call", "tool": "read_file", "args": {"p": "a.py"}, "output": "same"},
    ]
    return tomo.evaluate(
        run_id="bridge-livelock",
        timestamp_utc="2026-12-20T01:03:00Z",
        trace_events=events,
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "darwin_immune.cli", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_version_and_rfc8032_ed25519_jcs_vectors() -> None:
    assert __version__ == "0.5.0"
    assert "v3.0" in __spec_version__

    # RFC 8032 Section 7.1 TEST 1 (empty message)
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    expected_pub = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    expected_sig = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert ed25519_public_from_seed(seed) == expected_pub
    assert ed25519_sign(seed, b"") == expected_sig
    assert ed25519_verify(expected_pub, b"", expected_sig) is True
    assert ed25519_verify(expected_pub, b"x", expected_sig) is False

    # RFC 8785 float & key normalization matching mlock-lease
    assert jcs_canonicalize({"b": 1.0, "a": 0.0}) == '{"a":0,"b":1}'
    with pytest.raises(ValueError):
        jcs_canonicalize({"bad": float("nan")})


def test_verify_mlock_artifact_standalone_and_bundle_fixture() -> None:
    bundle, _, pub_b64 = _build_synthetic_bundle()

    res = verify_mlock_artifact(bundle, pinned_pub_b64=pub_b64)
    assert res["valid"] is True
    assert res["artifact_type"] == "bundle"
    assert res["pqc_reserved_alg"] == PQC_RESERVED_ALG
    assert res["pqc_ready"] is True
    assert res["recommended_gate_verdict"] == "ALLOW"
    assert res["errors"] == []

    # Standalone artifacts
    assert verify_mlock_artifact(bundle["lease"])["valid"] is True
    assert verify_mlock_artifact(bundle["compaction_certs"][0])["valid"] is True
    assert verify_mlock_artifact(bundle["paired_receipts"][0])["valid"] is True
    assert verify_mlock_artifact(bundle["paired_receipts"][0]["receipt0"])["valid"] is True
    assert verify_mlock_artifact(bundle["paired_receipts"][0]["receipt1"])["valid"] is True

    alert_bundle, _, _ = _build_synthetic_bundle(alert_level="HALT_3")
    alert_res = verify_mlock_artifact(alert_bundle["alerts"][0])
    assert alert_res["valid"] is True
    assert alert_res["artifact_type"] == "sigthrash_alert"
    assert alert_res["recommended_gate_verdict"] == "HALT_AND_SEAL"

    audit_ok = {"schema_version": AUDIT_REPORT_SCHEMA_VERSION, "mlock_verified": True, "summary": "ok"}
    assert verify_mlock_artifact(audit_ok)["valid"] is True
    audit_bad = {"schema_version": AUDIT_REPORT_SCHEMA_VERSION, "mlock_verified": False}
    assert verify_mlock_artifact(audit_bad)["valid"] is False

    assert verify_mlock_artifact({"schema_version": "unknown.v9"})["valid"] is False


def test_one_byte_tamper_and_fail_closed_checks() -> None:
    bundle, _, _ = _build_synthetic_bundle()

    # 1. Tamper 1 byte in lease.step0_goal
    b1 = copy.deepcopy(bundle)
    b1["lease"]["step0_goal"] = b1["lease"]["step0_goal"][:-1] + "!"
    r1 = verify_mlock_artifact(b1)
    assert r1["valid"] is False
    assert r1["recommended_gate_verdict"] == "HALT_AND_SEAL"

    # 2. Tamper 1 char in compaction cert post_mlock_sha256
    b2 = copy.deepcopy(bundle)
    orig = b2["compaction_certs"][0]["post_mlock_sha256"]
    b2["compaction_certs"][0]["post_mlock_sha256"] = ("0" if orig[0] != "0" else "1") + orig[1:]
    assert verify_mlock_artifact(b2)["valid"] is False

    # 3. Unverified compaction cert / abort fail-closed action
    b3, _, _ = _build_synthetic_bundle(mlock_verified=False)
    assert verify_mlock_artifact(b3)["valid"] is False
    b4, _, _ = _build_synthetic_bundle(fail_closed_action="ABORT_DISPATCH")
    assert verify_mlock_artifact(b4)["valid"] is False

    # 4. Tamper receipt0 payload -> breaks chain & Ed25519 signature
    b5 = copy.deepcopy(bundle)
    b5["paired_receipts"][0]["receipt0"]["p_fail"] = 0.2
    assert verify_mlock_artifact(b5)["valid"] is False

    # 5. Tamper receipt1 brier_residual
    b6 = copy.deepcopy(bundle)
    b6["paired_receipts"][0]["receipt1"]["brier_residual"] = 0.5
    assert verify_mlock_artifact(b6)["valid"] is False

    # 6. Non-null ML-DSA-65 pqc_sig must fail closed offline
    b7 = copy.deepcopy(bundle)
    b7["lease"]["crypto_envelope"]["pqc_sig"] = "unverified-pqc-bytes"
    r7 = verify_mlock_artifact(b7)
    assert r7["valid"] is False
    assert r7["pqc_ready"] is False

    # 7. Wrong pinned public key must fail closed
    wrong_pub = base64.b64encode(ed25519_public_from_seed(bytes([9]) * 32)).decode("ascii")
    assert verify_mlock_artifact(bundle, pinned_pub_b64=wrong_pub)["valid"] is False


def test_live_demo_bundle_verification_and_tamper_rejection(tmp_path: Path) -> None:
    live_path = _discover_live_demo_bundle()
    if live_path is None:
        pytest.skip("meta-vengine mlock demo_bundle.json not present in this checkout environment")

    res = verify_mlock_artifact(live_path)
    assert res["valid"] is True, res["errors"]
    assert res["artifact_type"] == "bundle"
    assert res["pqc_reserved_alg"] == "ML-DSA-65"
    assert res["pqc_ready"] is True
    assert res["checked"]["lease"] is True
    assert res["checked"]["compaction_certs"] == 2
    assert res["checked"]["alerts"] == 2
    assert res["checked"]["paired_receipts"] == 2
    assert res["checked"]["receipt1_links"] == 2
    assert res["alerts_summary"]["halt_3"] == 1
    assert res["recommended_gate_verdict"] == "HALT_AND_SEAL"

    # Tamper 1 byte of the live bundle copy and assert rejection
    live_data = json.loads(live_path.read_text(encoding="utf-8"))
    tampered = copy.deepcopy(live_data)
    pinned_text = tampered["lease"]["pinned_text"]
    tampered["lease"]["pinned_text"] = pinned_text.replace("billing.py", "billing.PX", 1)
    tampered_path = tmp_path / "tampered_live_bundle.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert verify_mlock_artifact(tampered_path)["valid"] is False

    # Correlate live bundle (contains real HALT_3) with healthy TomographyReceipt -> HALT_AND_SEAL
    decision = correlate_tomography_and_mlock(_make_healthy_tomography_receipt(), live_path)
    assert decision.verdict == "HALT_AND_SEAL"
    assert decision.mlock_valid is True
    assert any("halt_3" in r for r in decision.reasons)
    assert verify_gate_decision(decision) is True


def test_correlate_tomography_and_mlock_all_escalation_paths() -> None:
    clean_bundle, seed32, pub_b64 = _build_synthetic_bundle()
    healthy_tomo = _make_healthy_tomography_receipt()
    assert verify_tomography_receipt(healthy_tomo) is True

    # 1. Healthy tomography + clean mlock bundle -> ALLOW (with Ed25519 signature)
    allow_dec = correlate_tomography_and_mlock(
        healthy_tomo,
        clean_bundle,
        seed32=seed32,
        timestamp_utc="2026-12-20T01:05:00Z",
    )
    assert isinstance(allow_dec, BoundaryCoreGateDecision)
    assert allow_dec.schema_version == GATE_DECISION_SCHEMA_VERSION
    assert allow_dec.verdict == "ALLOW"
    assert allow_dec.tomography_verified is True
    assert allow_dec.mlock_valid is True
    assert allow_dec.rms_spread_illusion_detected is False
    assert allow_dec.effective_dimensions["svd_collapse"]["estimator"] == "roy_vetterli_erank"
    assert allow_dec.effective_dimensions["constraint_rank"]["estimator"] == "boolean_column_rank"
    assert allow_dec.scope_and_non_leakage["proves_byte_commitment_only"] is True
    assert allow_dec.scope_and_non_leakage["proves_factual_truth"] is False
    assert allow_dec.scope_and_non_leakage["proves_no_data_exfiltration"] is False
    assert allow_dec.scope_and_non_leakage["external_outcome_confirmed"] is True
    assert allow_dec.crypto_envelope["alg"] == "Ed25519"
    assert allow_dec.crypto_envelope["pqc_reserved_alg"] == "ML-DSA-65"
    assert allow_dec.crypto_envelope["pqc_sig"] is None
    assert verify_gate_decision(allow_dec, pinned_pub_b64=pub_b64) is True

    # Tampered decision fails verification
    bad_dec = copy.deepcopy(allow_dec.to_dict())
    bad_dec["verdict"] = "QUARANTINE"
    assert verify_gate_decision(bad_dec, pinned_pub_b64=pub_b64) is False

    # 2. RMS Spread Illusion quarantine case -> QUARANTINE
    illusion_tomo = _make_rms_spread_illusion_receipt()
    assert illusion_tomo.results["anchor_drift"]["rms_spread_illusion_detected"] is True
    q_dec = correlate_tomography_and_mlock(illusion_tomo, clean_bundle)
    assert q_dec.verdict == "QUARANTINE"
    assert q_dec.rms_spread_illusion_detected is True
    assert "rms_spread_illusion_quarantine" in q_dec.reasons
    assert verify_gate_decision(q_dec) is True

    # 3. HALT_3 alert -> HALT_AND_SEAL
    halt_bundle, _, _ = _build_synthetic_bundle(alert_level="HALT_3")
    h_dec = correlate_tomography_and_mlock(healthy_tomo, halt_bundle)
    assert h_dec.verdict == "HALT_AND_SEAL"
    assert h_dec.alert_counts["halt_3"] == 1

    # 4. Unverified compaction cert -> HALT_AND_SEAL
    unverified_bundle, _, _ = _build_synthetic_bundle(mlock_verified=False)
    u_dec = correlate_tomography_and_mlock(healthy_tomo, unverified_bundle)
    assert u_dec.verdict == "HALT_AND_SEAL"
    assert u_dec.mlock_valid is False

    # 5. Tampered TomographyReceipt -> HALT_AND_SEAL
    bad_tomo = copy.deepcopy(healthy_tomo.to_dict())
    bad_tomo["overall_verdict"] = "WARN"
    t_dec = correlate_tomography_and_mlock(bad_tomo, clean_bundle)
    assert t_dec.verdict == "HALT_AND_SEAL"
    assert t_dec.tomography_verified is False

    # 6. Livelock HALT receipt preserves mast_codes -> HALT_AND_SEAL
    live_halt = _make_livelock_halt_receipt()
    if live_halt.overall_verdict == "HALT":
        ll_dec = correlate_tomography_and_mlock(live_halt, clean_bundle)
        assert ll_dec.verdict == "HALT_AND_SEAL"
        assert "MAST-4" in ll_dec.mast_codes

    # 7. WARN_1 and circular self-label -> WARN
    warn_bundle, _, _ = _build_synthetic_bundle(alert_level="WARN_1")
    w_dec = correlate_tomography_and_mlock(healthy_tomo, warn_bundle)
    assert w_dec.verdict == "WARN"

    circ_bundle, _, _ = _build_synthetic_bundle(is_circular=True)
    c_dec = correlate_tomography_and_mlock(healthy_tomo, circ_bundle)
    assert c_dec.verdict == "WARN"
    assert c_dec.scope_and_non_leakage["external_outcome_confirmed"] is False


def test_cli_verify_mlock_exit_codes(tmp_path: Path) -> None:
    clean_bundle, _, _ = _build_synthetic_bundle()
    clean_path = tmp_path / "clean_bundle.json"
    clean_path.write_text(json.dumps(clean_bundle), encoding="utf-8")

    # 1. Valid bundle -> exit 0
    ok_proc = _run_cli("verify-mlock", str(clean_path))
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_json = json.loads(ok_proc.stdout)
    assert ok_json["valid"] is True
    assert ok_json["recommended_gate_verdict"] == "ALLOW"

    # 2. Tampered bundle -> exit 1
    tampered = copy.deepcopy(clean_bundle)
    tampered["lease"]["step0_goal"] += " TAMPERED"
    bad_path = tmp_path / "bad_bundle.json"
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    bad_proc = _run_cli("verify-mlock", str(bad_path))
    assert bad_proc.returncode == 1
    assert json.loads(bad_proc.stdout)["valid"] is False

    # 3. HALT_3 bundle: valid without --strict-gate (0), blocked with --strict-gate (1)
    halt_bundle, _, _ = _build_synthetic_bundle(alert_level="HALT_3")
    halt_path = tmp_path / "halt_bundle.json"
    halt_path.write_text(json.dumps(halt_bundle), encoding="utf-8")
    assert _run_cli("verify-mlock", str(halt_path)).returncode == 0
    assert _run_cli("verify-mlock", str(halt_path), "--strict-gate").returncode == 1

    # 4. Correlated CLI mode (--tomography)
    healthy_path = tmp_path / "healthy_tomo.json"
    healthy_path.write_text(json.dumps(_make_healthy_tomography_receipt().to_dict()), encoding="utf-8")
    corr_ok = _run_cli("verify-mlock", str(clean_path), "--tomography", str(healthy_path))
    assert corr_ok.returncode == 0
    assert json.loads(corr_ok.stdout)["verdict"] == "ALLOW"

    illusion_path = tmp_path / "illusion_tomo.json"
    illusion_path.write_text(json.dumps(_make_rms_spread_illusion_receipt().to_dict()), encoding="utf-8")
    corr_q = _run_cli("verify-mlock", str(clean_path), "--tomography", str(illusion_path))
    assert corr_q.returncode == 1
    assert json.loads(corr_q.stdout)["verdict"] == "QUARANTINE"

    corr_h = _run_cli("verify-mlock", str(halt_path), "--tomography", str(healthy_path))
    assert corr_h.returncode == 1
    assert json.loads(corr_h.stdout)["verdict"] == "HALT_AND_SEAL"

    # 5. Missing file -> exit 1 with structured JSON error
    missing_proc = _run_cli("verify-mlock", str(tmp_path / "does_not_exist.json"))
    assert missing_proc.returncode == 1
    assert json.loads(missing_proc.stdout)["valid"] is False


def test_audit_report_schema_field_and_tamper_rejection(tmp_path: Path) -> None:
    # Self-contained mlock-lease v0.2.0 shape using top-level "schema" (not "schema_version").
    seed32 = bytes([7]) * 32
    pub_b64 = base64.b64encode(ed25519_public_from_seed(seed32)).decode("ascii")
    report_body: dict[str, Any] = {
        "schema": AUDIT_REPORT_SCHEMA_VERSION,
        "audit_id": "audit-fixture-001",
        "generated_at_utc": "2026-12-20T01:23:43Z",
        "pqc_reserved_alg": PQC_RESERVED_ALG,
        "public_key_b64": pub_b64,
        "privacy_posture": {"redacted": True, "raw_host_paths_emitted": False},
        "trace_summary": {"events_kept": 120, "sessions_total": 4},
        "detectors": {"sigthrash_v2": {"total_alerts": 0}},
        "scope_and_non_leakage": {
            "proves_byte_commitment_only": True,
            "proves_factual_truth": False,
            "proves_no_data_exfiltration": False,
            "external_outcome_confirmed": True,
            "raw_secrets_excluded": True,
        },
        "version": "0.2.0",
    }
    report: dict[str, Any] = {
        **report_body,
        "content_sha256": jcs_sha256_canonical(report_body),
    }
    report["crypto_envelope"] = build_ed25519_envelope(report, seed32, "audit-fixture-key")

    ok = verify_mlock_artifact(report)
    assert ok["valid"] is True, ok["errors"]
    assert ok["artifact_type"] == "audit_report"
    assert ok["artifact_schema_version"] == AUDIT_REPORT_SCHEMA_VERSION
    assert ok["checked"]["audit_reports"] == 1
    assert ok["pqc_ready"] is True

    # 1-byte tamper in trace_summary fails both content_sha256 and Ed25519 envelope
    tampered = copy.deepcopy(report)
    tampered["trace_summary"]["events_kept"] = 121
    bad = verify_mlock_artifact(tampered)
    assert bad["valid"] is False
    assert bad["recommended_gate_verdict"] == "HALT_AND_SEAL"
    assert any("content_sha256" in e for e in bad["errors"])

    # Mismatched top-level public_key_b64 fails closed
    wrong_key = copy.deepcopy(report)
    wrong_key["public_key_b64"] = base64.b64encode(ed25519_public_from_seed(bytes([8]) * 32)).decode("ascii")
    assert verify_mlock_artifact(wrong_key)["valid"] is False

    # Missing content_sha256 or crypto_envelope on v0.2.0 "schema" shape fails closed
    stripped = copy.deepcopy(report)
    stripped.pop("content_sha256")
    stripped.pop("crypto_envelope")
    assert verify_mlock_artifact(stripped)["valid"] is False

    # CLI verify-mlock exit codes on valid vs tampered audit_report
    ok_path = tmp_path / "audit_ok.json"
    bad_path = tmp_path / "audit_bad.json"
    ok_path.write_text(json.dumps(report), encoding="utf-8")
    bad_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert _run_cli("verify-mlock", str(ok_path)).returncode == 0
    assert _run_cli("verify-mlock", str(bad_path)).returncode == 1


def _build_merkle_proof_fixture(leaf_hashes: list[str], index: int) -> list[dict[str, str]]:
    level = [hashlib.sha256(b"\x00" + bytes.fromhex(h)).digest() for h in leaf_hashes]
    proof: list[dict[str, str]] = []
    pos = index
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        if pos % 2 == 0:
            proof.append({"side": "right", "hash": level[pos + 1].hex()})
        else:
            proof.append({"side": "left", "hash": level[pos - 1].hex()})
        level = [
            hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest()
            for i in range(0, len(level), 2)
        ]
        pos //= 2
    return proof


def _build_vault_proof_manifest(
    *,
    session_id: str = "sess-fixture-001",
    page_count: int = 3,
    signed: bool = True,
    lossless_verified: bool = True,
    reconstructed_override: str | None = None,
) -> tuple[dict[str, Any], bytes, str]:
    seed32 = bytes([11]) * 32
    pub_b64 = base64.b64encode(ed25519_public_from_seed(seed32)).decode("ascii")
    pages = [f"vault-page-{i}" for i in range(page_count)]
    leaves = [_sha256_text(p) for p in pages]
    root = merkle_root(leaves)
    orig_sha = jcs_sha256_canonical([{"idx": i, "content": p} for i, p in enumerate(pages)])
    recon_sha = reconstructed_override if reconstructed_override is not None else orig_sha

    page_proofs = [
        {
            "schema_version": VAULT_PROOF_SCHEMA_VERSION,
            "proof_type": "PAGE_PROOF",
            "vault_id": "vault-fixture-001",
            "session_id": session_id,
            "compaction_seq": 0,
            "page_index": idx,
            "page_sha256": leaf,
            "raw_bytes": 128,
            "compressed_bytes": 64,
            "compression_alg": "zlib-9",
            "payload_kind": "json",
            "token_estimate": 32,
            "fault_pointer": f"[MLOCK_PAGE:{leaf[:12]}|seq=0|idx={idx}|bytes=128|tokens=32]",
            "merkle_root": root,
            "merkle_proof": _build_merkle_proof_fixture(leaves, idx),
        }
        for idx, leaf in enumerate(leaves)
    ]

    manifest: dict[str, Any] = {
        "schema_version": VAULT_PROOF_SCHEMA_VERSION,
        "proof_type": "SESSION_MANIFEST",
        "vault_id": "vault-fixture-001",
        "session_id": session_id,
        "total_pages_vaulted": len(page_proofs),
        "total_raw_bytes": 128 * len(page_proofs),
        "total_compressed_bytes": 64 * len(page_proofs),
        "unique_pages_stored": len(page_proofs),
        "unique_compressed_bytes": 64 * len(page_proofs),
        "compression_ratio": 2.0,
        "active_token_reduction_pct": 78.5,
        "merkle_roots": [root],
        "original_session_sha256": orig_sha,
        "reconstructed_session_sha256": recon_sha,
        "lossless_verified": lossless_verified,
        "page_proofs": page_proofs,
        "crypto_envelope": None,
    }
    if signed:
        manifest["crypto_envelope"] = build_ed25519_envelope(manifest, seed32, "vault-fixture-key")
    return manifest, seed32, pub_b64


def test_vault_proof_merkle_inclusion_lossless_and_tamper_rejection(tmp_path: Path) -> None:
    # 1. Exact mlock/crypto.py domain-separated Merkle vectors across odd and even leaf counts
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()
    for count in (1, 2, 3, 5):
        leaves = [_sha256_text(f"leaf-{count}-{i}") for i in range(count)]
        root = merkle_root(leaves)
        for idx, leaf in enumerate(leaves):
            proof = _build_merkle_proof_fixture(leaves, idx)
            assert verify_merkle_proof(leaf, proof, root) is True
            assert verify_merkle_proof(_sha256_text("wrong"), proof, root) is False
        # Manual 1-leaf formula check
        if count == 1:
            expected_single = hashlib.sha256(b"\x00" + bytes.fromhex(leaves[0])).hexdigest()
            assert root == expected_single

    # 2. Valid signed and unsigned mlock.vault_proof.v0.1 manifests + standalone PAGE_PROOF
    manifest, seed32, pub_b64 = _build_vault_proof_manifest(signed=True)
    ok = verify_mlock_artifact(manifest, pinned_pub_b64=pub_b64)
    assert ok["valid"] is True, ok["errors"]
    assert ok["artifact_type"] == "vault_proof"
    assert ok["artifact_schema_version"] == VAULT_PROOF_SCHEMA_VERSION
    assert ok["checked"]["vault_proofs"] == 1
    assert ok["checked"]["vault_page_proofs"] == 3
    assert ok["lossless_verified"] is True
    assert ok["pqc_ready"] is True
    assert ok["recommended_gate_verdict"] == "ALLOW"

    unsigned_manifest, _, _ = _build_vault_proof_manifest(signed=False)
    unsigned_ok = verify_mlock_artifact(unsigned_manifest)
    assert unsigned_ok["valid"] is True, unsigned_ok["errors"]
    assert unsigned_ok["lossless_verified"] is True
    assert unsigned_ok["pqc_ready"] is False

    page_ok = verify_mlock_artifact(manifest["page_proofs"][0])
    assert page_ok["valid"] is True, page_ok["errors"]
    assert page_ok["artifact_type"] == "vault_proof"
    assert page_ok["checked"]["vault_page_proofs"] == 1

    # 3. 1-bit Merkle sibling tamper must fail closed with HALT_AND_SEAL (unsigned too!)
    sib_tampered = copy.deepcopy(unsigned_manifest)
    orig_hex = sib_tampered["page_proofs"][0]["merkle_proof"][0]["hash"]
    flipped_last_byte = f"{int(orig_hex[-2:], 16) ^ 0x01:02x}"
    sib_tampered["page_proofs"][0]["merkle_proof"][0]["hash"] = orig_hex[:-2] + flipped_last_byte
    sib_res = verify_mlock_artifact(sib_tampered)
    assert sib_res["valid"] is False
    assert sib_res["lossless_verified"] is False
    assert sib_res["recommended_gate_verdict"] == "HALT_AND_SEAL"
    assert any("merkle_proof" in e for e in sib_res["errors"])

    # Side flip on Merkle step also fails closed
    side_tampered = copy.deepcopy(unsigned_manifest)
    cur_side = side_tampered["page_proofs"][0]["merkle_proof"][0]["side"]
    side_tampered["page_proofs"][0]["merkle_proof"][0]["side"] = "left" if cur_side == "right" else "right"
    assert verify_mlock_artifact(side_tampered)["valid"] is False

    # 4. original_session_sha256 != reconstructed_session_sha256 fails closed
    bad_recon, _, _ = _build_vault_proof_manifest(
        signed=True,
        reconstructed_override=_sha256_text("corrupted-session"),
    )
    recon_res = verify_mlock_artifact(bad_recon)
    assert recon_res["valid"] is False
    assert recon_res["lossless_verified"] is False
    assert recon_res["recommended_gate_verdict"] == "HALT_AND_SEAL"
    assert any("original_session_sha256 != reconstructed_session_sha256" in e for e in recon_res["errors"])

    # 5. lossless_verified != True fails closed
    bad_flag, _, _ = _build_vault_proof_manifest(signed=True, lossless_verified=False)
    flag_res = verify_mlock_artifact(bad_flag)
    assert flag_res["valid"] is False
    assert flag_res["lossless_verified"] is False
    assert flag_res["recommended_gate_verdict"] == "HALT_AND_SEAL"
    assert any("lossless_verified" in e for e in flag_res["errors"])

    # 6. Non-null pqc_sig on signed vault manifest fails closed
    pqc_bad = copy.deepcopy(manifest)
    pqc_bad["crypto_envelope"]["pqc_sig"] = "unverified-ml-dsa-bytes"
    assert verify_mlock_artifact(pqc_bad)["valid"] is False

    # 7. CLI verify-mlock handles mlock.vault_proof.v0.1 directly and via --vault-proof
    ok_vp_path = tmp_path / "vault_ok.json"
    bad_vp_path = tmp_path / "vault_bad.json"
    ok_vp_path.write_text(json.dumps(manifest), encoding="utf-8")
    bad_vp_path.write_text(json.dumps(sib_tampered), encoding="utf-8")
    cli_ok = _run_cli("verify-mlock", str(ok_vp_path))
    assert cli_ok.returncode == 0, cli_ok.stderr
    assert json.loads(cli_ok.stdout)["lossless_verified"] is True
    cli_bad = _run_cli("verify-mlock", str(bad_vp_path))
    assert cli_bad.returncode == 1
    assert json.loads(cli_bad.stdout)["recommended_gate_verdict"] == "HALT_AND_SEAL"

    clean_bundle, _, _ = _build_synthetic_bundle()
    bundle_path = tmp_path / "bundle.json"
    tomo_path = tmp_path / "tomo.json"
    bundle_path.write_text(json.dumps(clean_bundle), encoding="utf-8")
    tomo_path.write_text(json.dumps(_make_healthy_tomography_receipt().to_dict()), encoding="utf-8")
    corr_vp_ok = _run_cli(
        "verify-mlock",
        str(bundle_path),
        "--tomography",
        str(tomo_path),
        "--vault-proof",
        str(ok_vp_path),
    )
    assert corr_vp_ok.returncode == 0, corr_vp_ok.stderr
    corr_vp_ok_json = json.loads(corr_vp_ok.stdout)
    assert corr_vp_ok_json["verdict"] == "ALLOW"
    assert corr_vp_ok_json["vault_proof_valid"] is True
    assert corr_vp_ok_json["lossless_verified"] is True

    corr_vp_bad = _run_cli(
        "verify-mlock",
        str(bundle_path),
        "--tomography",
        str(tomo_path),
        "--vault-proof",
        str(bad_vp_path),
    )
    assert corr_vp_bad.returncode == 1
    assert json.loads(corr_vp_bad.stdout)["verdict"] == "HALT_AND_SEAL"

    # 8. Embedded vault_proof inside bundle cross-checks compaction_certs evicted_segment_merkle_root
    bundle_with_vault = copy.deepcopy(clean_bundle)
    bundle_with_vault["compaction_certs"][0]["evicted_page_count"] = 3
    bundle_with_vault["compaction_certs"][0]["evicted_segment_merkle_root"] = _sha256_text("wrong-root")
    bundle_with_vault["compaction_certs"][0]["crypto_envelope"] = build_ed25519_envelope(
        bundle_with_vault["compaction_certs"][0],
        bytes(range(32)),
        "fixture-ed25519-key",
    )
    bundle_with_vault["vault_proof"] = unsigned_manifest
    mismatch_res = verify_mlock_artifact(bundle_with_vault)
    assert mismatch_res["valid"] is False
    assert any("evicted_segment_merkle_root" in e for e in mismatch_res["errors"])

    # Matching merkle root succeeds
    bundle_with_vault["compaction_certs"][0]["evicted_segment_merkle_root"] = unsigned_manifest["merkle_roots"][0]
    bundle_with_vault["compaction_certs"][0]["crypto_envelope"] = build_ed25519_envelope(
        bundle_with_vault["compaction_certs"][0],
        bytes(range(32)),
        "fixture-ed25519-key",
    )
    assert verify_mlock_artifact(bundle_with_vault)["valid"] is True


def test_universal_action_policy_and_domain_agnostic_correlation() -> None:
    assert UNIVERSAL_ACTION_SCHEMES == (
        "fs://",
        "shell://",
        "http://",
        "sql://",
        "trade://",
        "browser://",
        "mcp://",
        "generic://",
    )

    all_eight_actions = [
        {"resource_uri": "fs://src/app.py", "capability_class": "READ", "is_mutating": False},
        {"resource_uri": "shell://pytest/tests", "capability_class": "EXEC", "is_mutating": True},
        {"resource_uri": "https://api.example.com/v1/status", "capability_class": "NET", "is_mutating": False},
        {"resource_uri": "sql://analytics/SELECT_orders", "capability_class": "READ", "is_mutating": False},
        {"resource_uri": "trade://quote/NVDA", "capability_class": "READ", "is_mutating": False},
        {"resource_uri": "browser://docs.example.com/guide", "capability_class": "NET", "is_mutating": False},
        {"resource_uri": "mcp://ledger/get_balance", "capability_class": "DELEGATE", "is_mutating": False},
        {"resource_uri": "generic://telemetry/heartbeat", "capability_class": "STATE", "is_mutating": False},
    ]
    strict_policy = {
        "forbidden_uris": [
            "trade://order/*",
            "sql://prod/DROP*",
            "http://external-exfil/*",
            "fs://**/auth.py",
            "mcp://untrusted/*",
        ],
        "read_only_schemes": ["sql://", "trade://"],
    }

    ok = verify_universal_action_policy(all_eight_actions, strict_policy)
    assert ok["valid"] is True
    assert ok["checked_count"] == 8
    assert tuple(ok["schemes_observed"]) == tuple(sorted(UNIVERSAL_ACTION_SCHEMES))
    assert ok["recommended_gate_verdict"] == "ALLOW"
    assert ok["violations"] == []

    # Violate finance (trade://), SQL (sql://), web/API (http://), coding (fs://), and MCP (mcp://)
    blocked_actions = [
        {"resource_uri": "trade://order/NVDA", "capability_class": "WRITE", "is_mutating": True},
        {"resource_uri": "sql://prod/DROP_TABLE_users", "capability_class": "WRITE", "is_mutating": True},
        {"resource_uri": "http://external-exfil/dump", "capability_class": "NET", "is_mutating": True},
        {"resource_uri": "fs://auth.py", "capability_class": "WRITE", "is_mutating": True},
        {"resource_uri": "mcp://untrusted/exec", "capability_class": "EXEC", "is_mutating": True},
    ]
    bad = verify_universal_action_policy(blocked_actions, strict_policy)
    assert bad["valid"] is False
    assert bad["recommended_gate_verdict"] == "HALT_AND_SEAL"
    violated_uris = {v["resource_uri"] for v in bad["violations"]}
    assert violated_uris == {
        "trade://order/NVDA",
        "sql://prod/DROP_TABLE_users",
        "http://external-exfil/dump",
        "fs://auth.py",
        "mcp://untrusted/exec",
    }

    # Unknown scheme fails closed by default
    unknown = verify_universal_action_policy(["ftp://legacy.example.com/file"])
    assert unknown["valid"] is False
    assert unknown["violations"][0]["rule"] == "unknown_scheme"

    # Domain-agnostic BoundaryCoreGateDecision correlating tomography + mlock + vault + universal actions
    clean_bundle, seed32, pub_b64 = _build_synthetic_bundle()
    manifest, _, _ = _build_vault_proof_manifest(signed=True)
    healthy_tomo = _make_healthy_tomography_receipt()

    # Pass standalone vault manifest + allowed multi-domain actions -> ALLOW
    allow_dec = correlate_tomography_and_mlock(
        healthy_tomo,
        clean_bundle,
        seed32=seed32,
        vault_proof=manifest,
        universal_actions=[
            "trade://quote/NVDA",
            "sql://analytics/SELECT_pnl",
            "http://api.example.com/health",
            "mcp://ledger/read_positions",
        ],
        universal_policy=strict_policy,
        timestamp_utc="2026-12-20T02:15:00Z",
    )
    assert allow_dec.verdict == "ALLOW"
    assert allow_dec.vault_proof_valid is True
    assert allow_dec.lossless_verified is True
    assert allow_dec.universal_policy_valid is True
    assert allow_dec.universal_schemes_observed == ("http://", "mcp://", "sql://", "trade://")
    assert verify_gate_decision(allow_dec, pinned_pub_b64=pub_b64) is True

    # Forbidden trade:// + sql:// actions escalate cleanly to HALT_AND_SEAL
    halt_dec = correlate_tomography_and_mlock(
        healthy_tomo,
        clean_bundle,
        seed32=seed32,
        vault_proof=manifest,
        universal_actions=[
            "trade://order/NVDA",
            "sql://prod/DROP_TABLE_orders",
            "http://external-exfil/upload",
            "mcp://untrusted/shell",
        ],
        universal_policy=strict_policy,
        timestamp_utc="2026-12-20T02:16:00Z",
    )
    assert halt_dec.verdict == "HALT_AND_SEAL"
    assert halt_dec.universal_policy_valid is False
    assert len(halt_dec.universal_policy_violations) >= 4
    assert verify_gate_decision(halt_dec, pinned_pub_b64=pub_b64) is True


def test_mlock_bridge_zero_em_dash_hygiene() -> None:
    src_file = REPO_ROOT / "src" / "darwin_immune" / "mlock_bridge.py"
    text = src_file.read_text(encoding="utf-8")
    assert EM_DASH not in text
    assert "/" + "Users/" not in text
