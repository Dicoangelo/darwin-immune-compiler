"""Tests for Metaventions BoundaryCore v0.6.0: Range-Nullspace Proof-Carrying Kernel."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

import darwin_immune
from darwin_immune import (
    PQC_RESERVED_ALG,
    RN_KERNEL_SCHEMA_VERSION,
    RangeNullspaceKernel,
    __version__,
    build_rn_kernel_receipt,
    compute_pseudoinverse,
    decompose_range_nullspace,
    generate_ed25519_keypair,
    run_rn_kernel_benchmark,
    verify_rn_kernel_receipt,
)
from darwin_immune.cli import main as cli_main


@pytest.fixture(scope="module")
def benchmark_receipt() -> dict:
    return run_rn_kernel_benchmark(seed=42)


def test_version_and_public_exports() -> None:
    assert __version__ == "0.7.0"
    for sym in (
        "RN_KERNEL_SCHEMA_VERSION",
        "RangeNullspaceKernel",
        "decompose_range_nullspace",
        "compute_pseudoinverse",
        "build_rn_kernel_receipt",
        "verify_rn_kernel_receipt",
        "run_rn_kernel_benchmark",
    ):
        assert hasattr(darwin_immune, sym), f"Missing export: {sym}"


def test_pure_stdlib_ast_and_hygiene_audit() -> None:
    kernel_path = Path(__file__).resolve().parents[1] / "src" / "darwin_immune" / "rn_kernel.py"
    source = kernel_path.read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert "\u2013" not in source
    assert "".join(("e", "z", "r", "a")) not in source.lower()
    tree = ast.parse(source)
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"Non-stdlib import detected: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            assert root in stdlib, f"Non-stdlib import detected: {node.module}"


def test_exact_rank2_to_rank4_projectors_and_pseudoinverse() -> None:
    s1 = {"name": "s1", "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], "noise_var": 0.01}
    s2 = {"name": "s2", "jacobian": [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]], "noise_var": 0.01}

    d1 = decompose_range_nullspace([s1])
    assert d1.rank == 2
    assert d1.nullity == 2
    assert d1.condition_number == pytest.approx(1.0, abs=1e-9)

    # Check P_meas + P_null == I, symmetry, idempotency, orthogonality
    for i in range(4):
        for j in range(4):
            expected_id = 1.0 if i == j else 0.0
            assert d1.p_meas[i][j] + d1.p_null[i][j] == pytest.approx(expected_id, abs=1e-10)
            assert d1.p_meas[i][j] == pytest.approx(d1.p_meas[j][i], abs=1e-10)
            p_sq = sum(d1.p_meas[i][k] * d1.p_meas[k][j] for k in range(4))
            assert p_sq == pytest.approx(d1.p_meas[i][j], abs=1e-10)
            p_ortho = sum(d1.p_meas[i][k] * d1.p_null[k][j] for k in range(4))
            assert p_ortho == pytest.approx(0.0, abs=1e-10)

    # Check Moore-Penrose identity J J^+ J == J
    pinv = compute_pseudoinverse(s1["jacobian"])
    jj = s1["jacobian"]
    for i in range(2):
        for j in range(4):
            val = sum(
                jj[i][r] * sum(pinv[r][c] * jj[c][j] for c in range(2))
                for r in range(4)
            )
            assert val == pytest.approx(jj[i][j], abs=1e-10)

    # Intersecting S1 + S2 collapses nullspace completely: rank=4, nullity=0, cond=1.0
    d2 = decompose_range_nullspace([s1, s2])
    assert d2.rank == 4
    assert d2.nullity == 0
    assert d2.condition_number == pytest.approx(1.0, abs=1e-9)
    for i in range(4):
        for j in range(4):
            expected_id = 1.0 if i == j else 0.0
            assert d2.p_meas[i][j] == pytest.approx(expected_id, abs=1e-10)
            assert d2.p_null[i][j] == pytest.approx(0.0, abs=1e-10)


def test_eer_pfr_conservation_and_typed_objects() -> None:
    kernel = RangeNullspaceKernel()
    s1 = {"name": "s1", "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], "noise_var": 0.01}

    # Test mixed vector, pure range vector, pure nullspace vector, and zero vector
    for x_hat in (
        [1.0, 0.5, -0.6, 0.7],
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ):
        y_obs = [x_hat[0] + x_hat[2], x_hat[1] + x_hat[3]]
        rep = kernel.audit(sensors=[s1], y_obs=y_obs, x_hat=x_hat, x_prior_a=[0.0, 0.0, 0.0, 0.0])
        assert rep["metrics"]["eer"] + rep["metrics"]["pfr"] == pytest.approx(1.0, abs=1e-12)
        assert rep["evidenced"]["eer"] == rep["metrics"]["eer"]
        assert rep["prior_inferred"]["pfr"] == rep["metrics"]["pfr"]
        for key in ("metrics", "evidenced", "prior_inferred", "anomaly_anchor", "next_orthogonal_sensor", "action_verdict"):
            assert key in rep
        # Reconstruction check: p_meas + p_null == x_hat
        for i in range(4):
            rebuilt = rep["evidenced"]["p_meas_vector"][i] + rep["prior_inferred"]["p_null_vector"][i]
            assert rebuilt == pytest.approx(x_hat[i], abs=1e-7)


def test_hideability_separation_and_d_optimal_ranking() -> None:
    kernel = RangeNullspaceKernel()
    s1 = {"name": "s1", "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], "noise_var": 0.01}
    claims = [
        {"name": "hidden", "direction": [1.0, 0.0, -1.0, 0.0]},
        {"name": "weak", "direction": [1.0, 0.0, -0.5, 0.0]},
        {"name": "evidenced", "direction": [1.0, 0.0, 1.0, 0.0]},
    ]
    candidates = [
        {
            "name": "redundant_clone",
            "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
            "noise_var": 0.01,
            "cost_usd": 50.0,
        },
        {
            "name": "partial_ortho",
            "jacobian": [[1.0, 0.0, -1.0, 0.0]],
            "noise_var": 0.04,
            "cost_usd": 75.0,
        },
        {
            "name": "full_ortho",
            "jacobian": [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
            "noise_var": 0.01,
            "cost_usd": 100.0,
        },
    ]
    rep = kernel.audit(
        sensors=[s1],
        y_obs=[0.4, 1.2],
        x_hat=[1.0, 0.5, -0.6, 0.7],
        x_prior_a=[0.8, -0.1, -0.8, 0.1],
        feature_claims=claims,
        candidate_sensors=candidates,
    )
    by_name = {item["name"]: item for item in rep["metrics"]["hideability_scores"]}
    assert by_name["hidden"]["rho"] == pytest.approx(0.0, abs=1e-8)
    assert by_name["hidden"]["classification"] == "HIDEABLE_IN_NULLSPACE"
    assert 0.15 <= by_name["weak"]["rho"] < 0.45
    assert by_name["weak"]["classification"] == "WEAKLY_OBSERVABLE"
    assert by_name["evidenced"]["rho"] == pytest.approx(1.0, abs=1e-8)
    assert by_name["evidenced"]["classification"] == "EVIDENCED"

    # D-optimal ranking checks exact analytic delta_logdet values
    ranked = rep["next_orthogonal_sensor"]["candidates"]
    assert [c["name"] for c in ranked] == ["full_ortho", "partial_ortho", "redundant_clone"]
    assert rep["next_orthogonal_sensor"]["recommended"]["name"] == "full_ortho"
    assert ranked[0]["delta_logdet"] == pytest.approx(2.0 * math.log(201.0), abs=1e-6)
    assert ranked[0]["nullspace_coverage"] == pytest.approx(200.0 / 201.0, abs=1e-6)
    assert ranked[0]["gain_per_dollar"] == pytest.approx(2.0 * math.log(201.0) / 100.0, abs=1e-6)
    assert ranked[2]["nullspace_coverage"] == pytest.approx(0.0, abs=1e-8)
    assert ranked[2]["delta_logdet"] == pytest.approx(2.0 * math.log(401.0 / 201.0), abs=1e-6)


def test_benchmark_scenarios_psd_collapse_escalation_and_calibration(benchmark_receipt: dict) -> None:
    assert benchmark_receipt["schema_version"] == RN_KERNEL_SCHEMA_VERSION
    assert benchmark_receipt["scope_and_non_leakage"] == {
        "proves_byte_commitment_only": True,
        "empirical_scope": "deterministic_local_benchmark",
    }
    assert benchmark_receipt["crypto_envelope"]["pqc_reserved_alg"] == PQC_RESERVED_ALG
    assert verify_rn_kernel_receipt(benchmark_receipt)["valid"] is True

    s1 = benchmark_receipt["scenarios"]["single_sensor_nullspace"]
    s2 = benchmark_receipt["scenarios"]["joint_nullspace_collapse"]
    s3 = benchmark_receipt["scenarios"]["prior_healing_anomaly"]

    # Scenario 1: nullspace quarantine + complementary Sensor 2 recommendation
    assert s1["metrics"]["rank"] == 2
    assert s1["metrics"]["nullity"] == 2
    assert s1["metrics"]["eer"] < 0.65
    assert s1["metrics"]["eer"] + s1["metrics"]["pfr"] == pytest.approx(1.0, abs=1e-12)
    assert s1["prior_inferred"]["quarantined_from_action"] is True
    assert s1["action_verdict"] == "QUARANTINE_NULLSPACE"
    assert s1["next_orthogonal_sensor"]["recommended"]["name"] == "sensor_2_orthogonal_diff"

    # Scenario 2: full nullspace collapse -> rank 4, nullity 0, cond 1.0, ALLOW
    assert s2["metrics"]["rank"] == 4
    assert s2["metrics"]["nullity"] == 0
    assert s2["metrics"]["condition_number"] == pytest.approx(1.0, abs=1e-8)
    assert s2["metrics"]["eer"] == pytest.approx(1.0, abs=1e-8)
    assert s2["metrics"]["pfr"] == pytest.approx(0.0, abs=1e-8)
    assert s2["metrics"]["dfs"] == pytest.approx(4.0 * 200.0 / 201.0, abs=1e-6)
    assert s2["metrics"]["bayesian_precision_share"] == pytest.approx([200.0 / 201.0] * 4, abs=1e-6)
    assert s2["prior_inferred"]["quarantined_from_action"] is False
    assert s2["action_verdict"] == "ALLOW"

    # Prior sensitivity contrast: psd_w2 > 0 in S1 and collapses by >99% in S2
    contrast = benchmark_receipt["prior_sensitivity_contrast"]
    assert contrast["single_sensor_psd_w2"] > 2.0
    assert contrast["joint_sensor_psd_w2"] < 0.02
    assert contrast["psd_w2_collapse_pct"] > 99.0
    assert s2["metrics"]["psd_w2"] == pytest.approx(s1["metrics"]["psd_w2"] / 201.0, abs=1e-6)

    # Scenario 3: anti-prior-healing escalation locks and escalates
    assert s3["anomaly_anchor"]["triggered"] is True
    assert s3["anomaly_anchor"]["anti_prior_healing_locked"] is True
    assert s3["anomaly_anchor"]["chi2_red"] > 2.5
    assert s3["anomaly_anchor"]["max_abs_z"] > 3.0
    assert s3["anomaly_anchor"]["flagged_indices"] == [0, 2]
    assert s3["action_verdict"] == "ESCALATE_ANOMALY"

    # 50 null vs 25 planted hallucinations calibration
    cal = benchmark_receipt["hideability_calibration"]
    assert cal["null_trials_total"] == 50
    assert cal["null_false_positives"] == 0
    assert cal["planted_trials_total"] == 25
    assert cal["planted_detected"] == 25
    expected_p = 1.0 / math.comb(75, 25)
    assert cal["fisher_exact_two_sided_p"] == pytest.approx(expected_p, rel=1e-9)
    assert cal["null_min_rho"] >= 0.45
    assert cal["planted_max_rho"] < 0.15

    # Metadata examples present
    assert "financial_l2_to_l3" in benchmark_receipt["domain_examples"]
    assert "ai_latent_state_tomography" in benchmark_receipt["domain_examples"]


def test_anti_prior_healing_blocks_manual_normal_prior_smoothing() -> None:
    kernel = RangeNullspaceKernel()
    s1 = {"name": "s1", "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], "noise_var": 0.01}
    # Force a prior-healed x_hat=[0,0,0,0] when y_obs has a large anomaly
    rep = kernel.audit(
        sensors=[s1],
        y_obs=[0.0, 1.2],
        x_hat=[0.0, 0.0, 0.0, 0.0],
        x_prior_a=[0.0, 0.0, 0.0, 0.0],
    )
    assert rep["anomaly_anchor"]["triggered"] is True
    assert rep["anomaly_anchor"]["anti_prior_healing_locked"] is True
    assert rep["anomaly_anchor"]["flagged_indices"] == [1]
    assert rep["action_verdict"] == "ESCALATE_ANOMALY"


def test_receipt_signature_verification_and_tamper_rejection(tmp_path: Path) -> None:
    seed32, _ = generate_ed25519_keypair()
    receipt = build_rn_kernel_receipt(
        {"sample": 42, "action_verdict": "ALLOW"},
        signing_seed=seed32,
        key_id="rn-test-key",
    )
    pub_b64 = receipt["crypto_envelope"]["public_key_b64"]
    ok = verify_rn_kernel_receipt(receipt, pubkey_b64=pub_b64)
    assert ok["valid"] is True
    assert ok["attestation_mode"] == "pinned_key"
    assert len(ok["public_key_fingerprint"]) == 64

    # Wrong key fails closed
    _, other_pub = generate_ed25519_keypair()
    wrong_b64 = base64.b64encode(other_pub).decode("ascii")
    assert verify_rn_kernel_receipt(receipt, pubkey_b64=wrong_b64)["valid"] is False

    # Missing/wrong pqc_reserved_alg fails closed
    bad_pqc = json.loads(json.dumps(receipt))
    bad_pqc["crypto_envelope"]["pqc_reserved_alg"] = "NONE"
    assert verify_rn_kernel_receipt(bad_pqc)["valid"] is False

    # 1-byte tamper in payload fails closed both in-memory and via CLI
    clean_path = tmp_path / "rn_clean.json"
    clean_text = json.dumps(receipt, indent=2) + "\n"
    clean_path.write_text(clean_text, encoding="utf-8")
    assert cli_main(["rn-kernel", "--verify", str(clean_path)]) == 0

    tampered_path = tmp_path / "rn_tampered.json"
    tampered_path.write_text(clean_text.replace("42", "43", 1), encoding="utf-8")
    assert verify_rn_kernel_receipt(tampered_path)["valid"] is False
    assert cli_main(["rn-kernel", "--verify", str(tampered_path)]) == 1


def test_cli_benchmark_and_audit_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench_out = tmp_path / "rn_bench.json"
    assert cli_main(["rn-kernel", "--benchmark", "--seed", "42", "--out", str(bench_out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema_version"] == RN_KERNEL_SCHEMA_VERSION
    assert summary["verified"] is True
    assert cli_main(["rn-kernel", "--verify", str(bench_out)]) == 0
    capsys.readouterr()

    audit_in = tmp_path / "audit_in.json"
    audit_out = tmp_path / "audit_out.json"
    audit_in.write_text(
        json.dumps(
            {
                "sensors": [
                    {"name": "s1", "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], "noise_var": 0.01}
                ],
                "y_obs": [0.4, 1.2],
                "x_hat": [1.0, 0.5, -0.6, 0.7],
                "x_prior_a": [0.8, -0.1, -0.8, 0.1],
                "x_prior_b": [-0.6, 0.4, 0.6, -0.4],
                "prior_var": 1.0,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["rn-kernel", "--audit", str(audit_in), "--out", str(audit_out), "--json"]) == 0
    audit_receipt = json.loads(capsys.readouterr().out)
    assert audit_receipt["schema_version"] == RN_KERNEL_SCHEMA_VERSION
    assert audit_receipt["action_verdict"] == "QUARANTINE_NULLSPACE"
    assert verify_rn_kernel_receipt(audit_out)["valid"] is True
    assert cli_main(["rn-kernel", "--verify", str(audit_out)]) == 0


def test_deterministic_report_reproducibility(benchmark_receipt: dict) -> None:
    report_path = Path(__file__).resolve().parents[1] / "out" / "rn_kernel_report.json"
    if not report_path.exists():
        pytest.skip("out/rn_kernel_report.json not yet generated")
    raw_text = report_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text
    assert "\u2013" not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["content_sha256"] == benchmark_receipt["content_sha256"]
    assert hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == hashlib.sha256(
        (json.dumps(benchmark_receipt, indent=2, sort_keys=False) + "\n").encode("utf-8")
    ).hexdigest()
    assert verify_rn_kernel_receipt(report_path)["valid"] is True
