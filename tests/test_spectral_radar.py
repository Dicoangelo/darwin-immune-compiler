"""Tests for Metaventions BoundaryCore v0.5.0: Cross-Family Spectral Contagion Radar."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

import darwin_immune
from darwin_immune import (
    SPECTRAL_RADAR_SCHEMA_VERSION,
    SpectralContagionRadar,
    __version__,
    build_spectral_radar_receipt,
    compute_subspace_alignment,
    fisher_exact_pvalue,
    generate_ed25519_keypair,
    marchenko_pastur_bulk_edge,
    run_spectral_contagion_benchmark,
    verify_spectral_radar_receipt,
    wilson_confidence_interval,
)
from darwin_immune.cli import main as cli_main


@pytest.fixture(scope="module")
def benchmark_receipt() -> dict:
    return run_spectral_contagion_benchmark(seed=42)


def test_version_and_public_exports() -> None:
    assert __version__ == "0.6.0"
    assert hasattr(darwin_immune, "SpectralContagionRadar")
    assert hasattr(darwin_immune, "compute_subspace_alignment")
    assert hasattr(darwin_immune, "marchenko_pastur_bulk_edge")
    assert hasattr(darwin_immune, "verify_spectral_radar_receipt")
    assert hasattr(darwin_immune, "run_spectral_contagion_benchmark")


def test_pure_stdlib_ast_audit() -> None:
    radar_path = Path(__file__).resolve().parents[1] / "src" / "darwin_immune" / "spectral_radar.py"
    source = radar_path.read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert "\u2013" not in source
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


def test_subspace_alignment_orthogonal_vs_identity_and_rotation() -> None:
    # Orthogonal 3D subspaces in R^6 -> C_spec == 0.0, angles == (90, 90, 90)
    a = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ]
    b = [
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    ortho = compute_subspace_alignment(a, b, k=3)
    assert ortho.max_cos == pytest.approx(0.0, abs=1e-9)
    assert ortho.mean_cos_sq == pytest.approx(0.0, abs=1e-9)
    assert ortho.principal_angles_deg == pytest.approx((90.0, 90.0, 90.0), abs=1e-4)

    # Identical subspace -> C_spec == 1.0, angles == (0, 0, 0)
    ident = compute_subspace_alignment(a, a, k=3)
    assert ident.max_cos == pytest.approx(1.0, abs=1e-9)
    assert ident.mean_cos_sq == pytest.approx(1.0, abs=1e-9)
    assert ident.principal_angles_deg == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)

    # Rank-1 orthogonal vectors with k=3 must NOT suffer nullspace spurious overlap
    r1_a = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    r1_b = [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0, 0.0]]
    r1_align = compute_subspace_alignment(r1_a, r1_b, k=3)
    assert r1_align.k_effective == 1
    assert r1_align.mean_cos_sq == pytest.approx(0.0, abs=1e-9)

    # Exact 60-degree rotation in 2D plane
    theta = math.radians(60.0)
    v_a = [[1.0, 0.0, 0.0]]
    v_b = [[math.cos(theta), math.sin(theta), 0.0]]
    rot = compute_subspace_alignment(v_a, v_b, k=1)
    assert rot.max_cos == pytest.approx(0.5, abs=1e-6)
    assert rot.mean_cos_sq == pytest.approx(0.25, abs=1e-6)
    assert rot.principal_angles_deg[0] == pytest.approx(60.0, abs=1e-3)

    # Left mode when rows match and cols differ
    left_a = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
    left_b = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    left_align = compute_subspace_alignment(left_a, left_b, k=2, mode="auto")
    assert left_align.mode == "left"
    assert left_align.mean_cos_sq == pytest.approx(0.0, abs=1e-9)


def test_marchenko_pastur_bulk_edge_exact() -> None:
    mp = marchenko_pastur_bulk_edge(100, 25, sigma_sq=2.0, largest_eigenvalue=6.75)
    assert mp.aspect_ratio_gamma == pytest.approx(0.25, abs=1e-8)
    # lambda_plus = 2 * (1 + 0.5)^2 = 4.5; lambda_minus = 2 * (1 - 0.5)^2 = 0.5
    assert mp.lambda_plus == pytest.approx(4.5, abs=1e-8)
    assert mp.lambda_minus == pytest.approx(0.5, abs=1e-8)
    assert mp.bulk_edge_ratio == pytest.approx(1.5, abs=1e-8)
    assert mp.signal_spike_detected is True

    mp_noise = marchenko_pastur_bulk_edge(24, 5, sigma_sq=1.0, largest_eigenvalue=1.8)
    expected_plus = (1.0 + math.sqrt(5.0 / 24.0)) ** 2
    assert mp_noise.lambda_plus == pytest.approx(expected_plus, abs=1e-7)
    assert mp_noise.signal_spike_detected is False


def test_wilson_and_fisher_exact_helpers() -> None:
    w0 = wilson_confidence_interval(0, 100)
    assert w0["rate"] == 0.0
    assert w0["lower_95"] == 0.0
    assert w0["upper_95"] <= 0.037

    expected_p = 1.0 / math.comb(125, 25)
    got_p = fisher_exact_pvalue(25, 0, 0, 100, alternative="two-sided")
    assert got_p == pytest.approx(expected_p, rel=1e-9)


def test_radar_rms_spread_illusion_and_rank_per_dollar_pruning() -> None:
    # Build 3 orthogonal families + 1 duplicate wrapper with matching RMS spread
    f1 = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    ]
    f2 = [
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
    ]
    f3 = [
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    ]
    radar = SpectralContagionRadar(subspace_k=2, center=True)

    healthy = radar.evaluate(
        {"f1": f1, "f2": f2, "f3": f3},
        usd_costs={"f1": 1000.0, "f2": 1000.0, "f3": 1000.0},
    )
    assert healthy.verdict == "HEALTHY"
    assert healthy.pooled_erank == pytest.approx(6.0, abs=1e-6)
    assert healthy.mean_contagion_index == pytest.approx(0.0, abs=1e-9)
    assert healthy.rank_per_dollar.prune_candidates == ()

    # Add redundant duplicate of f1 -> marginal eRank < 0.15 -> prune candidate flagged
    dup = radar.evaluate(
        {"f1": f1, "f2": f2, "f3": f3, "f4_dup": f1},
        usd_costs={"f1": 1000.0, "f2": 1000.0, "f3": 1000.0, "f4_dup": 500.0},
    )
    assert "f4_dup" in dup.rank_per_dollar.prune_candidates
    assert dup.rank_per_dollar.estimated_usd_saved == pytest.approx(500.0, abs=1e-6)
    assert dup.rank_per_dollar.family_contributions[-1].marginal_erank < 0.15

    # Collapse all 3 families onto the same rank-1 axis while preserving exact RMS radius == 1.0
    collapsed_row = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    illusion = radar.evaluate(
        {"f1": collapsed_row, "f2": collapsed_row, "f3": collapsed_row},
        baseline_anchors={"f1": f1, "f2": f2, "f3": f3},
        baseline_pooled_erank=healthy.pooled_erank,
        baseline_rms_spread=healthy.pooled_rms_spread,
    )
    assert illusion.spread_shift_norm == pytest.approx(0.0, abs=1e-9)
    assert illusion.rms_spread_illusion_detected is True
    assert illusion.verdict == "RANK1_COLLAPSE"
    assert illusion.mean_contagion_index == pytest.approx(1.0, abs=1e-9)


def test_benchmark_track1_track2_and_null_controls(benchmark_receipt: dict) -> None:
    assert benchmark_receipt["schema_version"] == SPECTRAL_RADAR_SCHEMA_VERSION
    assert benchmark_receipt["scope_and_non_leakage"] == {
        "proves_byte_commitment_only": True,
        "empirical_scope": "deterministic_local_benchmark",
    }
    assert benchmark_receipt["crypto_envelope"]["pqc_reserved_alg"] == "ML-DSA-65"
    assert verify_spectral_radar_receipt(benchmark_receipt)["valid"] is True

    # Spectra present and normalized to ~1.0 for SVG plotting
    spectra = benchmark_receipt["spectra"]
    for key in ("healthy_spectrum", "illusion_spectrum", "diversified_factor_spectrum", "crowding_spectrum"):
        vals = spectra[key]
        assert len(vals) > 0
        assert sum(vals) == pytest.approx(1.0, abs=1e-4)

    # Track 1 checks
    t1 = benchmark_receipt["track1_ai_fleet"]
    comp = t1["comparison"]
    assert t1["healthy_fleet"]["verdict"] == "HEALTHY"
    assert t1["illusion_fleet"]["verdict"] == "RANK1_COLLAPSE"
    assert comp["erank_collapse_pct"] > 50.0
    assert comp["rms_spread_shift_pct"] <= 2.0
    assert comp["rms_spread_illusion_detected"] is True
    assert comp["illusion_mean_contagion_cspec"] > 0.80
    assert comp["healthy_mean_contagion_cspec"] < 0.05

    prune = t1["rank_per_dollar_prune_demo"]
    assert "family_delta_wrapper" in prune["prune_candidates"]
    assert prune["estimated_usd_saved"] == 6000.0

    stat = t1["statistical_validation"]
    assert stat["null_controls_total"] == 100
    assert stat["null_false_alarms"] == 0
    assert stat["null_wilson_95_ci"]["upper_95"] <= 0.037
    assert stat["contagion_trials_total"] == 25
    assert stat["contagion_detected"] == 25
    assert stat["fisher_exact_two_sided_p"] < 1e-20

    # Track 2 checks: MP bulk ratio & C_spec lead 2-sigma realized portfolio vol alert
    t2 = benchmark_receipt["track2_factor_crowding"]
    assert len(t2["windows"]) == 120
    lt = t2["lead_time_summary"]
    assert lt["mp_lead_time_bars"] is not None and lt["mp_lead_time_bars"] > 0
    assert lt["cspec_lead_time_bars"] is not None and lt["cspec_lead_time_bars"] > 0
    assert lt["mp_lead_time_to_drawdown_bars"] > lt["mp_lead_time_bars"]


def test_receipt_ed25519_sign_verify_and_1byte_tamper(tmp_path: Path) -> None:
    seed32, _ = generate_ed25519_keypair()
    receipt = build_spectral_radar_receipt(
        {"sample": 123, "verdict": "HEALTHY"},
        signing_seed=seed32,
        key_id="unit-test-key",
    )
    pub_b64 = receipt["crypto_envelope"]["public_key_b64"]
    ok_res = verify_spectral_radar_receipt(receipt, pinned_pub_b64=pub_b64)
    assert ok_res["valid"] is True
    assert ok_res["attestation_mode"] == "pinned_key"

    # Wrong pinned key fails closed
    _, other_pub = generate_ed25519_keypair()
    import base64

    wrong_key_b64 = base64.b64encode(other_pub).decode("ascii")
    assert verify_spectral_radar_receipt(receipt, pinned_pub_b64=wrong_key_b64)["valid"] is False

    # Write clean file and verify CLI exit 0
    clean_path = tmp_path / "receipt.json"
    clean_text = json.dumps(receipt, indent=2) + "\n"
    clean_path.write_text(clean_text, encoding="utf-8")
    assert cli_main(["spectral-radar", "--verify", str(clean_path)]) == 0

    # Flip 1 byte in payload -> fail closed + CLI exit 1
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(clean_text.replace("123", "124", 1), encoding="utf-8")
    assert verify_spectral_radar_receipt(tampered_path)["valid"] is False
    assert cli_main(["spectral-radar", "--verify", str(tampered_path)]) == 1


def test_deterministic_report_reproducibility(benchmark_receipt: dict) -> None:
    report_path = Path(__file__).resolve().parents[1] / "out" / "spectral_contagion_report.json"
    if not report_path.exists():
        pytest.skip("out/spectral_contagion_report.json not yet generated")
    raw_text = report_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["content_sha256"] == benchmark_receipt["content_sha256"]
    assert hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == hashlib.sha256(
        (json.dumps(benchmark_receipt, indent=2, sort_keys=False) + "\n").encode("utf-8")
    ).hexdigest()
    assert verify_spectral_radar_receipt(report_path)["valid"] is True
