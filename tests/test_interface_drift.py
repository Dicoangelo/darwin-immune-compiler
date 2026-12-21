"""Tests for Metaventions BoundaryCore v0.8.0 interface_drift module."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

from darwin_immune import (
    INTERFACE_DRIFT_SCHEMA_VERSION,
    ProcrustesRankGate,
    ReadoutMisalignmentSensor,
    __version__,
    audit_experiment_report,
    run_interface_drift_benchmark,
    subspace_principal_angle_drift,
    verify_interface_drift_receipt,
)
from darwin_immune.cli import main as cli_main


def test_version_bumped_to_0_8_0() -> None:
    assert __version__ == "0.8.0"


def test_procrustes_rank_gate_all_three_verdicts() -> None:
    gate = ProcrustesRankGate(min_ratio=2.0, min_anchors_low_rank=8, pc_fraction=0.25)

    low = gate.evaluate(n_anchors=4, ambient_dim=1536)
    assert low["verdict"] == "INSUFFICIENT_ANCHORS"
    assert low["recommended_max_pcs"] == 0

    l4_trap = gate.evaluate(n_anchors=65, ambient_dim=1536)
    assert l4_trap["verdict"] == "DOWNGRADE_LOW_RANK_PCA"
    assert l4_trap["unconstrained_orthogonal_dims"] == 1536 - 65
    assert l4_trap["recommended_max_pcs"] == 16

    ok = gate.evaluate(n_anchors=3200, ambient_dim=1536)
    assert ok["verdict"] == "ALLOW_FULL_PROCRUSTES"
    assert ok["recommended_max_pcs"] == 1536


def test_dark_memory_vs_erasure_vs_collapse_classification() -> None:
    sensor = ReadoutMisalignmentSensor()

    healthy = sensor.classify(
        forgetting_rate=0.04,
        delta_ehyp_pct=0.0,
        delta_erank_pct=0.0,
        subspace_drift_sin2=0.08,
        ft_to_base_recovery_rate=0.98,
    )
    assert healthy["verdict"] == "HEALTHY"

    dm = sensor.classify(
        forgetting_rate=0.785,
        delta_ehyp_pct=0.0,
        delta_erank_pct=-0.022,
        subspace_drift_sin2=0.85,
        ft_to_base_recovery_rate=1.0,
        base_to_ft_raw_rate=0.054,
    )
    assert dm["verdict"] == "READOUT_MISALIGNMENT_DARK_MEMORY"
    assert dm["scalar_geometry_blind"] is True

    erased = sensor.classify(
        forgetting_rate=0.70,
        delta_ehyp_pct=0.0,
        delta_erank_pct=0.0,
        subspace_drift_sin2=0.60,
        ft_to_base_recovery_rate=0.25,
    )
    assert erased["verdict"] == "REPRESENTATION_ERASURE"

    collapsed = sensor.classify(
        forgetting_rate=0.65,
        delta_ehyp_pct=5.0,
        delta_erank_pct=-42.0,
        subspace_drift_sin2=0.70,
        ft_to_base_recovery_rate=0.30,
    )
    assert collapsed["verdict"] == "SPECTRAL_COLLAPSE"


def test_subspace_drift_zero_on_identity_positive_on_rotation() -> None:
    rng = random.Random(7)
    base = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(24)]
    same = subspace_principal_angle_drift(base, base, k=6)
    assert same["drift_sin2"] < 1e-6

    # Rotate pairs (0, 6), (1, 7), ... by 90 degrees -> orthogonal subspace shift
    rot = [[row[(j + 6) % 12] if j < 6 else -row[(j - 6) % 12] for j in range(12)] for row in base]
    shifted = subspace_principal_angle_drift(base, rot, k=4)
    assert shifted["drift_sin2"] > 0.25
    assert math.isclose(shifted["erank_base"], shifted["erank_adapted"], rel_tol=1e-3)


def test_benchmark_calibration_and_tamper_rejection(tmp_path: Path) -> None:
    out_p = tmp_path / "interface_drift_report.json"
    receipt = run_interface_drift_benchmark(seed=42, out_path=out_p)
    assert receipt["schema_version"] == INTERFACE_DRIFT_SCHEMA_VERSION
    assert receipt["scenarios"]["healthy_jitter"]["verdict"] == "HEALTHY"
    assert receipt["scenarios"]["dark_memory_rotation"]["verdict"] == "READOUT_MISALIGNMENT_DARK_MEMORY"
    assert receipt["scenarios"]["spectral_collapse"]["verdict"] == "SPECTRAL_COLLAPSE"
    assert receipt["scenarios"]["rank_gate_l4_trap"]["verdict"] == "DOWNGRADE_LOW_RANK_PCA"
    assert receipt["scenarios"]["rank_gate_supported"]["verdict"] == "ALLOW_FULL_PROCRUSTES"

    cal = receipt["calibration"]
    assert cal["null_false_positives"] == 0
    assert cal["dark_memory_detected"] >= 23
    assert cal["spectral_collapse_detected"] == 25

    ok = verify_interface_drift_receipt(out_p)
    assert ok["valid"] is True

    tampered = copy.deepcopy(receipt)
    tampered["calibration"]["null_false_positives"] = 99
    bad = verify_interface_drift_receipt(tampered)
    assert bad["valid"] is False


def test_audit_real_shaped_oft_report_and_cli(tmp_path: Path) -> None:
    sample = {
        "model_id": "Qwen/Qwen2.5-1.5B",
        "key_layer": 14,
        "n_train_align": 65,
        "arms": {
            "oft_pure_lr1.5e-3": {
                "test_retained_pct": 21.54,
                "delta_ehyp_pct": 0.0,
                "delta_erank_pct": 0.0,
                "drift_k32": 0.8285,
                "b2f_raw_pct": 11.76,
                "f2b_raw_pct": 100.0,
            }
        },
    }
    in_p = tmp_path / "sample.json"
    out_p = tmp_path / "audit_out.json"
    in_p.write_text(json.dumps(sample), encoding="utf-8")

    receipt = audit_experiment_report(in_p, ambient_dim=1536, out_path=out_p)
    assert receipt["summary"]["dark_memory_arms"] == 1
    assert receipt["summary"]["scalar_geometry_blind_arms"] == 1
    assert receipt["summary"]["procrustes_verdict"] == "DOWNGRADE_LOW_RANK_PCA"
    assert cli_main(["interface-drift", "--verify", str(out_p)]) == 0
