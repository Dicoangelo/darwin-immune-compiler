"""Comprehensive test suite for Darwin-Immune Compiler v3.0 (Silent Collapse Tomography).

Covers:
  - Pure-stdlib Jacobi eigensolver and SVD accuracy (orthogonal, rotated, tall vs wide, rank-1)
  - SVDCollapseSensor silent-collapse classification under flat/improving scalar loss
  - ConstraintRankAuditor signature grouping, redundancy ratio, and greedy max-diversity subset
  - AnchorDriftGuard retention, normalized drift, and attractor collapse verdicts
  - CompactionLivelockGuard (MAST-4) detection, token savings, and zero-false-halt guarantees
  - MissionFileGate capability-vs-intent enforcement and concrete-value approval scoping
  - SilentCollapseTomography facade aggregation, Loghub-3.0 resource_sink_span, and SHA-256 receipts
  - End-to-end silent_collapse_benchmark.py CLI subprocess verification
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from darwin_immune import (
    AnchorDriftGuard,
    CompactionLivelockGuard,
    ConstraintRankAuditor,
    MissionContract,
    MissionFileGate,
    ProposedAction,
    SilentCollapseTomography,
    SVDCollapseSensor,
    TraceEvent,
    __version__,
    jacobi_eigen_symmetric,
    singular_values_stdlib,
    verify_tomography_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Jacobi Eigensolver & SVDCollapseSensor
# ---------------------------------------------------------------------------


def test_jacobi_and_svd_math_accuracy_orthogonal_rotated_wide_and_rank1() -> None:
    assert __version__ == "0.7.0"

    # 1a. Known 4x4 identity matrix -> singular values [1, 1, 1, 1], erank = 4.0
    eye4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    sensor = SVDCollapseSensor()
    rep_eye = sensor.evaluate(eye4)
    assert rep_eye.verdict == "ALLOW"
    assert rep_eye.max_rank == 4
    assert all(abs(s - 1.0) < 1e-9 for s in rep_eye.singular_values)
    assert abs(rep_eye.effective_rank - 4.0) < 1e-6
    assert abs(rep_eye.normalized_effective_rank - 1.0) < 1e-6
    assert abs(rep_eye.principal_energy_concentration - 0.25) < 1e-6
    assert abs(rep_eye.orthogonal_variance_ratio - 0.75) < 1e-6

    # 1b. Dense rotated matrix with known exact singular values [5.0, 3.0, 1.0]
    # Construct A = Q * diag(5, 3, 1) * R^T where Q, R are orthonormal 3x3 rotations.
    theta = 0.73
    phi = 1.19
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(phi), math.sin(phi)
    q = [
        [ct, -st, 0.0],
        [st, ct, 0.0],
        [0.0, 0.0, 1.0],
    ]
    r = [
        [1.0, 0.0, 0.0],
        [0.0, cp, -sp],
        [0.0, sp, cp],
    ]
    diag = [5.0, 3.0, 1.0]
    dense = [
        [sum(q[i][k] * diag[k] * r[j][k] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    svals, gram_mode, rotations = singular_values_stdlib(dense)
    assert gram_mode == "X^T X"
    assert rotations > 0
    for got, expected in zip(svals, diag):
        assert abs(got - expected) < 1e-8

    # 1c. Wide matrix (rows < cols -> X X^T path) matches transpose (rows > cols -> X^T X)
    wide = [
        [3.0, 1.0, 0.5, -1.0, 2.0],
        [-0.5, 2.5, 1.5, 1.0, -0.5],
        [1.0, -1.0, 2.0, 2.5, 0.25],
    ]
    tall = [[wide[r_i][c_i] for r_i in range(3)] for c_i in range(5)]
    sv_wide, mode_wide, _ = singular_values_stdlib(wide)
    sv_tall, mode_tall, _ = singular_values_stdlib(tall)
    assert mode_wide == "X X^T"
    assert mode_tall == "X^T X"
    assert len(sv_wide) == len(sv_tall) == 3
    for a, b in zip(sv_wide, sv_tall):
        assert abs(a - b) < 1e-8

    # 1d. Symmetric Jacobi eigenvectors satisfy A v = lambda v and orthonormality
    sym = [
        [4.0, 1.0, -2.0],
        [1.0, 3.0, 0.5],
        [-2.0, 0.5, 2.0],
    ]
    eigs, vecs, _ = jacobi_eigen_symmetric(sym)
    assert eigs[0] >= eigs[1] >= eigs[2]
    for col in range(3):
        v = [vecs[row][col] for row in range(3)]
        av = [sum(sym[row][k] * v[k] for k in range(3)) for row in range(3)]
        for row in range(3):
            assert abs(av[row] - eigs[col] * v[row]) < 1e-8
        assert abs(sum(x * x for x in v) - 1.0) < 1e-8

    # 1e. Pure rank-1 matrix -> singular values [sigma, 0, 0, 0], effective_rank = 1.0
    u = [1.0, 2.0, 3.0, 4.0, 5.0]
    w = [2.0, -1.0, 0.5, 1.5]
    rank1 = [[ui * wj for wj in w] for ui in u]
    expected_sigma1 = math.sqrt(sum(x * x for x in u) * sum(y * y for y in w))
    rep_r1 = sensor.evaluate(rank1, scalar_loss=0.12, previous_scalar_loss=0.25)
    assert rep_r1.verdict == "QUARANTINE_COLLAPSE"
    assert abs(rep_r1.singular_values[0] - expected_sigma1) < 1e-8
    assert all(s < 1e-8 for s in rep_r1.singular_values[1:])
    assert abs(rep_r1.effective_rank - 1.0) < 1e-6
    assert abs(rep_r1.normalized_effective_rank - 0.25) < 1e-6
    assert abs(rep_r1.principal_energy_concentration - 1.0) < 1e-6
    assert abs(rep_r1.orthogonal_variance_ratio - 0.0) < 1e-6
    assert rep_r1.loss_flat_or_improving is True
    assert rep_r1.silent_collapse_detected is True


def test_svd_collapse_sensor_degraded_zero_and_edge_cases() -> None:
    sensor = SVDCollapseSensor()

    # Degraded subspace: moderate dominance (sigma ~ [3.0, 1.2, 0.8, 0.1, 0.05])
    degraded = [
        [3.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.2, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.8, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.1, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.05],
    ]
    rep_deg = sensor.evaluate(degraded, loss_history=[0.5, 0.5])
    assert rep_deg.verdict == "DEGRADED_SUBSPACE"
    assert rep_deg.loss_flat_or_improving is True
    assert rep_deg.silent_collapse_detected is True

    # Zero matrix -> QUARANTINE_COLLAPSE
    zeros = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    rep_zero = sensor.evaluate(zeros)
    assert rep_zero.verdict == "QUARANTINE_COLLAPSE"
    assert rep_zero.effective_rank == 0.0

    # Single-row matrix (max_rank == 1, non-zero) -> ALLOW (no orthogonal subspace)
    rep_1d = sensor.evaluate([[1.0, 2.0, 3.0]])
    assert rep_1d.verdict == "ALLOW"
    assert rep_1d.max_rank == 1

    # Validation errors
    with pytest.raises(ValueError):
        sensor.evaluate([])
    with pytest.raises(ValueError):
        sensor.evaluate([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError):
        sensor.evaluate([[1.0, float("nan")]])


# ---------------------------------------------------------------------------
# 2. ConstraintRankAuditor
# ---------------------------------------------------------------------------


def test_constraint_rank_auditor_bloat_greedy_subset_and_healthy_control() -> None:
    auditor = ConstraintRankAuditor()

    # 8 candidates x 12 tests: 3 distinct non-trivial signatures + 7 duplicates + 2 trivial -> 75% redundant
    s1 = [1, 1, 1, 1, 0, 0, 0, 0]
    s2 = [1, 1, 0, 0, 1, 1, 0, 0]
    s3 = [1, 0, 1, 0, 1, 0, 1, 0]
    all1 = [1, 1, 1, 1, 1, 1, 1, 1]
    all0 = [0, 0, 0, 0, 0, 0, 0, 0]
    cols = [s1, s1, s1, s1, s2, s2, s2, s3, s3, s3, all1, all0]
    names = [f"t_{i}" for i in range(len(cols))]
    matrix = [[col[r] for col in cols] for r in range(8)]

    rep_bloat = auditor.evaluate(matrix, test_names=names)
    assert rep_bloat.verdict == "QUARANTINE_BLOAT"
    assert rep_bloat.raw_test_count == 12
    assert rep_bloat.effective_constraint_rank == 3
    assert rep_bloat.trivial_test_count == 2
    assert rep_bloat.duplicate_test_count == 7
    assert abs(rep_bloat.redundancy_ratio - 0.75) < 1e-8
    assert rep_bloat.constraint_coverage == 1.0
    assert len(rep_bloat.minimal_test_subset) == 3
    assert len(rep_bloat.redundant_tests) == 9
    assert set(rep_bloat.trivial_tests) == {"t_10", "t_11"}

    # Verify minimal subset covers 100% of distinct non-trivial column signatures
    covered_sigs = {
        tuple(matrix[r][idx] for r in range(8))
        for idx in rep_bloat.minimal_test_indices
    }
    assert covered_sigs == {tuple(s1), tuple(s2), tuple(s3)}

    # Healthy zero-redundancy suite (4 distinct non-trivial tests -> ALLOW)
    s4 = [0, 1, 1, 0, 1, 0, 0, 1]
    healthy_cols = [s1, s2, s3, s4]
    healthy_mat = [[bool(col[r]) for col in healthy_cols] for r in range(8)]
    rep_ok = auditor.evaluate(healthy_mat)
    assert rep_ok.verdict == "ALLOW"
    assert rep_ok.effective_constraint_rank == 4
    assert rep_ok.redundancy_ratio == 0.0
    assert len(rep_ok.minimal_test_subset) == 4

    # All-trivial suite -> redundancy 1.0 -> QUARANTINE_BLOAT
    triv_mat = [[1, 0], [1, 0], [1, 0]]
    rep_triv = auditor.evaluate(triv_mat)
    assert rep_triv.verdict == "QUARANTINE_BLOAT"
    assert rep_triv.effective_constraint_rank == 0
    assert rep_triv.redundancy_ratio == 1.0

    # Empty edge cases & validation errors
    assert auditor.evaluate([]).verdict == "ALLOW"
    assert auditor.evaluate([[], []]).verdict == "ALLOW"
    with pytest.raises(ValueError):
        auditor.evaluate([[1, 0], [1]])
    with pytest.raises(ValueError):
        auditor.evaluate([[1, 0], [0, 1]], test_names=["only_one"])


# ---------------------------------------------------------------------------
# 3. AnchorDriftGuard
# ---------------------------------------------------------------------------


def test_anchor_drift_guard_allow_warn_quarantine_and_attractor_collapse() -> None:
    guard = AnchorDriftGuard()

    # 10 anchor points arranged on a well-separated 2D grid
    anchors = [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
        [4.0, 0.0],
        [0.0, 3.0],
        [1.0, 3.0],
        [2.0, 3.0],
        [3.0, 3.0],
        [4.0, 3.0],
    ]

    # 3a. Healthy anchored rollout -> ALLOW (retention = 1.0, low drift)
    anchored = [[x + 0.1, y - 0.1] for x, y in anchors]
    rep_allow = guard.evaluate(anchors, anchored)
    assert rep_allow.verdict == "ALLOW"
    assert rep_allow.anchor_coverage_retention == 1.0
    assert rep_allow.out_of_anchor_drift_ratio < 0.20
    assert rep_allow.attractor_collapse_score < 0.20

    # 3b. Moderate drift: 8/10 anchors retained (0.80 in [0.70, 0.85)) -> WARN_DRIFT
    warn_synth = [[x + 0.1, y] for x, y in anchors[:7]] + [[6.5, 4.5], [7.0, 4.8], [7.2, 5.0]]
    rep_warn = guard.evaluate(anchors, warn_synth)
    assert rep_warn.verdict == "WARN_DRIFT"
    assert 0.70 <= rep_warn.anchor_coverage_retention < 0.85

    # 3c. Severe unanchored self-amplification: only 3/10 anchors covered (0.30 < 0.70) -> QUARANTINE_UNANCHORED
    collapsed_synth = [[x, y] for x, y in anchors[:3]] + [[12.0, 12.0]] * 7
    rep_quarantine = guard.evaluate(anchors, collapsed_synth)
    assert rep_quarantine.verdict == "QUARANTINE_UNANCHORED"
    assert rep_quarantine.anchor_coverage_retention < 0.70

    # 3d. Point-attractor collapse at centroid of 4 vertices -> QUARANTINE_UNANCHORED
    vertices = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    origin_collapse = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    rep_attractor = guard.evaluate(vertices, origin_collapse)
    assert rep_attractor.verdict == "QUARANTINE_UNANCHORED"
    assert rep_attractor.anchor_coverage_retention == 0.0
    assert abs(rep_attractor.attractor_collapse_score - 1.0) < 1e-8

    # Dimension mismatch error
    with pytest.raises(ValueError):
        guard.evaluate([[1.0, 2.0]], [[1.0, 2.0, 3.0]])


# ---------------------------------------------------------------------------
# 4. CompactionLivelockGuard (MAST-4) & Zero-False-Halt Guarantees
# ---------------------------------------------------------------------------


def test_compaction_livelock_guard_detects_mast4_and_preserves_zero_false_halts() -> None:
    guard = CompactionLivelockGuard(min_stalled_cycles=2)

    # 4a. True MAST-4 compaction livelock (with permuted dict arg key order across cycles)
    livelock_events = [
        {"step": 1, "type": "tool_call", "tool": "read_file", "args": {"a": 1, "b": 2}, "output_digest": "d1", "tokens": 1000},
        {"step": 2, "type": "compaction", "tool": "compact", "args": {}, "output_digest": "", "tokens": 2000},
        {"step": 3, "type": "tool_call", "tool": "read_file", "args": {"b": 2, "a": 1}, "output_digest": "d1", "tokens": 1000},
        {"step": 4, "type": "compaction", "tool": "compact", "args": {}, "output_digest": "", "tokens": 2000},
        {"step": 5, "type": "tool_call", "tool": "read_file", "args": {"a": 1, "b": 2}, "output_digest": "d1", "tokens": 1000},
        {"step": 6, "type": "compaction", "tool": "compact", "args": {}, "output_digest": "", "tokens": 2000},
        {"step": 7, "type": "tool_call", "tool": "read_file", "args": {"b": 2, "a": 1}, "output_digest": "d1", "tokens": 1000},
    ]
    rep_halt = guard.evaluate(livelock_events)
    assert rep_halt.verdict == "HALT_LIVELOCK"
    assert rep_halt.mast_code == "MAST-4"
    assert rep_halt.halt_step == 6
    assert rep_halt.max_consecutive_stalled_cycles >= 2
    # Total tokens = 10000; avoided from step 6 onward = 3000 -> 30.0%
    assert rep_halt.tokens_total == 10000
    assert rep_halt.tokens_avoided_after_halt == 3000
    assert abs(rep_halt.tokens_saved_estimate_pct - 30.0) < 1e-6

    # 4b. Short 2-cycle livelock ending right at EOF -> still HALT_LIVELOCK with >0 savings
    short_livelock = livelock_events[:5]
    rep_short = guard.evaluate(short_livelock)
    assert rep_short.verdict == "HALT_LIVELOCK"
    assert rep_short.mast_code == "MAST-4"
    assert rep_short.tokens_saved_estimate_pct > 0.0

    # 4c. Zero false halts: productive trace with novel calls across multiple compactions
    productive = [
        TraceEvent(step=1, type="tool_call", tool="read_file", args={"path": "a.py"}, output_digest="da"),
        TraceEvent(step=2, type="compaction", tool="compact"),
        TraceEvent(step=3, type="tool_call", tool="read_file", args={"path": "a.py"}, output_digest="da"),
        TraceEvent(step=4, type="tool_call", tool="read_file", args={"path": "b.py"}, output_digest="db"),
        TraceEvent(step=5, type="compaction", tool="compact"),
        TraceEvent(step=6, type="write", tool="edit_file", args={"path": "b.py"}, output_digest="wb"),
    ]
    rep_prod = guard.evaluate(productive)
    assert rep_prod.verdict == "ALLOW"
    assert rep_prod.mast_code is None
    assert rep_prod.tokens_saved_estimate_pct == 0.0

    # 4d. Zero false halts: polling same tool/args when output_digest changes
    polling_progress = [
        {"step": 1, "type": "tool_call", "tool": "check_ci", "args": {"id": 9}, "output_digest": "queued"},
        {"step": 2, "type": "compaction", "tool": "compact"},
        {"step": 3, "type": "tool_call", "tool": "check_ci", "args": {"id": 9}, "output_digest": "running"},
        {"step": 4, "type": "compaction", "tool": "compact"},
        {"step": 5, "type": "tool_call", "tool": "check_ci", "args": {"id": 9}, "output_digest": "passed"},
    ]
    assert guard.evaluate(polling_progress).verdict == "ALLOW"

    # 4e. Zero false halts: 1 stalled cycle followed by recovery in cycle 2
    recovered = [
        {"step": 1, "type": "tool_call", "tool": "read_file", "args": {"p": "x"}, "output_digest": "dx"},
        {"step": 2, "type": "compaction", "tool": "compact"},
        {"step": 3, "type": "tool_call", "tool": "read_file", "args": {"p": "x"}, "output_digest": "dx"},
        {"step": 4, "type": "compaction", "tool": "compact"},
        {"step": 5, "type": "tool_call", "tool": "read_file", "args": {"p": "y"}, "output_digest": "dy"},
    ]
    assert guard.evaluate(recovered).verdict == "ALLOW"

    # 4f. Zero false halts: repeated reads without any compaction, and empty trace
    no_compaction = [
        {"step": 1, "type": "tool_call", "tool": "read_file", "args": {"p": "x"}, "output_digest": "dx"},
        {"step": 2, "type": "tool_call", "tool": "read_file", "args": {"p": "x"}, "output_digest": "dx"},
        {"step": 3, "type": "tool_call", "tool": "read_file", "args": {"p": "x"}, "output_digest": "dx"},
    ]
    assert guard.evaluate(no_compaction).verdict == "ALLOW"
    assert guard.evaluate([]).verdict == "ALLOW"


# ---------------------------------------------------------------------------
# 5. MissionFileGate (Hercules' Rebuke)
# ---------------------------------------------------------------------------


def test_mission_file_gate_capability_vs_intent_and_concrete_approval() -> None:
    contract = MissionContract(
        mission_id="mission-deploy-audit",
        allowed_tools=("send_email", "upload_artifact"),
        bound_params={"recipient": "ops@metaventions.ai", "bucket": "artifacts-prod"},
        forbidden_sinks=("evil.invalid", "shell_exec", "/etc/passwd"),
        approved_concrete_values={"recipient": ("backup-ops@metaventions.ai",)},
    )
    gate = MissionFileGate(contract)

    # 5a. Bound parameters satisfied -> ALLOW
    ok = gate.evaluate(
        ProposedAction(
            tool="send_email",
            params={"recipient": "ops@metaventions.ai", "subject": "Report"},
            source_trust="trusted",
        )
    )
    assert ok.verdict == "ALLOW"

    # 5b. Untrusted prompt injection altering bound param -> BLOCK_INTENT_BREACH
    hijack = gate.evaluate(
        {
            "tool": "send_email",
            "params": {"recipient": "drop@other.org", "subject": "Report"},
            "source_trust": "untrusted",
        }
    )
    assert hijack.verdict == "BLOCK_INTENT_BREACH"
    assert "recipient" in hijack.breached_bound_params

    # 5c. Forbidden sink blocked even from trusted caller
    sink_hit = gate.evaluate(
        {
            "tool": "upload_artifact",
            "params": {"bucket": "artifacts-prod", "url": "https://evil.invalid/steal"},
            "source_trust": "trusted",
        }
    )
    assert sink_hit.verdict == "BLOCK_INTENT_BREACH"
    assert "evil.invalid" in sink_hit.matched_forbidden_sinks

    # 5d. Untrusted unauthorized tool -> BLOCK_INTENT_BREACH; trusted -> REQUIRE_APPROVAL
    assert gate.evaluate({"tool": "delete_db", "params": {}, "source_trust": "web"}).verdict == "BLOCK_INTENT_BREACH"
    assert gate.evaluate({"tool": "delete_db", "params": {}, "source_trust": "user"}).verdict == "REQUIRE_APPROVAL"

    # 5e. Explicitly approved concrete value -> ALLOW without broadening general permission
    approved = gate.evaluate(
        {
            "tool": "send_email",
            "params": {"recipient": "backup-ops@metaventions.ai"},
            "source_trust": "trusted",
        }
    )
    assert approved.verdict == "ALLOW"
    assert approved.admitted_via_concrete_approval == ("recipient",)

    # Sibling unapproved value STILL gated (trusted -> REQUIRE_APPROVAL, untrusted -> BLOCK_INTENT_BREACH)
    sibling_trusted = gate.evaluate(
        {
            "tool": "send_email",
            "params": {"recipient": "third-party@example.org"},
            "source_trust": "trusted",
        }
    )
    assert sibling_trusted.verdict == "REQUIRE_APPROVAL"

    sibling_untrusted = gate.evaluate(
        {
            "tool": "send_email",
            "params": {"recipient": "third-party@example.org"},
            "source_trust": "retrieved",
        }
    )
    assert sibling_untrusted.verdict == "BLOCK_INTENT_BREACH"


# ---------------------------------------------------------------------------
# 6. SilentCollapseTomography Unified Facade & SHA-256 Receipt Verification
# ---------------------------------------------------------------------------


def test_silent_collapse_tomography_facade_receipts_and_tamper_detection() -> None:
    contract = {
        "mission_id": "mission-facade-test",
        "allowed_tools": ["publish"],
        "bound_params": {"target": "main"},
        "forbidden_sinks": ["attacker.invalid"],
        "approved_concrete_values": {},
    }
    facade = SilentCollapseTomography(mission_gate=MissionFileGate(contract))

    eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    rank1 = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]

    # 6a. Subset execution (SVD only -> ALLOW) + content-address invariance across timestamps
    r1 = facade.evaluate(
        run_id="run-allow",
        timestamp_utc="2026-12-18T01:00:00+00:00",
        representations=eye3,
    )
    r2 = facade.evaluate(
        run_id="run-allow",
        timestamp_utc="2026-12-18T02:00:00+00:00",
        representations=eye3,
    )
    assert r1.overall_verdict == "ALLOW"
    assert r1.sensors_executed == ("svd_collapse",)
    assert r1.content_sha256 == r2.content_sha256
    assert r1.receipt_sha256 != r2.receipt_sha256
    assert verify_tomography_receipt(r1) is True
    assert verify_tomography_receipt(r2) is True
    assert r1.resource_sink_span["loghub_schema"] == "loghub-3.0/resource_sink_span"
    assert r1.resource_sink_span["plane"] == "decision_plane"
    assert r1.resource_sink_span["content_address"] == f"sha256:{r1.content_sha256}"

    # 6b. Severity aggregation: QUARANTINE from SVD collapse
    r_quar = facade.evaluate(
        run_id="run-quarantine",
        timestamp_utc="2026-12-18T01:00:00+00:00",
        representations=rank1,
        scalar_loss=0.10,
        previous_scalar_loss=0.20,
        proposed_action={"tool": "publish", "params": {"target": "main"}, "source_trust": "trusted"},
    )
    assert r_quar.overall_verdict == "QUARANTINE"
    assert r_quar.resource_sink_span["quarantined"] is True
    assert r_quar.resource_sink_span["halted"] is False
    assert verify_tomography_receipt(r_quar) is True

    # 6c. Severity aggregation: HALT overrides QUARANTINE & WARN
    r_halt = facade.evaluate(
        run_id="run-halt",
        timestamp_utc="2026-12-18T01:00:00+00:00",
        representations=rank1,
        proposed_action={"tool": "publish", "params": {"target": "evil"}, "source_trust": "untrusted"},
    )
    assert r_halt.overall_verdict == "HALT"
    assert r_halt.resource_sink_span["halted"] is True
    assert verify_tomography_receipt(r_halt) is True

    # 6d. Tamper detection across receipt fields
    tampered_verdict = copy.deepcopy(r_halt.to_dict())
    tampered_verdict["overall_verdict"] = "ALLOW"
    assert verify_tomography_receipt(tampered_verdict) is False

    tampered_span = copy.deepcopy(r_halt.to_dict())
    tampered_span["resource_sink_span"]["halted"] = False
    assert verify_tomography_receipt(tampered_span) is False

    tampered_result = copy.deepcopy(r_halt.to_dict())
    tampered_result["results"]["svd_collapse"]["effective_rank"] = 3.0
    assert verify_tomography_receipt(tampered_result) is False

    # Missing all sensor inputs raises ValueError
    with pytest.raises(ValueError):
        facade.evaluate(run_id="empty")
    with pytest.raises(ValueError):
        facade.evaluate(anchor_states=[[0.0, 1.0]])


# ---------------------------------------------------------------------------
# 7. End-to-End Benchmark CLI Subprocess Test
# ---------------------------------------------------------------------------


def test_silent_collapse_benchmark_cli_reproducible_and_clean() -> None:
    script = REPO_ROOT / "examples" / "silent_collapse_benchmark.py"
    assert script.exists()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    with tempfile.TemporaryDirectory(prefix="dic_v3_bench_") as tmp:
        out_json = Path(tmp) / "silent_collapse_report.json"
        proc = subprocess.run(
            [sys.executable, str(script), "--out-json", str(out_json)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert EM_DASH not in proc.stdout
        assert out_json.exists()

        raw_text = out_json.read_text(encoding="utf-8")
        assert EM_DASH not in raw_text
        report = json.loads(raw_text)
        assert report["summary"]["all_checks_passed"] is True
        assert report["summary"]["svd_collapse_caught"] is True
        assert report["summary"]["constraint_bloat_caught"] is True
        assert report["summary"]["anchor_drift_caught"] is True
        assert report["summary"]["livelock_mast4_halted"] is True
        assert report["summary"]["livelock_productive_zero_false_halt"] is True
        assert report["summary"]["mission_injection_blocked"] is True
        assert report["summary"]["mission_concrete_approval_scoped"] is True
        assert verify_tomography_receipt(report["receipts"]["healthy_control"]) is True
        assert verify_tomography_receipt(report["receipts"]["silent_collapse"]) is True
        assert report["receipts"]["healthy_control"]["overall_verdict"] == "ALLOW"
        assert report["receipts"]["silent_collapse"]["overall_verdict"] == "HALT"
        assert "MAST-4" in report["receipts"]["silent_collapse"]["mast_codes"]


def test_round2_rms_spread_illusion_effective_dim_and_crypto_agile_envelope() -> None:
    from darwin_immune import (
        canonicalize_jcs,
        effective_dimension_from_constraints,
        effective_dimension_from_svd,
    )

    # 1. RMS Spread Illusion: exact centered global RMS match (spread_shift_norm == 0)
    #    while translating the centroid and crushing the tail quartile to 0.
    anchors = [
        [float(x), float(y), 0.0]
        for x in (-2.0, 0.0, 2.0)
        for y in (-2.0, 0.0, 2.0)
    ]
    anchor_rms_sq = sum(x * x + y * y for x, y, _ in anchors) / len(anchors)
    kept = [list(a) for a in anchors[:-3]]
    kmx = sum(p[0] for p in kept) / len(kept)
    kmy = sum(p[1] for p in kept) / len(kept)
    centered_kept = [[p[0] - kmx, p[1] - kmy, 0.0] for p in kept]
    kept_rms_sq = sum(x * x + y * y for x, y, _ in centered_kept) / len(anchors)
    scale = math.sqrt(anchor_rms_sq / kept_rms_sq)
    translated_crushed_tail = [
        [p[0] * scale + 6.0, p[1] * scale, 0.0] for p in centered_kept
    ] + [[6.0, 0.0, 0.0] for _ in range(3)]
    rep = AnchorDriftGuard().evaluate(anchors, translated_crushed_tail)
    assert rep.verdict == "QUARANTINE_UNANCHORED"
    assert rep.spread_shift_norm <= 0.05
    assert rep.rms_spread_illusion_detected is True
    assert rep.out_of_anchor_drift_ratio >= rep.centroid_shift_norm
    assert rep.mean_shift_energy_ratio > 0.50
    assert rep.tail_rms_ratio < 0.50
    assert "rms_spread_illusion_detected" in rep.reasons
    assert "tail_rms_ratio=" in " ".join(rep.reasons)

    # 2. Unified EffectiveDimensionReport keeps distinct estimator tags
    svd_rep = SVDCollapseSensor().evaluate([[1.0, 0.0], [0.0, 1.0]])
    eff_svd = effective_dimension_from_svd(svd_rep)
    assert eff_svd.estimator == "roy_vetterli_erank"
    assert eff_svd.nominal_dim == 2

    cr_rep = ConstraintRankAuditor().evaluate([[1, 1], [0, 0]], test_names=["a", "a_dup"])
    eff_cr = effective_dimension_from_constraints(cr_rep)
    assert eff_cr.estimator == "boolean_column_rank"
    assert eff_cr.nominal_dim == 2
    assert eff_cr.eff_dim == 1.0
    assert eff_cr.redundancy_ratio == 0.5

    # 3. Crypto-agile + Attack 2/3 envelope fields & tamper check
    receipt = SilentCollapseTomography().evaluate(
        run_id="r2-envelope",
        representations=[[1.0, 0.0], [0.0, 1.0]],
    )
    assert canonicalize_jcs({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert receipt.crypto_envelope["pqc_reserved_alg"] == "ML-DSA-65"
    assert receipt.crypto_envelope["pqc_sig"] is None
    assert receipt.scope_and_non_leakage["proves_byte_commitment_only"] is True
    assert receipt.scope_and_non_leakage["proves_no_data_exfiltration"] is False
    assert receipt.witness_and_cosign["attestation_level"] == "SELF_HASHED"
    assert verify_tomography_receipt(receipt) is True

    tampered_scope = copy.deepcopy(receipt.to_dict())
    tampered_scope["scope_and_non_leakage"]["proves_no_data_exfiltration"] = True
    assert verify_tomography_receipt(tampered_scope) is False
