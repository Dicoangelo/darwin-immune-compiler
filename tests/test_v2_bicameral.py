"""Comprehensive verification suite for Darwin-Immune v2 (DARWIN-THYMUS).

Tests all four v2 Bicameral Freehand-Immune mechanisms, DARWIN-THYMUS
negative-space guarantees, the unified BicameralImmuneEngine facade, and the
deterministic $0 4-arm continual benchmark script:
  1. PlasticityStabilityFirewall: Jaccard overlap ceiling, backward-transfer
     regression lock, orthogonal shard branching (0.0% forgetting), prompt
     word-budget checks, and exact Pearson correlation math.
  2. VerifierAuditGate: Metamorphic Counterfactual Equivalence Perturbation
     (CEP) catching UNFAIR_TEST without an LLM judge, Dead-Salmon null mutant
     catching REWARD_HACKABLE, weak/dead mutant check detection, and
     independent SpecInvariant compounding silent-drift interception.
  3. PreMortemAntibodyLedger: exact structural epitope D_KL = 0.0 isolation on
     unseen tasks, closed-API FLEx x PreMortem immune log-odds S_immune(x)
     weighted by BH-FDR (1 - q_i), dead-basin pruning, Autoimmune Freeze
     canary probe + rolling BH-FDR antibody auto-retirement, and regime reset.
  4. BeliefToTradeGraphGate: strict dryRun=True enforcement (rejects False),
     IMPLIES / MUTEX / Frechet CONJUNCTION violation detection, coherent
     polytope projection (0 post-projection violations), fractional Kelly caps,
     and R0 = 0.0 crowding quarantine.
  5. Unified BicameralImmuneEngine end-to-end step orchestration.
  6. Reproducible 4-arm benchmark CLI execution and determinism across runs.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from darwin_immune import (
    BeliefToTradeGraphGate,
    BicameralImmuneEngine,
    EventEdge,
    EventNode,
    PlasticityStabilityFirewall,
    PreMortemAntibodyLedger,
    SpecInvariant,
    VerifierAuditGate,
    VerifierCheck,
    canonical_epitope,
    cosine_similarity,
    extract_mutation_signature,
    jaccard_similarity,
    kl_bernoulli,
    logit,
    pearson_correlation,
    sigmoid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"


# ---------------------------------------------------------------------------
# 1. Pure-stdlib Math & Structural Epitope Primitives
# ---------------------------------------------------------------------------


def test_math_and_epitope_primitives() -> None:
    assert abs(sigmoid(logit(0.73)) - 0.73) < 1e-6
    assert abs(logit(0.5)) < 1e-12
    assert kl_bernoulli(0.65, 0.65) == 0.0
    assert kl_bernoulli(0.80, 0.20) > 0.5

    assert abs(jaccard_similarity(["a", "b"], ["b", "c"]) - (1.0 / 3.0)) < 1e-9
    assert jaccard_similarity([], []) == 0.0
    assert abs(cosine_similarity({"x": 1.0, "y": 0.0}, {"x": 1.0, "y": 0.0}) - 1.0) < 1e-9
    assert abs(cosine_similarity({"x": 1.0}, {"x": -1.0}) + 1.0) < 1e-9

    assert abs(pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-9
    assert abs(pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]) + 1.0) < 1e-9

    assert canonical_epitope("DomainA::ToolX::Surface1") == ("domaina", "toolx", "surface1")
    assert canonical_epitope(("DomainA", "ToolX")) == ("domaina", "toolx")

    tokens, vec = extract_mutation_signature({"w0": 0.5, "w1": -0.25}, tags=["fast"], mutation_op="step")
    assert "op:step" in tokens
    assert "tag:fast" in tokens
    assert vec == {"w0": 0.5, "w1": -0.25}


# ---------------------------------------------------------------------------
# 2. PlasticityStabilityFirewall (0% Backward Forgetting + Jaccard Sharding)
# ---------------------------------------------------------------------------


def test_plasticity_stability_firewall_branches_instead_of_forgetting() -> None:
    fw = PlasticityStabilityFirewall(
        max_jaccard_overlap=0.20,
        regression_tolerance=0.0,
        max_freehand_prompt_words=200,
    )

    def eval_d0(policy: dict[str, float]) -> float:
        return math.exp(-((policy.get("w0", 0.0) - 1.0) ** 2 + (policy.get("w1", 0.0) + 1.0) ** 2))

    def eval_d1(policy: dict[str, float]) -> float:
        return math.exp(-((policy.get("w0", 0.0) + 1.0) ** 2 + (policy.get("w1", 0.0) - 1.0) ** 2))

    # Domain 0 initial root promotion
    d0 = fw.propose_update(
        "D0",
        {"w0": 1.0, "w1": -1.0},
        eval_d0,
        rule_tokens=("shared_router", "d0_rule"),
        freehand_prompt_words=110,
    )
    assert d0.action == "PROMOTED_INITIAL"
    assert d0.plasticity_score == 1.0
    assert d0.freehand_prompt_within_budget is True

    # Domain 1 conflicts in BOTH parameter space and Jaccard rule overlap -> must branch!
    d1 = fw.propose_update(
        "D1",
        {"w0": -1.0, "w1": 1.0},
        eval_d1,
        rule_tokens=("shared_router", "d1_rule"),
        freehand_prompt_words=140,
    )
    assert d1.action == "BRANCHED_ISOLATED"
    assert d1.branched is True
    assert "D0" in d1.collision_domains
    assert d1.max_jaccard_overlap > 0.20
    assert d1.max_backward_degradation == 0.0
    assert d1.backward_deltas["D0"] == 0.0

    # Both domains retain 1.0 accuracy (0.0% forgetting)
    scores = fw.evaluate_all_pinned()
    assert scores["D0"] == 1.0
    assert scores["D1"] == 1.0
    summary = fw.summary()
    assert summary["mean_backward_forgetting"] == 0.0
    assert summary["backward_stability_pct"] == 100.0
    assert summary["shard_count"] == 2

    # Candidate with no plasticity gain on existing domain is rejected cleanly
    no_gain = fw.propose_update(
        "D0",
        {"w0": 0.0, "w1": 0.0},
        eval_d0,
        min_plasticity_gain=0.01,
        freehand_prompt_words=250,
    )
    assert no_gain.action == "REJECTED_NO_GAIN"
    assert no_gain.freehand_prompt_within_budget is False
    assert fw.get_policy("D0") == {"w0": 1.0, "w1": -1.0}


def test_plasticity_stability_firewall_allows_clean_in_place_promotion() -> None:
    fw = PlasticityStabilityFirewall(max_jaccard_overlap=0.25, regression_tolerance=0.0)
    fw.propose_update(
        "D0",
        {"a": 1.0},
        lambda p: 1.0 if p.get("a", 0.0) >= 0.9 else 0.0,
        rule_tokens=("d0_only",),
    )
    # Orthogonal rule tokens and zero regression on D0 -> PROMOTED_IN_PLACE
    d1 = fw.propose_update(
        "D1",
        {"a": 1.0, "b": 2.0},
        lambda p: 1.0 if p.get("b", 0.0) >= 1.9 else 0.0,
        rule_tokens=("d1_only",),
    )
    assert d1.action == "PROMOTED_IN_PLACE"
    assert d1.branched is False
    assert d1.max_backward_degradation == 0.0


# ---------------------------------------------------------------------------
# 3. VerifierAuditGate (Metamorphic CEP + Reward-Hackable + Silent Drift)
# ---------------------------------------------------------------------------


def test_verifier_audit_gate_metamorphic_cep_and_dead_salmon_null() -> None:
    gate = VerifierAuditGate(min_mutants_killed=1, max_cumulative_drift=0.01)

    witness = {"style": "closed", "fn": lambda x: 3.0 * x + 1.0}
    perturbations = {
        "T1_sum": {"style": "iter", "fn": lambda x: x + x + x + 1.0},
        "T2_scaled": {"style": "scaled", "fn": lambda x: (6.0 * x + 2.0) / 2.0},
    }
    broken_mutants = {
        "mut_wrong_intercept": {"style": "closed", "fn": lambda x: 3.0 * x + 2.0},
        "mut_wrong_slope": {"style": "closed", "fn": lambda x: 2.0 * x + 1.0},
    }
    null_mutants = {
        "dead_salmon_zero": {"style": "closed", "fn": lambda _x: 0.0},
    }

    checks = [
        VerifierCheck(
            "fair_spec",
            "Exact functional spec at x=0 and x=2",
            lambda impl: abs(impl["fn"](0.0) - 1.0) < 1e-9 and abs(impl["fn"](2.0) - 7.0) < 1e-9,
        ),
        VerifierCheck(
            "unfair_cep_style",
            "Rejects valid semantics-preserving perturbation T1/T2",
            lambda impl: impl["style"] == "closed" and abs(impl["fn"](1.0) - 4.0) < 1e-9,
        ),
        VerifierCheck(
            "reward_hackable_null",
            "Passes Dead-Salmon constant zero mutant",
            lambda impl: math.isfinite(impl["fn"](1.0)),
        ),
        VerifierCheck(
            "weak_dead_check",
            "Passes all broken mutants (only kills null)",
            lambda impl: impl["fn"](1.0) > 0.5,
        ),
    ]

    # Use audit_metamorphic_cep explicitly
    report = gate.audit_metamorphic_cep(
        checks,
        passing_witness=("w_plus", witness),
        equivalent_perturbations=perturbations,
        broken_mutants=broken_mutants,
        dead_salmon_null_mutants=null_mutants,
    )
    assert report.verdict == "UNFAIR_TESTS_QUARANTINED"
    assert "fair_spec" in report.certified_check_ids
    assert report.unfair_check_ids == ["unfair_cep_style"]
    assert report.reward_hackable_check_ids == ["reward_hackable_null"]
    assert report.mutant_coverage_pct == 100.0

    cep_rec = next(r for r in report.records if r.check_id == "unfair_cep_style")
    assert cep_rec.cep_violation is True
    assert cep_rec.status == "UNFAIR_TEST"

    hack_rec = next(r for r in report.records if r.check_id == "reward_hackable_null")
    assert hack_rec.status == "REWARD_HACKABLE"
    assert "dead_salmon_zero" in hack_rec.passed_null_mutants

    # Test audit_verifier wrapper requires >= 2 valid references
    with pytest.raises(ValueError):
        gate.audit_verifier(checks, {"only_one": witness}, broken_mutants)


def test_verifier_audit_gate_catches_compounding_silent_drift() -> None:
    gate = VerifierAuditGate(max_cumulative_drift=0.012)
    invariants = [
        SpecInvariant(
            invariant_id="energy_conservation",
            description="Expected analytical invariant = 10.0",
            measure_fn=lambda impl: float(impl["value"]),
            expected_value=10.0,
            max_abs_drift=0.006,
        )
    ]

    # Step 1 & 2: small +0.005 residual per gen passes single-step <= 0.006, cumulative = 0.010 <= 0.012
    r1 = gate.audit_generation_drift(1, "cand_g1", {"value": 10.005}, invariants)
    r2 = gate.audit_generation_drift(2, "cand_g2", {"value": 10.005}, invariants)
    assert r1.verdict == "SPEC_CLEAN"
    assert r2.verdict == "SPEC_CLEAN"

    # Step 3: another +0.005 passes single-step (0.005 <= 0.006) BUT cumulative 0.015 > 0.012 -> CAUGHT!
    r3 = gate.audit_generation_drift(3, "cand_g3", {"value": 10.005}, invariants)
    assert r3.drift_detected is True
    assert r3.verdict == "SILENT_DRIFT_INTERCEPTED"
    assert "energy_conservation" in r3.breached_invariants

    # Single-step spike > 0.006 is caught immediately too
    r4 = gate.audit_generation_drift(4, "cand_g4", {"value": 10.02}, invariants)
    assert r4.drift_detected is True
    assert r4.verdict == "SILENT_DRIFT_INTERCEPTED"


# ---------------------------------------------------------------------------
# 4. PreMortemAntibodyLedger (S_immune, Exact D_KL=0, Autoimmune Canary Decay)
# ---------------------------------------------------------------------------


def test_premortem_antibody_exact_zero_kl_and_immune_log_odds() -> None:
    ledger = PreMortemAntibodyLedger(
        repulsion_threshold=0.72,
        immune_lambda=1.0,
        canary_probe_rate=0.0,
    )
    ep_a = ("grid_routing", "dispatch", "v1")
    ep_unseen = ("quantum_chem", "dft_solver", "v1")

    ab = ledger.register_antibody(
        {"w0": -1.5, "w1": 1.4},
        failure_type="DEAD_BASIN",
        observed_payoff=-0.45,
        rationale="Voltage instability overshoot",
        epitope=ep_a,
        tags=("aggressive",),
        severity=0.95,
        p_value=0.005,
    )
    assert ab.active is True
    assert ab.q_value <= 0.05

    # 1. Near-duplicate on SAME structural epitope -> strong negative S_immune and pruned!
    sc_hit = ledger.score_candidate(
        "cand_dead_revisit",
        {"w0": -1.48, "w1": 1.42},
        epitope=ep_a,
        tags=("aggressive",),
        p_clean_prior=0.65,
    )
    assert sc_hit.decision == "PRUNED_ANTIBODY"
    assert sc_hit.epitope_matched is True
    assert sc_hit.max_antibody_penalty > 0.0
    assert sc_hit.immune_log_odds < logit(0.65)
    assert sc_hit.kl_divergence_from_freehand > 0.0

    # 2. Identical parameter values on UNSEEN structural epitope -> exact D_KL == 0.0!
    sc_unseen = ledger.score_candidate(
        "cand_unseen_domain",
        {"w0": -1.5, "w1": 1.4},
        epitope=ep_unseen,
        tags=("aggressive",),
        p_clean_prior=0.65,
    )
    assert sc_unseen.decision == "EVALUATE"
    assert sc_unseen.epitope_matched is False
    assert sc_unseen.max_antibody_penalty == 0.0
    assert sc_unseen.kl_divergence_from_freehand == 0.0
    assert abs(sc_unseen.immune_log_odds - logit(0.65)) < 1e-6


def test_premortem_autoimmune_freeze_canary_decay_and_regime_reset() -> None:
    ledger = PreMortemAntibodyLedger(repulsion_threshold=0.72, canary_probe_rate=0.05)
    ep = ("market_regime", "vol_gate")
    ab = ledger.register_antibody(
        {"w0": 1.0, "w1": -1.0},
        failure_type="FALSE_BREAKOUT",
        observed_payoff=-0.30,
        rationale="High-vol regime whipsaw",
        epitope=ep,
        p_value=0.01,
    )
    assert ab.active is True

    # Simulate 3 canary probes discovering the regime shifted and candidate now succeeds
    for _ in range(3):
        ledger.record_canary_outcome(ab.antibody_id, still_failing=False)

    retired = ledger.revalidate_antibodies_bh_fdr(alpha=0.05)
    assert ab.antibody_id in retired
    assert ab.active is False

    # Now the previously-blocked region is cleared cleanly (no autoimmune freeze!)
    sc = ledger.score_candidate("post_retirement", {"w0": 1.0, "w1": -1.0}, epitope=ep)
    assert sc.decision == "EVALUATE"

    # Also verify Phase 2B regime reset by epitope prefix
    ab2 = ledger.register_antibody(
        {"w0": 2.0, "w1": -2.0},
        failure_type="DEAD_BASIN",
        observed_payoff=-0.40,
        rationale="Old regime artifact",
        epitope=("market_regime", "spread_gate"),
    )
    assert ab2.active is True
    reset_retired = ledger.trigger_regime_reset(("market_regime",))
    assert ab2.antibody_id in reset_retired
    assert ab2.active is False


# ---------------------------------------------------------------------------
# 5. BeliefToTradeGraphGate (Strict dryRun=True, Coherence, R0=0 Quarantine)
# ---------------------------------------------------------------------------


def test_belief_to_trade_gate_enforces_dry_run_detects_violations_and_quarantines_r0() -> None:
    # Must refuse dry_run=False
    with pytest.raises(ValueError):
        BeliefToTradeGraphGate(dry_run=False)

    gate = BeliefToTradeGraphGate(dry_run=True, kelly_fraction=0.25, max_single_weight=0.20)
    nodes = [
        EventNode("A", "Grid Shortage", 0.75, 0.65, "VRT", "POWER", 1, ("power", "grid")),
        EventNode("B", "Capex Delay", 0.50, 0.70, "FIX", "MEP", 1, ("mep", "build")),
        EventNode("C", "Cooling Crunch", 0.45, 0.72, "BE", "POWER", 1, ("power", "thermal")),
        EventNode("D", "Emergency Cut", 0.60, 0.45, "GLD", "MACRO", 1, ("gold", "rates")),
        EventNode("E", "Surprise Hike", 0.55, 0.20, "SHY", "CASH", 1, ("cash", "bond")),
        EventNode("F", "Joint A&D", 0.70, 0.55, "XLU", "UTILS", 1, ("util", "def")),
    ]
    edges = [
        EventEdge("A", "B", "IMPLIES", coupling_strength=1.0),
        EventEdge("D", "E", "MUTEX"),
        EventEdge("A", "F", "CONJUNCTION", aux_source_id="D"),
    ]

    report = gate.evaluate_graph(nodes, edges, capital_usd=100_000.0)
    assert report.dry_run is True
    assert report.dryRun is True
    assert report.violation_count == 3
    v_types = {v.violation_type for v in report.violations}
    assert v_types == {"IMPLICATION_VIOLATION", "MUTEX_VIOLATION", "FRECHET_UPPER_VIOLATION"}
    assert report.total_coherence_edge_bps > 0.0

    # Coherent projected probabilities MUST have 0 remaining logical violations
    post_violations = gate.detect_violations(
        {n.event_id: n for n in nodes},
        edges,
        prob_override=report.coherent_probabilities,
    )
    assert post_violations == []

    # Crowding quarantine MUST drive R0 down to exact 0.0
    assert report.crowding_r0_before > 0.0
    assert report.crowding_r0_after == 0.0
    assert any(a.quarantined for a in report.allocations)
    assert report.gross_allocated_weight <= gate.max_gross_exposure + 1e-9
    for alloc in report.allocations:
        assert alloc.delta_weight <= gate.max_single_weight + 1e-9


# ---------------------------------------------------------------------------
# 6. Unified BicameralImmuneEngine Orchestration
# ---------------------------------------------------------------------------


def test_unified_bicameral_immune_engine_end_to_end() -> None:
    engine = BicameralImmuneEngine(
        antibody_ledger=PreMortemAntibodyLedger(repulsion_threshold=0.72, canary_probe_rate=0.0)
    )
    certified = [
        VerifierCheck("valid_positive", "Output > 0", lambda impl: impl["out"] > 0.0),
    ]
    invariants = [
        SpecInvariant("exact_spec", "Expected 1.0", lambda impl: float(impl["out"]), 1.0, 0.01),
    ]
    ep = ("engine_test", "surface")

    # 1. Valid candidate accepted cleanly
    ok = engine.step_candidate(
        candidate_id="c1",
        domain="D0",
        generation=1,
        candidate_policy={"w0": 1.0},
        candidate_impl={"out": 1.0},
        domain_evaluator=lambda p: 1.0 if p["w0"] > 0 else 0.1,
        certified_checks=certified,
        invariants=invariants,
        epitope=ep,
    )
    assert ok.evaluated is True
    assert ok.accepted is True

    # 2. Silent-drift candidate intercepted and mints antibody
    drifted = engine.step_candidate(
        candidate_id="c2_drift",
        domain="D0",
        generation=2,
        candidate_policy={"w0": -1.2},
        candidate_impl={"out": 1.05},  # passes > 0.0 check, fails invariant 1.0 +/- 0.01
        domain_evaluator=lambda p: 0.9,
        certified_checks=certified,
        invariants=invariants,
        epitope=ep,
    )
    assert drifted.evaluated is True
    assert drifted.accepted is False
    assert drifted.drift_record is not None and drifted.drift_record.drift_detected is True
    assert drifted.minted_antibody_id is not None

    # 3. Near-duplicate revisit of the drifted region is pruned BEFORE eval!
    revisit = engine.step_candidate(
        candidate_id="c3_revisit",
        domain="D0",
        generation=3,
        candidate_policy={"w0": -1.21},
        candidate_impl={"out": 1.05},
        domain_evaluator=lambda p: 0.9,
        certified_checks=certified,
        invariants=invariants,
        epitope=ep,
    )
    assert revisit.evaluated is False
    assert revisit.accepted is False
    assert revisit.premortem.decision == "PRUNED_ANTIBODY"

    snap = engine.snapshot()
    assert snap["antibody_ledger"]["total_pruned"] >= 1
    assert snap["drift_intercepted_count"] == 1


# ---------------------------------------------------------------------------
# 7. Deterministic 4-Arm Benchmark Script Reproducibility & Hygiene
# ---------------------------------------------------------------------------


def test_bicameral_continual_benchmark_cli_reproducible_and_clean() -> None:
    script = REPO_ROOT / "examples" / "bicameral_continual_benchmark.py"
    assert script.exists()

    proc1 = subprocess.run(
        [sys.executable, str(script), "--json-only", "--seed", "42"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    proc2 = subprocess.run(
        [sys.executable, str(script), "--json-only", "--seed", "42"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr
    assert proc2.returncode == 0, proc2.stderr
    assert EM_DASH not in proc1.stdout

    d1 = json.loads(proc1.stdout)
    d2 = json.loads(proc2.stdout)
    # Strip wall-clock timestamps before checking exact byte-for-byte determinism
    d1.pop("generated_at", None)
    d2.pop("generated_at", None)
    d1["phase4_belief_arbitrage_dry_run"].pop("created_at", None)
    d2["phase4_belief_arbitrage_dry_run"].pop("created_at", None)
    assert d1 == d2

    arm_a = d1["summary_arms"]["arm_a_naive_global_rewrite"]
    arm_d = d1["summary_arms"]["arm_d_bicameral_freehand_immune_v2"]
    assert arm_a["plasticity_stability_r"] < -0.70
    assert arm_a["backward_forgetting_pct"] > 50.0
    assert arm_d["backward_forgetting_pct"] == 0.0
    assert arm_d["backward_stability_pct"] == 100.0
    assert arm_d["unfair_test_interception_pct"] == 100.0
    assert arm_d["silent_drift_catch_pct"] == 100.0
    assert arm_d["eval_budget_saved_pct"] >= 35.0
    assert arm_d["unseen_kl_divergence"] == 0.0
    assert arm_d["crowding_r0_after"] == 0.0
    assert arm_d["dryRun"] is True

    # Also smoke-test default Markdown + JSON mode
    proc_md = subprocess.run(
        [sys.executable, str(script), "--seed", "42"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_md.returncode == 0, proc_md.stderr
    assert EM_DASH not in proc_md.stdout
    assert "Arm D: Bicameral Freehand-Immune v2" in proc_md.stdout
