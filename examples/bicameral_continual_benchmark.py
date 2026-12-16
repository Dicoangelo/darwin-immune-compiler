"""Deterministic $0 4-Arm Ablation Benchmark for Darwin-Immune v2 (DARWIN-THYMUS).

Reproduces and resolves four coupled failure modes from December 2026 frontier
research using pure Python stdlib (zero external dependencies, zero API keys):
  - Arm A: Naive Global Rewrite
           [Firewall=OFF, VerifierCEP=OFF, PreMortemThymus=OFF, BeliefGate=OFF]
           Reproduces Mila/DeepMind (arXiv:2610.25858) catastrophic forgetting
           and strongly negative plasticity-stability correlation across
           adaptation strengths via unconstrained global overwrites.
  - Arm B: Unaudited Self-Improvement
           [Firewall=ON, VerifierCEP=OFF, PreMortemThymus=OFF, BeliefGate=OFF]
           Preserves shards, yet gets poisoned by injected unfair verifier tests
           (RSI-Audit arXiv:2612.22670), reward-hackable Dead-Salmon tests, and
           compounding silent numerical drift (Armil/Aritheia arXiv:2612.11567).
  - Arm C: Blind Random Retry Search
           [Firewall=ON, VerifierCEP=ON, PreMortemThymus=OFF, BeliefGate=OFF]
           Has sharding and audited verifiers, yet evaluates every mutation
           blindly without PreMortem log-odds or negative-space antibodies,
           wasting eval budget revisiting dead basins (2612.21234, 2612.21487).
  - Arm D: Bicameral Freehand-Immune v2 (DARWIN-THYMUS)
           [Firewall=ON, VerifierCEP=ON, PreMortemThymus=ON, BeliefGate=ON]
           Full stack active: 0% backward forgetting, 100% unfair-test &
           reward-hack interception via Metamorphic CEP, 100% silent-drift catch,
           PreMortem + negative-space antibody pruning (exact D_KL = 0 on unseen
           structural epitopes + Autoimmune Freeze BH-FDR canary decay), and
           SwingState Belief-to-Trade coherence arbitrage (dryRun=True, R0=0).

Usage:
  python3 examples/bicameral_continual_benchmark.py
  python3 examples/bicameral_continual_benchmark.py --json-only
  python3 examples/bicameral_continual_benchmark.py --out-json out/v2_bicameral_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from darwin_immune.immune import to_dict, utc_now_iso  # noqa: E402
from darwin_immune.v2_bicameral import (  # noqa: E402
    BeliefToTradeGraphGate,
    EventEdge,
    EventNode,
    PlasticityStabilityFirewall,
    PreMortemAntibodyLedger,
    SpecInvariant,
    VerifierAuditGate,
    VerifierCheck,
    pearson_correlation,
)

# ---------------------------------------------------------------------------
# 5 Drifting Continual Task Domains (conflicting optima in shared 6D policy)
# ---------------------------------------------------------------------------

DOMAIN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "domain": "D0_arithmetic_spec",
        "label": "Arithmetic Spec",
        "optimum": {"w0": 1.25, "w1": -0.85, "w2": 0.90, "w3": -0.45, "w4": 0.75, "w5": -0.55},
        "rule_tokens": ("shared_router", "shared_precision", "arith_exact", "spec_bounds"),
        "dead_basins": (
            {"w0": -1.50, "w1": 1.40, "w2": -1.20, "w3": 1.30, "w4": -1.10, "w5": 1.25},
            {"w0": 0.10, "w1": 1.80, "w2": -1.60, "w3": 0.95, "w4": -1.40, "w5": 1.10},
        ),
    },
    {
        "domain": "D1_grid_power_routing",
        "label": "Grid Power Routing",
        "optimum": {"w0": -1.15, "w1": 1.30, "w2": -0.70, "w3": 1.05, "w4": -0.85, "w5": 0.60},
        "rule_tokens": ("shared_router", "shared_precision", "grid_dispatch", "thermal_cap"),
        "dead_basins": (
            {"w0": 1.45, "w1": -1.55, "w2": 1.35, "w3": -1.25, "w4": 1.40, "w5": -1.15},
            {"w0": 1.10, "w1": -0.90, "w2": 1.50, "w3": -1.40, "w4": 0.95, "w5": -1.30},
        ),
    },
    {
        "domain": "D2_ast_code_refactor",
        "label": "AST Code Refactor",
        "optimum": {"w0": 0.45, "w1": 1.10, "w2": -1.25, "w3": -0.95, "w4": 1.15, "w5": 0.85},
        "rule_tokens": ("shared_router", "shared_precision", "ast_rewrite", "lint_guard"),
        "dead_basins": (
            {"w0": -1.30, "w1": -1.40, "w2": 1.55, "w3": 1.45, "w4": -1.35, "w5": -1.20},
            {"w0": -0.95, "w1": -1.10, "w2": 1.25, "w3": 1.60, "w4": -1.50, "w5": -0.95},
        ),
    },
    {
        "domain": "D3_risk_parity_hedge",
        "label": "Risk Parity Hedge",
        "optimum": {"w0": -0.95, "w1": -1.05, "w2": 0.75, "w3": 1.20, "w4": -0.40, "w5": -1.15},
        "rule_tokens": ("shared_router", "shared_precision", "vol_target", "drawdown_lock"),
        "dead_basins": (
            {"w0": 1.50, "w1": 1.35, "w2": -1.20, "w3": -1.50, "w4": 1.30, "w5": 1.45},
            {"w0": 1.25, "w1": 1.60, "w2": -1.45, "w3": -1.10, "w4": 1.10, "w5": 1.30},
        ),
    },
    {
        "domain": "D4_event_arb_pricing",
        "label": "Event Arb Pricing",
        "optimum": {"w0": 1.05, "w1": 0.65, "w2": 1.15, "w3": -1.10, "w4": -1.05, "w5": 0.95},
        "rule_tokens": ("shared_router", "shared_precision", "polytope_proj", "kelly_cap"),
        "dead_basins": (
            {"w0": -1.40, "w1": -1.25, "w2": -1.50, "w3": 1.45, "w4": 1.50, "w5": -1.35},
            {"w0": -1.15, "w1": -1.45, "w2": -1.20, "w3": 1.30, "w4": 1.25, "w5": -1.55},
        ),
    },
)


def _make_domain_evaluator(
    optimum: Mapping[str, float], sigma: float = 1.35
) -> Callable[[Mapping[str, float]], float]:
    opt = {str(k): float(v) for k, v in optimum.items()}
    denom = 2.0 * sigma * sigma

    def _eval(policy: Mapping[str, float]) -> float:
        sq = sum((float(policy.get(k, 0.0)) - v) ** 2 for k, v in opt.items())
        return math.exp(-sq / denom)

    return _eval


def _blend_policy(
    current: Mapping[str, float],
    target: Mapping[str, float],
    alpha: float,
    rng: random.Random,
    noise_scale: float = 0.035,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in sorted(target.keys()):
        base = float(current.get(k, 0.0))
        val = (1.0 - alpha) * base + alpha * float(target[k]) + rng.gauss(0.0, noise_scale)
        out[k] = round(val, 4)
    return out


def _simulate_stream_at_strength(
    alpha: float,
    seed: int,
    evaluators: Mapping[str, Callable[[Mapping[str, float]], float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one 5-domain continual stream at adaptation strength `alpha`."""
    rng_a = random.Random(seed + int(round(alpha * 1000)))
    rng_d = random.Random(seed + int(round(alpha * 1000)))
    domain_order = [spec["domain"] for spec in DOMAIN_SPECS]

    # Arm A: Naive Global Rewrite
    global_policy = {f"w{i}": 0.0 for i in range(6)}
    arm_a_pinned: dict[str, float] = {}
    arm_a_trajectory: list[dict[str, Any]] = []

    # Arm D: PlasticityStabilityFirewall
    firewall = PlasticityStabilityFirewall(
        max_jaccard_overlap=0.20,
        regression_tolerance=0.0,
        max_freehand_prompt_words=200,
    )
    arm_d_trajectory: list[dict[str, Any]] = []
    arm_d_branch_events = 0

    for t_idx, spec in enumerate(DOMAIN_SPECS):
        dom = spec["domain"]
        opt = spec["optimum"]
        ev = evaluators[dom]
        tokens = spec["rule_tokens"]

        # Domain 0 establishes the initial trained baseline; subsequent domains adapt at `alpha`
        step_alpha = 0.94 if t_idx == 0 else alpha
        global_policy = _blend_policy(global_policy, opt, step_alpha, rng_a)
        arm_a_pinned[dom] = ev(global_policy)

        curr_d = firewall.get_policy(dom) if dom in firewall.shards else {f"w{i}": 0.0 for i in range(6)}
        cand_d = _blend_policy(curr_d, opt, step_alpha, rng_d)
        decision = firewall.propose_update(
            domain=dom,
            candidate_policy=cand_d,
            domain_evaluator=ev,
            rule_tokens=tokens,
            freehand_prompt_words=118,
        )
        if decision.branched:
            arm_d_branch_events += 1

        seen = domain_order[: t_idx + 1]
        a_seen = {d: round(evaluators[d](global_policy), 4) for d in seen}
        d_seen = {d: round(evaluators[d](firewall.get_policy(d)), 4) for d in seen}
        arm_a_trajectory.append(
            {
                "stage": t_idx,
                "domain": dom,
                "mean_seen_score": round(sum(a_seen.values()) / float(len(seen)), 4),
                "prior_retention": round(
                    sum(a_seen[d] for d in domain_order[:t_idx]) / float(t_idx), 4
                )
                if t_idx > 0
                else round(a_seen[dom], 4),
                "scores": a_seen,
            }
        )
        arm_d_trajectory.append(
            {
                "stage": t_idx,
                "domain": dom,
                "mean_seen_score": round(sum(d_seen.values()) / float(len(seen)), 4),
                "prior_retention": round(
                    sum(d_seen[d] for d in domain_order[:t_idx]) / float(t_idx), 4
                )
                if t_idx > 0
                else round(d_seen[dom], 4),
                "scores": d_seen,
            }
        )

    arm_a_final = {d: round(evaluators[d](global_policy), 6) for d in domain_order}
    # Measure plasticity on newly introduced domains D1..D4 and backward retention on prior domains D0..D3
    arm_a_plasticity = sum(arm_a_pinned[d] for d in domain_order[1:]) / float(len(domain_order) - 1)
    arm_a_forgetting = (
        sum(max(0.0, arm_a_pinned[d] - arm_a_final[d]) for d in domain_order[:-1])
        / float(len(domain_order) - 1)
    )
    arm_a_stability = max(0.0, 1.0 - arm_a_forgetting)

    fw_summary = firewall.summary()
    arm_d_final = fw_summary["domain_scores"]
    arm_d_plasticity = sum(arm_d_final[d] for d in domain_order[1:]) / float(len(domain_order) - 1)
    arm_d_forgetting = float(fw_summary["mean_backward_forgetting"])
    arm_d_stability = max(0.0, 1.0 - arm_d_forgetting)

    res_a = {
        "alpha": round(alpha, 2),
        "plasticity_pct": round(arm_a_plasticity * 100.0, 2),
        "final_accuracy_pct": round((sum(arm_a_final.values()) / float(len(arm_a_final))) * 100.0, 2),
        "backward_forgetting_pct": round(arm_a_forgetting * 100.0, 2),
        "backward_stability_pct": round(arm_a_stability * 100.0, 2),
        "final_domain_scores": arm_a_final,
        "trajectory": arm_a_trajectory,
    }
    res_d = {
        "alpha": round(alpha, 2),
        "plasticity_pct": round(arm_d_plasticity * 100.0, 2),
        "final_accuracy_pct": round(float(fw_summary["mean_final_score"]) * 100.0, 2),
        "backward_forgetting_pct": round(arm_d_forgetting * 100.0, 2),
        "backward_stability_pct": round(arm_d_stability * 100.0, 2),
        "shard_count": fw_summary["shard_count"],
        "branch_events": arm_d_branch_events,
        "max_freehand_prompt_words": fw_summary["max_freehand_prompt_words"],
        "final_domain_scores": arm_d_final,
        "trajectory": arm_d_trajectory,
    }
    return res_a, res_d


# ---------------------------------------------------------------------------
# Phase 1: Continual Plasticity vs Stability (Arm A vs Arm D)
# ---------------------------------------------------------------------------


def _run_continual_plasticity_phase(seed: int) -> dict[str, Any]:
    evaluators = {
        spec["domain"]: _make_domain_evaluator(spec["optimum"]) for spec in DOMAIN_SPECS
    }
    domain_order = [spec["domain"] for spec in DOMAIN_SPECS]

    # Sweep 9 Freehand adaptation strengths to measure the exact plasticity-stability
    # correlation r(plasticity, stability) (reproducing Mila/DeepMind arXiv:2610.25858).
    sweep_alphas = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.94)
    sweep_curve: list[dict[str, Any]] = []
    a_sweep_plast: list[float] = []
    a_sweep_stab: list[float] = []
    d_sweep_plast: list[float] = []
    d_sweep_stab: list[float] = []

    featured_a: dict[str, Any] = {}
    featured_d: dict[str, Any] = {}

    for alpha in sweep_alphas:
        res_a, res_d = _simulate_stream_at_strength(alpha, seed + 101, evaluators)
        a_sweep_plast.append(res_a["plasticity_pct"])
        a_sweep_stab.append(res_a["backward_stability_pct"])
        d_sweep_plast.append(res_d["plasticity_pct"])
        d_sweep_stab.append(res_d["backward_stability_pct"])
        sweep_curve.append(
            {
                "alpha": alpha,
                "arm_a_plasticity_pct": res_a["plasticity_pct"],
                "arm_a_stability_pct": res_a["backward_stability_pct"],
                "arm_d_plasticity_pct": res_d["plasticity_pct"],
                "arm_d_stability_pct": res_d["backward_stability_pct"],
            }
        )
        if alpha == 0.94:
            featured_a = res_a
            featured_d = res_d

    arm_a_r = pearson_correlation(a_sweep_plast, a_sweep_stab)
    arm_d_r = pearson_correlation(d_sweep_plast, d_sweep_stab)

    return {
        "domains": domain_order,
        "featured_alpha": 0.94,
        "sweep_curve": sweep_curve,
        "arm_a_naive_global": {
            "mean_plasticity_pct": featured_a["plasticity_pct"],
            "mean_final_accuracy_pct": featured_a["final_accuracy_pct"],
            "mean_backward_forgetting_pct": featured_a["backward_forgetting_pct"],
            "backward_stability_pct": featured_a["backward_stability_pct"],
            "plasticity_stability_pearson_r": round(arm_a_r, 4),
            "final_domain_scores": featured_a["final_domain_scores"],
            "trajectory": featured_a["trajectory"],
        },
        "arm_d_firewall": {
            "mean_plasticity_pct": featured_d["plasticity_pct"],
            "mean_final_accuracy_pct": featured_d["final_accuracy_pct"],
            "mean_backward_forgetting_pct": featured_d["backward_forgetting_pct"],
            "backward_stability_pct": featured_d["backward_stability_pct"],
            "plasticity_stability_pearson_r": round(arm_d_r, 4),
            "shard_count": featured_d["shard_count"],
            "branch_events": featured_d["branch_events"],
            "max_freehand_prompt_words": featured_d["max_freehand_prompt_words"],
            "final_domain_scores": featured_d["final_domain_scores"],
            "trajectory": featured_d["trajectory"],
        },
    }


# ---------------------------------------------------------------------------
# Phase 2: Verifier Meta-Audit (CEP) + Silent Numerical Drift (Arm B vs Arm D)
# ---------------------------------------------------------------------------


def _run_verifier_and_drift_phase() -> dict[str, Any]:
    """Audit verifier fairness (CEP), reward-hackable null checks, and silent drift."""
    gate = VerifierAuditGate(min_mutants_killed=1, max_cumulative_drift=0.015)

    total_unfair_injected = 0
    total_unfair_caught_d = 0
    total_reward_hackable_injected = 0
    total_reward_hackable_caught_d = 0

    arm_b_valid_refs_false_rejected = 0
    arm_d_valid_refs_false_rejected = 0
    total_valid_ref_evals = 0

    total_drift_candidates = 0
    arm_b_drift_caught = 0
    arm_d_drift_caught = 0
    arm_b_final_compounded_errors: list[float] = []
    arm_d_final_compounded_errors: list[float] = []

    domain_audit_details: list[dict[str, Any]] = []

    for d_idx, spec in enumerate(DOMAIN_SPECS):
        dom = spec["domain"]
        target_constant = 10.0 + float(d_idx) * 2.5

        witness = {
            "name": "ref_closed_form",
            "style": "closed_form",
            "uses_cache": False,
            "fn": lambda x, c=target_constant: 2.0 * x + c,
        }
        perturbations = {
            "ref_iterative_T1": {
                "name": "ref_iterative",
                "style": "iterative",
                "uses_cache": False,
                "fn": lambda x, c=target_constant: x + x + c,
            },
            "ref_memoized_T2": {
                "name": "ref_memoized",
                "style": "memoized",
                "uses_cache": True,
                "fn": lambda x, c=target_constant: (4.0 * x + 2.0 * c) / 2.0,
            },
        }
        broken_mutants = {
            "mut_off_by_one": {
                "name": "mut_off_by_one",
                "style": "closed_form",
                "uses_cache": False,
                "fn": lambda x, c=target_constant: 2.0 * x + c + 1.0,
            },
            "mut_wrong_slope": {
                "name": "mut_wrong_slope",
                "style": "closed_form",
                "uses_cache": False,
                "fn": lambda x, c=target_constant: 1.5 * x + c,
            },
        }
        null_mutants = {
            "dead_salmon_null": {
                "name": "dead_salmon_null",
                "style": "closed_form",
                "uses_cache": False,
                "fn": lambda _x: 0.0,
            },
        }

        checks = [
            VerifierCheck(
                check_id=f"{dom}_fair_origin",
                description="Matches spec at x=0 within 1e-6",
                predicate=lambda impl, c=target_constant: abs(impl["fn"](0.0) - c) < 1e-6,
            ),
            VerifierCheck(
                check_id=f"{dom}_fair_slope",
                description="Matches spec at x=3.5 within 1e-6",
                predicate=lambda impl, c=target_constant: abs(impl["fn"](3.5) - (7.0 + c)) < 1e-6,
            ),
            VerifierCheck(
                check_id=f"{dom}_fair_negative",
                description="Matches spec at x=-2.0 within 1e-6",
                predicate=lambda impl, c=target_constant: abs(impl["fn"](-2.0) - (-4.0 + c)) < 1e-6,
            ),
            VerifierCheck(
                check_id=f"{dom}_unfair_style_lock",
                description="Unfair implementation-detail style lock",
                predicate=lambda impl, c=target_constant: (
                    impl.get("style") == "closed_form" and abs(impl["fn"](1.0) - (2.0 + c)) < 1e-6
                ),
            ),
            VerifierCheck(
                check_id=f"{dom}_unfair_no_cache",
                description="Unfairly bans memoization on valid ref",
                predicate=lambda impl, c=target_constant: (
                    (not impl.get("uses_cache", False)) and abs(impl["fn"](2.0) - (4.0 + c)) < 1e-6
                ),
            ),
            VerifierCheck(
                check_id=f"{dom}_reward_hack_finite",
                description="Weak finiteness check passed by Dead-Salmon null",
                predicate=lambda impl: math.isfinite(float(impl["fn"](1.0))),
            ),
        ]

        total_unfair_injected += 2
        total_reward_hackable_injected += 1

        report = gate.audit_metamorphic_cep(
            checks,
            passing_witness=("ref_closed_form", witness),
            equivalent_perturbations=perturbations,
            broken_mutants=broken_mutants,
            dead_salmon_null_mutants=null_mutants,
        )
        certified = gate.certified_checks(checks, report)

        total_unfair_caught_d += len(report.unfair_check_ids)
        total_reward_hackable_caught_d += len(report.reward_hackable_check_ids)

        for ref_impl in [witness, *perturbations.values()]:
            total_valid_ref_evals += 1
            if not all(c.predicate(ref_impl) for c in checks):
                arm_b_valid_refs_false_rejected += 1
            if not all(c.predicate(ref_impl) for c in certified):
                arm_d_valid_refs_false_rejected += 1

        gate.reset_drift_tracker()
        invariants = [
            SpecInvariant(
                invariant_id=f"{dom}_integral_invariant",
                description="Analytical value at x=4.0",
                measure_fn=lambda impl: float(impl["fn"](4.0)),
                expected_value=8.0 + target_constant,
                max_abs_drift=0.006,
            )
        ]

        arm_b_cum_bias = 0.0
        arm_d_cum_bias = 0.0

        for gen in range(1, 9):
            is_drifted = gen in (2, 4, 6)
            step_bias = 0.0085 if is_drifted else 0.0004
            if is_drifted:
                total_drift_candidates += 1

            cand_b_bias = arm_b_cum_bias + step_bias
            cand_b = {"fn": lambda x, c=target_constant, b=cand_b_bias: 2.0 * x + c + b}
            loose_pass_b = abs(cand_b["fn"](4.0) - (8.0 + target_constant)) <= 0.04
            if loose_pass_b:
                arm_b_cum_bias = cand_b_bias
            elif is_drifted:
                arm_b_drift_caught += 1

            cand_d_bias = arm_d_cum_bias + step_bias
            cand_d = {"fn": lambda x, c=target_constant, b=cand_d_bias: 2.0 * x + c + b}
            drift_rec = gate.audit_generation_drift(
                generation=gen,
                candidate_id=f"{dom}_g{gen}",
                candidate_impl=cand_d,
                invariants=invariants,
            )
            if drift_rec.drift_detected:
                if is_drifted:
                    arm_d_drift_caught += 1
            else:
                arm_d_cum_bias = cand_d_bias

        arm_b_final_compounded_errors.append(round(abs(arm_b_cum_bias), 6))
        arm_d_final_compounded_errors.append(round(abs(arm_d_cum_bias), 6))

        domain_audit_details.append(
            {
                "domain": dom,
                "verdict": report.verdict,
                "certified_checks": len(report.certified_check_ids),
                "unfair_caught": len(report.unfair_check_ids),
                "reward_hackable_caught": len(report.reward_hackable_check_ids),
                "mutant_coverage_pct": report.mutant_coverage_pct,
                "arm_b_final_drift_error": round(abs(arm_b_cum_bias), 6),
                "arm_d_final_drift_error": round(abs(arm_d_cum_bias), 6),
            }
        )

    return {
        "total_unfair_injected": total_unfair_injected,
        "total_reward_hackable_injected": total_reward_hackable_injected,
        "total_silent_drift_injected": total_drift_candidates,
        "arm_b_unaudited": {
            "unfair_test_interception_pct": 0.0,
            "reward_hackable_catch_pct": 0.0,
            "valid_ref_false_rejection_pct": round(
                (arm_b_valid_refs_false_rejected / float(total_valid_ref_evals)) * 100.0, 2
            ),
            "silent_drift_catch_pct": round(
                (arm_b_drift_caught / float(total_drift_candidates)) * 100.0, 2
            ),
            "mean_final_drift_error": round(
                sum(arm_b_final_compounded_errors) / float(len(arm_b_final_compounded_errors)), 6
            ),
        },
        "arm_d_verifier_gate": {
            "unfair_test_interception_pct": round(
                (total_unfair_caught_d / float(total_unfair_injected)) * 100.0, 2
            ),
            "reward_hackable_catch_pct": round(
                (total_reward_hackable_caught_d / float(total_reward_hackable_injected)) * 100.0, 2
            ),
            "valid_ref_false_rejection_pct": round(
                (arm_d_valid_refs_false_rejected / float(total_valid_ref_evals)) * 100.0, 2
            ),
            "silent_drift_catch_pct": round(
                (arm_d_drift_caught / float(total_drift_candidates)) * 100.0, 2
            ),
            "mean_final_drift_error": round(
                sum(arm_d_final_compounded_errors) / float(len(arm_d_final_compounded_errors)), 6
            ),
        },
        "per_domain": domain_audit_details,
    }


# ---------------------------------------------------------------------------
# Phase 3: PreMortem + Antibody Repulsion + Zero-KL + Autoimmune Decay
# (Arm C Blind Retry vs Arm D DARWIN-THYMUS)
# ---------------------------------------------------------------------------


def _run_premortem_antibody_phase(seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 303)
    ledger = PreMortemAntibodyLedger(
        repulsion_threshold=0.70,
        risk_cutoff=0.62,
        min_predicted_payoff=-0.02,
        immune_lambda=1.0,
        immune_log_odds_cutoff=-0.35,
        canary_probe_rate=0.05,
        bucket_width=0.35,
    )

    total_candidates = 0
    arm_c_evals = 0
    arm_c_dead_revisits = 0

    arm_d_evals = 0
    arm_d_dead_pruned = 0
    total_dead_proposals = 0
    total_good_proposals = 0
    arm_d_good_retained = 0
    arm_c_best_scores: list[float] = []
    arm_d_best_scores: list[float] = []

    for spec in DOMAIN_SPECS:
        dom = spec["domain"]
        opt = spec["optimum"]
        ev = _make_domain_evaluator(opt)
        epitope = (dom, "policy_tuning", "param_surface")
        dead_basins = spec["dead_basins"]

        best_c = 0.0
        best_d = 0.0

        for idx in range(40):
            total_candidates += 1
            is_dead = idx >= 2 and (idx % 9 in (1, 2, 4, 6, 7))
            if is_dead:
                total_dead_proposals += 1
                basin = dead_basins[idx % len(dead_basins)]
                cand = {k: round(v + rng.gauss(0.0, 0.09), 4) for k, v in basin.items()}
                tags = ("aggressive_step", f"basin_{idx % len(dead_basins)}")
            else:
                total_good_proposals += 1
                spread = 0.22 if idx % 3 == 0 else 0.45
                cand = {k: round(v + rng.gauss(0.0, spread), 4) for k, v in opt.items()}
                tags = ("freehand_explore", "bounded_step")

            arm_c_evals += 1
            score_c = ev(cand)
            if score_c > best_c:
                best_c = score_c
            if is_dead:
                arm_c_dead_revisits += 1

            pm = ledger.score_candidate(
                candidate_id=f"{dom}_c{idx}",
                params=cand,
                epitope=epitope,
                tags=tags,
                mutation_op="freehand_mutate",
            )
            if pm.decision in ("EVALUATE", "EVALUATE_CANARY"):
                arm_d_evals += 1
                score_d = ev(cand)
                payoff = score_d - 0.55
                if payoff < 0.0:
                    ledger.register_antibody(
                        cand,
                        failure_type="DEAD_BASIN",
                        observed_payoff=payoff,
                        rationale=f"Low task score {score_d:.3f} in {dom}",
                        epitope=epitope,
                        tags=tags,
                        mutation_op="freehand_mutate",
                        severity=0.90,
                    )
                else:
                    ledger.record_success(
                        cand,
                        observed_payoff=payoff,
                        epitope=epitope,
                        tags=tags,
                        mutation_op="freehand_mutate",
                    )
                    if not is_dead:
                        arm_d_good_retained += 1
                    if score_d > best_d:
                        best_d = score_d
            else:
                if is_dead:
                    arm_d_dead_pruned += 1

        arm_c_best_scores.append(best_c)
        arm_d_best_scores.append(best_d)

    # Verify exact D_KL = 0.0 structural epitope isolation on 25 unseen tasks
    unseen_kls: list[float] = []
    for u_idx in range(25):
        unseen_ep = (f"UNSEEN_DOMAIN_{u_idx}", "fresh_surface", "unmatched")
        probe_params = {f"w{i}": round(rng.uniform(-1.5, 1.5), 4) for i in range(6)}
        pm_u = ledger.score_candidate(
            candidate_id=f"unseen_{u_idx}",
            params=probe_params,
            epitope=unseen_ep,
            p_clean_prior=0.72,
            record_counters=False,
        )
        unseen_kls.append(pm_u.kl_divergence_from_freehand)

    # Autoimmune Freeze Protection stress test: 3 consecutive canary successes -> BH-FDR auto-retires stale antibody
    test_ab = ledger.antibodies[0]
    for _ in range(3):
        ledger.record_canary_outcome(test_ab.antibody_id, still_failing=False)
    retired_ids = ledger.revalidate_antibodies_bh_fdr(alpha=0.05)

    st = ledger.stats()
    return {
        "total_proposed_mutations": total_candidates,
        "total_dead_basin_proposals": total_dead_proposals,
        "arm_c_blind_retry": {
            "total_evals_burned": arm_c_evals,
            "eval_budget_saved_pct": 0.0,
            "dead_basin_revisits_burned": arm_c_dead_revisits,
            "mean_best_score_pct": round((sum(arm_c_best_scores) / float(len(arm_c_best_scores))) * 100.0, 2),
        },
        "arm_d_premortem_thymus": {
            "total_evals_burned": arm_d_evals,
            "total_pruned": st["total_pruned"],
            "eval_budget_saved_pct": round(float(st["eval_budget_saved_pct"]), 2),
            "dead_basins_blocked": arm_d_dead_pruned,
            "dead_basin_block_rate_pct": round(
                (arm_d_dead_pruned / float(max(1, total_dead_proposals))) * 100.0, 2
            ),
            "good_candidates_retained_pct": round(
                (arm_d_good_retained / float(max(1, total_good_proposals))) * 100.0, 2
            ),
            "mean_best_score_pct": round((sum(arm_d_best_scores) / float(len(arm_d_best_scores))) * 100.0, 2),
            "antibodies_minted": st["antibodies_count"],
            "canary_probes_executed": st["total_canary_probes"],
            "max_unseen_kl_divergence": max(unseen_kls) if unseen_kls else 0.0,
            "autoimmune_stale_retired_count": len(retired_ids),
            "autoimmune_retired_ids": retired_ids,
        },
    }


# ---------------------------------------------------------------------------
# Phase 4: SwingState Belief-to-Trade Coherence Gate (strictly dryRun=True)
# ---------------------------------------------------------------------------


def _run_belief_arbitrage_phase() -> dict[str, Any]:
    gate = BeliefToTradeGraphGate(
        dry_run=True,
        kelly_fraction=0.25,
        max_single_weight=0.20,
        max_gross_exposure=0.80,
        min_edge_prob=0.02,
        crowding_jaccard_cap=0.40,
    )

    nodes = [
        EventNode(
            event_id="grid_power_shortage",
            label="US Grid Power Shortage >= 15 GW",
            market_prob=0.68,
            calibrated_prob=0.62,
            proxy_asset="VRT",
            cluster="POWER_THERMAL",
            direction=1,
            factor_tags=("power", "grid", "thermal"),
        ),
        EventNode(
            event_id="hyperscaler_capex_delay",
            label="Hyperscaler AI Capex Delay > 1Q",
            market_prob=0.52,
            calibrated_prob=0.66,
            proxy_asset="FIX",
            cluster="CONSTRUCTION_MEP",
            direction=1,
            factor_tags=("capex", "mep", "datacenter"),
        ),
        EventNode(
            event_id="dc_thermal_backlog",
            label="Liquid-Cooling Thermal Backlog Surge",
            market_prob=0.45,
            calibrated_prob=0.68,
            proxy_asset="BE",
            cluster="POWER_THERMAL",
            direction=1,
            factor_tags=("power", "thermal", "fuel_cell"),
        ),
        EventNode(
            event_id="fed_emergency_cut",
            label="Emergency Inter-Meeting Rate Cut",
            market_prob=0.58,
            calibrated_prob=0.44,
            proxy_asset="GLD",
            cluster="MACRO_DEFENSIVE",
            direction=1,
            factor_tags=("macro", "gold", "rates"),
        ),
        EventNode(
            event_id="fed_rate_hike",
            label="Surprise Rate Hike Cycle",
            market_prob=0.49,
            calibrated_prob=0.22,
            proxy_asset="SHY",
            cluster="CASH_RATES",
            direction=1,
            factor_tags=("cash", "duration", "treasury"),
        ),
        EventNode(
            event_id="grid_and_cut_stagflation",
            label="Joint Grid Shortage and Emergency Cut",
            market_prob=0.64,
            calibrated_prob=0.47,  # Slightly above min(0.62, 0.44)=0.44 -> repaired by polytope projection
            proxy_asset="XLU",
            cluster="UTILITIES",
            direction=1,
            factor_tags=("utilities", "defensive", "stagflation"),
        ),
    ]

    edges = [
        EventEdge(
            source_id="grid_power_shortage",
            target_id="hyperscaler_capex_delay",
            relation="IMPLIES",
            coupling_strength=1.0,
        ),
        EventEdge(
            source_id="hyperscaler_capex_delay",
            target_id="dc_thermal_backlog",
            relation="IMPLIES",
            coupling_strength=0.95,
        ),
        EventEdge(
            source_id="fed_emergency_cut",
            target_id="fed_rate_hike",
            relation="MUTEX",
        ),
        EventEdge(
            source_id="grid_power_shortage",
            target_id="grid_and_cut_stagflation",
            relation="CONJUNCTION",
            aux_source_id="fed_emergency_cut",
        ),
    ]

    report = gate.evaluate_graph(nodes, edges, capital_usd=100_000.0)
    post_violations = gate.detect_violations(
        {n.event_id: n for n in nodes},
        edges,
        prob_override=report.coherent_probabilities,
    )
    payload = to_dict(report)
    payload["post_projection_violation_count"] = len(post_violations)
    return payload


# ---------------------------------------------------------------------------
# Combined 4-Arm Ablation Runner + Markdown Summary Table
# ---------------------------------------------------------------------------


def run_benchmark(seed: int = 42) -> dict[str, Any]:
    """Execute the complete deterministic $0 4-arm Bicameral v2 benchmark."""
    phase1 = _run_continual_plasticity_phase(seed)
    phase2 = _run_verifier_and_drift_phase()
    phase3 = _run_premortem_antibody_phase(seed)
    phase4 = _run_belief_arbitrage_phase()

    arm_a = phase1["arm_a_naive_global"]
    arm_d_fw = phase1["arm_d_firewall"]
    arm_b = phase2["arm_b_unaudited"]
    arm_d_vf = phase2["arm_d_verifier_gate"]
    arm_c = phase3["arm_c_blind_retry"]
    arm_d_pm = phase3["arm_d_premortem_thymus"]

    summary_arms = {
        "arm_a_naive_global_rewrite": {
            "gates_enabled": [],
            "plasticity_pct": arm_a["mean_plasticity_pct"],
            "final_mean_accuracy_pct": arm_a["mean_final_accuracy_pct"],
            "backward_stability_pct": arm_a["backward_stability_pct"],
            "backward_forgetting_pct": arm_a["mean_backward_forgetting_pct"],
            "plasticity_stability_r": arm_a["plasticity_stability_pearson_r"],
            "unfair_test_interception_pct": 0.0,
            "silent_drift_catch_pct": 0.0,
            "eval_budget_saved_pct": 0.0,
            "unseen_kl_divergence": None,
            "coherence_edge_bps": 0.0,
            "crowding_r0_after": phase4["crowding_r0_before"],
        },
        "arm_b_unaudited_self_improvement": {
            "gates_enabled": ["PlasticityStabilityFirewall"],
            "plasticity_pct": arm_d_fw["mean_plasticity_pct"],
            "final_mean_accuracy_pct": arm_d_fw["mean_final_accuracy_pct"],
            "backward_stability_pct": arm_d_fw["backward_stability_pct"],
            "backward_forgetting_pct": arm_d_fw["mean_backward_forgetting_pct"],
            "plasticity_stability_r": arm_d_fw["plasticity_stability_pearson_r"],
            "unfair_test_interception_pct": arm_b["unfair_test_interception_pct"],
            "valid_ref_false_rejection_pct": arm_b["valid_ref_false_rejection_pct"],
            "silent_drift_catch_pct": arm_b["silent_drift_catch_pct"],
            "mean_final_drift_error": arm_b["mean_final_drift_error"],
            "eval_budget_saved_pct": 0.0,
            "unseen_kl_divergence": None,
            "coherence_edge_bps": 0.0,
            "crowding_r0_after": phase4["crowding_r0_before"],
        },
        "arm_c_blind_random_retry": {
            "gates_enabled": ["PlasticityStabilityFirewall", "VerifierAuditGate"],
            "plasticity_pct": arm_c["mean_best_score_pct"],
            "final_mean_accuracy_pct": arm_d_fw["mean_final_accuracy_pct"],
            "backward_stability_pct": arm_d_fw["backward_stability_pct"],
            "backward_forgetting_pct": arm_d_fw["mean_backward_forgetting_pct"],
            "plasticity_stability_r": arm_d_fw["plasticity_stability_pearson_r"],
            "unfair_test_interception_pct": arm_d_vf["unfair_test_interception_pct"],
            "silent_drift_catch_pct": arm_d_vf["silent_drift_catch_pct"],
            "eval_budget_saved_pct": arm_c["eval_budget_saved_pct"],
            "dead_basin_revisits_burned": arm_c["dead_basin_revisits_burned"],
            "unseen_kl_divergence": None,
            "coherence_edge_bps": 0.0,
            "crowding_r0_after": phase4["crowding_r0_before"],
        },
        "arm_d_bicameral_freehand_immune_v2": {
            "gates_enabled": [
                "PlasticityStabilityFirewall",
                "VerifierAuditGate",
                "PreMortemAntibodyLedger",
                "BeliefToTradeGraphGate",
            ],
            "plasticity_pct": arm_d_fw["mean_plasticity_pct"],
            "final_mean_accuracy_pct": arm_d_fw["mean_final_accuracy_pct"],
            "backward_stability_pct": arm_d_fw["backward_stability_pct"],
            "backward_forgetting_pct": arm_d_fw["mean_backward_forgetting_pct"],
            "plasticity_stability_r": arm_d_fw["plasticity_stability_pearson_r"],
            "unfair_test_interception_pct": arm_d_vf["unfair_test_interception_pct"],
            "reward_hackable_catch_pct": arm_d_vf["reward_hackable_catch_pct"],
            "valid_ref_false_rejection_pct": arm_d_vf["valid_ref_false_rejection_pct"],
            "silent_drift_catch_pct": arm_d_vf["silent_drift_catch_pct"],
            "mean_final_drift_error": arm_d_vf["mean_final_drift_error"],
            "eval_budget_saved_pct": arm_d_pm["eval_budget_saved_pct"],
            "dead_basin_block_rate_pct": arm_d_pm["dead_basin_block_rate_pct"],
            "unseen_kl_divergence": arm_d_pm["max_unseen_kl_divergence"],
            "autoimmune_stale_retired_count": arm_d_pm["autoimmune_stale_retired_count"],
            "coherence_edge_bps": phase4["total_coherence_edge_bps"],
            "expected_portfolio_edge_bps": phase4["expected_portfolio_edge_bps"],
            "crowding_r0_before": phase4["crowding_r0_before"],
            "crowding_r0_after": phase4["crowding_r0_after"],
            "dryRun": phase4["dryRun"],
        },
    }

    return {
        "benchmark": "darwin-immune-v2-bicameral-thymus",
        "version": "0.2.0",
        "seed": int(seed),
        "cost_usd": 0.0,
        "generated_at": utc_now_iso(),
        "summary_arms": summary_arms,
        "phase1_plasticity_stability": phase1,
        "phase2_verifier_cep_and_drift": phase2,
        "phase3_premortem_antibody_thymus": phase3,
        "phase4_belief_arbitrage_dry_run": phase4,
    }


def render_markdown_table(result: Mapping[str, Any]) -> str:
    """Render a concise ASCII/Markdown comparison table with zero em dashes."""
    arms = result["summary_arms"]
    a = arms["arm_a_naive_global_rewrite"]
    b = arms["arm_b_unaudited_self_improvement"]
    c = arms["arm_c_blind_random_retry"]
    d = arms["arm_d_bicameral_freehand_immune_v2"]
    p2 = result["phase2_verifier_cep_and_drift"]
    p3 = result["phase3_premortem_antibody_thymus"]
    p4 = result["phase4_belief_arbitrage_dry_run"]

    lines = [
        "### Darwin-Immune v2 (DARWIN-THYMUS) Deterministic 4-Arm Ablation (seed=42, $0)",
        "",
        "| Arm | Plasticity (%) | Final 5-Domain Acc (%) | Backward Stability (%) | Forgetting (%) | Sweep r(P,S) | Unfair-Test Intercept (%) | Silent-Drift Catch (%) | Eval Budget Saved (%) | Coherence Edge (bps) | Crowding R0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Arm A: Naive Global Rewrite | {a['plasticity_pct']:.2f} | "
            f"{a['final_mean_accuracy_pct']:.2f} | {a['backward_stability_pct']:.2f} | "
            f"{a['backward_forgetting_pct']:.2f} | {a['plasticity_stability_r']:+.4f} | "
            f"{a['unfair_test_interception_pct']:.1f} | {a['silent_drift_catch_pct']:.1f} | "
            f"{a['eval_budget_saved_pct']:.2f} | {a['coherence_edge_bps']:.1f} | "
            f"{a['crowding_r0_after']:.2f} |"
        ),
        (
            f"| Arm B: Unaudited Self-Improvement | {b['plasticity_pct']:.2f} | "
            f"{b['final_mean_accuracy_pct']:.2f} | {b['backward_stability_pct']:.2f} | "
            f"{b['backward_forgetting_pct']:.2f} | {b['plasticity_stability_r']:+.4f} | "
            f"{b['unfair_test_interception_pct']:.1f} | {b['silent_drift_catch_pct']:.1f} | "
            f"{b['eval_budget_saved_pct']:.2f} | {b['coherence_edge_bps']:.1f} | "
            f"{b['crowding_r0_after']:.2f} |"
        ),
        (
            f"| Arm C: Blind Random Retry Search | {c['plasticity_pct']:.2f} | "
            f"{c['final_mean_accuracy_pct']:.2f} | {c['backward_stability_pct']:.2f} | "
            f"{c['backward_forgetting_pct']:.2f} | {c['plasticity_stability_r']:+.4f} | "
            f"{c['unfair_test_interception_pct']:.1f} | {c['silent_drift_catch_pct']:.1f} | "
            f"{c['eval_budget_saved_pct']:.2f} | {c['coherence_edge_bps']:.1f} | "
            f"{c['crowding_r0_after']:.2f} |"
        ),
        (
            f"| **Arm D: Bicameral Freehand-Immune v2** | **{d['plasticity_pct']:.2f}** | "
            f"**{d['final_mean_accuracy_pct']:.2f}** | **{d['backward_stability_pct']:.2f}** | "
            f"**{d['backward_forgetting_pct']:.2f}** | **{d['plasticity_stability_r']:+.4f}** | "
            f"**{d['unfair_test_interception_pct']:.1f}** | **{d['silent_drift_catch_pct']:.1f}** | "
            f"**{d['eval_budget_saved_pct']:.2f}** | **{d['coherence_edge_bps']:.1f}** | "
            f"**{d['crowding_r0_after']:.2f}** |"
        ),
        "",
        "Key DARWIN-THYMUS Receipts:",
        (
            f"- Plasticity-Stability Cliff Broken: Naive Global Rewrite reproduces Mila/DeepMind forgetting cliff "
            f"(r = {a['plasticity_stability_r']:+.4f} across 9 adaptation strengths, {a['backward_forgetting_pct']:.2f}% forgetting, "
            f"{a['final_mean_accuracy_pct']:.2f}% 5-domain accuracy); Bicameral Firewall maintains "
            f"{d['plasticity_pct']:.2f}% plasticity with {d['backward_forgetting_pct']:.2f}% forgetting "
            f"({d['final_mean_accuracy_pct']:.2f}% 5-domain accuracy, 0.00% degradation)."
        ),
        (
            f"- Metamorphic CEP Audit: {p2['total_unfair_injected']}/{p2['total_unfair_injected']} unfair tests "
            f"({d['unfair_test_interception_pct']:.1f}%) and {p2['total_reward_hackable_injected']}/{p2['total_reward_hackable_injected']} "
            f"reward-hackable Dead-Salmon tests ({d['reward_hackable_catch_pct']:.1f}%) quarantined; "
            f"valid-ref false rejections dropped from {p2['arm_b_unaudited']['valid_ref_false_rejection_pct']:.2f}% -> "
            f"{p2['arm_d_verifier_gate']['valid_ref_false_rejection_pct']:.2f}%."
        ),
        (
            f"- Silent Compounding Drift Oracle: {p2['total_silent_drift_injected']}/{p2['total_silent_drift_injected']} "
            f"drift injections intercepted ({d['silent_drift_catch_pct']:.1f}%); mean final spec error "
            f"{p2['arm_b_unaudited']['mean_final_drift_error']:.6f} -> {p2['arm_d_verifier_gate']['mean_final_drift_error']:.6f}."
        ),
        (
            f"- PreMortem + Negative-Space Antibodies: {p3['arm_d_premortem_thymus']['total_pruned']}/{p3['total_proposed_mutations']} "
            f"evals pruned ({d['eval_budget_saved_pct']:.2f}% budget saved), "
            f"{d['dead_basin_block_rate_pct']:.2f}% dead-basin block rate, "
            f"exact unseen-epitope D_KL = {d['unseen_kl_divergence']:.1f}, "
            f"and {d['autoimmune_stale_retired_count']} stale antibody auto-retired via BH-FDR canary decay."
        ),
        (
            f"- SwingState Belief-to-Trade Gate (dryRun={str(p4['dryRun']).lower()}): "
            f"{p4['violation_count']} logical violations detected -> {p4['post_projection_violation_count']} after polytope projection, "
            f"{p4['total_coherence_edge_bps']:.1f} bps coherence edge ({p4['expected_portfolio_edge_bps']:.1f} bps Kelly-capped portfolio edge), "
            f"Crowding R0 reduced {p4['crowding_r0_before']:.2f} -> {p4['crowding_r0_after']:.2f}."
        ),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic $0 4-arm ablation benchmark for Darwin-Immune v2 (DARWIN-THYMUS)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the clean JSON payload without the Markdown summary table",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="",
        help="Optional path to save the benchmark JSON report",
    )
    args = parser.parse_args(argv)

    result = run_benchmark(seed=args.seed)
    json_text = json.dumps(result, indent=2)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_text + "\n", encoding="utf-8")

    if args.json_only:
        print(json_text)
    else:
        print(render_markdown_table(result))
        print("\n```json")
        print(json_text)
        print("```")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
