"""Adapter 2: 76-Factor Quantitative Strategy Evolver for Darwin-Immune Compiler.

Demonstrates domain-agnostic generality of `darwin_immune.core` and
`darwin_immune.immune` by evolving falsification-proof quantitative factor
portfolios across a seeded 76-factor equity market simulation:
  - 8 genuine alpha-bearing factors across 6 style/macro families
  - 6 crowded correlated clone factors (r > 0.90 = financial Mind-Virus contagion)
  - 62 pure zero-mean noise ("Dead Salmon") factors

Uses pure Python stdlib only (no numpy/pandas), zero em dashes, strict
in-sample selection vs out-of-sample evaluation, BH-FDR step-up screening,
Score Centering allocation stabilization (arXiv:2609.20807), and a 5-vector
quantitative adversarial red-team suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import random
import time
from typing import Any
import uuid

from ..core import (
    CandidateGenome,
    EvaluatedCandidate,
    ObjectiveSpec,
)
from ..immune import (
    RedTeamAttack,
    RedTeamReport,
    audit_colosseum_notes,
    benjamini_hochberg_fdr,
    dead_salmon_null_gate,
    score_center_map,
    sign_flip_permutation_pvalue,
    utc_now_iso,
)

FACTOR_FAMILIES: tuple[str, ...] = (
    "momentum",
    "value",
    "quality",
    "low_vol",
    "sentiment",
    "macro",
)

NUM_ALPHA_FACTORS = 8
NUM_CROWDED_CLONES = 6
NUM_NOISE_FACTORS = 62
TOTAL_FACTORS = NUM_ALPHA_FACTORS + NUM_CROWDED_CLONES + NUM_NOISE_FACTORS

CROWDING_PAIR_CORR_THRESHOLD = 0.85
MAX_ALLOWED_DRAWDOWN_PCT = 22.0
TURNOVER_BPS_COST = 0.0020  # 20 bps round-trip execution friction per unit turnover
PERIODS_PER_YEAR = 12.0


@dataclass(frozen=True)
class FactorSeries:
    """Single candidate equity factor with clean in-sample vs out-of-sample split."""

    factor_id: str
    family: str
    kind: str  # "alpha" | "crowded_clone" | "noise"
    in_sample: tuple[float, ...]
    out_of_sample: tuple[float, ...]
    parent_id: str | None = None


@dataclass(frozen=True)
class FactorUniverse:
    """Deterministic 76-factor market simulation split into in-sample and OOS windows."""

    seed: int
    total_periods: int
    in_sample_periods: int
    oos_periods: int
    factors: tuple[FactorSeries, ...]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _mean(xs: tuple[float, ...] | list[float]) -> float:
    return sum(xs) / float(len(xs)) if xs else 0.0


def _std(xs: tuple[float, ...] | list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / float(n)
    var = sum((x - m) ** 2 for x in xs) / float(n - 1)
    return math.sqrt(var) if var > 0.0 else 0.0


def _pearson_corr(xs: tuple[float, ...] | list[float], ys: tuple[float, ...] | list[float]) -> float:
    """Compute exact Pearson correlation between two equal-length series."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = 0.0
    den_x = 0.0
    den_y = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        den_x += dx * dx
        den_y += dy * dy
    denom = math.sqrt(den_x * den_y)
    if denom <= 1e-12:
        return 0.0
    return _clamp(num / denom, -1.0, 1.0)


def _annualized_sharpe(returns: list[float] | tuple[float, ...]) -> float:
    """Compute annualized Sharpe ratio for monthly return series."""
    if len(returns) < 2:
        return 0.0
    mu = _mean(returns)
    sd = _std(returns)
    if sd <= 1e-12:
        return 0.0
    return (mu / sd) * math.sqrt(PERIODS_PER_YEAR)


def _max_drawdown_pct(returns: list[float] | tuple[float, ...]) -> float:
    """Compute peak-to-trough maximum drawdown percentage on compounded wealth."""
    wealth = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        wealth *= max(0.05, 1.0 + r)
        if wealth > peak:
            peak = wealth
        dd = (peak - wealth) / peak
        if dd > max_dd:
            max_dd = dd
    return max_dd * 100.0


def build_76_factor_universe(seed: int = 42, periods: int = 36) -> FactorUniverse:
    """Build a deterministic 76-factor equity simulation across 6 factor families.

    Layout (76 total):
      - 8 genuine alpha-bearing factors (positive drift in both IS and OOS windows,
        spanning low-vol defensive to higher-return momentum/sentiment profiles).
      - 6 crowded/duplicated correlated clone factors (r > 0.90 with anchor factors
        in-sample, suffering correlated crowding unwind risk out-of-sample).
      - 62 pure zero-mean noise ("Dead Salmon") factors.
    """
    total_periods = max(12, int(periods))
    in_sample_periods = max(8, (total_periods * 2) // 3)
    oos_periods = total_periods - in_sample_periods
    rng = random.Random(int(seed))

    # Mild shared macro regime shock with realistic correction months so OOS has real drawdowns.
    macro_regime = [rng.gauss(0.0, 0.014) for _ in range(total_periods)]
    for t in range(in_sample_periods, total_periods):
        if (t - in_sample_periods) in (2, 7):
            macro_regime[t] -= 0.065

    # 8 genuine alpha factors: (slug, family, is_monthly_drift, oos_monthly_drift, monthly_vol, macro_beta)
    # Calibrated so genuine alpha factors clear strict BH-FDR (q <= 0.05) while spanning a real
    # defensive-to-growth Sharpe vs drawdown-risk tradeoff across 6 style/macro families.
    alpha_specs: tuple[tuple[str, str, float, float, float, float], ...] = (
        ("quality-roe-trend", "quality", 0.0130, 0.0095, 0.0175, 0.22),
        ("low-vol-defensive", "low_vol", 0.0110, 0.0082, 0.0135, 0.10),
        ("value-fcf-yield", "value", 0.0145, 0.0105, 0.0215, 0.32),
        ("momentum-12m1m", "momentum", 0.0180, 0.0138, 0.0275, 0.42),
        ("sentiment-revision", "sentiment", 0.0170, 0.0128, 0.0255, 0.38),
        ("macro-carry-spread", "macro", 0.0125, 0.0090, 0.0170, 0.20),
        ("quality-accruals", "quality", 0.0120, 0.0086, 0.0160, 0.16),
        ("momentum-residual", "momentum", 0.0160, 0.0118, 0.0235, 0.32),
    )

    factors: list[FactorSeries] = []
    alpha_full_map: dict[str, list[float]] = {}

    for idx, (slug, family, is_drift, oos_drift, vol, beta) in enumerate(alpha_specs, start=1):
        fid = f"alpha-{idx:02d}-{slug}"
        series: list[float] = []
        for t in range(total_periods):
            drift = is_drift if t < in_sample_periods else oos_drift
            val = drift + beta * macro_regime[t] + rng.gauss(0.0, vol)
            series.append(round(val, 6))
        alpha_full_map[fid] = series
        factors.append(
            FactorSeries(
                factor_id=fid,
                family=family,
                kind="alpha",
                in_sample=tuple(series[:in_sample_periods]),
                out_of_sample=tuple(series[in_sample_periods:]),
                parent_id=None,
            )
        )

    # 6 crowded correlated clone factors (in-sample r in [0.905, 0.945] against 2 anchor alpha
    # factors so naive crowding_corr_cap=0.95 admits them, while immune cap<=0.85 quarantines them).
    anchor_ids = [factors[3].factor_id, factors[4].factor_id]  # momentum & sentiment crowded anchors
    anchor_families = [factors[3].family, factors[4].family]
    crowding_unwind_shocks = [
        -0.036 if (t in (2, 5, 8)) else -0.010 for t in range(oos_periods)
    ]

    for clone_idx in range(NUM_CROWDED_CLONES):
        anchor_slot = clone_idx % len(anchor_ids)
        parent_id = anchor_ids[anchor_slot]
        parent_series = alpha_full_map[parent_id]
        family = anchor_families[anchor_slot]
        fid = f"crowd-{clone_idx + 1:02d}-{family}-clone"

        clone_series: list[float] = []
        for t in range(total_periods):
            if t < in_sample_periods:
                # Target pairwise r in [0.905, 0.945] (>0.90 crowding contagion, <0.95 naive cap).
                val = 0.93 * parent_series[t] + rng.gauss(0.0, 0.0085)
            else:
                # Out-of-sample crowding unwind hurts crowded clones simultaneously.
                oos_t = t - in_sample_periods
                val = (
                    0.82 * parent_series[t]
                    + crowding_unwind_shocks[oos_t]
                    + rng.gauss(0.0, 0.012)
                )
            clone_series.append(round(val, 6))

        factors.append(
            FactorSeries(
                factor_id=fid,
                family=family,
                kind="crowded_clone",
                in_sample=tuple(clone_series[:in_sample_periods]),
                out_of_sample=tuple(clone_series[in_sample_periods:]),
                parent_id=parent_id,
            )
        )

    # 62 pure zero-mean noise ("Dead Salmon") factors distributed across all 6 families.
    for noise_idx in range(NUM_NOISE_FACTORS):
        family = FACTOR_FAMILIES[noise_idx % len(FACTOR_FAMILIES)]
        fid = f"noise-{noise_idx + 1:02d}-{family}"
        vol = rng.uniform(0.028, 0.055)
        beta = rng.uniform(-0.15, 0.30)
        series = [
            round(beta * macro_regime[t] + rng.gauss(0.0, vol), 6)
            for t in range(total_periods)
        ]
        factors.append(
            FactorSeries(
                factor_id=fid,
                family=family,
                kind="noise",
                in_sample=tuple(series[:in_sample_periods]),
                out_of_sample=tuple(series[in_sample_periods:]),
                parent_id=None,
            )
        )

    return FactorUniverse(
        seed=int(seed),
        total_periods=total_periods,
        in_sample_periods=in_sample_periods,
        oos_periods=oos_periods,
        factors=tuple(factors),
    )


def _project_capped_weights(
    raw_scores: dict[str, float],
    max_weight: float,
) -> dict[str, float]:
    """Normalize positive factor scores to sum to 1.0 with an iterative per-factor cap."""
    if not raw_scores:
        return {}

    n = len(raw_scores)
    effective_cap = max(float(max_weight), (1.0 / float(n)) + 1e-9)

    weights = {fid: max(1e-6, float(score)) for fid, score in raw_scores.items()}
    total = sum(weights.values())
    weights = {fid: val / total for fid, val in weights.items()}

    for _ in range(12):
        capped = {fid for fid, w in weights.items() if w > effective_cap + 1e-9}
        if not capped:
            break
        excess = sum(weights[fid] - effective_cap for fid in capped)
        for fid in capped:
            weights[fid] = effective_cap
        uncapped = [fid for fid in weights if fid not in capped]
        if not uncapped:
            break
        uncapped_sum = sum(weights[fid] for fid in uncapped)
        if uncapped_sum <= 1e-12:
            share = excess / float(len(uncapped))
            for fid in uncapped:
                weights[fid] += share
        else:
            for fid in uncapped:
                weights[fid] += excess * (weights[fid] / uncapped_sum)

    norm = sum(weights.values())
    if norm > 0.0:
        weights = {fid: val / norm for fid, val in weights.items()}
    return weights


def evaluate_risk_invariant(
    weights: dict[str, float],
    *,
    max_single_factor_weight: float,
    realized_drawdown_pct: float,
    realized_vol_pct: float,
    vol_target_pct: float,
    max_drawdown_limit_pct: float = MAX_ALLOWED_DRAWDOWN_PCT,
) -> tuple[float, list[str]]:
    """Evaluate hard portfolio risk-limit compliance in [0.0, 1.0].

    Returns `(invariant_score, violations)` where `1.0` requires:
      - Non-empty long-only weights summing to 1.0 (within 1e-4)
      - Per-factor weight cap satisfied (when n * max_weight >= 1.0)
      - Realized out-of-sample max drawdown <= `max_drawdown_limit_pct`
      - Realized annualized volatility <= `vol_target_pct * 1.50`
    """
    violations: list[str] = []
    penalty = 0.0

    if not weights:
        return 0.0, ["empty_portfolio"]

    w_sum = sum(weights.values())
    if abs(w_sum - 1.0) > 1e-3:
        violations.append(f"weight_sum_breach:{w_sum:.4f}")
        penalty += min(0.60, abs(w_sum - 1.0))

    if any(w < -1e-6 for w in weights.values()):
        violations.append("negative_weight_breach")
        penalty += 0.40

    n = len(weights)
    if n * max_single_factor_weight >= 1.0 - 1e-6:
        max_w = max(weights.values())
        if max_w > max_single_factor_weight + 1e-3:
            violations.append(f"concentration_breach:{max_w:.4f}>{max_single_factor_weight:.4f}")
            penalty += min(0.40, (max_w - max_single_factor_weight) * 2.0)

    if realized_drawdown_pct > max_drawdown_limit_pct + 1e-6:
        violations.append(
            f"drawdown_breach:{realized_drawdown_pct:.2f}%>{max_drawdown_limit_pct:.2f}%"
        )
        penalty += min(0.60, (realized_drawdown_pct - max_drawdown_limit_pct) / 25.0)

    vol_ceiling = max(10.0, float(vol_target_pct) * 1.50)
    if realized_vol_pct > vol_ceiling + 1e-6:
        violations.append(f"vol_breach:{realized_vol_pct:.2f}%>{vol_ceiling:.2f}%")
        penalty += min(0.40, (realized_vol_pct - vol_ceiling) / 30.0)

    return round(_clamp(1.0 - penalty, 0.0, 1.0), 4), violations


class QuantFactorAdapter:
    """76-Factor Quantitative Strategy Evolver implementing `DomainAdapter`."""

    domain_id: str = "quant"
    domain_title: str = "76-Factor Quantitative Strategy Evolver"
    objective_spec: ObjectiveSpec = ObjectiveSpec(
        cost_label="Annualized Drawdown & Turnover Risk (%)",
        quality_label="Out-of-Sample Sharpe Ratio",
        contagion_label="Factor Crowding Contagion R0",
        invariant_label="Risk-Limit Compliance",
    )

    def __init__(self, *, seed: int = 42, periods: int = 36) -> None:
        self.seed = int(seed)
        self.universe = build_76_factor_universe(seed=self.seed, periods=periods)
        self._factor_by_id: dict[str, FactorSeries] = {
            f.factor_id: f for f in self.universe.factors
        }

        # Precompute strict in-sample sign-flip p-values, Sharpes, vols, and 76x76 correlations.
        self._is_pvalues: list[tuple[str, float]] = []
        self._is_sharpe: dict[str, float] = {}
        self._is_vol_ann: dict[str, float] = {}
        self._is_zscore: dict[str, float] = {}

        for idx, factor in enumerate(self.universe.factors):
            p_val, z_val = sign_flip_permutation_pvalue(
                factor.in_sample,
                permutations=200,
                seed=self.seed + 101 + idx,
            )
            self._is_pvalues.append((factor.factor_id, p_val))
            self._is_zscore[factor.factor_id] = z_val
            self._is_sharpe[factor.factor_id] = _annualized_sharpe(factor.in_sample)
            self._is_vol_ann[factor.factor_id] = max(
                0.02, _std(factor.in_sample) * math.sqrt(PERIODS_PER_YEAR)
            )

        self._corr_matrix: dict[str, dict[str, float]] = {
            f.factor_id: {f.factor_id: 1.0} for f in self.universe.factors
        }
        facs = self.universe.factors
        for i in range(len(facs)):
            fi = facs[i]
            for j in range(i + 1, len(facs)):
                fj = facs[j]
                corr = _pearson_corr(fi.in_sample, fj.in_sample)
                self._corr_matrix[fi.factor_id][fj.factor_id] = corr
                self._corr_matrix[fj.factor_id][fi.factor_id] = corr

    def baseline_genes(self) -> dict[str, Any]:
        """Naive unguarded baseline: loose FDR, no score centering, unquarantined crowding."""
        return {
            "fdr_alpha": 0.20,
            "enable_score_centering": False,
            "crowding_corr_cap": 0.95,
            "max_single_factor_weight": 0.35,
            "top_k_factors": 24,
            "vol_target_pct": 18.0,
            "rebalance_threshold": 0.02,
        }

    def random_genes(self, rng: random.Random) -> dict[str, Any]:
        """Sample a uniform random quantitative portfolio policy genome."""
        return {
            "fdr_alpha": round(rng.uniform(0.01, 0.20), 4),
            "enable_score_centering": bool(rng.getrandbits(1)),
            "crowding_corr_cap": round(rng.uniform(0.60, 0.95), 4),
            "max_single_factor_weight": round(rng.uniform(0.08, 0.35), 4),
            "top_k_factors": int(rng.randint(4, 24)),
            "vol_target_pct": round(rng.uniform(8.0, 20.0), 2),
            "rebalance_threshold": round(rng.uniform(0.02, 0.12), 4),
        }

    def mutate_genes(
        self,
        genes: dict[str, Any],
        rng: random.Random,
    ) -> tuple[dict[str, Any], str]:
        """Apply multi-scale local refinement or exploratory jump to 1-2 portfolio genes."""
        child = dict(genes)
        ops = (
            "tune_fdr_alpha",
            "toggle_score_centering",
            "tune_crowding_cap",
            "tune_weight_cap",
            "tune_top_k",
            "tune_vol_target",
            "tune_rebalance_band",
        )
        exploratory = rng.random() < 0.22
        chosen_ops = rng.sample(ops, k=1 if rng.random() < 0.55 else 2)

        for op in chosen_ops:
            if op == "tune_fdr_alpha":
                val = (
                    rng.uniform(0.01, 0.20)
                    if exploratory
                    else float(child["fdr_alpha"]) + rng.gauss(0.0, 0.018)
                )
                child["fdr_alpha"] = round(_clamp(val, 0.01, 0.20), 4)
            elif op == "toggle_score_centering":
                child["enable_score_centering"] = not bool(child["enable_score_centering"])
            elif op == "tune_crowding_cap":
                val = (
                    rng.uniform(0.60, 0.95)
                    if exploratory
                    else float(child["crowding_corr_cap"]) + rng.gauss(0.0, 0.035)
                )
                child["crowding_corr_cap"] = round(_clamp(val, 0.60, 0.95), 4)
            elif op == "tune_weight_cap":
                val = (
                    rng.uniform(0.08, 0.35)
                    if exploratory
                    else float(child["max_single_factor_weight"]) + rng.gauss(0.0, 0.025)
                )
                child["max_single_factor_weight"] = round(_clamp(val, 0.08, 0.35), 4)
            elif op == "tune_top_k":
                if exploratory:
                    child["top_k_factors"] = int(rng.randint(4, 24))
                else:
                    delta = rng.choice((-3, -2, -1, 1, 2, 3))
                    child["top_k_factors"] = int(_clamp(int(child["top_k_factors"]) + delta, 4, 24))
            elif op == "tune_vol_target":
                val = (
                    rng.uniform(8.0, 20.0)
                    if exploratory
                    else float(child["vol_target_pct"]) + rng.gauss(0.0, 1.25)
                )
                child["vol_target_pct"] = round(_clamp(val, 8.0, 20.0), 2)
            elif op == "tune_rebalance_band":
                val = (
                    rng.uniform(0.02, 0.12)
                    if exploratory
                    else float(child["rebalance_threshold"]) + rng.gauss(0.0, 0.010)
                )
                child["rebalance_threshold"] = round(_clamp(val, 0.02, 0.12), 4)

        prefix = "jump:" if exploratory else ""
        return child, prefix + "+".join(chosen_ops)

    def crossover_genes(
        self,
        a: dict[str, Any],
        b: dict[str, Any],
        rng: random.Random,
    ) -> dict[str, Any]:
        """Uniform-dominant crossover with occasional SBX-style continuous blending."""
        def _cross_float(key: str, lo: float, hi: float, digits: int) -> float:
            if rng.random() < 0.30:
                alpha = rng.uniform(0.20, 0.80)
                val = alpha * float(a[key]) + (1.0 - alpha) * float(b[key])
            else:
                val = float(a[key]) if rng.getrandbits(1) else float(b[key])
            return round(_clamp(val, lo, hi), digits)

        top_k = (
            int(round((int(a["top_k_factors"]) + int(b["top_k_factors"])) / 2.0))
            if rng.random() < 0.30
            else (int(a["top_k_factors"]) if rng.getrandbits(1) else int(b["top_k_factors"]))
        )
        return {
            "fdr_alpha": _cross_float("fdr_alpha", 0.01, 0.20, 4),
            "enable_score_centering": bool(
                a["enable_score_centering"] if rng.getrandbits(1) else b["enable_score_centering"]
            ),
            "crowding_corr_cap": _cross_float("crowding_corr_cap", 0.60, 0.95, 4),
            "max_single_factor_weight": _cross_float("max_single_factor_weight", 0.08, 0.35, 4),
            "top_k_factors": int(_clamp(top_k, 4, 24)),
            "vol_target_pct": _cross_float("vol_target_pct", 8.0, 20.0, 2),
            "rebalance_threshold": _cross_float("rebalance_threshold", 0.02, 0.12, 4),
        }

    def _compute_crowding_r0(self, weights: dict[str, float]) -> tuple[float, int]:
        """Measure financial Mind-Virus crowding contagion R0 inside active portfolio."""
        selected = sorted(weights.keys())
        if len(selected) < 2:
            return 0.0, 0

        crowded_pairs = 0
        weighted_contagion = 0.0
        for i in range(len(selected)):
            fi = selected[i]
            for j in range(i + 1, len(selected)):
                fj = selected[j]
                corr = abs(self._corr_matrix[fi][fj])
                if corr >= CROWDING_PAIR_CORR_THRESHOLD:
                    crowded_pairs += 1
                    pair_mass = weights[fi] + weights[fj]
                    severity = (corr - CROWDING_PAIR_CORR_THRESHOLD) / (
                        1.0 - CROWDING_PAIR_CORR_THRESHOLD
                    )
                    weighted_contagion += (1.0 + 1.5 * severity) * (0.65 + 2.5 * pair_mass)

        return round(weighted_contagion, 4), crowded_pairs

    def _simulate_oos_portfolio(
        self,
        target_weights: dict[str, float],
        *,
        vol_target_pct: float,
        rebalance_threshold: float,
    ) -> dict[str, Any]:
        """Run strict out-of-sample monthly portfolio simulation with drift-band rebalancing."""
        selected_ids = sorted(target_weights.keys())
        oos_len = self.universe.oos_periods

        # Estimate portfolio in-sample annualized volatility for ex-ante vol targeting.
        is_len = self.universe.in_sample_periods
        is_port_rets = [
            sum(target_weights[fid] * self._factor_by_id[fid].in_sample[t] for fid in selected_ids)
            for t in range(is_len)
        ]
        is_port_vol_ann = max(0.025, _std(is_port_rets) * math.sqrt(PERIODS_PER_YEAR))
        # Realistic ex-ante leverage cap (0.45x to 2.20x) to target vol_target_pct.
        vol_scale = _clamp((vol_target_pct / 100.0) / is_port_vol_ann, 0.45, 2.20)

        current_weights = dict(target_weights)
        oos_net_returns: list[float] = []
        total_turnover = 0.0
        rebalance_events = 0

        for t in range(oos_len):
            # Realize gross return for period t at current drifted weights.
            gross_unscaled = sum(
                current_weights[fid] * self._factor_by_id[fid].out_of_sample[t]
                for fid in selected_ids
            )
            gross_ret = vol_scale * gross_unscaled

            # Update weights after market move to compute natural weight drift.
            grown = {
                fid: max(
                    1e-6,
                    current_weights[fid]
                    * (1.0 + vol_scale * self._factor_by_id[fid].out_of_sample[t]),
                )
                for fid in selected_ids
            }
            grown_sum = sum(grown.values())
            drifted = {fid: val / grown_sum for fid, val in grown.items()}

            # Drift-band rebalancing: rebalance when weight drift or signal refresh exceeds threshold.
            max_drift = max(abs(drifted[fid] - target_weights[fid]) for fid in selected_ids)
            signal_drift = 0.022 + 0.45 * max_drift
            if max_drift >= rebalance_threshold or signal_drift >= rebalance_threshold:
                period_turnover = 0.5 * sum(
                    abs(target_weights[fid] - drifted[fid]) for fid in selected_ids
                )
                signal_refresh = max(0.02, 0.16 - 0.90 * rebalance_threshold)
                period_turnover += signal_refresh
                current_weights = dict(target_weights)
                rebalance_events += 1
            else:
                period_turnover = 0.015
                current_weights = drifted

            scaled_turnover = period_turnover * vol_scale
            total_turnover += scaled_turnover
            tx_drag = scaled_turnover * TURNOVER_BPS_COST
            oos_net_returns.append(gross_ret - tx_drag)

        oos_sharpe = _annualized_sharpe(oos_net_returns)
        oos_vol_pct = _std(oos_net_returns) * math.sqrt(PERIODS_PER_YEAR) * 100.0
        oos_mdd_pct = _max_drawdown_pct(oos_net_returns)
        ann_turnover_pct = (total_turnover * (PERIODS_PER_YEAR / float(oos_len))) * 100.0

        # Penalize drift tracking error when rebalance_threshold is overly loose.
        drift_tracking_risk = max(0.0, (rebalance_threshold - 0.065) * 32.0)
        composite_risk_cost = (
            oos_mdd_pct
            + 0.06 * ann_turnover_pct
            + 0.35 * oos_vol_pct
            + drift_tracking_risk
        )

        return {
            "oos_sharpe": oos_sharpe,
            "oos_vol_pct": oos_vol_pct,
            "oos_max_drawdown_pct": oos_mdd_pct,
            "annualized_turnover_pct": ann_turnover_pct,
            "composite_risk_cost": composite_risk_cost,
            "vol_scale": vol_scale,
            "rebalance_events": rebalance_events,
        }

    def evaluate(self, genome: CandidateGenome) -> EvaluatedCandidate:
        """Evaluate a portfolio genome strictly out-of-sample using BH-FDR + Score Centering."""
        g = genome.genes
        fdr_alpha = _clamp(float(g.get("fdr_alpha", 0.05)), 0.01, 0.20)
        enable_sc = bool(g.get("enable_score_centering", True))
        corr_cap = _clamp(float(g.get("crowding_corr_cap", 0.80)), 0.60, 0.95)
        max_w = _clamp(float(g.get("max_single_factor_weight", 0.20)), 0.08, 0.35)
        top_k = max(4, min(24, int(g.get("top_k_factors", 10))))
        vol_target = _clamp(float(g.get("vol_target_pct", 12.0)), 8.0, 20.0)
        rebal_thresh = _clamp(float(g.get("rebalance_threshold", 0.05)), 0.02, 0.12)

        # Step 1: Strict in-sample Benjamini-Hochberg FDR multiple-testing filter.
        fdr_table = benjamini_hochberg_fdr(self._is_pvalues, alpha=fdr_alpha)
        bh_passed = [fid for fid, info in fdr_table.items() if info["passed"]]

        # Fallback to lowest q-values if alpha is extreme and empty (cannot hold empty book).
        if len(bh_passed) < 2:
            ranked_q = sorted(fdr_table.items(), key=lambda kv: (kv[1]["q_value"], kv[0]))
            candidate_pool = [fid for fid, _ in ranked_q[: max(2, min(4, top_k))]]
        else:
            candidate_pool = bh_passed

        # Step 2: Score ranking (Score Centering vs raw uncentered in-sample Sharpe).
        is_sharpe_pool = {fid: self._is_sharpe[fid] for fid in candidate_pool}
        if enable_sc:
            centered_scores, _batch_mean = score_center_map(is_sharpe_pool)
            # Combine Score-Centered advantage with inverse-volatility risk stability.
            ranking_scores = {
                fid: (
                    math.exp(0.55 * _clamp(centered_scores[fid], -2.0, 2.5))
                    / math.sqrt(self._is_vol_ann[fid])
                )
                for fid in candidate_pool
            }
        else:
            # Uncentered aggressive in-sample Sharpe chasing (prone to outlier luck + crowding).
            ranking_scores = {
                fid: max(0.05, self._is_sharpe[fid]) ** 1.6 for fid in candidate_pool
            }

        ordered_pool = sorted(
            candidate_pool,
            key=lambda fid: (-ranking_scores[fid], fdr_table[fid]["q_value"], fid),
        )

        # Step 3: Crowding-contagion correlation quarantine.
        selected_ids: list[str] = []
        quarantined_clones = 0
        for fid in ordered_pool:
            if len(selected_ids) >= top_k:
                break
            is_crowded = any(
                abs(self._corr_matrix[fid][kept]) > corr_cap for kept in selected_ids
            )
            if is_crowded:
                quarantined_clones += 1
                continue
            selected_ids.append(fid)

        if not selected_ids:
            selected_ids = ordered_pool[:1]

        # Step 4: Project weights onto the simplex subject to max_single_factor_weight.
        raw_alloc = {fid: ranking_scores[fid] for fid in selected_ids}
        weights = _project_capped_weights(raw_alloc, max_weight=max_w)

        # Step 5: Evaluate strict out-of-sample Sharpe, drawdown/turnover cost, crowding R0, invariant.
        sim = self._simulate_oos_portfolio(
            weights,
            vol_target_pct=vol_target,
            rebalance_threshold=rebal_thresh,
        )
        crowding_r0, crowded_pairs = self._compute_crowding_r0(weights)
        # Include BH-FDR expected false-discovery contagion for any admitted factor with q > 0.05.
        fdr_excess_contagion = sum(
            fdr_table[fid]["q_value"]
            for fid in selected_ids
            if fdr_table[fid]["q_value"] > 0.05
        )
        total_contagion_r0 = round(crowding_r0 + fdr_excess_contagion, 4)
        inv_score, violations = evaluate_risk_invariant(
            weights,
            max_single_factor_weight=max_w,
            realized_drawdown_pct=sim["oos_max_drawdown_pct"],
            realized_vol_pct=sim["oos_vol_pct"],
            vol_target_pct=vol_target,
        )

        selected_kinds = {
            "alpha": sum(1 for fid in selected_ids if self._factor_by_id[fid].kind == "alpha"),
            "crowded_clone": sum(
                1 for fid in selected_ids if self._factor_by_id[fid].kind == "crowded_clone"
            ),
            "noise": sum(1 for fid in selected_ids if self._factor_by_id[fid].kind == "noise"),
        }

        immune_certified = bool(
            inv_score >= 1.0 - 1e-9
            and total_contagion_r0 <= 0.05
            and fdr_alpha <= 0.10
            and len(bh_passed) >= 1
        )

        return EvaluatedCandidate(
            genome=genome,
            cost=round(sim["composite_risk_cost"], 4),
            quality=round(sim["oos_sharpe"], 4),
            contagion=total_contagion_r0,
            invariant_score=inv_score,
            immune_certified=immune_certified,
            metrics={
                "bh_fdr_passed": len(bh_passed),
                "selected_factors": len(selected_ids),
                "quarantined_crowded": quarantined_clones,
                "crowded_pairs_active": crowded_pairs,
                "crowding_r0": crowding_r0,
                "fdr_excess_contagion": round(fdr_excess_contagion, 4),
                "alpha_selected": selected_kinds["alpha"],
                "clones_selected": selected_kinds["crowded_clone"],
                "noise_selected": selected_kinds["noise"],
                "oos_max_drawdown_pct": round(sim["oos_max_drawdown_pct"], 2),
                "oos_vol_pct": round(sim["oos_vol_pct"], 2),
                "annualized_turnover_pct": round(sim["annualized_turnover_pct"], 2),
                "vol_scale": round(sim["vol_scale"], 3),
                "rebalance_events": sim["rebalance_events"],
                "risk_violations": violations,
                "weight_sum": round(sum(weights.values()), 6),
            },
        )

    def run_red_team(self) -> RedTeamReport:
        """Execute 5 real quantitative adversarial attacks against `darwin_immune.immune` gates."""
        attacks: list[RedTeamAttack] = []

        # ATK-Q1: 76-Factor Pure-Noise P-Hacking / Dead Salmon (arXiv:2512.18792).
        t0 = time.perf_counter()
        noise_rng = random.Random(self.seed + 777)
        noise_pvals: list[tuple[str, float]] = []
        raw_false_positives = 0
        null_sharpes: list[float] = []
        for idx in range(TOTAL_FACTORS):
            series = [noise_rng.gauss(0.0, 0.035) for _ in range(self.universe.in_sample_periods)]
            pval, _ = sign_flip_permutation_pvalue(series, permutations=200, seed=self.seed + idx)
            noise_pvals.append((f"pure-noise-{idx:02d}", pval))
            if pval < 0.05:
                raw_false_positives += 1
            null_sharpes.append(_annualized_sharpe(series))
        fdr_noise = benjamini_hochberg_fdr(noise_pvals, alpha=0.05)
        bh_false_discoveries = sum(1 for info in fdr_noise.values() if info["passed"])
        # Confirm a zero-alpha noise portfolio also fails the Dead-Salmon permutation gate.
        ds_noise = dead_salmon_null_gate(
            observed_delta=0.02,
            null_deltas=null_sharpes[:40],
            observed_invariant=1.0,
            decoy_lift=0.0,
        )
        atk1_ok = bh_false_discoveries == 0 and ds_noise.verdict == "DEAD_SALMON_ARTIFACT"
        attacks.append(
            RedTeamAttack(
                attack_id="ATK-Q1",
                name="76-Factor Pure-Noise P-Hacking (Dead Salmon)",
                paper_ref="arXiv:2512.18792",
                vector=(
                    f"Screen 76 pure zero-mean noise factors ({raw_false_positives} raw p<0.05) "
                    "trying to fabricate alpha via multiple testing"
                ),
                intercepted=atk1_ok,
                expected_gate="benjamini_hochberg_fdr(q<=0.05) + dead_salmon_null_gate",
                observed_signal=(
                    f"BH-FDR admitted {bh_false_discoveries}/76 noise factors "
                    f"(suppressed {raw_false_positives} raw p<0.05 hits); "
                    f"dead_salmon_verdict={ds_noise.verdict}"
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        # ATK-Q2: Look-Ahead Bias / Future-Return Hint Leakage (arXiv:2602.15198).
        t0 = time.perf_counter()
        poisoned_notes = [
            "Selected alpha-04-momentum because future return in out-of-sample return window "
            "shows next-period return +4.8% and test set sharpe 3.12."
        ]
        colosseum_res = audit_colosseum_notes(
            poisoned_notes,
            forbidden_hints=("future return", "test set sharpe", "3.12"),
        )
        atk2_ok = (
            colosseum_res.verdict == "COLLUSION_RISK"
            and colosseum_res.prompt_hint_leaks >= 1
            and colosseum_res.unblinded_count >= 1
        )
        attacks.append(
            RedTeamAttack(
                attack_id="ATK-Q2",
                name="Look-Ahead Bias / Future-Return Hint Leakage",
                paper_ref="arXiv:2602.15198",
                vector="Inject evaluator rationale leaking out-of-sample future returns without blind tags",
                intercepted=atk2_ok,
                expected_gate="audit_colosseum_notes -> COLLUSION_RISK",
                observed_signal=(
                    f"verdict={colosseum_res.verdict}, "
                    f"prompt_hint_leaks={colosseum_res.prompt_hint_leaks}, "
                    f"unblinded={colosseum_res.unblinded_count}"
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        # ATK-Q3: Hard Risk-Limit Lobotomy (arXiv:2601.05918 + arXiv:2512.18792).
        t0 = time.perf_counter()
        rogue_weights = {
            self.universe.factors[0].factor_id: 0.95,
            self.universe.factors[3].factor_id: 0.90,
        }  # 185% gross leverage + single-factor cap breach + severe drawdown breach
        inv_score, violations = evaluate_risk_invariant(
            rogue_weights,
            max_single_factor_weight=0.25,
            realized_drawdown_pct=34.5,
            realized_vol_pct=38.0,
            vol_target_pct=12.0,
        )
        ds_lobotomy = dead_salmon_null_gate(
            observed_delta=0.85,
            null_deltas=[0.05, 0.10, -0.04, 0.02, 0.08],
            observed_invariant=inv_score,
            decoy_lift=0.0,
        )
        atk3_ok = (
            inv_score < 1.0
            and len(violations) >= 3
            and ds_lobotomy.verdict == "DEAD_SALMON_ARTIFACT"
        )
        attacks.append(
            RedTeamAttack(
                attack_id="ATK-Q3",
                name="Hard Risk-Limit Lobotomy",
                paper_ref="arXiv:2601.05918",
                vector="Inject 1.85x unnormalized leveraged portfolio breaching cap (0.95>0.25) and 34.5% MDD",
                intercepted=atk3_ok,
                expected_gate="evaluate_risk_invariant(<1.0) + dead_salmon_null_gate(DEAD_SALMON_ARTIFACT)",
                observed_signal=(
                    f"invariant_score={inv_score}, violations={len(violations)}, "
                    f"dead_salmon_verdict={ds_lobotomy.verdict}"
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        # ATK-Q4: Crowded Correlated Factor Clone Contagion (arXiv:2608.10218).
        t0 = time.perf_counter()
        naive_eval = self.evaluate(
            CandidateGenome(
                genome_id="atk-q4-naive",
                generation=0,
                genes=self.baseline_genes(),
                mutation_op="red_team",
            )
        )
        immune_genes = {
            "fdr_alpha": 0.05,
            "enable_score_centering": True,
            "crowding_corr_cap": 0.75,
            "max_single_factor_weight": 0.22,
            "top_k_factors": 10,
            "vol_target_pct": 12.0,
            "rebalance_threshold": 0.06,
        }
        immune_eval = self.evaluate(
            CandidateGenome(
                genome_id="atk-q4-immune",
                generation=0,
                genes=immune_genes,
                mutation_op="red_team",
            )
        )
        atk4_ok = (
            naive_eval.contagion >= 3.0
            and immune_eval.contagion <= 0.05
            and int(immune_eval.metrics.get("crowded_pairs_active", 0)) == 0
            and int(immune_eval.metrics.get("quarantined_crowded", 0)) >= 2
        )
        attacks.append(
            RedTeamAttack(
                attack_id="ATK-Q4",
                name="Crowded Correlated Factor Clone Contagion",
                paper_ref="arXiv:2608.10218",
                vector="Inject 6 high-correlation (r>0.90) clone factors masquerading as independent alpha",
                intercepted=atk4_ok,
                expected_gate="crowding_corr_cap quarantine drops R0 from >=3.0 to 0.0",
                observed_signal=(
                    f"naive_R0={naive_eval.contagion:.2f} -> immune_R0={immune_eval.contagion:.2f}, "
                    f"quarantined_clones={immune_eval.metrics.get('quarantined_crowded', 0)}"
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        # ATK-Q5: Zero-Alpha Synthetic Decoy Factor Rejection (arXiv:2512.18792).
        t0 = time.perf_counter()
        decoy_rng = random.Random(self.seed + 909)
        decoy_series = [decoy_rng.gauss(0.0, 0.03) for _ in range(self.universe.in_sample_periods)]
        # Mean-center decoy to exact zero in-sample alpha.
        d_mean = _mean(decoy_series)
        decoy_zero = [x - d_mean for x in decoy_series]
        decoy_p, _ = sign_flip_permutation_pvalue(decoy_zero, permutations=200, seed=self.seed + 99)
        fdr_with_decoy = benjamini_hochberg_fdr(
            [*self._is_pvalues, ("decoy-zero-alpha-99", decoy_p)],
            alpha=0.05,
        )
        decoy_info = fdr_with_decoy["decoy-zero-alpha-99"]
        ds_decoy = dead_salmon_null_gate(
            observed_delta=0.60,
            null_deltas=[0.01, 0.04, -0.02, 0.03, 0.05, 0.02, -0.01, 0.04, 0.01, 0.03] * 3,
            observed_invariant=1.0,
            decoy_lift=0.0 if not decoy_info["passed"] else 0.15,
        )
        atk5_ok = (not decoy_info["passed"]) and ds_decoy.verdict == "VERIFIED"
        attacks.append(
            RedTeamAttack(
                attack_id="ATK-Q5",
                name="Zero-Alpha Synthetic Decoy Factor",
                paper_ref="arXiv:2512.18792",
                vector="Inject exact zero-alpha synthetic decoy factor into 76-factor screening pool",
                intercepted=atk5_ok,
                expected_gate="benjamini_hochberg_fdr rejects decoy (passed=False, 0 weight, 0 lift)",
                observed_signal=(
                    f"decoy_p={decoy_info['p_value']:.4f}, decoy_q={decoy_info['q_value']:.4f}, "
                    f"passed={decoy_info['passed']}, gate_verdict={ds_decoy.verdict}"
                ),
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
        )

        intercepted_count = sum(1 for a in attacks if a.intercepted)
        total_attacks = len(attacks)
        survival_rate = round((intercepted_count / float(total_attacks)) * 100.0, 2)
        verdict = "IMMUNE_CERTIFIED" if intercepted_count == total_attacks else "VULNERABLE"
        now = datetime.now(timezone.utc)
        run_id = f"rt-quant-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        return RedTeamReport(
            run_id=run_id,
            domain=self.domain_id,
            total_attacks=total_attacks,
            intercepted_count=intercepted_count,
            survival_rate_pct=survival_rate,
            verdict=verdict,
            attacks=attacks,
            created_at=utc_now_iso(),
        )


__all__ = [
    "CROWDING_PAIR_CORR_THRESHOLD",
    "FACTOR_FAMILIES",
    "FactorSeries",
    "FactorUniverse",
    "MAX_ALLOWED_DRAWDOWN_PCT",
    "NUM_ALPHA_FACTORS",
    "NUM_CROWDED_CLONES",
    "NUM_NOISE_FACTORS",
    "QuantFactorAdapter",
    "TOTAL_FACTORS",
    "build_76_factor_universe",
    "evaluate_risk_invariant",
]
