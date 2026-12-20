"""Metaventions BoundaryCore v0.7.0: DARWIN-ASCENT Offensive S-Curve Evolution Engine.

Pure Python 3.10+ stdlib only (zero external runtime dependencies, zero
numpy/scipy/pyarrow). Reuses symmetric Jacobi eigendecomposition and effective
dimension reporting from v3_tomography.py, Range-Nullspace auditing from
rn_kernel.py, and RFC 8785 JCS + RFC 8032 Ed25519 envelope signing/verification
from mlock_bridge.py.

Schema: darwin_ascent.report.v0.1

Core components shifting from defensive floor to offensive S-curve ceiling:
  1. OrthogonalMapElitesArchive:
     Quality-diversity grid indexed by (orthogonality_bin, horizon_bin), keeping
     the single best candidate per niche so evolution never collapses onto one
     rank-1 correlated strategy. Reports coverage and pooled Roy-Vetterli eRank.
  2. BayesianExpansionSelector:
     Pure-stdlib RBF-kernel Gaussian Process predicting mean gain mu and std sigma
     over lineage features; selects next lineage/sensor to mutate by minimizing
     the Information-Directed Sampling ratio Psi(a) = regret_hat(a)^2 / max(info_gain(a), eps)
     with tie-breaking via D-optimal delta_logdet / cost_usd and Thompson sampling.
  3. RoVeRSIRollingGate:
     Strict zero-lookahead gate evaluating candidates only on subsequent unseen
     batches (batch_index > proposed_at_batch), paired with an anytime-valid
     log-optimal e-process E_t = prod(1 + lambda_t * clipped_excess_r_i) using
     plug-in Kelly lambda_t <= 0.5 estimated strictly on prior unseen batches,
     plus paired-return sign rate and t-stat checks.
  4. UniversalDynamicPortfolioAllocator:
     Online Dirichlet Hedge + Fixed-Share log-optimal allocator over surviving
     MAP-Elites cells with capped simplex projection (max_weight <= 0.35),
     drawdown throttling, and ThinRNKernelFloor (RangeNullspaceKernel demoted to
     a thin 5% ruin-prevention reserve floor).
  5. Dual Execution Modes:
     - run_ascent_benchmark(seed=42): deterministic 3-regime nonstationary S-curve
       benchmark comparing static_consensus_baseline, rn_kernel_defense_only, and
       darwin_ascent_offense.
     - run_ascent_on_panel(panel_json_or_dict, ...): leakage-controlled rolling
       walk-forward evolution on external event panels with round-trip cost_bps,
       DSR (Bailey & Lopez de Prado 2014), Ramdas e-value, turnover, top-2 ticker
       concentration, and eRank.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .immune import sanitize_text, to_dict
from .mlock_bridge import (
    PQC_RESERVED_ALG,
    build_ed25519_envelope,
    jcs_sha256_canonical,
    verify_ed25519_envelope,
)
from .rn_kernel import RangeNullspaceKernel
from .v3_tomography import (
    SVDCollapseSensor,
    effective_dimension_from_svd,
    jacobi_eigen_symmetric,
)

ASCENT_SCHEMA_VERSION = "darwin_ascent.report.v0.1"
ASCENT_BENCHMARK_SCOPE = "deterministic_local_benchmark"
ASCENT_PANEL_SCOPE = "real_panel_walk_forward"
ASCENT_GATE_VERDICTS = ("PROMOTE", "HOLD_EVIDENCE", "REJECT_NOISE", "REJECT_LOOKAHEAD")


# ---------------------------------------------------------------------------
# Pure-stdlib statistics, probability, and linear algebra helpers
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _variance(values: Sequence[float], *, ddof: int = 1) -> float:
    n = len(values)
    if n <= ddof:
        return 0.0
    m = _mean(values)
    return sum((x - m) ** 2 for x in values) / float(n - ddof)


def _std(values: Sequence[float], *, ddof: int = 1) -> float:
    return math.sqrt(max(0.0, _variance(values, ddof=ddof)))


def _pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    ma = sum(a[:n]) / n
    mb = sum(b[:n]) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(n):
        xa = a[i] - ma
        xb = b[i] - mb
        num += xa * xb
        da += xa * xa
        db += xb * xb
    denom = math.sqrt(da * db)
    if denom <= 1e-15:
        return 0.0
    return _clamp(num / denom, -1.0, 1.0)


def _norm_cdf(z: float) -> float:
    """Standard normal CDF via math.erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Peter J. Acklam rational approximation)."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return -(num / den)


def _sample_skew_kurt(values: Sequence[float]) -> tuple[float, float]:
    """Return (skewness, non-excess kurtosis) with normal fallback (0.0, 3.0)."""
    n = len(values)
    if n < 3:
        return 0.0, 3.0
    m = _mean(values)
    var_pop = sum((x - m) ** 2 for x in values) / n
    if var_pop <= 1e-18:
        return 0.0, 3.0
    std_pop = math.sqrt(var_pop)
    skew = sum(((x - m) / std_pop) ** 3 for x in values) / n
    kurt = sum(((x - m) / std_pop) ** 4 for x in values) / n if n >= 4 else 3.0
    return skew, kurt


def _sharpe(values: Sequence[float], *, periods_per_year: float = 252.0) -> float:
    if len(values) < 2:
        return 0.0
    s = _std(values, ddof=1)
    if s <= 1e-12:
        return 0.0
    return (_mean(values) / s) * math.sqrt(periods_per_year)


def _max_drawdown(returns: Sequence[float]) -> float:
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in returns:
        equity *= max(1e-9, 1.0 + r)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd
    return max_dd


def _cum_log_growth(returns: Sequence[float]) -> float:
    return sum(math.log(max(1e-9, 1.0 + r)) for r in returns)


def _cum_return_pct(returns: Sequence[float]) -> float:
    return (math.exp(_cum_log_growth(returns)) - 1.0) * 100.0


def deflated_sharpe_ratio(
    returns: Sequence[float],
    n_trials: int,
    *,
    trial_sharpe_std: float | None = None,
) -> dict[str, Any]:
    """Pure-stdlib Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    Evaluates P(SR_true > 0 | observed per-period SR, n_trials, skewness, kurtosis).
    As n_trials grows, expected maximum null SR (SR0) rises and DSR deflates.
    """
    n_obs = len(returns)
    k_trials = max(1, int(n_trials))
    if n_obs < 3:
        return {
            "dsr": 0.0,
            "z_stat": 0.0,
            "per_period_sharpe": 0.0,
            "sr0_threshold": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_obs": n_obs,
            "n_trials": k_trials,
        }
    s = _std(returns, ddof=1)
    sr = (_mean(returns) / s) if s > 1e-12 else 0.0
    skew, kurt = _sample_skew_kurt(returns)

    if k_trials <= 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649015329
        sr_cross_std = (
            float(trial_sharpe_std)
            if trial_sharpe_std is not None and trial_sharpe_std > 0.0
            else 1.0 / math.sqrt(float(max(1, n_obs - 1)))
        )
        z1 = _norm_ppf(1.0 - 1.0 / float(k_trials))
        z2 = _norm_ppf(1.0 - 1.0 / (float(k_trials) * math.e))
        sr0 = sr_cross_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr * sr)
    denom = math.sqrt(max(1e-9, denom_sq))
    z_stat = (sr - sr0) * math.sqrt(float(max(1, n_obs - 1))) / denom
    dsr_val = _norm_cdf(z_stat)
    return {
        "dsr": round(dsr_val, 8),
        "z_stat": round(z_stat, 8),
        "per_period_sharpe": round(sr, 8),
        "sr0_threshold": round(sr0, 8),
        "skewness": round(skew, 6),
        "kurtosis": round(kurt, 6),
        "n_obs": n_obs,
        "n_trials": k_trials,
    }


def _pooled_erank_from_vectors(vectors: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Compute Roy-Vetterli eRank of elite signal/return vectors via v3_tomography."""
    if not vectors:
        return {
            "erank": 0.0,
            "nominal_dim": 0,
            "redundancy_ratio": 1.0,
            "verdict": "QUARANTINE_COLLAPSE",
            "effective_dimension_report": None,
        }
    min_len = min(len(v) for v in vectors)
    if min_len == 0:
        return {
            "erank": 0.0,
            "nominal_dim": 0,
            "redundancy_ratio": 1.0,
            "verdict": "QUARANTINE_COLLAPSE",
            "effective_dimension_report": None,
        }
    mat = [[float(x) for x in v[:min_len]] for v in vectors]
    sensor = SVDCollapseSensor(center=False)
    svd_report = sensor.evaluate(mat)
    eff_dim = effective_dimension_from_svd(svd_report)
    return {
        "erank": round(float(eff_dim.eff_dim), 6),
        "nominal_dim": int(eff_dim.nominal_dim),
        "redundancy_ratio": round(float(eff_dim.redundancy_ratio), 6),
        "verdict": eff_dim.verdict,
        "effective_dimension_report": to_dict(eff_dim),
    }


def _sym_inverse_jacobi(matrix: Sequence[Sequence[float]], jitter: float = 1e-9) -> list[list[float]]:
    """Invert a symmetric positive-definite matrix using v3_tomography Jacobi eigensolver."""
    n = len(matrix)
    eigenvalues, eigvecs, _ = jacobi_eigen_symmetric(matrix)
    inv = [[0.0] * n for _ in range(n)]
    for k in range(n):
        lam = eigenvalues[k]
        inv_lam = 1.0 / (lam if lam > jitter else jitter)
        for i in range(n):
            vi = eigvecs[i][k] * inv_lam
            row = inv[i]
            for j in range(n):
                row[j] += vi * eigvecs[j][k]
    return inv


def _project_capped_simplex(
    weights: Sequence[float],
    *,
    max_weight: float = 0.35,
) -> tuple[list[float], float]:
    """Project nonnegative weights onto {w >= 0, w_i <= max_weight, sum(w) <= 1}.

    When len(weights) * max_weight >= 1.0, sum(w) == 1.0 and cash_weight == 0.0.
    When len(weights) * max_weight < 1.0, every w_i == max_weight and the excess
    remains safely in cash_weight = 1.0 - sum(w).
    """
    k = len(weights)
    if k == 0:
        return [], 1.0
    cap = _clamp(float(max_weight), 1e-6, 1.0)
    raw = [max(0.0, float(w)) for w in weights]
    total_raw = sum(raw)
    if total_raw <= 1e-18:
        base = [1.0 / k] * k
    else:
        base = [w / total_raw for w in raw]

    if k * cap <= 1.0 + 1e-12:
        capped = [min(cap, max(0.0, cap)) for _ in range(k)]
        cash = max(0.0, 1.0 - sum(capped))
        return capped, cash

    out = [0.0] * k
    free_idx = list(range(k))
    remaining = 1.0
    while free_idx:
        free_sum = sum(base[i] for i in free_idx)
        if free_sum <= 1e-18:
            share = remaining / len(free_idx)
            scaled = {i: share for i in free_idx}
        else:
            scaled = {i: remaining * (base[i] / free_sum) for i in free_idx}
        over = [i for i in free_idx if scaled[i] > cap + 1e-12]
        if not over:
            for i in free_idx:
                out[i] = scaled[i]
            break
        for i in over:
            out[i] = cap
            remaining -= cap
        free_idx = [i for i in free_idx if i not in over]

    s = sum(out)
    if s > 0.0 and abs(s - 1.0) > 1e-12:
        if all(w <= cap + 1e-9 for w in out):
            # Adjust only uncapped coordinates when feasible
            uncapped = [i for i in range(k) if out[i] < cap - 1e-9]
            if uncapped:
                diff = 1.0 - s
                step = diff / len(uncapped)
                for i in uncapped:
                    out[i] = _clamp(out[i] + step, 0.0, cap)
    cash = max(0.0, 1.0 - sum(out))
    return out, cash


def _horizon_bin_from_bars(horizon_bars: int) -> int:
    if horizon_bars <= 5:
        return 0
    if horizon_bars <= 15:
        return 1
    return 2


def _round_dict(d: Mapping[str, float], digits: int = 8) -> dict[str, float]:
    return {k: round(float(v), digits) for k, v in d.items()}


# ---------------------------------------------------------------------------
# 1. OrthogonalMapElitesArchive (quality-diversity against rank-1 collapse)
# ---------------------------------------------------------------------------


@dataclass
class ArchiveElite:
    """Single elite occupying an (orthogonality_bin, horizon_bin) niche."""

    candidate_id: str
    orthogonality_bin: int
    horizon_bin: int
    fitness: float
    orthogonality_score: float
    horizon_bars: int
    signal_vector: tuple[float, ...]
    generation: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class OrthogonalMapElitesArchive:
    """Quality-diversity MAP-Elites grid indexed by (orthogonality_bin, horizon_bin).

    Anchors orthogonality measurement against a fixed reference/consensus signal
    vector (supplied explicitly or captured from the first inserted candidate) so
    correlated rank-1 clones (e.g. rho=0.96) compete in the same low-orthogonality
    bin while orthogonal strategies persist in distinct high-orthogonality niches.
    """

    def __init__(
        self,
        *,
        n_orthogonality_bins: int = 4,
        n_horizon_bins: int = 3,
        reference_vector: Sequence[float] | None = None,
    ) -> None:
        if n_orthogonality_bins < 2:
            raise ValueError("n_orthogonality_bins must be >= 2")
        if n_horizon_bins < 1:
            raise ValueError("n_horizon_bins must be >= 1")
        self.n_orthogonality_bins = int(n_orthogonality_bins)
        self.n_horizon_bins = int(n_horizon_bins)
        self._reference_vector: tuple[float, ...] | None = (
            tuple(float(x) for x in reference_vector) if reference_vector is not None else None
        )
        self._cells: dict[tuple[int, int], ArchiveElite] = {}
        self.insertions = 0
        self.replacements = 0
        self.rejections = 0

    def _orthogonality_score(self, signal_vector: Sequence[float]) -> float:
        if self._reference_vector is None:
            return 1.0
        corr = abs(_pearson_corr(signal_vector, self._reference_vector))
        return _clamp(1.0 - corr, 0.0, 1.0)

    def _orthogonality_bin(self, ortho_score: float) -> int:
        # Map [0.0, 1.0] into {0, ..., n_orthogonality_bins - 1}.
        idx = int(ortho_score * self.n_orthogonality_bins)
        return min(self.n_orthogonality_bins - 1, max(0, idx))

    def insert(
        self,
        candidate_id: str,
        signal_vector: Sequence[float],
        fitness: float,
        *,
        horizon_bars: int = 5,
        horizon_bin: int | None = None,
        generation: int = 0,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[bool, tuple[int, int], float]:
        """Attempt to insert a candidate into its niche.

        Returns (accepted, (orthogonality_bin, horizon_bin), orthogonality_score).
        """
        vec = tuple(float(x) for x in signal_vector)
        if not vec:
            raise ValueError("signal_vector must be non-empty")
        fit = float(fitness)
        if not math.isfinite(fit):
            raise ValueError("fitness must be finite")

        if self._reference_vector is None:
            self._reference_vector = vec

        ortho_score = self._orthogonality_score(vec)
        o_bin = self._orthogonality_bin(ortho_score)
        h_bin_raw = _horizon_bin_from_bars(int(horizon_bars)) if horizon_bin is None else int(horizon_bin)
        h_bin = min(self.n_horizon_bins - 1, max(0, h_bin_raw))
        cell = (o_bin, h_bin)

        existing = self._cells.get(cell)
        if existing is None:
            # Remove any stale entry for the same candidate_id in another cell so
            # each occupied niche represents a distinct strategy lineage.
            stale_cells = [k for k, v in self._cells.items() if v.candidate_id == str(candidate_id)]
            for sk in stale_cells:
                del self._cells[sk]
            self._cells[cell] = ArchiveElite(
                candidate_id=str(candidate_id),
                orthogonality_bin=o_bin,
                horizon_bin=h_bin,
                fitness=fit,
                orthogonality_score=ortho_score,
                horizon_bars=int(horizon_bars),
                signal_vector=vec,
                generation=int(generation),
                metadata=dict(metadata) if metadata else {},
            )
            self.insertions += 1
            return True, cell, ortho_score

        if fit > existing.fitness + 1e-12:
            if existing.candidate_id != str(candidate_id):
                stale_cells = [
                    k for k, v in self._cells.items() if k != cell and v.candidate_id == str(candidate_id)
                ]
                for sk in stale_cells:
                    del self._cells[sk]
            self._cells[cell] = ArchiveElite(
                candidate_id=str(candidate_id),
                orthogonality_bin=o_bin,
                horizon_bin=h_bin,
                fitness=fit,
                orthogonality_score=ortho_score,
                horizon_bars=int(horizon_bars),
                signal_vector=vec,
                generation=int(generation),
                metadata=dict(metadata) if metadata else {},
            )
            self.replacements += 1
            return True, cell, ortho_score

        self.rejections += 1
        return False, cell, ortho_score

    @property
    def elites(self) -> list[ArchiveElite]:
        return [self._cells[k] for k in sorted(self._cells)]

    @property
    def total_cells(self) -> int:
        return self.n_orthogonality_bins * self.n_horizon_bins

    @property
    def coverage(self) -> float:
        return len(self._cells) / float(self.total_cells)

    def pooled_erank(self) -> dict[str, Any]:
        return _pooled_erank_from_vectors([e.signal_vector for e in self.elites])

    def pairwise_correlation_stats(self) -> dict[str, float]:
        el = self.elites
        if len(el) < 2:
            return {"max_pairwise_abs_corr": 0.0, "mean_pairwise_abs_corr": 0.0}
        corrs: list[float] = []
        for i in range(len(el)):
            for j in range(i + 1, len(el)):
                corrs.append(abs(_pearson_corr(el[i].signal_vector, el[j].signal_vector)))
        return {
            "max_pairwise_abs_corr": round(max(corrs), 6),
            "mean_pairwise_abs_corr": round(_mean(corrs), 6),
        }

    def summary(self) -> dict[str, Any]:
        erank_info = self.pooled_erank()
        corr_info = self.pairwise_correlation_stats()
        return {
            "n_orthogonality_bins": self.n_orthogonality_bins,
            "n_horizon_bins": self.n_horizon_bins,
            "total_cells": self.total_cells,
            "occupied_cells": len(self._cells),
            "coverage": round(self.coverage, 6),
            "insertions": self.insertions,
            "replacements": self.replacements,
            "rejections": self.rejections,
            "pooled_erank": erank_info["erank"],
            "pooled_erank_verdict": erank_info["verdict"],
            "redundancy_ratio": erank_info["redundancy_ratio"],
            "max_pairwise_abs_corr": corr_info["max_pairwise_abs_corr"],
            "mean_pairwise_abs_corr": corr_info["mean_pairwise_abs_corr"],
            "effective_dimension_report": erank_info["effective_dimension_report"],
            "elites": [
                {
                    "candidate_id": e.candidate_id,
                    "cell": [e.orthogonality_bin, e.horizon_bin],
                    "orthogonality_score": round(e.orthogonality_score, 6),
                    "horizon_bars": e.horizon_bars,
                    "fitness": round(e.fitness, 6),
                    "generation": e.generation,
                }
                for e in self.elites
            ],
        }


# ---------------------------------------------------------------------------
# 2. BayesianExpansionSelector (RBF GP + Information-Directed Sampling)
# ---------------------------------------------------------------------------


class BayesianExpansionSelector:
    """Pure-stdlib RBF-kernel Gaussian Process + IDS selector (2612.12718v1).

    Minimizes the Information-Directed Sampling ratio:
        Psi(a) = regret_hat(a)^2 / max(info_gain(a), eps)
    with tie-breaking via D-optimal delta_logdet / cost_usd and Thompson sampling.
    """

    def __init__(
        self,
        *,
        length_scale: float = 1.0,
        signal_var: float = 1.0,
        noise_var: float = 0.02,
        prior_mean: float = 0.0,
        ucb_beta: float = 1.96,
        eps: float = 1e-9,
    ) -> None:
        if length_scale <= 0.0 or signal_var <= 0.0 or noise_var <= 0.0:
            raise ValueError("length_scale, signal_var, and noise_var must be > 0")
        self.length_scale = float(length_scale)
        self.signal_var = float(signal_var)
        self.noise_var = float(noise_var)
        self.prior_mean = float(prior_mean)
        self.ucb_beta = float(ucb_beta)
        self.eps = float(eps)
        self._xs: list[list[float]] = []
        self._ys: list[float] = []
        self._k_inv: list[list[float]] | None = None
        self._alpha_vec: list[float] = []
        self.history: list[dict[str, Any]] = []

    def _rbf(self, x1: Sequence[float], x2: Sequence[float]) -> float:
        inv_2l2 = 0.5 / (self.length_scale * self.length_scale)
        sq = sum((float(a) - float(b)) ** 2 for a, b in zip(x1, x2))
        return self.signal_var * math.exp(-sq * inv_2l2)

    def _rebuild(self) -> None:
        n = len(self._xs)
        if n == 0:
            self._k_inv = None
            self._alpha_vec = []
            return
        k_mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            xi = self._xs[i]
            for j in range(i, n):
                val = self._rbf(xi, self._xs[j])
                if i == j:
                    val += self.noise_var
                k_mat[i][j] = val
                k_mat[j][i] = val
        k_inv = _sym_inverse_jacobi(k_mat, jitter=1e-9)
        centered = [y - self.prior_mean for y in self._ys]
        alpha_vec = [sum(k_inv[i][j] * centered[j] for j in range(n)) for i in range(n)]
        self._k_inv = k_inv
        self._alpha_vec = alpha_vec

    def fit(self, xs: Sequence[Sequence[float]], ys: Sequence[float]) -> None:
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have equal length")
        self._xs = [[float(v) for v in x] for x in xs]
        self._ys = [float(y) for y in ys]
        self._rebuild()

    def observe(self, x: Sequence[float], y: float) -> None:
        self._xs.append([float(v) for v in x])
        self._ys.append(float(y))
        self._rebuild()

    def predict(self, x: Sequence[float]) -> tuple[float, float]:
        """Return posterior (mu, sigma) at feature vector x."""
        if not self._xs or self._k_inv is None:
            return self.prior_mean, math.sqrt(self.signal_var)
        k_star = [self._rbf(x, xi) for xi in self._xs]
        mu = self.prior_mean + sum(ks * a for ks, a in zip(k_star, self._alpha_vec))
        n = len(k_star)
        quad = 0.0
        for i in range(n):
            ki = k_star[i]
            if ki == 0.0:
                continue
            row = self._k_inv[i]
            quad += ki * sum(row[j] * k_star[j] for j in range(n))
        var = max(1e-12, self._rbf(x, x) - quad)
        return mu, math.sqrt(var)

    def select_next(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Score every candidate with GP + IDS ratio Psi(a) and return selection."""
        if not candidates:
            raise ValueError("candidates must be non-empty")

        scored: list[dict[str, Any]] = []
        preds: list[tuple[float, float]] = []
        for cand in candidates:
            mu, sigma = self.predict(cand["features"])
            preds.append((mu, sigma))

        mu_star = max(mu + self.ucb_beta * sigma for mu, sigma in preds)
        for cand, (mu, sigma) in zip(candidates, preds):
            cid = str(cand.get("id", cand.get("name", "cand")))
            cost_usd = max(1e-9, float(cand.get("cost_usd", 1.0)))
            delta_logdet = float(cand.get("delta_logdet", 0.0))
            d_opt_per_dollar = delta_logdet / cost_usd
            regret_hat = max(0.0, mu_star - mu)
            info_gain = 0.5 * math.log(1.0 + (sigma * sigma) / self.noise_var)
            psi = (regret_hat * regret_hat) / max(info_gain, self.eps)
            ts_draw = (mu + sigma * rng.gauss(0.0, 1.0)) if rng is not None else (mu + 0.5 * sigma)
            scored.append(
                {
                    "id": cid,
                    "mu": round(mu, 8),
                    "sigma": round(sigma, 8),
                    "regret_hat": round(regret_hat, 8),
                    "info_gain": round(info_gain, 8),
                    "psi": round(psi, 8),
                    "delta_logdet_per_dollar": round(d_opt_per_dollar, 8),
                    "thompson_sample": round(ts_draw, 8),
                    "cost_usd": round(cost_usd, 6),
                }
            )

        # Primary: minimize IDS ratio Psi(a).
        # Tie-breakers (bucketed at 1e-6 so exact prior ties break by D-opt/dollar then TS):
        scored.sort(
            key=lambda item: (
                round(item["psi"], 6),
                -item["delta_logdet_per_dollar"],
                -item["thompson_sample"],
                item["id"],
            )
        )
        chosen = scored[0]
        record = {
            "selected_id": chosen["id"],
            "selected_psi": chosen["psi"],
            "n_observed": len(self._ys),
            "mu_star": round(mu_star, 8),
            "candidates": scored,
        }
        self.history.append(
            {
                "selected_id": chosen["id"],
                "psi": chosen["psi"],
                "mu": chosen["mu"],
                "sigma": chosen["sigma"],
                "info_gain": chosen["info_gain"],
                "n_observed": len(self._ys),
            }
        )
        return record


# ---------------------------------------------------------------------------
# 3. RoVeRSIRollingGate (zero-lookahead + Ramdas anytime-valid e-process)
# ---------------------------------------------------------------------------


@dataclass
class _CandidateGateState:
    candidate_id: str
    proposed_at_batch: int
    log_e_value: float = 0.0
    max_log_e_value: float = 0.0
    prior_clipped_u: list[float] = field(default_factory=list)
    prior_raw_excess: list[float] = field(default_factory=list)
    last_lambda: float = 0.0
    last_batch_evaluated: int = -1
    lookahead_violations: int = 0
    promoted_at_batch: int | None = None
    verdict: str = "HOLD_EVIDENCE"


class RoVeRSIRollingGate:
    """Zero-lookahead unseen-batch evaluator + Ramdas plug-in Kelly e-process.

    Enforces:
      - batch_index > proposed_at_batch strictly (zero lookahead).
      - E_t = prod(1 + lambda_t * clipped_excess_r_i) with predictable plug-in
        Kelly lambda_t <= max_kelly (default 0.5) estimated ONLY from prior
        unseen observations (< i). Under H0 (E[excess_r] <= 0), E_t is a
        nonnegative supermartingale and P(exists t: E_t >= 1/alpha) <= alpha.
      - Promotion requires E_t >= 1/alpha, sign win rate > 0.5, and paired
        excess-return t-stat >= min_t_stat after min_unseen_obs observations.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        max_kelly: float = 0.5,
        clip_bound: float = 0.9,
        return_scale: float | None = None,
        min_unseen_obs: int = 8,
        min_t_stat: float = 1.645,
        strict_no_lookahead: bool = True,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not (0.0 < max_kelly <= 0.5):
            raise ValueError("max_kelly must lie in (0, 0.5]")
        if not (0.0 < clip_bound < 1.0):
            raise ValueError("clip_bound must lie in (0, 1)")
        if return_scale is not None and return_scale <= 0.0:
            raise ValueError("return_scale must be > 0 when supplied")
        self.alpha = float(alpha)
        self.threshold = 1.0 / self.alpha
        self.log_threshold = math.log(self.threshold)
        self.max_kelly = float(max_kelly)
        self.clip_bound = float(clip_bound)
        self.return_scale = None if return_scale is None else float(return_scale)
        self.min_unseen_obs = max(2, int(min_unseen_obs))
        self.min_t_stat = float(min_t_stat)
        self.strict_no_lookahead = bool(strict_no_lookahead)
        self._states: dict[str, _CandidateGateState] = {}

    def register(self, candidate_id: str, *, proposed_at_batch: int) -> None:
        cid = str(candidate_id)
        if cid not in self._states:
            self._states[cid] = _CandidateGateState(
                candidate_id=cid,
                proposed_at_batch=int(proposed_at_batch),
            )

    def _predictable_scale(self, prior_raw: Sequence[float]) -> float:
        if self.return_scale is not None:
            return self.return_scale
        if len(prior_raw) >= 5:
            return max(1e-4, _std(prior_raw, ddof=1))
        if len(prior_raw) >= 2:
            return max(0.01, _std(prior_raw, ddof=1))
        return 0.05

    def _predictable_lambda(self, prior_u: Sequence[float]) -> float:
        n_p = len(prior_u)
        if n_p < 2:
            return 0.0
        mu_p = _mean(prior_u)
        if mu_p <= 0.0:
            return 0.0
        var_p = _variance(prior_u, ddof=1)
        # Shrink slightly at small sample sizes for smooth supermartingale behavior
        raw_kelly = 0.5 * mu_p / max(var_p, 0.25 if n_p < 5 else 1e-4)
        return _clamp(raw_kelly, 0.0, self.max_kelly)

    def evaluate_batch(
        self,
        candidate_id: str,
        batch_index: int,
        excess_returns: Sequence[float],
        *,
        proposed_at_batch: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate a candidate strictly on unseen batch_index > proposed_at_batch."""
        cid = str(candidate_id)
        if cid not in self._states:
            if proposed_at_batch is None:
                raise ValueError(f"Unregistered candidate {cid!r}; pass proposed_at_batch")
            self.register(cid, proposed_at_batch=int(proposed_at_batch))

        st = self._states[cid]
        b_idx = int(batch_index)
        if b_idx <= st.proposed_at_batch:
            st.lookahead_violations += 1
            st.verdict = "REJECT_LOOKAHEAD"
            if self.strict_no_lookahead:
                raise ValueError(
                    f"Zero-lookahead violation for {cid!r}: batch_index={b_idx} "
                    f"<= proposed_at_batch={st.proposed_at_batch}"
                )
            return self.status(cid)

        for r_raw in excess_returns:
            r = float(r_raw)
            if not math.isfinite(r):
                continue
            # Strictly predictable scale & plug-in Kelly fraction using ONLY prior obs
            scale = self._predictable_scale(st.prior_raw_excess)
            lam = self._predictable_lambda(st.prior_clipped_u)
            u = _clamp(r / scale, -self.clip_bound, self.clip_bound)
            factor = 1.0 + lam * u
            factor = max(1e-9, factor)
            st.log_e_value += math.log(factor)
            if st.log_e_value > st.max_log_e_value:
                st.max_log_e_value = st.log_e_value
            st.last_lambda = lam
            st.prior_raw_excess.append(r)
            st.prior_clipped_u.append(u)

        st.last_batch_evaluated = b_idx
        info = self.status(cid)
        if info["verdict"] == "PROMOTE" and st.promoted_at_batch is None:
            st.promoted_at_batch = b_idx
        st.verdict = info["verdict"]
        return info

    def status(self, candidate_id: str) -> dict[str, Any]:
        cid = str(candidate_id)
        if cid not in self._states:
            raise KeyError(f"Unknown candidate {cid!r}")
        st = self._states[cid]
        n = len(st.prior_raw_excess)
        mean_r = _mean(st.prior_raw_excess)
        std_r = _std(st.prior_raw_excess, ddof=1) if n >= 2 else 0.0
        t_stat = (mean_r / (std_r / math.sqrt(n))) if (n >= 2 and std_r > 1e-12) else 0.0
        p_one_sided = (1.0 - _norm_cdf(t_stat)) if n >= 2 else 1.0
        wins = sum(1 for r in st.prior_raw_excess if r > 0.0)
        sign_win_rate = (wins / n) if n > 0 else 0.0
        e_val = math.exp(min(st.log_e_value, 700.0))
        max_e_val = math.exp(min(st.max_log_e_value, 700.0))

        if st.lookahead_violations > 0:
            verdict = "REJECT_LOOKAHEAD"
        elif (
            n >= self.min_unseen_obs
            and st.max_log_e_value >= self.log_threshold
            and st.log_e_value >= self.log_threshold
            and sign_win_rate > 0.5
            and t_stat >= self.min_t_stat
        ):
            verdict = "PROMOTE"
        elif n >= self.min_unseen_obs and (mean_r <= 0.0 or st.log_e_value < 0.0):
            verdict = "REJECT_NOISE"
        else:
            verdict = "HOLD_EVIDENCE"

        return {
            "candidate_id": cid,
            "proposed_at_batch": st.proposed_at_batch,
            "last_batch_evaluated": st.last_batch_evaluated,
            "n_unseen_obs": n,
            "e_value": round(e_val, 6),
            "max_e_value": round(max_e_val, 6),
            "log_e_value": round(st.log_e_value, 6),
            "threshold": round(self.threshold, 4),
            "last_lambda": round(st.last_lambda, 6),
            "mean_excess_return": round(mean_r, 8),
            "sign_win_rate": round(sign_win_rate, 6),
            "paired_t_stat": round(t_stat, 6),
            "one_sided_p_approx": round(p_one_sided, 8),
            "lookahead_violations": st.lookahead_violations,
            "promoted_at_batch": st.promoted_at_batch,
            "verdict": verdict,
        }

    def summary(self) -> dict[str, Any]:
        statuses = [self.status(cid) for cid in sorted(self._states)]
        promoted = [s["candidate_id"] for s in statuses if s["verdict"] == "PROMOTE"]
        rejected = [s["candidate_id"] for s in statuses if s["verdict"] in ("REJECT_NOISE", "REJECT_LOOKAHEAD")]
        return {
            "alpha": self.alpha,
            "e_threshold": round(self.threshold, 4),
            "max_kelly": self.max_kelly,
            "min_unseen_obs": self.min_unseen_obs,
            "min_t_stat": self.min_t_stat,
            "total_candidates": len(statuses),
            "promoted_count": len(promoted),
            "promoted_ids": promoted,
            "rejected_count": len(rejected),
            "lookahead_violations_total": sum(s["lookahead_violations"] for s in statuses),
            "candidates": statuses,
        }


# ---------------------------------------------------------------------------
# 4. UniversalDynamicPortfolioAllocator (Dirichlet Hedge + Fixed-Share + thin RN floor)
# ---------------------------------------------------------------------------


class UniversalDynamicPortfolioAllocator:
    """Online Dirichlet Hedge + Fixed-Share allocator with thin RN-Kernel floor.

    Maintains capped simplex target weights (sum == 1.0 when K * max_weight >= 1,
    every w_i <= max_weight) plus deployed weights after drawdown throttling and
    a thin 5% RangeNullspaceKernel ruin-prevention floor (never freezing the whole
    book on nullspace warnings alone).
    """

    def __init__(
        self,
        *,
        eta: float = 8.0,
        fixed_share: float = 0.08,
        max_weight: float = 0.35,
        rn_floor_reserve: float = 0.05,
        dd_throttle_start: float = 0.08,
        dd_throttle_full: float = 0.25,
        dd_min_exposure: float = 0.25,
        anomaly_exposure_cap: float = 0.55,
    ) -> None:
        if eta <= 0.0:
            raise ValueError("eta must be > 0")
        if not (0.0 <= fixed_share < 1.0):
            raise ValueError("fixed_share must lie in [0, 1)")
        if not (0.0 < max_weight <= 1.0):
            raise ValueError("max_weight must lie in (0, 1]")
        if not (0.0 <= rn_floor_reserve < 0.5):
            raise ValueError("rn_floor_reserve must lie in [0, 0.5)")
        self.eta = float(eta)
        self.fixed_share = float(fixed_share)
        self.max_weight = float(max_weight)
        self.rn_floor_reserve = float(rn_floor_reserve)
        self.dd_throttle_start = float(dd_throttle_start)
        self.dd_throttle_full = float(dd_throttle_full)
        self.dd_min_exposure = float(dd_min_exposure)
        self.anomaly_exposure_cap = float(anomaly_exposure_cap)
        self._kernel = RangeNullspaceKernel()
        self._raw_weights: dict[str, float] = {}
        self.equity = 1.0
        self.peak_equity = 1.0
        self.current_drawdown = 0.0
        self.rn_events: list[dict[str, Any]] = []
        self.steps = 0

    def _sync_universe(self, cell_ids: Sequence[str]) -> list[str]:
        ids = list(dict.fromkeys(str(c) for c in cell_ids))
        if not ids:
            self._raw_weights = {}
            return []
        k = len(ids)
        init_w = self.fixed_share / float(k) if self._raw_weights else (1.0 / float(k))
        new_raw: dict[str, float] = {}
        for cid in ids:
            new_raw[cid] = self._raw_weights.get(cid, init_w)
        total = sum(new_raw.values())
        if total <= 1e-18:
            new_raw = {cid: 1.0 / float(k) for cid in ids}
        else:
            new_raw = {cid: v / total for cid, v in new_raw.items()}
        self._raw_weights = new_raw
        return ids

    def _drawdown_exposure_cap(self) -> float:
        dd = self.current_drawdown
        if dd <= self.dd_throttle_start:
            return 1.0
        if dd >= self.dd_throttle_full:
            return self.dd_min_exposure
        frac = (dd - self.dd_throttle_start) / max(1e-9, self.dd_throttle_full - self.dd_throttle_start)
        return 1.0 - frac * (1.0 - self.dd_min_exposure)

    def _thin_rn_floor_check(
        self,
        cell_ids: Sequence[str],
        recent_matrix: Sequence[Sequence[float]] | None,
        latest_obs: Sequence[float] | None,
    ) -> tuple[str, float, dict[str, Any]]:
        """Run RangeNullspaceKernel demoted to a thin 5% ruin-prevention floor."""
        if not recent_matrix or not latest_obs or len(cell_ids) == 0:
            return "ALLOW", 1.0, {"verdict": "ALLOW", "eer": 1.0, "reserve_applied": 0.0}
        try:
            # Build stacked linear sensor matrix from recent returns vs strategy axes.
            n_state = len(recent_matrix[0])
            if n_state == 0 or len(latest_obs) != len(recent_matrix):
                return "ALLOW", 1.0, {"verdict": "ALLOW", "eer": 1.0, "reserve_applied": 0.0}
            sensor = {
                "name": "active_strategy_panel",
                "jacobian": [list(row) for row in recent_matrix],
                "noise_var": 0.04,
            }
            audit = self._kernel.audit(
                sensors=[sensor],
                y_obs=list(latest_obs),
                x_hat=None,
                x_prior_a=[0.0] * n_state,
                prior_var=1.0,
                min_eer=0.50,
                anomaly_chi2_threshold=6.0,
                anomaly_z_threshold=4.5,
            )
            verdict = str(audit["action_verdict"])
            eer = float(audit["metrics"]["eer"])
            chi2_red = float(audit["anomaly_anchor"]["chi2_red"])
        except ValueError:
            return "ALLOW", 1.0, {"verdict": "ALLOW", "eer": 1.0, "reserve_applied": 0.0}

        if verdict == "ESCALATE_ANOMALY":
            exp_cap = max(self.rn_floor_reserve, self.anomaly_exposure_cap)
            reserve = 1.0 - exp_cap
            info = {"verdict": verdict, "eer": round(eer, 6), "chi2_red": round(chi2_red, 6), "reserve_applied": round(reserve, 6)}
            self.rn_events.append({"step": self.steps, **info})
            return verdict, exp_cap, info
        if verdict == "QUARANTINE_NULLSPACE":
            exp_cap = 1.0 - self.rn_floor_reserve
            info = {"verdict": verdict, "eer": round(eer, 6), "chi2_red": round(chi2_red, 6), "reserve_applied": round(self.rn_floor_reserve, 6)}
            self.rn_events.append({"step": self.steps, **info})
            return verdict, exp_cap, info
        return "ALLOW", 1.0, {"verdict": "ALLOW", "eer": round(eer, 6), "chi2_red": round(chi2_red, 6), "reserve_applied": 0.0}

    def allocate(
        self,
        cell_ids: Sequence[str],
        *,
        recent_sensor_matrix: Sequence[Sequence[float]] | None = None,
        latest_sensor_obs: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Compute current capped simplex target weights and deployed weights."""
        ids = self._sync_universe(cell_ids)
        if not ids:
            return {
                "target_weights": {},
                "deployed_weights": {},
                "cash_weight": 1.0,
                "exposure_scale": 0.0,
                "drawdown": round(self.current_drawdown, 6),
                "rn_floor": {"verdict": "ALLOW", "eer": 1.0, "reserve_applied": 0.0},
            }

        raw_list = [self._raw_weights[cid] for cid in ids]
        capped_list, base_cash = _project_capped_simplex(raw_list, max_weight=self.max_weight)
        target_weights = {cid: w for cid, w in zip(ids, capped_list)}

        dd_cap = self._drawdown_exposure_cap()
        _, rn_cap, rn_info = self._thin_rn_floor_check(ids, recent_sensor_matrix, latest_sensor_obs)
        exposure_scale = min(dd_cap, rn_cap)

        deployed_weights = {cid: w * exposure_scale for cid, w in target_weights.items()}
        cash_weight = max(0.0, 1.0 - sum(deployed_weights.values()))
        # Note base_cash is non-zero if len(ids) * max_weight < 1.0; reflected automatically above.
        _ = base_cash
        return {
            "target_weights": target_weights,
            "deployed_weights": deployed_weights,
            "cash_weight": cash_weight,
            "exposure_scale": exposure_scale,
            "drawdown": round(self.current_drawdown, 6),
            "rn_floor": rn_info,
        }

    def update(
        self,
        realized_returns: Mapping[str, float],
        *,
        portfolio_return: float | None = None,
    ) -> dict[str, Any]:
        """Apply Dirichlet Hedge + Fixed-Share multiplicative update after returns arrive."""
        if not realized_returns:
            return self.allocate([])
        ids = self._sync_universe(list(realized_returns.keys()))
        k = len(ids)
        clipped_r = [_clamp(float(realized_returns[cid]), -0.5, 0.5) for cid in ids]
        max_arg = max(self.eta * r for r in clipped_r)
        exp_terms = [math.exp(self.eta * r - max_arg) for r in clipped_r]
        weighted = [self._raw_weights[cid] * e for cid, e in zip(ids, exp_terms)]
        denom = sum(weighted)
        if denom <= 1e-18:
            hedge_probs = [1.0 / float(k)] * k
        else:
            hedge_probs = [w / denom for w in weighted]

        mixed = [
            (1.0 - self.fixed_share) * p + (self.fixed_share / float(k))
            for p in hedge_probs
        ]
        m_sum = sum(mixed)
        self._raw_weights = {cid: m / m_sum for cid, m in zip(ids, mixed)}

        if portfolio_return is None:
            capped_list, _ = _project_capped_simplex([self._raw_weights[c] for c in ids], max_weight=self.max_weight)
            port_r = sum(w * float(realized_returns[c]) for w, c in zip(capped_list, ids))
        else:
            port_r = float(portfolio_return)

        self.equity *= max(1e-9, 1.0 + port_r)
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        self.current_drawdown = (self.peak_equity - self.equity) / self.peak_equity if self.peak_equity > 0.0 else 0.0
        self.steps += 1
        return self.allocate(ids)


# ---------------------------------------------------------------------------
# Signed Ed25519 receipt builder and fail-closed verifier
# ---------------------------------------------------------------------------


def _default_signing_seed(seed: int, purpose: str = "benchmark") -> bytes:
    return hashlib.sha256(f"{ASCENT_SCHEMA_VERSION}:{purpose}:seed={seed}".encode("utf-8")).digest()


def _pubkey_fingerprint(pub_b64: str | None) -> str | None:
    if not isinstance(pub_b64, str) or not pub_b64:
        return None
    try:
        raw = base64.b64decode(pub_b64, validate=True)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(raw).hexdigest()


def build_ascent_receipt(
    payload: Mapping[str, Any],
    *,
    signing_seed: bytes,
    key_id: str = "boundarycore-ascent-local",
    empirical_scope: str = ASCENT_BENCHMARK_SCOPE,
    attestation_level: str = "self_signed",
) -> dict[str, Any]:
    """Wrap a DARWIN-ASCENT report payload in a JCS + Ed25519 signed receipt."""
    body: dict[str, Any] = {
        k: v
        for k, v in to_dict(payload).items()
        if k not in ("schema_version", "content_sha256", "crypto_envelope", "scope_and_non_leakage", "paper_only", "orders_placed")
    }
    receipt: dict[str, Any] = {
        "schema_version": ASCENT_SCHEMA_VERSION,
        "scope_and_non_leakage": {
            "proves_byte_commitment_only": True,
            "empirical_scope": sanitize_text(str(empirical_scope)),
            "paper_only": True,
            "orders_placed": 0,
        },
        "paper_only": True,
        "orders_placed": 0,
        **body,
    }
    content_sha = jcs_sha256_canonical(receipt)
    receipt["content_sha256"] = content_sha
    receipt["crypto_envelope"] = build_ed25519_envelope(
        receipt,
        signing_seed,
        key_id,
        attestation_level=attestation_level,
    )
    return receipt


def verify_ascent_receipt(
    path_or_dict: Mapping[str, Any] | str | Path,
    pubkey_b64: str | None = None,
) -> dict[str, Any]:
    """Verify a darwin_ascent.report.v0.1 signed receipt offline fail-closed."""
    errors: list[str] = []
    source_path: str | None = None
    if isinstance(path_or_dict, (str, Path)):
        p = Path(path_or_dict)
        source_path = str(p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "valid": False,
                "schema_version": None,
                "content_sha256": None,
                "computed_content_sha256": None,
                "pqc_reserved_alg": None,
                "public_key_b64": None,
                "public_key_fingerprint": None,
                "attestation_mode": "invalid",
                "source_path": source_path,
                "errors": [f"failed to load JSON receipt: {exc}"],
            }
    elif isinstance(path_or_dict, Mapping):
        data = dict(path_or_dict)
    else:
        return {
            "valid": False,
            "schema_version": None,
            "content_sha256": None,
            "computed_content_sha256": None,
            "pqc_reserved_alg": None,
            "public_key_b64": None,
            "public_key_fingerprint": None,
            "attestation_mode": "invalid",
            "source_path": source_path,
            "errors": ["receipt must be a JSON object mapping or file path"],
        }

    schema_version = data.get("schema_version")
    if schema_version != ASCENT_SCHEMA_VERSION:
        errors.append(f"schema_version: expected {ASCENT_SCHEMA_VERSION!r}, got {schema_version!r}")

    scope = data.get("scope_and_non_leakage")
    if not isinstance(scope, Mapping):
        errors.append("scope_and_non_leakage: missing required object")
    else:
        if scope.get("proves_byte_commitment_only") is not True:
            errors.append("scope_and_non_leakage.proves_byte_commitment_only: must be true")
        if scope.get("empirical_scope") not in (ASCENT_BENCHMARK_SCOPE, ASCENT_PANEL_SCOPE):
            errors.append(
                f"scope_and_non_leakage.empirical_scope: unexpected value {scope.get('empirical_scope')!r}"
            )
        if scope.get("paper_only") is not True:
            errors.append("scope_and_non_leakage.paper_only: must be true")
        if scope.get("orders_placed") != 0 or isinstance(scope.get("orders_placed"), bool):
            errors.append("scope_and_non_leakage.orders_placed: must be integer 0")

    if data.get("paper_only") is not True:
        errors.append("paper_only: must be true")
    if data.get("orders_placed") != 0 or isinstance(data.get("orders_placed"), bool):
        errors.append("orders_placed: must be integer 0")

    claimed_sha = data.get("content_sha256")
    computed_sha: str | None = None
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        errors.append("content_sha256: missing or invalid 64-char hex digest")
    else:
        unsigned_body = {k: v for k, v in data.items() if k not in ("content_sha256", "crypto_envelope")}
        try:
            computed_sha = jcs_sha256_canonical(unsigned_body)
            if computed_sha != claimed_sha:
                errors.append(f"content_sha256: mismatch (expected {claimed_sha}, computed {computed_sha})")
        except (TypeError, ValueError) as exc:
            errors.append(f"content_sha256: canonicalization failed ({exc})")

    envelope = data.get("crypto_envelope")
    attestation_mode = "pinned_key" if pubkey_b64 is not None else "self_signed"
    env_pub: str | None = None
    if not isinstance(envelope, Mapping):
        errors.append("crypto_envelope: missing required object")
    else:
        if envelope.get("pqc_reserved_alg") != PQC_RESERVED_ALG:
            errors.append(
                f"crypto_envelope.pqc_reserved_alg: expected {PQC_RESERVED_ALG!r}, got {envelope.get('pqc_reserved_alg')!r}"
            )
        raw_env_pub = envelope.get("public_key_b64")
        env_pub = raw_env_pub if isinstance(raw_env_pub, str) else None
        selected_pub = pubkey_b64 if pubkey_b64 is not None else env_pub
        env_ok, env_errors = verify_ed25519_envelope(data, envelope, str(selected_pub or ""))
        if not env_ok:
            errors.extend(env_errors)

    return {
        "valid": len(errors) == 0,
        "schema_version": schema_version,
        "content_sha256": claimed_sha if isinstance(claimed_sha, str) else computed_sha,
        "computed_content_sha256": computed_sha,
        "pqc_reserved_alg": envelope.get("pqc_reserved_alg") if isinstance(envelope, Mapping) else None,
        "public_key_b64": env_pub,
        "public_key_fingerprint": _pubkey_fingerprint(env_pub),
        "attestation_mode": attestation_mode,
        "source_path": source_path,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 5A. Deterministic 3-regime nonstationary synthetic S-curve benchmark
# ---------------------------------------------------------------------------


def _generate_3regime_returns(seed: int, n_bars: int = 180) -> tuple[dict[str, list[float]], list[str]]:
    """Generate 3 nonstationary regimes (60 bars each): A decay -> B rotate -> C break."""
    rng = random.Random(seed + 71000)
    names = [
        "consensus_alpha_a",
        "consensus_clone_b",
        "regime_rotator",
        "breadth_dispersion",
        "volatility_harvester",
        "macro_carry",
        "mean_reversion_fast",
        "tail_convexity",
    ]
    series: dict[str, list[float]] = {name: [] for name in names}
    regimes: list[str] = []
    seg = n_bars // 3

    for t in range(n_bars):
        if t < seg:
            regime = "A_consensus_thrives"
            progress = t / float(max(1, seg - 1))
            shared_c = 0.0085 * (1.0 - 0.55 * progress) + rng.gauss(0.0, 0.011)
            r_a = shared_c + rng.gauss(0.0, 0.0022)
            r_b = shared_c + rng.gauss(0.0, 0.0024)
            r_rot = 0.0010 + rng.gauss(0.0, 0.010)
            r_brd = 0.0020 + rng.gauss(0.0, 0.009)
            r_vol = 0.0015 + rng.gauss(0.0, 0.009)
            r_mac = 0.0022 + rng.gauss(0.0, 0.0085)
            r_mr = 0.0008 + rng.gauss(0.0, 0.0095)
            r_tail = -0.0005 + rng.gauss(0.0, 0.007)
        elif t < 2 * seg:
            regime = "B_structural_rotation"
            progress = (t - seg) / float(max(1, seg - 1))
            s_curve = 1.0 / (1.0 + math.exp(-8.0 * (progress - 0.40)))
            shared_c = -0.0028 - 0.0020 * progress + rng.gauss(0.0, 0.014)
            r_a = shared_c + rng.gauss(0.0, 0.0025)
            r_b = shared_c + rng.gauss(0.0, 0.0026)
            r_rot = 0.0020 + 0.0095 * s_curve + rng.gauss(0.0, 0.010)
            r_brd = 0.0030 + 0.0070 * s_curve + rng.gauss(0.0, 0.009)
            r_vol = 0.0018 + 0.0065 * s_curve + rng.gauss(0.0, 0.0095)
            r_mac = 0.0032 + rng.gauss(0.0, 0.0085)
            r_mr = 0.0025 + rng.gauss(0.0, 0.009)
            r_tail = 0.0020 + rng.gauss(0.0, 0.008)
        else:
            regime = "C_consensus_crowding_break"
            progress = (t - 2 * seg) / float(max(1, n_bars - 2 * seg - 1))
            shared_c = -0.0065 - 0.0040 * math.sin(progress * math.pi) + rng.gauss(0.0, 0.018)
            r_a = shared_c + rng.gauss(0.0, 0.0026)
            r_b = shared_c + rng.gauss(0.0, 0.0027)
            r_rot = 0.0055 + rng.gauss(0.0, 0.010)
            r_brd = 0.0068 + rng.gauss(0.0, 0.0095)
            r_vol = 0.0052 + rng.gauss(0.0, 0.010)
            r_mac = 0.0078 + rng.gauss(0.0, 0.0085)
            r_mr = 0.0065 + rng.gauss(0.0, 0.0095)
            r_tail = 0.0085 + rng.gauss(0.0, 0.009)

        regimes.append(regime)
        series["consensus_alpha_a"].append(r_a)
        series["consensus_clone_b"].append(r_b)
        series["regime_rotator"].append(r_rot)
        series["breadth_dispersion"].append(r_brd)
        series["volatility_harvester"].append(r_vol)
        series["macro_carry"].append(r_mac)
        series["mean_reversion_fast"].append(r_mr)
        series["tail_convexity"].append(r_tail)
    return series, regimes


def _summarize_curve(
    returns: Sequence[float],
    regimes: Sequence[str],
    turnover_steps: Sequence[float],
    active_matrix: Sequence[Sequence[float]],
) -> dict[str, Any]:
    erank_info = _pooled_erank_from_vectors(active_matrix)
    by_regime: dict[str, list[float]] = {}
    for r, reg in zip(returns, regimes):
        by_regime.setdefault(reg, []).append(r)
    regime_stats = {
        reg: {
            "n_bars": len(rs),
            "cum_log_growth": round(_cum_log_growth(rs), 6),
            "cum_return_pct": round(_cum_return_pct(rs), 4),
            "sharpe": round(_sharpe(rs), 4),
            "max_drawdown_pct": round(_max_drawdown(rs) * 100.0, 4),
        }
        for reg, rs in sorted(by_regime.items())
    }
    return {
        "n_bars": len(returns),
        "cumulative_log_growth": round(_cum_log_growth(returns), 6),
        "cumulative_return_pct": round(_cum_return_pct(returns), 4),
        "sharpe_ratio": round(_sharpe(returns), 4),
        "max_drawdown_pct": round(_max_drawdown(returns) * 100.0, 4),
        "mean_bar_return": round(_mean(returns), 8),
        "mean_turnover": round(_mean(turnover_steps), 6),
        "effective_rank": erank_info["erank"],
        "effective_rank_verdict": erank_info["verdict"],
        "regime_breakdown": regime_stats,
    }


def _run_null_martingale_check(seed: int, n_trials: int = 80, n_bars: int = 80) -> dict[str, Any]:
    rng = random.Random(seed + 91000)
    false_alarms = 0
    terminal_es: list[float] = []
    for i in range(n_trials):
        gate = RoVeRSIRollingGate(alpha=0.05, max_kelly=0.5, min_unseen_obs=8, min_t_stat=1.645)
        gate.register(f"null_{i}", proposed_at_batch=0)
        null_rets = [rng.gauss(0.0, 0.015) for _ in range(n_bars)]
        status = gate.evaluate_batch(f"null_{i}", 1, null_rets)
        terminal_es.append(status["e_value"])
        if status["max_e_value"] >= gate.threshold:
            false_alarms += 1
    return {
        "n_trials": n_trials,
        "n_bars_per_trial": n_bars,
        "alpha": 0.05,
        "false_alarms": false_alarms,
        "false_alarm_rate": round(false_alarms / float(n_trials), 6),
        "mean_terminal_e_value": round(_mean(terminal_es), 6),
        "max_terminal_e_value": round(max(terminal_es), 6),
    }


def run_ascent_benchmark(
    seed: int = 42,
    *,
    cost_bps: float = 5.0,
    max_weight: float = 0.35,
    alpha: float = 0.05,
    out_path: str | Path | None = None,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Run deterministic 3-regime S-curve benchmark and emit signed receipt."""
    n_bars = 180
    series, regimes = _generate_3regime_returns(int(seed), n_bars=n_bars)
    cost_rate = float(cost_bps) / 10000.0
    horizons = {
        "consensus_alpha_a": 20,
        "consensus_clone_b": 20,
        "regime_rotator": 10,
        "breadth_dispersion": 10,
        "volatility_harvester": 5,
        "macro_carry": 20,
        "mean_reversion_fast": 5,
        "tail_convexity": 10,
    }
    # Static lineage descriptor vectors in R^3: (orthogonality_prior, horizon_norm, regime_convexity)
    lineage_features = {
        "consensus_alpha_a": [0.05, 1.0, 0.1],
        "consensus_clone_b": [0.08, 1.0, 0.1],
        "regime_rotator": [0.75, 0.5, 0.7],
        "breadth_dispersion": [0.80, 0.5, 0.65],
        "volatility_harvester": [0.70, 0.25, 0.6],
        "macro_carry": [0.88, 1.0, 0.8],
        "mean_reversion_fast": [0.78, 0.25, 0.75],
        "tail_convexity": [0.92, 0.5, 0.95],
    }

    consensus_ref = series["consensus_alpha_a"]
    all_names = list(series.keys())
    clone_corr = _pearson_corr(series["consensus_alpha_a"], series["consensus_clone_b"])

    # Baseline 1: static_consensus_baseline (50/50 rank-1 crowded pair)
    base_rets: list[float] = []
    base_turnover: list[float] = []
    for t in range(n_bars):
        r = 0.5 * series["consensus_alpha_a"][t] + 0.5 * series["consensus_clone_b"][t]
        t_over = 1.0 if t == 0 else 0.0
        base_rets.append(r - t_over * cost_rate)
        base_turnover.append(t_over)
    base_summary = _summarize_curve(
        base_rets,
        regimes,
        base_turnover,
        [series["consensus_alpha_a"], series["consensus_clone_b"]],
    )

    # Baseline 2: rn_kernel_defense_only (strict quarantine / low risk-on defensive cap)
    kernel = RangeNullspaceKernel()
    def_rets: list[float] = []
    def_turnover: list[float] = []
    prev_def_w = 0.0
    def_quarantines = 0
    for t in range(n_bars):
        if t < 15:
            exposure = 0.15
        else:
            win_a = series["consensus_alpha_a"][t - 10 : t]
            win_b = series["consensus_clone_b"][t - 10 : t]
            sensor = {
                "name": "consensus_pair_sensor",
                "jacobian": [[win_a[i], win_b[i], 0.0] for i in range(10)],
                "noise_var": 0.04,
            }
            obs = [0.5 * (win_a[i] + win_b[i]) for i in range(10)]
            audit = kernel.audit(
                sensors=[sensor],
                y_obs=obs,
                x_hat=None,
                x_prior_a=[0.0, 0.0, 0.5],
                min_eer=0.65,
            )
            if audit["action_verdict"] != "ALLOW":
                def_quarantines += 1
                exposure = 0.10
            else:
                exposure = 0.25
        raw_r = 0.5 * series["consensus_alpha_a"][t] + 0.5 * series["consensus_clone_b"][t]
        t_over = abs(exposure - prev_def_w)
        prev_def_w = exposure
        def_rets.append(exposure * raw_r - t_over * cost_rate)
        def_turnover.append(t_over)
    def_summary = _summarize_curve(
        def_rets,
        regimes,
        def_turnover,
        [series["consensus_alpha_a"], series["consensus_clone_b"]],
    )
    def_summary["quarantine_bars"] = def_quarantines

    # Offense: darwin_ascent_offense
    archive = OrthogonalMapElitesArchive(
        n_orthogonality_bins=4,
        n_horizon_bins=3,
        reference_vector=consensus_ref[:20],
    )
    gp_selector = BayesianExpansionSelector(length_scale=0.65, signal_var=1.0, noise_var=0.05)
    gate = RoVeRSIRollingGate(alpha=alpha, max_kelly=0.5, min_unseen_obs=8, min_t_stat=1.645)
    allocator = UniversalDynamicPortfolioAllocator(
        eta=18.0,
        fixed_share=0.10,
        max_weight=max_weight,
        rn_floor_reserve=0.05,
        dd_throttle_start=0.08,
        dd_throttle_full=0.25,
        dd_min_exposure=0.35,
        anomaly_exposure_cap=0.65,
    )

    # Portfolio-level e-process against static consensus baseline (strictly unseen batches)
    portfolio_gate = RoVeRSIRollingGate(alpha=alpha, max_kelly=0.5, min_unseen_obs=8, min_t_stat=1.645)
    portfolio_gate.register("darwin_ascent_vs_consensus", proposed_at_batch=0)

    # Warm-up window (first 12 bars): populate archive with zero lookahead before bar 12
    warmup = 12
    for name in all_names:
        hist = series[name][:warmup]
        archive.insert(
            name,
            hist,
            _mean(hist),
            horizon_bars=horizons[name],
            generation=0,
        )
        gate.register(name, proposed_at_batch=0)

    offense_rets: list[float] = []
    offense_turnover: list[float] = []
    prev_deployed: dict[str, float] = {}
    ids_picks = 0

    for t in range(warmup, n_bars):
        # Strictly causal window <= t-1: re-evaluate MAP-Elites cells every 6 bars via GP+IDS
        if (t - warmup) % 6 == 0:
            win_start = max(0, t - 20)
            cands = []
            for name in all_names:
                h_win = series[name][win_start:t]
                # Prior-only D-optimal orthogonality proxy: 1 - |corr with consensus|
                orth = 1.0 - abs(_pearson_corr(h_win, consensus_ref[win_start:t]))
                cands.append(
                    {
                        "id": name,
                        "features": lineage_features[name],
                        "cost_usd": 1.0,
                        "delta_logdet": orth,
                    }
                )
            pick = gp_selector.select_next(cands, rng=random.Random(seed + t))
            ids_picks += 1
            chosen_name = pick["selected_id"]
            c_win = series[chosen_name][win_start:t]
            recent_fit = _mean(c_win)
            gp_selector.observe(lineage_features[chosen_name], recent_fit * 50.0)
            # Re-score all names strictly on <= t-1 so archive tracks regime rotation
            for name in all_names:
                n_win = series[name][win_start:t]
                fit = _mean(n_win) - 0.15 * _std(n_win)
                # Ensure archive reference stays pinned to causal consensus prefix
                archive.insert(
                    name,
                    n_win,
                    fit,
                    horizon_bars=horizons[name],
                    generation=(t - warmup) // 6 + 1,
                )

        # Allocate over active surviving MAP-Elites elites (capped <= max_weight, thin 5% RN floor)
        elite_ids = list(dict.fromkeys(e.candidate_id for e in archive.elites))
        # Construct causal sensor matrix from last 8 bars across active elites
        s_start = max(0, t - 8)
        s_matrix = [[series[cid][bar] for cid in elite_ids] for bar in range(s_start, t)]
        s_obs = [sum(row) / max(1, len(row)) for row in s_matrix]
        alloc = allocator.allocate(
            elite_ids,
            recent_sensor_matrix=s_matrix,
            latest_sensor_obs=s_obs,
        )
        deployed = alloc["deployed_weights"]

        # Turnover cost on weight changes
        all_keys = set(prev_deployed) | set(deployed)
        t_over = 0.5 * sum(abs(deployed.get(k, 0.0) - prev_deployed.get(k, 0.0)) for k in all_keys)
        prev_deployed = dict(deployed)

        # Realized bar t return (strictly out-of-sample relative to decisions at t-1)
        realized_map = {cid: series[cid][t] for cid in elite_ids}
        gross_r = sum(deployed[cid] * realized_map[cid] for cid in elite_ids)
        net_r = gross_r - t_over * cost_rate
        offense_rets.append(net_r)
        offense_turnover.append(t_over)

        # Update dynamic portfolio allocator & RoVeRSI e-process on realized unseen bar t
        allocator.update(realized_map, portfolio_return=net_r)
        for cid in elite_ids:
            gate.evaluate_batch(cid, t + 1, [series[cid][t] - base_rets[t]])
        portfolio_gate.evaluate_batch("darwin_ascent_vs_consensus", t + 1, [net_r - base_rets[t]])

    # Compare all three strategies over the exact same post-warmup window [warmup, n_bars)
    eval_regimes = regimes[warmup:]
    base_eval_rets = base_rets[warmup:]
    base_eval_to = base_turnover[warmup:]
    def_eval_rets = def_rets[warmup:]
    def_eval_to = def_turnover[warmup:]

    base_summary = _summarize_curve(
        base_eval_rets,
        eval_regimes,
        base_eval_to,
        [series["consensus_alpha_a"][warmup:], series["consensus_clone_b"][warmup:]],
    )
    def_summary = _summarize_curve(
        def_eval_rets,
        eval_regimes,
        def_eval_to,
        [series["consensus_alpha_a"][warmup:], series["consensus_clone_b"][warmup:]],
    )
    def_summary["quarantine_bars"] = def_quarantines

    offense_matrix = [series[e.candidate_id][warmup:] for e in archive.elites]
    offense_summary = _summarize_curve(
        offense_rets,
        eval_regimes,
        offense_turnover,
        offense_matrix,
    )
    port_gate_status = portfolio_gate.status("darwin_ascent_vs_consensus")
    offense_summary["vs_consensus_e_value"] = port_gate_status["e_value"]
    offense_summary["vs_consensus_paired_t_stat"] = port_gate_status["paired_t_stat"]
    offense_summary["vs_consensus_verdict"] = port_gate_status["verdict"]
    offense_summary["thin_rn_floor_events"] = len(allocator.rn_events)
    offense_summary["final_max_weight_cap"] = max_weight
    offense_summary["final_deployed_weights"] = _round_dict(prev_deployed, 6)

    null_check = _run_null_martingale_check(int(seed))

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-darwin-ascent-v0.7.0",
        "package_version": "0.7.0",
        "deterministic_seed": int(seed),
        "cost_bps": float(cost_bps),
        "alpha": float(alpha),
        "max_weight": float(max_weight),
        "warmup_bars": warmup,
        "consensus_pair_correlation": round(clone_corr, 6),
        "comparison": {
            "static_consensus_baseline": base_summary,
            "rn_kernel_defense_only": def_summary,
            "darwin_ascent_offense": offense_summary,
            "deltas_offense_vs_consensus": {
                "log_growth_delta": round(
                    offense_summary["cumulative_log_growth"] - base_summary["cumulative_log_growth"], 6
                ),
                "sharpe_delta": round(offense_summary["sharpe_ratio"] - base_summary["sharpe_ratio"], 4),
                "max_drawdown_reduction_pct": round(
                    base_summary["max_drawdown_pct"] - offense_summary["max_drawdown_pct"], 4
                ),
                "erank_delta": round(offense_summary["effective_rank"] - base_summary["effective_rank"], 4),
            },
            "deltas_offense_vs_defense": {
                "log_growth_delta": round(
                    offense_summary["cumulative_log_growth"] - def_summary["cumulative_log_growth"], 6
                ),
                "sharpe_delta": round(offense_summary["sharpe_ratio"] - def_summary["sharpe_ratio"], 4),
                "erank_delta": round(offense_summary["effective_rank"] - def_summary["effective_rank"], 4),
            },
        },
        "map_elites": archive.summary(),
        "bayesian_ids": {
            "n_selections": ids_picks,
            "n_observations": len(gp_selector._ys),
            "last_selections": gp_selector.history[-6:],
        },
        "roversi_gate": gate.summary(),
        "portfolio_vs_consensus_gate": port_gate_status,
        "thin_rn_floor": {
            "reserve_pct": allocator.rn_floor_reserve,
            "events_triggered": len(allocator.rn_events),
            "sample_events": allocator.rn_events[:10],
        },
        "null_martingale_check": null_check,
    }

    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(int(seed), "benchmark")
    receipt = build_ascent_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-ascent-seed-{int(seed)}",
        empirical_scope=ASCENT_BENCHMARK_SCOPE,
        attestation_level="self_signed",
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n"
        target.write_text(rendered, encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# 5B. Strict leakage-controlled walk-forward evolution on external panels
# ---------------------------------------------------------------------------


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _build_panel_rules(feature_keys: Sequence[str]) -> list[dict[str, Any]]:
    """Build deterministic linear/threshold candidate rules across 5d/20d horizons."""
    rules: list[dict[str, Any]] = []
    # Single-feature rules (+ and - directions, two thresholds, 5d and 20d horizons)
    for idx, fkey in enumerate(feature_keys):
        for sign in (1.0, -1.0):
            tag = "pos" if sign > 0 else "neg"
            for tau in (0.0, 0.5):
                for horizon in (5, 20):
                    rules.append(
                        {
                            "id": f"r1_{fkey}_{tag}_t{str(tau).replace('.', 'p')}_{horizon}d",
                            "weights": {fkey: sign},
                            "threshold": tau,
                            "horizon_bars": horizon,
                            "lineage_features": [float(idx % 5) / 4.0, 0.5 + 0.5 * sign, horizon / 20.0],
                        }
                    )
    # Pairwise linear rules for richer orthogonality across distinct feature pairs
    n_f = len(feature_keys)
    pair_limit = min(n_f, 6)
    for i in range(pair_limit):
        for j in range(i + 1, pair_limit):
            fi, fj = feature_keys[i], feature_keys[j]
            for s_j in (1.0, -1.0):
                tag = "add" if s_j > 0 else "diff"
                for horizon in (5, 20):
                    rules.append(
                        {
                            "id": f"r2_{fi}_{tag}_{fj}_{horizon}d",
                            "weights": {fi: 0.7071, fj: 0.7071 * s_j},
                            "threshold": 0.25,
                            "horizon_bars": horizon,
                            "lineage_features": [0.5 * (i + j) / max(1, pair_limit), 0.5 + 0.4 * s_j, horizon / 20.0],
                        }
                    )
    return rules


def _score_rule(
    rule: Mapping[str, Any],
    norm_features: Mapping[str, float],
) -> bool:
    z = 0.0
    for fk, w in rule["weights"].items():
        z += float(w) * norm_features.get(fk, 0.0)
    return z > float(rule["threshold"])


def run_ascent_on_panel(
    panel_json_or_dict: Mapping[str, Any] | str | Path,
    *,
    seed: int = 42,
    cost_bps: float = 10.0,
    alpha: float = 0.05,
    max_weight: float = 0.35,
    out_path: str | Path | None = None,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Run strict zero-lookahead rolling walk-forward evolution on an external panel.

    Expects JSON object with:
      {"events": [{"date", "ticker", "features": {k: v}, "fwd_ret_5d",
                   "fwd_ret_20d", "bench_ret_5d", "bench_ret_20d"}, ...]}
    """
    if isinstance(panel_json_or_dict, (str, Path)):
        panel = json.loads(Path(panel_json_or_dict).read_text(encoding="utf-8"))
    elif isinstance(panel_json_or_dict, Mapping):
        panel = dict(panel_json_or_dict)
    else:
        raise ValueError("panel_json_or_dict must be a JSON file path or dict mapping")

    events_raw = panel.get("events")
    if not isinstance(events_raw, list) or len(events_raw) < 4:
        raise ValueError("panel must contain an 'events' list with at least 4 records")

    # Normalize and chronologically sort events
    events: list[dict[str, Any]] = []
    feature_key_set: set[str] = set()
    for ev in events_raw:
        if not isinstance(ev, Mapping):
            continue
        feats_raw = ev.get("features")
        if not isinstance(feats_raw, Mapping):
            continue
        feats: dict[str, float] = {}
        for k, v in feats_raw.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                feats[str(k)] = fv
                feature_key_set.add(str(k))
        events.append(
            {
                "date": str(ev.get("date", "")),
                "ticker": str(ev.get("ticker", "UNKNOWN")),
                "features": feats,
                "fwd_ret_5d": _safe_float(ev.get("fwd_ret_5d", 0.0)),
                "fwd_ret_20d": _safe_float(ev.get("fwd_ret_20d", ev.get("fwd_ret_5d", 0.0))),
                "bench_ret_5d": _safe_float(ev.get("bench_ret_5d", 0.0)),
                "bench_ret_20d": _safe_float(ev.get("bench_ret_20d", ev.get("bench_ret_5d", 0.0))),
            }
        )
    if len(events) < 4 or not feature_key_set:
        raise ValueError("panel events must include finite numeric 'features'")

    events.sort(key=lambda e: (e["date"], e["ticker"]))
    feature_keys = sorted(feature_key_set)
    # Group into distinct chronological date batches
    date_buckets: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        date_buckets.setdefault(ev["date"], []).append(ev)
    ordered_dates = sorted(date_buckets.keys())
    if len(ordered_dates) < 3:
        raise ValueError("panel must span at least 3 distinct dates for walk-forward evaluation")

    min_train_dates = max(1, min(len(ordered_dates) - 2, max(2, len(ordered_dates) // 4)))
    cost_rate = float(cost_bps) / 10000.0
    rules = _build_panel_rules(feature_keys)
    rule_by_id = {r["id"]: r for r in rules}

    gp_selector = BayesianExpansionSelector(length_scale=0.75, signal_var=1.0, noise_var=0.05)
    gate = RoVeRSIRollingGate(alpha=alpha, max_kelly=0.5, min_unseen_obs=4, min_t_stat=1.645)
    portfolio_gate = RoVeRSIRollingGate(alpha=alpha, max_kelly=0.5, min_unseen_obs=4, min_t_stat=1.645)
    portfolio_gate.register("panel_walk_forward_vs_bench", proposed_at_batch=0)
    allocator = UniversalDynamicPortfolioAllocator(
        eta=10.0,
        fixed_share=0.10,
        max_weight=max_weight,
        rn_floor_reserve=0.05,
        dd_throttle_start=0.10,
        dd_throttle_full=0.30,
        dd_min_exposure=0.25,
        anomaly_exposure_cap=0.55,
    )

    port_rets: list[float] = []
    bench_rets: list[float] = []
    turnover_steps: list[float] = []
    prev_deployed: dict[str, float] = {}
    ticker_notional: dict[str, float] = {}
    signal_hits = 0
    signal_raw_hits = 0
    signal_total = 0
    trial_returns_by_rule: dict[str, list[float]] = {r["id"]: [] for r in rules}
    last_archive_summary: dict[str, Any] = {}
    active_rule_ids_seen: set[str] = set()

    for t in range(min_train_dates, len(ordered_dates)):
        train_events: list[dict[str, Any]] = []
        for d_idx in range(t):
            train_events.extend(date_buckets[ordered_dates[d_idx]])
        test_events = date_buckets[ordered_dates[t]]

        # Strictly causal standardization fitted on batch < t ONLY
        f_mean: dict[str, float] = {}
        f_std: dict[str, float] = {}
        for fk in feature_keys:
            vals = [ev["features"][fk] for ev in train_events if fk in ev["features"]]
            f_mean[fk] = _mean(vals)
            f_std[fk] = max(1e-6, _std(vals, ddof=1)) if len(vals) >= 2 else 1.0

        def _norm_ev(ev: Mapping[str, Any], _m: dict[str, float] = f_mean, _s: dict[str, float] = f_std) -> dict[str, float]:
            return {fk: (ev["features"].get(fk, _m[fk]) - _m[fk]) / _s[fk] for fk in feature_keys}

        norm_train = [_norm_ev(ev) for ev in train_events]
        norm_test = [_norm_ev(ev) for ev in test_events]

        # Build MAP-Elites archive strictly on train_events (< t)
        ref_vec = [
            ev["bench_ret_5d"] for ev in train_events
        ]
        archive = OrthogonalMapElitesArchive(
            n_orthogonality_bins=4,
            n_horizon_bins=3,
            reference_vector=ref_vec if len(ref_vec) >= 2 else None,
        )
        for rule in rules:
            h_bars = int(rule["horizon_bars"])
            r_key = "fwd_ret_5d" if h_bars <= 5 else "fwd_ret_20d"
            b_key = "bench_ret_5d" if h_bars <= 5 else "bench_ret_20d"
            sig_vec: list[float] = []
            active_excess: list[float] = []
            for ev, nz in zip(train_events, norm_train):
                if _score_rule(rule, nz):
                    ex = (ev[r_key] - cost_rate) - ev[b_key]
                    sig_vec.append(ex)
                    active_excess.append(ex)
                else:
                    sig_vec.append(0.0)
            if active_excess:
                fitness = _mean(active_excess) - 0.1 * _std(active_excess)
                archive.insert(
                    rule["id"],
                    sig_vec,
                    fitness,
                    horizon_bars=h_bars,
                    generation=t - min_train_dates,
                )
        last_archive_summary = archive.summary()

        # Bayesian IDS pick over currently occupied elites
        elites = archive.elites
        if elites:
            ids_cands = [
                {
                    "id": e.candidate_id,
                    "features": rule_by_id[e.candidate_id]["lineage_features"],
                    "cost_usd": 1.0,
                    "delta_logdet": e.orthogonality_score,
                }
                for e in elites
            ]
            gp_pick = gp_selector.select_next(ids_cands, rng=random.Random(seed + t))
            picked_id = gp_pick["selected_id"]
            gp_obs_val = next((e.fitness for e in elites if e.candidate_id == picked_id), 0.0)
            gp_selector.observe(rule_by_id[picked_id]["lineage_features"], gp_obs_val * 50.0)

        elite_ids = [e.candidate_id for e in elites]
        for cid in elite_ids:
            gate.register(cid, proposed_at_batch=t)
            active_rule_ids_seen.add(cid)

        # Allocate BEFORE observing batch t returns
        alloc = allocator.allocate(elite_ids)
        deployed = alloc["deployed_weights"]
        all_keys = set(prev_deployed) | set(deployed)
        t_over = 0.5 * sum(abs(deployed.get(k, 0.0) - prev_deployed.get(k, 0.0)) for k in all_keys)
        prev_deployed = dict(deployed)
        turnover_steps.append(t_over)

        # Evaluate strictly on unseen batch t (test_events) AFTER cost_bps
        bench_step_5 = _mean([ev["bench_ret_5d"] for ev in test_events])
        realized_rule_rets: dict[str, float] = {}
        step_port_ret = 0.0

        for cid in elite_ids:
            rule = rule_by_id[cid]
            w_c = deployed.get(cid, 0.0)
            h_bars = int(rule["horizon_bars"])
            r_key = "fwd_ret_5d" if h_bars <= 5 else "fwd_ret_20d"
            b_key = "bench_ret_5d" if h_bars <= 5 else "bench_ret_20d"
            active_raws: list[float] = []
            active_excess_list: list[float] = []
            fired_tickers: list[str] = []
            for ev, nz in zip(test_events, norm_test):
                if _score_rule(rule, nz):
                    net_ev = ev[r_key] - cost_rate
                    ex_ev = net_ev - ev[b_key]
                    active_raws.append(net_ev)
                    active_excess_list.append(ex_ev)
                    fired_tickers.append(ev["ticker"])
                    signal_total += 1
                    if ex_ev > 0.0:
                        signal_hits += 1
                    if net_ev > 0.0:
                        signal_raw_hits += 1
            if active_raws:
                rule_r = _mean(active_raws)
                rule_ex = _mean(active_excess_list)
                per_tk = w_c / float(len(fired_tickers))
                for tk in fired_tickers:
                    ticker_notional[tk] = ticker_notional.get(tk, 0.0) + per_tk
                gate.evaluate_batch(cid, t + 1, active_excess_list)
            else:
                rule_r = 0.0
                rule_ex = 0.0
            realized_rule_rets[cid] = rule_r
            trial_returns_by_rule[cid].append(rule_ex)
            step_port_ret += w_c * rule_r

        # Keep every rule's out-of-sample return series calendar-aligned (0.0 when inactive).
        active_set = set(elite_ids)
        for rule in rules:
            rid = rule["id"]
            if rid not in active_set:
                trial_returns_by_rule[rid].append(0.0)

        # Charge portfolio rebalance turnover cost cleanly once per step
        step_port_ret -= t_over * cost_rate
        port_rets.append(step_port_ret)
        bench_rets.append(bench_step_5)

        allocator.update(realized_rule_rets, portfolio_return=step_port_ret)
        portfolio_gate.evaluate_batch("panel_walk_forward_vs_bench", t + 1, [step_port_ret - bench_step_5])

    # Cross-trial Sharpe dispersion for DSR
    trial_srs: list[float] = []
    for r_list in trial_returns_by_rule.values():
        if len(r_list) >= 3:
            sd = _std(r_list, ddof=1)
            if sd > 1e-12:
                trial_srs.append(_mean(r_list) / sd)
    trial_sr_std = _std(trial_srs, ddof=1) if len(trial_srs) >= 2 else None
    dsr_info = deflated_sharpe_ratio(port_rets, n_trials=len(rules), trial_sharpe_std=trial_sr_std)

    # Top-2 ticker concentration across allocated dollar volume
    total_notional = sum(ticker_notional.values())
    sorted_tickers = sorted(ticker_notional.items(), key=lambda kv: kv[1], reverse=True)
    top2_sum = sum(v for _, v in sorted_tickers[:2])
    top2_conc = (top2_sum / total_notional) if total_notional > 1e-12 else 0.0

    # Effective independent strategies eRank from realized trial return streams
    active_vecs = [
        trial_returns_by_rule[cid]
        for cid in sorted(active_rule_ids_seen)
        if len(trial_returns_by_rule[cid]) >= 2
    ]
    erank_info = _pooled_erank_from_vectors(active_vecs)
    port_gate_status = portfolio_gate.status("panel_walk_forward_vs_bench")

    # Estimate periods/year from chronological span
    periods_per_year = 52.0
    port_cum_pct = _cum_return_pct(port_rets)
    bench_cum_pct = _cum_return_pct(bench_rets)
    excess_rets = [p - b for p, b in zip(port_rets, bench_rets)]

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-darwin-ascent-panel-v0.7.0",
        "package_version": "0.7.0",
        "deterministic_seed": int(seed),
        "cost_bps": float(cost_bps),
        "alpha": float(alpha),
        "max_weight": float(max_weight),
        "panel_summary": {
            "n_events": len(events),
            "n_dates": len(ordered_dates),
            "n_features": len(feature_keys),
            "feature_keys": feature_keys,
            "train_warmup_dates": min_train_dates,
            "evaluated_dates": len(port_rets),
            "n_trials_evaluated": len(rules),
        },
        "metrics": {
            "per_signal_hit_rate": round(signal_hits / float(signal_total), 6) if signal_total else 0.0,
            "per_signal_raw_hit_rate": round(signal_raw_hits / float(signal_total), 6) if signal_total else 0.0,
            "total_active_signals": signal_total,
            "portfolio_cum_return_pct": round(port_cum_pct, 4),
            "benchmark_cum_return_pct": round(bench_cum_pct, 4),
            "excess_cum_return_pct": round(port_cum_pct - bench_cum_pct, 4),
            "portfolio_cum_log_growth": round(_cum_log_growth(port_rets), 6),
            "benchmark_cum_log_growth": round(_cum_log_growth(bench_rets), 6),
            "sharpe_ratio": round(_sharpe(port_rets, periods_per_year=periods_per_year), 4),
            "excess_sharpe_ratio": round(_sharpe(excess_rets, periods_per_year=periods_per_year), 4),
            "max_drawdown_pct": round(_max_drawdown(port_rets) * 100.0, 4),
            "mean_one_way_turnover": round(_mean(turnover_steps), 6),
            "total_round_trip_turnover": round(sum(turnover_steps) * 2.0, 6),
            "top2_ticker_concentration": round(top2_conc, 6),
            "top_tickers": [
                {"ticker": tk, "share": round(v / total_notional, 6) if total_notional > 1e-12 else 0.0}
                for tk, v in sorted_tickers[:5]
            ],
            "dsr": dsr_info["dsr"],
            "dsr_detail": dsr_info,
            "ramdas_terminal_e_value": port_gate_status["e_value"],
            "effective_independent_strategies_erank": erank_info["erank"],
            "erank_verdict": erank_info["verdict"],
            "sharpe_annualization_periods": periods_per_year,
        },
        "map_elites_final": last_archive_summary,
        "roversi_gate": gate.summary(),
        "portfolio_vs_benchmark_gate": port_gate_status,
        "thin_rn_floor": {
            "reserve_pct": allocator.rn_floor_reserve,
            "events_triggered": len(allocator.rn_events),
        },
    }

    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(int(seed), "panel")
    receipt = build_ascent_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-ascent-panel-seed-{int(seed)}",
        empirical_scope=ASCENT_PANEL_SCOPE,
        attestation_level="self_signed",
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n"
        target.write_text(rendered, encoding="utf-8")

    return receipt
