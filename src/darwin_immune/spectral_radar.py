"""Metaventions BoundaryCore v0.5.0: Cross-Family Spectral Contagion Radar.

Pure Python 3.10+ stdlib only (zero external runtime dependencies, zero
numpy/scipy). Reuses exact symmetric Jacobi eigensolver, SVDCollapseSensor,
EffectiveDimensionReport, and AnchorDriftGuard from v3_tomography.py, and
RFC 8785 JCS + RFC 8032 Ed25519 signing/verification from mlock_bridge.py.

Core primitives:
  - compute_subspace_alignment(matrix_a, matrix_b, k=3): principal angles and
    mean squared cosine (C_spec in [0, 1]) between top-k orthonormal singular
    subspaces.
  - marchenko_pastur_bulk_edge(n_samples, n_features, sigma_sq=1.0): exact
    Marchenko-Pastur upper bulk edge lambda_plus and spike excursion ratio.
  - SpectralContagionRadar: evaluates K >= 2 families (AI model fleets or
    financial factor baskets) for pooled/per-family Roy-Vetterli eRank,
    pairwise contagion matrix C_spec, Joint RMS Spread Illusion detection,
    and Unified Rank-per-Dollar pruning recommendations.
  - Signed receipt envelope (schema_version="boundarycore.spectral_radar.v0.1")
    with RFC 8785 JCS, RFC 8032 Ed25519, pqc_reserved_alg="ML-DSA-65", and
    fail-closed verify_spectral_radar_receipt().
  - Deterministic 2-track benchmark + 100 null controls + 25 injected contagion
    trials with exact pure-stdlib Fisher test and Wilson 95% CI.
"""

from __future__ import annotations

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
from .v3_tomography import (
    AnchorDriftGuard,
    AnchorDriftReport,
    EffectiveDimensionReport,
    SVDCollapseSensor,
    effective_dimension_from_svd,
    jacobi_eigen_symmetric,
    singular_values_stdlib,
)

SPECTRAL_RADAR_SCHEMA_VERSION = "boundarycore.spectral_radar.v0.1"
SPECTRAL_RADAR_EMPIRICAL_SCOPE = "deterministic_local_benchmark"
SPECTRAL_VERDICTS = ("HEALTHY", "WATCH", "CONTAGION_WARNING", "RANK1_COLLAPSE")


# ---------------------------------------------------------------------------
# Pure-stdlib validation, linear algebra, and exact statistics helpers
# ---------------------------------------------------------------------------


def _validate_rect_matrix(
    matrix: Sequence[Sequence[float]],
    name: str = "matrix",
) -> list[list[float]]:
    if not matrix:
        raise ValueError(f"{name} must contain at least one row")
    rows: list[list[float]] = []
    expected_cols: int | None = None
    for idx, row in enumerate(matrix):
        vals = [float(v) for v in row]
        if not vals:
            raise ValueError(f"{name} row {idx} must be non-empty")
        if expected_cols is None:
            expected_cols = len(vals)
        elif len(vals) != expected_cols:
            raise ValueError(
                f"{name} must be rectangular: row {idx} has {len(vals)} cols, expected {expected_cols}"
            )
        for v in vals:
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite value at row {idx}")
        rows.append(vals)
    return rows


def _center_rows(rows: list[list[float]]) -> list[list[float]]:
    m = len(rows)
    if m <= 1:
        return [list(r) for r in rows]
    n = len(rows[0])
    means = [sum(r[c] for r in rows) / m for c in range(n)]
    return [[r[c] - means[c] for c in range(n)] for r in rows]


def _rms_radius(rows: Sequence[Sequence[float]]) -> float:
    m = len(rows)
    if m == 0:
        return 0.0
    n = len(rows[0])
    centroid = [sum(r[c] for r in rows) / m for c in range(n)]
    sq_sum = 0.0
    for r in rows:
        for c in range(n):
            diff = r[c] - centroid[c]
            sq_sum += diff * diff
    return math.sqrt(sq_sum / m)


def _gram_right(rows: list[list[float]]) -> list[list[float]]:
    n = len(rows[0])
    gram = [[0.0] * n for _ in range(n)]
    for r in rows:
        for i in range(n):
            ri = r[i]
            if ri == 0.0:
                continue
            gi = gram[i]
            for j in range(i, n):
                gi[j] += ri * r[j]
    for i in range(n):
        for j in range(i + 1, n):
            gram[j][i] = gram[i][j]
    return gram


def _gram_left(rows: list[list[float]]) -> list[list[float]]:
    m = len(rows)
    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        ri = rows[i]
        for j in range(i, m):
            rj = rows[j]
            dot = sum(a * b for a, b in zip(ri, rj))
            gram[i][j] = dot
            gram[j][i] = dot
    return gram


def _orthonormalize_columns(cols: list[list[float]]) -> list[list[float]]:
    """Modified Gram-Schmidt orthonormalization of column vectors."""
    ortho: list[list[float]] = []
    for vec in cols:
        w = list(vec)
        for q in ortho:
            dot = sum(a * b for a, b in zip(w, q))
            for idx in range(len(w)):
                w[idx] -= dot * q[idx]
        norm = math.sqrt(sum(v * v for v in w))
        if norm > 1e-12:
            ortho.append([v / norm for v in w])
    return ortho


def _top_k_singular_subspace(
    rows: list[list[float]],
    k: int,
    *,
    mode: str = "right",
    center: bool = False,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> tuple[list[list[float]], int]:
    """Return top-k orthonormal singular vectors as a list of length-d column vectors.

    Only retains directions with strictly positive singular values above a
    numerical noise floor so rank-deficient nullspace eigenvectors cannot
    introduce spurious subspace alignment.
    """
    work = _center_rows(rows) if center else rows
    m = len(work)
    n = len(work[0])

    if mode == "right":
        if m >= n:
            gram = _gram_right(work)
            eigvals, eigvecs, _ = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
            max_eig = max((e for e in eigvals if e > 0.0), default=0.0)
            if max_eig <= 1e-28:
                return [], 0
            floor = max(max_eig * 1e-10, 1e-24)
            rank = sum(1 for e in eigvals if e > floor)
            take = min(k, rank)
            cols = [[eigvecs[r][c] for r in range(n)] for c in range(take)]
            return _orthonormalize_columns(cols), rank

        gram = _gram_left(work)
        eigvals, eigvecs, _ = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
        max_eig = max((e for e in eigvals if e > 0.0), default=0.0)
        if max_eig <= 1e-28:
            return [], 0
        floor = max(max_eig * 1e-10, 1e-24)
        rank = sum(1 for e in eigvals if e > floor)
        take = min(k, rank)
        cols = []
        for c in range(take):
            sigma = math.sqrt(eigvals[c])
            vec = [0.0] * n
            for r in range(m):
                u_rc = eigvecs[r][c]
                row_r = work[r]
                for j in range(n):
                    vec[j] += row_r[j] * u_rc
            cols.append([v / sigma for v in vec])
        return _orthonormalize_columns(cols), rank

    if mode == "left":
        if m <= n:
            gram = _gram_left(work)
            eigvals, eigvecs, _ = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
            max_eig = max((e for e in eigvals if e > 0.0), default=0.0)
            if max_eig <= 1e-28:
                return [], 0
            floor = max(max_eig * 1e-10, 1e-24)
            rank = sum(1 for e in eigvals if e > floor)
            take = min(k, rank)
            cols = [[eigvecs[r][c] for r in range(m)] for c in range(take)]
            return _orthonormalize_columns(cols), rank

        gram = _gram_right(work)
        eigvals, eigvecs, _ = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
        max_eig = max((e for e in eigvals if e > 0.0), default=0.0)
        if max_eig <= 1e-28:
            return [], 0
        floor = max(max_eig * 1e-10, 1e-24)
        rank = sum(1 for e in eigvals if e > floor)
        take = min(k, rank)
        cols = []
        for c in range(take):
            sigma = math.sqrt(eigvals[c])
            v_col = [eigvecs[j][c] for j in range(n)]
            vec = [sum(work[r][j] * v_col[j] for j in range(n)) / sigma for r in range(m)]
            cols.append(vec)
        return _orthonormalize_columns(cols), rank

    raise ValueError(f"Unsupported subspace mode: {mode!r}; expected 'right', 'left', or 'auto'")


def _alignment_from_subspaces(
    q_a: list[list[float]],
    q_b: list[list[float]],
    rank_a: int,
    rank_b: int,
    *,
    k_requested: int,
    mode: str,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> SubspaceAlignmentReport:
    if not q_a or not q_b:
        return SubspaceAlignmentReport(
            k_requested=k_requested,
            k_effective=0,
            rank_a=rank_a,
            rank_b=rank_b,
            mode=mode,
            cosines=(),
            max_cos=0.0,
            mean_cos_sq=0.0,
            principal_angles_deg=(),
        )

    cross = [
        [sum(qa_i[d] * qb_j[d] for d in range(len(qa_i))) for qb_j in q_b]
        for qa_i in q_a
    ]
    svals, _, _ = singular_values_stdlib(cross, center=False, tol=tol, max_sweeps=max_sweeps)
    cosines = tuple(round(max(0.0, min(1.0, float(s))), 10) for s in svals)
    max_cos = cosines[0] if cosines else 0.0
    mean_cos_sq = sum(c * c for c in cosines) / len(cosines) if cosines else 0.0
    angles = tuple(round(math.degrees(math.acos(max(0.0, min(1.0, c)))), 6) for c in cosines)
    return SubspaceAlignmentReport(
        k_requested=k_requested,
        k_effective=len(cosines),
        rank_a=rank_a,
        rank_b=rank_b,
        mode=mode,
        cosines=cosines,
        max_cos=round(max_cos, 8),
        mean_cos_sq=round(max(0.0, min(1.0, mean_cos_sq)), 8),
        principal_angles_deg=angles,
    )


def _sample_correlation_matrix(rows: list[list[float]]) -> list[list[float]]:
    """Compute sample Pearson correlation matrix across columns."""
    m = len(rows)
    n = len(rows[0])
    means = [sum(r[c] for r in rows) / m for c in range(n)]
    stds = []
    for c in range(n):
        var = sum((r[c] - means[c]) ** 2 for r in rows) / max(1, m - 1)
        stds.append(math.sqrt(var) if var > 1e-24 else 0.0)
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        corr[i][i] = 1.0 if stds[i] > 0.0 else 0.0
        for j in range(i + 1, n):
            if stds[i] == 0.0 or stds[j] == 0.0:
                val = 0.0
            else:
                cov = sum((r[i] - means[i]) * (r[j] - means[j]) for r in rows) / max(1, m - 1)
                val = max(-1.0, min(1.0, cov / (stds[i] * stds[j])))
            corr[i][j] = val
            corr[j][i] = val
    return corr


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> dict[str, float]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")
    p_hat = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total) / denom
    return {
        "successes": int(successes),
        "total": int(total),
        "rate": round(p_hat, 8),
        "lower_95": round(max(0.0, center - margin), 8),
        "upper_95": round(min(1.0, center + margin), 8),
    }


def _log_hypergeom_pmf(x: int, r1: int, r2: int, c1: int, c2: int) -> float:
    n = r1 + r2
    return (
        math.lgamma(r1 + 1)
        + math.lgamma(r2 + 1)
        + math.lgamma(c1 + 1)
        + math.lgamma(c2 + 1)
        - math.lgamma(n + 1)
        - math.lgamma(x + 1)
        - math.lgamma(r1 - x + 1)
        - math.lgamma(c1 - x + 1)
        - math.lgamma(r2 - c1 + x + 1)
    )


def fisher_exact_pvalue(
    a: int,
    b: int,
    c: int,
    d: int,
    *,
    alternative: str = "two-sided",
) -> float:
    """Compute exact Fisher p-value for a 2x2 contingency table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError("Contingency table counts must be non-negative")
    r1 = a + b
    r2 = c + d
    c1 = a + c
    c2 = b + d
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    log_p_obs = _log_hypergeom_pmf(a, r1, r2, c1, c2)
    p_obs = math.exp(log_p_obs)

    if alternative == "greater":
        total = sum(math.exp(_log_hypergeom_pmf(x, r1, r2, c1, c2)) for x in range(a, hi + 1))
    elif alternative == "less":
        total = sum(math.exp(_log_hypergeom_pmf(x, r1, r2, c1, c2)) for x in range(lo, a + 1))
    elif alternative == "two-sided":
        tol = 1e-12 * max(p_obs, 1e-300)
        total = 0.0
        for x in range(lo, hi + 1):
            px = math.exp(_log_hypergeom_pmf(x, r1, r2, c1, c2))
            if px <= p_obs + tol:
                total += px
    else:
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    return max(0.0, min(1.0, total))


def _normalized_eigen_spectrum(singular_values: Sequence[float]) -> tuple[float, ...]:
    eigs = [s * s for s in singular_values]
    total = sum(eigs)
    if total <= 1e-30:
        return tuple(0.0 for _ in eigs)
    return tuple(round(e / total, 8) for e in eigs)


def _format_sci(value: float) -> str:
    return f"{value:.3e}"


# ---------------------------------------------------------------------------
# Core Public Dataclasses & Math Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubspaceAlignmentReport:
    """Principal angles and cosine similarity between two top-k singular subspaces."""

    k_requested: int
    k_effective: int
    rank_a: int
    rank_b: int
    mode: str
    cosines: tuple[float, ...]
    max_cos: float
    mean_cos_sq: float
    principal_angles_deg: tuple[float, ...]


def compute_subspace_alignment(
    matrix_a: Sequence[Sequence[float]],
    matrix_b: Sequence[Sequence[float]],
    k: int = 3,
    *,
    mode: str = "auto",
    center: bool = False,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> SubspaceAlignmentReport:
    """Compute principal angles and C_spec (mean_cos_sq) between two matrices' top-k subspaces.

    Uses jacobi_eigen_symmetric (via v3_tomography.py) to compute thin orthonormal
    top-k singular subspaces Q_a and Q_b, then computes singular values of Q_a^T Q_b
    yielding cos(theta_1) >= ... >= cos(theta_r).
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    rows_a = _validate_rect_matrix(matrix_a, name="matrix_a")
    rows_b = _validate_rect_matrix(matrix_b, name="matrix_b")
    m_a, n_a = len(rows_a), len(rows_a[0])
    m_b, n_b = len(rows_b), len(rows_b[0])

    resolved_mode = mode
    if mode == "auto":
        if n_a == n_b:
            resolved_mode = "right"
        elif m_a == m_b:
            resolved_mode = "left"
        else:
            raise ValueError(
                f"Matrices must share either column count ({n_a} vs {n_b}) or row count ({m_a} vs {m_b})"
            )
    elif mode == "right":
        if n_a != n_b:
            raise ValueError(f"mode='right' requires matching columns, got {n_a} vs {n_b}")
    elif mode == "left":
        if m_a != m_b:
            raise ValueError(f"mode='left' requires matching rows, got {m_a} vs {m_b}")
    else:
        raise ValueError(f"Unsupported mode: {mode!r}; expected 'auto', 'right', or 'left'")

    q_a, rank_a = _top_k_singular_subspace(
        rows_a, k, mode=resolved_mode, center=center, tol=tol, max_sweeps=max_sweeps
    )
    q_b, rank_b = _top_k_singular_subspace(
        rows_b, k, mode=resolved_mode, center=center, tol=tol, max_sweeps=max_sweeps
    )
    return _alignment_from_subspaces(
        q_a,
        q_b,
        rank_a,
        rank_b,
        k_requested=k,
        mode=resolved_mode,
        tol=tol,
        max_sweeps=max_sweeps,
    )


@dataclass(frozen=True)
class MarchenkoPasturReport:
    """Exact Marchenko-Pastur bulk edge and optional signal-spike excursion ratio."""

    n_samples: int
    n_features: int
    aspect_ratio_gamma: float
    sigma_sq: float
    lambda_minus: float
    lambda_plus: float
    largest_eigenvalue: float | None = None
    bulk_edge_ratio: float | None = None
    signal_spike_detected: bool | None = None


def marchenko_pastur_bulk_edge(
    n_samples: int,
    n_features: int,
    sigma_sq: float = 1.0,
    *,
    largest_eigenvalue: float | None = None,
    spike_threshold: float = 1.0,
) -> MarchenkoPasturReport:
    """Compute exact Marchenko-Pastur upper/lower bulk edges and excursion ratio.

    lambda_plus = sigma_sq * (1 + sqrt(n_features / n_samples))^2
    lambda_minus = sigma_sq * max(0, 1 - sqrt(n_features / n_samples))^2
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features < 1:
        raise ValueError(f"n_features must be a positive integer, got {n_features!r}")
    sig2 = float(sigma_sq)
    if not math.isfinite(sig2) or sig2 < 0.0:
        raise ValueError(f"sigma_sq must be finite and non-negative, got {sigma_sq!r}")

    gamma = n_features / float(n_samples)
    root_g = math.sqrt(gamma)
    lam_plus = sig2 * ((1.0 + root_g) ** 2)
    lam_minus = sig2 * (max(0.0, 1.0 - root_g) ** 2)

    eig1: float | None = None
    ratio: float | None = None
    spike: bool | None = None
    if largest_eigenvalue is not None:
        eig1 = float(largest_eigenvalue)
        if not math.isfinite(eig1):
            raise ValueError(f"largest_eigenvalue must be finite, got {largest_eigenvalue!r}")
        if lam_plus > 0.0:
            ratio = eig1 / lam_plus
            spike = ratio > float(spike_threshold)
        else:
            ratio = 0.0 if eig1 <= 0.0 else float("inf")
            spike = eig1 > 0.0

    return MarchenkoPasturReport(
        n_samples=n_samples,
        n_features=n_features,
        aspect_ratio_gamma=round(gamma, 8),
        sigma_sq=round(sig2, 8),
        lambda_minus=round(lam_minus, 8),
        lambda_plus=round(lam_plus, 8),
        largest_eigenvalue=None if eig1 is None else round(eig1, 8),
        bulk_edge_ratio=None if ratio is None or not math.isfinite(ratio) else round(ratio, 8),
        signal_spike_detected=spike,
    )


@dataclass(frozen=True)
class FamilySpectralProfile:
    """Per-family spectral rank and dispersion summary."""

    family_name: str
    n_samples: int
    n_features: int
    effective_rank: float
    nominal_dim: int
    normalized_effective_rank: float
    principal_energy_concentration: float
    rms_spread: float
    svd_verdict: str


@dataclass(frozen=True)
class FamilyMarginalRank:
    """Sequential marginal effective rank and Rank-per-Dollar accounting."""

    family_name: str
    family_index: int
    usd_cost: float | None
    own_erank: float
    own_nominal_dim: int
    cumulative_erank: float
    marginal_erank: float
    marginal_rank_per_dollar: float | None
    marginal_rank_per_1k_usd: float | None
    is_redundant: bool
    prune_reason: str | None = None


@dataclass(frozen=True)
class UnifiedRankPerDollarReport:
    """Unified Rank-per-Dollar accounting and redundant family prune recommendations."""

    prune_marginal_threshold: float
    usd_costs_supplied: bool
    total_usd_cost: float
    pooled_erank: float
    pooled_nominal_dim: int
    rank_per_dollar: float | None
    rank_per_1k_usd: float | None
    family_contributions: tuple[FamilyMarginalRank, ...]
    prune_candidates: tuple[str, ...]
    estimated_usd_saved: float
    estimated_spend_saved_pct: float
    effective_dimension_report: EffectiveDimensionReport


@dataclass(frozen=True)
class SpectralContagionReport:
    """Full cross-family spectral contagion evaluation report."""

    verdict: str
    family_names: tuple[str, ...]
    family_count: int
    subspace_k: int
    pooled_shape: tuple[int, int]
    pooled_erank: float
    pooled_nominal_dim: int
    pooled_normalized_erank: float
    pooled_principal_energy: float
    pooled_singular_values: tuple[float, ...]
    normalized_eigen_spectrum: tuple[float, ...]
    pooled_rms_spread: float
    spread_shift_norm: float | None
    erank_drop_ratio: float | None
    contagion_matrix: tuple[tuple[float, ...], ...]
    mean_contagion_index: float
    max_contagion_index: float
    max_contagion_pair: tuple[str, str]
    marchenko_pastur: MarchenkoPasturReport
    anchor_drift_report: AnchorDriftReport | None
    anchor_rms_spread_illusion: bool
    spectral_rms_spread_illusion: bool
    rms_spread_illusion_detected: bool
    family_profiles: tuple[FamilySpectralProfile, ...]
    rank_per_dollar: UnifiedRankPerDollarReport
    reasons: tuple[str, ...] = field(default_factory=tuple)


class SpectralContagionRadar:
    """Cross-family spectral contagion and Unified Rank-per-Dollar detector.

    Evaluates K >= 2 families (AI model families or financial factor baskets)
    in a shared representation/exposure space without external dependencies.
    """

    def __init__(
        self,
        *,
        subspace_k: int = 3,
        center: bool = True,
        watch_contagion: float = 0.35,
        warning_contagion: float = 0.55,
        collapse_contagion: float = 0.80,
        watch_rank_ratio: float = 0.70,
        warning_rank_ratio: float = 0.50,
        collapse_rank_ratio: float = 0.32,
        warning_mp_ratio: float = 1.15,
        collapse_mp_ratio: float = 1.80,
        warning_principal_energy: float = 0.45,
        collapse_principal_energy: float = 0.70,
        spread_illusion_max_shift: float = 0.05,
        prune_marginal_threshold: float = 0.15,
        tol: float = 1e-12,
        max_sweeps: int = 100,
    ) -> None:
        if not isinstance(subspace_k, int) or isinstance(subspace_k, bool) or subspace_k < 1:
            raise ValueError(f"subspace_k must be a positive integer, got {subspace_k!r}")
        self.subspace_k = subspace_k
        self.center = bool(center)
        self.watch_contagion = float(watch_contagion)
        self.warning_contagion = float(warning_contagion)
        self.collapse_contagion = float(collapse_contagion)
        self.watch_rank_ratio = float(watch_rank_ratio)
        self.warning_rank_ratio = float(warning_rank_ratio)
        self.collapse_rank_ratio = float(collapse_rank_ratio)
        self.warning_mp_ratio = float(warning_mp_ratio)
        self.collapse_mp_ratio = float(collapse_mp_ratio)
        self.warning_principal_energy = float(warning_principal_energy)
        self.collapse_principal_energy = float(collapse_principal_energy)
        self.spread_illusion_max_shift = float(spread_illusion_max_shift)
        self.prune_marginal_threshold = float(prune_marginal_threshold)
        self.tol = float(tol)
        self.max_sweeps = int(max_sweeps)
        self._svd_sensor = SVDCollapseSensor(center=self.center, tol=self.tol, max_sweeps=self.max_sweeps)
        self._anchor_guard = AnchorDriftGuard()

    def evaluate(
        self,
        families: Mapping[str, Sequence[Sequence[float]]],
        *,
        usd_costs: Mapping[str, float] | None = None,
        baseline_anchors: Mapping[str, Sequence[Sequence[float]]] | Sequence[Sequence[float]] | None = None,
        baseline_pooled_erank: float | None = None,
        baseline_rms_spread: float | None = None,
    ) -> SpectralContagionReport:
        if not isinstance(families, Mapping) or len(families) < 2:
            raise ValueError("families must be a mapping with at least 2 named family matrices")

        names: list[str] = []
        mats: list[list[list[float]]] = []
        feature_dim: int | None = None
        for raw_name, raw_mat in families.items():
            clean_name = sanitize_text(str(raw_name))
            mat = _validate_rect_matrix(raw_mat, name=f"families[{clean_name}]")
            if feature_dim is None:
                feature_dim = len(mat[0])
            elif len(mat[0]) != feature_dim:
                raise ValueError(
                    f"All families must share the same feature dimension: "
                    f"{clean_name} has {len(mat[0])}, expected {feature_dim}"
                )
            names.append(clean_name)
            mats.append(mat)

        assert feature_dim is not None
        k_count = len(names)

        usd_supplied = usd_costs is not None
        costs: list[float | None] = []
        if usd_costs is not None:
            for nm in names:
                if nm not in usd_costs:
                    raise ValueError(f"usd_costs missing entry for family {nm!r}")
                cost_val = float(usd_costs[nm])
                if not math.isfinite(cost_val) or cost_val < 0.0:
                    raise ValueError(f"usd_costs[{nm!r}] must be finite and non-negative")
                costs.append(cost_val)
        else:
            costs = [None] * k_count

        # 1. Per-family spectral profiles and cached top-k right singular subspaces
        profiles: list[FamilySpectralProfile] = []
        subspaces: list[tuple[list[list[float]], int]] = []
        for nm, mat in zip(names, mats):
            svd_rep = self._svd_sensor.evaluate(mat, center=self.center)
            profiles.append(
                FamilySpectralProfile(
                    family_name=nm,
                    n_samples=len(mat),
                    n_features=feature_dim,
                    effective_rank=svd_rep.effective_rank,
                    nominal_dim=svd_rep.max_rank,
                    normalized_effective_rank=svd_rep.normalized_effective_rank,
                    principal_energy_concentration=svd_rep.principal_energy_concentration,
                    rms_spread=round(_rms_radius(mat), 8),
                    svd_verdict=svd_rep.verdict,
                )
            )
            q_sub, rank_sub = _top_k_singular_subspace(
                mat,
                self.subspace_k,
                mode="right",
                center=self.center,
                tol=self.tol,
                max_sweeps=self.max_sweeps,
            )
            subspaces.append((q_sub, rank_sub))

        # 2. Pooled spectral rank, eigenvalue spectrum, and Marchenko-Pastur spike ratio
        pooled_rows: list[list[float]] = []
        for mat in mats:
            pooled_rows.extend(mat)
        pooled_svd = self._svd_sensor.evaluate(pooled_rows, center=self.center)
        pooled_m = len(pooled_rows)
        pooled_rms = _rms_radius(pooled_rows)
        norm_spectrum = _normalized_eigen_spectrum(pooled_svd.singular_values)

        denom = float(pooled_m - 1) if (self.center and pooled_m > 1) else float(pooled_m)
        cov_eigs = [(s * s) / denom for s in pooled_svd.singular_values]
        # Pad covariance eigenvalues with zeros when pooled_m < feature_dim
        if len(cov_eigs) < feature_dim:
            cov_eigs.extend([0.0] * (feature_dim - len(cov_eigs)))
        sigma_sq = sum(cov_eigs) / float(feature_dim) if feature_dim > 0 else 0.0
        eig1 = cov_eigs[0] if cov_eigs else 0.0
        mp_report = marchenko_pastur_bulk_edge(
            pooled_m,
            feature_dim,
            sigma_sq=sigma_sq,
            largest_eigenvalue=eig1,
            spike_threshold=self.warning_mp_ratio,
        )

        # 3. Pairwise cross-family contagion matrix C_spec[i][j]
        c_matrix = [[1.0 if i == j else 0.0 for j in range(k_count)] for i in range(k_count)]
        pair_values: list[float] = []
        max_c = -1.0
        max_pair = (names[0], names[1])
        for i in range(k_count):
            q_i, rank_i = subspaces[i]
            for j in range(i + 1, k_count):
                q_j, rank_j = subspaces[j]
                align = _alignment_from_subspaces(
                    q_i,
                    q_j,
                    rank_i,
                    rank_j,
                    k_requested=self.subspace_k,
                    mode="right",
                    tol=self.tol,
                    max_sweeps=self.max_sweeps,
                )
                c_val = round(align.mean_cos_sq, 8)
                c_matrix[i][j] = c_val
                c_matrix[j][i] = c_val
                pair_values.append(c_val)
                if c_val > max_c:
                    max_c = c_val
                    max_pair = (names[i], names[j])
        mean_c = sum(pair_values) / len(pair_values) if pair_values else 0.0
        max_c = max(0.0, max_c)

        # 4. Joint RMS Spread Illusion check via AnchorDriftGuard + spectral diagnostics
        anchor_report: AnchorDriftReport | None = None
        spread_shift_norm: float | None = None
        if baseline_anchors is not None:
            if isinstance(baseline_anchors, Mapping):
                anchor_pool: list[list[float]] = []
                for nm in names:
                    if nm in baseline_anchors:
                        anchor_pool.extend(_validate_rect_matrix(baseline_anchors[nm], name=f"baseline_anchors[{nm}]"))
                if not anchor_pool:
                    for raw_a in baseline_anchors.values():
                        anchor_pool.extend(_validate_rect_matrix(raw_a, name="baseline_anchors"))
            else:
                anchor_pool = _validate_rect_matrix(baseline_anchors, name="baseline_anchors")
            anchor_report = self._anchor_guard.evaluate(anchor_pool, pooled_rows)
            spread_shift_norm = anchor_report.spread_shift_norm
        elif baseline_rms_spread is not None:
            base_rms = float(baseline_rms_spread)
            if base_rms > 1e-12:
                spread_shift_norm = abs(pooled_rms - base_rms) / base_rms
            else:
                spread_shift_norm = pooled_rms

        erank_drop_ratio: float | None = None
        if baseline_pooled_erank is not None and float(baseline_pooled_erank) > 1e-12:
            erank_drop_ratio = (float(baseline_pooled_erank) - pooled_svd.effective_rank) / float(baseline_pooled_erank)

        anchor_illusion = bool(anchor_report.rms_spread_illusion_detected) if anchor_report is not None else False
        mp_ratio = mp_report.bulk_edge_ratio or 0.0
        spectral_collapse_signal = (
            pooled_svd.normalized_effective_rank < self.warning_rank_ratio
            or pooled_svd.principal_energy_concentration >= self.warning_principal_energy
            or (mp_ratio >= self.warning_mp_ratio and mean_c >= self.warning_contagion)
            or (erank_drop_ratio is not None and erank_drop_ratio >= 0.40)
        )
        spectral_illusion = bool(
            spread_shift_norm is not None
            and spread_shift_norm <= self.spread_illusion_max_shift
            and spectral_collapse_signal
        )
        rms_illusion = bool(
            spread_shift_norm is not None
            and spread_shift_norm <= self.spread_illusion_max_shift
            and (anchor_illusion or spectral_collapse_signal)
        )

        # 5. Unified Rank-per-Dollar sequential marginal accounting
        contributions: list[FamilyMarginalRank] = []
        prune_candidates: list[str] = []
        saved_usd = 0.0
        cumulative_rows: list[list[float]] = []
        prev_erank = 0.0
        for idx, (nm, mat, prof, cost_val) in enumerate(zip(names, mats, profiles, costs)):
            cumulative_rows.extend(mat)
            if idx == 0:
                cum_erank = prof.effective_rank
            elif idx == k_count - 1:
                cum_erank = pooled_svd.effective_rank
            else:
                cum_svd = self._svd_sensor.evaluate(cumulative_rows, center=self.center)
                cum_erank = cum_svd.effective_rank
            marginal = cum_erank - prev_erank
            prev_erank = cum_erank
            is_redundant = idx > 0 and marginal < self.prune_marginal_threshold
            prune_reason: str | None = None
            if is_redundant:
                prune_candidates.append(nm)
                prune_reason = (
                    f"marginal_erank={marginal:.4f}<{self.prune_marginal_threshold:.2f}"
                )
                if cost_val is not None:
                    saved_usd += cost_val

            mrpd: float | None = None
            mrp1k: float | None = None
            if cost_val is not None and cost_val > 0.0:
                mrpd = round(marginal / cost_val, 8)
                mrp1k = round(marginal / (cost_val / 1000.0), 6)

            contributions.append(
                FamilyMarginalRank(
                    family_name=nm,
                    family_index=idx,
                    usd_cost=None if cost_val is None else round(cost_val, 2),
                    own_erank=round(prof.effective_rank, 8),
                    own_nominal_dim=prof.nominal_dim,
                    cumulative_erank=round(cum_erank, 8),
                    marginal_erank=round(marginal, 8),
                    marginal_rank_per_dollar=mrpd,
                    marginal_rank_per_1k_usd=mrp1k,
                    is_redundant=is_redundant,
                    prune_reason=prune_reason,
                )
            )

        total_usd = sum(c for c in costs if c is not None) if usd_supplied else 0.0
        rpd_total = round(pooled_svd.effective_rank / total_usd, 8) if total_usd > 0.0 else None
        rp1k_total = round(pooled_svd.effective_rank / (total_usd / 1000.0), 6) if total_usd > 0.0 else None
        saved_pct = round((saved_usd / total_usd) * 100.0, 2) if total_usd > 0.0 else 0.0
        eff_dim_report = effective_dimension_from_svd(pooled_svd)

        rank_per_dollar = UnifiedRankPerDollarReport(
            prune_marginal_threshold=self.prune_marginal_threshold,
            usd_costs_supplied=usd_supplied,
            total_usd_cost=round(total_usd, 2),
            pooled_erank=pooled_svd.effective_rank,
            pooled_nominal_dim=pooled_svd.max_rank,
            rank_per_dollar=rpd_total,
            rank_per_1k_usd=rp1k_total,
            family_contributions=tuple(contributions),
            prune_candidates=tuple(prune_candidates),
            estimated_usd_saved=round(saved_usd, 2),
            estimated_spend_saved_pct=saved_pct,
            effective_dimension_report=eff_dim_report,
        )

        # 6. Deterministic verdict classification
        reasons: list[str] = []
        collapse_hits: list[str] = []
        warning_hits: list[str] = []
        watch_hits: list[str] = []

        if pooled_svd.normalized_effective_rank < self.collapse_rank_ratio:
            collapse_hits.append(
                f"pooled_norm_erank={pooled_svd.normalized_effective_rank:.4f}<{self.collapse_rank_ratio:.2f}"
            )
        elif pooled_svd.normalized_effective_rank < self.warning_rank_ratio:
            warning_hits.append(
                f"pooled_norm_erank={pooled_svd.normalized_effective_rank:.4f}<{self.warning_rank_ratio:.2f}"
            )
        elif pooled_svd.normalized_effective_rank < self.watch_rank_ratio:
            watch_hits.append(
                f"pooled_norm_erank={pooled_svd.normalized_effective_rank:.4f}<{self.watch_rank_ratio:.2f}"
            )

        if pooled_svd.principal_energy_concentration >= self.collapse_principal_energy:
            collapse_hits.append(
                f"principal_energy={pooled_svd.principal_energy_concentration:.4f}>={self.collapse_principal_energy:.2f}"
            )
        elif (
            mp_ratio >= self.warning_mp_ratio
            and pooled_svd.principal_energy_concentration >= self.warning_principal_energy
        ):
            warning_hits.append(
                f"principal_energy={pooled_svd.principal_energy_concentration:.4f}_with_mp_ratio={mp_ratio:.4f}"
            )

        if mean_c >= self.collapse_contagion:
            collapse_hits.append(
                f"mean_contagion_index={mean_c:.4f}>={self.collapse_contagion:.2f}"
            )
        elif mean_c >= self.warning_contagion:
            warning_hits.append(
                f"mean_contagion_index={mean_c:.4f}>={self.warning_contagion:.2f}"
            )
        elif mean_c >= self.watch_contagion:
            watch_hits.append(
                f"mean_contagion_index={mean_c:.4f}>={self.watch_contagion:.2f}"
            )

        if max_c >= self.collapse_contagion and mp_ratio >= self.warning_mp_ratio:
            collapse_hits.append(
                f"max_contagion={max_c:.4f}_with_mp_ratio={mp_ratio:.4f}"
            )
        elif max_c >= self.warning_contagion + 0.15:
            warning_hits.append(
                f"max_contagion={max_c:.4f}>={self.warning_contagion + 0.15:.2f}"
            )

        if mp_ratio >= self.collapse_mp_ratio and (mean_c >= self.watch_contagion or max_c >= self.warning_contagion):
            collapse_hits.append(
                f"mp_bulk_ratio={mp_ratio:.4f}>={self.collapse_mp_ratio:.2f}"
            )
        elif mp_ratio >= self.warning_mp_ratio:
            watch_hits.append(
                f"mp_bulk_ratio={mp_ratio:.4f}>={self.warning_mp_ratio:.2f}"
            )

        if rms_illusion:
            warning_hits.append(
                f"rms_spread_illusion_detected(spread_shift={spread_shift_norm:.4f})"
            )

        if anchor_report is not None and anchor_report.verdict != "ALLOW":
            watch_hits.append(f"anchor_drift_verdict={anchor_report.verdict}")

        if collapse_hits:
            verdict = "RANK1_COLLAPSE"
            reasons.extend(collapse_hits + warning_hits)
        elif warning_hits:
            verdict = "CONTAGION_WARNING"
            reasons.extend(warning_hits + watch_hits)
        elif watch_hits:
            verdict = "WATCH"
            reasons.extend(watch_hits)
        else:
            verdict = "HEALTHY"
            reasons.append("cross_family_subspaces_diverse_and_full_rank")

        return SpectralContagionReport(
            verdict=verdict,
            family_names=tuple(names),
            family_count=k_count,
            subspace_k=self.subspace_k,
            pooled_shape=(pooled_m, feature_dim),
            pooled_erank=pooled_svd.effective_rank,
            pooled_nominal_dim=pooled_svd.max_rank,
            pooled_normalized_erank=pooled_svd.normalized_effective_rank,
            pooled_principal_energy=pooled_svd.principal_energy_concentration,
            pooled_singular_values=pooled_svd.singular_values,
            normalized_eigen_spectrum=norm_spectrum,
            pooled_rms_spread=round(pooled_rms, 8),
            spread_shift_norm=None if spread_shift_norm is None else round(spread_shift_norm, 8),
            erank_drop_ratio=None if erank_drop_ratio is None else round(erank_drop_ratio, 8),
            contagion_matrix=tuple(tuple(row) for row in c_matrix),
            mean_contagion_index=round(mean_c, 8),
            max_contagion_index=round(max_c, 8),
            max_contagion_pair=max_pair,
            marchenko_pastur=mp_report,
            anchor_drift_report=anchor_report,
            anchor_rms_spread_illusion=anchor_illusion,
            spectral_rms_spread_illusion=spectral_illusion,
            rms_spread_illusion_detected=rms_illusion,
            family_profiles=tuple(profiles),
            rank_per_dollar=rank_per_dollar,
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Signed Receipt Builder & Fail-Closed Offline Verifier
# ---------------------------------------------------------------------------


def _default_signing_seed(seed: int) -> bytes:
    return hashlib.sha256(f"{SPECTRAL_RADAR_SCHEMA_VERSION}:seed={seed}".encode("utf-8")).digest()


def build_spectral_radar_receipt(
    payload: Mapping[str, Any],
    *,
    signing_seed: bytes,
    key_id: str = "boundarycore-spectral-radar-local",
    empirical_scope: str = SPECTRAL_RADAR_EMPIRICAL_SCOPE,
    attestation_level: str = "self_signed",
) -> dict[str, Any]:
    """Wrap a spectral radar payload in a JCS + Ed25519 signed receipt."""
    body: dict[str, Any] = {
        k: v
        for k, v in to_dict(payload).items()
        if k not in ("schema_version", "content_sha256", "crypto_envelope", "scope_and_non_leakage")
    }
    receipt: dict[str, Any] = {
        "schema_version": SPECTRAL_RADAR_SCHEMA_VERSION,
        "scope_and_non_leakage": {
            "proves_byte_commitment_only": True,
            "empirical_scope": sanitize_text(str(empirical_scope)),
        },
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


def verify_spectral_radar_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
    *,
    pinned_pub_b64: str | None = None,
) -> dict[str, Any]:
    """Verify a boundarycore.spectral_radar.v0.1 signed receipt fail-closed."""
    errors: list[str] = []
    source_path: str | None = None
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        source_path = str(p)
        try:
            raw_text = p.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "valid": False,
                "schema_version": None,
                "content_sha256": None,
                "attestation_mode": "invalid",
                "source_path": source_path,
                "errors": [f"failed to load JSON receipt: {exc}"],
            }
    elif isinstance(receipt_or_path, Mapping):
        data = dict(receipt_or_path)
    else:
        return {
            "valid": False,
            "schema_version": None,
            "content_sha256": None,
            "attestation_mode": "invalid",
            "source_path": source_path,
            "errors": ["receipt must be a JSON object mapping or file path"],
        }

    schema_version = data.get("schema_version")
    if schema_version != SPECTRAL_RADAR_SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {SPECTRAL_RADAR_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    scope = data.get("scope_and_non_leakage")
    if not isinstance(scope, Mapping):
        errors.append("scope_and_non_leakage: missing required object")
    else:
        if scope.get("proves_byte_commitment_only") is not True:
            errors.append("scope_and_non_leakage.proves_byte_commitment_only: must be true")
        if not isinstance(scope.get("empirical_scope"), str) or not scope.get("empirical_scope"):
            errors.append("scope_and_non_leakage.empirical_scope: must be non-empty string")

    claimed_sha = data.get("content_sha256")
    computed_sha: str | None = None
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        errors.append("content_sha256: missing or invalid 64-char hex digest")
    else:
        unsigned_body = {
            k: v for k, v in data.items() if k not in ("content_sha256", "crypto_envelope")
        }
        try:
            computed_sha = jcs_sha256_canonical(unsigned_body)
            if computed_sha != claimed_sha:
                errors.append(
                    f"content_sha256: mismatch (expected {claimed_sha}, computed {computed_sha})"
                )
        except (TypeError, ValueError) as exc:
            errors.append(f"content_sha256: canonicalization failed ({exc})")

    envelope = data.get("crypto_envelope")
    attestation_mode = "pinned_key" if pinned_pub_b64 is not None else "self_signed"
    if not isinstance(envelope, Mapping):
        errors.append("crypto_envelope: missing required object")
    else:
        if envelope.get("pqc_reserved_alg") != PQC_RESERVED_ALG:
            errors.append(
                f"crypto_envelope.pqc_reserved_alg: expected {PQC_RESERVED_ALG!r}, got {envelope.get('pqc_reserved_alg')!r}"
            )
        pub_b64 = pinned_pub_b64 if pinned_pub_b64 is not None else envelope.get("public_key_b64")
        env_ok, env_errors = verify_ed25519_envelope(data, envelope, str(pub_b64 or ""))
        if not env_ok:
            errors.extend(env_errors)

    return {
        "valid": len(errors) == 0,
        "schema_version": schema_version,
        "content_sha256": claimed_sha if isinstance(claimed_sha, str) else computed_sha,
        "computed_content_sha256": computed_sha,
        "pqc_reserved_alg": envelope.get("pqc_reserved_alg") if isinstance(envelope, Mapping) else None,
        "public_key_b64": envelope.get("public_key_b64") if isinstance(envelope, Mapping) else None,
        "attestation_mode": attestation_mode,
        "source_path": source_path,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Deterministic 2-Track Benchmark + 100 Null Controls + 25 Contagion Trials
# ---------------------------------------------------------------------------


def _generate_random_orthonormal_basis(
    rng: random.Random,
    dim: int,
    k: int,
) -> list[list[float]]:
    raw = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(k)]
    return _orthonormalize_columns(raw)


def _generate_diverse_fleet(
    rng: random.Random,
    *,
    turns: int = 60,
    dim: int = 12,
    family_names: Sequence[str] = (
        "family_alpha_frontier",
        "family_beta_reasoning",
        "family_gamma_coding",
        "family_delta_analyst",
    ),
    noise_std: float = 0.20,
    signal_std: float = 1.0,
) -> dict[str, list[list[float]]]:
    """Generate K families occupying disjoint 3D subspaces in R^dim."""
    block = dim // len(family_names)
    fleet: dict[str, list[list[float]]] = {}
    for idx, nm in enumerate(family_names):
        start = idx * block
        rows: list[list[float]] = []
        for _ in range(turns):
            vec = [rng.gauss(0.0, noise_std) for _ in range(dim)]
            for d_off in range(block):
                vec[start + d_off] += rng.gauss(0.0, signal_std)
            rows.append(vec)
        fleet[nm] = rows
    return fleet


def _inject_echo_contagion(
    rng: random.Random,
    baseline_fleet: Mapping[str, list[list[float]]],
    *,
    mixing_rho: float = 0.90,
    target_rms_scale: float = 1.008,
    teacher_basis: list[list[float]] | None = None,
) -> dict[str, list[list[float]]]:
    """Inject hidden shared 3D teacher distillation while locking RMS spread <= 2%."""
    first_mat = next(iter(baseline_fleet.values()))
    turns = len(first_mat)
    dim = len(first_mat[0])
    basis = teacher_basis if teacher_basis is not None else _generate_random_orthonormal_basis(rng, dim, 3)
    # Anisotropic distillation teacher profile: strong primary mode + 2 phrasing/reasoning modes
    mode_scales = (1.0, 0.28, 0.16)
    residual_scale = math.sqrt(max(0.0, 1.0 - mixing_rho * mixing_rho))

    contagion_fleet: dict[str, list[list[float]]] = {}
    for nm, base_mat in baseline_fleet.items():
        base_rms = _rms_radius(base_mat)
        # Generate shared teacher draws per family (distinct samples in the SAME 3D subspace)
        mixed_rows: list[list[float]] = []
        for t in range(turns):
            coeffs = [rng.gauss(0.0, s) for s in mode_scales]
            raw_t = [sum(coeffs[j] * basis[j][d] for j in range(3)) for d in range(dim)]
            row = [
                mixing_rho * raw_t[d] + residual_scale * (base_mat[t][d] / max(base_rms, 1e-12))
                for d in range(dim)
            ]
            mixed_rows.append(row)
        # Exact RMS spread matching within <= 2% (deterministic slight shift target_rms_scale)
        cur_rms = _rms_radius(mixed_rows)
        if cur_rms > 1e-12:
            gain = (base_rms * target_rms_scale) / cur_rms
            mixed_rows = [[v * gain for v in row] for row in mixed_rows]
        contagion_fleet[nm] = mixed_rows
    return contagion_fleet


def _build_redundant_wrapper_fleet(
    rng: random.Random,
    *,
    turns: int = 60,
    dim: int = 12,
) -> tuple[dict[str, list[list[float]]], dict[str, float]]:
    """Build 4-family fleet where family 4 is a distilled wrapper of family 1."""
    base = _generate_diverse_fleet(
        rng,
        turns=turns,
        dim=dim,
        family_names=(
            "family_alpha_frontier",
            "family_beta_reasoning",
            "family_gamma_coding",
            "family_delta_wrapper",
        ),
    )
    alpha = base["family_alpha_frontier"]
    wrapper: list[list[float]] = []
    for row in alpha:
        wrapper.append([0.985 * v + rng.gauss(0.0, 0.06) for v in row])
    base["family_delta_wrapper"] = wrapper
    usd_costs = {
        "family_alpha_frontier": 12000.0,
        "family_beta_reasoning": 9500.0,
        "family_gamma_coding": 7500.0,
        "family_delta_wrapper": 6000.0,
    }
    return base, usd_costs


def _run_track1_ai_fleet(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    radar = SpectralContagionRadar(subspace_k=3, center=True)

    healthy_costs = {
        "family_alpha_frontier": 12000.0,
        "family_beta_reasoning": 9500.0,
        "family_gamma_coding": 7500.0,
        "family_delta_analyst": 6000.0,
    }
    healthy_fleet = _generate_diverse_fleet(rng, turns=60, dim=12)
    healthy_report = radar.evaluate(healthy_fleet, usd_costs=healthy_costs)

    teacher_basis = _generate_random_orthonormal_basis(rng, 12, 3)
    illusion_fleet = _inject_echo_contagion(
        rng,
        healthy_fleet,
        mixing_rho=0.98,
        target_rms_scale=1.008,
        teacher_basis=teacher_basis,
    )
    illusion_report = radar.evaluate(
        illusion_fleet,
        usd_costs=healthy_costs,
        baseline_anchors=healthy_fleet,
        baseline_pooled_erank=healthy_report.pooled_erank,
        baseline_rms_spread=healthy_report.pooled_rms_spread,
    )

    erank_collapse_pct = (
        (healthy_report.pooled_erank - illusion_report.pooled_erank)
        / healthy_report.pooled_erank
        * 100.0
    )

    # Unified Rank-per-Dollar pruning demo (3 independent + 1 hidden wrapper clone)
    wrapper_rng = random.Random(seed + 1000)
    wrapper_fleet, wrapper_costs = _build_redundant_wrapper_fleet(wrapper_rng, turns=60, dim=12)
    wrapper_report = radar.evaluate(wrapper_fleet, usd_costs=wrapper_costs)

    # 100 Clean Diverse Null Controls (N=100)
    null_false_alarms = 0
    null_verdicts: dict[str, int] = {}
    null_max_c_seen = 0.0
    null_min_erank_seen = 12.0
    for i in range(100):
        n_rng = random.Random(seed + 10000 + i)
        nf = _generate_diverse_fleet(n_rng, turns=60, dim=12)
        nr = radar.evaluate(nf)
        null_verdicts[nr.verdict] = null_verdicts.get(nr.verdict, 0) + 1
        null_max_c_seen = max(null_max_c_seen, nr.max_contagion_index)
        null_min_erank_seen = min(null_min_erank_seen, nr.pooled_erank)
        if nr.verdict != "HEALTHY":
            null_false_alarms += 1

    # 25 Injected Contagion Trials (varying severity rho in [0.80, 0.95])
    contagion_detected = 0
    contagion_verdicts: dict[str, int] = {}
    contagion_min_c_seen = 1.0
    contagion_illusion_flags = 0
    for i in range(25):
        c_rng = random.Random(seed + 20000 + i)
        base_f = _generate_diverse_fleet(c_rng, turns=60, dim=12)
        base_r = radar.evaluate(base_f)
        rho = 0.80 + (0.15 * (i / 24.0))
        basis = _generate_random_orthonormal_basis(c_rng, 12, 3)
        inj_f = _inject_echo_contagion(
            c_rng,
            base_f,
            mixing_rho=rho,
            target_rms_scale=1.005 + 0.01 * ((i % 3) - 1),
            teacher_basis=basis,
        )
        inj_r = radar.evaluate(
            inj_f,
            baseline_anchors=base_f,
            baseline_pooled_erank=base_r.pooled_erank,
            baseline_rms_spread=base_r.pooled_rms_spread,
        )
        contagion_verdicts[inj_r.verdict] = contagion_verdicts.get(inj_r.verdict, 0) + 1
        contagion_min_c_seen = min(contagion_min_c_seen, inj_r.mean_contagion_index)
        if inj_r.rms_spread_illusion_detected:
            contagion_illusion_flags += 1
        if inj_r.verdict in ("CONTAGION_WARNING", "RANK1_COLLAPSE"):
            contagion_detected += 1

    null_wilson = wilson_confidence_interval(null_false_alarms, 100)
    detect_wilson = wilson_confidence_interval(contagion_detected, 25)
    p_fisher = fisher_exact_pvalue(
        contagion_detected,
        25 - contagion_detected,
        null_false_alarms,
        100 - null_false_alarms,
        alternative="two-sided",
    )

    return {
        "track": "ai_fleet_contagion",
        "config": {
            "family_count": 4,
            "turns_per_family": 60,
            "representation_dim": 12,
            "subspace_k": 3,
            "null_controls": 100,
            "injected_contagion_trials": 25,
        },
        "healthy_fleet": to_dict(healthy_report),
        "illusion_fleet": to_dict(illusion_report),
        "comparison": {
            "healthy_erank": healthy_report.pooled_erank,
            "illusion_erank": illusion_report.pooled_erank,
            "erank_collapse_pct": round(erank_collapse_pct, 2),
            "healthy_mean_contagion_cspec": healthy_report.mean_contagion_index,
            "illusion_mean_contagion_cspec": illusion_report.mean_contagion_index,
            "healthy_max_contagion_cspec": healthy_report.max_contagion_index,
            "illusion_max_contagion_cspec": illusion_report.max_contagion_index,
            "healthy_mp_bulk_ratio": healthy_report.marchenko_pastur.bulk_edge_ratio,
            "illusion_mp_bulk_ratio": illusion_report.marchenko_pastur.bulk_edge_ratio,
            "rms_spread_shift_norm": illusion_report.spread_shift_norm,
            "rms_spread_shift_pct": round((illusion_report.spread_shift_norm or 0.0) * 100.0, 4),
            "rms_spread_illusion_detected": illusion_report.rms_spread_illusion_detected,
            "anchor_rms_spread_illusion": illusion_report.anchor_rms_spread_illusion,
            "spectral_rms_spread_illusion": illusion_report.spectral_rms_spread_illusion,
        },
        "rank_per_dollar_prune_demo": to_dict(wrapper_report.rank_per_dollar),
        "rank_per_dollar_prune_verdict": wrapper_report.verdict,
        "statistical_validation": {
            "null_controls_total": 100,
            "null_false_alarms": null_false_alarms,
            "null_verdict_counts": null_verdicts,
            "null_wilson_95_ci": null_wilson,
            "null_max_contagion_observed": round(null_max_c_seen, 6),
            "null_min_erank_observed": round(null_min_erank_seen, 6),
            "contagion_trials_total": 25,
            "contagion_detected": contagion_detected,
            "contagion_verdict_counts": contagion_verdicts,
            "contagion_detection_wilson_95_ci": detect_wilson,
            "contagion_min_mean_cspec_observed": round(contagion_min_c_seen, 6),
            "contagion_rms_spread_illusion_flags": contagion_illusion_flags,
            "fisher_exact_two_sided_p": p_fisher,
            "fisher_exact_two_sided_p_str": _format_sci(p_fisher),
        },
    }


def _first_sustained_index(flags: Sequence[bool], streak: int = 2) -> int | None:
    run = 0
    for idx, flag in enumerate(flags):
        if flag:
            run += 1
            if run >= streak:
                return idx - streak + 1
        else:
            run = 0
    return None


def _run_track2_factor_crowding(seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 50000)
    factor_names = ("value", "momentum", "quality", "low_vol", "size")
    n_factors = len(factor_names)
    window_size = 24
    n_windows = 120
    n_bars = window_size + n_windows - 1  # 143 bars -> exactly 120 rolling windows
    exposure_dim = 10

    # Generate factor returns and 10-asset sub-sleeve exposure matrices per bar.
    # Regimes across bars (window w covers [w, w + window_size - 1]):
    # - Diversified normal (bars 0..54): low common loading (0.12), factor vol 1.00%
    # - Pre-drawdown quiet crowding buildup (bars 55..79): smooth ramp 0.12 -> 0.88
    #   along the variance-preserving curve (gentle 5% vol compression typical of
    #   calm pre-unwind positioning) so realized portfolio vol stays below 2-sigma
    # - Crowded calm plateau (bars 80..109): all 5 factors jammed at common loading 0.88
    #   while realized portfolio vol stays calm; MP bulk edge and C_spec spike clearly
    # - Drawdown / unwind shock (bars 110..142): common loading 0.92 + vol spike (2.6x)
    factor_returns: list[list[float]] = []
    # Fixed orthogonal asset signatures per factor for sub-sleeve exposures
    factor_sigs = _generate_random_orthonormal_basis(rng, exposure_dim, n_factors)
    shared_unwind_sig = [1.0 / math.sqrt(exposure_dim)] * exposure_dim
    # Bar-level factor exposure vectors (bar -> factor -> 10-dim exposure)
    factor_exposures_by_bar: list[list[list[float]]] = []
    base_common = 0.12
    base_factor_vol = 0.010
    base_port_factor = math.sqrt((1.0 + (n_factors - 1) * base_common * base_common) / n_factors)

    for bar in range(n_bars):
        if bar < 55:
            common_load = base_common
            vol_scale = base_factor_vol
        elif bar < 80:
            # Smooth variance-preserving quiet crowding buildup (25 bars)
            prog = (bar - 55) / 24.0
            common_load = base_common + (0.88 - base_common) * prog
            cur_port_factor = math.sqrt((1.0 + (n_factors - 1) * common_load * common_load) / n_factors)
            vol_scale = base_factor_vol * (base_port_factor / cur_port_factor) * (1.0 - 0.10 * prog)
        elif bar < 110:
            # Crowded calm plateau (30 bars) before forced-liquidation unwind
            common_load = 0.88
            cur_port_factor = math.sqrt((1.0 + (n_factors - 1) * common_load * common_load) / n_factors)
            vol_scale = base_factor_vol * (base_port_factor / cur_port_factor) * 0.90
        else:
            # Forced-liquidation unwind / volatility shock
            common_load = 0.92
            vol_scale = 0.026

        idio_load = math.sqrt(max(0.0, 1.0 - common_load * common_load))
        market_shock = rng.gauss(0.0, 1.0)
        ret_row: list[float] = []
        exp_row: list[list[float]] = []
        for f_idx in range(n_factors):
            idio_shock = rng.gauss(0.0, 1.0)
            r_val = vol_scale * (common_load * market_shock + idio_load * idio_shock)
            ret_row.append(r_val)
            # Exposure vector blends factor's own signature with shared unwind axis
            sig_f = factor_sigs[f_idx]
            scale_sig = 1.0 + 0.15 * rng.gauss(0.0, 1.0)
            e_vec = [
                scale_sig * (common_load * shared_unwind_sig[d] + idio_load * sig_f[d])
                + rng.gauss(0.0, 0.04)
                for d in range(exposure_dim)
            ]
            exp_row.append(e_vec)
        factor_returns.append(ret_row)
        factor_exposures_by_bar.append(exp_row)

    radar = SpectralContagionRadar(subspace_k=2, center=True)
    window_records: list[dict[str, Any]] = []
    port_vols: list[float] = []
    mp_ratios: list[float] = []
    cspec_means: list[float] = []

    diversified_snapshot: dict[str, Any] | None = None
    crowding_snapshot: dict[str, Any] | None = None

    for w in range(n_windows):
        ret_win = factor_returns[w : w + window_size]
        # Equal-weight 5-factor portfolio rolling realized volatility
        port_rets = [sum(row) / n_factors for row in ret_win]
        p_mean = sum(port_rets) / window_size
        p_vol = math.sqrt(sum((r - p_mean) ** 2 for r in port_rets) / (window_size - 1))

        # Exact 5x5 factor correlation matrix + Marchenko-Pastur bulk edge
        corr = _sample_correlation_matrix(ret_win)
        eigvals, _, _ = jacobi_eigen_symmetric(corr, tol=1e-12, max_sweeps=80)
        eigvals_pos = [max(0.0, e) for e in eigvals]
        eig_sum = sum(eigvals_pos) or 1.0
        norm_corr_spec = [round(e / eig_sum, 8) for e in eigvals_pos]
        mp = marchenko_pastur_bulk_edge(
            window_size,
            n_factors,
            sigma_sq=1.0,
            largest_eigenvalue=eigvals_pos[0],
            spike_threshold=1.15,
        )

        # Cross-family C_spec on the 5 factors' (window_size x 10) exposure matrices
        fam_mats = {
            nm: [factor_exposures_by_bar[t][f_idx] for t in range(w, w + window_size)]
            for f_idx, nm in enumerate(factor_names)
        }
        rad_rep = radar.evaluate(fam_mats)

        port_vols.append(p_vol)
        mp_ratios.append(mp.bulk_edge_ratio or 0.0)
        cspec_means.append(rad_rep.mean_contagion_index)

        rec = {
            "window": w,
            "end_bar": w + window_size - 1,
            "portfolio_vol": round(p_vol, 8),
            "corr_lambda_1": round(eigvals_pos[0], 6),
            "corr_lambda_plus": mp.lambda_plus,
            "mp_bulk_ratio": mp.bulk_edge_ratio,
            "corr_normalized_spectrum": norm_corr_spec,
            "mean_contagion_cspec": rad_rep.mean_contagion_index,
            "max_contagion_cspec": rad_rep.max_contagion_index,
            "pooled_erank": rad_rep.pooled_erank,
            "verdict": rad_rep.verdict,
        }
        window_records.append(rec)

        if w == 20:
            diversified_snapshot = rec
        if w == 82:
            crowding_snapshot = rec

    # Calibrate 2-sigma scalar portfolio volatility threshold on first 40 diversified windows
    base_vols = port_vols[:40]
    base_vol_mean = sum(base_vols) / len(base_vols)
    base_vol_std = math.sqrt(
        sum((v - base_vol_mean) ** 2 for v in base_vols) / max(1, len(base_vols) - 1)
    )
    vol_2sigma_threshold = base_vol_mean + 2.0 * base_vol_std

    mp_flags = [r > 1.15 for r in mp_ratios]
    cspec_flags = [c >= 0.35 for c in cspec_means]
    vol_flags = [v > vol_2sigma_threshold for v in port_vols]

    mp_alert_w = _first_sustained_index(mp_flags, streak=2)
    cspec_alert_w = _first_sustained_index(cspec_flags, streak=2)
    vol_alert_w = _first_sustained_index(vol_flags, streak=2)
    vol_drawdown_w = _first_sustained_index(vol_flags, streak=5)

    mp_lead = (vol_alert_w - mp_alert_w) if (vol_alert_w is not None and mp_alert_w is not None) else None
    cspec_lead = (vol_alert_w - cspec_alert_w) if (vol_alert_w is not None and cspec_alert_w is not None) else None
    mp_lead_dd = (vol_drawdown_w - mp_alert_w) if (vol_drawdown_w is not None and mp_alert_w is not None) else None
    cspec_lead_dd = (vol_drawdown_w - cspec_alert_w) if (vol_drawdown_w is not None and cspec_alert_w is not None) else None

    peak_mp_w = max(range(n_windows), key=lambda i: mp_ratios[i])
    peak_crowding_rec = window_records[peak_mp_w]
    if crowding_snapshot is None:
        crowding_snapshot = peak_crowding_rec

    return {
        "track": "financial_factor_crowding",
        "config": {
            "factor_names": list(factor_names),
            "factor_count": n_factors,
            "rolling_windows": n_windows,
            "window_size_bars": window_size,
            "total_bars": n_bars,
            "exposure_dim": exposure_dim,
            "baseline_calibration_windows": 40,
            "mp_alert_threshold": 1.15,
            "cspec_alert_threshold": 0.35,
        },
        "thresholds": {
            "corr_lambda_plus": round((1.0 + math.sqrt(n_factors / float(window_size))) ** 2, 8),
            "baseline_vol_mean": round(base_vol_mean, 8),
            "baseline_vol_std": round(base_vol_std, 8),
            "vol_2sigma_threshold": round(vol_2sigma_threshold, 8),
        },
        "lead_time_summary": {
            "mp_bulk_first_alert_window": mp_alert_w,
            "cspec_first_alert_window": cspec_alert_w,
            "vol_2sigma_first_alert_window": vol_alert_w,
            "vol_2sigma_sustained_drawdown_window": vol_drawdown_w,
            "mp_lead_time_bars": mp_lead,
            "cspec_lead_time_bars": cspec_lead,
            "mp_lead_time_to_drawdown_bars": mp_lead_dd,
            "cspec_lead_time_to_drawdown_bars": cspec_lead_dd,
            "diversified_window_20": diversified_snapshot,
            "pre_drawdown_crowding_window_82": crowding_snapshot,
            "peak_mp_window": peak_crowding_rec,
        },
        "windows": window_records,
    }


def run_spectral_contagion_benchmark(
    seed: int = 42,
    *,
    out_path: str | Path | None = None,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Run deterministic 2-track Spectral Contagion Radar benchmark and sign receipt."""
    track1 = _run_track1_ai_fleet(seed)
    track2 = _run_track2_factor_crowding(seed)

    healthy_spec = list(track1["healthy_fleet"]["normalized_eigen_spectrum"])
    illusion_spec = list(track1["illusion_fleet"]["normalized_eigen_spectrum"])
    crowding_rec = track2["lead_time_summary"]["pre_drawdown_crowding_window_82"]
    diversified_rec = track2["lead_time_summary"]["diversified_window_20"]
    crowding_spec = list(crowding_rec["corr_normalized_spectrum"])
    diversified_factor_spec = list(diversified_rec["corr_normalized_spectrum"])

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-spectral-contagion-radar-v0.5.0",
        "package_version": "0.5.0",
        "deterministic_seed": int(seed),
        "spectra": {
            "healthy_spectrum": healthy_spec,
            "illusion_spectrum": illusion_spec,
            "diversified_factor_spectrum": diversified_factor_spec,
            "crowding_spectrum": crowding_spec,
        },
        "track1_ai_fleet": track1,
        "track2_factor_crowding": track2,
    }

    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(int(seed))
    receipt = build_spectral_radar_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-spectral-radar-seed-{int(seed)}",
        empirical_scope=SPECTRAL_RADAR_EMPIRICAL_SCOPE,
        attestation_level="self_signed",
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n"
        target.write_text(rendered, encoding="utf-8")

    return receipt
