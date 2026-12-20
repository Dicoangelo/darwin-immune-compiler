"""Metaventions BoundaryCore v0.6.0: Range-Nullspace Proof-Carrying Kernel.

Pure Python 3.10+ stdlib only (zero external runtime dependencies, zero
numpy/scipy). Reuses symmetric Jacobi eigendecomposition and singular value
helpers from v3_tomography.py, RFC 8785 JCS + RFC 8032 Ed25519 envelope
signing/verification from mlock_bridge.py, and exact Fisher / Wilson helpers
from spectral_radar.py.

Schema: rn_kernel.report.v0.1

Core decomposition for stacked linear sensors (J_joint, W = Sigma_y^-1):
  - Data Fisher information I_data = J_joint^T W J_joint
  - Symmetric Jacobi eigendecomposition of I_data yielding orthonormal bases
    for range(J_joint^T) and ker(J_joint), orthogonal projectors
    P_meas = V_r V_r^T and P_null = I - P_meas, condition number
    sigma_max / sigma_min_pos, rank, nullity, and pseudoinverse J^+
  - Typed decomposition objects:
      evidenced, prior_inferred, anomaly_anchor, next_orthogonal_sensor
  - Hideability score rho(v) = ||W^(1/2) J v||_2 / (||W^(1/2) J||_op * ||v||_2)
  - Exact MAP posterior shift psd_w2 = ||x_hat_a - x_hat_b||_2 across two
    distinct priors on identical measurements y_obs
  - Exact D-optimal next-sensor planning via eigenvalue log-determinants
  - Fail-closed action verdict: ESCALATE_ANOMALY | QUARANTINE_NULLSPACE | ALLOW
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .immune import sanitize_text, to_dict
from .mlock_bridge import (
    PQC_RESERVED_ALG,
    build_ed25519_envelope,
    jcs_sha256_canonical,
    verify_ed25519_envelope,
)
from .spectral_radar import fisher_exact_pvalue, wilson_confidence_interval
from .v3_tomography import jacobi_eigen_symmetric, singular_values_stdlib

RN_KERNEL_SCHEMA_VERSION = "rn_kernel.report.v0.1"
RN_KERNEL_EMPIRICAL_SCOPE = "deterministic_local_benchmark"
RN_ACTION_VERDICTS = ("ALLOW", "QUARANTINE_NULLSPACE", "ESCALATE_ANOMALY")
HIDEABILITY_LABELS = ("HIDEABLE_IN_NULLSPACE", "WEAKLY_OBSERVABLE", "EVIDENCED")


# ---------------------------------------------------------------------------
# Pure-stdlib matrix and vector helpers
# ---------------------------------------------------------------------------


def _validate_vector(vec: Sequence[float], name: str, expected_len: int | None = None) -> list[float]:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of numbers")
    out = [float(v) for v in vec]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(out)}")
    for idx, val in enumerate(out):
        if not math.isfinite(val):
            raise ValueError(f"{name}[{idx}] must be finite")
    return out


def _validate_matrix(
    mat: Sequence[Sequence[float]],
    name: str,
    expected_cols: int | None = None,
) -> list[list[float]]:
    if not isinstance(mat, Sequence) or isinstance(mat, (str, bytes)) or not mat:
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    rows: list[list[float]] = []
    cols: int | None = expected_cols
    for r_idx, raw_row in enumerate(mat):
        row = _validate_vector(raw_row, f"{name}[{r_idx}]", expected_len=cols)
        if cols is None:
            cols = len(row)
        rows.append(row)
    return rows


def _vec_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _vec_norm_sq(vec: Sequence[float]) -> float:
    return sum(v * v for v in vec)


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _mat_vec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _mat_t_vec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    if not mat:
        return []
    n_cols = len(mat[0])
    out = [0.0] * n_cols
    for i, row in enumerate(mat):
        vi = vec[i]
        if vi == 0.0:
            continue
        for j in range(n_cols):
            out[j] += row[j] * vi
    return out


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for p in range(k):
            aip = ai[p]
            if aip == 0.0:
                continue
            bp = b[p]
            for j in range(n):
                oi[j] += aip * bp[j]
    return out


def _mat_transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a:
        return []
    m = len(a)
    n = len(a[0])
    return [[a[r][c] for r in range(m)] for c in range(n)]


def _mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def _identity(n: int, scale: float = 1.0) -> list[list[float]]:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def _weighted_gram(jacobian: Sequence[Sequence[float]], weights: Sequence[float]) -> list[list[float]]:
    n = len(jacobian[0])
    gram = [[0.0] * n for _ in range(n)]
    for row, w in zip(jacobian, weights):
        for i in range(n):
            wi = w * row[i]
            if wi == 0.0:
                continue
            gi = gram[i]
            for j in range(i, n):
                gi[j] += wi * row[j]
    for i in range(n):
        for j in range(i + 1, n):
            gram[j][i] = gram[i][j]
    return gram


def _orthonormalize_columns(cols: list[list[float]]) -> list[list[float]]:
    ortho: list[list[float]] = []
    for vec in cols:
        w = list(vec)
        for q in ortho:
            dot = sum(a * b for a, b in zip(w, q))
            for idx in range(len(w)):
                w[idx] -= dot * q[idx]
        norm = _vec_norm(w)
        if norm > 1e-12:
            ortho.append([v / norm for v in w])
    return ortho


def _projector_from_basis(basis_cols: Sequence[Sequence[float]], dim: int) -> list[list[float]]:
    proj = [[0.0] * dim for _ in range(dim)]
    for col in basis_cols:
        for i in range(dim):
            ci = col[i]
            if ci == 0.0:
                continue
            pi = proj[i]
            for j in range(dim):
                pi[j] += ci * col[j]
    return proj


def _sym_logdet_and_inv(
    matrix: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
    max_sweeps: int = 120,
) -> tuple[float, list[list[float]], list[float]]:
    """Compute exact log(det(H)), H^-1, and eigenvalues for a symmetric PD matrix."""
    n = len(matrix)
    eigvals, eigvecs, _ = jacobi_eigen_symmetric(matrix, tol=tol, max_sweeps=max_sweeps)
    logdet = 0.0
    inv = [[0.0] * n for _ in range(n)]
    clamped: list[float] = []
    for k in range(n):
        ev = float(eigvals[k])
        if ev <= 1e-15:
            raise ValueError(f"Expected strictly positive-definite matrix; eigenvalue {k} is {ev}")
        clamped.append(ev)
        logdet += math.log(ev)
        inv_ev = 1.0 / ev
        for i in range(n):
            v_ik = eigvecs[i][k] * inv_ev
            if v_ik == 0.0:
                continue
            ii = inv[i]
            for j in range(n):
                ii[j] += v_ik * eigvecs[j][k]
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (inv[i][j] + inv[j][i])
            inv[i][j] = avg
            inv[j][i] = avg
    return logdet, inv, clamped


def _sym_logdet(
    matrix: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
    max_sweeps: int = 120,
) -> float:
    eigvals, _, _ = jacobi_eigen_symmetric(matrix, tol=tol, max_sweeps=max_sweeps)
    total = 0.0
    for k, ev in enumerate(eigvals):
        val = float(ev)
        if val <= 1e-15:
            raise ValueError(f"Expected strictly positive-definite matrix; eigenvalue {k} is {val}")
        total += math.log(val)
    return total


def _round_vec(vec: Sequence[float], digits: int = 8) -> list[float]:
    out: list[float] = []
    for v in vec:
        r = round(float(v), digits)
        out.append(0.0 if r == 0.0 else r)
    return out


def _round_mat(mat: Sequence[Sequence[float]], digits: int = 8) -> list[list[float]]:
    return [_round_vec(row, digits) for row in mat]


def _format_sci(value: float) -> str:
    return f"{value:.3e}"


def _classify_hideability(rho: float) -> str:
    if rho < 0.15:
        return "HIDEABLE_IN_NULLSPACE"
    if rho < 0.45:
        return "WEAKLY_OBSERVABLE"
    return "EVIDENCED"


def _stack_sensors(
    sensors: Sequence[Mapping[str, Any]],
) -> tuple[list[list[float]], list[float], list[str], int, list[dict[str, Any]]]:
    if not sensors:
        raise ValueError("sensors must contain at least one sensor definition")
    j_rows: list[list[float]] = []
    weights: list[float] = []
    row_sensor_names: list[str] = []
    sensor_meta: list[dict[str, Any]] = []
    state_dim: int | None = None

    for idx, spec in enumerate(sensors):
        if not isinstance(spec, Mapping):
            raise ValueError(f"sensors[{idx}] must be a mapping")
        name = sanitize_text(str(spec.get("name", f"sensor_{idx}"))).strip()
        if not name:
            raise ValueError(f"sensors[{idx}].name must be non-empty")
        if "jacobian" not in spec:
            raise ValueError(f"sensors[{idx}] missing required field 'jacobian'")
        if "noise_var" not in spec:
            raise ValueError(f"sensors[{idx}] missing required field 'noise_var'")
        noise_var = float(spec["noise_var"])
        if not math.isfinite(noise_var) or noise_var <= 0.0:
            raise ValueError(f"sensors[{idx}].noise_var must be finite and > 0")
        jac = _validate_matrix(spec["jacobian"], f"sensors[{idx}].jacobian", expected_cols=state_dim)
        if state_dim is None:
            state_dim = len(jac[0])
        w = 1.0 / noise_var
        start_row = len(j_rows)
        for row in jac:
            j_rows.append(row)
            weights.append(w)
            row_sensor_names.append(name)
        sensor_meta.append(
            {
                "name": name,
                "row_start": start_row,
                "row_count": len(jac),
                "noise_var": round(noise_var, 10),
            }
        )
    assert state_dim is not None
    return j_rows, weights, row_sensor_names, state_dim, sensor_meta


def compute_pseudoinverse(
    matrix: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
    max_sweeps: int = 120,
) -> list[list[float]]:
    """Compute Moore-Penrose pseudoinverse J^+ via symmetric Jacobi eigendecomposition."""
    jac = _validate_matrix(matrix, "matrix")
    m = len(jac)
    n = len(jac[0])
    ones = [1.0] * m
    gram = _weighted_gram(jac, ones)
    eigvals, eigvecs, _ = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
    max_eig = max((float(e) for e in eigvals if e > 0.0), default=0.0)
    if max_eig <= 1e-28:
        return [[0.0] * m for _ in range(n)]
    floor = max(max_eig * 1e-10, 1e-24)
    pinv_gram = [[0.0] * n for _ in range(n)]
    for k, ev in enumerate(eigvals):
        val = float(ev)
        if val <= floor:
            continue
        inv_ev = 1.0 / val
        for i in range(n):
            vi = eigvecs[i][k] * inv_ev
            if vi == 0.0:
                continue
            pi = pinv_gram[i]
            for j in range(n):
                pi[j] += vi * eigvecs[j][k]
    return _mat_mul(pinv_gram, _mat_transpose(jac))


# ---------------------------------------------------------------------------
# Public dataclasses and kernel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RNDecomposition:
    """Orthonormal Range-Nullspace decomposition of stacked weighted Jacobian."""

    state_dim: int
    measurement_dim: int
    rank: int
    nullity: int
    eigenvalues_info: tuple[float, ...]
    singular_values_weighted: tuple[float, ...]
    singular_values_unweighted: tuple[float, ...]
    sigma_max: float
    sigma_min_pos: float
    condition_number: float | None
    range_basis: list[list[float]]
    nullspace_basis: list[list[float]]
    p_meas: list[list[float]]
    p_null: list[list[float]]
    i_data: list[list[float]]
    j_joint: list[list[float]]
    weights: list[float]
    j_pinv: list[list[float]]


def decompose_range_nullspace(
    sensors: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-12,
    max_sweeps: int = 120,
) -> RNDecomposition:
    """Compute Range-Nullspace decomposition for stacked sensors via Jacobi eigensolver."""
    j_joint, weights, _, state_dim, _ = _stack_sensors(sensors)
    meas_dim = len(j_joint)
    i_data = _weighted_gram(j_joint, weights)
    eigvals_raw, eigvecs, _ = jacobi_eigen_symmetric(i_data, tol=tol, max_sweeps=max_sweeps)
    eigvals = [max(0.0, float(e)) for e in eigvals_raw]
    max_eig = max(eigvals, default=0.0)
    if max_eig <= 1e-28:
        rank = 0
        floor = 1e-24
    else:
        floor = max(max_eig * 1e-10, 1e-24)
        rank = sum(1 for e in eigvals if e > floor)
    nullity = state_dim - rank

    range_cols_raw = [[eigvecs[r][c] for r in range(state_dim)] for c in range(rank)]
    null_cols_raw = [[eigvecs[r][c] for r in range(state_dim)] for c in range(rank, state_dim)]
    range_basis = _orthonormalize_columns(range_cols_raw)
    nullspace_basis = _orthonormalize_columns(null_cols_raw)
    if len(range_basis) != rank:
        rank = len(range_basis)
        nullity = state_dim - rank

    p_meas = _projector_from_basis(range_basis, state_dim)
    p_null = [
        [(1.0 if i == j else 0.0) - p_meas[i][j] for j in range(state_dim)]
        for i in range(state_dim)
    ]

    sigma_pos = [math.sqrt(eigvals[k]) for k in range(rank)]
    sigma_max = sigma_pos[0] if sigma_pos else 0.0
    sigma_min_pos = sigma_pos[-1] if sigma_pos else 0.0
    condition_number: float | None = None
    if rank > 0 and sigma_min_pos > 0.0:
        condition_number = sigma_max / sigma_min_pos

    unweighted_svals, _, _ = singular_values_stdlib(j_joint, center=False, tol=tol, max_sweeps=max_sweeps)
    j_pinv = compute_pseudoinverse(j_joint, tol=tol, max_sweeps=max_sweeps)

    return RNDecomposition(
        state_dim=state_dim,
        measurement_dim=meas_dim,
        rank=rank,
        nullity=nullity,
        eigenvalues_info=tuple(eigvals),
        singular_values_weighted=tuple(sigma_pos),
        singular_values_unweighted=tuple(float(s) for s in unweighted_svals),
        sigma_max=sigma_max,
        sigma_min_pos=sigma_min_pos,
        condition_number=condition_number,
        range_basis=range_basis,
        nullspace_basis=nullspace_basis,
        p_meas=p_meas,
        p_null=p_null,
        i_data=i_data,
        j_joint=j_joint,
        weights=weights,
        j_pinv=j_pinv,
    )


class RangeNullspaceKernel:
    """Range-Nullspace proof-carrying linear inverse auditor."""

    def __init__(
        self,
        *,
        tol: float = 1e-12,
        max_sweeps: int = 120,
    ) -> None:
        self.tol = float(tol)
        self.max_sweeps = int(max_sweeps)

    def _compute_hideability_scores(
        self,
        decomp: RNDecomposition,
        feature_claims: Sequence[Mapping[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if not feature_claims:
            return []
        results: list[dict[str, Any]] = []
        sigma_max = decomp.sigma_max
        for idx, claim in enumerate(feature_claims):
            if not isinstance(claim, Mapping):
                raise ValueError(f"feature_claims[{idx}] must be a mapping")
            name = sanitize_text(str(claim.get("name", f"claim_{idx}"))).strip()
            if not name:
                raise ValueError(f"feature_claims[{idx}].name must be non-empty")
            if "direction" not in claim:
                raise ValueError(f"feature_claims[{idx}] missing required field 'direction'")
            direction = _validate_vector(claim["direction"], f"feature_claims[{idx}].direction", decomp.state_dim)
            v_norm = _vec_norm(direction)
            if v_norm <= 1e-15:
                raise ValueError(f"feature_claims[{idx}].direction must be non-zero")
            if sigma_max <= 1e-15:
                rho = 0.0
            else:
                iv = _mat_vec(decomp.i_data, direction)
                energy = max(0.0, sum(a * b for a, b in zip(direction, iv)))
                rho = math.sqrt(energy) / (sigma_max * v_norm)
                rho = max(0.0, min(1.0, rho))
            label = _classify_hideability(rho)
            results.append(
                {
                    "name": name,
                    "rho": round(rho, 8),
                    "classification": label,
                    "direction": _round_vec(direction, 8),
                }
            )
        return results

    def _plan_next_sensors(
        self,
        decomp: RNDecomposition,
        i_prior: list[list[float]],
        alpha_prior: float,
        candidate_sensors: Sequence[Mapping[str, Any]] | None,
    ) -> dict[str, Any]:
        if not candidate_sensors:
            return {
                "candidates": [],
                "recommended": None,
                "summary": "No candidate sensors supplied for nullspace collapse planning.",
            }
        h_base = _mat_add(decomp.i_data, i_prior)
        logdet_base = _sym_logdet(h_base, tol=self.tol, max_sweeps=self.max_sweeps)
        max_base_eig = max(decomp.eigenvalues_info, default=0.0)
        rank_floor = max(max_base_eig * 1e-10, alpha_prior * 1e-10, 1e-24)

        evaluated: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidate_sensors):
            if not isinstance(cand, Mapping):
                raise ValueError(f"candidate_sensors[{idx}] must be a mapping")
            name = sanitize_text(str(cand.get("name", f"candidate_{idx}"))).strip()
            if not name:
                raise ValueError(f"candidate_sensors[{idx}].name must be non-empty")
            if "jacobian" not in cand or "noise_var" not in cand:
                raise ValueError(f"candidate_sensors[{idx}] requires 'jacobian' and 'noise_var'")
            noise_var = float(cand["noise_var"])
            if not math.isfinite(noise_var) or noise_var <= 0.0:
                raise ValueError(f"candidate_sensors[{idx}].noise_var must be finite and > 0")
            cost_usd = float(cand.get("cost_usd", 0.0))
            if not math.isfinite(cost_usd) or cost_usd < 0.0:
                raise ValueError(f"candidate_sensors[{idx}].cost_usd must be finite and >= 0")

            j_cand = _validate_matrix(cand["jacobian"], f"candidate_sensors[{idx}].jacobian", decomp.state_dim)
            w_cand = [1.0 / noise_var] * len(j_cand)
            i_cand = _weighted_gram(j_cand, w_cand)
            h_aug = _mat_add(h_base, i_cand)
            logdet_aug = _sym_logdet(h_aug, tol=self.tol, max_sweeps=self.max_sweeps)
            delta_logdet = max(0.0, logdet_aug - logdet_base)
            gain_per_dollar = (delta_logdet / cost_usd) if cost_usd > 0.0 else None

            if decomp.nullity == 0 or not decomp.nullspace_basis:
                nullspace_coverage = 0.0
                nullspace_dims_added = 0
            else:
                v_null = decomp.nullspace_basis
                k_null = len(v_null)
                i_cand_vnull = [_mat_vec(i_cand, col) for col in v_null]
                proj_cand = [
                    [sum(v_null[a][r] * i_cand_vnull[b][r] for r in range(decomp.state_dim)) for b in range(k_null)]
                    for a in range(k_null)
                ]
                for a in range(k_null):
                    for b in range(a + 1, k_null):
                        avg = 0.5 * (proj_cand[a][b] + proj_cand[b][a])
                        proj_cand[a][b] = avg
                        proj_cand[b][a] = avg
                nu_vals, _, _ = jacobi_eigen_symmetric(proj_cand, tol=self.tol, max_sweeps=self.max_sweeps)
                nu_pos = [max(0.0, float(v)) for v in nu_vals]
                nullspace_coverage = sum(nu / (alpha_prior + nu) for nu in nu_pos) / float(k_null)
                nullspace_coverage = max(0.0, min(1.0, nullspace_coverage))
                nullspace_dims_added = sum(1 for nu in nu_pos if nu > rank_floor)

            evaluated.append(
                {
                    "name": name,
                    "noise_var": round(noise_var, 10),
                    "cost_usd": round(cost_usd, 2),
                    "row_count": len(j_cand),
                    "delta_logdet": round(delta_logdet, 8),
                    "gain_per_dollar": None if gain_per_dollar is None else round(gain_per_dollar, 8),
                    "nullspace_coverage": round(nullspace_coverage, 8),
                    "nullspace_dims_added": nullspace_dims_added,
                }
            )

        evaluated.sort(
            key=lambda item: (
                -item["delta_logdet"],
                -(item["gain_per_dollar"] if item["gain_per_dollar"] is not None else -1.0),
                item["name"],
            )
        )
        recommended = evaluated[0] if evaluated else None
        if recommended is not None and decomp.nullity > 0:
            summary = (
                f"Recommended {recommended['name']} (delta_logdet={recommended['delta_logdet']:.4f}, "
                f"nullspace_coverage={recommended['nullspace_coverage']:.4f}, "
                f"nullspace_dims_added={recommended['nullspace_dims_added']}/{decomp.nullity})."
            )
        elif recommended is not None:
            summary = (
                f"Nullspace already collapsed (nullity=0); top variance-reduction candidate is "
                f"{recommended['name']} (delta_logdet={recommended['delta_logdet']:.4f})."
            )
        else:
            summary = "No candidate sensor available."

        return {
            "candidates": evaluated,
            "recommended": recommended,
            "summary": summary,
        }

    def audit(
        self,
        sensors: Sequence[Mapping[str, Any]],
        y_obs: Sequence[float],
        x_hat: Sequence[float] | None,
        x_prior_a: Sequence[float] | None = None,
        x_prior_b: Sequence[float] | None = None,
        *,
        prior_var: float = 1.0,
        feature_claims: Sequence[Mapping[str, Any]] | None = None,
        candidate_sensors: Sequence[Mapping[str, Any]] | None = None,
        min_eer: float = 0.65,
        anomaly_chi2_threshold: float = 2.5,
        anomaly_z_threshold: float = 3.0,
    ) -> dict[str, Any]:
        """Run a full Range-Nullspace proof-carrying audit over stacked sensors."""
        if not math.isfinite(prior_var) or prior_var <= 0.0:
            raise ValueError("prior_var must be finite and > 0")
        if not (0.0 <= min_eer <= 1.0):
            raise ValueError("min_eer must lie in [0, 1]")
        if anomaly_chi2_threshold <= 0.0 or anomaly_z_threshold <= 0.0:
            raise ValueError("anomaly thresholds must be > 0")

        decomp = decompose_range_nullspace(sensors, tol=self.tol, max_sweeps=self.max_sweeps)
        n = decomp.state_dim
        m = decomp.measurement_dim
        y_vec = _validate_vector(y_obs, "y_obs", expected_len=m)

        prior_a = (
            [0.0] * n
            if x_prior_a is None
            else _validate_vector(x_prior_a, "x_prior_a", expected_len=n)
        )
        prior_b_supplied = x_prior_b is not None
        prior_b = (
            list(prior_a)
            if x_prior_b is None
            else _validate_vector(x_prior_b, "x_prior_b", expected_len=n)
        )

        alpha_prior = 1.0 / prior_var
        i_prior = _identity(n, scale=alpha_prior)
        h_post = _mat_add(decomp.i_data, i_prior)
        _, sigma_post, _ = _sym_logdet_and_inv(h_post, tol=self.tol, max_sweeps=self.max_sweeps)

        # Data term J^T W y_obs
        wy = [w * y for w, y in zip(decomp.weights, y_vec)]
        jtwy = _mat_t_vec(decomp.j_joint, wy)

        # Exact MAP estimates under prior A and prior B for identical y_obs
        rhs_a = [jtwy[i] + alpha_prior * prior_a[i] for i in range(n)]
        rhs_b = [jtwy[i] + alpha_prior * prior_b[i] for i in range(n)]
        x_map_a = _mat_vec(sigma_post, rhs_a)
        x_map_b = _mat_vec(sigma_post, rhs_b)
        psd_w2 = _vec_norm(_vec_sub(x_map_a, x_map_b)) if prior_b_supplied else 0.0

        state_vec = (
            list(x_map_a)
            if x_hat is None
            else _validate_vector(x_hat, "x_hat", expected_len=n)
        )

        # Orthogonal state decomposition: x_hat = P_meas x_hat + P_null x_hat
        p_meas_vec = _mat_vec(decomp.p_meas, state_vec)
        p_null_vec = _mat_vec(decomp.p_null, state_vec)
        x_norm_sq = _vec_norm_sq(state_vec)
        if x_norm_sq <= 1e-24:
            eer_raw = 1.0 if decomp.nullity == 0 else 0.0
        else:
            eer_raw = max(0.0, min(1.0, _vec_norm_sq(p_meas_vec) / x_norm_sq))

        eer_r = round(eer_raw, 8)
        pfr_r = round(1.0 - eer_r, 8)

        # Exact DFS = Tr((I_data + I_prior)^-1 I_data) = sum lambda_i / (lambda_i + alpha)
        dfs = sum(ev / (ev + alpha_prior) for ev in decomp.eigenvalues_info)
        # Per-coordinate Bayesian precision share gamma_i = 1 - Var_post_i / Var_prior_i
        precision_share = [
            round(max(0.0, min(1.0, 1.0 - sigma_post[i][i] / prior_var)), 8)
            for i in range(n)
        ]

        # Residual anomaly anchor (anti-prior-healing guard)
        j_xhat = _mat_vec(decomp.j_joint, state_vec)
        residuals = _vec_sub(y_vec, j_xhat)
        z_scores = [res * math.sqrt(w) for res, w in zip(residuals, decomp.weights)]
        chi2 = sum(z * z for z in z_scores)
        effective_dof = max(1.0, float(m) - dfs)
        chi2_red = chi2 / effective_dof
        max_abs_z = max((abs(z) for z in z_scores), default=0.0)
        flagged_indices = [idx for idx, z in enumerate(z_scores) if abs(z) > anomaly_z_threshold]
        anomaly_triggered = (chi2_red > anomaly_chi2_threshold) or (max_abs_z > anomaly_z_threshold)
        anti_prior_healing_locked = bool(anomaly_triggered)

        # Hideability scores for claimed features
        hideability_scores = self._compute_hideability_scores(decomp, feature_claims)

        # Active nullspace collapse planner
        next_sensor = self._plan_next_sensors(decomp, i_prior, alpha_prior, candidate_sensors)

        # Action policy gate: anomaly escalation strictly precedes nullspace quarantine
        reasons: list[str] = []
        if anomaly_triggered:
            action_verdict = "ESCALATE_ANOMALY"
            quarantined_from_action = True
            if chi2_red > anomaly_chi2_threshold:
                reasons.append(f"chi2_red={chi2_red:.4f}>{anomaly_chi2_threshold:.2f}")
            if max_abs_z > anomaly_z_threshold:
                reasons.append(f"max_abs_z={max_abs_z:.4f}>{anomaly_z_threshold:.2f}")
            reasons.append("anti_prior_healing_locked=true")
        elif eer_raw < min_eer:
            action_verdict = "QUARANTINE_NULLSPACE"
            quarantined_from_action = True
            reasons.append(f"eer={eer_raw:.4f}<{min_eer:.2f}")
            if decomp.nullity > 0:
                reasons.append(f"nullity={decomp.nullity}")
        else:
            action_verdict = "ALLOW"
            quarantined_from_action = False
            reasons.append(f"eer={eer_raw:.4f}>={min_eer:.2f}")
            reasons.append("anomaly_anchor_clear")

        cond_r = None if decomp.condition_number is None else round(decomp.condition_number, 8)
        evidenced = {
            "eer": eer_r,
            "p_meas_vector": _round_vec(p_meas_vec, 8),
            "rank": decomp.rank,
            "dfs": round(dfs, 8),
            "summary": (
                f"Evidenced subspace carries {eer_r * 100.0:.2f}% of state energy "
                f"(rank={decomp.rank}/{n}, dfs={dfs:.4f})."
            ),
        }
        prior_inferred = {
            "pfr": pfr_r,
            "p_null_vector": _round_vec(p_null_vec, 8),
            "nullity": decomp.nullity,
            "psd_w2": round(psd_w2, 8),
            "quarantined_from_action": quarantined_from_action,
            "summary": (
                f"Nullspace prior-fill holds {pfr_r * 100.0:.2f}% of state energy "
                f"(nullity={decomp.nullity}/{n}, psd_w2={psd_w2:.4f}, "
                f"quarantined={quarantined_from_action})."
            ),
        }
        anomaly_anchor = {
            "triggered": anomaly_triggered,
            "chi2_red": round(chi2_red, 8),
            "max_abs_z": round(max_abs_z, 8),
            "residual_vector": _round_vec(residuals, 8),
            "anti_prior_healing_locked": anti_prior_healing_locked,
            "flagged_indices": flagged_indices,
            "summary": (
                f"Anomaly anchor triggered (chi2_red={chi2_red:.4f}, max_abs_z={max_abs_z:.4f}, "
                f"flagged={flagged_indices}); prior healing locked."
                if anomaly_triggered
                else f"Anomaly anchor clear (chi2_red={chi2_red:.4f}, max_abs_z={max_abs_z:.4f})."
            ),
        }
        metrics = {
            "eer": eer_r,
            "pfr": pfr_r,
            "rank": decomp.rank,
            "nullity": decomp.nullity,
            "condition_number": cond_r,
            "dfs": round(dfs, 8),
            "bayesian_precision_share": precision_share,
            "chi2_red": round(chi2_red, 8),
            "psd_w2": round(psd_w2, 8),
            "hideability_scores": hideability_scores,
        }

        return {
            "metrics": metrics,
            "evidenced": evidenced,
            "prior_inferred": prior_inferred,
            "anomaly_anchor": anomaly_anchor,
            "next_orthogonal_sensor": next_sensor,
            "action_verdict": action_verdict,
            "reasons": reasons,
            "state_dim": n,
            "measurement_dim": m,
            "prior_var": round(prior_var, 10),
            "prior_b_supplied": prior_b_supplied,
            "x_hat": _round_vec(state_vec, 8),
            "x_map_a": _round_vec(x_map_a, 8),
            "x_map_b": _round_vec(x_map_b, 8),
            "z_scores": _round_vec(z_scores, 8),
            "chi2": round(chi2, 8),
            "effective_dof": round(effective_dof, 8),
            "thresholds": {
                "min_eer": min_eer,
                "anomaly_chi2_threshold": anomaly_chi2_threshold,
                "anomaly_z_threshold": anomaly_z_threshold,
            },
            "decomposition": {
                "sigma_max": round(decomp.sigma_max, 8),
                "sigma_min_pos": round(decomp.sigma_min_pos, 8),
                "singular_values_weighted": _round_vec(decomp.singular_values_weighted, 8),
                "singular_values_unweighted": _round_vec(decomp.singular_values_unweighted, 8),
                "range_basis": _round_mat(decomp.range_basis, 8),
                "nullspace_basis": _round_mat(decomp.nullspace_basis, 8),
                "p_meas_matrix": _round_mat(decomp.p_meas, 8),
                "p_null_matrix": _round_mat(decomp.p_null, 8),
                "pseudoinverse": _round_mat(decomp.j_pinv, 8),
            },
        }


# ---------------------------------------------------------------------------
# Signed receipt builder and fail-closed offline verifier
# ---------------------------------------------------------------------------


def _default_signing_seed(seed: int, purpose: str = "benchmark") -> bytes:
    return hashlib.sha256(f"{RN_KERNEL_SCHEMA_VERSION}:{purpose}:seed={seed}".encode("utf-8")).digest()


def _pubkey_fingerprint(pub_b64: str | None) -> str | None:
    if not isinstance(pub_b64, str) or not pub_b64:
        return None
    try:
        raw = base64.b64decode(pub_b64, validate=True)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(raw).hexdigest()


def build_rn_kernel_receipt(
    payload: Mapping[str, Any],
    *,
    signing_seed: bytes,
    key_id: str = "boundarycore-rn-kernel-local",
    empirical_scope: str = RN_KERNEL_EMPIRICAL_SCOPE,
    attestation_level: str = "self_signed",
) -> dict[str, Any]:
    """Wrap an RN-Kernel report payload in a JCS + Ed25519 signed receipt."""
    body: dict[str, Any] = {
        k: v
        for k, v in to_dict(payload).items()
        if k not in ("schema_version", "content_sha256", "crypto_envelope", "scope_and_non_leakage")
    }
    receipt: dict[str, Any] = {
        "schema_version": RN_KERNEL_SCHEMA_VERSION,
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


def verify_rn_kernel_receipt(
    path_or_dict: Mapping[str, Any] | str | Path,
    pubkey_b64: str | None = None,
) -> dict[str, Any]:
    """Verify an rn_kernel.report.v0.1 signed receipt fail-closed."""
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
    if schema_version != RN_KERNEL_SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {RN_KERNEL_SCHEMA_VERSION!r}, got {schema_version!r}"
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
# Deterministic 3-scenario benchmark + 50-null / 25-hallucination calibration
# ---------------------------------------------------------------------------


def _random_orthonormal_frame(rng: random.Random, dim: int, k: int) -> list[list[float]]:
    raw = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(k)]
    return _orthonormalize_columns(raw)


def _run_hideability_calibration(seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 30000)
    kernel = RangeNullspaceKernel()
    null_trials = 50
    planted_trials = 25

    null_false_positives = 0
    null_rhos: list[float] = []
    null_label_counts: dict[str, int] = {}

    for i in range(null_trials):
        frame = _random_orthonormal_frame(rng, 4, 4)
        j_mat = [frame[0], frame[1]]
        sensors = [{"name": f"rot_sensor_null_{i}", "jacobian": j_mat, "noise_var": 0.01}]
        c0 = rng.gauss(0.0, 1.0)
        c1 = rng.gauss(0.0, 1.0)
        range_norm = math.sqrt(c0 * c0 + c1 * c1)
        if range_norm < 1e-6:
            c0, range_norm = 1.0, 1.0
        # Add small orthogonal perturbation (< 0.15 * range_norm) so direction remains evidenced.
        n0 = rng.gauss(0.0, 0.05) * range_norm
        n1 = rng.gauss(0.0, 0.05) * range_norm
        direction = [
            c0 * frame[0][d] + c1 * frame[1][d] + n0 * frame[2][d] + n1 * frame[3][d]
            for d in range(4)
        ]
        rep = kernel.audit(
            sensors=sensors,
            y_obs=[0.0, 0.0],
            x_hat=[frame[0][d] for d in range(4)],
            x_prior_a=[0.0, 0.0, 0.0, 0.0],
            feature_claims=[{"name": "evidenced_claim", "direction": direction}],
        )
        score = rep["metrics"]["hideability_scores"][0]
        rho = float(score["rho"])
        lbl = str(score["classification"])
        null_rhos.append(rho)
        null_label_counts[lbl] = null_label_counts.get(lbl, 0) + 1
        if lbl == "HIDEABLE_IN_NULLSPACE":
            null_false_positives += 1

    planted_detected = 0
    planted_rhos: list[float] = []
    planted_label_counts: dict[str, int] = {}

    for i in range(planted_trials):
        frame = _random_orthonormal_frame(rng, 4, 4)
        j_mat = [frame[0], frame[1]]
        sensors = [{"name": f"rot_sensor_hall_{i}", "jacobian": j_mat, "noise_var": 0.01}]
        u0 = rng.gauss(0.0, 1.0)
        u1 = rng.gauss(0.0, 1.0)
        null_norm = math.sqrt(u0 * u0 + u1 * u1)
        if null_norm < 1e-6:
            u0, null_norm = 1.0, 1.0
        # Plant direction in ker(J) with tiny observable leakage (< 0.08 * null_norm -> rho < 0.15).
        leak_scale = rng.uniform(0.0, 0.06) * null_norm
        angle = rng.uniform(0.0, 2.0 * math.pi)
        r0 = leak_scale * math.cos(angle)
        r1 = leak_scale * math.sin(angle)
        direction = [
            r0 * frame[0][d] + r1 * frame[1][d] + u0 * frame[2][d] + u1 * frame[3][d]
            for d in range(4)
        ]
        rep = kernel.audit(
            sensors=sensors,
            y_obs=[0.0, 0.0],
            x_hat=[frame[2][d] for d in range(4)],
            x_prior_a=[0.0, 0.0, 0.0, 0.0],
            feature_claims=[{"name": "planted_hallucination", "direction": direction}],
        )
        score = rep["metrics"]["hideability_scores"][0]
        rho = float(score["rho"])
        lbl = str(score["classification"])
        planted_rhos.append(rho)
        planted_label_counts[lbl] = planted_label_counts.get(lbl, 0) + 1
        if lbl == "HIDEABLE_IN_NULLSPACE":
            planted_detected += 1

    null_wilson = wilson_confidence_interval(null_false_positives, null_trials)
    planted_wilson = wilson_confidence_interval(planted_detected, planted_trials)
    p_fisher = fisher_exact_pvalue(
        planted_detected,
        planted_trials - planted_detected,
        null_false_positives,
        null_trials - null_false_positives,
        alternative="two-sided",
    )

    return {
        "null_trials_total": null_trials,
        "null_false_positives": null_false_positives,
        "null_label_counts": null_label_counts,
        "null_wilson_95_ci": null_wilson,
        "null_min_rho": round(min(null_rhos), 8),
        "null_mean_rho": round(sum(null_rhos) / len(null_rhos), 8),
        "planted_trials_total": planted_trials,
        "planted_detected": planted_detected,
        "planted_label_counts": planted_label_counts,
        "planted_wilson_95_ci": planted_wilson,
        "planted_max_rho": round(max(planted_rhos), 8),
        "planted_mean_rho": round(sum(planted_rhos) / len(planted_rhos), 8),
        "fisher_exact_two_sided_p": p_fisher,
        "fisher_exact_two_sided_p_str": _format_sci(p_fisher),
    }


def run_rn_kernel_benchmark(
    seed: int = 42,
    *,
    out_path: str | Path | None = None,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Run deterministic 3-scenario RN-Kernel benchmark plus calibration and sign receipt."""
    kernel = RangeNullspaceKernel()

    sensor_1 = {
        "name": "sensor_1_pairwise_sum",
        "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
        "noise_var": 0.01,
    }
    sensor_2 = {
        "name": "sensor_2_orthogonal_diff",
        "jacobian": [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
        "noise_var": 0.01,
    }
    candidates = [
        {
            "name": "sensor_2_orthogonal_diff",
            "jacobian": [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
            "noise_var": 0.01,
            "cost_usd": 100.0,
        },
        {
            "name": "sensor_1_redundant_clone",
            "jacobian": [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
            "noise_var": 0.01,
            "cost_usd": 80.0,
        },
        {
            "name": "sensor_3_partial_nullspace",
            "jacobian": [[1.0, 0.0, -1.0, 0.0]],
            "noise_var": 0.04,
            "cost_usd": 75.0,
        },
    ]
    feature_claims = [
        {"name": "nullspace_diff_claim", "direction": [1.0, 0.0, -1.0, 0.0]},
        {"name": "weak_mixed_claim", "direction": [1.0, 0.0, -0.5, 0.0]},
        {"name": "observable_sum_claim", "direction": [1.0, 0.0, 1.0, 0.0]},
    ]

    x_true = [1.0, 0.5, -0.6, 0.7]
    x_prior_a = [0.8, -0.1, -0.8, 0.1]
    x_prior_b = [-0.6, 0.4, 0.6, -0.4]

    # Scenario 1: single rank-2 sensor over 4D state -> nullspace quarantine + sensor recommendation
    y_s1 = _mat_vec(sensor_1["jacobian"], x_true)
    scenario_1 = kernel.audit(
        sensors=[sensor_1],
        y_obs=y_s1,
        x_hat=x_true,
        x_prior_a=x_prior_a,
        x_prior_b=x_prior_b,
        prior_var=1.0,
        feature_claims=feature_claims,
        candidate_sensors=candidates,
    )

    # Scenario 2: stacked orthogonal sensors -> rank 4, nullity 0, cond 1.0, EER 1.0, ALLOW
    y_s2 = _mat_vec(sensor_1["jacobian"], x_true) + _mat_vec(sensor_2["jacobian"], x_true)
    scenario_2 = kernel.audit(
        sensors=[sensor_1, sensor_2],
        y_obs=y_s2,
        x_hat=x_true,
        x_prior_a=x_prior_a,
        x_prior_b=x_prior_b,
        prior_var=1.0,
        feature_claims=feature_claims,
        candidate_sensors=candidates,
    )

    # Scenario 3: under-constrained sensor with conflicting outlier measurement contradicting prior
    sensor_3_redundant = {
        "name": "sensor_1_with_duplicate_channel",
        "jacobian": [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        "noise_var": 0.01,
    }
    y_s3 = [0.0, 0.0, 1.2]
    # Passing x_hat=None evaluates the exact Bayesian MAP reconstruction under the normal prior,
    # proving even optimal prior-conditioned inference cannot heal the conflicting anomaly.
    scenario_3 = kernel.audit(
        sensors=[sensor_3_redundant],
        y_obs=y_s3,
        x_hat=None,
        x_prior_a=[0.0, 0.0, 0.0, 0.0],
        x_prior_b=[0.5, -0.5, -0.5, 0.5],
        prior_var=1.0,
        feature_claims=feature_claims,
        candidate_sensors=candidates,
    )

    psd_w2_s1 = float(scenario_1["metrics"]["psd_w2"])
    psd_w2_s2 = float(scenario_2["metrics"]["psd_w2"])
    psd_collapse_ratio = (psd_w2_s2 / psd_w2_s1) if psd_w2_s1 > 0.0 else 0.0
    psd_collapse_pct = (1.0 - psd_collapse_ratio) * 100.0 if psd_w2_s1 > 0.0 else 0.0

    calibration = _run_hideability_calibration(int(seed))

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-rn-kernel-v0.6.0",
        "package_version": "0.6.0",
        "deterministic_seed": int(seed),
        "scenarios": {
            "single_sensor_nullspace": scenario_1,
            "joint_nullspace_collapse": scenario_2,
            "prior_healing_anomaly": scenario_3,
        },
        "prior_sensitivity_contrast": {
            "x_prior_a": _round_vec(x_prior_a, 8),
            "x_prior_b": _round_vec(x_prior_b, 8),
            "prior_var": 1.0,
            "single_sensor_psd_w2": round(psd_w2_s1, 8),
            "joint_sensor_psd_w2": round(psd_w2_s2, 8),
            "psd_w2_collapse_ratio": round(psd_collapse_ratio, 8),
            "psd_w2_collapse_pct": round(psd_collapse_pct, 4),
        },
        "hideability_calibration": calibration,
        "domain_examples": {
            "financial_l2_to_l3": {
                "state_space": "latent factor-basket exposure and forced-unwind positions",
                "under_constrained_sensor": "L2 aggregate factor return / portfolio vol summary (leaves crowding nullspace open)",
                "orthogonal_sensor": "L3 order-book imbalance and sleeve-level net exposure matrix (collapses crowding nullspace)",
                "anti_prior_healing_note": "If L2/L3 channels contradict a calm-regime prior, ESCALATE_ANOMALY blocks prior smoothing before execution.",
            },
            "ai_latent_state_tomography": {
                "state_space": "latent reasoning, constraint-adherence, and grounding state vector",
                "under_constrained_sensor": "output-only surface rubric check (claims inside ker(J) score rho < 0.15)",
                "orthogonal_sensor": "activation/constraint-rank probe targeting unobserved latent axes (drives EER -> 1.0 and collapses psd_w2)",
                "anti_prior_healing_note": "Conflicting verifier evidence locks anti_prior_healing_locked=true instead of allowing a helpful prior to smooth away an outlier.",
            },
        },
    }

    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(int(seed), "benchmark")
    receipt = build_rn_kernel_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-rn-kernel-seed-{int(seed)}",
        empirical_scope=RN_KERNEL_EMPIRICAL_SCOPE,
        attestation_level="self_signed",
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n"
        target.write_text(rendered, encoding="utf-8")

    return receipt
