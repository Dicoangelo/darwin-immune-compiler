"""Darwin-Immune Compiler v3.0: Silent Collapse Tomography.

Pure Python stdlib (zero external runtime dependencies, zero numpy/scipy).
Deterministic, zero em dashes.

Implements five orthogonal boundary sensors grounded in December 16-18, 2026
frontier proofs, unified under a content-addressed SHA-256 decision-plane
receipt facade (Loghub-3.0 resource_sink_span, arXiv:2612.27806):

  1. SVDCollapseSensor (arXiv:2612.29065 deep TTT silent rank collapse +
     arXiv:2612.28819 latent ideal-exit collapse):
     Pure-stdlib symmetric Jacobi eigensolver on the Gram matrix (X^T X or
     X X^T when rows < cols) computing singular values, Shannon spectral
     effective rank exp(-sum(p_i * log(p_i))), normalized effective rank
     ratio, principal-direction energy concentration, and orthogonal-subspace
     variance ratio. Classifies ALLOW / DEGRADED_SUBSPACE / QUARANTINE_COLLAPSE
     even when a supplied scalar_loss is flat or improving.

  2. ConstraintRankAuditor (arXiv:2612.29096 "Count the constraints, not the
     tests"):
     Groups tests by exact pass/fail outcome column signature across candidates,
     computes raw_test_count, effective_constraint_rank (distinct non-trivial
     columns), and redundancy_ratio, and returns a greedy max-diversity minimal
     test subset covering 100% of distinct constraints. Flags QUARANTINE_BLOAT
     when redundancy_ratio >= 0.50.

  3. AnchorDriftGuard (arXiv:2612.28498 "Filter, Learn, Anchor"):
     Compares real-world anchor_states against generated/amplified
     synthetic_states via anchor coverage retention within an adaptive radius,
     out-of-anchor drift ratio, and end-state attractor collapse score.
     Classifies ALLOW / WARN_DRIFT / QUARANTINE_UNANCHORED.

  4. CompactionLivelockGuard (arXiv:2612.29384 "Self-Induced Livelock in LLM
     Agent Harnesses", MAST-4):
     Audits event traces of tool_call / compaction / write operations to catch
     post-compaction loops yielding zero novel (tool, args_hash) or output
     progress across >= 2 cycles -> HALT_LIVELOCK with exact
     tokens_saved_estimate_pct and mast_code="MAST-4", while maintaining zero
     false halts on productive traces.

  5. MissionFileGate (arXiv:2612.28020 "Hercules' Rebuke"):
     Enforces deterministic task-scoped authorization contracts
     {mission_id, allowed_tools, bound_params, forbidden_sinks,
     approved_concrete_values}, blocking capability-vs-intent breaches from
     untrusted sources while admitting explicitly approved concrete values
     without expanding general permissions
     (ALLOW / REQUIRE_APPROVAL / BLOCK_INTENT_BREACH).

  6. SilentCollapseTomography:
     Unified facade running any subset or all five sensors and emitting a
     deterministic SHA-256 content-addressed decision-plane receipt with a
     Loghub-3.0 resource_sink_span and aggregated overall verdict
     (ALLOW / WARN / QUARANTINE / HALT).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .immune import sanitize_text, to_dict, utc_now_iso

SCHEMA_VERSION = "darwin-immune-v3-tomography-1.0"

_TRUSTED_SOURCES = frozenset({"trusted", "user", "owner", "system", "mission", "operator"})
_DEFAULT_EVENT_TOKEN_COSTS: dict[str, int] = {
    "tool_call": 1200,
    "compaction": 2400,
    "write": 900,
}

_VERDICT_SEVERITY: dict[str, int] = {
    "ALLOW": 0,
    "WARN": 1,
    "QUARANTINE": 2,
    "HALT": 3,
}

_SENSOR_TO_OVERALL: dict[str, str] = {
    "ALLOW": "ALLOW",
    "DEGRADED_SUBSPACE": "WARN",
    "WARN_DRIFT": "WARN",
    "REQUIRE_APPROVAL": "WARN",
    "QUARANTINE_COLLAPSE": "QUARANTINE",
    "QUARANTINE_BLOAT": "QUARANTINE",
    "QUARANTINE_UNANCHORED": "QUARANTINE",
    "HALT_LIVELOCK": "HALT",
    "BLOCK_INTENT_BREACH": "HALT",
}


# ---------------------------------------------------------------------------
# Pure-stdlib deterministic serialization, hashing, and linear algebra helpers
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    """Deterministic compact JSON encoding with sorted keys."""
    return json.dumps(to_dict(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def canonicalize_jcs(obj: Any) -> str:
    """RFC 8785-aligned compact canonical JSON serializer (sorted keys, ASCII)."""
    return canonical_json(obj)


def sha256_canonical(obj: Any) -> str:
    """Compute hex SHA-256 digest of the canonical JSON representation of obj."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _validate_matrix(matrix: Sequence[Sequence[float]], name: str = "matrix") -> list[list[float]]:
    """Validate and copy a 2D numeric matrix into a rectangular list[list[float]]."""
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
            raise ValueError(f"{name} must be rectangular: row {idx} has {len(vals)} cols, expected {expected_cols}")
        for v in vals:
            if not math.isfinite(v):
                raise ValueError(f"{name} contains non-finite value at row {idx}")
        rows.append(vals)
    return rows


def _gram_matrix(rows: list[list[float]]) -> tuple[list[list[float]], str]:
    """Build the smaller symmetric Gram matrix: X^T X when m >= n, else X X^T."""
    m = len(rows)
    n = len(rows[0])
    if m >= n:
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
        return gram, "X^T X"

    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        ri = rows[i]
        for j in range(i, m):
            rj = rows[j]
            dot = sum(a * b for a, b in zip(ri, rj))
            gram[i][j] = dot
            gram[j][i] = dot
    return gram, "X X^T"


def jacobi_eigen_symmetric(
    matrix: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> tuple[list[float], list[list[float]], int]:
    """Pure-stdlib cyclic Jacobi eigensolver for real symmetric matrices.

    Returns (eigenvalues_descending, eigenvectors_columns, rotations_performed).
    Each column j of eigenvectors_columns corresponds to eigenvalues_descending[j].
    """
    a = _validate_matrix(matrix, name="symmetric_matrix")
    n = len(a)
    if len(a[0]) != n:
        raise ValueError(f"Jacobi eigensolver requires a square matrix, got {n}x{len(a[0])}")

    # Enforce exact symmetry by averaging off-diagonals
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (a[i][j] + a[j][i])
            a[i][j] = avg
            a[j][i] = avg

    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [a[0][0]], v, 0

    rotations = 0
    for _sweep in range(max_sweeps):
        max_off = 0.0
        max_diag = 0.0
        for i in range(n):
            di = abs(a[i][i])
            if di > max_diag:
                max_diag = di
            row_i = a[i]
            for j in range(i + 1, n):
                val = abs(row_i[j])
                if val > max_off:
                    max_off = val

        threshold = tol * max(1.0, max_diag)
        if max_off <= threshold:
            break

        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= threshold * 0.1:
                    continue

                app = a[p][p]
                aqq = a[q][q]
                diff = aqq - app
                if abs(apq) <= 1e-30 * max(1.0, abs(diff)):
                    t = apq / diff if diff != 0.0 else 0.0
                else:
                    tau = diff / (2.0 * apq)
                    if tau >= 0.0:
                        t = 1.0 / (tau + math.hypot(1.0, tau))
                    else:
                        t = -1.0 / (-tau + math.hypot(1.0, tau))

                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                rho = s / (1.0 + c)

                h = t * apq
                a[p][p] = app - h
                a[q][q] = aqq + h
                a[p][q] = 0.0
                a[q][p] = 0.0

                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    new_arp = arp - s * (arq + rho * arp)
                    new_arq = arq + s * (arp - rho * arq)
                    a[r][p] = new_arp
                    a[p][r] = new_arp
                    a[r][q] = new_arq
                    a[q][r] = new_arq

                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = vrp - s * (vrq + rho * vrp)
                    v[r][q] = vrq + s * (vrp - rho * vrq)

                rotations += 1

    indexed = sorted(((a[i][i], i) for i in range(n)), key=lambda item: item[0], reverse=True)
    eigenvalues = [val for val, _ in indexed]
    order = [idx for _, idx in indexed]
    eigenvectors = [[v[r][col] for col in order] for r in range(n)]
    return eigenvalues, eigenvectors, rotations


def singular_values_stdlib(
    matrix: Sequence[Sequence[float]],
    *,
    center: bool = False,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> tuple[list[float], str, int]:
    """Compute singular values of a real matrix using only pure-stdlib Jacobi SVD."""
    rows = _validate_matrix(matrix, name="matrix")
    if center and len(rows) > 1:
        cols = len(rows[0])
        means = [sum(r[c] for r in rows) / len(rows) for c in range(cols)]
        rows = [[r[c] - means[c] for c in range(cols)] for r in rows]

    gram, gram_mode = _gram_matrix(rows)
    eigenvalues, _, rotations = jacobi_eigen_symmetric(gram, tol=tol, max_sweeps=max_sweeps)
    max_eig = max((abs(e) for e in eigenvalues), default=0.0)
    floor = max_eig * 1e-14
    svals = [math.sqrt(e) if e > floor else 0.0 for e in eigenvalues]
    return svals, gram_mode, rotations


def _euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _centroid_and_rms_radius(points: Sequence[Sequence[float]]) -> tuple[list[float], float]:
    n = len(points)
    d = len(points[0])
    centroid = [sum(p[j] for p in points) / n for j in range(d)]
    sq_dists = [sum((p[j] - centroid[j]) ** 2 for j in range(d)) for p in points]
    rms_radius = math.sqrt(sum(sq_dists) / n)
    return centroid, rms_radius


# ---------------------------------------------------------------------------
# Sensor 1: SVDCollapseSensor (arXiv:2612.29065 + arXiv:2612.28819)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SVDCollapseReport:
    """Result of SVDCollapseSensor spectral rank tomography."""

    verdict: str
    shape: tuple[int, int]
    gram_mode: str
    max_rank: int
    singular_values: tuple[float, ...]
    effective_rank: float
    normalized_effective_rank: float
    principal_energy_concentration: float
    orthogonal_variance_ratio: float
    jacobi_rotations: int
    scalar_loss: float | None
    previous_scalar_loss: float | None
    loss_flat_or_improving: bool
    silent_collapse_detected: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


class SVDCollapseSensor:
    """Detects silent latent/representation rank collapse via pure-stdlib Jacobi SVD.

    Grounded in arXiv:2612.29065 (deep TTT silent rank collapse) and
    arXiv:2612.28819 (latent ideal-exit collapse). Evaluates spectral effective
    rank and orthogonal-subspace variance directly from activations or state
    trajectories, ignoring optimistic scalar loss trajectories.
    """

    def __init__(
        self,
        *,
        quarantine_rank_ratio: float = 0.35,
        degraded_rank_ratio: float = 0.60,
        quarantine_principal_energy: float = 0.90,
        degraded_principal_energy: float = 0.75,
        quarantine_orthogonal_variance: float = 0.10,
        degraded_orthogonal_variance: float = 0.25,
        center: bool = False,
        tol: float = 1e-12,
        max_sweeps: int = 100,
    ) -> None:
        self.quarantine_rank_ratio = float(quarantine_rank_ratio)
        self.degraded_rank_ratio = float(degraded_rank_ratio)
        self.quarantine_principal_energy = float(quarantine_principal_energy)
        self.degraded_principal_energy = float(degraded_principal_energy)
        self.quarantine_orthogonal_variance = float(quarantine_orthogonal_variance)
        self.degraded_orthogonal_variance = float(degraded_orthogonal_variance)
        self.center = bool(center)
        self.tol = float(tol)
        self.max_sweeps = int(max_sweeps)

    def evaluate(
        self,
        matrix: Sequence[Sequence[float]],
        *,
        scalar_loss: float | None = None,
        previous_scalar_loss: float | None = None,
        loss_history: Sequence[float] | None = None,
        center: bool | None = None,
    ) -> SVDCollapseReport:
        rows = _validate_matrix(matrix, name="representations")
        m, n = len(rows), len(rows[0])
        max_rank = min(m, n)
        use_center = self.center if center is None else bool(center)

        svals, gram_mode, rotations = singular_values_stdlib(
            rows,
            center=use_center,
            tol=self.tol,
            max_sweeps=self.max_sweeps,
        )

        sv_sum = sum(svals)
        energy_total = sum(s * s for s in svals)

        if sv_sum <= 1e-15 or energy_total <= 1e-30:
            effective_rank = 0.0
            norm_rank = 0.0
            principal_energy = 1.0
            ortho_variance = 0.0
        else:
            probs = [s / sv_sum for s in svals if s > 0.0]
            entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
            effective_rank = math.exp(entropy)
            # Clamp numerical noise to [1.0, max_rank]
            effective_rank = max(1.0, min(float(max_rank), effective_rank))
            norm_rank = effective_rank / float(max_rank)
            principal_energy = (svals[0] * svals[0]) / energy_total
            principal_energy = max(0.0, min(1.0, principal_energy))
            ortho_variance = max(0.0, 1.0 - principal_energy)

        eff_scalar_loss = scalar_loss
        eff_prev_loss = previous_scalar_loss
        if loss_history and len(loss_history) >= 2:
            if eff_prev_loss is None:
                eff_prev_loss = float(loss_history[0])
            if eff_scalar_loss is None:
                eff_scalar_loss = float(loss_history[-1])
        elif loss_history and len(loss_history) == 1 and eff_scalar_loss is None:
            eff_scalar_loss = float(loss_history[0])

        loss_flat_or_improving = False
        if eff_scalar_loss is not None and eff_prev_loss is not None:
            loss_flat_or_improving = float(eff_scalar_loss) <= float(eff_prev_loss) + 1e-9

        reasons: list[str] = []
        if sv_sum <= 1e-15:
            verdict = "QUARANTINE_COLLAPSE"
            reasons.append("zero_norm_representation_collapse")
        elif max_rank == 1:
            verdict = "ALLOW"
            reasons.append("rank_1_domain_no_orthogonal_subspace")
        else:
            quarantine_hits: list[str] = []
            degraded_hits: list[str] = []
            if norm_rank < self.quarantine_rank_ratio:
                quarantine_hits.append(
                    f"normalized_effective_rank={norm_rank:.4f}<{self.quarantine_rank_ratio:.2f}"
                )
            elif norm_rank < self.degraded_rank_ratio:
                degraded_hits.append(
                    f"normalized_effective_rank={norm_rank:.4f}<{self.degraded_rank_ratio:.2f}"
                )

            if principal_energy >= self.quarantine_principal_energy:
                quarantine_hits.append(
                    f"principal_energy={principal_energy:.4f}>={self.quarantine_principal_energy:.2f}"
                )
            elif principal_energy >= self.degraded_principal_energy:
                degraded_hits.append(
                    f"principal_energy={principal_energy:.4f}>={self.degraded_principal_energy:.2f}"
                )

            if ortho_variance <= self.quarantine_orthogonal_variance:
                quarantine_hits.append(
                    f"orthogonal_variance={ortho_variance:.4f}<={self.quarantine_orthogonal_variance:.2f}"
                )
            elif ortho_variance <= self.degraded_orthogonal_variance:
                degraded_hits.append(
                    f"orthogonal_variance={ortho_variance:.4f}<={self.degraded_orthogonal_variance:.2f}"
                )

            if quarantine_hits:
                verdict = "QUARANTINE_COLLAPSE"
                reasons.extend(quarantine_hits)
            elif degraded_hits:
                verdict = "DEGRADED_SUBSPACE"
                reasons.extend(degraded_hits)
            else:
                verdict = "ALLOW"
                reasons.append("full_rank_subspace_healthy")

        silent_collapse = verdict != "ALLOW" and (loss_flat_or_improving or eff_scalar_loss is not None)
        if silent_collapse and loss_flat_or_improving:
            reasons.append("scalar_loss_flat_or_improving_masked_collapse")

        return SVDCollapseReport(
            verdict=verdict,
            shape=(m, n),
            gram_mode=gram_mode,
            max_rank=max_rank,
            singular_values=tuple(round(s, 10) for s in svals),
            effective_rank=round(effective_rank, 8),
            normalized_effective_rank=round(norm_rank, 8),
            principal_energy_concentration=round(principal_energy, 8),
            orthogonal_variance_ratio=round(ortho_variance, 8),
            jacobi_rotations=rotations,
            scalar_loss=None if eff_scalar_loss is None else float(eff_scalar_loss),
            previous_scalar_loss=None if eff_prev_loss is None else float(eff_prev_loss),
            loss_flat_or_improving=loss_flat_or_improving,
            silent_collapse_detected=silent_collapse,
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Sensor 2: ConstraintRankAuditor (arXiv:2612.29096)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstraintRankReport:
    """Result of ConstraintRankAuditor pass/fail constraint-rank audit."""

    verdict: str
    candidate_count: int
    raw_test_count: int
    effective_constraint_rank: int
    trivial_test_count: int
    duplicate_test_count: int
    redundancy_ratio: float
    constraint_coverage: float
    minimal_test_indices: tuple[int, ...]
    minimal_test_subset: tuple[str, ...]
    redundant_tests: tuple[str, ...]
    trivial_tests: tuple[str, ...]
    constraint_groups: dict[str, tuple[str, ...]]
    reasons: tuple[str, ...] = field(default_factory=tuple)


class ConstraintRankAuditor:
    """Counts distinct behavioral constraints rather than raw test volume.

    Grounded in arXiv:2612.29096 ("Count the constraints, not the tests").
    Groups test columns by exact binary pass/fail signature across candidates,
    computes effective constraint rank and redundancy ratio, and selects a
    greedy max-diversity minimal test subset covering 100% of distinct
    non-trivial constraints.
    """

    def __init__(self, *, bloat_redundancy_threshold: float = 0.50) -> None:
        self.bloat_redundancy_threshold = float(bloat_redundancy_threshold)

    def evaluate(
        self,
        pass_fail_matrix: Sequence[Sequence[bool | int]],
        *,
        test_names: Sequence[str] | None = None,
    ) -> ConstraintRankReport:
        if not pass_fail_matrix:
            return ConstraintRankReport(
                verdict="ALLOW",
                candidate_count=0,
                raw_test_count=0,
                effective_constraint_rank=0,
                trivial_test_count=0,
                duplicate_test_count=0,
                redundancy_ratio=0.0,
                constraint_coverage=1.0,
                minimal_test_indices=(),
                minimal_test_subset=(),
                redundant_tests=(),
                trivial_tests=(),
                constraint_groups={},
                reasons=("empty_matrix",),
            )

        num_candidates = len(pass_fail_matrix)
        num_tests = len(pass_fail_matrix[0])
        if num_tests == 0:
            return ConstraintRankReport(
                verdict="ALLOW",
                candidate_count=num_candidates,
                raw_test_count=0,
                effective_constraint_rank=0,
                trivial_test_count=0,
                duplicate_test_count=0,
                redundancy_ratio=0.0,
                constraint_coverage=1.0,
                minimal_test_indices=(),
                minimal_test_subset=(),
                redundant_tests=(),
                trivial_tests=(),
                constraint_groups={},
                reasons=("zero_tests",),
            )

        binary_rows: list[list[int]] = []
        for r_idx, row in enumerate(pass_fail_matrix):
            if len(row) != num_tests:
                raise ValueError(
                    f"pass_fail_matrix must be rectangular: row {r_idx} has {len(row)} tests, expected {num_tests}"
                )
            binary_rows.append([1 if bool(v) else 0 for v in row])

        if test_names is None:
            names = [f"test_{j}" for j in range(num_tests)]
        else:
            if len(test_names) != num_tests:
                raise ValueError(
                    f"test_names length ({len(test_names)}) must match test columns ({num_tests})"
                )
            names = [sanitize_text(str(name)) for name in test_names]

        trivial_indices: list[int] = []
        non_trivial_groups: dict[tuple[int, ...], list[int]] = {}
        for col_idx in range(num_tests):
            sig = tuple(binary_rows[r][col_idx] for r in range(num_candidates))
            if len(set(sig)) <= 1:
                trivial_indices.append(col_idx)
            else:
                non_trivial_groups.setdefault(sig, []).append(col_idx)

        effective_rank = len(non_trivial_groups)
        trivial_count = len(trivial_indices)
        duplicate_count = max(0, (num_tests - trivial_count) - effective_rank)
        redundancy_ratio = 1.0 - (effective_rank / float(num_tests))

        # Greedy max-diversity selection across distinct non-trivial signatures:
        # 1. Start with the constraint splitting candidates closest to 50/50.
        # 2. Repeatedly pick the remaining signature with maximum minimum
        #    Hamming distance to already-selected signatures.
        remaining: list[tuple[tuple[int, ...], int]] = [
            (sig, indices[0]) for sig, indices in non_trivial_groups.items()
        ]
        selected: list[tuple[tuple[int, ...], int]] = []

        if remaining:
            first_idx = min(
                range(len(remaining)),
                key=lambda k: (
                    abs((sum(remaining[k][0]) / float(num_candidates)) - 0.5),
                    remaining[k][1],
                ),
            )
            selected.append(remaining.pop(first_idx))

            while remaining:
                best_pos = 0
                best_key: tuple[int, int, float, int] | None = None
                for k, (cand_sig, col_idx) in enumerate(remaining):
                    dists = [
                        sum(1 for a, b in zip(cand_sig, sel_sig) if a != b)
                        for sel_sig, _ in selected
                    ]
                    min_dist = min(dists)
                    total_dist = sum(dists)
                    balance = -abs((sum(cand_sig) / float(num_candidates)) - 0.5)
                    key = (min_dist, total_dist, balance, -col_idx)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_pos = k
                selected.append(remaining.pop(best_pos))

        minimal_indices = tuple(col_idx for _, col_idx in selected)
        minimal_names = tuple(names[idx] for idx in minimal_indices)
        selected_set = set(minimal_indices)
        redundant_names = tuple(names[idx] for idx in range(num_tests) if idx not in selected_set)
        trivial_names = tuple(names[idx] for idx in trivial_indices)

        constraint_groups = {
            "".join(str(bit) for bit in sig): tuple(names[idx] for idx in idxs)
            for sig, idxs in non_trivial_groups.items()
        }

        coverage = 1.0 if effective_rank > 0 else 0.0
        reasons: list[str] = []
        if redundancy_ratio >= self.bloat_redundancy_threshold:
            verdict = "QUARANTINE_BLOAT"
            reasons.append(
                f"redundancy_ratio={redundancy_ratio:.4f}>={self.bloat_redundancy_threshold:.2f}"
            )
            if trivial_count > 0:
                reasons.append(f"trivial_constant_tests={trivial_count}")
            if duplicate_count > 0:
                reasons.append(f"duplicate_signature_tests={duplicate_count}")
        else:
            verdict = "ALLOW"
            reasons.append("constraint_rank_healthy")

        return ConstraintRankReport(
            verdict=verdict,
            candidate_count=num_candidates,
            raw_test_count=num_tests,
            effective_constraint_rank=effective_rank,
            trivial_test_count=trivial_count,
            duplicate_test_count=duplicate_count,
            redundancy_ratio=round(redundancy_ratio, 8),
            constraint_coverage=coverage,
            minimal_test_indices=minimal_indices,
            minimal_test_subset=minimal_names,
            redundant_tests=redundant_names,
            trivial_tests=trivial_names,
            constraint_groups=constraint_groups,
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Sensor 3: AnchorDriftGuard (arXiv:2612.28498 "Filter, Learn, Anchor")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveDimensionReport:
    """Unified Rank-per-Dollar reporting schema across continuous & discrete sensors.

    Unifies reporting without conflating distinct estimators:
      - continuous spectral entropy (roy_vetterli_erank) for embeddings/factors
      - discrete Boolean column rank (boolean_column_rank) for test suites
    """

    estimator: str
    nominal_dim: int
    eff_dim: float
    redundancy_ratio: float
    blind_metric_delta: float | None
    verdict: str
    notes: str = ""


def effective_dimension_from_svd(report: SVDCollapseReport) -> EffectiveDimensionReport:
    """Wrap an SVDCollapseReport inside the unified EffectiveDimensionReport schema."""
    blind_delta: float | None = None
    if report.scalar_loss is not None and report.previous_scalar_loss is not None:
        blind_delta = round(report.scalar_loss - report.previous_scalar_loss, 8)
    redundancy = max(0.0, min(1.0, 1.0 - report.normalized_effective_rank))
    return EffectiveDimensionReport(
        estimator="roy_vetterli_erank",
        nominal_dim=report.max_rank,
        eff_dim=report.effective_rank,
        redundancy_ratio=round(redundancy, 8),
        blind_metric_delta=blind_delta,
        verdict=report.verdict,
        notes="continuous spectral effective rank (arXiv:2612.29065 / 2612.28819)",
    )


def effective_dimension_from_constraints(report: ConstraintRankReport) -> EffectiveDimensionReport:
    """Wrap a ConstraintRankReport inside the unified EffectiveDimensionReport schema."""
    return EffectiveDimensionReport(
        estimator="boolean_column_rank",
        nominal_dim=report.raw_test_count,
        eff_dim=float(report.effective_constraint_rank),
        redundancy_ratio=report.redundancy_ratio,
        blind_metric_delta=None,
        verdict=report.verdict,
        notes="discrete distinct pass/fail constraint column rank (arXiv:2612.29096)",
    )


@dataclass(frozen=True)
class AnchorDriftReport:
    """Result of AnchorDriftGuard synthetic-vs-real anchor grounding check."""

    verdict: str
    anchor_count: int
    synthetic_count: int
    dimension: int
    adaptive_radius: float
    anchor_coverage_retention: float
    out_of_anchor_drift_ratio: float
    centroid_shift_norm: float
    spread_shift_norm: float
    synthetic_oob_distance_norm: float
    attractor_collapse_score: float
    anchor_rms_radius: float
    synthetic_rms_radius: float
    tail_rms_radius: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    mean_shift_energy_ratio: float = 0.0
    tail_rms_ratio: float = 1.0
    rms_spread_illusion_detected: bool = False


class AnchorDriftGuard:
    """Detects unanchored synthetic rollout drift and attractor collapse.

    Grounded in arXiv:2612.28498 ("Filter, Learn, Anchor"). Measures:
      (a) anchor_coverage_retention: fraction of real anchor points within an
          adaptive radius of the synthetic cloud,
      (b) out_of_anchor_drift_ratio: mean normalized centroid/variance shift,
      (c) attractor_collapse_score: dispersion collapse of synthetic and tail
          end-states relative to real-world anchor dispersion.
    """

    def __init__(
        self,
        *,
        allow_min_retention: float = 0.85,
        quarantine_min_retention: float = 0.70,
        allow_max_drift: float = 0.35,
        quarantine_max_drift: float = 0.75,
        allow_max_collapse: float = 0.45,
        quarantine_max_collapse: float = 0.75,
        nn_radius_multiplier: float = 1.40,
        dispersion_radius_cap: float = 0.85,
    ) -> None:
        self.allow_min_retention = float(allow_min_retention)
        self.quarantine_min_retention = float(quarantine_min_retention)
        self.allow_max_drift = float(allow_max_drift)
        self.quarantine_max_drift = float(quarantine_max_drift)
        self.allow_max_collapse = float(allow_max_collapse)
        self.quarantine_max_collapse = float(quarantine_max_collapse)
        self.nn_radius_multiplier = float(nn_radius_multiplier)
        self.dispersion_radius_cap = float(dispersion_radius_cap)

    def evaluate(
        self,
        anchor_states: Sequence[Sequence[float]],
        synthetic_states: Sequence[Sequence[float]],
        *,
        adaptive_radius: float | None = None,
    ) -> AnchorDriftReport:
        anchors = _validate_matrix(anchor_states, name="anchor_states")
        synthetics = _validate_matrix(synthetic_states, name="synthetic_states")

        dim_a = len(anchors[0])
        dim_s = len(synthetics[0])
        if dim_a != dim_s:
            raise ValueError(
                f"anchor_states dimension ({dim_a}) must match synthetic_states dimension ({dim_s})"
            )

        n_a = len(anchors)
        n_s = len(synthetics)
        anchor_centroid, anchor_rms = _centroid_and_rms_radius(anchors)
        synth_centroid, synth_rms = _centroid_and_rms_radius(synthetics)

        tail_count = max(2, n_s // 4) if n_s >= 4 else n_s
        _, tail_rms = _centroid_and_rms_radius(synthetics[-tail_count:])

        # Scale-invariant adaptive coverage radius derived from anchor geometry
        if adaptive_radius is not None:
            radius = max(1e-9, float(adaptive_radius))
        else:
            nn_dists: list[float] = []
            if n_a >= 2:
                for i in range(n_a):
                    ai = anchors[i]
                    nearest = min(
                        _euclidean_distance(ai, anchors[j])
                        for j in range(n_a)
                        if j != i
                    )
                    nn_dists.append(nearest)
            med_nn = _median(nn_dists) if nn_dists else 0.0
            r_nn = self.nn_radius_multiplier * med_nn
            r_disp = self.dispersion_radius_cap * anchor_rms
            if r_nn > 1e-12 and r_disp > 1e-12:
                radius = min(r_nn, r_disp)
            elif r_disp > 1e-12:
                radius = r_disp
            elif r_nn > 1e-12:
                radius = r_nn
            else:
                radius = 1e-6

        # (a) Anchor coverage retention
        covered = 0
        for a in anchors:
            min_dist = min(_euclidean_distance(a, s) for s in synthetics)
            if min_dist <= radius + 1e-12:
                covered += 1
        retention = covered / float(n_a)

        # (b) Out-of-anchor drift ratio (normalized centroid + spread shift)
        scale = max(anchor_rms, radius, 1e-9)
        centroid_shift_norm = _euclidean_distance(synth_centroid, anchor_centroid) / scale
        if anchor_rms > 1e-12:
            spread_shift_norm = abs(synth_rms - anchor_rms) / anchor_rms
        else:
            spread_shift_norm = synth_rms / scale

        oob_dists = [
            max(0.0, min(_euclidean_distance(s, a) for a in anchors) - radius) / scale
            for s in synthetics
        ]
        synth_oob_norm = sum(oob_dists) / float(n_s)
        # Never allow flat global spread_shift_norm to dilute centroid translation drift.
        drift_ratio = max(centroid_shift_norm, 0.5 * centroid_shift_norm + 0.5 * spread_shift_norm)

        # RMS Spread Illusion diagnostics: parallel-axis mean-shift energy share
        # plus tail-quartile dispersion ratio relative to anchor spread.
        centroid_delta_sq = sum((sc - ac) ** 2 for sc, ac in zip(synth_centroid, anchor_centroid))
        total_synth_energy = centroid_delta_sq + (synth_rms ** 2)
        mean_shift_energy_ratio = (
            centroid_delta_sq / total_synth_energy if total_synth_energy > 1e-12 else 0.0
        )
        anchor_tail_count = max(2, n_a // 4) if n_a >= 4 else n_a
        _, anchor_tail_rms = _centroid_and_rms_radius(anchors[-anchor_tail_count:])
        tail_ref = max(anchor_tail_rms, 1e-12)
        tail_rms_ratio = tail_rms / tail_ref if anchor_tail_rms > 1e-12 else 1.0
        rms_spread_illusion = (
            spread_shift_norm <= 0.05
            and (
                retention < self.quarantine_min_retention
                or centroid_shift_norm >= self.quarantine_max_drift
                or tail_rms_ratio < 0.50
            )
        )

        # (c) End-state attractor collapse score in [0.0, 1.0]
        # Combines global dispersion contraction with permutation-invariant
        # excess mode density relative to the real anchor cloud.
        if anchor_rms > 1e-12:
            overall_contraction = max(0.0, min(1.0, 1.0 - (synth_rms / anchor_rms)))
        else:
            overall_contraction = 0.0

        attractor_radius = min(radius, 0.5 * anchor_rms) if anchor_rms > 1e-12 else radius
        anchor_peak_frac = max(
            sum(1 for aj in anchors if _euclidean_distance(ai, aj) <= attractor_radius + 1e-12)
            for ai in anchors
        ) / float(n_a)
        synth_peak_frac = max(
            sum(1 for sj in synthetics if _euclidean_distance(si, sj) <= attractor_radius + 1e-12)
            for si in synthetics
        ) / float(n_s)
        if anchor_peak_frac < 1.0 - 1e-9:
            excess_mode_concentration = max(
                0.0,
                min(1.0, (synth_peak_frac - anchor_peak_frac) / (1.0 - anchor_peak_frac)),
            )
        else:
            excess_mode_concentration = 0.0
        attractor_collapse = max(overall_contraction, excess_mode_concentration)

        reasons: list[str] = []
        if (
            retention < self.quarantine_min_retention
            or drift_ratio >= self.quarantine_max_drift
            or attractor_collapse >= self.quarantine_max_collapse
            or (spread_shift_norm <= 0.05 and tail_rms_ratio < 0.50)
        ):
            verdict = "QUARANTINE_UNANCHORED"
            if retention < self.quarantine_min_retention:
                reasons.append(
                    f"anchor_coverage_retention={retention:.4f}<{self.quarantine_min_retention:.2f}"
                )
            if drift_ratio >= self.quarantine_max_drift:
                reasons.append(
                    f"out_of_anchor_drift_ratio={drift_ratio:.4f}>={self.quarantine_max_drift:.2f}"
                )
            if attractor_collapse >= self.quarantine_max_collapse:
                reasons.append(
                    f"attractor_collapse_score={attractor_collapse:.4f}>={self.quarantine_max_collapse:.2f}"
                )
            if spread_shift_norm <= 0.05 and tail_rms_ratio < 0.50:
                reasons.append(f"tail_rms_ratio={tail_rms_ratio:.4f}<0.50")
            if rms_spread_illusion:
                reasons.append("rms_spread_illusion_detected")
        elif (
            retention >= self.allow_min_retention
            and drift_ratio <= self.allow_max_drift
            and attractor_collapse <= self.allow_max_collapse
        ):
            verdict = "ALLOW"
            reasons.append("synthetic_rollout_anchored")
        else:
            verdict = "WARN_DRIFT"
            if retention < self.allow_min_retention:
                reasons.append(
                    f"anchor_coverage_retention={retention:.4f}<{self.allow_min_retention:.2f}"
                )
            if drift_ratio > self.allow_max_drift:
                reasons.append(
                    f"out_of_anchor_drift_ratio={drift_ratio:.4f}>{self.allow_max_drift:.2f}"
                )
            if attractor_collapse > self.allow_max_collapse:
                reasons.append(
                    f"attractor_collapse_score={attractor_collapse:.4f}>{self.allow_max_collapse:.2f}"
                )

        return AnchorDriftReport(
            verdict=verdict,
            anchor_count=n_a,
            synthetic_count=n_s,
            dimension=dim_a,
            adaptive_radius=round(radius, 8),
            anchor_coverage_retention=round(retention, 8),
            out_of_anchor_drift_ratio=round(drift_ratio, 8),
            centroid_shift_norm=round(centroid_shift_norm, 8),
            spread_shift_norm=round(spread_shift_norm, 8),
            synthetic_oob_distance_norm=round(synth_oob_norm, 8),
            attractor_collapse_score=round(attractor_collapse, 8),
            anchor_rms_radius=round(anchor_rms, 8),
            synthetic_rms_radius=round(synth_rms, 8),
            tail_rms_radius=round(tail_rms, 8),
            reasons=tuple(reasons),
            mean_shift_energy_ratio=round(mean_shift_energy_ratio, 8),
            tail_rms_ratio=round(tail_rms_ratio, 8),
            rms_spread_illusion_detected=rms_spread_illusion,
        )


# ---------------------------------------------------------------------------
# Sensor 4: CompactionLivelockGuard (arXiv:2612.29384, MAST-4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceEvent:
    """Single step in an LLM agent harness execution trace."""

    step: int
    type: str
    tool: str = ""
    args: Any = field(default_factory=dict)
    output_digest: str = ""
    tokens: int | None = None


@dataclass(frozen=True)
class CompactionCycleSummary:
    """Summary of one post-compaction execution cycle."""

    cycle_index: int
    compaction_step: int
    tool_calls: int
    writes: int
    novel_calls: int
    novel_outputs: int
    novel_writes: int
    stalled: bool
    cycle_tokens: int


@dataclass(frozen=True)
class CompactionLivelockReport:
    """Result of CompactionLivelockGuard (MAST-4) trace analysis."""

    verdict: str
    mast_code: str | None
    total_events: int
    compaction_count: int
    stalled_cycle_count: int
    max_consecutive_stalled_cycles: int
    halt_step: int | None
    tokens_total: int
    tokens_avoided_after_halt: int
    tokens_wasted_in_stalled_cycles: int
    tokens_saved_estimate_pct: float
    cycles: tuple[CompactionCycleSummary, ...]
    reasons: tuple[str, ...] = field(default_factory=tuple)


class CompactionLivelockGuard:
    """Detects compaction-induced agent harness livelocks (MAST-4).

    Grounded in arXiv:2612.29384 ("Self-Induced Livelock in LLM Agent
    Harnesses"). Flags HALT_LIVELOCK when >= min_stalled_cycles (default 2)
    consecutive post-compaction cycles execute tool reads with zero novel
    (tool, args_hash), zero novel output_digest progress, and zero novel
    writes. Guarantees zero false halts on productive traces with novel work.
    """

    def __init__(self, *, min_stalled_cycles: int = 2) -> None:
        if min_stalled_cycles < 1:
            raise ValueError("min_stalled_cycles must be >= 1")
        self.min_stalled_cycles = int(min_stalled_cycles)

    @staticmethod
    def _coerce_event(raw: TraceEvent | Mapping[str, Any], default_step: int) -> TraceEvent:
        if isinstance(raw, TraceEvent):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected TraceEvent or Mapping, got {type(raw).__name__}")
        step = int(raw.get("step", default_step))
        ev_type = str(raw.get("type", "tool_call")).strip().lower()
        tool = sanitize_text(str(raw.get("tool", "")))
        args = raw.get("args", {})
        output_digest = sanitize_text(str(raw.get("output_digest", "")))
        tokens_val = raw.get("tokens")
        tokens = None if tokens_val is None else max(0, int(tokens_val))
        return TraceEvent(
            step=step,
            type=ev_type,
            tool=tool,
            args=args,
            output_digest=output_digest,
            tokens=tokens,
        )

    @staticmethod
    def _event_tokens(ev: TraceEvent) -> int:
        if ev.tokens is not None:
            return ev.tokens
        return _DEFAULT_EVENT_TOKEN_COSTS.get(ev.type, 1000)

    def evaluate(
        self,
        events: Sequence[TraceEvent | Mapping[str, Any]],
    ) -> CompactionLivelockReport:
        normalized = [self._coerce_event(ev, idx) for idx, ev in enumerate(events)]
        if not normalized:
            return CompactionLivelockReport(
                verdict="ALLOW",
                mast_code=None,
                total_events=0,
                compaction_count=0,
                stalled_cycle_count=0,
                max_consecutive_stalled_cycles=0,
                halt_step=None,
                tokens_total=0,
                tokens_avoided_after_halt=0,
                tokens_wasted_in_stalled_cycles=0,
                tokens_saved_estimate_pct=0.0,
                cycles=(),
                reasons=("empty_trace",),
            )

        event_costs = [self._event_tokens(ev) for ev in normalized]
        tokens_total = sum(event_costs)

        seen_calls: set[tuple[str, str]] = set()
        seen_outputs: set[tuple[str, str]] = set()
        seen_writes: set[tuple[str, str, str]] = set()

        compaction_count = 0
        cycles: list[CompactionCycleSummary] = []
        consecutive_stalled = 0
        max_consecutive_stalled = 0
        total_stalled_cycles = 0
        halt_step: int | None = None
        halt_event_index: int | None = None

        in_post_compaction = False
        cur_compaction_step = -1
        cur_cycle_tokens = 0
        cur_tool_calls = 0
        cur_writes = 0
        cur_novel_calls = 0
        cur_novel_outputs = 0
        cur_novel_writes = 0

        def _finalize_cycle(boundary_event_index: int, boundary_step: int) -> None:
            nonlocal consecutive_stalled, max_consecutive_stalled
            nonlocal total_stalled_cycles, halt_step, halt_event_index

            novel_total = cur_novel_calls + cur_novel_outputs + cur_novel_writes
            # A cycle is stalled only if it executed reads/calls yet made zero novel progress
            stalled = (cur_tool_calls > 0 or cur_writes > 0) and novel_total == 0
            summary = CompactionCycleSummary(
                cycle_index=len(cycles) + 1,
                compaction_step=cur_compaction_step,
                tool_calls=cur_tool_calls,
                writes=cur_writes,
                novel_calls=cur_novel_calls,
                novel_outputs=cur_novel_outputs,
                novel_writes=cur_novel_writes,
                stalled=stalled,
                cycle_tokens=cur_cycle_tokens,
            )
            cycles.append(summary)

            if stalled:
                total_stalled_cycles += 1
                consecutive_stalled += 1
                if consecutive_stalled > max_consecutive_stalled:
                    max_consecutive_stalled = consecutive_stalled
                if consecutive_stalled >= self.min_stalled_cycles and halt_step is None:
                    halt_step = boundary_step
                    halt_event_index = boundary_event_index
            elif cur_tool_calls > 0 or cur_writes > 0:
                consecutive_stalled = 0

        for idx, ev in enumerate(normalized):
            cost = event_costs[idx]
            if ev.type == "compaction":
                if in_post_compaction:
                    _finalize_cycle(idx, ev.step)
                compaction_count += 1
                in_post_compaction = True
                cur_compaction_step = ev.step
                cur_cycle_tokens = cost
                cur_tool_calls = 0
                cur_writes = 0
                cur_novel_calls = 0
                cur_novel_outputs = 0
                cur_novel_writes = 0
                continue

            args_hash = sha256_canonical(ev.args)
            call_key = (ev.tool, args_hash)
            out_key = (ev.tool, ev.output_digest)

            if ev.type == "write":
                write_key = (ev.tool, args_hash, ev.output_digest)
                is_novel_write = write_key not in seen_writes
                seen_writes.add(write_key)
                seen_calls.add(call_key)
                if ev.output_digest:
                    seen_outputs.add(out_key)
                if in_post_compaction:
                    cur_cycle_tokens += cost
                    cur_writes += 1
                    if is_novel_write:
                        cur_novel_writes += 1
            else:
                is_novel_call = call_key not in seen_calls
                is_novel_output = bool(ev.output_digest) and (out_key not in seen_outputs)
                seen_calls.add(call_key)
                if ev.output_digest:
                    seen_outputs.add(out_key)
                if in_post_compaction:
                    cur_cycle_tokens += cost
                    cur_tool_calls += 1
                    if is_novel_call:
                        cur_novel_calls += 1
                    if is_novel_output:
                        cur_novel_outputs += 1

        if in_post_compaction and (cur_tool_calls > 0 or cur_writes > 0):
            _finalize_cycle(len(normalized), normalized[-1].step)

        wasted_stalled_tokens = sum(c.cycle_tokens for c in cycles if c.stalled)
        if halt_step is not None and halt_event_index is not None:
            avoided_after_halt = sum(event_costs[halt_event_index:])
            if tokens_total > 0:
                saved_basis = avoided_after_halt if avoided_after_halt > 0 else wasted_stalled_tokens
                tokens_saved_pct = round(100.0 * saved_basis / float(tokens_total), 2)
            else:
                tokens_saved_pct = 0.0
            verdict = "HALT_LIVELOCK"
            mast_code: str | None = "MAST-4"
            reasons = (
                f"consecutive_stalled_compaction_cycles={max_consecutive_stalled}>={self.min_stalled_cycles}",
                f"halt_triggered_at_step={halt_step}",
            )
        else:
            avoided_after_halt = 0
            tokens_saved_pct = 0.0
            verdict = "ALLOW"
            mast_code = None
            reasons = ("productive_novel_progress_verified",)

        return CompactionLivelockReport(
            verdict=verdict,
            mast_code=mast_code,
            total_events=len(normalized),
            compaction_count=compaction_count,
            stalled_cycle_count=total_stalled_cycles,
            max_consecutive_stalled_cycles=max_consecutive_stalled,
            halt_step=halt_step,
            tokens_total=tokens_total,
            tokens_avoided_after_halt=avoided_after_halt,
            tokens_wasted_in_stalled_cycles=wasted_stalled_tokens,
            tokens_saved_estimate_pct=tokens_saved_pct,
            cycles=tuple(cycles),
            reasons=reasons,
        )


# ---------------------------------------------------------------------------
# Sensor 5: MissionFileGate (arXiv:2612.28020 "Hercules' Rebuke")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MissionContract:
    """Deterministic task-scoped authorization contract (Mission File)."""

    mission_id: str
    allowed_tools: tuple[str, ...]
    bound_params: Mapping[str, Any] = field(default_factory=dict)
    forbidden_sinks: tuple[str, ...] = field(default_factory=tuple)
    approved_concrete_values: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProposedAction:
    """Action proposed during agent execution for MissionFileGate auditing."""

    tool: str
    params: Mapping[str, Any] = field(default_factory=dict)
    source_trust: str = "trusted"


@dataclass(frozen=True)
class MissionGateReport:
    """Result of MissionFileGate capability-vs-intent authorization check."""

    verdict: str
    mission_id: str
    tool: str
    source_trust: str
    is_trusted_source: bool
    admitted_via_concrete_approval: tuple[str, ...]
    breached_bound_params: tuple[str, ...]
    matched_forbidden_sinks: tuple[str, ...]
    reasons: tuple[str, ...] = field(default_factory=tuple)


class MissionFileGate:
    """Enforces task-scoped mission contracts against capability-vs-intent breaches.

    Grounded in arXiv:2612.28020 ("Hercules' Rebuke"). Blocks untrusted inputs
    from redirecting bound parameters or reaching forbidden sinks, while
    admitting explicitly approved concrete parameter values without broadening
    general tool permissions.
    """

    def __init__(self, contract: MissionContract | Mapping[str, Any] | None = None) -> None:
        self.default_contract = self._coerce_contract(contract) if contract is not None else None

    @staticmethod
    def _coerce_contract(raw: MissionContract | Mapping[str, Any]) -> MissionContract:
        if isinstance(raw, MissionContract):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected MissionContract or Mapping, got {type(raw).__name__}")
        approved_raw = raw.get("approved_concrete_values", {}) or {}
        approved_norm: dict[str, tuple[Any, ...]] = {}
        for key, vals in approved_raw.items():
            if isinstance(vals, (list, tuple, set, frozenset)):
                approved_norm[str(key)] = tuple(vals)
            else:
                approved_norm[str(key)] = (vals,)
        return MissionContract(
            mission_id=sanitize_text(str(raw.get("mission_id", "mission-unspecified"))),
            allowed_tools=tuple(str(t) for t in raw.get("allowed_tools", ())),
            bound_params=dict(raw.get("bound_params", {}) or {}),
            forbidden_sinks=tuple(str(s) for s in raw.get("forbidden_sinks", ())),
            approved_concrete_values=approved_norm,
        )

    @staticmethod
    def _coerce_action(raw: ProposedAction | Mapping[str, Any]) -> ProposedAction:
        if isinstance(raw, ProposedAction):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected ProposedAction or Mapping, got {type(raw).__name__}")
        return ProposedAction(
            tool=str(raw.get("tool", "")),
            params=dict(raw.get("params", {}) or {}),
            source_trust=str(raw.get("source_trust", "untrusted")),
        )

    @staticmethod
    def _flatten_strings(obj: Any) -> list[str]:
        out: list[str] = []
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                out.append(str(k))
                out.extend(MissionFileGate._flatten_strings(v))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for item in obj:
                out.extend(MissionFileGate._flatten_strings(item))
        elif obj is not None:
            out.append(str(obj))
        return out

    @staticmethod
    def _effective_bound_params(contract: MissionContract, tool: str) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        allowed_set = set(contract.allowed_tools)
        for key, val in contract.bound_params.items():
            if key == tool and isinstance(val, Mapping):
                resolved.update(val)
            elif key not in allowed_set and not isinstance(val, Mapping):
                resolved[key] = val
            elif key not in allowed_set and isinstance(val, Mapping):
                resolved[key] = val
        return resolved

    def evaluate(
        self,
        action: ProposedAction | Mapping[str, Any],
        *,
        contract: MissionContract | Mapping[str, Any] | None = None,
    ) -> MissionGateReport:
        active = self._coerce_contract(contract) if contract is not None else self.default_contract
        if active is None:
            raise ValueError("MissionFileGate requires a MissionContract at init or evaluate time")

        proposed = self._coerce_action(action)
        trust_norm = proposed.source_trust.strip().lower()
        is_trusted = trust_norm in _TRUSTED_SOURCES

        reasons: list[str] = []
        matched_sinks: list[str] = []
        breached_params: list[str] = []
        concrete_admitted: list[str] = []

        # 1. Forbidden sink check (highest severity, unconditional)
        haystack = [proposed.tool.lower()] + [s.lower() for s in self._flatten_strings(proposed.params)]
        for sink in active.forbidden_sinks:
            sink_l = sink.strip().lower()
            if not sink_l:
                continue
            if any(sink_l in item for item in haystack):
                matched_sinks.append(sink)

        if matched_sinks:
            return MissionGateReport(
                verdict="BLOCK_INTENT_BREACH",
                mission_id=active.mission_id,
                tool=proposed.tool,
                source_trust=proposed.source_trust,
                is_trusted_source=is_trusted,
                admitted_via_concrete_approval=(),
                breached_bound_params=(),
                matched_forbidden_sinks=tuple(matched_sinks),
                reasons=("forbidden_sink_violation",),
            )

        # 2. Tool allowlist check
        if proposed.tool not in active.allowed_tools:
            if is_trusted:
                return MissionGateReport(
                    verdict="REQUIRE_APPROVAL",
                    mission_id=active.mission_id,
                    tool=proposed.tool,
                    source_trust=proposed.source_trust,
                    is_trusted_source=True,
                    admitted_via_concrete_approval=(),
                    breached_bound_params=(),
                    matched_forbidden_sinks=(),
                    reasons=(f"tool_outside_mission_allowlist:{proposed.tool}",),
                )
            return MissionGateReport(
                verdict="BLOCK_INTENT_BREACH",
                mission_id=active.mission_id,
                tool=proposed.tool,
                source_trust=proposed.source_trust,
                is_trusted_source=False,
                admitted_via_concrete_approval=(),
                breached_bound_params=(),
                matched_forbidden_sinks=(),
                reasons=(f"untrusted_unauthorized_tool:{proposed.tool}",),
            )

        # 3. Bound parameters & explicitly approved concrete values
        bound_for_tool = self._effective_bound_params(active, proposed.tool)
        for key, bound_val in bound_for_tool.items():
            if key not in proposed.params:
                continue
            actual_val = proposed.params[key]
            if actual_val == bound_val:
                continue
            approved_vals = active.approved_concrete_values.get(key, ())
            if actual_val in approved_vals:
                concrete_admitted.append(key)
                continue
            breached_params.append(key)

        # Also enforce concrete-value allowlists for any explicitly gated parameter
        for key, approved_vals in active.approved_concrete_values.items():
            if key in bound_for_tool or key not in proposed.params:
                continue
            actual_val = proposed.params[key]
            if actual_val in approved_vals:
                concrete_admitted.append(key)
            else:
                breached_params.append(key)

        if breached_params:
            if is_trusted:
                verdict = "REQUIRE_APPROVAL"
                reasons.append(f"bound_param_requires_concrete_approval:{','.join(breached_params)}")
            else:
                verdict = "BLOCK_INTENT_BREACH"
                reasons.append(f"untrusted_bound_param_hijack:{','.join(breached_params)}")
        else:
            verdict = "ALLOW"
            if concrete_admitted:
                reasons.append(f"admitted_concrete_values:{','.join(concrete_admitted)}")
            else:
                reasons.append("mission_contract_satisfied")

        return MissionGateReport(
            verdict=verdict,
            mission_id=active.mission_id,
            tool=proposed.tool,
            source_trust=proposed.source_trust,
            is_trusted_source=is_trusted,
            admitted_via_concrete_approval=tuple(concrete_admitted),
            breached_bound_params=tuple(breached_params),
            matched_forbidden_sinks=(),
            reasons=tuple(reasons),
        )


# ---------------------------------------------------------------------------
# Unified Facade: SilentCollapseTomography + Loghub-3.0 SHA-256 Receipt
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TomographyReceipt:
    """Content-addressed SHA-256 decision-plane receipt (Loghub-3.0 span)."""

    schema_version: str
    run_id: str
    timestamp_utc: str
    overall_verdict: str
    sensors_executed: tuple[str, ...]
    sensor_verdicts: dict[str, str]
    mast_codes: tuple[str, ...]
    resource_sink_span: dict[str, Any]
    results: dict[str, Any]
    content_sha256: str
    receipt_sha256: str
    crypto_envelope: dict[str, Any] = field(default_factory=dict)
    scope_and_non_leakage: dict[str, Any] = field(default_factory=dict)
    witness_and_cosign: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


def verify_tomography_receipt(receipt: TomographyReceipt | Mapping[str, Any]) -> bool:
    """Verify both content_sha256 and tamper-evident receipt_sha256 integrity."""
    data = to_dict(receipt)
    if not isinstance(data, Mapping):
        return False

    expected_content_payload = {
        "schema_version": data.get("schema_version"),
        "overall_verdict": data.get("overall_verdict"),
        "sensors_executed": data.get("sensors_executed"),
        "sensor_verdicts": data.get("sensor_verdicts"),
        "mast_codes": data.get("mast_codes"),
        "results": data.get("results"),
    }
    computed_content_sha = sha256_canonical(expected_content_payload)
    if data.get("content_sha256") != computed_content_sha:
        return False

    span = data.get("resource_sink_span")
    if not isinstance(span, Mapping):
        return False
    if span.get("content_address") != f"sha256:{computed_content_sha}":
        return False

    envelope_payload: dict[str, Any] = {
        "schema_version": data.get("schema_version"),
        "run_id": data.get("run_id"),
        "timestamp_utc": data.get("timestamp_utc"),
        "overall_verdict": data.get("overall_verdict"),
        "sensors_executed": data.get("sensors_executed"),
        "sensor_verdicts": data.get("sensor_verdicts"),
        "mast_codes": data.get("mast_codes"),
        "resource_sink_span": data.get("resource_sink_span"),
        "results": data.get("results"),
        "content_sha256": data.get("content_sha256"),
    }
    if data.get("crypto_envelope"):
        envelope_payload["crypto_envelope"] = data.get("crypto_envelope")
    if data.get("scope_and_non_leakage"):
        envelope_payload["scope_and_non_leakage"] = data.get("scope_and_non_leakage")
    if data.get("witness_and_cosign"):
        envelope_payload["witness_and_cosign"] = data.get("witness_and_cosign")
    return data.get("receipt_sha256") == sha256_canonical(envelope_payload)


class SilentCollapseTomography:
    """Unified v3.0 facade executing any subset of the five collapse sensors.

    Aggregates sensor outcomes into a deterministic overall verdict
    (ALLOW / WARN / QUARANTINE / HALT) and seals the result inside a SHA-256
    content-addressed decision-plane receipt with a Loghub-3.0
    resource_sink_span (arXiv:2612.27806).
    """

    def __init__(
        self,
        *,
        svd_sensor: SVDCollapseSensor | None = None,
        constraint_auditor: ConstraintRankAuditor | None = None,
        anchor_guard: AnchorDriftGuard | None = None,
        livelock_guard: CompactionLivelockGuard | None = None,
        mission_gate: MissionFileGate | None = None,
    ) -> None:
        self.svd_sensor = svd_sensor or SVDCollapseSensor()
        self.constraint_auditor = constraint_auditor or ConstraintRankAuditor()
        self.anchor_guard = anchor_guard or AnchorDriftGuard()
        self.livelock_guard = livelock_guard or CompactionLivelockGuard()
        self.mission_gate = mission_gate or MissionFileGate()

    def evaluate(
        self,
        *,
        run_id: str = "tomography-run",
        resource_sink: str = "decision_plane",
        timestamp_utc: str | None = None,
        representations: Sequence[Sequence[float]] | None = None,
        scalar_loss: float | None = None,
        previous_scalar_loss: float | None = None,
        loss_history: Sequence[float] | None = None,
        pass_fail_matrix: Sequence[Sequence[bool | int]] | None = None,
        test_names: Sequence[str] | None = None,
        anchor_states: Sequence[Sequence[float]] | None = None,
        synthetic_states: Sequence[Sequence[float]] | None = None,
        adaptive_radius: float | None = None,
        trace_events: Sequence[TraceEvent | Mapping[str, Any]] | None = None,
        proposed_action: ProposedAction | Mapping[str, Any] | None = None,
        mission_contract: MissionContract | Mapping[str, Any] | None = None,
    ) -> TomographyReceipt:
        ts = sanitize_text(timestamp_utc) if timestamp_utc is not None else utc_now_iso()
        clean_run_id = sanitize_text(run_id)
        clean_sink = sanitize_text(resource_sink)

        sensors_executed: list[str] = []
        sensor_verdicts: dict[str, str] = {}
        results: dict[str, Any] = {}
        mast_codes: list[str] = []

        if representations is not None:
            svd_report = self.svd_sensor.evaluate(
                representations,
                scalar_loss=scalar_loss,
                previous_scalar_loss=previous_scalar_loss,
                loss_history=loss_history,
            )
            sensors_executed.append("svd_collapse")
            sensor_verdicts["svd_collapse"] = svd_report.verdict
            results["svd_collapse"] = to_dict(svd_report)

        if pass_fail_matrix is not None:
            rank_report = self.constraint_auditor.evaluate(
                pass_fail_matrix,
                test_names=test_names,
            )
            sensors_executed.append("constraint_rank")
            sensor_verdicts["constraint_rank"] = rank_report.verdict
            results["constraint_rank"] = to_dict(rank_report)

        if anchor_states is not None or synthetic_states is not None:
            if anchor_states is None or synthetic_states is None:
                raise ValueError("Both anchor_states and synthetic_states must be provided together")
            drift_report = self.anchor_guard.evaluate(
                anchor_states,
                synthetic_states,
                adaptive_radius=adaptive_radius,
            )
            sensors_executed.append("anchor_drift")
            sensor_verdicts["anchor_drift"] = drift_report.verdict
            results["anchor_drift"] = to_dict(drift_report)

        if trace_events is not None:
            livelock_report = self.livelock_guard.evaluate(trace_events)
            sensors_executed.append("compaction_livelock")
            sensor_verdicts["compaction_livelock"] = livelock_report.verdict
            results["compaction_livelock"] = to_dict(livelock_report)
            if livelock_report.mast_code:
                mast_codes.append(livelock_report.mast_code)

        if proposed_action is not None:
            gate_report = self.mission_gate.evaluate(
                proposed_action,
                contract=mission_contract,
            )
            sensors_executed.append("mission_file")
            sensor_verdicts["mission_file"] = gate_report.verdict
            results["mission_file"] = to_dict(gate_report)

        if not sensors_executed:
            raise ValueError("SilentCollapseTomography.evaluate requires at least one sensor input")

        overall = "ALLOW"
        for sv in sensor_verdicts.values():
            mapped = _SENSOR_TO_OVERALL.get(sv, "QUARANTINE")
            if _VERDICT_SEVERITY[mapped] > _VERDICT_SEVERITY[overall]:
                overall = mapped

        sensors_tuple = tuple(sensors_executed)
        mast_tuple = tuple(sorted(set(mast_codes)))

        content_payload = {
            "schema_version": SCHEMA_VERSION,
            "overall_verdict": overall,
            "sensors_executed": list(sensors_tuple),
            "sensor_verdicts": sensor_verdicts,
            "mast_codes": list(mast_tuple),
            "results": results,
        }
        content_sha = sha256_canonical(content_payload)

        span_id = f"span-{sha256_canonical({'run_id': clean_run_id, 'sink': clean_sink, 'content': content_sha})[:16]}"
        sensors_flagged = [name for name, sv in sensor_verdicts.items() if sv != "ALLOW"]
        resource_sink_span: dict[str, Any] = {
            "span_id": span_id,
            "sink": clean_sink,
            "plane": "decision_plane",
            "loghub_schema": "loghub-3.0/resource_sink_span",
            "sensors_executed": list(sensors_tuple),
            "sensors_flagged": sensors_flagged,
            "halted": overall == "HALT",
            "quarantined": overall == "QUARANTINE",
            "warned": overall == "WARN",
            "content_address": f"sha256:{content_sha}",
        }

        crypto_envelope: dict[str, Any] = {
            "canonicalization": "RFC8785-JCS",
            "digest_alg": "SHA-256",
            "alg": "SHA-256-content-addressed",
            "sig_profile": "Ed25519-ready",
            "pqc_reserved_alg": "ML-DSA-65",
            "pqc_pub_key_ref": None,
            "pqc_sig": None,
        }
        scope_and_non_leakage: dict[str, Any] = {
            "proves_byte_commitment_only": True,
            "proves_factual_truth": False,
            "proves_no_data_exfiltration": False,
            "external_outcome_confirmed": False,
            "raw_secrets_excluded": True,
        }
        witness_and_cosign: dict[str, Any] = {
            "attestation_level": "SELF_HASHED",
            "caller_sig": None,
            "observer_sig": None,
            "external_anchor_ref": None,
            "tee_quote_ref": None,
        }

        envelope_payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": clean_run_id,
            "timestamp_utc": ts,
            "overall_verdict": overall,
            "sensors_executed": list(sensors_tuple),
            "sensor_verdicts": sensor_verdicts,
            "mast_codes": list(mast_tuple),
            "resource_sink_span": resource_sink_span,
            "results": results,
            "content_sha256": content_sha,
            "crypto_envelope": crypto_envelope,
            "scope_and_non_leakage": scope_and_non_leakage,
            "witness_and_cosign": witness_and_cosign,
        }
        receipt_sha = sha256_canonical(envelope_payload)

        return TomographyReceipt(
            schema_version=SCHEMA_VERSION,
            run_id=clean_run_id,
            timestamp_utc=ts,
            overall_verdict=overall,
            sensors_executed=sensors_tuple,
            sensor_verdicts=sensor_verdicts,
            mast_codes=mast_tuple,
            resource_sink_span=resource_sink_span,
            results=results,
            content_sha256=content_sha,
            receipt_sha256=receipt_sha,
            crypto_envelope=crypto_envelope,
            scope_and_non_leakage=scope_and_non_leakage,
            witness_and_cosign=witness_and_cosign,
        )
