"""Metaventions BoundaryCore v0.8.0: Interface Drift, Dark Memory & Procrustes Rank Gate.

Pure Python 3.10+ stdlib only (zero external runtime dependencies, zero
numpy/scipy). Reuses symmetric Jacobi eigendecomposition from v3_tomography.py
and RFC 8785 JCS + RFC 8032 Ed25519 envelope signing/verification from
mlock_bridge.py.

Schema: interface_drift.report.v0.1

Motivated directly by the Dec 20, 2026 NVIDIA L4 empirical run on Qwen2.5-1.5B
(OFT-Pure vs OFT+D Sec. 3.5 vs LoRA-r8, 120 steps, Layer 14):
  - Across all 6 arms, normalized hyperspherical energy drift stayed at
    0.000%-0.0013% and effective rank drift stayed within 0.033%, yet 46%-86%
    of held-out facts were forgotten and Layer-14 subspace drift hit 62%-85%.
  - Raw FT -> Base hidden-state swaps at Layer 14 recovered 96.7%-100.0% of
    forgotten facts: early layers retained them, while later-layer readout
    alignment drifted out of view ("dark memory").
  - Fitting full 1536x1536 Procrustes on n=65 alignment pairs (n << d)
    overfit severely (Base -> FT fell from 50%-64.5% raw to 0%-6.7%).

Core primitives:
  1. ProcrustesRankGate: fail-closed guard refusing full d x d rotation fits
     when n_anchors / ambient_dim < min_ratio (downgrades to low-rank PCA or
     blocks with INSUFFICIENT_ANCHORS).
  2. ReadoutMisalignmentSensor: separates HEALTHY, SPECTRAL_COLLAPSE,
     READOUT_MISALIGNMENT_DARK_MEMORY, REPRESENTATION_ERASURE, and MIXED_DRIFT
     from either raw activation pairs (H_base, H_ft) or evaluation summaries.
  3. audit_experiment_report: wraps real eval JSON (e.g. oft_plato_results)
     into a JCS + Ed25519 signed interface_drift.report.v0.1 receipt.
  4. run_interface_drift_benchmark: deterministic 4-scenario benchmark plus
     null/planted calibration proving separation without false alarms.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .immune import sanitize_text, to_dict
from .mlock_bridge import (
    PQC_RESERVED_ALG,
    build_ed25519_envelope,
    jcs_sha256_canonical,
    verify_ed25519_envelope,
)
from .v3_tomography import jacobi_eigen_symmetric

INTERFACE_DRIFT_SCHEMA_VERSION = "interface_drift.report.v0.1"
INTERFACE_DRIFT_EMPIRICAL_SCOPE = (
    "Deterministic stdlib interface-drift & dark-memory audit (zero live model weights mutated, zero orders placed)."
)
PROCRUSTES_VERDICTS = (
    "ALLOW_FULL_PROCRUSTES",
    "DOWNGRADE_LOW_RANK_PCA",
    "INSUFFICIENT_ANCHORS",
)
DRIFT_VERDICTS = (
    "HEALTHY",
    "READOUT_MISALIGNMENT_DARK_MEMORY",
    "SPECTRAL_COLLAPSE",
    "REPRESENTATION_ERASURE",
    "MIXED_DRIFT",
)


def _default_signing_seed(seed: int, label: str = "interface-drift") -> bytes:
    return hashlib.sha256(f"boundarycore:{label}:{int(seed)}".encode("utf-8")).digest()


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(max(0.0, _dot(a, a)))


def _mean_col(mat: Sequence[Sequence[float]]) -> list[float]:
    n = len(mat)
    d = len(mat[0])
    out = [0.0] * d
    for row in mat:
        for j in range(d):
            out[j] += row[j]
    return [v / n for v in out]


def _center_rows(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    mu = _mean_col(mat)
    return [[row[j] - mu[j] for j in range(len(mu))] for row in mat]


def _validate_activations(mat: Sequence[Sequence[float]], name: str) -> list[list[float]]:
    if not mat or not isinstance(mat, Sequence):
        raise ValueError(f"{name} must be a non-empty 2D sequence")
    d = len(mat[0])
    if d == 0:
        raise ValueError(f"{name} rows must be non-empty")
    out: list[list[float]] = []
    for i, row in enumerate(mat):
        if len(row) != d:
            raise ValueError(f"{name} row {i} length {len(row)} != {d}")
        vals = [float(v) for v in row]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{name} row {i} contains non-finite value")
        out.append(vals)
    return out


def _gram_n_by_n(centered: list[list[float]]) -> list[list[float]]:
    """Compute small n x n Gram matrix X X^T (fast even when d >> n)."""
    n = len(centered)
    g = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ri = centered[i]
        for j in range(i, n):
            val = _dot(ri, centered[j])
            g[i][j] = val
            g[j][i] = val
    return g


def _top_right_singular_vectors(centered: list[list[float]], k: int) -> tuple[list[float], list[list[float]]]:
    """Return (singular_values_desc, top_k right singular vectors in R^d) using n x n Gram Jacobi.

    Runs in O(n^2 d + n^3), avoiding O(d^3) when d = 1536 and n = 65.
    """
    n = len(centered)
    d = len(centered[0])
    gram = _gram_n_by_n(centered)
    evals, evecs, _rotations = jacobi_eigen_symmetric(gram)
    # jacobi_eigen_symmetric returns eigenvalues sorted descending and columns as eigenvectors
    pairs: list[tuple[float, list[float]]] = []
    for idx in range(len(evals)):
        ev = max(0.0, float(evals[idx]))
        col = [float(evecs[r][idx]) for r in range(n)]
        pairs.append((ev, col))
    pairs.sort(key=lambda p: p[0], reverse=True)

    svals: list[float] = []
    vecs_v: list[list[float]] = []
    for ev, u_col in pairs:
        sv = math.sqrt(ev)
        svals.append(sv)
        if len(vecs_v) < k and sv > 1e-12:
            v = [0.0] * d
            inv_sv = 1.0 / sv
            for r in range(n):
                ur = u_col[r] * inv_sv
                row_r = centered[r]
                for c in range(d):
                    v[c] += ur * row_r[c]
            vn = _norm(v)
            if vn > 1e-12:
                vecs_v.append([x / vn for x in v])
    return svals, vecs_v


def effective_rank_from_singular_values(svals: Sequence[float]) -> float:
    pos = [float(s) for s in svals if float(s) > 1e-12]
    if not pos:
        return 0.0
    total = sum(pos)
    ent = 0.0
    for s in pos:
        p = s / total
        ent -= p * math.log(p)
    return float(math.exp(ent))


def row_hyperspherical_energy(mat: Sequence[Sequence[float]], max_rows: int = 128) -> float:
    """Mean inverse squared chordal distance on row-normalized vectors."""
    n = len(mat)
    if n < 2:
        return 0.0
    if n > max_rows:
        step = max(1, n // max_rows)
        rows = [mat[i] for i in range(0, n, step)][:max_rows]
    else:
        rows = list(mat)
    normed: list[list[float]] = []
    for r in rows:
        rn = _norm(r)
        if rn > 1e-12:
            normed.append([x / rn for x in r])
    m = len(normed)
    if m < 2:
        return 0.0
    acc = 0.0
    cnt = 0
    for i in range(m):
        ri = normed[i]
        for j in range(i + 1, m):
            cos_ij = max(-1.0, min(1.0, _dot(ri, normed[j])))
            d2 = max(1e-6, 2.0 - 2.0 * cos_ij)
            acc += 1.0 / d2
            cnt += 1
    return float(acc / cnt) if cnt else 0.0


def subspace_principal_angle_drift(
    h_base: Sequence[Sequence[float]],
    h_adapted: Sequence[Sequence[float]],
    k: int = 16,
) -> dict[str, Any]:
    """Pure-stdlib 1 - C_spec = mean sin^2(theta) between top-k right singular subspaces."""
    hb = _validate_activations(h_base, "h_base")
    ha = _validate_activations(h_adapted, "h_adapted")
    if len(hb) != len(ha):
        raise ValueError(f"row count mismatch: {len(hb)} != {len(ha)}")
    if len(hb[0]) != len(ha[0]):
        raise ValueError(f"dim mismatch: {len(hb[0])} != {len(ha[0])}")
    cb = _center_rows(hb)
    ca = _center_rows(ha)
    k_eff = max(1, min(int(k), len(hb) - 1, len(hb[0])))
    sb, vb = _top_right_singular_vectors(cb, k_eff)
    sa, va = _top_right_singular_vectors(ca, k_eff)
    m = min(len(vb), len(va), k_eff)
    if m == 0:
        return {
            "k_effective": 0,
            "c_spec": 0.0,
            "drift_sin2": 1.0,
            "erank_base": round(effective_rank_from_singular_values(sb), 4),
            "erank_adapted": round(effective_rank_from_singular_values(sa), 4),
        }
    ov_sq = 0.0
    for i in range(m):
        for j in range(m):
            c = _dot(vb[i], va[j])
            ov_sq += c * c
    c_spec = max(0.0, min(1.0, ov_sq / float(m)))
    return {
        "k_effective": m,
        "c_spec": round(c_spec, 6),
        "drift_sin2": round(1.0 - c_spec, 6),
        "erank_base": round(effective_rank_from_singular_values(sb), 4),
        "erank_adapted": round(effective_rank_from_singular_values(sa), 4),
    }


@dataclass
class ProcrustesRankGate:
    """Fail-closed gate stopping high-dimensional Procrustes overfitting (n << d)."""

    min_ratio: float = 2.0
    min_anchors_low_rank: int = 8
    pc_fraction: float = 0.25

    def evaluate(
        self,
        *,
        n_anchors: int,
        ambient_dim: int,
        effective_rank: float | None = None,
    ) -> dict[str, Any]:
        if n_anchors < 0 or ambient_dim <= 0:
            raise ValueError("n_anchors must be >= 0 and ambient_dim must be > 0")
        ratio = float(n_anchors) / float(ambient_dim)
        eff_ratio = (
            float(n_anchors) / max(float(effective_rank), 1.0)
            if effective_rank is not None
            else None
        )
        unconstrained_dims = max(0, int(ambient_dim) - int(n_anchors))
        if n_anchors < self.min_anchors_low_rank:
            verdict = "INSUFFICIENT_ANCHORS"
            recommended_max_pcs = 0
            reason = f"n_anchors={n_anchors} < minimum {self.min_anchors_low_rank}; refuse rotation fit."
        elif ratio < self.min_ratio:
            verdict = "DOWNGRADE_LOW_RANK_PCA"
            recommended_max_pcs = max(2, min(ambient_dim, int(n_anchors * self.pc_fraction)))
            reason = (
                f"Rank-deficit full Procrustes: n/d={ratio:.4f} < {self.min_ratio:.2f} "
                f"({unconstrained_dims} unconstrained orthogonal dims); restrict to <= {recommended_max_pcs} PCs or ridge."
            )
        else:
            verdict = "ALLOW_FULL_PROCRUSTES"
            recommended_max_pcs = ambient_dim
            reason = f"Full Procrustes rank-supported: n/d={ratio:.4f} >= {self.min_ratio:.2f}."
        return {
            "verdict": verdict,
            "n_anchors": int(n_anchors),
            "ambient_dim": int(ambient_dim),
            "sample_to_dim_ratio": round(ratio, 6),
            "effective_rank_ratio": round(eff_ratio, 6) if eff_ratio is not None else None,
            "unconstrained_orthogonal_dims": unconstrained_dims,
            "min_ratio_threshold": self.min_ratio,
            "recommended_max_pcs": recommended_max_pcs,
            "reason": sanitize_text(reason),
        }


@dataclass
class ReadoutMisalignmentSensor:
    """Separates readout drift ('dark memory') from erasure and spectral collapse."""

    forgetting_threshold: float = 0.15
    drift_threshold: float = 0.30
    erank_collapse_pct: float = -15.0
    energy_flat_pct: float = 1.0
    erank_flat_pct: float = 1.0
    dark_memory_recovery_min: float = 0.70
    erasure_recovery_max: float = 0.50

    def classify(
        self,
        *,
        forgetting_rate: float,
        delta_ehyp_pct: float,
        delta_erank_pct: float,
        subspace_drift_sin2: float,
        ft_to_base_recovery_rate: float | None = None,
        base_to_ft_raw_rate: float | None = None,
    ) -> dict[str, Any]:
        energy_blind = abs(delta_ehyp_pct) < self.energy_flat_pct
        erank_blind = abs(delta_erank_pct) < self.erank_flat_pct
        scalar_geometry_blind = energy_blind and erank_blind

        if delta_erank_pct <= self.erank_collapse_pct:
            verdict = "SPECTRAL_COLLAPSE"
            diagnosis = "Effective rank contracted materially; spectral capacity lost."
        elif forgetting_rate < self.forgetting_threshold and subspace_drift_sin2 < 0.25:
            verdict = "HEALTHY"
            diagnosis = "Low forgetting and stable representation-to-readout subspace."
        elif (
            forgetting_rate >= self.forgetting_threshold
            and subspace_drift_sin2 >= self.drift_threshold
            and ft_to_base_recovery_rate is not None
            and ft_to_base_recovery_rate >= self.dark_memory_recovery_min
        ):
            verdict = "READOUT_MISALIGNMENT_DARK_MEMORY"
            diagnosis = (
                "Upstream representations retain the facts (FT->Base recovery high), "
                "but downstream readout subspace rotated out of view while scalar geometry stayed flat."
                if scalar_geometry_blind
                else "Upstream representations retain the facts, but downstream readout misaligned."
            )
        elif (
            forgetting_rate >= self.forgetting_threshold
            and ft_to_base_recovery_rate is not None
            and ft_to_base_recovery_rate < self.erasure_recovery_max
        ):
            verdict = "REPRESENTATION_ERASURE"
            diagnosis = "Upstream representations no longer recover forgotten facts inside untouched base readout."
        else:
            verdict = "MIXED_DRIFT"
            diagnosis = (
                "Elevated forgetting or subspace rotation without complete dark-memory confirmation "
                "(supply FT->Base recovery rate to isolate erasure vs readout drift)."
            )

        return {
            "verdict": verdict,
            "scalar_geometry_blind": bool(scalar_geometry_blind),
            "energy_blind": bool(energy_blind),
            "erank_blind": bool(erank_blind),
            "forgetting_rate": round(float(forgetting_rate), 4),
            "delta_ehyp_pct": round(float(delta_ehyp_pct), 4),
            "delta_erank_pct": round(float(delta_erank_pct), 4),
            "subspace_drift_sin2": round(float(subspace_drift_sin2), 4),
            "ft_to_base_recovery_rate": (
                round(float(ft_to_base_recovery_rate), 4) if ft_to_base_recovery_rate is not None else None
            ),
            "base_to_ft_raw_rate": (
                round(float(base_to_ft_raw_rate), 4) if base_to_ft_raw_rate is not None else None
            ),
            "diagnosis": sanitize_text(diagnosis),
        }

    def audit_activations(
        self,
        h_base: Sequence[Sequence[float]],
        h_adapted: Sequence[Sequence[float]],
        *,
        forgetting_rate: float,
        ft_to_base_recovery_rate: float | None = None,
        base_to_ft_raw_rate: float | None = None,
        k: int = 16,
    ) -> dict[str, Any]:
        hb = _validate_activations(h_base, "h_base")
        ha = _validate_activations(h_adapted, "h_adapted")
        angle = subspace_principal_angle_drift(hb, ha, k=k)
        e0 = row_hyperspherical_energy(hb)
        e1 = row_hyperspherical_energy(ha)
        d_ehyp_pct = ((e1 - e0) / e0 * 100.0) if e0 > 1e-12 else 0.0
        r0 = angle["erank_base"]
        r1 = angle["erank_adapted"]
        d_erank_pct = ((r1 - r0) / r0 * 100.0) if r0 > 1e-12 else 0.0

        cos_sum = 0.0
        for a, b in zip(hb, ha):
            na, nb = _norm(a), _norm(b)
            cos_sum += (_dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
        cos_raw = cos_sum / float(len(hb))

        gate = ProcrustesRankGate().evaluate(
            n_anchors=len(hb),
            ambient_dim=len(hb[0]),
            effective_rank=r0,
        )
        cls = self.classify(
            forgetting_rate=forgetting_rate,
            delta_ehyp_pct=d_ehyp_pct,
            delta_erank_pct=d_erank_pct,
            subspace_drift_sin2=angle["drift_sin2"],
            ft_to_base_recovery_rate=ft_to_base_recovery_rate,
            base_to_ft_raw_rate=base_to_ft_raw_rate,
        )
        return {
            **cls,
            "subspace": angle,
            "mean_cosine_raw": round(cos_raw, 4),
            "procrustes_rank_gate": gate,
        }


def build_interface_drift_receipt(
    payload: Mapping[str, Any],
    *,
    signing_seed: bytes,
    key_id: str = "boundarycore-interface-drift-local",
    empirical_scope: str = INTERFACE_DRIFT_EMPIRICAL_SCOPE,
    attestation_level: str = "self_signed",
) -> dict[str, Any]:
    body = {
        k: v
        for k, v in to_dict(payload).items()
        if k not in ("schema_version", "content_sha256", "crypto_envelope", "scope_and_non_leakage", "paper_only", "orders_placed")
    }
    receipt: dict[str, Any] = {
        "schema_version": INTERFACE_DRIFT_SCHEMA_VERSION,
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
    receipt["content_sha256"] = jcs_sha256_canonical(receipt)
    receipt["crypto_envelope"] = build_ed25519_envelope(
        receipt,
        signing_seed,
        key_id,
        attestation_level=attestation_level,
    )
    return receipt


def verify_interface_drift_receipt(
    path_or_dict: Mapping[str, Any] | str | Path,
    pubkey_b64: str | None = None,
) -> dict[str, Any]:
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
    if schema_version != INTERFACE_DRIFT_SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {INTERFACE_DRIFT_SCHEMA_VERSION!r}, got {schema_version!r}"
        )
    stored_sha = data.get("content_sha256")
    unsigned = {k: v for k, v in data.items() if k not in ("content_sha256", "crypto_envelope")}
    computed_sha = jcs_sha256_canonical(unsigned)
    if stored_sha != computed_sha:
        errors.append(f"content_sha256 mismatch: stored={stored_sha!r}, computed={computed_sha!r}")

    env = data.get("crypto_envelope")
    env_ok = False
    pub_b64: str | None = None
    pub_fp: str | None = None
    pqc_alg = None
    att_mode = "pinned_key" if pubkey_b64 is not None else "self_signed"
    if isinstance(env, Mapping):
        pqc_alg = env.get("pqc_reserved_alg", PQC_RESERVED_ALG)
        if pqc_alg != PQC_RESERVED_ALG:
            errors.append(
                f"crypto_envelope.pqc_reserved_alg: expected {PQC_RESERVED_ALG!r}, got {pqc_alg!r}"
            )
        raw_pub = env.get("public_key_b64")
        env_pub = raw_pub if isinstance(raw_pub, str) else None
        selected_pub = pubkey_b64 if pubkey_b64 is not None else env_pub
        pub_b64 = selected_pub
        env_ok, env_errors = verify_ed25519_envelope(data, env, str(selected_pub or ""))
        if not env_ok:
            errors.extend(env_errors)
        if isinstance(selected_pub, str) and selected_pub:
            try:
                pub_fp = hashlib.sha256(base64.b64decode(selected_pub)).hexdigest()
            except (ValueError, TypeError):
                pub_fp = None
    else:
        att_mode = "invalid"
        errors.append("missing crypto_envelope object")

    return {
        "valid": env_ok and len(errors) == 0,
        "schema_version": schema_version,
        "content_sha256": stored_sha,
        "computed_content_sha256": computed_sha,
        "pqc_reserved_alg": pqc_alg,
        "public_key_b64": pub_b64,
        "public_key_fingerprint": pub_fp,
        "attestation_mode": att_mode,
        "source_path": source_path,
        "errors": errors,
    }


def audit_experiment_report(
    input_json_or_dict: Mapping[str, Any] | str | Path,
    *,
    ambient_dim: int = 1536,
    seed: int = 42,
    signing_seed: bytes | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit an OFT/LoRA/eval JSON (such as oft_plato_results_L4.json) and emit signed receipt."""
    if isinstance(input_json_or_dict, (str, Path)):
        raw = json.loads(Path(input_json_or_dict).read_text(encoding="utf-8"))
    else:
        raw = dict(input_json_or_dict)

    n_align = int(raw.get("n_train_align", 0))
    dim = int(raw.get("hidden_dim", ambient_dim))
    sensor = ReadoutMisalignmentSensor()
    gate = ProcrustesRankGate().evaluate(n_anchors=n_align, ambient_dim=dim)

    arms_out: dict[str, Any] = {}
    dark_memory_count = 0
    blind_geometry_count = 0
    for arm_name, rec in raw.get("arms", {}).items():
        retained = float(rec.get("test_retained_pct", 100.0)) / 100.0
        forgot = max(0.0, 1.0 - retained)
        f2b = rec.get("f2b_raw_pct")
        b2f = rec.get("b2f_raw_pct")
        drift = float(rec.get("drift_k32", rec.get("drift_k16", 0.0)))
        res = sensor.classify(
            forgetting_rate=forgot,
            delta_ehyp_pct=float(rec.get("delta_ehyp_pct", 0.0)),
            delta_erank_pct=float(rec.get("delta_erank_pct", 0.0)),
            subspace_drift_sin2=drift,
            ft_to_base_recovery_rate=(float(f2b) / 100.0) if f2b is not None else None,
            base_to_ft_raw_rate=(float(b2f) / 100.0) if b2f is not None else None,
        )
        if res["verdict"] == "READOUT_MISALIGNMENT_DARK_MEMORY":
            dark_memory_count += 1
        if res["scalar_geometry_blind"]:
            blind_geometry_count += 1
        arms_out[arm_name] = res

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-interface-drift-audit-v0.8.0",
        "package_version": "0.8.0",
        "model_id": raw.get("model_id"),
        "key_layer": raw.get("key_layer"),
        "procrustes_rank_gate": gate,
        "summary": {
            "n_arms": len(arms_out),
            "dark_memory_arms": dark_memory_count,
            "scalar_geometry_blind_arms": blind_geometry_count,
            "procrustes_verdict": gate["verdict"],
        },
        "arms": arms_out,
    }
    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(seed, "interface-audit")
    receipt = build_interface_drift_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-interface-drift-seed-{int(seed)}",
    )
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n", encoding="utf-8")
    return receipt


def _rand_orthogonal_givens(d: int, rng: random.Random, swaps: int) -> list[list[float]]:
    mat = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    for _ in range(swaps):
        i = rng.randrange(d)
        j = rng.randrange(d)
        if i == j:
            continue
        theta = rng.uniform(-math.pi, math.pi)
        c, s = math.cos(theta), math.sin(theta)
        for r in range(d):
            a, b = mat[r][i], mat[r][j]
            mat[r][i] = c * a - s * b
            mat[r][j] = s * a + c * b
    return mat


def _apply_mat(rows: list[list[float]], mat: list[list[float]]) -> list[list[float]]:
    d = len(mat)
    out: list[list[float]] = []
    for r in rows:
        out.append([sum(r[k] * mat[k][j] for k in range(d)) for j in range(d)])
    return out


def run_interface_drift_benchmark(
    *,
    seed: int = 42,
    out_path: str | Path | None = None,
    signing_seed: bytes | None = None,
) -> dict[str, Any]:
    """Deterministic 4-scenario benchmark + 50-null / 25-dark-memory / 25-collapse calibration."""
    rng = random.Random(int(seed))
    sensor = ReadoutMisalignmentSensor()
    gate = ProcrustesRankGate()

    n, d = 32, 16
    base_h = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]

    # Scenario 1: Healthy small jitter
    jit_h = [[v + rng.gauss(0.0, 0.03) for v in row] for row in base_h]
    s1 = sensor.audit_activations(base_h, jit_h, forgetting_rate=0.03, ft_to_base_recovery_rate=0.95, k=8)

    # Scenario 2: Dark memory (pure orthogonal rotation across top/tail axes -> 0 energy/eRank drift!)
    rot = _rand_orthogonal_givens(d, rng, swaps=40)
    rot_h = _apply_mat(base_h, rot)
    s2 = sensor.audit_activations(base_h, rot_h, forgetting_rate=0.78, ft_to_base_recovery_rate=0.99, k=6)

    # Scenario 3: Spectral collapse (flatten tail dimensions to rank 1-2)
    col_h = [[row[0], row[0] * 0.5, row[0] * 0.25] + [rng.gauss(0.0, 0.01) for _ in range(d - 3)] for row in base_h]
    s3 = sensor.audit_activations(base_h, col_h, forgetting_rate=0.65, ft_to_base_recovery_rate=0.40, k=8)

    # Scenario 4: Rank-deficit Procrustes gate check (exact L4 shape: n=65, d=1536)
    s4_gate = gate.evaluate(n_anchors=65, ambient_dim=1536)
    s4_ok = gate.evaluate(n_anchors=3200, ambient_dim=1536)

    # Calibration: 50 null jitters (expect 0 false alarms), 25 dark-memory rotations, 25 collapses
    null_fp = 0
    for _ in range(50):
        nh = [[v + rng.gauss(0.0, 0.02) for v in row] for row in base_h]
        res = sensor.audit_activations(base_h, nh, forgetting_rate=0.02, ft_to_base_recovery_rate=0.98, k=6)
        if res["verdict"] != "HEALTHY":
            null_fp += 1

    dm_tp = 0
    for _ in range(25):
        rm = _rand_orthogonal_givens(d, rng, swaps=36)
        rh = _apply_mat(base_h, rm)
        res = sensor.audit_activations(base_h, rh, forgetting_rate=0.75, ft_to_base_recovery_rate=0.97, k=6)
        if res["verdict"] == "READOUT_MISALIGNMENT_DARK_MEMORY":
            dm_tp += 1

    col_tp = 0
    for _ in range(25):
        ch = [[row[0], row[0] * 0.4] + [rng.gauss(0.0, 0.01) for _ in range(d - 2)] for row in base_h]
        res = sensor.audit_activations(base_h, ch, forgetting_rate=0.70, ft_to_base_recovery_rate=0.35, k=6)
        if res["verdict"] == "SPECTRAL_COLLAPSE":
            col_tp += 1

    payload: dict[str, Any] = {
        "benchmark": "boundarycore-interface-drift-benchmark-v0.8.0",
        "package_version": "0.8.0",
        "deterministic_seed": int(seed),
        "scenarios": {
            "healthy_jitter": s1,
            "dark_memory_rotation": s2,
            "spectral_collapse": s3,
            "rank_gate_l4_trap": s4_gate,
            "rank_gate_supported": s4_ok,
        },
        "calibration": {
            "null_false_positives": null_fp,
            "null_trials_total": 50,
            "dark_memory_detected": dm_tp,
            "dark_memory_trials_total": 25,
            "spectral_collapse_detected": col_tp,
            "spectral_collapse_trials_total": 25,
        },
    }
    sig_seed = signing_seed if signing_seed is not None else _default_signing_seed(seed, "interface-bench")
    receipt = build_interface_drift_receipt(
        payload,
        signing_seed=sig_seed,
        key_id=f"boundarycore-interface-drift-seed-{int(seed)}",
    )
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n", encoding="utf-8")
    return receipt
