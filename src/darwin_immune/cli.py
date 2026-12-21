"""Command-line interface for darwin-immune-compiler (Metaventions BoundaryCore).

Commands:
  darwin-immune demo <harness|quant> [--generations 25] [--population 24] [--seed 42] [--out-dir P] [--open] [--json]
  darwin-immune red-team [--domain harness|quant|all] [--seed 42] [--json]
  boundarycore verify-mlock <path> [--pubkey B64] [--tomography RECEIPT_JSON] [--vault-proof VAULT_JSON] [--strict-gate]
  boundarycore spectral-radar [--benchmark --seed 42 --out PATH | --verify PATH [--pubkey B64]]
  boundarycore rn-kernel [--benchmark --seed 42 --out PATH | --audit INPUT_JSON [--out PATH] | --verify PATH [--pubkey B64]] [--json]
  boundarycore ascent [--benchmark --seed 42 --out PATH | --panel PATH [--cost-bps 10] [--out PATH] | --verify PATH [--pubkey B64]] [--json]
  boundarycore interface-drift [--benchmark --seed 42 --out PATH | --audit INPUT_JSON [--ambient-dim 1536] [--out PATH] | --verify PATH [--pubkey B64]] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Sequence

from .adapters.agent_harness import AgentHarnessAdapter
from .adapters.quant_factors import QuantFactorAdapter
from .ascent import run_ascent_benchmark, run_ascent_on_panel, verify_ascent_receipt
from .interface_drift import (
    audit_experiment_report,
    run_interface_drift_benchmark,
    verify_interface_drift_receipt,
)
from .core import DomainAdapter, evolve_domain
from .immune import sanitize_text, to_dict
from .mlock_bridge import correlate_tomography_and_mlock, verify_mlock_artifact
from .observatory import render_observatory
from .rn_kernel import (
    RangeNullspaceKernel,
    build_rn_kernel_receipt,
    run_rn_kernel_benchmark,
    verify_rn_kernel_receipt,
)
from .spectral_radar import run_spectral_contagion_benchmark, verify_spectral_radar_receipt


def _make_adapter(domain: str, *, seed: int = 42) -> DomainAdapter:
    if domain == "harness":
        return AgentHarnessAdapter(seed=seed)
    if domain == "quant":
        return QuantFactorAdapter(seed=seed)
    raise ValueError(f"Unsupported domain: {domain}")


def _open_in_browser(path: Path) -> None:
    resolved = path.resolve()
    if sys.platform == "darwin":
        subprocess.run(["open", str(resolved)], check=False)
    elif sys.platform.startswith("linux"):
        subprocess.run(["xdg-open", str(resolved)], check=False)
    else:
        webbrowser.open(resolved.as_uri())


def _emit_json(payload: object) -> None:
    print(sanitize_text(json.dumps(payload, indent=2, sort_keys=False)))


def _fmt_cost(val: float) -> str:
    return f"{val:,.0f}" if abs(val) >= 100.0 else f"{val:.2f}"


def _cmd_demo(args: argparse.Namespace) -> int:
    adapter = _make_adapter(args.domain, seed=args.seed)
    out_dir = Path(args.out_dir) if args.out_dir else (Path("out") / args.domain)
    out_dir.mkdir(parents=True, exist_ok=True)

    evolution = evolve_domain(
        adapter,
        generations=args.generations,
        population_size=args.population,
        seed=args.seed,
    )
    red_team = adapter.run_red_team()

    evo_path = out_dir / "evolution.json"
    rt_path = out_dir / "red_team.json"
    html_path = out_dir / "observatory.html"

    evo_json = sanitize_text(json.dumps(to_dict(evolution), indent=2, sort_keys=False))
    rt_json = sanitize_text(json.dumps(to_dict(red_team), indent=2, sort_keys=False))
    evo_path.write_text(evo_json + "\n", encoding="utf-8")
    rt_path.write_text(rt_json + "\n", encoding="utf-8")
    render_observatory(evolution, red_team, out_path=html_path)

    if args.open:
        _open_in_browser(html_path)

    if args.json:
        _emit_json(
            {
                "domain": args.domain,
                "evolution": to_dict(evolution),
                "red_team": to_dict(red_team),
                "out_dir": str(out_dir),
                "evolution_json_path": str(evo_path),
                "red_team_json_path": str(rt_path),
                "observatory_html_path": str(html_path),
            }
        )
        return 0

    base = evolution.baseline or {}
    bal = evolution.champion_balanced or {}
    lean = evolution.champion_ultra_lean or {}
    zero = evolution.champion_zero_contagion or {}
    base_cost = float(base.get("cost", 0.0))
    bal_cost = float(bal.get("cost", 0.0))
    cost_cut = ((base_cost - bal_cost) / base_cost * 100.0) if base_cost > 1e-9 else 0.0

    print(f"Darwin-Immune Demo Complete: {sanitize_text(evolution.domain_title)}")
    print(
        f"  Run ID          : {sanitize_text(evolution.run_id)} | "
        f"Gen {evolution.generations} x Pop {evolution.population_size} (seed={evolution.seed})"
    )
    print(
        f"  3D Hypervolume  : {evolution.initial_hypervolume:.6f} -> "
        f"{evolution.final_hypervolume:.6f} (+{evolution.hypervolume_gain_pct:.2f}%) "
        f"vs Null {evolution.random_null_final_hypervolume:.6f} "
        f"(beats_random={evolution.beats_random_search})"
    )
    print(
        f"  Pareto Front    : {len(evolution.pareto_front)} candidates | "
        f"Baseline cost={_fmt_cost(base_cost)}, quality={float(base.get('quality', 0.0)):.3f}, "
        f"R0={float(base.get('contagion', 0.0)):.2f}"
    )
    print(
        f"  Balanced Champ  : cost={_fmt_cost(bal_cost)} (-{cost_cut:.2f}%), "
        f"quality={float(bal.get('quality', 0.0)):.3f}, "
        f"R0={float(bal.get('contagion', 0.0)):.2f}, "
        f"invariant={float(bal.get('invariant_score', 0.0)) * 100.0:.1f}%"
    )
    print(
        f"  Ultra-Lean      : cost={_fmt_cost(float(lean.get('cost', 0.0)))}, "
        f"quality={float(lean.get('quality', 0.0)):.3f}, "
        f"R0={float(lean.get('contagion', 0.0)):.2f}"
    )
    print(
        f"  Zero-Contagion  : cost={_fmt_cost(float(zero.get('cost', 0.0)))}, "
        f"quality={float(zero.get('quality', 0.0)):.3f}, "
        f"R0={float(zero.get('contagion', 0.0)):.2f}"
    )
    print(
        f"  Red-Team Suite  : {red_team.intercepted_count}/{red_team.total_attacks} "
        f"{red_team.verdict} ({red_team.survival_rate_pct:.1f}%)"
    )
    print(f"  Observatory     : {sanitize_text(html_path)}")
    return 0


def _cmd_red_team(args: argparse.Namespace) -> int:
    domains = ["harness", "quant"] if args.domain == "all" else [args.domain]
    reports = [_make_adapter(d, seed=args.seed).run_red_team() for d in domains]
    all_ok = all(r.verdict == "IMMUNE_CERTIFIED" for r in reports)

    if args.json:
        if len(reports) == 1:
            _emit_json(to_dict(reports[0]))
        else:
            total_attacks = sum(r.total_attacks for r in reports)
            intercepted = sum(r.intercepted_count for r in reports)
            _emit_json(
                {
                    "domain": "all",
                    "all_immune_certified": all_ok,
                    "total_attacks": total_attacks,
                    "intercepted_count": intercepted,
                    "survival_rate_pct": round((intercepted / max(1, total_attacks)) * 100.0, 2),
                    "reports": [to_dict(r) for r in reports],
                }
            )
        return 0 if all_ok else 1

    for rep in reports:
        print(
            f"Adversarial Immune Red-Team [{rep.domain}]: "
            f"{rep.intercepted_count}/{rep.total_attacks} {rep.verdict} "
            f"({rep.survival_rate_pct:.1f}%)"
        )
        for atk in rep.attacks:
            tag = "INTERCEPTED" if atk.intercepted else "BREACHED"
            print(
                f"  - [{tag}] {sanitize_text(atk.attack_id)} {sanitize_text(atk.name)} "
                f"({sanitize_text(atk.paper_ref)}, {atk.duration_ms:.2f} ms): "
                f"{sanitize_text(atk.observed_signal)}"
            )
    return 0 if all_ok else 1


def _cmd_verify_mlock(args: argparse.Namespace) -> int:
    if args.tomography is not None:
        decision = correlate_tomography_and_mlock(
            args.tomography,
            args.path,
            pinned_pub_b64=args.pubkey,
            vault_proof=args.vault_proof,
        )
        _emit_json(decision.to_dict())
        if decision.verdict in ("QUARANTINE", "HALT_AND_SEAL"):
            return 1
        if args.strict_gate and decision.verdict == "WARN":
            return 1
        return 0

    result = verify_mlock_artifact(args.path, pinned_pub_b64=args.pubkey)
    if args.vault_proof is not None:
        vp_result = verify_mlock_artifact(args.vault_proof, pinned_pub_b64=args.pubkey)
        vp_ok = bool(vp_result["valid"] and vp_result["artifact_type"] == "vault_proof")
        result["vault_proof_result"] = vp_result
        if not vp_ok:
            result["valid"] = False
            result["recommended_gate_verdict"] = "HALT_AND_SEAL"
            if vp_result["artifact_type"] != "vault_proof":
                result["errors"] = list(result["errors"]) + [
                    f"vault_proof: expected artifact_type 'vault_proof', got {vp_result['artifact_type']!r}"
                ]
            else:
                result["errors"] = list(result["errors"]) + list(vp_result["errors"])
        if vp_result.get("lossless_verified") is not None:
            cur_ll = result.get("lossless_verified")
            result["lossless_verified"] = (
                vp_result["lossless_verified"]
                if cur_ll is None
                else bool(cur_ll and vp_result["lossless_verified"])
            )
    _emit_json(result)
    if not result["valid"]:
        return 1
    if args.strict_gate and result["recommended_gate_verdict"] in ("QUARANTINE", "HALT_AND_SEAL"):
        return 1
    return 0


def _cmd_spectral_radar(args: argparse.Namespace) -> int:
    if args.verify is not None:
        result = verify_spectral_radar_receipt(args.verify, pinned_pub_b64=args.pubkey)
        _emit_json(result)
        return 0 if result["valid"] else 1

    out_path = Path(args.out)
    receipt = run_spectral_contagion_benchmark(seed=args.seed, out_path=out_path)
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    verdict = verify_spectral_radar_receipt(out_path, pinned_pub_b64=args.pubkey)
    track1 = receipt["track1_ai_fleet"]
    track2 = receipt["track2_factor_crowding"]
    _emit_json(
        {
            "schema_version": receipt["schema_version"],
            "out_path": str(out_path),
            "content_sha256": receipt["content_sha256"],
            "file_sha256": file_sha,
            "verified": bool(verdict["valid"]),
            "seed": args.seed,
            "track1_summary": track1["comparison"],
            "track1_validation": track1["statistical_validation"],
            "track2_lead_time": {
                "mp_bulk_first_alert_window": track2["lead_time_summary"]["mp_bulk_first_alert_window"],
                "cspec_first_alert_window": track2["lead_time_summary"]["cspec_first_alert_window"],
                "vol_2sigma_first_alert_window": track2["lead_time_summary"]["vol_2sigma_first_alert_window"],
                "vol_2sigma_sustained_drawdown_window": track2["lead_time_summary"]["vol_2sigma_sustained_drawdown_window"],
                "mp_lead_time_bars": track2["lead_time_summary"]["mp_lead_time_bars"],
                "cspec_lead_time_bars": track2["lead_time_summary"]["cspec_lead_time_bars"],
                "mp_lead_time_to_drawdown_bars": track2["lead_time_summary"]["mp_lead_time_to_drawdown_bars"],
                "cspec_lead_time_to_drawdown_bars": track2["lead_time_summary"]["cspec_lead_time_to_drawdown_bars"],
            },
        }
    )
    return 0 if verdict["valid"] else 1


def _cmd_rn_kernel(args: argparse.Namespace) -> int:
    if args.verify is not None:
        result = verify_rn_kernel_receipt(args.verify, pubkey_b64=args.pubkey)
        _emit_json(result)
        return 0 if result["valid"] else 1

    if args.audit is not None:
        in_path = Path(args.audit)
        raw_input = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(raw_input, dict):
            raise ValueError(f"--audit input must be a JSON object: {in_path}")
        kernel = RangeNullspaceKernel()
        audit_report = kernel.audit(
            sensors=raw_input["sensors"],
            y_obs=raw_input["y_obs"],
            x_hat=raw_input.get("x_hat"),
            x_prior_a=raw_input.get("x_prior_a"),
            x_prior_b=raw_input.get("x_prior_b"),
            prior_var=float(raw_input.get("prior_var", 1.0)),
            feature_claims=raw_input.get("feature_claims"),
            candidate_sensors=raw_input.get("candidate_sensors"),
            min_eer=float(raw_input.get("min_eer", 0.65)),
            anomaly_chi2_threshold=float(raw_input.get("anomaly_chi2_threshold", 2.5)),
            anomaly_z_threshold=float(raw_input.get("anomaly_z_threshold", 3.0)),
        )
        sig_seed = hashlib.sha256(
            f"rn_kernel.report.v0.1:audit:seed={int(args.seed)}".encode("utf-8")
        ).digest()
        receipt = build_rn_kernel_receipt(
            audit_report,
            signing_seed=sig_seed,
            key_id=f"boundarycore-rn-kernel-audit-seed-{int(args.seed)}",
            empirical_scope="local_audit_input",
            attestation_level="self_signed",
        )
        if args.out is not None:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(sanitize_text(json.dumps(receipt, indent=2, sort_keys=False)) + "\n", encoding="utf-8")
            verdict = verify_rn_kernel_receipt(out_path, pubkey_b64=args.pubkey)
            if args.json:
                _emit_json(receipt)
            else:
                _emit_json(
                    {
                        "schema_version": receipt["schema_version"],
                        "out_path": str(out_path),
                        "content_sha256": receipt["content_sha256"],
                        "file_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
                        "public_key_fingerprint": verdict["public_key_fingerprint"],
                        "verified": bool(verdict["valid"]),
                        "action_verdict": receipt["action_verdict"],
                        "metrics": receipt["metrics"],
                    }
                )
            return 0 if verdict["valid"] else 1
        _emit_json(receipt if args.json else audit_report)
        return 0

    out_path = Path(args.out) if args.out is not None else Path("out/rn_kernel_report.json")
    receipt = run_rn_kernel_benchmark(seed=args.seed, out_path=out_path)
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    verdict = verify_rn_kernel_receipt(out_path, pubkey_b64=args.pubkey)
    if args.json:
        _emit_json(receipt)
        return 0 if verdict["valid"] else 1

    s1 = receipt["scenarios"]["single_sensor_nullspace"]
    s2 = receipt["scenarios"]["joint_nullspace_collapse"]
    s3 = receipt["scenarios"]["prior_healing_anomaly"]
    cal = receipt["hideability_calibration"]
    _emit_json(
        {
            "schema_version": receipt["schema_version"],
            "out_path": str(out_path),
            "bytes": out_path.stat().st_size,
            "content_sha256": receipt["content_sha256"],
            "file_sha256": file_sha,
            "public_key_fingerprint": verdict["public_key_fingerprint"],
            "verified": bool(verdict["valid"]),
            "seed": args.seed,
            "scenarios": {
                "single_sensor_nullspace": {
                    "action_verdict": s1["action_verdict"],
                    "rank": s1["metrics"]["rank"],
                    "nullity": s1["metrics"]["nullity"],
                    "eer": s1["metrics"]["eer"],
                    "pfr": s1["metrics"]["pfr"],
                    "psd_w2": s1["metrics"]["psd_w2"],
                    "recommended_sensor": (
                        s1["next_orthogonal_sensor"]["recommended"]["name"]
                        if s1["next_orthogonal_sensor"]["recommended"]
                        else None
                    ),
                },
                "joint_nullspace_collapse": {
                    "action_verdict": s2["action_verdict"],
                    "rank": s2["metrics"]["rank"],
                    "nullity": s2["metrics"]["nullity"],
                    "condition_number": s2["metrics"]["condition_number"],
                    "eer": s2["metrics"]["eer"],
                    "pfr": s2["metrics"]["pfr"],
                    "dfs": s2["metrics"]["dfs"],
                    "psd_w2": s2["metrics"]["psd_w2"],
                },
                "prior_healing_anomaly": {
                    "action_verdict": s3["action_verdict"],
                    "triggered": s3["anomaly_anchor"]["triggered"],
                    "anti_prior_healing_locked": s3["anomaly_anchor"]["anti_prior_healing_locked"],
                    "chi2_red": s3["anomaly_anchor"]["chi2_red"],
                    "max_abs_z": s3["anomaly_anchor"]["max_abs_z"],
                },
            },
            "calibration": {
                "null_false_positives": cal["null_false_positives"],
                "null_trials_total": cal["null_trials_total"],
                "planted_detected": cal["planted_detected"],
                "planted_trials_total": cal["planted_trials_total"],
                "fisher_exact_two_sided_p": cal["fisher_exact_two_sided_p"],
                "fisher_exact_two_sided_p_str": cal["fisher_exact_two_sided_p_str"],
            },
        }
    )
    return 0 if verdict["valid"] else 1


def _cmd_ascent(args: argparse.Namespace) -> int:
    if args.verify is not None:
        result = verify_ascent_receipt(args.verify, pubkey_b64=args.pubkey)
        _emit_json(result)
        return 0 if result["valid"] else 1

    if args.panel is not None:
        out_path = Path(args.out) if args.out is not None else None
        receipt = run_ascent_on_panel(
            args.panel,
            seed=args.seed,
            cost_bps=args.cost_bps if args.cost_bps is not None else 10.0,
            alpha=args.alpha,
            max_weight=args.max_weight,
            out_path=out_path,
        )
        verdict = (
            verify_ascent_receipt(out_path, pubkey_b64=args.pubkey)
            if out_path is not None
            else verify_ascent_receipt(receipt, pubkey_b64=args.pubkey)
        )
        if args.json:
            _emit_json(receipt)
            return 0 if verdict["valid"] else 1
        _emit_json(
            {
                "schema_version": receipt["schema_version"],
                "out_path": str(out_path) if out_path is not None else None,
                "content_sha256": receipt["content_sha256"],
                "file_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest() if out_path is not None else None,
                "public_key_fingerprint": verdict["public_key_fingerprint"],
                "verified": bool(verdict["valid"]),
                "empirical_scope": receipt["scope_and_non_leakage"]["empirical_scope"],
                "panel_summary": receipt["panel_summary"],
                "metrics": receipt["metrics"],
            }
        )
        return 0 if verdict["valid"] else 1

    out_path = Path(args.out) if args.out is not None else Path("out/ascent_report.json")
    receipt = run_ascent_benchmark(
        seed=args.seed,
        cost_bps=args.cost_bps if args.cost_bps is not None else 5.0,
        alpha=args.alpha,
        max_weight=args.max_weight,
        out_path=out_path,
    )
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    verdict = verify_ascent_receipt(out_path, pubkey_b64=args.pubkey)
    if args.json:
        _emit_json(receipt)
        return 0 if verdict["valid"] else 1
    comp = receipt["comparison"]
    _emit_json(
        {
            "schema_version": receipt["schema_version"],
            "out_path": str(out_path),
            "bytes": out_path.stat().st_size,
            "content_sha256": receipt["content_sha256"],
            "file_sha256": file_sha,
            "public_key_fingerprint": verdict["public_key_fingerprint"],
            "verified": bool(verdict["valid"]),
            "seed": args.seed,
            "static_consensus_baseline": comp["static_consensus_baseline"],
            "rn_kernel_defense_only": comp["rn_kernel_defense_only"],
            "darwin_ascent_offense": comp["darwin_ascent_offense"],
            "deltas_offense_vs_consensus": comp["deltas_offense_vs_consensus"],
            "deltas_offense_vs_defense": comp["deltas_offense_vs_defense"],
            "map_elites_coverage": receipt["map_elites"]["coverage"],
            "map_elites_erank": receipt["map_elites"]["pooled_erank"],
            "null_martingale_check": receipt["null_martingale_check"],
        }
    )
    return 0 if verdict["valid"] else 1


def _cmd_interface_drift(args: argparse.Namespace) -> int:
    if args.verify is not None:
        result = verify_interface_drift_receipt(args.verify, pubkey_b64=args.pubkey)
        _emit_json(result)
        return 0 if result["valid"] else 1

    if args.audit is not None:
        out_path = Path(args.out) if args.out is not None else None
        receipt = audit_experiment_report(
            args.audit,
            ambient_dim=args.ambient_dim,
            seed=args.seed,
            out_path=out_path,
        )
        verdict = (
            verify_interface_drift_receipt(out_path, pubkey_b64=args.pubkey)
            if out_path is not None
            else verify_interface_drift_receipt(receipt, pubkey_b64=args.pubkey)
        )
        if args.json:
            _emit_json(receipt)
            return 0 if verdict["valid"] else 1
        _emit_json(
            {
                "schema_version": receipt["schema_version"],
                "out_path": str(out_path) if out_path is not None else None,
                "content_sha256": receipt["content_sha256"],
                "public_key_fingerprint": verdict["public_key_fingerprint"],
                "verified": bool(verdict["valid"]),
                "summary": receipt["summary"],
                "procrustes_rank_gate": receipt["procrustes_rank_gate"],
                "arms": {
                    name: {
                        "verdict": a["verdict"],
                        "scalar_geometry_blind": a["scalar_geometry_blind"],
                        "forgetting_rate": a["forgetting_rate"],
                        "subspace_drift_sin2": a["subspace_drift_sin2"],
                        "ft_to_base_recovery_rate": a["ft_to_base_recovery_rate"],
                    }
                    for name, a in receipt["arms"].items()
                },
            }
        )
        return 0 if verdict["valid"] else 1

    out_path = Path(args.out) if args.out is not None else Path("out/interface_drift_report.json")
    receipt = run_interface_drift_benchmark(seed=args.seed, out_path=out_path)
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    verdict = verify_interface_drift_receipt(out_path, pubkey_b64=args.pubkey)
    if args.json:
        _emit_json(receipt)
        return 0 if verdict["valid"] else 1
    _emit_json(
        {
            "schema_version": receipt["schema_version"],
            "out_path": str(out_path),
            "bytes": out_path.stat().st_size,
            "content_sha256": receipt["content_sha256"],
            "file_sha256": file_sha,
            "public_key_fingerprint": verdict["public_key_fingerprint"],
            "verified": bool(verdict["valid"]),
            "seed": args.seed,
            "scenarios": {
                k: v["verdict"] for k, v in receipt["scenarios"].items()
            },
            "calibration": receipt["calibration"],
        }
    )
    return 0 if verdict["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="darwin-immune",
        description=(
            "Metaventions BoundaryCore (darwin-immune-compiler): immune verification "
            "compiler, Boundary Tomography v3.0, and mlock-lease certificate bridge."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run 25-generation Darwin-Immune evolution, 5-vector red-team, and Observatory.",
    )
    p_demo.add_argument(
        "domain",
        choices=("harness", "quant"),
        help="Built-in DomainAdapter demo to run (harness or quant).",
    )
    p_demo.add_argument("--generations", type=int, default=25, help="NSGA-II generations (default: 25).")
    p_demo.add_argument("--population", type=int, default=24, help="Population size (default: 24).")
    p_demo.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_demo.add_argument("--out-dir", help="Output directory for JSON artifacts and observatory.html.")
    p_demo.add_argument("--open", action="store_true", help="Open observatory.html in the default browser.")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_demo.set_defaults(func=_cmd_demo)

    p_rt = sub.add_parser(
        "red-team",
        help="Execute 5-vector adversarial immune red-team attacks across adapters.",
    )
    p_rt.add_argument(
        "--domain",
        choices=("harness", "quant", "all"),
        default="all",
        help="Domain adapter(s) to red-team (default: all).",
    )
    p_rt.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_rt.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_rt.set_defaults(func=_cmd_red_team)

    p_mlock = sub.add_parser(
        "verify-mlock",
        help=(
            "Verify an mlock-lease artifact, audit report, vault proof "
            "(mlock.vault_proof.v0.1), or bundle offline, or correlate with a TomographyReceipt."
        ),
    )
    p_mlock.add_argument(
        "path",
        help="Path to mlock-lease JSON artifact (bundle, audit report, or mlock.vault_proof.v0.1).",
    )
    p_mlock.add_argument(
        "--pubkey",
        default=None,
        help="Optional pinned base64 Ed25519 public key overriding artifact metadata.",
    )
    p_mlock.add_argument(
        "--tomography",
        default=None,
        help="Optional path to a TomographyReceipt JSON file to emit a correlated BoundaryCoreGateDecision.",
    )
    p_mlock.add_argument(
        "--vault-proof",
        default=None,
        help="Optional path to an mlock.vault_proof.v0.1 JSON manifest or page proof to verify/correlate.",
    )
    p_mlock.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit 1 on QUARANTINE/HALT_AND_SEAL recommendations (or WARN when correlating).",
    )
    p_mlock.set_defaults(func=_cmd_verify_mlock)

    p_radar = sub.add_parser(
        "spectral-radar",
        help="Run the 2-track Cross-Family Spectral Contagion Radar benchmark or verify a signed receipt.",
    )
    radar_mode = p_radar.add_mutually_exclusive_group(required=True)
    radar_mode.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the deterministic 2-track benchmark + 100 null controls and write a signed JSON receipt.",
    )
    radar_mode.add_argument(
        "--verify",
        default=None,
        help="Verify a boundarycore.spectral_radar.v0.1 signed receipt JSON offline (exit 0 valid, 1 invalid).",
    )
    p_radar.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for --benchmark (default: 42).")
    p_radar.add_argument(
        "--out",
        default="out/spectral_contagion_report.json",
        help="Output path for --benchmark (default: out/spectral_contagion_report.json).",
    )
    p_radar.add_argument(
        "--pubkey",
        default=None,
        help="Optional pinned base64 Ed25519 public key overriding receipt metadata.",
    )
    p_radar.set_defaults(func=_cmd_spectral_radar)

    p_rn = sub.add_parser(
        "rn-kernel",
        help="Run the Range-Nullspace Proof-Carrying Kernel benchmark, audit an input JSON, or verify a signed receipt.",
    )
    rn_mode = p_rn.add_mutually_exclusive_group(required=True)
    rn_mode.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the deterministic 3-scenario benchmark + 50-null/25-hallucination calibration and write a signed receipt.",
    )
    rn_mode.add_argument(
        "--audit",
        default=None,
        help="Path to JSON input containing sensors, y_obs, x_hat, priors, feature_claims, and candidate_sensors.",
    )
    rn_mode.add_argument(
        "--verify",
        default=None,
        help="Verify an rn_kernel.report.v0.1 signed receipt JSON offline (exit 0 valid, 1 invalid).",
    )
    p_rn.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_rn.add_argument(
        "--out",
        default=None,
        help="Output path for signed receipt JSON (defaults to out/rn_kernel_report.json for --benchmark).",
    )
    p_rn.add_argument(
        "--pubkey",
        default=None,
        help="Optional pinned base64 Ed25519 public key overriding receipt metadata.",
    )
    p_rn.add_argument("--json", action="store_true", help="Emit full JSON receipt/report output.")
    p_rn.set_defaults(func=_cmd_rn_kernel)

    p_asc = sub.add_parser(
        "ascent",
        help="Run the DARWIN-ASCENT v0.7.0 offensive S-curve benchmark, walk-forward panel evaluation, or verify a signed receipt.",
    )
    asc_mode = p_asc.add_mutually_exclusive_group(required=True)
    asc_mode.add_argument(
        "--benchmark",
        action="store_true",
        help="Run the deterministic 3-regime nonstationary S-curve benchmark and write a signed receipt.",
    )
    asc_mode.add_argument(
        "--panel",
        default=None,
        help="Path to external panel JSON with {events: [{date, ticker, features, fwd_ret_5d, fwd_ret_20d, bench_ret_5d, bench_ret_20d}]}.",
    )
    asc_mode.add_argument(
        "--verify",
        default=None,
        help="Verify a darwin_ascent.report.v0.1 signed receipt JSON offline (exit 0 valid, 1 invalid).",
    )
    p_asc.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_asc.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help="Round-trip transaction cost in bps (defaults: 5.0 for --benchmark, 10.0 for --panel).",
    )
    p_asc.add_argument("--alpha", type=float, default=0.05, help="Ramdas e-process significance level (default: 0.05).")
    p_asc.add_argument("--max-weight", type=float, default=0.35, help="Per-cell weight cap in allocator (default: 0.35).")
    p_asc.add_argument(
        "--out",
        default=None,
        help="Output path for signed receipt JSON (defaults to out/ascent_report.json for --benchmark).",
    )
    p_asc.add_argument(
        "--pubkey",
        default=None,
        help="Optional pinned base64 Ed25519 public key overriding receipt metadata.",
    )
    p_asc.add_argument("--json", action="store_true", help="Emit full JSON receipt output.")
    p_asc.set_defaults(func=_cmd_ascent)

    p_id = sub.add_parser(
        "interface-drift",
        help="Run Interface Drift & Dark-Memory v0.8.0 benchmark, audit an experiment JSON, or verify a signed receipt.",
    )
    id_mode = p_id.add_mutually_exclusive_group(required=True)
    id_mode.add_argument("--benchmark", action="store_true", help="Run the deterministic benchmark + calibration and write a signed receipt.")
    id_mode.add_argument("--audit", default=None, help="Audit an OFT/LoRA/eval JSON report (e.g. oft_plato_results_L4.json).")
    id_mode.add_argument("--verify", default=None, help="Verify an interface_drift.report.v0.1 signed receipt offline.")
    p_id.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_id.add_argument("--ambient-dim", type=int, default=1536, help="Ambient embedding/hidden dimension for ProcrustesRankGate (default: 1536).")
    p_id.add_argument("--out", default=None, help="Output path for signed receipt JSON.")
    p_id.add_argument("--pubkey", default=None, help="Optional pinned base64 Ed25519 public key.")
    p_id.add_argument("--json", action="store_true", help="Emit full JSON receipt output.")
    p_id.set_defaults(func=_cmd_interface_drift)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
