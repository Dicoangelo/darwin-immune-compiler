"""Tests for Metaventions BoundaryCore v0.7.0: DARWIN-ASCENT Offensive S-Curve Engine."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pytest

import darwin_immune
from darwin_immune import (
    ASCENT_BENCHMARK_SCOPE,
    ASCENT_PANEL_SCOPE,
    ASCENT_SCHEMA_VERSION,
    PQC_RESERVED_ALG,
    BayesianExpansionSelector,
    OrthogonalMapElitesArchive,
    RoVeRSIRollingGate,
    UniversalDynamicPortfolioAllocator,
    __version__,
    build_ascent_receipt,
    deflated_sharpe_ratio,
    generate_ed25519_keypair,
    run_ascent_benchmark,
    run_ascent_on_panel,
    verify_ascent_receipt,
)
from darwin_immune.cli import main as cli_main


@pytest.fixture(scope="module")
def benchmark_receipt() -> dict:
    return run_ascent_benchmark(seed=42)


def test_version_and_public_exports() -> None:
    assert __version__ == "0.7.0"
    for sym in (
        "ASCENT_SCHEMA_VERSION",
        "ASCENT_BENCHMARK_SCOPE",
        "ASCENT_PANEL_SCOPE",
        "ArchiveElite",
        "OrthogonalMapElitesArchive",
        "BayesianExpansionSelector",
        "RoVeRSIRollingGate",
        "UniversalDynamicPortfolioAllocator",
        "deflated_sharpe_ratio",
        "build_ascent_receipt",
        "verify_ascent_receipt",
        "run_ascent_benchmark",
        "run_ascent_on_panel",
    ):
        assert hasattr(darwin_immune, sym), f"Missing export: {sym}"


def test_pure_stdlib_ast_and_hygiene_audit() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("src/darwin_immune/ascent.py", "tests/test_ascent.py"):
        path = repo_root / rel
        source = path.read_text(encoding="utf-8")
        assert "\u2014" not in source, f"em dash found in {rel}"
        assert "\u2013" not in source, f"en dash found in {rel}"
        assert "".join(("e", "z", "r", "a")) not in source.lower(), f"disallowed token in {rel}"
        if rel.startswith("src/"):
            tree = ast.parse(source)
            stdlib = sys.stdlib_module_names
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        assert root in stdlib, f"Non-stdlib import detected: {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    root = node.module.split(".")[0]
                    assert root in stdlib, f"Non-stdlib import detected: {node.module}"


def test_map_elites_prevents_rank1_collapse_and_retains_orthogonals() -> None:
    rng = random.Random(7)
    base = [rng.gauss(0.0, 1.0) for _ in range(40)]
    # Two clones correlated ~0.96 with base
    clone_weak = [0.96 * b + 0.28 * rng.gauss(0.0, 1.0) for b in base]
    clone_strong = [0.97 * b + 0.24 * rng.gauss(0.0, 1.0) for b in base]
    # Two orthogonal strategies using cyclic shifts / orthogonal basis
    ortho_1 = [math.sin(i * 0.7) for i in range(40)]
    ortho_2 = [math.cos(i * 1.9) for i in range(40)]
    ortho_3 = [1.0 if (i % 4) < 2 else -1.0 for i in range(40)]

    archive_clones = OrthogonalMapElitesArchive(n_orthogonality_bins=4, n_horizon_bins=3, reference_vector=base)
    ok0, cell0, _ = archive_clones.insert("base", base, 0.50, horizon_bars=20)
    ok1, cell1, _ = archive_clones.insert("clone_weak", clone_weak, 0.40, horizon_bars=20)
    ok2, cell2, _ = archive_clones.insert("clone_strong", clone_strong, 0.80, horizon_bars=20)
    assert ok0 is True
    assert cell0 == (0, 2)
    assert cell1 == (0, 2)
    assert cell2 == (0, 2)
    assert ok1 is False
    assert ok2 is True
    assert len(archive_clones.elites) == 1
    assert archive_clones.elites[0].candidate_id == "clone_strong"
    assert archive_clones.pooled_erank()["erank"] == pytest.approx(1.0, abs=1e-6)

    archive_div = OrthogonalMapElitesArchive(n_orthogonality_bins=4, n_horizon_bins=3, reference_vector=base)
    archive_div.insert("base", base, 0.50, horizon_bars=20)
    archive_div.insert("clone_weak", clone_weak, 0.40, horizon_bars=20)
    archive_div.insert("ortho_1", ortho_1, 0.30, horizon_bars=5)
    archive_div.insert("ortho_2", ortho_2, 0.35, horizon_bars=10)
    archive_div.insert("ortho_3", ortho_3, 0.45, horizon_bars=20)
    summary = archive_div.summary()
    assert summary["occupied_cells"] == 4
    assert summary["coverage"] == pytest.approx(4.0 / 12.0, abs=1e-6)
    assert summary["pooled_erank"] > 3.2
    assert summary["rejections"] == 1


def test_bayesian_gp_ids_prefers_informative_orthogonal_lineage() -> None:
    sel = BayesianExpansionSelector(length_scale=0.5, signal_var=1.0, noise_var=0.01)
    # Heavily sample the consensus clone region [0.0, 0.0] with modest reward 0.5
    for _ in range(5):
        sel.observe([0.0, 0.0], 0.5)
    mu_seen, sig_seen = sel.predict([0.0, 0.0])
    mu_far, sig_far = sel.predict([1.0, 1.0])
    assert mu_seen == pytest.approx(0.5, abs=0.05)
    assert sig_seen < 0.1
    assert sig_far > 0.9

    # Candidate A: already saturated near [0, 0]
    # Candidate B: unvisited orthogonal region [1, 1] with high uncertainty/info gain
    # Candidate C: heavily sampled poor region [2, 0] with low mean
    for _ in range(4):
        sel.observe([2.0, 0.0], -1.0)
    pick = sel.select_next(
        [
            {"id": "saturated_clone", "features": [0.02, 0.0], "cost_usd": 1.0, "delta_logdet": 0.1},
            {"id": "novel_orthogonal", "features": [1.0, 1.0], "cost_usd": 1.0, "delta_logdet": 0.9},
            {"id": "dominated_poor", "features": [2.0, 0.0], "cost_usd": 1.0, "delta_logdet": 0.1},
        ]
    )
    assert pick["selected_id"] == "novel_orthogonal"
    psi_map = {c["id"]: c["psi"] for c in pick["candidates"]}
    assert psi_map["novel_orthogonal"] < psi_map["saturated_clone"]
    assert psi_map["novel_orthogonal"] < psi_map["dominated_poor"]

    # Pure prior tie-breaking uses D-optimal delta_logdet / cost_usd
    fresh = BayesianExpansionSelector()
    tie_pick = fresh.select_next(
        [
            {"id": "expensive_low", "features": [0.0, 0.0], "cost_usd": 10.0, "delta_logdet": 0.5},
            {"id": "cheap_ortho", "features": [1.0, 1.0], "cost_usd": 1.0, "delta_logdet": 0.8},
        ]
    )
    assert tie_pick["selected_id"] == "cheap_ortho"


def test_roversi_zero_lookahead_and_noise_gate() -> None:
    gate = RoVeRSIRollingGate(alpha=0.05, max_kelly=0.5, min_unseen_obs=8, min_t_stat=1.645)
    gate.register("noise_fit_rule", proposed_at_batch=5)
    # Attempting to evaluate on batch <= 5 must raise ValueError (zero lookahead)
    with pytest.raises(ValueError, match="Zero-lookahead violation"):
        gate.evaluate_batch("noise_fit_rule", 5, [0.05, 0.04, 0.06])
    with pytest.raises(ValueError, match="Zero-lookahead violation"):
        gate.evaluate_batch("noise_fit_rule", 3, [0.05])

    # Non-strict mode records violation and flags REJECT_LOOKAHEAD
    soft_gate = RoVeRSIRollingGate(strict_no_lookahead=False)
    soft_gate.register("peek_rule", proposed_at_batch=4)
    soft_status = soft_gate.evaluate_batch("peek_rule", 4, [0.1])
    assert soft_status["verdict"] == "REJECT_LOOKAHEAD"
    assert soft_status["lookahead_violations"] == 1

    # Pure zero-mean noise unseen batches get blocked (not PROMOTE)
    rng = random.Random(123)
    noise_rets = [rng.gauss(0.0, 0.02) for _ in range(40)]
    noise_status = gate.evaluate_batch("noise_fit_rule", 6, noise_rets)
    assert noise_status["verdict"] != "PROMOTE"
    assert noise_status["e_value"] < 20.0

    # Strong positive genuine edge on unseen batches crosses E_t >= 20.0 and promotes
    gate.register("real_edge_rule", proposed_at_batch=5)
    edge_rets = [0.015 + rng.gauss(0.0, 0.01) for _ in range(40)]
    edge_status = gate.evaluate_batch("real_edge_rule", 6, edge_rets)
    assert edge_status["e_value"] >= 20.0
    assert edge_status["paired_t_stat"] >= 1.645
    assert edge_status["verdict"] == "PROMOTE"


def test_ramdas_e_process_null_martingale_control() -> None:
    rng = random.Random(2026)
    n_trials = 600
    false_alarms = 0
    terminal_es: list[float] = []
    for i in range(n_trials):
        gate = RoVeRSIRollingGate(alpha=0.05, max_kelly=0.5, min_unseen_obs=8, min_t_stat=1.645)
        gate.register(f"null_{i}", proposed_at_batch=0)
        rets = [rng.gauss(0.0, 0.015) for _ in range(60)]
        st = gate.evaluate_batch(f"null_{i}", 1, rets)
        terminal_es.append(st["e_value"])
        if st["max_e_value"] >= 20.0:
            false_alarms += 1
    terminal_es.sort()
    assert false_alarms / float(n_trials) <= 0.05
    assert terminal_es[n_trials // 2] <= 1.0
    assert (sum(terminal_es) / len(terminal_es)) <= 1.15


def test_universal_portfolio_weights_cap_throttle_and_thin_rn_floor() -> None:
    alloc = UniversalDynamicPortfolioAllocator(
        eta=15.0,
        fixed_share=0.08,
        max_weight=0.35,
        rn_floor_reserve=0.05,
        dd_throttle_start=0.08,
        dd_throttle_full=0.25,
        dd_min_exposure=0.25,
    )
    # Small universe K=2 cannot exceed 2 * 0.35 = 0.70; residual sits in cash
    small = alloc.allocate(["a", "b"])
    assert sum(small["deployed_weights"].values()) + small["cash_weight"] == pytest.approx(1.0, abs=1e-10)
    assert all(w <= 0.35 + 1e-10 for w in small["deployed_weights"].values())
    assert small["cash_weight"] == pytest.approx(0.30, abs=1e-10)

    # Full universe K=5 sums to 1.0, every cell <= 0.35, Hedge tilts toward winner
    for _ in range(20):
        res = alloc.update({"s0": 0.04, "s1": 0.005, "s2": -0.01, "s3": 0.0, "s4": 0.002})
    assert sum(res["target_weights"].values()) == pytest.approx(1.0, abs=1e-10)
    assert sum(res["deployed_weights"].values()) + res["cash_weight"] == pytest.approx(1.0, abs=1e-10)
    assert all(w <= 0.35 + 1e-10 for w in res["target_weights"].values())
    assert res["target_weights"]["s0"] == pytest.approx(0.35, abs=1e-6)

    # Drawdown throttle activates after sharp loss
    throttled = alloc.update({"s0": -0.18, "s1": -0.18, "s2": -0.18, "s3": -0.18, "s4": -0.18}, portfolio_return=-0.18)
    assert throttled["drawdown"] >= 0.15
    assert throttled["exposure_scale"] < 1.0
    assert throttled["cash_weight"] > 0.0

    # Thin RN-Kernel floor holds a thin 5% reserve (does not freeze whole book to 0)
    fresh = UniversalDynamicPortfolioAllocator(max_weight=0.35, rn_floor_reserve=0.05)
    # Collinear sensors leave nullspace open -> QUARANTINE_NULLSPACE -> 5% reserve only
    rank1_mat = [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
    floored = fresh.allocate(
        ["c0", "c1", "c2", "c3"],
        recent_sensor_matrix=rank1_mat,
        latest_sensor_obs=[0.0, 0.0],
    )
    assert floored["rn_floor"]["verdict"] == "QUARANTINE_NULLSPACE"
    assert floored["exposure_scale"] == pytest.approx(0.95, abs=1e-8)
    assert floored["cash_weight"] == pytest.approx(0.05, abs=1e-8)
    assert sum(floored["deployed_weights"].values()) + floored["cash_weight"] == pytest.approx(1.0, abs=1e-10)


def test_deflated_sharpe_ratio_decreases_with_trial_count() -> None:
    rng = random.Random(55)
    rets = [0.004 + rng.gauss(0.0, 0.015) for _ in range(120)]
    d1 = deflated_sharpe_ratio(rets, 1)["dsr"]
    d10 = deflated_sharpe_ratio(rets, 10)["dsr"]
    d100 = deflated_sharpe_ratio(rets, 100)["dsr"]
    d1000 = deflated_sharpe_ratio(rets, 1000)["dsr"]
    assert 0.0 <= d1000 < d100 < d10 < d1 <= 1.0

    tiny = deflated_sharpe_ratio([0.01, 0.02], 5)
    assert tiny["dsr"] == 0.0


def test_benchmark_offense_beats_both_baselines(benchmark_receipt: dict) -> None:
    assert benchmark_receipt["schema_version"] == ASCENT_SCHEMA_VERSION
    assert benchmark_receipt["scope_and_non_leakage"] == {
        "proves_byte_commitment_only": True,
        "empirical_scope": ASCENT_BENCHMARK_SCOPE,
        "paper_only": True,
        "orders_placed": 0,
    }
    assert benchmark_receipt["paper_only"] is True
    assert benchmark_receipt["orders_placed"] == 0
    assert benchmark_receipt["crypto_envelope"]["pqc_reserved_alg"] == PQC_RESERVED_ALG
    assert verify_ascent_receipt(benchmark_receipt)["valid"] is True

    assert benchmark_receipt["consensus_pair_correlation"] > 0.90
    comp = benchmark_receipt["comparison"]
    base = comp["static_consensus_baseline"]
    defense = comp["rn_kernel_defense_only"]
    offense = comp["darwin_ascent_offense"]

    assert offense["cumulative_log_growth"] > base["cumulative_log_growth"]
    assert offense["cumulative_log_growth"] > defense["cumulative_log_growth"]
    assert offense["sharpe_ratio"] > base["sharpe_ratio"]
    assert offense["sharpe_ratio"] > defense["sharpe_ratio"]
    assert offense["effective_rank"] > base["effective_rank"]
    assert offense["effective_rank"] > defense["effective_rank"]
    assert offense["max_drawdown_pct"] < base["max_drawdown_pct"]
    assert offense["vs_consensus_e_value"] >= 20.0
    assert offense["vs_consensus_verdict"] == "PROMOTE"
    assert benchmark_receipt["roversi_gate"]["lookahead_violations_total"] == 0
    assert benchmark_receipt["null_martingale_check"]["false_alarm_rate"] <= 0.10


def test_run_ascent_on_panel_walk_forward_and_cost_sensitivity(tmp_path: Path) -> None:
    rng = random.Random(314)
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    events = []
    for d in range(18):
        date_str = f"2026-01-{d + 1:02d}"
        for idx, tk in enumerate(tickers):
            f_mom = rng.gauss(0.0, 1.0)
            f_val = rng.gauss(0.0, 1.0)
            f_noise = rng.gauss(0.0, 1.0)
            bench5 = 0.001 + rng.gauss(0.0, 0.005)
            bench20 = 0.004 + rng.gauss(0.0, 0.010)
            # True signal on f_mom (short) and f_val (long), zero signal on f_noise
            r5 = bench5 + 0.012 * f_mom + rng.gauss(0.0, 0.006)
            r20 = bench20 + 0.015 * f_val + rng.gauss(0.0, 0.010)
            events.append(
                {
                    "date": date_str,
                    "ticker": tk,
                    "features": {"mom": f_mom, "val": f_val, "noise": f_noise, "idx_bias": float(idx) * 0.1},
                    "fwd_ret_5d": r5,
                    "fwd_ret_20d": r20,
                    "bench_ret_5d": bench5,
                    "bench_ret_20d": bench20,
                }
            )
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps({"events": events}), encoding="utf-8")

    rec_zero = run_ascent_on_panel(panel_path, seed=42, cost_bps=0.0, alpha=0.05, max_weight=0.35)
    rec_cost = run_ascent_on_panel(panel_path, seed=42, cost_bps=10.0, alpha=0.05, max_weight=0.35)

    assert rec_cost["scope_and_non_leakage"]["empirical_scope"] == ASCENT_PANEL_SCOPE
    assert rec_cost["scope_and_non_leakage"]["paper_only"] is True
    assert rec_cost["scope_and_non_leakage"]["orders_placed"] == 0
    assert verify_ascent_receipt(rec_cost)["valid"] is True

    m_zero = rec_zero["metrics"]
    m_cost = rec_cost["metrics"]
    for key in (
        "per_signal_hit_rate",
        "portfolio_cum_return_pct",
        "benchmark_cum_return_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "mean_one_way_turnover",
        "top2_ticker_concentration",
        "dsr",
        "ramdas_terminal_e_value",
        "effective_independent_strategies_erank",
    ):
        assert key in m_cost
    assert m_cost["portfolio_cum_return_pct"] < m_zero["portfolio_cum_return_pct"]
    assert 0.0 <= m_cost["top2_ticker_concentration"] <= 1.0
    assert m_cost["per_signal_hit_rate"] > 0.55
    assert rec_cost["roversi_gate"]["lookahead_violations_total"] == 0


def test_receipt_verify_and_tamper_rejection(tmp_path: Path) -> None:
    seed32, _ = generate_ed25519_keypair()
    receipt = build_ascent_receipt(
        {"sample_val": 99},
        signing_seed=seed32,
        key_id="ascent-test-key",
    )
    pub_b64 = receipt["crypto_envelope"]["public_key_b64"]
    ok = verify_ascent_receipt(receipt, pubkey_b64=pub_b64)
    assert ok["valid"] is True
    assert ok["attestation_mode"] == "pinned_key"

    # Wrong key fails closed
    _, other_pub = generate_ed25519_keypair()
    wrong_b64 = base64.b64encode(other_pub).decode("ascii")
    assert verify_ascent_receipt(receipt, pubkey_b64=wrong_b64)["valid"] is False

    # Bad PQC field fails closed
    bad_pqc = json.loads(json.dumps(receipt))
    bad_pqc["crypto_envelope"]["pqc_reserved_alg"] = "NONE"
    assert verify_ascent_receipt(bad_pqc)["valid"] is False

    # Violating paper_only or orders_placed fails closed
    bad_paper = json.loads(json.dumps(receipt))
    bad_paper["paper_only"] = False
    assert verify_ascent_receipt(bad_paper)["valid"] is False

    bad_orders = json.loads(json.dumps(receipt))
    bad_orders["orders_placed"] = 1
    assert verify_ascent_receipt(bad_orders)["valid"] is False

    # 1-byte tamper fails closed in-memory and via CLI
    clean_path = tmp_path / "ascent_clean.json"
    clean_text = json.dumps(receipt, indent=2) + "\n"
    clean_path.write_text(clean_text, encoding="utf-8")
    assert cli_main(["ascent", "--verify", str(clean_path)]) == 0

    tampered_path = tmp_path / "ascent_tampered.json"
    tampered_path.write_text(clean_text.replace("99", "98", 1), encoding="utf-8")
    assert verify_ascent_receipt(tampered_path)["valid"] is False
    assert cli_main(["ascent", "--verify", str(tampered_path)]) == 1


def test_cli_benchmark_panel_and_verify_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench_out = tmp_path / "ascent_bench.json"
    assert cli_main(["ascent", "--benchmark", "--seed", "42", "--out", str(bench_out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema_version"] == ASCENT_SCHEMA_VERSION
    assert summary["verified"] is True
    assert cli_main(["ascent", "--verify", str(bench_out)]) == 0
    capsys.readouterr()

    panel_in = tmp_path / "mini_panel.json"
    panel_out = tmp_path / "mini_panel_out.json"
    rng = random.Random(9)
    panel_in.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "date": f"2026-02-{d + 1:02d}",
                        "ticker": tk,
                        "features": {"alpha": rng.gauss(0.0, 1.0), "beta": rng.gauss(0.0, 1.0)},
                        "fwd_ret_5d": rng.gauss(0.002, 0.01),
                        "fwd_ret_20d": rng.gauss(0.005, 0.02),
                        "bench_ret_5d": 0.001,
                        "bench_ret_20d": 0.003,
                    }
                    for d in range(8)
                    for tk in ("X", "Y", "Z")
                ]
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            ["ascent", "--panel", str(panel_in), "--cost-bps", "10", "--out", str(panel_out), "--json"]
        )
        == 0
    )
    panel_receipt = json.loads(capsys.readouterr().out)
    assert panel_receipt["schema_version"] == ASCENT_SCHEMA_VERSION
    assert panel_receipt["scope_and_non_leakage"]["empirical_scope"] == ASCENT_PANEL_SCOPE
    assert verify_ascent_receipt(panel_out)["valid"] is True
    assert cli_main(["ascent", "--verify", str(panel_out)]) == 0


def test_deterministic_report_reproducibility(benchmark_receipt: dict) -> None:
    report_path = Path(__file__).resolve().parents[1] / "out" / "ascent_report.json"
    if not report_path.exists():
        pytest.skip("out/ascent_report.json not yet generated")
    raw_text = report_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw_text
    assert "\u2013" not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["content_sha256"] == benchmark_receipt["content_sha256"]
    assert hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == hashlib.sha256(
        (json.dumps(benchmark_receipt, indent=2, sort_keys=False) + "\n").encode("utf-8")
    ).hexdigest()
    assert verify_ascent_receipt(report_path)["valid"] is True
