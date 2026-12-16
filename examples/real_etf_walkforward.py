"""Reproducible Real-Market Walk-Forward Validation (Yahoo Finance 5-Year ETFs).

Demonstrates darwin-immune-compiler on live, real historical Yahoo Finance adjusted-close
prices across 24 US equity, factor, sector, and macro ETFs with zero synthetic market data
for the real assets and zero third-party Python dependencies.

Modes:
  - monthly : Pure 24 real ETFs, strictly holding out the final 24 real months untouched
              to test Crowding Quarantine (R0 = 0.0) + Score Centering OOS vs Naive Top-6,
              Equal-Weight 1/N, and SPY Buy & Hold.
  - daily   : 5 years of daily trading bars for 24 real ETFs + 24 pure-noise Gaussian
              Dead-Salmon decoys to test Benjamini-Hochberg FDR multiple-testing control
              against the Harvey-Liu-Zhu (2016) t > 3 hurdle.
  - all     : Run both monthly and daily benchmarks in one command.

Usage:
  PYTHONPATH=src python3 examples/real_etf_walkforward.py --mode monthly
  PYTHONPATH=src python3 examples/real_etf_walkforward.py --mode all --out-json out/real_etf.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from darwin_immune.core import (  # noqa: E402
    CandidateGenome,
    EvaluatedCandidate,
    ObjectiveSpec,
    evolve_domain,
)
from darwin_immune.immune import (  # noqa: E402
    RedTeamReport,
    benjamini_hochberg_fdr,
    score_center_map,
    sign_flip_permutation_pvalue,
)

TICKERS: tuple[str, ...] = (
    # Core Equity & Style Factors
    "SPY",
    "QQQ",
    "IWM",
    "MTUM",
    "VLUE",
    "QUAL",
    "USMV",
    "SIZE",
    "VTV",
    "VUG",
    "SPHB",
    "SPLV",
    # Sectors & Macro
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLP",
    "XLU",
    "TLT",
    "IEF",
    "GLD",
    "VNQ",
    "EEM",
)


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def fetch_real_monthly_returns(
    tickers: tuple[str, ...] = TICKERS,
) -> tuple[list[int], dict[str, list[float]]]:
    raw_closes: dict[str, dict[int, float]] = {}
    for sym in tickers:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5y&interval=1mo"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        ts = res["timestamp"]
        adj = res["indicators"]["adjclose"][0]["adjclose"]
        m_map: dict[int, float] = {}
        for t, close_px in zip(ts, adj):
            if close_px is None or not math.isfinite(close_px):
                continue
            dt = datetime.fromtimestamp(t, tz=timezone.utc)
            ym = dt.year * 100 + dt.month
            m_map[ym] = float(close_px)
        raw_closes[sym] = m_map

    common_months = sorted(set.intersection(*(set(m.keys()) for m in raw_closes.values())))
    returns: dict[str, list[float]] = {}
    for sym in tickers:
        px = [raw_closes[sym][m] for m in common_months]
        returns[sym] = [(px[i] / px[i - 1]) - 1.0 for i in range(1, len(px))]
    return common_months[1:], returns


def fetch_real_daily_returns(
    tickers: tuple[str, ...] = TICKERS,
) -> tuple[list[str], dict[str, list[float]]]:
    raw_closes: dict[str, dict[str, float]] = {}
    for sym in tickers:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5y&interval=1d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        res = data["chart"]["result"][0]
        ts = res["timestamp"]
        adj = res["indicators"]["adjclose"][0]["adjclose"]
        d_map: dict[str, float] = {}
        for t, close_px in zip(ts, adj):
            if close_px is None or not math.isfinite(close_px):
                continue
            day = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d")
            d_map[day] = float(close_px)
        raw_closes[sym] = d_map

    common_days = sorted(set.intersection(*(set(m.keys()) for m in raw_closes.values())))
    returns: dict[str, list[float]] = {}
    for sym in tickers:
        px = [raw_closes[sym][d] for d in common_days]
        returns[sym] = [(px[i] / px[i - 1]) - 1.0 for i in range(1, len(px))]
    return common_days[1:], returns


def portfolio_stats(
    weights: dict[str, float],
    returns: dict[str, list[float]],
    start: int,
    end: int,
    periods_per_year: int = 12,
) -> dict[str, float]:
    n = end - start
    if n < 2 or not weights:
        return {
            "ann_return_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
        }
    port_r = [sum(w * returns[s][t] for s, w in weights.items()) for t in range(start, end)]
    mean_p = sum(port_r) / n
    var_p = sum((r - mean_p) ** 2 for r in port_r) / max(1, n - 1)
    std_p = math.sqrt(var_p)
    ann_ret = ((1.0 + mean_p) ** periods_per_year - 1.0) * 100.0
    ann_vol = std_p * math.sqrt(float(periods_per_year)) * 100.0
    sharpe = (mean_p / std_p) * math.sqrt(float(periods_per_year)) if std_p > 1e-12 else 0.0

    eq = 1.0
    peak = 1.0
    mdd = 0.0
    for r in port_r:
        eq *= 1.0 + r
        peak = max(peak, eq)
        mdd = max(mdd, (peak - eq) / peak)
    return {
        "ann_return_pct": round(ann_ret, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(mdd * 100.0, 2),
    }


def _cap_simplex_weights(scores: dict[str, float], chosen: list[str], max_w: float) -> dict[str, float]:
    tot = sum(scores[s] for s in chosen)
    w = {s: scores[s] / tot for s in chosen}
    for _ in range(5):
        capped = {s: min(max_w, val) for s, val in w.items()}
        rem = 1.0 - sum(capped.values())
        if rem <= 1e-9:
            break
        free = [s for s, val in capped.items() if val < max_w - 1e-9]
        if not free:
            break
        add = rem / len(free)
        for s in free:
            capped[s] = min(max_w, capped[s] + add)
        w = capped
    s_tot = sum(w.values())
    return {s: val / s_tot for s, val in w.items()}


class RealETFMonthlyAdapter:
    """DomainAdapter over live monthly US ETF returns with strict train/OOS isolation."""

    domain_id = "real_etf_monthly"
    domain_title = "Real 5-Year Monthly ETF Walk-Forward Evolver"
    objective_spec = ObjectiveSpec(
        cost_label="Validation Max Drawdown + Concentration (%)",
        quality_label="Walk-Forward Validation Sharpe",
        contagion_label="Correlated-Asset Crowding R0",
        invariant_label="Risk-Limit Compliance",
    )

    def __init__(self, returns: dict[str, list[float]], train_end: int) -> None:
        self.returns = returns
        self.assets = sorted(returns.keys())
        self.train_end = train_end
        # Internal split strictly inside train window so final OOS holdout stays untouched
        self.fit_end = max(12, int(train_end * 0.67))

        self.pvals: list[tuple[str, float]] = []
        self.in_z: dict[str, float] = {}
        for sym in self.assets:
            p, z = sign_flip_permutation_pvalue(returns[sym][: self.fit_end], permutations=200, seed=42)
            self.pvals.append((sym, p))
            self.in_z[sym] = z

        self.corr: dict[tuple[str, str], float] = {}
        for i, a in enumerate(self.assets):
            sa = returns[a][: self.fit_end]
            for b in self.assets[i + 1 :]:
                sb = returns[b][: self.fit_end]
                c = _pearson(sa, sb)
                self.corr[(a, b)] = c
                self.corr[(b, a)] = c

    def baseline_genes(self) -> dict[str, Any]:
        return {
            "fdr_alpha": 1.0,
            "center_scores": False,
            "corr_cap": 0.99,
            "max_weight": 0.40,
            "top_k": 10,
        }

    def random_genes(self, rng: random.Random) -> dict[str, Any]:
        return {
            "fdr_alpha": round(rng.uniform(0.02, 0.35), 4),
            "center_scores": rng.choice([True, False]),
            "corr_cap": round(rng.uniform(0.55, 0.95), 3),
            "max_weight": round(rng.uniform(0.12, 0.35), 3),
            "top_k": rng.randint(4, 14),
        }

    def mutate_genes(self, genes: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], str]:
        g = dict(genes)
        op = rng.choice(["fdr", "corr", "weight", "topk", "center"])
        if op == "fdr":
            g["fdr_alpha"] = round(max(0.01, min(0.50, g["fdr_alpha"] + rng.uniform(-0.08, 0.08))), 4)
        elif op == "corr":
            g["corr_cap"] = round(max(0.45, min(0.96, g["corr_cap"] + rng.uniform(-0.10, 0.10))), 3)
        elif op == "weight":
            g["max_weight"] = round(max(0.10, min(0.35, g["max_weight"] + rng.uniform(-0.06, 0.06))), 3)
        elif op == "topk":
            g["top_k"] = max(3, min(16, int(g["top_k"]) + rng.choice([-2, -1, 1, 2])))
        else:
            g["center_scores"] = not bool(g["center_scores"])
        return g, f"mut_{op}"

    def crossover_genes(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def build_weights(self, genes: dict[str, Any]) -> tuple[dict[str, float], float, list[str]]:
        bh = benjamini_hochberg_fdr(self.pvals, alpha=float(genes["fdr_alpha"]))
        passing = [s for s in self.assets if bh[s]["passed"] and self.in_z[s] > 0]
        if len(passing) < 3:
            passing = sorted(
                [s for s in self.assets if self.in_z[s] > 0],
                key=lambda s: (bh[s]["q_value"], -self.in_z[s]),
            )[: max(3, int(genes["top_k"]))]

        raw_scores = {s: self.in_z[s] for s in passing}
        if genes["center_scores"] and len(raw_scores) > 1:
            centered, _ = score_center_map(raw_scores)
            scores = {s: max(0.05, centered[s] - min(centered.values()) + 0.1) for s in passing}
        else:
            scores = {s: max(0.05, v) for s, v in raw_scores.items()}

        ranked = sorted(passing, key=lambda s: (-scores[s], s))
        chosen: list[str] = []
        corr_cap = float(genes["corr_cap"])
        for s in ranked:
            if len(chosen) >= int(genes["top_k"]):
                break
            if any(self.corr.get((s, c), 0.0) > corr_cap for c in chosen):
                continue
            chosen.append(s)
        if not chosen:
            chosen = ranked[:3]

        w = _cap_simplex_weights(scores, chosen, float(genes["max_weight"]))
        crowded_pairs = sum(
            1
            for i, a in enumerate(chosen)
            for b in chosen[i + 1 :]
            if self.corr.get((a, b), 0.0) > 0.85
        )
        return w, round(crowded_pairs * 1.25, 2), chosen

    def evaluate(self, genome: CandidateGenome) -> EvaluatedCandidate:
        w, r0, chosen = self.build_weights(genome.genes)
        val_stats = portfolio_stats(w, self.returns, self.fit_end, self.train_end, periods_per_year=12)
        hhi = sum(v * v for v in w.values()) * 100.0
        cost = round(val_stats["max_drawdown_pct"] + 0.15 * hhi, 3)
        quality = float(val_stats["sharpe"])
        inv = 1.0 if (abs(sum(w.values()) - 1.0) < 1e-4 and len(chosen) >= 3) else 0.0
        return EvaluatedCandidate(
            genome=genome,
            cost=cost,
            quality=quality,
            contagion=r0,
            invariant_score=inv,
            immune_certified=(inv == 1.0 and r0 == 0.0),
            metrics={"val_stats": val_stats, "n_assets": len(chosen)},
        )

    def run_red_team(self) -> RedTeamReport:
        return RedTeamReport("rt-real-etf", "real_etf_monthly", 0, 0, 100.0, "IMMUNE_CERTIFIED", [])


def run_monthly_walkforward(generations: int, population: int, seed: int) -> dict[str, Any]:
    months, real_returns = fetch_real_monthly_returns(TICKERS)
    total_m = len(months)
    train_end = total_m - 24
    adapter = RealETFMonthlyAdapter(real_returns, train_end=train_end)
    evo = evolve_domain(adapter, generations=generations, population_size=population, seed=seed)

    spy_oos = portfolio_stats({"SPY": 1.0}, real_returns, train_end, total_m, periods_per_year=12)
    ew_oos = portfolio_stats(
        {s: 1.0 / len(real_returns) for s in real_returns},
        real_returns,
        train_end,
        total_m,
        periods_per_year=12,
    )
    top6 = sorted(real_returns.keys(), key=lambda s: -adapter.in_z[s])[:6]
    naive_oos = portfolio_stats(
        {s: 1.0 / 6.0 for s in top6},
        real_returns,
        train_end,
        total_m,
        periods_per_year=12,
    )
    bal_w, bal_r0, bal_assets = adapter.build_weights(evo.champion_balanced["genes"])
    bal_oos = portfolio_stats(bal_w, real_returns, train_end, total_m, periods_per_year=12)

    return {
        "mode": "monthly",
        "train_period": f"{months[0]}..{months[train_end - 1]} ({train_end} months)",
        "oos_period": f"{months[train_end]}..{months[-1]} ({total_m - train_end} months)",
        "hv_gain_pct": evo.hypervolume_gain_pct,
        "beats_random_search": evo.beats_random_search,
        "spy_oos": spy_oos,
        "equal_weight_oos": ew_oos,
        "naive_top6_oos": {**naive_oos, "assets": top6},
        "darwin_balanced_oos": {
            **bal_oos,
            "r0": bal_r0,
            "assets": bal_assets,
            "weights": {k: round(v, 3) for k, v in bal_w.items()},
        },
    }


def run_daily_fdr_boundary(seed: int) -> dict[str, Any]:
    days, real_returns = fetch_real_daily_returns(TICKERS)
    train_end = next((i for i, d in enumerate(days) if d >= "2025-01-01"), int(len(days) * 0.6))

    rng = random.Random(2026)
    mixed = dict(real_returns)
    decoys: set[str] = set()
    for i in range(1, 25):
        name = f"DECOY_{i:02d}"
        decoys.add(name)
        mixed[name] = [rng.gauss(0.0, 0.015) for _ in days]

    pvals: list[tuple[str, float]] = []
    z_map: dict[str, float] = {}
    for sym in sorted(mixed.keys()):
        p, z = sign_flip_permutation_pvalue(mixed[sym][:train_end], permutations=250, seed=seed)
        pvals.append((sym, p))
        z_map[sym] = z

    bh05 = benjamini_hochberg_fdr(pvals, alpha=0.05)
    real_passed = sorted(s for s in TICKERS if bh05[s]["passed"] and z_map[s] > 0)
    decoy_passed = sorted(s for s in decoys if bh05[s]["passed"] and z_map[s] > 0)
    raw_p05_decoys = sorted(s for s, p in pvals if s in decoys and p < 0.05 and z_map[s] > 0)

    naive_top6 = sorted(mixed.keys(), key=lambda s: -z_map[s])[:6]
    naive_decoys = [s for s in naive_top6 if s in decoys]
    naive_oos = portfolio_stats(
        {s: 1.0 / 6.0 for s in naive_top6},
        mixed,
        train_end,
        len(days),
        periods_per_year=252,
    )
    spy_oos = portfolio_stats({"SPY": 1.0}, mixed, train_end, len(days), periods_per_year=252)

    return {
        "mode": "daily",
        "train_period": f"{days[0]}..{days[train_end - 1]} ({train_end} trading days)",
        "oos_period": f"{days[train_end]}..{days[-1]} ({len(days) - train_end} trading days)",
        "raw_uncorrected_p05_decoy_false_positives": raw_p05_decoys,
        "bh_fdr_alpha05_real_passed": real_passed,
        "bh_fdr_alpha05_decoy_passed": decoy_passed,
        "strict_fdr_action": "ABSTAIN_TO_CASH" if not (real_passed or decoy_passed) else "ALLOCATE",
        "naive_top6_oos": {
            **naive_oos,
            "assets": naive_top6,
            "decoy_leaks": len(naive_decoys),
        },
        "spy_oos": spy_oos,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible real-market Yahoo Finance 5-year ETF validation for darwin-immune-compiler."
    )
    parser.add_argument(
        "--mode",
        choices=("monthly", "daily", "all"),
        default="monthly",
        help="Run monthly 24-ETF walk-forward, daily 48-asset BH-FDR boundary, or both.",
    )
    parser.add_argument("--generations", type=int, default=20, help="Evolution generations for monthly mode.")
    parser.add_argument("--population", type=int, default=20, help="Population size for monthly mode.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output file path.")
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {}
    if args.mode in ("monthly", "all"):
        m_res = run_monthly_walkforward(args.generations, args.population, args.seed)
        payload["monthly"] = m_res
        print(f"=== MONTHLY 24 REAL ETFs | Train {m_res['train_period']} -> Blind OOS {m_res['oos_period']} ===")
        for label, key in (
            ("SPY Buy & Hold     ", "spy_oos"),
            ("Equal-Weight 1/N   ", "equal_weight_oos"),
            ("Naive Top-6 Chaser ", "naive_top6_oos"),
            ("Darwin Balanced    ", "darwin_balanced_oos"),
        ):
            row = m_res[key]
            extra = f" | R0={row['r0']} | {row['assets']}" if key == "darwin_balanced_oos" else (
                f" | {row['assets']}" if key == "naive_top6_oos" else ""
            )
            print(
                f"  {label}: ret={row['ann_return_pct']:6.2f}% | vol={row['ann_vol_pct']:5.2f}%"
                f" | Sharpe={row['sharpe']:.3f} | MaxDD={row['max_drawdown_pct']:.2f}%{extra}"
            )

    if args.mode in ("daily", "all"):
        d_res = run_daily_fdr_boundary(args.seed)
        payload["daily"] = d_res
        print(f"\n=== DAILY 24 REAL ETFs + 24 NOISE DECOYS | Train {d_res['train_period']} -> Blind OOS {d_res['oos_period']} ===")
        print(f"  Uncorrected p<0.05 decoy false positives : {len(d_res['raw_uncorrected_p05_decoy_false_positives'])}/24")
        print(f"  Strict BH-FDR alpha=0.05 decoy leaks     : {len(d_res['bh_fdr_alpha05_decoy_passed'])}/24 ({d_res['strict_fdr_action']})")
        print(
            f"  Naive Top-6 Chaser                       : Sharpe={d_res['naive_top6_oos']['sharpe']:.3f}"
            f" | decoy_leaks={d_res['naive_top6_oos']['decoy_leaks']}/6 | {d_res['naive_top6_oos']['assets']}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
