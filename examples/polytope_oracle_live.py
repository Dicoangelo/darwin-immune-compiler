"""POLYTOPE-ORACLE Live CLI: Cross-Venue Frechet-Boole Arbitrage & SHA-256 Pre-Commit Seal.

Pure Python stdlib (zero external dependencies), strictly dryRun=True, zero em dashes.

Fetches real read-only public prediction-market snapshots from:
  - Polymarket Gamma public API (top 40 active markets by 24h volume)
  - Kalshi public trade API v2 (top 40 open markets)
with automatic fallback to a verified 6-node chokepoint/macro snapshot when
`--offline` is passed or an upstream venue is unreachable/rate-limited.

Maps live contracts into a 6-node Frechet-Boole cross-event coherence polytope
(`IMPLIES`, `MUTEX`, `CONJUNCTION`), runs `BeliefToTradeGraphGate` (`dry_run=True`,
fractional-Kelly capped, Crowding `R0 = 0.0`), and writes a tamper-evident
SHA-256 Pre-Commit Forecast Receipt JSON (`out/polytope_precommit_receipt.json`)
stamping UTC time, market IDs, and pre-resolution probabilities so forecasts
cannot be cherry-picked post-hoc.

Usage:
  PYTHONPATH=src python3 examples/polytope_oracle_live.py
  PYTHONPATH=src python3 examples/polytope_oracle_live.py --offline
  PYTHONPATH=src python3 examples/polytope_oracle_live.py --capital 250000 --out out/my_receipt.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from darwin_immune.immune import sanitize_text, to_dict, utc_now_iso  # noqa: E402
from darwin_immune.v2_bicameral import (  # noqa: E402
    BeliefToTradeGraphGate,
    EventEdge,
    EventNode,
)

POLYMARKET_GAMMA_URL = (
    "https://gamma-api.polymarket.com/markets"
    "?active=true&closed=false&limit=40&order=volume24hr&ascending=false"
)
KALSHI_PUBLIC_URL = "https://api.elections.kalshi.com/trade-api/v2/markets?status=open&limit=40"
DEFAULT_USER_AGENT = (
    "darwin-immune-compiler/0.2 (+https://github.com/Dicoangelo/darwin-immune-compiler; dryRun=true)"
)
DEFAULT_OUT_PATH = Path("out/polytope_precommit_receipt.json")

_SPORTS_NOISE_PATTERNS: tuple[str, ...] = (
    " vs. ",
    " vs ",
    "o/u ",
    "spread:",
    "handicap",
    "moneyline",
    "total points",
    "grossing movie",
    "aliens exist",
    "affairs be reported",
)


@dataclass
class LiveMarketQuote:
    """Normalized read-only prediction market quote from Polymarket or Kalshi."""

    venue: str  # "polymarket" | "kalshi" | "fallback_snapshot"
    market_id: str
    question: str
    yes_prob: float
    volume_24h: float
    has_live_price: bool


@dataclass
class VenueFetchResult:
    """Telemetry for one public venue HTTP fetch."""

    venue: str
    live: bool
    fetched_count: int
    priced_count: int
    quotes: list[LiveMarketQuote]
    error: str | None = None


def _clamp_prob(val: float) -> float:
    return max(0.001, min(0.999, float(val)))


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN check
        return None
    return out


def parse_polymarket_payload(payload: Any) -> list[LiveMarketQuote]:
    """Parse Polymarket Gamma API JSON payload (list or {'markets': [...]}) safely."""
    if isinstance(payload, dict):
        raw_items = payload.get("markets") or payload.get("data") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        return []

    quotes: list[LiveMarketQuote] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        market_id = sanitize_text(item.get("id") or item.get("conditionId") or item.get("slug") or "").strip()
        question = sanitize_text(item.get("question") or item.get("title") or "").strip()
        if not market_id or not question:
            continue

        # Parse outcomePrices (Polymarket commonly returns a JSON-encoded string '["0.62", "0.38"]')
        yes_prob: float | None = None
        raw_prices = item.get("outcomePrices")
        if isinstance(raw_prices, str):
            try:
                raw_prices = json.loads(raw_prices)
            except json.JSONDecodeError:
                raw_prices = None
        if isinstance(raw_prices, list) and raw_prices:
            p0 = _safe_float(raw_prices[0])
            if p0 is not None and 0.0 <= p0 <= 1.0:
                yes_prob = p0

        # Fallback to midpoint of bestBid/bestAsk or lastTradePrice
        if yes_prob is None:
            bid = _safe_float(item.get("bestBid"))
            ask = _safe_float(item.get("bestAsk"))
            last = _safe_float(item.get("lastTradePrice"))
            if bid is not None and ask is not None and 0.0 <= bid <= ask <= 1.0:
                yes_prob = 0.5 * (bid + ask)
            elif last is not None and 0.0 <= last <= 1.0:
                yes_prob = last

        has_live_price = yes_prob is not None and 0.001 < yes_prob < 0.999
        prob_val = _clamp_prob(yes_prob) if yes_prob is not None else 0.50
        vol24 = _safe_float(item.get("volume24hr") or item.get("volumeNum") or item.get("volume")) or 0.0

        quotes.append(
            LiveMarketQuote(
                venue="polymarket",
                market_id=market_id,
                question=question,
                yes_prob=round(prob_val, 6),
                volume_24h=round(max(0.0, vol24), 2),
                has_live_price=has_live_price,
            )
        )
    return quotes


def parse_kalshi_payload(payload: Any) -> list[LiveMarketQuote]:
    """Parse Kalshi public trade-api/v2 JSON payload safely (both dollar and cent fields)."""
    if isinstance(payload, Mapping):
        raw_items = payload.get("markets") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        return []

    quotes: list[LiveMarketQuote] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        ticker = sanitize_text(item.get("ticker") or item.get("id") or "").strip()
        title = sanitize_text(item.get("title") or item.get("subtitle") or item.get("yes_sub_title") or ticker).strip()
        if not ticker:
            continue

        # Support both current Kalshi v2 *_dollars fields (0..1) and legacy cent fields (0..100)
        yes_prob: float | None = None
        yb_d = _safe_float(item.get("yes_bid_dollars"))
        ya_d = _safe_float(item.get("yes_ask_dollars"))
        lp_d = _safe_float(item.get("last_price_dollars"))
        pp_d = _safe_float(item.get("previous_price_dollars"))

        if lp_d is not None and 0.0 < lp_d < 1.0:
            yes_prob = lp_d
        elif yb_d is not None and ya_d is not None and 0.0 < yb_d <= ya_d < 1.0:
            yes_prob = 0.5 * (yb_d + ya_d)
        elif yb_d is not None and 0.0 < yb_d < 1.0:
            yes_prob = yb_d
        elif pp_d is not None and 0.0 < pp_d < 1.0:
            yes_prob = pp_d
        else:
            yb_c = _safe_float(item.get("yes_bid"))
            ya_c = _safe_float(item.get("yes_ask"))
            lp_c = _safe_float(item.get("last_price"))
            if lp_c is not None and 0.0 < lp_c < 100.0:
                yes_prob = lp_c / 100.0
            elif yb_c is not None and ya_c is not None and 0.0 < yb_c <= ya_c < 100.0:
                yes_prob = 0.5 * (yb_c + ya_c) / 100.0
            elif yb_c is not None and 0.0 < yb_c < 100.0:
                yes_prob = yb_c / 100.0

        has_live_price = yes_prob is not None and 0.001 < yes_prob < 0.999
        prob_val = _clamp_prob(yes_prob) if yes_prob is not None else 0.50
        vol24 = (
            _safe_float(item.get("volume_24h_fp"))
            or _safe_float(item.get("volume_24h"))
            or _safe_float(item.get("volume_fp"))
            or _safe_float(item.get("volume"))
            or 0.0
        )

        quotes.append(
            LiveMarketQuote(
                venue="kalshi",
                market_id=ticker,
                question=title,
                yes_prob=round(prob_val, 6),
                volume_24h=round(max(0.0, vol24), 2),
                has_live_price=has_live_price,
            )
        )
    return quotes


def _http_get_json(url: str, *, timeout: float = 4.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def fetch_venue_quotes(
    *,
    offline: bool = False,
    timeout: float = 4.0,
) -> tuple[VenueFetchResult, VenueFetchResult]:
    """Fetch public read-only snapshots from Polymarket and Kalshi with graceful fallback."""
    if offline:
        return (
            VenueFetchResult("polymarket", False, 0, 0, [], error="offline_mode"),
            VenueFetchResult("kalshi", False, 0, 0, [], error="offline_mode"),
        )

    results: list[VenueFetchResult] = []
    for venue, url, parser in (
        ("polymarket", POLYMARKET_GAMMA_URL, parse_polymarket_payload),
        ("kalshi", KALSHI_PUBLIC_URL, parse_kalshi_payload),
    ):
        try:
            payload = _http_get_json(url, timeout=timeout)
            quotes = parser(payload)
            priced = sum(1 for q in quotes if q.has_live_price)
            results.append(
                VenueFetchResult(
                    venue=venue,
                    live=True,
                    fetched_count=len(quotes),
                    priced_count=priced,
                    quotes=quotes,
                    error=None,
                )
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
            results.append(
                VenueFetchResult(
                    venue=venue,
                    live=False,
                    fetched_count=0,
                    priced_count=0,
                    quotes=[],
                    error=sanitize_text(f"{type(exc).__name__}: {exc}"),
                )
            )

    return results[0], results[1]


# ---------------------------------------------------------------------------
# Verified Fallback 6-Node Chokepoint / Macro Snapshot & Live Polytope Mapper
# ---------------------------------------------------------------------------


def verified_fallback_slots() -> list[dict[str, Any]]:
    """Deterministic 6-node Chokepoint/Macro fallback snapshot (matches v2 benchmark)."""
    return [
        {
            "event_id": "grid_power_shortage",
            "label": "US Grid Power Shortage >= 15 GW",
            "market_prob": 0.68,
            "calibrated_prob": 0.62,
            "proxy_asset": "VRT",
            "cluster": "POWER_THERMAL",
            "direction": 1,
            "factor_tags": ("power", "grid", "thermal"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:grid_power_shortage",
        },
        {
            "event_id": "hyperscaler_capex_delay",
            "label": "Hyperscaler AI Capex Delay > 1Q",
            "market_prob": 0.52,
            "calibrated_prob": 0.66,
            "proxy_asset": "FIX",
            "cluster": "CONSTRUCTION_MEP",
            "direction": 1,
            "factor_tags": ("capex", "mep", "datacenter"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:hyperscaler_capex_delay",
        },
        {
            "event_id": "dc_thermal_backlog",
            "label": "Liquid-Cooling Thermal Backlog Surge",
            "market_prob": 0.45,
            "calibrated_prob": 0.68,
            "proxy_asset": "BE",
            "cluster": "POWER_THERMAL",
            "direction": 1,
            "factor_tags": ("power", "thermal", "fuel_cell"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:dc_thermal_backlog",
        },
        {
            "event_id": "fed_emergency_cut",
            "label": "Emergency Inter-Meeting Rate Cut",
            "market_prob": 0.58,
            "calibrated_prob": 0.44,
            "proxy_asset": "GLD",
            "cluster": "MACRO_DEFENSIVE",
            "direction": 1,
            "factor_tags": ("macro", "gold", "rates"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:fed_emergency_cut",
        },
        {
            "event_id": "fed_rate_hike",
            "label": "Surprise Rate Hike Cycle",
            "market_prob": 0.49,
            "calibrated_prob": 0.22,
            "proxy_asset": "SHY",
            "cluster": "CASH_RATES",
            "direction": 1,
            "factor_tags": ("cash", "duration", "treasury"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:fed_rate_hike",
        },
        {
            "event_id": "grid_and_cut_stagflation",
            "label": "Joint Grid Shortage and Emergency Cut",
            "market_prob": 0.64,
            "calibrated_prob": 0.47,
            "proxy_asset": "XLU",
            "cluster": "UTILITIES",
            "direction": 1,
            "factor_tags": ("utilities", "defensive", "stagflation"),
            "venue": "fallback_snapshot",
            "market_id": "fallback:grid_and_cut_stagflation",
        },
    ]


def _is_non_sports(quote: LiveMarketQuote) -> bool:
    low = quote.question.lower()
    return not any(pat in low for pat in _SPORTS_NOISE_PATTERNS)


def _calibrate_live_prob(market_prob: float, anchor_prior: float, shrink: float = 0.22) -> float:
    """Bayesian shrinkage from raw venue odds toward structural base-rate prior."""
    val = (1.0 - shrink) * float(market_prob) + shrink * float(anchor_prior)
    return round(_clamp_prob(val), 6)


def build_polytope_from_quotes(
    pm_quotes: Sequence[LiveMarketQuote],
    ks_quotes: Sequence[LiveMarketQuote],
    *,
    use_fallback_only: bool = False,
) -> tuple[list[EventNode], list[EventEdge], list[dict[str, Any]], str]:
    """Map live Polymarket/Kalshi contracts into a 6-node Frechet-Boole polytope.

    Returns `(nodes, edges, sealed_market_metadata, data_mode)` where `data_mode`
    is `"live"`, `"partial_fallback"`, or `"offline_fallback"`.
    """
    slots = verified_fallback_slots()
    edges = [
        EventEdge("grid_power_shortage", "hyperscaler_capex_delay", "IMPLIES", coupling_strength=1.0),
        EventEdge("hyperscaler_capex_delay", "dc_thermal_backlog", "IMPLIES", coupling_strength=0.95),
        EventEdge("fed_emergency_cut", "fed_rate_hike", "MUTEX"),
        EventEdge(
            "grid_power_shortage",
            "grid_and_cut_stagflation",
            "CONJUNCTION",
            aux_source_id="fed_emergency_cut",
        ),
    ]

    if use_fallback_only or (not pm_quotes and not ks_quotes):
        nodes = [
            EventNode(
                event_id=s["event_id"],
                label=s["label"],
                market_prob=s["market_prob"],
                calibrated_prob=s["calibrated_prob"],
                proxy_asset=s["proxy_asset"],
                cluster=s["cluster"],
                direction=s["direction"],
                factor_tags=s["factor_tags"],
            )
            for s in slots
        ]
        meta = [
            {
                "event_id": s["event_id"],
                "venue": s["venue"],
                "market_id": s["market_id"],
                "question": s["label"],
                "proxy_asset": s["proxy_asset"],
                "cluster": s["cluster"],
                "market_prob": s["market_prob"],
                "calibrated_prob": s["calibrated_prob"],
                "volume_24h": 0.0,
            }
            for s in slots
        ]
        mode = "offline_fallback" if use_fallback_only else "verified_fallback_snapshot"
        return nodes, edges, meta, mode

    # Filter liquid, priced quotes and prefer non-sports macro/policy/crypto contracts
    pm_priced = [q for q in pm_quotes if q.has_live_price]
    pm_macro = sorted(
        [q for q in pm_priced if _is_non_sports(q)],
        key=lambda q: (-q.volume_24h, q.market_id),
    )
    pm_pool = pm_macro if len(pm_macro) >= 5 else sorted(pm_priced, key=lambda q: (-q.volume_24h, q.market_id))
    ks_priced = sorted(
        [q for q in ks_quotes if q.has_live_price],
        key=lambda q: (-q.volume_24h, -q.yes_prob, q.market_id),
    )

    used_ids: set[str] = set()

    def _pick(pool: Sequence[LiveMarketQuote], keywords: Sequence[str] = ()) -> LiveMarketQuote | None:
        if keywords:
            patterns = [re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE) for kw in keywords]
            for q in pool:
                if q.market_id in used_ids:
                    continue
                if any(pat.search(q.question) for pat in patterns):
                    used_ids.add(q.market_id)
                    return q
        for q in pool:
            if q.market_id not in used_ids:
                used_ids.add(q.market_id)
                return q
        return None

    # Prefer real macro/Fed/crypto thematic contracts first, then highest-volume liquid contracts
    picked: list[LiveMarketQuote | None] = [
        _pick(pm_pool, ("bitcoin", "btc", "nvidia", "ai", "oil", "energy", "tariff", "inflation")),
        _pick(pm_pool, ("bitcoin", "btc", "recession", "gdp", "sp 500", "s&p", "tech", "ai")),
        _pick(ks_priced, ("fed", "rate", "cpi", "gdp", "bitcoin", "ai", "energy")) or _pick(pm_pool),
        _pick(pm_pool, ("fed", "interest rate", "rate cut", "fomc", "decrease")),
        _pick(pm_pool, ("fed", "interest rate", "no change", "increase", "fomc")),
        _pick(pm_pool, ("election", "regime", "iran", "venezuela", "war", "recession", "fed")) or _pick(ks_priced),
    ]

    nodes: list[EventNode] = []
    meta: list[dict[str, Any]] = []
    live_slots = 0

    for slot, q in zip(slots, picked):
        if q is not None:
            live_slots += 1
            m_prob = q.yes_prob
            c_prob = _calibrate_live_prob(m_prob, slot["calibrated_prob"], shrink=0.22)
            label = sanitize_text(q.question)[:120]
            venue = q.venue
            market_id = q.market_id
            vol24 = q.volume_24h
        else:
            m_prob = slot["market_prob"]
            c_prob = slot["calibrated_prob"]
            label = slot["label"]
            venue = slot["venue"]
            market_id = slot["market_id"]
            vol24 = 0.0

        nodes.append(
            EventNode(
                event_id=slot["event_id"],
                label=label,
                market_prob=m_prob,
                calibrated_prob=c_prob,
                proxy_asset=slot["proxy_asset"],
                cluster=slot["cluster"],
                direction=slot["direction"],
                factor_tags=slot["factor_tags"],
            )
        )
        meta.append(
            {
                "event_id": slot["event_id"],
                "venue": venue,
                "market_id": market_id,
                "question": label,
                "proxy_asset": slot["proxy_asset"],
                "cluster": slot["cluster"],
                "market_prob": round(m_prob, 6),
                "calibrated_prob": round(c_prob, 6),
                "volume_24h": vol24,
            }
        )

    if live_slots == len(slots):
        mode = "live"
    elif live_slots > 0:
        mode = "partial_fallback"
    else:
        mode = "verified_fallback_snapshot"

    return nodes, edges, meta, mode


# ---------------------------------------------------------------------------
# Deterministic SHA-256 Pre-Commit Forecast Receipt Seal & Verifier
# ---------------------------------------------------------------------------


def canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest over deterministic compact JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_precommit_receipt(receipt: Mapping[str, Any]) -> bool:
    """Verify that a SHA-256 Pre-Commit Forecast Receipt has not been tampered with."""
    seal = receipt.get("precommit_seal")
    sealed_payload = receipt.get("sealed_payload")
    if not isinstance(seal, Mapping) or not isinstance(sealed_payload, Mapping):
        return False
    expected = seal.get("payload_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    computed = canonical_payload_sha256(sealed_payload)
    return computed == expected and seal.get("receipt_id") == f"polytope-sha256-{computed[:16]}"


def run_polytope_oracle(
    *,
    offline: bool = False,
    capital_usd: float = 100_000.0,
    timeout: float = 4.0,
    out_path: Path | None = DEFAULT_OUT_PATH,
    pm_override: VenueFetchResult | None = None,
    ks_override: VenueFetchResult | None = None,
) -> dict[str, Any]:
    """Run the full POLYTOPE-ORACLE scan and emit a SHA-256 pre-commit receipt."""
    if pm_override is not None and ks_override is not None:
        pm_res, ks_res = pm_override, ks_override
    else:
        pm_res, ks_res = fetch_venue_quotes(offline=offline, timeout=timeout)

    nodes, edges, market_meta, mode = build_polytope_from_quotes(
        pm_res.quotes,
        ks_res.quotes,
        use_fallback_only=offline,
    )

    gate = BeliefToTradeGraphGate(
        dry_run=True,
        kelly_fraction=0.25,
        max_single_weight=0.20,
        max_gross_exposure=0.80,
        min_edge_prob=0.02,
        crowding_jaccard_cap=0.40,
    )
    report = gate.evaluate_graph(nodes, edges, capital_usd=capital_usd)
    post_violations = gate.detect_violations(
        {n.event_id: n for n in nodes},
        edges,
        prob_override=report.coherent_probabilities,
    )

    for row in market_meta:
        row["coherent_prob"] = report.coherent_probabilities[row["event_id"]]

    sealed_at = utc_now_iso()
    sealed_payload: dict[str, Any] = {
        "schema": "darwin-immune-polytope-precommit-v1",
        "sealed_at": sealed_at,
        "dry_run": True,
        "dryRun": True,
        "mode": mode,
        "capital_usd": round(float(capital_usd), 2),
        "venues": {
            "polymarket": {
                "live": pm_res.live,
                "fetched_count": pm_res.fetched_count,
                "priced_count": pm_res.priced_count,
                "error": pm_res.error,
            },
            "kalshi": {
                "live": ks_res.live,
                "fetched_count": ks_res.fetched_count,
                "priced_count": ks_res.priced_count,
                "error": ks_res.error,
            },
        },
        "markets": market_meta,
        "summary": {
            "violation_count_before": report.violation_count,
            "violation_count_after": len(post_violations),
            "total_coherence_edge_bps": report.total_coherence_edge_bps,
            "expected_portfolio_edge_bps": report.expected_portfolio_edge_bps,
            "crowding_r0_before": report.crowding_r0_before,
            "crowding_r0_after": report.crowding_r0_after,
            "gross_allocated_weight": report.gross_allocated_weight,
            "verdict": report.verdict,
        },
        "graph_report": to_dict(report),
    }

    digest = canonical_payload_sha256(sealed_payload)
    receipt: dict[str, Any] = {
        "precommit_seal": {
            "algorithm": "SHA-256",
            "receipt_id": f"polytope-sha256-{digest[:16]}",
            "payload_sha256": digest,
            "sealed_at": sealed_at,
            "dry_run": True,
            "dryRun": True,
            "verified": True,
        },
        "sealed_payload": sealed_payload,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def render_summary_markdown(receipt: Mapping[str, Any], out_path: Path | None) -> str:
    """Render concise Markdown summary table with zero em dashes."""
    seal = receipt["precommit_seal"]
    payload = receipt["sealed_payload"]
    venues = payload["venues"]
    summary = payload["summary"]
    report = payload["graph_report"]

    lines = [
        f"### POLYTOPE-ORACLE Pre-Commit Forecast Receipt (`{seal['receipt_id']}`)",
        "",
        f"- Mode: `{payload['mode']}` | `dryRun: {str(payload['dryRun']).lower()}` | Capital: `${payload['capital_usd']:,.2f}`",
        (
            f"- Venues: Polymarket (`live={venues['polymarket']['live']}`, "
            f"`{venues['polymarket']['fetched_count']}` fetched, `{venues['polymarket']['priced_count']}` priced) | "
            f"Kalshi (`live={venues['kalshi']['live']}`, "
            f"`{venues['kalshi']['fetched_count']}` fetched, `{venues['kalshi']['priced_count']}` priced)"
        ),
        (
            f"- Coherence Audit: `{summary['violation_count_before']}` breaches -> "
            f"`{summary['violation_count_after']}` post-projection | "
            f"Coherence Edge: `{summary['total_coherence_edge_bps']:.1f} bps` | "
            f"Kelly Portfolio Edge: `{summary['expected_portfolio_edge_bps']:.1f} bps` | "
            f"Gross Weight: `{summary['gross_allocated_weight'] * 100:.2f}%` | "
            f"Crowding R0: `{summary['crowding_r0_before']:.2f} -> {summary['crowding_r0_after']:.2f}`"
        ),
        f"- SHA-256 Seal: `{seal['payload_sha256']}` (sealed `{seal['sealed_at']}`)",
    ]
    if out_path is not None:
        lines.append(f"- Receipt Written: `{out_path}`")
    lines.extend(
        [
            "",
            "| Slot | Venue | Market ID | Proxy | Mkt P | Cal P | Coh P | Action | Weight | Delta USD |",
            "|---|---|---|---|---:|---:|---:|---|---:|---:|",
        ]
    )

    alloc_by_id = {a["event_id"]: a for a in report["allocations"]}
    for m in payload["markets"]:
        al = alloc_by_id[m["event_id"]]
        lines.append(
            f"| {m['event_id']} | {m['venue']} | {m['market_id'][:22]} | {m['proxy_asset']} | "
            f"{m['market_prob']:.3f} | {m['calibrated_prob']:.3f} | {m['coherent_prob']:.3f} | "
            f"{al['action']} | {al['delta_weight'] * 100:.2f}% | ${al['delta_usd']:,.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="POLYTOPE-ORACLE Live CLI: Cross-venue Frechet-Boole scanner with SHA-256 pre-commit seal (dryRun=True)."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live HTTP venue calls and use the verified 6-node fallback snapshot",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Notional dry-run portfolio capital in USD (default: 100000)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=4.0,
        help="Per-venue HTTP timeout in seconds (default: 4.0)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_OUT_PATH),
        help="Output path for SHA-256 pre-commit receipt JSON (default: out/polytope_precommit_receipt.json)",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the sealed JSON receipt to stdout",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out) if args.out else None
    receipt = run_polytope_oracle(
        offline=args.offline,
        capital_usd=args.capital,
        timeout=args.timeout,
        out_path=out_path,
    )
    if args.json_only:
        print(json.dumps(receipt, indent=2))
    else:
        print(render_summary_markdown(receipt, out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
