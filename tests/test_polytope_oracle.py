"""Verification suite for POLYTOPE-ORACLE Live CLI (examples/polytope_oracle_live.py).

Tests offline deterministic execution, Polymarket & Kalshi payload parser
resilience (JSON-string outcomePrices, dollar vs cent fields, malformed entries,
em-dash sanitization), cross-venue breach detection, strict dryRun=True lock,
tamper-evident SHA-256 pre-commit forecast seal verification, and CLI output
hygiene with zero live network dependency in pytest.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "examples" / "polytope_oracle_live.py"
EM_DASH = "\u2014"


def _load_oracle_module() -> Any:
    spec = importlib.util.spec_from_file_location("polytope_oracle_live", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["polytope_oracle_live"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Polymarket & Kalshi Parser Resilience (including em-dash sanitization)
# ---------------------------------------------------------------------------


def test_polymarket_parser_handles_string_list_bid_ask_and_em_dashes() -> None:
    mod = _load_oracle_module()
    raw = [
        {
            "id": "pm-1",
            "question": f"Will Fed cut rates {EM_DASH} Q1 2027?",
            "outcomePrices": '["0.345", "0.655"]',
            "volume24hr": "250000.5",
        },
        {
            "id": "pm-2",
            "question": "Will Bitcoin dip to $40,000?",
            "outcomePrices": [0.48, 0.52],
            "volume24hr": 180000,
        },
        {
            "id": "pm-3",
            "question": "Fallback bid/ask market",
            "outcomePrices": "not-valid-json",
            "bestBid": "0.60",
            "bestAsk": "0.64",
            "volume": 50000,
        },
        {
            "id": "pm-4",
            "question": "Last trade fallback",
            "lastTradePrice": 0.22,
        },
        {"id": "", "question": "Missing id skipped"},
        "malformed-entry",
    ]

    quotes = mod.parse_polymarket_payload(raw)
    assert len(quotes) == 4
    assert quotes[0].market_id == "pm-1"
    assert EM_DASH not in quotes[0].question
    assert abs(quotes[0].yes_prob - 0.345) < 1e-6
    assert quotes[0].has_live_price is True

    assert abs(quotes[1].yes_prob - 0.48) < 1e-6
    assert abs(quotes[2].yes_prob - 0.62) < 1e-6
    assert abs(quotes[3].yes_prob - 0.22) < 1e-6

    # Also supports wrapped dict shape {"markets": [...]}
    wrapped = mod.parse_polymarket_payload({"markets": raw[:2]})
    assert len(wrapped) == 2


def test_kalshi_parser_handles_v2_dollars_legacy_cents_and_unpriced() -> None:
    mod = _load_oracle_module()
    raw = {
        "cursor": "abc",
        "markets": [
            {
                "ticker": "KXFED-27JAN-T425",
                "title": f"Fed rate target {EM_DASH} Jan 2027",
                "yes_bid_dollars": "0.5200",
                "yes_ask_dollars": "0.5600",
                "volume_24h_fp": "12400.0",
            },
            {
                "ticker": "KXCPI-27JAN",
                "title": "CPI above 3.0%",
                "last_price_dollars": "0.3100",
                "volume_fp": "8500",
            },
            {
                "ticker": "KXLEGACY-1",
                "title": "Legacy cent pricing market",
                "yes_bid": 40,
                "yes_ask": 44,
                "volume_24h": 500,
            },
            {
                "ticker": "KXEMPTY-0",
                "title": "Zero bid unpriced contract",
                "yes_bid_dollars": "0.0000",
                "yes_ask_dollars": "1.0000",
                "last_price_dollars": "0.0000",
            },
        ],
    }

    quotes = mod.parse_kalshi_payload(raw)
    assert len(quotes) == 4
    assert EM_DASH not in quotes[0].question
    assert abs(quotes[0].yes_prob - 0.54) < 1e-6
    assert quotes[0].has_live_price is True
    assert abs(quotes[1].yes_prob - 0.31) < 1e-6
    assert abs(quotes[2].yes_prob - 0.42) < 1e-6
    assert quotes[3].has_live_price is False


# ---------------------------------------------------------------------------
# 2. Offline Mode, Breach Detection, R0=0 Quarantine & SHA-256 Pre-Commit Seal
# ---------------------------------------------------------------------------


def test_offline_polytope_oracle_and_sha256_tamper_detection() -> None:
    mod = _load_oracle_module()
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "receipt.json"
        receipt = mod.run_polytope_oracle(offline=True, capital_usd=100_000.0, out_path=out_file)

        assert out_file.exists()
        raw_text = out_file.read_text(encoding="utf-8")
        assert EM_DASH not in raw_text

        seal = receipt["precommit_seal"]
        payload = receipt["sealed_payload"]
        summary = payload["summary"]

        assert seal["algorithm"] == "SHA-256"
        assert seal["dry_run"] is True
        assert seal["dryRun"] is True
        assert payload["dry_run"] is True
        assert payload["dryRun"] is True
        assert payload["mode"] == "offline_fallback"
        assert len(seal["payload_sha256"]) == 64
        assert seal["receipt_id"] == f"polytope-sha256-{seal['payload_sha256'][:16]}"

        # Exact verified 6-node fallback snapshot receipts
        assert summary["violation_count_before"] == 4
        assert summary["violation_count_after"] == 0
        assert summary["total_coherence_edge_bps"] == 3340.0
        assert summary["expected_portfolio_edge_bps"] == 955.21
        assert summary["crowding_r0_before"] > 0.0
        assert summary["crowding_r0_after"] == 0.0
        assert abs(summary["gross_allocated_weight"] - 0.453687) < 1e-5

        # Untampered receipt passes cryptographic SHA-256 verification
        assert mod.verify_precommit_receipt(receipt) is True

        # Post-hoc tampering with a forecast probability breaks the seal
        tampered_prob = copy.deepcopy(receipt)
        tampered_prob["sealed_payload"]["markets"][0]["calibrated_prob"] = 0.99
        assert mod.verify_precommit_receipt(tampered_prob) is False

        # Post-hoc tampering with timestamp breaks the seal
        tampered_ts = copy.deepcopy(receipt)
        tampered_ts["sealed_payload"]["sealed_at"] = "2026-01-01T00:00:00Z"
        assert mod.verify_precommit_receipt(tampered_ts) is False


def test_cross_venue_live_mapping_and_partial_fallback_resilience() -> None:
    mod = _load_oracle_module()
    pm_quotes = mod.parse_polymarket_payload(
        [
            {"id": "1001", "question": "Will Bitcoin dip to $30,000?", "outcomePrices": '["0.72", "0.28"]', "volume24hr": 300000},
            {"id": "1002", "question": "Will Bitcoin dip to $40,000?", "outcomePrices": '["0.45", "0.55"]', "volume24hr": 290000},
            {"id": "1003", "question": "Will Fed cut interest rates by 25 bps?", "outcomePrices": '["0.60", "0.40"]', "volume24hr": 280000},
            {"id": "1004", "question": "Will Fed increase interest rates by 25 bps?", "outcomePrices": '["0.52", "0.48"]', "volume24hr": 270000},
            {"id": "1005", "question": "Will Iran regime change occur in 2026?", "outcomePrices": '["0.65", "0.35"]', "volume24hr": 260000},
        ]
    )
    ks_quotes = mod.parse_kalshi_payload(
        {
            "markets": [
                {
                    "ticker": "KXENERGY-GRID-26",
                    "title": "US energy grid emergency alert",
                    "last_price_dollars": "0.38",
                    "volume_24h_fp": "15000",
                }
            ]
        }
    )

    pm_res = mod.VenueFetchResult("polymarket", True, len(pm_quotes), len(pm_quotes), pm_quotes)
    ks_res = mod.VenueFetchResult("kalshi", True, len(ks_quotes), len(ks_quotes), ks_quotes)

    receipt = mod.run_polytope_oracle(
        offline=False,
        capital_usd=250_000.0,
        out_path=None,
        pm_override=pm_res,
        ks_override=ks_res,
    )
    payload = receipt["sealed_payload"]
    summary = payload["summary"]

    assert payload["mode"] == "live"
    assert payload["dryRun"] is True
    assert mod.verify_precommit_receipt(receipt) is True
    # 0.72 > 0.45 (IMPLIES), 0.95*0.45=0.4275 > 0.38 (IMPLIES), 0.60+0.52=1.12 > 1.0 (MUTEX), 0.65 > min(0.72,0.60)=0.60 (FRECHET)
    assert summary["violation_count_before"] == 4
    assert summary["violation_count_after"] == 0
    assert summary["crowding_r0_after"] == 0.0
    venues_used = {m["venue"] for m in payload["markets"]}
    assert venues_used == {"polymarket", "kalshi"}

    # Partial fallback when Kalshi is unreachable and Polymarket only returns 2 quotes
    pm_partial = mod.VenueFetchResult("polymarket", True, 2, 2, pm_quotes[:2])
    ks_down = mod.VenueFetchResult("kalshi", False, 0, 0, [], error="URLError: timeout")
    partial_receipt = mod.run_polytope_oracle(
        offline=False,
        out_path=None,
        pm_override=pm_partial,
        ks_override=ks_down,
    )
    assert partial_receipt["sealed_payload"]["mode"] == "partial_fallback"
    assert mod.verify_precommit_receipt(partial_receipt) is True


# ---------------------------------------------------------------------------
# 3. CLI Subprocess Smoke Test (--offline, --json-only, zero em dashes)
# ---------------------------------------------------------------------------


def test_polytope_oracle_cli_subprocess_offline_clean() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "cli_receipt.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--offline",
                "--capital",
                "100000",
                "--out",
                str(out_file),
                "--json-only",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert EM_DASH not in proc.stdout
        data = json.loads(proc.stdout)
        assert data["precommit_seal"]["dryRun"] is True
        assert data["sealed_payload"]["summary"]["crowding_r0_after"] == 0.0
        assert out_file.exists()

        # Also test Markdown summary output mode
        proc_md = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--offline", "--out", str(out_file)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_md.returncode == 0, proc_md.stderr
        assert EM_DASH not in proc_md.stdout
        assert "POLYTOPE-ORACLE Pre-Commit Forecast Receipt" in proc_md.stdout
