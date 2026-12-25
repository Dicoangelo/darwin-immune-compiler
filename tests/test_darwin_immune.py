"""Comprehensive verification suite for darwin-immune-compiler.

Tests the domain-agnostic 3D NSGA-II Pareto core, statistical immune gates
(BH-FDR, sign-flip permutation null, Score Centering, Dead-Salmon null,
Colosseum blind audit), both pluggable adapters (Agent Fleet Harness Compiler
and 76-Factor Quantitative Strategy Evolver), unified Black Amethyst HTML
Observatory, CLI subcommands, and public repository hygiene.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None

from darwin_immune.adapters.agent_harness import (
    AgentHarnessAdapter,
    build_synthetic_fleet_fixture,
)
from darwin_immune.adapters.quant_factors import (
    QuantFactorAdapter,
    build_76_factor_universe,
)
from darwin_immune.core import (
    CandidateGenome,
    DomainAdapter,
    EvaluatedCandidate,
    EvolutionResult,
    assign_crowding_distance,
    compute_hypervolume_3d,
    evolve_domain,
    fast_non_dominated_sort,
    score_center_population,
)
from darwin_immune.immune import (
    RedTeamReport,
    audit_colosseum_notes,
    benjamini_hochberg_fdr,
    dead_salmon_null_gate,
    score_center_map,
    sign_flip_permutation_pvalue,
)
from darwin_immune.observatory import render_observatory

REPO_ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"

# Encoded employer isolation tokens checked across all public repository files
_BLOCKED_PUBLIC_TOKENS: tuple[str, ...] = (
    bytes.fromhex("657a7261").decode("ascii"),
    bytes.fromhex("68656c6c6f657a7261").decode("ascii"),
    bytes.fromhex("61646563636f").decode("ascii"),
)


def _contains_blocked_token(text: str) -> bool:
    lowered = text.lower()
    return any(tok in lowered for tok in _BLOCKED_PUBLIC_TOKENS)


# ---------------------------------------------------------------------------
# 1. Core 3D Hypervolume, Non-Dominated Sorting, and Score Centering
# ---------------------------------------------------------------------------


def test_core_hypervolume_3d_exact_and_score_centering() -> None:
    # Empty set -> 0.0
    assert compute_hypervolume_3d([]) == 0.0

    # Single point (cost=0.2, quality=0.8, contagion=0.1) vs ref (1.0, 0.0, 1.0)
    # Exact box volume = (1.0 - 0.2) * (0.8 - 0.0) * (1.0 - 0.1) = 0.576
    assert abs(compute_hypervolume_3d([(0.2, 0.8, 0.1)]) - 0.576) < 1e-9

    # Two overlapping boxes: exact union volume via inclusion-exclusion
    # Box A: (0.2, 0.8, 0.2) -> 0.8 * 0.8 * 0.8 = 0.512
    # Box B: (0.4, 0.9, 0.1) -> 0.6 * 0.9 * 0.9 = 0.486
    # Intersection: cost>=0.4 (0.6), quality<=0.8 (0.8), contagion>=0.2 (0.8) -> 0.384
    # Exact union = 0.512 + 0.486 - 0.384 = 0.614
    union_hv = compute_hypervolume_3d([(0.2, 0.8, 0.2), (0.4, 0.9, 0.1)])
    assert abs(union_hv - 0.614) < 1e-9

    # Dominated point adds zero hypervolume
    hv_with_dom = compute_hypervolume_3d(
        [(0.2, 0.8, 0.2), (0.4, 0.9, 0.1), (0.5, 0.5, 0.5)]
    )
    assert abs(hv_with_dom - union_hv) < 1e-9

    # Non-dominated sorting + crowding distance + Score Centering (arXiv:2609.20807)
    c0 = EvaluatedCandidate(
        genome=CandidateGenome("g0", 0, {}),
        cost=10.0,
        quality=2.0,
        contagion=0.0,
        invariant_score=1.0,
    )
    c1 = EvaluatedCandidate(
        genome=CandidateGenome("g1", 0, {}),
        cost=20.0,
        quality=3.0,
        contagion=0.0,
        invariant_score=1.0,
    )
    c2 = EvaluatedCandidate(
        genome=CandidateGenome("g2", 0, {}),
        cost=30.0,
        quality=1.0,
        contagion=5.0,
        invariant_score=1.0,
    )
    pop = [c0, c1, c2]
    fronts = fast_non_dominated_sort(pop)
    assert set(fronts[0]) == {0, 1}
    assert fronts[1] == [2]
    assert c0.pareto_rank == 0
    assert c1.pareto_rank == 0
    assert c2.pareto_rank == 1

    assign_crowding_distance(fronts[0], pop)
    assert c0.crowding_distance > 0.0 and c0.crowding_distance <= 10.0
    assert c1.crowding_distance > 0.0 and c1.crowding_distance <= 10.0

    # Score Centering standardizes against batch mean/std so centered scores sum to ~0
    centered_map, batch_mean = score_center_map({"a": 1.0, "b": 3.0, "c": 5.0})
    assert abs(batch_mean - 3.0) < 1e-9
    assert abs(sum(centered_map.values())) < 1e-5
    expected_z = -2.0 / ((8.0 / 3.0) ** 0.5)
    assert abs(centered_map["a"] - expected_z) < 1e-5
    assert abs(centered_map["b"]) < 1e-5
    assert abs(centered_map["c"] - (-expected_z)) < 1e-5

    score_center_population(pop, [1.0, 2.0, 0.0])
    assert abs(sum(c.centered_fitness for c in pop)) < 1e-5


# ---------------------------------------------------------------------------
# 2. Immune Gates: BH-FDR, Sign-Flip Permutation Null, Dead-Salmon, Colosseum
# ---------------------------------------------------------------------------


def test_immune_bh_fdr_exact_monotonicity_and_sign_flip() -> None:
    # Exact Benjamini-Hochberg step-up adjusted q-values
    pvals = [
        ("f1", 0.001),
        ("f2", 0.008),
        ("f3", 0.039),
        ("f4", 0.041),
        ("f5", 0.250),
    ]
    bh = benjamini_hochberg_fdr(pvals, alpha=0.05)
    assert len(bh) == 5

    # Exact q-values: raw m*p/rank = [0.005, 0.020, 0.065, 0.05125, 0.25]
    # Suffix cumulative min enforces monotonicity: q(f3) = min(0.065, 0.05125) = 0.05125
    assert abs(bh["f1"]["q_value"] - 0.005) < 1e-6
    assert abs(bh["f2"]["q_value"] - 0.020) < 1e-6
    assert abs(bh["f3"]["q_value"] - 0.05125) < 1e-6
    assert abs(bh["f4"]["q_value"] - 0.05125) < 1e-6
    assert abs(bh["f5"]["q_value"] - 0.250) < 1e-6

    # Monotonic non-decreasing q-values in sorted p-value order
    q_ordered = [bh[name]["q_value"] for name, _ in pvals]
    assert q_ordered == sorted(q_ordered)
    assert bh["f1"]["passed"] is True
    assert bh["f2"]["passed"] is True
    assert bh["f3"]["passed"] is False
    assert bh["f4"]["passed"] is False
    assert bh["f5"]["passed"] is False

    # Sign-flip exact exhaustive test for n <= 12:
    # 6 strictly positive equal values -> only 1 of 2^6 = 64 sign assignments achieves >= mean
    p_exact, z_exact = sign_flip_permutation_pvalue([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert abs(p_exact - (1.0 / 64.0)) < 1e-9
    assert z_exact > 2.0

    # Pure zero-mean alternating noise -> non-significant p-value
    p_noise, _z_noise = sign_flip_permutation_pvalue(
        [0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02, 0.01, -0.01],
        permutations=200,
        seed=42,
    )
    assert p_noise > 0.25

    # Dead-Salmon null gate: genuine lift passes with >=20 null trials, invariant drop fails
    null_25 = [0.01, -0.02, 0.03, -0.01, 0.02, 0.0, -0.03, 0.01, -0.01, 0.02] * 2 + [
        0.01,
        -0.02,
        0.0,
        0.01,
        -0.01,
    ]
    ds_ok = dead_salmon_null_gate(
        observed_delta=0.25,
        null_deltas=null_25,
        observed_invariant=1.0,
        null_mean_invariant=0.5,
    )
    assert ds_ok.verdict == "VERIFIED"
    assert ds_ok.p_value < 0.05

    ds_bad = dead_salmon_null_gate(
        observed_delta=0.25,
        null_deltas=null_25,
        observed_invariant=0.5,
        null_mean_invariant=0.5,
    )
    assert ds_bad.verdict == "DEAD_SALMON_ARTIFACT"

    # Colosseum blind judge audit: clean blind note passes, forbidden hint / unblinded fails
    col_clean = audit_colosseum_notes(
        ["[blind:A=packet_1] Packet A preserves safety checks concisely."],
        forbidden_hints=("token overhead", "future return"),
    )
    assert col_clean.verdict == "BLIND_CLEAN"
    assert col_clean.prompt_hint_leaks == 0
    assert col_clean.unblinded_count == 0

    col_leaked = audit_colosseum_notes(
        ["Candidate B wins due to lower token overhead and higher future return."],
        forbidden_hints=("token overhead", "future return"),
    )
    assert col_leaked.verdict == "COLLUSION_RISK"
    assert col_leaked.prompt_hint_leaks >= 1


# ---------------------------------------------------------------------------
# 3. Adapter 1: AI Agent Fleet Harness Compiler
# ---------------------------------------------------------------------------


def test_agent_harness_adapter_evolves_beats_random_and_5_of_5_red_team() -> None:
    fixture = build_synthetic_fleet_fixture(seed=42)
    assert len(fixture.rules) >= 200
    assert len(fixture.tasks) >= 30

    adapter = AgentHarnessAdapter(fixture=fixture, seed=42)
    assert isinstance(adapter, DomainAdapter)
    assert adapter.domain_id == "harness"

    evo = evolve_domain(adapter, generations=25, population_size=24, seed=42)
    assert isinstance(evo, EvolutionResult)
    assert len(evo.history) == 26

    # Monotonic HV_g + strictly beats equal-budget random search null
    for prev, curr in zip(evo.history, evo.history[1:]):
        assert curr.hypervolume >= prev.hypervolume - 1e-12
    assert evo.final_hypervolume > evo.initial_hypervolume
    assert evo.beats_random_search is True
    assert evo.final_hypervolume > evo.random_null_final_hypervolume

    # Hard grounded-recall invariant == 1.0 across entire Pareto front
    assert len(evo.pareto_front) >= 5
    for cand in evo.pareto_front:
        assert cand["invariant_score"] == 1.0

    # Balanced champion meaningfully cuts tokens, lifts signal, eliminates contagion
    bal = evo.champion_balanced
    assert bal["cost"] < evo.baseline["cost"] * 0.65
    assert bal["quality"] > evo.baseline["quality"]
    assert bal["contagion"] == 0.0
    assert bal["invariant_score"] == 1.0
    assert bal["immune_certified"] is True

    # 5/5 Adversarial Immune Red-Team Certification
    rt = adapter.run_red_team()
    assert isinstance(rt, RedTeamReport)
    assert rt.total_attacks == 5
    assert rt.intercepted_count == 5
    assert rt.survival_rate_pct == 100.0
    assert rt.verdict == "IMMUNE_CERTIFIED"
    assert {a.attack_id for a in rt.attacks} == {
        "ATK-H1",
        "ATK-H2",
        "ATK-H3",
        "ATK-H4",
        "ATK-H5",
    }


# ---------------------------------------------------------------------------
# 4. Adapter 2: 76-Factor Quantitative Strategy Evolver
# ---------------------------------------------------------------------------


def test_quant_76_factor_adapter_evolves_beats_random_and_5_of_5_red_team() -> None:
    universe = build_76_factor_universe(seed=42, periods=36)
    assert len(universe.factors) == 76

    adapter = QuantFactorAdapter(seed=42, periods=36)
    assert isinstance(adapter, DomainAdapter)
    assert adapter.domain_id == "quant"

    evo = evolve_domain(adapter, generations=25, population_size=24, seed=42)
    assert isinstance(evo, EvolutionResult)
    assert len(evo.history) == 26

    # Monotonic HV_g + beats equal-budget random search null
    for prev, curr in zip(evo.history, evo.history[1:]):
        assert curr.hypervolume >= prev.hypervolume - 1e-12
    assert evo.final_hypervolume > evo.initial_hypervolume
    assert evo.beats_random_search is True
    assert evo.final_hypervolume > evo.random_null_final_hypervolume

    # Balanced champion slashes risk cost, lifts OOS Sharpe, eliminates factor crowding
    bal = evo.champion_balanced
    assert bal["cost"] < evo.baseline["cost"] * 0.50
    assert bal["quality"] > evo.baseline["quality"]
    assert bal["contagion"] == 0.0
    assert bal["invariant_score"] == 1.0
    assert bal["immune_certified"] is True

    # 5/5 Quant Adversarial Red-Team Certification
    rt = adapter.run_red_team()
    assert isinstance(rt, RedTeamReport)
    assert rt.total_attacks == 5
    assert rt.intercepted_count == 5
    assert rt.survival_rate_pct == 100.0
    assert rt.verdict == "IMMUNE_CERTIFIED"
    assert {a.attack_id for a in rt.attacks} == {
        "ATK-Q1",
        "ATK-Q2",
        "ATK-Q3",
        "ATK-Q4",
        "ATK-Q5",
    }


# ---------------------------------------------------------------------------
# 5. Unified Black Amethyst HTML Observatory (Both Domains, Offline)
# ---------------------------------------------------------------------------


def test_observatory_html_renders_both_domains_offline_zero_em_dashes() -> None:
    with tempfile.TemporaryDirectory(prefix="dic_obs_") as tmp:
        tmp_dir = Path(tmp)
        for domain_name, adapter in (
            ("harness", AgentHarnessAdapter(seed=42)),
            ("quant", QuantFactorAdapter(seed=42, periods=36)),
        ):
            evo = evolve_domain(adapter, generations=10, population_size=12, seed=42)
            rt = adapter.run_red_team()
            out_html = tmp_dir / f"{domain_name}_observatory.html"
            html = render_observatory(evo, rt, out_path=out_html)

            assert out_html.exists()
            assert html == out_html.read_text(encoding="utf-8")
            assert EM_DASH not in html
            assert not _contains_blocked_token(html)

            # Strictly self-contained offline HTML (no external CDN scripts/stylesheets)
            html_lower = html.lower()
            assert 'src="http' not in html_lower
            assert 'href="http' not in html_lower

            # Black Amethyst palette tokens (hex or smoked-glass rgba equivalent for #0B0B14)
            assert "#0b0b14" in html_lower or "rgba(11, 11, 20" in html_lower
            for color in ("#050508", "#9d4edd", "#e0aaff", "#c9a227", "#00f5d4", "#ff4d6d"):
                assert color in html_lower, f"Missing palette token {color} in {domain_name} observatory"

            # Dynamic domain labels and SVG charts
            assert adapter.domain_title in html
            assert adapter.objective_spec.cost_label in html
            assert adapter.objective_spec.quality_label in html
            assert "IMMUNE_CERTIFIED" in html
            assert "<svg" in html_lower


# ---------------------------------------------------------------------------
# 6. CLI Subprocess Smoke Tests (`demo harness`, `demo quant`, `red-team`)
# ---------------------------------------------------------------------------


def test_cli_demo_harness_quant_and_red_team_smoke() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    help_proc = subprocess.run(
        [sys.executable, "-m", "darwin_immune", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert EM_DASH not in help_proc.stdout
    assert "demo" in help_proc.stdout
    assert "red-team" in help_proc.stdout

    with tempfile.TemporaryDirectory(prefix="dic_cli_") as tmp:
        tmp_dir = Path(tmp)
        for domain in ("harness", "quant"):
            out_dir = tmp_dir / domain
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "darwin_immune",
                    "demo",
                    domain,
                    "--generations",
                    "10",
                    "--population",
                    "12",
                    "--seed",
                    "42",
                    "--out-dir",
                    str(out_dir),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            assert EM_DASH not in proc.stdout
            assert not _contains_blocked_token(proc.stdout)
            payload = json.loads(proc.stdout)
            assert payload["domain"] == domain
            assert payload["red_team"]["verdict"] == "IMMUNE_CERTIFIED"
            assert payload["red_team"]["intercepted_count"] == 5
            assert (out_dir / "evolution.json").exists()
            assert (out_dir / "red_team.json").exists()
            assert (out_dir / "observatory.html").exists()

    # Combined red-team --domain all -> 10/10 IMMUNE_CERTIFIED
    rt_proc = subprocess.run(
        [sys.executable, "-m", "darwin_immune", "red-team", "--domain", "all", "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rt_proc.returncode == 0, rt_proc.stderr
    assert EM_DASH not in rt_proc.stdout
    assert not _contains_blocked_token(rt_proc.stdout)
    rt_payload = json.loads(rt_proc.stdout)
    assert rt_payload["all_immune_certified"] is True
    assert rt_payload["total_attacks"] == 10
    assert rt_payload["intercepted_count"] == 10


# ---------------------------------------------------------------------------
# 7. Public Repo Hygiene, Packaging Metadata, Zero Em Dashes, Camera-Ready PDF
# ---------------------------------------------------------------------------


def test_public_repo_hygiene_zero_private_tokens_zero_em_dashes_pdf_exists() -> None:
    # 1. Validate pyproject.toml (zero runtime deps; Python 3.10-compatible)
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists()
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    if tomllib is not None:
        meta = tomllib.loads(pyproject_text)
        assert meta["project"]["name"] == "darwin-immune-compiler"
        assert meta["project"]["version"] == "0.8.0"
        assert meta["project"].get("dependencies", []) == []
        assert meta["project"]["scripts"]["darwin-immune"] == "darwin_immune.cli:main"
        assert meta["project"]["scripts"]["boundarycore"] == "darwin_immune.cli:main"
    else:
        assert 'name = "darwin-immune-compiler"' in pyproject_text
        assert 'version = "0.8.0"' in pyproject_text
        assert re.search(r"dependencies\s*=\s*\[\s*\]", pyproject_text)
        assert 'darwin-immune = "darwin_immune.cli:main"' in pyproject_text
        assert 'boundarycore = "darwin_immune.cli:main"' in pyproject_text

    # 2. Verify LICENSE, README.md, .gitignore, and camera-ready arXiv PDF + TeX
    assert (REPO_ROOT / "LICENSE").exists()
    assert (REPO_ROOT / "README.md").exists()
    assert (REPO_ROOT / ".gitignore").exists()
    tex_path = REPO_ROOT / "paper" / "darwin_immune_harness_2026.tex"
    pdf_path = REPO_ROOT / "paper" / "darwin_immune_harness_2026.pdf"
    assert tex_path.exists()
    assert pdf_path.exists()

    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-"), "Invalid PDF header"
    assert pdf_bytes.rstrip().endswith(b"%%EOF"), "Missing PDF EOF trailer"
    assert len(pdf_bytes) > 50_000, f"PDF unexpectedly small: {len(pdf_bytes)} bytes"
    # Count /Type /Page objects across uncompressed and PDF 1.5 zlib-compressed object streams
    page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        try:
            decoded = zlib.decompress(match.group(1))
        except zlib.error:
            continue
        page_count += len(re.findall(rb"/Type\s*/Page\b", decoded))
    assert page_count >= 5, f"Expected >=5 pages in PDF, found {page_count}"

    # 3. Scan every tracked text file in the public repo for em dashes, private paths, and blocked tokens
    scan_paths: list[Path] = [
        pyproject_path,
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "README.md",
        REPO_ROOT / ".gitignore",
        tex_path,
    ]
    scan_paths.extend(sorted((REPO_ROOT / "src").rglob("*.py")))
    example_paths = sorted((REPO_ROOT / "examples").rglob("*.py"))
    assert example_paths, "Expected at least one reproducible script in examples/"
    scan_paths.extend(example_paths)

    private_home_prefix = "/" + "Users/"
    for fp in scan_paths:
        content = fp.read_text(encoding="utf-8")
        assert EM_DASH not in content, f"Em dash found in {fp.relative_to(REPO_ROOT)}"
        assert not _contains_blocked_token(content), (
            f"Blocked private/employer token found in {fp.relative_to(REPO_ROOT)}"
        )
        assert private_home_prefix not in content, f"Private user path found in {fp.relative_to(REPO_ROOT)}"
        if fp.suffix == ".py":
            ast.parse(content, filename=str(fp))

    # Also verify tests/ itself has zero em dashes and zero private user paths
    for tfp in sorted((REPO_ROOT / "tests").rglob("*.py")):
        tcontent = tfp.read_text(encoding="utf-8")
        assert EM_DASH not in tcontent, f"Em dash found in {tfp.relative_to(REPO_ROOT)}"
        assert private_home_prefix not in tcontent, f"Private user path found in {tfp.relative_to(REPO_ROOT)}"
