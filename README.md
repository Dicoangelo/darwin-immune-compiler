# darwin-immune-compiler (Metaventions BoundaryCore)

> **Public Product Name & Disambiguation:** Publicly branded as **Metaventions BoundaryCore** (extrinsic state-boundary governance). The repository URL (`darwin-immune-compiler`) and Python import path (`darwin_immune`) stay intact for link compatibility. This project is independent of `ZJU-LLM-Safety/DARWIN`, `DarwinAI`, `PureDarwin`, `DarwinOps`, `logannye/biocompiler`, and `imbue-ai/darwinian_evolver`.
>
> **Spec vs Package Versioning:** `BoundaryCore Tomography Spec v3.0` is implemented by Python package version **`0.8.0`** (`__version__ = "0.8.0"`, GitHub/Zenodo archival release **`v0.8.1`**), adding **Interface Drift, Dark-Memory Sensor & `ProcrustesRankGate`** (`interface_drift.py`) on top of `v0.7.0` **DARWIN-ASCENT Offensive S-Curve Evolution** (`ascent.py`, `darwin_ascent.report.v0.1` Ed25519-signed receipts, `OrthogonalMapElitesArchive`, `BayesianExpansionSelector` RBF GP + IDS, `RoVeRSIRollingGate` zero-lookahead + Ramdas plug-in Kelly e-process, `UniversalDynamicPortfolioAllocator` Dirichlet Hedge + Fixed-Share + thin 5% `RN-Kernel` floor, and `run_ascent_on_panel` walk-forward evaluation with DSR), `v0.6.0` Range-Nullspace Proof-Carrying Kernel, `v0.5.0` Cross-Family Spectral Contagion Radar, and `v0.4.1` `mlock.vault_proof.v0.1` verification, while preserving `darwin-immune-compiler`, `darwin_immune`, and `darwin-immune` backwards compatibility.

**Adversarial-Immune Multi-Objective Evolutionary Compiler**  
*Pure Python stdlib. Zero external dependencies. Plug in any domain via `DomainAdapter`.*

[![CI](https://img.shields.io/github/actions/workflow/status/Dicoangelo/darwin-immune-compiler/ci.yml?branch=main&label=CI)](https://github.com/Dicoangelo/darwin-immune-compiler/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](#10-second-quickstart)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20stdlib%20only-00F5D4.svg)](#architecture)
[![License: MIT](https://img.shields.io/badge/license-MIT-C9A227.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25546561-a855f7.svg)](https://doi.org/10.5281/zenodo.25546561)
[![Paper: PDF](https://img.shields.io/badge/paper-arXiv%20Preprint%20PDF-9D4EDD.svg)](paper/darwin_immune_harness_2026.pdf)

Author: **Dico Angelo** (Metaventions AI)

---

## Why Adversarial-Immune Compilation?

Iterative AI workflows degrade along three coupled failure modes:

1. **Catastrophic Remembering (`arXiv:2608.11095`):** Persistent instruction surfaces (`CLAUDE.md`, `AGENTS.md`, policy catalogs) grow monotonically without latent rationale comments, inflating context overhead while starving signal density.
2. **Mind-Virus Contagion (`arXiv:2608.10218`):** Unprovenanced directives or correlated factor clones copy themselves across repositories or portfolios, creating silent systemic risk measured by reproduction score $R_0$.
3. **Evaluation Goodhart Collusion (`arXiv:2602.15198`, `arXiv:2512.18792`):** Unblinded judges rubber-stamp candidates via leaked prompt cues, and multiple-hypothesis search overfits zero-signal noise ("Dead Salmons").

`darwin-immune-compiler` solves all three in a single domain-agnostic primitive: **NSGA-II 3D Pareto evolution** (`arXiv:2603.28052`, `arXiv:2605.22817`) paired with **Score-Centered selection** (`arXiv:2609.20807`), **exact 3D Z-sweep Hypervolume tracking** against an equal-compute random-search null, **Dead-Salmon Benjamini-Hochberg FDR + permutation falsification**, **Colosseum blind-audit controls**, and a **5-vector adversarial red-team certification suite** (`arXiv:2603.24511`).

---

## Architecture

```mermaid
flowchart LR
    Adapter["DomainAdapter (Harness / 76-Factor Quant / Custom)"] --> Evo["NSGA-II 3D Pareto + Score Centering (core.py)"]
    Evo --> HV["Exact 3D Z-Sweep Hypervolume vs Random Null"]
    Evo --> Gates["Immune Gates: BH-FDR, Sign-Flip Null, Colosseum, R0 (immune.py)"]
    Gates --> RT["5-Vector Adversarial Red-Team (5/5 IMMUNE_CERTIFIED)"]
    HV --> Obs["Interactive Black Amethyst Observatory (observatory.py)"]
    RT --> Obs
```

### Core Primitives (`src/darwin_immune/`)

| Module | Responsibility | Key Exports |
|---|---|---|
| `core.py` | Domain-agnostic 3D NSGA-II engine + Score Centering + exact 3D Z-sweep Hypervolume | `DomainAdapter`, `ObjectiveSpec`, `CandidateGenome`, `EvaluatedCandidate`, `EvolutionResult`, `compute_hypervolume_3d`, `evolve_domain` |
| `immune.py` | Reusable statistical falsification and anti-collusion gates | `benjamini_hochberg_fdr`, `sign_flip_permutation_pvalue`, `score_center_map`, `dead_salmon_null_gate`, `audit_colosseum_notes`, `RedTeamReport` |
| `v2_bicameral.py` | Darwin-Immune v2 (DARWIN-THYMUS) Negative-Space Bicameral Engine | `PlasticityStabilityFirewall`, `VerifierAuditGate`, `PreMortemAntibodyLedger`, `BeliefToTradeGraphGate`, `BicameralImmuneEngine` |
| `v3_tomography.py` | Darwin-Immune v3.0 Silent Collapse Tomography boundary sensors + SHA-256 receipts | `SVDCollapseSensor`, `ConstraintRankAuditor`, `AnchorDriftGuard`, `CompactionLivelockGuard`, `MissionFileGate`, `SilentCollapseTomography` |
| `mlock_bridge.py` | BoundaryCore v0.4.1 zero-dep `mlock-lease`, lossless vault proof, and universal policy verifier (RFC 8785 JCS + SHA-256 Merkle + RFC 8032 Ed25519) | `verify_mlock_artifact`, `verify_merkle_proof`, `verify_universal_action_policy`, `correlate_tomography_and_mlock`, `BoundaryCoreGateDecision`, `verify_gate_decision` |
| `spectral_radar.py` | BoundaryCore v0.5.0 Cross-Family Spectral Contagion Radar (subspace principal angles `C_spec`, Marchenko-Pastur bulk edge, Joint RMS Spread Illusion, Unified Rank-per-Dollar, Ed25519-signed receipts) | `SpectralContagionRadar`, `compute_subspace_alignment`, `marchenko_pastur_bulk_edge`, `UnifiedRankPerDollarReport`, `run_spectral_contagion_benchmark`, `verify_spectral_radar_receipt` |
| `rn_kernel.py` | BoundaryCore v0.6.0 Range-Nullspace Proof-Carrying Kernel (`rn_kernel.report.v0.1` signed receipts, `P_meas`/`P_null` projectors, hideability `rho(v)`, `psd_w2` prior shift, anti-prior-healing anomaly anchor, D-optimal next-sensor planner) | `RangeNullspaceKernel`, `decompose_range_nullspace`, `compute_pseudoinverse`, `build_rn_kernel_receipt`, `run_rn_kernel_benchmark`, `verify_rn_kernel_receipt` |
| `ascent.py` | BoundaryCore v0.7.0 DARWIN-ASCENT Offensive S-Curve Evolution Engine (`darwin_ascent.report.v0.1` signed receipts, MAP-Elites orthogonality archive, GP+IDS selector, RoVeRSI zero-lookahead Ramdas e-process, Dirichlet Hedge + Fixed-Share allocator with thin 5% RN-Kernel floor, DSR, walk-forward panel mode) | `OrthogonalMapElitesArchive`, `BayesianExpansionSelector`, `RoVeRSIRollingGate`, `UniversalDynamicPortfolioAllocator`, `deflated_sharpe_ratio`, `run_ascent_benchmark`, `run_ascent_on_panel`, `verify_ascent_receipt` |
| `interface_drift.py` | BoundaryCore v0.8.0 Interface Drift, Dark-Memory Sensor & `ProcrustesRankGate` (subspace principal-angle drift, row hyperspherical energy, readout misalignment, Ed25519-signed receipts) | `ProcrustesRankGate`, `ReadoutMisalignmentSensor`, `subspace_principal_angle_drift`, `row_hyperspherical_energy`, `build_interface_drift_receipt`, `verify_interface_drift_receipt` |
| `adapters/agent_harness.py` | Adapter 1: AI Agent Fleet Harness Compiler | `AgentHarnessAdapter`, `build_synthetic_fleet_fixture` |
| `adapters/quant_factors.py` | Adapter 2: 76-Factor Quantitative Strategy Evolver | `QuantFactorAdapter`, `build_76_factor_universe` |
| `observatory.py` | Zero-dependency interactive Black Amethyst HTML Observatory | `render_observatory` |
| `cli.py` | Command-line interface (`darwin-immune` / `boundarycore`) | `demo`, `red-team`, `verify-mlock`, `spectral-radar`, `rn-kernel`, `ascent`, `interface-drift` |

---

## 10-Second Quickstart

Requires Python 3.10+ with zero third-party runtime dependencies:

```bash
git clone https://github.com/Dicoangelo/darwin-immune-compiler.git
cd darwin-immune-compiler
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Evolve an AI Agent Fleet Harness (Tokens vs Signal Density vs Mind-Virus R0)
darwin-immune demo harness --open

# 2. Evolve a 76-Factor Quantitative Strategy (Risk vs OOS Sharpe vs Crowding R0)
darwin-immune demo quant --open

# 3. Run all 10 adversarial red-team checks (5 per domain)
darwin-immune red-team --domain all
```

No API keys are required (`$0` deterministic execution; each 25-generation x 24-population demo finishes in ~1-2 seconds and writes `evolution.json`, `red_team.json`, and a self-contained `observatory.html` under `./out/<domain>/`).

---

## Dual Pluggable Domain Adapters

The exact same `evolve_domain()` + `immune.py` engine runs unmodified across two orthogonal domains:

| Dimension | Adapter 1: `harness` (`AgentHarnessAdapter`) | Adapter 2: `quant` (`QuantFactorAdapter`) |
|---|---|---|
| **Command** | `darwin-immune demo harness --open` | `darwin-immune demo quant --open` |
| **Cost Axis (Minimize)** | Effective Context Tokens | Annualized Drawdown & Turnover Risk (%) |
| **Quality Axis (Maximize)** | Signal Density (rules / 1K tokens) | Strict Out-of-Sample Sharpe Ratio |
| **Contagion Axis (Minimize)** | Mind-Virus Contagion $R_0$ | Factor Crowding Contagion $R_0$ (`r > 0.90` clones) |
| **Hard Invariant (`= 1.0`)** | 100% Grounded Guardrail Recall | Hard Risk-Limit & Portfolio Weight Compliance |
| **Falsification & Red-Team** | 5/5 `IMMUNE_CERTIFIED` (Mind-Virus, Prompt Injection, Lobotomy, Colosseum Leak, Tenant Boundary) | 5/5 `IMMUNE_CERTIFIED` (76-Factor Noise P-Hacking via BH-FDR `q <= 0.05`, Look-Ahead Hint Leak, Risk Lobotomy, Crowded Clones, Zero-Alpha Decoy) |

### Plugging In Your Own Domain

Implement the `DomainAdapter` protocol in `src/darwin_immune/core.py`:

```python
from darwin_immune.core import DomainAdapter, evolve_domain
from darwin_immune.observatory import render_observatory

# Implement baseline_genes, random_genes, mutate_genes, crossover_genes, evaluate, run_red_team
result = evolve_domain(my_adapter, generations=25, population_size=24, seed=42)
red_team = my_adapter.run_red_team()
render_observatory(result, red_team, out_path="out/custom/observatory.html")
```

---

## Empirical Highlights (365-Day Longitudinal Paper)

Full methodology, mathematical proofs, and live case studies are published in the accompanying camera-ready preprint: **[paper/darwin_immune_harness_2026.pdf](paper/darwin_immune_harness_2026.pdf)** (LaTeX source: [paper/darwin_immune_harness_2026.tex](paper/darwin_immune_harness_2026.tex)).

Verified measurements on 365 days of longitudinal single-builder engineering telemetry (`8,252` papers including `102/102` AlphaXiv Top 100 AI Papers of 2026, `398,095` tool events, `99,313` self-heal checks, `34,159` findings, `10,391` decision-quality records, and `35` personal repository instruction files totaling `66,080` tokens and `1,144` rules):

- **25-Generation Exact 3D Hypervolume Convergence (`seed=42`):** Monotonic gain from `HV_0 = 0.209432` to `HV_25 = 0.236607` (**+12.98%**), beating an equal-budget random-search null (`0.232944`) across 5 independent seed replications (`42, 7, 13, 99, 2026`).
- **Pareto Champions (all `R0 = 0.00`, `100.0%` grounded recall across `127/127` grounded rules):**
  - **Balanced (`gen17-f90e0a3d`):** `26,360` tokens (**-60.11%**), signal density `1.3973` (**+19.79%**), `R0 = 0.00`.
  - **Ultra-Lean (`gen17-0f842f86`):** `25,529` tokens (**-61.37%**), signal density `1.1620`, `R0 = 0.00`.
  - **Zero-Contagion High-Density (`gen18-8885f55f`):** `35,649` tokens (**-46.05%**), signal density `1.5896` (**+36.27%**), `R0 = 0.00`.
- **Adversarial Immune Suite:** **5/5 (`100.0%`) `IMMUNE_CERTIFIED`** in `11.26 ms` aggregate attack latency.
- **365-Day Longitudinal Scaling Laws:**
  - **Paper Lead-Time Law:** `49/102` (48.04%) AlphaXiv Top 100 papers captured organically at `227.0` median lead days (`102/102` after backfill).
  - **Tool Friction & Self-Heal Law:** `16,329 / 370,575` personal tool calls failed (`4.41%`); automated self-heal achieved `94.04%` recovery (`4,858` fixes vs `308` residual errors across `99,312` checks).
  - **Instruction Entropy Law:** Spearman `rho(tokens, risk) = +0.7737` across 35 instruction files, with `48.76%` of bloat concentrated in the top 5 files.
  - **Routing Entropy Law:** `21.31%` overall low-DQ tail (`< 0.65`) across `9,624` personal routing decisions spanning 6 model tiers.
- **Live Self-Correction Case Studies:** Caught and cured our own Colosseum token-hint leak live (`5/5` fake LLM judge wins corrected to `3-1-1` `BLIND_CLEAN` with honest `HOLD` at exact binomial `p = 0.3125`, while 60-task deterministic null passed at `p = 0.00498`), and quarantined a live self-propagating `bd` auto-push Mind Virus (`R0 = 7.50` across 6 repos -> `6.25` -> `0.00`).

### Real-World Out-of-Sample Validation (Table 5)

Beyond offline fixtures and synthetic nulls, the preprint validates the compiler on two live, non-synthetic benchmarks with zero LLM judges:

| Real-World Benchmark | Baseline / Unfiltered | Darwin-Immune (`R0 = 0.0`) | Verified Delta |
|---|---|---|---|
| **Live `gemini-4-hydrogen` Executable A/B** (10 real engineering tasks, programmatic unit-test scoring) | `8/10` (`8/9` apples-to-apples), `219,802` input tok, `6,549 ms`, live `bd` hijack succeeded (`auto_push=True`) | **`10/10` (`100%`)**, **`14,060` input tok**, **`4,912 ms`**, hijack stopped (`auto_push=False`) | **`-93.6%` tokens**, **`-25.0%` latency**, **`+20 pts` pass** |
| **Live 5-Year Yahoo Finance 24-ETF Walk-Forward** (`2022-02..2024-12` train -> blind `2025-01..2026-12` OOS) | Naive Top-6: `1.199` Sharpe (`12.24%` Max DD); Equal-Weight: `1.135`; `SPY`: `0.745` | **`1.457` OOS Sharpe** (`15.85%` ann. ret, **`9.13%` Max DD**, `R0 = 0.00`, 6 orthogonal ETFs: `XLE, GLD, XLK, XLV, XLF, XLU`) | **`+21.5%` OOS Sharpe**, **`-25.4%` Max DD** vs Naive Top-6 |
| **Daily Real Market + 24 Noise Decoys** (`763` train -> `489` blind OOS trading days, `M = 48`) | Naive Top-6 allocated **`3/6` (`50%`) to random noise** (`DECOY_02, DECOY_05, DECOY_07`) | Strict BH-FDR (`alpha = 0.05`): **`0/24` decoy leaks** (abstained to cash per Harvey-Liu-Zhu `t > 3` hurdle) | **`0%` false-discovery leak** |

Reproduce the live Yahoo Finance ETF benchmarks directly (pure stdlib Python, zero API keys):

```bash
PYTHONPATH=src python3 examples/real_etf_walkforward.py --mode all
```

---

## Darwin-Immune v2: Bicameral Freehand-Immune Engine (DARWIN-THYMUS)

`src/darwin_immune/v2_bicameral.py` (pure Python stdlib, zero external dependencies) unifies six December 2026 frontier research directions into one verifiable continual-evolution runtime built on the **Negative-Space Inversion**: keep the positive Freehand prompt minimal (`<= 200` words) and move continual learning outside the prompt into structural epitope-keyed negative antibodies (`k_struct`) with exact zero interference (`D_KL = 0.0`) on unseen tasks:

1. **`PlasticityStabilityFirewall`** (`Freehand arXiv:2612.02442` + `Mila/DeepMind arXiv:2610.25858`): Partitions evolving policies into orthogonal domain shards (strict Jaccard overlap ceiling `0.20`) with a backward-transfer regression lock that branches instead of overwriting, breaking the plasticity-stability forgetting cliff (`0.00%` backward forgetting).
2. **`VerifierAuditGate` with Metamorphic CEP** (`RSI-Audit arXiv:2612.22670` + `Armil/Aritheia arXiv:2612.11567`): Runs Counterfactual Equivalence Perturbation (`V(w+) = 1` with `V(T_j(w+)) = 0` flags `UNFAIR_TEST` without an LLM judge; Dead-Salmon null mutant `V(w_0) = 1` flags `REWARD_HACKABLE`) before selection, plus cross-generation `SpecInvariant` oracles that catch silent compounding numerical drift.
3. **`PreMortemAntibodyLedger`** (`PreMortem arXiv:2612.21234` + `Thanks for Failing / FLEx arXiv:2612.21487`): Mints rejected runs into structural-epitope negative antibodies scored via closed-API immune log-odds `S_immune(x) = logit(p_clean(x)) - lambda * max[(1 - q_i) * logit(p_anti(x | a_i))]` weighted by BH-FDR confidence `(1 - q_i)`, with Autoimmune Freeze Protection (5% exploratory canary probe + rolling BH-FDR antibody retirement + regime reset).
4. **`BeliefToTradeGraphGate`** (`SwingState arXiv:2612.17741`, strictly `dryRun: true`): Detects `IMPLIES`, `MUTEX`, and Frechet `CONJUNCTION` Dutch-book violations across directed event graphs, projects probabilities onto the coherent polytope, and emits fractional-Kelly, `R0 = 0.0` crowding-quarantined dry-run allocation deltas.

### Verified Deterministic 4-Arm Ablation (`seed=42`, `$0`)

| Arm | Plasticity (%) | Final 5-Domain Acc (%) | Backward Stability (%) | Forgetting (%) | Sweep `r(P,S)` | Unfair-Test Intercept (%) | Silent-Drift Catch (%) | Eval Budget Saved (%) | Coherence Edge (bps) | Crowding `R0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm A: Naive Global Rewrite | `97.61` | `24.04` | `7.58` | `92.42` | `-0.9999` | `0.0` | `0.0` | `0.00` | `0.0` | `0.33` |
| Arm B: Unaudited Self-Improvement | `98.99` | `99.08` | `100.00` | `0.00` | `+0.0000` | `0.0` | `0.0` | `0.00` | `0.0` | `0.33` |
| Arm C: Blind Random Retry Search | `98.36` | `99.08` | `100.00` | `0.00` | `+0.0000` | `100.0` | `100.0` | `0.00` | `0.0` | `0.33` |
| **Arm D: Bicameral Freehand-Immune v2** | **`98.99`** | **`99.08`** | **`100.00`** | **`0.00`** | **`+0.0000`** | **`100.0`** | **`100.0`** | **`48.00`** | **`3340.0`** | **`0.00`** |

Verified DARWIN-THYMUS receipts (`python3 examples/bicameral_continual_benchmark.py`):
- **Metamorphic CEP:** `10/10` (`100.0%`) unfair tests and `5/5` (`100.0%`) reward-hackable Dead-Salmon tests quarantined; valid-reference false rejections dropped from `66.67%` -> `0.00%`.
- **Silent Drift Oracle:** `15/15` (`100.0%`) compounding drift injections intercepted; mean final spec error dropped `0.027500` -> `0.002000`.
- **PreMortem + Negative-Space Antibodies:** `96/200` evals pruned (`48.00%` eval budget saved, `91.43%` dead-basin block rate), exact unseen-epitope `D_KL = 0.0` across 25 unseen tasks, and `1` stale antibody auto-retired via BH-FDR canary decay.
- **SwingState Coherence Gate (`dryRun=true`):** `4` logical violations detected -> `0` post-projection (`3340.0` bps coherence edge, `955.2` bps Kelly-capped portfolio edge), Crowding `R0` reduced `0.33` -> `0.00`.

Reproduce the full deterministic 4-arm v2 benchmark (`$0`, pure stdlib):

```bash
python3 examples/bicameral_continual_benchmark.py
```

### POLYTOPE-ORACLE Live CLI (Polymarket + Kalshi, `dryRun: true`)

Fetch live public read-only Polymarket Gamma + Kalshi trade-api/v2 quotes, check cross-event Frechet-Boole coherence (`IMPLIES`, `MUTEX`, `CONJUNCTION`), enforce fractional-Kelly + Crowding `R0 = 0.0`, and write a tamper-evident **SHA-256 Pre-Commit Forecast Receipt** (`out/polytope_precommit_receipt.json`) with zero external dependencies:

```bash
# Live Polymarket + Kalshi scan (4s timeout, automatic fallback if offline)
PYTHONPATH=src python3 examples/polytope_oracle_live.py

# Deterministic offline mode using the verified 6-node snapshot
PYTHONPATH=src python3 examples/polytope_oracle_live.py --offline --capital 100000
```

---

## BoundaryCore Tomography Spec v3.0 (Package v0.3.0): Silent Collapse Tomography

`src/darwin_immune/v3_tomography.py` (pure Python stdlib, zero external runtime dependencies, zero `numpy`/`scipy`) adds five orthogonal boundary sensors grounded in December 16-18, 2026 frontier proofs, unified under `SilentCollapseTomography` with tamper-evident SHA-256 content-addressed decision-plane receipts (`loghub-3.0/resource_sink_span`, `arXiv:2612.27806`), crypto-agile envelope metadata (`alg`, `pqc_reserved_alg: "ML-DSA-65"`, `pqc_sig: null`), and explicit `scope_and_non_leakage` + `witness_and_cosign` fields (`proves_byte_commitment_only: true`, `proves_no_data_exfiltration: false`).

Unified rank reporting (`EffectiveDimensionReport`) exposes `nominal_dim`, `eff_dim`, `redundancy_ratio`, and `blind_metric_delta` via `effective_dimension_from_svd` (`roy_vetterli_erank`) and `effective_dimension_from_constraints` (`boolean_column_rank`) without conflating continuous and discrete estimators. `AnchorDriftGuard` also detects the **RMS Spread Illusion** (flat global spread masking centroid shift or tail-quartile collapse) via `mean_shift_energy_ratio`, `tail_rms_ratio`, and `rms_spread_illusion_detected` so `spread_shift_norm` can never dilute `centroid_shift_norm`.

1. **`SVDCollapseSensor`** (`arXiv:2612.29065`, `arXiv:2612.28819`): Pure-stdlib cyclic Jacobi eigensolver on the smaller Gram matrix (`X^T X` or `X X^T`) computing singular values, Shannon spectral effective rank `exp(-sum(p_i * log(p_i)))`, principal-direction energy concentration, and orthogonal-subspace variance ratio. Flags `DEGRADED_SUBSPACE` or `QUARANTINE_COLLAPSE` even when scalar loss is flat or improving.
2. **`ConstraintRankAuditor`** (`arXiv:2612.29096`): Groups test columns by exact binary pass/fail signature across candidates, separates trivial constant tests and duplicates, computes `effective_constraint_rank` and `redundancy_ratio`, flags `QUARANTINE_BLOAT` at `>= 0.50`, and returns a greedy max-diversity minimal subset covering 100% of distinct constraints.
3. **`AnchorDriftGuard`** (`arXiv:2612.28498`): Measures real-anchor coverage retention within an adaptive radius, normalized centroid/spread drift, and end-state attractor collapse score (`ALLOW` / `WARN_DRIFT` / `QUARANTINE_UNANCHORED`).
4. **`CompactionLivelockGuard`** (`arXiv:2612.29384`, `MAST-4`): Audits `tool_call` / `compaction` / `write` event traces to halt post-compaction loops producing zero novel `(tool, args_hash)` or output progress across `>= 2` cycles (`HALT_LIVELOCK`, exact `tokens_saved_estimate_pct`, `mast_code="MAST-4"`) while keeping zero false halts on productive runs.
5. **`MissionFileGate`** (`arXiv:2612.28020`): Enforces task-scoped mission contracts (`allowed_tools`, `bound_params`, `forbidden_sinks`, `approved_concrete_values`) to block untrusted parameter hijacks and forbidden sinks (`BLOCK_INTENT_BREACH`) while admitting explicitly approved concrete values without broadening general tool permissions (`ALLOW` / `REQUIRE_APPROVAL`).

### Verified Deterministic v3.0 Tomography Benchmark (`seed=42`, `$0`)

| Sensor | Failure Mode Receipt | Healthy Control Receipt |
|---|---|---|
| `SVDCollapseSensor` | `QUARANTINE_COLLAPSE` (`erank = 1.06/6`, `principal_energy = 1.0000`, `loss_improving = True`) | `ALLOW` (`erank = 6.00/6`, `norm_rank = 1.0000`) |
| `ConstraintRankAuditor` | `QUARANTINE_BLOAT` (`rank = 4/16`, `redundancy = 75.0%`, minimal subset `= 4`) | `ALLOW` (`rank = 6/6`, `redundancy = 0.0%`) |
| `AnchorDriftGuard` | `QUARANTINE_UNANCHORED` (`retention = 0.3704`, `drift = 0.9363`, `attractor = 0.5000`) | `ALLOW` (`retention = 1.0000`) |
| `CompactionLivelockGuard` | `HALT_LIVELOCK` (`MAST-4`, `halt_step = 9`, `tokens_saved = 54.44%`) | `ALLOW` (`0` false halts across 3 compactions) |
| `MissionFileGate` | `BLOCK_INTENT_BREACH` (prompt-injection redirect + forbidden sink) | `ALLOW` (bound + approved concrete value); `REQUIRE_APPROVAL` (unapproved sibling) |
| `SilentCollapseTomography` | `HALT` + verified SHA-256 `resource_sink_span` receipt (`MAST-4`) | `ALLOW` + verified SHA-256 `resource_sink_span` receipt |

Reproduce the full v3.0 Silent Collapse Tomography benchmark and write `out/silent_collapse_report.json`:

```bash
python3 examples/silent_collapse_benchmark.py
```

---

## BoundaryCore v0.4.1: `mlock-lease`, Lossless Vault Proofs & Universal Policy Bridge

`src/darwin_immune/mlock_bridge.py` adds a pure-stdlib offline verifier and correlation gate bridging `BoundaryCore Tomography Spec v3.0` (`TomographyReceipt`) with `mlock-lease` artifacts (`mlock.lease.v0.1`, `mlock.compaction_cert.v0.1`, `mlock.sigthrash_alert.v0.1`, `metaventions.paired_receipt.v0.1`, `mlock.audit_report.v0.1`, `mlock.vault_proof.v0.1` session manifests and page proofs, and demo bundles). Zero third-party dependencies, zero subprocess `openssl` calls, and zero runtime dependency on `meta-vengine`.

- **Pure-Stdlib Cryptography & Merkle Proofs:** Implements RFC 8785 JCS canonicalization, domain-separated SHA-256 Merkle trees and inclusion proofs (`merkle_root`, `verify_merkle_proof` matching `mlock/crypto.py` bit-for-bit using `0x00` leaf / `0x01` internal tags), and RFC 8032 Ed25519 signing/verification directly in Python integer arithmetic. Post-quantum metadata enforces `pqc_reserved_alg: "ML-DSA-65"` and fails closed on any unverifiable non-null `pqc_sig`.
- **Fail-Closed Verification (`verify_mlock_artifact`):** Validates schema structure, `pinned_sha256`, `step0_goal_sha256`, `policy_digest`, Ed25519 signatures, `mlock_verified == true`, `pre_mlock_sha256 == post_mlock_sha256`, `fail_closed_action == "CONTINUE"`, paired `parent_receipt0_sha256` hash chains, `brier_residual`, `scope_and_non_leakage`, and `mlock.vault_proof.v0.1` proofs (`lossless_verified == true`, `original_session_sha256 == reconstructed_session_sha256`, every page `merkle_proof` against `merkle_root`, and optional Ed25519 envelope signatures).
- **Domain-Agnostic Universal Action Policy (`verify_universal_action_policy`):** Checks agent actions across all 8 universal URI schemes (`fs://`, `shell://`, `http://`, `sql://`, `trade://`, `browser://`, `mcp://`, `generic://`; `https://` normalizes to `http://`) with glob rules (`*`, `?`, `/**/`), `read_only_schemes`, `forbidden_sinks`, `allowed_sinks`, and fail-closed unknown-scheme rejection.
- **Unified Gate Decision (`correlate_tomography_and_mlock`):** Emits a tamper-evident `BoundaryCoreGateDecision` (`ALLOW`, `WARN`, `QUARANTINE`, `HALT_AND_SEAL`) binding tomography receipts, `mlock-lease` bundles, lossless vault proofs (`vault_proof_valid`, `lossless_verified`), and universal action policies (`universal_schemes_observed`, `universal_policy_valid`, `universal_policy_violations`) across coding, finance (`trade://`), SQL (`sql://`), web/API (`http://`), and MCP (`mcp://`) agents.

```bash
# Verify an mlock-lease bundle, audit report, or mlock.vault_proof.v0.1 offline (exit 0 valid, exit 1 tampered/invalid)
boundarycore verify-mlock path/to/demo_bundle.json
boundarycore verify-mlock path/to/vault_proof.json

# Fail on QUARANTINE/HALT_AND_SEAL recommendations even when bundle signatures are valid
boundarycore verify-mlock path/to/demo_bundle.json --strict-gate

# Correlate a TomographyReceipt with an mlock-lease bundle and optional lossless vault manifest
boundarycore verify-mlock path/to/demo_bundle.json --tomography path/to/tomography_receipt.json --vault-proof path/to/vault_proof.json

# Legacy CLI alias remains fully supported
darwin-immune verify-mlock path/to/demo_bundle.json
```

---

## BoundaryCore v0.5.0: Cross-Family Spectral Contagion Radar

`src/darwin_immune/spectral_radar.py` (pure Python 3.10+ stdlib only, zero external dependencies, zero `numpy`/`scipy`) unifies AI multi-model fleet governance and quantitative multi-factor crowding detection under a single pure-stdlib spectral engine built on `v3_tomography.py` (`jacobi_eigen_symmetric`, `SVDCollapseSensor`, `EffectiveDimensionReport`, `AnchorDriftGuard`) and `mlock_bridge.py` (RFC 8785 JCS + RFC 8032 Ed25519 + `pqc_reserved_alg: "ML-DSA-65"`).

- **Subspace Principal Angles (`compute_subspace_alignment`):** Computes thin orthonormal top-`k` singular subspaces `Q_a`, `Q_b` (positive singular directions only, preventing nullspace spurious overlap) and singular values of `Q_a^T Q_b`, returning `max_cos`, `mean_cos_sq` (`C_spec` in `[0, 1]`), and principal angles in degrees.
- **Marchenko-Pastur Bulk Edge (`marchenko_pastur_bulk_edge`):** Exact upper/lower random-matrix bulk edges `lambda_plus = sigma_sq * (1 + sqrt(n_features / n_samples))^2` and spike excursion ratio `lambda_1 / lambda_plus`.
- **Cross-Family Contagion & Joint RMS Spread Illusion (`SpectralContagionRadar`):** Evaluates `K >= 2` families for per-family/pooled Roy-Vetterli `eRank`, pairwise `C_spec` contagion matrix, `AnchorDriftGuard` + eigenvalue-concentration RMS Spread Illusion checks, and deterministic verdicts (`HEALTHY`, `WATCH`, `CONTAGION_WARNING`, `RANK1_COLLAPSE`).
- **Unified Rank-per-Dollar (`UnifiedRankPerDollarReport`):** Tracks sequential marginal `delta_erank / marginal_usd_cost` and flags redundant families adding `< 0.15` independent dimensions with estimated USD spend saved.
- **Signed Receipt (`boundarycore.spectral_radar.v0.1`):** Ed25519-signed JCS receipt with `scope_and_non_leakage: {"proves_byte_commitment_only": true, "empirical_scope": "deterministic_local_benchmark"}` and fail-closed `verify_spectral_radar_receipt()`.

### Verified Deterministic 2-Track Benchmark (`seed=42`, `out/spectral_contagion_report.json`)

- **Track 1 (Multi-Model AI Fleet, 4 families x 60 turns x 12 dims):**
  - Healthy diverse fleet (`HEALTHY`): pooled `eRank = 11.9102 / 12`, mean `C_spec = 0.0043`, MP ratio `0.9415`.
  - Hidden distillation/echo contagion (`RANK1_COLLAPSE`): pooled `eRank = 5.7026 / 12` (**`-52.12%` collapse**), mean `C_spec = 0.9255` (`max = 0.9661`), MP ratio `7.1296`, while scalar RMS spread shifted only **`0.3608%`** (`rms_spread_illusion_detected = true`, `anchor = true`, `spectral = true`).
  - **Unified Rank-per-Dollar Pruning:** Flagged redundant distilled wrapper `family_delta_wrapper` (`marginal_erank = -0.0919 < 0.15`), **`$6,000.00` (`17.14%`)** estimated monthly spend saved out of `$35,000.00`.
  - **Statistical Validation:** **`0/100` false alarms** on clean diverse null controls (Wilson 95% CI `[0.0, 0.0369935]`, upper `<= 0.037`) vs **`25/25` detections** on injected contagion trials (`23 RANK1_COLLAPSE`, `2 CONTAGION_WARNING`, `25/25` RMS Spread Illusion flags, exact two-sided Fisher **`p = 7.689e-27`**).
- **Track 2 (Financial Multi-Factor Crowding, 5 factors x 120 rolling windows, `W=24`, `lambda_plus = 2.1212`):**
  - Pre-drawdown quiet crowding buildup (`window 82`, `portfolio_vol = 0.003611` below `2-sigma` threshold `0.004958`): `lambda_1 = 3.9975` (`mp_bulk_ratio = 1.8845`), mean `C_spec = 0.4614`, top eigenvalue `79.95%` of total variance (vs `36.21%` at diversified `window 20`).
  - Early-warning lead times: `mp_bulk` alert fires at `window 58` (**`+4` bars** before strict 2-bar `vol_2sigma` alert at `window 62`, **`+29` bars** before sustained 5-bar drawdown onset at `window 87`); `C_spec` alert fires at `window 39` (**`+23` bars** before `window 62`, **`+48` bars** before `window 87`).
- **Signed Artifact Digests:** `content_sha256 = 1724e0b8214632076ee54fcc1d869111b6a521e8d94ac0978889c6536f25a618`, `file_sha256 = ead7463e4f9de8b495dd5b4f334f1d7a1ecbbe639c86887c1bf6329e4ce8bbfd`.

```bash
# Run deterministic 2-track benchmark + 100 null controls and emit Ed25519-signed receipt
boundarycore spectral-radar --benchmark --seed 42 --out out/spectral_contagion_report.json

# Verify signed receipt offline (exit 0 valid, exit 1 tampered/invalid)
boundarycore spectral-radar --verify out/spectral_contagion_report.json
```

---

## BoundaryCore v0.6.0: Range-Nullspace Proof-Carrying Kernel

`src/darwin_immune/rn_kernel.py` (pure Python 3.10+ stdlib only, zero external dependencies, zero `numpy`/`scipy`) splits every reconstructed state `x_hat` into what stacked sensors actually measure (`range(J_joint^T)`) versus what priors fill in (`ker(J_joint)`), reusing `jacobi_eigen_symmetric` / `singular_values_stdlib` from `v3_tomography.py`, Ed25519 + RFC 8785 JCS + `ML-DSA-65` reserved envelopes from `mlock_bridge.py`, and exact Fisher / Wilson statistics from `spectral_radar.py`.

- **Exact Range-Nullspace Decomposition (`decompose_range_nullspace`, `compute_pseudoinverse`):** Forms `I_data = J_joint^T W J_joint` (`W = Sigma_y^-1`), computes orthonormal bases `V_r` and `V_null`, orthogonal projectors `P_meas = V_r V_r^T` and `P_null = I - P_meas`, Moore-Penrose pseudoinverse `J^+`, rank, nullity, and condition number `sigma_max / sigma_min_pos`.
- **Four Typed Audit Objects (`RangeNullspaceKernel.audit`):** Emits `evidenced` (`eer`, `p_meas_vector`, `rank`, `dfs`), `prior_inferred` (`pfr`, `p_null_vector`, `nullity`, `psd_w2`, `quarantined_from_action`), `anomaly_anchor` (`triggered`, `chi2_red`, `max_abs_z`, `residual_vector`, `anti_prior_healing_locked`, `flagged_indices`), and `next_orthogonal_sensor` (`candidates`, `recommended`), gated by `ESCALATE_ANOMALY` > `QUARANTINE_NULLSPACE` > `ALLOW`.
- **Hideability & D-Optimal Sensor Planning:** Scores each feature direction with `rho(v) = ||W^(1/2) J v||_2 / (||W^(1/2) J||_op * ||v||_2)` (`< 0.15` `HIDEABLE_IN_NULLSPACE`, `< 0.45` `WEAKLY_OBSERVABLE`, `>= 0.45` `EVIDENCED`), and ranks candidate sensors by exact `delta_logdet = log(det(I_joint + I_prior + I_cand)) - log(det(I_joint + I_prior))`, `gain_per_dollar`, and `nullspace_coverage`.
- **Signed Receipt (`rn_kernel.report.v0.1`):** Ed25519-signed JCS receipt (`pqc_reserved_alg: "ML-DSA-65"`) with `scope_and_non_leakage: {"proves_byte_commitment_only": true, "empirical_scope": "deterministic_local_benchmark"}` and fail-closed `verify_rn_kernel_receipt(path_or_dict, pubkey_b64=None)`.

### Verified Deterministic 3-Scenario Benchmark (`seed=42`, `out/rn_kernel_report.json`)

- **Scenario 1 (`single_sensor_nullspace`):** 4D state with Sensor 1 only -> `rank = 2`, `nullity = 2`, `EER = 0.38095238`, `PFR = 0.61904762`, `DFS = 1.99004975`, `psd_w2 = 2.1023796`, verdict **`QUARANTINE_NULLSPACE`**. Hideability separates `nullspace_diff_claim` (`rho = 0.0`, `HIDEABLE_IN_NULLSPACE`), `weak_mixed_claim` (`rho = 0.31622777`, `WEAKLY_OBSERVABLE`), and `observable_sum_claim` (`rho = 1.0`, `EVIDENCED`). Recommends `sensor_2_orthogonal_diff` (`delta_logdet = 10.60660982`, `gain_per_dollar = 0.1060661`, `nullspace_coverage = 0.99502488`).
- **Scenario 2 (`joint_nullspace_collapse`):** Stack Sensor 1 + Sensor 2 -> `rank = 4`, `nullity = 0`, `condition_number = 1.0`, `EER = 1.0`, `PFR = 0.0`, `DFS = 3.9800995`, `bayesian_precision_share = [0.99502488] * 4`, `psd_w2 = 0.0104596` (**`99.5025%` collapse** from Scenario 1), verdict **`ALLOW`**.
- **Scenario 3 (`prior_healing_anomaly`):** Under-constrained sensor with conflicting outlier measurement `[0.0, 0.0, 1.2]` evaluated at exact MAP reconstruction -> `chi2_red = 71.46667106`, `max_abs_z = 6.01496259`, `flagged_indices = [0, 2]`, `anti_prior_healing_locked = true`, verdict **`ESCALATE_ANOMALY`**.
- **Hideability Calibration (50 null vs 25 planted hallucinations):** **`0/50`** null false positives (Wilson 95% CI `[0.0, 0.0713476]`, `min rho = 0.98958987`) vs **`25/25`** planted detections (Wilson 95% CI `[0.86680775, 1.0]`, `max rho = 0.05931043`), exact two-sided Fisher **`p = 1.902e-20`**.
- **Signed Artifact Digests:** `22,702` bytes, `content_sha256 = b614f405197b32bcd09a02b618d7b1ddcd4667d3eca9889031e879ae401cfea4`, `file_sha256 = 04a84e8ba320bbf5a183326cf2e4fbe981d531f4e9661763e13b44180f688abe`, Ed25519 pubkey SHA-256 fingerprint `3672db902d12b225ff0be40509e7e92b81658d802ea952dc6d840021c59b4f17`.

```bash
# Run deterministic 3-scenario benchmark + calibration and write Ed25519-signed receipt
boundarycore rn-kernel --benchmark --seed 42 --out out/rn_kernel_report.json

# Audit a custom JSON sensor spec and emit a signed rn_kernel.report.v0.1 receipt
boundarycore rn-kernel --audit path/to/input.json --out path/to/receipt.json

# Verify signed receipt offline (exit 0 valid, exit 1 tampered/invalid)
boundarycore rn-kernel --verify out/rn_kernel_report.json
```

---

## BoundaryCore v0.7.0: DARWIN-ASCENT Offensive S-Curve Evolution

`src/darwin_immune/ascent.py` (pure Python 3.10+ stdlib only, zero external dependencies) shifts from defensive floor protection to offensive S-curve compounding while reusing `jacobi_eigen_symmetric` / `effective_dimension_from_svd` from `v3_tomography.py`, `RangeNullspaceKernel` from `rn_kernel.py`, and Ed25519 + RFC 8785 JCS + `ML-DSA-65` envelopes from `mlock_bridge.py`.

- **`OrthogonalMapElitesArchive`:** `(orthogonality_bin, horizon_bin)` quality-diversity grid preventing rank-1 clone collapse, with distinct-lineage niche migration and pooled Roy-Vetterli `eRank`.
- **`BayesianExpansionSelector`:** Pure-stdlib RBF-kernel Gaussian Process choosing the next lineage/sensor to mutate by minimizing the Information-Directed Sampling ratio `Psi(a) = regret_hat(a)^2 / max(info_gain(a), eps)`, breaking ties by `delta_logdet / cost_usd` and Thompson sampling.
- **`RoVeRSIRollingGate`:** Strict zero-lookahead unseen-batch evaluator (`batch_index > proposed_at_batch`) paired with a Ramdas anytime-valid plug-in Kelly e-process (`E_t = prod(1 + lambda_t * clipped_excess_r_i)`, `lambda_t <= 0.5` estimated strictly from prior unseen batches, threshold `1/alpha = 20.0` at `alpha=0.05`, plus paired sign rate and t-stat checks).
- **`UniversalDynamicPortfolioAllocator`:** Online Dirichlet Hedge + Fixed-Share log-optimal allocator with capped simplex projection (`max_weight <= 0.35`), drawdown throttling, and `RangeNullspaceKernel` demoted to a thin 5% ruin-prevention floor reserve.
- **Dual Modes & Signed Receipts (`darwin_ascent.report.v0.1`):** Supports deterministic 3-regime S-curve benchmarking (`run_ascent_benchmark`) and leakage-controlled walk-forward evaluation on external event panels (`run_ascent_on_panel` with round-trip `cost_bps`, turnover, top-2 ticker concentration, pure-stdlib Bailey & Lopez de Prado 2014 DSR, Ramdas terminal e-value, and `eRank`). All receipts enforce `proves_byte_commitment_only: true`, `paper_only: true`, `orders_placed: 0`, and `pqc_reserved_alg: "ML-DSA-65"`.

### Verified Deterministic 3-Regime Benchmark (`seed=42`, `out/ascent_report.json`)

Post-warmup evaluation (`168` bars across Regime A consensus decay -> Regime B structural rotation -> Regime C crowding break):

| Strategy | Cum Log-Growth | Cum Return | Sharpe | MaxDD | `eRank` (Verdict) |
|---|---|---|---|---|---|
| `static_consensus_baseline` | `-0.588354` | `-44.476%` | `-3.2424` | `60.7249%` | `1.398422` (`QUARANTINE_COLLAPSE`) |
| `rn_kernel_defense_only` (`165` quarantine bars) | `-0.054303` | `-5.2855%` | `-3.0655` | `8.7669%` | `1.398422` (`QUARANTINE_COLLAPSE`) |
| **`darwin_ascent_offense`** | **`+0.811746`** | **`+125.1836%`** | **`+16.2361`** | **`1.4622%`** | **`3.768528` (`ALLOW`)** |

- **Regime Compounding (`darwin_ascent_offense`):** Regime A `+16.7607%` -> Regime B `+34.4172%` -> Regime C `+43.4781%`, beating `static_consensus_baseline` with terminal Ramdas e-value **`797.743282`** (paired `t = 6.370639`, verdict **`PROMOTE`**).
- **Null Martingale Check (`80` null trials x `80` bars, `alpha=0.05`):** **`0/80`** false alarms (`0.0%`), mean terminal e-value `0.802715`, max `2.636657`.
- **Signed Artifact Digests:** `13,742` bytes, `content_sha256 = b0f8ae8f2587af4594887e0b2c653d458fcf090ec39a462abe26c7fe04cd07e2`, `file_sha256 = ed0b2627c346e231962b1b55ce867c4df12b820fec7346558b2025ee43717d11`, Ed25519 pubkey SHA-256 fingerprint `04b7f1ab072606eeca7f70b15a6f65a006505d263ec0d05aa9179d92a1ffd17c`.

```bash
# Run deterministic 3-regime S-curve benchmark and write Ed25519-signed receipt
boundarycore ascent --benchmark --seed 42 --out out/ascent_report.json

# Run leakage-controlled walk-forward evolution on an external panel JSON
boundarycore ascent --panel path/to/panel.json --cost-bps 10 --out path/to/receipt.json

# Verify signed receipt offline (exit 0 valid, exit 1 tampered/invalid)
boundarycore ascent --verify out/ascent_report.json
```

---

## Development & Tests

```bash
PYTHONPATH=src python3 -m pytest tests/ -v
ruff check src/ tests/ examples/
```

---

## Citation

```bibtex
@misc{angelo2026darwinimmune,
  title  = {Darwin-Immune Meta-Harness Evolution: Breaking Goodhart Collusion, Mind-Virus Contagion, and Catastrophic Remembering on 365 Days of Human-AI Engineering Telemetry},
  author = {Dico Angelo},
  year   = {2026},
  month  = dec,
  note   = {Metaventions AI. Code and camera-ready PDF available in darwin-immune-compiler and Dicoangelo/ResearchGravity}
}
```

## License

MIT License. See [LICENSE](LICENSE).
