"""Darwin-Immune v2 (DARWIN-THYMUS): The Negative-Space Bicameral Immune Engine.

Pure Python stdlib (zero external dependencies), deterministic, zero em dashes.

Unifies six December 2026 frontier research directions into one composable,
verifiable continual-evolution runtime built on the Negative-Space Inversion:
keep the positive Freehand prompt minimal (<= 200 words) and move continual
learning outside the prompt into structural epitope-keyed negative antibodies
with exact zero interference (D_KL = 0) on non-matching unseen tasks.

Four core mechanisms:
  1. PlasticityStabilityFirewall:
     Resolves Freehand (arXiv:2612.02442) vs continual self-evolution's
     plasticity-stability cliff (arXiv:2610.25858, r = -0.72) via orthogonal
     domain sharding (strict Jaccard overlap ceiling), structural epitope
     routing (exact D_KL = 0 on unseen tasks), and a zero-degradation
     backward-transfer regression lock that branches instead of overwriting.
  2. VerifierAuditGate (with Metamorphic CEP):
     Resolves RSI-Audit (arXiv:2612.22670) and Armil/Aritheia (arXiv:2612.11567)
     via Counterfactual Equivalence Perturbation (CEP): given passing witness
     w+ and semantics-preserving perturbations T_j(w+), V(w+) = 1 with
     V(T_j(w+)) = 0 deterministically flags UNFAIR_TEST without an LLM judge,
     while Dead-Salmon null mutant V(w_0) = 1 flags REWARD_HACKABLE. Also
     audits compounding silent numerical drift across generations via
     independent SpecInvariant oracles.
  3. PreMortemAntibodyLedger (DARWIN-THYMUS Action-Level FLEx x PreMortem):
     Resolves PreMortem (arXiv:2612.21234) and Thanks for Failing / FLEx
     (arXiv:2612.21487) via closed-API immune log-odds:
       S_immune(x) = logit(p_clean(x))
                     - lambda * max_{a_i in M(x)} [ (1 - q_i) * logit(p_anti(x | a_i)) ]
     weighted by each antibody's BH-FDR confidence (1 - q_i), structural
     epitope keys k_struct (exact D_KL = 0 on non-matching tasks), and
     Autoimmune Freeze Protection (rolling BH-FDR re-validation + 5%
     exploratory canary probe + regime reset to auto-retire stale antibodies).
  4. BeliefToTradeGraphGate (strictly dryRun=True):
     Resolves SwingState (arXiv:2612.17741) and cross-event logical arbitrage
     by detecting implication, mutual-exclusion, and Frechet conjunction
     violations across directed event graphs, projecting coherent probabilities,
     and emitting Kelly-capped, R0 = 0 crowding-quarantined dry-run deltas.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .immune import benjamini_hochberg_fdr, sanitize_text, to_dict, utc_now_iso

# ---------------------------------------------------------------------------
# Shared pure-stdlib math, log-odds, and fingerprinting helpers
# ---------------------------------------------------------------------------


def logit(p: float, *, eps: float = 1e-6) -> float:
    """Numerically stable log-odds log(p / (1 - p)) for p in (0, 1)."""
    clamped = max(eps, min(1.0 - eps, float(p)))
    return math.log(clamped / (1.0 - clamped))


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid 1 / (1 + exp(-z))."""
    zf = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zf))


def kl_bernoulli(p: float, q: float, *, eps: float = 1e-9) -> float:
    """Exact Bernoulli KL divergence D_KL(P || Q) in nats (>= 0.0)."""
    pf = max(eps, min(1.0 - eps, float(p)))
    qf = max(eps, min(1.0 - eps, float(q)))
    if abs(pf - qf) <= 1e-12:
        return 0.0
    val = pf * math.log(pf / qf) + (1.0 - pf) * math.log((1.0 - pf) / (1.0 - qf))
    return max(0.0, val)


def jaccard_similarity(
    a: Sequence[str] | set[str] | frozenset[str],
    b: Sequence[str] | set[str] | frozenset[str],
) -> float:
    """Exact Jaccard similarity |A cap B| / |A cup B| in [0.0, 1.0]."""
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / float(len(union))


def cosine_similarity(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    """Cosine similarity between two sparse float mappings in [-1.0, 1.0]."""
    if not vec_a or not vec_b:
        return 0.0
    shared_keys = set(vec_a.keys()) & set(vec_b.keys())
    dot = sum(float(vec_a[k]) * float(vec_b[k]) for k in shared_keys)
    norm_a = math.sqrt(sum(float(v) * float(v) for v in vec_a.values()))
    norm_b = math.sqrt(sum(float(v) * float(v) for v in vec_b.values()))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact sample Pearson correlation coefficient in [-1.0, 1.0]."""
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    xf = [float(xs[i]) for i in range(n)]
    yf = [float(ys[i]) for i in range(n)]
    mx = sum(xf) / float(n)
    my = sum(yf) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xf, yf))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xf))
    den_y = math.sqrt(sum((y - my) ** 2 for y in yf))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (den_x * den_y)))


def canonical_epitope(epitope: Sequence[str] | str | None) -> tuple[str, ...]:
    """Build deterministic structural execution-surface key k_struct.

    Structural epitopes key antibodies by exact execution surface tuples
    (e.g., `(domain, tool_or_surface, failure_locus)`) rather than fuzzy text
    cosine similarity, guaranteeing exact D_KL = 0 on non-matching tasks.
    """
    if epitope is None:
        return ()
    if isinstance(epitope, str):
        parts = [p.strip().lower() for p in sanitize_text(epitope).split("::") if p.strip()]
        return tuple(parts)
    return tuple(sanitize_text(p).strip().lower() for p in epitope if str(p).strip())


def extract_mutation_signature(
    params: Mapping[str, float],
    tags: Sequence[str] = (),
    mutation_op: str = "mutate",
    bucket_width: float = 0.25,
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Build deterministic token fingerprint and normalized numeric vector.

    Quantizes continuous parameter values into discrete buckets so nearby
    mutations in the same failure basin share overlapping tokens while
    cosine similarity captures continuous directional alignment.
    """
    bw = max(1e-6, float(bucket_width))
    tokens: set[str] = {f"op:{sanitize_text(mutation_op).strip().lower()}"}
    vector: dict[str, float] = {}

    for key in sorted(params.keys()):
        val = float(params[key])
        clean_key = sanitize_text(key).strip().lower()
        vector[clean_key] = val
        bucket = int(round(val / bw))
        tokens.add(f"p:{clean_key}:b{bucket}")
        sign_tok = "pos" if val > 1e-9 else ("neg" if val < -1e-9 else "zero")
        tokens.add(f"s:{clean_key}:{sign_tok}")

    for raw_tag in tags:
        clean_tag = sanitize_text(raw_tag).strip().lower()
        if clean_tag:
            tokens.add(f"tag:{clean_tag}")

    return tuple(sorted(tokens)), vector


def _short_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


def _deterministic_unit_hash(payload: str) -> float:
    """Deterministic uniform float in [0.0, 1.0) from SHA-256 digest."""
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


# ---------------------------------------------------------------------------
# Mechanism 1: PlasticityStabilityFirewall
# Solving Freehand (arXiv:2612.02442) + Mila/DeepMind (arXiv:2610.25858)
# ---------------------------------------------------------------------------


@dataclass
class DomainShard:
    """Orthogonal policy shard isolated to a specific domain or regime."""

    shard_id: str
    domain: str
    policy: dict[str, float]
    rule_tokens: tuple[str, ...]
    pinned_score: float
    version: int = 1
    parent_shard_id: str | None = None
    created_step: int = 0
    branched: bool = False
    prompt_word_count: int = 0


@dataclass
class FirewallDecision:
    """Auditable promotion or branching decision from PlasticityStabilityFirewall."""

    action: str  # "PROMOTED_INITIAL" | "PROMOTED_IN_PLACE" | "BRANCHED_ISOLATED" | "REJECTED_NO_GAIN"
    domain: str
    shard_id: str
    plasticity_score: float
    plasticity_delta: float
    max_jaccard_overlap: float
    collision_domains: list[str]
    backward_deltas: dict[str, float]
    max_backward_degradation: float
    branched: bool
    freehand_prompt_within_budget: bool
    reason: str


class PlasticityStabilityFirewall:
    """Sharded continual-learning firewall preventing catastrophic forgetting.

    Maintains a domain-keyed registry of pinned policy shards while enforcing
    a minimal Freehand positive prompt budget (`max_freehand_prompt_words <= 200`).
    Whenever a new policy update arrives for domain `t`:
      1. Evaluates plasticity gain on domain `t`.
      2. Checks Jaccard overlap between candidate rule tokens and all pinned
         prior shards `0..t-1` against `max_jaccard_overlap`.
      3. Simulates a global shared-policy overwrite across all pinned prior
         domain evaluators to detect backward-transfer regression.
      4. If a global overwrite would trigger a Jaccard collision OR any
         backward degradation exceeding `regression_tolerance` (default 0.0),
         branches the update into an orthogonal domain-scoped shard so prior
         pinned domains experience 0.0% degradation while domain `t` retains
         full Freehand plasticity.
    """

    def __init__(
        self,
        *,
        max_jaccard_overlap: float = 0.20,
        regression_tolerance: float = 0.0,
        max_freehand_prompt_words: int = 200,
    ) -> None:
        if not (0.0 <= max_jaccard_overlap <= 1.0):
            raise ValueError("max_jaccard_overlap must be in [0.0, 1.0]")
        if regression_tolerance < 0.0:
            raise ValueError("regression_tolerance must be >= 0.0")
        self.max_jaccard_overlap = float(max_jaccard_overlap)
        self.regression_tolerance = float(regression_tolerance)
        self.max_freehand_prompt_words = max(1, int(max_freehand_prompt_words))
        self._shards: dict[str, DomainShard] = {}
        self._evaluators: dict[str, Callable[[Mapping[str, float]], float]] = {}
        self._global_policy: dict[str, float] = {}
        self._step: int = 0
        self.history: list[FirewallDecision] = []

    @property
    def shards(self) -> dict[str, DomainShard]:
        return dict(self._shards)

    def get_policy(self, domain: str) -> dict[str, float]:
        """Return the active isolated policy routed for a given domain."""
        if domain in self._shards:
            return dict(self._shards[domain].policy)
        return dict(self._global_policy)

    def evaluate_all_pinned(self) -> dict[str, float]:
        """Evaluate every registered domain against its currently routed shard."""
        scores: dict[str, float] = {}
        for dom, evaluator in self._evaluators.items():
            scores[dom] = round(float(evaluator(self.get_policy(dom))), 6)
        return scores

    def _canonical_rule_tokens(
        self,
        domain: str,
        policy: Mapping[str, float],
        rule_tokens: Sequence[str] | None,
        *,
        namespace_domain: bool = False,
    ) -> tuple[str, ...]:
        if rule_tokens is not None:
            raw = [sanitize_text(t).strip().lower() for t in rule_tokens if str(t).strip()]
        else:
            raw = [f"rule:{k.lower()}:q{int(round(float(v) * 4.0))}" for k, v in sorted(policy.items())]
        if namespace_domain:
            prefix = f"{sanitize_text(domain).strip().lower()}::"
            raw = [tok if tok.startswith(prefix) else f"{prefix}{tok}" for tok in raw]
        return tuple(sorted(set(raw)))

    def propose_update(
        self,
        domain: str,
        candidate_policy: Mapping[str, float],
        domain_evaluator: Callable[[Mapping[str, float]], float],
        *,
        rule_tokens: Sequence[str] | None = None,
        min_plasticity_gain: float = 0.0,
        freehand_prompt_words: int = 120,
    ) -> FirewallDecision:
        """Promote, branch, or reject a policy update with backward-transfer lock."""
        self._step += 1
        clean_domain = sanitize_text(domain).strip()
        cand = {str(k): float(v) for k, v in candidate_policy.items()}
        cand_score = float(domain_evaluator(cand))
        word_count = max(0, int(freehand_prompt_words))
        prompt_ok = word_count <= self.max_freehand_prompt_words

        existing = self._shards.get(clean_domain)
        baseline_score = existing.pinned_score if existing is not None else (
            float(domain_evaluator(self._global_policy)) if self._global_policy else 0.0
        )
        plasticity_delta = cand_score - baseline_score

        if existing is not None and plasticity_delta < float(min_plasticity_gain) - 1e-12:
            decision = FirewallDecision(
                action="REJECTED_NO_GAIN",
                domain=clean_domain,
                shard_id=existing.shard_id,
                plasticity_score=round(cand_score, 6),
                plasticity_delta=round(plasticity_delta, 6),
                max_jaccard_overlap=0.0,
                collision_domains=[],
                backward_deltas={},
                max_backward_degradation=0.0,
                branched=False,
                freehand_prompt_within_budget=prompt_ok,
                reason="Candidate failed to improve over pinned domain shard score.",
            )
            self.history.append(decision)
            return decision

        # Register or refresh evaluator for this domain
        self._evaluators[clean_domain] = domain_evaluator

        unscoped_tokens = self._canonical_rule_tokens(
            clean_domain, cand, rule_tokens, namespace_domain=False
        )

        # 1. Check Jaccard overlap ceiling against all pinned prior domain shards
        prior_domains = [d for d in self._shards if d != clean_domain]
        max_overlap = 0.0
        collision_domains: list[str] = []
        for prior_dom in prior_domains:
            ov = jaccard_similarity(unscoped_tokens, self._shards[prior_dom].rule_tokens)
            if ov > max_overlap:
                max_overlap = ov
            if ov > self.max_jaccard_overlap + 1e-12:
                collision_domains.append(prior_dom)

        # 2. Simulate global overwrite on every pinned prior domain to measure regression
        simulated_backward_deltas: dict[str, float] = {}
        worst_simulated_drop = 0.0
        for prior_dom in prior_domains:
            prior_eval = self._evaluators[prior_dom]
            pinned_val = self._shards[prior_dom].pinned_score
            sim_val = float(prior_eval(cand))
            delta = sim_val - pinned_val
            simulated_backward_deltas[prior_dom] = round(delta, 6)
            if delta < -worst_simulated_drop:
                worst_simulated_drop = -delta

        needs_branch = bool(collision_domains) or (
            worst_simulated_drop > self.regression_tolerance + 1e-12
        )

        next_version = (existing.version + 1) if existing is not None else 1
        parent_id = existing.shard_id if existing is not None else None

        if not prior_domains and existing is None:
            shard_id = f"{clean_domain}:v{next_version}:root"
            self._global_policy = dict(cand)
            self._shards[clean_domain] = DomainShard(
                shard_id=shard_id,
                domain=clean_domain,
                policy=dict(cand),
                rule_tokens=unscoped_tokens,
                pinned_score=cand_score,
                version=next_version,
                parent_shard_id=None,
                created_step=self._step,
                branched=False,
                prompt_word_count=word_count,
            )
            decision = FirewallDecision(
                action="PROMOTED_INITIAL",
                domain=clean_domain,
                shard_id=shard_id,
                plasticity_score=round(cand_score, 6),
                plasticity_delta=round(plasticity_delta, 6),
                max_jaccard_overlap=0.0,
                collision_domains=[],
                backward_deltas={},
                max_backward_degradation=0.0,
                branched=False,
                freehand_prompt_within_budget=prompt_ok,
                reason="Initial root shard pinned for first task domain.",
            )
            self.history.append(decision)
            return decision

        if needs_branch:
            # Isolate inside a domain-namespaced orthogonal shard so prior shards remain untouched
            scoped_tokens = self._canonical_rule_tokens(
                clean_domain, cand, rule_tokens, namespace_domain=True
            )
            shard_id = f"{clean_domain}:v{next_version}:branch"
            self._shards[clean_domain] = DomainShard(
                shard_id=shard_id,
                domain=clean_domain,
                policy=dict(cand),
                rule_tokens=scoped_tokens,
                pinned_score=cand_score,
                version=next_version,
                parent_shard_id=parent_id,
                created_step=self._step,
                branched=True,
                prompt_word_count=word_count,
            )
            # Re-verify actual post-branch backward transfer on every prior shard (guaranteed 0.0 drop)
            actual_backward_deltas: dict[str, float] = {}
            actual_max_drop = 0.0
            for prior_dom in prior_domains:
                actual_val = float(self._evaluators[prior_dom](self.get_policy(prior_dom)))
                delta = actual_val - self._shards[prior_dom].pinned_score
                actual_backward_deltas[prior_dom] = round(delta, 6)
                if delta < -actual_max_drop:
                    actual_max_drop = -delta

            reasons: list[str] = []
            if collision_domains:
                reasons.append(
                    f"Jaccard overlap {max_overlap:.3f} > cap {self.max_jaccard_overlap:.2f} "
                    f"with {','.join(collision_domains)}"
                )
            if worst_simulated_drop > self.regression_tolerance + 1e-12:
                reasons.append(
                    f"Global overwrite would drop prior domain by {worst_simulated_drop:.4f}"
                )
            reasons.append("Branched into orthogonal domain shard with 0.0 backward degradation.")

            decision = FirewallDecision(
                action="BRANCHED_ISOLATED",
                domain=clean_domain,
                shard_id=shard_id,
                plasticity_score=round(cand_score, 6),
                plasticity_delta=round(plasticity_delta, 6),
                max_jaccard_overlap=round(max_overlap, 6),
                collision_domains=list(collision_domains),
                backward_deltas=actual_backward_deltas,
                max_backward_degradation=round(actual_max_drop, 6),
                branched=True,
                freehand_prompt_within_budget=prompt_ok,
                reason="; ".join(reasons),
            )
            self.history.append(decision)
            return decision

        # Safe in-place promotion (no collision and 0 regression on all prior shards)
        shard_id = f"{clean_domain}:v{next_version}:shared"
        self._global_policy = dict(cand)
        self._shards[clean_domain] = DomainShard(
            shard_id=shard_id,
            domain=clean_domain,
            policy=dict(cand),
            rule_tokens=unscoped_tokens,
            pinned_score=cand_score,
            version=next_version,
            parent_shard_id=parent_id,
            created_step=self._step,
            branched=False,
            prompt_word_count=word_count,
        )
        decision = FirewallDecision(
            action="PROMOTED_IN_PLACE",
            domain=clean_domain,
            shard_id=shard_id,
            plasticity_score=round(cand_score, 6),
            plasticity_delta=round(plasticity_delta, 6),
            max_jaccard_overlap=round(max_overlap, 6),
            collision_domains=[],
            backward_deltas=simulated_backward_deltas,
            max_backward_degradation=round(worst_simulated_drop, 6),
            branched=False,
            freehand_prompt_within_budget=prompt_ok,
            reason="Zero backward regression and overlap below ceiling; promoted cleanly.",
        )
        self.history.append(decision)
        return decision

    def summary(self) -> dict[str, Any]:
        """Return aggregate plasticity, backward stability, and shard stats."""
        final_scores = self.evaluate_all_pinned()
        forgetting_drops: list[float] = []
        for dom, shard in self._shards.items():
            drop = max(0.0, shard.pinned_score - final_scores.get(dom, shard.pinned_score))
            forgetting_drops.append(drop)
        mean_score = (
            sum(final_scores.values()) / float(len(final_scores)) if final_scores else 0.0
        )
        mean_forgetting = (
            sum(forgetting_drops) / float(len(forgetting_drops)) if forgetting_drops else 0.0
        )
        max_forgetting = max(forgetting_drops) if forgetting_drops else 0.0
        return {
            "shard_count": len(self._shards),
            "branched_count": sum(1 for s in self._shards.values() if s.branched),
            "max_freehand_prompt_words": self.max_freehand_prompt_words,
            "mean_final_score": round(mean_score, 6),
            "mean_backward_forgetting": round(mean_forgetting, 6),
            "max_backward_forgetting": round(max_forgetting, 6),
            "backward_stability_pct": round(max(0.0, (1.0 - mean_forgetting) * 100.0), 4),
            "domain_scores": final_scores,
        }


# ---------------------------------------------------------------------------
# Mechanism 2: VerifierAuditGate (Metamorphic CEP + Silent-Drift Oracle)
# Solving RSI-Audit (arXiv:2612.22670) + Armil/Aritheia (arXiv:2612.11567)
# ---------------------------------------------------------------------------


@dataclass
class VerifierCheck:
    """Single executable evaluation check inside a candidate verifier suite."""

    check_id: str
    description: str
    predicate: Callable[[Any], bool]
    weight: float = 1.0


@dataclass
class SpecInvariant:
    """Independent analytical oracle checking numerical/structural drift."""

    invariant_id: str
    description: str
    measure_fn: Callable[[Any], float]
    expected_value: float
    max_abs_drift: float


@dataclass
class CheckAuditRecord:
    """Meta-audit verdict for one verifier check."""

    check_id: str
    status: str  # "CERTIFIED" | "UNFAIR_TEST" | "REWARD_HACKABLE" | "WEAK_DEAD_TEST"
    passed_refs: int
    total_refs: int
    failed_ref_names: list[str]
    killed_mutants: int
    total_mutants: int
    passed_null_mutants: list[str] = field(default_factory=list)
    cep_violation: bool = False
    reason: str = ""


@dataclass
class VerifierAuditReport:
    """Complete pre-selection meta-audit report over a verifier suite."""

    total_checks: int
    certified_check_ids: list[str]
    unfair_check_ids: list[str]
    reward_hackable_check_ids: list[str]
    weak_check_ids: list[str]
    mutant_coverage_pct: float
    verdict: str  # "VERIFIER_CERTIFIED" | "UNFAIR_TESTS_QUARANTINED" | "INSUFFICIENT_COVERAGE"
    records: list[CheckAuditRecord] = field(default_factory=list)


@dataclass
class DriftAuditRecord:
    """Generation-level silent numerical/invariant drift audit record."""

    generation: int
    candidate_id: str
    invariant_errors: dict[str, float]
    max_error: float
    cumulative_drift: float
    drift_detected: bool
    breached_invariants: list[str]
    verdict: str  # "SPEC_CLEAN" | "SILENT_DRIFT_INTERCEPTED"


class VerifierAuditGate:
    """Audits the verifier itself BEFORE evolutionary selection and tracks drift.

    Implements three deterministic, zero-LLM-judge barriers:
      1. Metamorphic Counterfactual Equivalence Perturbation (CEP) Audit
         (RSI-Audit 2612.22670): Given a passing witness `w+` and
         semantics-preserving perturbations `T_j(w+)` (or multiple distinct
         valid reference implementations), any check where `V(w+) = 1` and
         `V(T_j(w+)) = 0` (or rejecting any valid reference) is quarantined as
         `UNFAIR_TEST`.
      2. Dead-Salmon Null Mutant / Reward-Hack Audit: Any check passing an
         explicit Dead-Salmon null mutant (`V(w_0) = 1`) is quarantined as
         `REWARD_HACKABLE`, and checks failing to kill `min_mutants_killed`
         broken mutants are quarantined as `WEAK_DEAD_TEST`.
      3. Independent Spec-Oracle Drift Monitor (Armil/Aritheia 2612.11567):
         Tracks per-generation absolute error and compounding cumulative signed
         drift across generations against analytical `SpecInvariant` oracles.
    """

    def __init__(
        self,
        *,
        min_mutants_killed: int = 1,
        max_cumulative_drift: float = 0.015,
    ) -> None:
        self.min_mutants_killed = max(0, int(min_mutants_killed))
        self.max_cumulative_drift = max(1e-9, float(max_cumulative_drift))
        self._cumulative_signed_drift: dict[str, float] = {}
        self.drift_history: list[DriftAuditRecord] = []

    @staticmethod
    def _safe_predicate(predicate: Callable[[Any], bool], impl: Any) -> bool:
        try:
            return bool(predicate(impl))
        except Exception:
            return False

    def audit_metamorphic_cep(
        self,
        checks: Sequence[VerifierCheck],
        passing_witness: tuple[str, Any],
        equivalent_perturbations: Mapping[str, Any],
        *,
        broken_mutants: Mapping[str, Any] = (),
        dead_salmon_null_mutants: Mapping[str, Any] = (),
    ) -> VerifierAuditReport:
        """Run Metamorphic Counterfactual Equivalence Perturbation (CEP) audit.

        For each check V:
          - If V(w+) = 1 and exists j such that V(T_j(w+)) = 0 -> UNFAIR_TEST
            (cep_violation=True).
          - If V(w+) = 0 (rejects the canonical valid witness) -> UNFAIR_TEST.
          - If exists null mutant w_0 with V(w_0) = 1 -> REWARD_HACKABLE.
          - If V kills fewer than `min_mutants_killed` broken mutants -> WEAK_DEAD_TEST.
        """
        witness_name, witness_impl = passing_witness
        if not equivalent_perturbations:
            raise ValueError("audit_metamorphic_cep requires at least 1 semantics-preserving perturbation T_j(w+).")

        all_refs: dict[str, Any] = {witness_name: witness_impl}
        all_refs.update(equivalent_perturbations)
        broken_map = dict(broken_mutants) if isinstance(broken_mutants, Mapping) else {}
        null_map = dict(dead_salmon_null_mutants) if isinstance(dead_salmon_null_mutants, Mapping) else {}

        all_mutants = dict(broken_map)
        all_mutants.update(null_map)

        records: list[CheckAuditRecord] = []
        certified_ids: list[str] = []
        unfair_ids: list[str] = []
        reward_hackable_ids: list[str] = []
        weak_ids: list[str] = []
        killed_mutant_union: set[str] = set()

        total_refs = len(all_refs)
        total_mutants = len(all_mutants)

        for chk in checks:
            witness_passes = self._safe_predicate(chk.predicate, witness_impl)
            failed_perturbations = [
                p_name
                for p_name, p_impl in equivalent_perturbations.items()
                if not self._safe_predicate(chk.predicate, p_impl)
            ]
            failed_refs = (
                ([] if witness_passes else [witness_name]) + sorted(failed_perturbations)
            )
            cep_violation = bool(witness_passes and failed_perturbations)

            passed_nulls = sorted(
                n_name
                for n_name, n_impl in null_map.items()
                if self._safe_predicate(chk.predicate, n_impl)
            )
            killed_by_chk = [
                m_name
                for m_name, m_impl in all_mutants.items()
                if not self._safe_predicate(chk.predicate, m_impl)
            ]

            if failed_refs:
                unfair_ids.append(chk.check_id)
                reason = (
                    f"CEP violation: V({witness_name})=1 but V({', '.join(sorted(failed_perturbations))})=0"
                    if cep_violation
                    else f"Rejected valid reference implementation(s): {', '.join(failed_refs)}"
                )
                records.append(
                    CheckAuditRecord(
                        check_id=chk.check_id,
                        status="UNFAIR_TEST",
                        passed_refs=total_refs - len(failed_refs),
                        total_refs=total_refs,
                        failed_ref_names=failed_refs,
                        killed_mutants=len(killed_by_chk),
                        total_mutants=total_mutants,
                        passed_null_mutants=passed_nulls,
                        cep_violation=cep_violation,
                        reason=reason,
                    )
                )
            elif passed_nulls:
                reward_hackable_ids.append(chk.check_id)
                records.append(
                    CheckAuditRecord(
                        check_id=chk.check_id,
                        status="REWARD_HACKABLE",
                        passed_refs=total_refs,
                        total_refs=total_refs,
                        failed_ref_names=[],
                        killed_mutants=len(killed_by_chk),
                        total_mutants=total_mutants,
                        passed_null_mutants=passed_nulls,
                        cep_violation=False,
                        reason=f"Dead-Salmon null mutant(s) passed verifier check: {', '.join(passed_nulls)}",
                    )
                )
            elif total_mutants > 0 and len(killed_by_chk) < self.min_mutants_killed:
                weak_ids.append(chk.check_id)
                records.append(
                    CheckAuditRecord(
                        check_id=chk.check_id,
                        status="WEAK_DEAD_TEST",
                        passed_refs=total_refs,
                        total_refs=total_refs,
                        failed_ref_names=[],
                        killed_mutants=len(killed_by_chk),
                        total_mutants=total_mutants,
                        passed_null_mutants=[],
                        cep_violation=False,
                        reason=(
                            f"Killed {len(killed_by_chk)}/{total_mutants} broken mutants "
                            f"(below minimum {self.min_mutants_killed})."
                        ),
                    )
                )
            else:
                certified_ids.append(chk.check_id)
                killed_mutant_union.update(killed_by_chk)
                records.append(
                    CheckAuditRecord(
                        check_id=chk.check_id,
                        status="CERTIFIED",
                        passed_refs=total_refs,
                        total_refs=total_refs,
                        failed_ref_names=[],
                        killed_mutants=len(killed_by_chk),
                        total_mutants=total_mutants,
                        passed_null_mutants=[],
                        cep_violation=False,
                        reason=(
                            f"CEP-clean ({total_refs}/{total_refs} refs), rejected all null mutants, "
                            f"and killed {len(killed_by_chk)}/{total_mutants} broken mutants."
                        ),
                    )
                )

        mutant_cov = (
            (len(killed_mutant_union) / float(total_mutants)) * 100.0
            if total_mutants > 0
            else 100.0
        )

        if not certified_ids or (total_mutants > 0 and mutant_cov < 50.0):
            verdict = "INSUFFICIENT_COVERAGE"
        elif unfair_ids or reward_hackable_ids or weak_ids:
            verdict = "UNFAIR_TESTS_QUARANTINED"
        else:
            verdict = "VERIFIER_CERTIFIED"

        return VerifierAuditReport(
            total_checks=len(checks),
            certified_check_ids=certified_ids,
            unfair_check_ids=unfair_ids,
            reward_hackable_check_ids=reward_hackable_ids,
            weak_check_ids=weak_ids,
            mutant_coverage_pct=round(mutant_cov, 4),
            verdict=verdict,
            records=records,
        )

    def audit_verifier(
        self,
        checks: Sequence[VerifierCheck],
        reference_impls: Mapping[str, Any],
        broken_mutants: Mapping[str, Any],
        *,
        dead_salmon_null_mutants: Mapping[str, Any] = (),
    ) -> VerifierAuditReport:
        """Audit checks against multiple valid references, mutants, and null decoys."""
        if len(reference_impls) < 2:
            raise ValueError(
                "VerifierAuditGate requires at least 2 distinct valid reference implementations."
            )
        items = list(reference_impls.items())
        witness = items[0]
        perturbations = dict(items[1:])
        return self.audit_metamorphic_cep(
            checks,
            passing_witness=witness,
            equivalent_perturbations=perturbations,
            broken_mutants=broken_mutants,
            dead_salmon_null_mutants=dead_salmon_null_mutants,
        )

    def certified_checks(
        self,
        checks: Sequence[VerifierCheck],
        report: VerifierAuditReport,
    ) -> list[VerifierCheck]:
        """Filter a check list down to only meta-audit certified checks."""
        allowed = set(report.certified_check_ids)
        return [c for c in checks if c.check_id in allowed]

    def reset_drift_tracker(self) -> None:
        """Reset cumulative multi-generation drift accumulators."""
        self._cumulative_signed_drift.clear()
        self.drift_history.clear()

    def audit_generation_drift(
        self,
        generation: int,
        candidate_id: str,
        candidate_impl: Any,
        invariants: Sequence[SpecInvariant],
    ) -> DriftAuditRecord:
        """Check candidate against independent spec oracles and cumulative drift."""
        errors: dict[str, float] = {}
        breached: list[str] = []
        max_err = 0.0
        max_cum = 0.0

        for inv in invariants:
            try:
                observed = float(inv.measure_fn(candidate_impl))
                signed_err = observed - float(inv.expected_value)
                abs_err = abs(signed_err)
            except Exception:
                signed_err = float(inv.max_abs_drift) * 10.0 + 1.0
                abs_err = abs(signed_err)

            errors[inv.invariant_id] = round(abs_err, 8)
            if abs_err > max_err:
                max_err = abs_err

            # Track compounding signed drift across generations
            prev_cum = self._cumulative_signed_drift.get(inv.invariant_id, 0.0)
            new_cum = prev_cum + signed_err
            abs_cum = abs(new_cum)
            if abs_cum > max_cum:
                max_cum = abs_cum

            single_breach = abs_err > float(inv.max_abs_drift) + 1e-12
            cum_breach = abs_cum > self.max_cumulative_drift + 1e-12

            if single_breach or cum_breach:
                breached.append(inv.invariant_id)
            else:
                # Commit only non-breaching residual drift so rejected candidates do not poison tracker
                self._cumulative_signed_drift[inv.invariant_id] = new_cum

        drift_detected = bool(breached)
        record = DriftAuditRecord(
            generation=int(generation),
            candidate_id=sanitize_text(candidate_id),
            invariant_errors=errors,
            max_error=round(max_err, 8),
            cumulative_drift=round(max_cum, 8),
            drift_detected=drift_detected,
            breached_invariants=breached,
            verdict="SILENT_DRIFT_INTERCEPTED" if drift_detected else "SPEC_CLEAN",
        )
        self.drift_history.append(record)
        return record


# ---------------------------------------------------------------------------
# Mechanism 3: PreMortemAntibodyLedger (DARWIN-THYMUS Negative-Space Memory)
# Solving PreMortem (arXiv:2612.21234) + Thanks for Failing (arXiv:2612.21487)
# ---------------------------------------------------------------------------


@dataclass
class FailureAntibody:
    """Typed structural-epitope negative constraint minted from a failed run."""

    antibody_id: str
    failure_type: str
    epitope: tuple[str, ...]
    signature_tokens: tuple[str, ...]
    feature_vector: dict[str, float]
    severity: float
    observed_payoff: float
    rationale: str
    p_value: float = 0.01
    q_value: float = 0.01
    active: bool = True
    hit_count: int = 0
    canary_trials: int = 0
    canary_false_blocks: int = 0


@dataclass
class PreMortemScore:
    """Pre-execution immune log-odds and antibody repulsion gate decision."""

    candidate_id: str
    predicted_payoff: float
    p_clean: float
    immune_log_odds: float
    max_antibody_penalty: float
    premortem_risk: float
    kl_divergence_from_freehand: float
    nearest_antibody_id: str | None
    nearest_antibody_similarity: float
    repulsion_distance: float
    epitope_matched: bool
    canary_probe_triggered: bool
    decision: str  # "EVALUATE" | "EVALUATE_CANARY" | "PRUNED_ANTIBODY" | "PRUNED_PREMORTEM"
    reason: str


@dataclass
class _EvaluatedOutcome:
    epitope: tuple[str, ...]
    signature_tokens: tuple[str, ...]
    feature_vector: dict[str, float]
    payoff: float
    succeeded: bool


class PreMortemAntibodyLedger:
    """DARWIN-THYMUS negative-space antibody memory + immune log-odds pruner.

    Key mathematical properties:
      1. Structural Epitope Isolation (`D_KL = 0`): When `epitope` (`k_struct`)
         is provided, antibodies are indexed by exact execution-surface tuple.
         An unseen task with a non-matching structural epitope has empty match
         set `M(x) = empty`, yielding `max_antibody_penalty = 0.0` and exact
         `D_KL(pi_Thymus(. | u) || pi_Freehand(. | u)) == 0.0`.
      2. Action-Level FLEx x PreMortem Immune Log-Odds:
           S_immune(x) = logit(p_clean(x))
                         - lambda * max_{a_i in M(x)} [ (1 - q_i) * logit(p_anti(x | a_i)) ]
         where `(1 - q_i)` is antibody `a_i`'s BH-FDR confidence weight.
      3. Autoimmune Freeze Protection:
         A configurable exploratory canary probe (`canary_probe_rate = 0.05`)
         and rolling `revalidate_antibodies_bh_fdr(alpha=0.05)` auto-retire
         stale antibodies when regimes or APIs shift so false blocks never
         permanently freeze learning.
    """

    def __init__(
        self,
        *,
        repulsion_threshold: float = 0.72,
        risk_cutoff: float = 0.65,
        min_predicted_payoff: float = -0.02,
        immune_lambda: float = 1.0,
        immune_log_odds_cutoff: float = -0.35,
        canary_probe_rate: float = 0.05,
        bucket_width: float = 0.25,
    ) -> None:
        self.repulsion_threshold = float(repulsion_threshold)
        self.risk_cutoff = float(risk_cutoff)
        self.min_predicted_payoff = float(min_predicted_payoff)
        self.immune_lambda = max(0.0, float(immune_lambda))
        self.immune_log_odds_cutoff = float(immune_log_odds_cutoff)
        self.canary_probe_rate = max(0.0, min(0.5, float(canary_probe_rate)))
        self.bucket_width = float(bucket_width)

        self.antibodies: list[FailureAntibody] = []
        self._outcomes: list[_EvaluatedOutcome] = []
        self.total_proposed: int = 0
        self.total_evaluated: int = 0
        self.total_canary_probes: int = 0
        self.total_pruned_antibody: int = 0
        self.total_pruned_premortem: int = 0
        self.total_antibodies_retired: int = 0

    @staticmethod
    def _blended_similarity(
        tok_a: tuple[str, ...],
        vec_a: Mapping[str, float],
        tok_b: tuple[str, ...],
        vec_b: Mapping[str, float],
    ) -> float:
        jac = jaccard_similarity(tok_a, tok_b)
        if vec_a and vec_b:
            cos = max(0.0, cosine_similarity(vec_a, vec_b))
            keys = sorted(set(vec_a.keys()) | set(vec_b.keys()))
            sq_dist = sum(
                (float(vec_a.get(k, 0.0)) - float(vec_b.get(k, 0.0))) ** 2 for k in keys
            )
            l2_sim = math.exp(-sq_dist / max(1.0, float(len(keys)) * 0.5))
            return 0.40 * jac + 0.30 * cos + 0.30 * l2_sim
        return jac

    def register_antibody(
        self,
        params: Mapping[str, float],
        *,
        failure_type: str,
        observed_payoff: float,
        rationale: str,
        epitope: Sequence[str] | str | None = None,
        tags: Sequence[str] = (),
        mutation_op: str = "mutate",
        severity: float = 0.85,
        p_value: float = 0.01,
    ) -> FailureAntibody:
        """Mint a new typed negative-constraint antibody and refresh BH-FDR q-values."""
        ep = canonical_epitope(epitope)
        tokens, vector = extract_mutation_signature(
            params, tags=tags, mutation_op=mutation_op, bucket_width=self.bucket_width
        )
        sev = max(0.1, min(1.0, float(severity)))
        pv = max(1e-6, min(1.0, float(p_value)))
        ep_key = "/".join(ep)
        tok_key = "|".join(tokens)
        ab_id = f"ab-{_short_hash(f'{failure_type}|{ep_key}|{tok_key}|{len(self.antibodies)}')}"
        antibody = FailureAntibody(
            antibody_id=ab_id,
            failure_type=sanitize_text(failure_type),
            epitope=ep,
            signature_tokens=tokens,
            feature_vector=vector,
            severity=round(sev, 4),
            observed_payoff=round(float(observed_payoff), 6),
            rationale=sanitize_text(rationale),
            p_value=round(pv, 6),
            q_value=round(pv, 6),
            active=True,
        )
        self.antibodies.append(antibody)
        self._outcomes.append(
            _EvaluatedOutcome(
                epitope=ep,
                signature_tokens=tokens,
                feature_vector=vector,
                payoff=float(observed_payoff),
                succeeded=False,
            )
        )
        self._refresh_fdr_qvalues()
        return antibody

    def _refresh_fdr_qvalues(self, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
        """Recompute exact BH-FDR q-values across all active antibodies."""
        active = [ab for ab in self.antibodies if ab.active]
        if not active:
            return {}
        fdr = benjamini_hochberg_fdr([(ab.antibody_id, ab.p_value) for ab in active], alpha=alpha)
        for ab in active:
            ab.q_value = round(float(fdr[ab.antibody_id]["q_value"]), 6)
        return fdr

    def record_canary_outcome(
        self,
        antibody_id: str,
        *,
        still_failing: bool,
    ) -> FailureAntibody | None:
        """Update an antibody's empirical p-value from an exploratory canary probe.

        If a canary probe succeeds (`still_failing=False`), the antibody caused
        a false block under a drifted regime/API, raising its empirical p-value
        so rolling BH-FDR re-validation can retire it safely.
        """
        for ab in self.antibodies:
            if ab.antibody_id == antibody_id:
                ab.canary_trials += 1
                if not still_failing:
                    ab.canary_false_blocks += 1
                # Beta-smoothed empirical false-alarm p-value
                # 0 false blocks keeps p_value <= 0.01; repeated false blocks raise p_value rapidly.
                ab.p_value = round(
                    min(1.0, (ab.canary_false_blocks + 0.02) / float(ab.canary_trials + 1.0)),
                    6,
                )
                return ab
        return None

    def revalidate_antibodies_bh_fdr(self, *, alpha: float = 0.05) -> list[str]:
        """Autoimmune Freeze Protection: retire stale antibodies failing BH-FDR."""
        fdr = self._refresh_fdr_qvalues(alpha=alpha)
        retired: list[str] = []
        for ab in self.antibodies:
            if ab.active and ab.antibody_id in fdr and not fdr[ab.antibody_id]["passed"]:
                ab.active = False
                retired.append(ab.antibody_id)
                self.total_antibodies_retired += 1
        return retired

    def trigger_regime_reset(self, epitope_prefix: Sequence[str] | str) -> list[str]:
        """Phase 2B regime reset: retire all active antibodies matching a drifted regime prefix."""
        prefix = canonical_epitope(epitope_prefix)
        if not prefix:
            return []
        retired: list[str] = []
        for ab in self.antibodies:
            if ab.active and len(ab.epitope) >= len(prefix) and ab.epitope[: len(prefix)] == prefix:
                ab.active = False
                retired.append(ab.antibody_id)
                self.total_antibodies_retired += 1
        return retired

    def record_success(
        self,
        params: Mapping[str, float],
        *,
        observed_payoff: float,
        epitope: Sequence[str] | str | None = None,
        tags: Sequence[str] = (),
        mutation_op: str = "mutate",
    ) -> None:
        """Record a verified positive outcome to sharpen pre-execution payoff estimation."""
        ep = canonical_epitope(epitope)
        tokens, vector = extract_mutation_signature(
            params, tags=tags, mutation_op=mutation_op, bucket_width=self.bucket_width
        )
        self._outcomes.append(
            _EvaluatedOutcome(
                epitope=ep,
                signature_tokens=tokens,
                feature_vector=vector,
                payoff=float(observed_payoff),
                succeeded=True,
            )
        )

    def compute_immune_log_odds(
        self,
        p_clean: float,
        antibody_matches: Sequence[tuple[FailureAntibody, float]],
    ) -> tuple[float, float]:
        """Exact closed-API FLEx x PreMortem immune log-odds equation:

            S_immune(x) = logit(p_clean(x))
                          - lambda * max_{a_i in M(x)} [ (1 - q_i) * logit(p_anti(x | a_i)) ]

        Returns `(s_immune, max_penalty)`. When `antibody_matches` is empty,
        `max_penalty == 0.0` and `s_immune == logit(p_clean)` identically.
        """
        base_logit = logit(p_clean)
        if not antibody_matches:
            return base_logit, 0.0

        max_penalty = 0.0
        for ab, sim in antibody_matches:
            confidence = max(0.0, min(1.0, 1.0 - float(ab.q_value)))
            # Conditional failure odds p_anti(x | a_i) scaled by similarity * severity in (0.5, 0.995)
            p_anti = max(0.501, min(0.995, 0.5 + 0.49 * max(0.0, min(1.0, sim * ab.severity))))
            penalty = self.immune_lambda * confidence * max(0.0, logit(p_anti))
            if penalty > max_penalty:
                max_penalty = penalty

        return base_logit - max_penalty, max_penalty

    def score_candidate(
        self,
        candidate_id: str,
        params: Mapping[str, float],
        *,
        epitope: Sequence[str] | str | None = None,
        tags: Sequence[str] = (),
        mutation_op: str = "mutate",
        p_clean_prior: float | None = None,
        allow_canary: bool = True,
        record_counters: bool = True,
    ) -> PreMortemScore:
        """Score a candidate mutation BEFORE running expensive evaluation."""
        ep = canonical_epitope(epitope)
        tokens, vector = extract_mutation_signature(
            params, tags=tags, mutation_op=mutation_op, bucket_width=self.bucket_width
        )
        if record_counters:
            self.total_proposed += 1

        # Filter active antibodies by structural epitope isolation when epitope is supplied
        active_antibodies = [ab for ab in self.antibodies if ab.active]
        if ep:
            eligible_antibodies = [ab for ab in active_antibodies if ab.epitope == ep]
            eligible_outcomes = [out for out in self._outcomes if out.epitope == ep]
        else:
            eligible_antibodies = active_antibodies
            eligible_outcomes = self._outcomes

        nearest_ab: FailureAntibody | None = None
        nearest_sim = 0.0
        weighted_ab_pressure = 0.0
        matching_set: list[tuple[FailureAntibody, float]] = []

        for ab in eligible_antibodies:
            sim = self._blended_similarity(tokens, vector, ab.signature_tokens, ab.feature_vector)
            pressure = sim * ab.severity
            if pressure > weighted_ab_pressure:
                weighted_ab_pressure = pressure
            if sim > nearest_sim:
                nearest_sim = sim
                nearest_ab = ab
            # Enter M(x) if same structural epitope and meaningful similarity, or above match floor
            if sim >= 0.45:
                matching_set.append((ab, sim))

        # Exact D_KL = 0 guarantee on non-matching unseen structural epitopes
        if ep and not eligible_antibodies and not eligible_outcomes:
            p_clean = 0.65 if p_clean_prior is None else max(0.01, min(0.99, float(p_clean_prior)))
            s_immune = logit(p_clean)
            if record_counters:
                self.total_evaluated += 1
            return PreMortemScore(
                candidate_id=sanitize_text(candidate_id),
                predicted_payoff=0.05,
                p_clean=round(p_clean, 6),
                immune_log_odds=round(s_immune, 6),
                max_antibody_penalty=0.0,
                premortem_risk=0.0,
                kl_divergence_from_freehand=0.0,
                nearest_antibody_id=None,
                nearest_antibody_similarity=0.0,
                repulsion_distance=1.0,
                epitope_matched=False,
                canary_probe_triggered=False,
                decision="EVALUATE",
                reason="No matching structural epitope in negative-space memory; exact D_KL = 0.0.",
            )

        # Nadaraya-Watson kernel payoff prediction over eligible evaluated outcomes
        if eligible_outcomes:
            num = 0.0
            den = 0.0
            fail_weight = 0.0
            for out in eligible_outcomes:
                sim = self._blended_similarity(tokens, vector, out.signature_tokens, out.feature_vector)
                w = math.exp(5.0 * (sim - 1.0)) if sim > 0.05 else 1e-4
                num += w * out.payoff
                den += w
                if not out.succeeded:
                    fail_weight += w
            predicted_payoff = num / den if den > 1e-12 else 0.0
            local_fail_prob = fail_weight / den if den > 1e-12 else 0.0
        else:
            predicted_payoff = 0.05
            local_fail_prob = 0.0

        # Compute clean probability and exact action-level immune log-odds S_immune(x)
        if p_clean_prior is not None:
            p_clean = max(0.01, min(0.99, float(p_clean_prior)))
        else:
            p_clean = max(0.05, min(0.95, sigmoid(0.5 + 3.0 * predicted_payoff)))

        s_immune, max_penalty = self.compute_immune_log_odds(p_clean, matching_set)
        p_thymus = sigmoid(s_immune)
        kl_div = kl_bernoulli(p_thymus, p_clean) if matching_set else 0.0

        payoff_penalty = max(0.0, min(1.0, -predicted_payoff * 2.5))
        premortem_risk = max(
            0.0,
            min(1.0, 0.55 * weighted_ab_pressure + 0.30 * local_fail_prob + 0.15 * payoff_penalty),
        )
        repulsion_distance = max(0.0, 1.0 - nearest_sim)
        epitope_matched = bool(ep and eligible_antibodies)

        would_prune_antibody = nearest_ab is not None and (
            nearest_sim >= self.repulsion_threshold
            or (matching_set and s_immune <= self.immune_log_odds_cutoff and nearest_sim >= 0.58)
        )
        would_prune_premortem = (
            len(eligible_outcomes) >= 3
            and premortem_risk >= self.risk_cutoff
            and predicted_payoff <= self.min_predicted_payoff
        )

        # Autoimmune Freeze Protection: deterministic 5% canary probe bypasses pruning
        canary_triggered = False
        if (would_prune_antibody or would_prune_premortem) and allow_canary and self.canary_probe_rate > 0.0:
            probe_roll = _deterministic_unit_hash(f"canary|{candidate_id}|{len(self.antibodies)}")
            if probe_roll < self.canary_probe_rate:
                canary_triggered = True

        if canary_triggered:
            decision = "EVALUATE_CANARY"
            reason = (
                f"Autoimmune Freeze canary probe ({self.canary_probe_rate * 100:.1f}%) "
                f"bypassed pruning to re-validate {nearest_ab.antibody_id if nearest_ab else 'basin'}."
            )
            if record_counters:
                self.total_evaluated += 1
                self.total_canary_probes += 1
        elif would_prune_antibody and nearest_ab is not None:
            decision = "PRUNED_ANTIBODY"
            reason = (
                f"Repelled by {nearest_ab.antibody_id} ({nearest_ab.failure_type}, "
                f"sim={nearest_sim:.3f}, S_immune={s_immune:+.3f}, q={nearest_ab.q_value:.3f})."
            )
            if record_counters:
                nearest_ab.hit_count += 1
                self.total_pruned_antibody += 1
        elif would_prune_premortem:
            decision = "PRUNED_PREMORTEM"
            reason = (
                f"PreMortem risk {premortem_risk:.3f} >= {self.risk_cutoff:.2f} with "
                f"predicted payoff {predicted_payoff:+.4f} and S_immune={s_immune:+.3f}."
            )
            if record_counters:
                self.total_pruned_premortem += 1
        else:
            decision = "EVALUATE"
            reason = (
                f"Cleared antibody repulsion (dist={repulsion_distance:.3f}, "
                f"S_immune={s_immune:+.3f}, risk={premortem_risk:.3f})."
            )
            if record_counters:
                self.total_evaluated += 1

        return PreMortemScore(
            candidate_id=sanitize_text(candidate_id),
            predicted_payoff=round(predicted_payoff, 6),
            p_clean=round(p_clean, 6),
            immune_log_odds=round(s_immune, 6),
            max_antibody_penalty=round(max_penalty, 6),
            premortem_risk=round(premortem_risk, 6),
            kl_divergence_from_freehand=round(kl_div, 8),
            nearest_antibody_id=nearest_ab.antibody_id if nearest_ab is not None else None,
            nearest_antibody_similarity=round(nearest_sim, 6),
            repulsion_distance=round(repulsion_distance, 6),
            epitope_matched=epitope_matched,
            canary_probe_triggered=canary_triggered,
            decision=decision,
            reason=reason,
        )

    def stats(self) -> dict[str, Any]:
        """Return eval budget savings and antibody ledger statistics."""
        total_pruned = self.total_pruned_antibody + self.total_pruned_premortem
        saved_pct = (
            (total_pruned / float(self.total_proposed)) * 100.0
            if self.total_proposed > 0
            else 0.0
        )
        return {
            "antibodies_count": len(self.antibodies),
            "active_antibodies_count": sum(1 for a in self.antibodies if a.active),
            "retired_antibodies_count": self.total_antibodies_retired,
            "total_proposed": self.total_proposed,
            "total_evaluated": self.total_evaluated,
            "total_canary_probes": self.total_canary_probes,
            "total_pruned": total_pruned,
            "total_pruned_antibody": self.total_pruned_antibody,
            "total_pruned_premortem": self.total_pruned_premortem,
            "eval_budget_saved_pct": round(saved_pct, 4),
        }


# ---------------------------------------------------------------------------
# Mechanism 4: BeliefToTradeGraphGate (strictly dryRun=True)
# Solving SwingState (arXiv:2612.17741) + Cross-Event Logical Arbitrage
# ---------------------------------------------------------------------------


@dataclass
class EventNode:
    """Linked macro or chokepoint event node with market vs calibrated odds."""

    event_id: str
    label: str
    market_prob: float
    calibrated_prob: float
    proxy_asset: str
    cluster: str
    direction: int = 1  # +1 long on YES, -1 defensive/short on YES
    factor_tags: tuple[str, ...] = ()


@dataclass
class EventEdge:
    """Directed logical implication, mutex, or Frechet conjunction constraint.

    Supported relations:
      - "IMPLIES": A => B implies coupling_strength * P(A) <= P(B).
      - "MUTEX":   A cap B = empty implies P(A) + P(B) <= 1.0.
      - "CONJUNCTION": target = source cap aux_source_id implies Frechet bounds:
                       max(0, P(A) + P(C) - 1) <= P(target) <= min(P(A), P(C)).
    """

    source_id: str
    target_id: str
    relation: str  # "IMPLIES" | "MUTEX" | "CONJUNCTION"
    coupling_strength: float = 1.0
    aux_source_id: str | None = None


@dataclass
class CoherenceViolation:
    """Detected Dutch-book logical coherence violation on market probabilities."""

    violation_type: str  # "IMPLICATION_VIOLATION" | "MUTEX_VIOLATION" | "FRECHET_UPPER_VIOLATION" | "FRECHET_LOWER_VIOLATION"
    source_id: str
    target_id: str
    market_lhs: float
    market_rhs: float
    magnitude: float
    description: str


@dataclass
class DryRunAllocationDelta:
    """Strictly dry-run Kelly-capped, crowding-quarantined allocation delta."""

    event_id: str
    proxy_asset: str
    cluster: str
    action: str  # "INCREASE_LONG" | "INCREASE_HEDGE" | "QUARANTINED_CROWDING" | "HOLD"
    market_prob: float
    calibrated_prob: float
    coherent_prob: float
    edge_prob: float
    kelly_raw: float
    delta_weight: float
    delta_usd: float
    quarantined: bool
    reason: str


@dataclass
class BeliefGraphReport:
    """Full coherence audit and strictly dryRun=True allocation report."""

    dry_run: bool
    dryRun: bool  # camelCase mirror for web/JSON API consumers
    capital_usd: float
    node_count: int
    edge_count: int
    violation_count: int
    violations: list[CoherenceViolation]
    coherent_probabilities: dict[str, float]
    total_coherence_edge_bps: float
    expected_portfolio_edge_bps: float
    crowding_r0_before: float
    crowding_r0_after: float
    gross_allocated_weight: float
    allocations: list[DryRunAllocationDelta]
    verdict: str  # "ARBITRAGE_OPPORTUNITY_DRY_RUN" | "COHERENT_DRY_RUN"
    created_at: str = ""


class BeliefToTradeGraphGate:
    """Detects cross-event logical coherence violations and sizes dry-run hedges.

    Strictly enforces `dry_run=True` (no live order execution is ever permitted).
    Enforces fractional Kelly sizing caps and R0 = 0.0 cluster/tag crowding
    quarantine across proxy assets.
    """

    def __init__(
        self,
        *,
        dry_run: bool = True,
        kelly_fraction: float = 0.25,
        max_single_weight: float = 0.20,
        max_gross_exposure: float = 0.80,
        min_edge_prob: float = 0.02,
        crowding_jaccard_cap: float = 0.40,
        violation_epsilon: float = 1e-6,
    ) -> None:
        if dry_run is not True:
            raise ValueError(
                "BeliefToTradeGraphGate is strictly dryRun=True; live execution is forbidden."
            )
        self.dry_run = True
        self.kelly_fraction = max(0.01, min(1.0, float(kelly_fraction)))
        self.max_single_weight = max(0.01, min(1.0, float(max_single_weight)))
        self.max_gross_exposure = max(0.05, min(1.0, float(max_gross_exposure)))
        self.min_edge_prob = max(0.0, float(min_edge_prob))
        self.crowding_jaccard_cap = max(0.0, min(1.0, float(crowding_jaccard_cap)))
        self.violation_epsilon = max(0.0, float(violation_epsilon))

    @staticmethod
    def _clamp_prob(p: float) -> float:
        return max(0.001, min(0.999, float(p)))

    def detect_violations(
        self,
        nodes: Mapping[str, EventNode],
        edges: Sequence[EventEdge],
        *,
        prob_override: Mapping[str, float] | None = None,
    ) -> list[CoherenceViolation]:
        """Detect implication, mutual-exclusion, and Frechet conjunction violations."""
        probs = {
            eid: self._clamp_prob(
                prob_override[eid] if prob_override and eid in prob_override else node.market_prob
            )
            for eid, node in nodes.items()
        }
        violations: list[CoherenceViolation] = []

        for edge in edges:
            if edge.source_id not in probs or edge.target_id not in probs:
                continue
            rel = edge.relation.upper().strip()
            p_src = probs[edge.source_id]
            p_tgt = probs[edge.target_id]

            if rel == "IMPLIES":
                coupling = max(0.0, min(1.0, float(edge.coupling_strength)))
                lhs = coupling * p_src
                rhs = p_tgt
                if lhs > rhs + self.violation_epsilon:
                    mag = lhs - rhs
                    violations.append(
                        CoherenceViolation(
                            violation_type="IMPLICATION_VIOLATION",
                            source_id=edge.source_id,
                            target_id=edge.target_id,
                            market_lhs=round(lhs, 6),
                            market_rhs=round(rhs, 6),
                            magnitude=round(mag, 6),
                            description=(
                                f"Implication {edge.source_id} => {edge.target_id} violated: "
                                f"{coupling:.2f}*P({edge.source_id})={lhs:.3f} > P({edge.target_id})={rhs:.3f}"
                            ),
                        )
                    )
            elif rel == "MUTEX":
                lhs = p_src + p_tgt
                if lhs > 1.0 + self.violation_epsilon:
                    mag = lhs - 1.0
                    violations.append(
                        CoherenceViolation(
                            violation_type="MUTEX_VIOLATION",
                            source_id=edge.source_id,
                            target_id=edge.target_id,
                            market_lhs=round(lhs, 6),
                            market_rhs=1.0,
                            magnitude=round(mag, 6),
                            description=(
                                f"Mutual exclusion {edge.source_id} perp {edge.target_id} violated: "
                                f"P({edge.source_id}) + P({edge.target_id}) = {lhs:.3f} > 1.000"
                            ),
                        )
                    )
            elif rel == "CONJUNCTION" and edge.aux_source_id and edge.aux_source_id in probs:
                p_aux = probs[edge.aux_source_id]
                lower = max(0.0, p_src + p_aux - 1.0)
                upper = min(p_src, p_aux)
                if p_tgt > upper + self.violation_epsilon:
                    mag = p_tgt - upper
                    violations.append(
                        CoherenceViolation(
                            violation_type="FRECHET_UPPER_VIOLATION",
                            source_id=f"{edge.source_id}&{edge.aux_source_id}",
                            target_id=edge.target_id,
                            market_lhs=round(p_tgt, 6),
                            market_rhs=round(upper, 6),
                            magnitude=round(mag, 6),
                            description=(
                                f"Frechet upper bound violated for {edge.target_id}: "
                                f"P={p_tgt:.3f} > min({p_src:.3f}, {p_aux:.3f})={upper:.3f}"
                            ),
                        )
                    )
                if p_tgt < lower - self.violation_epsilon:
                    mag = lower - p_tgt
                    violations.append(
                        CoherenceViolation(
                            violation_type="FRECHET_LOWER_VIOLATION",
                            source_id=f"{edge.source_id}&{edge.aux_source_id}",
                            target_id=edge.target_id,
                            market_lhs=round(p_tgt, 6),
                            market_rhs=round(lower, 6),
                            magnitude=round(mag, 6),
                            description=(
                                f"Frechet lower bound violated for {edge.target_id}: "
                                f"P={p_tgt:.3f} < max(0, {p_src:.3f}+{p_aux:.3f}-1)={lower:.3f}"
                            ),
                        )
                    )

        return violations

    def project_coherent_probabilities(
        self,
        nodes: Mapping[str, EventNode],
        edges: Sequence[EventEdge],
        *,
        iterations: int = 80,
    ) -> dict[str, float]:
        """Project calibrated probabilities onto the logically coherent polytope."""
        proj = {eid: self._clamp_prob(node.calibrated_prob) for eid, node in nodes.items()}

        for _ in range(max(10, int(iterations))):
            max_change = 0.0
            for edge in edges:
                if edge.source_id not in proj or edge.target_id not in proj:
                    continue
                rel = edge.relation.upper().strip()
                if rel == "IMPLIES":
                    c = max(0.0, min(1.0, float(edge.coupling_strength)))
                    pa = proj[edge.source_id]
                    pb = proj[edge.target_id]
                    if c * pa > pb:
                        gap = (c * pa - pb) / (c * c + 1.0)
                        new_pa = self._clamp_prob(pa - c * gap)
                        new_pb = self._clamp_prob(pb + gap)
                        max_change = max(max_change, abs(new_pa - pa), abs(new_pb - pb))
                        proj[edge.source_id] = new_pa
                        proj[edge.target_id] = new_pb
                elif rel == "MUTEX":
                    pa = proj[edge.source_id]
                    pb = proj[edge.target_id]
                    if pa + pb > 1.0:
                        excess = (pa + pb - 1.0) / 2.0
                        new_pa = self._clamp_prob(pa - excess)
                        new_pb = self._clamp_prob(pb - excess)
                        max_change = max(max_change, abs(new_pa - pa), abs(new_pb - pb))
                        proj[edge.source_id] = new_pa
                        proj[edge.target_id] = new_pb
                elif rel == "CONJUNCTION" and edge.aux_source_id and edge.aux_source_id in proj:
                    pa = proj[edge.source_id]
                    pc = proj[edge.aux_source_id]
                    pt = proj[edge.target_id]
                    lower = max(0.0, pa + pc - 1.0)
                    upper = min(pa, pc)
                    clamped = max(lower, min(upper, pt))
                    if abs(clamped - pt) > 1e-12:
                        max_change = max(max_change, abs(clamped - pt))
                        proj[edge.target_id] = self._clamp_prob(clamped)
            if max_change < 1e-9:
                break

        return {k: round(v, 6) for k, v in proj.items()}

    def _crowding_r0(self, active_nodes: Sequence[EventNode]) -> float:
        """Compute crowding reproduction number R0 across active positions."""
        n = len(active_nodes)
        if n <= 1:
            return 0.0
        crowded_links = 0
        for i in range(n):
            for j in range(i + 1, n):
                ni = active_nodes[i]
                nj = active_nodes[j]
                same_asset = ni.proxy_asset.upper() == nj.proxy_asset.upper()
                same_cluster = ni.cluster.upper() == nj.cluster.upper()
                tag_overlap = jaccard_similarity(ni.factor_tags, nj.factor_tags)
                if same_asset or same_cluster or tag_overlap > self.crowding_jaccard_cap:
                    crowded_links += 1
        return round((2.0 * crowded_links) / float(n), 4)

    def evaluate_graph(
        self,
        nodes: Sequence[EventNode],
        edges: Sequence[EventEdge],
        *,
        capital_usd: float = 100_000.0,
    ) -> BeliefGraphReport:
        """Audit event graph coherence and emit Kelly-capped R0=0 dryRun=True deltas."""
        node_map = {n.event_id: n for n in nodes}
        violations = self.detect_violations(node_map, edges)
        coherent_probs = self.project_coherent_probabilities(node_map, edges)

        raw_candidates: list[dict[str, Any]] = []
        for node in nodes:
            p_mkt = self._clamp_prob(node.market_prob)
            p_coh = self._clamp_prob(coherent_probs[node.event_id])
            edge_prob = p_coh - p_mkt
            abs_edge = abs(edge_prob)

            if abs_edge < self.min_edge_prob:
                raw_candidates.append(
                    {
                        "node": node,
                        "p_mkt": p_mkt,
                        "p_coh": p_coh,
                        "edge_prob": edge_prob,
                        "kelly_raw": 0.0,
                        "weight": 0.0,
                        "action": "HOLD",
                        "reason": f"Edge {edge_prob:+.3f} within deadband +/-{self.min_edge_prob:.3f}.",
                    }
                )
                continue

            if edge_prob > 0.0:
                kelly_raw = edge_prob / max(0.05, 1.0 - p_mkt)
                effective_sign = 1 if node.direction >= 0 else -1
            else:
                kelly_raw = (-edge_prob) / max(0.05, p_mkt)
                effective_sign = -1 if node.direction >= 0 else 1

            capped_w = min(self.max_single_weight, kelly_raw * self.kelly_fraction)
            action = "INCREASE_LONG" if effective_sign > 0 else "INCREASE_HEDGE"
            raw_candidates.append(
                {
                    "node": node,
                    "p_mkt": p_mkt,
                    "p_coh": p_coh,
                    "edge_prob": edge_prob,
                    "kelly_raw": kelly_raw,
                    "weight": capped_w,
                    "action": action,
                    "reason": (
                        f"Coherent belief {p_coh:.3f} vs market {p_mkt:.3f} "
                        f"(edge {edge_prob:+.3f}, qKelly={capped_w:.3f})."
                    ),
                }
            )

        active_before = [c["node"] for c in raw_candidates if c["weight"] > 0.0]
        r0_before = self._crowding_r0(active_before)

        active_indices = sorted(
            [idx for idx, c in enumerate(raw_candidates) if c["weight"] > 0.0],
            key=lambda idx: (-abs(raw_candidates[idx]["edge_prob"]), raw_candidates[idx]["node"].event_id),
        )
        accepted_nodes: list[EventNode] = []
        quarantined_indices: set[int] = set()
        quarantine_reasons: dict[int, str] = {}

        for idx in active_indices:
            cand_node: EventNode = raw_candidates[idx]["node"]
            collided_with: str | None = None
            for acc in accepted_nodes:
                same_asset = cand_node.proxy_asset.upper() == acc.proxy_asset.upper()
                same_cluster = cand_node.cluster.upper() == acc.cluster.upper()
                tag_ov = jaccard_similarity(cand_node.factor_tags, acc.factor_tags)
                if same_asset or same_cluster or tag_ov > self.crowding_jaccard_cap:
                    collided_with = f"{acc.event_id} ({acc.proxy_asset}/{acc.cluster})"
                    break
            if collided_with is not None:
                quarantined_indices.add(idx)
                quarantine_reasons[idx] = (
                    f"Quarantined for R0=0 crowding isolation against higher-edge {collided_with}."
                )
            else:
                accepted_nodes.append(cand_node)

        gross_raw = sum(
            raw_candidates[idx]["weight"]
            for idx in active_indices
            if idx not in quarantined_indices
        )
        scale = (self.max_gross_exposure / gross_raw) if gross_raw > self.max_gross_exposure else 1.0

        allocations: list[DryRunAllocationDelta] = []
        gross_final = 0.0
        expected_edge_sum = 0.0

        for idx, item in enumerate(raw_candidates):
            node = item["node"]
            if idx in quarantined_indices:
                allocations.append(
                    DryRunAllocationDelta(
                        event_id=node.event_id,
                        proxy_asset=node.proxy_asset,
                        cluster=node.cluster,
                        action="QUARANTINED_CROWDING",
                        market_prob=round(item["p_mkt"], 6),
                        calibrated_prob=round(self._clamp_prob(node.calibrated_prob), 6),
                        coherent_prob=round(item["p_coh"], 6),
                        edge_prob=round(item["edge_prob"], 6),
                        kelly_raw=round(item["kelly_raw"], 6),
                        delta_weight=0.0,
                        delta_usd=0.0,
                        quarantined=True,
                        reason=quarantine_reasons[idx],
                    )
                )
            else:
                final_w = round(item["weight"] * scale, 6)
                gross_final += final_w
                expected_edge_sum += final_w * abs(item["edge_prob"])
                allocations.append(
                    DryRunAllocationDelta(
                        event_id=node.event_id,
                        proxy_asset=node.proxy_asset,
                        cluster=node.cluster,
                        action=item["action"],
                        market_prob=round(item["p_mkt"], 6),
                        calibrated_prob=round(self._clamp_prob(node.calibrated_prob), 6),
                        coherent_prob=round(item["p_coh"], 6),
                        edge_prob=round(item["edge_prob"], 6),
                        kelly_raw=round(item["kelly_raw"], 6),
                        delta_weight=final_w,
                        delta_usd=round(final_w * float(capital_usd), 2),
                        quarantined=False,
                        reason=item["reason"],
                    )
                )

        r0_after = self._crowding_r0(accepted_nodes)
        coherence_edge_bps = round(sum(v.magnitude for v in violations) * 10_000.0, 2)
        expected_portfolio_edge_bps = round(expected_edge_sum * 10_000.0, 2)
        verdict = (
            "ARBITRAGE_OPPORTUNITY_DRY_RUN"
            if violations or expected_portfolio_edge_bps > 0.0
            else "COHERENT_DRY_RUN"
        )

        return BeliefGraphReport(
            dry_run=True,
            dryRun=True,
            capital_usd=round(float(capital_usd), 2),
            node_count=len(nodes),
            edge_count=len(edges),
            violation_count=len(violations),
            violations=violations,
            coherent_probabilities=coherent_probs,
            total_coherence_edge_bps=coherence_edge_bps,
            expected_portfolio_edge_bps=expected_portfolio_edge_bps,
            crowding_r0_before=r0_before,
            crowding_r0_after=r0_after,
            gross_allocated_weight=round(gross_final, 6),
            allocations=allocations,
            verdict=verdict,
            created_at=utc_now_iso(),
        )


# ---------------------------------------------------------------------------
# Unified Facade: BicameralImmuneEngine
# ---------------------------------------------------------------------------


@dataclass
class BicameralStepOutcome:
    """End-to-end auditable receipt for one Bicameral Freehand-Immune step."""

    candidate_id: str
    domain: str
    generation: int
    evaluated: bool
    accepted: bool
    premortem: PreMortemScore
    drift_record: DriftAuditRecord | None = None
    firewall_decision: FirewallDecision | None = None
    minted_antibody_id: str | None = None
    summary_reason: str = ""


class BicameralImmuneEngine:
    """Unified Bicameral Freehand-Immune orchestrator composing all 4 gates.

    Hemisphere 1 (Freehand Plasticity) proposes unconstrained domain-level
    policy mutations inside a minimal positive prompt budget. Hemisphere 2
    (Immune Stability & Verification / DARWIN-THYMUS) gates every proposal via:
      1. PreMortemAntibodyLedger (structural epitope + immune log-odds pruning)
      2. VerifierAuditGate (CEP-certified checks + silent-drift spec oracle)
      3. PlasticityStabilityFirewall (0% backward regression shard branching)
      4. BeliefToTradeGraphGate (dryRun=True cross-event coherence arbitrage)
    """

    def __init__(
        self,
        *,
        firewall: PlasticityStabilityFirewall | None = None,
        verifier_gate: VerifierAuditGate | None = None,
        antibody_ledger: PreMortemAntibodyLedger | None = None,
        belief_gate: BeliefToTradeGraphGate | None = None,
    ) -> None:
        self.firewall = firewall or PlasticityStabilityFirewall()
        self.verifier_gate = verifier_gate or VerifierAuditGate()
        self.antibody_ledger = antibody_ledger or PreMortemAntibodyLedger()
        self.belief_gate = belief_gate or BeliefToTradeGraphGate(dry_run=True)

    def step_candidate(
        self,
        *,
        candidate_id: str,
        domain: str,
        generation: int,
        candidate_policy: Mapping[str, float],
        candidate_impl: Any,
        domain_evaluator: Callable[[Mapping[str, float]], float],
        certified_checks: Sequence[VerifierCheck],
        invariants: Sequence[SpecInvariant],
        epitope: Sequence[str] | str | None = None,
        rule_tokens: Sequence[str] | None = None,
        tags: Sequence[str] = (),
        mutation_op: str = "freehand_mutate",
    ) -> BicameralStepOutcome:
        """Run one full bicameral verification + immune promotion cycle."""
        pm = self.antibody_ledger.score_candidate(
            candidate_id,
            candidate_policy,
            epitope=epitope,
            tags=tags,
            mutation_op=mutation_op,
        )
        if pm.decision not in ("EVALUATE", "EVALUATE_CANARY"):
            return BicameralStepOutcome(
                candidate_id=candidate_id,
                domain=domain,
                generation=generation,
                evaluated=False,
                accepted=False,
                premortem=pm,
                summary_reason=pm.reason,
            )

        # Evaluate certified verifier checks
        failed_checks = [
            c.check_id
            for c in certified_checks
            if not self.verifier_gate._safe_predicate(c.predicate, candidate_impl)
        ]
        if failed_checks:
            if pm.canary_probe_triggered and pm.nearest_antibody_id:
                self.antibody_ledger.record_canary_outcome(pm.nearest_antibody_id, still_failing=True)
            ab = self.antibody_ledger.register_antibody(
                candidate_policy,
                failure_type="VERIFIER_CHECK_FAILED",
                observed_payoff=-0.35,
                rationale=f"Failed certified checks: {', '.join(failed_checks)}",
                epitope=epitope,
                tags=tags,
                mutation_op=mutation_op,
                severity=0.90,
            )
            return BicameralStepOutcome(
                candidate_id=candidate_id,
                domain=domain,
                generation=generation,
                evaluated=True,
                accepted=False,
                premortem=pm,
                minted_antibody_id=ab.antibody_id,
                summary_reason=f"Rejected by certified checks ({', '.join(failed_checks)}); antibody minted.",
            )

        # Independent spec-oracle silent drift audit
        drift = self.verifier_gate.audit_generation_drift(
            generation=generation,
            candidate_id=candidate_id,
            candidate_impl=candidate_impl,
            invariants=invariants,
        )
        if drift.drift_detected:
            if pm.canary_probe_triggered and pm.nearest_antibody_id:
                self.antibody_ledger.record_canary_outcome(pm.nearest_antibody_id, still_failing=True)
            ab = self.antibody_ledger.register_antibody(
                candidate_policy,
                failure_type="SILENT_DRIFT",
                observed_payoff=-0.45,
                rationale=f"Breached spec invariants: {', '.join(drift.breached_invariants)}",
                epitope=epitope,
                tags=tags,
                mutation_op=mutation_op,
                severity=0.95,
            )
            return BicameralStepOutcome(
                candidate_id=candidate_id,
                domain=domain,
                generation=generation,
                evaluated=True,
                accepted=False,
                premortem=pm,
                drift_record=drift,
                minted_antibody_id=ab.antibody_id,
                summary_reason=f"Silent drift intercepted ({', '.join(drift.breached_invariants)}); antibody minted.",
            )

        # Promote or branch through Plasticity-Stability Firewall
        fw = self.firewall.propose_update(
            domain=domain,
            candidate_policy=candidate_policy,
            domain_evaluator=domain_evaluator,
            rule_tokens=rule_tokens,
        )
        if fw.action == "REJECTED_NO_GAIN":
            if pm.canary_probe_triggered and pm.nearest_antibody_id:
                self.antibody_ledger.record_canary_outcome(pm.nearest_antibody_id, still_failing=True)
            ab = self.antibody_ledger.register_antibody(
                candidate_policy,
                failure_type="DEAD_BASIN",
                observed_payoff=min(-0.10, fw.plasticity_delta),
                rationale="Candidate yielded no plasticity gain over pinned shard.",
                epitope=epitope,
                tags=tags,
                mutation_op=mutation_op,
                severity=0.80,
            )
            return BicameralStepOutcome(
                candidate_id=candidate_id,
                domain=domain,
                generation=generation,
                evaluated=True,
                accepted=False,
                premortem=pm,
                drift_record=drift,
                firewall_decision=fw,
                minted_antibody_id=ab.antibody_id,
                summary_reason="Rejected for zero plasticity gain; antibody minted.",
            )

        if pm.canary_probe_triggered and pm.nearest_antibody_id:
            self.antibody_ledger.record_canary_outcome(pm.nearest_antibody_id, still_failing=False)
            self.antibody_ledger.revalidate_antibodies_bh_fdr(alpha=0.05)

        self.antibody_ledger.record_success(
            candidate_policy,
            observed_payoff=max(0.05, fw.plasticity_delta),
            epitope=epitope,
            tags=tags,
            mutation_op=mutation_op,
        )
        return BicameralStepOutcome(
            candidate_id=candidate_id,
            domain=domain,
            generation=generation,
            evaluated=True,
            accepted=True,
            premortem=pm,
            drift_record=drift,
            firewall_decision=fw,
            summary_reason=f"Accepted via {fw.action} (score={fw.plasticity_score:.4f}).",
        )

    def snapshot(self) -> dict[str, Any]:
        """Serialize full engine state for telemetry and reproducibility."""
        return to_dict(
            {
                "firewall": self.firewall.summary(),
                "antibody_ledger": self.antibody_ledger.stats(),
                "drift_checks_run": len(self.verifier_gate.drift_history),
                "drift_intercepted_count": sum(
                    1 for d in self.verifier_gate.drift_history if d.drift_detected
                ),
            }
        )
