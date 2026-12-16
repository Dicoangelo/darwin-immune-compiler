"""Domain-agnostic 3D NSGA-II Darwin-Immune evolutionary engine.

Pure Python stdlib (zero external dependencies), deterministic, zero em dashes.
Any optimization domain (AI agent harnesses, quantitative factor portfolios,
scientific verification pipelines, compliance rulesets) plugs into this engine
by implementing the `DomainAdapter` Protocol.

Objectives optimized simultaneously (3D Pareto):
  1. Minimize `cost` (e.g., context tokens, drawdown/turnover risk)
  2. Maximize `quality` (e.g., signal density, out-of-sample Sharpe ratio)
  3. Minimize `contagion` (e.g., Mind-Virus R0, factor crowding R0)
Subject to hard domain invariant preservation (`invariant_score >= 1.0`).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from .immune import RedTeamReport, to_dict, utc_now_iso

BOUNDARY_CROWDING_CAP = 10.0


@dataclass
class ObjectiveSpec:
    cost_label: str
    quality_label: str
    contagion_label: str
    invariant_label: str


@dataclass
class CandidateGenome:
    genome_id: str
    generation: int
    genes: dict[str, Any]
    parent_ids: list[str] = field(default_factory=list)
    mutation_op: str = "init"


@dataclass
class EvaluatedCandidate:
    genome: CandidateGenome
    cost: float
    quality: float
    contagion: float
    invariant_score: float
    pareto_rank: int = 0
    crowding_distance: float = 0.0
    centered_fitness: float = 0.0
    immune_certified: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationPoint:
    generation: int
    hypervolume: float
    random_null_hypervolume: float
    front_size: int
    best_cost: float
    best_quality: float
    min_contagion: float


@dataclass
class EvolutionResult:
    run_id: str
    domain: str
    domain_title: str
    objective_spec: ObjectiveSpec
    seed: int
    generations: int
    population_size: int
    baseline: dict[str, Any]
    initial_hypervolume: float
    final_hypervolume: float
    hypervolume_gain_pct: float
    random_null_final_hypervolume: float
    beats_random_search: bool
    pareto_front: list[dict[str, Any]]
    champion_balanced: dict[str, Any]
    champion_ultra_lean: dict[str, Any]
    champion_zero_contagion: dict[str, Any]
    history: list[GenerationPoint]
    created_at: str = ""


@runtime_checkable
class DomainAdapter(Protocol):
    """Protocol implemented by any pluggable Darwin-Immune optimization domain."""

    domain_id: str
    domain_title: str
    objective_spec: ObjectiveSpec

    def baseline_genes(self) -> dict[str, Any]: ...

    def random_genes(self, rng: random.Random) -> dict[str, Any]: ...

    def mutate_genes(
        self, genes: dict[str, Any], rng: random.Random
    ) -> tuple[dict[str, Any], str]: ...

    def crossover_genes(
        self, a: dict[str, Any], b: dict[str, Any], rng: random.Random
    ) -> dict[str, Any]: ...

    def evaluate(self, genome: CandidateGenome) -> EvaluatedCandidate: ...

    def run_red_team(self) -> RedTeamReport: ...


@dataclass
class _NormFrame:
    cost_lo: float
    cost_hi: float
    quality_lo: float
    quality_hi: float
    contagion_hi: float
    has_contagion: bool


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _genes_fingerprint(genes: dict[str, Any]) -> str:
    return json.dumps(genes, sort_keys=True, default=str)


def _make_genome_id(generation: int, fingerprint: str, nonce: int) -> str:
    digest = hashlib.sha1(f"g{generation}:{fingerprint}:{nonce}".encode("utf-8")).hexdigest()[:8]
    return f"gen{generation:02d}-{digest}"


def _build_norm_frame(
    baseline: EvaluatedCandidate,
    initial_pool: list[EvaluatedCandidate],
) -> _NormFrame:
    """Fix 3D normalization bounds once from Baseline + Gen-0 for monotonic HV_g."""
    all_init = [baseline] + initial_pool
    costs = [float(c.cost) for c in all_init]
    qualities = [float(c.quality) for c in all_init]
    contagions = [float(c.contagion) for c in all_init]

    cost_lo = min(0.0, min(costs))
    cost_hi = max(costs) * 1.12
    if cost_hi <= cost_lo + 1e-9:
        cost_hi = cost_lo + 1.0

    quality_lo = min(0.0, min(qualities))
    quality_max_obs = max(qualities)
    q_span = max(quality_max_obs - quality_lo, abs(baseline.quality), 1.0)
    quality_hi = quality_max_obs + 1.5 * q_span
    if quality_hi <= quality_lo + 1e-9:
        quality_hi = quality_lo + 1.0

    max_contagion = max(contagions)
    has_contagion = max_contagion > 1e-9
    contagion_hi = (max_contagion * 1.15) if has_contagion else 1.0

    return _NormFrame(
        cost_lo=cost_lo,
        cost_hi=cost_hi,
        quality_lo=quality_lo,
        quality_hi=quality_hi,
        contagion_hi=contagion_hi,
        has_contagion=has_contagion,
    )


def _normalize_candidate(
    cand: EvaluatedCandidate,
    frame: _NormFrame,
) -> tuple[float, float, float]:
    """Map an EvaluatedCandidate to normalized (norm_cost, norm_quality, norm_contagion).

    Invariant-violating candidates (`invariant_score < 1.0`) collapse to the dominated
    reference point `(1.0, 0.0, 1.0)` so they earn zero hypervolume.
    """
    if float(cand.invariant_score) < 1.0 - 1e-9:
        return (1.0, 0.0, 1.0)

    nc = _clamp((float(cand.cost) - frame.cost_lo) / (frame.cost_hi - frame.cost_lo), 0.0, 1.0)
    nq = _clamp(
        (float(cand.quality) - frame.quality_lo) / (frame.quality_hi - frame.quality_lo),
        0.0,
        1.0,
    )
    nr = (
        _clamp(float(cand.contagion) / frame.contagion_hi, 0.0, 1.0)
        if frame.has_contagion
        else 0.0
    )
    return (nc, nq, nr)


def _raw_utility(cand: EvaluatedCandidate, frame: _NormFrame) -> float:
    nc, nq, nr = _normalize_candidate(cand, frame)
    a = 1.0 - nc
    b = nq
    c = 1.0 - nr
    inv_penalty = 2.0 * max(0.0, 1.0 - float(cand.invariant_score))
    return (0.35 * a + 0.40 * b + 0.25 * c) - inv_penalty


def compute_hypervolume_3d(points: list[tuple[float, float, float]]) -> float:
    """Compute EXACT 3D Normalized Hypervolume in [0, 1] via 2D-slice sweep over sorted Z.

    Each input point `(norm_cost, norm_quality, norm_contagion)` is evaluated against
    reference point `(1.0, 0.0, 1.0)`:
      - `a = clamp(1.0 - norm_cost, 0.0, 1.0)` (maximize)
      - `b = clamp(norm_quality, 0.0, 1.0)` (maximize)
      - `c = clamp(1.0 - norm_contagion, 0.0, 1.0)` (maximize)
    """
    boxes: list[tuple[float, float, float]] = []
    for nc, nq, nr in points:
        a = _clamp(1.0 - float(nc), 0.0, 1.0)
        b = _clamp(float(nq), 0.0, 1.0)
        c = _clamp(1.0 - float(nr), 0.0, 1.0)
        if a > 0.0 and b > 0.0 and c > 0.0:
            boxes.append((a, b, c))

    if not boxes:
        return 0.0

    boxes.sort(key=lambda item: (-item[2], -item[0], -item[1]))
    total_volume = 0.0
    active_ab: list[tuple[float, float]] = []

    idx = 0
    n = len(boxes)
    while idx < n:
        z_hi = boxes[idx][2]
        while idx < n and abs(boxes[idx][2] - z_hi) <= 1e-12:
            active_ab.append((boxes[idx][0], boxes[idx][1]))
            idx += 1
        z_lo = boxes[idx][2] if idx < n else 0.0
        dz = z_hi - z_lo
        if dz <= 0.0:
            continue

        active_ab.sort(key=lambda pair: (-pair[0], -pair[1]))
        area_2d = 0.0
        max_b = 0.0
        for a_val, b_val in active_ab:
            if b_val > max_b:
                area_2d += a_val * (b_val - max_b)
                max_b = b_val
        total_volume += area_2d * dz

    return round(_clamp(total_volume, 0.0, 1.0), 6)


def _dominates(a: EvaluatedCandidate, b: EvaluatedCandidate) -> bool:
    """Return True if candidate `a` Pareto-dominates `b` (min cost, max quality, min contagion)."""
    if a.invariant_score > b.invariant_score + 1e-9:
        return True
    if b.invariant_score > a.invariant_score + 1e-9:
        return False

    no_worse = (
        a.cost <= b.cost + 1e-9
        and a.quality >= b.quality - 1e-9
        and a.contagion <= b.contagion + 1e-9
    )
    strictly_better = (
        a.cost < b.cost - 1e-9
        or a.quality > b.quality + 1e-9
        or a.contagion < b.contagion - 1e-9
    )
    return no_worse and strictly_better


def fast_non_dominated_sort(population: list[EvaluatedCandidate]) -> list[list[int]]:
    """NSGA-II fast non-dominated sorting into Pareto fronts F_0, F_1, ..."""
    n = len(population)
    if n == 0:
        return []

    domination_counts = [0] * n
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(population[p], population[q]):
                dominated_sets[p].append(q)
            elif _dominates(population[q], population[p]):
                domination_counts[p] += 1
        if domination_counts[p] == 0:
            population[p].pareto_rank = 0
            fronts[0].append(p)

    rank = 0
    while rank < len(fronts) and fronts[rank]:
        next_front: list[int] = []
        for p in fronts[rank]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    population[q].pareto_rank = rank + 1
                    next_front.append(q)
        rank += 1
        if next_front:
            fronts.append(next_front)

    return [front for front in fronts if front]


def assign_crowding_distance(
    front: list[int],
    population: list[EvaluatedCandidate],
) -> dict[int, float]:
    """Compute finite-capped 3D NSGA-II crowding distance across a Pareto front."""
    size = len(front)
    if size == 0:
        return {}
    if size <= 2:
        distances = {idx: BOUNDARY_CROWDING_CAP for idx in front}
        for idx in front:
            population[idx].crowding_distance = BOUNDARY_CROWDING_CAP
        return distances

    distances = {idx: 0.0 for idx in front}
    objectives = (
        lambda c: float(c.cost),
        lambda c: -float(c.quality),
        lambda c: float(c.contagion),
    )
    for getter in objectives:
        ordered = sorted(front, key=lambda idx: getter(population[idx]))
        distances[ordered[0]] = BOUNDARY_CROWDING_CAP
        distances[ordered[-1]] = BOUNDARY_CROWDING_CAP
        lo = getter(population[ordered[0]])
        hi = getter(population[ordered[-1]])
        span = hi - lo
        if span <= 1e-12:
            continue
        for pos in range(1, size - 1):
            idx = ordered[pos]
            if distances[idx] >= BOUNDARY_CROWDING_CAP:
                continue
            prev_val = getter(population[ordered[pos - 1]])
            next_val = getter(population[ordered[pos + 1]])
            distances[idx] += (next_val - prev_val) / span

    for idx, dist in distances.items():
        population[idx].crowding_distance = round(min(BOUNDARY_CROWDING_CAP, dist), 4)
    return distances


def score_center_population(
    population: list[EvaluatedCandidate],
    raw_utilities: list[float] | None = None,
) -> None:
    """Apply arXiv:2609.20807 Score Centering across a batch of EvaluatedCandidates."""
    if not population:
        return
    if raw_utilities is None:
        # Fallback normalized scalar proxy when called directly in standalone tests.
        costs = [float(c.cost) for c in population]
        quals = [float(c.quality) for c in population]
        conts = [float(c.contagion) for c in population]
        c_span = max(max(costs) - min(costs), 1e-9)
        q_span = max(max(quals) - min(quals), 1e-9)
        r_span = max(max(conts) - min(conts), 1e-9)
        c_max, q_min, r_max = max(costs), min(quals), max(conts)
        utilities = [
            0.35 * ((c_max - float(c.cost)) / c_span)
            + 0.40 * ((float(c.quality) - q_min) / q_span)
            + 0.25 * ((r_max - float(c.contagion)) / r_span)
            - 2.0 * max(0.0, 1.0 - float(c.invariant_score))
            for c in population
        ]
    else:
        utilities = [float(u) for u in raw_utilities]

    mean_u = sum(utilities) / float(len(utilities))
    var_u = sum((u - mean_u) ** 2 for u in utilities) / float(len(utilities))
    std_u = math.sqrt(var_u)
    denom = std_u if std_u > 1e-9 else 1.0
    for cand, u in zip(population, utilities):
        cand.centered_fitness = round((u - mean_u) / denom, 4)


def _tournament_select(
    population: list[EvaluatedCandidate],
    rng: random.Random,
) -> EvaluatedCandidate:
    """Score-Centered NSGA-II binary tournament selection."""
    a = population[rng.randrange(len(population))]
    b = population[rng.randrange(len(population))]
    if a.pareto_rank != b.pareto_rank:
        return a if a.pareto_rank < b.pareto_rank else b
    if abs(a.crowding_distance - b.crowding_distance) > 1e-6:
        return a if a.crowding_distance > b.crowding_distance else b
    return a if a.centered_fitness >= b.centered_fitness else b


def _update_archive(
    archive: list[EvaluatedCandidate],
    candidates: list[EvaluatedCandidate],
    frame: _NormFrame,
) -> list[EvaluatedCandidate]:
    """Maintain exact non-dominated archive deduplicated by objective tuple."""
    combined = list(archive) + list(candidates)
    if not combined:
        return []

    by_obj: dict[tuple[float, float, float, float], EvaluatedCandidate] = {}
    for cand in combined:
        key = (
            round(float(cand.cost), 4),
            round(float(cand.quality), 4),
            round(float(cand.contagion), 4),
            round(float(cand.invariant_score), 4),
        )
        if key not in by_obj:
            by_obj[key] = cand

    unique = list(by_obj.values())
    fronts = fast_non_dominated_sort(unique)
    if not fronts:
        return []

    front0_idx = fronts[0]
    assign_crowding_distance(front0_idx, unique)
    front0 = [unique[i] for i in front0_idx]
    score_center_population(front0, [_raw_utility(c, frame) for c in front0])
    front0.sort(
        key=lambda c: (
            c.cost,
            -c.quality,
            c.contagion,
            c.genome.genome_id,
        )
    )
    return front0


def serialize_candidate(
    cand: EvaluatedCandidate,
    *,
    role: str = "pareto_member",
) -> dict[str, Any]:
    """Serialize an EvaluatedCandidate into a flat JSON-safe dictionary."""
    return {
        "genome_id": cand.genome.genome_id,
        "generation": int(cand.genome.generation),
        "genes": to_dict(cand.genome.genes),
        "parent_ids": list(cand.genome.parent_ids),
        "mutation_op": str(cand.genome.mutation_op),
        "cost": round(float(cand.cost), 4),
        "quality": round(float(cand.quality), 4),
        "contagion": round(float(cand.contagion), 4),
        "invariant_score": round(float(cand.invariant_score), 4),
        "pareto_rank": int(cand.pareto_rank),
        "crowding_distance": round(min(BOUNDARY_CROWDING_CAP, float(cand.crowding_distance)), 4),
        "centered_fitness": round(float(cand.centered_fitness), 4),
        "immune_certified": bool(cand.immune_certified),
        "metrics": to_dict(cand.metrics),
        "role": role,
    }


def _select_champions(
    archive: list[EvaluatedCandidate],
    frame: _NormFrame,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Select Balanced, Ultra-Lean, and Zero-Contagion champions from the Pareto front."""
    if not archive:
        return {}, {}, {}

    valid_pool = [c for c in archive if c.invariant_score >= 1.0 - 1e-9] or archive

    ultra_lean = min(
        valid_pool,
        key=lambda c: (c.cost, -c.quality, c.contagion, c.genome.genome_id),
    )

    zero_contagion = min(
        valid_pool,
        key=lambda c: (
            0 if c.immune_certified else 1,
            c.contagion,
            -c.quality,
            c.cost,
            c.genome.genome_id,
        ),
    )

    immune_pool = [c for c in valid_pool if c.immune_certified] or valid_pool
    balanced = max(
        immune_pool,
        key=lambda c: (_raw_utility(c, frame), c.quality, -c.cost),
    )

    return (
        serialize_candidate(balanced, role="champion_balanced"),
        serialize_candidate(ultra_lean, role="champion_ultra_lean"),
        serialize_candidate(zero_contagion, role="champion_zero_contagion"),
    )


def evolve_domain(
    adapter: DomainAdapter,
    *,
    generations: int = 25,
    population_size: int = 24,
    seed: int = 42,
) -> EvolutionResult:
    """Run multi-objective 3D NSGA-II evolution on any DomainAdapter vs equal-budget random null."""
    now = datetime.now(timezone.utc)
    run_id = f"darwin-{adapter.domain_id}-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    created_at = utc_now_iso()

    gens = max(1, int(generations))
    pop_size = max(4, int(population_size))
    rng_seed = int(seed)
    rng = random.Random(rng_seed)
    null_rng = random.Random(rng_seed + 999)
    nonce = 0

    # Evaluate Baseline reference genome.
    base_genes = adapter.baseline_genes()
    base_genome = CandidateGenome(
        genome_id=_make_genome_id(0, _genes_fingerprint(base_genes), nonce),
        generation=0,
        genes=base_genes,
        parent_ids=[],
        mutation_op="baseline",
    )
    nonce += 1
    baseline_eval = adapter.evaluate(base_genome)

    # Generation 0: NSGA-II initial population (1 baseline seed + pop_size - 1 random).
    population: list[EvaluatedCandidate] = [baseline_eval]
    for _ in range(pop_size - 1):
        g_genes = adapter.random_genes(rng)
        genome = CandidateGenome(
            genome_id=_make_genome_id(0, _genes_fingerprint(g_genes), nonce),
            generation=0,
            genes=g_genes,
            parent_ids=[],
            mutation_op="init",
        )
        nonce += 1
        population.append(adapter.evaluate(genome))

    # Generation 0: Equal-budget Random Search Null population.
    null_gen0: list[EvaluatedCandidate] = []
    for _ in range(pop_size):
        r_genes = adapter.random_genes(null_rng)
        r_genome = CandidateGenome(
            genome_id=_make_genome_id(0, _genes_fingerprint(r_genes), nonce),
            generation=0,
            genes=r_genes,
            parent_ids=[],
            mutation_op="random_null",
        )
        nonce += 1
        null_gen0.append(adapter.evaluate(r_genome))

    # Fix 3D normalization bounds once from Baseline + Gen-0 for monotonic HV_g.
    frame = _build_norm_frame(baseline_eval, population + null_gen0)

    score_center_population(population, [_raw_utility(c, frame) for c in population])
    for front in fast_non_dominated_sort(population):
        assign_crowding_distance(front, population)

    nsga_archive = _update_archive([], population, frame)
    null_archive = _update_archive([], null_gen0, frame)

    hv_0 = compute_hypervolume_3d([_normalize_candidate(c, frame) for c in nsga_archive])
    null_hv_0 = compute_hypervolume_3d([_normalize_candidate(c, frame) for c in null_archive])

    history: list[GenerationPoint] = [
        GenerationPoint(
            generation=0,
            hypervolume=hv_0,
            random_null_hypervolume=null_hv_0,
            front_size=len(nsga_archive),
            best_cost=round(min(c.cost for c in nsga_archive), 4),
            best_quality=round(max(c.quality for c in nsga_archive), 4),
            min_contagion=round(min(c.contagion for c in nsga_archive), 4),
        )
    ]

    # Generations 1..G: NSGA-II + Score-Centered Tournament Selection.
    for gen in range(1, gens + 1):
        offspring: list[EvaluatedCandidate] = []
        seen_fps = {_genes_fingerprint(c.genome.genes) for c in population}

        for _ in range(pop_size):
            child_genome: CandidateGenome | None = None
            for attempt in range(4):
                p1 = _tournament_select(population, rng)
                p2 = _tournament_select(population, rng)
                crossed = adapter.crossover_genes(p1.genome.genes, p2.genome.genes, rng)
                mutated, op_name = adapter.mutate_genes(crossed, rng)
                fp = _genes_fingerprint(mutated)
                if fp not in seen_fps or attempt == 3:
                    seen_fps.add(fp)
                    child_genome = CandidateGenome(
                        genome_id=_make_genome_id(gen, fp, nonce),
                        generation=gen,
                        genes=mutated,
                        parent_ids=[p1.genome.genome_id, p2.genome.genome_id],
                        mutation_op=f"xover+{op_name}",
                    )
                    nonce += 1
                    break
            assert child_genome is not None
            offspring.append(adapter.evaluate(child_genome))

        combined = population + offspring
        score_center_population(combined, [_raw_utility(c, frame) for c in combined])
        fronts = fast_non_dominated_sort(combined)

        next_pop: list[EvaluatedCandidate] = []
        for front in fronts:
            assign_crowding_distance(front, combined)
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(combined[i] for i in front)
            else:
                remaining = pop_size - len(next_pop)
                ordered_front = sorted(
                    front,
                    key=lambda i: (
                        -combined[i].crowding_distance,
                        -combined[i].centered_fitness,
                        combined[i].cost,
                    ),
                )
                next_pop.extend(combined[i] for i in ordered_front[:remaining])
                break

        population = next_pop
        nsga_archive = _update_archive(nsga_archive, offspring, frame)

        # Equal-budget random null batch for this generation.
        null_batch: list[EvaluatedCandidate] = []
        for _ in range(pop_size):
            r_genes = adapter.random_genes(null_rng)
            r_genome = CandidateGenome(
                genome_id=_make_genome_id(gen, _genes_fingerprint(r_genes), nonce),
                generation=gen,
                genes=r_genes,
                parent_ids=[],
                mutation_op="random_null",
            )
            nonce += 1
            null_batch.append(adapter.evaluate(r_genome))
        null_archive = _update_archive(null_archive, null_batch, frame)

        hv_g = compute_hypervolume_3d([_normalize_candidate(c, frame) for c in nsga_archive])
        null_hv_g = compute_hypervolume_3d([_normalize_candidate(c, frame) for c in null_archive])
        history.append(
            GenerationPoint(
                generation=gen,
                hypervolume=hv_g,
                random_null_hypervolume=null_hv_g,
                front_size=len(nsga_archive),
                best_cost=round(min(c.cost for c in nsga_archive), 4),
                best_quality=round(max(c.quality for c in nsga_archive), 4),
                min_contagion=round(min(c.contagion for c in nsga_archive), 4),
            )
        )

    final_hv = history[-1].hypervolume
    random_final_hv = history[-1].random_null_hypervolume
    hv_gain_pct = (
        round(((final_hv - hv_0) / hv_0) * 100.0, 2)
        if hv_0 > 0.0
        else (100.0 if final_hv > 0.0 else 0.0)
    )
    beats_random = final_hv > random_final_hv

    champion_balanced, champion_ultra_lean, champion_zero_contagion = _select_champions(
        nsga_archive, frame
    )
    pareto_front_dicts = [
        serialize_candidate(cand, role="pareto_member") for cand in nsga_archive
    ]

    return EvolutionResult(
        run_id=run_id,
        domain=adapter.domain_id,
        domain_title=adapter.domain_title,
        objective_spec=adapter.objective_spec,
        seed=rng_seed,
        generations=gens,
        population_size=pop_size,
        baseline=serialize_candidate(baseline_eval, role="baseline"),
        initial_hypervolume=hv_0,
        final_hypervolume=final_hv,
        hypervolume_gain_pct=hv_gain_pct,
        random_null_final_hypervolume=random_final_hv,
        beats_random_search=beats_random,
        pareto_front=pareto_front_dicts,
        champion_balanced=champion_balanced,
        champion_ultra_lean=champion_ultra_lean,
        champion_zero_contagion=champion_zero_contagion,
        history=history,
        created_at=created_at,
    )
