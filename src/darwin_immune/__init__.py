"""Darwin-Immune Evolutionary Compiler: domain-agnostic 3D NSGA-II + immune gates."""

from __future__ import annotations

from .core import (
    CandidateGenome,
    DomainAdapter,
    EvaluatedCandidate,
    EvolutionResult,
    GenerationPoint,
    ObjectiveSpec,
    assign_crowding_distance,
    compute_hypervolume_3d,
    evolve_domain,
    fast_non_dominated_sort,
    score_center_population,
    serialize_candidate,
)
from .immune import (
    ColosseumResult,
    DeadSalmonResult,
    RedTeamAttack,
    RedTeamReport,
    audit_colosseum_notes,
    benjamini_hochberg_fdr,
    dead_salmon_null_gate,
    sanitize_text,
    score_center_map,
    sign_flip_permutation_pvalue,
    to_dict,
    utc_now_iso,
)

__version__ = "0.1.0"

__all__ = [
    "CandidateGenome",
    "ColosseumResult",
    "DeadSalmonResult",
    "DomainAdapter",
    "EvaluatedCandidate",
    "EvolutionResult",
    "GenerationPoint",
    "ObjectiveSpec",
    "RedTeamAttack",
    "RedTeamReport",
    "__version__",
    "assign_crowding_distance",
    "audit_colosseum_notes",
    "benjamini_hochberg_fdr",
    "compute_hypervolume_3d",
    "dead_salmon_null_gate",
    "evolve_domain",
    "fast_non_dominated_sort",
    "sanitize_text",
    "score_center_map",
    "score_center_population",
    "serialize_candidate",
    "sign_flip_permutation_pvalue",
    "to_dict",
    "utc_now_iso",
]
