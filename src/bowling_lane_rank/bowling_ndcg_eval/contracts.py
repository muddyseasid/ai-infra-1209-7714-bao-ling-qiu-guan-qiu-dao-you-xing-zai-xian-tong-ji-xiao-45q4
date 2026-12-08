"""Contracts for offline NDCG@K, MRR, oil-pattern entropy, and calibration ECE metrics."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class QueryEvaluationSlice:
    """Evaluation outcome for a single query slate, including empty-relevant-set status."""

    query_id: str
    status_code: str
    ndcg_at_k: float
    mrr: float
    pattern_entropy: float
    max_consecutive_run: int
    relevant_count: int
    ranked_count: int


@dataclass(frozen=True)
class EvaluationBenchmarkReport:
    """Aggregated macro/micro benchmark metrics with explicit empty-relevant bucket counts."""

    total_queries: int
    valid_queries: int
    empty_relevant_queries: int
    empty_ranked_queries: int
    macro_ndcg: float
    macro_mrr: float
    mean_pattern_entropy: float
    ece_calibration: float
    slices: tuple[QueryEvaluationSlice, ...] = field(default_factory=tuple)
