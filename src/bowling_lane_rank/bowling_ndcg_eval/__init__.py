"""Offline bowling ranking evaluation with empty-relevant-set safety and diversity entropy."""

from .contracts import EvaluationBenchmarkReport, QueryEvaluationSlice
from .service import evaluate_ranking_benchmark, evaluate_single_query

__all__ = [
    "EvaluationBenchmarkReport",
    "QueryEvaluationSlice",
    "evaluate_ranking_benchmark",
    "evaluate_single_query",
]
