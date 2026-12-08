"""Offline NDCG@K, MRR, Shannon pattern entropy, and ECE evaluation with zero-division guards."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Mapping, Sequence

from .contracts import EvaluationBenchmarkReport, QueryEvaluationSlice


def compute_dcg(relevances: Sequence[float], k: int) -> float:
    """Compute DCG@K using standard (2^rel - 1) / log2(rank + 1) gain."""
    total = 0.0
    for idx, rel in enumerate(relevances[:k]):
        if rel > 0.0:
            total += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 2.0)
    return total


def compute_pattern_entropy(patterns: Sequence[str]) -> tuple[float, int]:
    """Compute normalized Shannon entropy in [0, 1] and longest consecutive pattern run."""
    if not patterns:
        return 0.0, 0
    counts = Counter(patterns)
    total = len(patterns)
    if len(counts) <= 1:
        entropy = 0.0
    else:
        raw_h = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values() if cnt > 0)
        entropy = raw_h / math.log2(len(counts))

    max_run = 1
    cur_run = 1
    for idx in range(1, total):
        if patterns[idx] == patterns[idx - 1]:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    return entropy, max_run


def evaluate_single_query(
    query_id: str,
    ranked_lanes: Sequence[Mapping[str, Any]],
    relevance_grades: Mapping[str, float],
    k: int = 5,
) -> QueryEvaluationSlice:
    """Evaluate one ranked query slate, safely guarding empty relevant sets and empty slates."""
    positive_grades = sorted((float(g) for g in relevance_grades.values() if float(g) > 0.0), reverse=True)
    patterns = [str(item.get("oil_pattern") or "unknown") for item in ranked_lanes[:k]]
    entropy, max_run = compute_pattern_entropy(patterns)

    if not ranked_lanes:
        return QueryEvaluationSlice(
            query_id=query_id,
            status_code="EMPTY_RANKED_SLATE",
            ndcg_at_k=0.0,
            mrr=0.0,
            pattern_entropy=0.0,
            max_consecutive_run=0,
            relevant_count=len(positive_grades),
            ranked_count=0,
        )

    if not positive_grades:
        return QueryEvaluationSlice(
            query_id=query_id,
            status_code="NO_RELEVANT_LANES",
            ndcg_at_k=0.0,
            mrr=0.0,
            pattern_entropy=entropy,
            max_consecutive_run=max_run,
            relevant_count=0,
            ranked_count=len(ranked_lanes),
        )

    ranked_rels = [max(0.0, float(relevance_grades.get(str(item.get("lane_id")), 0.0))) for item in ranked_lanes[:k]]
    dcg = compute_dcg(ranked_rels, k)
    idcg = compute_dcg(positive_grades, k)
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    mrr = 0.0
    for idx, rel in enumerate(ranked_rels, 1):
        if rel > 0.0:
            mrr = 1.0 / idx
            break

    return QueryEvaluationSlice(
        query_id=query_id,
        status_code="EVALUATED",
        ndcg_at_k=ndcg,
        mrr=mrr,
        pattern_entropy=entropy,
        max_consecutive_run=max_run,
        relevant_count=len(positive_grades),
        ranked_count=len(ranked_lanes),
    )


def compute_binned_ece(prob_label_pairs: Sequence[tuple[float, float]], num_bins: int = 5) -> float:
    """Compute Expected Calibration Error (ECE) over predicted probabilities and binary relevance labels."""
    if not prob_label_pairs:
        return 0.0
    total = len(prob_label_pairs)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        bucket = [
            (p, y)
            for p, y in prob_label_pairs
            if (p >= low and (p < high or (b == num_bins - 1 and p <= high)))
        ]
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_conf - avg_acc)
    return ece


def evaluate_ranking_benchmark(
    queries: Sequence[Mapping[str, Any]],
    k: int = 5,
) -> EvaluationBenchmarkReport:
    """Aggregate NDCG, MRR, diversity entropy, and ECE over a list of benchmark queries."""
    if not queries:
        return EvaluationBenchmarkReport(
            total_queries=0,
            valid_queries=0,
            empty_relevant_queries=0,
            empty_ranked_queries=0,
            macro_ndcg=0.0,
            macro_mrr=0.0,
            mean_pattern_entropy=0.0,
            ece_calibration=0.0,
            slices=(),
        )

    slices: list[QueryEvaluationSlice] = []
    prob_label_pairs: list[tuple[float, float]] = []
    for idx, q in enumerate(queries):
        qid = str(q.get("query_id") or f"q-{idx}")
        ranked = q.get("ranked_lanes") or []
        rels = q.get("relevance_grades") or {}
        sl = evaluate_single_query(qid, ranked, rels, k=k)
        slices.append(sl)
        for item in ranked:
            prob = min(1.0, max(0.0, float(item.get("predicted_prob", 0.0))))
            grade = float(rels.get(str(item.get("lane_id")), 0.0))
            prob_label_pairs.append((prob, 1.0 if grade > 0.0 else 0.0))

    valid_slices = [s for s in slices if s.status_code == "EVALUATED"]
    empty_rel = sum(1 for s in slices if s.status_code == "NO_RELEVANT_LANES")
    empty_ranked = sum(1 for s in slices if s.status_code == "EMPTY_RANKED_SLATE")

    macro_ndcg = sum(s.ndcg_at_k for s in valid_slices) / len(valid_slices) if valid_slices else 0.0
    macro_mrr = sum(s.mrr for s in valid_slices) / len(valid_slices) if valid_slices else 0.0
    mean_ent = sum(s.pattern_entropy for s in slices) / len(slices)
    ece = compute_binned_ece(prob_label_pairs)

    return EvaluationBenchmarkReport(
        total_queries=len(slices),
        valid_queries=len(valid_slices),
        empty_relevant_queries=empty_rel,
        empty_ranked_queries=empty_ranked,
        macro_ndcg=macro_ndcg,
        macro_mrr=macro_mrr,
        mean_pattern_entropy=mean_ent,
        ece_calibration=ece,
        slices=tuple(slices),
    )
