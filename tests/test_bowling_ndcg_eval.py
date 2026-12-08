"""Unit tests for bowling_ndcg_eval subsystem."""

from __future__ import annotations

import math
import unittest

from bowling_lane_rank.bowling_ndcg_eval.service import (
    compute_binned_ece,
    compute_pattern_entropy,
    evaluate_ranking_benchmark,
    evaluate_single_query,
)


class TestBowlingNdcgEval(unittest.TestCase):
    def test_empty_relevant_lanes_safe(self) -> None:
        sl = evaluate_single_query(
            query_id="q-empty-rel",
            ranked_lanes=[
                {"lane_id": "L01", "oil_pattern": "house_shot", "predicted_prob": 0.7},
                {"lane_id": "L02", "oil_pattern": "sport_flat", "predicted_prob": 0.3},
            ],
            relevance_grades={},
            k=4,
        )
        self.assertEqual(sl.status_code, "NO_RELEVANT_LANES")
        self.assertEqual(sl.ndcg_at_k, 0.0)
        self.assertEqual(sl.mrr, 0.0)
        self.assertEqual(sl.relevant_count, 0)

    def test_all_negative_relevance_grades_handled_without_zero_division(self) -> None:
        sl = evaluate_single_query(
            query_id="q-all-neg",
            ranked_lanes=[{"lane_id": "L01", "oil_pattern": "house_shot", "predicted_prob": 0.9}],
            relevance_grades={"L01": 0.0, "L02": -1.0},
            k=4,
        )
        self.assertEqual(sl.status_code, "NO_RELEVANT_LANES")
        self.assertEqual(sl.ndcg_at_k, 0.0)

    def test_perfect_ranking_yields_unit_ndcg_and_mrr(self) -> None:
        sl = evaluate_single_query(
            query_id="q-perfect",
            ranked_lanes=[
                {"lane_id": "L01", "oil_pattern": "house_shot"},
                {"lane_id": "L02", "oil_pattern": "sport_flat"},
                {"lane_id": "L03", "oil_pattern": "short_35ft"},
            ],
            relevance_grades={"L01": 3.0, "L02": 2.0, "L03": 1.0},
            k=3,
        )
        self.assertEqual(sl.status_code, "EVALUATED")
        self.assertAlmostEqual(sl.ndcg_at_k, 1.0, places=9)
        self.assertAlmostEqual(sl.mrr, 1.0, places=9)

    def test_pattern_entropy_and_consecutive_run_metrics(self) -> None:
        ent_diverse, run_diverse = compute_pattern_entropy(["house_shot", "sport_flat", "short_35ft", "long_45ft"])
        self.assertAlmostEqual(ent_diverse, 1.0, places=9)
        self.assertEqual(run_diverse, 1)

        ent_mono, run_mono = compute_pattern_entropy(["house_shot", "house_shot", "house_shot"])
        self.assertEqual(ent_mono, 0.0)
        self.assertEqual(run_mono, 3)

    def test_benchmark_aggregates_empty_and_valid_queries_separately(self) -> None:
        report = evaluate_ranking_benchmark(
            [
                {
                    "query_id": "q1",
                    "ranked_lanes": [
                        {"lane_id": "L02", "oil_pattern": "sport_flat", "predicted_prob": 0.6},
                        {"lane_id": "L01", "oil_pattern": "house_shot", "predicted_prob": 0.4},
                    ],
                    "relevance_grades": {"L01": 3.0, "L02": 1.0},
                },
                {
                    "query_id": "q2-empty-rel",
                    "ranked_lanes": [{"lane_id": "L03", "oil_pattern": "house_shot", "predicted_prob": 0.5}],
                    "relevance_grades": {},
                },
                {
                    "query_id": "q3-empty-slate",
                    "ranked_lanes": [],
                    "relevance_grades": {"L01": 2.0},
                },
            ],
            k=3,
        )
        self.assertEqual(report.total_queries, 3)
        self.assertEqual(report.valid_queries, 1)
        self.assertEqual(report.empty_relevant_queries, 1)
        self.assertEqual(report.empty_ranked_queries, 1)
        self.assertTrue(math.isfinite(report.macro_ndcg))
        self.assertGreater(report.macro_ndcg, 0.0)
        self.assertLess(report.macro_ndcg, 1.0)

    def test_binned_ece_zero_for_perfect_calibration(self) -> None:
        ece = compute_binned_ece([(1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0)], num_bins=5)
        self.assertAlmostEqual(ece, 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
