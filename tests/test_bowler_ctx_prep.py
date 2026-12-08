"""Unit tests for bowler_ctx_prep subsystem."""

from __future__ import annotations

import math
import unittest

from bowling_lane_rank.bowler_ctx_prep.service import (
    BowlerContextError,
    prepare_bowler_context,
)


class TestBowlerCtxPrep(unittest.TestCase):
    def _base_request(self) -> dict[str, object]:
        return {
            "request_id": "req-ctx-01",
            "bowler_id": "bw-42",
            "bowler_style": "cranker",
            "rev_rate_rpm": 450.0,
            "ball_speed_mph": 17.5,
            "preferred_pattern": "sport_flat",
            "session_start_min": 180,
            "session_end_min": 240,
            "top_k": 4,
        }

    def _base_candidates(self) -> list[dict[str, object]]:
        return [
            {
                "lane_id": "L01",
                "oil_pattern": "sport_flat",
                "head_units": 41.0,
                "midlane_ratio": 2.3,
                "backend_friction": 0.71,
                "topography_tilt": 0.09,
                "base_prior_logit": 1.8,
                "pinsetter_health": 0.97,
            },
            {
                "lane_id": "L02",
                "oil_pattern": "house_shot",
                "head_units": 44.0,
                "midlane_ratio": 3.4,
                "backend_friction": 0.62,
                "topography_tilt": 0.12,
                "base_prior_logit": 2.0,
                "pinsetter_health": 0.96,
            },
        ]

    def test_valid_context_and_candidates_bundle(self) -> None:
        bundle = prepare_bowler_context(self._base_request(), self._base_candidates())
        self.assertEqual(bundle.status_code, "READY")
        self.assertEqual(bundle.context.bowler_style, "cranker")
        self.assertEqual(len(bundle.candidates), 2)
        self.assertGreater(bundle.context.style_rev_factor, 1.0)

    def test_invalid_half_open_time_window_rejected(self) -> None:
        req = self._base_request()
        req["session_start_min"] = 240
        req["session_end_min"] = 240
        with self.assertRaises(BowlerContextError) as ctx:
            prepare_bowler_context(req, self._base_candidates())
        self.assertEqual(ctx.exception.reason_code, "INVALID_TIME_WINDOW")

    def test_duplicate_and_malformed_candidates_isolated(self) -> None:
        cands = self._base_candidates() + [
            {
                "lane_id": "L01",
                "oil_pattern": "house_shot",
                "head_units": 40.0,
                "midlane_ratio": 3.0,
                "backend_friction": 0.6,
                "topography_tilt": 0.1,
            },
            {
                "lane_id": "L99",
                "oil_pattern": "house_shot",
                "head_units": math.nan,
                "midlane_ratio": 3.0,
                "backend_friction": 0.6,
                "topography_tilt": 0.1,
            },
        ]
        bundle = prepare_bowler_context(self._base_request(), cands)
        self.assertEqual(len(bundle.candidates), 2)
        reasons = {r.lane_id: r.reason_code for r in bundle.rejected}
        self.assertEqual(reasons["L01"], "DUPLICATE_LANE_ID")
        self.assertEqual(reasons["L99"], "NON_FINITE_NUMERIC")

    def test_out_of_range_pinsetter_health_rejected(self) -> None:
        cands = self._base_candidates()
        cands[1]["pinsetter_health"] = 0.0
        bundle = prepare_bowler_context(self._base_request(), cands)
        self.assertEqual(len(bundle.candidates), 1)
        self.assertEqual(bundle.rejected[0].reason_code, "OUT_OF_RANGE_PINSETTER_HEALTH")

    def test_unknown_style_and_extreme_rpm_clamped_with_warnings(self) -> None:
        req = self._base_request()
        req["bowler_style"] = "two_hand_alien"
        req["rev_rate_rpm"] = 999.0
        bundle = prepare_bowler_context(req, self._base_candidates())
        self.assertEqual(bundle.context.bowler_style, "tweener")
        self.assertEqual(bundle.context.rev_rate_rpm, 650.0)
        self.assertTrue(any("UNKNOWN_BOWLER_STYLE" in w for w in bundle.warnings))
        self.assertIn("CLAMPED_REV_RATE", bundle.warnings)

    def test_empty_candidates_returns_empty_status(self) -> None:
        bundle = prepare_bowler_context(self._base_request(), [])
        self.assertEqual(bundle.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(bundle.candidates), 0)


if __name__ == "__main__":
    unittest.main()
