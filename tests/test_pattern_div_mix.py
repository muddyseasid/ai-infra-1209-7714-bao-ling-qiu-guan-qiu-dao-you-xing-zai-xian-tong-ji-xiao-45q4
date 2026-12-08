"""Unit tests for pattern_div_mix subsystem."""

from __future__ import annotations

import unittest

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot
from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore
from bowling_lane_rank.pattern_div_mix.service import (
    allocate_largest_remainder_quotas,
    diversify_lanes,
    summarize_pattern_balance,
)


class TestPatternDivMix(unittest.TestCase):
    def _policy(self, top_k: int = 7, max_consec: int = 2) -> AlleyPolicySnapshot:
        return AlleyPolicySnapshot(
            policy_version=1,
            config_hash="hash-div",
            temperature=1.0,
            top_k=top_k,
            max_consecutive_pattern=max_consec,
            variance_eps=1e-8,
            pattern_quotas={
                "house_shot": 0.34,
                "sport_flat": 0.33,
                "short_35ft": 0.33,
            },
            maintenance_windows=(),
            updated_at="2026-12-07T00:00:00Z",
        )

    def _score(self, lane_id: str, pattern: str, logit: float) -> LaneMatchScore:
        return LaneMatchScore(
            lane_id=lane_id,
            oil_pattern=pattern,
            raw_logit=logit,
            calibrated_prob=0.1,
            pattern_bonus=0.5,
            rev_friction_fit=0.0,
            pinsetter_health=0.98,
        )

    def test_largest_remainder_conservation(self) -> None:
        # Three nearly equal weights summing to 1.0 over prime slot counts
        weights = {"house_shot": 0.333, "sport_flat": 0.333, "short_35ft": 0.334}
        for k in (1, 5, 7, 11, 13):
            allocs = allocate_largest_remainder_quotas(k, weights)
            self.assertEqual(sum(a.allocated_slots for a in allocs), k)
            for a in allocs:
                self.assertGreaterEqual(a.allocated_slots, int(a.exact_share))

    def test_consecutive_pattern_cap_breaks_monopoly(self) -> None:
        scores = [
            self._score("L01", "house_shot", 5.0),
            self._score("L02", "house_shot", 4.8),
            self._score("L03", "house_shot", 4.6),
            self._score("L04", "house_shot", 4.4),
            self._score("L05", "sport_flat", 3.5),
            self._score("L06", "short_35ft", 3.2),
            self._score("L07", "sport_flat", 2.9),
        ]
        slate = diversify_lanes("req-div-1", scores, self._policy(top_k=6, max_consec=1))
        self.assertEqual(slate.effective_k, 6)
        patterns = [s.oil_pattern for s in slate.selected_lanes]
        for idx in range(1, len(patterns)):
            if patterns[idx] == patterns[idx - 1]:
                # Only allowed if fallback relaxed
                self.assertIn("CONSECUTIVE_CAP_RELAXED", slate.warnings)
        # First two should not both be house_shot when sport_flat/short_35ft are available
        self.assertNotEqual(patterns[0], patterns[1])
        bal = summarize_pattern_balance(slate)
        self.assertTrue(bal["within_consecutive_cap"])
        self.assertEqual(bal["effective_k"], 6)

    def test_top_k_larger_than_candidates_caps_at_available(self) -> None:
        scores = [
            self._score("L01", "house_shot", 3.0),
            self._score("L02", "sport_flat", 2.5),
        ]
        slate = diversify_lanes("req-div-2", scores, self._policy(top_k=8))
        self.assertEqual(slate.effective_k, 2)
        self.assertEqual(sum(q.allocated_slots for q in slate.quotas), 2)

    def test_quota_backfill_when_one_pattern_underrepresented(self) -> None:
        scores = [
            self._score("L01", "house_shot", 4.0),
            self._score("L02", "house_shot", 3.8),
            self._score("L03", "house_shot", 3.6),
            self._score("L04", "sport_flat", 3.2),
        ]
        slate = diversify_lanes("req-div-3", scores, self._policy(top_k=4, max_consec=2))
        self.assertEqual(slate.effective_k, 4)
        self.assertIn("QUOTA_BACKFILL_APPLIED", slate.warnings)

    def test_zero_slots_returns_empty_slate(self) -> None:
        scores = [self._score("L01", "house_shot", 2.0)]
        slate = diversify_lanes("req-zero", scores, self._policy(top_k=0))
        self.assertEqual(slate.effective_k, 0)
        self.assertEqual(sum(q.allocated_slots for q in slate.quotas), 0)

    def test_invalid_weights_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_largest_remainder_quotas(5, {"house_shot": -0.2, "sport_flat": 0.5})
        with self.assertRaises(ValueError):
            allocate_largest_remainder_quotas(5, {})


if __name__ == "__main__":
    unittest.main()
