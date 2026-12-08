"""Unit tests for oilfilm_welford_norm subsystem."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from bowling_lane_rank.bowler_ctx_prep.contracts import CandidateLane
from bowling_lane_rank.oilfilm_welford_norm.service import (
    build_locked_reference_stats,
    compute_welford_stats,
    normalize_oil_profiles,
)


class TestOilfilmWelfordNorm(unittest.TestCase):
    def _make_lane(self, lane_id: str, head: float, mid: float, fric: float, tilt: float) -> CandidateLane:
        return CandidateLane(
            lane_id=lane_id,
            oil_pattern="house_shot",
            head_units=head,
            midlane_ratio=mid,
            backend_friction=fric,
            topography_tilt=tilt,
            base_prior_logit=1.0,
            pinsetter_health=0.98,
        )

    def test_large_offset_and_constant_features(self) -> None:
        # Under 1e5 offset, naive E[x^2] - E[x]^2 suffers catastrophic cancellation; Welford stays exact
        lanes = [
            self._make_lane("L01", 100000.001, 50.0, 0.60, 0.12),
            self._make_lane("L02", 100000.002, 50.0, 0.60, 0.12),
            self._make_lane("L03", 100000.003, 50.0, 0.60, 0.12),
        ]
        frame = normalize_oil_profiles(lanes, eps=1e-8)
        self.assertEqual(frame.status_code, "DEGRADED_ZERO_VAR")
        for vec in frame.vectors:
            self.assertTrue(all(math.isfinite(z) for z in vec.z_values))
            self.assertEqual(vec.z_values[1], 0.0)
            self.assertEqual(vec.z_values[2], 0.0)
            self.assertEqual(vec.z_values[3], 0.0)
        self.assertGreater(frame.stats[0].variance, 0.0)
        self.assertLess(frame.vectors[0].z_values[0], 0.0)
        self.assertGreater(frame.vectors[2].z_values[0], 0.0)

    def test_welford_matches_high_precision_decimal_oracle(self) -> None:
        vals = [100000.001, 100000.002, 100000.004, 100000.005]
        stats = compute_welford_stats(vals, "head_units", eps=1e-12)
        d_vals = [Decimal(str(v)) for v in vals]
        d_mean = sum(d_vals) / Decimal(len(d_vals))
        d_var = sum((x - d_mean) ** 2 for x in d_vals) / Decimal(len(d_vals))
        self.assertAlmostEqual(stats.mean, float(d_mean), places=9)
        self.assertAlmostEqual(stats.variance, float(d_var), places=11)

    def test_constant_batch_produces_zero_z_scores_without_zero_division(self) -> None:
        lanes = [self._make_lane(f"L{i}", 42.0, 3.2, 0.62, 0.15) for i in range(4)]
        frame = normalize_oil_profiles(lanes, eps=1e-8)
        self.assertEqual(frame.status_code, "DEGRADED_ZERO_VAR")
        for vec in frame.vectors:
            self.assertEqual(vec.z_values, (0.0, 0.0, 0.0, 0.0))

    def test_locked_reference_stats_isolate_single_lane_from_batch_mates(self) -> None:
        ref = build_locked_reference_stats(
            {
                "head_units_mean": 42.0,
                "head_units_std": 5.0,
                "midlane_ratio_mean": 3.0,
                "midlane_ratio_std": 0.5,
                "backend_friction_mean": 0.6,
                "backend_friction_std": 0.1,
                "topography_tilt_mean": 0.1,
                "topography_tilt_std": 0.05,
            }
        )
        target = self._make_lane("L01", 47.0, 3.5, 0.7, 0.15)
        single = normalize_oil_profiles([target], reference_stats=ref)
        batch = normalize_oil_profiles([target, self._make_lane("L09", 99.0, 9.9, 0.9, 0.9)], reference_stats=ref)
        self.assertEqual(single.vectors[0].z_values, batch.vectors[0].z_values)

    def test_empty_candidate_list_returns_empty_status(self) -> None:
        frame = normalize_oil_profiles([], eps=1e-8)
        self.assertEqual(frame.status_code, "EMPTY")
        self.assertEqual(len(frame.vectors), 0)
        self.assertEqual(len(frame.stats), 4)

    def test_invalid_eps_or_non_finite_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_welford_stats([1.0, 2.0], "head_units", eps=0.0)
        with self.assertRaises(ValueError):
            compute_welford_stats([1.0, math.inf], "head_units", eps=1e-8)


if __name__ == "__main__":
    unittest.main()
