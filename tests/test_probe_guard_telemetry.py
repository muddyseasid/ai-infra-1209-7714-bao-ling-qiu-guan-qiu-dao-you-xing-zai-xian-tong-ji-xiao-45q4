"""Unit tests for probe_guard_telemetry: robust spike isolation and mid-lane wear screening."""

from __future__ import annotations

import math
import unittest

from bowling_lane_rank.bowler_ctx_prep.contracts import CandidateLane
from bowling_lane_rank.probe_guard_telemetry.contracts import TelemetryGuardPolicy
from bowling_lane_rank.probe_guard_telemetry.service import (
    clean_probe_spikes,
    compute_robust_feature_stats,
    kendall_tau_simple,
    mann_kendall_s,
    merge_wear_verdicts_into_report,
    screen_lane_wear,
    screen_wear_history,
    theil_sen_slope,
)


def _lane(lane_id: str, head: float = 42.0, mid: float = 3.2, fric: float = 0.62, tilt: float = 0.12) -> CandidateLane:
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


class TestRobustSpikeIsolation(unittest.TestCase):
    def test_zero_spread_constant_column_emits_finite_guarded_stats(self) -> None:
        stats = compute_robust_feature_stats([3.2, 3.2, 3.2, 3.2], "midlane_ratio")
        self.assertTrue(stats.zero_spread_guarded)
        self.assertEqual(stats.mad, 0.0)
        self.assertTrue(math.isfinite(stats.robust_scale))
        self.assertGreater(stats.robust_scale, 0.0)
        self.assertEqual(stats.median, 3.2)

    def test_single_spike_amid_identical_readings_is_replaced_only_on_spiked_lane(self) -> None:
        lanes = [_lane(f"L{i:02d}") for i in range(1, 7)]
        lanes[3] = _lane("L04", head=999.0)  # isolated probe tip spike on head_units
        cleaned, report = clean_probe_spikes(lanes)

        self.assertEqual(report.status_code, "SPIKES_ISOLATED")
        spike_verdicts = [v for v in report.spike_verdicts if v.is_spike]
        self.assertEqual(len(spike_verdicts), 1)
        verdict = spike_verdicts[0]
        self.assertEqual(verdict.lane_id, "L04")
        self.assertEqual(verdict.feature_name, "head_units")
        self.assertEqual(verdict.raw_value, 999.0)
        self.assertEqual(verdict.cleaned_value, 42.0)
        self.assertEqual(verdict.reason_code, "PROBE_SPIKE_ISOLATED")

        # The spiked lane is rewritten to the robust median; every other lane object is
        # returned unchanged so its downstream standardized vector cannot move.
        self.assertEqual(cleaned[3].head_units, 42.0)
        for idx in (0, 1, 2, 4, 5):
            self.assertIs(cleaned[idx], lanes[idx])
            self.assertEqual(cleaned[idx].head_units, 42.0)
        self.assertEqual(report.cleaned_lane_ids, ("L04",))

    def test_spike_on_one_feature_does_not_touch_other_features_of_any_lane(self) -> None:
        lanes = [_lane(f"L{i:02d}") for i in range(1, 6)]
        lanes[1] = _lane("L02", tilt=5.0)  # spike only on topography_tilt
        cleaned, report = clean_probe_spikes(lanes)
        self.assertEqual(cleaned[1].topography_tilt, 0.12)
        # head/mid/fric on the spiked lane remain exactly as supplied
        self.assertEqual(cleaned[1].head_units, 42.0)
        self.assertEqual(cleaned[1].midlane_ratio, 3.2)
        self.assertEqual(cleaned[1].backend_friction, 0.62)
        flagged = {(v.lane_id, v.feature_name) for v in report.spike_verdicts if v.is_spike}
        self.assertEqual(flagged, {("L02", "topography_tilt")})

    def test_clean_batch_without_spikes_returns_same_objects(self) -> None:
        lanes = [
            _lane(f"L{i:02d}", head=40.0 + i, mid=3.0 + 0.1 * i, fric=0.6 + 0.01 * i, tilt=0.1 + 0.01 * i)
            for i in range(5)
        ]
        cleaned, report = clean_probe_spikes(lanes)
        self.assertEqual(report.status_code, "OK")
        self.assertEqual(report.cleaned_lane_ids, ())
        for before, after in zip(lanes, cleaned):
            self.assertIs(before, after)

    def test_small_batch_is_skipped_to_protect_median_breakdown_point(self) -> None:
        lanes = [_lane("L01"), _lane("L02", head=999.0), _lane("L03")]
        cleaned, report = clean_probe_spikes(lanes)
        self.assertEqual(report.status_code, "SKIPPED_SMALL_BATCH")
        self.assertIs(cleaned[1], lanes[1])
        self.assertEqual(cleaned[1].head_units, 999.0)

    def test_majority_glitch_is_not_mass_rewritten(self) -> None:
        # max_spike_fraction=0.25 on a batch of 4 means at most one lane may be cleaned;
        # a column where half the lanes jump is treated as a real shift, not noise.
        policy = TelemetryGuardPolicy(min_spike_batch_size=4, max_spike_fraction=0.25)
        lanes = [_lane("L01"), _lane("L02"), _lane("L03", head=500.0), _lane("L04", head=500.0)]
        cleaned, report = clean_probe_spikes(lanes, policy=policy)
        cleaned_heads = sorted(lane.head_units for lane in cleaned)
        # At most one replacement happened; the second anomalous reading survives.
        self.assertLessEqual(len(report.cleaned_lane_ids), 1)
        self.assertIn(500.0, cleaned_heads)

    def test_empty_batch_returns_empty_status(self) -> None:
        cleaned, report = clean_probe_spikes([])
        self.assertEqual(cleaned, ())
        self.assertEqual(report.status_code, "EMPTY_TELEMETRY_BATCH")

    def test_mad_falls_back_to_mean_abs_deviation_for_skewed_column(self) -> None:
        # MAD collapses to zero when >50% of values tie; fallback scale stays finite.
        stats = compute_robust_feature_stats([1.0, 1.0, 1.0, 1.0, 9.0], "head_units")
        self.assertEqual(stats.mad, 0.0)
        self.assertTrue(stats.zero_spread_guarded)
        self.assertTrue(math.isfinite(stats.robust_scale))
        self.assertGreater(stats.robust_scale, 0.0)


class TestWearTrendScreening(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = TelemetryGuardPolicy(
            wear_history_min_points=5,
            wear_mk_tau_threshold=0.6,
            wear_abs_slope_min=1e-4,
            wear_penalty_logit=1.25,
            severe_wear_penalty_logit=2.5,
            severe_wear_relative_slope=0.02,
        )

    def test_persistent_monotone_thinning_downgrades_with_evidence(self) -> None:
        series = [3.40, 3.30, 3.18, 3.05, 2.90]
        verdict = screen_lane_wear("L02", series, self.policy)
        self.assertTrue(verdict.is_wearing)
        self.assertEqual(verdict.severity, "SEVERE")
        self.assertEqual(verdict.reason_code, "MIDLANE_WEAR_DOWNGRADE")
        self.assertEqual(verdict.mann_kendall_s, -10)  # all 10 pairs decreasing
        self.assertLess(verdict.theil_sen_slope, 0.0)
        self.assertGreater(verdict.downgrade_penalty_logit, 0.0)
        self.assertIn("tau=", verdict.detail)
        self.assertIn("theil_sen_slope=", verdict.detail)

    def test_single_dip_amid_flat_readings_is_not_wear(self) -> None:
        # One noisy reading (probe dip) must not be mistaken for early wear.
        series = [3.2, 3.2, 2.1, 3.2, 3.2]
        verdict = screen_lane_wear("L03", series, self.policy)
        self.assertFalse(verdict.is_wearing)
        self.assertEqual(verdict.severity, "NOMINAL")
        self.assertEqual(verdict.downgrade_penalty_logit, 0.0)
        self.assertEqual(verdict.reason_code, "WEAR_SCREEN_NOMINAL")

    def test_insufficient_history_does_not_downgrade(self) -> None:
        verdict = screen_lane_wear("L09", [3.4, 3.3, 3.2], self.policy)
        self.assertFalse(verdict.is_wearing)
        self.assertEqual(verdict.severity, "INSUFFICIENT_HISTORY")
        self.assertEqual(verdict.reason_code, "WEAR_SCREEN_INSUFFICIENT_HISTORY")

    def test_early_gentle_wear_gets_smaller_penalty_than_severe(self) -> None:
        # Gentle monotone decline: tau=-1 but the relative slope stays under the severe bar.
        gentle = [3.20, 3.19, 3.18, 3.17, 3.16]
        verdict = screen_lane_wear("L05", gentle, self.policy)
        self.assertTrue(verdict.is_wearing)
        self.assertEqual(verdict.severity, "EARLY")
        self.assertEqual(verdict.downgrade_penalty_logit, self.policy.wear_penalty_logit)

        steep = [3.40, 3.30, 3.18, 3.05, 2.90]
        severe = screen_lane_wear("L06", steep, self.policy)
        self.assertEqual(severe.severity, "SEVERE")
        self.assertGreater(severe.downgrade_penalty_logit, verdict.downgrade_penalty_logit)

    def test_non_monotone_oscillation_does_not_downgrade(self) -> None:
        series = [3.2, 3.0, 3.3, 3.1, 3.25]
        verdict = screen_lane_wear("L07", series, self.policy)
        self.assertFalse(verdict.is_wearing)

    def test_mann_kendall_and_theil_sen_known_values(self) -> None:
        values = [1.0, 3.0, 2.0, 5.0]
        # pairs: (1,3)+,(1,2)+,(1,5)+,(3,2)-,(3,5)+,(2,5)+ => S=4
        self.assertEqual(mann_kendall_s(values), 4)
        _, tau = kendall_tau_simple(values)
        self.assertAlmostEqual(tau, 4.0 / 6.0, places=9)
        slopes = [2.0, 0.5, 4.0 / 3.0, -1.0, 1.0, 1.5]
        ordered = sorted(slopes)
        expected = (ordered[2] + ordered[3]) / 2.0  # even-length median = mean of two middles
        self.assertAlmostEqual(theil_sen_slope(values), expected, places=9)

    def test_screen_wear_history_and_report_merge(self) -> None:
        history = {
            "L01": [3.2, 3.21, 3.19, 3.2, 3.2],
            "L02": [3.40, 3.30, 3.18, 3.05, 2.90],
        }
        verdicts = screen_wear_history(history, policy=self.policy)
        self.assertEqual([v.lane_id for v in verdicts], ["L01", "L02"])
        _, base_report = clean_probe_spikes([_lane(f"L{i:02d}") for i in range(1, 6)])
        merged = merge_wear_verdicts_into_report(base_report, verdicts)
        self.assertEqual(merged.downgraded_lane_ids, ("L02",))
        self.assertEqual(merged.wear_penalties, {"L02": 2.5})
        self.assertTrue(any("MIDLANE_WEAR_DOWNGRADE:L02" in w for w in merged.warnings))


if __name__ == "__main__":
    unittest.main()
