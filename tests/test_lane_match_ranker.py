"""Unit tests for lane_match_ranker subsystem."""

from __future__ import annotations

import math
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot
from bowling_lane_rank.alley_policy_vault.service import AlleyPolicyVaultService
from bowling_lane_rank.alley_store import AlleyStore
from bowling_lane_rank.bowler_ctx_prep.contracts import BowlerContext, CandidateLane
from bowling_lane_rank.lane_match_ranker.contracts import PaddedLaneRequest
from bowling_lane_rank.lane_match_ranker.service import (
    LaneMatchRankerService,
    logsumexp_shifted,
    rank_padded_batch,
    score_request_invariant,
    softmax_shifted,
)
from bowling_lane_rank.oilfilm_welford_norm.service import (
    build_locked_reference_stats,
    normalize_oil_profiles,
)


class TestLaneMatchRanker(unittest.TestCase):
    def _policy(self, version: int = 1, cfg_hash: str = "hash-v1", temp: float = 1.0) -> AlleyPolicySnapshot:
        return AlleyPolicySnapshot(
            policy_version=version,
            config_hash=cfg_hash,
            temperature=temp,
            top_k=4,
            max_consecutive_pattern=2,
            variance_eps=1e-8,
            pattern_quotas={"house_shot": 0.5, "sport_flat": 0.5},
            maintenance_windows=(),
            updated_at="2026-12-07T00:00:00Z",
        )

    def _context(self, req_id: str = "req-1") -> BowlerContext:
        return BowlerContext(
            request_id=req_id,
            bowler_id="bw-1",
            bowler_style="tweener",
            rev_rate_rpm=320.0,
            ball_speed_mph=16.0,
            preferred_pattern="house_shot",
            session_start_min=100,
            session_end_min=160,
            top_k=3,
            style_rev_factor=1.0,
        )

    def _lane(self, lane_id: str, pattern: str = "house_shot", prior: float = 1.0) -> CandidateLane:
        return CandidateLane(
            lane_id=lane_id,
            oil_pattern=pattern,
            head_units=42.0,
            midlane_ratio=3.2,
            backend_friction=0.62,
            topography_tilt=0.12,
            base_prior_logit=prior,
            pinsetter_health=0.98,
        )

    def test_extreme_logits_stability(self) -> None:
        extreme = [500.0, 498.5, -500.0, 0.0]
        probs, lse = softmax_shifted(extreme, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

        # Compare shifted LogSumExp against high-precision Decimal oracle on moderate range
        moderate = [25.0, 23.0, 21.5]
        lse_mod = logsumexp_shifted(moderate)
        dec_sum = sum(Decimal(str(x)).exp() for x in moderate)
        dec_lse = float(dec_sum.ln())
        self.assertLess(abs(lse_mod - dec_lse), 1e-9)

    def test_batch_invariance_single_vs_batch(self) -> None:
        policy = self._policy()
        ref = build_locked_reference_stats({"head_units_mean": 42.0, "head_units_std": 5.0})
        cands_a = (self._lane("L01", "house_shot", 2.0), self._lane("L02", "sport_flat", 1.5))
        vecs_a = normalize_oil_profiles(cands_a, reference_stats=ref).vectors
        ctx_a = self._context("req-a")

        single = score_request_invariant(ctx_a, cands_a, vecs_a, valid_mask=[True, True], policy=policy)

        # Pad req-a to length 4 and mix with another longer request in batch=2
        pad_lane = self._lane("PAD", "house_shot", 99.0)
        cands_a_padded = cands_a + (pad_lane, pad_lane)
        vecs_a_padded = normalize_oil_profiles(cands_a_padded, reference_stats=ref).vectors

        cands_b = tuple(self._lane(f"L1{i}", "sport_flat", float(i)) for i in range(4))
        vecs_b = normalize_oil_profiles(cands_b, reference_stats=ref).vectors
        ctx_b = self._context("req-b")

        batched = rank_padded_batch(
            [
                PaddedLaneRequest(ctx_a, cands_a_padded, vecs_a_padded, (True, True, False, False)),
                PaddedLaneRequest(ctx_b, cands_b, vecs_b, (True, True, True, True)),
            ],
            policy=policy,
        )
        self.assertEqual(len(batched[0].scores), len(single.scores))
        for s_single, s_batch in zip(single.scores, batched[0].scores):
            self.assertEqual(s_single.lane_id, s_batch.lane_id)
            self.assertLess(abs(s_single.raw_logit - s_batch.raw_logit), 1e-9)
            self.assertLess(abs(s_single.calibrated_prob - s_batch.calibrated_prob), 1e-9)

    def test_temperature_scaling_flattens_probability_distribution(self) -> None:
        logits = [4.0, 1.0, 0.0]
        sharp, _ = softmax_shifted(logits, temperature=0.5)
        flat, _ = softmax_shifted(logits, temperature=2.5)
        self.assertGreater(sharp[0], flat[0])
        self.assertLess(sharp[2], flat[2])

    def test_cache_invalidated_when_vault_rotates_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "alley.sqlite")
            vault = AlleyPolicyVaultService(store)
            ranker = LaneMatchRankerService(store)
            cands = [self._lane("L01", "house_shot", 2.0), self._lane("L02", "sport_flat", 1.5)]
            vecs = normalize_oil_profiles(cands).vectors
            ctx = self._context("req-cache")

            pol1 = vault.get_active_snapshot()
            first = ranker.rank(ctx, cands, vecs, pol1)
            self.assertEqual(first.cache_status, "COMPUTED_AND_CACHED")

            second = ranker.rank(ctx, cands, vecs, pol1)
            self.assertEqual(second.cache_status, "CACHE_HIT")

            rot = vault.rotate_policy({"temperature": 2.0}, expected_version=pol1.policy_version)
            third = ranker.rank(ctx, cands, vecs, rot.snapshot)
            self.assertEqual(third.cache_status, "INVALIDATED_RECOMPUTED")
            self.assertNotEqual(third.calibrated_prob_sum if hasattr(third, "calibrated_prob_sum") else third.scores[0].calibrated_prob, first.scores[0].calibrated_prob)

    def test_all_masked_candidates_returns_empty_warning(self) -> None:
        policy = self._policy()
        cands = (self._lane("L01"),)
        vecs = normalize_oil_profiles(cands).vectors
        slate = score_request_invariant(self._context(), cands, vecs, valid_mask=[False], policy=policy)
        self.assertEqual(len(slate.scores), 0)
        self.assertIn("NO_VALID_LANES", slate.warnings)

    def test_non_positive_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            softmax_shifted([1.0, 2.0], temperature=0.0)

    def test_wear_penalty_lowers_probability_but_keeps_raw_logit_auditable(self) -> None:
        from bowling_lane_rank.probe_guard_telemetry.contracts import WearTrendVerdict

        policy = self._policy()
        cands = (self._lane("L01", "house_shot", 2.0), self._lane("L02", "house_shot", 2.0))
        vecs = normalize_oil_profiles(cands).vectors
        ctx = self._context("req-wear")

        baseline = score_request_invariant(ctx, cands, vecs, None, policy)
        verdict = WearTrendVerdict(
            lane_id="L02",
            point_count=5,
            mann_kendall_s=-10,
            kendall_tau=-1.0,
            theil_sen_slope=-0.125,
            relative_slope=0.04,
            is_wearing=True,
            severity="SEVERE",
            downgrade_penalty_logit=1.25,
            reason_code="MIDLANE_WEAR_DOWNGRADE",
            detail="evidence",
        )
        penalized = score_request_invariant(
            ctx, cands, vecs, None, policy,
            wear_penalties={"L02": 1.25},
            wear_verdicts={"L02": verdict},
        )
        base_probs = {s.lane_id: s.calibrated_prob for s in baseline.scores}
        pen_probs = {s.lane_id: s.calibrated_prob for s in penalized.scores}
        self.assertLess(pen_probs["L02"], base_probs["L02"])
        self.assertGreater(pen_probs["L01"], base_probs["L01"])
        self.assertAlmostEqual(sum(pen_probs.values()), 1.0, places=12)

        # Raw logits are unchanged and still auditable; only effective logit moves.
        raw_by_lane = {s.lane_id: s.raw_logit for s in penalized.scores}
        base_raw = {s.lane_id: s.raw_logit for s in baseline.scores}
        self.assertEqual(raw_by_lane, base_raw)
        l02 = next(s for s in penalized.scores if s.lane_id == "L02")
        self.assertEqual(l02.effective_logit, l02.raw_logit - 1.25)
        self.assertEqual(l02.wear_reason_code, "MIDLANE_WEAR_DOWNGRADE")
        # The healthy lane now outranks the penalized identical-prior lane.
        self.assertEqual(penalized.scores[0].lane_id, "L01")


if __name__ == "__main__":
    unittest.main()
