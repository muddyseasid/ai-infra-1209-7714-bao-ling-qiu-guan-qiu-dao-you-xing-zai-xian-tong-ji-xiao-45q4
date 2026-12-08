"""Unit tests for oiler_maint_rerank subsystem."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot, MaintenanceWindow
from bowling_lane_rank.alley_policy_vault.service import AlleyPolicyVaultService
from bowling_lane_rank.alley_store import AlleyStore
from bowling_lane_rank.bowler_ctx_prep.contracts import BowlerContext
from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore
from bowling_lane_rank.oiler_maint_rerank.service import OilerMaintRerankService, half_open_overlaps
from bowling_lane_rank.pattern_div_mix.contracts import DiversifiedLaneSlate


class TestOilerMaintRerank(unittest.TestCase):
    def _context(self, start: int, end: int, req_id: str = "req-maint") -> BowlerContext:
        return BowlerContext(
            request_id=req_id,
            bowler_id="bw-m",
            bowler_style="tweener",
            rev_rate_rpm=300.0,
            ball_speed_mph=16.0,
            preferred_pattern="house_shot",
            session_start_min=start,
            session_end_min=end,
            top_k=3,
            style_rev_factor=1.0,
        )

    def _score(self, lane_id: str, pattern: str, logit: float) -> LaneMatchScore:
        return LaneMatchScore(lane_id, pattern, logit, 0.25, 0.5, 0.0, 0.98)

    def _policy(self, windows: tuple[MaintenanceWindow, ...], cfg_hash: str = "h1") -> AlleyPolicySnapshot:
        return AlleyPolicySnapshot(
            policy_version=1,
            config_hash=cfg_hash,
            temperature=1.0,
            top_k=3,
            max_consecutive_pattern=1,
            variance_eps=1e-8,
            pattern_quotas={"house_shot": 0.5, "sport_flat": 0.5},
            maintenance_windows=windows,
            updated_at="2026-12-07T00:00:00Z",
        )

    def test_half_open_adjacent_windows(self) -> None:
        # [180, 240) and [240, 300) are adjacent and share zero overlap at minute 240
        self.assertFalse(half_open_overlaps(180, 240, 240, 300))
        self.assertFalse(half_open_overlaps(240, 300, 180, 240))
        self.assertTrue(half_open_overlaps(180, 241, 240, 300))

    def test_boundary_touching_session_not_excluded(self) -> None:
        windows = (MaintenanceWindow("L01", 180, 240, "oiling"),)
        policy = self._policy(windows)
        slate = DiversifiedLaneSlate(
            request_id="req-touch",
            target_k=2,
            effective_k=2,
            max_consecutive_pattern=1,
            quotas=(),
            selected_lanes=(self._score("L01", "house_shot", 3.0), self._score("L02", "sport_flat", 2.0)),
        )
        svc = OilerMaintRerankService()
        res = svc.rerank(self._context(240, 300, "req-touch"), slate, policy)
        self.assertEqual([l.lane_id for l in res.final_lanes], ["L01", "L02"])
        self.assertEqual(len(res.excluded_lanes), 0)

    def test_overlapping_lane_excluded_and_backfilled_respecting_diversity(self) -> None:
        windows = (MaintenanceWindow("L01", 180, 240, "kegel_oiler"),)
        policy = self._policy(windows)
        slate = DiversifiedLaneSlate(
            request_id="req-backfill",
            target_k=2,
            effective_k=2,
            max_consecutive_pattern=1,
            quotas=(),
            selected_lanes=(self._score("L01", "house_shot", 3.5), self._score("L02", "house_shot", 3.0)),
            deferred_lanes=(self._score("L03", "house_shot", 2.8), self._score("L04", "sport_flat", 2.5)),
        )
        res = OilerMaintRerankService().rerank(self._context(200, 250, "req-backfill"), slate, policy)
        self.assertEqual([l.lane_id for l in res.final_lanes], ["L02", "L04"])
        self.assertEqual(res.excluded_lanes[0].lane_id, "L01")
        self.assertEqual(res.excluded_lanes[0].reason_code, "MAINT_WINDOW_CONFLICT")

    def test_all_lanes_under_maintenance_returns_warning(self) -> None:
        windows = (
            MaintenanceWindow("L01", 100, 200, "sweep"),
            MaintenanceWindow("L02", 100, 200, "sweep"),
        )
        policy = self._policy(windows)
        slate = DiversifiedLaneSlate(
            request_id="req-all-maint",
            target_k=2,
            effective_k=2,
            max_consecutive_pattern=1,
            quotas=(),
            selected_lanes=(self._score("L01", "house_shot", 3.0), self._score("L02", "sport_flat", 2.0)),
        )
        res = OilerMaintRerankService().rerank(self._context(120, 180, "req-all-maint"), slate, policy)
        self.assertEqual(len(res.final_lanes), 0)
        self.assertIn("ALL_LANES_IN_MAINTENANCE", res.warnings)

    def test_cache_invalidation_on_policy_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "maint.sqlite")
            vault = AlleyPolicyVaultService(store)
            svc = OilerMaintRerankService(store)
            pol1 = vault.get_active_snapshot()
            slate = DiversifiedLaneSlate(
                request_id="req-c",
                target_k=2,
                effective_k=2,
                max_consecutive_pattern=1,
                quotas=(),
                selected_lanes=(self._score("L01", "house_shot", 3.0), self._score("L02", "sport_flat", 2.0)),
            )
            ctx = self._context(190, 220, "req-c")
            first = svc.rerank(ctx, slate, pol1)
            self.assertEqual(first.cache_status, "COMPUTED_AND_CACHED")
            second = svc.rerank(ctx, slate, pol1)
            self.assertEqual(second.cache_status, "CACHE_HIT")

            rot = vault.rotate_policy(
                {"oiler_maintenance_windows": [{"lane_id": "L01", "start_min": 180, "end_min": 240, "reason": "oil"}]},
                expected_version=pol1.policy_version,
            )
            third = svc.rerank(ctx, slate, rot.snapshot)
            self.assertEqual(third.cache_status, "INVALIDATED_RECOMPUTED")
            self.assertEqual([l.lane_id for l in third.final_lanes], ["L02"])

    def test_empty_window_never_overlaps(self) -> None:
        self.assertFalse(half_open_overlaps(100, 100, 50, 150))
        self.assertFalse(half_open_overlaps(50, 150, 100, 100))


if __name__ == "__main__":
    unittest.main()
