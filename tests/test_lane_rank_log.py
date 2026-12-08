"""Unit tests for lane_rank_log subsystem."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bowling_lane_rank.alley_policy_vault.service import AlleyPolicyVaultService
from bowling_lane_rank.alley_store import AlleyStore, StaleConfigHashError
from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore
from bowling_lane_rank.lane_rank_log.service import LaneRankLogService
from bowling_lane_rank.oiler_maint_rerank.contracts import (
    ExcludedMaintenanceLane,
    MaintenanceRerankResult,
)


class TestLaneRankLog(unittest.TestCase):
    def _rerank_result(self, policy_version: int, cfg_hash: str, req_id: str = "req-log-1") -> MaintenanceRerankResult:
        return MaintenanceRerankResult(
            request_id=req_id,
            policy_version=policy_version,
            config_hash=cfg_hash,
            cache_status="COMPUTED",
            session_start_min=200,
            session_end_min=260,
            final_lanes=(
                LaneMatchScore("L01", "house_shot", 2.4, 0.65, 1.15, 0.0, 0.98),
                LaneMatchScore("L04", "short_35ft", 1.8, 0.35, -0.10, -0.05, 0.95),
            ),
            excluded_lanes=(
                ExcludedMaintenanceLane("L03", "sport_flat", 180, 240, "MAINT_WINDOW_CONFLICT", "oiling"),
            ),
        )

    def test_commit_and_inspect_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "log.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap = vault.get_active_snapshot()

            receipt = log_svc.commit_receipt(self._rerank_result(snap.policy_version, snap.config_hash))
            self.assertEqual(receipt.status, "COMMITTED")
            self.assertEqual(receipt.selected_lane_ids, ("L01", "L04"))
            self.assertEqual(receipt.excluded_lane_ids, ("L03",))

            report = log_svc.inspect_ledger()
            self.assertEqual(report.total_receipts, 1)
            self.assertEqual(report.stale_stage_names, ())
            summary = log_svc.summarize_pattern_and_exclusion_stats()
            self.assertEqual(summary["inspected_receipts"], 1)
            self.assertEqual(summary["exclusion_reason_counts"]["MAINT_WINDOW_CONFLICT"], 1)

    def test_stale_config_hash_commit_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "log.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap1 = vault.get_active_snapshot()
            stale_result = self._rerank_result(snap1.policy_version, snap1.config_hash)

            vault.rotate_policy({"temperature": 1.75}, expected_version=snap1.policy_version)
            with self.assertRaises(StaleConfigHashError) as ctx:
                log_svc.commit_receipt(stale_result)
            self.assertEqual(ctx.exception.code, "STALE_CONFIG_HASH")

    def test_ledger_reports_invalidated_log_stage_after_policy_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "log.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap1 = vault.get_active_snapshot()
            log_svc.commit_receipt(self._rerank_result(snap1.policy_version, snap1.config_hash))

            vault.rotate_policy({"top_k": 3}, expected_version=snap1.policy_version)
            report = log_svc.inspect_ledger()
            self.assertIn("lane_rank_log", report.stale_stage_names)

    def test_empty_final_lanes_commits_empty_slate_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "log.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap = vault.get_active_snapshot()
            empty_res = MaintenanceRerankResult(
                request_id="req-empty",
                policy_version=snap.policy_version,
                config_hash=snap.config_hash,
                cache_status="COMPUTED",
                session_start_min=180,
                session_end_min=210,
                final_lanes=(),
                excluded_lanes=(),
            )
            receipt = log_svc.commit_receipt(empty_res)
            self.assertEqual(receipt.status, "EMPTY_SLATE")

    def test_atomic_snapshot_export_contains_receipts_and_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = AlleyStore(tmp / "log.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap = vault.get_active_snapshot()
            log_svc.commit_receipt(self._rerank_result(snap.policy_version, snap.config_hash))
            out_path = store.export_snapshot(tmp / "exports/alley_snapshot.json")
            self.assertTrue(out_path.is_file())
            content = out_path.read_text(encoding="utf-8")
            self.assertIn(snap.config_hash, content)
            self.assertIn("req-log-1", content)

    def test_degraded_store_receipt_marks_degraded_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            store = AlleyStore(blocker / "nested.sqlite")
            vault = AlleyPolicyVaultService(store)
            log_svc = LaneRankLogService(store)
            snap = vault.get_active_snapshot()
            receipt = log_svc.commit_receipt(self._rerank_result(snap.policy_version, snap.config_hash))
            self.assertEqual(receipt.status, "DEGRADED_STORE")


if __name__ == "__main__":
    unittest.main()
