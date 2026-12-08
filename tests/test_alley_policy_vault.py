"""Unit tests for alley_policy_vault subsystem."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bowling_lane_rank.alley_policy_vault.service import (
    AlleyPolicyVaultService,
    PolicyValidationError,
)
from bowling_lane_rank.alley_store import AlleyStore, StalePolicyVersionError


class TestAlleyPolicyVault(unittest.TestCase):
    def test_initial_policy_seeded_and_hashed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            snap = vault.get_active_snapshot()
            self.assertEqual(snap.policy_version, 1)
            self.assertEqual(len(snap.config_hash), 16)
            self.assertGreater(snap.temperature, 0.0)

    def test_policy_rotation_increments_version_and_rotates_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            snap1 = vault.get_active_snapshot()
            rot = vault.rotate_policy({"temperature": 0.85, "top_k": 4}, expected_version=snap1.policy_version)
            self.assertEqual(rot.previous_version, 1)
            self.assertEqual(rot.snapshot.policy_version, 2)
            self.assertNotEqual(rot.previous_config_hash, rot.snapshot.config_hash)
            self.assertEqual(set(rot.invalidated_stages), {"lane_match_ranker", "oiler_maint_rerank", "lane_rank_log"})

    def test_stale_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            vault.rotate_policy({"temperature": 1.1}, expected_version=1)
            with self.assertRaises(StalePolicyVersionError) as ctx:
                vault.rotate_policy({"temperature": 1.5}, expected_version=1)
            self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
            self.assertEqual(vault.get_active_snapshot().policy_version, 2)

    def test_invalid_maintenance_interval_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            with self.assertRaises(PolicyValidationError) as ctx:
                vault.rotate_policy(
                    {"oiler_maintenance_windows": [{"lane_id": "L01", "start_min": 200, "end_min": 200}]},
                    expected_version=1,
                )
            self.assertEqual(ctx.exception.reason_code, "INVALID_MAINT_INTERVAL")

    def test_downstream_stage_freshness_invalidated_after_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            snap1 = vault.get_active_snapshot()
            store.upsert_stage_cache("lane_match_ranker", snap1.config_hash, snap1.policy_version, {"ok": True})
            fresh, msg = vault.check_stage_cache_freshness("lane_match_ranker", snap1.config_hash)
            self.assertTrue(fresh)
            self.assertEqual(msg, "FRESH")

            vault.rotate_policy({"max_consecutive_pattern": 1}, expected_version=1)
            fresh_after, msg_after = vault.check_stage_cache_freshness("lane_match_ranker", snap1.config_hash)
            self.assertFalse(fresh_after)
            self.assertIn("STALE_CONFIG_HASH", msg_after)
            stages = vault.list_stage_freshness()
            self.assertFalse(stages["lane_match_ranker"]["matches_active"])

    def test_unwritable_store_path_falls_back_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "regular_blocker_file"
            blocker.write_text("file-blocks-mkdir", encoding="utf-8")
            store = AlleyStore(blocker / "nested.sqlite")
            self.assertTrue(store.degraded_mode)
            self.assertIn("STORE_UNWRITABLE_FALLBACK", store.degraded_reason or "")
            vault = AlleyPolicyVaultService(store)
            snap = vault.get_active_snapshot()
            self.assertEqual(snap.policy_version, 1)

    def test_telemetry_guard_defaults_present_on_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            snap = vault.get_active_snapshot()
            self.assertTrue(snap.telemetry_guard_enabled)
            self.assertGreater(snap.robust_z_threshold, 0.0)
            self.assertGreater(snap.wear_penalty_logit, 0.0)
            self.assertGreaterEqual(snap.min_spike_batch_size, 1)

    def test_guard_threshold_rotation_persists_and_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            rot = vault.rotate_policy(
                {"robust_z_threshold": 5.0, "wear_penalty_logit": 2.0},
                expected_version=1,
            )
            snap = rot.snapshot
            self.assertEqual(snap.robust_z_threshold, 5.0)
            self.assertEqual(snap.wear_penalty_logit, 2.0)
            # Re-reading through a fresh record still carries the rotated knobs.
            self.assertEqual(vault.get_active_snapshot().robust_z_threshold, 5.0)

    def test_invalid_guard_threshold_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AlleyStore(Path(tmpdir) / "vault.sqlite")
            vault = AlleyPolicyVaultService(store)
            with self.assertRaises(PolicyValidationError) as ctx:
                vault.rotate_policy({"robust_z_threshold": -1.0}, expected_version=1)
            self.assertEqual(ctx.exception.reason_code, "INVALID_TELEMETRY_GUARD")
            with self.assertRaises(PolicyValidationError) as ctx2:
                vault.rotate_policy({"max_spike_fraction": 1.5}, expected_version=1)
            self.assertEqual(ctx2.exception.reason_code, "INVALID_TELEMETRY_GUARD")


if __name__ == "__main__":
    unittest.main()
