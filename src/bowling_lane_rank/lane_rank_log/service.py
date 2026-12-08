"""Receipt logging service validating config_hash freshness before SQLite persistence."""

from __future__ import annotations

import hashlib
from typing import Any

from bowling_lane_rank.alley_store import AlleyStore, StaleConfigHashError
from bowling_lane_rank.oiler_maint_rerank.contracts import MaintenanceRerankResult

from .contracts import LaneRankReceipt, ReceiptLedgerReport


def _derive_receipt_id(request_id: str, config_hash: str, lane_ids: list[str]) -> str:
    seed = f"{request_id}:{config_hash}:{','.join(lane_ids)}"
    return "rcpt-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


class LaneRankLogService:
    """Persists lane ranking receipts and tracks downstream config_hash validity."""

    STAGE_NAME = "lane_rank_log"

    def __init__(self, store: AlleyStore) -> None:
        self.store = store

    def commit_receipt(self, rerank_result: MaintenanceRerankResult) -> LaneRankReceipt:
        """Persist final rerank receipt; fails with StaleConfigHashError if policy rotated mid-flight."""
        active = self.store.get_active_policy()
        if rerank_result.config_hash != active.config_hash:
            raise StaleConfigHashError(rerank_result.config_hash, active.config_hash)

        selected_payload: list[dict[str, Any]] = [
            {
                "lane_id": lane.lane_id,
                "oil_pattern": lane.oil_pattern,
                "raw_logit": round(lane.raw_logit, 6),
                "calibrated_prob": round(lane.calibrated_prob, 6),
            }
            for lane in rerank_result.final_lanes
        ]
        excluded_payload: list[dict[str, Any]] = [
            {
                "lane_id": ex.lane_id,
                "reason_code": ex.reason_code,
                "window": [ex.window_start_min, ex.window_end_min],
                "detail": ex.detail,
            }
            for ex in rerank_result.excluded_lanes
        ]
        selected_ids = [lane.lane_id for lane in rerank_result.final_lanes]
        excluded_ids = [ex.lane_id for ex in rerank_result.excluded_lanes]
        receipt_id = _derive_receipt_id(rerank_result.request_id, rerank_result.config_hash, selected_ids)

        status = "EMPTY_SLATE" if not selected_ids else ("DEGRADED_STORE" if self.store.degraded_mode else "COMMITTED")
        saved = self.store.record_receipt(
            receipt_id=receipt_id,
            request_id=rerank_result.request_id,
            expected_config_hash=rerank_result.config_hash,
            status=status,
            selected_lanes=selected_payload,
            excluded_lanes=excluded_payload,
        )
        self.store.upsert_stage_cache(
            stage_name=self.STAGE_NAME,
            config_hash=active.config_hash,
            policy_version=active.policy_version,
            payload={
                "last_receipt_id": receipt_id,
                "request_id": rerank_result.request_id,
                "selected_count": len(selected_ids),
            },
        )
        return LaneRankReceipt(
            receipt_id=str(saved["receipt_id"]),
            request_id=str(saved["request_id"]),
            policy_version=int(saved["policy_version"]),
            config_hash=str(saved["config_hash"]),
            status=str(saved["status"]),
            selected_lane_ids=tuple(selected_ids),
            excluded_lane_ids=tuple(excluded_ids),
            created_at=str(saved["created_at"]),
        )

    def inspect_ledger(self, limit: int = 20) -> ReceiptLedgerReport:
        """Read current receipt history and identify any invalidated downstream stage caches."""
        active = self.store.get_active_policy()
        raw_rows = self.store.list_receipts(limit=limit)
        receipts = tuple(
            LaneRankReceipt(
                receipt_id=str(r["receipt_id"]),
                request_id=str(r["request_id"]),
                policy_version=int(r["policy_version"]),
                config_hash=str(r["config_hash"]),
                status=str(r["status"]),
                selected_lane_ids=tuple(str(item["lane_id"]) for item in r["selected_lanes"]),
                excluded_lane_ids=tuple(str(item["lane_id"]) for item in r["excluded_lanes"]),
                created_at=str(r["created_at"]),
            )
            for r in raw_rows
        )
        stale_stages: list[str] = []
        for stage in AlleyStore.DOWNSTREAM_STAGES:
            entry = self.store.get_stage_cache(stage)
            if entry is not None and (
                entry["status"] != "VALID" or entry["bound_config_hash"] != active.config_hash
            ):
                stale_stages.append(stage)

        return ReceiptLedgerReport(
            total_receipts=len(receipts),
            active_policy_version=active.policy_version,
            active_config_hash=active.config_hash,
            degraded_mode=self.store.degraded_mode,
            receipts=receipts,
            stale_stage_names=tuple(stale_stages),
        )

    def summarize_pattern_and_exclusion_stats(self, limit: int = 50) -> dict[str, Any]:
        """Aggregate persisted ranking receipts by oil pattern, policy version, and maintenance exclusions."""
        active = self.store.get_active_policy()
        rows = self.store.list_receipts(limit=limit)
        pattern_counts: dict[str, int] = {}
        exclusion_counts: dict[str, int] = {}
        version_counts: dict[int, int] = {}
        stale_receipt_count = 0

        for row in rows:
            ver = int(row["policy_version"])
            version_counts[ver] = version_counts.get(ver, 0) + 1
            if str(row["config_hash"]) != active.config_hash:
                stale_receipt_count += 1
            for lane in row["selected_lanes"]:
                pat = str(lane.get("oil_pattern") or "unknown")
                pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
            for ex in row["excluded_lanes"]:
                reason = str(ex.get("reason_code") or "UNKNOWN")
                exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1

        return {
            "active_policy_version": active.policy_version,
            "active_config_hash": active.config_hash,
            "inspected_receipts": len(rows),
            "stale_version_receipts": stale_receipt_count,
            "selected_pattern_counts": dict(sorted(pattern_counts.items())),
            "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
            "receipts_by_policy_version": dict(sorted(version_counts.items())),
        }

    def export_audit_bundle(self, output_path: str | Path) -> dict[str, Any]:
        """Atomically export full store snapshot along with aggregated receipt statistics."""
        dest = self.store.export_snapshot(output_path)
        summary = self.summarize_pattern_and_exclusion_stats(limit=50)
        return {
            "snapshot_path": str(dest),
            "summary": summary,
        }

    def verify_receipt_lineage(self, receipt_id: str) -> dict[str, Any]:
        """Verify a persisted receipt against active policy version and recompute its deterministic ID."""
        active = self.store.get_active_policy()
        rows = self.store.list_receipts(limit=100)
        for row in rows:
            if str(row["receipt_id"]) == receipt_id:
                lane_ids = [str(item["lane_id"]) for item in row["selected_lanes"]]
                recomputed = _derive_receipt_id(str(row["request_id"]), str(row["config_hash"]), lane_ids)
                return {
                    "found": True,
                    "receipt_id": receipt_id,
                    "id_consistent": recomputed == receipt_id,
                    "matches_active_policy": str(row["config_hash"]) == active.config_hash,
                    "policy_version": int(row["policy_version"]),
                }
        return {"found": False, "receipt_id": receipt_id, "id_consistent": False, "matches_active_policy": False}
