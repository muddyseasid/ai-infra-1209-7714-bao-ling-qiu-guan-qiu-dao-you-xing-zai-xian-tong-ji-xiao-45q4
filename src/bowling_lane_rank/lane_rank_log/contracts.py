"""Contracts for persisted lane ranking receipts and ledger audit reports."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LaneRankReceipt:
    """Persisted ranking decision receipt bound to an active policy config_hash."""

    receipt_id: str
    request_id: str
    policy_version: int
    config_hash: str
    status: str
    selected_lane_ids: tuple[str, ...]
    excluded_lane_ids: tuple[str, ...]
    created_at: str


@dataclass(frozen=True)
class ReceiptLedgerReport:
    """Summary of recorded ranking receipts and stage cache freshness."""

    total_receipts: int
    active_policy_version: int
    active_config_hash: str
    degraded_mode: bool
    receipts: tuple[LaneRankReceipt, ...] = field(default_factory=tuple)
    stale_stage_names: tuple[str, ...] = field(default_factory=tuple)
