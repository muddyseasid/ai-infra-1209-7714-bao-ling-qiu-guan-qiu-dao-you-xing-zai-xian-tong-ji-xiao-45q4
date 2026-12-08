"""Contracts for half-open oiler maintenance filtering and reranked lane slates."""

from __future__ import annotations

from dataclasses import dataclass, field

from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore


@dataclass(frozen=True)
class ExcludedMaintenanceLane:
    """Lane removed due to overlap with a half-open [start_min, end_min) maintenance window."""

    lane_id: str
    oil_pattern: str
    window_start_min: int
    window_end_min: int
    reason_code: str
    detail: str


@dataclass(frozen=True)
class MaintenanceRerankResult:
    """Final lane ranking slate after half-open maintenance window filtering and backfilling."""

    request_id: str
    policy_version: int
    config_hash: str
    cache_status: str
    session_start_min: int
    session_end_min: int
    final_lanes: tuple[LaneMatchScore, ...]
    excluded_lanes: tuple[ExcludedMaintenanceLane, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
