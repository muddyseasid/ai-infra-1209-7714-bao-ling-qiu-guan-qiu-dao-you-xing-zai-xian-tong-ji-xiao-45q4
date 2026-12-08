"""Contracts for Largest Remainder oil-pattern quota allocation and diversified slates."""

from __future__ import annotations

from dataclasses import dataclass, field

from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore


@dataclass(frozen=True)
class PatternQuotaAllocation:
    """Integer slot budget allocated per oil pattern via Largest Remainder Method."""

    pattern: str
    weight: float
    exact_share: float
    allocated_slots: int
    remainder: float


@dataclass(frozen=True)
class DiversifiedLaneSlate:
    """Output slate after oil-pattern quota allocation and consecutive-run dispersion."""

    request_id: str
    target_k: int
    effective_k: int
    max_consecutive_pattern: int
    quotas: tuple[PatternQuotaAllocation, ...]
    selected_lanes: tuple[LaneMatchScore, ...]
    deferred_lanes: tuple[LaneMatchScore, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
