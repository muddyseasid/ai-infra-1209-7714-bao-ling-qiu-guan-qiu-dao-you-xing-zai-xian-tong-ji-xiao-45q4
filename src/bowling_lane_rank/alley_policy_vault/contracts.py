"""Contracts for alley ranking policies, maintenance windows, and policy rotation events."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MaintenanceWindow:
    """Half-open [start_min, end_min) lane oiler or pinsetter maintenance window."""

    lane_id: str
    start_min: int
    end_min: int
    reason: str


@dataclass(frozen=True)
class AlleyPolicySnapshot:
    """Active versioned policy snapshot published by alley_policy_vault."""

    policy_version: int
    config_hash: str
    temperature: float
    top_k: int
    max_consecutive_pattern: int
    variance_eps: float
    pattern_quotas: dict[str, float]
    maintenance_windows: tuple[MaintenanceWindow, ...]
    updated_at: str


@dataclass(frozen=True)
class PolicyRotationResult:
    """Result of rotating an alley policy and invalidating downstream stages."""

    previous_version: int
    previous_config_hash: str
    snapshot: AlleyPolicySnapshot
    invalidated_stages: tuple[str, ...] = field(default_factory=tuple)
    status_code: str = "POLICY_ROTATED"
