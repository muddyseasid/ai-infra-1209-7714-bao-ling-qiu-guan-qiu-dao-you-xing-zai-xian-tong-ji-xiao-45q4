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
    telemetry_guard_enabled: bool = True
    robust_z_threshold: float = 3.5
    max_spike_fraction: float = 0.25
    min_spike_batch_size: int = 4
    wear_history_min_points: int = 5
    wear_mk_tau_threshold: float = 0.6
    wear_abs_slope_min: float = 1e-4
    wear_penalty_logit: float = 1.25
    severe_wear_penalty_logit: float = 2.5
    severe_wear_relative_slope: float = 0.02


@dataclass(frozen=True)
class PolicyRotationResult:
    """Result of rotating an alley policy and invalidating downstream stages."""

    previous_version: int
    previous_config_hash: str
    snapshot: AlleyPolicySnapshot
    invalidated_stages: tuple[str, ...] = field(default_factory=tuple)
    status_code: str = "POLICY_ROTATED"
