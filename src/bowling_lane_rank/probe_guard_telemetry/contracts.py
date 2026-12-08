"""Data contracts for robust probe-spike isolation and mid-lane oil wear trend detection.

The guard is an explicit pre-stage ahead of Welford standardization:

* Cross-lane robust cleaning (median + median absolute deviation) rewrites only the
  isolated spiked sample of *one* lane, leaving every other lane's feature value, and
  therefore its standardized vector / softmax probability, untouched.
* Time-series Mann-Kendall + Theil-Sen screening separates a one-off probe spike from
  persistent mid-lane oil-film thinning; only the latter lowers recommendation priority.
"""

from __future__ import annotations

from dataclasses import dataclass, field


OIL_FEATURE_NAMES = (
    "head_units",
    "midlane_ratio",
    "backend_friction",
    "topography_tilt",
)


@dataclass(frozen=True)
class TelemetryGuardPolicy:
    """Tunable thresholds governing spike isolation and wear downgrade decisions."""

    robust_z_threshold: float = 3.5
    max_spike_fraction: float = 0.25
    min_spike_batch_size: int = 4
    wear_history_min_points: int = 5
    wear_mann_kendall_min_points: int = 5
    wear_mk_tau_threshold: float = 0.6
    wear_abs_slope_min: float = 1e-4
    wear_penalty_logit: float = 1.25
    severe_wear_penalty_logit: float = 2.5
    severe_wear_relative_slope: float = 0.02
    midlane_feature: str = "midlane_ratio"


@dataclass(frozen=True)
class RobustFeatureStats:
    """Median/MAD summary for one oil-film feature across a candidate batch."""

    feature_name: str
    count: int
    median: float
    mad: float
    robust_scale: float
    zero_spread_guarded: bool


@dataclass(frozen=True)
class SpikeVerdict:
    """Per-lane, per-feature result of robust spike screening."""

    lane_id: str
    feature_name: str
    raw_value: float
    cleaned_value: float
    robust_z: float
    is_spike: bool
    replaced: bool
    reason_code: str


@dataclass(frozen=True)
class WearTrendVerdict:
    """Time-series wear verdict for a single lane's mid-lane oil-film readings."""

    lane_id: str
    point_count: int
    mann_kendall_s: int
    kendall_tau: float
    theil_sen_slope: float
    relative_slope: float
    is_wearing: bool
    severity: str
    downgrade_penalty_logit: float
    reason_code: str
    detail: str


@dataclass(frozen=True)
class TelemetryGuardReport:
    """Full output of the telemetry guard stage for one ranking request."""

    status_code: str
    policy_snapshot: TelemetryGuardPolicy
    robust_stats: tuple[RobustFeatureStats, ...] = field(default_factory=tuple)
    spike_verdicts: tuple[SpikeVerdict, ...] = field(default_factory=tuple)
    wear_verdicts: tuple[WearTrendVerdict, ...] = field(default_factory=tuple)
    cleaned_lane_ids: tuple[str, ...] = field(default_factory=tuple)
    downgraded_lane_ids: tuple[str, ...] = field(default_factory=tuple)
    wear_penalties: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)
