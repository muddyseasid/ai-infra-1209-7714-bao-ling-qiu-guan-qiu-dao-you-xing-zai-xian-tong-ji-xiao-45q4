"""Robust probe-spike isolation and mid-lane oil-film wear trend screening subsystem."""

from .contracts import (
    RobustFeatureStats,
    SpikeVerdict,
    TelemetryGuardPolicy,
    TelemetryGuardReport,
    WearTrendVerdict,
)
from .service import (
    clean_probe_spikes,
    compute_robust_feature_stats,
    kendall_tau_simple,
    mann_kendall_s,
    median_absolute_deviation,
    merge_wear_verdicts_into_report,
    screen_lane_wear,
    screen_wear_history,
    theil_sen_slope,
)

__all__ = [
    "RobustFeatureStats",
    "SpikeVerdict",
    "TelemetryGuardPolicy",
    "TelemetryGuardReport",
    "WearTrendVerdict",
    "clean_probe_spikes",
    "compute_robust_feature_stats",
    "kendall_tau_simple",
    "mann_kendall_s",
    "median_absolute_deviation",
    "merge_wear_verdicts_into_report",
    "screen_lane_wear",
    "screen_wear_history",
    "theil_sen_slope",
]
