"""Robust probe-spike isolation and persistent mid-lane oil-film wear screening.

Design goals driven by the alley contract:

1. Newly laid lanes share identical oil readings. A *single* probe tip spike must be
   isolated with breakdown-point-robust statistics (median / MAD) instead of inflating
   the Welford variance, so the other lanes' standardized scores and softmax match
   probabilities stay bit-identical.
2. A zero-spread (zero-variance) feature column is explicitly guarded: finite
   statistics are still emitted and no division by zero can occur.
3. Wear is a *time-series* phenomenon. Mann-Kendall tau plus the Theil-Sen median slope
   distinguish a one-off noisy reading from a persistent thinning trend; only the latter
   produces a recommendation downgrade, and every downgrade carries a reason string with
   the evidence (point count, tau, slope).
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import median
from typing import Any, Mapping, Sequence

from bowling_lane_rank.bowler_ctx_prep.contracts import CandidateLane

from .contracts import (
    OIL_FEATURE_NAMES,
    RobustFeatureStats,
    SpikeVerdict,
    TelemetryGuardPolicy,
    TelemetryGuardReport,
    WearTrendVerdict,
)


def _finite_float(value: Any, field_name: str) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value in telemetry field {field_name}: {x!r}")
    return x


def median_absolute_deviation(values: Sequence[float]) -> float:
    """Median of absolute deviations from the median (MAD), always >= 0."""
    if not values:
        return 0.0
    med = median(values)
    return median(abs(x - med) for x in values)


def compute_robust_feature_stats(
    values: Sequence[float],
    feature_name: str,
    eps: float = 1e-12,
) -> RobustFeatureStats:
    """Compute median and a robust scale with a zero-spread guard.

    The scale is the median absolute deviation. When MAD collapses to zero (a constant
    column or a single outlier amid identical readings), the mean absolute deviation
    around the median is used as a fallback; if that is also zero, the scale is floored
    at ``eps`` so every robust z-score remains finite.
    """
    count = len(values)
    if count == 0:
        return RobustFeatureStats(
            feature_name=feature_name,
            count=0,
            median=0.0,
            mad=0.0,
            robust_scale=eps,
            zero_spread_guarded=True,
        )

    med = float(median(values))
    mad = float(median_absolute_deviation(values))
    if mad > 0.0:
        scale = mad
        zero_guarded = False
    else:
        mean_abs_dev = sum(abs(x - med) for x in values) / count
        scale = mean_abs_dev if mean_abs_dev > 0.0 else eps
        zero_guarded = True
    return RobustFeatureStats(
        feature_name=feature_name,
        count=count,
        median=med,
        mad=mad,
        robust_scale=float(scale),
        zero_spread_guarded=zero_guarded,
    )


def _extract_feature_column(lane: CandidateLane, feature_name: str) -> float:
    return float(getattr(lane, feature_name))


def clean_probe_spikes(
    candidates: Sequence[CandidateLane],
    policy: TelemetryGuardPolicy | None = None,
    eps: float = 1e-12,
) -> tuple[tuple[CandidateLane, ...], TelemetryGuardReport]:
    """Replace isolated probe spikes with the robust median, lane by lane.

    Returns a cleaned candidate tuple plus a guard report. Only values flagged as spikes
    are rewritten; every non-spiked lane is returned as the exact same object so its
    downstream z-scores and calibrated probabilities cannot change.
    """
    guard_policy = policy or TelemetryGuardPolicy()
    lane_list = list(candidates)
    n_lanes = len(lane_list)
    base_report = TelemetryGuardReport(status_code="OK", policy_snapshot=guard_policy)

    if n_lanes == 0:
        return (), replace(
            base_report,
            status_code="EMPTY_TELEMETRY_BATCH",
            warnings=("EMPTY_TELEMETRY_BATCH",),
        )

    if n_lanes < guard_policy.min_spike_batch_size:
        # With too few lanes the breakdown point of the median is too low to trust.
        return tuple(lane_list), replace(
            base_report,
            status_code="SKIPPED_SMALL_BATCH",
            warnings=(f"PROBE_GUARD_SKIPPED:batch_size={n_lanes}",),
        )

    max_spikes = max(1, int(math.floor(guard_policy.max_spike_fraction * n_lanes)))
    robust_stats: list[RobustFeatureStats] = []
    verdicts: list[SpikeVerdict] = []
    warnings: list[str] = []
    # Per-lane overrides collected as feature-name -> cleaned value.
    overrides: dict[str, dict[str, float]] = {}

    for feature_name in OIL_FEATURE_NAMES:
        column = [_extract_feature_column(lane, feature_name) for lane in lane_list]
        stats = compute_robust_feature_stats(column, feature_name, eps=eps)
        robust_stats.append(stats)

        spike_indices: list[int] = []
        for idx, raw in enumerate(column):
            robust_z = (raw - stats.median) / stats.robust_scale
            is_spike = (
                not stats.zero_spread_guarded
                and abs(robust_z) >= guard_policy.robust_z_threshold
            ) or (
                stats.zero_spread_guarded
                and stats.mad == 0.0
                and raw != stats.median
            )
            if is_spike and len(spike_indices) < max_spikes:
                spike_indices.append(idx)
                verdicts.append(
                    SpikeVerdict(
                        lane_id=lane_list[idx].lane_id,
                        feature_name=feature_name,
                        raw_value=raw,
                        cleaned_value=stats.median,
                        robust_z=robust_z,
                        is_spike=True,
                        replaced=True,
                        reason_code="PROBE_SPIKE_ISOLATED",
                    )
                )
                overrides.setdefault(lane_list[idx].lane_id, {})[feature_name] = stats.median
            else:
                verdicts.append(
                    SpikeVerdict(
                        lane_id=lane_list[idx].lane_id,
                        feature_name=feature_name,
                        raw_value=raw,
                        cleaned_value=raw,
                        robust_z=robust_z,
                        is_spike=False,
                        replaced=False,
                        reason_code=(
                            "ZERO_SPREAD_CONSTANT"
                            if stats.zero_spread_guarded and raw == stats.median
                            else "NOMINAL"
                        ),
                    )
                )

        if stats.zero_spread_guarded and stats.mad == 0.0:
            warnings.append(f"ZERO_VARIANCE_FEATURE:{feature_name}")
        if spike_indices:
            warnings.append(
                "PROBE_SPIKE_ISOLATED:"
                + ",".join(lane_list[i].lane_id for i in spike_indices)
                + f":{feature_name}"
            )

    cleaned_lanes: list[CandidateLane] = []
    for lane in lane_list:
        patch = overrides.get(lane.lane_id)
        if patch:
            cleaned_lanes.append(replace(lane, **patch))
        else:
            cleaned_lanes.append(lane)

    cleaned_ids = tuple(overrides.keys())
    status = "SPIKES_ISOLATED" if cleaned_ids else (
        "DEGRADED_ZERO_SPREAD" if any(s.zero_spread_guarded for s in robust_stats) else "OK"
    )
    report = replace(
        base_report,
        status_code=status,
        robust_stats=tuple(robust_stats),
        spike_verdicts=tuple(verdicts),
        cleaned_lane_ids=cleaned_ids,
        warnings=tuple(dict.fromkeys(warnings)),
    )
    return tuple(cleaned_lanes), report


def mann_kendall_s(values: Sequence[float]) -> int:
    """Mann-Kendall S statistic: sum over pairs of sign(x_j - x_i)."""
    s_stat = 0
    size = len(values)
    for i in range(size - 1):
        xi = values[i]
        for j in range(i + 1, size):
            diff = values[j] - xi
            if diff > 0:
                s_stat += 1
            elif diff < 0:
                s_stat -= 1
    return s_stat


def kendall_tau_simple(values: Sequence[float]) -> tuple[int, float]:
    """Return Mann-Kendall S and Kendall's tau-b (ties handled via pair counts)."""
    size = len(values)
    if size < 2:
        return 0, 0.0
    s_stat = mann_kendall_s(values)
    tie_x = 0
    counts: dict[float, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    for cnt in counts.values():
        tie_x += cnt * (cnt - 1) // 2
    total_pairs = size * (size - 1) // 2
    denom0 = total_pairs - tie_x
    tau = (s_stat / denom0) if denom0 > 0 else 0.0
    return s_stat, float(tau)


def theil_sen_slope(values: Sequence[float]) -> float:
    """Median of all pairwise slopes (x index is the implicit time step)."""
    pair_slopes: list[float] = []
    size = len(values)
    for i in range(size - 1):
        for j in range(i + 1, size):
            pair_slopes.append((values[j] - values[i]) / (j - i))
    if not pair_slopes:
        return 0.0
    return float(median(pair_slopes))


def screen_lane_wear(
    lane_id: str,
    midlane_series: Sequence[float],
    policy: TelemetryGuardPolicy,
) -> WearTrendVerdict:
    """Decide whether one lane shows persistent mid-lane oil-film thinning.

    A downgrade requires all of: enough history points, a monotone-enough negative
    Mann-Kendall tau, and a negative Theil-Sen slope exceeding the absolute floor. A
    single dip (or a one-off probe spike amid flat readings) never qualifies.
    """
    points = [_finite_float(v, f"midlane_series:{lane_id}") for v in midlane_series]
    count = len(points)
    if count < policy.wear_history_min_points:
        return WearTrendVerdict(
            lane_id=lane_id,
            point_count=count,
            mann_kendall_s=0,
            kendall_tau=0.0,
            theil_sen_slope=0.0,
            relative_slope=0.0,
            is_wearing=False,
            severity="INSUFFICIENT_HISTORY",
            downgrade_penalty_logit=0.0,
            reason_code="WEAR_SCREEN_INSUFFICIENT_HISTORY",
            detail=f"need >= {policy.wear_history_min_points} readings, got {count}",
        )

    s_stat, tau = kendall_tau_simple(points)
    slope = theil_sen_slope(points)
    level = abs(median(points))
    relative_slope = abs(slope) / level if level > 0.0 else abs(slope)

    monotone_enough = tau <= -abs(policy.wear_mk_tau_threshold)
    thinning = slope <= -policy.wear_abs_slope_min
    wearing = monotone_enough and thinning

    if not wearing:
        return WearTrendVerdict(
            lane_id=lane_id,
            point_count=count,
            mann_kendall_s=s_stat,
            kendall_tau=tau,
            theil_sen_slope=slope,
            relative_slope=relative_slope,
            is_wearing=False,
            severity="NOMINAL",
            downgrade_penalty_logit=0.0,
            reason_code="WEAR_SCREEN_NOMINAL",
            detail=(
                f"tau={tau:.4f} above downgrade threshold "
                f"{-abs(policy.wear_mk_tau_threshold):.4f} or slope={slope:.6f} not thinning"
            ),
        )

    severe = relative_slope >= policy.severe_wear_relative_slope
    severity = "SEVERE" if severe else "EARLY"
    penalty = (
        policy.severe_wear_penalty_logit if severe else policy.wear_penalty_logit
    )
    return WearTrendVerdict(
        lane_id=lane_id,
        point_count=count,
        mann_kendall_s=s_stat,
        kendall_tau=tau,
        theil_sen_slope=slope,
        relative_slope=relative_slope,
        is_wearing=True,
        severity=severity,
        downgrade_penalty_logit=penalty,
        reason_code="MIDLANE_WEAR_DOWNGRADE",
        detail=(
            f"{severity.lower()} mid-lane thinning over {count} readings: "
            f"tau={tau:.4f}, theil_sen_slope={slope:.6f}/step, "
            f"relative_slope={relative_slope:.5f}, penalty=-{penalty}"
        ),
    )


def screen_wear_history(
    telemetry_history: Mapping[str, Sequence[float]],
    policy: TelemetryGuardPolicy | None = None,
) -> tuple[WearTrendVerdict, ...]:
    """Run wear screening over a mapping of lane_id -> chronological mid-lane readings."""
    guard_policy = policy or TelemetryGuardPolicy()
    verdicts: list[WearTrendVerdict] = []
    for lane_id in sorted(telemetry_history):
        series = telemetry_history[lane_id]
        if not isinstance(series, (list, tuple)):
            raise ValueError(f"telemetry_history[{lane_id!r}] must be a list/tuple of readings")
        verdicts.append(screen_lane_wear(lane_id, list(series), guard_policy))
    return tuple(verdicts)


def merge_wear_verdicts_into_report(
    report: TelemetryGuardReport,
    wear_verdicts: Sequence[WearTrendVerdict],
) -> TelemetryGuardReport:
    """Attach time-series wear verdicts and derive the lane-level penalty map."""
    penalties: dict[str, float] = {}
    warnings: list[str] = list(report.warnings)
    downgraded: list[str] = []
    for verdict in wear_verdicts:
        if verdict.is_wearing:
            penalties[verdict.lane_id] = verdict.downgrade_penalty_logit
            downgraded.append(verdict.lane_id)
            warnings.append(f"{verdict.reason_code}:{verdict.lane_id}:{verdict.severity}")
    status = report.status_code
    if downgraded and status == "OK":
        status = "WEAR_DOWNGRADED"
    elif downgraded:
        status = f"{status}_AND_WEAR_DOWNGRADED"
    return replace(
        report,
        wear_verdicts=tuple(wear_verdicts),
        downgraded_lane_ids=tuple(downgraded),
        wear_penalties=penalties,
        warnings=tuple(dict.fromkeys(warnings)),
        status_code=status,
    )
