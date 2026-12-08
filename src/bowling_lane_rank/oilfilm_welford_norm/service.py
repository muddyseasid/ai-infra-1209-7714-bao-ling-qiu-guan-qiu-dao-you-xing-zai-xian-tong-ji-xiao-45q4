"""One-pass Welford variance reduction and zero-variance guarded feature standardization."""

from __future__ import annotations

import math
from typing import Iterable

from bowling_lane_rank.bowler_ctx_prep.contracts import CandidateLane

from .contracts import (
    OIL_FEATURE_NAMES,
    NormalizedOilFrame,
    OilFeatureStats,
    OilFeatureVector,
)


def compute_welford_stats(values: Iterable[float], feature_name: str, eps: float = 1e-8) -> OilFeatureStats:
    """Compute exact one-pass Welford mean and population variance with eps inside sqrt(var + eps)."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be positive and finite, got {eps}")

    count = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        x = float(val)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite value in feature {feature_name}: {x}")
        count += 1
        delta = x - mean
        mean += delta / count
        delta2 = x - mean
        m2 += delta * delta2

    if count == 0:
        return OilFeatureStats(
            feature_name=feature_name,
            count=0,
            mean=0.0,
            variance=0.0,
            std_with_eps=math.sqrt(eps),
            zero_variance_guarded=True,
        )

    variance = max(0.0, m2 / count)
    zero_guarded = variance <= 1e-15
    std_with_eps = math.sqrt(variance + eps)
    return OilFeatureStats(
        feature_name=feature_name,
        count=count,
        mean=mean,
        variance=variance,
        std_with_eps=std_with_eps,
        zero_variance_guarded=zero_guarded,
    )


def _extract_lane_features(lane: CandidateLane) -> tuple[float, float, float, float]:
    return (
        lane.head_units,
        lane.midlane_ratio,
        lane.backend_friction,
        lane.topography_tilt,
    )


def normalize_oil_profiles(
    candidates: tuple[CandidateLane, ...] | list[CandidateLane],
    eps: float = 1e-8,
    reference_stats: tuple[OilFeatureStats, ...] | None = None,
) -> NormalizedOilFrame:
    """Standardize lane oil-film features using Welford reduction or locked reference baselines."""
    lane_list = list(candidates)
    if not lane_list:
        empty_stats = tuple(
            OilFeatureStats(name, 0, 0.0, 0.0, math.sqrt(eps), True)
            for name in OIL_FEATURE_NAMES
        )
        return NormalizedOilFrame(
            eps=eps,
            stats=empty_stats,
            vectors=(),
            warnings=("EMPTY_OIL_BATCH",),
            status_code="EMPTY",
        )

    raw_matrix = [_extract_lane_features(lane) for lane in lane_list]
    if reference_stats is not None:
        if len(reference_stats) != len(OIL_FEATURE_NAMES):
            raise ValueError(f"Expected {len(OIL_FEATURE_NAMES)} reference stats, got {len(reference_stats)}")
        stats = tuple(reference_stats)
    else:
        stats = tuple(
            compute_welford_stats((row[col] for row in raw_matrix), OIL_FEATURE_NAMES[col], eps=eps)
            for col in range(len(OIL_FEATURE_NAMES))
        )

    zero_cols = [s.feature_name for s in stats if s.zero_variance_guarded]
    warnings: list[str] = []
    if zero_cols:
        warnings.append(f"ZERO_VARIANCE_FEATURE:{','.join(zero_cols)}")

    vectors: list[OilFeatureVector] = []
    for lane, raw_vals in zip(lane_list, raw_matrix):
        z_vals: list[float] = []
        for col, raw_x in enumerate(raw_vals):
            st = stats[col]
            if st.zero_variance_guarded:
                # Centering removes huge offsets before dividing by sqrt(var + eps)
                z = (raw_x - st.mean) / st.std_with_eps
                if abs(z) < 1e-12:
                    z = 0.0
            else:
                z = (raw_x - st.mean) / st.std_with_eps
            z_vals.append(z)

        vectors.append(
            OilFeatureVector(
                lane_id=lane.lane_id,
                oil_pattern=lane.oil_pattern,
                raw_values=raw_vals,
                z_values=(z_vals[0], z_vals[1], z_vals[2], z_vals[3]),
                zero_variance_features=tuple(zero_cols),
            )
        )

    return NormalizedOilFrame(
        eps=eps,
        stats=stats,
        vectors=tuple(vectors),
        warnings=tuple(warnings),
        status_code="DEGRADED_ZERO_VAR" if zero_cols else "OK",
    )


def build_locked_reference_stats(seed_baseline: dict[str, float], eps: float = 1e-8) -> tuple[OilFeatureStats, ...]:
    """Build single-sample locked reference stats from alley_seed.json so batch inference stays invariant."""
    mapping = (
        ("head_units", "head_units_mean", "head_units_std"),
        ("midlane_ratio", "midlane_ratio_mean", "midlane_ratio_std"),
        ("backend_friction", "backend_friction_mean", "backend_friction_std"),
        ("topography_tilt", "topography_tilt_mean", "topography_tilt_std"),
    )
    out: list[OilFeatureStats] = []
    for feat, mean_key, std_key in mapping:
        mean_val = float(seed_baseline.get(mean_key, 0.0))
        std_val = max(0.0, float(seed_baseline.get(std_key, 1.0)))
        var_val = std_val * std_val
        out.append(
            OilFeatureStats(
                feature_name=feat,
                count=1,
                mean=mean_val,
                variance=var_val,
                std_with_eps=math.sqrt(var_val + eps),
                zero_variance_guarded=var_val <= 1e-15,
            )
        )
    return tuple(out)
