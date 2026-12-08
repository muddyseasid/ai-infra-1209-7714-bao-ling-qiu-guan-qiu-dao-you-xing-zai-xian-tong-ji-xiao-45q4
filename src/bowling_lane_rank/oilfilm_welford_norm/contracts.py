"""Contracts for Welford oil-film statistics and standardized feature vectors."""

from __future__ import annotations

from dataclasses import dataclass, field


OIL_FEATURE_NAMES = (
    "head_units",
    "midlane_ratio",
    "backend_friction",
    "topography_tilt",
)


@dataclass(frozen=True)
class OilFeatureStats:
    """One-pass Welford mean and variance summary for a single oil-film feature."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_with_eps: float
    zero_variance_guarded: bool


@dataclass(frozen=True)
class OilFeatureVector:
    """Standardized 4-D oil-film vector for a candidate lane."""

    lane_id: str
    oil_pattern: str
    raw_values: tuple[float, float, float, float]
    z_values: tuple[float, float, float, float]
    zero_variance_features: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class NormalizedOilFrame:
    """Full normalized batch output with per-feature Welford diagnostics."""

    eps: float
    stats: tuple[OilFeatureStats, ...]
    vectors: tuple[OilFeatureVector, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    status_code: str = "OK"
