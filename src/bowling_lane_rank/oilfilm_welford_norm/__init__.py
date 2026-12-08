"""Numerically stable Welford oil-film feature normalization subsystem."""

from .contracts import NormalizedOilFrame, OilFeatureStats, OilFeatureVector
from .service import compute_welford_stats, normalize_oil_profiles

__all__ = [
    "NormalizedOilFrame",
    "OilFeatureStats",
    "OilFeatureVector",
    "compute_welford_stats",
    "normalize_oil_profiles",
]
