"""Oil-pattern diversification subsystem using Largest Remainder quotas and sliding-window dispersion."""

from .contracts import DiversifiedLaneSlate, PatternQuotaAllocation
from .service import allocate_largest_remainder_quotas, diversify_lanes

__all__ = [
    "DiversifiedLaneSlate",
    "PatternQuotaAllocation",
    "allocate_largest_remainder_quotas",
    "diversify_lanes",
]
