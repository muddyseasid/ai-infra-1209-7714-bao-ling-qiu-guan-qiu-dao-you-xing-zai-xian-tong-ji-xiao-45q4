"""Batch-invariant lane match ranking and numerically stable shifted Softmax calibration."""

from __future__ import annotations

from .contracts import LaneMatchScore, LaneRankingSlate, PaddedLaneRequest
from .service import (
    LaneMatchRankerService,
    logsumexp_shifted,
    rank_padded_batch,
    softmax_shifted,
)

__all__ = [
    "LaneMatchRankerService",
    "LaneMatchScore",
    "LaneRankingSlate",
    "PaddedLaneRequest",
    "logsumexp_shifted",
    "rank_padded_batch",
    "softmax_shifted",
]
