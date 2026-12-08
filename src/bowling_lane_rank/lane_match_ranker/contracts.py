"""Data contracts for lane compatibility scoring, shifted Softmax calibration, and batch inference."""

from __future__ import annotations

from dataclasses import dataclass, field

from bowling_lane_rank.bowler_ctx_prep.contracts import BowlerContext, CandidateLane
from bowling_lane_rank.oilfilm_welford_norm.contracts import OilFeatureVector


@dataclass(frozen=True)
class LaneMatchScore:
    """Single lane compatibility score and calibrated probability."""

    lane_id: str
    oil_pattern: str
    raw_logit: float
    calibrated_prob: float
    pattern_bonus: float
    rev_friction_fit: float
    pinsetter_health: float
    wear_penalty_logit: float = 0.0
    wear_reason_code: str = ""
    wear_detail: str = ""

    @property
    def effective_logit(self) -> float:
        """Ranking logit after persistent mid-lane wear downgrade (raw score stays auditable)."""
        return self.raw_logit - self.wear_penalty_logit


@dataclass(frozen=True)
class LaneRankingSlate:
    """Ranked lane slate bound to the active policy config_hash."""

    request_id: str
    policy_version: int
    config_hash: str
    cache_status: str
    scores: tuple[LaneMatchScore, ...]
    logsumexp_value: float
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PaddedLaneRequest:
    """Single request item with explicit valid-lane mask for batch-invariant scoring."""

    context: BowlerContext
    candidates: tuple[CandidateLane, ...]
    vectors: tuple[OilFeatureVector, ...]
    valid_mask: tuple[bool, ...]
