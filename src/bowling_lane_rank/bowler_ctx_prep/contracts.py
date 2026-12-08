"""Data contracts for bowler reservation requests and lane oil-film candidates."""

from __future__ import annotations

from dataclasses import dataclass, field


VALID_BOWLER_STYLES = ("stroker", "tweener", "cranker")
VALID_OIL_PATTERNS = ("house_shot", "sport_flat", "short_35ft", "long_45ft", "reverse_block")


@dataclass(frozen=True)
class BowlerContext:
    """Validated bowler booking context."""

    request_id: str
    bowler_id: str
    bowler_style: str
    rev_rate_rpm: float
    ball_speed_mph: float
    preferred_pattern: str
    session_start_min: int
    session_end_min: int
    top_k: int
    style_rev_factor: float


@dataclass(frozen=True)
class CandidateLane:
    """Validated lane candidate with oil-film telemetry."""

    lane_id: str
    oil_pattern: str
    head_units: float
    midlane_ratio: float
    backend_friction: float
    topography_tilt: float
    base_prior_logit: float
    pinsetter_health: float


@dataclass(frozen=True)
class RejectedCandidate:
    """Candidate lane filtered out during structural validation."""

    lane_id: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class PreparedContextBundle:
    """Output bundle from context preparation."""

    context: BowlerContext
    candidates: tuple[CandidateLane, ...]
    rejected: tuple[RejectedCandidate, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    status_code: str = "READY"
