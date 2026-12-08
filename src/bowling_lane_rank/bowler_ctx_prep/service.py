"""Validation and normalization logic for bowler requests and lane candidates."""

from __future__ import annotations

import math
from typing import Any

from .contracts import (
    VALID_BOWLER_STYLES,
    VALID_OIL_PATTERNS,
    BowlerContext,
    CandidateLane,
    PreparedContextBundle,
    RejectedCandidate,
)


class BowlerContextError(ValueError):
    """Raised when booking context fails structural validation."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message


def _coerce_finite_float(raw: Any, field_name: str, default: float | None = None) -> float:
    if raw is None:
        if default is not None:
            return default
        raise BowlerContextError("MISSING_NUMERIC_FIELD", f"Missing numeric field: {field_name}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BowlerContextError("INVALID_NUMERIC_FIELD", f"Invalid float for {field_name}: {raw!r}") from exc
    if not math.isfinite(val):
        raise BowlerContextError("NON_FINITE_NUMERIC", f"Non-finite value for {field_name}: {raw!r}")
    return val


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _compute_style_rev_factor(style: str, rev_rate: float, ball_speed: float) -> float:
    """Compute bowler rev-to-speed match ratio used in downstream scoring."""
    style_bias = {"stroker": 0.90, "tweener": 1.00, "cranker": 1.15}.get(style, 1.0)
    speed_safe = max(ball_speed, 8.0)
    ratio = (rev_rate / 320.0) * (16.0 / speed_safe) * style_bias
    return round(_clamp(ratio, 0.35, 2.25), 6)


def parse_bowler_context(raw_request: dict[str, Any]) -> tuple[BowlerContext, list[str]]:
    """Parse and validate a raw bowler reservation request."""
    if not isinstance(raw_request, dict):
        raise BowlerContextError("INVALID_REQUEST_PAYLOAD", "Request payload must be a JSON object.")

    request_id = str(raw_request.get("request_id") or "").strip()
    if not request_id:
        raise BowlerContextError("MISSING_REQUEST_ID", "request_id must be a non-empty string.")
    bowler_id = str(raw_request.get("bowler_id") or "anonymous-bowler").strip()

    warnings: list[str] = []
    style = str(raw_request.get("bowler_style") or "tweener").strip().lower()
    if style not in VALID_BOWLER_STYLES:
        warnings.append(f"UNKNOWN_BOWLER_STYLE:{style}")
        style = "tweener"

    preferred_pattern = str(raw_request.get("preferred_pattern") or "house_shot").strip().lower()
    if preferred_pattern not in VALID_OIL_PATTERNS:
        warnings.append(f"UNKNOWN_OIL_PATTERN:{preferred_pattern}")
        preferred_pattern = "house_shot"

    rev_rate = _coerce_finite_float(raw_request.get("rev_rate_rpm", 320.0), "rev_rate_rpm")
    if rev_rate < 80.0 or rev_rate > 650.0:
        warnings.append("CLAMPED_REV_RATE")
        rev_rate = _clamp(rev_rate, 80.0, 650.0)

    ball_speed = _coerce_finite_float(raw_request.get("ball_speed_mph", 16.0), "ball_speed_mph")
    if ball_speed < 9.0 or ball_speed > 24.0:
        warnings.append("CLAMPED_BALL_SPEED")
        ball_speed = _clamp(ball_speed, 9.0, 24.0)

    try:
        start_min = int(raw_request.get("session_start_min"))
        end_min = int(raw_request.get("session_end_min"))
    except (TypeError, ValueError) as exc:
        raise BowlerContextError("INVALID_TIME_WINDOW", "session_start_min and session_end_min must be integers.") from exc

    if start_min < 0 or end_min <= start_min:
        raise BowlerContextError(
            "INVALID_TIME_WINDOW",
            f"Half-open booking window [{start_min}, {end_min}) is empty or negative.",
        )

    raw_top_k = raw_request.get("top_k", 5)
    try:
        top_k = int(raw_top_k)
    except (TypeError, ValueError) as exc:
        raise BowlerContextError("INVALID_TOP_K", f"Invalid top_k: {raw_top_k!r}") from exc
    if top_k <= 0:
        raise BowlerContextError("INVALID_TOP_K", f"top_k must be positive, got {top_k}.")
    if top_k > 32:
        warnings.append("CLAMPED_TOP_K")
        top_k = 32

    ctx = BowlerContext(
        request_id=request_id,
        bowler_id=bowler_id,
        bowler_style=style,
        rev_rate_rpm=rev_rate,
        ball_speed_mph=ball_speed,
        preferred_pattern=preferred_pattern,
        session_start_min=start_min,
        session_end_min=end_min,
        top_k=top_k,
        style_rev_factor=_compute_style_rev_factor(style, rev_rate, ball_speed),
    )
    return ctx, warnings


def parse_candidate_lanes(raw_candidates: list[dict[str, Any]]) -> tuple[list[CandidateLane], list[RejectedCandidate], list[str]]:
    """Validate candidate lane entries, deduplicate lane_id deterministically, and isolate malformed rows."""
    if not isinstance(raw_candidates, list):
        raise BowlerContextError("INVALID_CANDIDATES", "candidates must be a list of lane objects.")

    accepted: list[CandidateLane] = []
    rejected: list[RejectedCandidate] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(raw_candidates):
        if not isinstance(row, dict):
            rejected.append(RejectedCandidate(f"row-{idx}", "MALFORMED_LANE_ROW", "Row is not a JSON object."))
            continue
        lane_id = str(row.get("lane_id") or "").strip()
        if not lane_id:
            rejected.append(RejectedCandidate(f"row-{idx}", "MISSING_LANE_ID", "lane_id is empty."))
            continue
        if lane_id in seen_ids:
            rejected.append(RejectedCandidate(lane_id, "DUPLICATE_LANE_ID", "Duplicate lane_id ignored."))
            continue
        seen_ids.add(lane_id)

        oil_pattern = str(row.get("oil_pattern") or "house_shot").strip().lower()
        if oil_pattern not in VALID_OIL_PATTERNS:
            warnings.append(f"LANE_UNKNOWN_PATTERN:{lane_id}:{oil_pattern}")
            oil_pattern = "house_shot"

        try:
            head_units = _coerce_finite_float(row.get("head_units"), "head_units")
            midlane_ratio = _coerce_finite_float(row.get("midlane_ratio"), "midlane_ratio")
            backend_friction = _coerce_finite_float(row.get("backend_friction"), "backend_friction")
            topography_tilt = _coerce_finite_float(row.get("topography_tilt"), "topography_tilt")
            base_prior_logit = _coerce_finite_float(row.get("base_prior_logit", 0.0), "base_prior_logit", default=0.0)
            pinsetter_health = _coerce_finite_float(row.get("pinsetter_health", 1.0), "pinsetter_health", default=1.0)
        except BowlerContextError as exc:
            rejected.append(RejectedCandidate(lane_id, exc.reason_code, exc.message))
            continue

        if pinsetter_health <= 0.0 or pinsetter_health > 1.0:
            rejected.append(
                RejectedCandidate(
                    lane_id,
                    "OUT_OF_RANGE_PINSETTER_HEALTH",
                    f"pinsetter_health={pinsetter_health} outside (0, 1].",
                )
            )
            continue

        accepted.append(
            CandidateLane(
                lane_id=lane_id,
                oil_pattern=oil_pattern,
                head_units=head_units,
                midlane_ratio=midlane_ratio,
                backend_friction=backend_friction,
                topography_tilt=topography_tilt,
                base_prior_logit=base_prior_logit,
                pinsetter_health=pinsetter_health,
            )
        )

    return accepted, rejected, warnings


def prepare_bowler_context(raw_request: dict[str, Any], raw_candidates: list[dict[str, Any]]) -> PreparedContextBundle:
    """Validate and assemble a complete booking context bundle."""
    ctx, req_warnings = parse_bowler_context(raw_request)
    accepted, rejected, cand_warnings = parse_candidate_lanes(raw_candidates)
    all_warnings = tuple(req_warnings + cand_warnings)
    status = "EMPTY_CANDIDATES" if not accepted else "READY"
    return PreparedContextBundle(
        context=ctx,
        candidates=tuple(accepted),
        rejected=tuple(rejected),
        warnings=all_warnings,
        status_code=status,
    )
