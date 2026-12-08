"""Batch-invariant lane compatibility scorer with shifted LogSumExp/Softmax and cache invalidation."""

from __future__ import annotations

import math
from typing import Sequence

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot
from bowling_lane_rank.alley_store import AlleyStore
from bowling_lane_rank.bowler_ctx_prep.contracts import BowlerContext, CandidateLane
from bowling_lane_rank.oilfilm_welford_norm.contracts import OilFeatureVector

from .contracts import LaneMatchScore, LaneRankingSlate, PaddedLaneRequest


def logsumexp_shifted(logits: Sequence[float]) -> float:
    """Compute numerically stable log(sum(exp(x))) via max-shift."""
    if not logits:
        raise ValueError("Cannot compute logsumexp of empty logits sequence.")
    max_val = max(logits)
    if not math.isfinite(max_val):
        raise ValueError(f"Non-finite logit detected: {max_val}")
    acc = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(acc)


def softmax_shifted(logits: Sequence[float], temperature: float = 1.0) -> tuple[list[float], float]:
    """Compute shifted Softmax probabilities and LogSumExp under arbitrary logit scale."""
    if not logits:
        return [], 0.0
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"Temperature must be positive and finite, got {temperature}")
    scaled = [float(x) / temperature for x in logits]
    lse = logsumexp_shifted(scaled)
    probs = [math.exp(x - lse) for x in scaled]
    total = sum(probs)
    if total > 0.0:
        probs = [p / total for p in probs]
    return probs, lse


def _score_single_candidate(
    context: BowlerContext,
    lane: CandidateLane,
    vec: OilFeatureVector,
) -> tuple[float, float, float]:
    """Compute single-lane compatibility logit purely from local lane & bowler attributes (batch-invariant)."""
    z_head, z_mid, z_fric, z_tilt = vec.z_values
    pattern_bonus = 1.15 if lane.oil_pattern == context.preferred_pattern else -0.10
    target_friction = 0.65 * context.style_rev_factor
    rev_friction_fit = -abs(z_fric - (target_friction - 0.65)) * 0.45
    tilt_penalty = -abs(z_tilt) * 0.20
    carrydown_term = 0.25 * z_head - 0.15 * z_mid
    health_term = 1.5 * (lane.pinsetter_health - 0.90)
    raw_logit = lane.base_prior_logit + pattern_bonus + rev_friction_fit + tilt_penalty + carrydown_term + health_term
    return raw_logit, pattern_bonus, rev_friction_fit


def score_request_invariant(
    context: BowlerContext,
    candidates: Sequence[CandidateLane],
    vectors: Sequence[OilFeatureVector],
    valid_mask: Sequence[bool] | None,
    policy: AlleyPolicySnapshot,
    cache_status: str = "COMPUTED_FRESH",
) -> LaneRankingSlate:
    """Rank valid candidates deterministically while ignoring padded/masked slots."""
    if len(candidates) != len(vectors):
        raise ValueError("candidates and vectors length mismatch.")
    mask = list(valid_mask) if valid_mask is not None else [True] * len(candidates)
    if len(mask) != len(candidates):
        raise ValueError("valid_mask length mismatch.")

    active_rows: list[tuple[CandidateLane, OilFeatureVector, float, float, float]] = []
    for lane, vec, is_valid in zip(candidates, vectors, mask):
        if not is_valid:
            continue
        raw_logit, pat_bonus, rev_fit = _score_single_candidate(context, lane, vec)
        active_rows.append((lane, vec, raw_logit, pat_bonus, rev_fit))

    if not active_rows:
        return LaneRankingSlate(
            request_id=context.request_id,
            policy_version=policy.policy_version,
            config_hash=policy.config_hash,
            cache_status=cache_status,
            scores=(),
            logsumexp_value=0.0,
            warnings=("NO_VALID_LANES",),
        )

    logits = [row[2] for row in active_rows]
    probs, lse = softmax_shifted(logits, temperature=policy.temperature)

    scored: list[LaneMatchScore] = []
    for (lane, _vec, raw_logit, pat_bonus, rev_fit), prob in zip(active_rows, probs):
        scored.append(
            LaneMatchScore(
                lane_id=lane.lane_id,
                oil_pattern=lane.oil_pattern,
                raw_logit=raw_logit,
                calibrated_prob=prob,
                pattern_bonus=pat_bonus,
                rev_friction_fit=rev_fit,
                pinsetter_health=lane.pinsetter_health,
            )
        )

    scored.sort(key=lambda item: (-item.raw_logit, item.lane_id))
    return LaneRankingSlate(
        request_id=context.request_id,
        policy_version=policy.policy_version,
        config_hash=policy.config_hash,
        cache_status=cache_status,
        scores=tuple(scored),
        logsumexp_value=lse,
    )


def rank_padded_batch(
    batch_requests: Sequence[PaddedLaneRequest],
    policy: AlleyPolicySnapshot,
) -> list[LaneRankingSlate]:
    """Score a heterogeneous padded batch using strict per-request masks (batch=1 == batch=N)."""
    return [
        score_request_invariant(
            context=item.context,
            candidates=item.candidates,
            vectors=item.vectors,
            valid_mask=item.valid_mask,
            policy=policy,
            cache_status="BATCH_INVARIANT",
        )
        for item in batch_requests
    ]


class LaneMatchRankerService:
    """Stateful ranker service honoring alley_policy_vault config_hash cache invalidation."""

    STAGE_NAME = "lane_match_ranker"

    def __init__(self, store: AlleyStore | None = None) -> None:
        self.store = store

    def rank(
        self,
        context: BowlerContext,
        candidates: Sequence[CandidateLane],
        vectors: Sequence[OilFeatureVector],
        policy: AlleyPolicySnapshot,
    ) -> LaneRankingSlate:
        cache_status = "COMPUTED_NO_STORE"
        if self.store is not None:
            cached = self.store.get_stage_cache(self.STAGE_NAME)
            if (
                cached is not None
                and cached["status"] == "VALID"
                and cached["bound_config_hash"] == policy.config_hash
                and cached["payload"].get("request_id") == context.request_id
                and cached["payload"].get("lane_ids") == [c.lane_id for c in candidates]
            ):
                cached_scores = tuple(LaneMatchScore(**row) for row in cached["payload"]["scores"])
                return LaneRankingSlate(
                    request_id=context.request_id,
                    policy_version=policy.policy_version,
                    config_hash=policy.config_hash,
                    cache_status="CACHE_HIT",
                    scores=cached_scores,
                    logsumexp_value=float(cached["payload"]["logsumexp_value"]),
                )
            cache_status = "INVALIDATED_RECOMPUTED" if cached is not None else "COMPUTED_AND_CACHED"

        slate = score_request_invariant(
            context=context,
            candidates=candidates,
            vectors=vectors,
            valid_mask=None,
            policy=policy,
            cache_status=cache_status,
        )

        if self.store is not None:
            self.store.upsert_stage_cache(
                stage_name=self.STAGE_NAME,
                config_hash=policy.config_hash,
                policy_version=policy.policy_version,
                payload={
                    "request_id": context.request_id,
                    "lane_ids": [c.lane_id for c in candidates],
                    "logsumexp_value": slate.logsumexp_value,
                    "scores": [
                        {
                            "lane_id": s.lane_id,
                            "oil_pattern": s.oil_pattern,
                            "raw_logit": s.raw_logit,
                            "calibrated_prob": s.calibrated_prob,
                            "pattern_bonus": s.pattern_bonus,
                            "rev_friction_fit": s.rev_friction_fit,
                            "pinsetter_health": s.pinsetter_health,
                        }
                        for s in slate.scores
                    ],
                },
            )
        return slate
