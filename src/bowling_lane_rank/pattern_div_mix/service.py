"""Largest Remainder Method quota allocation and sliding-window oil-pattern dispersion."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal
from typing import Any, Mapping, Sequence

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot
from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore

from .contracts import DiversifiedLaneSlate, PatternQuotaAllocation


def allocate_largest_remainder_quotas(
    total_slots: int,
    pattern_weights: Mapping[str, float],
) -> tuple[PatternQuotaAllocation, ...]:
    """Allocate integer slot quotas summing exactly to total_slots via Hamilton's Largest Remainder Method."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be non-negative, got {total_slots}")
    if not pattern_weights:
        raise ValueError("pattern_weights must not be empty")

    clean_items: list[tuple[str, Decimal]] = []
    for key, raw_w in sorted(pattern_weights.items()):
        w = float(raw_w)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid weight for pattern {key!r}: {raw_w!r}")
        clean_items.append((str(key), Decimal(str(w))))

    weight_sum = sum(w for _, w in clean_items)
    if weight_sum <= Decimal("0"):
        raise ValueError("Total pattern weight must be positive.")

    if total_slots == 0:
        return tuple(
            PatternQuotaAllocation(pat, float(w), 0.0, 0, 0.0)
            for pat, w in clean_items
        )

    total_dec = Decimal(total_slots)
    provisional: list[dict[str, object]] = []
    floor_sum = 0
    for pat, w in clean_items:
        exact = (total_dec * w) / weight_sum
        base = int(exact)
        rem = exact - Decimal(base)
        floor_sum += base
        provisional.append(
            {
                "pattern": pat,
                "weight": float(w),
                "exact_share": float(exact),
                "allocated": base,
                "remainder": rem,
            }
        )

    leftover = total_slots - floor_sum
    # Deterministic tie-breaking on larger remainder, then larger weight, then lexicographical pattern name
    provisional.sort(
        key=lambda row: (-row["remainder"], -row["weight"], str(row["pattern"]))  # type: ignore[operator]
    )
    for idx in range(leftover):
        provisional[idx]["allocated"] = int(provisional[idx]["allocated"]) + 1  # type: ignore[arg-type]

    provisional.sort(key=lambda row: str(row["pattern"]))
    allocations = tuple(
        PatternQuotaAllocation(
            pattern=str(row["pattern"]),
            weight=float(row["weight"]),  # type: ignore[arg-type]
            exact_share=float(row["exact_share"]),  # type: ignore[arg-type]
            allocated_slots=int(row["allocated"]),  # type: ignore[arg-type]
            remainder=float(row["remainder"]),  # type: ignore[arg-type]
        )
        for row in provisional
    )
    assert sum(item.allocated_slots for item in allocations) == total_slots
    return allocations


def _violates_consecutive_cap(selected: Sequence[LaneMatchScore], candidate: LaneMatchScore, max_consec: int) -> bool:
    if max_consec <= 0 or len(selected) < max_consec:
        return False
    tail = selected[-max_consec:]
    return all(item.oil_pattern == candidate.oil_pattern for item in tail)


def diversify_lanes(
    request_id: str,
    ranked_scores: Sequence[LaneMatchScore],
    policy: AlleyPolicySnapshot,
    top_k_override: int | None = None,
) -> DiversifiedLaneSlate:
    """Diversify ranked lanes using Largest Remainder pattern quotas and sliding-window dispersion."""
    target_k = top_k_override if top_k_override is not None else policy.top_k
    ordered = sorted(ranked_scores, key=lambda s: (-s.effective_logit, s.lane_id))
    effective_k = min(max(0, target_k), len(ordered))

    quotas = allocate_largest_remainder_quotas(effective_k, policy.pattern_quotas)
    quota_remaining = {q.pattern: q.allocated_slots for q in quotas}

    buckets: dict[str, list[LaneMatchScore]] = defaultdict(list)
    for item in ordered:
        buckets[item.oil_pattern].append(item)

    selected: list[LaneMatchScore] = []
    used_ids: set[str] = set()
    warnings: list[str] = []

    # Phase 1: Fill slots respecting pattern quota & sliding-window consecutive cap
    for _ in range(effective_k):
        best_candidate: LaneMatchScore | None = None
        for item in ordered:
            if item.lane_id in used_ids:
                continue
            if quota_remaining.get(item.oil_pattern, 0) <= 0:
                continue
            if _violates_consecutive_cap(selected, item, policy.max_consecutive_pattern):
                continue
            best_candidate = item
            break

        if best_candidate is None:
            # Relax quota constraint first, still respecting consecutive cap
            for item in ordered:
                if item.lane_id in used_ids:
                    continue
                if _violates_consecutive_cap(selected, item, policy.max_consecutive_pattern):
                    continue
                best_candidate = item
                warnings.append("QUOTA_BACKFILL_APPLIED")
                break

        if best_candidate is None:
            # Relax consecutive cap as last resort to preserve effective_k
            for item in ordered:
                if item.lane_id not in used_ids:
                    best_candidate = item
                    warnings.append("CONSECUTIVE_CAP_RELAXED")
                    break

        if best_candidate is None:
            break

        selected.append(best_candidate)
        used_ids.add(best_candidate.lane_id)
        if quota_remaining.get(best_candidate.oil_pattern, 0) > 0:
            quota_remaining[best_candidate.oil_pattern] -= 1

    deferred = tuple(item for item in ordered if item.lane_id not in used_ids)
    return DiversifiedLaneSlate(
        request_id=request_id,
        target_k=target_k,
        effective_k=len(selected),
        max_consecutive_pattern=policy.max_consecutive_pattern,
        quotas=quotas,
        selected_lanes=tuple(selected),
        deferred_lanes=deferred,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def summarize_pattern_balance(slate: DiversifiedLaneSlate) -> dict[str, Any]:
    """Compute actual vs target oil-pattern slot counts and consecutive run diagnostics."""
    actual_counts: dict[str, int] = defaultdict(int)
    for item in slate.selected_lanes:
        actual_counts[item.oil_pattern] += 1

    quota_gaps: dict[str, int] = {}
    for alloc in slate.quotas:
        quota_gaps[alloc.pattern] = actual_counts.get(alloc.pattern, 0) - alloc.allocated_slots

    max_run = 0
    cur_run = 0
    prev_pattern: str | None = None
    for item in slate.selected_lanes:
        if item.oil_pattern == prev_pattern:
            cur_run += 1
        else:
            cur_run = 1
            prev_pattern = item.oil_pattern
        if cur_run > max_run:
            max_run = cur_run

    return {
        "request_id": slate.request_id,
        "effective_k": slate.effective_k,
        "actual_counts": dict(sorted(actual_counts.items())),
        "quota_gaps": dict(sorted(quota_gaps.items())),
        "max_consecutive_run": max_run,
        "within_consecutive_cap": max_run <= slate.max_consecutive_pattern,
    }

