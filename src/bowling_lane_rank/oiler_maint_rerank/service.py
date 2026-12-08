"""Half-open [start, end) oiler maintenance window collision checks and slate reranking."""

from __future__ import annotations

from typing import Sequence

from bowling_lane_rank.alley_policy_vault.contracts import AlleyPolicySnapshot, MaintenanceWindow
from bowling_lane_rank.alley_store import AlleyStore
from bowling_lane_rank.bowler_ctx_prep.contracts import BowlerContext
from bowling_lane_rank.lane_match_ranker.contracts import LaneMatchScore
from bowling_lane_rank.pattern_div_mix.contracts import DiversifiedLaneSlate

from .contracts import ExcludedMaintenanceLane, MaintenanceRerankResult


def half_open_overlaps(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return True iff half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    if end_a <= start_a or end_b <= start_b:
        return False
    return max(start_a, start_b) < min(end_a, end_b)


def find_maintenance_conflict(
    lane_id: str,
    session_start_min: int,
    session_end_min: int,
    windows: Sequence[MaintenanceWindow],
) -> MaintenanceWindow | None:
    """Find the first overlapping half-open maintenance window for lane_id."""
    for win in windows:
        if win.lane_id == lane_id and half_open_overlaps(
            session_start_min, session_end_min, win.start_min, win.end_min
        ):
            return win
    return None


def _can_append_pattern(final_lanes: Sequence[LaneMatchScore], item: LaneMatchScore, max_consec: int) -> bool:
    if max_consec <= 0 or len(final_lanes) < max_consec:
        return True
    return not all(prev.oil_pattern == item.oil_pattern for prev in final_lanes[-max_consec:])


class OilerMaintRerankService:
    """Filters half-open maintenance conflicts and backfills from deferred diversified lanes."""

    STAGE_NAME = "oiler_maint_rerank"

    def __init__(self, store: AlleyStore | None = None) -> None:
        self.store = store

    def rerank(
        self,
        context: BowlerContext,
        diversified_slate: DiversifiedLaneSlate,
        policy: AlleyPolicySnapshot,
    ) -> MaintenanceRerankResult:
        cache_status = "COMPUTED_NO_STORE"
        if self.store is not None:
            cached = self.store.get_stage_cache(self.STAGE_NAME)
            if (
                cached is not None
                and cached["status"] == "VALID"
                and cached["bound_config_hash"] == policy.config_hash
                and cached["payload"].get("request_id") == context.request_id
                and cached["payload"].get("window") == [context.session_start_min, context.session_end_min]
            ):
                return MaintenanceRerankResult(
                    request_id=context.request_id,
                    policy_version=policy.policy_version,
                    config_hash=policy.config_hash,
                    cache_status="CACHE_HIT",
                    session_start_min=context.session_start_min,
                    session_end_min=context.session_end_min,
                    final_lanes=tuple(LaneMatchScore(**row) for row in cached["payload"]["final_lanes"]),
                    excluded_lanes=tuple(ExcludedMaintenanceLane(**row) for row in cached["payload"]["excluded_lanes"]),
                    warnings=tuple(cached["payload"].get("warnings", [])),
                )
            cache_status = "INVALIDATED_RECOMPUTED" if cached is not None else "COMPUTED_AND_CACHED"

        surviving: list[LaneMatchScore] = []
        excluded: list[ExcludedMaintenanceLane] = []

        for lane in diversified_slate.selected_lanes:
            conflict = find_maintenance_conflict(
                lane.lane_id,
                context.session_start_min,
                context.session_end_min,
                policy.maintenance_windows,
            )
            if conflict is not None:
                excluded.append(
                    ExcludedMaintenanceLane(
                        lane_id=lane.lane_id,
                        oil_pattern=lane.oil_pattern,
                        window_start_min=conflict.start_min,
                        window_end_min=conflict.end_min,
                        reason_code="MAINT_WINDOW_CONFLICT",
                        detail=conflict.reason,
                    )
                )
            else:
                surviving.append(lane)

        target_len = diversified_slate.target_k
        eligible_backfill: list[LaneMatchScore] = []
        for lane in diversified_slate.deferred_lanes:
            conflict = find_maintenance_conflict(
                lane.lane_id,
                context.session_start_min,
                context.session_end_min,
                policy.maintenance_windows,
            )
            if conflict is not None:
                excluded.append(
                    ExcludedMaintenanceLane(
                        lane_id=lane.lane_id,
                        oil_pattern=lane.oil_pattern,
                        window_start_min=conflict.start_min,
                        window_end_min=conflict.end_min,
                        reason_code="MAINT_WINDOW_CONFLICT",
                        detail=conflict.reason,
                    )
                )
            else:
                eligible_backfill.append(lane)

        warnings: list[str] = list(diversified_slate.warnings)
        # Backfill freed slots respecting consecutive pattern dispersion first, then raw_logit fallback
        while len(surviving) < target_len and eligible_backfill:
            chosen_idx: int | None = None
            for idx, cand in enumerate(eligible_backfill):
                if _can_append_pattern(surviving, cand, policy.max_consecutive_pattern):
                    chosen_idx = idx
                    break
            if chosen_idx is None:
                chosen_idx = 0
                warnings.append("BACKFILL_CONSECUTIVE_RELAXED")
            surviving.append(eligible_backfill.pop(chosen_idx))

        if not surviving:
            warnings.append("ALL_LANES_IN_MAINTENANCE")

        result = MaintenanceRerankResult(
            request_id=context.request_id,
            policy_version=policy.policy_version,
            config_hash=policy.config_hash,
            cache_status=cache_status,
            session_start_min=context.session_start_min,
            session_end_min=context.session_end_min,
            final_lanes=tuple(surviving),
            excluded_lanes=tuple(excluded),
            warnings=tuple(dict.fromkeys(warnings)),
        )

        if self.store is not None:
            self.store.upsert_stage_cache(
                stage_name=self.STAGE_NAME,
                config_hash=policy.config_hash,
                policy_version=policy.policy_version,
                payload={
                    "request_id": context.request_id,
                    "window": [context.session_start_min, context.session_end_min],
                    "final_lanes": [
                        {
                            "lane_id": s.lane_id,
                            "oil_pattern": s.oil_pattern,
                            "raw_logit": s.raw_logit,
                            "calibrated_prob": s.calibrated_prob,
                            "pattern_bonus": s.pattern_bonus,
                            "rev_friction_fit": s.rev_friction_fit,
                            "pinsetter_health": s.pinsetter_health,
                            "wear_penalty_logit": s.wear_penalty_logit,
                            "wear_reason_code": s.wear_reason_code,
                            "wear_detail": s.wear_detail,
                        }
                        for s in result.final_lanes
                    ],
                    "excluded_lanes": [
                        {
                            "lane_id": e.lane_id,
                            "oil_pattern": e.oil_pattern,
                            "window_start_min": e.window_start_min,
                            "window_end_min": e.window_end_min,
                            "reason_code": e.reason_code,
                            "detail": e.detail,
                        }
                        for e in result.excluded_lanes
                    ],
                    "warnings": list(result.warnings),
                },
            )
        return result
