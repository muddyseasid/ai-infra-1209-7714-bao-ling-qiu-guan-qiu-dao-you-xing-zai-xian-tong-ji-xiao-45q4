"""End-to-end orchestration pipeline for bowling lane ranking, diversification, and policy propagation."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from bowling_lane_rank.alley_policy_vault.service import AlleyPolicyVaultService
from bowling_lane_rank.alley_store import AlleyStore
from bowling_lane_rank.bowler_ctx_prep.service import prepare_bowler_context
from bowling_lane_rank.bowling_ndcg_eval.service import evaluate_ranking_benchmark
from bowling_lane_rank.lane_match_ranker.service import LaneMatchRankerService
from bowling_lane_rank.lane_rank_log.service import LaneRankLogService
from bowling_lane_rank.oilfilm_welford_norm.service import (
    build_locked_reference_stats,
    normalize_oil_profiles,
)
from bowling_lane_rank.oiler_maint_rerank.service import OilerMaintRerankService
from bowling_lane_rank.pattern_div_mix.service import diversify_lanes
from bowling_lane_rank.probe_guard_telemetry.contracts import (
    TelemetryGuardPolicy,
    WearTrendVerdict,
)
from bowling_lane_rank.probe_guard_telemetry.service import (
    clean_probe_spikes,
    merge_wear_verdicts_into_report,
    screen_wear_history,
)


def _build_guard_policy(policy: Any) -> TelemetryGuardPolicy:
    """Project the vault policy snapshot onto the telemetry guard policy contract."""
    return TelemetryGuardPolicy(
        robust_z_threshold=policy.robust_z_threshold,
        max_spike_fraction=policy.max_spike_fraction,
        min_spike_batch_size=policy.min_spike_batch_size,
        wear_history_min_points=policy.wear_history_min_points,
        wear_mann_kendall_min_points=policy.wear_history_min_points,
        wear_mk_tau_threshold=policy.wear_mk_tau_threshold,
        wear_abs_slope_min=policy.wear_abs_slope_min,
        wear_penalty_logit=policy.wear_penalty_logit,
        severe_wear_penalty_logit=policy.severe_wear_penalty_logit,
        severe_wear_relative_slope=policy.severe_wear_relative_slope,
    )


class BowlingLanePipeline:
    """Coordinates all 9 subsystems with SQLite WAL policy persistence."""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
        pool_connections: bool = True,
    ) -> None:
        self.store = AlleyStore(
            db_path=db_path,
            default_policy_path=policy_path,
            pool_connections=pool_connections,
        )
        self.vault = AlleyPolicyVaultService(self.store)
        self.ranker = LaneMatchRankerService(self.store)
        self.reranker = OilerMaintRerankService(self.store)
        self.ledger = LaneRankLogService(self.store)
        self.seed_baseline: dict[str, float] | None = None
        if seed_path and Path(seed_path).is_file():
            with Path(seed_path).open("r", encoding="utf-8") as fh:
                seed_obj = json.load(fh)
            self.seed_baseline = seed_obj.get("baseline_oil_stats")

    def _run_guard_stage(
        self,
        candidates: tuple[Any, ...],
        policy: Any,
        telemetry_history: Mapping[str, Sequence[float]] | None,
    ) -> tuple[tuple[Any, ...], Any, dict[str, float], dict[str, WearTrendVerdict]]:
        """Robust spike isolation + time-series wear screening ahead of Welford normalization."""
        guard_policy = _build_guard_policy(policy)
        if not policy.telemetry_guard_enabled:
            return candidates, None, {}, {}

        cleaned_candidates, guard_report = clean_probe_spikes(candidates, policy=guard_policy)
        if telemetry_history:
            wear_verdicts = screen_wear_history(telemetry_history, policy=guard_policy)
            guard_report = merge_wear_verdicts_into_report(guard_report, wear_verdicts)
        else:
            wear_verdicts = ()
        verdict_map = {v.lane_id: v for v in wear_verdicts if v.is_wearing}
        return cleaned_candidates, guard_report, dict(guard_report.wear_penalties), verdict_map

    def rank_bowling_lanes(
        self,
        request_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        use_locked_reference: bool = True,
        telemetry_history: Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        policy = self.vault.get_active_snapshot()
        prep = prepare_bowler_context(request_payload, candidates_payload)

        cleaned_candidates, guard_report, wear_penalties, wear_verdicts = self._run_guard_stage(
            prep.candidates, policy, telemetry_history
        )

        ref_stats = None
        if use_locked_reference and self.seed_baseline:
            ref_stats = build_locked_reference_stats(self.seed_baseline, eps=policy.variance_eps)

        oil_frame = normalize_oil_profiles(
            cleaned_candidates,
            eps=policy.variance_eps,
            reference_stats=ref_stats,
        )
        ranked = self.ranker.rank(
            context=prep.context,
            candidates=cleaned_candidates,
            vectors=oil_frame.vectors,
            policy=policy,
            wear_penalties=wear_penalties,
            wear_verdicts=wear_verdicts,
        )
        diversified = diversify_lanes(
            request_id=prep.context.request_id,
            ranked_scores=ranked.scores,
            policy=policy,
            top_k_override=prep.context.top_k,
        )
        reranked = self.reranker.rerank(
            context=prep.context,
            diversified_slate=diversified,
            policy=policy,
        )
        receipt = self.ledger.commit_receipt(reranked)

        guard_warnings = list(guard_report.warnings) if guard_report is not None else []
        wear_evidence = [asdict(v) for v in guard_report.wear_verdicts] if guard_report is not None else []
        spike_evidence = [asdict(v) for v in guard_report.spike_verdicts if v.is_spike] if guard_report is not None else []
        all_warnings = list(prep.warnings) + guard_warnings + list(oil_frame.warnings) + list(reranked.warnings)
        return {
            "request_id": prep.context.request_id,
            "policy_version": policy.policy_version,
            "config_hash": policy.config_hash,
            "degraded_mode": self.store.degraded_mode,
            "degraded_reason": self.store.degraded_reason,
            "context_status": prep.status_code,
            "oil_norm_status": oil_frame.status_code,
            "probe_guard_status": guard_report.status_code if guard_report is not None else "GUARD_DISABLED",
            "ranker_cache_status": ranked.cache_status,
            "rerank_cache_status": reranked.cache_status,
            "rejected_candidates": [asdict(r) for r in prep.rejected],
            "quotas": [asdict(q) for q in diversified.quotas],
            "final_lanes": [asdict(item) for item in reranked.final_lanes],
            "excluded_maintenance_lanes": [asdict(ex) for ex in reranked.excluded_lanes],
            "probe_spike_verdicts": spike_evidence,
            "wear_verdicts": wear_evidence,
            "downgraded_lane_ids": list(guard_report.downgraded_lane_ids) if guard_report is not None else [],
            "receipt": asdict(receipt),
            "warnings": list(dict.fromkeys(all_warnings)),
        }

    # Amortized cyclic-GC cadence for streaming batches. Per-request dataclasses form
    # reference cycles that Python's generational GC reclaims lazily; forcing a collection
    # every GC_INTERVAL requests keeps the live working set flat without paying the cost
    # on every single request.
    STREAM_GC_INTERVAL = 32

    def rank_bowling_lanes_batch(
        self,
        requests_payload: Sequence[dict[str, Any]],
        use_locked_reference: bool = True,
        latency_sink: list[float] | None = None,
        timer: Any = None,
        result_callback: Any | None = None,
        retain_results: bool = True,
    ) -> dict[str, Any]:
        """Evening-league batch scoring path.

        One policy snapshot and one store connection serve the whole batch, and each
        request is materialized and released before the next one starts, keeping working
        memory flat in the batch size. Output ordering matches input ordering.
        ``latency_sink`` optionally collects per-request wall times for tail SLO checks.
        When ``result_callback`` is supplied each result is handed to it immediately; when
        ``retain_results`` is False results are not buffered, bounding peak memory to a
        single in-flight request (streaming mode for high-volume league batches).
        """
        if not isinstance(requests_payload, (list, tuple)) or not requests_payload:
            raise ValueError("requests_payload must be a non-empty list of request envelopes.")

        clock = timer or time.perf_counter
        results: list[dict[str, Any]] = []
        downgraded: set[str] = set()
        for index, envelope in enumerate(requests_payload, start=1):
            request = envelope["request"]
            candidates = envelope["candidates"]
            history = envelope.get("telemetry_history")
            start = clock()
            item = self.rank_bowling_lanes(
                request_payload=request,
                candidates_payload=candidates,
                use_locked_reference=use_locked_reference,
                telemetry_history=history,
            )
            if latency_sink is not None:
                latency_sink.append(clock() - start)
            downgraded.update(item["downgraded_lane_ids"])
            if result_callback is not None:
                result_callback(item)
            if retain_results:
                results.append(item)
            if index % self.STREAM_GC_INTERVAL == 0:
                gc.collect()

        return {
            "batch_size": len(requests_payload),
            "results": results,
            "downgraded_lane_ids": sorted(downgraded),
        }

    def rotate_alley_policy(self, updates: dict[str, Any], expected_version: int) -> dict[str, Any]:
        result = self.vault.rotate_policy(updates=updates, expected_version=expected_version)
        return {
            "status_code": result.status_code,
            "previous_version": result.previous_version,
            "previous_config_hash": result.previous_config_hash,
            "new_version": result.snapshot.policy_version,
            "new_config_hash": result.snapshot.config_hash,
            "invalidated_stages": list(result.invalidated_stages),
            "snapshot": asdict(result.snapshot),
        }

    def inspect_receipts(self, limit: int = 20) -> dict[str, Any]:
        return asdict(self.ledger.inspect_ledger(limit=limit))

    def evaluate_alley_slate(self, queries: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
        report = evaluate_ranking_benchmark(queries, k=k)
        return asdict(report)
