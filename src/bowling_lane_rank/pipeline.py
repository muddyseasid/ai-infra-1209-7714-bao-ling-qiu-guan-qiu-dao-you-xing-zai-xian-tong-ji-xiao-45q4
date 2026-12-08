"""End-to-end orchestration pipeline for bowling lane ranking, diversification, and policy propagation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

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


class BowlingLanePipeline:
    """Coordinates all 8 subsystems with SQLite WAL policy persistence."""

    def __init__(
        self,
        db_path: str | Path,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.store = AlleyStore(db_path=db_path, default_policy_path=policy_path)
        self.vault = AlleyPolicyVaultService(self.store)
        self.ranker = LaneMatchRankerService(self.store)
        self.reranker = OilerMaintRerankService(self.store)
        self.ledger = LaneRankLogService(self.store)
        self.seed_baseline: dict[str, float] | None = None
        if seed_path and Path(seed_path).is_file():
            with Path(seed_path).open("r", encoding="utf-8") as fh:
                seed_obj = json.load(fh)
            self.seed_baseline = seed_obj.get("baseline_oil_stats")

    def rank_bowling_lanes(
        self,
        request_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        use_locked_reference: bool = True,
    ) -> dict[str, Any]:
        policy = self.vault.get_active_snapshot()
        prep = prepare_bowler_context(request_payload, candidates_payload)

        ref_stats = None
        if use_locked_reference and self.seed_baseline:
            ref_stats = build_locked_reference_stats(self.seed_baseline, eps=policy.variance_eps)

        oil_frame = normalize_oil_profiles(
            prep.candidates,
            eps=policy.variance_eps,
            reference_stats=ref_stats,
        )
        ranked = self.ranker.rank(
            context=prep.context,
            candidates=prep.candidates,
            vectors=oil_frame.vectors,
            policy=policy,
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

        return {
            "request_id": prep.context.request_id,
            "policy_version": policy.policy_version,
            "config_hash": policy.config_hash,
            "degraded_mode": self.store.degraded_mode,
            "degraded_reason": self.store.degraded_reason,
            "context_status": prep.status_code,
            "oil_norm_status": oil_frame.status_code,
            "ranker_cache_status": ranked.cache_status,
            "rerank_cache_status": reranked.cache_status,
            "rejected_candidates": [asdict(r) for r in prep.rejected],
            "quotas": [asdict(q) for q in diversified.quotas],
            "final_lanes": [asdict(item) for item in reranked.final_lanes],
            "excluded_maintenance_lanes": [asdict(ex) for ex in reranked.excluded_lanes],
            "receipt": asdict(receipt),
            "warnings": list(dict.fromkeys(prep.warnings + oil_frame.warnings + reranked.warnings)),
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
