"""Command-line interface for bowling_lane_rank."""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from bowling_lane_rank.alley_store import AlleyStoreError
from bowling_lane_rank.bowler_ctx_prep.service import BowlerContextError
from bowling_lane_rank.pipeline import BowlingLanePipeline


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_paths() -> tuple[Path, Path, Path]:
    root = _project_root()
    policy_path = Path(os.environ.get("BOWLING_CONFIG_PATH") or (root / "configs/alley_policy.json"))
    seed_path = root / "configs/alley_seed.json"
    db_path = Path(os.environ.get("BOWLING_DB_PATH") or (Path(tempfile.gettempdir()) / "bowling_lane_rank_cli.sqlite"))
    return db_path, policy_path, seed_path


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def run_demo(db_path: Path, policy_path: Path, seed_path: Path) -> dict[str, Any]:
    root = _project_root()
    sample = _load_json(root / "sample_data/friday_league_slate.json")
    pipe = BowlingLanePipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
    first_run = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])
    active_ver = first_run["policy_version"]
    rotated = pipe.rotate_alley_policy(
        updates={
            "temperature": 1.05,
            "oiler_maintenance_windows": [
                {"lane_id": "L01", "start_min": 240, "end_min": 300, "reason": "emergency_lane_buff"}
            ],
        },
        expected_version=active_ver,
    )
    second_run = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])
    return {
        "mode": "demo",
        "initial_run": {
            "policy_version": first_run["policy_version"],
            "config_hash": first_run["config_hash"],
            "selected_lanes": [item["lane_id"] for item in first_run["final_lanes"]],
            "excluded_lanes": [item["lane_id"] for item in first_run["excluded_maintenance_lanes"]],
        },
        "policy_rotation": {
            "previous_version": rotated["previous_version"],
            "new_version": rotated["new_version"],
            "new_config_hash": rotated["new_config_hash"],
            "invalidated_stages": rotated["invalidated_stages"],
        },
        "post_rotation_run": {
            "policy_version": second_run["policy_version"],
            "config_hash": second_run["config_hash"],
            "ranker_cache_status": second_run["ranker_cache_status"],
            "rerank_cache_status": second_run["rerank_cache_status"],
            "selected_lanes": [item["lane_id"] for item in second_run["final_lanes"]],
            "excluded_lanes": [item["lane_id"] for item in second_run["excluded_maintenance_lanes"]],
        },
    }


def run_degraded(policy_path: Path, seed_path: Path) -> dict[str, Any]:
    root = _project_root()
    sample = _load_json(root / "sample_data/degraded_extreme_slate.json")
    eval_sample = _load_json(root / "sample_data/eval_benchmark_queries.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        blocker = Path(tmpdir) / "blocker_file"
        blocker.write_text("not-a-directory", encoding="utf-8")
        unwritable_db = blocker / "nested.sqlite"
        pipe = BowlingLanePipeline(db_path=unwritable_db, policy_path=policy_path, seed_path=seed_path)
        ranked = pipe.rank_bowling_lanes(
            sample["request"],
            sample["candidates"],
            use_locked_reference=False,
        )
        eval_report = pipe.evaluate_alley_slate(eval_sample["evaluation_queries"], k=4)
        return {
            "mode": "degraded",
            "degraded_mode": ranked["degraded_mode"],
            "degraded_reason": ranked["degraded_reason"],
            "oil_norm_status": ranked["oil_norm_status"],
            "selected_lanes": [item["lane_id"] for item in ranked["final_lanes"]],
            "calibrated_probs": [round(item["calibrated_prob"], 6) for item in ranked["final_lanes"]],
            "excluded_maintenance": [item["lane_id"] for item in ranked["excluded_maintenance_lanes"]],
            "eval_empty_relevant_queries": eval_report["empty_relevant_queries"],
            "eval_macro_ndcg": round(eval_report["macro_ndcg"], 6),
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def run_benchmark(policy_path: Path, seed_path: Path, batch_size: int = 64, warmup: int = 4) -> dict[str, Any]:
    """Compare evening-league batch throughput against the pre-optimization persistence path.

    Both arms execute the identical pipeline stages on identical envelopes and reuse one
    pipeline across the batch; the only difference is ``pool_connections`` (fresh
    connect/close per call = baseline, pooled WAL connection + read memos = optimized).
    Steady-state memory is the allocation delta *during* the measured loop, so warmup
    objects and one-time construction are excluded from both arms. Output equality is
    asserted to prove the optimization changes latency, not ranking decisions.
    """
    root = _project_root()
    sample = _load_json(root / "sample_data/friday_league_slate.json")
    envelopes = []
    for idx in range(batch_size):
        request = dict(sample["request"])
        request["request_id"] = f"req-bench-{idx:04d}"
        envelopes.append({"request": request, "candidates": sample["candidates"]})

    def _measure(pooled: bool, db_file: str) -> dict[str, Any]:
        pipe = BowlingLanePipeline(
            db_path=Path(tmpdir) / db_file,
            policy_path=policy_path,
            seed_path=seed_path,
            pool_connections=pooled,
        )
        for idx in range(warmup):
            pipe.rank_bowling_lanes(envelopes[idx % batch_size]["request"], envelopes[idx % batch_size]["candidates"])

        latencies: list[float] = []
        gc.collect()
        tracemalloc.start()
        wall_start = time.perf_counter()
        result = pipe.rank_bowling_lanes_batch(envelopes, latency_sink=latencies)
        wall = time.perf_counter() - wall_start
        _, peak_delta = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        orders = [[item["lane_id"] for item in entry["final_lanes"]] for entry in result["results"]]
        return {
            "wall_time_sec": round(wall, 6),
            "throughput_req_per_sec": round(batch_size / wall, 3),
            "p50_latency_sec": round(_percentile(latencies, 50.0), 6),
            "p95_latency_sec": round(_percentile(latencies, 95.0), 6),
            "p99_latency_sec": round(_percentile(latencies, 99.0), 6),
            "peak_traced_memory_kib": round(peak_delta / 1024.0, 3),
            "orders": orders,
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        baseline = _measure(pooled=False, db_file="baseline.sqlite")
        optimized = _measure(pooled=True, db_file="optimized.sqlite")

    outputs_identical = optimized["orders"] == baseline["orders"]
    baseline_orders = baseline.pop("orders")
    optimized.pop("orders")

    report = {
        "mode": "benchmark",
        "batch_size": batch_size,
        "outputs_identical_to_baseline": outputs_identical,
        "baseline": baseline,
        "optimized_batch": optimized,
        "throughput_speedup_x": round(optimized["throughput_req_per_sec"] / baseline["throughput_req_per_sec"], 3),
        "tail_latency_p95_ratio": round(optimized["p95_latency_sec"] / max(baseline["p95_latency_sec"], 1e-12), 6),
        "peak_memory_ratio": round(
            optimized["peak_traced_memory_kib"] / max(baseline["peak_traced_memory_kib"], 1e-9), 6
        ),
        "slo": {
            "throughput_above_baseline": optimized["throughput_req_per_sec"] > baseline["throughput_req_per_sec"],
            "p95_tail_not_grown": optimized["p95_latency_sec"] <= baseline["p95_latency_sec"],
            "peak_memory_not_grown": optimized["peak_traced_memory_kib"] <= baseline["peak_traced_memory_kib"],
        },
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bowling_lane_rank", description="Bowling lane ranking & maintenance reranking CLI")
    parser.add_argument("--db-path", type=Path, default=None, help="Path to SQLite WAL database")
    parser.add_argument("--policy-path", type=Path, default=None, help="Path to default policy JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run standard ranking + policy rotation propagation demo")
    sub.add_parser("degraded", help="Run extreme logits, zero-variance oil, unwritable DB, and empty-rel eval demo")

    bench_cmd = sub.add_parser("bench", help="Benchmark evening-league batch throughput, tail latency, and peak memory")
    bench_cmd.add_argument("--batch-size", type=int, default=64)
    bench_cmd.add_argument("--warmup", type=int, default=4)

    rank_cmd = sub.add_parser("rank", help="Rank a candidate slate JSON file")
    rank_cmd.add_argument("--input", type=Path, required=True, help="Input JSON file with request & candidates")

    pub_cmd = sub.add_parser("policy-publish", help="Publish updated alley policy with optimistic version lock")
    pub_cmd.add_argument("--expected-version", type=int, required=True)
    pub_cmd.add_argument("--updates", type=Path, required=True, help="JSON file with policy fields to update")

    eval_cmd = sub.add_parser("eval", help="Evaluate ranked slates with empty-relevant-set safety")
    eval_cmd.add_argument("--input", type=Path, required=True, help="Evaluation benchmark JSON file")
    eval_cmd.add_argument("--k", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    default_db, default_policy, seed_path = _default_paths()
    db_path = args.db_path or default_db
    policy_path = args.policy_path or default_policy

    try:
        if args.command == "demo":
            with tempfile.TemporaryDirectory() as tmpdir:
                demo_db = args.db_path or (Path(tmpdir) / "demo_alley.sqlite")
                output = run_demo(demo_db, policy_path, seed_path)
        elif args.command == "degraded":
            output = run_degraded(policy_path, seed_path)
        elif args.command == "bench":
            output = run_benchmark(policy_path, seed_path, batch_size=args.batch_size, warmup=args.warmup)
        elif args.command == "rank":
            payload = _load_json(args.input)
            pipe = BowlingLanePipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
            output = pipe.rank_bowling_lanes(payload["request"], payload["candidates"])
        elif args.command == "policy-publish":
            updates = _load_json(args.updates)
            pipe = BowlingLanePipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
            output = pipe.rotate_alley_policy(updates=updates, expected_version=args.expected_version)
        elif args.command == "eval":
            payload = _load_json(args.input)
            pipe = BowlingLanePipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
            output = pipe.evaluate_alley_slate(payload["evaluation_queries"], k=args.k)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except (AlleyStoreError, BowlerContextError, ValueError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
