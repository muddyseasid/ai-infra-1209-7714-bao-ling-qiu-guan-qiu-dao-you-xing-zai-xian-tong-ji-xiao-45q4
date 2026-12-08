"""End-to-end integration tests covering pipeline, CLI, HTTP dispatch, and policy propagation."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from bowling_lane_rank.cli import main as cli_main
from bowling_lane_rank.pipeline import BowlingLanePipeline
from bowling_lane_rank.server import dispatch


ROOT_DIR = Path(__file__).resolve().parents[1]


class TestBowlingEndToEnd(unittest.TestCase):
    def _load_sample(self, name: str) -> dict[str, object]:
        with (ROOT_DIR / "sample_data" / name).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_sample_friday_league_end_to_end(self) -> None:
        sample = self._load_sample("friday_league_slate.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "e2e.sqlite"
            pipe = BowlingLanePipeline(
                db_path=db_path,
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
            )
            res = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])  # type: ignore[arg-type]
            self.assertEqual(res["policy_version"], 1)
            self.assertEqual(len(res["final_lanes"]), 5)
            excluded_ids = {item["lane_id"] for item in res["excluded_maintenance_lanes"]}
            # L07 has maintenance [240, 300) overlapping session [240, 310); L03 [180, 240) does NOT overlap [240, 310)
            self.assertIn("L07", excluded_ids)
            self.assertNotIn("L03", excluded_ids)

    def test_policy_rotation_invalidates_downstream(self) -> None:
        sample = self._load_sample("friday_league_slate.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "prop.sqlite"
            pipe = BowlingLanePipeline(
                db_path=db_path,
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
            )
            first = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])  # type: ignore[arg-type]
            cached_again = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])  # type: ignore[arg-type]
            self.assertEqual(cached_again["ranker_cache_status"], "CACHE_HIT")
            self.assertEqual(cached_again["rerank_cache_status"], "CACHE_HIT")

            rot = pipe.rotate_alley_policy(
                updates={
                    "temperature": 0.9,
                    "oiler_maintenance_windows": [
                        {"lane_id": "L01", "start_min": 240, "end_min": 310, "reason": "lane_resurface"}
                    ],
                },
                expected_version=first["policy_version"],
            )
            self.assertEqual(rot["new_version"], 2)
            self.assertEqual(
                set(rot["invalidated_stages"]),
                {"lane_match_ranker", "oiler_maint_rerank", "lane_rank_log"},
            )
            ledger_before = pipe.inspect_receipts()
            self.assertIn("lane_rank_log", ledger_before["stale_stage_names"])

            after = pipe.rank_bowling_lanes(sample["request"], sample["candidates"])  # type: ignore[arg-type]
            self.assertEqual(after["ranker_cache_status"], "INVALIDATED_RECOMPUTED")
            self.assertEqual(after["rerank_cache_status"], "INVALIDATED_RECOMPUTED")
            self.assertNotIn("L01", [item["lane_id"] for item in after["final_lanes"]])

    def test_degraded_extreme_sample_without_nan(self) -> None:
        sample = self._load_sample("degraded_extreme_slate.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker"
            blocker.write_text("file", encoding="utf-8")
            pipe = BowlingLanePipeline(
                db_path=blocker / "nested.sqlite",
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
            )
            res = pipe.rank_bowling_lanes(
                sample["request"],  # type: ignore[arg-type]
                sample["candidates"],  # type: ignore[arg-type]
                use_locked_reference=False,
            )
            self.assertTrue(res["degraded_mode"])
            for item in res["final_lanes"]:
                self.assertTrue(math.isfinite(item["raw_logit"]))
                self.assertTrue(math.isfinite(item["calibrated_prob"]))

    def test_http_dispatch_routes_and_conflict_status(self) -> None:
        sample = self._load_sample("friday_league_slate.json")
        eval_sample = self._load_sample("eval_benchmark_queries.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http.sqlite"
            status, health = dispatch("GET", "/healthz", db_path=db_path)
            self.assertEqual(status, 200)
            self.assertEqual(health["policy_version"], 1)

            status, routes = dispatch("GET", "/routes", db_path=db_path)
            self.assertEqual(status, 200)
            self.assertGreaterEqual(len(routes["routes"]), 6)

            status, rank_res = dispatch("POST", "/api/lanes/rank", sample, db_path=db_path)
            self.assertEqual(status, 200)
            self.assertEqual(len(rank_res["final_lanes"]), 5)

            status, pub_ok = dispatch(
                "POST",
                "/api/policy/publish",
                {"expected_version": 1, "updates": {"top_k": 4}},
                db_path=db_path,
            )
            self.assertEqual(status, 200)
            self.assertEqual(pub_ok["new_version"], 2)

            status, pub_conflict = dispatch(
                "POST",
                "/api/policy/publish",
                {"expected_version": 1, "updates": {"top_k": 3}},
                db_path=db_path,
            )
            self.assertEqual(status, 409)
            self.assertEqual(pub_conflict["error_code"], "STALE_POLICY_VERSION")

            status, eval_res = dispatch("POST", "/api/eval/ndcg", eval_sample, db_path=db_path)
            self.assertEqual(status, 200)
            self.assertEqual(eval_res["empty_relevant_queries"], 1)

    def test_cli_demo_and_degraded_exit_zero(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            self.assertEqual(cli_main(["demo"]), 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["mode"], "demo")

        buf_deg = io.StringIO()
        with contextlib.redirect_stdout(buf_deg):
            self.assertEqual(cli_main(["degraded"]), 0)
        deg_out = json.loads(buf_deg.getvalue())
        self.assertEqual(deg_out["mode"], "degraded")
        self.assertTrue(deg_out["degraded_mode"])

    def test_eval_benchmark_sample_via_pipeline(self) -> None:
        eval_sample = self._load_sample("eval_benchmark_queries.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = BowlingLanePipeline(
                db_path=Path(tmpdir) / "eval.sqlite",
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
            )
            report = pipe.evaluate_alley_slate(eval_sample["evaluation_queries"], k=4)  # type: ignore[arg-type]
            self.assertEqual(report["total_queries"], 2)
            self.assertEqual(report["valid_queries"], 1)
            self.assertEqual(report["empty_relevant_queries"], 1)
            self.assertAlmostEqual(report["macro_ndcg"], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
