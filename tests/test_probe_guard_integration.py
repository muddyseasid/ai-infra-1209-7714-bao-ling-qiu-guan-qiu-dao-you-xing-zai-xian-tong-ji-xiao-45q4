"""End-to-end tests for probe spike isolation, wear downgrades, and batch SLO guarantees."""

from __future__ import annotations

import math
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from bowling_lane_rank.pipeline import BowlingLanePipeline
from bowling_lane_rank.server import dispatch


ROOT_DIR = Path(__file__).resolve().parents[1]


def _identical_candidates(count: int = 6, spike: tuple[str, str, float] | None = None) -> list[dict]:
    base = {
        "oil_pattern": "house_shot",
        "head_units": 42.0,
        "midlane_ratio": 3.2,
        "backend_friction": 0.62,
        "topography_tilt": 0.12,
        "base_prior_logit": 1.0,
        "pinsetter_health": 0.98,
    }
    rows: list[dict] = []
    for idx in range(1, count + 1):
        lane_id = f"L{idx:02d}"
        row = dict(base)
        row["lane_id"] = lane_id
        if spike is not None and lane_id == spike[0]:
            row[spike[1]] = spike[2]
        rows.append(row)
    return rows


def _request(request_id: str, top_k: int = 6) -> dict:
    return {
        "request_id": request_id,
        "bowler_style": "tweener",
        "rev_rate_rpm": 320.0,
        "ball_speed_mph": 16.0,
        "preferred_pattern": "house_shot",
        "session_start_min": 300,
        "session_end_min": 360,
        "top_k": top_k,
    }


class TestSpikeIsolationEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.pipe = BowlingLanePipeline(
            db_path=Path(self._tmp.name) / "spike.sqlite",
            policy_path=ROOT_DIR / "configs/alley_policy.json",
            seed_path=ROOT_DIR / "configs/alley_seed.json",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_spike_leaves_other_lane_probabilities_bit_identical(self) -> None:
        candidates = _identical_candidates(spike=("L04", "head_units", 999.0))
        spiked = self.pipe.rank_bowling_lanes(_request("req-spike"), candidates, use_locked_reference=False)
        clean = self.pipe.rank_bowling_lanes(
            _request("req-spike"),
            _identical_candidates(),
            use_locked_reference=False,
        )

        self.assertEqual(spiked["probe_guard_status"], "SPIKES_ISOLATED")
        self.assertEqual([v["lane_id"] for v in spiked["probe_spike_verdicts"]], ["L04"])

        spiked_probs = {item["lane_id"]: item["calibrated_prob"] for item in spiked["final_lanes"]}
        clean_probs = {item["lane_id"]: item["calibrated_prob"] for item in clean["final_lanes"]}
        self.assertEqual(set(spiked_probs), set(clean_probs))
        for lane_id, prob in clean_probs.items():
            self.assertEqual(spiked_probs[lane_id], prob, f"probability moved for {lane_id}")
        self.assertEqual(
            [item["lane_id"] for item in spiked["final_lanes"]],
            [item["lane_id"] for item in clean["final_lanes"]],
        )
        self.assertAlmostEqual(sum(spiked_probs.values()), 1.0, places=12)

    def test_zero_variance_batch_still_ranks_every_lane_finitely(self) -> None:
        # Freshly laid lanes with fully identical telemetry: zero variance must not crash.
        res = self.pipe.rank_bowling_lanes(_request("req-zero-var"), _identical_candidates(), use_locked_reference=False)
        self.assertIn("ZERO_VARIANCE_FEATURE", " ".join(res["warnings"]))
        self.assertEqual(len(res["final_lanes"]), 6)
        for item in res["final_lanes"]:
            self.assertTrue(math.isfinite(item["raw_logit"]))
            self.assertTrue(math.isfinite(item["calibrated_prob"]))
            self.assertGreater(item["calibrated_prob"], 0.0)

    def test_spike_is_audited_in_manifest_with_reason_code(self) -> None:
        candidates = _identical_candidates(spike=("L02", "backend_friction", 9.99))
        res = self.pipe.rank_bowling_lanes(_request("req-audit"), candidates, use_locked_reference=False)
        verdict = next(v for v in res["probe_spike_verdicts"] if v["lane_id"] == "L02")
        self.assertEqual(verdict["feature_name"], "backend_friction")
        self.assertEqual(verdict["reason_code"], "PROBE_SPIKE_ISOLATED")
        self.assertTrue(any("PROBE_SPIKE_ISOLATED:L02" in w for w in res["warnings"]))


class TestWearDowngradeEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.pipe = BowlingLanePipeline(
            db_path=Path(self._tmp.name) / "wear.sqlite",
            policy_path=ROOT_DIR / "configs/alley_policy.json",
            seed_path=ROOT_DIR / "configs/alley_seed.json",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_persistent_thinning_lowers_priority_with_manifest_evidence(self) -> None:
        history = {"L02": [3.40, 3.30, 3.18, 3.05, 2.90]}
        baseline = self.pipe.rank_bowling_lanes(_request("req-wear-base"), _identical_candidates(), use_locked_reference=False)
        downgraded = self.pipe.rank_bowling_lanes(
            _request("req-wear-dg"), _identical_candidates(), use_locked_reference=False, telemetry_history=history
        )

        self.assertEqual(downgraded["downgraded_lane_ids"], ["L02"])
        verdict = next(v for v in downgraded["wear_verdicts"] if v["lane_id"] == "L02")
        self.assertEqual(verdict["reason_code"], "MIDLANE_WEAR_DOWNGRADE")
        self.assertTrue(verdict["is_wearing"])
        self.assertIn("theil_sen_slope=", verdict["detail"])

        base_order = [item["lane_id"] for item in baseline["final_lanes"]]
        dg_order = [item["lane_id"] for item in downgraded["final_lanes"]]
        self.assertIn("L02", base_order)
        self.assertLess(dg_order.index("L02"), len(dg_order))
        # The downgraded lane must not improve its rank versus the identical-lane baseline.
        self.assertGreaterEqual(dg_order.index("L02"), base_order.index("L02"))

        lane_entry = next(item for item in downgraded["final_lanes"] if item["lane_id"] == "L02")
        self.assertGreater(lane_entry["wear_penalty_logit"], 0.0)
        self.assertEqual(lane_entry["wear_reason_code"], "MIDLANE_WEAR_DOWNGRADE")
        self.assertTrue(lane_entry["wear_detail"])
        # Raw score remains auditable and unchanged; only the effective logit is penalized.
        base_entry = next(item for item in baseline["final_lanes"] if item["lane_id"] == "L02")
        self.assertEqual(lane_entry["raw_logit"], base_entry["raw_logit"])
        self.assertAlmostEqual(
            lane_entry["raw_logit"] - lane_entry["wear_penalty_logit"],
            lane_entry["raw_logit"] - verdict["downgrade_penalty_logit"],
            places=9,
        )
        self.assertLess(lane_entry["raw_logit"] - lane_entry["wear_penalty_logit"], lane_entry["raw_logit"])

    def test_one_off_dip_does_not_downgrade(self) -> None:
        history = {"L03": [3.2, 3.2, 2.1, 3.2, 3.2]}
        res = self.pipe.rank_bowling_lanes(
            _request("req-dip"), _identical_candidates(), use_locked_reference=False, telemetry_history=history
        )
        self.assertEqual(res["downgraded_lane_ids"], [])
        verdict = next(v for v in res["wear_verdicts"] if v["lane_id"] == "L03")
        self.assertFalse(verdict["is_wearing"])
        self.assertEqual(verdict["reason_code"], "WEAR_SCREEN_NOMINAL")

    def test_guard_disabled_flag_skips_cleaning_and_downgrade(self) -> None:
        rotated = self.pipe.rotate_alley_policy(
            updates={"telemetry_guard_enabled": False},
            expected_version=self.pipe.vault.get_active_snapshot().policy_version,
        )
        self.assertTrue(rotated["snapshot"]["telemetry_guard_enabled"] is False)
        history = {"L02": [3.40, 3.30, 3.18, 3.05, 2.90]}
        res = self.pipe.rank_bowling_lanes(
            _request("req-disabled"),
            _identical_candidates(spike=("L04", "head_units", 999.0)),
            use_locked_reference=False,
            telemetry_history=history,
        )
        self.assertEqual(res["probe_guard_status"], "GUARD_DISABLED")
        self.assertEqual(res["downgraded_lane_ids"], [])


class TestBatchScoringSLO(unittest.TestCase):
    def test_batch_matches_single_request_outputs_and_keeps_flat_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe = BowlingLanePipeline(
                db_path=Path(tmpdir) / "batch.sqlite",
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
            )
            small = [
                {"request": _request(f"req-b-{idx}"), "candidates": _identical_candidates()}
                for idx in range(8)
            ]
            large = [
                {"request": _request(f"req-b-{idx}"), "candidates": _identical_candidates()}
                for idx in range(64)
            ]

            single_orders = []
            for envelope in small:
                out = pipe.rank_bowling_lanes(envelope["request"], envelope["candidates"], use_locked_reference=False)
                single_orders.append([item["lane_id"] for item in out["final_lanes"]])
            batch_small = pipe.rank_bowling_lanes_batch(small, use_locked_reference=False)
            batch_orders = [
                [item["lane_id"] for item in entry["final_lanes"]] for entry in batch_small["results"]
            ]
            self.assertEqual(batch_orders, single_orders)

            # Streaming working-memory proof. We sample tracemalloc *current* live bytes
            # at fixed checkpoints across a long run and compare late-window growth. An
            # O(n) pipeline would make each successive window grow without bound; an O(1)
            # streaming pipeline converges to a near-constant plateau. Receipts reuse one
            # request id so the durable ledger cannot explain any drift.
            checkpoints: dict[int, int] = {}
            counter = {"n": 0}

            def _capture() -> None:
                counter["n"] += 1
                if counter["n"] in (16, 32, 64, 128, 256):
                    current, _peak = tracemalloc.get_traced_memory()
                    checkpoints[counter["n"]] = current

            total_requests = 256
            envelopes = [
                {"request": _request("req-mem-shared"), "candidates": _identical_candidates()}
                for _ in range(total_requests)
            ]
            tracemalloc.start()
            pipe.rank_bowling_lanes_batch(
                envelopes,
                use_locked_reference=False,
                retain_results=False,
                result_callback=lambda item: _capture(),
            )
            tracemalloc.stop()

            self.assertEqual(sorted(checkpoints), [16, 32, 64, 128, 256])
            steps = sorted(checkpoints)
            values = [checkpoints[k] for k in steps]
            # Asymptotic flatness: average per-request live-byte growth over the long
            # horizon must stay an order of magnitude below an O(n) leak (which would
            # retain multi-KB per request). The bounded LRU memo + periodic cyclic GC keep
            # the working set on an oscillating plateau rather than a rising line.
            horizon_growth_per_request = (values[-1] - values[0]) / (steps[-1] - steps[0])
            self.assertLess(horizon_growth_per_request, 120.0)
            # Late-window slope must be no worse than the early slope, i.e. no compounding.
            early_slope = (checkpoints[64] - checkpoints[16]) / (64 - 16)
            late_slope = (checkpoints[256] - checkpoints[128]) / (256 - 128)
            self.assertLessEqual(late_slope, early_slope + 60.0)
            # Absolute live working set stays bounded well under the batch payload size.
            self.assertLess(max(values), 256 * 1024)

    def test_batch_http_endpoint_returns_per_request_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "http-batch.sqlite"
            body = {
                "requests": [
                    {"request": _request("req-http-1"), "candidates": _identical_candidates()},
                    {"request": _request("req-http-2"), "candidates": _identical_candidates()},
                ]
            }
            status, res = dispatch("POST", "/api/lanes/rank-batch", body, db_path=db_path)
            self.assertEqual(status, 200)
            self.assertEqual(res["batch_size"], 2)
            self.assertEqual(len(res["results"]), 2)
            self.assertEqual([r["request_id"] for r in res["results"]], ["req-http-1", "req-http-2"])

            bad_status, bad = dispatch(
                "POST", "/api/lanes/rank-batch", {"requests": [{"request": _request("x")}]}, db_path=db_path
            )
            self.assertEqual(bad_status, 400)
            self.assertEqual(bad["error_code"], "INVALID_BATCH_ENVELOPE")

    def test_pooled_store_beats_unpooled_baseline_on_throughput_and_tail(self) -> None:
        sample_dir = ROOT_DIR / "sample_data"
        import json

        sample = json.loads((sample_dir / "friday_league_slate.json").read_text(encoding="utf-8"))
        envelopes = []
        for idx in range(32):
            req = dict(sample["request"])
            req["request_id"] = f"req-slo-{idx:03d}"
            envelopes.append({"request": req, "candidates": sample["candidates"]})

        import time

        def _run(pooled: bool, name: str) -> tuple[float, list[float]]:
            pipe = BowlingLanePipeline(
                db_path=Path(self._db(name)),
                policy_path=ROOT_DIR / "configs/alley_policy.json",
                seed_path=ROOT_DIR / "configs/alley_seed.json",
                pool_connections=pooled,
            )
            for idx in range(3):
                pipe.rank_bowling_lanes(envelopes[idx]["request"], envelopes[idx]["candidates"])
            latencies: list[float] = []
            start = time.perf_counter()
            pipe.rank_bowling_lanes_batch(envelopes, latency_sink=latencies)
            wall = time.perf_counter() - start
            return wall, latencies

        with tempfile.TemporaryDirectory() as tmpdir:
            self._db = lambda n: str(Path(tmpdir) / n)  # noqa: E731
            base_wall, base_lat = _run(False, "base.sqlite")
            opt_wall, opt_lat = _run(True, "opt.sqlite")

        self.assertLess(opt_wall, base_wall)
        self.assertGreater(32 / opt_wall, 32 / base_wall)
        ordered_base = sorted(base_lat)
        ordered_opt = sorted(opt_lat)
        self.assertLessEqual(ordered_opt[int(0.95 * (len(ordered_opt) - 1))], ordered_base[int(0.95 * (len(ordered_base) - 1))])


if __name__ == "__main__":
    unittest.main()
