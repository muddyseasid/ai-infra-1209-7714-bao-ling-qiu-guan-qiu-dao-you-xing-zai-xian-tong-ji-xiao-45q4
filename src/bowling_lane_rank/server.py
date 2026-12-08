"""Standard-library ThreadingHTTPServer and pure-function dispatch() router for bowling_lane_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from bowling_lane_rank.alley_policy_vault.service import PolicyValidationError
from bowling_lane_rank.alley_store import AlleyStoreError, StaleConfigHashError, StalePolicyVersionError
from bowling_lane_rank.bowler_ctx_prep.service import BowlerContextError
from bowling_lane_rank.pipeline import BowlingLanePipeline


ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and policy fingerprint check"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/lanes/rank", "description": "Rank, diversify, and maintenance-filter lanes"},
    {"method": "POST", "path": "/api/lanes/rank-batch", "description": "Evening-league batch ranking with shared policy snapshot and flat memory"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Rotate alley policy with optimistic version lock"},
    {"method": "GET", "path": "/api/receipts", "description": "Inspect persisted ranking receipts and stage cache states"},
    {"method": "POST", "path": "/api/eval/ndcg", "description": "Run offline NDCG/MRR/entropy/ECE evaluation"},
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure-function HTTP router usable directly in unit tests without binding a TCP port."""
    root = _project_root()
    resolved_policy = Path(policy_path or os.environ.get("BOWLING_CONFIG_PATH") or (root / "configs/alley_policy.json"))
    resolved_seed = Path(seed_path or (root / "configs/alley_seed.json"))
    resolved_db = Path(
        db_path or os.environ.get("BOWLING_DB_PATH") or (Path(tempfile.gettempdir()) / "bowling_lane_rank_http.sqlite")
    )

    parsed = urlparse(path)
    clean_path = parsed.path.rstrip("/") or "/"
    query_params = parse_qs(parsed.query)
    verb = method.upper()
    body = payload if isinstance(payload, dict) else {}

    try:
        if verb == "GET" and clean_path == "/healthz":
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            snap = pipe.vault.get_active_snapshot()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "bowling_lane_rank",
                "policy_version": snap.policy_version,
                "config_hash": snap.config_hash,
                "degraded_mode": pipe.store.degraded_mode,
            }

        if verb == "GET" and clean_path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

        if verb == "POST" and clean_path == "/api/lanes/rank":
            if "request" not in body or "candidates" not in body:
                return HTTPStatus.BAD_REQUEST, {
                    "error_code": "MISSING_RANK_FIELDS",
                    "message": "JSON body must contain 'request' and 'candidates'.",
                }
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            use_ref = bool(body.get("use_locked_reference", True))
            res = pipe.rank_bowling_lanes(
                body["request"],
                body["candidates"],
                use_locked_reference=use_ref,
                telemetry_history=body.get("telemetry_history"),
            )
            return HTTPStatus.OK, res

        if verb == "POST" and clean_path == "/api/lanes/rank-batch":
            envelopes = body.get("requests")
            if not isinstance(envelopes, list) or not envelopes:
                return HTTPStatus.BAD_REQUEST, {
                    "error_code": "MISSING_BATCH_FIELDS",
                    "message": "JSON body must contain a non-empty 'requests' list of {request, candidates} envelopes.",
                }
            for idx, envelope in enumerate(envelopes):
                if not isinstance(envelope, dict) or "request" not in envelope or "candidates" not in envelope:
                    return HTTPStatus.BAD_REQUEST, {
                        "error_code": "INVALID_BATCH_ENVELOPE",
                        "message": f"requests[{idx}] must contain 'request' and 'candidates'.",
                    }
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            use_ref = bool(body.get("use_locked_reference", True))
            return HTTPStatus.OK, pipe.rank_bowling_lanes_batch(envelopes, use_locked_reference=use_ref)

        if verb == "POST" and clean_path == "/api/policy/publish":
            if "expected_version" not in body or "updates" not in body:
                return HTTPStatus.BAD_REQUEST, {
                    "error_code": "MISSING_POLICY_FIELDS",
                    "message": "JSON body must contain 'expected_version' and 'updates'.",
                }
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            res = pipe.rotate_alley_policy(
                updates=body["updates"],
                expected_version=int(body["expected_version"]),
            )
            return HTTPStatus.OK, res

        if verb == "GET" and clean_path == "/api/receipts":
            limit = int((query_params.get("limit") or ["20"])[0])
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            return HTTPStatus.OK, pipe.inspect_receipts(limit=limit)

        if verb == "POST" and clean_path == "/api/eval/ndcg":
            if "evaluation_queries" not in body:
                return HTTPStatus.BAD_REQUEST, {
                    "error_code": "MISSING_EVAL_QUERIES",
                    "message": "JSON body must contain 'evaluation_queries'.",
                }
            k = int(body.get("k", 5))
            pipe = BowlingLanePipeline(resolved_db, resolved_policy, resolved_seed)
            return HTTPStatus.OK, pipe.evaluate_alley_slate(body["evaluation_queries"], k=k)

        return HTTPStatus.NOT_FOUND, {
            "error_code": "ROUTE_NOT_FOUND",
            "message": f"No handler for {verb} {clean_path}",
        }
    except StalePolicyVersionError as exc:
        return HTTPStatus.CONFLICT, {"error_code": exc.code, "message": exc.message}
    except StaleConfigHashError as exc:
        return HTTPStatus.CONFLICT, {"error_code": exc.code, "message": exc.message}
    except (BowlerContextError, PolicyValidationError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error_code": exc.reason_code, "message": exc.message}
    except (AlleyStoreError, ValueError, TypeError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error_code": "INVALID_REQUEST", "message": str(exc)}


def make_handler(db_path: Path, policy_path: Path, seed_path: Path) -> type[BaseHTTPRequestHandler]:
    class BowlingRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, body = dispatch(
                "GET",
                self.path,
                db_path=db_path,
                policy_path=policy_path,
                seed_path=seed_path,
            )
            self._send_json(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error_code": "INVALID_JSON", "message": str(exc)})
                return
            status_code, body = dispatch(
                "POST",
                self.path,
                payload,
                db_path=db_path,
                policy_path=policy_path,
                seed_path=seed_path,
            )
            self._send_json(status_code, body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return BowlingRequestHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bowling_lane_rank HTTP server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("BOWLING_PORT", "8000")))
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--policy-path", type=Path, default=None)
    args = parser.parse_args()

    root = _project_root()
    policy_path = args.policy_path or Path(os.environ.get("BOWLING_CONFIG_PATH") or (root / "configs/alley_policy.json"))
    seed_path = root / "configs/alley_seed.json"
    db_path = args.db_path or Path(
        os.environ.get("BOWLING_DB_PATH") or (Path(tempfile.gettempdir()) / "bowling_lane_rank.sqlite")
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(db_path, policy_path, seed_path))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
