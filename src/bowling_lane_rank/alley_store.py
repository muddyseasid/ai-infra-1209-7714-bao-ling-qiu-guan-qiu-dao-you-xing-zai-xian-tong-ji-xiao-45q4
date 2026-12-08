"""SQLite WAL persistence, optimistic version locking, stage cache invalidation, and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AlleyStoreError(RuntimeError):
    """Base persistence error carrying an explicit diagnostic code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StalePolicyVersionError(AlleyStoreError):
    """Raised when an optimistic-lock policy update sees an outdated version."""

    def __init__(self, expected_version: int, current_version: int) -> None:
        super().__init__(
            "STALE_POLICY_VERSION",
            f"Expected policy version {expected_version}, but current active version is {current_version}.",
        )
        self.expected_version = expected_version
        self.current_version = current_version


class StaleConfigHashError(AlleyStoreError):
    """Raised when a downstream write attempts to commit under a stale config_hash."""

    def __init__(self, supplied_hash: str, active_hash: str) -> None:
        super().__init__(
            "STALE_CONFIG_HASH",
            f"Supplied config_hash {supplied_hash!r} does not match active hash {active_hash!r}.",
        )
        self.supplied_hash = supplied_hash
        self.active_hash = active_hash


@dataclass(frozen=True)
class PolicyRecord:
    policy_version: int
    config_hash: str
    policy: dict[str, Any]
    updated_at: str


def compute_config_hash(policy_payload: dict[str, Any]) -> str:
    """Compute a deterministic 16-char SHA-256 fingerprint for a policy payload."""
    canonical = json.dumps(policy_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temporary file + fsync + os.replace."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class AlleyStore:
    """SQLite WAL store for alley policies, maintenance windows, stage caches, and ranking receipts."""

    DOWNSTREAM_STAGES = ("lane_match_ranker", "oiler_maint_rerank", "lane_rank_log")

    def __init__(self, db_path: str | Path, default_policy_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.default_policy_path = Path(default_policy_path) if default_policy_path else None
        self.degraded_mode = False
        self.degraded_reason: str | None = None
        self._memory_conn: sqlite3.Connection | None = None
        self._init_storage()

    def _load_seed_policy(self) -> dict[str, Any]:
        if self.default_policy_path and self.default_policy_path.is_file():
            with self.default_policy_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        return {
            "policy_version": 1,
            "temperature": 1.25,
            "top_k": 6,
            "max_consecutive_pattern": 2,
            "variance_eps": 1e-8,
            "pattern_quotas": {
                "house_shot": 0.40,
                "sport_flat": 0.25,
                "short_35ft": 0.20,
                "long_45ft": 0.15,
            },
            "oiler_maintenance_windows": [
                {"lane_id": "L03", "start_min": 180, "end_min": 240, "reason": "kegel_flex_oiling"},
                {"lane_id": "L07", "start_min": 240, "end_min": 300, "reason": "pinsetter_sweep_check"},
            ],
        }

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_storage(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                self._ensure_schema(conn)
            finally:
                if conn is not self._memory_conn:
                    conn.close()
        except (OSError, sqlite3.Error) as exc:
            self.degraded_mode = True
            self.degraded_reason = f"STORE_UNWRITABLE_FALLBACK: {exc}"
            self._memory_conn = sqlite3.connect(":memory:", isolation_level=None)
            self._memory_conn.row_factory = sqlite3.Row
            self._ensure_schema(self._memory_conn)

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alley_policies (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                policy_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                policy_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alley_policy_history (
                policy_version INTEGER PRIMARY KEY,
                config_hash TEXT NOT NULL,
                policy_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stage_cache_ledger (
                stage_name TEXT PRIMARY KEY,
                bound_config_hash TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rank_receipts (
                receipt_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                selected_lanes_json TEXT NOT NULL,
                excluded_lanes_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        row = conn.execute("SELECT policy_version FROM alley_policies WHERE id = 1").fetchone()
        if row is None:
            seed = self._load_seed_policy()
            version = int(seed.get("policy_version", 1))
            core_payload = {k: v for k, v in seed.items() if k != "policy_version"}
            cfg_hash = compute_config_hash(core_payload)
            now = utc_now_iso()
            serialized = json.dumps(seed, sort_keys=True, ensure_ascii=False)
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO alley_policies (id, policy_version, config_hash, policy_json, updated_at) VALUES (1, ?, ?, ?, ?)",
                    (version, cfg_hash, serialized, now),
                )
                conn.execute(
                    "INSERT INTO alley_policy_history (policy_version, config_hash, policy_json, updated_at) VALUES (?, ?, ?, ?)",
                    (version, cfg_hash, serialized, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_active_policy(self) -> PolicyRecord:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT policy_version, config_hash, policy_json, updated_at FROM alley_policies WHERE id = 1"
            ).fetchone()
            assert row is not None
            return PolicyRecord(
                policy_version=int(row["policy_version"]),
                config_hash=str(row["config_hash"]),
                policy=json.loads(str(row["policy_json"])),
                updated_at=str(row["updated_at"]),
            )
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def publish_policy(self, new_policy: dict[str, Any], expected_version: int) -> PolicyRecord:
        """Atomically rotate policy with optimistic locking and invalidate downstream stage caches."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT policy_version FROM alley_policies WHERE id = 1").fetchone()
            assert row is not None
            current_version = int(row["policy_version"])
            if expected_version != current_version:
                conn.execute("ROLLBACK")
                raise StalePolicyVersionError(expected_version, current_version)
            next_version = current_version + 1
            normalized = dict(new_policy)
            normalized["policy_version"] = next_version
            core_payload = {k: v for k, v in normalized.items() if k != "policy_version"}
            new_hash = compute_config_hash(core_payload)
            now = utc_now_iso()
            serialized = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
            conn.execute(
                "UPDATE alley_policies SET policy_version = ?, config_hash = ?, policy_json = ?, updated_at = ? WHERE id = 1",
                (next_version, new_hash, serialized, now),
            )
            conn.execute(
                "INSERT INTO alley_policy_history (policy_version, config_hash, policy_json, updated_at) VALUES (?, ?, ?, ?)",
                (next_version, new_hash, serialized, now),
            )
            conn.execute(
                """
                UPDATE stage_cache_ledger
                SET status = 'INVALIDATED', updated_at = ?
                WHERE stage_name IN ('lane_match_ranker', 'oiler_maint_rerank', 'lane_rank_log')
                  AND bound_config_hash != ?
                """,
                (now, new_hash),
            )
            conn.execute("COMMIT")
            return PolicyRecord(
                policy_version=next_version,
                config_hash=new_hash,
                policy=normalized,
                updated_at=now,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def upsert_stage_cache(self, stage_name: str, config_hash: str, policy_version: int, payload: dict[str, Any]) -> None:
        conn = self._connect()
        try:
            now = utc_now_iso()
            serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO stage_cache_ledger (stage_name, bound_config_hash, policy_version, status, payload_json, updated_at)
                VALUES (?, ?, ?, 'VALID', ?, ?)
                ON CONFLICT(stage_name) DO UPDATE SET
                    bound_config_hash = excluded.bound_config_hash,
                    policy_version = excluded.policy_version,
                    status = 'VALID',
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (stage_name, config_hash, policy_version, serialized, now),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def get_stage_cache(self, stage_name: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT stage_name, bound_config_hash, policy_version, status, payload_json, updated_at FROM stage_cache_ledger WHERE stage_name = ?",
                (stage_name,),
            ).fetchone()
            if row is None:
                return None
            return {
                "stage_name": str(row["stage_name"]),
                "bound_config_hash": str(row["bound_config_hash"]),
                "policy_version": int(row["policy_version"]),
                "status": str(row["status"]),
                "payload": json.loads(str(row["payload_json"])),
                "updated_at": str(row["updated_at"]),
            }
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def record_receipt(
        self,
        receipt_id: str,
        request_id: str,
        expected_config_hash: str,
        status: str,
        selected_lanes: list[dict[str, Any]],
        excluded_lanes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Persist ranking receipt only if expected_config_hash matches active policy."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT policy_version, config_hash FROM alley_policies WHERE id = 1").fetchone()
            assert row is not None
            active_version = int(row["policy_version"])
            active_hash = str(row["config_hash"])
            if expected_config_hash != active_hash:
                conn.execute("ROLLBACK")
                raise StaleConfigHashError(expected_config_hash, active_hash)
            now = utc_now_iso()
            conn.execute(
                """
                INSERT OR REPLACE INTO rank_receipts
                (receipt_id, request_id, policy_version, config_hash, status, selected_lanes_json, excluded_lanes_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt_id,
                    request_id,
                    active_version,
                    active_hash,
                    status,
                    json.dumps(selected_lanes, ensure_ascii=False),
                    json.dumps(excluded_lanes, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("COMMIT")
            return {
                "receipt_id": receipt_id,
                "request_id": request_id,
                "policy_version": active_version,
                "config_hash": active_hash,
                "status": status,
                "created_at": now,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def list_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT receipt_id, request_id, policy_version, config_hash, status, selected_lanes_json, excluded_lanes_json, created_at
                FROM rank_receipts ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "receipt_id": str(r["receipt_id"]),
                    "request_id": str(r["request_id"]),
                    "policy_version": int(r["policy_version"]),
                    "config_hash": str(r["config_hash"]),
                    "status": str(r["status"]),
                    "selected_lanes": json.loads(str(r["selected_lanes_json"])),
                    "excluded_lanes": json.loads(str(r["excluded_lanes_json"])),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]
        finally:
            if conn is not self._memory_conn:
                conn.close()

    def export_snapshot(self, output_path: str | Path) -> Path:
        policy = self.get_active_policy()
        receipts = self.list_receipts(limit=50)
        stages = {}
        for name in self.DOWNSTREAM_STAGES:
            stages[name] = self.get_stage_cache(name)
        snapshot = {
            "degraded_mode": self.degraded_mode,
            "degraded_reason": self.degraded_reason,
            "active_policy": {
                "policy_version": policy.policy_version,
                "config_hash": policy.config_hash,
                "policy": policy.policy,
                "updated_at": policy.updated_at,
            },
            "stage_caches": stages,
            "receipts": receipts,
        }
        dest = Path(output_path)
        atomic_write_json(dest, snapshot)
        return dest
