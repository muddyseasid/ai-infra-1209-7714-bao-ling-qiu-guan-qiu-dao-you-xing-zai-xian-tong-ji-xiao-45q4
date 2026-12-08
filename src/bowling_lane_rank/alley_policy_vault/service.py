"""Policy validation, optimistic-lock publishing, and config_hash invalidation propagation."""

from __future__ import annotations

import math
from typing import Any

from bowling_lane_rank.alley_store import AlleyStore, PolicyRecord

from .contracts import AlleyPolicySnapshot, MaintenanceWindow, PolicyRotationResult


class PolicyValidationError(ValueError):
    """Raised when a proposed alley policy violates structural or range invariants."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message


def _validate_policy_dict(raw_policy: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_policy, dict):
        raise PolicyValidationError("INVALID_POLICY_PAYLOAD", "Policy payload must be a dict.")

    temperature = float(raw_policy.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise PolicyValidationError("INVALID_TEMPERATURE", f"temperature must be > 0, got {temperature}")

    top_k = int(raw_policy.get("top_k", 5))
    if top_k <= 0 or top_k > 32:
        raise PolicyValidationError("INVALID_TOP_K", f"top_k must be in [1, 32], got {top_k}")

    max_consec = int(raw_policy.get("max_consecutive_pattern", 2))
    if max_consec <= 0:
        raise PolicyValidationError("INVALID_MAX_CONSECUTIVE", "max_consecutive_pattern must be >= 1")

    variance_eps = float(raw_policy.get("variance_eps", 1e-8))
    if not math.isfinite(variance_eps) or variance_eps <= 0.0:
        raise PolicyValidationError("INVALID_VARIANCE_EPS", "variance_eps must be positive and finite.")

    raw_quotas = raw_policy.get("pattern_quotas") or {}
    if not isinstance(raw_quotas, dict) or not raw_quotas:
        raise PolicyValidationError("EMPTY_PATTERN_QUOTAS", "pattern_quotas must be a non-empty mapping.")
    clean_quotas: dict[str, float] = {}
    for pattern, weight in raw_quotas.items():
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise PolicyValidationError("INVALID_QUOTA_WEIGHT", f"Negative/invalid quota for {pattern}: {weight}")
        clean_quotas[str(pattern).strip().lower()] = w
    if sum(clean_quotas.values()) <= 0.0:
        raise PolicyValidationError("ZERO_QUOTA_SUM", "Sum of pattern_quotas must be positive.")

    raw_windows = raw_policy.get("oiler_maintenance_windows") or []
    if not isinstance(raw_windows, list):
        raise PolicyValidationError("INVALID_MAINT_WINDOWS", "oiler_maintenance_windows must be a list.")
    clean_windows: list[dict[str, Any]] = []
    for item in raw_windows:
        if not isinstance(item, dict):
            raise PolicyValidationError("INVALID_MAINT_WINDOW_ITEM", "Maintenance window entry must be an object.")
        lane_id = str(item.get("lane_id") or "").strip()
        start_min = int(item.get("start_min"))
        end_min = int(item.get("end_min"))
        reason = str(item.get("reason") or "scheduled_oiler_maint").strip()
        if not lane_id or start_min < 0 or end_min <= start_min:
            raise PolicyValidationError(
                "INVALID_MAINT_INTERVAL",
                f"Invalid half-open window [{start_min}, {end_min}) for lane {lane_id!r}.",
            )
        clean_windows.append(
            {
                "lane_id": lane_id,
                "start_min": start_min,
                "end_min": end_min,
                "reason": reason,
            }
        )

    guard = _validate_telemetry_guard(raw_policy)

    return {
        "temperature": temperature,
        "top_k": top_k,
        "max_consecutive_pattern": max_consec,
        "variance_eps": variance_eps,
        "pattern_quotas": clean_quotas,
        "oiler_maintenance_windows": clean_windows,
        **guard,
    }


def _validate_telemetry_guard(raw_policy: dict[str, Any]) -> dict[str, Any]:
    """Validate robust spike-isolation and wear-screening policy knobs with safe defaults."""

    def _finite(name: str, default: float, *, positive: bool = False) -> float:
        raw = raw_policy.get(name, default)
        val = float(raw)
        if not math.isfinite(val):
            raise PolicyValidationError("INVALID_TELEMETRY_GUARD", f"{name} must be finite, got {raw!r}")
        if positive and val <= 0.0:
            raise PolicyValidationError("INVALID_TELEMETRY_GUARD", f"{name} must be positive, got {val}")
        return val

    enabled = bool(raw_policy.get("telemetry_guard_enabled", True))
    robust_z = _finite("robust_z_threshold", 3.5, positive=True)
    spike_fraction = _finite("max_spike_fraction", 0.25)
    if not 0.0 < spike_fraction <= 1.0:
        raise PolicyValidationError(
            "INVALID_TELEMETRY_GUARD",
            f"max_spike_fraction must lie in (0, 1], got {spike_fraction}",
        )
    min_batch = int(raw_policy.get("min_spike_batch_size", 4))
    if min_batch < 1:
        raise PolicyValidationError("INVALID_TELEMETRY_GUARD", "min_spike_batch_size must be >= 1")
    wear_min_points = int(raw_policy.get("wear_history_min_points", 5))
    if wear_min_points < 2:
        raise PolicyValidationError("INVALID_TELEMETRY_GUARD", "wear_history_min_points must be >= 2")
    tau_threshold = _finite("wear_mk_tau_threshold", 0.6)
    if not 0.0 < tau_threshold <= 1.0:
        raise PolicyValidationError("INVALID_TELEMETRY_GUARD", "wear_mk_tau_threshold must lie in (0, 1]")
    slope_min = _finite("wear_abs_slope_min", 1e-4, positive=True)
    wear_penalty = _finite("wear_penalty_logit", 1.25, positive=True)
    severe_penalty = _finite("severe_wear_penalty_logit", 2.5, positive=True)
    severe_relative = _finite("severe_wear_relative_slope", 0.02, positive=True)

    return {
        "telemetry_guard_enabled": enabled,
        "robust_z_threshold": robust_z,
        "max_spike_fraction": spike_fraction,
        "min_spike_batch_size": min_batch,
        "wear_history_min_points": wear_min_points,
        "wear_mk_tau_threshold": tau_threshold,
        "wear_abs_slope_min": slope_min,
        "wear_penalty_logit": wear_penalty,
        "severe_wear_penalty_logit": severe_penalty,
        "severe_wear_relative_slope": severe_relative,
    }


def _to_snapshot(record: PolicyRecord) -> AlleyPolicySnapshot:
    p = record.policy
    windows = tuple(
        MaintenanceWindow(
            lane_id=str(w["lane_id"]),
            start_min=int(w["start_min"]),
            end_min=int(w["end_min"]),
            reason=str(w.get("reason", "oiler_maint")),
        )
        for w in p.get("oiler_maintenance_windows", [])
    )
    return AlleyPolicySnapshot(
        policy_version=record.policy_version,
        config_hash=record.config_hash,
        temperature=float(p["temperature"]),
        top_k=int(p["top_k"]),
        max_consecutive_pattern=int(p["max_consecutive_pattern"]),
        variance_eps=float(p["variance_eps"]),
        pattern_quotas={str(k): float(v) for k, v in p["pattern_quotas"].items()},
        maintenance_windows=windows,
        updated_at=record.updated_at,
        telemetry_guard_enabled=bool(p.get("telemetry_guard_enabled", True)),
        robust_z_threshold=float(p.get("robust_z_threshold", 3.5)),
        max_spike_fraction=float(p.get("max_spike_fraction", 0.25)),
        min_spike_batch_size=int(p.get("min_spike_batch_size", 4)),
        wear_history_min_points=int(p.get("wear_history_min_points", 5)),
        wear_mk_tau_threshold=float(p.get("wear_mk_tau_threshold", 0.6)),
        wear_abs_slope_min=float(p.get("wear_abs_slope_min", 1e-4)),
        wear_penalty_logit=float(p.get("wear_penalty_logit", 1.25)),
        severe_wear_penalty_logit=float(p.get("severe_wear_penalty_logit", 2.5)),
        severe_wear_relative_slope=float(p.get("severe_wear_relative_slope", 0.02)),
    )


class AlleyPolicyVaultService:
    """Manages active policy lookup, optimistic-lock rotation, and downstream invalidation."""

    def __init__(self, store: AlleyStore) -> None:
        self.store = store

    def get_active_snapshot(self) -> AlleyPolicySnapshot:
        return _to_snapshot(self.store.get_active_policy())

    def rotate_policy(self, updates: dict[str, Any], expected_version: int) -> PolicyRotationResult:
        """Merge updates into active policy, enforce optimistic lock, and invalidate downstream stages."""
        prev_record = self.store.get_active_policy()
        merged = dict(prev_record.policy)
        merged.update(updates)
        validated = _validate_policy_dict(merged)
        new_record = self.store.publish_policy(validated, expected_version=expected_version)
        snapshot = _to_snapshot(new_record)

        invalidated: list[str] = []
        for stage in AlleyStore.DOWNSTREAM_STAGES:
            cached = self.store.get_stage_cache(stage)
            if cached is not None and cached["status"] == "INVALIDATED":
                invalidated.append(stage)
            elif cached is None:
                invalidated.append(stage)

        return PolicyRotationResult(
            previous_version=prev_record.policy_version,
            previous_config_hash=prev_record.config_hash,
            snapshot=snapshot,
            invalidated_stages=tuple(invalidated),
            status_code="POLICY_ROTATED",
        )

    def check_stage_cache_freshness(self, stage_name: str, supplied_hash: str) -> tuple[bool, str]:
        """Verify whether a downstream stage's config_hash matches the active vault policy."""
        active = self.store.get_active_policy()
        if supplied_hash != active.config_hash:
            return False, f"STALE_CONFIG_HASH:{supplied_hash}!={active.config_hash}"
        cached = self.store.get_stage_cache(stage_name)
        if cached is not None and cached["status"] != "VALID":
            return False, f"STAGE_CACHE_{cached['status']}"
        return True, "FRESH"

    def diff_against_previous(self, target_policy: dict[str, Any]) -> dict[str, Any]:
        """Compute structural diff between current active policy and a proposed policy payload."""
        current = self.store.get_active_policy()
        validated = _validate_policy_dict(target_policy)
        changed_fields: list[str] = []
        tracked_keys = (
            "temperature",
            "top_k",
            "max_consecutive_pattern",
            "variance_eps",
            "pattern_quotas",
            "oiler_maintenance_windows",
            "telemetry_guard_enabled",
            "robust_z_threshold",
            "max_spike_fraction",
            "min_spike_batch_size",
            "wear_history_min_points",
            "wear_mk_tau_threshold",
            "wear_abs_slope_min",
            "wear_penalty_logit",
            "severe_wear_penalty_logit",
            "severe_wear_relative_slope",
        )
        for key in tracked_keys:
            if current.policy.get(key) != validated.get(key):
                changed_fields.append(key)
        return {
            "active_version": current.policy_version,
            "active_config_hash": current.config_hash,
            "changed_fields": changed_fields,
            "would_invalidate_downstream": bool(changed_fields),
        }

    def list_stage_freshness(self) -> dict[str, dict[str, Any]]:
        """Inspect cached config_hash status across all downstream ranking stages."""
        active = self.store.get_active_policy()
        report: dict[str, dict[str, Any]] = {}
        for stage in AlleyStore.DOWNSTREAM_STAGES:
            entry = self.store.get_stage_cache(stage)
            if entry is None:
                report[stage] = {"status": "EMPTY", "bound_config_hash": None, "matches_active": False}
            else:
                matches = entry["status"] == "VALID" and entry["bound_config_hash"] == active.config_hash
                report[stage] = {
                    "status": entry["status"],
                    "bound_config_hash": entry["bound_config_hash"],
                    "policy_version": entry["policy_version"],
                    "matches_active": matches,
                }
        return report
