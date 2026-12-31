"""Deterministic expert heuristic router (``V_rule``) for the retrieval harness.

Honest disclosure: ``V_rule`` is a **post-hoc same-source expert heuristic
upper bound** (``post_hoc_expert_heuristic_upper_bound``, "同源事后专家规则上界").
Its thresholds were authored *after* inspecting the Phase 1 Pareto sweeps on
the same frozen Enron snapshots, so it is NOT a fair zero-knowledge LLM
competitor. It exists solely to demarcate the boundary between "when a compact
rule table is enough" and "when an LLM Agent needs free code generation and
self-correction".

The decision function only consumes numeric ``DataProfile`` statistics
(``n_docs``, ``dim``, ``raw_vectors_mb``, ``est_intrinsic_dim_90pct``) plus the
scenario constraints (``r_target``, ``m_limit``, ``b_limit``). It never reads
raw email content, queries, or Ground Truth.
"""

from __future__ import annotations

import math
from typing import Any

RULE_ROUTER_DISCLOSURE = "post_hoc_expert_heuristic_upper_bound"

_FLAT_RUNTIME_BASELINE_MB = 50.0
_PQ_M_CHOICES = (32, 16, 8, 4)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _require_positive_int(value: Any, name: str) -> int:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite integer >= 1, got {value!r}")
    f = float(value)
    if f < 1.0 or f != int(f):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(f)


def _require_nonnegative_float(value: Any, name: str) -> float:
    if not _is_finite_number(value):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    f = float(value)
    if f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return f


def _normalize_limit(value: Any, name: str) -> float:
    if value is None:
        return math.inf
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number or None, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number or None, got {value!r}") from exc
    if math.isnan(f):
        raise ValueError(f"{name} must not be NaN")
    if f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return f


def route_by_rules(
    profile: dict[str, Any],
    *,
    r_target: float,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
) -> tuple[str, dict[str, Any], str]:
    """Route a benchmark scenario to ``(engine_name, params, rule_reason)``.

    This ~20-line core decision function is a deterministic post-hoc expert
    heuristic upper bound (see module docstring).
    """
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict containing DataProfile stats")

    n_docs = _require_positive_int(profile.get("n_docs"), "profile['n_docs']")
    dim = _require_positive_int(profile.get("dim"), "profile['dim']")
    raw_vectors_mb = _require_nonnegative_float(
        profile.get("raw_vectors_mb"), "profile['raw_vectors_mb']"
    )
    intrinsic_dim = _require_nonnegative_float(
        profile.get("est_intrinsic_dim_90pct"),
        "profile['est_intrinsic_dim_90pct']",
    )

    if not _is_finite_number(r_target):
        raise ValueError(f"r_target must be a finite number in [0, 1], got {r_target!r}")
    r_target_f = float(r_target)
    if r_target_f < 0.0 or r_target_f > 1.0:
        raise ValueError(f"r_target must be in [0, 1], got {r_target!r}")
    m_lim = _normalize_limit(m_limit, "m_limit")
    b_lim = _normalize_limit(b_limit, "b_limit")

    # Core rule table (20 lines): obey constraints and exploit data statistics.
    est_flat_serving_mb = raw_vectors_mb + _FLAT_RUNTIME_BASELINE_MB
    if n_docs <= 5000 and b_lim <= 0.15 and est_flat_serving_mb <= m_lim:
        return "exact", {}, "small_n_tight_build_exact"
    if est_flat_serving_mb > m_lim:
        nlist = 64 if n_docs < 10000 else 128
        nprobe = 16 if r_target_f <= 0.90 else (32 if r_target_f <= 0.95 else 64)
        nprobe = min(nprobe, nlist)
        if intrinsic_dim >= 128:
            return (
                "ivf_sq8",
                {"nlist": nlist, "nprobe": nprobe},
                "tight_mem_high_intrinsic_dim_sq8",
            )
        for m in _PQ_M_CHOICES:
            if dim % m == 0:
                return (
                    "ivf_pq",
                    {"nlist": nlist, "m": m, "nbits": 8, "nprobe": nprobe},
                    "tight_mem_low_intrinsic_dim_pq",
                )
        return (
            "ivf_sq8",
            {"nlist": nlist, "nprobe": nprobe},
            "tight_mem_dim_not_divisible_by_pq_m_sq8",
        )
    if n_docs > 5000:
        ef_search = 32 if r_target_f < 0.90 else (64 if r_target_f <= 0.95 else 128)
        return (
            "hnsw",
            {"M": 16, "efConstruction": 200, "efSearch": ef_search},
            "large_n_ample_mem_hnsw",
        )
    if r_target_f >= 0.98:
        return "exact", {}, "small_n_high_recall_exact"
    return (
        "hnsw",
        {"M": 16, "efConstruction": 200, "efSearch": 64},
        "small_n_default_hnsw",
    )


__all__ = ["RULE_ROUTER_DISCLOSURE", "route_by_rules"]
