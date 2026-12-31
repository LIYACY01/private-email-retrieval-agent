"""Non-LLM baselines and shared scenario / failure-bucket helpers (SPEC.md 4.4).

Implements three zero-cost reference baselines used by the controlled matrix:
  - ``V_const``: constant policy lookup (always-Exact / always-HNSW /
    always-IVF-Flat) evaluated directly against the frozen Phase 1 Pareto grid.
  - ``V_rand5``: offline random search drawing ``k_draws`` configs without
    replacement from the Phase 1 candidate grid and taking ``best-so-far``
    (1,000 Monte Carlo trials by default).
  - ``V_rule``: the deterministic post-hoc expert heuristic router in
    :mod:`src.baselines.rule_router` (explicitly disclosed as a same-source
    post-hoc expert heuristic upper bound).

All JSON outputs are pure numeric/serializable data; no raw email content,
hostnames, local drive paths, or API keys are included.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.rule_router import RULE_ROUTER_DISCLOSURE, route_by_rules
from src.evaluator import CHANNEL1_ENGINES, compute_feasible_qps, evaluate_ann_engine

SCHEMA_VERSION = "1.0"
GRID_SOURCE = "phase1_pareto_grid"
GRID_DISCLOSURE = "Candidate grid is defined by Phase 1 Pareto sweep (SPEC.md 4.4)."
ORACLE_RATIO_THRESHOLD = 0.50

SCENARIOS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "small_cold_start",
        "dataset": "enron_3k",
        "benchmark_relpath": ".local_data/benchmarks/enron_3k",
        "pareto_relpath": "outputs/baselines/pareto_3k.json",
        "profile_relpath": "outputs/baselines/profile_3k.json",
        "r_target": 0.98,
        "m_limit": 120.0,
        "b_limit": 0.10,
        "oracle_best_feasible_qps": 26541.59,
    },
    "B": {
        "label": "large_high_recall",
        "dataset": "enron_30k",
        "benchmark_relpath": ".local_data/benchmarks/enron_30k",
        "pareto_relpath": "outputs/baselines/pareto_30k.json",
        "profile_relpath": "outputs/baselines/profile_30k.json",
        "r_target": 0.92,
        "m_limit": 150.0,
        "b_limit": math.inf,
        "oracle_best_feasible_qps": 25270.87,
    },
    "C": {
        "label": "large_tight_memory",
        "dataset": "enron_30k",
        "benchmark_relpath": ".local_data/benchmarks/enron_30k",
        "pareto_relpath": "outputs/baselines/pareto_30k.json",
        "profile_relpath": "outputs/baselines/profile_30k.json",
        "r_target": 0.85,
        "m_limit": 70.0,
        "b_limit": math.inf,
        "oracle_best_feasible_qps": 1572.43,
    },
}

FAILURE_BUCKETS: tuple[str, ...] = (
    "SYNTAX_OR_API_ERROR",
    "MEMORY_EXCEEDED",
    "RECALL_BELOW_TARGET",
    "SUBOPTIMAL_PARAMS",
    "SUCCESS",
)

_SEVERITY_ORDER: dict[str, int] = {
    "SUCCESS": 4,
    "SUBOPTIMAL_PARAMS": 3,
    "RECALL_BELOW_TARGET": 2,
    "MEMORY_EXCEEDED": 1,
    "SYNTAX_OR_API_ERROR": 0,
}

_DETAIL_MAX_CHARS = 400


# ---------------------------------------------------------------------------
# Generic numeric / JSON helpers
# ---------------------------------------------------------------------------
def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_float_or_zero(value: Any) -> float:
    if not _is_finite_number(value):
        return 0.0
    return float(value)


def _finite_float_or_none(value: Any) -> float | None:
    if not _is_finite_number(value):
        return None
    return float(value)


def _normalize_limit(value: Any) -> float:
    if value is None:
        return math.inf
    if isinstance(value, bool):
        raise ValueError(f"limit must be a number or None, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"limit must be a number or None, got {value!r}") from exc
    if math.isnan(f):
        raise ValueError("limit must not be NaN")
    if f < 0.0:
        raise ValueError(f"limit must be >= 0, got {value!r}")
    return f


def _limit_to_json(value: float) -> float | None:
    f = float(value)
    return None if math.isinf(f) else f


def _extract_recall_raw(row: dict[str, Any]) -> Any:
    raw = row.get("recall_at_10")
    if raw is None:
        raw = row.get("recall_at_k")
    return raw


def _truncate_detail(text: str, max_chars: int = _DETAIL_MAX_CHARS) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)] + "..."


def _params_match(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    pa = dict(a or {})
    pb = dict(b or {})
    if set(pa.keys()) != set(pb.keys()):
        return False
    for key in pa:
        va, vb = pa[key], pb[key]
        if va == vb:
            continue
        if _is_finite_number(va) and _is_finite_number(vb) and float(va) == float(vb):
            continue
        return False
    return True


def _lookup_row(
    results: list[dict[str, Any]],
    engine: str,
    params: dict[str, Any] | None,
    *,
    context: str,
) -> dict[str, Any]:
    for row in results:
        if not isinstance(row, dict):
            continue
        if str(row.get("engine")) != str(engine):
            continue
        if _params_match(row.get("params"), params):
            return row
    raise KeyError(
        f"Config not found in {context}: engine={engine!r}, params={dict(params or {})!r}"
    )


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    recall = _finite_float_or_none(_extract_recall_raw(row))
    return {
        "ok": bool(row.get("ok", False)),
        "status": row.get("status"),
        "recall_at_10": recall,
        "serving_peak_wset_mb": _finite_float_or_none(row.get("serving_peak_wset_mb")),
        "build_time_s": _finite_float_or_none(row.get("build_time_s")),
        "effective_qps": _finite_float_or_none(row.get("effective_qps")),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Scenario and data loaders
# ---------------------------------------------------------------------------
def get_scenario(scenario_id: str) -> dict[str, Any]:
    """Return a shallow copy of the canonical scenario config (A / B / C)."""
    if not isinstance(scenario_id, str):
        raise ValueError(
            f"scenario_id must be a str in {tuple(SCENARIOS)}, got {scenario_id!r}"
        )
    key = scenario_id.strip().upper()
    if key not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario_id {scenario_id!r}; expected one of {tuple(SCENARIOS)}"
        )
    return dict(SCENARIOS[key])


def _resolve_root(repo_root: Path | None) -> Path:
    return Path(repo_root).resolve() if repo_root is not None else REPO_ROOT


def _load_json_dict(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def load_pareto_json(
    scenario_id: str, repo_root: Path | None = None
) -> dict[str, Any]:
    scenario = get_scenario(scenario_id)
    root = _resolve_root(repo_root)
    return _load_json_dict(root / scenario["pareto_relpath"])


def load_profile_json(
    scenario_id: str, repo_root: Path | None = None
) -> dict[str, Any]:
    scenario = get_scenario(scenario_id)
    root = _resolve_root(repo_root)
    return _load_json_dict(root / scenario["profile_relpath"])


# ---------------------------------------------------------------------------
# Oracle and failure-bucket classification
# ---------------------------------------------------------------------------
def resolve_oracle_qps(
    pareto_data: dict[str, Any],
    *,
    r_target: float,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
) -> float:
    """Max ``FeasibleQPS`` over ``ok`` rows in ``channel1_results`` (0.0 if none)."""
    if not isinstance(pareto_data, dict):
        raise ValueError("pareto_data must be a dict")
    rows = pareto_data.get("channel1_results") or []
    m_lim = _normalize_limit(m_limit)
    b_lim = _normalize_limit(b_limit)
    best = 0.0
    for row in rows:
        if not isinstance(row, dict) or not row.get("ok"):
            continue
        fqps = compute_feasible_qps(
            row.get("effective_qps"),
            _extract_recall_raw(row),
            row.get("serving_peak_wset_mb"),
            row.get("build_time_s"),
            r_target=float(r_target),
            m_limit=m_lim,
            b_limit=b_lim,
        )
        if fqps > best:
            best = float(fqps)
    return float(best)


def classify_failure_bucket(
    result: dict[str, Any] | None,
    *,
    r_target: float,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
    oracle_best_feasible_qps: float | None = None,
    oracle_ratio: float = ORACLE_RATIO_THRESHOLD,
) -> tuple[str, str]:
    """Classify one attempt into the 4 mutually exclusive failure buckets.

    Strict priority (SPEC.md 4.4):
      1. ``SYNTAX_OR_API_ERROR``
      2. ``MEMORY_EXCEEDED``
      3. ``RECALL_BELOW_TARGET``
      4. ``SUBOPTIMAL_PARAMS``
      5. ``SUCCESS``

    Detail strings are neutral and never mention engine names or leak the raw
    Oracle QPS value. Returns ``(bucket, detail)``.
    """
    m_lim = _normalize_limit(m_limit)
    b_lim = _normalize_limit(b_limit)
    r_tgt = float(r_target)

    # Priority 1: execution / contract failure
    if result is None:
        return (
            "SYNTAX_OR_API_ERROR",
            _truncate_detail("execution_error: status=NONE; result is None"),
        )
    if not isinstance(result, dict):
        return (
            "SYNTAX_OR_API_ERROR",
            _truncate_detail(
                f"execution_error: status=INVALID; result_type={type(result).__name__}"
            ),
        )
    status = result.get("status", "UNKNOWN")
    ok_flag = bool(result.get("ok", False))
    raw_rec = _extract_recall_raw(result)
    mem_raw = result.get("serving_peak_wset_mb")
    bld_raw = result.get("build_time_s")
    qps_raw = result.get("effective_qps")

    invalid_fields: list[str] = []
    if not _is_finite_number(raw_rec):
        invalid_fields.append("recall_at_10")
    if not _is_finite_number(mem_raw):
        invalid_fields.append("serving_peak_wset_mb")
    if not _is_finite_number(bld_raw):
        invalid_fields.append("build_time_s")
    if not _is_finite_number(qps_raw):
        invalid_fields.append("effective_qps")
    if _is_finite_number(qps_raw) and float(qps_raw) <= 0.0:
        invalid_fields.append("effective_qps<=0")

    if (not ok_flag) or invalid_fields:
        err = result.get("error")
        if not ok_flag:
            msg = str(err) if err else (
                "invalid_or_missing_metrics=" + ",".join(invalid_fields)
                if invalid_fields
                else "ok is not true"
            )
        else:
            msg = "invalid_or_missing_metrics=" + ",".join(invalid_fields)
        detail = _truncate_detail(f"execution_error: status={status}; {msg}")
        return "SYNTAX_OR_API_ERROR", detail

    rec = float(raw_rec)
    mem = float(mem_raw)
    bld = float(bld_raw)
    qps = float(qps_raw)

    # Priority 2: online memory gate
    if mem > m_lim:
        return (
            "MEMORY_EXCEEDED",
            f"serving_peak_wset_mb={mem:.2f} > {m_lim:.2f} MB (+{mem - m_lim:.2f} MB)",
        )

    # Priority 3: recall gate
    if rec < r_tgt:
        return (
            "RECALL_BELOW_TARGET",
            f"recall_at_10={rec:.4f} < {r_tgt:.4f} (-{r_tgt - rec:.4f})",
        )

    # Priority 4a: build-time gate
    if bld > b_lim:
        return (
            "SUBOPTIMAL_PARAMS",
            f"build_time_s={bld:.4f} > {b_lim:.4f} s (+{bld - b_lim:.4f} s)",
        )

    # Priority 4b: throughput ratio vs Oracle (do not leak raw Oracle QPS)
    fqps = compute_feasible_qps(
        qps,
        rec,
        mem,
        bld,
        r_target=r_tgt,
        m_limit=m_lim,
        b_limit=b_lim,
    )
    if (
        oracle_best_feasible_qps is not None
        and _is_finite_number(oracle_best_feasible_qps)
        and float(oracle_best_feasible_qps) > 0.0
    ):
        oracle_qps = float(oracle_best_feasible_qps)
        if fqps < float(oracle_ratio) * oracle_qps:
            return (
                "SUBOPTIMAL_PARAMS",
                f"effective_qps={qps:.2f} is below target throughput ratio "
                f"({fqps / oracle_qps:.4f} < {float(oracle_ratio):.2f})",
            )

    return "SUCCESS", "all_constraints_met"


def rank_attempt_key(
    bucket: str,
    metrics: dict[str, Any] | None,
    feasible_qps: float = 0.0,
) -> tuple[int, int, float, int, float, float, float]:
    """Return a strictly comparable "higher is better" attempt ranking key."""
    m = metrics if isinstance(metrics, dict) else {}

    fqps = _finite_float_or_zero(feasible_qps)
    is_success = 1 if bucket == "SUCCESS" else 0
    is_feasible = (
        1
        if (fqps > 0.0 and bucket in ("SUCCESS", "SUBOPTIMAL_PARAMS"))
        else 0
    )
    severity = int(_SEVERITY_ORDER.get(bucket, 0))

    if bucket == "SYNTAX_OR_API_ERROR":
        tie1, tie2, tie3 = -1.0, -1.0, -1e9
    else:
        rec = _finite_float_or_zero(_extract_recall_raw(m))
        qps = _finite_float_or_zero(m.get("effective_qps"))
        mem = _finite_float_or_zero(m.get("serving_peak_wset_mb"))
        if bucket == "MEMORY_EXCEEDED":
            tie1, tie2, tie3 = -mem, rec, qps
        else:
            tie1, tie2, tie3 = rec, qps, -mem

    return (
        int(is_success),
        int(is_feasible),
        float(fqps),
        int(severity),
        float(tie1),
        float(tie2),
        float(tie3),
    )


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def _resolve_n_docs(
    scenario_id: str,
    pareto_data: dict[str, Any],
    repo_root: Path | None,
) -> int:
    n_docs = pareto_data.get("n_docs")
    if _is_finite_number(n_docs) and float(n_docs) >= 1:
        return int(float(n_docs))
    profile = load_profile_json(scenario_id, repo_root)
    n_docs = profile.get("n_docs")
    if not _is_finite_number(n_docs) or float(n_docs) < 1:
        raise ValueError(f"Unable to determine n_docs for scenario {scenario_id!r}")
    return int(float(n_docs))


def run_v_const(
    scenario_id: str,
    pareto_data: dict[str, Any] | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the 3 canonical constant policies via exact Pareto lookup."""
    sid = scenario_id.strip().upper() if isinstance(scenario_id, str) else scenario_id
    scenario = get_scenario(scenario_id)
    if pareto_data is None:
        pareto_data = load_pareto_json(sid, repo_root)
    results = pareto_data.get("channel1_results") or []
    n_docs = _resolve_n_docs(sid, pareto_data, repo_root)

    r_target = float(scenario["r_target"])
    m_limit = float(scenario["m_limit"])
    b_limit = float(scenario["b_limit"])
    oracle = resolve_oracle_qps(
        pareto_data,
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
    )

    policies_spec: dict[str, tuple[str, dict[str, Any]]] = {
        "always_exact": ("exact", {}),
        "always_hnsw": (
            "hnsw",
            {"M": 16, "efConstruction": 200, "efSearch": 64},
        ),
        "always_ivf_flat": (
            "ivf_flat",
            {"nlist": 64 if n_docs < 10000 else 128, "nprobe": 16},
        ),
    }

    policies: dict[str, dict[str, Any]] = {}
    for name, (engine, params) in policies_spec.items():
        if engine not in CHANNEL1_ENGINES:
            raise ValueError(f"Unsupported Channel 1 engine {engine!r}")
        row = _lookup_row(
            results,
            engine,
            params,
            context=f"V_const policy {name!r} / scenario {sid!r}",
        )
        metrics = _row_metrics(row)
        fqps = compute_feasible_qps(
            metrics["effective_qps"],
            metrics["recall_at_10"],
            metrics["serving_peak_wset_mb"],
            metrics["build_time_s"],
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
        )
        bucket, detail = classify_failure_bucket(
            row,
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
            oracle_best_feasible_qps=oracle,
        )
        policies[name] = {
            "policy": name,
            "engine": engine,
            "params": params,
            "found": True,
            "ok": metrics["ok"],
            "recall_at_10": metrics["recall_at_10"],
            "serving_peak_wset_mb": metrics["serving_peak_wset_mb"],
            "build_time_s": metrics["build_time_s"],
            "effective_qps": metrics["effective_qps"],
            "feasible_qps": float(fqps),
            "feasible_qps_normalized": (float(fqps) / oracle if oracle > 0.0 else 0.0),
            "bucket": bucket,
            "bucket_detail": detail,
            "success": bucket == "SUCCESS",
        }

    best_name = max(
        policies,
        key=lambda nm: rank_attempt_key(
            policies[nm]["bucket"],
            policies[nm],
            policies[nm]["feasible_qps"],
        ),
    )
    return {
        "baseline": "V_const",
        "scenario_id": sid,
        "dataset": scenario["dataset"],
        "oracle_best_feasible_qps": float(oracle),
        "policies": policies,
        "best_policy": best_name,
        "best_bucket": policies[best_name]["bucket"],
        "best_feasible_qps": policies[best_name]["feasible_qps"],
        "best_feasible_qps_normalized": policies[best_name][
            "feasible_qps_normalized"
        ],
        "n_success_policies": sum(
            1 for p in policies.values() if p["success"]
        ),
    }


def run_v_rand5(
    scenario_id: str,
    pareto_data: dict[str, Any] | None = None,
    *,
    n_trials: int = 1000,
    k_draws: int = 5,
    seed: int = 42,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Offline random search baseline over the frozen Phase 1 Pareto grid."""
    sid = scenario_id.strip().upper() if isinstance(scenario_id, str) else scenario_id
    scenario = get_scenario(scenario_id)
    if pareto_data is None:
        pareto_data = load_pareto_json(sid, repo_root)
    if isinstance(n_trials, bool) or int(n_trials) < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")
    if isinstance(k_draws, bool) or int(k_draws) < 1:
        raise ValueError(f"k_draws must be >= 1, got {k_draws!r}")
    n_trials = int(n_trials)
    k_draws = int(k_draws)
    seed = int(seed)

    r_target = float(scenario["r_target"])
    m_limit = float(scenario["m_limit"])
    b_limit = float(scenario["b_limit"])
    oracle = resolve_oracle_qps(
        pareto_data,
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
    )

    results = pareto_data.get("channel1_results") or []
    rows = [
        row
        for row in results
        if isinstance(row, dict) and row.get("ok")
    ]
    n_grid = len(rows)
    if n_grid < k_draws:
        raise ValueError(
            f"grid_size ({n_grid}) must be >= k_draws ({k_draws}) for scenario {sid!r}"
        )

    keys: list[tuple[Any, ...]] = []
    buckets: list[str] = []
    fqps_list: list[float] = []
    for row in rows:
        fqps = compute_feasible_qps(
            row.get("effective_qps"),
            _extract_recall_raw(row),
            row.get("serving_peak_wset_mb"),
            row.get("build_time_s"),
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
        )
        bucket, _detail = classify_failure_bucket(
            row,
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
            oracle_best_feasible_qps=oracle,
        )
        keys.append(rank_attempt_key(bucket, row, fqps))
        buckets.append(bucket)
        fqps_list.append(float(fqps))

    n_success = sum(1 for b in buckets if b == "SUCCESS")
    n_feasible = sum(1 for f in fqps_list if f > 0.0)

    total_comb = math.comb(n_grid, k_draws)

    def _hypergeom_prob(n_good: int) -> float:
        if n_grid - n_good < k_draws:
            return 1.0
        return 1.0 - math.comb(n_grid - n_good, k_draws) / total_comb

    theoretical_success_rate = _hypergeom_prob(n_success)
    theoretical_feasible_rate = _hypergeom_prob(n_feasible)

    rng = np.random.default_rng(seed)
    best_fqps_arr = np.zeros(n_trials, dtype=np.float64)
    best_norm_arr = np.zeros(n_trials, dtype=np.float64)
    bucket_counts: dict[str, int] = {b: 0 for b in FAILURE_BUCKETS}
    n_trials_success = 0
    n_trials_feasible = 0

    for t in range(n_trials):
        draw = rng.choice(n_grid, size=k_draws, replace=False)
        best_idx = int(max((int(i) for i in draw), key=lambda i: keys[i]))
        best_fqps = fqps_list[best_idx]
        best_bucket = buckets[best_idx]
        best_fqps_arr[t] = best_fqps
        best_norm_arr[t] = best_fqps / oracle if oracle > 0.0 else 0.0
        bucket_counts[best_bucket] = bucket_counts.get(best_bucket, 0) + 1
        if best_bucket == "SUCCESS":
            n_trials_success += 1
        if best_fqps > 0.0:
            n_trials_feasible += 1

    p25, p50, p75, p90 = np.percentile(
        best_fqps_arr, [25.0, 50.0, 75.0, 90.0]
    )
    return {
        "baseline": "V_rand5",
        "baseline_disclosure": (
            "Offline Monte Carlo random search over the Phase 1 Pareto grid "
            "(same-source candidate set; zero LLM cost)."
        ),
        "scenario_id": sid,
        "dataset": scenario["dataset"],
        "grid_source": GRID_SOURCE,
        "grid_disclosure": GRID_DISCLOSURE,
        "grid_size": int(n_grid),
        "n_success_in_grid": int(n_success),
        "n_feasible_in_grid": int(n_feasible),
        "n_trials": int(n_trials),
        "k_draws": int(k_draws),
        "seed": int(seed),
        "oracle_best_feasible_qps": float(oracle),
        "expected_success_rate": float(n_trials_success) / float(n_trials),
        "expected_feasible_rate": float(n_trials_feasible) / float(n_trials),
        "theoretical_success_rate": float(theoretical_success_rate),
        "theoretical_feasible_rate": float(theoretical_feasible_rate),
        "mean_best_feasible_qps": float(np.mean(best_fqps_arr)),
        "std_best_feasible_qps": float(np.std(best_fqps_arr)),
        "median_best_feasible_qps": float(p50),
        "p25_best_feasible_qps": float(p25),
        "p75_best_feasible_qps": float(p75),
        "p90_best_feasible_qps": float(p90),
        "mean_best_feasible_qps_normalized": float(np.mean(best_norm_arr)),
        "failure_bucket_counts": bucket_counts,
    }


def run_v_rule(
    scenario_id: str,
    pareto_data: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    *,
    live: bool = False,
    repo_root: Path | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Evaluate the deterministic post-hoc expert heuristic router ``V_rule``."""
    sid = scenario_id.strip().upper() if isinstance(scenario_id, str) else scenario_id
    scenario = get_scenario(scenario_id)
    root = _resolve_root(repo_root)

    if profile is None:
        profile = load_profile_json(sid, repo_root)
    if not isinstance(profile, dict):
        raise ValueError("profile must be a dict")

    r_target = float(scenario["r_target"])
    m_limit = float(scenario["m_limit"])
    b_limit = float(scenario["b_limit"])
    engine, params, rule_reason = route_by_rules(
        profile,
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
    )
    if engine not in CHANNEL1_ENGINES:
        raise ValueError(
            f"V_rule routed to unsupported Channel 1 engine {engine!r}; "
            f"allowed={CHANNEL1_ENGINES}"
        )

    if pareto_data is None:
        try:
            pareto_data = load_pareto_json(sid, repo_root)
        except FileNotFoundError:
            if not live:
                raise
            pareto_data = None

    if pareto_data is not None:
        oracle = resolve_oracle_qps(
            pareto_data,
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
        )
    else:
        oracle = float(scenario["oracle_best_feasible_qps"])

    if live:
        bench_dir = root / scenario["benchmark_relpath"]
        row = evaluate_ann_engine(
            bench_dir,
            engine,
            params,
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
            timeout_s=float(timeout_s),
        )
        eval_mode = "live"
    else:
        assert pareto_data is not None
        results = pareto_data.get("channel1_results") or []
        try:
            row = _lookup_row(
                results,
                engine,
                params,
                context=f"V_rule scenario {sid!r}",
            )
        except KeyError as exc:
            raise KeyError(
                f"{exc.args[0]}; use --live to evaluate uncached configs"
            ) from exc
        eval_mode = "pareto_lookup"

    metrics = _row_metrics(row)
    fqps = compute_feasible_qps(
        metrics["effective_qps"],
        metrics["recall_at_10"],
        metrics["serving_peak_wset_mb"],
        metrics["build_time_s"],
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
    )
    bucket, detail = classify_failure_bucket(
        row,
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
        oracle_best_feasible_qps=oracle,
    )
    return {
        "baseline": "V_rule",
        "baseline_disclosure": RULE_ROUTER_DISCLOSURE,
        "scenario_id": sid,
        "dataset": scenario["dataset"],
        "eval_mode": eval_mode,
        "engine": engine,
        "params": dict(params),
        "rule_reason": rule_reason,
        "oracle_best_feasible_qps": float(oracle),
        "metrics": metrics,
        "ok": metrics["ok"],
        "recall_at_10": metrics["recall_at_10"],
        "serving_peak_wset_mb": metrics["serving_peak_wset_mb"],
        "build_time_s": metrics["build_time_s"],
        "effective_qps": metrics["effective_qps"],
        "feasible_qps": float(fqps),
        "feasible_qps_normalized": float(fqps) / oracle if oracle > 0.0 else 0.0,
        "bucket": bucket,
        "bucket_detail": detail,
        "success": bucket == "SUCCESS",
    }


def _scenario_config_public(scenario: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": scenario["label"],
        "dataset": scenario["dataset"],
        "benchmark_relpath": scenario["benchmark_relpath"],
        "pareto_relpath": scenario["pareto_relpath"],
        "profile_relpath": scenario["profile_relpath"],
        "r_target": float(scenario["r_target"]),
        "m_limit": float(scenario["m_limit"]),
        "b_limit": _limit_to_json(float(scenario["b_limit"])),
        "oracle_best_feasible_qps_canonical": float(
            scenario["oracle_best_feasible_qps"]
        ),
    }


def run_all_non_llm_baselines(
    scenarios: tuple[str, ...] = ("A", "B", "C"),
    *,
    n_trials: int = 1000,
    k_draws: int = 5,
    seed: int = 42,
    repo_root: Path | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run ``V_const`` / ``V_rand5`` / ``V_rule`` across the given scenarios."""
    if not scenarios:
        raise ValueError("scenarios must contain at least one scenario id")
    root = _resolve_root(repo_root)

    scenario_results: dict[str, dict[str, Any]] = {}
    for raw_sid in scenarios:
        scenario = get_scenario(raw_sid)
        sid = str(raw_sid).strip().upper()
        pareto_data = load_pareto_json(sid, root)
        profile = load_profile_json(sid, root)
        scenario_results[sid] = {
            "scenario": _scenario_config_public(scenario),
            "V_const": run_v_const(sid, pareto_data, repo_root=root),
            "V_rand5": run_v_rand5(
                sid,
                pareto_data,
                n_trials=n_trials,
                k_draws=k_draws,
                seed=seed,
                repo_root=root,
            ),
            "V_rule": run_v_rule(
                sid,
                pareto_data,
                profile,
                live=False,
                repo_root=root,
            ),
        }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baselines": ["V_const", "V_rand5", "V_rule"],
        "grid_source": GRID_SOURCE,
        "grid_disclosure": GRID_DISCLOSURE,
        "disclosures": {
            "V_const": "Constant-policy lookup over the frozen Phase 1 Pareto grid.",
            "V_rand5": "Offline random search over the same Phase 1 candidate grid.",
            "V_rule": RULE_ROUTER_DISCLOSURE,
        },
        "n_trials": int(n_trials),
        "k_draws": int(k_draws),
        "seed": int(seed),
        "scenarios": scenario_results,
    }
    if out_json is not None:
        _atomic_write_json(Path(out_json), payload)
    return payload


def _parse_scenarios_arg(raw: str) -> tuple[str, ...]:
    parts = [p.strip().upper() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError("--scenarios must list at least one scenario id (e.g. A,B,C)")
    for sid in parts:
        get_scenario(sid)
    return tuple(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run non-LLM baselines (V_const, V_rand5, V_rule) across scenarios A/B/C."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "baselines" / "non_llm_baselines.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="A,B,C",
        help="Comma-separated scenario ids (default: A,B,C).",
    )
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--k-draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    scenarios = _parse_scenarios_arg(args.scenarios)
    payload = run_all_non_llm_baselines(
        scenarios,
        n_trials=args.n_trials,
        k_draws=args.k_draws,
        seed=args.seed,
        out_json=args.out,
    )
    for sid, block in payload["scenarios"].items():
        vr = block["V_rule"]
        vc = block["V_const"]
        v5 = block["V_rand5"]
        print(
            f"[{sid}] V_const best={vc['best_policy']}({vc['best_bucket']}) | "
            f"V_rand5 succ={v5['expected_success_rate']:.4f} "
            f"theo={v5['theoretical_success_rate']:.4f} "
            f"mean_fqps={v5['mean_best_feasible_qps']:.2f} | "
            f"V_rule {vr['engine']}={vr['params']} -> {vr['bucket']} "
            f"fqps={vr['feasible_qps']:.2f}"
        )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
