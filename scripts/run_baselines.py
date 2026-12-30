"""Run controlled baseline Pareto sweeps and Channel 2 evaluation (T1.4).

Outputs:
  outputs/baselines/pareto_3k.json
  outputs/baselines/pareto_30k.json
  outputs/figures/baselines/
    enron_3k_pareto.png
    enron_30k_pareto_qps.png
    enron_30k_pareto_mem.png
    enron_30k_pq_vs_sq8_sweep.png

All Channel 1 metrics are collected via ``src.evaluator.evaluate_ann_engine()``
(two-stage isolated subprocesses: Stage A offline build, Stage B clean serving
process without ``vectors.npy``). Channel 2 runs separately via
``src.evaluator.evaluate_keyword_channel()`` on the 30 keyword/metadata queries
and is NEVER mixed with Channel 1 semantic Recall or serving memory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluator import (  # noqa: E402
    evaluate_ann_engine,
    evaluate_keyword_channel,
)

CORE_4_ENGINES = ("exact", "hnsw", "ivf_flat", "ivf_pq")
ALL_ANN_ENGINES = ("exact", "hnsw", "ivf_flat", "ivf_pq", "ivf_sq8")

ENGINE_STYLE: dict[str, dict[str, Any]] = {
    "exact": {"label": "Exact Flat", "color": "#1f2937", "marker": "D", "zorder": 5},
    "hnsw": {"label": "HNSW", "color": "#2563eb", "marker": "o", "zorder": 4},
    "ivf_flat": {"label": "IVF-Flat", "color": "#d97706", "marker": "s", "zorder": 3},
    "ivf_pq": {"label": "IVF-PQ", "color": "#dc2626", "marker": "^", "zorder": 4},
    "ivf_sq8": {"label": "IVF-SQ8 (candidate)", "color": "#059669", "marker": "P", "zorder": 5},
}


def build_grid_3k(*, include_sq8: bool = True, pilot: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Controlled hyperparameter grid for ``enron_3k``."""
    configs: list[tuple[str, dict[str, Any]]] = [("exact", {})]
    if pilot:
        configs.extend(
            [
                ("hnsw", {"M": 16, "efConstruction": 200, "efSearch": 64}),
                ("ivf_flat", {"nlist": 32, "nprobe": 16}),
                ("ivf_pq", {"nlist": 64, "m": 64, "nbits": 8, "nprobe": 16}),
            ]
        )
        if include_sq8:
            configs.append(("ivf_sq8", {"nlist": 32, "nprobe": 16}))
        return configs

    for m_hnsw in (8, 16, 32):
        for ef_s in (16, 32, 64, 128):
            configs.append(
                ("hnsw", {"M": m_hnsw, "efConstruction": 200, "efSearch": ef_s})
            )
    for nlist in (32, 64):
        for nprobe in (4, 8, 16, 32):
            configs.append(("ivf_flat", {"nlist": nlist, "nprobe": nprobe}))
    for m_pq in (32, 64, 96, 128):
        for nprobe in (8, 16, 32, 64):
            configs.append(
                ("ivf_pq", {"nlist": 64, "m": m_pq, "nbits": 8, "nprobe": nprobe})
            )
    if include_sq8:
        for nlist in (32, 64):
            for nprobe in (4, 8, 16, 32):
                configs.append(("ivf_sq8", {"nlist": nlist, "nprobe": nprobe}))
    return configs


def build_grid_30k(*, include_sq8: bool = True, pilot: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Controlled hyperparameter grid for ``enron_30k``."""
    configs: list[tuple[str, dict[str, Any]]] = [("exact", {})]
    if pilot:
        configs.extend(
            [
                ("hnsw", {"M": 16, "efConstruction": 200, "efSearch": 64}),
                ("ivf_flat", {"nlist": 128, "nprobe": 16}),
                ("ivf_pq", {"nlist": 128, "m": 128, "nbits": 8, "nprobe": 64}),
            ]
        )
        if include_sq8:
            configs.append(("ivf_sq8", {"nlist": 128, "nprobe": 16}))
        return configs

    for m_hnsw in (8, 16, 32):
        for ef_s in (16, 32, 64, 128, 256):
            configs.append(
                ("hnsw", {"M": m_hnsw, "efConstruction": 200, "efSearch": ef_s})
            )
    for nlist in (64, 128, 256):
        for nprobe in (4, 8, 16, 32, 64):
            configs.append(("ivf_flat", {"nlist": nlist, "nprobe": nprobe}))
    for m_pq in (32, 48, 64, 96, 128):
        for nprobe in (16, 32, 64, 128):
            configs.append(
                ("ivf_pq", {"nlist": 128, "m": m_pq, "nbits": 8, "nprobe": nprobe})
            )
    # Extra coarse-list checks for high-m IVF-PQ near the 0.85 boundary
    configs.append(("ivf_pq", {"nlist": 64, "m": 128, "nbits": 8, "nprobe": 32}))
    configs.append(("ivf_pq", {"nlist": 64, "m": 128, "nbits": 8, "nprobe": 64}))
    if include_sq8:
        for nlist in (128, 256):
            for nprobe in (8, 16, 32, 64):
                configs.append(("ivf_sq8", {"nlist": nlist, "nprobe": nprobe}))
    return configs


def _compact_row(row: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe compact summary without local absolute paths."""
    return {
        "engine": row.get("engine"),
        "params": row.get("params", {}),
        "recall_at_10": row.get("recall_at_10"),
        "effective_qps": row.get("effective_qps"),
        "build_time_s": row.get("build_time_s"),
        "build_peak_wset_mb": row.get("build_peak_wset_mb"),
        "serving_peak_wset_mb": row.get("serving_peak_wset_mb"),
        "serving_wset_delta_mb": row.get("serving_wset_delta_mb"),
        "index_disk_mb": row.get("index_disk_mb"),
        "load_time_s": row.get("load_time_s"),
        "avg_search_s": row.get("avg_search_s"),
    }


def _pareto_max_max(rows: list[dict[str, Any]], x_key: str, y_key: str) -> list[dict[str, Any]]:
    """Return non-dominated points maximizing both ``x_key`` and ``y_key``."""
    valid = [r for r in rows if r.get("ok") and r.get(x_key) is not None and r.get(y_key) is not None]
    valid.sort(key=lambda r: (float(r[x_key]), float(r[y_key])), reverse=True)
    frontier: list[dict[str, Any]] = []
    best_y = -math.inf
    for r in valid:
        y_val = float(r[y_key])
        if y_val > best_y:
            frontier.append(r)
            best_y = y_val
    frontier.sort(key=lambda r: float(r[x_key]))
    return [_compact_row(r) for r in frontier]


def _pareto_min_x_max_y(rows: list[dict[str, Any]], x_key: str, y_key: str) -> list[dict[str, Any]]:
    """Return non-dominated points minimizing ``x_key`` and maximizing ``y_key``."""
    valid = [r for r in rows if r.get("ok") and r.get(x_key) is not None and r.get(y_key) is not None]
    valid.sort(key=lambda r: (float(r[x_key]), -float(r[y_key])))
    frontier: list[dict[str, Any]] = []
    best_y = -math.inf
    for r in valid:
        y_val = float(r[y_key])
        if y_val > best_y:
            frontier.append(r)
            best_y = y_val
    return [_compact_row(r) for r in frontier]


def _best_per_engine(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    engines = sorted({str(r["engine"]) for r in rows if r.get("ok")})
    for eng in engines:
        erows = [r for r in rows if r.get("ok") and r.get("engine") == eng]
        if not erows:
            continue
        max_rec = max(erows, key=lambda r: float(r["recall_at_10"]))
        min_mem = min(erows, key=lambda r: float(r["serving_peak_wset_mb"]))
        fastest_at: dict[str, Any] = {}
        for thr in (0.85, 0.92, 0.98):
            ok_thr = [r for r in erows if float(r["recall_at_10"]) >= thr]
            fastest_at[f"{thr:.2f}"] = (
                _compact_row(max(ok_thr, key=lambda r: float(r["effective_qps"])))
                if ok_thr
                else None
            )
        out[eng] = {
            "count": len(erows),
            "max_recall": _compact_row(max_rec),
            "min_serving_peak_wset": _compact_row(min_mem),
            "fastest_reaching_recall": fastest_at,
        }
    return out


def _calibrate_scenario_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    core = [r for r in rows if r.get("ok") and r.get("engine") in CORE_4_ENGINES]
    r_target = 0.98
    b_limit = 0.10
    feasible = [
        r for r in core
        if float(r["recall_at_10"]) >= r_target and float(r["build_time_s"]) <= b_limit
    ]
    blocked_by_build = [
        r for r in core
        if float(r["recall_at_10"]) >= r_target and float(r["build_time_s"]) > b_limit
    ]
    oracle = max(feasible, key=lambda r: float(r["effective_qps"])) if feasible else None
    max_mem_feasible = max((float(r["serving_peak_wset_mb"]) for r in feasible), default=0.0)
    return {
        "scenario": "A",
        "r_target": r_target,
        "b_limit_s": b_limit,
        "n_feasible": len(feasible),
        "oracle_candidate": _compact_row(oracle) if oracle else None,
        "oracle_best_feasible_qps": float(oracle["effective_qps"]) if oracle else 0.0,
        "feasible_max_serving_peak_wset_mb": round(max_mem_feasible, 2),
        "suggested_loose_m_limit_mb": round(max(128.0, math.ceil((max_mem_feasible * 1.5) / 10.0) * 10.0), 1),
        "blocked_by_build_time_examples": [
            _compact_row(r)
            for r in sorted(blocked_by_build, key=lambda x: float(x["effective_qps"]), reverse=True)[:3]
        ],
    }


def _calibrate_scenario_b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    core = [r for r in rows if r.get("ok") and r.get("engine") in CORE_4_ENGINES]
    r_target = 0.92
    feasible = [r for r in core if float(r["recall_at_10"]) >= r_target]
    oracle = max(feasible, key=lambda r: float(r["effective_qps"])) if feasible else None
    max_mem = max((float(r["serving_peak_wset_mb"]) for r in feasible), default=0.0)
    return {
        "scenario": "B",
        "r_target": r_target,
        "b_limit_s": None,
        "n_feasible": len(feasible),
        "oracle_candidate": _compact_row(oracle) if oracle else None,
        "oracle_best_feasible_qps": float(oracle["effective_qps"]) if oracle else 0.0,
        "feasible_max_serving_peak_wset_mb": round(max_mem, 2),
        "suggested_loose_m_limit_mb": round(max(150.0, math.ceil((max_mem * 1.35) / 10.0) * 10.0), 1),
    }


def _calibrate_scenario_c(rows: list[dict[str, Any]]) -> dict[str, Any]:
    r_target = 0.85

    def _option_summary(allowed_engines: tuple[str, ...], low_mem_engine: str) -> dict[str, Any]:
        pool = [r for r in rows if r.get("ok") and r.get("engine") in allowed_engines]
        qual = [r for r in pool if float(r["recall_at_10"]) >= r_target]
        low_qual = [r for r in qual if r.get("engine") == low_mem_engine]
        non_low_qual = [r for r in qual if r.get("engine") not in {low_mem_engine, "ivf_pq"}]
        if low_mem_engine == "ivf_pq":
            non_low_qual = [r for r in qual if r.get("engine") != "ivf_pq"]

        if not low_qual:
            return {
                "target_low_mem_engine": low_mem_engine,
                "feasible_at_085": False,
                "n_low_mem_feasible": 0,
                "note": f"No {low_mem_engine} configuration reached Recall@10 >= {r_target:.2f}",
            }

        best_low = max(low_qual, key=lambda r: float(r["effective_qps"]))
        min_mem_low = min(low_qual, key=lambda r: float(r["serving_peak_wset_mb"]))
        max_mem_low = max(float(r["serving_peak_wset_mb"]) for r in low_qual)
        min_mem_other = min((float(r["serving_peak_wset_mb"]) for r in non_low_qual), default=None)
        lowest_other_row = (
            min(non_low_qual, key=lambda r: float(r["serving_peak_wset_mb"]))
            if non_low_qual
            else None
        )
        hnsw_qual = [r for r in qual if r.get("engine") == "hnsw"]
        min_mem_hnsw = min((float(r["serving_peak_wset_mb"]) for r in hnsw_qual), default=None)

        gap_mb = (
            round(min_mem_other - max_mem_low, 2)
            if min_mem_other is not None
            else None
        )
        suggested_m_limit = (
            round((max_mem_low + min_mem_other) / 2.0, 1)
            if (min_mem_other is not None and min_mem_other > max_mem_low)
            else None
        )
        return {
            "target_low_mem_engine": low_mem_engine,
            "feasible_at_085": True,
            "n_low_mem_feasible": len(low_qual),
            "oracle_candidate": _compact_row(best_low),
            "oracle_best_feasible_qps": float(best_low["effective_qps"]),
            "min_mem_low_row": _compact_row(min_mem_low),
            "max_serving_peak_wset_low_mb": round(max_mem_low, 2),
            "lowest_non_compressed_row": _compact_row(lowest_other_row) if lowest_other_row else None,
            "min_serving_peak_wset_non_compressed_mb": round(min_mem_other, 2) if min_mem_other is not None else None,
            "min_serving_peak_wset_hnsw_mb": round(min_mem_hnsw, 2) if min_mem_hnsw is not None else None,
            "separation_gap_mb": gap_mb,
            "suggested_m_limit_mb": suggested_m_limit,
        }

    return {
        "scenario": "C",
        "r_target": r_target,
        "b_limit_s": None,
        "option_strict_5_engines_ivf_pq": _option_summary(CORE_4_ENGINES, "ivf_pq"),
        "option_with_ivf_sq8": _option_summary(ALL_ANN_ENGINES, "ivf_sq8"),
    }


def _strip_eval_internals(row: dict[str, Any]) -> dict[str, Any]:
    """Keep all scientific metrics while stripping local absolute temp paths."""
    cleaned = dict(row)
    cleaned.pop("index_dir", None)
    return cleaned


def run_dataset_sweep(
    dataset_name: str,
    bench_dir: Path,
    configs: list[tuple[str, dict[str, Any]]],
    *,
    timeout_s: float,
    tmp_root: Path,
    run_channel2: bool = True,
) -> dict[str, Any]:
    """Execute Channel 1 sweep + Channel 2 comparison on one benchmark."""
    n_total = len(configs)
    print(f"\n=== Starting {dataset_name}: {n_total} Channel 1 configs (timeout={timeout_s:.0f}s) ===", flush=True)
    t_all0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    for idx, (eng, params) in enumerate(configs, start=1):
        t0 = time.perf_counter()
        res = evaluate_ann_engine(
            bench_dir,
            eng,
            params,
            k=10,
            timeout_s=timeout_s,
            tmp_root=tmp_root,
            keep_index=False,
        )
        dt = time.perf_counter() - t0
        cleaned = _strip_eval_internals(res)
        results.append(cleaned)
        if cleaned.get("ok"):
            print(
                f"  [{idx:02d}/{n_total:02d}] {eng:8s} {json.dumps(params, sort_keys=True)} -> "
                f"R@10={cleaned['recall_at_10']:.4f} | QPS={cleaned['effective_qps']:9.1f} | "
                f"build={cleaned['build_time_s']:5.2f}s | "
                f"peakA={cleaned['build_peak_wset_mb']:6.1f}MB | "
                f"peakB={cleaned['serving_peak_wset_mb']:6.1f}MB | "
                f"disk={cleaned['index_disk_mb']:5.2f}MB ({dt:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"  [{idx:02d}/{n_total:02d}] {eng:8s} {json.dumps(params, sort_keys=True)} -> "
                f"FAIL({cleaned.get('status')} at {cleaned.get('failed_stage')}): {cleaned.get('error')} ({dt:.1f}s)",
                flush=True,
            )

    ch2: dict[str, Any] | None = None
    if run_channel2:
        print(f"--- Running Channel 2 (30 keyword/metadata queries) on {dataset_name} ---", flush=True)
        ch2 = evaluate_keyword_channel(
            bench_dir,
            k=10,
            timeout_s=timeout_s,
            use_subprocess=True,
            tmp_root=tmp_root,
        )
        ex = ch2["exact"]
        hb = ch2["bm25_hybrid"]
        if ex.get("ok") and hb.get("ok"):
            print(
                f"  Channel 2: exact hit@10={ex['hits']}/{ex['n_queries']} ({ex['keyword_hit_at_10']:.4f}, {ex['avg_query_ms']:.3f} ms/q) "
                f"vs bm25_hybrid hit@10={hb['hits']}/{hb['n_queries']} ({hb['keyword_hit_at_10']:.4f}, {hb['avg_query_ms']:.3f} ms/q, "
                f"mrr={hb['mrr_at_k']:.4f}, filter_violations={hb['filter_violations']})",
                flush=True,
            )

    elapsed_all = round(time.perf_counter() - t_all0, 2)
    ok_rows = [r for r in results if r.get("ok")]
    core_ok = [r for r in ok_rows if r.get("engine") in CORE_4_ENGINES]
    sample_row = ok_rows[0] if ok_rows else {}

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_name,
        "n_docs": sample_row.get("n_docs"),
        "dim": sample_row.get("dim"),
        "n_semantic_queries": sample_row.get("n_queries", 200),
        "n_keyword_queries": ch2["bm25_hybrid"].get("n_queries", 30) if ch2 and ch2.get("bm25_hybrid") else 30,
        "channel_isolation": {
            "channel1_engines": sorted({str(r["engine"]) for r in results}),
            "channel1_bm25_excluded": True,
            "two_stage_subprocess": True,
            "serve_stage_loads_raw_vectors": False,
        },
        "sweep_stats": {
            "total_configs": n_total,
            "ok_configs": len(ok_rows),
            "failed_configs": n_total - len(ok_rows),
            "wall_time_s": elapsed_all,
        },
        "pareto_frontiers": {
            "recall_vs_qps_core4": _pareto_max_max(core_ok, "effective_qps", "recall_at_10"),
            "recall_vs_qps_all": _pareto_max_max(ok_rows, "effective_qps", "recall_at_10"),
            "recall_vs_serving_mem_core4": _pareto_min_x_max_y(core_ok, "serving_peak_wset_mb", "recall_at_10"),
            "recall_vs_serving_mem_all": _pareto_min_x_max_y(ok_rows, "serving_peak_wset_mb", "recall_at_10"),
        },
        "best_per_engine": _best_per_engine(ok_rows),
        "scenario_calibration_candidates": (
            {"scenario_a": _calibrate_scenario_a(ok_rows)}
            if dataset_name == "enron_3k"
            else {
                "scenario_b": _calibrate_scenario_b(ok_rows),
                "scenario_c": _calibrate_scenario_c(ok_rows),
            }
        ),
        "channel1_results": results,
        "channel2_keyword_table1": ch2,
    }
    print(f"=== Finished {dataset_name} in {elapsed_all:.1f}s ({len(ok_rows)}/{n_total} OK) ===", flush=True)
    return payload


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#d1d5db",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _scatter_by_engine(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    *,
    size: float = 52.0,
    alpha: float = 0.88,
    edgecolor_fn=None,
) -> None:
    for eng in ALL_ANN_ENGINES:
        erows = [r for r in rows if r.get("ok") and r.get("engine") == eng]
        if not erows:
            continue
        st = ENGINE_STYLE[eng]
        xs = [float(r[x_key]) for r in erows]
        ys = [float(r[y_key]) for r in erows]
        ecs = [edgecolor_fn(r) for r in erows] if edgecolor_fn else ["white"] * len(erows)
        ax.scatter(
            xs,
            ys,
            s=size,
            c=st["color"],
            marker=st["marker"],
            alpha=alpha,
            edgecolors=ecs,
            linewidths=0.9 if edgecolor_fn else 0.5,
            label=st["label"],
            zorder=st["zorder"],
        )


def _plot_frontier_line(
    ax: plt.Axes,
    frontier: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    *,
    color: str = "#111827",
    linestyle: str = "--",
    linewidth: float = 1.6,
    label: str | None = None,
) -> None:
    if len(frontier) < 2:
        return
    xs = [float(r[x_key]) for r in frontier]
    ys = [float(r[y_key]) for r in frontier]
    ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, alpha=0.8, label=label, zorder=2)


def plot_enron_3k(data_3k: dict[str, Any], out_dir: Path) -> Path:
    """Two-panel Pareto overview for ``enron_3k`` highlighting Scenario A."""
    _setup_mpl()
    rows = [r for r in data_3k["channel1_results"] if r.get("ok")]
    scen_a = data_3k["scenario_calibration_candidates"]["scenario_a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Recall@10 vs Effective QPS (log x), highlight build <= 0.10s
    _scatter_by_engine(
        ax1,
        rows,
        "effective_qps",
        "recall_at_10",
        size=64,
        edgecolor_fn=lambda r: "#111827" if float(r["build_time_s"]) <= 0.10 else "white",
    )
    _plot_frontier_line(ax1, data_3k["pareto_frontiers"]["recall_vs_qps_core4"], "effective_qps", "recall_at_10", label="Pareto (core 4)")
    ax1.axhline(0.98, color="#dc2626", linestyle=":", linewidth=1.3, label="Scenario A: R@10 >= 0.98")
    ax1.set_xscale("log")
    ax1.set_xlabel("Effective QPS (200-query batch, log scale)")
    ax1.set_ylabel("Recall@10 (vs Exact Flat GT)")
    ax1.set_title("enron_3k: Recall@10 vs Effective QPS\n(dark outline = build_time <= 0.10s)")
    ax1.set_ylim(min(0.45, min(float(r["recall_at_10"]) for r in rows) - 0.05), 1.03)

    oracle_a = scen_a.get("oracle_candidate")
    if oracle_a:
        eng_lbl = ENGINE_STYLE.get(oracle_a["engine"], {}).get("label", oracle_a["engine"])
        p = oracle_a.get("params") or {}
        p_str = (
            f"(nl={p['nlist']}, np={p['nprobe']})"
            if oracle_a["engine"] == "ivf_flat" and "nlist" in p
            else ""
        )
        ax1.annotate(
            f"Fastest feasible: {eng_lbl}{p_str}\nR={oracle_a['recall_at_10']:.4f}, "
            f"{oracle_a['effective_qps']:,.0f} QPS, build={oracle_a['build_time_s']:.4f}s",
            xy=(oracle_a["effective_qps"], oracle_a["recall_at_10"]),
            xytext=(-135, -72),
            textcoords="offset points",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fffbeb", "edgecolor": "#d97706"},
            arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.0},
        )
    ax1.legend(loc="lower left", fontsize=8.0)

    # Right: Recall@10 vs Serving Peak WSet (MB)
    _scatter_by_engine(ax2, rows, "serving_peak_wset_mb", "recall_at_10", size=64)
    _plot_frontier_line(ax2, data_3k["pareto_frontiers"]["recall_vs_serving_mem_core4"], "serving_peak_wset_mb", "recall_at_10", label="Pareto (core 4)")
    ax2.axhline(0.98, color="#dc2626", linestyle=":", linewidth=1.3)
    ax2.set_xlabel("Serving Peak Working Set (MB, Stage B)")
    ax2.set_ylabel("Recall@10 (vs Exact Flat GT)")
    ax2.set_title("enron_3k: Recall@10 vs Serving Peak Memory")
    ax2.set_ylim(min(0.45, min(float(r["recall_at_10"]) for r in rows) - 0.05), 1.03)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Baseline Pareto Fronts — enron_3k (N=3,000, D=384, Q=200)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = out_dir / "enron_3k_pareto.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_enron_30k_qps(data_30k: dict[str, Any], out_dir: Path) -> Path:
    """``enron_30k`` Recall@10 vs Effective QPS Pareto chart."""
    _setup_mpl()
    rows = [r for r in data_30k["channel1_results"] if r.get("ok")]
    scen_b = data_30k["scenario_calibration_candidates"]["scenario_b"]
    scen_c = data_30k["scenario_calibration_candidates"]["scenario_c"]

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    _scatter_by_engine(ax, rows, "effective_qps", "recall_at_10", size=62)
    _plot_frontier_line(
        ax,
        data_30k["pareto_frontiers"]["recall_vs_qps_core4"],
        "effective_qps",
        "recall_at_10",
        color="#111827",
        linestyle="--",
        label="Pareto (core 4)",
    )
    ax.axhline(0.92, color="#2563eb", linestyle=":", linewidth=1.4, label="Scenario B: R@10 >= 0.92")
    ax.axhline(0.85, color="#dc2626", linestyle=":", linewidth=1.4, label="Scenario C: R@10 >= 0.85")

    oracle_b = scen_b.get("oracle_candidate")
    if oracle_b:
        p = oracle_b["params"]
        ax.annotate(
            f"Scen B Oracle: HNSW(M={p['M']}, ef={p['efSearch']})\n"
            f"R={oracle_b['recall_at_10']:.4f}, {oracle_b['effective_qps']:,.0f} QPS",
            xy=(oracle_b["effective_qps"], oracle_b["recall_at_10"]),
            xytext=(-42, -92),
            textcoords="offset points",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eff6ff", "edgecolor": "#2563eb"},
            arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.0},
        )

    opt_pq = scen_c.get("option_strict_5_engines_ivf_pq", {})
    if opt_pq.get("feasible_at_085"):
        op = opt_pq["oracle_candidate"]
        ax.annotate(
            f"PQ(m={op['params']['m']}, np={op['params']['nprobe']})\n"
            f"R={op['recall_at_10']:.4f}, {op['effective_qps']:,.0f} QPS",
            xy=(op["effective_qps"], op["recall_at_10"]),
            xytext=(-78, -68),
            textcoords="offset points",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        )

    opt_sq8 = scen_c.get("option_with_ivf_sq8", {})
    if opt_sq8.get("feasible_at_085"):
        osq = opt_sq8["oracle_candidate"]
        ax.annotate(
            f"SQ8(nl={osq['params']['nlist']}, np={osq['params']['nprobe']})\n"
            f"R={osq['recall_at_10']:.4f}, {osq['effective_qps']:,.0f} QPS",
            xy=(osq["effective_qps"], osq["recall_at_10"]),
            xytext=(-10, -40),
            textcoords="offset points",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ecfdf5", "edgecolor": "#059669"},
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.0},
        )

    ax.set_xscale("log")
    ax.set_xlabel("Effective QPS (200-query batch, log scale)")
    ax.set_ylabel("Recall@10 (vs Exact Flat GT)")
    ax.set_title("enron_30k: Recall@10 vs Effective QPS Pareto Frontier\n(N=30,000, D=384, Q=200, two-stage isolated subprocesses)")
    ax.set_ylim(0.35, 1.04)
    ax.legend(loc="lower right", fontsize=8.3, ncol=2)
    fig.tight_layout()
    out_path = out_dir / "enron_30k_pareto_qps.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_enron_30k_mem(data_30k: dict[str, Any], out_dir: Path) -> Path:
    """``enron_30k`` Recall@10 vs Serving Peak WSet (MB) with M_limit candidate bands."""
    _setup_mpl()
    rows = [r for r in data_30k["channel1_results"] if r.get("ok")]
    scen_c = data_30k["scenario_calibration_candidates"]["scenario_c"]
    opt_pq = scen_c.get("option_strict_5_engines_ivf_pq", {})
    opt_sq8 = scen_c.get("option_with_ivf_sq8", {})

    fig, ax = plt.subplots(figsize=(9.4, 6.0))

    # Shade candidate M_limit gap for Option A (PQ) and Option B (SQ8)
    if opt_pq.get("feasible_at_085") and opt_pq.get("min_serving_peak_wset_non_compressed_mb"):
        lo = opt_pq["max_serving_peak_wset_low_mb"]
        hi = opt_pq["min_serving_peak_wset_non_compressed_mb"]
        if hi > lo:
            ax.axvspan(lo, hi, color="#f59e0b", alpha=0.14, label=f"M_limit band (core 4): [{lo:.1f}, {hi:.1f}] MB")
    if opt_sq8.get("feasible_at_085") and opt_sq8.get("min_serving_peak_wset_non_compressed_mb"):
        lo_s = opt_sq8["max_serving_peak_wset_low_mb"]
        hi_s = opt_sq8["min_serving_peak_wset_non_compressed_mb"]
        if hi_s > lo_s:
            ax.axvspan(lo_s, hi_s, color="#10b981", alpha=0.14, label=f"M_limit band (w/ SQ8): [{lo_s:.1f}, {hi_s:.1f}] MB")

    _scatter_by_engine(ax, rows, "serving_peak_wset_mb", "recall_at_10", size=64)
    _plot_frontier_line(
        ax,
        data_30k["pareto_frontiers"]["recall_vs_serving_mem_all"],
        "serving_peak_wset_mb",
        "recall_at_10",
        color="#111827",
        linestyle="--",
        label="Pareto (all engines)",
    )
    ax.axhline(0.92, color="#2563eb", linestyle=":", linewidth=1.35, label="Scenario B: R@10 >= 0.92")
    ax.axhline(0.85, color="#dc2626", linestyle=":", linewidth=1.35, label="Scenario C: R@10 >= 0.85")

    # Annotate key points cleanly
    if opt_pq.get("feasible_at_085"):
        op = opt_pq["oracle_candidate"]
        ax.annotate(
            f"PQ(m={op['params']['m']}, np={op['params']['nprobe']})\n"
            f"{op['serving_peak_wset_mb']:.1f} MB | R={op['recall_at_10']:.4f}",
            xy=(op["serving_peak_wset_mb"], op["recall_at_10"]),
            xytext=(-2, -50),
            textcoords="offset points",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#dc2626"},
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.0},
        )
    if opt_sq8.get("feasible_at_085"):
        osq = opt_sq8["oracle_candidate"]
        ax.annotate(
            f"SQ8(nl={osq['params']['nlist']}, np={osq['params']['nprobe']})\n"
            f"{osq['serving_peak_wset_mb']:.1f} MB | R={osq['recall_at_10']:.4f}",
            xy=(osq["serving_peak_wset_mb"], osq["recall_at_10"]),
            xytext=(12, 16),
            textcoords="offset points",
            fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ecfdf5", "edgecolor": "#059669"},
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.0},
        )

    exact_rows = [r for r in rows if r["engine"] == "exact"]
    if exact_rows:
        ex = exact_rows[0]
        ax.annotate(
            f"Exact ({ex['serving_peak_wset_mb']:.1f} MB)",
            xy=(ex["serving_peak_wset_mb"], ex["recall_at_10"]),
            xytext=(-82, -26),
            textcoords="offset points",
            fontsize=7.9,
            color="#1f2937",
            arrowprops={"arrowstyle": "->", "color": "#1f2937", "lw": 0.9},
        )

    ax.set_xlabel("Serving Peak Working Set (MB, Stage B clean process, NO vectors.npy)")
    ax.set_ylabel("Recall@10 (vs Exact Flat GT)")
    ax.set_title("enron_30k: Recall@10 vs Serving Peak Memory (Scenario C Calibration)")
    ax.set_ylim(0.35, 1.05)
    ax.legend(loc="lower right", fontsize=7.9, ncol=2)
    fig.tight_layout()
    out_path = out_dir / "enron_30k_pareto_mem.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_enron_30k_pq_vs_sq8(data_30k: dict[str, Any], out_dir: Path) -> Path:
    """Diagnostic 2-panel figure: PQ m-sweep vs SQ8 + Stage A vs Stage B memory."""
    _setup_mpl()
    rows = [r for r in data_30k["channel1_results"] if r.get("ok")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    # Left: IVF-PQ Recall@10 vs m for nlist=128
    pq_128 = [r for r in rows if r["engine"] == "ivf_pq" and r["params"].get("nlist") == 128]
    palette = {16: "#f87171", 32: "#ef4444", 64: "#b91c1c", 128: "#7f1d1d"}
    for npv in (16, 32, 64, 128):
        pts = sorted(
            [r for r in pq_128 if r["params"].get("nprobe") == npv],
            key=lambda r: int(r["params"]["m"]),
        )
        if not pts:
            continue
        ax1.plot(
            [int(r["params"]["m"]) for r in pts],
            [float(r["recall_at_10"]) for r in pts],
            marker="o",
            linewidth=2.0,
            color=palette[npv],
            label=f"IVF-PQ nprobe={npv}",
        )
    ax1.axhline(0.85, color="#111827", linestyle=":", linewidth=1.4, label="Scenario C: R@10 = 0.85")
    sq8_best_16 = [r for r in rows if r["engine"] == "ivf_sq8" and r["params"].get("nlist") == 128 and r["params"].get("nprobe") == 16]
    if sq8_best_16:
        ax1.axhline(
            float(sq8_best_16[0]["recall_at_10"]),
            color="#059669",
            linestyle="--",
            linewidth=1.5,
            label=f"IVF-SQ8 (nl=128, np=16): {sq8_best_16[0]['recall_at_10']:.4f}",
        )
    sq8_best_32 = [r for r in rows if r["engine"] == "ivf_sq8" and r["params"].get("nlist") == 128 and r["params"].get("nprobe") == 32]
    if sq8_best_32:
        ax1.axhline(
            float(sq8_best_32[0]["recall_at_10"]),
            color="#047857",
            linestyle="-.",
            linewidth=1.3,
            label=f"IVF-SQ8 (nl=128, np=32): {sq8_best_32[0]['recall_at_10']:.4f}",
        )
    ax1.set_xticks([32, 48, 64, 96, 128])
    ax1.set_xlabel("IVF-PQ sub-quantizers m (dim=384, nlist=128, nbits=8)")
    ax1.set_ylabel("Recall@10 (vs Exact Flat GT)")
    ax1.set_title("IVF-PQ Compression Loss vs Sub-Quantizers m\n(high intrinsic dim = 217)")
    ax1.set_ylim(0.35, 1.00)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Right: Stage A Build Peak vs Stage B Serving Peak WSet (MB)
    reps: list[tuple[str, dict[str, Any]]] = []
    for label, pred in [
        ("Exact", lambda r: r["engine"] == "exact"),
        ("HNSW\nM16, ef64", lambda r: r["engine"] == "hnsw" and r["params"].get("M") == 16 and r["params"].get("efSearch") == 64),
        ("IVF-Flat\nnl128, np16", lambda r: r["engine"] == "ivf_flat" and r["params"].get("nlist") == 128 and r["params"].get("nprobe") == 16),
        ("IVF-SQ8\nnl128, np16", lambda r: r["engine"] == "ivf_sq8" and r["params"].get("nlist") == 128 and r["params"].get("nprobe") == 16),
        ("IVF-PQ\nm128, np64", lambda r: r["engine"] == "ivf_pq" and r["params"].get("nlist") == 128 and r["params"].get("m") == 128 and r["params"].get("nprobe") == 64),
        ("IVF-PQ\nm32, np16", lambda r: r["engine"] == "ivf_pq" and r["params"].get("nlist") == 128 and r["params"].get("m") == 32 and r["params"].get("nprobe") == 16),
    ]:
        matches = [r for r in rows if pred(r)]
        if matches:
            reps.append((label, matches[0]))

    x = np.arange(len(reps))
    w = 0.36
    peak_a = [float(r["build_peak_wset_mb"]) for _, r in reps]
    peak_b = [float(r["serving_peak_wset_mb"]) for _, r in reps]
    bars_a = ax2.bar(x - w / 2, peak_a, w, label="Stage A: Build Peak WSet", color="#94a3b8", edgecolor="#334155", linewidth=0.7)
    bars_b = ax2.bar(x + w / 2, peak_b, w, label="Stage B: Serving Peak WSet", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    for bar in bars_a:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
    for bar in bars_b:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#1e3a8a", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in reps], fontsize=8.3)
    ax2.set_ylabel("OS Peak Working Set (MB)")
    ax2.set_title("Why Two-Stage Isolation Matters:\nStage A Build Spike vs Stage B Serving Memory")
    ax2.set_ylim(0, max(peak_a) * 1.18 if peak_a else 100)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("enron_30k Quantization & Two-Stage Memory Diagnostics", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = out_dir / "enron_30k_pq_vs_sq8_sweep.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_figures(out_dir: Path, fig_dir: Path) -> list[Path]:
    created: list[Path] = []
    p3k = out_dir / "pareto_3k.json"
    p30k = out_dir / "pareto_30k.json"
    if p3k.is_file():
        created.append(plot_enron_3k(_load_json(p3k), fig_dir))
    if p30k.is_file():
        d30 = _load_json(p30k)
        created.append(plot_enron_30k_qps(d30, fig_dir))
        created.append(plot_enron_30k_mem(d30, fig_dir))
        created.append(plot_enron_30k_pq_vs_sq8(d30, fig_dir))
    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run T1.4 baseline Pareto sweeps and plotting.")
    parser.add_argument("--datasets", default="3k,30k", help="Comma-separated: 3k,30k")
    parser.add_argument("--bench-root", type=Path, default=REPO_ROOT / ".local_data" / "benchmarks")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "baselines")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "outputs" / "figures" / "baselines")
    parser.add_argument("--tmp-root", type=Path, default=REPO_ROOT / ".local_data" / "eval_tmp")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--no-sq8", action="store_true", help="Exclude candidate ivf_sq8 engine.")
    parser.add_argument("--no-channel2", action="store_true", help="Skip Channel 2 keyword eval.")
    parser.add_argument("--pilot", action="store_true", help="Run tiny 1-config-per-engine pilot.")
    parser.add_argument("--plot-only", action="store_true", help="Only regenerate figures from saved JSONs.")
    args = parser.parse_args(argv)

    if args.plot_only:
        paths = generate_figures(args.out_dir, args.fig_dir)
        print("Generated figures:", [str(p.relative_to(REPO_ROOT)) for p in paths], flush=True)
        return 0

    include_sq8 = not args.no_sq8
    run_ch2 = not args.no_channel2
    selected = [s.strip().lower() for s in args.datasets.split(",") if s.strip()]

    t0 = time.perf_counter()
    if "3k" in selected:
        p3k_dir = args.bench_root / "enron_3k"
        grid_3k = build_grid_3k(include_sq8=include_sq8, pilot=args.pilot)
        data_3k = run_dataset_sweep(
            "enron_3k",
            p3k_dir,
            grid_3k,
            timeout_s=args.timeout_s,
            tmp_root=args.tmp_root,
            run_channel2=run_ch2,
        )
        out_name = "pareto_3k_pilot.json" if args.pilot else "pareto_3k.json"
        _save_json(args.out_dir / out_name, data_3k)

    if "30k" in selected:
        p30k_dir = args.bench_root / "enron_30k"
        grid_30k = build_grid_30k(include_sq8=include_sq8, pilot=args.pilot)
        data_30k = run_dataset_sweep(
            "enron_30k",
            p30k_dir,
            grid_30k,
            timeout_s=args.timeout_s,
            tmp_root=args.tmp_root,
            run_channel2=run_ch2,
        )
        out_name = "pareto_30k_pilot.json" if args.pilot else "pareto_30k.json"
        _save_json(args.out_dir / out_name, data_30k)

    if not args.pilot:
        paths = generate_figures(args.out_dir, args.fig_dir)
        print("Generated figures:", [str(p.relative_to(REPO_ROOT)) for p in paths], flush=True)

    print(f"\nAll done in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
