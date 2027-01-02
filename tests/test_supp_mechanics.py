"""Unit tests for scripts/run_supp_mechanics.py (TS.1 / Experiment E2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.run_supp_mechanics import (
    _inspect_faiss_index_memory,
    _load_index_with_table_mode,
    _worker_serve,
    compute_offline_sensitivity_audit,
    compute_theoretical_crossover_n,
    compute_theoretical_pq_bytes,
    compute_theoretical_sq8_bytes,
    find_interpolated_crossover,
    fit_linear_model,
    select_top_feasible_configs,
    solve_linear_crossover,
    summarize_samples,
)
from src.engines import create_engine


def test_theoretical_pq_codebook_independent_of_m() -> None:
    b_m32 = compute_theoretical_pq_bytes(
        n_docs=30000, dim=384, nlist=128, m=32, nbits=8, include_precomputed_table=True
    )
    b_m128 = compute_theoretical_pq_bytes(
        n_docs=30000, dim=384, nlist=128, m=128, nbits=8, include_precomputed_table=True
    )
    # 2^8 * 384 * 4 = 393,216 B = 0.375 MiB regardless of m
    assert b_m32["pq_codebook_bytes"] == 393216
    assert b_m128["pq_codebook_bytes"] == 393216
    assert math.isclose(b_m128["pq_codebook_mib"], 0.375, abs_tol=1e-9)
    # Precomputed table scales linearly with nlist * m * 2^nbits
    assert b_m128["precomputed_table_bytes"] == 4 * 128 * 128 * 256
    assert math.isclose(b_m128["precomputed_table_mib"], 16.0, abs_tol=1e-9)
    assert b_m32["precomputed_table_bytes"] == 4 * 128 * 32 * 256
    assert math.isclose(b_m32["precomputed_table_mib"], 4.0, abs_tol=1e-9)

    b_off = compute_theoretical_pq_bytes(
        n_docs=30000, dim=384, nlist=128, m=128, nbits=8, include_precomputed_table=False
    )
    assert b_off["precomputed_table_bytes"] == 0
    assert b_m128["total_bytes"] - b_off["total_bytes"] == 16 * 1024 * 1024


def test_theoretical_crossover_formula() -> None:
    # Table-only: 16 MiB / (392 - 136) = 16,777,216 / 256 = 65,536
    n_tbl = compute_theoretical_crossover_n(
        dim=384, nlist=128, m=128, nbits=8, include_codebook=False
    )
    assert n_tbl is not None
    assert math.isclose(n_tbl, 65536.0, abs_tol=1e-6)

    # Including codebook (393,216 B) minus SQ8 trained vmin/vdiff (3,072 B):
    n_full = compute_theoretical_crossover_n(
        dim=384, nlist=128, m=128, nbits=8, include_codebook=True
    )
    assert n_full is not None
    assert math.isclose(n_full, (16777216 + 393216 - 3072) / 256.0, abs_tol=1e-6)

    sq8 = compute_theoretical_sq8_bytes(n_docs=10000, dim=384, nlist=128)
    assert sq8["codes_bytes"] == 10000 * 384
    assert sq8["ids_bytes"] == 10000 * 8


def test_linear_fit_and_crossover_helpers() -> None:
    ns = [10000, 30000, 60000, 100000]
    sq8 = [50.0 + 0.0004 * n for n in ns]
    pq = [68.0 + 0.0001 * n for n in ns]
    fit_s = fit_linear_model(ns, sq8)
    fit_p = fit_linear_model(ns, pq)
    assert math.isclose(fit_s["r_squared"], 1.0, abs_tol=1e-9)
    n_star = solve_linear_crossover(fit_s, fit_p)
    assert n_star is not None
    assert math.isclose(n_star, 60000.0, abs_tol=1e-3)

    br = find_interpolated_crossover(ns, sq8, pq)
    assert br is not None
    assert br["bracket_n_low"] == 30000
    assert br["bracket_n_high"] == 60000
    assert math.isclose(br["n_star_interp"], 60000.0, abs_tol=1e-6)

    # Strictly below case returns None
    assert find_interpolated_crossover(ns, [100.0] * 4, [80.0] * 4) is None


def test_summarize_samples_and_top_feasible_selection() -> None:
    st = summarize_samples([10.0, 20.0, 30.0])
    assert st["n"] == 3
    assert math.isclose(st["mean"], 20.0)
    assert math.isclose(st["std"], 10.0)
    assert math.isclose(st["median"], 20.0)
    with pytest.raises(ValueError):
        summarize_samples([])

    pareto = {
        "channel1_results": [
            {"ok": True, "engine": "hnsw", "params": {"M": 16}, "recall_at_10": 0.99, "serving_peak_wset_mb": 60.0, "build_time_s": 0.5, "effective_qps": 99999.0},
            {"ok": True, "engine": "exact", "params": {}, "recall_at_10": 1.0, "serving_peak_wset_mb": 57.0, "build_time_s": 0.01, "effective_qps": 17000.0},
            {"ok": True, "engine": "ivf_flat", "params": {"nlist": 64}, "recall_at_10": 0.985, "serving_peak_wset_mb": 58.0, "build_time_s": 0.05, "effective_qps": 26000.0},
            {"ok": False, "engine": "ivf_pq", "params": {}, "recall_at_10": 1.0, "serving_peak_wset_mb": 50.0, "build_time_s": 0.01, "effective_qps": 50000.0},
        ]
    }
    top = select_top_feasible_configs(
        pareto, r_target=0.98, m_limit=120.0, b_limit=0.10, top_k=3
    )
    assert [r["engine"] for r in top] == ["ivf_flat", "exact"]


def test_offline_sensitivity_audit_flips_and_early_stop_flag() -> None:
    def _trace(
        name: str,
        sid: str,
        model: str,
        mode: str,
        qps: float,
        bucket: str,
        early_stopped: bool,
        rounds: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "_batch_name": "exp_v1",
            "_trace_name": name,
            "scenario_id": sid,
            "model": model,
            "mode": mode,
            "codegen_mode": "template",
            "seed": 42,
            "early_stopped": early_stopped,
            "first_success_round": 1 if early_stopped else None,
            "final_bucket": bucket,
            "final_best": {
                "round": 1,
                "eval_ok": True,
                "eval_status": "OK",
                "bucket": bucket,
                "bucket_detail": "ok",
                "feasible_qps": qps,
                "metrics": {
                    "recall_at_10": 0.90,
                    "recall_at_k": 0.90,
                    "serving_peak_wset_mb": 65.0,
                    "build_time_s": 0.5,
                    "effective_qps": qps,
                },
            },
            "rounds": rounds,
        }

    t_flip = _trace(
        "C_V2_flip.json",
        "C",
        "qwen3:8b",
        "V2",
        1000.0,
        "SUCCESS",
        True,
        [
            {
                "round": 1,
                "eval_ok": True,
                "eval_status": "OK",
                "metrics": {
                    "recall_at_10": 0.90,
                    "recall_at_k": 0.90,
                    "serving_peak_wset_mb": 65.0,
                    "build_time_s": 0.5,
                    "effective_qps": 1000.0,
                },
            }
        ],
    )
    t_recover = _trace(
        "C_V1_rs5.json",
        "C",
        "qwen3:8b",
        "V1_resample5",
        1500.0,
        "SUCCESS",
        False,
        [
            {
                "round": 1,
                "eval_ok": True,
                "eval_status": "OK",
                "metrics": {
                    "recall_at_10": 0.90,
                    "recall_at_k": 0.90,
                    "serving_peak_wset_mb": 65.0,
                    "build_time_s": 0.5,
                    "effective_qps": 1500.0,
                },
            },
            {
                "round": 2,
                "eval_ok": True,
                "eval_status": "OK",
                "metrics": {
                    "recall_at_10": 0.88,
                    "recall_at_k": 0.88,
                    "serving_peak_wset_mb": 65.0,
                    "build_time_s": 0.5,
                    "effective_qps": 2500.0,
                },
            },
        ],
    )
    audit = compute_offline_sensitivity_audit(
        [t_flip, t_recover],
        {
            "phase1_frozen": {"A": 26541.59, "B": 25270.87, "C": 1572.43},
            "raised_c": {"A": 26541.59, "B": 25270.87, "C": 4000.0},
        },
    )
    assert audit["phase1_frozen"]["final_best_flip_count"] == 0
    raised = audit["raised_c"]
    # Threshold for C is 2000.0 -> t_flip drops to SUBOPTIMAL_PARAMS (flagged early_stopped);
    # t_recover drops in final_best_rejudged (1500 < 2000) but stays SUCCESS in all_rounds_best (2500 >= 2000)!
    assert raised["final_best_rejudged_success"] == 0
    assert raised["all_rounds_best_rejudged_success"] == 1
    assert raised["early_stopped_among_fb_flips"] == 1
    assert raised["final_best_flip_count"] == 2
    assert raised["all_rounds_best_flip_count"] == 1


def test_serve_worker_structural_isolation_guards() -> None:
    with pytest.raises(ValueError, match="vectors_path"):
        _worker_serve({"vectors_path": "forbidden.npy"})
    with pytest.raises(ValueError, match="gt_path"):
        _worker_serve({"gt_path": "forbidden_gt.npy"})


def test_skip_precompute_table_flag_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dim = 32
    n_docs = 300
    xb = rng.normal(size=(n_docs, dim)).astype(np.float32)
    xb /= np.linalg.norm(xb, axis=1, keepdims=True)
    xq = rng.normal(size=(8, dim)).astype(np.float32)
    xq /= np.linalg.norm(xq, axis=1, keepdims=True)

    eng = create_engine("ivf_pq")
    eng.build(xb, params={"nlist": 16, "m": 8, "nbits": 8, "nprobe": 4})
    idx_dir = tmp_path / "中文索引目录"
    eng.save(idx_dir)

    idx_on, _meta, flag_on = _load_index_with_table_mode(
        "ivf_pq", idx_dir, skip_precompute_table=False
    )
    assert flag_on == "default"
    mem_on = _inspect_faiss_index_memory(idx_on, n_docs, dim)
    assert mem_on["precomputed_table_bytes"] == 4 * 16 * 8 * 256
    assert mem_on["pq_codebook_bytes"] == 256 * dim * 4

    idx_off, _meta, flag_off = _load_index_with_table_mode(
        "ivf_pq", idx_dir, skip_precompute_table=True
    )
    assert flag_off == "IO_FLAG_SKIP_PRECOMPUTE_TABLE"
    mem_off = _inspect_faiss_index_memory(idx_off, n_docs, dim)
    assert mem_off["precomputed_table_bytes"] == 0
    assert mem_off["use_precomputed_table"] == -1

    _, i_on = idx_on.search(xq, 5)
    _, i_off = idx_off.search(xq, 5)
    # Table remains absent after search
    assert int(idx_off.precomputed_table.nbytes()) == 0
    assert i_on.shape == (8, 5)
    assert i_off.shape == (8, 5)
    # Recall agreement between precomputed ADC and non-precomputed ADC
    assert np.mean(i_on == i_off) > 0.99
