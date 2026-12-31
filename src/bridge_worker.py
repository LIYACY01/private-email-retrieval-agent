"""Lightweight two-stage isolated subprocess worker for generated FAISS code.

Intentionally imports ONLY stdlib, ``numpy``, ``psutil``, ``faiss``, and the
pure-stdlib ``src.sandbox_ast`` module so Stage B serving baseline memory
matches ``src/evaluator.py`` without pulling in ``pydantic``, ``openai``,
``src.baselines``, or ``src.agent_loop``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sandbox_ast import _make_safe_builtins, validate_code_ast  # noqa: E402

DEFAULT_K: int = 10
DEFAULT_MIN_REPS: int = 5
DEFAULT_FAST_REPS: int = 20
DEFAULT_FAST_THRESHOLD_S: float = 0.05
DEFAULT_FAISS_OMP_THREADS: int = 8
STDERR_TAIL_CHARS: int = 2000

_WIN_ABS_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/\s:\"']+\\)+")
_WIN_FWD_PATH_RE = re.compile(r"[A-Za-z]:/(?:[^/\s:\"']+/)+")
_POSIX_ABS_PATH_RE = re.compile(r"(?<![\w:])/(?:[^\s/\"'():,]+/)+")


def _sanitize_path_text(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    repo_str = str(REPO_ROOT)
    if repo_str:
        s = s.replace(repo_str + os.sep, "")
        s = s.replace(repo_str + "/", "")
        s = s.replace(repo_str, ".")
    s = _WIN_ABS_PATH_RE.sub("", s)
    s = _WIN_FWD_PATH_RE.sub("", s)
    s = _POSIX_ABS_PATH_RE.sub("", s)
    return s


def _get_process_memory_mb() -> dict[str, float]:
    proc = psutil.Process(os.getpid())
    info = proc.memory_info()
    rss_mb = float(info.rss) / (1024.0 * 1024.0)
    peak_wset = getattr(info, "peak_wset", None)
    if peak_wset is not None:
        peak_mb = float(peak_wset) / (1024.0 * 1024.0)
    else:  # pragma: no cover - POSIX fallback
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            peak_mb = raw / (1024.0 * 1024.0)
        else:
            peak_mb = raw / 1024.0
    return {
        "rss_mb": round(rss_mb, 3),
        "peak_wset_mb": round(max(peak_mb, rss_mb), 3),
    }


def _write_faiss_index(index: Any, path: Path | str) -> None:
    """Write a FAISS index via Unicode-safe streaming Python file I/O."""
    import faiss

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(faiss, "PyCallbackIOWriter"):
        with target.open("wb") as fh:
            writer = faiss.PyCallbackIOWriter(fh.write)
            faiss.write_index(index, writer)
    else:  # pragma: no cover - fallback for older FAISS builds
        buf = faiss.serialize_index(index)
        with target.open("wb") as fh:
            fh.write(memoryview(buf))


def _read_faiss_index(path: Path | str) -> Any:
    """Read a FAISS index via Unicode-safe streaming Python file I/O."""
    import faiss

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"FAISS index file not found: {target}")
    if hasattr(faiss, "PyCallbackIOReader"):
        with target.open("rb") as fh:
            reader = faiss.PyCallbackIOReader(fh.read)
            return faiss.read_index(reader)
    buf = np.frombuffer(target.read_bytes(), dtype=np.uint8)  # pragma: no cover
    return faiss.deserialize_index(buf)


def _extract_indices_from_ret(ret: Any) -> np.ndarray:
    """Extract integer indices from either a 2D array or ``(scores, indices)``."""
    candidate: Any = ret
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        try:
            first_arr = np.asarray(ret[0])
            second_arr = np.asarray(ret[1])
            if first_arr.ndim == 2 and second_arr.ndim == 2:
                candidate = ret[1]
        except Exception:
            candidate = ret
    arr = np.asarray(candidate)
    if arr.ndim != 2:
        raise ValueError(
            f"search output indices must be 2D, got shape {tuple(arr.shape)}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"search output indices must have integer dtype, got {arr.dtype}"
        )
    return arr.astype(np.int64, copy=False)


def _exec_generated(code_path: Path) -> dict[str, Any]:
    code = Path(code_path).read_text(encoding="utf-8")
    ok, errs = validate_code_ast(code, require_entrypoints=True)
    if not ok:
        raise ValueError("AST validation failed: " + "; ".join(errs))
    ns: dict[str, Any] = {
        "__builtins__": _make_safe_builtins(),
        "__name__": "generated_code",
    }
    compiled = compile(code, "<generated_code>", "exec")
    exec(compiled, ns)
    if not callable(ns.get("build_index")) or not callable(ns.get("search_index")):
        raise ValueError("Generated code did not define required entrypoints")
    return ns


def _bridge_worker_build(config: dict[str, Any]) -> dict[str, Any]:
    """Stage A: build generated index in a clean subprocess and serialize."""
    if "gt_path" in config:
        raise ValueError("build worker must never receive gt_path")
    import faiss

    t_wall0 = time.perf_counter()
    ns = _exec_generated(Path(config["code_path"]))
    vectors_path = Path(config["vectors_path"])
    index_path = Path(config["index_path"])

    vectors = np.ascontiguousarray(np.load(vectors_path), dtype=np.float32)
    n_docs = int(vectors.shape[0])
    dim = int(vectors.shape[1])

    t0 = time.perf_counter()
    index = ns["build_index"](vectors.copy())
    build_time_s = time.perf_counter() - t0

    if not isinstance(index, faiss.Index):
        raise ValueError(
            f"build_index must return a faiss.Index, got {type(index).__name__}"
        )
    if int(index.ntotal) != n_docs:
        raise ValueError(
            f"Index ntotal mismatch: expected {n_docs}, got {int(index.ntotal)}"
        )
    if int(index.d) != dim:
        raise ValueError(
            f"Index dimension mismatch: expected {dim}, got {int(index.d)}"
        )

    _write_faiss_index(index, index_path)
    mem = _get_process_memory_mb()
    disk_bytes = int(index_path.stat().st_size) if index_path.is_file() else 0
    return {
        "ok": True,
        "status": "OK",
        "stage": "build",
        "build_time_s": round(float(build_time_s), 6),
        "build_peak_wset_mb": mem["peak_wset_mb"],
        "build_end_rss_mb": mem["rss_mb"],
        "index_disk_bytes": disk_bytes,
        "index_disk_mb": round(float(disk_bytes) / (1024.0 * 1024.0), 4),
        "n_docs": n_docs,
        "dim": dim,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _bridge_worker_serve(config: dict[str, Any]) -> dict[str, Any]:
    """Stage B: clean serving subprocess; never receives raw vectors or GT."""
    if "vectors_path" in config:
        raise ValueError("serve worker must never receive vectors_path")
    if "gt_path" in config:
        raise ValueError("serve worker must never receive gt_path (GT isolation)")
    import faiss

    omp_threads = int(config.get("omp_threads", DEFAULT_FAISS_OMP_THREADS))
    if omp_threads > 0:
        faiss.omp_set_num_threads(omp_threads)

    t_wall0 = time.perf_counter()
    ns = _exec_generated(Path(config["code_path"]))
    # Noise floor right after imports and definitions, BEFORE index load.
    base_mem = _get_process_memory_mb()
    base_rss_mb = base_mem["rss_mb"]
    base_peak_wset_mb = base_mem["peak_wset_mb"]

    index_path = Path(config["index_path"])
    query_vec_path = Path(config["query_vec_path"])
    pred_indices_path_raw = config.get("pred_indices_path")
    k = int(config.get("k", DEFAULT_K))
    min_reps = int(config.get("min_reps", DEFAULT_MIN_REPS))
    fast_reps = int(config.get("fast_reps", DEFAULT_FAST_REPS))
    fast_threshold_s = float(config.get("fast_threshold_s", DEFAULT_FAST_THRESHOLD_S))

    t_load0 = time.perf_counter()
    index = _read_faiss_index(index_path)
    load_time_s = time.perf_counter() - t_load0
    after_load_rss_mb = _get_process_memory_mb()["rss_mb"]

    query_vectors = np.ascontiguousarray(np.load(query_vec_path), dtype=np.float32)
    n_queries, dim = int(query_vectors.shape[0]), int(query_vectors.shape[1])
    if n_queries < 1:
        raise ValueError("query_vectors is empty")

    search_fn = ns["search_index"]

    # Warmup with synthetic random unit vectors unrelated to the queries.
    rng = np.random.default_rng(20261230)
    warmup_q = rng.normal(size=(min(16, n_queries), dim)).astype(np.float32)
    warmup_q /= np.maximum(np.linalg.norm(warmup_q, axis=1, keepdims=True), 1e-12)
    warmup_q = np.ascontiguousarray(warmup_q, dtype=np.float32)
    _ = _extract_indices_from_ret(search_fn(index, warmup_q, k))

    elapsed_list: list[float] = []
    canonical_indices: np.ndarray | None = None

    def _run_one_rep(rep_idx: int) -> float:
        nonlocal canonical_indices
        if rep_idx == 0:
            q_batch = np.ascontiguousarray(query_vectors.copy(), dtype=np.float32)
            ts0 = time.perf_counter()
            ret = search_fn(index, q_batch, k)
            dt = time.perf_counter() - ts0
            canonical_indices = _extract_indices_from_ret(ret)
            return dt
        perm = rng.permutation(n_queries)
        q_batch = np.ascontiguousarray(query_vectors[perm].copy(), dtype=np.float32)
        ts0 = time.perf_counter()
        ret = search_fn(index, q_batch, k)
        dt = time.perf_counter() - ts0
        _extract_indices_from_ret(ret)
        return dt

    for rep_i in range(max(1, min_reps)):
        elapsed_list.append(_run_one_rep(rep_i))

    if (sum(elapsed_list) / len(elapsed_list)) < fast_threshold_s and fast_reps > len(
        elapsed_list
    ):
        for rep_i in range(len(elapsed_list), fast_reps):
            elapsed_list.append(_run_one_rep(rep_i))

    assert canonical_indices is not None
    avg_search_s = sum(elapsed_list) / float(len(elapsed_list))
    effective_qps = float(n_queries) / max(avg_search_s, 1e-12)

    if pred_indices_path_raw:
        pred_path = Path(pred_indices_path_raw)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(pred_path, canonical_indices)

    end_mem = _get_process_memory_mb()
    serving_peak_wset_mb = end_mem["peak_wset_mb"]
    serving_end_rss_mb = end_mem["rss_mb"]
    serving_wset_delta_mb = round(serving_end_rss_mb - base_rss_mb, 3)
    serving_peak_delta_mb = round(serving_peak_wset_mb - base_peak_wset_mb, 3)
    disk_mb = round(float(index_path.stat().st_size) / (1024.0 * 1024.0), 4)

    return {
        "ok": True,
        "status": "OK",
        "stage": "serve",
        "loaded_raw_vectors": "vectors_path" in config,
        "loaded_gt": "gt_path" in config,
        "omp_threads": omp_threads,
        "n_queries": n_queries,
        "k": k,
        "search_reps": len(elapsed_list),
        "load_time_s": round(load_time_s, 6),
        "avg_search_s": round(avg_search_s, 6),
        "effective_qps": round(effective_qps, 2),
        "base_wset_mb": base_rss_mb,
        "base_rss_mb": base_rss_mb,
        "base_peak_wset_mb": base_peak_wset_mb,
        "after_load_rss_mb": after_load_rss_mb,
        "serving_end_rss_mb": serving_end_rss_mb,
        "serving_peak_wset_mb": serving_peak_wset_mb,
        "serving_wset_delta_mb": serving_wset_delta_mb,
        "serving_peak_delta_mb": serving_peak_delta_mb,
        "index_disk_mb": disk_mb,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _read_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _bridge_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generated-code bridge worker.")
    parser.add_argument("--bridge-worker", choices=("build", "serve"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    config = _read_json_file(args.config)
    try:
        if args.bridge_worker == "build":
            payload = _bridge_worker_build(config)
        else:
            payload = _bridge_worker_serve(config)
    except Exception as exc:
        payload = {
            "ok": False,
            "status": "ERROR",
            "stage": args.bridge_worker,
            "error": _sanitize_path_text(f"{type(exc).__name__}: {exc}"),
            "stderr_tail": _sanitize_path_text(traceback.format_exc())[
                -STDERR_TAIL_CHARS:
            ],
        }
        _write_json_file(args.result, payload)
        return 1
    _write_json_file(args.result, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_bridge_main())
