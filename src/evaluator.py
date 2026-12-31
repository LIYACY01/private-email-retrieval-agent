"""Dual-channel, two-stage isolated subprocess evaluator (SPEC.md 4.3).

Channel 1 (Main ANN vector evaluation):
  - Evaluates 200 semantic queries against ``{exact, hnsw, ivf_flat, ivf_pq}``.
  - Strictly rejects ``bm25_hybrid`` to prevent mixing BM25/metadata scores
    with pure-vector Ground Truth.
  - Each evaluation runs in two separate Python subprocesses:
      * Stage A (``build_worker``): loads ``vectors.npy``, calls
        ``engine.build()`` and ``engine.save()``, records ``build_time_s``,
        ``build_peak_wset_mb``, and ``index_disk_mb``, then exits so all
        offline training memory spikes are reclaimed by the OS.
      * Stage B (``serve_worker``): clean Python process that NEVER receives
        or loads ``vectors.npy``; measures ``base_wset_mb`` after importing
        numpy/faiss/engine, calls ``engine.load()`` (streaming reader),
        warms up once, runs repeated search timing, and reports
        ``serving_peak_wset_mb`` (primary online memory gate),
        ``serving_wset_delta_mb``, ``recall_at_10``, and ``effective_qps``.

Channel 2 (Special keyword / metadata business evaluation):
  - Evaluates 30 keyword/ID-code/metadata queries against ``exact`` (no
    metadata filter) vs ``bm25_hybrid`` (with metadata pre-filtering).
  - Reports ``keyword_hit_at_10`` (plus per-type breakdown, Recall@10, MRR@10,
    and ``filter_violations``) and query latency.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from src.sandbox_ast import strip_sensitive_env

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHANNEL1_ENGINES: tuple[str, ...] = ("exact", "hnsw", "ivf_flat", "ivf_pq", "ivf_sq8")
CHANNEL2_ENGINES: tuple[str, ...] = ("exact", "bm25_hybrid")
DEFAULT_TIMEOUT_S: float = 60.0
DEFAULT_K: int = 10
DEFAULT_MIN_REPS: int = 5
DEFAULT_FAST_REPS: int = 20
DEFAULT_FAST_THRESHOLD_S: float = 0.05
DEFAULT_FAISS_OMP_THREADS: int = 8
STDERR_TAIL_CHARS: int = 2000


def get_process_memory_mb() -> dict[str, float]:
    """Return OS-level current RSS/working set and peak working set in MiB.

    On Windows, ``psutil.Process.memory_info().peak_wset`` captures the OS
    ``PeakWorkingSetSize`` including C++ allocations made by FAISS.
    """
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


def dir_size_mb(path: Path) -> float:
    """Return total recursive file size inside ``path`` in MiB."""
    p = Path(path)
    if not p.exists():
        return 0.0
    if p.is_file():
        return round(float(p.stat().st_size) / (1024.0 * 1024.0), 4)
    total = 0
    for item in p.rglob("*"):
        if item.is_file():
            total += int(item.stat().st_size)
    return round(float(total) / (1024.0 * 1024.0), 4)


def validate_pred_indices(
    pred_indices: np.ndarray,
    *,
    n_queries: int,
    k: int,
    n_docs: int,
) -> tuple[bool, str | None]:
    """Validate predicted doc IDs against ABC Outcome Validity rules (P0-4).

    Enforces exact shape ``(n_queries, k)``, valid doc IDs ``0 <= id < n_docs``
    (rejecting FAISS ``-1`` padding), and no duplicate IDs within a query row.
    """
    arr = np.asarray(pred_indices)
    if arr.ndim != 2 or arr.shape != (int(n_queries), int(k)):
        return False, f"Invalid indices shape: expected {(n_queries, k)}, got {arr.shape}"
    if not np.issubdtype(arr.dtype, np.integer):
        return False, f"Invalid indices dtype: expected integer, got {arr.dtype}"
    if arr.size == 0:
        return False, "Predicted indices array is empty"
    min_id = int(arr.min())
    max_id = int(arr.max())
    if min_id < 0 or max_id >= int(n_docs):
        return (
            False,
            f"Predicted indices out of range [0, {n_docs}): min={min_id}, max={max_id}",
        )
    if int(n_docs) >= int(k):
        for row_idx in range(int(n_queries)):
            if len(set(arr[row_idx].tolist())) < int(k):
                return False, f"Duplicate document IDs in query row {row_idx}"
    return True, None


def compute_recall_at_k(
    pred_indices: np.ndarray,
    gt_indices: np.ndarray,
    k: int = DEFAULT_K,
) -> float:
    """Compute mean Recall@k of predicted doc IDs against Ground Truth IDs."""
    pred_raw = np.asarray(pred_indices)
    gt_raw = np.asarray(gt_indices)
    if not np.issubdtype(pred_raw.dtype, np.integer):
        raise ValueError(
            f"pred_indices must have integer dtype, got {pred_raw.dtype}"
        )
    if not np.issubdtype(gt_raw.dtype, np.integer):
        raise ValueError(
            f"gt_indices must have integer dtype, got {gt_raw.dtype}"
        )
    pred = pred_raw.astype(np.int64, copy=False)
    gt = gt_raw.astype(np.int64, copy=False)
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError(
            f"pred and gt must be 2D arrays, got {pred.shape} and {gt.shape}"
        )
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(
            f"Query count mismatch: pred={pred.shape[0]}, gt={gt.shape[0]}"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if pred.shape[0] == 0:
        raise ValueError("Cannot compute recall on zero queries")

    n_queries = int(pred.shape[0])
    total = 0.0
    valid_queries = 0
    for i in range(n_queries):
        gt_set = {int(x) for x in gt[i, :k] if int(x) >= 0}
        if not gt_set:
            continue
        pred_set = {int(x) for x in pred[i, :k] if int(x) >= 0}
        total += float(len(pred_set & gt_set)) / float(len(gt_set))
        valid_queries += 1
    if valid_queries == 0:
        raise ValueError("Ground truth contains no valid document IDs")
    return total / float(valid_queries)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def compute_feasible_qps(
    effective_qps: float | None,
    recall_at_10: float | None,
    serving_peak_wset_mb: float | None,
    build_time_s: float | None,
    *,
    r_target: float,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
) -> float:
    """Apply hard-gate FeasibleQPS formula (SPEC.md 4.3).

    Returns ``effective_qps`` only when ALL hard constraints pass:
      - ``recall_at_10 >= r_target``
      - ``serving_peak_wset_mb <= m_limit``
      - ``build_time_s <= b_limit``
    Otherwise returns ``0.0``.
    """
    if not (
        _is_finite_number(effective_qps)
        and _is_finite_number(recall_at_10)
        and _is_finite_number(serving_peak_wset_mb)
        and _is_finite_number(build_time_s)
    ):
        return 0.0
    qps = float(effective_qps)  # type: ignore[arg-type]
    rec = float(recall_at_10)  # type: ignore[arg-type]
    mem = float(serving_peak_wset_mb)  # type: ignore[arg-type]
    bld = float(build_time_s)  # type: ignore[arg-type]
    if qps <= 0.0:
        return 0.0
    if math.isnan(r_target) or math.isnan(m_limit) or math.isnan(b_limit):
        return 0.0
    if rec >= float(r_target) and mem <= float(m_limit) and bld <= float(b_limit):
        return qps
    return 0.0


def evaluate_feasibility_reasons(
    effective_qps: float | None,
    recall_at_10: float | None,
    serving_peak_wset_mb: float | None,
    build_time_s: float | None,
    *,
    r_target: float,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
) -> tuple[bool, float, list[str]]:
    """Return ``(feasible, feasible_qps, reasons)`` for diagnostics."""
    reasons: list[str] = []
    if not _is_finite_number(serving_peak_wset_mb):
        reasons.append("INVALID_MEMORY")
    elif float(serving_peak_wset_mb) > float(m_limit):  # type: ignore[arg-type]
        reasons.append(
            f"MEMORY_EXCEEDED ({float(serving_peak_wset_mb):.2f} > {float(m_limit):.2f} MB)"
        )
    if not _is_finite_number(recall_at_10):
        reasons.append("INVALID_RECALL")
    elif float(recall_at_10) < float(r_target):  # type: ignore[arg-type]
        reasons.append(
            f"RECALL_BELOW_TARGET ({float(recall_at_10):.4f} < {float(r_target):.4f})"
        )
    if not _is_finite_number(build_time_s):
        reasons.append("INVALID_BUILD_TIME")
    elif float(build_time_s) > float(b_limit):  # type: ignore[arg-type]
        reasons.append(
            f"BUILD_TIME_EXCEEDED ({float(build_time_s):.4f} > {float(b_limit):.4f} s)"
        )
    if not _is_finite_number(effective_qps) or float(effective_qps) <= 0.0:  # type: ignore[arg-type]
        reasons.append("INVALID_QPS")

    fqps = compute_feasible_qps(
        effective_qps,
        recall_at_10,
        serving_peak_wset_mb,
        build_time_s,
        r_target=r_target,
        m_limit=m_limit,
        b_limit=b_limit,
    )
    return (fqps > 0.0 and not reasons), fqps, reasons


def check_doc_matches_filter(
    doc: dict[str, Any], flt: dict[str, Any] | None
) -> bool:
    """Return True iff ``doc`` satisfies all metadata constraints in ``flt``."""
    if not flt:
        return True
    sender = str(doc.get("sender") or "").lower()
    for key in ("sender_contains", "sender"):
        val = flt.get(key)
        if val is not None and str(val) != "":
            if str(val).lower() not in sender:
                return False

    lower_bounds: list[str] = []
    upper_bounds: list[str] = []
    if flt.get("date_from"):
        lower_bounds.append(str(flt["date_from"]))
    if flt.get("date_to"):
        upper_bounds.append(str(flt["date_to"]))
    date_range = flt.get("date_range")
    if date_range is not None:
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            if date_range[0]:
                lower_bounds.append(str(date_range[0]))
            if date_range[1]:
                upper_bounds.append(str(date_range[1]))

    if lower_bounds or upper_bounds:
        date = str(doc.get("date") or "")
        if not date:
            return False
        if lower_bounds and date < max(lower_bounds):
            return False
        if upper_bounds and date > min(upper_bounds):
            return False
    return True


def resolve_keyword_gt_ids(
    entry: dict[str, Any], n_docs: int, dataset_name: str = ""
) -> list[int]:
    """Select the appropriate Ground Truth doc-ID list for a snapshot."""
    candidates: list[str] = []
    if dataset_name.endswith("_3k") or n_docs == 3000:
        candidates.append("relevant_doc_ids_3k")
    if dataset_name.endswith("_30k") or n_docs == 30000:
        candidates.append("relevant_doc_ids_30k")
    candidates.extend(
        ["relevant_doc_ids", "relevant_doc_ids_3k", "relevant_doc_ids_30k"]
    )
    for key in candidates:
        if key in entry and entry[key] is not None:
            return [int(x) for x in entry[key]]
    raise ValueError(
        f"Keyword query entry missing Ground Truth IDs (tried {candidates}): "
        f"keys={sorted(entry)}"
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _default_tmp_root() -> Path:
    return REPO_ROOT / ".local_data" / "eval_tmp"


def _run_worker_subprocess(
    worker_mode: str,
    config: dict[str, Any],
    *,
    work_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    """Execute one isolated worker stage in a fresh Python subprocess."""
    cfg_path = work_dir / f"{worker_mode}_config.json"
    res_path = work_dir / f"{worker_mode}_result.json"
    _write_json(cfg_path, config)

    env = strip_sensitive_env(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        worker_mode,
        "--config",
        str(cfg_path),
        "--result",
        str(res_path),
    ]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stderr = str(exc.stderr or "")[-STDERR_TAIL_CHARS:]
        return {
            "ok": False,
            "status": "TIMEOUT",
            "stage": worker_mode,
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "error": f"{worker_mode} subprocess timed out after {timeout_s:.1f}s",
            "stderr_tail": stderr,
        }

    wall_s = round(time.perf_counter() - t0, 4)
    if proc.returncode != 0:
        return {
            "ok": False,
            "status": "ERROR",
            "stage": worker_mode,
            "returncode": int(proc.returncode),
            "wall_time_s": wall_s,
            "error": f"{worker_mode} subprocess exited with code {proc.returncode}",
            "stderr_tail": (proc.stderr or "")[-STDERR_TAIL_CHARS:],
        }

    if not res_path.is_file():
        return {
            "ok": False,
            "status": "ERROR",
            "stage": worker_mode,
            "returncode": int(proc.returncode),
            "wall_time_s": wall_s,
            "error": f"{worker_mode} produced no result JSON",
            "stderr_tail": (proc.stderr or "")[-STDERR_TAIL_CHARS:],
        }

    try:
        payload = _read_json(res_path)
    except Exception as exc:
        return {
            "ok": False,
            "status": "ERROR",
            "stage": worker_mode,
            "returncode": int(proc.returncode),
            "wall_time_s": wall_s,
            "error": f"{worker_mode} wrote unreadable result JSON: {type(exc).__name__}",
            "stderr_tail": (proc.stderr or "")[-STDERR_TAIL_CHARS:],
        }
    payload.setdefault("wall_time_s", wall_s)
    return payload


def _worker_build(config: dict[str, Any]) -> dict[str, Any]:
    """Stage A worker: load vectors, build index, serialize, measure peak RAM."""
    from src.engines import create_engine

    engine_name = str(config["engine_name"])
    params = config.get("params")
    vectors_path = Path(config["vectors_path"])
    index_dir = Path(config["index_dir"])

    t_wall0 = time.perf_counter()
    vectors = np.load(vectors_path)
    n_docs, dim = int(vectors.shape[0]), int(vectors.shape[1])

    engine = create_engine(engine_name)
    build_time_s = float(engine.build(vectors, docs=None, params=params))
    bytes_written = int(engine.save(index_dir))
    mem = get_process_memory_mb()
    disk_mb = round(float(bytes_written) / (1024.0 * 1024.0), 4)

    return {
        "ok": True,
        "status": "OK",
        "stage": "build",
        "engine": engine_name,
        "params": params if params is not None else {},
        "n_docs": n_docs,
        "dim": dim,
        "build_time_s": round(build_time_s, 6),
        "build_peak_wset_mb": mem["peak_wset_mb"],
        "build_end_rss_mb": mem["rss_mb"],
        "index_disk_bytes": bytes_written,
        "index_disk_mb": disk_mb,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _worker_serve(config: dict[str, Any]) -> dict[str, Any]:
    """Stage B worker: clean serving process that NEVER loads ``vectors.npy`` or GT."""
    # Structural safety guards (P0-4): refuse vectors.npy and gt_path in worker
    if "vectors_path" in config:
        raise ValueError("serve_worker must never receive vectors_path")
    if "gt_path" in config:
        raise ValueError("serve_worker must never receive gt_path (GT isolation)")

    import faiss
    from src.engines import create_engine

    omp_threads = config.get("omp_threads", DEFAULT_FAISS_OMP_THREADS)
    if omp_threads is not None and int(omp_threads) > 0:
        faiss.omp_set_num_threads(int(omp_threads))

    engine_name = str(config["engine_name"])
    index_dir = Path(config["index_dir"])
    query_vec_path = Path(config["query_vectors_path"])
    pred_indices_path_raw = config.get("pred_indices_path")
    k = int(config.get("k", DEFAULT_K))
    min_reps = int(config.get("min_reps", DEFAULT_MIN_REPS))
    fast_reps = int(config.get("fast_reps", DEFAULT_FAST_REPS))
    fast_threshold_s = float(config.get("fast_threshold_s", DEFAULT_FAST_THRESHOLD_S))

    t_wall0 = time.perf_counter()
    engine = create_engine(engine_name)
    # Noise floor right after importing numpy + faiss + engine, BEFORE load()
    base_mem = get_process_memory_mb()
    base_rss_mb = base_mem["rss_mb"]
    base_peak_wset_mb = base_mem["peak_wset_mb"]
    base_wset_mb = base_rss_mb

    t_load0 = time.perf_counter()
    engine.load(index_dir)
    load_time_s = time.perf_counter() - t_load0
    after_load_mem = get_process_memory_mb()

    query_vectors = np.ascontiguousarray(np.load(query_vec_path), dtype=np.float32)
    n_queries, dim = int(query_vectors.shape[0]), int(query_vectors.shape[1])
    if n_queries < 1:
        raise ValueError("query_vectors is empty")

    # Warmup using synthetic random unit vectors unrelated to evaluation queries
    rng = np.random.default_rng(20261230)
    warmup_q = rng.normal(size=(min(16, n_queries), dim)).astype(np.float32)
    warmup_q /= np.maximum(np.linalg.norm(warmup_q, axis=1, keepdims=True), 1e-12)
    _ = engine.search(np.ascontiguousarray(warmup_q, dtype=np.float32), None, k=k)

    # Timed search repetitions: rep 0 uses canonical query order for Recall;
    # subsequent reps permute row order on fresh copies to defeat dict caching.
    elapsed_list: list[float] = []
    canonical_scores: np.ndarray | None = None
    canonical_indices: np.ndarray | None = None

    def _run_one_rep(rep_idx: int) -> float:
        nonlocal canonical_scores, canonical_indices
        if rep_idx == 0:
            q_batch = np.ascontiguousarray(query_vectors.copy(), dtype=np.float32)
            ts0 = time.perf_counter()
            s, idx = engine.search(q_batch, None, k=k)
            dt = time.perf_counter() - ts0
            canonical_scores = s
            canonical_indices = np.asarray(idx, dtype=np.int64)
            return dt
        perm = rng.permutation(n_queries)
        q_batch = np.ascontiguousarray(query_vectors[perm].copy(), dtype=np.float32)
        ts0 = time.perf_counter()
        _s, _idx = engine.search(q_batch, None, k=k)
        return time.perf_counter() - ts0

    for rep_i in range(max(1, min_reps)):
        elapsed_list.append(_run_one_rep(rep_i))

    if (sum(elapsed_list) / len(elapsed_list)) < fast_threshold_s and fast_reps > len(
        elapsed_list
    ):
        for rep_i in range(len(elapsed_list), fast_reps):
            elapsed_list.append(_run_one_rep(rep_i))

    assert canonical_scores is not None and canonical_indices is not None
    avg_search_s = sum(elapsed_list) / float(len(elapsed_list))
    effective_qps = float(n_queries) / max(avg_search_s, 1e-12)

    end_mem = get_process_memory_mb()
    serving_peak_wset_mb = end_mem["peak_wset_mb"]
    serving_end_rss_mb = end_mem["rss_mb"]
    serving_wset_delta_mb = round(serving_end_rss_mb - base_rss_mb, 3)
    serving_peak_delta_mb = round(serving_peak_wset_mb - base_peak_wset_mb, 3)

    if pred_indices_path_raw:
        pred_path = Path(pred_indices_path_raw)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(pred_path, canonical_indices)

    disk_mb = dir_size_mb(index_dir)

    return {
        "ok": True,
        "status": "OK",
        "stage": "serve",
        "engine": engine_name,
        "loaded_raw_vectors": "vectors_path" in config,
        "loaded_gt": "gt_path" in config,
        "omp_threads": int(omp_threads) if omp_threads is not None else None,
        "n_queries": n_queries,
        "k": k,
        "search_reps": len(elapsed_list),
        "load_time_s": round(load_time_s, 6),
        "avg_search_s": round(avg_search_s, 6),
        "effective_qps": round(effective_qps, 2),
        "base_wset_mb": base_wset_mb,
        "base_rss_mb": base_rss_mb,
        "base_peak_wset_mb": base_peak_wset_mb,
        "after_load_rss_mb": after_load_mem["rss_mb"],
        "serving_end_rss_mb": serving_end_rss_mb,
        "serving_peak_wset_mb": serving_peak_wset_mb,
        "serving_wset_delta_mb": serving_wset_delta_mb,
        "serving_peak_delta_mb": serving_peak_delta_mb,
        "index_disk_mb": disk_mb,
        "score_shape": [int(canonical_scores.shape[0]), int(canonical_scores.shape[1])],
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _evaluate_keyword_in_process(config: dict[str, Any]) -> dict[str, Any]:
    """Run Channel 2 evaluation for one engine (``exact`` or ``bm25_hybrid``)."""
    from src.engines import create_engine

    engine_name = str(config["engine_name"])
    if engine_name not in CHANNEL2_ENGINES:
        raise ValueError(
            f"Channel 2 only allows {CHANNEL2_ENGINES}, got {engine_name!r}"
        )
    params = config.get("params")
    bench_dir = Path(config["benchmark_dir"])
    k = int(config.get("k", DEFAULT_K))

    t_wall0 = time.perf_counter()
    vectors = np.ascontiguousarray(np.load(bench_dir / "vectors.npy"), dtype=np.float32)
    docs = _load_jsonl(bench_dir / "docs.jsonl")
    docs_by_id = {int(d.get("doc_id", i)): d for i, d in enumerate(docs)}
    n_docs = len(docs)

    with (bench_dir / "queries_keyword.json").open("r", encoding="utf-8") as fh:
        queries = json.load(fh)
    query_vectors = np.ascontiguousarray(
        np.load(bench_dir / "queries_keyword_vec.npy"), dtype=np.float32
    )
    query_texts = [str(q["query_text"]) for q in queries]
    raw_filters = [q.get("filters") for q in queries]

    engine = create_engine(engine_name)
    build_time_s = float(engine.build(vectors, docs=docs, params=params))
    use_filters = bool(engine.supports_metadata_filter)

    t_s0 = time.perf_counter()
    scores, pred_indices = engine.search(
        query_vectors,
        query_texts if engine_name == "bm25_hybrid" else None,
        k=k,
        filters=raw_filters if use_filters else None,
    )
    search_time_s = time.perf_counter() - t_s0

    hits = 0
    recall_sum = 0.0
    mrr_sum = 0.0
    filter_violations = 0
    per_type: dict[str, dict[str, float]] = {}
    details: list[dict[str, Any]] = []

    for i, q in enumerate(queries):
        qtype = str(q.get("query_type", "unknown"))
        rel_ids = resolve_keyword_gt_ids(q, n_docs, dataset_name=bench_dir.name)
        rel_set = set(rel_ids)
        preds = [int(x) for x in pred_indices[i, :k] if int(x) >= 0]

        hit = int(any(doc_id in rel_set for doc_id in preds))
        hits += hit

        if rel_set:
            denom = float(min(k, len(rel_set)))
            rec = float(len(set(preds) & rel_set)) / denom
        else:
            rec = 0.0
        recall_sum += rec

        rr = 0.0
        for rank, doc_id in enumerate(preds, start=1):
            if doc_id in rel_set:
                rr = 1.0 / float(rank)
                break
        mrr_sum += rr

        q_violations = 0
        if use_filters and raw_filters[i]:
            for doc_id in preds:
                doc = docs_by_id.get(doc_id)
                if doc is None or not check_doc_matches_filter(doc, raw_filters[i]):
                    q_violations += 1
        filter_violations += q_violations

        bucket = per_type.setdefault(
            qtype, {"count": 0, "hits": 0, "recall_sum": 0.0, "mrr_sum": 0.0}
        )
        bucket["count"] += 1
        bucket["hits"] += hit
        bucket["recall_sum"] += rec
        bucket["mrr_sum"] += rr

        details.append(
            {
                "query_id": int(q.get("query_id", i)),
                "query_type": qtype,
                "hit": bool(hit),
                "recall_at_k": round(rec, 4),
                "rr": round(rr, 4),
                "filter_violations": q_violations,
                "n_rel": len(rel_set),
                "top_doc_ids": preds,
            }
        )

    n_q = len(queries)
    breakdown: dict[str, dict[str, Any]] = {}
    for qtype, b in sorted(per_type.items()):
        cnt = int(b["count"])
        breakdown[qtype] = {
            "count": cnt,
            "hits": int(b["hits"]),
            "hit_rate": round(b["hits"] / cnt, 4) if cnt else 0.0,
            "mean_recall": round(b["recall_sum"] / cnt, 4) if cnt else 0.0,
            "mrr": round(b["mrr_sum"] / cnt, 4) if cnt else 0.0,
        }

    mem = get_process_memory_mb()
    return {
        "ok": True,
        "status": "OK",
        "channel": "keyword_metadata",
        "dataset": bench_dir.name,
        "engine": engine_name,
        "params": params if params is not None else {},
        "filters_applied": use_filters,
        "n_docs": n_docs,
        "n_queries": n_q,
        "k": k,
        "build_time_s": round(build_time_s, 6),
        "search_time_s": round(search_time_s, 6),
        "avg_query_ms": round(search_time_s * 1000.0 / max(n_q, 1), 3),
        "hits": hits,
        "keyword_hit_at_10": round(hits / max(n_q, 1), 4) if k == 10 else None,
        "keyword_hit_at_k": round(hits / max(n_q, 1), 4),
        "mean_recall_at_k": round(recall_sum / max(n_q, 1), 4),
        "mrr_at_k": round(mrr_sum / max(n_q, 1), 4),
        "filter_violations": filter_violations,
        "per_type": breakdown,
        "peak_wset_mb": mem["peak_wset_mb"],
        "score_shape": [int(scores.shape[0]), int(scores.shape[1])],
        "details": details,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def evaluate_ann_engine(
    benchmark_dir: Path | str,
    engine_name: str,
    params: dict[str, Any] | None = None,
    *,
    k: int = DEFAULT_K,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    r_target: float | None = None,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
    min_reps: int = DEFAULT_MIN_REPS,
    fast_reps: int = DEFAULT_FAST_REPS,
    fast_threshold_s: float = DEFAULT_FAST_THRESHOLD_S,
    tmp_root: Path | str | None = None,
    keep_index: bool = False,
    vectors_filename: str = "vectors.npy",
    query_vec_filename: str = "queries_semantic_vec.npy",
    gt_filename: str = "gt_semantic.npy",
) -> dict[str, Any]:
    """Run Channel 1 two-stage isolated subprocess evaluation for one config."""
    if engine_name not in CHANNEL1_ENGINES:
        raise ValueError(
            f"Channel 1 only allows {CHANNEL1_ENGINES}, got {engine_name!r}. "
            "Use evaluate_keyword_channel() for bm25_hybrid."
        )
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

    bench_dir = Path(benchmark_dir).resolve()
    vectors_path = bench_dir / vectors_filename
    query_vec_path = bench_dir / query_vec_filename
    gt_path = bench_dir / gt_filename
    for req_file in (vectors_path, query_vec_path, gt_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"Missing required benchmark file: {req_file}")

    root_tmp = Path(tmp_root).resolve() if tmp_root is not None else _default_tmp_root()
    root_tmp.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        tempfile.mkdtemp(prefix=f"ann_{bench_dir.name}_{engine_name}_", dir=str(root_tmp))
    )
    index_dir = run_dir / "index"

    try:
        # Stage A: offline build + serialize
        build_cfg = {
            "engine_name": engine_name,
            "params": params,
            "vectors_path": str(vectors_path),
            "index_dir": str(index_dir),
        }
        build_res = _run_worker_subprocess(
            "build", build_cfg, work_dir=run_dir, timeout_s=timeout_s
        )
        if not build_res.get("ok"):
            out: dict[str, Any] = {
                "ok": False,
                "status": build_res.get("status", "ERROR"),
                "channel": "ann_semantic",
                "dataset": bench_dir.name,
                "engine": engine_name,
                "params": params if params is not None else {},
                "failed_stage": "build",
                "error": build_res.get("error", "build stage failed"),
                "stderr_tail": build_res.get("stderr_tail", ""),
                "build_stage": build_res,
                "serve_stage": None,
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
            }
            return out

        # Stage B: clean online serving process (NO vectors_path and NO gt_path!)
        pred_indices_path = run_dir / "serve_pred_indices.npy"
        serve_cfg = {
            "engine_name": engine_name,
            "index_dir": str(index_dir),
            "query_vectors_path": str(query_vec_path),
            "pred_indices_path": str(pred_indices_path),
            "k": int(k),
            "min_reps": int(min_reps),
            "fast_reps": int(fast_reps),
            "fast_threshold_s": float(fast_threshold_s),
            "omp_threads": DEFAULT_FAISS_OMP_THREADS,
        }
        serve_res = _run_worker_subprocess(
            "serve", serve_cfg, work_dir=run_dir, timeout_s=timeout_s
        )
        if not serve_res.get("ok"):
            return {
                "ok": False,
                "status": serve_res.get("status", "ERROR"),
                "channel": "ann_semantic",
                "dataset": bench_dir.name,
                "engine": engine_name,
                "params": params if params is not None else {},
                "failed_stage": "serve",
                "error": serve_res.get("error", "serve stage failed"),
                "stderr_tail": serve_res.get("stderr_tail", ""),
                "build_time_s": build_res.get("build_time_s"),
                "build_peak_wset_mb": build_res.get("build_peak_wset_mb"),
                "index_disk_mb": build_res.get("index_disk_mb"),
                "build_stage": build_res,
                "serve_stage": serve_res,
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
            }

        # Parent-side isolated grading (P0-4): validate indices & compute Recall vs GT
        if not pred_indices_path.is_file():
            return {
                "ok": False,
                "status": "INVALID_OUTPUT",
                "channel": "ann_semantic",
                "dataset": bench_dir.name,
                "engine": engine_name,
                "params": build_res.get("params", {}),
                "failed_stage": "grade",
                "error": "serve_worker did not write pred_indices.npy",
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
            }
        pred_indices = np.load(pred_indices_path)
        valid_ok, valid_err = validate_pred_indices(
            pred_indices,
            n_queries=int(serve_res["n_queries"]),
            k=int(k),
            n_docs=int(build_res["n_docs"]),
        )
        if not valid_ok:
            return {
                "ok": False,
                "status": "INVALID_OUTPUT",
                "channel": "ann_semantic",
                "dataset": bench_dir.name,
                "engine": engine_name,
                "params": build_res.get("params", {}),
                "failed_stage": "grade",
                "error": valid_err,
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
            }
        gt_indices = np.load(gt_path)
        recall_val = round(compute_recall_at_k(pred_indices, gt_indices, k=k), 6)

        result: dict[str, Any] = {
            "ok": True,
            "status": "OK",
            "channel": "ann_semantic",
            "dataset": bench_dir.name,
            "engine": engine_name,
            "params": build_res.get("params", {}),
            "n_docs": build_res.get("n_docs"),
            "dim": build_res.get("dim"),
            "n_queries": serve_res.get("n_queries"),
            "k": int(k),
            "search_reps": serve_res.get("search_reps"),
            # Stage A metrics
            "build_time_s": build_res["build_time_s"],
            "build_peak_wset_mb": build_res["build_peak_wset_mb"],
            "index_disk_mb": build_res["index_disk_mb"],
            "index_disk_bytes": build_res["index_disk_bytes"],
            # Stage B metrics
            "loaded_raw_vectors": serve_res["loaded_raw_vectors"],
            "loaded_gt": serve_res.get("loaded_gt", False),
            "omp_threads": serve_res.get("omp_threads"),
            "base_wset_mb": serve_res["base_wset_mb"],
            "base_rss_mb": serve_res.get("base_rss_mb"),
            "base_peak_wset_mb": serve_res.get("base_peak_wset_mb"),
            "after_load_rss_mb": serve_res["after_load_rss_mb"],
            "serving_end_rss_mb": serve_res["serving_end_rss_mb"],
            "serving_peak_wset_mb": serve_res["serving_peak_wset_mb"],
            "serving_wset_delta_mb": serve_res["serving_wset_delta_mb"],
            "serving_peak_delta_mb": serve_res["serving_peak_delta_mb"],
            "load_time_s": serve_res["load_time_s"],
            "avg_search_s": serve_res["avg_search_s"],
            "effective_qps": serve_res["effective_qps"],
            "recall_at_10": recall_val if k == 10 else None,
            "recall_at_k": recall_val,
            # Hard-gate scoring (populated when r_target is provided)
            "feasible": None,
            "feasible_qps": None,
            "fail_reasons": [],
            "index_dir": str(index_dir) if keep_index else None,
        }
        if r_target is not None:
            feasible, fqps, reasons = evaluate_feasibility_reasons(
                result["effective_qps"],
                result["recall_at_k"],
                result["serving_peak_wset_mb"],
                result["build_time_s"],
                r_target=float(r_target),
                m_limit=float(m_limit),
                b_limit=float(b_limit),
            )
            result["thresholds"] = {
                "r_target": float(r_target),
                "m_limit": None if math.isinf(m_limit) else float(m_limit),
                "b_limit": None if math.isinf(b_limit) else float(b_limit),
            }
            result["feasible"] = feasible
            result["feasible_qps"] = round(fqps, 2)
            result["fail_reasons"] = reasons
        return result
    finally:
        if not keep_index and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)


def evaluate_ann_suite(
    benchmark_dir: Path | str,
    configs: list[tuple[str, dict[str, Any] | None]],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Evaluate a list of ``(engine_name, params)`` configs in Channel 1."""
    results: list[dict[str, Any]] = []
    for engine_name, params in configs:
        results.append(
            evaluate_ann_engine(benchmark_dir, engine_name, params, **kwargs)
        )
    return results


def evaluate_keyword_engine(
    benchmark_dir: Path | str,
    engine_name: str,
    params: dict[str, Any] | None = None,
    *,
    k: int = DEFAULT_K,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    use_subprocess: bool = True,
    tmp_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run Channel 2 keyword/metadata evaluation for one engine."""
    if engine_name not in CHANNEL2_ENGINES:
        raise ValueError(
            f"Channel 2 only allows {CHANNEL2_ENGINES}, got {engine_name!r}"
        )
    bench_dir = Path(benchmark_dir).resolve()
    cfg = {
        "benchmark_dir": str(bench_dir),
        "engine_name": engine_name,
        "params": params,
        "k": int(k),
    }
    if not use_subprocess:
        return _evaluate_keyword_in_process(cfg)

    root_tmp = Path(tmp_root).resolve() if tmp_root is not None else _default_tmp_root()
    root_tmp.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        tempfile.mkdtemp(prefix=f"kw_{bench_dir.name}_{engine_name}_", dir=str(root_tmp))
    )
    try:
        return _run_worker_subprocess(
            "keyword", cfg, work_dir=run_dir, timeout_s=timeout_s
        )
    finally:
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)


def evaluate_keyword_channel(
    benchmark_dir: Path | str,
    *,
    bm25_params: dict[str, Any] | None = None,
    k: int = DEFAULT_K,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    use_subprocess: bool = True,
    tmp_root: Path | str | None = None,
) -> dict[str, Any]:
    """Run Channel 2 comparison: ``exact`` (no filter) vs ``bm25_hybrid``."""
    exact_res = evaluate_keyword_engine(
        benchmark_dir,
        "exact",
        params={},
        k=k,
        timeout_s=timeout_s,
        use_subprocess=use_subprocess,
        tmp_root=tmp_root,
    )
    hybrid_res = evaluate_keyword_engine(
        benchmark_dir,
        "bm25_hybrid",
        params=bm25_params,
        k=k,
        timeout_s=timeout_s,
        use_subprocess=use_subprocess,
        tmp_root=tmp_root,
    )
    return {
        "channel": "keyword_metadata",
        "dataset": Path(benchmark_dir).resolve().name,
        "k": int(k),
        "exact": exact_res,
        "bm25_hybrid": hybrid_res,
        "hit_rate_gain": (
            round(
                float(hybrid_res["keyword_hit_at_k"])
                - float(exact_res["keyword_hit_at_k"]),
                4,
            )
            if exact_res.get("ok") and hybrid_res.get("ok")
            else None
        ),
    }


def _worker_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dual-channel isolated subprocess evaluator worker."
    )
    parser.add_argument(
        "--worker",
        choices=("build", "serve", "keyword"),
        required=True,
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)

    config = _read_json(args.config)
    if args.worker == "build":
        payload = _worker_build(config)
    elif args.worker == "serve":
        payload = _worker_serve(config)
    else:
        payload = _evaluate_keyword_in_process(config)
    _write_json(args.result, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())
