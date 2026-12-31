"""Unit and contract tests for retrieval engines and dual-channel evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines import create_engine
from src.evaluator import (
    _run_worker_subprocess,
    _worker_serve,
    check_doc_matches_filter,
    compute_feasible_qps,
    compute_recall_at_k,
    evaluate_ann_engine,
    evaluate_keyword_channel,
    evaluate_keyword_engine,
    validate_pred_indices,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_3K = REPO_ROOT / ".local_data" / "benchmarks" / "enron_3k"
BENCH_30K = REPO_ROOT / ".local_data" / "benchmarks" / "enron_30k"


def _unit_vectors(n: int, dim: int = 384, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.ascontiguousarray(vecs / np.maximum(norms, 1e-12), dtype=np.float32)


def _make_synthetic_docs(n: int) -> list[dict[str, Any]]:
    senders = ["alice@example.com", "bob@example.com", "carol@example.com"]
    dates = ["2001-03-10", "2001-04-15", "2001-05-20"]
    docs: list[dict[str, Any]] = []
    for i in range(n):
        sender = senders[i % len(senders)]
        date = dates[i % len(dates)]
        token = f"PROJ-{1000 + i}"
        docs.append(
            {
                "doc_id": i,
                "sender": sender,
                "date": date,
                "subject": f"Report {token}",
                "body": f"Details regarding reference {token} and quarterly plan {i}.",
            }
        )
    return docs


def _write_synthetic_benchmark(root: Path, n_docs: int = 320, dim: int = 384) -> Path:
    """Create a minimal benchmark snapshot in ``root`` (supports Unicode path)."""
    bench_dir = root / "中文路径_synth_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    vecs = _unit_vectors(n_docs, dim=dim, seed=7)
    q_vecs = _unit_vectors(20, dim=dim, seed=19)
    docs = _make_synthetic_docs(n_docs)

    np.save(bench_dir / "vectors.npy", vecs)
    np.save(bench_dir / "queries_semantic_vec.npy", q_vecs)
    with (bench_dir / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Compute exact GT for synthetic semantic queries
    exact = create_engine("exact")
    exact.build(vecs)
    _, gt_idx = exact.search(q_vecs, k=10)
    np.save(bench_dir / "gt_semantic.npy", gt_idx)

    # Create 4 keyword/metadata queries
    kw_queries = [
        {
            "query_id": 0,
            "query_type": "id_code",
            "query_text": "PROJ-1005",
            "filters": None,
            "relevant_doc_ids": [5],
        },
        {
            "query_id": 1,
            "query_type": "metadata_filter",
            "query_text": "quarterly",
            "filters": {"sender_contains": "alice"},
            "relevant_doc_ids": [i for i in range(n_docs) if i % 3 == 0],
        },
        {
            "query_id": 2,
            "query_type": "metadata_filter",
            "query_text": "quarterly",
            "filters": {"date_from": "2001-05-01", "date_to": "2001-05-31"},
            "relevant_doc_ids": [i for i in range(n_docs) if i % 3 == 2],
        },
        {
            "query_id": 3,
            "query_type": "rare_term",
            "query_text": "PROJ-1012",
            "filters": None,
            "relevant_doc_ids": [12],
        },
    ]
    with (bench_dir / "queries_keyword.json").open("w", encoding="utf-8") as fh:
        json.dump(kw_queries, fh, ensure_ascii=False, indent=2)
    np.save(bench_dir / "queries_keyword_vec.npy", _unit_vectors(len(kw_queries), dim=dim, seed=23))
    return bench_dir


# ---------------------------------------------------------------------------
# Engine contract & validation tests
# ---------------------------------------------------------------------------


def test_unknown_engine_raises() -> None:
    with pytest.raises(ValueError, match="Unknown engine name"):
        create_engine("nonexistent_engine")


def test_ivf_pq_divisibility_and_param_validation() -> None:
    vecs = _unit_vectors(300, dim=384, seed=1)
    eng = create_engine("ivf_pq")
    with pytest.raises(ValueError, match="divide vector dimension"):
        eng.build(vecs, params={"nlist": 8, "m": 5, "nbits": 8, "nprobe": 2})
    with pytest.raises(ValueError, match="nprobe"):
        eng.build(vecs, params={"nlist": 8, "m": 16, "nbits": 8, "nprobe": 16})
    with pytest.raises(ValueError, match="2\\*\\*nbits"):
        eng.build(vecs[:100], params={"nlist": 8, "m": 16, "nbits": 8, "nprobe": 2})


def test_bm25_hybrid_requires_non_empty_docs() -> None:
    vecs = _unit_vectors(16, dim=384, seed=2)
    eng = create_engine("bm25_hybrid")
    with pytest.raises(ValueError, match="non-empty docs"):
        eng.build(vecs, docs=None)
    with pytest.raises(ValueError, match="non-empty docs"):
        eng.build(vecs, docs=[])
    with pytest.raises(ValueError, match="must match vectors rows"):
        eng.build(vecs, docs=_make_synthetic_docs(4))


def test_bm25_hybrid_metadata_filter_zero_violations(tmp_path: Path) -> None:
    vecs = _unit_vectors(60, dim=384, seed=3)
    docs = _make_synthetic_docs(60)
    q_vecs = _unit_vectors(3, dim=384, seed=4)

    eng = create_engine("bm25_hybrid")
    eng.build(vecs, docs=docs, params={"candidate_k": 20, "rrf_k": 60, "fusion": "rrf"})
    idx_dir = tmp_path / "中文索引_bm25"
    written = eng.save(idx_dir)
    assert written > 0

    reloaded = create_engine("bm25_hybrid")
    reloaded.load(idx_dir)

    filters = [
        {"sender_contains": "alice"},
        {"date_from": "2001-04-01", "date_to": "2001-04-30"},
        {"sender_contains": "carol", "date_range": ["2001-05-01", "2001-05-31"]},
    ]
    scores, indices = reloaded.search(
        q_vecs,
        ["quarterly", "quarterly", "quarterly"],
        k=10,
        filters=filters,
    )
    assert scores.shape == (3, 10)
    assert indices.shape == (3, 10)
    for row_idx, flt in enumerate(filters):
        valid_ids = [int(x) for x in indices[row_idx] if int(x) >= 0]
        assert len(valid_ids) > 0
        for doc_id in valid_ids:
            assert check_doc_matches_filter(docs[doc_id], flt)


def test_all_five_engines_roundtrip_unicode_path(tmp_path: Path) -> None:
    vecs = _unit_vectors(300, dim=384, seed=5)
    q_vecs = _unit_vectors(8, dim=384, seed=6)
    docs = _make_synthetic_docs(300)

    configs = [
        ("exact", None, {}),
        ("hnsw", None, {"M": 8, "efConstruction": 40, "efSearch": 32}),
        ("ivf_flat", None, {"nlist": 8, "nprobe": 4}),
        ("ivf_pq", None, {"nlist": 8, "m": 16, "nbits": 8, "nprobe": 4}),
        ("bm25_hybrid", docs, {"candidate_k": 20, "rrf_k": 60, "fusion": "rrf"}),
    ]
    for name, eng_docs, params in configs:
        eng = create_engine(name)
        dt = eng.build(vecs, docs=eng_docs, params=params)
        assert dt >= 0.0
        out_dir = tmp_path / f"索引_{name}"
        n_bytes = eng.save(out_dir)
        assert n_bytes > 0

        reloaded = create_engine(name)
        reloaded.load(out_dir)
        q_texts = ["quarterly"] * len(q_vecs) if name == "bm25_hybrid" else None
        scores, indices = reloaded.search(q_vecs, q_texts, k=10)
        assert scores.shape == (8, 10)
        assert indices.shape == (8, 10)
        assert scores.dtype == np.float32
        assert indices.dtype == np.int64


def test_vector_engines_reject_metadata_filters() -> None:
    vecs = _unit_vectors(300, dim=384, seed=11)
    qv = _unit_vectors(2, dim=384, seed=12)
    for name, params in [
        ("exact", {}),
        ("hnsw", {"M": 8, "efConstruction": 40, "efSearch": 16}),
        ("ivf_flat", {"nlist": 8, "nprobe": 2}),
        ("ivf_pq", {"nlist": 8, "m": 16, "nbits": 8, "nprobe": 2}),
    ]:
        eng = create_engine(name)
        eng.build(vecs, params=params)
        with pytest.raises(ValueError, match="does not support metadata filters"):
            eng.search(qv, None, k=5, filters={"sender_contains": "alice"})


# ---------------------------------------------------------------------------
# Evaluator logic, FeasibleQPS boundaries & subprocess isolation tests
# ---------------------------------------------------------------------------


def test_compute_recall_at_k_exact_and_partial() -> None:
    gt = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    assert compute_recall_at_k(gt, gt, k=4) == pytest.approx(1.0)
    pred = np.array([[0, 1, 9, 8], [4, 5, 6, 7]], dtype=np.int64)
    assert compute_recall_at_k(pred, gt, k=4) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="mismatch"):
        compute_recall_at_k(pred[:1], gt, k=4)


def test_feasible_qps_boundaries() -> None:
    # Exact boundary hits all pass
    assert compute_feasible_qps(
        1000.0, 0.92, 200.0, 0.10, r_target=0.92, m_limit=200.0, b_limit=0.10
    ) == pytest.approx(1000.0)
    # Infinite build limit passes
    assert compute_feasible_qps(
        500.0, 0.85, 100.0, 50.0, r_target=0.85, m_limit=120.0, b_limit=math.inf
    ) == pytest.approx(500.0)
    # Violating any single constraint returns 0.0
    assert (
        compute_feasible_qps(
            1000.0, 0.9199, 200.0, 0.10, r_target=0.92, m_limit=200.0, b_limit=0.10
        )
        == 0.0
    )
    assert (
        compute_feasible_qps(
            1000.0, 0.92, 200.01, 0.10, r_target=0.92, m_limit=200.0, b_limit=0.10
        )
        == 0.0
    )
    assert (
        compute_feasible_qps(
            1000.0, 0.92, 200.0, 0.1001, r_target=0.92, m_limit=200.0, b_limit=0.10
        )
        == 0.0
    )
    # Non-finite or non-positive metrics return 0.0
    assert (
        compute_feasible_qps(
            0.0, 1.0, 10.0, 0.01, r_target=0.9, m_limit=100.0, b_limit=1.0
        )
        == 0.0
    )
    assert (
        compute_feasible_qps(
            100.0, float("nan"), 10.0, 0.01, r_target=0.9, m_limit=100.0, b_limit=1.0
        )
        == 0.0
    )
    assert (
        compute_feasible_qps(
            None, 1.0, 10.0, 0.01, r_target=0.9, m_limit=100.0, b_limit=1.0
        )
        == 0.0
    )


def test_channel_separation_guards(tmp_path: Path) -> None:
    bench = _write_synthetic_benchmark(tmp_path)
    with pytest.raises(ValueError, match="Channel 1 only allows"):
        evaluate_ann_engine(bench, "bm25_hybrid", tmp_root=tmp_path)
    with pytest.raises(ValueError, match="Channel 2 only allows"):
        evaluate_keyword_engine(bench, "hnsw", tmp_root=tmp_path)


def test_serve_worker_rejects_vectors_path() -> None:
    with pytest.raises(ValueError, match="must never receive vectors_path"):
        _worker_serve(
            {
                "engine_name": "exact",
                "index_dir": "dummy",
                "query_vectors_path": "dummy",
                "vectors_path": "forbidden.npy",
            }
        )


def test_serve_worker_rejects_gt_path() -> None:
    with pytest.raises(ValueError, match="must never receive gt_path"):
        _worker_serve(
            {
                "engine_name": "exact",
                "index_dir": "dummy",
                "query_vectors_path": "dummy",
                "gt_path": "forbidden_gt.npy",
            }
        )


def test_validate_pred_indices_guards() -> None:
    good = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    ok, err = validate_pred_indices(good, n_queries=2, k=3, n_docs=10)
    assert ok is True and err is None

    # Rejects -1 FAISS padding
    neg = np.array([[0, 1, -1], [3, 4, 5]], dtype=np.int64)
    ok, err = validate_pred_indices(neg, n_queries=2, k=3, n_docs=10)
    assert ok is False and "out of range" in (err or "")

    # Rejects out-of-range ID
    oob = np.array([[0, 1, 10], [3, 4, 5]], dtype=np.int64)
    ok, err = validate_pred_indices(oob, n_queries=2, k=3, n_docs=10)
    assert ok is False and "out of range" in (err or "")

    # Rejects duplicates in a query row
    dup = np.array([[0, 1, 1], [3, 4, 5]], dtype=np.int64)
    ok, err = validate_pred_indices(dup, n_queries=2, k=3, n_docs=10)
    assert ok is False and "Duplicate" in (err or "")

    # Rejects shape mismatch
    ok, err = validate_pred_indices(good[:1], n_queries=2, k=3, n_docs=10)
    assert ok is False and "shape" in (err or "")


def test_ivf_sq8_roundtrip_and_channel1_eval(tmp_path: Path) -> None:
    bench = _write_synthetic_benchmark(tmp_path, n_docs=400)
    res = evaluate_ann_engine(
        bench,
        "ivf_sq8",
        params={"nlist": 8, "nprobe": 4},
        r_target=0.5,
        m_limit=1024.0,
        b_limit=10.0,
        tmp_root=tmp_path / "tmp_sq8",
    )
    assert res["ok"] is True
    assert res["loaded_raw_vectors"] is False
    assert res["loaded_gt"] is False
    assert res["recall_at_10"] >= 0.5
    assert res["effective_qps"] > 0.0


def test_two_stage_subprocess_isolation_on_synthetic(tmp_path: Path) -> None:
    bench = _write_synthetic_benchmark(tmp_path)
    res = evaluate_ann_engine(
        bench,
        "exact",
        params={},
        r_target=0.98,
        m_limit=1024.0,
        b_limit=5.0,
        tmp_root=tmp_path / "tmp_eval",
        keep_index=True,
    )
    assert res["ok"] is True
    assert res["loaded_raw_vectors"] is False
    assert res["recall_at_10"] == pytest.approx(1.0)
    assert res["effective_qps"] > 0.0
    assert res["serving_peak_wset_mb"] > 0.0
    assert res["build_peak_wset_mb"] > 0.0
    assert res["feasible"] is True
    assert res["feasible_qps"] == pytest.approx(res["effective_qps"], rel=1e-4)

    # Prove Stage B works cleanly without vectors.npy AND without gt_path
    idx_dir = Path(res["index_dir"])
    (bench / "vectors.npy").unlink()
    pred_out = tmp_path / "serve_only" / "pred_indices.npy"
    serve_res = _run_worker_subprocess(
        "serve",
        {
            "engine_name": "exact",
            "index_dir": str(idx_dir),
            "query_vectors_path": str(bench / "queries_semantic_vec.npy"),
            "pred_indices_path": str(pred_out),
            "k": 10,
            "min_reps": 2,
            "fast_reps": 4,
            "fast_threshold_s": 0.05,
        },
        work_dir=tmp_path / "serve_only",
        timeout_s=30.0,
    )
    assert serve_res["ok"] is True
    assert serve_res["loaded_raw_vectors"] is False
    assert serve_res["loaded_gt"] is False
    pred_arr = np.load(pred_out)
    gt_arr = np.load(bench / "gt_semantic.npy")
    assert compute_recall_at_k(pred_arr, gt_arr, k=10) == pytest.approx(1.0)


def test_keyword_channel_on_synthetic(tmp_path: Path) -> None:
    bench = _write_synthetic_benchmark(tmp_path)
    cmp_res = evaluate_keyword_channel(
        bench,
        use_subprocess=True,
        tmp_root=tmp_path / "tmp_kw",
    )
    assert cmp_res["exact"]["ok"] is True
    assert cmp_res["bm25_hybrid"]["ok"] is True
    assert cmp_res["bm25_hybrid"]["filter_violations"] == 0
    assert cmp_res["bm25_hybrid"]["keyword_hit_at_10"] == pytest.approx(1.0)


def test_subprocess_timeout_is_caught(tmp_path: Path) -> None:
    bench = _write_synthetic_benchmark(tmp_path)
    # Use a tiny timeout so Stage A reliably times out without hanging
    res = evaluate_ann_engine(
        bench,
        "exact",
        params={},
        timeout_s=0.001,
        tmp_root=tmp_path / "tmp_timeout",
    )
    assert res["ok"] is False
    assert res["status"] == "TIMEOUT"
    assert res["failed_stage"] == "build"


# ---------------------------------------------------------------------------
# Frozen Enron benchmark integration tests (skipped if snapshots absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not BENCH_3K.is_dir(), reason="enron_3k frozen snapshot missing")
def test_enron_3k_exact_matches_frozen_gt_zero_error(tmp_path: Path) -> None:
    res = evaluate_ann_engine(
        BENCH_3K,
        "exact",
        params={},
        r_target=0.98,
        m_limit=1024.0,
        b_limit=0.10,
        tmp_root=tmp_path,
    )
    assert res["ok"] is True
    assert res["recall_at_10"] == pytest.approx(1.0, abs=0.0)
    assert res["loaded_raw_vectors"] is False
    assert res["feasible"] is True
    assert res["effective_qps"] > 0.0


@pytest.mark.skipif(not BENCH_3K.is_dir(), reason="enron_3k frozen snapshot missing")
def test_enron_3k_keyword_channel_bm25_beats_exact(tmp_path: Path) -> None:
    cmp_res = evaluate_keyword_channel(BENCH_3K, use_subprocess=True, tmp_root=tmp_path)
    assert cmp_res["exact"]["ok"] is True
    assert cmp_res["bm25_hybrid"]["ok"] is True
    assert cmp_res["bm25_hybrid"]["filter_violations"] == 0
    assert cmp_res["bm25_hybrid"]["keyword_hit_at_10"] > cmp_res["exact"]["keyword_hit_at_10"]


@pytest.mark.skipif(not BENCH_30K.is_dir(), reason="enron_30k frozen snapshot missing")
def test_enron_30k_ivf_pq_serving_memory_lower_than_hnsw(tmp_path: Path) -> None:
    hnsw_res = evaluate_ann_engine(
        BENCH_30K,
        "hnsw",
        params={"M": 16, "efConstruction": 200, "efSearch": 64},
        tmp_root=tmp_path,
    )
    pq_res = evaluate_ann_engine(
        BENCH_30K,
        "ivf_pq",
        params={"nlist": 128, "m": 32, "nbits": 8, "nprobe": 16},
        tmp_root=tmp_path,
    )
    assert hnsw_res["ok"] is True
    assert pq_res["ok"] is True
    assert hnsw_res["loaded_raw_vectors"] is False
    assert pq_res["loaded_raw_vectors"] is False
    assert pq_res["index_disk_mb"] < hnsw_res["index_disk_mb"]
    assert pq_res["serving_peak_wset_mb"] < hnsw_res["serving_peak_wset_mb"]
    # On 30k x 384d, HNSW holds ~48 MB index vs ~1.7 MB for IVF-PQ -> gap >= 20 MB
    assert (hnsw_res["serving_peak_wset_mb"] - pq_res["serving_peak_wset_mb"]) >= 20.0


@pytest.mark.skipif(not BENCH_30K.is_dir(), reason="enron_30k frozen snapshot missing")
def test_enron_30k_ivf_sq8_clears_scenario_c_thresholds(tmp_path: Path) -> None:
    sq8_res = evaluate_ann_engine(
        BENCH_30K,
        "ivf_sq8",
        params={"nlist": 128, "nprobe": 16},
        r_target=0.85,
        m_limit=70.0,
        tmp_root=tmp_path,
    )
    assert sq8_res["ok"] is True
    assert sq8_res["loaded_raw_vectors"] is False
    assert sq8_res["loaded_gt"] is False
    assert sq8_res["feasible"] is True
    assert sq8_res["recall_at_10"] >= 0.85
    assert sq8_res["serving_peak_wset_mb"] <= 70.0


def test_gate2c_evaluator_hardening_and_env_strip(tmp_path: Path) -> None:
    from src.evaluator import _run_worker_subprocess
    from src.sandbox_ast import strip_sensitive_env

    # MINOR-6: non-integer dtype rejected in compute_recall_at_k
    gt_i = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="integer dtype"):
        compute_recall_at_k(np.array([[0.9, 1.1, 2.2]], dtype=np.float32), gt_i, k=3)
    with pytest.raises(ValueError, match="integer dtype"):
        compute_recall_at_k(np.array([[True, False, True]]), gt_i, k=3)

    # MINOR-3: strip_sensitive_env removes secret keys while preserving benign vars
    cleaned = strip_sensitive_env(
        {
            "LLM_API_KEY": "sk-dummy",
            "MY_SECRET": "x",
            "OAUTH_ACCESS_TOKEN": "y",
            "DB_PASSWORD": "z",
            "NORMAL_VAR": "keep",
        }
    )
    assert cleaned == {"NORMAL_VAR": "keep"}

    # MINOR-4: corrupted result JSON produces structured ERROR dict instead of crash
    bad_dir = tmp_path / "corrupt_res"
    bad_dir.mkdir()
    (bad_dir / "serve_result.json").write_text("{truncated", encoding="utf-8")
    res = _run_worker_subprocess(
        "serve",
        {"engine_name": "exact"},
        work_dir=bad_dir,
        timeout_s=15.0,
    )
    assert res["ok"] is False
    assert res["status"] == "ERROR"


@pytest.mark.skipif(not BENCH_30K.is_dir(), reason="enron_30k frozen snapshot missing")
def test_bridge_worker_sq8_clears_scenario_c_70mb_parity(tmp_path: Path) -> None:
    from src.agent_loop import evaluate_generated_code

    sq8_code = (
        "import numpy as np\n"
        "import faiss\n"
        "def build_index(vectors):\n"
        "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
        "    dim = int(x.shape[1])\n"
        "    q = faiss.IndexFlatL2(dim)\n"
        "    idx = faiss.IndexIVFScalarQuantizer(q, dim, 128, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)\n"
        "    idx.train(x)\n"
        "    idx.add(x)\n"
        "    return idx\n"
        "def search_index(index, query_vectors, k):\n"
        "    index.nprobe = 16\n"
        "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
        "    _, ids = index.search(q, int(k))\n"
        "    return ids.astype(np.int64)\n"
    )
    res = evaluate_generated_code(
        sq8_code,
        BENCH_30K,
        r_target=0.85,
        m_limit=70.0,
        tmp_root=tmp_path,
    )
    assert res["ok"] is True, res
    assert res["loaded_raw_vectors"] is False
    assert res["loaded_gt"] is False
    assert res["base_wset_mb"] is not None and res["base_wset_mb"] < 55.0
    assert res["serving_peak_wset_mb"] <= 70.0
    assert res["feasible"] is True
