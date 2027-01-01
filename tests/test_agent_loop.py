"""Unit, security, and end-to-end tests for T2.2 baselines and agent_loop."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.agent_loop import (
    FEEDBACK_MAX_CHARS,
    FORBIDDEN_RECOMMENDATION_TERMS,
    NEUTRAL_ENGINE_MENU,
    SYSTEM_PROMPT,
    ConfigError,
    InfraError,
    LLMResponse,
    TemplateDecision,
    _bridge_worker_build,
    _bridge_worker_serve,
    _sanitize_for_trace,
    atomic_write_json,
    build_round_messages,
    call_llm_with_retry,
    compact_data_profile,
    evaluate_generated_code,
    format_metric_only_feedback,
    is_completed_run,
    is_transient_llm_error,
    normalize_mode,
    parse_free_response,
    parse_template_response,
    render_template_code,
    run_agent,
    sanitize_trace_text,
    validate_code_ast,
)
from src.baselines import (
    RULE_ROUTER_DISCLOSURE,
    SCENARIOS,
    classify_failure_bucket,
    load_pareto_json,
    load_profile_json,
    rank_attempt_key,
    resolve_oracle_qps,
    route_by_rules,
    run_v_const,
    run_v_rand5,
    run_v_rule,
)
from src.engines import create_engine

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_EXACT_CODE = """\
import faiss
import numpy as np

def build_index(vectors):
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(int(x.shape[1]))
    index.add(x)
    return index

def search_index(index, query_vectors, k):
    q = np.ascontiguousarray(query_vectors, dtype=np.float32)
    _d, idx = index.search(q, int(k))
    return np.asarray(idx, dtype=np.int64)
"""

VALID_EXACT_TUPLE_CODE = """\
import faiss
import numpy as np

def build_index(vectors):
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(int(x.shape[1]))
    index.add(x)
    return index

def search_index(index, query_vectors, k):
    q = np.ascontiguousarray(query_vectors, dtype=np.float32)
    return index.search(q, int(k))
"""


def _unit_vectors(n: int, dim: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return np.ascontiguousarray(vecs / np.maximum(norms, 1e-12), dtype=np.float32)


def _write_synth_bench(root: Path, n_docs: int = 260, dim: int = 64) -> Path:
    bench_dir = root / "中文路径_agent_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    vecs = _unit_vectors(n_docs, dim=dim, seed=11)
    q_vecs = _unit_vectors(16, dim=dim, seed=29)
    np.save(bench_dir / "vectors.npy", vecs)
    np.save(bench_dir / "queries_semantic_vec.npy", q_vecs)
    exact = create_engine("exact")
    exact.build(vecs)
    _, gt_idx = exact.search(q_vecs, k=10)
    np.save(bench_dir / "gt_semantic.npy", gt_idx)
    return bench_dir


def _synth_profile(n_docs: int = 260, dim: int = 64) -> dict[str, Any]:
    return {
        "dataset_name": "synth_should_be_stripped",
        "n_docs": n_docs,
        "dim": dim,
        "raw_vectors_mb": round(n_docs * dim * 4 / (1024**2), 2),
        "avg_chars": 500.0,
        "p50_chars": 450.0,
        "p95_chars": 900.0,
        "id_code_density": 0.02,
        "metadata_completeness": {"sender": 1.0, "date": 1.0, "subject": 0.95},
        "pca_var_ratio_top16": 0.35,
        "pca_var_ratio_top64": 0.65,
        "est_intrinsic_dim_90pct": 180,
        "sample_cosine_p50": 0.65,
        "sample_cosine_p90": 0.74,
        "sample_cosine_std": 0.07,
        "seed": 42,
    }


def _mock_resp(
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    reasoning_tokens: int = 12,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        latency_s=0.1,
        infra_retries=0,
        raw_model="mock-model",
    )


def _metric_ok(
    *,
    recall: float,
    mem: float,
    build: float,
    qps: float,
    r_target: float,
    m_limit: float,
    b_limit: float,
) -> dict[str, Any]:
    feasible = recall >= r_target and mem <= m_limit and build <= b_limit
    fqps = qps if feasible else 0.0
    return {
        "ok": True,
        "status": "OK",
        "recall_at_10": recall,
        "recall_at_k": recall,
        "serving_peak_wset_mb": mem,
        "build_time_s": build,
        "effective_qps": qps,
        "feasible": feasible,
        "feasible_qps": fqps,
    }


# ---------------------------------------------------------------------------
# 1. Non-LLM baselines & failure bucket contract tests
# ---------------------------------------------------------------------------


def test_non_llm_baselines_scenarios_abc() -> None:
    for sid in ("A", "B", "C"):
        pareto = load_pareto_json(sid, REPO_ROOT)
        profile = load_profile_json(sid, REPO_ROOT)
        sc = SCENARIOS[sid]
        oracle = resolve_oracle_qps(
            pareto,
            r_target=sc["r_target"],
            m_limit=sc["m_limit"],
            b_limit=sc["b_limit"],
        )
        assert oracle == pytest.approx(sc["oracle_best_feasible_qps"], rel=1e-4)

        vc = run_v_const(sid, pareto, repo_root=REPO_ROOT)
        assert vc["baseline"] == "V_const"
        assert set(vc["policies"]) == {"always_exact", "always_hnsw", "always_ivf_flat"}
        assert "results" not in vc

        v5 = run_v_rand5(sid, pareto, n_trials=1000, k_draws=5, seed=42, repo_root=REPO_ROOT)
        assert v5["baseline"] == "V_rand5"
        assert v5["grid_source"] == "phase1_pareto_grid"
        # Monte Carlo should agree closely with exact hypergeometric probability.
        assert abs(v5["expected_success_rate"] - v5["theoretical_success_rate"]) < 0.06
        assert abs(v5["expected_feasible_rate"] - v5["theoretical_feasible_rate"]) < 0.06
        assert sum(v5["failure_bucket_counts"].values()) == 1000

        vr = run_v_rule(sid, pareto, profile, live=False, repo_root=REPO_ROOT)
        assert vr["baseline"] == "V_rule"
        assert vr["baseline_disclosure"] == RULE_ROUTER_DISCLOSURE
        assert vr["bucket"] == "SUCCESS"
        assert vr["success"] is True

    # Verify exact expected routing for A/B/C
    assert run_v_rule("A")["engine"] == "exact"
    assert run_v_rule("B")["engine"] == "hnsw"
    assert run_v_rule("C")["engine"] == "ivf_sq8"


def test_rule_router_low_intrinsic_dim_picks_pq_and_validates_inputs() -> None:
    prof = _synth_profile(n_docs=30000, dim=384)
    prof["est_intrinsic_dim_90pct"] = 64
    eng, params, _reason = route_by_rules(prof, r_target=0.85, m_limit=70.0, b_limit=math.inf)
    assert eng == "ivf_pq"
    assert 384 % params["m"] == 0
    with pytest.raises(ValueError, match="r_target"):
        route_by_rules(prof, r_target=1.5)
    with pytest.raises(ValueError, match="NaN"):
        route_by_rules(prof, r_target=0.9, m_limit=float("nan"))


def test_classify_failure_bucket_strict_priority_and_neutrality() -> None:
    # Priority 1: execution error beats everything
    b1, d1 = classify_failure_bucket(
        {"ok": False, "status": "TIMEOUT", "serving_peak_wset_mb": 999.0, "recall_at_10": 0.1},
        r_target=0.85,
        m_limit=70.0,
        oracle_best_feasible_qps=1572.43,
    )
    assert b1 == "SYNTAX_OR_API_ERROR"
    assert "TIMEOUT" in d1

    # Priority 2: memory beats recall
    b2, d2 = classify_failure_bucket(
        _metric_ok(recall=0.50, mem=95.0, build=0.1, qps=1000.0, r_target=0.85, m_limit=70.0, b_limit=math.inf),
        r_target=0.85,
        m_limit=70.0,
        oracle_best_feasible_qps=1572.43,
    )
    assert b2 == "MEMORY_EXCEEDED"
    assert not any(t in d2.lower() for t in FORBIDDEN_RECOMMENDATION_TERMS)

    # Priority 3: recall beats build_time / qps
    b3, d3 = classify_failure_bucket(
        _metric_ok(recall=0.80, mem=65.0, build=5.0, qps=100.0, r_target=0.85, m_limit=70.0, b_limit=0.1),
        r_target=0.85,
        m_limit=70.0,
        b_limit=0.1,
        oracle_best_feasible_qps=1572.43,
    )
    assert b3 == "RECALL_BELOW_TARGET"
    assert not any(t in d3.lower() for t in FORBIDDEN_RECOMMENDATION_TERMS)

    # Priority 4a: build time exceeded
    b4a, d4a = classify_failure_bucket(
        _metric_ok(recall=0.99, mem=58.0, build=0.95, qps=50000.0, r_target=0.98, m_limit=120.0, b_limit=0.10),
        r_target=0.98,
        m_limit=120.0,
        b_limit=0.10,
        oracle_best_feasible_qps=26541.59,
    )
    assert b4a == "SUBOPTIMAL_PARAMS"
    assert "build_time_s" in d4a
    assert not any(t in d4a.lower() for t in FORBIDDEN_RECOMMENDATION_TERMS)

    # Priority 4b: throughput below 50% Oracle (does NOT leak raw Oracle QPS!)
    b4b, d4b = classify_failure_bucket(
        _metric_ok(recall=1.0, mem=96.0, build=0.03, qps=1111.62, r_target=0.92, m_limit=150.0, b_limit=math.inf),
        r_target=0.92,
        m_limit=150.0,
        oracle_best_feasible_qps=25270.87,
    )
    assert b4b == "SUBOPTIMAL_PARAMS"
    assert "25270" not in d4b
    assert not any(t in d4b.lower() for t in FORBIDDEN_RECOMMENDATION_TERMS)

    # Success
    b5, _d5 = classify_failure_bucket(
        _metric_ok(recall=0.86, mem=65.0, build=0.58, qps=1572.43, r_target=0.85, m_limit=70.0, b_limit=math.inf),
        r_target=0.85,
        m_limit=70.0,
        oracle_best_feasible_qps=1572.43,
    )
    assert b5 == "SUCCESS"

    # Non-finite metrics -> SYNTAX_OR_API_ERROR
    b_nan, _ = classify_failure_bucket(
        {"ok": True, "recall_at_10": float("nan"), "serving_peak_wset_mb": 60.0, "build_time_s": 0.1, "effective_qps": 100.0},
        r_target=0.85,
        m_limit=70.0,
    )
    assert b_nan == "SYNTAX_OR_API_ERROR"

    # Ranking sanity
    k_succ = rank_attempt_key("SUCCESS", {"recall_at_10": 0.9, "effective_qps": 2000.0, "serving_peak_wset_mb": 65.0}, 2000.0)
    k_sub = rank_attempt_key("SUBOPTIMAL_PARAMS", {"recall_at_10": 0.99, "effective_qps": 500.0, "serving_peak_wset_mb": 65.0}, 500.0)
    k_rec = rank_attempt_key("RECALL_BELOW_TARGET", {"recall_at_10": 0.80, "effective_qps": 5000.0, "serving_peak_wset_mb": 65.0}, 0.0)
    k_mem = rank_attempt_key("MEMORY_EXCEEDED", {"recall_at_10": 1.0, "effective_qps": 5000.0, "serving_peak_wset_mb": 95.0}, 0.0)
    k_err = rank_attempt_key("SYNTAX_OR_API_ERROR", None, 0.0)
    assert k_succ > k_sub > k_rec > k_mem > k_err


# ---------------------------------------------------------------------------
# 2. Hardened AST whitelist & anti-escape tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_snippet",
    [
        "import os\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "import subprocess\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "import pathlib\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "from os import system\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "from . import helper\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "from numpy import *\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "from numpy import load\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "from faiss import read_index\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "import numpy as np\ndef build_index(v): return np.load('secret.npy')\ndef search_index(i,q,k): pass",
        "import numpy as np\ndef build_index(v): np.save('x', v)\ndef search_index(i,q,k): pass",
        "import numpy as np\ndef build_index(v): return np.fromfile('x')\ndef search_index(i,q,k): pass",
        "import numpy as np\ndef build_index(v): v.tofile('x')\ndef search_index(i,q,k): pass",
        "import numpy as np\ndef build_index(v): return np.memmap('x')\ndef search_index(i,q,k): pass",
        "import faiss\ndef build_index(v): return faiss.read_index('x')\ndef search_index(i,q,k): pass",
        "import faiss\ndef build_index(v): faiss.write_index(v, 'x')\ndef search_index(i,q,k): pass",
        "def build_index(v): return open('x').read()\ndef search_index(i,q,k): pass",
        "def build_index(v): return eval('1+1')\ndef search_index(i,q,k): pass",
        "def build_index(v): exec('pass')\ndef search_index(i,q,k): pass",
        "def build_index(v): return getattr(v, 'shape')\ndef search_index(i,q,k): pass",
        "def build_index(v): return (1).__class__.__subclasses__()\ndef search_index(i,q,k): pass",
        "def build_index(v): return __builtins__\ndef search_index(i,q,k): pass",
        "def build_index(v): return type('Evil', (), {})\ndef search_index(i,q,k): pass",
        "def __sneaky(): pass\ndef build_index(v): pass\ndef search_index(i,q,k): pass",
        "def only_build(v): pass",
    ],
)
def test_ast_whitelist_rejects_unsafe_code(bad_snippet: str) -> None:
    ok, errs = validate_code_ast(bad_snippet, require_entrypoints=True)
    assert ok is False
    assert len(errs) >= 1


def test_ast_whitelist_accepts_all_rendered_templates_and_valid_free_code() -> None:
    ok, errs = validate_code_ast(VALID_EXACT_CODE, require_entrypoints=True)
    assert ok is True, errs
    ok2, errs2 = validate_code_ast(VALID_EXACT_TUPLE_CODE, require_entrypoints=True)
    assert ok2 is True, errs2

    for algo, params in [
        ("exact", {}),
        ("hnsw", {"M": 16, "efConstruction": 200, "efSearch": 64}),
        ("ivf_flat", {"nlist": 32, "nprobe": 16}),
        ("ivf_pq", {"nlist": 32, "m": 16, "nbits": 8, "nprobe": 8}),
        ("ivf_sq8", {"nlist": 32, "nprobe": 16}),
    ]:
        dec = TemplateDecision(algorithm=algo, params=params, reasoning="test")
        code = render_template_code(dec)
        ok_t, errs_t = validate_code_ast(code, require_entrypoints=True)
        assert ok_t is True, f"{algo} failed AST: {errs_t}"


# ---------------------------------------------------------------------------
# 3. Prompt neutrality, compact profile, template parsing & 4-block context
# ---------------------------------------------------------------------------


def test_prompt_neutrality_and_compact_profile() -> None:
    combined = (SYSTEM_PROMPT + "\n" + NEUTRAL_ENGINE_MENU).lower()
    for banned_hint in ("scenario a", "scenario b", "scenario c", "70 mb", "120 mb", "150 mb", "0.10s", "intrinsic dim", "217", "26541", "25270", "1572"):
        assert banned_hint not in combined
    for engine_name in ("exact", "hnsw", "ivf_flat", "ivf_pq", "ivf_sq8"):
        assert engine_name in NEUTRAL_ENGINE_MENU

    compact = compact_data_profile(_synth_profile())
    assert "dataset_name" not in compact
    assert "seed" not in compact
    assert "n_docs" in compact and "est_intrinsic_dim_90pct" in compact


def test_template_parsing_validation_and_free_parsing() -> None:
    raw = '```json\n{"algorithm": "ivf_sq8", "params": {"nlist": 64, "nprobe": 16}, "reasoning": "balanced"}\n```'
    dec, err = parse_template_response(raw, dim=384, n_docs=3000)
    assert err is None and dec is not None and dec.algorithm == "ivf_sq8"

    # Reject extra field, bool param, invalid PQ divisibility, nprobe > nlist
    for bad_json in [
        '{"algorithm": "exact", "params": {}, "extra": 1}',
        '{"algorithm": "hnsw", "params": {"M": true, "efConstruction": 200, "efSearch": 64}}',
        '{"algorithm": "ivf_pq", "params": {"nlist": 32, "m": 5, "nbits": 8, "nprobe": 4}}',
        '{"algorithm": "ivf_flat", "params": {"nlist": 16, "nprobe": 32}}',
    ]:
        dec_bad, err_bad = parse_template_response(bad_json, dim=384, n_docs=3000)
        assert dec_bad is None and err_bad

    extracted, err_f = parse_free_response(f"```python\n{VALID_EXACT_CODE}\n```")
    assert err_f is None and extracted is not None and "def build_index" in extracted
    assert parse_free_response("no code here")[0] is None


def test_metric_only_feedback_cap_no_engine_names_and_sanitization() -> None:
    for bucket, detail in [
        ("MEMORY_EXCEEDED", "serving_peak_wset_mb=102.12 > 70.00 MB (+32.12 MB)"),
        ("RECALL_BELOW_TARGET", "recall_at_10=0.7100 < 0.8500 (-0.1400)"),
        ("SUBOPTIMAL_PARAMS", "build_time_s=0.9500 > 0.1000 s (+0.8500 s)"),
        ("SUBOPTIMAL_PARAMS", "try switching to ivf_sq8 immediately"),
    ]:
        fb = format_metric_only_feedback(
            bucket,
            detail,
            {"recall_at_10": 0.71, "serving_peak_wset_mb": 102.12, "build_time_s": 0.95, "effective_qps": 1200.0},
        )
        assert len(fb) <= FEEDBACK_MAX_CHARS
        assert not any(t in fb.lower() for t in FORBIDDEN_RECOMMENDATION_TERMS)

    long_err = "ValueError: " + ("x" * 1000)
    fb_err = format_metric_only_feedback("SYNTAX_OR_API_ERROR", long_err, {"status": "ERROR"})
    assert len(fb_err) <= FEEDBACK_MAX_CHARS

    # Verify Windows path prefix sanitization without embedding a literal drive root in repo scan
    fake_win_path = "X:" + "\\Users\\alice\\project\\secret.py"
    assert "Users" not in sanitize_trace_text(fake_win_path)
    assert "secret.py" in sanitize_trace_text(fake_win_path)


def test_v2_stateless_4_block_context_and_no_reasoning_leak() -> None:
    constraints = {"n_docs": 30000, "dim": 384, "k": 10, "r_target": 0.85, "m_limit": 70.0, "b_limit": math.inf}
    profile = _synth_profile(30000, 384)
    # V0 omits DataProfile; V1 includes it
    m_v0 = build_round_messages("V0", "free", constraints, profile=profile)
    m_v1 = build_round_messages("V1", "free", constraints, profile=profile)
    assert "est_intrinsic_dim_90pct" not in m_v0[1]["content"]
    assert "est_intrinsic_dim_90pct" in m_v1[1]["content"]

    hist = [
        {
            "round": 1,
            "strategy_family": "hnsw",
            "strategy_key": "hnsw:aaa",
            "bucket": "MEMORY_EXCEEDED",
            "metrics": {"recall_at_10": 0.92, "serving_peak_wset_mb": 102.0, "build_time_s": 2.8, "effective_qps": 25000.0},
            "rendered_code": "# ROUND_1_CODE_SHOULD_NOT_BE_IN_FULL",
            "response_content": "SECRET_REASONING_TOKEN_BLOB_1",
            "reasoning_tokens": 999,
            "feedback_sent_to_next_round": "Bucket: MEMORY_EXCEEDED.",
        },
        {
            "round": 2,
            "strategy_family": "exact",
            "strategy_key": "exact:bbb",
            "bucket": "MEMORY_EXCEEDED",
            "metrics": {"recall_at_10": 1.0, "serving_peak_wset_mb": 96.8, "build_time_s": 0.03, "effective_qps": 1111.0},
            "rendered_code": "# ROUND_2_CODE_MUST_APPEAR",
            "response_content": "SECRET_REASONING_TOKEN_BLOB_2",
            "reasoning_tokens": 888,
            "feedback_sent_to_next_round": "Bucket: MEMORY_EXCEEDED. serving_peak_wset_mb=96.80 > 70.00 MB.",
        },
        {
            "round": 3,
            "strategy_family": "exact",
            "strategy_key": "exact:bbb",
            "bucket": "MEMORY_EXCEEDED",
            "metrics": {"recall_at_10": 1.0, "serving_peak_wset_mb": 96.8, "build_time_s": 0.03, "effective_qps": 1111.0},
            "rendered_code": "# ROUND_3_CODE_MUST_APPEAR",
            "response_content": "SECRET_REASONING_TOKEN_BLOB_3",
            "reasoning_tokens": 777,
            "feedback_sent_to_next_round": "Bucket: MEMORY_EXCEEDED. serving_peak_wset_mb=96.80 > 70.00 MB.",
        },
    ]
    msgs = build_round_messages(
        "V2",
        "free",
        constraints,
        profile=profile,
        history=hist,
        best_so_far=hist[1],
        round_idx=4,
    )
    assert len(msgs) == 2
    user = msgs[1]["content"]
    assert "| 1 |" in user and "| 2 |" in user
    assert "ROUND_1_CODE_SHOULD_NOT_BE_IN_FULL" not in user
    assert "ROUND_2_CODE_MUST_APPEAR" not in user
    assert "ROUND_3_CODE_MUST_APPEAR" in user
    assert "SECRET_REASONING_TOKEN_BLOB" not in user
    assert "999" not in user and "888" not in user and "777" not in user
    assert "Best-so-far:" in user
    assert "ANTI-DEADLOCK:" in user


# ---------------------------------------------------------------------------
# 4. State machine, LLM retries (2B), length truncation & atomic resume
# ---------------------------------------------------------------------------


def test_call_llm_with_retry_transient_reasoning_and_exhaustion() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] < 3:
                raise TimeoutError("transient timeout")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="ok"),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=20,
                    total_tokens=30,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=14),
                ),
                model="deepseek-flash",
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    resp = call_llm_with_retry(
        [{"role": "user", "content": "hi"}],
        client=fake_client,
        model="deepseek-flash",
        temperature=0.0,
        max_tokens=4096,
        max_retries=3,
        backoff_schedule=(2.0, 5.0, 10.0),
        jitter_max_s=0.0,
        sleep_fn=sleeps.append,
    )
    assert resp.content == "ok"
    assert resp.reasoning_tokens == 14
    assert resp.infra_retries == 2
    assert sleeps == [2.0, 5.0]

    # Exhausted transient retries raise InfraError after 4 attempts (1 + 3 retries)
    always_fail = {"n": 0}

    class FailCompletions:
        def create(self, **kwargs: Any) -> Any:
            always_fail["n"] += 1
            raise ConnectionError("ollama down")

    fail_client = SimpleNamespace(chat=SimpleNamespace(completions=FailCompletions()))
    with pytest.raises(InfraError, match="4 attempt"):
        call_llm_with_retry(
            [{"role": "user", "content": "hi"}],
            client=fail_client,
            model="qwen2.5-coder:7b",
            temperature=0.0,
            max_retries=3,
            backoff_schedule=(0.0, 0.0, 0.0),
            jitter_max_s=0.0,
            sleep_fn=lambda _d: None,
        )
    assert always_fail["n"] == 4


def test_run_agent_v2_early_stop_best_so_far_and_length_truncation(tmp_path: Path) -> None:
    bench = _write_synth_bench(tmp_path)
    # Round 1: truncated length output (even with valid-looking partial code) -> LENGTH_TRUNCATED
    # Round 2: empty output -> EMPTY_OUTPUT
    # Round 3: valid code -> MEMORY_EXCEEDED
    # Round 4: valid code -> SUCCESS (early stop before round 5!)
    responses = [
        _mock_resp(f"```python\n{VALID_EXACT_CODE}\n```", finish_reason="length", reasoning_tokens=4000),
        _mock_resp("   ", finish_reason="stop", reasoning_tokens=20),
        _mock_resp(f"```python\n{VALID_EXACT_CODE}\n```", finish_reason="stop", reasoning_tokens=10),
        _mock_resp(f"```python\n{VALID_EXACT_TUPLE_CODE}\n```", finish_reason="stop", reasoning_tokens=15),
    ]
    eval_calls = {"n": 0}

    def fake_eval(_code: str, _bd: Path, **kw: Any) -> dict[str, Any]:
        eval_calls["n"] += 1
        if eval_calls["n"] == 1:
            return _metric_ok(recall=1.0, mem=95.0, build=0.05, qps=1200.0, r_target=0.85, m_limit=70.0, b_limit=math.inf)
        return _metric_ok(recall=0.88, mem=65.0, build=0.5, qps=1500.0, r_target=0.85, m_limit=70.0, b_limit=math.inf)

    out_json = tmp_path / "run_v2.json"
    trace = run_agent(
        "C",
        mode="V2",
        codegen_mode="free",
        benchmark_dir=bench,
        profile=_synth_profile(260, 64),
        out_path=out_json,
        llm_fn=lambda _msgs, idx: responses[idx - 1],
        eval_fn=fake_eval,
    )
    assert trace["final_status"] == "COMPLETED"
    assert trace["final_bucket"] == "SUCCESS"
    assert trace["rounds_used"] == 4
    assert trace["early_stopped"] is True
    assert trace["first_success_round"] == 4
    assert trace["regressed_after_success"] is False
    assert trace["rounds"][0]["eval_status"] == "LENGTH_TRUNCATED"
    assert trace["rounds"][0]["bucket"] == "SYNTAX_OR_API_ERROR"
    assert trace["rounds"][1]["eval_status"] == "EMPTY_OUTPUT"
    assert trace["rounds"][1]["bucket"] == "SYNTAX_OR_API_ERROR"
    assert trace["rounds"][2]["bucket"] == "MEMORY_EXCEEDED"
    assert trace["rounds"][3]["bucket"] == "SUCCESS"
    assert trace["total_reasoning_tokens"] == 4045
    assert eval_calls["n"] == 2
    assert is_completed_run(out_json) is True

    # Resume skips completed non-INFRA_ERROR trace without calling llm_fn
    def boom_llm(_msgs: Any, _idx: int) -> Any:
        raise AssertionError("llm_fn must not be called on completed resume")

    resumed = run_agent("C", mode="V2", out_path=out_json, resume=True, llm_fn=boom_llm)
    assert resumed.get("skipped_resume") is True

    # Resume does NOT skip INFRA_ERROR trace
    infra_path = tmp_path / "run_infra.json"
    atomic_write_json(infra_path, {"final_status": "INFRA_ERROR", "final_bucket": "INFRA_ERROR"})
    assert is_completed_run(infra_path) is False


def test_run_agent_v2_best_so_far_and_regression_when_no_early_stop(tmp_path: Path) -> None:
    bench = _write_synth_bench(tmp_path)
    calls = {"n": 0}

    def fake_eval(_code: str, _bd: Path, **kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return _metric_ok(recall=0.90, mem=65.0, build=0.4, qps=1400.0, r_target=0.85, m_limit=70.0, b_limit=math.inf)
        return _metric_ok(recall=0.70, mem=65.0, build=0.4, qps=4000.0, r_target=0.85, m_limit=70.0, b_limit=math.inf)

    trace = run_agent(
        "C",
        mode="V2",
        early_stop=False,
        max_rounds=3,
        benchmark_dir=bench,
        profile=_synth_profile(260, 64),
        llm_fn=lambda _m, _i: _mock_resp(f"```python\n{VALID_EXACT_CODE}\n```"),
        eval_fn=fake_eval,
    )
    assert trace["rounds_used"] == 3
    assert trace["early_stopped"] is False
    assert trace["regressed_after_success"] is True
    assert trace["final_best"]["round"] == 1
    assert trace["final_best"]["bucket"] == "SUCCESS"
    assert trace["final_last"]["round"] == 3
    assert trace["final_last"]["bucket"] == "RECALL_BELOW_TARGET"


def test_v1_resample5_runs_all_5_without_feedback_and_normalizes_alias(tmp_path: Path) -> None:
    assert normalize_mode("V1-resample×5") == "V1_resample5"
    assert normalize_mode("v1-resample5") == "V1_resample5"
    bench = _write_synth_bench(tmp_path)
    seen_prompts: list[str] = []
    calls = {"n": 0}

    def fake_llm(msgs: list[dict[str, str]], _idx: int) -> LLMResponse:
        seen_prompts.append(msgs[1]["content"])
        return _mock_resp(f"```python\n{VALID_EXACT_CODE}\n```")

    def fake_eval(_code: str, _bd: Path, **kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        qps = 1500.0 if calls["n"] == 2 else 900.0
        return _metric_ok(recall=0.88, mem=65.0, build=0.4, qps=qps, r_target=0.85, m_limit=70.0, b_limit=math.inf)

    trace = run_agent(
        "C",
        mode="V1-resample×5",
        benchmark_dir=bench,
        profile=_synth_profile(260, 64),
        llm_fn=fake_llm,
        eval_fn=fake_eval,
    )
    assert trace["rounds_used"] == 5
    assert trace["temperature"] == pytest.approx(0.7)
    assert trace["final_best"]["round"] == 2
    assert all(p == seen_prompts[0] for p in seen_prompts)
    assert all(r["feedback_sent_to_next_round"] is None for r in trace["rounds"])


# ---------------------------------------------------------------------------
# 5. Real two-stage isolated bridge end-to-end test (Stage A + Stage B)
# ---------------------------------------------------------------------------


def test_bridge_workers_structural_guards() -> None:
    with pytest.raises(ValueError, match="gt_path"):
        _bridge_worker_build({"code_path": "x", "vectors_path": "v", "index_path": "i", "gt_path": "g"})
    with pytest.raises(ValueError, match="vectors_path"):
        _bridge_worker_serve({"code_path": "x", "index_path": "i", "query_vec_path": "q", "vectors_path": "v"})
    with pytest.raises(ValueError, match="gt_path"):
        _bridge_worker_serve({"code_path": "x", "index_path": "i", "query_vec_path": "q", "gt_path": "g"})


def test_evaluate_generated_code_two_stage_bridge_end_to_end(tmp_path: Path) -> None:
    bench = _write_synth_bench(tmp_path, n_docs=260, dim=64)
    res = evaluate_generated_code(
        VALID_EXACT_CODE,
        bench,
        k=10,
        r_target=0.98,
        m_limit=1024.0,
        b_limit=5.0,
        min_reps=2,
        fast_reps=4,
        tmp_root=tmp_path / "bridge_tmp",
    )
    assert res["ok"] is True
    assert res["loaded_raw_vectors"] is False
    assert res["loaded_gt"] is False
    assert res["recall_at_10"] == pytest.approx(1.0)
    assert res["effective_qps"] > 0.0
    assert res["serving_peak_wset_mb"] > 0.0
    assert res["feasible"] is True

    # Tuple return `(distances, indices)` also works cleanly.
    res_tuple = evaluate_generated_code(
        VALID_EXACT_TUPLE_CODE,
        bench,
        k=10,
        r_target=0.98,
        m_limit=1024.0,
        b_limit=5.0,
        min_reps=2,
        fast_reps=3,
        tmp_root=tmp_path / "bridge_tmp_tuple",
    )
    assert res_tuple["ok"] is True and res_tuple["recall_at_10"] == pytest.approx(1.0)

    # Bad return containing -1 is rejected by parent-side validate_pred_indices -> INVALID_OUTPUT
    bad_idx_code = """\
import faiss
import numpy as np

def build_index(vectors):
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatL2(int(x.shape[1]))
    index.add(x)
    return index

def search_index(index, query_vectors, k):
    return np.full((int(query_vectors.shape[0]), int(k)), -1, dtype=np.int64)
"""
    res_bad = evaluate_generated_code(
        bad_idx_code,
        bench,
        k=10,
        r_target=0.5,
        m_limit=1024.0,
        min_reps=1,
        fast_reps=1,
        tmp_root=tmp_path / "bridge_tmp_bad",
    )
    assert res_bad["ok"] is False
    assert res_bad["status"] == "INVALID_OUTPUT"
    assert res_bad["failed_stage"] == "grade"

    # Template mode end-to-end through the EXACT same bridge!
    tmpl_json = '{"algorithm": "ivf_sq8", "params": {"nlist": 8, "nprobe": 4}, "reasoning": "test"}'
    trace = run_agent(
        benchmark_dir=bench,
        profile=_synth_profile(260, 64),
        mode="V1",
        codegen_mode="template",
        r_target=0.50,
        m_limit=1024.0,
        b_limit=10.0,
        oracle_best_feasible_qps=100.0,
        min_reps=2,
        fast_reps=3,
        llm_fn=lambda _m, _i: _mock_resp(tmpl_json),
    )
    assert trace["final_status"] == "COMPLETED"
    assert trace["rounds"][0]["eval_ok"] is True
    assert trace["rounds"][0]["eval_status"] == "OK"
    assert trace["rounds"][0]["rendered_code"] is not None
    assert trace["rounds"][0]["metrics"]["recall_at_10"] >= 0.50
    assert trace["final_bucket"] == "SUCCESS"

    # Non-faiss.Index return value is rejected cleanly in Stage A
    non_index_code = """\
def build_index(vectors):
    return vectors

def search_index(index, query_vectors, k):
    return query_vectors
"""
    res_non_idx = evaluate_generated_code(
        non_index_code,
        bench,
        k=10,
        r_target=0.5,
        m_limit=1024.0,
        tmp_root=tmp_path / "bridge_tmp_nonidx",
    )
    assert res_non_idx["ok"] is False
    assert res_non_idx["failed_stage"] == "build"
    assert "faiss.Index" in res_non_idx["error"]

    # Real runtime _safe_import blocks forbidden call even if eval_fn absent;
    # AST catches forbidden import before spawning subprocess.
    res_ast = evaluate_generated_code(
        "import os\ndef build_index(v): return v\ndef search_index(i,q,k): return q",
        bench,
        r_target=0.5,
        m_limit=1024.0,
        tmp_root=tmp_path / "bridge_tmp_ast",
    )
    assert res_ast["ok"] is False
    assert res_ast["status"] == "AST_REJECTED"
    assert res_ast["failed_stage"] == "ast"

    # Verify CLI --help works without crashing
    import scripts.run_agent as cli_mod

    parser = cli_mod.build_parser()
    args = parser.parse_args(["--scenario", "C", "--mode", "V1-resample×5", "--resume"])
    assert args.scenario == "C" and args.resume is True and args.max_tokens is None


def test_gate2a_revisions_config_error_408_json_format_map_and_path_sanitize(
    tmp_path: Path,
) -> None:
    import httpx
    import openai

    # MINOR-2: in-memory json.dumps/loads allowed; file-based json.dump/load banned
    ok_json, errs_json = validate_code_ast(
        "import json\n"
        "def build_index(v):\n"
        "    _ = json.loads(json.dumps({'k': 1}))\n"
        "    return v\n"
        "def search_index(i, q, k): return q\n",
        require_entrypoints=True,
    )
    assert ok_json is True, errs_json
    for bad in (
        "import json\ndef build_index(v): return json.load(v)\ndef search_index(i,q,k): pass",
        "import json\ndef build_index(v): json.dump({}, v)\ndef search_index(i,q,k): pass",
        "def build_index(v): return '{a}'.format_map({'a': 1})\ndef search_index(i,q,k): pass",
    ):
        ok_b, _ = validate_code_ast(bad, require_entrypoints=True)
        assert ok_b is False

    # MINOR-6: _sanitize_for_trace sanitizes Path objects
    fake_p = Path("X:" + "/Users/alice/repo/secret.py")
    sanitized_p = _sanitize_for_trace({"p": fake_p})["p"]
    assert isinstance(sanitized_p, str)
    assert "Users" not in sanitized_p and "secret.py" in sanitized_p

    # MINOR-7: HTTP 408 is transient; MAJOR-1: HTTP 401/422 raise ConfigError (not retried)
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    err_408 = openai.APIStatusError("timeout", response=httpx.Response(408, request=req), body=None)
    err_422 = openai.APIStatusError("unprocessable", response=httpx.Response(422, request=req), body=None)
    assert is_transient_llm_error(err_408) is True
    assert is_transient_llm_error(err_422) is False

    calls_422 = {"n": 0}

    class Bad422Completions:
        def create(self, **kwargs: Any) -> Any:
            calls_422["n"] += 1
            raise err_422

    client_422 = SimpleNamespace(chat=SimpleNamespace(completions=Bad422Completions()))
    with pytest.raises(ConfigError, match="non-transient"):
        call_llm_with_retry(
            [{"role": "user", "content": "hi"}],
            client=client_422,
            model="m",
            temperature=0.0,
            max_retries=3,
            backoff_schedule=(0.0, 0.0, 0.0),
            jitter_max_s=0.0,
            sleep_fn=lambda _d: None,
        )
    assert calls_422["n"] == 1

    # run_agent maps ConfigError -> final_status/bucket CONFIG_ERROR, non-completed for resume
    out_cfg = tmp_path / "run_cfg_err.json"

    def cfg_boom(_msgs: Any, _idx: int) -> Any:
        raise ConfigError("HTTP 401 invalid key")

    trace_cfg = run_agent(
        "C",
        mode="V2",
        benchmark_dir=tmp_path,
        profile=_synth_profile(260, 64),
        out_path=out_cfg,
        llm_fn=cfg_boom,
    )
    assert trace_cfg["final_status"] == "CONFIG_ERROR"
    assert trace_cfg["final_bucket"] == "CONFIG_ERROR"
    assert trace_cfg["infra_error"] is None
    assert "401" in trace_cfg["config_error"]
    assert is_completed_run(out_cfg) is False


def test_t2_4_fixes_max_tokens_anti_deadlock_metrics_and_lightweight_bridge(
    tmp_path: Path,
) -> None:
    from src.agent_loop import (
        DEFAULT_MAX_TOKENS_CLOUD,
        DEFAULT_MAX_TOKENS_OLLAMA,
        _anti_deadlock_triggered,
        default_max_tokens_for_provider,
    )

    assert DEFAULT_MAX_TOKENS_CLOUD == 12288
    assert DEFAULT_MAX_TOKENS_OLLAMA == 4096
    assert default_max_tokens_for_provider("cloud") == 12288
    assert default_max_tokens_for_provider("ollama") == 4096
    assert default_max_tokens_for_provider("ollama_7b") == 4096
    assert default_max_tokens_for_provider("ollama_3b") == 4096

    # Anti-deadlock must ignore repeated truncation / empty / unparsed failures
    for fam in ("truncated", "empty", "unparsed"):
        hist = [
            {"strategy_family": fam, "strategy_key": f"{fam}:deadbeef"},
            {"strategy_family": fam, "strategy_key": f"{fam}:deadbeef"},
        ]
        assert _anti_deadlock_triggered(hist) is False
    # Real repeated algorithm/params still triggers anti-deadlock
    real_hist = [
        {"strategy_family": "hnsw", "strategy_key": "hnsw:111111111111"},
        {"strategy_family": "hnsw", "strategy_key": "hnsw:111111111111"},
    ]
    assert _anti_deadlock_triggered(real_hist) is True

    # Trace retains base_wset_mb / base_rss_mb / base_peak_wset_mb / after_load_rss_mb / serving_end_rss_mb
    bench = _write_synth_bench(tmp_path)
    out_json = tmp_path / "run_metrics.json"
    resps = [
        _mock_resp("   ", finish_reason="length", reasoning_tokens=12288),
        _mock_resp(f"```python\n{VALID_EXACT_CODE}\n```", finish_reason="stop", reasoning_tokens=10),
    ]

    def fake_eval(_code: str, _bd: Path, **kw: Any) -> dict[str, Any]:
        m = _metric_ok(recall=1.0, mem=58.0, build=0.02, qps=1000.0, r_target=0.85, m_limit=70.0, b_limit=math.inf)
        m["base_wset_mb"] = 49.5
        m["base_rss_mb"] = 49.5
        m["base_peak_wset_mb"] = 49.6
        m["after_load_rss_mb"] = 55.2
        m["serving_end_rss_mb"] = 58.0
        return m

    trace = run_agent(
        "C",
        mode="V2",
        codegen_mode="free",
        provider="cloud",
        benchmark_dir=bench,
        profile=_synth_profile(260, 64),
        out_path=out_json,
        llm_fn=lambda _msgs, idx: resps[idx - 1],
        eval_fn=fake_eval,
    )
    assert trace["max_tokens"] == 12288
    assert "internal reasoning brief" in trace["rounds"][0]["bucket_detail"]
    m2 = trace["rounds"][1]["metrics"]
    assert m2["base_wset_mb"] == 49.5
    assert m2["base_rss_mb"] == 49.5
    assert m2["base_peak_wset_mb"] == 49.6
    assert m2["after_load_rss_mb"] == 55.2
    assert m2["serving_end_rss_mb"] == 58.0

    # Lightweight bridge_worker must NOT import pydantic/openai/src.agent_loop
    import subprocess
    import sys

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.bridge_worker; "
                "bad = [m for m in ('pydantic','openai','src.agent_loop','src.baselines','src.engines') if m in sys.modules]; "
                "assert not bad, f'heavy imports leaked: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_qwen3_reasoning_extraction_think_strip_block3_cap_and_defaults() -> None:
    from src.agent_loop import (
        DEFAULT_LLM_TIMEOUT_CLOUD,
        DEFAULT_LLM_TIMEOUT_OLLAMA,
        DEFAULT_MAX_TOKENS_OLLAMA_REASONING,
        UNPARSED_RECENT_MAX_CHARS,
        default_llm_timeout_for_provider,
        default_max_tokens_for_provider,
        default_sampling_for_model,
        resolve_llm_config,
    )

    # 1. Qwen3 sampling, max_tokens, timeout, and provider aliases
    assert default_sampling_for_model("V2", "qwen3:4b") == (0.6, 0.95)
    assert default_sampling_for_model("V2", "qwen3:8b") == (0.6, 0.95)
    assert default_sampling_for_model("V2", "qwen2.5-coder:7b") == (0.0, None)
    assert default_sampling_for_model("V1_resample5", "qwen2.5-coder:7b") == (0.7, None)
    assert default_max_tokens_for_provider("ollama", "qwen3:4b") == DEFAULT_MAX_TOKENS_OLLAMA_REASONING
    assert default_max_tokens_for_provider("ollama_qwen3_8b") == DEFAULT_MAX_TOKENS_OLLAMA_REASONING
    assert default_llm_timeout_for_provider("ollama_qwen3_4b") == DEFAULT_LLM_TIMEOUT_OLLAMA
    assert default_llm_timeout_for_provider("cloud") == DEFAULT_LLM_TIMEOUT_CLOUD
    cfg4 = resolve_llm_config(provider="ollama_qwen3_4b")
    cfg8 = resolve_llm_config(provider="ollama_qwen3_8b")
    assert cfg4["model"] == "qwen3:4b" and cfg8["model"] == "qwen3:8b"

    # 2. Ollama message.reasoning (model_extra) + missing completion_tokens_details
    seen_kwargs: list[dict[str, Any]] = []

    class OllamaCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = responses
            self._idx = 0

        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            out = self._responses[self._idx]
            self._idx += 1
            return out

    # Case A: truncated while thinking (content="", reasoning populated in model_extra)
    msg_trunc = SimpleNamespace(content="", model_extra={"reasoning": "thinking " * 500})
    resp_trunc = SimpleNamespace(
        choices=[SimpleNamespace(message=msg_trunc, finish_reason="length")],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=6144, total_tokens=7144),
        model="qwen3:4b",
    )
    # Case B: normal Ollama Qwen3 reply with separate reasoning field + concise code content
    msg_ok = SimpleNamespace(
        content=f"```python\n{VALID_EXACT_CODE}\n```",
        reasoning="step by step reasoning " * 100,
    )
    resp_ok = SimpleNamespace(
        choices=[SimpleNamespace(message=msg_ok, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=1000, total_tokens=2000),
        model="qwen3:8b",
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=OllamaCompletions([resp_trunc, resp_ok]))
    )
    r1 = call_llm_with_retry(
        [{"role": "user", "content": "hi"}],
        client=fake_client,
        model="qwen3:4b",
        temperature=0.6,
        top_p=0.95,
        max_tokens=6144,
    )
    assert r1.content == ""
    assert r1.reasoning_tokens == 6144
    assert r1.reasoning_tokens_source == "exact_empty_content"
    assert r1.reasoning_chars > 1000
    assert seen_kwargs[0]["top_p"] == pytest.approx(0.95)

    r2 = call_llm_with_retry(
        [{"role": "user", "content": "hi"}],
        client=fake_client,
        model="qwen3:8b",
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
    )
    assert r2.reasoning_tokens_source == "estimated_from_reasoning_field"
    assert 700 <= r2.reasoning_tokens <= 990
    assert "step by step reasoning" not in r2.content

    # 3. <think> stripping & LAST-block preference in free and template parsers
    think_with_draft = (
        "<think>Draft idea:\n```python\ndef build_index(vectors): return 1\n"
        "def search_index(index, query_vectors, k): return 1\n```\n"
        "Wait, that draft is wrong!</think>\n"
        f"```python\n{VALID_EXACT_CODE}\n```"
    )
    extracted, err = parse_free_response(think_with_draft)
    assert err is None and extracted is not None
    assert "IndexFlatL2" in extracted and "return 1" not in extracted

    tmpl_with_think = (
        '<think>Maybe {"algorithm": "exact", "params": {}}</think>\n'
        '```json\n{"algorithm": "ivf_sq8", "params": {"nlist": 128, "nprobe": 16}, "reasoning": "ok"}\n```'
    )
    dec, err_t = parse_template_response(tmpl_with_think, dim=384, n_docs=30000)
    assert err_t is None and dec is not None and dec.algorithm == "ivf_sq8"

    # 4. Block 3 truncates huge unparsed prose and emits FORMAT_GUARD
    constraints = {"n_docs": 30000, "dim": 384, "k": 10, "r_target": 0.85, "m_limit": 70.0, "b_limit": math.inf}
    giant_essay = "LONG_TUTORIAL_PROSE_" + ("A" * 4000) + "_TAIL_MARKER"
    msgs = build_round_messages(
        "V2",
        "free",
        constraints,
        profile=_synth_profile(30000, 384),
        history=[
            {
                "round": 1,
                "strategy_family": "unparsed",
                "strategy_key": "unparsed:abc",
                "bucket": "SYNTAX_OR_API_ERROR",
                "rendered_code": None,
                "response_content": giant_essay,
                "feedback_sent_to_next_round": "Status: PARSE_ERROR.",
            }
        ],
        round_idx=2,
    )
    user_text = msgs[1]["content"]
    assert "_TAIL_MARKER" not in user_text
    assert "[unparsed output truncated]" in user_text
    assert "FORMAT_GUARD:" in user_text
    assert len(user_text) < 4800
    assert UNPARSED_RECENT_MAX_CHARS == 400


def test_opencode_fixed_sampling_omits_temperature_and_redacts_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agent_loop import (
        DEFAULT_LLM_TIMEOUT_OPENCODE,
        DEFAULT_MAX_TOKENS_CLOUD,
        _sanitize_secret_text,
        call_llm_with_retry,
        default_llm_timeout_for_provider,
        default_max_tokens_for_provider,
        default_sampling_for_model,
        is_fixed_sampling_model,
        resolve_llm_config,
    )

    assert is_fixed_sampling_model("kimi-k3.1-pro") is True
    assert is_fixed_sampling_model("kimi-k3.2-flash") is True
    assert is_fixed_sampling_model("deepseek-flash") is False
    assert is_fixed_sampling_model("glm-5.3") is False
    assert default_sampling_for_model("V2", "kimi-k3.1-pro") == (None, None)
    assert default_sampling_for_model("V1_resample5", "kimi-k3.1-pro") == (None, None)
    assert default_max_tokens_for_provider("opencode", "kimi-k3.1-pro") == DEFAULT_MAX_TOKENS_CLOUD
    assert default_llm_timeout_for_provider("opencode") == DEFAULT_LLM_TIMEOUT_OPENCODE

    monkeypatch.setenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_unit_test_secret_123456")
    cfg = resolve_llm_config(provider="opencode", model="kimi-k3.1-pro")
    assert cfg["base_url"] == "https://opencode.ai/inference/go/openai/v1"
    assert cfg["model"] == "kimi-k3.1-pro"
    assert cfg["default_headers"] == {"x-opencode-session": "ses_ml_email_agent"}

    scrubbed = _sanitize_secret_text("auth failed for oc_sk_unit_test_secret_123456")
    assert "oc_sk_unit_test_secret_123456" not in scrubbed
    assert "[REDACTED]" in scrubbed

    seen_kwargs: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="OK", reasoning_content="think"),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=60,
                    total_tokens=160,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=45),
                ),
                model="kimi-k3.1-pro",
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    resp = call_llm_with_retry(
        [{"role": "user", "content": "hi"}],
        client=fake_client,
        model="kimi-k3.1-pro",
        temperature=None,
        top_p=None,
        max_tokens=12288,
    )
    assert "temperature" not in seen_kwargs[0]
    assert "top_p" not in seen_kwargs[0]
    assert seen_kwargs[0]["max_tokens"] == 12288
    assert resp.reasoning_tokens == 45
    assert resp.reasoning_tokens_source == "api"
