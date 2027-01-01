"""Contract tests for T2.3 ``src.reporter``.

All traces, emails, and documents below are synthetic mocks; output artifacts
are written only into pytest ``tmp_path`` directories. No raw workspace data is
inspected or copied into reports.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.reporter import (
    EXCLUDED_TERMINAL_STATUSES,
    FAILURE_ONLY_BUCKETS,
    OUTCOME_BUCKETS,
    Z_95,
    aggregate_experiment_runs,
    export_report_bundle,
    is_excluded_run,
    load_run_traces,
    pass_at_k,
    pass_pow_k,
    plot_pca_scatter,
    plot_timeline_distribution,
    redact_sender,
    render_topk_table_markdown,
    truncate_text,
    wilson_ci,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = REPO_ROOT / "outputs" / "baselines"
MOCK_MODEL = "mock-llm-7b"

_BUCKET_SEVERITY = {
    "SUCCESS": 4,
    "SUBOPTIMAL_PARAMS": 3,
    "RECALL_BELOW_TARGET": 2,
    "MEMORY_EXCEEDED": 1,
    "SYNTAX_OR_API_ERROR": 0,
}

_FAILURE_KEYS = {
    "SYNTAX_OR_API_ERROR",
    "MEMORY_EXCEEDED",
    "RECALL_BELOW_TARGET",
    "SUBOPTIMAL_PARAMS",
}


# ---------------------------------------------------------------------------
# Synthetic trace builders (mirror src.agent_loop.run_agent payload shape)
# ---------------------------------------------------------------------------
def _metrics_for(bucket: str) -> dict[str, float] | None:
    if bucket == "SYNTAX_OR_API_ERROR":
        return None
    table = {
        "SUCCESS": {
            "recall_at_10": 0.99,
            "serving_peak_wset_mb": 60.0,
            "build_time_s": 0.05,
            "effective_qps": 1500.0,
        },
        "SUBOPTIMAL_PARAMS": {
            "recall_at_10": 0.99,
            "serving_peak_wset_mb": 60.0,
            "build_time_s": 0.20,
            "effective_qps": 100.0,
        },
        "RECALL_BELOW_TARGET": {
            "recall_at_10": 0.50,
            "serving_peak_wset_mb": 60.0,
            "build_time_s": 0.10,
            "effective_qps": 2000.0,
        },
        "MEMORY_EXCEEDED": {
            "recall_at_10": 1.0,
            "serving_peak_wset_mb": 95.0,
            "build_time_s": 0.10,
            "effective_qps": 2000.0,
        },
    }
    return dict(table.get(bucket, table["SUCCESS"]))


def _round(
    round_num: int,
    bucket: str,
    feasible_qps: float = 0.0,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 100,
    reasoning_tokens: int = 20,
    total_tokens: int | None = None,
    infra_retries: int = 0,
    eval_status: str | None = None,
    bucket_detail: str = "",
    response_content: str = "MOCK_RESPONSE",
) -> dict[str, Any]:
    total = (
        prompt_tokens + completion_tokens
        if total_tokens is None
        else int(total_tokens)
    )
    return {
        "round": int(round_num),
        "prompt_chars": 400,
        "history_ledger_rows": max(0, int(round_num) - 1),
        "anti_deadlock_triggered": False,
        "strategy_family": "ivf_flat",
        "strategy_key": "ivf_flat:nlist=64,nprobe=16",
        "response_content": response_content,
        "reasoning_tokens": int(reasoning_tokens),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total),
        "finish_reason": "stop",
        "llm_latency_s": 0.1,
        "infra_retries": int(infra_retries),
        "parsed_ok": True,
        "rendered_code": "def build_index(vectors):\n    pass",
        "template_decision": None,
        "eval_ok": bucket != "SYNTAX_OR_API_ERROR",
        "eval_status": eval_status or bucket,
        "metrics": _metrics_for(bucket),
        "feasible_qps": float(feasible_qps),
        "bucket": bucket,
        "bucket_detail": bucket_detail,
        "feedback_sent_to_next_round": None,
        "is_best_so_far": False,
    }


def _summarize_round(r: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "round",
        "strategy_family",
        "strategy_key",
        "template_decision",
        "rendered_code",
        "parsed_ok",
        "eval_ok",
        "eval_status",
        "bucket",
        "bucket_detail",
        "feasible_qps",
        "metrics",
    )
    return {k: r.get(k) for k in keys}


def _make_trace(
    *,
    scenario_id: str = "C",
    mode: str = "V2",
    codegen_mode: str = "free",
    model: str = MOCK_MODEL,
    seed: int = 1,
    rounds: list[dict[str, Any]] | None = None,
    final_status: str = "COMPLETED",
    final_bucket: str | None = None,
    first_success_round: int | None = None,
    regressed_after_success: bool | None = None,
    tokens: dict[str, int] | None = None,
    omit_top_tokens: bool = False,
    total_infra_retries: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rounds = list(rounds or [])
    if rounds:
        best_idx = max(
            range(len(rounds)),
            key=lambda i: (
                _BUCKET_SEVERITY.get(rounds[i]["bucket"], -1),
                float(rounds[i].get("feasible_qps") or 0.0),
            ),
        )
        best_summary = _summarize_round(rounds[best_idx])
        last_summary = _summarize_round(rounds[-1])
        if first_success_round is None:
            first_success_round = next(
                (r["round"] for r in rounds if r["bucket"] == "SUCCESS"), None
            )
        if regressed_after_success is None:
            seen_success = False
            regressed = False
            for r in rounds:
                if r["bucket"] == "SUCCESS":
                    seen_success = True
                elif seen_success:
                    regressed = True
            regressed_after_success = regressed
    else:
        best_summary = None
        last_summary = None
        if first_success_round is None:
            first_success_round = None
        if regressed_after_success is None:
            regressed_after_success = False

    if final_status in ("INFRA_ERROR", "CONFIG_ERROR"):
        if final_bucket is None:
            final_bucket = final_status
        best_summary = None
        last_summary = None
    elif final_bucket is None:
        final_bucket = best_summary["bucket"] if best_summary is not None else None

    if tokens is None:
        top_tokens = {
            "total_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in rounds),
            "total_completion_tokens": sum(
                int(r.get("completion_tokens", 0)) for r in rounds
            ),
            "total_reasoning_tokens": sum(
                int(r.get("reasoning_tokens", 0)) for r in rounds
            ),
            "total_tokens": sum(int(r.get("total_tokens", 0)) for r in rounds),
        }
    else:
        top_tokens = {
            "total_prompt_tokens": int(tokens.get("total_prompt_tokens", 0)),
            "total_completion_tokens": int(tokens.get("total_completion_tokens", 0)),
            "total_reasoning_tokens": int(tokens.get("total_reasoning_tokens", 0)),
            "total_tokens": int(tokens.get("total_tokens", 0)),
        }

    if total_infra_retries is None:
        total_infra_retries = sum(int(r.get("infra_retries", 0)) for r in rounds)

    payload: dict[str, Any] = {
        "scenario_id": scenario_id,
        "mode": mode,
        "codegen_mode": codegen_mode,
        "provider": "mock",
        "model": model,
        "temperature": 0.0,
        "seed": int(seed),
        "constraints": {
            "r_target": 0.85,
            "m_limit": 70.0,
            "b_limit": None,
            "oracle_best_feasible_qps": 1572.43,
        },
        "oracle_best_feasible_qps": 1572.43,
        "rounds_budget": max(1, len(rounds)),
        "rounds": rounds,
        "rounds_used": len(rounds),
        "final_status": final_status,
        "final_bucket": final_bucket,
        "infra_error": (
            "mock_transient_infra_error"
            if final_status == "INFRA_ERROR" or final_bucket == "INFRA_ERROR"
            else None
        ),
        "config_error": (
            "mock_permanent_config_error"
            if final_status == "CONFIG_ERROR" or final_bucket == "CONFIG_ERROR"
            else None
        ),
        "final_best": best_summary,
        "final_last": last_summary,
        "first_success_round": first_success_round,
        "early_stopped": False,
        "regressed_after_success": bool(regressed_after_success),
        "total_llm_latency_s": round(0.1 * len(rounds), 4),
        "total_infra_retries": int(total_infra_retries),
        "created_at_utc": "2026-01-01T00:00:00+00:00",
    }
    payload.update(top_tokens)
    if omit_top_tokens:
        for key in (
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_reasoning_tokens",
            "total_tokens",
        ):
            payload.pop(key, None)
    if extra:
        payload.update(extra)
    return payload


def _simple_trace(
    *,
    scenario_id: str = "C",
    mode: str = "V2",
    model: str = MOCK_MODEL,
    seed: int = 1,
    bucket: str = "SUCCESS",
    feasible_qps: float = 1500.0,
    codegen_mode: str = "free",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _make_trace(
        scenario_id=scenario_id,
        mode=mode,
        codegen_mode=codegen_mode,
        model=model,
        seed=seed,
        rounds=[_round(1, bucket, feasible_qps)],
        extra=extra,
    )


def _find_cell(
    result: dict[str, Any],
    *,
    scenario_id: str,
    model: str = MOCK_MODEL,
    mode: str = "V2",
    codegen_mode: str = "free",
) -> dict[str, Any]:
    matches = [
        c
        for c in result["cells"]
        if c.get("scenario_id") == scenario_id
        and c.get("model") == model
        and c.get("mode") == mode
        and c.get("codegen_mode") == codegen_mode
    ]
    assert len(matches) == 1, (
        f"Expected exactly one cell for {(scenario_id, model, mode, codegen_mode)}, "
        f"found {len(matches)}: {[list(c.keys()) for c in matches]}"
    )
    return matches[0]


def _find_pair(
    result: dict[str, Any],
    *,
    scenario_id: str,
    model: str = MOCK_MODEL,
    codegen_mode: str = "free",
) -> dict[str, Any]:
    matches = [
        r
        for r in result["v2_vs_v1_resample5"]
        if r.get("scenario_id") == scenario_id
        and r.get("model") == model
        and r.get("codegen_mode") == codegen_mode
    ]
    assert len(matches) == 1, f"Expected one V2-vs-V1 pair for {scenario_id}"
    return matches[0]


def _numeric_leaves(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        out: list[float] = []
        for v in obj.values():
            out.extend(_numeric_leaves(v))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            out.extend(_numeric_leaves(v))
        return out
    return []


def _find_key_values(obj: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(obj, dict):
        if key in obj:
            found.append(obj[key])
        for v in obj.values():
            found.extend(_find_key_values(v, key))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_find_key_values(v, key))
    return found


def _load_json_strict(path: Path) -> Any:
    def _reject_constant(token: str) -> None:
        raise AssertionError(f"Non-finite JSON constant found in {path.name}: {token}")

    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_constant)


def _assert_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def _write_run_file(runs_dir: Path, name: str, payload: Any) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 0. Constants & helper primitives
# ---------------------------------------------------------------------------
def test_constants_and_simple_text_helpers() -> None:
    assert set(EXCLUDED_TERMINAL_STATUSES) == {"INFRA_ERROR", "CONFIG_ERROR"}
    assert set(FAILURE_ONLY_BUCKETS) == _FAILURE_KEYS
    assert set(OUTCOME_BUCKETS) == _FAILURE_KEYS | {"SUCCESS"}
    assert Z_95 == pytest.approx(1.96, abs=1e-3)

    assert redact_sender("alice@example.com") == "a***@example.com"
    assert truncate_text("short text", 80) == "short text"
    truncated = truncate_text("x" * 200, 20)
    assert truncated.startswith("x")
    assert len(truncated) <= 20


# ---------------------------------------------------------------------------
# 1. Wilson CI boundaries & validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (0, 3, 0.0, 0.5615),
        (3, 3, 0.4385, 1.0),
        (1, 3, 0.0615, 0.7923),
        (2, 3, 0.2077, 0.9385),
    ],
)
def test_wilson_ci_boundaries(k: int, n: int, low: float, high: float) -> None:
    lo, hi = wilson_ci(k, n)
    assert lo == pytest.approx(low, abs=1e-3)
    assert hi == pytest.approx(high, abs=1e-3)


def test_wilson_ci_symmetry() -> None:
    for n in (1, 3, 5, 10):
        for k in range(n + 1):
            lo, hi = wilson_ci(k, n)
            rev_lo, rev_hi = wilson_ci(n - k, n)
            assert lo == pytest.approx(1.0 - rev_hi, abs=1e-12)
            assert hi == pytest.approx(1.0 - rev_lo, abs=1e-12)


@pytest.mark.parametrize(
    ("k", "n", "z"),
    [
        (0, 0, Z_95),
        (-1, 3, Z_95),
        (4, 3, Z_95),
        (1, 3, 0.0),
        (1, 3, -1.0),
        (True, 3, Z_95),
    ],
)
def test_wilson_ci_invalid_inputs_raise(k: Any, n: Any, z: Any) -> None:
    with pytest.raises(ValueError):
        wilson_ci(k, n, z=z)


# ---------------------------------------------------------------------------
# 2. pass@k and pass^k estimators
# ---------------------------------------------------------------------------
def test_pass_at_k_and_pass_pow_k_n3_k3() -> None:
    expected_pass_at_1 = [0.0, 1 / 3, 2 / 3, 1.0]
    expected_pass_at_3 = [0.0, 1.0, 1.0, 1.0]
    expected_pass_pow_3 = [0.0, 0.0, 0.0, 1.0]
    for c in range(4):
        assert pass_at_k(3, c, 1) == pytest.approx(expected_pass_at_1[c])
        assert pass_at_k(3, c, 3) == pytest.approx(expected_pass_at_3[c])
        assert pass_pow_k(3, c, 3) == pytest.approx(expected_pass_pow_3[c])


def test_pass_at_k_and_pass_pow_k_n5_k3() -> None:
    assert pass_at_k(5, 3, 3) == pytest.approx(1.0)
    assert pass_pow_k(5, 3, 3) == pytest.approx(0.1)

    assert pass_at_k(5, 2, 3) == pytest.approx(0.9)
    assert pass_pow_k(5, 2, 3) == pytest.approx(0.0)


def test_pass_estimators_return_none_when_n_lt_k() -> None:
    assert pass_at_k(2, 2, 3) is None
    assert pass_pow_k(2, 2, 3) is None


# ---------------------------------------------------------------------------
# 3. INFRA_ERROR / CONFIG_ERROR strict exclusion
# ---------------------------------------------------------------------------
def test_infra_and_config_errors_excluded_with_tokens_isolated(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    valid_buckets = ["SUCCESS", "SUCCESS", "MEMORY_EXCEEDED"]
    for idx, bucket in enumerate(valid_buckets, start=1):
        trace = _make_trace(
            scenario_id="C",
            mode="V2",
            model=MOCK_MODEL,
            seed=idx,
            rounds=[
                _round(
                    1,
                    bucket,
                    1500.0 if bucket == "SUCCESS" else 0.0,
                    prompt_tokens=100,
                    completion_tokens=100,
                    reasoning_tokens=20,
                    total_tokens=200,
                )
            ],
        )
        _write_run_file(runs_dir, f"valid_{idx}.json", trace)

    # INFRA_ERROR #1: reported through final_status.
    infra_by_status = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=4,
        final_status="INFRA_ERROR",
        final_bucket="INFRA_ERROR",
        tokens={
            "total_prompt_tokens": 1000,
            "total_completion_tokens": 400,
            "total_reasoning_tokens": 100,
            "total_tokens": 1400,
        },
    )
    _write_run_file(runs_dir, "infra_status.json", infra_by_status)

    # INFRA_ERROR #2: reported through final_bucket only.
    infra_by_bucket = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=5,
        final_status="COMPLETED",
        final_bucket="INFRA_ERROR",
        tokens={
            "total_prompt_tokens": 2000,
            "total_completion_tokens": 800,
            "total_reasoning_tokens": 200,
            "total_tokens": 2800,
        },
    )
    _write_run_file(runs_dir, "infra_bucket.json", infra_by_bucket)

    config_trace = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=6,
        final_status="CONFIG_ERROR",
        final_bucket="CONFIG_ERROR",
        tokens={
            "total_prompt_tokens": 3000,
            "total_completion_tokens": 1200,
            "total_reasoning_tokens": 300,
            "total_tokens": 4200,
        },
    )
    _write_run_file(runs_dir, "config_error.json", config_trace)
    _write_run_file(runs_dir, "broken.json", "{this is not valid json")

    traces, invalid_files = load_run_traces(runs_dir)
    assert isinstance(traces, list) and isinstance(invalid_files, list)
    assert len(traces) == 6
    assert len(invalid_files) == 1
    assert isinstance(invalid_files[0], dict)

    result = aggregate_experiment_runs(traces, invalid_files=invalid_files)
    counts = result["exclusion_counts"]
    assert counts["infra_error_runs"] == 2
    assert counts["config_error_runs"] == 1
    assert counts["invalid_json_files"] == 1
    assert counts["valid_runs"] == 3
    assert counts["invalid_trace_records"] == 0

    cell = _find_cell(result, scenario_id="C")
    assert cell["n_valid"] == 3
    assert cell["success_count_str"] == "2/3"
    assert cell["pass_at_1"] == pytest.approx(2 / 3)
    assert cell["pass_at_3"] == pytest.approx(1.0)
    assert cell["pass_pow_3"] == pytest.approx(0.0)
    assert cell["excluded_infra_error"] == 2
    assert cell["excluded_config_error"] == 1
    assert cell["k_success"] == 2

    # Capability tokens include ONLY the 3 valid runs.
    tokens = cell["tokens"]
    assert tokens["total_prompt_tokens"] == 300
    assert tokens["total_completion_tokens"] == 300
    assert tokens["total_reasoning_tokens"] == 60
    assert tokens["total_tokens"] == 600

    # Dead-run tokens must still be recorded separately.
    dead_leaves = _numeric_leaves(result["excluded_error_tokens"])
    assert dead_leaves, "excluded_error_tokens must capture INFRA/CONFIG token usage"
    assert any(v >= 4200.0 for v in dead_leaves)

    # Direct is_excluded_run checks for both paths.
    excl_status, reason_status = is_excluded_run(infra_by_status)
    assert excl_status is True
    assert reason_status is not None and "INFRA_ERROR" in reason_status
    excl_bucket, reason_bucket = is_excluded_run(infra_by_bucket)
    assert excl_bucket is True
    assert reason_bucket is not None and "INFRA_ERROR" in reason_bucket
    excl_config, reason_config = is_excluded_run(config_trace)
    assert excl_config is True
    assert reason_config is not None and "CONFIG_ERROR" in reason_config
    assert is_excluded_run(_simple_trace()) == (False, None)


def test_capability_failures_remain_in_valid_denominator() -> None:
    traces = [
        _make_trace(
            scenario_id="C",
            mode="V2",
            model=MOCK_MODEL,
            seed=idx,
            rounds=[
                _round(
                    1,
                    "SYNTAX_OR_API_ERROR",
                    0.0,
                    eval_status=why,
                    bucket_detail=why,
                )
            ],
        )
        for idx, why in enumerate(("LENGTH_TRUNCATED", "EMPTY_OUTPUT", "TIMEOUT"), start=1)
    ]
    result = aggregate_experiment_runs(traces)
    assert result["exclusion_counts"]["valid_runs"] == 3
    cell = _find_cell(result, scenario_id="C")
    assert cell["n_valid"] == 3
    assert cell["k_success"] == 0
    assert cell["pass_at_1"] == pytest.approx(0.0)
    assert cell["pass_pow_3"] == pytest.approx(0.0)
    assert cell["outcome_bucket_counts"]["SYNTAX_OR_API_ERROR"] == 3
    assert cell["tokens"]["total_tokens"] == 600


def test_malformed_dict_and_unknown_bucket_are_invalid_records() -> None:
    valid = _simple_trace(scenario_id="B", mode="V1", model=MOCK_MODEL, seed=1)
    malformed = {"scenario_id": "B", "mode": "V1"}
    unknown_bucket = _make_trace(
        scenario_id="B",
        mode="V1_resample5",
        model=MOCK_MODEL,
        seed=2,
        rounds=[_round(1, "NOT_A_REAL_BUCKET", 0.0)],
        final_bucket="NOT_A_REAL_BUCKET",
    )
    result = aggregate_experiment_runs([valid, malformed, unknown_bucket])
    counts = result["exclusion_counts"]
    assert counts["invalid_trace_records"] == 2
    assert counts["valid_runs"] == 1
    assert counts["total_input_records"] == 3


def test_all_excluded_cell_has_no_zero_division() -> None:
    traces = [
        _make_trace(
            scenario_id="A",
            mode="V2",
            model=MOCK_MODEL,
            seed=seed,
            final_status="INFRA_ERROR",
            final_bucket="INFRA_ERROR",
            tokens={
                "total_prompt_tokens": 100,
                "total_completion_tokens": 50,
                "total_reasoning_tokens": 10,
                "total_tokens": 150,
            },
        )
        for seed in (1, 2)
    ]
    result = aggregate_experiment_runs(traces)
    assert result["has_llm_runs"] is False
    assert result["exclusion_counts"]["valid_runs"] == 0
    cell = _find_cell(result, scenario_id="A")
    assert cell["n_valid"] == 0
    assert cell["pass_at_1"] is None
    assert cell["pass_at_3"] is None
    assert cell["pass_pow_3"] is None
    assert cell["excluded_infra_error"] == 2
    assert cell["tokens"]["total_tokens"] in (0, 0.0, None)


# ---------------------------------------------------------------------------
# 4. final_best vs final_last & regression rate
# ---------------------------------------------------------------------------
def test_final_best_vs_final_last_and_regression_rates() -> None:
    run_a = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=1,
        rounds=[
            _round(1, "SUCCESS", 1500.0),
            _round(2, "RECALL_BELOW_TARGET", 0.0),
        ],
    )
    run_b = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=2,
        rounds=[
            _round(1, "MEMORY_EXCEEDED", 0.0),
            _round(2, "SUCCESS", 1400.0),
        ],
    )
    run_c = _make_trace(
        scenario_id="C",
        mode="V2",
        model=MOCK_MODEL,
        seed=3,
        rounds=[
            _round(1, "SYNTAX_OR_API_ERROR", 0.0),
            _round(2, "MEMORY_EXCEEDED", 0.0),
        ],
    )
    assert run_a["regressed_after_success"] is True
    assert run_a["final_best"]["bucket"] == "SUCCESS"
    assert run_a["final_last"]["bucket"] == "RECALL_BELOW_TARGET"
    assert run_b["regressed_after_success"] is False
    assert run_c["first_success_round"] is None
    assert run_c["regressed_after_success"] is False

    result = aggregate_experiment_runs([run_a, run_b, run_c])
    cell = _find_cell(result, scenario_id="C")
    assert cell["k_success"] == 2
    assert cell["pass_at_1"] == pytest.approx(2 / 3)
    assert cell["final_last_pass_at_1"] == pytest.approx(1 / 3)
    assert cell["round1_success_rate"] == pytest.approx(1 / 3)
    assert cell["round1_success_count"] == 1
    assert cell["final_last_success_count"] == 1
    assert cell["regressed_after_success_count"] == 1
    assert cell["regression_rate"] == pytest.approx(1 / 3)
    assert cell["regression_rate_given_success"] == pytest.approx(1 / 2)
    assert cell["best_gt_last_fqps_count"] == 1
    assert cell["best_gt_last_fqps_rate"] == pytest.approx(1 / 3)
    assert cell["best_fqps_median"] == pytest.approx(1400.0)
    assert cell["last_fqps_median"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 5. V2 - V1-resample×5 denominator alignment & mode alias normalization
# ---------------------------------------------------------------------------
def test_v2_vs_v1_resample5_pairing_and_mode_aliases() -> None:
    traces: list[dict[str, Any]] = []

    # Scenario A: V2 only -> pair unavailable.
    for seed in (1, 2, 3):
        traces.append(
            _simple_trace(
                scenario_id="A", mode="V2", seed=seed, bucket="SUCCESS", feasible_qps=17000.0
            )
        )

    # Scenario B: V2 n=3, V1_resample5 n=2 (unbalanced).
    for seed in (1, 2, 3):
        bucket = "SUCCESS" if seed in (1, 2) else "MEMORY_EXCEEDED"
        traces.append(
            _simple_trace(
                scenario_id="B",
                mode="V2",
                seed=seed,
                bucket=bucket,
                feasible_qps=25000.0 if bucket == "SUCCESS" else 0.0,
            )
        )
    for seed in (1, 2):
        bucket = "SUCCESS" if seed == 1 else "MEMORY_EXCEEDED"
        traces.append(
            _simple_trace(
                scenario_id="B",
                mode="V1_resample5",
                seed=seed,
                bucket=bucket,
                feasible_qps=24000.0 if bucket == "SUCCESS" else 0.0,
            )
        )

    # Scenario C: V2 (3 valid + 1 INFRA) and alias "V1-resample×5" (3 valid).
    for seed in (1, 2, 3):
        bucket = "SUCCESS" if seed in (1, 2) else "MEMORY_EXCEEDED"
        traces.append(
            _simple_trace(
                scenario_id="C",
                mode="V2",
                seed=seed,
                bucket=bucket,
                feasible_qps=1500.0 if bucket == "SUCCESS" else 0.0,
            )
        )
    traces.append(
        _make_trace(
            scenario_id="C",
            mode="V2",
            model=MOCK_MODEL,
            seed=4,
            final_status="INFRA_ERROR",
            final_bucket="INFRA_ERROR",
            tokens={
                "total_prompt_tokens": 100,
                "total_completion_tokens": 100,
                "total_reasoning_tokens": 20,
                "total_tokens": 200,
            },
        )
    )
    for seed in (1, 2, 3):
        bucket = "SUCCESS" if seed == 1 else "MEMORY_EXCEEDED"
        traces.append(
            _simple_trace(
                scenario_id="C",
                mode="V1-resample×5",
                seed=seed,
                bucket=bucket,
                feasible_qps=1400.0 if bucket == "SUCCESS" else 0.0,
            )
        )

    result = aggregate_experiment_runs(traces)

    # Alias normalization surfaces the canonical mode cell with 3 valid runs.
    c_v1_cell = _find_cell(result, scenario_id="C", mode="V1_resample5")
    assert c_v1_cell["n_valid"] == 3
    c_v2_cell = _find_cell(result, scenario_id="C", mode="V2")
    assert c_v2_cell["n_valid"] == 3
    assert c_v2_cell["excluded_infra_error"] == 1

    pair_c = _find_pair(result, scenario_id="C")
    assert pair_c["available"] is True
    assert pair_c["n_v2"] == 3
    assert pair_c["n_v1_resample5"] == 3
    assert pair_c["balanced_repeats"] is True
    assert pair_c["unbalanced_warning"] is False
    assert pair_c["delta_pass_at_1"] == pytest.approx(1 / 3)
    paired = pair_c["paired_seed_comparison"]
    assert paired["n_paired_seeds"] == 3
    assert paired["v2_wins_success"] >= 1

    pair_b = _find_pair(result, scenario_id="B")
    assert pair_b["available"] is True
    assert pair_b["n_v2"] == 3
    assert pair_b["n_v1_resample5"] == 2
    assert pair_b["unbalanced_warning"] is True
    assert pair_b["delta_pass_at_3"] is None
    assert pair_b["delta_pass_at_1"] == pytest.approx(2 / 3 - 1 / 2)

    pair_a = _find_pair(result, scenario_id="A")
    assert pair_a["available"] is False
    assert pair_a["reason"] == "missing_v1_resample5"
    for key in (
        "delta_pass_at_1",
        "delta_pass_at_1_last",
        "delta_pass_at_3",
        "delta_pass_pow_3",
        "delta_best_fqps_median",
        "delta_mean_total_tokens",
        "delta_mean_reasoning_tokens",
    ):
        assert pair_a[key] is None


# ---------------------------------------------------------------------------
# 6. 4 mutually exclusive failure buckets summing to 100%
# ---------------------------------------------------------------------------
def test_outcome_and_failure_bucket_shares() -> None:
    buckets = [
        "SYNTAX_OR_API_ERROR",
        "MEMORY_EXCEEDED",
        "RECALL_BELOW_TARGET",
        "SUBOPTIMAL_PARAMS",
        "SUCCESS",
    ]
    traces = [
        _simple_trace(
            scenario_id="B",
            mode="V2",
            seed=idx,
            bucket=bucket,
            feasible_qps=1500.0 if bucket == "SUCCESS" else 0.0,
        )
        for idx, bucket in enumerate(buckets, start=1)
    ]
    result = aggregate_experiment_runs(traces)
    cell = _find_cell(result, scenario_id="B")
    assert cell["n_valid"] == 5
    assert cell["n_failed"] == 4
    shares = cell["outcome_bucket_shares"]
    assert set(shares.keys()) == set(OUTCOME_BUCKETS)
    assert sum(shares.values()) == pytest.approx(1.0)
    for bucket in buckets:
        assert shares[bucket] == pytest.approx(0.2)

    failure_shares = cell["failure_only_bucket_shares"]
    assert set(failure_shares.keys()) == set(FAILURE_ONLY_BUCKETS)
    assert sum(failure_shares.values()) == pytest.approx(1.0)
    for bucket in FAILURE_ONLY_BUCKETS:
        assert failure_shares[bucket] == pytest.approx(0.25)
    assert cell["failure_only_bucket_counts"]["SYNTAX_OR_API_ERROR"] == 1

    success_only = [
        _simple_trace(
            scenario_id="A", mode="V2", seed=seed, bucket="SUCCESS", feasible_qps=1500.0
        )
        for seed in (1, 2, 3)
    ]
    cell_ok = _find_cell(aggregate_experiment_runs(success_only), scenario_id="A")
    assert cell_ok["n_failed"] == 0
    assert sum(cell_ok["outcome_bucket_shares"].values()) == pytest.approx(1.0)
    assert cell_ok["outcome_bucket_shares"]["SUCCESS"] == pytest.approx(1.0)
    for bucket in FAILURE_ONLY_BUCKETS:
        assert cell_ok["failure_only_bucket_shares"][bucket] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 7. Token accounting & reasoning_tokens isolation
# ---------------------------------------------------------------------------
def test_token_accounting_and_reasoning_isolation() -> None:
    traces = [
        _make_trace(
            scenario_id="A",
            mode="V2",
            model="token-model",
            seed=1,
            rounds=[
                _round(
                    1,
                    "SUCCESS",
                    1500.0,
                    prompt_tokens=100,
                    completion_tokens=60,
                    reasoning_tokens=20,
                    total_tokens=160,
                    infra_retries=1,
                )
            ],
        ),
        _make_trace(
            scenario_id="A",
            mode="V2",
            model="token-model",
            seed=2,
            rounds=[
                _round(
                    1,
                    "MEMORY_EXCEEDED",
                    0.0,
                    prompt_tokens=200,
                    completion_tokens=40,
                    reasoning_tokens=10,
                    total_tokens=240,
                    infra_retries=0,
                )
            ],
        ),
        _make_trace(
            scenario_id="A",
            mode="V2",
            model="token-model",
            seed=3,
            rounds=[
                _round(
                    1,
                    "SYNTAX_OR_API_ERROR",
                    0.0,
                    prompt_tokens=300,
                    completion_tokens=20,
                    reasoning_tokens=5,
                    total_tokens=320,
                    infra_retries=2,
                )
            ],
        ),
    ]
    result = aggregate_experiment_runs(traces)
    cell = _find_cell(result, scenario_id="A", model="token-model")
    tokens = cell["tokens"]
    assert cell["k_success"] == 1
    assert tokens["total_prompt_tokens"] == 600
    assert tokens["total_completion_tokens"] == 120
    assert tokens["total_reasoning_tokens"] == 35
    assert tokens["non_reasoning_completion_tokens"] == 85
    assert tokens["total_tokens"] == 720
    assert tokens["mean_total_tokens"] == pytest.approx(720 / 3)
    assert tokens["mean_reasoning_tokens"] == pytest.approx(35 / 3)
    assert tokens["tokens_per_success"] == pytest.approx(720.0)
    assert tokens["reasoning_share_of_completion"] == pytest.approx(35 / 120)
    assert tokens["reasoning_share_of_total"] == pytest.approx(35 / 720)
    assert tokens["total_infra_retries"] == 3

    no_success = [
        _simple_trace(
            scenario_id="A",
            mode="V2",
            model="token-model-none",
            seed=seed,
            bucket="MEMORY_EXCEEDED",
            feasible_qps=0.0,
        )
        for seed in (1, 2)
    ]
    cell_none = _find_cell(
        aggregate_experiment_runs(no_success), scenario_id="A", model="token-model-none"
    )
    assert cell_none["k_success"] == 0
    assert cell_none["tokens"]["tokens_per_success"] is None


def test_token_fallback_to_rounds_when_top_level_totals_omitted() -> None:
    trace = _make_trace(
        scenario_id="A",
        mode="V2",
        model="fallback-model",
        seed=1,
        rounds=[
            _round(
                1,
                "MEMORY_EXCEEDED",
                0.0,
                prompt_tokens=100,
                completion_tokens=50,
                reasoning_tokens=20,
                total_tokens=150,
                infra_retries=1,
            ),
            _round(
                2,
                "SUCCESS",
                1500.0,
                prompt_tokens=200,
                completion_tokens=60,
                reasoning_tokens=30,
                total_tokens=260,
                infra_retries=2,
            ),
        ],
        omit_top_tokens=True,
    )
    assert "total_tokens" not in trace
    assert "total_prompt_tokens" not in trace

    result = aggregate_experiment_runs([trace])
    cell = _find_cell(result, scenario_id="A", model="fallback-model")
    tokens = cell["tokens"]
    assert tokens["total_prompt_tokens"] == 300
    assert tokens["total_completion_tokens"] == 110
    assert tokens["total_reasoning_tokens"] == 50
    assert tokens["non_reasoning_completion_tokens"] == 60
    assert tokens["total_tokens"] == 410
    assert tokens["tokens_per_success"] == pytest.approx(410.0)


# ---------------------------------------------------------------------------
# 8. Single-query business display & PII redaction, timeline & PCA figures
# ---------------------------------------------------------------------------
def test_render_topk_table_markdown_redacts_pii_and_sanitizes_cells() -> None:
    docs = [
        {
            "sender": "alice@example.com",
            "date": "2001-05-10",
            "subject": "Budget | Review\nSecond Line",
            "body": "SECRET_BODY_SENTINEL_XYZ " + "detail " * 50,
        },
        {
            "sender": "bob@example.com",
            "date": "2001-06-11",
            "subject": "Normal Subject",
            "body": "Second body text",
        },
    ]
    markdown = render_topk_table_markdown(
        docs,
        [0, 99, -1],
        scores=[0.95, 0.10, 0.05],
        query_label="budget review",
    )
    assert isinstance(markdown, str) and markdown.strip()
    assert "a***@example.com" in markdown
    assert "alice@example.com" not in markdown
    assert "SECRET_BODY_SENTINEL_XYZ" not in markdown
    assert markdown.count("(invalid)") >= 2
    assert "Budget | Review" not in markdown
    budget_lines = [line for line in markdown.splitlines() if "Budget" in line]
    assert budget_lines, "subject should appear in table"
    assert any("Second Line" in line for line in budget_lines)

    preview_docs = [
        {
            "sender": "carol@example.com",
            "date": "2001-01-01",
            "subject": "Preview Subject",
            "body": "B" * 200 + "TAIL_SENTINEL",
        }
    ]
    preview_md = render_topk_table_markdown(
        preview_docs,
        [0],
        include_body_preview=True,
        max_body_chars=20,
    )
    assert "TAIL_SENTINEL" not in preview_md
    assert not re.search(r"B{21,}", preview_md)
    assert "BBBB" in preview_md


def test_plot_timeline_distribution_counts_and_all_undated(tmp_path: Path) -> None:
    docs = [
        {"sender": "a@example.com", "date": "2000-01-15", "subject": "s1", "body": "b"},
        {"sender": "b@example.com", "date": "2001-06-20", "subject": "s2", "body": "b"},
        {"sender": "c@example.com", "date": "2002-03-05", "subject": "s3", "body": "b"},
        {"sender": "d@example.com", "date": "not-a-date", "subject": "s4", "body": "b"},
        {"sender": "e@example.com", "date": "", "subject": "s5", "body": "b"},
    ]
    out_path = tmp_path / "timeline.png"
    result = plot_timeline_distribution(
        docs, [0, 1, 3], out_path, title="Synthetic timeline", dpi=120, also_pdf=True
    )
    assert Path(result["png"]).is_file()
    assert Path(result["png"]).stat().st_size > 0
    assert result["pdf"] is not None
    assert Path(result["pdf"]).is_file()
    assert Path(result["pdf"]).stat().st_size > 0
    assert result["n_corpus_dated"] == 3
    assert result["n_corpus_skipped"] == 2
    assert result["n_hits_dated"] == 2
    assert result["n_hits_skipped"] == 1

    undated = [
        {"sender": "a@example.com", "date": None, "subject": "x", "body": "b"},
        {"sender": "b@example.com", "date": "garbage", "subject": "y", "body": "b"},
        {"sender": "c@example.com", "date": "", "subject": "z", "body": "b"},
    ]
    out_undated = tmp_path / "timeline_undated.png"
    result_undated = plot_timeline_distribution(
        undated, [0, 1], out_undated, title="All undated", dpi=120
    )
    assert Path(result_undated["png"]).is_file()
    assert Path(result_undated["png"]).stat().st_size > 0
    assert result_undated["n_corpus_dated"] == 0
    assert result_undated["n_corpus_skipped"] == 3
    assert result_undated["n_hits_dated"] == 0
    assert result_undated["n_hits_skipped"] == 2


def test_plot_pca_scatter_normal_and_degenerate(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(80, 6)).astype(np.float32)
    query_vector = rng.normal(size=(6,)).astype(np.float32)
    out_path = tmp_path / "pca.png"
    result = plot_pca_scatter(
        vectors,
        [0, 2, 5],
        out_path,
        query_vector=query_vector,
        max_bg_points=30,
        seed=42,
        title="Synthetic PCA",
        dpi=120,
        also_pdf=True,
    )
    assert Path(result["png"]).is_file()
    assert Path(result["png"]).stat().st_size > 0
    assert result["pdf"] is not None
    assert Path(result["pdf"]).is_file()
    assert Path(result["pdf"]).stat().st_size > 0
    assert len(result["explained_var_ratio"]) == 2
    assert result["n_hits_plotted"] == 3
    assert 0 <= result["n_bg_plotted"] <= len(vectors)

    # Degenerate all-zero / zero-variance vectors must not crash or emit NaNs.
    zero_vectors = np.zeros((12, 4), dtype=np.float32)
    zero_out = tmp_path / "pca_zero.png"
    zero_result = plot_pca_scatter(
        zero_vectors,
        [0, 1],
        zero_out,
        query_vector=np.zeros(4, dtype=np.float32),
        title="Zero variance",
        dpi=120,
    )
    assert Path(zero_result["png"]).is_file()
    assert Path(zero_result["png"]).stat().st_size > 0
    assert len(zero_result["explained_var_ratio"]) == 2

    tiny_vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    tiny_out = tmp_path / "pca_tiny.png"
    tiny_result = plot_pca_scatter(
        tiny_vectors,
        [0],
        tiny_out,
        query_vector=np.array([0.5, 0.5], dtype=np.float32),
        title="Tiny corpus",
        dpi=120,
        also_pdf=True,
    )
    assert Path(tiny_result["png"]).is_file()
    assert tiny_result["pdf"] is not None and Path(tiny_result["pdf"]).is_file()


# ---------------------------------------------------------------------------
# 9. Core 3 figures + 3 tables bundle export
# ---------------------------------------------------------------------------
_BUNDLE_REPORT_FILES = (
    "summary.json",
    "table1_channel2_bm25.md",
    "table1_channel2_bm25.csv",
    "table2_ablation_and_economics.md",
    "table2_ablation_and_economics.csv",
    "table2_failure_buckets.md",
    "table2_failure_buckets.csv",
)

_BUNDLE_FIGURE_FILES = (
    "fig1_pareto_frontiers.png",
    "fig1_pareto_frontiers.pdf",
    "fig2_ablation_pass_rates.png",
    "fig2_ablation_pass_rates.pdf",
    "fig3_failure_buckets_and_cost.png",
    "fig3_failure_buckets_and_cost.pdf",
)


def _assert_bundle_files(fig_dir: Path, report_dir: Path) -> dict[str, Any]:
    for name in _BUNDLE_FIGURE_FILES:
        path = fig_dir / name
        assert path.is_file(), f"missing figure {name}"
        assert path.stat().st_size > 0, f"empty figure {name}"
    for name in _BUNDLE_REPORT_FILES:
        path = report_dir / name
        assert path.is_file(), f"missing report artifact {name}"
        assert path.stat().st_size > 0, f"empty report artifact {name}"
    summary = _load_json_strict(report_dir / "summary.json")
    _assert_finite(summary)
    return summary


@pytest.mark.skipif(
    not (BASELINES_DIR / "pareto_3k.json").is_file(),
    reason="real frozen outputs/baselines artifacts are not available",
)
def test_export_report_bundle_mode1_empty_runs_dir(tmp_path: Path) -> None:
    runs_dir = tmp_path / "empty_runs"
    runs_dir.mkdir()
    fig_dir = tmp_path / "figures"
    report_dir = tmp_path / "reports"

    result = export_report_bundle(
        runs_dir=runs_dir,
        baselines_dir=BASELINES_DIR,
        out_figures_dir=fig_dir,
        out_reports_dir=report_dir,
    )
    assert isinstance(result, dict)
    summary = _assert_bundle_files(fig_dir, report_dir)

    llm_flags = _find_key_values(result, "has_llm_runs") + _find_key_values(
        summary, "has_llm_runs"
    )
    assert llm_flags, "has_llm_runs flag must be reported"
    assert all(flag is False for flag in llm_flags)


@pytest.mark.skipif(
    not (BASELINES_DIR / "pareto_3k.json").is_file(),
    reason="real frozen outputs/baselines artifacts are not available",
)
def test_export_report_bundle_mode2_synthetic_llm_runs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    secret_body = "RAW_EMAIL_BODY_SECRET_456"
    traces: list[dict[str, Any]] = []

    def _add(scenario: str, mode: str, seed: int, bucket: str, fqps: float) -> None:
        rounds = [
            _round(
                1,
                bucket,
                fqps,
                response_content=f"{secret_body} def build_index(vectors): pass",
            )
        ]
        traces.append(
            _make_trace(
                scenario_id=scenario,
                mode=mode,
                model=MOCK_MODEL,
                seed=seed,
                rounds=rounds,
            )
        )

    for seed, bucket, fqps in (
        (1, "SUCCESS", 17000.0),
        (2, "SUCCESS", 16000.0),
        (3, "RECALL_BELOW_TARGET", 0.0),
    ):
        _add("A", "V2", seed, bucket, fqps)
    for seed, bucket, fqps in (
        (1, "SUCCESS", 16500.0),
        (2, "RECALL_BELOW_TARGET", 0.0),
        (3, "RECALL_BELOW_TARGET", 0.0),
    ):
        _add("A", "V1_resample5", seed, bucket, fqps)

    for seed, bucket, fqps in (
        (1, "SUCCESS", 25000.0),
        (2, "MEMORY_EXCEEDED", 0.0),
        (3, "SUCCESS", 24000.0),
    ):
        _add("B", "V2", seed, bucket, fqps)
    for seed, bucket, fqps in (
        (1, "SUCCESS", 25000.0),
        (2, "MEMORY_EXCEEDED", 0.0),
        (3, "MEMORY_EXCEEDED", 0.0),
    ):
        _add("B", "V1_resample5", seed, bucket, fqps)

    for seed, bucket, fqps in (
        (1, "SUCCESS", 1500.0),
        (2, "RECALL_BELOW_TARGET", 0.0),
        (3, "SUCCESS", 1400.0),
    ):
        _add("C", "V2", seed, bucket, fqps)
    for seed, bucket, fqps in (
        (1, "SUCCESS", 1450.0),
        (2, "RECALL_BELOW_TARGET", 0.0),
        (3, "RECALL_BELOW_TARGET", 0.0),
    ):
        _add("C", "V1_resample5", seed, bucket, fqps)

    for idx, trace in enumerate(traces):
        scenario = trace["scenario_id"]
        mode = trace["mode"]
        seed = trace["seed"]
        _write_run_file(
            runs_dir, f"{scenario}_{mode}_{MOCK_MODEL}_s{seed}_{idx}.json", trace
        )

    fig_dir = tmp_path / "figures"
    report_dir = tmp_path / "reports"
    result = export_report_bundle(
        runs_dir=runs_dir,
        baselines_dir=BASELINES_DIR,
        out_figures_dir=fig_dir,
        out_reports_dir=report_dir,
    )
    assert isinstance(result, dict)
    summary = _assert_bundle_files(fig_dir, report_dir)

    llm_flags = _find_key_values(result, "has_llm_runs") + _find_key_values(
        summary, "has_llm_runs"
    )
    assert llm_flags, "has_llm_runs flag must be reported"
    assert all(flag is True for flag in llm_flags)

    table2_text = (report_dir / "table2_ablation_and_economics.md").read_text(
        encoding="utf-8"
    )
    assert MOCK_MODEL in table2_text
    assert "V2" in table2_text
    assert "V1_resample5" in table2_text
    assert secret_body not in table2_text
    assert str(tmp_path) not in table2_text
    assert not re.search(r"[A-Za-z]:[\\/]", table2_text)


# ---------------------------------------------------------------------------
# 10. Non-mutation guard
# ---------------------------------------------------------------------------
def test_aggregate_does_not_mutate_input_traces() -> None:
    traces = [
        _make_trace(
            scenario_id="C",
            mode="V2",
            model=MOCK_MODEL,
            seed=1,
            rounds=[_round(1, "SUCCESS", 1500.0), _round(2, "MEMORY_EXCEEDED", 0.0)],
        ),
        _make_trace(
            scenario_id="C",
            mode="V1-resample×5",
            model=MOCK_MODEL,
            seed=1,
            rounds=[_round(1, "MEMORY_EXCEEDED", 0.0)],
        ),
        _make_trace(
            scenario_id="C",
            mode="V2",
            model=MOCK_MODEL,
            seed=2,
            final_status="INFRA_ERROR",
            final_bucket="INFRA_ERROR",
            tokens={
                "total_prompt_tokens": 50,
                "total_completion_tokens": 50,
                "total_reasoning_tokens": 10,
                "total_tokens": 100,
            },
        ),
    ]
    snapshot = copy.deepcopy(traces)
    aggregate_experiment_runs(traces)
    assert traces == snapshot


# ---------------------------------------------------------------------------
# 11. Gate 2b regression tests (R1 duplicate seed dedup, R2 seed types, R5 CSV)
# ---------------------------------------------------------------------------
def test_gate2b_duplicate_seed_dedup_and_numeric_seed_pairing() -> None:
    from src.reporter import _csv_cell

    # R1: duplicate seed=1 in same cell must not inflate n_valid beyond 3.
    t1_old = _simple_trace(
        scenario_id="C", mode="V2", model=MOCK_MODEL, seed=1, bucket="MEMORY_EXCEEDED"
    )
    t1_old["created_at_utc"] = "2026-12-30T00:00:00+00:00"
    t1_new = _simple_trace(
        scenario_id="C", mode="V2", model=MOCK_MODEL, seed=1, bucket="SUCCESS", feasible_qps=1550.0
    )
    t1_new["created_at_utc"] = "2026-12-31T00:00:00+00:00"
    t2 = _simple_trace(
        scenario_id="C", mode="V2", model=MOCK_MODEL, seed="2", bucket="SUCCESS", feasible_qps=1500.0
    )
    t2["seed"] = "2"
    t3 = _simple_trace(
        scenario_id="C", mode="V2", model=MOCK_MODEL, seed=3, bucket="MEMORY_EXCEEDED"
    )
    t3["seed"] = 3.0

    # R2: matching V1_resample5 seeds use mixed int/float/str types.
    v1_a = _simple_trace(
        scenario_id="C", mode="V1-resample×5", model=MOCK_MODEL, seed=1, bucket="MEMORY_EXCEEDED"
    )
    v1_b = _simple_trace(
        scenario_id="C", mode="V1-resample×5", model=MOCK_MODEL, seed=2, bucket="MEMORY_EXCEEDED"
    )
    v1_c = _simple_trace(
        scenario_id="C", mode="V1-resample×5", model=MOCK_MODEL, seed=3, bucket="MEMORY_EXCEEDED"
    )
    v1_c["seed"] = "3"

    agg = aggregate_experiment_runs([t1_old, t1_new, t2, t3, v1_a, v1_b, v1_c])
    assert agg["exclusion_counts"]["duplicate_seed_runs"] == 1
    assert len(agg["duplicate_seed_warnings"]) == 1
    assert agg["exclusion_counts"]["valid_runs"] == 6

    v2_cell = _find_cell(agg, scenario_id="C", mode="V2")
    assert v2_cell["n_valid"] == 3
    assert v2_cell["k_success"] == 2
    assert v2_cell["excluded_duplicate_seed"] == 1

    pair = agg["v2_vs_v1_resample5"][0]
    assert pair["available"] is True
    assert pair["paired_seed_comparison"]["n_paired_seeds"] == 3
    assert pair["paired_seed_comparison"]["v2_wins_success"] == 2

    # R4: unweighted label and pooled pass@1 present on model_macro_summary.
    macro_v2 = [m for m in agg["model_macro_summary"] if m["mode"] == "V2"][0]
    assert macro_v2["aggregation"] == "unweighted_scenario_mean"
    assert macro_v2["pooled_pass_at_1"] == pytest.approx(2 / 3)

    # R5: CSV formula injection neutralized while negative numeric string stays numeric.
    assert _csv_cell("=cmd|'/C calc'!A0").startswith("'")
    assert _csv_cell("@SUM(A1)").startswith("'")
    assert _csv_cell("-0.3333") == "-0.3333"
    assert _csv_cell("-cmd") == "'-cmd"


def test_reporter_python_m_entrypoint(tmp_path: Path) -> None:
    import subprocess
    import sys

    out_figs = tmp_path / "figs"
    out_reps = tmp_path / "reps"
    empty_runs = tmp_path / "runs"
    empty_runs.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.reporter",
            "--runs-dir",
            str(empty_runs),
            "--baselines-dir",
            str(tmp_path / "missing_baselines"),
            "--out-figures-dir",
            str(out_figs),
            "--out-reports-dir",
            str(out_reps),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Report bundle exported:" in proc.stdout
    assert (out_reps / "summary.json").is_file()
    assert (out_figs / "fig1_pareto_frontiers.png").is_file()
    assert (out_figs / "fig4_frontier_ladder_and_trajectories.png").is_file()
    assert (out_reps / "table3_scenario_c_frontier.md").is_file()


# ---------------------------------------------------------------------------
# 12. T3.3 multi-batch isolation, scope separation, QPS split, and 4-fig export
# ---------------------------------------------------------------------------
def test_t33_load_run_batches_collision_guard(tmp_path: Path) -> None:
    from src.reporter import load_run_batches

    b1 = tmp_path / "exp_v1"
    b2 = tmp_path / "t2_4_smoke_v3"
    t_main = _simple_trace(
        scenario_id="C", mode="V2", model="qwen3:4b", seed=42, bucket="MEMORY_EXCEEDED"
    )
    t_smoke = _simple_trace(
        scenario_id="C", mode="V2", model="qwen3:4b", seed=42, bucket="SUCCESS"
    )
    _write_run_file(b1, "C_V2_free_qwen3_4b_s42.json", t_main)
    _write_run_file(b2, "C_V2_free_qwen3_4b_s42.json", t_smoke)

    with pytest.raises(ValueError, match="Cross-batch cell/seed collision"):
        load_run_batches([b1, b2])

    # Non-colliding batches load cleanly and carry distinct _source_batch labels.
    b3 = tmp_path / "exp_v1_frontier_scenC"
    t_kimi = _simple_trace(
        scenario_id="C", mode="V2", model="kimi-k3.1-pro", seed=42, bucket="SUCCESS"
    )
    _write_run_file(b3, "C_V2_free_kimi_s42.json", t_kimi)
    loaded, invalid, names = load_run_batches([b1, b3])
    assert names == ["exp_v1", "exp_v1_frontier_scenC"]
    assert not invalid
    assert {r["_source_batch"] for r in loaded} == {"exp_v1", "exp_v1_frontier_scenC"}

    # aggregate_experiment_runs also rejects cross-batch collision on pre-loaded dicts.
    t_a = dict(t_main, _source_batch="exp_v1", _source_file="a.json")
    t_b = dict(t_smoke, _source_batch="t2_4_smoke_v3", _source_file="b.json")
    with pytest.raises(ValueError, match="Cross-batch cell/seed collision"):
        aggregate_experiment_runs([t_a, t_b])


def test_t33_scope_isolation_excludes_frontier_from_main_and_splits_qps(
    tmp_path: Path,
) -> None:
    b_main = tmp_path / "exp_v1"
    b_front = tmp_path / "exp_v1_frontier_scenC"

    def _round_src(bkt: str, src: str, fqps: float = 0.0) -> dict[str, Any]:
        r = _round(1, bkt, fqps, prompt_tokens=500, completion_tokens=1000, reasoning_tokens=800)
        r["reasoning_tokens_source"] = src
        return r

    # Main model covers A, B, C across V1_resample5 and V2.
    for sid in ("A", "B", "C"):
        for cg in ("free", "template"):
            for seed in (42, 43, 44):
                bkt_v2 = "SUCCESS" if (sid != "C" or seed != 44) else "MEMORY_EXCEEDED"
                bkt_v1 = "SUCCESS" if sid != "C" else "MEMORY_EXCEEDED"
                _write_run_file(
                    b_main,
                    f"{sid}_V2_{cg}_ds_{seed}.json",
                    _make_trace(
                        scenario_id=sid,
                        mode="V2",
                        codegen_mode=cg,
                        model="deepseek-flash",
                        seed=seed,
                        rounds=[_round_src(bkt_v2, "api", 5000.0 if bkt_v2 == "SUCCESS" else 0.0)],
                        extra={"temperature": 0.0, "max_tokens": 12288},
                    ),
                )
                _write_run_file(
                    b_main,
                    f"{sid}_V1r5_{cg}_ds_{seed}.json",
                    _make_trace(
                        scenario_id=sid,
                        mode="V1_resample5",
                        codegen_mode=cg,
                        model="deepseek-flash",
                        seed=seed,
                        rounds=[_round_src(bkt_v1, "api", 4500.0 if bkt_v1 == "SUCCESS" else 0.0)],
                        extra={"temperature": 0.7, "max_tokens": 12288},
                    ),
                )

    # Frontier kimi-k3.1-pro covers ONLY Scenario C (with omitted temp/top_p).
    for cg in ("free", "template"):
        for seed in (42, 43, 44):
            _write_run_file(
                b_front,
                f"C_V2_{cg}_kimi_{seed}.json",
                _make_trace(
                    scenario_id="C",
                    mode="V2",
                    codegen_mode=cg,
                    model="kimi-k3.1-pro",
                    seed=seed,
                    rounds=[_round_src("SUCCESS" if seed == 42 else "MEMORY_EXCEEDED", "api", 1200.0 if seed == 42 else 0.0)],
                    extra={"temperature": None, "top_p": None, "max_tokens": 12288},
                ),
            )
            _write_run_file(
                b_front,
                f"C_V1r5_{cg}_kimi_{seed}.json",
                _make_trace(
                    scenario_id="C",
                    mode="V1_resample5",
                    codegen_mode=cg,
                    model="kimi-k3.1-pro",
                    seed=seed,
                    rounds=[_round_src("MEMORY_EXCEEDED", "api", 0.0)],
                    extra={"temperature": None, "top_p": None, "max_tokens": 12288},
                ),
            )

    fig_dir = tmp_path / "figs"
    rep_dir = tmp_path / "reps"
    bundle = export_report_bundle(
        runs_dirs=[b_main, b_front],
        baselines_dir=BASELINES_DIR if (BASELINES_DIR / "pareto_3k.json").is_file() else tmp_path / "none",
        out_figures_dir=fig_dir,
        out_reports_dir=rep_dir,
        dpi=120,
    )
    agg = bundle["aggregation"]
    assert agg["main_matrix_models"] == ["deepseek-flash"]
    assert agg["frontier_only_models"] == ["kimi-k3.1-pro"]
    assert agg["scope_buckets"]["MAIN_ALL"]["n_valid"] == 36
    assert agg["scope_buckets"]["FRONTIER_C"]["n_valid"] == 12
    assert agg["scope_buckets"]["C_ONLY_ALL"]["n_valid"] == 24

    # Table 2 must contain deepseek-flash, split QPS columns, and NEVER have kimi rows.
    t2_csv = (rep_dir / "table2_ablation_and_economics.csv").read_text(encoding="utf-8")
    assert "Phase1DefaultThreadFQPS" in t2_csv
    assert "ExpV1Omp8FQPSMedian" in t2_csv
    assert "ReasoningSource" in t2_csv
    assert "SamplingRegime" in t2_csv
    t2_data_lines = t2_csv.strip().splitlines()[1:]
    assert not any("kimi-k3.1-pro" in line for line in t2_data_lines)

    # Table 2b must NOT contain any mixed GLOBAL row.
    t2b_csv = (rep_dir / "table2_failure_buckets.csv").read_text(encoding="utf-8")
    assert not any(line.startswith("GLOBAL,") for line in t2b_csv.splitlines()[1:])
    assert any(line.startswith("MAIN_ALL,") for line in t2b_csv.splitlines()[1:])
    assert any(line.startswith("FRONTIER_C,") for line in t2b_csv.splitlines()[1:])
    assert any(line.startswith("C_ONLY_ALL,") for line in t2b_csv.splitlines()[1:])

    # Table 3 must contain both tiers, kimi fixed-sampling disclosure, and +4/+2 deltas.
    t3_csv = (rep_dir / "table3_scenario_c_frontier.csv").read_text(encoding="utf-8")
    assert "kimi-k3.1-pro" in t3_csv
    assert "server-fixed thinking" in t3_csv
    assert "+2/6" in t3_csv
    assert "+4/6" in t3_csv

    # All 4 figures + supplementary CSVs must exist and be non-empty.
    for fn in (
        "fig1_pareto_frontiers.png",
        "fig1_pareto_frontiers.pdf",
        "fig2_ablation_pass_rates.png",
        "fig2_ablation_pass_rates.pdf",
        "fig3_failure_buckets_and_cost.png",
        "fig3_failure_buckets_and_cost.pdf",
        "fig4_frontier_ladder_and_trajectories.png",
        "fig4_frontier_ladder_and_trajectories.pdf",
    ):
        p = fig_dir / fn
        assert p.is_file() and p.stat().st_size > 0, fn
    for sfn in (
        "all_cells_80.csv",
        "failure_buckets_all_cells.csv",
        "scenario_c_ladder_pairs.csv",
        "non_llm_baselines_detail.csv",
    ):
        sp = rep_dir / "supplementary" / sfn
        assert sp.is_file() and sp.stat().st_size > 0, sfn


def test_t33_reasoning_source_and_mutual_exclusive_runs_args(tmp_path: Path) -> None:
    def _r(src: str) -> dict[str, Any]:
        r = _round(1, "MEMORY_EXCEEDED", 0.0, prompt_tokens=100, completion_tokens=500, reasoning_tokens=450)
        r["reasoning_tokens_source"] = src
        return r

    t_est = _make_trace(
        scenario_id="C", mode="V2", model="qwen3:4b", seed=1,
        rounds=[_r("estimated_from_reasoning_field"), _r("exact_empty_content")],
        extra={"temperature": 0.6, "top_p": 0.95, "max_tokens": 8192},
    )
    t_api = _make_trace(
        scenario_id="C", mode="V2", model="deepseek-flash", seed=1,
        rounds=[_r("api")],
        extra={"temperature": 0.0, "max_tokens": 12288},
    )
    agg = aggregate_experiment_runs([t_est, t_api])
    c_est = _find_cell(agg, scenario_id="C", model="qwen3:4b")
    c_api = _find_cell(agg, scenario_id="C", model="deepseek-flash")
    assert c_est["tokens"]["reasoning_tokens_source"] == "est+exact_empty"
    assert c_est["tokens"]["reasoning_tokens_source_is_api_only"] is False
    assert c_api["tokens"]["reasoning_tokens_source"] == "api"
    assert c_api["tokens"]["reasoning_tokens_source_is_api_only"] is True
    assert "T=0.6" in c_est["sampling_regime"]

    with pytest.raises(ValueError, match="not both"):
        export_report_bundle(runs_dir=tmp_path, runs_dirs=[tmp_path])

