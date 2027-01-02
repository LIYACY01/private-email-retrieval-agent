"""Unit tests for scripts/run_experiments.py (Option X matrix scheduler & guards)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_experiments as exp  # noqa: E402
from src.agent_loop import atomic_write_json  # noqa: E402
from src.reporter import export_report_bundle, load_run_traces  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_trace(
    *,
    scenario_id: str = "A",
    mode: str = "V1",
    codegen_mode: str = "free",
    model: str = "qwen3:4b",
    seed: int = 42,
    final_status: str = "COMPLETED",
    final_bucket: str = "SUCCESS",
    total_tokens: int = 1200,
    total_reasoning_tokens: int = 900,
    feasible_qps: float = 15000.0,
) -> dict[str, Any]:
    is_err = final_status in ("INFRA_ERROR", "CONFIG_ERROR")
    best = (
        None
        if is_err
        else {
            "round": 1,
            "strategy_family": "exact",
            "strategy_key": "exact:abc",
            "bucket": final_bucket,
            "feasible_qps": feasible_qps if final_bucket == "SUCCESS" else 0.0,
            "feasible_qps_normalized": 0.65 if final_bucket == "SUCCESS" else 0.0,
            "metrics": {
                "recall_at_10": 0.99,
                "serving_peak_wset_mb": 58.0,
                "build_time_s": 0.01,
                "effective_qps": feasible_qps,
            },
        }
    )
    return {
        "scenario_id": scenario_id,
        "mode": mode,
        "codegen_mode": codegen_mode,
        "provider": "ollama_qwen3_4b" if "qwen3" in model else "cloud",
        "model": model,
        "seed": seed,
        "oracle_best_feasible_qps": 26541.59,
        "rounds_budget": 1 if mode in ("V0", "V1") else 5,
        "rounds": []
        if is_err
        else [
            {
                "round": 1,
                "bucket": final_bucket,
                "feasible_qps": feasible_qps if final_bucket == "SUCCESS" else 0.0,
                "prompt_tokens": 300,
                "completion_tokens": total_tokens - 300,
                "reasoning_tokens": total_reasoning_tokens,
                "total_tokens": total_tokens,
                "llm_latency_s": 1.2,
                "infra_retries": 0,
            }
        ],
        "rounds_used": 0 if is_err else 1,
        "final_status": final_status,
        "final_bucket": final_bucket,
        "infra_error": "timeout" if final_status == "INFRA_ERROR" else None,
        "config_error": "bad key" if final_status == "CONFIG_ERROR" else None,
        "final_best": best,
        "final_last": best,
        "first_success_round": 1 if final_bucket == "SUCCESS" else None,
        "early_stopped": False,
        "regressed_after_success": False,
        "total_prompt_tokens": 300 if not is_err else 0,
        "total_completion_tokens": (total_tokens - 300) if not is_err else 0,
        "total_reasoning_tokens": total_reasoning_tokens if not is_err else 0,
        "total_tokens": total_tokens if not is_err else 0,
        "total_llm_latency_s": 1.2 if not is_err else 0.0,
        "total_infra_retries": 0,
        "created_at_utc": "2027-01-01T00:00:00+00:00",
    }


class FakeProcess:
    def __init__(self, *, exit_after_poll: int | None = None) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self._polls = 0
        self._exit_after_poll = exit_after_poll

    def poll(self) -> int | None:
        self._polls += 1
        if self._exit_after_poll is not None and self._polls >= self._exit_after_poll:
            self.returncode = 1
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class FakeOllamaServer:
    """In-memory mock of Ollama HTTP API + process lifecycle for unit tests."""

    def __init__(
        self,
        *,
        initially_alive: bool = False,
        tags: list[str] | None = None,
        context_length: int = 12288,
        gpu_fraction: float = 1.0,
    ) -> None:
        self.alive = initially_alive
        self.tags = list(tags) if tags is not None else ["qwen3:4b", "qwen3:8b"]
        self.context_length = context_length
        self.gpu_fraction = gpu_fraction
        self.loaded: dict[str, dict[str, Any]] = {}
        self.max_simultaneous_loaded = 0
        self.spawned_envs: list[dict[str, str]] = []
        self.procs: list[FakeProcess] = []
        self.generate_calls: list[dict[str, Any]] = []

    def popen(self, cmd: list[str], *, env: dict[str, str], **kwargs: Any) -> FakeProcess:
        self.spawned_envs.append(dict(env))
        self.alive = True
        proc = FakeProcess()
        self.procs.append(proc)
        return proc

    def crash(self) -> None:
        self.alive = False
        self.loaded.clear()
        if self.procs:
            self.procs[-1].returncode = 1

    def http(
        self,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        if not self.alive:
            raise ConnectionRefusedError("Ollama server is down")
        if url.endswith("/api/version"):
            return {"version": "0.40.26"}
        if url.endswith("/api/tags"):
            return {"models": [{"name": t} for t in self.tags]}
        if url.endswith("/api/ps"):
            return {"models": list(self.loaded.values())}
        if url.endswith("/api/generate"):
            assert payload is not None
            self.generate_calls.append(dict(payload))
            model = str(payload["model"])
            keep_alive = payload.get("keep_alive")
            if keep_alive == 0:
                self.loaded.pop(model, None)
                return {"model": model, "done": True, "done_reason": "unload"}
            size = 4_000_000_000 if "4b" in model else 6_000_000_000
            size_vram = int(round(size * self.gpu_fraction))
            self.loaded[model] = {
                "name": model,
                "model": model,
                "size": size,
                "size_vram": size_vram,
                "context_length": self.context_length,
            }
            self.max_simultaneous_loaded = max(
                self.max_simultaneous_loaded, len(self.loaded)
            )
            return {"model": model, "done": True, "done_reason": "load"}
        raise AssertionError(f"Unexpected URL: {url}")


# ---------------------------------------------------------------------------
# 1. Matrix enumeration, ordering & uniqueness
# ---------------------------------------------------------------------------


def test_full_matrix_enumeration_uniqueness_and_model_grouping(tmp_path: Path) -> None:
    cells = exp.build_experiment_matrix(out_dir=tmp_path)
    # 3 scenarios x 4 modes x 3 models x 2 codegen x 3 seeds = 216
    assert len(cells) == 216
    filenames = [c.filename for c in cells]
    assert len(set(filenames)) == 216

    # Model-outermost grouping: models must appear in 3 contiguous blocks (72 each)
    models_order = [c.model for c in cells]
    transitions = sum(
        1 for a, b in zip(models_order, models_order[1:]) if a != b
    )
    assert transitions == 2
    assert models_order[:72] == ["qwen3:4b"] * 72
    assert models_order[72:144] == ["qwen3:8b"] * 72
    assert models_order[144:] == ["deepseek-flash"] * 72


def test_pilot_defaults_isolate_out_dir_and_cover_all_models_and_codegen() -> None:
    parser = exp.build_parser()
    args = parser.parse_args(["--pilot"])
    resolved = exp.resolve_matrix_args(args)

    assert resolved["out_dir"] == exp.DEFAULT_PILOT_OUT_DIR
    assert resolved["out_dir"] != exp.DEFAULT_OUT_DIR

    cells = exp.build_experiment_matrix(**resolved)
    assert len(cells) == 12
    assert {c.model for c in cells} == {"qwen3:4b", "qwen3:8b", "deepseek-flash"}
    assert {c.codegen_mode for c in cells} == {"free", "template"}
    assert {c.scenario for c in cells} == {"A", "C"}
    assert {c.mode for c in cells} == {"V1"}
    assert {c.seed for c in cells} == {42}


def test_slice_filtering_and_alias_normalization(tmp_path: Path) -> None:
    parser = exp.build_parser()
    args = parser.parse_args(
        [
            "--models",
            "4b,cloud",
            "qwen3:4b",  # duplicate after alias normalization -> deduped
            "--scenarios",
            "c",
            "A",
            "--modes",
            "V1-resamplex5,V2",
            "--codegen-modes",
            "template",
            "--seeds",
            "42,44",
            "--out-dir",
            str(tmp_path),
        ]
    )
    resolved = exp.resolve_matrix_args(args)
    cells = exp.build_experiment_matrix(**resolved)
    # 2 models x 2 scenarios x 1 codegen x 2 modes x 2 seeds = 16
    assert len(cells) == 16
    assert [c.model for c in cells[:8]] == ["qwen3:4b"] * 8
    assert [c.model for c in cells[8:]] == ["deepseek-flash"] * 8
    assert {c.mode for c in cells} == {"V1_resample5", "V2"}
    assert {c.scenario for c in cells} == {"A", "C"}
    assert {c.seed for c in cells} == {42, 44}


def test_invalid_slice_values_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        exp.build_experiment_matrix(out_dir=tmp_path, scenarios=["Z"])
    with pytest.raises(ValueError):
        exp.build_experiment_matrix(out_dir=tmp_path, models=["nonexistent-model"])
    with pytest.raises(ValueError):
        exp.build_experiment_matrix(out_dir=tmp_path, codegen_modes=["invalid"])


# ---------------------------------------------------------------------------
# 2. Resume semantics, status reporting & non-LLM baseline check
# ---------------------------------------------------------------------------


def test_resume_skips_completed_and_reruns_infra_config_and_corrupt(
    tmp_path: Path,
) -> None:
    cells = exp.build_experiment_matrix(
        out_dir=tmp_path,
        scenarios=["A", "C"],
        modes=["V0", "V1", "V2"],
        models=["deepseek-flash"],
        codegen_modes=["free"],
        seeds=[42],
    )
    assert len(cells) == 6
    # Pre-populate 5 cells with different states; leave cell 5 missing.
    # 0: COMPLETED (SUCCESS) -> SKIP
    atomic_write_json(
        cells[0].out_path,
        _make_trace(
            scenario_id=cells[0].scenario,
            mode=cells[0].mode,
            model=cells[0].model,
            final_bucket="SUCCESS",
        ),
    )
    # 1: COMPLETED (MEMORY_EXCEEDED capability failure) -> SKIP
    atomic_write_json(
        cells[1].out_path,
        _make_trace(
            scenario_id=cells[1].scenario,
            mode=cells[1].mode,
            model=cells[1].model,
            final_bucket="MEMORY_EXCEEDED",
        ),
    )
    # 2: INFRA_ERROR -> MUST RERUN
    atomic_write_json(
        cells[2].out_path,
        _make_trace(
            scenario_id=cells[2].scenario,
            mode=cells[2].mode,
            model=cells[2].model,
            final_status="INFRA_ERROR",
            final_bucket="INFRA_ERROR",
        ),
    )
    # 3: CONFIG_ERROR -> MUST RERUN
    atomic_write_json(
        cells[3].out_path,
        _make_trace(
            scenario_id=cells[3].scenario,
            mode=cells[3].mode,
            model=cells[3].model,
            final_status="CONFIG_ERROR",
            final_bucket="CONFIG_ERROR",
        ),
    )
    # 4: CORRUPT JSON -> MUST RERUN
    cells[4].out_path.write_text("{broken json", encoding="utf-8")

    # Check status before resume
    status_before = exp.inspect_matrix_status(cells)
    assert status_before["counts"]["completed"] == 2
    assert status_before["counts"]["missing"] == 1
    assert status_before["counts"]["infra_error"] == 1
    assert status_before["counts"]["config_error"] == 1
    assert status_before["counts"]["corrupt_or_invalid"] == 1
    assert status_before["counts"]["remaining"] == 4

    executed_files: list[str] = []

    def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        out_p = Path(kwargs["out_path"])
        executed_files.append(out_p.name)
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=kwargs["mode"],
            codegen_mode=kwargs["codegen_mode"],
            model=kwargs["model"],
            seed=kwargs["seed"],
            final_bucket="SUCCESS",
        )
        atomic_write_json(out_p, trace)
        return trace

    res = exp.run_matrix(
        cells,
        out_dir=tmp_path,
        resume=True,
        run_agent_fn=fake_run_agent,
        log_fn=lambda _m: None,
    )
    assert res["exit_code"] == 0
    assert res["skipped"] == 2
    assert res["executed"] == 4
    assert executed_files == [c.filename for c in cells[2:]]

    status_after = exp.inspect_matrix_status(cells)
    assert status_after["counts"]["completed"] == 6
    assert status_after["counts"]["remaining"] == 0


def test_verify_non_llm_baselines_passes_on_frozen_file_and_detects_missing(
    tmp_path: Path,
) -> None:
    ok_res = exp.verify_non_llm_baselines()
    assert ok_res["ok"] is True
    assert set(ok_res["scenarios"]) == {"A", "B", "C"}

    missing_res = exp.verify_non_llm_baselines(tmp_path / "does_not_exist.json")
    assert missing_res["ok"] is False
    assert missing_res["errors"]


# ---------------------------------------------------------------------------
# 3. Circuit Breaker (Guard c)
# ---------------------------------------------------------------------------


def test_circuit_breaker_config_and_infra_streaks_and_resets() -> None:
    cb = exp.CircuitBreaker(
        max_consecutive_config_errors=3, max_consecutive_infra_errors=5
    )
    # 2 CONFIG_ERRORs then a normal capability failure -> resets streak
    assert cb.record("CONFIG_ERROR", "CONFIG_ERROR") is False
    assert cb.record("CONFIG_ERROR", "CONFIG_ERROR") is False
    assert cb.record("COMPLETED", "MEMORY_EXCEEDED") is False
    assert cb.consecutive_config_errors == 0

    # 3 consecutive CONFIG_ERRORs -> trips with exit code 3
    assert cb.record("CONFIG_ERROR", "CONFIG_ERROR") is False
    assert cb.record("CONFIG_ERROR", "CONFIG_ERROR") is False
    assert cb.record("CONFIG_ERROR", "CONFIG_ERROR") is True
    assert cb.tripped is True
    assert cb.trip_exit_code == 3

    # 5 consecutive INFRA_ERRORs -> trips with exit code 2
    cb2 = exp.CircuitBreaker(
        max_consecutive_config_errors=3, max_consecutive_infra_errors=5
    )
    for _ in range(4):
        assert cb2.record("INFRA_ERROR", "INFRA_ERROR") is False
    assert cb2.record("INFRA_ERROR", "INFRA_ERROR") is True
    assert cb2.tripped is True
    assert cb2.trip_exit_code == 2


def test_run_matrix_halts_safely_on_circuit_breaker(tmp_path: Path) -> None:
    cells = exp.build_experiment_matrix(
        out_dir=tmp_path,
        scenarios=["A", "B", "C"],
        modes=["V0", "V1"],
        models=["deepseek-flash"],
        codegen_modes=["free"],
        seeds=[42],
    )
    assert len(cells) == 6
    calls = 0

    def always_config_error(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=kwargs["mode"],
            model=kwargs["model"],
            final_status="CONFIG_ERROR",
            final_bucket="CONFIG_ERROR",
        )
        atomic_write_json(Path(kwargs["out_path"]), trace)
        return trace

    res = exp.run_matrix(
        cells,
        out_dir=tmp_path,
        resume=False,
        max_consecutive_config_errors=3,
        run_agent_fn=always_config_error,
        log_fn=lambda _m: None,
    )
    assert calls == 3
    assert res["circuit_breaker_tripped"] is True
    assert res["exit_code"] == 3
    assert res["config_errors"] == 3


# ---------------------------------------------------------------------------
# 4. OllamaManager Guards (a) & (b): auto-start, /api/ps verify, restart, unload
# ---------------------------------------------------------------------------


def test_ollama_manager_autostart_verify_crash_restart_and_model_switch(
    tmp_path: Path,
) -> None:
    server = FakeOllamaServer(
        initially_alive=False,
        tags=["qwen3:4b", "qwen3:8b"],
        context_length=12288,
        gpu_fraction=1.0,
    )
    mgr = exp.OllamaManager(
        base_url="http://127.0.0.1:11434/v1",
        ollama_bin="fake-ollama",
        models_dir="fake-models-dir",
        log_path=tmp_path / "ollama.log",
        http_fn=server.http,
        popen_fn=server.popen,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )

    # 1. Auto-start + load + verify qwen3:4b
    info_4b = mgr.ensure_model_ready("qwen3:4b")
    assert mgr.restarts == 1
    assert info_4b["context_length"] == 12288
    assert info_4b["gpu_pct"] == 100.0
    env0 = server.spawned_envs[0]
    assert env0["OLLAMA_CONTEXT_LENGTH"] == "12288"
    assert env0["OLLAMA_FLASH_ATTENTION"] == "1"
    assert env0["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    assert env0["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert env0["OLLAMA_MODELS"] == "fake-models-dir"

    # 2. Switch qwen3:4b -> qwen3:8b MUST unload 4b before loading 8b
    info_8b = mgr.ensure_model_ready("qwen3:8b")
    assert info_8b["context_length"] == 12288
    assert info_8b["gpu_pct"] == 100.0
    assert server.max_simultaneous_loaded == 1
    assert mgr.unloads >= 1
    assert "qwen3:4b" not in server.loaded
    assert "qwen3:8b" in server.loaded

    # 3. Simulate mid-run Ollama crash -> next per-cell healthcheck auto-restarts!
    server.crash()
    info_8b_restarted = mgr.ensure_model_ready("qwen3:8b")
    assert mgr.restarts == 2
    assert info_8b_restarted["loaded_now"] is True
    assert info_8b_restarted["context_length"] == 12288

    # 4. Stop cleans up VRAM and terminates managed process
    mgr.stop()
    assert server.loaded == {}
    assert server.procs[-1].terminated is True


def test_ollama_manager_rejects_short_context_or_partial_gpu(tmp_path: Path) -> None:
    # Context too small (4096 < 12288)
    bad_ctx_server = FakeOllamaServer(
        initially_alive=True,
        tags=["qwen3:4b"],
        context_length=4096,
        gpu_fraction=1.0,
    )
    mgr_ctx = exp.OllamaManager(
        ollama_bin="fake-ollama",
        log_path=tmp_path / "ollama1.log",
        http_fn=bad_ctx_server.http,
        popen_fn=bad_ctx_server.popen,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    with pytest.raises(exp.OllamaVerificationError, match="context_length=4096"):
        mgr_ctx.ensure_model_ready("qwen3:4b")
    assert bad_ctx_server.loaded == {}

    # Partial CPU offload (gpu_pct = 80% < 100%)
    bad_gpu_server = FakeOllamaServer(
        initially_alive=True,
        tags=["qwen3:8b"],
        context_length=12288,
        gpu_fraction=0.80,
    )
    mgr_gpu = exp.OllamaManager(
        ollama_bin="fake-ollama",
        log_path=tmp_path / "ollama2.log",
        http_fn=bad_gpu_server.http,
        popen_fn=bad_gpu_server.popen,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    with pytest.raises(exp.OllamaVerificationError, match="gpu_pct=80.00%"):
        mgr_gpu.ensure_model_ready("qwen3:8b")
    assert bad_gpu_server.loaded == {}


def test_run_matrix_unloads_local_vram_before_cloud_and_integrates_with_reporter(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "pilot_runs"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"

    cells = exp.build_experiment_matrix(
        out_dir=runs_dir,
        scenarios=["A"],
        modes=["V1"],
        models=["qwen3:4b", "qwen3:8b", "deepseek-flash"],
        codegen_modes=["free", "template"],
        seeds=[42],
    )
    server = FakeOllamaServer(initially_alive=False, tags=["qwen3:4b", "qwen3:8b"])
    mgr = exp.OllamaManager(
        ollama_bin="fake-ollama",
        log_path=tmp_path / "ollama.log",
        http_fn=server.http,
        popen_fn=server.popen,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    vram_state_during_cloud: list[dict[str, Any]] = []

    def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        if kwargs["model"] == "deepseek-flash":
            vram_state_during_cloud.append(dict(server.loaded))
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=kwargs["mode"],
            codegen_mode=kwargs["codegen_mode"],
            model=kwargs["model"],
            seed=kwargs["seed"],
            final_bucket="SUCCESS",
        )
        atomic_write_json(Path(kwargs["out_path"]), trace)
        return trace

    res = exp.run_matrix(
        cells,
        out_dir=runs_dir,
        resume=False,
        ollama_manager=mgr,
        run_agent_fn=fake_run_agent,
        log_fn=lambda _m: None,
    )
    assert res["exit_code"] == 0
    assert res["executed"] == 6
    assert server.max_simultaneous_loaded == 1
    # VRAM must already be empty when cloud cells run
    assert vram_state_during_cloud == [{}, {}]
    # Progress JSONL must exist and must NOT pollute reporter.load_run_traces
    assert (runs_dir / exp.PROGRESS_LOG_FILENAME).is_file()

    loaded, invalid = load_run_traces(runs_dir)
    assert len(loaded) == 6
    assert invalid == []

    bundle = export_report_bundle(
        runs_dir=runs_dir,
        out_figures_dir=fig_dir,
        out_reports_dir=rep_dir,
        dpi=100,
    )
    assert bundle["has_llm_runs"] is True
    assert bundle["aggregation"]["exclusion_counts"]["valid_runs"] == 6
    assert bundle["aggregation"]["exclusion_counts"]["excluded_total"] == 0
    assert bundle["warnings"] == []
    for rel_key in (
        "fig1_pareto_frontiers_png",
        "fig2_ablation_pass_rates_png",
        "fig3_failure_buckets_and_cost_png",
        "table1_channel2_bm25_md",
        "table2_ablation_and_economics_md",
        "table2_failure_buckets_md",
    ):
        assert bundle["artifacts"][rel_key] is not None


def test_cli_dry_run_and_check_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_dry = exp.main(["--pilot", "--dry-run", "--out-dir", str(tmp_path)])
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "Planned 12 cell(s)" in out_dry
    assert "model switch: qwen3:4b -> qwen3:8b" in out_dry
    assert "model switch: qwen3:8b -> deepseek-flash" in out_dry

    rc_stat = exp.main(["--pilot", "--check-status", "--out-dir", str(tmp_path)])
    assert rc_stat == 0
    out_stat = capsys.readouterr().out
    assert "completed=0/12" in out_stat
    assert "missing=12" in out_stat


# ---------------------------------------------------------------------------
# 5. WindowsKeepAwake & --staged auto-audited 3-stage overnight pipeline
# ---------------------------------------------------------------------------


def test_windows_keep_awake_sets_and_releases_execution_state() -> None:
    calls: list[int] = []

    def fake_set_state(flags: int) -> int:
        calls.append(flags)
        return 1

    with exp.WindowsKeepAwake(
        enabled=True,
        platform_name="win32",
        set_state_fn=fake_set_state,
        log_fn=lambda _m: None,
    ) as guard:
        assert guard.active is True
    assert guard.active is False
    assert calls == [
        exp.ES_CONTINUOUS | exp.ES_SYSTEM_REQUIRED,
        exp.ES_CONTINUOUS,
    ]

    # Disabled mode must make zero calls
    calls.clear()
    with exp.WindowsKeepAwake(
        enabled=False,
        platform_name="win32",
        set_state_fn=fake_set_state,
        log_fn=lambda _m: None,
    ) as guard_off:
        assert guard_off.active is False
    assert calls == []


def test_staged_matrix_auto_audits_heals_infra_and_isolates_stage_errors(
    tmp_path: Path,
) -> None:
    # Default --staged model order is cloud -> qwen3:4b -> qwen3:8b
    parser = exp.build_parser()
    args = parser.parse_args(["--staged"])
    resolved = exp.resolve_matrix_args(args)
    assert resolved["models"] == ["deepseek-flash", "qwen3:4b", "qwen3:8b"]

    cells = exp.build_experiment_matrix(
        out_dir=tmp_path,
        scenarios=["A"],
        modes=["V0", "V1", "V2"],
        models=["deepseek-flash", "qwen3:4b", "qwen3:8b"],
        codegen_modes=["template"],
        seeds=[42],
    )
    assert len(cells) == 9  # 3 per stage

    # Simulate:
    # - Stage 1 (deepseek-flash): trips CONFIG_ERROR x 3 -> isolated! Must NOT block Stages 2 & 3.
    # - Stage 2 (qwen3:4b): 1st cell fails once with INFRA_ERROR, then succeeds on auto-retry pass!
    # - Stage 3 (qwen3:8b): all 3 succeed on first pass.
    q4_v0_attempts = 0
    servers: list[FakeOllamaServer] = []

    def make_mgr() -> exp.OllamaManager:
        srv = FakeOllamaServer(initially_alive=False, tags=["qwen3:4b", "qwen3:8b"])
        servers.append(srv)
        return exp.OllamaManager(
            ollama_bin="fake-ollama",
            log_path=tmp_path / f"ollama_{len(servers)}.log",
            http_fn=srv.http,
            popen_fn=srv.popen,
            sleep_fn=lambda _s: None,
            log_fn=lambda _m: None,
        )

    def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        nonlocal q4_v0_attempts
        model = kwargs["model"]
        mode = kwargs["mode"]
        out_p = Path(kwargs["out_path"])
        if model == "deepseek-flash":
            trace = _make_trace(
                scenario_id=kwargs["scenario_id"],
                mode=mode,
                codegen_mode=kwargs["codegen_mode"],
                model=model,
                seed=kwargs["seed"],
                final_status="CONFIG_ERROR",
                final_bucket="CONFIG_ERROR",
            )
            atomic_write_json(out_p, trace)
            return trace
        if model == "qwen3:4b" and mode == "V0":
            q4_v0_attempts += 1
            if q4_v0_attempts == 1:
                trace = _make_trace(
                    scenario_id=kwargs["scenario_id"],
                    mode=mode,
                    codegen_mode=kwargs["codegen_mode"],
                    model=model,
                    seed=kwargs["seed"],
                    final_status="INFRA_ERROR",
                    final_bucket="INFRA_ERROR",
                )
                atomic_write_json(out_p, trace)
                return trace
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=mode,
            codegen_mode=kwargs["codegen_mode"],
            model=model,
            seed=kwargs["seed"],
            final_bucket="SUCCESS",
        )
        atomic_write_json(out_p, trace)
        return trace

    res = exp.run_staged_matrix(
        cells,
        out_dir=tmp_path,
        resume=True,
        ollama_manager_factory=make_mgr,
        stage_retry_passes=1,
        stage_retry_cooldown_s=0.0,
        run_agent_fn=fake_run_agent,
        log_fn=lambda _m: None,
        sleep_fn=lambda _s: None,
        keep_awake=False,
    )
    assert len(res["stages"]) == 3
    # Stage 1 failed (isolated), Stage 2 auto-healed via retry pass, Stage 3 passed cleanly
    assert res["stages"][0]["model"] == "deepseek-flash"
    assert res["stages"][0]["status"] == "INCOMPLETE"
    assert res["stages"][0]["config_error"] == 3
    assert res["stages"][1]["model"] == "qwen3:4b"
    assert res["stages"][1]["status"] == "PASS"
    assert res["stages"][1]["retry_passes_used"] == 1
    assert res["stages"][2]["model"] == "qwen3:8b"
    assert res["stages"][2]["status"] == "PASS"
    assert res["stages"][2]["retry_passes_used"] == 0
    assert res["final_status"]["counts"]["completed"] == 6
    assert res["exit_code"] == 3  # Stage 1 still has config errors
    # Every local Ollama manager stopped cleanly leaving VRAM empty
    assert all(srv.loaded == {} for srv in servers)


def test_opencode_frontier_model_specs_and_24_cell_slice(tmp_path: Path) -> None:
    spec = exp.resolve_model_spec("kimi-k3.1-pro")
    assert spec.model == "kimi-k3.1-pro"
    assert spec.provider == "opencode"
    assert spec.is_local is False
    assert exp.resolve_model_spec("kimi") == spec
    assert exp.resolve_model_spec("glm-5.3").provider == "opencode"

    # Default Option X matrix remains 216 cells untouched
    default_cells = exp.build_experiment_matrix(out_dir=tmp_path)
    assert len(default_cells) == 216

    # Targeted Scenario C frontier matrix = 24 cells
    frontier_cells = exp.build_experiment_matrix(
        out_dir=tmp_path,
        scenarios=("C",),
        models=("kimi-k3.1-pro",),
    )
    assert len(frontier_cells) == 24
    assert all(c.provider == "opencode" and not c.is_local for c in frontier_cells)


def test_sampling_override_defaults_none_and_forwards_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = exp.build_parser()
    args_default = parser.parse_args(["--pilot"])
    assert args_default.temperature is None
    assert args_default.top_p is None

    args_override = parser.parse_args(
        [
            "--models",
            "deepseek-flash",
            "--scenarios",
            "C",
            "--modes",
            "V2",
            "--seeds",
            "42",
            "--temperature",
            "0.6",
            "--top-p",
            "0.95",
        ]
    )
    assert args_override.temperature == pytest.approx(0.6)
    assert args_override.top_p == pytest.approx(0.95)

    seen_calls: list[tuple[Any, Any]] = []

    def fake_run_agent(**kwargs: Any) -> dict[str, Any]:
        seen_calls.append((kwargs.get("temperature"), kwargs.get("top_p")))
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=kwargs["mode"],
            codegen_mode=kwargs["codegen_mode"],
            model=kwargs["model"],
            seed=kwargs["seed"],
            final_bucket="SUCCESS",
        )
        atomic_write_json(Path(kwargs["out_path"]), trace)
        return trace

    def _cells(sub: str) -> list[exp.ExperimentCell]:
        return exp.build_experiment_matrix(
            out_dir=tmp_path / sub,
            scenarios=("C",),
            modes=("V2",),
            models=("deepseek-flash",),
            codegen_modes=("free", "template"),
            seeds=(42,),
        )

    # Default run_matrix passes (None, None)
    exp.run_matrix(
        _cells("def"),
        out_dir=tmp_path / "def",
        resume=False,
        run_agent_fn=fake_run_agent,
        log_fn=lambda _m: None,
        keep_awake=False,
    )
    assert seen_calls == [(None, None), (None, None)]

    # Explicit override forwarded in run_matrix
    seen_calls.clear()
    exp.run_matrix(
        _cells("ovr"),
        out_dir=tmp_path / "ovr",
        resume=False,
        temperature=0.6,
        top_p=0.95,
        run_agent_fn=fake_run_agent,
        log_fn=lambda _m: None,
        keep_awake=False,
    )
    assert seen_calls == [(0.6, 0.95), (0.6, 0.95)]

    # Explicit override forwarded across staged initial + retry pass
    seen_calls.clear()
    attempts = {"count": 0}

    def flaky_run_agent(**kwargs: Any) -> dict[str, Any]:
        seen_calls.append((kwargs.get("temperature"), kwargs.get("top_p")))
        attempts["count"] += 1
        is_first = attempts["count"] == 1
        trace = _make_trace(
            scenario_id=kwargs["scenario_id"],
            mode=kwargs["mode"],
            codegen_mode=kwargs["codegen_mode"],
            model=kwargs["model"],
            seed=kwargs["seed"],
            final_status="INFRA_ERROR" if is_first else "COMPLETED",
            final_bucket="INFRA_ERROR" if is_first else "SUCCESS",
        )
        atomic_write_json(Path(kwargs["out_path"]), trace)
        return trace

    staged_res = exp.run_staged_matrix(
        _cells("staged_ovr"),
        out_dir=tmp_path / "staged_ovr",
        resume=True,
        temperature=0.6,
        top_p=0.95,
        stage_retry_passes=1,
        stage_retry_cooldown_s=0.0,
        run_agent_fn=flaky_run_agent,
        log_fn=lambda _m: None,
        sleep_fn=lambda _s: None,
        keep_awake=False,
    )
    assert staged_res["exit_code"] == 0
    assert seen_calls == [(0.6, 0.95), (0.6, 0.95), (0.6, 0.95)]

    # CLI main() forwards parsed overrides to run_matrix
    captured: dict[str, Any] = {}

    def fake_run_matrix(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured["temperature"] = kwargs.get("temperature")
        captured["top_p"] = kwargs.get("top_p")
        return {"exit_code": 0}

    monkeypatch.setattr(exp, "run_matrix", fake_run_matrix)
    rc = exp.main(
        [
            "--models",
            "deepseek-flash",
            "--scenarios",
            "C",
            "--modes",
            "V2",
            "--seeds",
            "42",
            "--temperature",
            "0.6",
            "--top-p",
            "0.95",
            "--out-dir",
            str(tmp_path / "cli"),
        ]
    )
    assert rc == 0
    assert captured == {"temperature": 0.6, "top_p": 0.95}

    # CLI --dry-run prints sampling override note cleanly
    rc_dry = exp.main(
        [
            "--models",
            "deepseek-flash",
            "--scenarios",
            "C",
            "--modes",
            "V2",
            "--seeds",
            "42",
            "--temperature",
            "0.6",
            "--top-p",
            "0.95",
            "--dry-run",
            "--out-dir",
            str(tmp_path / "cli"),
        ]
    )
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "temperature=0.6, top_p=0.95" in out_dry


def test_ts2_slice_counts() -> None:
    slice1 = exp.build_experiment_matrix(
        out_dir=Path("outputs/runs/exp_v1_supp_ds_t06_scenC"),
        scenarios=("C",),
        modes=("V2",),
        models=("deepseek-flash",),
        codegen_modes=("free", "template"),
        seeds=tuple(range(42, 52)),
    )
    assert len(slice1) == 20

    slice2 = exp.build_experiment_matrix(
        out_dir=Path("outputs/runs/exp_v1_supp_scenC_ext"),
        scenarios=("C",),
        modes=("V0", "V1", "V1_resample5", "V2"),
        models=("deepseek-flash",),
        codegen_modes=("free", "template"),
        seeds=tuple(range(45, 52)),
    )
    assert len(slice2) == 56

