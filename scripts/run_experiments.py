"""Controlled experiment matrix scheduler for Option X (SPEC.md v1.0.3).

Manages the full Option X matrix:
    3 scenarios (A, B, C)
  x 4 LLM modes (V0, V1, V1_resample5, V2)
  x 3 reasoning models (qwen3:4b, qwen3:8b, deepseek-flash)
  x 2 codegen modes (free, template)
  x 3 repeats (seeds 42, 43, 44)
  = 216 LLM cells (+ verification of outputs/baselines/non_llm_baselines.json).

Built-in unattended overnight guards:
  (a) Managed local Ollama server lifecycle: if local Ollama is not reachable,
      auto-starts `ollama serve` with OLLAMA_CONTEXT_LENGTH=12288,
      OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0,
      OLLAMA_MAX_LOADED_MODELS=1 (inheriting OLLAMA_MODELS from env/.env),
      and strictly verifies via /api/ps that context_length >= 12288 and
      gpu_pct == 100%.
  (b) Per-cell 1-second healthcheck before every local cell (auto-restarts
      managed Ollama if it crashed) + forced VRAM unload (/api/generate with
      keep_alive=0, verified empty via /api/ps) before switching models so two
      local models never coexist on an 8 GB GPU.
  (c) Circuit breaker: stops safely on 3 consecutive CONFIG_ERROR cells
      (exit code 3) or 5 consecutive INFRA_ERROR cells (exit code 2).
  (d) Atomic per-cell JSON persistence (via src.agent_loop.run_agent), 1-line
      flushed progress output with ETA, and append-only JSONL progress log
      (runner_progress.jsonl, never *.json so src/reporter.py ignores it).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_loop import (  # noqa: E402
    default_llm_timeout_for_provider,
    default_max_tokens_for_provider,
    is_completed_run,
    normalize_mode,
    resolve_llm_config,
    run_agent,
    sanitize_trace_text,
)
from src.baselines import FAILURE_BUCKETS  # noqa: E402

# ---------------------------------------------------------------------------
# Matrix defaults (Option X — SPEC.md v1.0.3)
# ---------------------------------------------------------------------------

CANONICAL_SCENARIOS: tuple[str, ...] = ("A", "B", "C")
CANONICAL_MODES: tuple[str, ...] = ("V0", "V1", "V1_resample5", "V2")
CANONICAL_MODELS: tuple[str, ...] = ("qwen3:4b", "qwen3:8b", "deepseek-flash")
STAGED_DEFAULT_MODELS: tuple[str, ...] = ("deepseek-flash", "qwen3:4b", "qwen3:8b")
CANONICAL_CODEGEN_MODES: tuple[str, ...] = ("free", "template")
CANONICAL_SEEDS: tuple[int, ...] = (42, 43, 44)

# Representative ~10-15 min pilot covering both 3k (A) & 30k (C), all 3 models,
# and both free & template modes (1-round V1 for bounded runtime & cost check).
PILOT_SCENARIOS: tuple[str, ...] = ("A", "C")
PILOT_MODES: tuple[str, ...] = ("V1",)
PILOT_MODELS: tuple[str, ...] = ("qwen3:4b", "qwen3:8b", "deepseek-flash")
PILOT_CODEGEN_MODES: tuple[str, ...] = ("free", "template")
PILOT_SEEDS: tuple[int, ...] = (42,)

DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "runs" / "exp_v1"
DEFAULT_PILOT_OUT_DIR = REPO_ROOT / "outputs" / "runs" / "pilot_t3_1"
DEFAULT_NON_LLM_BASELINES_PATH = (
    REPO_ROOT / "outputs" / "baselines" / "non_llm_baselines.json"
)
DEFAULT_OLLAMA_LOG_PATH = REPO_ROOT / ".local_data" / "ollama_managed.log"

DEFAULT_OLLAMA_CONTEXT_LENGTH = 12288
DEFAULT_OLLAMA_FLASH_ATTENTION = "1"
DEFAULT_OLLAMA_KV_CACHE_TYPE = "q8_0"
DEFAULT_MIN_GPU_PCT = 99.9
DEFAULT_OLLAMA_KEEP_ALIVE = "15m"
DEFAULT_HEALTH_TIMEOUT_S = 1.0
DEFAULT_STARTUP_TIMEOUT_S = 30.0
DEFAULT_LOAD_TIMEOUT_S = 180.0
DEFAULT_UNLOAD_TIMEOUT_S = 15.0

DEFAULT_MAX_CONSECUTIVE_CONFIG_ERRORS = 3
DEFAULT_MAX_CONSECUTIVE_INFRA_ERRORS = 5
DEFAULT_STAGE_RETRY_PASSES = 1
DEFAULT_STAGE_RETRY_COOLDOWN_S = 30.0
PROGRESS_LOG_FILENAME = "runner_progress.jsonl"

# Windows SetThreadExecutionState flags (prevent idle sleep/hibernation; allow screen off)
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class WindowsKeepAwake:
    """Native Windows sleep/hibernation inhibitor via SetThreadExecutionState.

    Raises ES_CONTINUOUS | ES_SYSTEM_REQUIRED while active so Windows will not
    auto-sleep or hibernate during overnight runs (display may still turn off),
    and restores ES_CONTINUOUS cleanly on exit. No-op on non-Windows platforms
    or when disabled.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        platform_name: str | None = None,
        set_state_fn: Callable[[int], Any] | None = None,
        log_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._platform = platform_name if platform_name is not None else sys.platform
        self._set_state_fn = set_state_fn
        self._log = log_fn or (lambda msg: print(msg, flush=True))
        self.active = False

    def _call_set_state(self, flags: int) -> bool:
        if self._set_state_fn is not None:
            res = self._set_state_fn(int(flags))
            return bool(res) if res is not None else True
        if self._platform != "win32":
            return False
        try:
            kernel32 = getattr(ctypes, "windll", None)
            if kernel32 is None:
                return False
            res = kernel32.kernel32.SetThreadExecutionState(int(flags))
            return bool(res)
        except Exception:
            return False

    def __enter__(self) -> "WindowsKeepAwake":
        if not self.enabled:
            return self
        if self._platform != "win32" and self._set_state_fn is None:
            return self
        if self._call_set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            self.active = True
            self._log(
                "[power] Windows keep-awake enabled "
                "(ES_CONTINUOUS | ES_SYSTEM_REQUIRED; display may still sleep)"
            )
        else:
            self._log("[power] WARNING: SetThreadExecutionState returned 0")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.active:
            self._call_set_state(ES_CONTINUOUS)
            self.active = False
            self._log("[power] Windows keep-awake released (normal sleep restored)")


# ---------------------------------------------------------------------------
# Data models & resolution helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    model: str
    provider: str
    is_local: bool


_MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen3:4b": ModelSpec(
        model="qwen3:4b", provider="ollama_qwen3_4b", is_local=True
    ),
    "qwen3:8b": ModelSpec(
        model="qwen3:8b", provider="ollama_qwen3_8b", is_local=True
    ),
    "deepseek-flash": ModelSpec(
        model="deepseek-flash", provider="cloud", is_local=False
    ),
    "kimi-k3.1-pro": ModelSpec(
        model="kimi-k3.1-pro", provider="opencode", is_local=False
    ),
    "kimi-k3.2-flash": ModelSpec(
        model="kimi-k3.2-flash", provider="opencode", is_local=False
    ),
    "glm-5.3": ModelSpec(
        model="glm-5.3", provider="opencode", is_local=False
    ),
    "glm-5.4": ModelSpec(
        model="glm-5.4", provider="opencode", is_local=False
    ),
    "qwen2.5-coder:7b": ModelSpec(
        model="qwen2.5-coder:7b", provider="ollama_7b", is_local=True
    ),
    "qwen2.5-coder:3b": ModelSpec(
        model="qwen2.5-coder:3b", provider="ollama_3b", is_local=True
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "qwen3:4b": "qwen3:4b",
    "qwen3_4b": "qwen3:4b",
    "ollama_qwen3_4b": "qwen3:4b",
    "4b": "qwen3:4b",
    "qwen3:8b": "qwen3:8b",
    "qwen3_8b": "qwen3:8b",
    "ollama_qwen3_8b": "qwen3:8b",
    "8b": "qwen3:8b",
    "deepseek-flash": "deepseek-flash",
    "deepseek_flash": "deepseek-flash",
    "cloud": "deepseek-flash",
    "flash": "deepseek-flash",
    "kimi-k3.1-pro": "kimi-k3.1-pro",
    "kimi_k3.1_pro": "kimi-k3.1-pro",
    "k3.1-pro": "kimi-k3.1-pro",
    "kimi": "kimi-k3.1-pro",
    "kimi-k3.2-flash": "kimi-k3.2-flash",
    "kimi_k3.2_flash": "kimi-k3.2-flash",
    "glm-5.3": "glm-5.3",
    "glm_5.3": "glm-5.3",
    "glm-5.4": "glm-5.4",
    "glm_5.4": "glm-5.4",
    "qwen2.5-coder:7b": "qwen2.5-coder:7b",
    "qwen2.5-coder_7b": "qwen2.5-coder:7b",
    "ollama_7b": "qwen2.5-coder:7b",
    "7b": "qwen2.5-coder:7b",
    "qwen2.5-coder:3b": "qwen2.5-coder:3b",
    "qwen2.5-coder_3b": "qwen2.5-coder:3b",
    "ollama_3b": "qwen2.5-coder:3b",
    "3b": "qwen2.5-coder:3b",
}


def resolve_model_spec(raw: str) -> ModelSpec:
    """Resolve a canonical model name or alias to its ``ModelSpec``."""
    key = str(raw or "").strip().lower()
    canonical = _MODEL_ALIASES.get(key)
    if canonical is not None:
        return _MODEL_SPECS[canonical]
    valid = ", ".join(sorted(_MODEL_SPECS))
    raise ValueError(f"Unsupported model {raw!r}. Supported models: {valid}")


def safe_model_name(model: str | None) -> str:
    """Filename-safe model slug aligned with scripts/run_agent.py."""
    raw = str(model or "unknown").strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    return cleaned.strip("._") or "unknown"


def cell_filename(
    scenario: str, mode: str, codegen_mode: str, model: str, seed: int
) -> str:
    """Deterministic unique filename per matrix cell (flat inside out_dir)."""
    return (
        f"{scenario}_{mode}_{codegen_mode}_{safe_model_name(model)}_s{int(seed)}.json"
    )


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        return path.name


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "n/a"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _split_cli_tokens(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    tokens: list[str] = []
    for item in values:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _dedupe_preserve_order(items: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


@dataclass(frozen=True)
class ExperimentCell:
    scenario: str
    mode: str
    codegen_mode: str
    model: str
    provider: str
    is_local: bool
    seed: int
    filename: str
    out_path: Path


def build_experiment_matrix(
    *,
    out_dir: Path | str,
    scenarios: Sequence[str] = CANONICAL_SCENARIOS,
    modes: Sequence[str] = CANONICAL_MODES,
    models: Sequence[str] = CANONICAL_MODELS,
    codegen_modes: Sequence[str] = CANONICAL_CODEGEN_MODES,
    seeds: Sequence[int] = CANONICAL_SEEDS,
) -> list[ExperimentCell]:
    """Build the ordered experiment cell list (model-outermost for VRAM hygiene)."""
    out_path_dir = Path(out_dir)

    norm_scenarios: list[str] = []
    for raw_sc in scenarios:
        sc = str(raw_sc).strip().upper()
        if sc not in CANONICAL_SCENARIOS:
            raise ValueError(
                f"Invalid scenario {raw_sc!r}; expected one of {CANONICAL_SCENARIOS}"
            )
        norm_scenarios.append(sc)
    norm_scenarios = _dedupe_preserve_order(norm_scenarios)

    norm_modes = _dedupe_preserve_order([normalize_mode(m) for m in modes])

    norm_specs: list[ModelSpec] = []
    seen_models: set[str] = set()
    for raw_model in models:
        spec = resolve_model_spec(raw_model)
        if spec.model not in seen_models:
            seen_models.add(spec.model)
            norm_specs.append(spec)

    norm_codegen: list[str] = []
    for raw_cg in codegen_modes:
        cg = str(raw_cg).strip().lower()
        if cg not in CANONICAL_CODEGEN_MODES:
            raise ValueError(
                f"Invalid codegen_mode {raw_cg!r}; expected one of {CANONICAL_CODEGEN_MODES}"
            )
        norm_codegen.append(cg)
    norm_codegen = _dedupe_preserve_order(norm_codegen)

    norm_seeds: list[int] = []
    for raw_seed in seeds:
        if isinstance(raw_seed, bool):
            raise ValueError(f"Invalid seed: {raw_seed!r}")
        norm_seeds.append(int(raw_seed))
    norm_seeds = _dedupe_preserve_order(norm_seeds)

    cells: list[ExperimentCell] = []
    seen_filenames: set[str] = set()
    # Model is strictly outermost so local models run contiguously with a single
    # VRAM unload/reload between qwen3:4b and qwen3:8b.
    for spec in norm_specs:
        for sc in norm_scenarios:
            for cg in norm_codegen:
                for mode in norm_modes:
                    for seed in norm_seeds:
                        fname = cell_filename(sc, mode, cg, spec.model, seed)
                        if fname in seen_filenames:
                            raise RuntimeError(
                                f"Duplicate cell filename detected: {fname}"
                            )
                        seen_filenames.add(fname)
                        cells.append(
                            ExperimentCell(
                                scenario=sc,
                                mode=mode,
                                codegen_mode=cg,
                                model=spec.model,
                                provider=spec.provider,
                                is_local=spec.is_local,
                                seed=seed,
                                filename=fname,
                                out_path=out_path_dir / fname,
                            )
                        )
    return cells


# ---------------------------------------------------------------------------
# Non-LLM baselines & cell status inspection
# ---------------------------------------------------------------------------


def verify_non_llm_baselines(
    path: Path | str = DEFAULT_NON_LLM_BASELINES_PATH,
) -> dict[str, Any]:
    """Verify outputs/baselines/non_llm_baselines.json exists and is complete."""
    target = Path(path)
    errors: list[str] = []
    if not target.is_file():
        return {
            "ok": False,
            "path": _display_path(target),
            "scenarios": [],
            "baselines": [],
            "errors": [f"Missing non-LLM baselines file: {_display_path(target)}"],
        }
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "path": _display_path(target),
            "scenarios": [],
            "baselines": [],
            "errors": [f"Invalid JSON in {_display_path(target)}: {exc}"],
        }
    if not isinstance(data, dict):
        errors.append("Root JSON value is not an object")
        return {
            "ok": False,
            "path": _display_path(target),
            "scenarios": [],
            "baselines": [],
            "errors": errors,
        }

    scenarios_obj = data.get("scenarios")
    required_baselines = ("V_const", "V_rand5", "V_rule")
    found_scenarios: list[str] = []
    if not isinstance(scenarios_obj, dict):
        errors.append("Missing 'scenarios' mapping")
    else:
        for sc in CANONICAL_SCENARIOS:
            entry = scenarios_obj.get(sc)
            if not isinstance(entry, dict):
                errors.append(f"Missing scenario {sc!r} in non_llm_baselines.json")
                continue
            found_scenarios.append(sc)
            for bname in required_baselines:
                if not isinstance(entry.get(bname), dict):
                    errors.append(
                        f"Missing baseline {bname!r} under scenario {sc!r}"
                    )

    return {
        "ok": len(errors) == 0,
        "path": _display_path(target),
        "scenarios": found_scenarios,
        "baselines": list(data.get("baselines", []))
        if isinstance(data.get("baselines"), list)
        else [],
        "errors": errors,
    }


def classify_trace_file(path: Path | str) -> dict[str, Any]:
    """Classify an existing cell JSON file for --resume and --check-status."""
    p = Path(path)
    if not p.is_file():
        return {
            "state": "MISSING",
            "completed": False,
            "bucket": None,
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "feasible_qps": None,
            "rounds_used": 0,
        }
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {
            "state": "CORRUPT",
            "completed": False,
            "bucket": "CORRUPT",
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "feasible_qps": None,
            "rounds_used": 0,
        }
    if not isinstance(data, dict):
        return {
            "state": "CORRUPT",
            "completed": False,
            "bucket": "CORRUPT",
            "total_tokens": 0,
            "reasoning_tokens": 0,
            "feasible_qps": None,
            "rounds_used": 0,
        }

    final_status = data.get("final_status")
    final_bucket = data.get("final_bucket")
    total_tokens = int(data.get("total_tokens", 0) or 0)
    reasoning_tokens = int(data.get("total_reasoning_tokens", 0) or 0)
    rounds_used = int(data.get("rounds_used", 0) or 0)
    best = data.get("final_best")
    fqps = best.get("feasible_qps") if isinstance(best, dict) else None

    if final_status == "CONFIG_ERROR" or final_bucket == "CONFIG_ERROR":
        return {
            "state": "CONFIG_ERROR",
            "completed": False,
            "bucket": "CONFIG_ERROR",
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "feasible_qps": fqps,
            "rounds_used": rounds_used,
            "error": data.get("config_error"),
        }
    if final_status == "INFRA_ERROR" or final_bucket == "INFRA_ERROR":
        return {
            "state": "INFRA_ERROR",
            "completed": False,
            "bucket": "INFRA_ERROR",
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "feasible_qps": fqps,
            "rounds_used": rounds_used,
            "error": data.get("infra_error"),
        }

    effective_bucket = final_bucket
    if effective_bucket is None and isinstance(best, dict):
        effective_bucket = best.get("bucket")
    if is_completed_run(p) and effective_bucket in FAILURE_BUCKETS:
        return {
            "state": "COMPLETED",
            "completed": True,
            "bucket": str(effective_bucket),
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "feasible_qps": fqps,
            "rounds_used": rounds_used,
        }
    return {
        "state": "INVALID",
        "completed": False,
        "bucket": str(effective_bucket or "INVALID"),
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
        "feasible_qps": fqps,
        "rounds_used": rounds_used,
    }


def inspect_matrix_status(
    cells: Sequence[ExperimentCell],
    *,
    baselines_path: Path | str = DEFAULT_NON_LLM_BASELINES_PATH,
) -> dict[str, Any]:
    """Summarize completion/missing/error counts for a planned cell list."""
    counts = {
        "total": len(cells),
        "completed": 0,
        "missing": 0,
        "infra_error": 0,
        "config_error": 0,
        "corrupt_or_invalid": 0,
    }
    bucket_counts = {b: 0 for b in FAILURE_BUCKETS}
    by_model: dict[str, dict[str, int]] = {}
    by_scenario: dict[str, dict[str, int]] = {}
    total_tokens = 0
    total_reasoning_tokens = 0
    problem_cells: list[dict[str, Any]] = []

    for cell in cells:
        info = classify_trace_file(cell.out_path)
        state = info["state"]
        m_stats = by_model.setdefault(
            cell.model,
            {
                "total": 0,
                "completed": 0,
                "success": 0,
                "missing": 0,
                "infra_error": 0,
                "config_error": 0,
                "corrupt_or_invalid": 0,
            },
        )
        s_stats = by_scenario.setdefault(
            cell.scenario,
            {
                "total": 0,
                "completed": 0,
                "success": 0,
                "missing": 0,
                "infra_error": 0,
                "config_error": 0,
                "corrupt_or_invalid": 0,
            },
        )
        m_stats["total"] += 1
        s_stats["total"] += 1
        total_tokens += int(info.get("total_tokens", 0) or 0)
        total_reasoning_tokens += int(info.get("reasoning_tokens", 0) or 0)

        if state == "COMPLETED":
            counts["completed"] += 1
            m_stats["completed"] += 1
            s_stats["completed"] += 1
            b = info.get("bucket")
            if b in bucket_counts:
                bucket_counts[b] += 1
            if b == "SUCCESS":
                m_stats["success"] += 1
                s_stats["success"] += 1
        elif state == "MISSING":
            counts["missing"] += 1
            m_stats["missing"] += 1
            s_stats["missing"] += 1
        elif state == "INFRA_ERROR":
            counts["infra_error"] += 1
            m_stats["infra_error"] += 1
            s_stats["infra_error"] += 1
            problem_cells.append(
                {
                    "filename": cell.filename,
                    "state": state,
                    "error": sanitize_trace_text(str(info.get("error") or "")),
                }
            )
        elif state == "CONFIG_ERROR":
            counts["config_error"] += 1
            m_stats["config_error"] += 1
            s_stats["config_error"] += 1
            problem_cells.append(
                {
                    "filename": cell.filename,
                    "state": state,
                    "error": sanitize_trace_text(str(info.get("error") or "")),
                }
            )
        else:
            counts["corrupt_or_invalid"] += 1
            m_stats["corrupt_or_invalid"] += 1
            s_stats["corrupt_or_invalid"] += 1
            problem_cells.append(
                {"filename": cell.filename, "state": state, "error": ""}
            )

    counts["remaining"] = counts["total"] - counts["completed"]
    return {
        "counts": counts,
        "bucket_counts": bucket_counts,
        "by_model": by_model,
        "by_scenario": by_scenario,
        "total_tokens": total_tokens,
        "total_reasoning_tokens": total_reasoning_tokens,
        "problem_cells": problem_cells,
        "non_llm_baselines": verify_non_llm_baselines(baselines_path),
    }


def format_status_report(status: dict[str, Any], out_dir: Path) -> str:
    """Format a human-readable --check-status summary."""
    c = status["counts"]
    bc = status["bucket_counts"]
    bl = status["non_llm_baselines"]
    lines = [
        f"=== Experiment Matrix Status ({_display_path(out_dir)}) ===",
        f"Non-LLM baselines: {'OK' if bl['ok'] else 'ERROR'} ({bl['path']})",
    ]
    if not bl["ok"]:
        for err in bl["errors"]:
            lines.append(f"  [baseline error] {err}")
    lines.extend(
        [
            (
                f"Cells: completed={c['completed']}/{c['total']} "
                f"| remaining={c['remaining']} "
                f"(missing={c['missing']}, INFRA_ERROR={c['infra_error']}, "
                f"CONFIG_ERROR={c['config_error']}, "
                f"corrupt/invalid={c['corrupt_or_invalid']})"
            ),
            (
                "Completed buckets: "
                + ", ".join(f"{b}={bc.get(b, 0)}" for b in FAILURE_BUCKETS)
            ),
            (
                f"Accumulated tokens: total={status['total_tokens']:,}, "
                f"reasoning={status['total_reasoning_tokens']:,}"
            ),
            "By model:",
        ]
    )
    for model_name, ms in status["by_model"].items():
        lines.append(
            f"  - {model_name:<16} completed={ms['completed']:>3}/{ms['total']:<3} "
            f"SUCCESS={ms['success']:>3} missing={ms['missing']:>3} "
            f"INFRA={ms['infra_error']} CONFIG={ms['config_error']}"
        )
    lines.append("By scenario:")
    for sc, ss in status["by_scenario"].items():
        lines.append(
            f"  - Scenario {sc}: completed={ss['completed']:>3}/{ss['total']:<3} "
            f"SUCCESS={ss['success']:>3} missing={ss['missing']:>3} "
            f"INFRA={ss['infra_error']} CONFIG={ss['config_error']}"
        )
    if status["problem_cells"]:
        lines.append(f"Cells needing retry ({len(status['problem_cells'])}):")
        for item in status["problem_cells"][:20]:
            err_snip = f" :: {item['error'][:120]}" if item["error"] else ""
            lines.append(f"  - [{item['state']}] {item['filename']}{err_snip}")
        if len(status["problem_cells"]) > 20:
            lines.append(
                f"  ... and {len(status['problem_cells']) - 20} more problem cells"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guard (c): Circuit Breaker
# ---------------------------------------------------------------------------


@dataclass
class CircuitBreaker:
    max_consecutive_config_errors: int = DEFAULT_MAX_CONSECUTIVE_CONFIG_ERRORS
    max_consecutive_infra_errors: int = DEFAULT_MAX_CONSECUTIVE_INFRA_ERRORS
    consecutive_config_errors: int = 0
    consecutive_infra_errors: int = 0
    tripped: bool = False
    trip_reason: str | None = None
    trip_exit_code: int = 0

    def record(
        self, final_status: str | None, final_bucket: str | None
    ) -> bool:
        """Record one executed cell's outcome; returns True iff breaker tripped."""
        status_s = str(final_status or "")
        bucket_s = str(final_bucket or "")
        if status_s == "CONFIG_ERROR" or bucket_s == "CONFIG_ERROR":
            self.consecutive_config_errors += 1
            self.consecutive_infra_errors = 0
            if self.consecutive_config_errors >= self.max_consecutive_config_errors:
                self.tripped = True
                self.trip_reason = (
                    f"CONFIG_ERROR streak reached "
                    f"{self.consecutive_config_errors}/"
                    f"{self.max_consecutive_config_errors}"
                )
                self.trip_exit_code = 3
                return True
            return False

        if status_s == "INFRA_ERROR" or bucket_s == "INFRA_ERROR":
            self.consecutive_infra_errors += 1
            self.consecutive_config_errors = 0
            if self.consecutive_infra_errors >= self.max_consecutive_infra_errors:
                self.tripped = True
                self.trip_reason = (
                    f"INFRA_ERROR streak reached "
                    f"{self.consecutive_infra_errors}/"
                    f"{self.max_consecutive_infra_errors}"
                )
                self.trip_exit_code = 2
                return True
            return False

        # Any valid run (including capability failure buckets) resets error streaks.
        self.consecutive_config_errors = 0
        self.consecutive_infra_errors = 0
        return False


# ---------------------------------------------------------------------------
# Guards (a) & (b): Managed Ollama Lifecycle, Healthcheck & VRAM Unload
# ---------------------------------------------------------------------------


class OllamaVerificationError(RuntimeError):
    """Fatal Ollama configuration/runtime mismatch (ctx too small, <100% GPU, missing model)."""


class OllamaTransientError(RuntimeError):
    """Transient Ollama availability or restart failure."""


def derive_ollama_api_root(base_url: str | None) -> str:
    """Convert an OpenAI-compatible Ollama URL (e.g. .../v1) to native API root."""
    raw = str(base_url or "http://127.0.0.1:11434/v1").strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    return raw or "http://127.0.0.1:11434"


def _ollama_host_port(api_root: str) -> str:
    parsed = urllib.parse.urlparse(api_root)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    return f"{host}:{port}"


def _model_names_match(entry_name: str, target_model: str) -> bool:
    a = str(entry_name or "").strip().lower()
    b = str(target_model or "").strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True
    if ":" not in b and a == f"{b}:latest":
        return True
    if ":" not in a and b == f"{a}:latest":
        return True
    return False


def _default_http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Proxy-free localhost HTTP JSON helper (never routed through system proxy)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method="POST" if body is not None else "GET",
    )
    with opener.open(req, timeout=float(timeout_s)) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _extract_ps_entry_metrics(entry: dict[str, Any]) -> dict[str, Any]:
    size = int(entry.get("size") or 0)
    size_vram = int(entry.get("size_vram") or 0)
    ctx_raw = entry.get("context_length")
    context_length = int(ctx_raw) if ctx_raw is not None else 0
    if size > 0:
        gpu_pct = 100.0 * (size_vram / size)
    elif size_vram > 0:
        gpu_pct = 100.0
    else:
        gpu_pct = 0.0
    return {
        "name": str(entry.get("name") or entry.get("model") or ""),
        "size_bytes": size,
        "size_vram_bytes": size_vram,
        "size_gb": round(size / 1e9, 2),
        "size_vram_gb": round(size_vram / 1e9, 2),
        "gpu_pct": round(gpu_pct, 2),
        "context_length": context_length,
    }


class OllamaManager:
    """Managed local Ollama daemon + per-cell healthcheck + strict VRAM/ctx verification."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        ollama_bin: str | None = None,
        models_dir: str | None = None,
        context_length: int = DEFAULT_OLLAMA_CONTEXT_LENGTH,
        flash_attention: str = DEFAULT_OLLAMA_FLASH_ATTENTION,
        kv_cache_type: str = DEFAULT_OLLAMA_KV_CACHE_TYPE,
        min_gpu_pct: float = DEFAULT_MIN_GPU_PCT,
        keep_alive: str = DEFAULT_OLLAMA_KEEP_ALIVE,
        manage_server: bool = True,
        health_timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        load_timeout_s: float = DEFAULT_LOAD_TIMEOUT_S,
        unload_timeout_s: float = DEFAULT_UNLOAD_TIMEOUT_S,
        log_path: Path | str = DEFAULT_OLLAMA_LOG_PATH,
        http_fn: Callable[..., dict[str, Any]] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], Any] = time.sleep,
        log_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self.api_root = derive_ollama_api_root(base_url)
        self.ollama_bin = ollama_bin
        self.models_dir = models_dir
        self.context_length = int(context_length)
        self.flash_attention = str(flash_attention)
        self.kv_cache_type = str(kv_cache_type)
        self.min_gpu_pct = float(min_gpu_pct)
        self.keep_alive = str(keep_alive)
        self.manage_server = bool(manage_server)
        self.health_timeout_s = float(health_timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self.load_timeout_s = float(load_timeout_s)
        self.unload_timeout_s = float(unload_timeout_s)
        self.log_path = Path(log_path)
        self._http_fn = http_fn or _default_http_json
        self._popen_fn = popen_fn or subprocess.Popen
        self._sleep = sleep_fn
        self._log = log_fn or (lambda msg: print(msg, flush=True))

        self._proc: Any = None
        self._log_fh: Any = None
        self.active_model: str | None = None
        self.restarts: int = 0
        self.unloads: int = 0

    def _resolve_ollama_bin(self) -> str:
        candidate = (
            self.ollama_bin
            or os.environ.get("OLLAMA_BIN")
            or shutil.which("ollama")
        )
        if not candidate:
            raise OllamaVerificationError(
                "Ollama binary not found. Pass --ollama-bin, set OLLAMA_BIN, "
                "or ensure `ollama` is on PATH."
            )
        return str(candidate)

    def build_server_env(self) -> dict[str, str]:
        """Build environment for managed `ollama serve` (no hardcoded drive paths)."""
        env = dict(os.environ)
        models_dir = self.models_dir or env.get("OLLAMA_MODELS")
        if models_dir:
            env["OLLAMA_MODELS"] = str(models_dir)
        env["OLLAMA_CONTEXT_LENGTH"] = str(self.context_length)
        env["OLLAMA_FLASH_ATTENTION"] = self.flash_attention
        env["OLLAMA_KV_CACHE_TYPE"] = self.kv_cache_type
        env["OLLAMA_MAX_LOADED_MODELS"] = "1"
        env["OLLAMA_HOST"] = _ollama_host_port(self.api_root)
        return env

    def is_alive(self, timeout_s: float | None = None) -> bool:
        """Fast healthcheck against /api/version (default 1.0s)."""
        eff_timeout = (
            self.health_timeout_s if timeout_s is None else float(timeout_s)
        )
        try:
            self._http_fn(
                f"{self.api_root}/api/version",
                None,
                timeout_s=eff_timeout,
            )
            return True
        except Exception:
            return False

    def list_tags(self) -> list[str]:
        data = self._http_fn(
            f"{self.api_root}/api/tags", None, timeout_s=5.0
        )
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []
        return [
            str(m.get("name") or m.get("model") or "")
            for m in models
            if isinstance(m, dict)
        ]

    def list_ps(self) -> list[dict[str, Any]]:
        data = self._http_fn(f"{self.api_root}/api/ps", None, timeout_s=5.0)
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            return []
        return [m for m in models if isinstance(m, dict)]

    def _cleanup_dead_proc(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None

    def ensure_running(self) -> bool:
        """Ensure Ollama is reachable; auto-start/restart if managed.

        Returns True iff a new `ollama serve` subprocess was launched.
        """
        self._cleanup_dead_proc()
        if self.is_alive(timeout_s=self.health_timeout_s):
            return False

        if not self.manage_server:
            raise OllamaTransientError(
                f"Ollama at {self.api_root} is unreachable and --no-manage-ollama is set."
            )

        binary = self._resolve_ollama_bin()
        env = self.build_server_env()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Redirect daemon stdout/stderr to a log file (never unconsumed PIPE!).
        log_fh = self.log_path.open("ab")
        try:
            proc = self._popen_fn(
                [binary, "serve"],
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
        except Exception as exc:
            log_fh.close()
            raise OllamaTransientError(
                f"Failed to launch managed ollama serve: {exc}"
            ) from exc

        self._proc = proc
        self._log_fh = log_fh
        self.restarts += 1
        self.active_model = None
        self._log(
            f"[ollama] Launched managed server (restart #{self.restarts}) "
            f"ctx={self.context_length} fa={self.flash_attention} "
            f"kv={self.kv_cache_type} max_loaded=1 "
            f"models_dir_set={bool(env.get('OLLAMA_MODELS'))}"
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                rc = proc.returncode
                self._cleanup_dead_proc()
                raise OllamaTransientError(
                    f"Managed ollama serve exited prematurely with code {rc}"
                )
            if self.is_alive(timeout_s=self.health_timeout_s):
                return True
            self._sleep(0.5)

        raise OllamaTransientError(
            f"Managed ollama serve did not become healthy within "
            f"{self.startup_timeout_s:.1f}s"
        )

    def unload_model(self, model: str) -> None:
        """Force-unload a model from VRAM via /api/generate (keep_alive=0)."""
        self._http_fn(
            f"{self.api_root}/api/generate",
            {"model": model, "keep_alive": 0, "stream": False},
            timeout_s=30.0,
        )
        self.unloads += 1
        deadline = time.monotonic() + self.unload_timeout_s
        while time.monotonic() < deadline:
            try:
                loaded = self.list_ps()
            except Exception:
                break
            if not any(
                _model_names_match(
                    str(m.get("name") or m.get("model") or ""), model
                )
                for m in loaded
            ):
                break
            self._sleep(0.5)
        if self.active_model and _model_names_match(self.active_model, model):
            self.active_model = None
        self._log(f"[ollama] Unloaded {model} (keep_alive=0, VRAM released)")

    def unload_all_models(self, *, keep: str | None = None) -> list[str]:
        """Unload every model listed in /api/ps except `keep` (if any)."""
        if not self.is_alive(timeout_s=self.health_timeout_s):
            self.active_model = None
            return []
        unloaded: list[str] = []
        for entry in self.list_ps():
            name = str(entry.get("name") or entry.get("model") or "")
            if not name:
                continue
            if keep is not None and _model_names_match(name, keep):
                continue
            self.unload_model(name)
            unloaded.append(name)
        if keep is None:
            self.active_model = None
        return unloaded

    def _validate_ps_metrics(
        self, model: str, ps_entries: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        matched: dict[str, Any] | None = None
        for entry in ps_entries:
            name = str(entry.get("name") or entry.get("model") or "")
            if _model_names_match(name, model):
                matched = entry
                break
        if matched is None:
            raise OllamaVerificationError(
                f"Model {model!r} was not reported in /api/ps after loading."
            )
        metrics = _extract_ps_entry_metrics(matched)
        problems: list[str] = []
        if metrics["context_length"] < self.context_length:
            problems.append(
                f"context_length={metrics['context_length']} < {self.context_length}"
            )
        if metrics["gpu_pct"] < self.min_gpu_pct:
            problems.append(
                f"gpu_pct={metrics['gpu_pct']:.2f}% < 100% "
                f"(vram={metrics['size_vram_gb']}GB / size={metrics['size_gb']}GB)"
            )
        if problems:
            try:
                self.unload_model(model)
            except Exception:
                pass
            raise OllamaVerificationError(
                f"Ollama /api/ps verification FAILED for {model!r}: "
                + "; ".join(problems)
                + ". If an external Ollama desktop instance is running on port "
                "11434 without OLLAMA_CONTEXT_LENGTH=12288, "
                "OLLAMA_FLASH_ATTENTION=1, and OLLAMA_KV_CACHE_TYPE=q8_0, "
                "close it first and re-run."
            )
        return metrics

    def ensure_model_ready(self, model: str) -> dict[str, Any]:
        """Run 1s healthcheck, enforce exclusive VRAM occupancy, load & verify /api/ps."""
        restarted = self.ensure_running()

        # Always unload any OTHER model occupying VRAM before loading `model`.
        self.unload_all_models(keep=model)

        if not restarted:
            ps_now = self.list_ps()
            if any(
                _model_names_match(
                    str(m.get("name") or m.get("model") or ""), model
                )
                for m in ps_now
            ):
                metrics = self._validate_ps_metrics(model, ps_now)
                self.active_model = model
                metrics["loaded_now"] = False
                return metrics

        # Verify model is pulled before triggering a load.
        tags = self.list_tags()
        if not any(_model_names_match(t, model) for t in tags):
            raise OllamaVerificationError(
                f"Local Ollama model {model!r} is not installed "
                f"(check OLLAMA_MODELS). Available tags: {tags}"
            )

        # Ensure VRAM is completely empty before loading target model.
        self.unload_all_models(keep=None)

        try:
            self._http_fn(
                f"{self.api_root}/api/generate",
                {
                    "model": model,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": self.keep_alive,
                },
                timeout_s=self.load_timeout_s,
            )
        except Exception as exc:
            raise OllamaTransientError(
                f"Failed to warm-load Ollama model {model!r}: {exc}"
            ) from exc

        ps_after = self.list_ps()
        metrics = self._validate_ps_metrics(model, ps_after)
        self.active_model = model
        metrics["loaded_now"] = True
        self._log(
            f"[ollama] VERIFIED {model}: ctx={metrics['context_length']} "
            f"vram={metrics['size_vram_gb']:.2f}GB/{metrics['size_gb']:.2f}GB "
            f"({metrics['gpu_pct']:.1f}% GPU)"
        )
        return metrics

    def stop(self) -> None:
        """Unload any resident models and stop managed `ollama serve` if owned."""
        try:
            if self.active_model is not None or self._proc is not None:
                self.unload_all_models(keep=None)
        except Exception:
            pass

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            except Exception:
                pass
            self._log("[ollama] Stopped managed server cleanly")

        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


# ---------------------------------------------------------------------------
# Progress logging & matrix runner
# ---------------------------------------------------------------------------


def _append_progress_jsonl(out_dir: Path, record: dict[str, Any]) -> None:
    log_path = Path(out_dir) / PROGRESS_LOG_FILENAME
    log_path.parent.mkdir(parents=True, exist_ok=True)
    safe_record = {
        k: sanitize_trace_text(v) if isinstance(v, str) else v
        for k, v in record.items()
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
        fh.flush()


def _format_progress_line(
    *,
    index: int,
    total: int,
    action: str,
    cell: ExperimentCell,
    bucket: str,
    cell_s: float,
    elapsed_s: float,
    eta_s: float | None,
    tokens: int = 0,
    reasoning_tokens: int = 0,
    rounds_used: int = 0,
) -> str:
    pct = (100.0 * index / total) if total > 0 else 100.0
    width = max(2, len(str(total)))
    return (
        f"[{index:>{width}}/{total:<{width}} | {pct:5.1f}%] "
        f"{action:<4} {cell.scenario} | {cell.mode:<12} | {cell.codegen_mode:<8} | "
        f"{cell.model:<14} | s{cell.seed} | "
        f"bucket={bucket:<19} | r={rounds_used} | "
        f"cell={cell_s:5.1f}s | elapsed={_format_duration(elapsed_s)} | "
        f"eta={_format_duration(eta_s)} | "
        f"tok={tokens:,} (r={reasoning_tokens:,})"
    )


def run_matrix(
    cells: Sequence[ExperimentCell],
    *,
    out_dir: Path | str,
    resume: bool = False,
    ollama_manager: OllamaManager | None = None,
    ollama_base_url: str | None = None,
    cloud_base_url: str | None = None,
    eval_timeout_s: float = 60.0,
    llm_timeout_s: float | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_consecutive_config_errors: int = DEFAULT_MAX_CONSECUTIVE_CONFIG_ERRORS,
    max_consecutive_infra_errors: int = DEFAULT_MAX_CONSECUTIVE_INFRA_ERRORS,
    run_agent_fn: Callable[..., dict[str, Any]] = run_agent,
    log_fn: Callable[[str], Any] | None = None,
    write_progress_log: bool = True,
    keep_awake: bool = True,
) -> dict[str, Any]:
    """Execute the ordered experiment matrix with all 4 unattended guards."""
    log = log_fn or (lambda msg: print(msg, flush=True))
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    breaker = CircuitBreaker(
        max_consecutive_config_errors=int(max_consecutive_config_errors),
        max_consecutive_infra_errors=int(max_consecutive_infra_errors),
    )

    total = len(cells)
    # Pre-scan resume status so ETA reflects only cells that actually need running.
    planned_skip: list[bool] = []
    planned_info: list[dict[str, Any]] = []
    for cell in cells:
        info = classify_trace_file(cell.out_path)
        planned_info.append(info)
        planned_skip.append(bool(resume and info["completed"]))

    to_run_total = sum(1 for skip in planned_skip if not skip)
    log(
        f"[matrix] Starting run: total={total}, to_run={to_run_total}, "
        f"resume_skip={total - to_run_total}, out_dir={_display_path(out_path_dir)}"
    )

    t_start = time.monotonic()
    executed_count = 0
    executed_elapsed = 0.0
    skipped_count = 0
    success_count = 0
    infra_error_count = 0
    config_error_count = 0
    total_tokens_run = 0
    total_reasoning_tokens_run = 0
    completed_cells: list[dict[str, Any]] = []
    exit_code = 0
    abort_reason: str | None = None

    with WindowsKeepAwake(enabled=keep_awake, log_fn=log):
        try:
            for idx, (cell, should_skip, pre_info) in enumerate(
                zip(cells, planned_skip, planned_info), start=1
            ):
                if should_skip:
                    skipped_count += 1
                    remaining_to_run = max(0, to_run_total - executed_count)
                    eta_s = (
                        (executed_elapsed / executed_count) * remaining_to_run
                        if executed_count > 0 and remaining_to_run > 0
                        else (0.0 if remaining_to_run == 0 else None)
                    )
                    bucket_s = str(pre_info.get("bucket") or "COMPLETED")
                    if bucket_s == "SUCCESS":
                        success_count += 1
                    line = _format_progress_line(
                        index=idx,
                        total=total,
                        action="SKIP",
                        cell=cell,
                        bucket=bucket_s,
                        cell_s=0.0,
                        elapsed_s=time.monotonic() - t_start,
                        eta_s=eta_s,
                        tokens=int(pre_info.get("total_tokens", 0) or 0),
                        reasoning_tokens=int(pre_info.get("reasoning_tokens", 0) or 0),
                        rounds_used=int(pre_info.get("rounds_used", 0) or 0),
                    )
                    log(line)
                    continue

                # Guard (a) & (b): Local Ollama healthcheck + VRAM unload/switch + /api/ps verify.
                cell_t0 = time.monotonic()
                payload: dict[str, Any] | None = None

                if cell.is_local:
                    if ollama_manager is not None:
                        try:
                            ollama_manager.ensure_model_ready(cell.model)
                        except OllamaVerificationError as exc:
                            abort_reason = str(exc)
                            exit_code = 3
                            log(f"[ABORT][OLLAMA_VERIFY] {abort_reason}")
                            break
                        except OllamaTransientError as exc:
                            infra_msg = sanitize_trace_text(str(exc))
                            payload = {
                                "scenario_id": cell.scenario,
                                "mode": cell.mode,
                                "codegen_mode": cell.codegen_mode,
                                "provider": cell.provider,
                                "model": cell.model,
                                "seed": cell.seed,
                                "final_status": "INFRA_ERROR",
                                "final_bucket": "INFRA_ERROR",
                                "infra_error": infra_msg,
                                "rounds_used": 0,
                                "total_tokens": 0,
                                "total_reasoning_tokens": 0,
                            }
                            log(
                                f"[ollama] Transient error before {cell.filename}: {infra_msg}"
                            )
                else:
                    # Moving to cloud model: release any resident local model from VRAM.
                    if (
                        ollama_manager is not None
                        and ollama_manager.active_model is not None
                    ):
                        try:
                            ollama_manager.unload_all_models(keep=None)
                        except Exception as exc:
                            log(
                                f"[ollama] Non-fatal unload warning before cloud: {exc}"
                            )

                if payload is None:
                    eff_base_url = ollama_base_url if cell.is_local else cloud_base_url
                    cfg = resolve_llm_config(
                        provider=cell.provider,
                        model=cell.model,
                        base_url=eff_base_url,
                    )
                    model_name = cfg.get("model") or cell.model
                    eff_max_tokens = default_max_tokens_for_provider(
                        cell.provider, model_name
                    )
                    eff_llm_timeout = (
                        default_llm_timeout_for_provider(cell.provider)
                        if llm_timeout_s is None
                        else float(llm_timeout_s)
                    )
                    payload = run_agent_fn(
                        scenario_id=cell.scenario,
                        mode=cell.mode,
                        codegen_mode=cell.codegen_mode,
                        provider=cell.provider,
                        model=model_name,
                        base_url=cfg.get("base_url"),
                        api_key=cfg.get("api_key"),
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=eff_max_tokens,
                        max_rounds=None,
                        early_stop=True,
                        timeout_s=float(eval_timeout_s),
                        out_path=cell.out_path,
                        resume=False,  # Skip logic already enforced cleanly above.
                        seed=cell.seed,
                        extra_body=cfg.get("extra_body"),
                        llm_timeout_s=eff_llm_timeout,
                    )

                cell_elapsed = time.monotonic() - cell_t0
                executed_count += 1
                executed_elapsed += cell_elapsed
                remaining_to_run = max(0, to_run_total - executed_count)
                eta_s = (
                    (executed_elapsed / executed_count) * remaining_to_run
                    if remaining_to_run > 0
                    else 0.0
                )

                final_status = payload.get("final_status")
                final_bucket = str(
                    payload.get("final_bucket") or final_status or "UNKNOWN"
                )
                tokens = int(payload.get("total_tokens", 0) or 0)
                r_tokens = int(payload.get("total_reasoning_tokens", 0) or 0)
                rounds_used = int(payload.get("rounds_used", 0) or 0)
                total_tokens_run += tokens
                total_reasoning_tokens_run += r_tokens

                if final_bucket == "SUCCESS":
                    success_count += 1
                elif final_status == "INFRA_ERROR" or final_bucket == "INFRA_ERROR":
                    infra_error_count += 1
                elif final_status == "CONFIG_ERROR" or final_bucket == "CONFIG_ERROR":
                    config_error_count += 1

                line = _format_progress_line(
                    index=idx,
                    total=total,
                    action="RUN",
                    cell=cell,
                    bucket=final_bucket,
                    cell_s=cell_elapsed,
                    elapsed_s=time.monotonic() - t_start,
                    eta_s=eta_s,
                    tokens=tokens,
                    reasoning_tokens=r_tokens,
                    rounds_used=rounds_used,
                )
                log(line)

                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "index": idx,
                    "total": total,
                    "filename": cell.filename,
                    "scenario": cell.scenario,
                    "mode": cell.mode,
                    "codegen_mode": cell.codegen_mode,
                    "model": cell.model,
                    "seed": cell.seed,
                    "final_status": final_status,
                    "final_bucket": final_bucket,
                    "rounds_used": rounds_used,
                    "cell_elapsed_s": round(cell_elapsed, 2),
                    "total_tokens": tokens,
                    "total_reasoning_tokens": r_tokens,
                }
                completed_cells.append(record)
                if write_progress_log:
                    _append_progress_jsonl(out_path_dir, record)

                # Guard (c): Circuit Breaker check
                if breaker.record(final_status, final_bucket):
                    abort_reason = (
                        f"Circuit breaker tripped: {breaker.trip_reason} "
                        f"(last cell: {cell.filename})"
                    )
                    exit_code = breaker.trip_exit_code
                    log("=" * 72)
                    log(f"[CIRCUIT BREAKER TRIPPED] {abort_reason}")
                    err_detail = payload.get("config_error") or payload.get(
                        "infra_error"
                    )
                    if err_detail:
                        log(f"Last error: {sanitize_trace_text(str(err_detail))}")
                    log(
                        "Safe halt complete. Previously finished cells are already "
                        "saved; fix the issue and re-run with --resume."
                    )
                    log("=" * 72)
                    break
        finally:
            if ollama_manager is not None:
                ollama_manager.stop()

    total_elapsed = time.monotonic() - t_start
    log(
        f"[matrix] Done in {_format_duration(total_elapsed)}: "
        f"executed={executed_count}, skipped={skipped_count}, "
        f"SUCCESS={success_count}, INFRA_ERROR={infra_error_count}, "
        f"CONFIG_ERROR={config_error_count}, "
        f"run_tokens={total_tokens_run:,} (reasoning={total_reasoning_tokens_run:,}), "
        f"exit_code={exit_code}"
    )

    return {
        "exit_code": exit_code,
        "abort_reason": abort_reason,
        "total_planned": total,
        "executed": executed_count,
        "skipped": skipped_count,
        "success": success_count,
        "infra_errors": infra_error_count,
        "config_errors": config_error_count,
        "total_tokens": total_tokens_run,
        "total_reasoning_tokens": total_reasoning_tokens_run,
        "elapsed_s": round(total_elapsed, 2),
        "circuit_breaker_tripped": breaker.tripped,
        "circuit_breaker_reason": breaker.trip_reason,
        "records": completed_cells,
    }


def run_staged_matrix(
    cells: Sequence[ExperimentCell],
    *,
    out_dir: Path | str,
    resume: bool = True,
    baselines_path: Path | str = DEFAULT_NON_LLM_BASELINES_PATH,
    ollama_manager_factory: Callable[[], OllamaManager] | None = None,
    ollama_base_url: str | None = None,
    cloud_base_url: str | None = None,
    eval_timeout_s: float = 60.0,
    llm_timeout_s: float | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_consecutive_config_errors: int = DEFAULT_MAX_CONSECUTIVE_CONFIG_ERRORS,
    max_consecutive_infra_errors: int = DEFAULT_MAX_CONSECUTIVE_INFRA_ERRORS,
    stage_retry_passes: int = DEFAULT_STAGE_RETRY_PASSES,
    stage_retry_cooldown_s: float = DEFAULT_STAGE_RETRY_COOLDOWN_S,
    run_agent_fn: Callable[..., dict[str, Any]] = run_agent,
    log_fn: Callable[[str], Any] | None = None,
    sleep_fn: Callable[[float], Any] = time.sleep,
    write_progress_log: bool = True,
    keep_awake: bool = True,
) -> dict[str, Any]:
    """Run models as sequential self-audited stages with automatic healing & isolation.

    Between stages:
      1. Inspects all cells in the finished stage (`inspect_matrix_status`).
      2. If transient `INFRA_ERROR`/missing/corrupt cells remain (and no
         CONFIG_ERROR streak or fatal Ollama verification error occurred),
         waits `stage_retry_cooldown_s` and executes up to `stage_retry_passes`
         automatic `--resume` repair passes on that stage.
      3. Logs a structured stage audit event to `runner_progress.jsonl`.
      4. Isolates failures per stage (e.g. a cloud CONFIG_ERROR will NOT block
         local qwen3:4b / qwen3:8b overnight stages) and automatically advances
         to the next stage without manual confirmation.
    """
    log = log_fn or (lambda msg: print(msg, flush=True))
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    # Group contiguous/ordered cells by model preserving appearance order.
    stage_models: list[str] = []
    stage_cells_map: dict[str, list[ExperimentCell]] = {}
    for cell in cells:
        if cell.model not in stage_cells_map:
            stage_models.append(cell.model)
            stage_cells_map[cell.model] = []
        stage_cells_map[cell.model].append(cell)

    t_all = time.monotonic()
    stage_reports: list[dict[str, Any]] = []
    total_executed = 0
    total_skipped = 0
    total_tokens = 0
    total_reasoning_tokens = 0

    log("=" * 72)
    log(
        f"[staged] Starting {len(stage_models)}-stage auto-audited pipeline: "
        + " -> ".join(stage_models)
    )
    log("=" * 72)

    with WindowsKeepAwake(enabled=keep_awake, log_fn=log):
        for stage_idx, model_name in enumerate(stage_models, start=1):
            st_cells = stage_cells_map[model_name]
            is_local_stage = any(c.is_local for c in st_cells)
            stage_t0 = time.monotonic()
            log(
                f"\n[STAGE {stage_idx}/{len(stage_models)}] "
                f"model={model_name} ({'local' if is_local_stage else 'cloud'}) | "
                f"cells={len(st_cells)}"
            )

            mgr = (
                ollama_manager_factory()
                if (is_local_stage and ollama_manager_factory is not None)
                else None
            )
            res = run_matrix(
                st_cells,
                out_dir=out_path_dir,
                resume=resume,
                ollama_manager=mgr,
                ollama_base_url=ollama_base_url,
                cloud_base_url=cloud_base_url,
                eval_timeout_s=eval_timeout_s,
                llm_timeout_s=llm_timeout_s,
                temperature=temperature,
                top_p=top_p,
                max_consecutive_config_errors=max_consecutive_config_errors,
                max_consecutive_infra_errors=max_consecutive_infra_errors,
                run_agent_fn=run_agent_fn,
                log_fn=log,
                write_progress_log=write_progress_log,
                keep_awake=False,  # Held continuously by outer WindowsKeepAwake
            )
            total_executed += int(res["executed"])
            total_skipped += int(res["skipped"])
            total_tokens += int(res["total_tokens"])
            total_reasoning_tokens += int(res["total_reasoning_tokens"])

            audit = inspect_matrix_status(st_cells, baselines_path=baselines_path)
            c = audit["counts"]
            retry_passes_used = 0

            # Auto-heal transient failures in this stage before advancing.
            fatal_config_or_verify = res["exit_code"] == 3
            while (
                retry_passes_used < max(0, int(stage_retry_passes))
                and not fatal_config_or_verify
                and c["remaining"] > 0
                and c["config_error"] == 0
            ):
                retry_passes_used += 1
                log(
                    f"[STAGE {stage_idx}/{len(stage_models)} AUDIT] "
                    f"Found {c['remaining']} incomplete cell(s) "
                    f"(missing={c['missing']}, INFRA_ERROR={c['infra_error']}, "
                    f"corrupt={c['corrupt_or_invalid']}). "
                    f"Auto-retry pass {retry_passes_used}/{stage_retry_passes} "
                    f"after {stage_retry_cooldown_s:.0f}s cooldown..."
                )
                if stage_retry_cooldown_s > 0:
                    sleep_fn(float(stage_retry_cooldown_s))
                retry_mgr = (
                    ollama_manager_factory()
                    if (is_local_stage and ollama_manager_factory is not None)
                    else None
                )
                retry_res = run_matrix(
                    st_cells,
                    out_dir=out_path_dir,
                    resume=True,
                    ollama_manager=retry_mgr,
                    ollama_base_url=ollama_base_url,
                    cloud_base_url=cloud_base_url,
                    eval_timeout_s=eval_timeout_s,
                    llm_timeout_s=llm_timeout_s,
                    temperature=temperature,
                    top_p=top_p,
                    max_consecutive_config_errors=max_consecutive_config_errors,
                    max_consecutive_infra_errors=max_consecutive_infra_errors,
                    run_agent_fn=run_agent_fn,
                    log_fn=log,
                    write_progress_log=write_progress_log,
                    keep_awake=False,
                )
                total_executed += int(retry_res["executed"])
                total_skipped += int(retry_res["skipped"])
                total_tokens += int(retry_res["total_tokens"])
                total_reasoning_tokens += int(retry_res["total_reasoning_tokens"])
                res = retry_res
                fatal_config_or_verify = res["exit_code"] == 3
                audit = inspect_matrix_status(st_cells, baselines_path=baselines_path)
                c = audit["counts"]

            stage_elapsed = time.monotonic() - stage_t0
            stage_ok = (
                c["remaining"] == 0
                and c["infra_error"] == 0
                and c["config_error"] == 0
            )
            stage_status_label = "PASS" if stage_ok else "INCOMPLETE"
            log(
                f"[STAGE {stage_idx}/{len(stage_models)} AUDIT: {stage_status_label}] "
                f"model={model_name} | completed={c['completed']}/{c['total']} | "
                f"SUCCESS={audit['bucket_counts'].get('SUCCESS', 0)} | "
                f"INFRA={c['infra_error']} CONFIG={c['config_error']} "
                f"missing={c['missing']} | retries={retry_passes_used} | "
                f"elapsed={_format_duration(stage_elapsed)}"
            )
            if not stage_ok and stage_idx < len(stage_models):
                log(
                    f"[STAGE {stage_idx}/{len(stage_models)} AUDIT] "
                    f"Isolating incomplete stage ({model_name}) and auto-advancing "
                    f"to next independent stage ({stage_models[stage_idx]})."
                )

            stage_summary = {
                "event": "stage_audit",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "stage_index": stage_idx,
                "stage_total": len(stage_models),
                "model": model_name,
                "status": stage_status_label,
                "completed": c["completed"],
                "total": c["total"],
                "remaining": c["remaining"],
                "infra_error": c["infra_error"],
                "config_error": c["config_error"],
                "success": audit["bucket_counts"].get("SUCCESS", 0),
                "retry_passes_used": retry_passes_used,
                "stage_elapsed_s": round(stage_elapsed, 2),
                "abort_reason": res.get("abort_reason"),
            }
            stage_reports.append(stage_summary)
            if write_progress_log:
                _append_progress_jsonl(out_path_dir, stage_summary)

    final_status = inspect_matrix_status(cells, baselines_path=baselines_path)
    fc = final_status["counts"]
    total_elapsed = time.monotonic() - t_all
    log("\n" + "=" * 72)
    log(
        f"[staged] ALL {len(stage_models)} STAGES FINISHED in "
        f"{_format_duration(total_elapsed)}"
    )
    log(format_status_report(final_status, out_path_dir))
    log("=" * 72)

    if fc["remaining"] == 0 and fc["infra_error"] == 0 and fc["config_error"] == 0:
        final_exit_code = 0
    elif fc["config_error"] > 0:
        final_exit_code = 3
    else:
        final_exit_code = 2

    return {
        "exit_code": final_exit_code,
        "total_planned": len(cells),
        "executed": total_executed,
        "skipped": total_skipped,
        "total_tokens": total_tokens,
        "total_reasoning_tokens": total_reasoning_tokens,
        "elapsed_s": round(total_elapsed, 2),
        "stages": stage_reports,
        "final_status": final_status,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run or inspect the Option X controlled experiment matrix "
            "(SPEC.md v1.0.3) with unattended Ollama management & circuit breaker."
        )
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "Run a compact representative pilot slice (scenarios A,C x mode V1 "
            "x all 3 models x free,template x seed 42; defaults --out-dir to "
            "outputs/runs/pilot_t3_1)."
        ),
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help=(
            "Run each model as a self-audited stage (default order: "
            "deepseek-flash -> qwen3:4b -> qwen3:8b) with automatic per-stage "
            "retry pass on transient INFRA_ERRORs, fault isolation, and auto-advance."
        ),
    )
    parser.add_argument(
        "--stage-retry-passes",
        type=int,
        default=DEFAULT_STAGE_RETRY_PASSES,
        help="Automatic --resume healing passes per stage in --staged mode (default: 1).",
    )
    parser.add_argument(
        "--stage-retry-cooldown-s",
        type=float,
        default=DEFAULT_STAGE_RETRY_COOLDOWN_S,
        help="Cooldown seconds before a stage auto-retry pass (default: 30).",
    )
    parser.add_argument(
        "--no-keep-awake",
        action="store_true",
        help="Disable native Windows SetThreadExecutionState sleep/hibernation prevention.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip cells that already have a valid completed trace JSON; "
            "automatically rerun MISSING, INFRA_ERROR, CONFIG_ERROR, or corrupt cells."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of models (space or comma separated), e.g. qwen3:4b qwen3:8b deepseek-flash.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Subset of scenarios (A, B, C).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Subset of modes (V0, V1, V1_resample5, V2).",
    )
    parser.add_argument(
        "--codegen-modes",
        nargs="+",
        default=None,
        help="Subset of codegen modes (free, template).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Subset of integer seeds (default: 42 43 44; pilot: 42).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Directory for flat trace JSONs (default: outputs/runs/exp_v1, "
            "or outputs/runs/pilot_t3_1 when --pilot is set)."
        ),
    )
    parser.add_argument(
        "--baselines-path",
        type=Path,
        default=DEFAULT_NON_LLM_BASELINES_PATH,
        help="Path to outputs/baselines/non_llm_baselines.json for startup verification.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned cell order, resume status, and VRAM switch points without running.",
    )
    parser.add_argument(
        "--check-status",
        action="store_true",
        help="Inspect --out-dir and print completed/missing/INFRA_ERROR/CONFIG_ERROR counts.",
    )
    parser.add_argument(
        "--ollama-base-url",
        type=str,
        default=None,
        help="Override Ollama OpenAI-compatible base URL (default: OLLAMA_BASE_URL or http://127.0.0.1:11434/v1).",
    )
    parser.add_argument(
        "--ollama-bin",
        type=str,
        default=None,
        help="Path to ollama executable (default: OLLAMA_BIN env or PATH lookup).",
    )
    parser.add_argument(
        "--ollama-models-dir",
        type=str,
        default=None,
        help="Value for OLLAMA_MODELS when launching managed Ollama (default: inherited from env/.env).",
    )
    parser.add_argument(
        "--ollama-context-length",
        type=int,
        default=DEFAULT_OLLAMA_CONTEXT_LENGTH,
        help="Required Ollama context length (default: 12288).",
    )
    parser.add_argument(
        "--ollama-kv-cache-type",
        type=str,
        default=DEFAULT_OLLAMA_KV_CACHE_TYPE,
        help="Ollama KV cache quantization type (default: q8_0).",
    )
    parser.add_argument(
        "--no-manage-ollama",
        action="store_true",
        help="Do not auto-spawn `ollama serve`; still healthcheck, unload, and verify /api/ps.",
    )
    parser.add_argument(
        "--max-consecutive-config-errors",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_CONFIG_ERRORS,
        help="Circuit-breaker threshold for consecutive CONFIG_ERROR cells (default: 3).",
    )
    parser.add_argument(
        "--max-consecutive-infra-errors",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_INFRA_ERRORS,
        help="Circuit-breaker threshold for consecutive INFRA_ERROR cells (default: 5).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=60.0,
        help="Subprocess evaluation timeout per stage in seconds (default: 60).",
    )
    parser.add_argument(
        "--llm-timeout-s",
        type=float,
        default=None,
        help="Optional per-LLM-call HTTP timeout override (default: 300s local / 180s cloud).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature override forwarded to run_agent (default: None).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional nucleus sampling top_p override forwarded to run_agent (default: None).",
    )
    return parser


def resolve_matrix_args(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve effective slice parameters from CLI args (respecting --pilot)."""
    scenarios = (
        _split_cli_tokens(args.scenarios)
        if args.scenarios is not None
        else list(PILOT_SCENARIOS if args.pilot else CANONICAL_SCENARIOS)
    )
    modes = (
        _split_cli_tokens(args.modes)
        if args.modes is not None
        else list(PILOT_MODES if args.pilot else CANONICAL_MODES)
    )
    if args.models is not None:
        models = _split_cli_tokens(args.models)
    elif args.pilot:
        models = list(PILOT_MODELS)
    elif getattr(args, "staged", False):
        models = list(STAGED_DEFAULT_MODELS)
    else:
        models = list(CANONICAL_MODELS)
    codegen_modes = (
        _split_cli_tokens(args.codegen_modes)
        if args.codegen_modes is not None
        else list(PILOT_CODEGEN_MODES if args.pilot else CANONICAL_CODEGEN_MODES)
    )
    if args.seeds is not None:
        seeds = [int(tok) for tok in _split_cli_tokens(args.seeds)]
    else:
        seeds = list(PILOT_SEEDS if args.pilot else CANONICAL_SEEDS)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    else:
        out_dir = DEFAULT_PILOT_OUT_DIR if args.pilot else DEFAULT_OUT_DIR

    return {
        "scenarios": scenarios,
        "modes": modes,
        "models": models,
        "codegen_modes": codegen_modes,
        "seeds": seeds,
        "out_dir": out_dir,
    }


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except Exception:
        pass

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        resolved = resolve_matrix_args(args)
        cells = build_experiment_matrix(
            out_dir=resolved["out_dir"],
            scenarios=resolved["scenarios"],
            modes=resolved["modes"],
            models=resolved["models"],
            codegen_modes=resolved["codegen_modes"],
            seeds=resolved["seeds"],
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # pragma: no cover

    out_dir: Path = resolved["out_dir"]

    # Always verify non-LLM baselines upfront.
    baseline_check = verify_non_llm_baselines(args.baselines_path)
    if args.check_status:
        status = inspect_matrix_status(cells, baselines_path=args.baselines_path)
        print(format_status_report(status, out_dir), flush=True)
        return 0 if baseline_check["ok"] else 1

    if baseline_check["ok"]:
        print(
            f"[baselines] OK: {baseline_check['path']} "
            f"(scenarios={','.join(baseline_check['scenarios'])})",
            flush=True,
        )
    else:
        print(
            "[baselines] WARNING: " + "; ".join(baseline_check["errors"]),
            flush=True,
        )

    if args.dry_run:
        status = inspect_matrix_status(cells, baselines_path=args.baselines_path)
        c = status["counts"]
        sampling_note = ""
        if args.temperature is not None or args.top_p is not None:
            sampling_note = (
                f", temperature={args.temperature}, top_p={args.top_p}"
            )
        print(
            f"[dry-run] Planned {len(cells)} cell(s) -> {_display_path(out_dir)} "
            f"(resume={args.resume}, completed={c['completed']}, "
            f"remaining={c['remaining']}{sampling_note})",
            flush=True,
        )
        prev_model: str | None = None
        for idx, cell in enumerate(cells, start=1):
            info = classify_trace_file(cell.out_path)
            action = "SKIP" if (args.resume and info["completed"]) else "RUN "
            if prev_model is not None and prev_model != cell.model:
                print(
                    f"  --- model switch: {prev_model} -> {cell.model} "
                    f"(VRAM unload if local) ---",
                    flush=True,
                )
            prev_model = cell.model
            print(
                f"  {idx:>3}/{len(cells):<3} [{action}] {cell.filename} "
                f"(current={info['state']})",
                flush=True,
            )
        return 0

    has_local_cells = any(cell.is_local for cell in cells)
    effective_ollama_url = (
        args.ollama_base_url
        or os.environ.get("OLLAMA_BASE_URL")
        or "http://127.0.0.1:11434/v1"
    )

    def _make_ollama_mgr() -> OllamaManager:
        return OllamaManager(
            base_url=effective_ollama_url,
            ollama_bin=args.ollama_bin,
            models_dir=args.ollama_models_dir,
            context_length=args.ollama_context_length,
            flash_attention=DEFAULT_OLLAMA_FLASH_ATTENTION,
            kv_cache_type=args.ollama_kv_cache_type,
            manage_server=not args.no_manage_ollama,
        )

    keep_awake = not getattr(args, "no_keep_awake", False)
    if getattr(args, "staged", False):
        result = run_staged_matrix(
            cells,
            out_dir=out_dir,
            resume=args.resume,
            baselines_path=args.baselines_path,
            ollama_manager_factory=_make_ollama_mgr if has_local_cells else None,
            ollama_base_url=args.ollama_base_url,
            eval_timeout_s=args.timeout_s,
            llm_timeout_s=args.llm_timeout_s,
            temperature=args.temperature,
            top_p=args.top_p,
            max_consecutive_config_errors=args.max_consecutive_config_errors,
            max_consecutive_infra_errors=args.max_consecutive_infra_errors,
            stage_retry_passes=args.stage_retry_passes,
            stage_retry_cooldown_s=args.stage_retry_cooldown_s,
            keep_awake=keep_awake,
        )
        return int(result["exit_code"])

    ollama_mgr = _make_ollama_mgr() if has_local_cells else None
    result = run_matrix(
        cells,
        out_dir=out_dir,
        resume=args.resume,
        ollama_manager=ollama_mgr,
        ollama_base_url=args.ollama_base_url,
        eval_timeout_s=args.timeout_s,
        llm_timeout_s=args.llm_timeout_s,
        temperature=args.temperature,
        top_p=args.top_p,
        max_consecutive_config_errors=args.max_consecutive_config_errors,
        max_consecutive_infra_errors=args.max_consecutive_infra_errors,
        keep_awake=keep_awake,
    )
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
