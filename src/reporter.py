"""Reporting, aggregation, and visualization utilities for the retrieval agent.

This module implements:
  - Wilson confidence intervals and unbiased ``pass@k`` / ``pass^k`` estimators.
  - Privacy-safe single-query Top-K Markdown tables plus timeline and PCA plots.
  - Multi-batch trace loading with an explicit allow-list (never scanning
    ``outputs/runs/`` recursively) and cross-batch collision protection.
  - Strict per-cell and scenario-scoped aggregation that excludes
    ``INFRA_ERROR`` / ``CONFIG_ERROR`` / invalid traces from capability
    denominators, isolates ``exp_v1`` (216) from ``exp_v1_frontier_scenC``
    (24), and propagates ``reasoning_tokens_source`` and sampling regimes.
  - Export of the publication-grade 4-figure / 3-table report bundle plus
    ``outputs/reports/supplementary/`` CSVs with sanitized, relative-path
    artifacts.

All outputs are deterministic, privacy-safe, and use English-only chart labels
to avoid CJK font issues in headless ``Agg`` rendering.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_loop import normalize_mode, sanitize_trace_text  # noqa: E402
from src.baselines import FAILURE_BUCKETS, SCENARIOS  # noqa: E402

SCHEMA_VERSION = "2.0"
EXCLUDED_TERMINAL_STATUSES: tuple[str, ...] = ("INFRA_ERROR", "CONFIG_ERROR")
FAILURE_ONLY_BUCKETS: tuple[str, ...] = (
    "SYNTAX_OR_API_ERROR",
    "MEMORY_EXCEEDED",
    "RECALL_BELOW_TARGET",
    "SUBOPTIMAL_PARAMS",
)
OUTCOME_BUCKETS: tuple[str, ...] = FAILURE_BUCKETS
OUTCOME_ORDER_STACKED: tuple[str, ...] = (
    "SUCCESS",
    "MEMORY_EXCEEDED",
    "RECALL_BELOW_TARGET",
    "SUBOPTIMAL_PARAMS",
    "SYNTAX_OR_API_ERROR",
)
Z_95: float = 1.959963984540054
FIG_W_FULL: float = 6.4

DEFAULT_RUN_BATCHES: tuple[str, ...] = ("exp_v1", "exp_v1_frontier_scenC")
DEFAULT_PILOT_TRACES: tuple[str, ...] = (
    "t2_4_smoke_v2/C_V2_free_qwen2.5-coder_3b_s42.json",
    "t2_4_smoke_v2/C_V2_free_qwen2.5-coder_7b_s42.json",
    "t2_4_smoke_v3/C_V2_template_qwen2.5-coder_7b_s42.json",
)
DEFAULT_EXEMPLAR_TRACES: tuple[str, ...] = (
    "exp_v1/C_V2_template_qwen3_4b_s43.json",
    "exp_v1/C_V2_template_qwen3_8b_s43.json",
    "exp_v1/C_V2_template_deepseek-flash_s43.json",
    "exp_v1_frontier_scenC/C_V2_free_kimi-k3.1-pro_s43.json",
)
FRONTIER_BATCH_NAMES: frozenset[str] = frozenset({"exp_v1_frontier_scenC"})
MODE_ORDER: tuple[str, ...] = ("V0", "V1", "V1_resample5", "V2")
MODE_DISPLAY: dict[str, str] = {
    "V0": "V0",
    "V1": "V1",
    "V1_resample5": "V1_rs5",
    "V2": "V2",
}
MODE_MARKERS: dict[str, str] = {
    "V0": "o",
    "V1": "s",
    "V1_resample5": "^",
    "V2": "D",
}

# Okabe-Ito colorblind-safe palette
ENGINE_STYLE: dict[str, dict[str, Any]] = {
    "exact": {"label": "Exact Flat", "color": "#000000", "marker": "D", "zorder": 5},
    "hnsw": {"label": "HNSW", "color": "#0072B2", "marker": "o", "zorder": 4},
    "ivf_flat": {"label": "IVF-Flat", "color": "#E69F00", "marker": "s", "zorder": 3},
    "ivf_pq": {"label": "IVF-PQ", "color": "#D55E00", "marker": "^", "zorder": 4},
    "ivf_sq8": {"label": "IVF-SQ8", "color": "#009E73", "marker": "P", "zorder": 6},
}

OUTCOME_COLORS: dict[str, str] = {
    "SUCCESS": "#009E73",
    "MEMORY_EXCEEDED": "#D55E00",
    "RECALL_BELOW_TARGET": "#E69F00",
    "SUBOPTIMAL_PARAMS": "#0072B2",
    "SYNTAX_OR_API_ERROR": "#CC79A7",
}

OUTCOME_HATCHES: dict[str, str] = {
    "SUCCESS": "",
    "MEMORY_EXCEEDED": "///",
    "RECALL_BELOW_TARGET": "...",
    "SUBOPTIMAL_PARAMS": "\\\\\\",
    "SYNTAX_OR_API_ERROR": "xxx",
}

OUTCOME_SHORT_LABELS: dict[str, str] = {
    "SUCCESS": "SUCCESS",
    "MEMORY_EXCEEDED": "MEMORY",
    "RECALL_BELOW_TARGET": "RECALL",
    "SUBOPTIMAL_PARAMS": "SUBOPT",
    "SYNTAX_OR_API_ERROR": "SYNTAX/TRUNC",
}

MODEL_TIERS: dict[str, dict[str, Any]] = {
    "qwen3:4b": {
        "order": 0,
        "short_label": "qwen3:4b\n(4.0B)",
        "compact_label": "qwen3:4b (4.0B)",
        "tier_label": "qwen3:4b\n4.0B dense",
        "tiny_label": "4B",
        "deployment": "Local 8GB Q4_K_M",
        "total_params": "4.0B",
        "active_params": "4.0B",
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "is_frontier": False,
        "sampling_regime": "T=0.6, top_p=0.95, top_k=20 (official)",
        "color": "#56B4E9",
        "marker": "o",
    },
    "qwen3:8b": {
        "order": 1,
        "short_label": "qwen3:8b\n(8.2B)",
        "compact_label": "qwen3:8b (8.2B)",
        "tier_label": "qwen3:8b\n8.2B dense",
        "tiny_label": "8B",
        "deployment": "Local 8GB Q4_K_M",
        "total_params": "8.2B",
        "active_params": "8.2B",
        "total_params_b": 8.2,
        "active_params_b": 8.2,
        "is_frontier": False,
        "sampling_regime": "T=0.6, top_p=0.95, top_k=20 (official)",
        "color": "#0072B2",
        "marker": "s",
    },
    "deepseek-flash": {
        "order": 2,
        "short_label": "deepseek-flash\n(552B / 16B)",
        "compact_label": "deepseek-flash (552B/16B)",
        "tier_label": "deepseek-flash\n552B / 16B MoE",
        "tiny_label": "DS-Flash",
        "deployment": "Cloud API",
        "total_params": "~552B",
        "active_params": "~16B",
        "total_params_b": 552.0,
        "active_params_b": 16.0,
        "is_frontier": False,
        "sampling_regime": "V0/V1/V2: T=0.0; V1_rs5: T=0.7",
        "color": "#E69F00",
        "marker": "^",
    },
    "kimi-k3.1-pro": {
        "order": 3,
        "short_label": "kimi-k3.1-pro\n(2.8T / 104B)",
        "compact_label": "kimi-k3.1-pro (2.8T/104B)",
        "tier_label": "kimi-k3.1-pro\n2.8T / 104B MoE",
        "tiny_label": "Kimi-Pro",
        "deployment": "Cloud API (zdr)",
        "total_params": "~2.8T",
        "active_params": "104B",
        "total_params_b": 2800.0,
        "active_params_b": 104.0,
        "is_frontier": True,
        "sampling_regime": "server-fixed thinking (temp/top_p omitted)",
        "color": "#CC79A7",
        "marker": "D",
    },
}

_FALLBACK_MODEL_COLORS: tuple[str, ...] = (
    "#56B4E9",
    "#0072B2",
    "#E69F00",
    "#CC79A7",
    "#009E73",
    "#D55E00",
)

_PUB_RC: dict[str, Any] = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "hatch.linewidth": 0.45,
}

_BASELINE_ORDER = ("V_const", "V_rand5", "V_rule")


def _model_meta(model: str) -> dict[str, Any]:
    meta = MODEL_TIERS.get(model)
    if meta is not None:
        return meta
    idx = sum(ord(ch) for ch in str(model)) % len(_FALLBACK_MODEL_COLORS)
    return {
        "order": 100,
        "short_label": str(model),
        "compact_label": str(model),
        "tier_label": str(model),
        "tiny_label": str(model)[:10],
        "deployment": "unknown",
        "total_params": "n/a",
        "active_params": "n/a",
        "total_params_b": None,
        "active_params_b": None,
        "is_frontier": False,
        "sampling_regime": "unknown",
        "color": _FALLBACK_MODEL_COLORS[idx],
        "marker": "o",
    }


def _model_sort_key(model: str) -> tuple[int, str]:
    return (int(_model_meta(model)["order"]), str(model))


def _mode_sort_key(mode: str) -> tuple[int, str]:
    try:
        return (MODE_ORDER.index(mode), str(mode))
    except ValueError:
        return (99, str(mode))


def _source_label_summary(source_counts: dict[str, int]) -> tuple[str, bool]:
    """Summarize per-round reasoning token source counts into a compact label.

    Returns ``(label, is_exact)`` where ``is_exact`` is True only when every
    recorded round came from exact API reporting (``api``) or exact empty
    content (``exact_empty_content``).
    """
    clean = {k: int(v) for k, v in source_counts.items() if int(v) > 0}
    if not clean:
        return "unknown", False
    keys = set(clean.keys())
    if keys == {"api"}:
        return "api", True
    if keys == {"exact_empty_content"}:
        return "exact_empty", True
    if keys == {"estimated_from_reasoning_field"}:
        return "estimated", False
    if keys == {"none"}:
        return "none", True
    if keys == {"estimated_from_reasoning_field", "exact_empty_content"}:
        return "est+exact_empty", False
    if "api" in keys and "estimated_from_reasoning_field" in keys:
        return "mixed(api+est)", False
    if "estimated_from_reasoning_field" in keys:
        return "estimated(mixed)", False
    return "+".join(sorted(keys)), False


def _reasoning_source_is_api_only(source_counts: dict[str, int]) -> bool:
    clean = {k: int(v) for k, v in source_counts.items() if int(v) > 0}
    return bool(clean) and set(clean.keys()) == {"api"}


# ---------------------------------------------------------------------------
# Generic numeric / validation helpers
# ---------------------------------------------------------------------------
def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_float_or_none(value: Any) -> float | None:
    if not _is_finite_number(value):
        return None
    return float(value)


def _finite_float_or_zero(value: Any) -> float:
    value_f = _finite_float_or_none(value)
    return 0.0 if value_f is None else float(value_f)


def _require_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _require_valid_counts(n: Any, c: Any, k: Any | None = None) -> tuple[int, int, int | None]:
    n_i = _require_integer(n, "n")
    c_i = _require_integer(c, "c")
    if n_i < 0:
        raise ValueError(f"n must be >= 0, got {n_i}")
    if c_i < 0 or c_i > n_i:
        raise ValueError(f"c must satisfy 0 <= c <= n, got c={c_i}, n={n_i}")
    k_i: int | None = None
    if k is not None:
        k_i = _require_integer(k, "k")
        if k_i < 1:
            raise ValueError(f"k must be >= 1, got {k_i}")
    return n_i, c_i, k_i


def _median_or_none(values: Sequence[Any]) -> float | None:
    clean = [float(v) for v in values if _is_finite_number(v)]
    if not clean:
        return None
    return float(np.median(clean))


def _mean_or_none(values: Sequence[Any]) -> float | None:
    clean = [float(v) for v in values if _is_finite_number(v)]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _rel_path(path: Path | str) -> str:
    p = Path(path)
    try:
        resolved = p.resolve()
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return p.name


def _openable_plot_path(path: Path | str) -> str:
    """Relative POSIX path inside REPO_ROOT; openable POSIX path outside."""
    p = Path(path)
    try:
        resolved = p.resolve()
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return p.as_posix()


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return _rel_path(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (int,)):
        return value
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        return sanitize_trace_text(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    return sanitize_trace_text(str(value))


def _atomic_write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(
        _to_json_safe(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    _atomic_write_text(path, text + "\n")


# ---------------------------------------------------------------------------
# 1. Statistical & privacy helpers
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n trials, clamped to [0, 1]."""
    k_i = _require_integer(k, "k")
    n_i = _require_integer(n, "n")
    if n_i <= 0:
        raise ValueError(f"n must be > 0, got {n_i}")
    if k_i < 0 or k_i > n_i:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k_i}, n={n_i}")
    if isinstance(z, bool) or not _is_finite_number(z):
        raise ValueError("z must be a finite positive number")
    z_f = float(z)
    if z_f <= 0.0:
        raise ValueError(f"z must be > 0, got {z_f}")

    p = k_i / n_i
    denom = 1.0 + (z_f * z_f) / n_i
    center = (p + (z_f * z_f) / (2.0 * n_i)) / denom
    half = (z_f / denom) * math.sqrt(
        p * (1.0 - p) / n_i + (z_f * z_f) / (4.0 * n_i * n_i)
    )
    low = max(0.0, min(1.0, center - half))
    high = max(0.0, min(1.0, center + half))
    return float(low), float(high)


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Unbiased Codex pass@k estimator; returns None when n < k."""
    n_i, c_i, k_i = _require_valid_counts(n, c, k)
    assert k_i is not None
    if n_i < k_i:
        return None
    if n_i - c_i < k_i:
        return 1.0
    return float(1.0 - math.comb(n_i - c_i, k_i) / math.comb(n_i, k_i))


def pass_pow_k(n: int, c: int, k: int) -> float | None:
    """Unbiased tau-bench pass^k consistency estimator; None when n < k."""
    n_i, c_i, k_i = _require_valid_counts(n, c, k)
    assert k_i is not None
    if n_i < k_i:
        return None
    if c_i < k_i:
        return 0.0
    return float(math.comb(c_i, k_i) / math.comb(n_i, k_i))


def is_excluded_run(trace: Any) -> tuple[bool, str | None]:
    """Return whether a trace must be excluded from capability denominators."""
    if not isinstance(trace, dict):
        return True, "INVALID_TRACE"
    for status in EXCLUDED_TERMINAL_STATUSES:
        if trace.get("final_status") == status or trace.get("final_bucket") == status:
            return True, status

    effective_bucket = trace.get("final_bucket")
    if not effective_bucket and isinstance(trace.get("final_best"), dict):
        effective_bucket = trace["final_best"].get("bucket")
    if effective_bucket not in OUTCOME_BUCKETS:
        return True, "INVALID_TRACE"
    return False, None


_SENDER_ANGLE_RE = re.compile(r"<([^<>]+)>")


def redact_sender(sender: str | None) -> str:
    """Privacy-safe sender display (never emits a raw local-part/address)."""
    if sender is None:
        return "(unknown)"
    raw = str(sender).strip()
    if not raw:
        return "(unknown)"

    email = raw
    match = _SENDER_ANGLE_RE.search(raw)
    if match is not None and "@" in match.group(1):
        email = match.group(1).strip()
    elif match is not None and "@" not in raw:
        email = raw
    email = email.strip().strip("<>").strip()

    if "@" in email:
        local, domain = email.rsplit("@", 1)
        domain = domain.strip()
        if not local:
            first = "*"
        elif len(local) == 1:
            first = "*"
        else:
            first = local[0]
        return f"{first}***@{domain}" if domain else "(redacted)"
    return f"{email[0]}***" if email else "(redacted)"


def truncate_text(
    text: str | None,
    max_chars: int = 80,
    *,
    escape_markdown: bool = False,
) -> str:
    """Collapse whitespace, optionally escape pipes, and truncate with ellipsis."""
    cleaned = " ".join(str(text or "").split())
    if escape_markdown:
        cleaned = cleaned.replace("|", r"\|")
    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = 80
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 3:
        return cleaned[:limit]
    return cleaned[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# 2. Single-query business display
# ---------------------------------------------------------------------------
def _doc_get(doc: Any, key: str, default: Any = None) -> Any:
    if isinstance(doc, dict):
        return doc.get(key, default)
    return getattr(doc, key, default)


def _md_cell(value: Any, max_chars: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return "n/a"
        return f"{f:.4f}"
    return truncate_text(
        sanitize_trace_text(str(value)),
        max_chars=max_chars,
        escape_markdown=True,
    )


def _markdown_table(headers: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    safe_headers = [str(h).replace("|", r"\|").replace("\n", " ") for h in headers]
    lines = [
        "| " + " | ".join(safe_headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(row.get(h)) for h in headers) + " |")
    return "\n".join(lines)


_FORMULA_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (np.integer,)):
        return str(int(value))
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return str(f) if math.isfinite(f) else ""
    s = sanitize_trace_text(str(value))
    collapsed = " ".join(s.split())
    if (
        collapsed
        and collapsed[0] in ("=", "+", "-", "@", "\t", "\r")
        and not _FORMULA_NUMERIC_RE.match(collapsed)
    ):
        return "'" + collapsed
    return collapsed


def _to_csv(headers: Sequence[str], rows: Sequence[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(list(headers))
    for row in rows:
        writer.writerow([_csv_cell(row.get(h)) for h in headers])
    return buf.getvalue()


def _lookup_doc(docs: Sequence[Any], index: Any) -> tuple[bool, int]:
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        return False, -1
    idx = int(index)
    if idx < 0 or idx >= len(docs):
        return False, idx
    return True, idx


def render_topk_table_markdown(
    docs: Sequence[dict[str, Any]],
    indices: Sequence[Any],
    scores: Sequence[Any] | None = None,
    *,
    score_label: str = "Cosine",
    query_label: str | None = None,
    redact_pii: bool = True,
    max_subject_chars: int = 72,
    include_body_preview: bool = False,
    max_body_chars: int = 80,
) -> str:
    """Render a single-query Top-K result table as a Markdown table."""
    docs_seq = list(docs) if docs is not None else []
    indices_seq = list(indices) if indices is not None else []

    headers = ["Rank", "Doc ID", str(score_label), "Date", "Sender", "Subject"]
    if include_body_preview:
        headers.append("Preview")

    lines: list[str] = []
    if query_label is not None and str(query_label).strip():
        label = truncate_text(
            sanitize_trace_text(str(query_label)),
            max_chars=200,
            escape_markdown=True,
        )
        lines.append(f"**Query:** {label}")
        lines.append("")

    safe_headers = [str(h).replace("|", r"\|").replace("\n", " ") for h in headers]
    lines.append("| " + " | ".join(safe_headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")

    for rank, raw_idx in enumerate(indices_seq, start=1):
        score_raw: Any = None
        if scores is not None:
            try:
                score_raw = scores[rank - 1]
            except (IndexError, KeyError, TypeError):
                score_raw = None
        score_text = "n/a"
        if scores is not None and _is_finite_number(score_raw):
            score_text = f"{float(score_raw):.4f}"

        valid, idx = _lookup_doc(docs_seq, raw_idx)
        if not valid:
            row_cells = [str(rank), "(invalid)", score_text, "-", "-", "-"]
            if include_body_preview:
                row_cells.append("-")
        else:
            doc = docs_seq[idx]
            raw_doc_id = _doc_get(doc, "doc_id")
            if raw_doc_id is None:
                raw_doc_id = _doc_get(doc, "id", idx)
            doc_id_text = _md_cell(raw_doc_id, max_chars=40) or str(idx)

            date_text = _md_cell(_doc_get(doc, "date", ""), max_chars=40) or "-"
            sender_raw = _doc_get(doc, "sender")
            if sender_raw is None:
                sender_raw = _doc_get(doc, "from", "")
            sender_display = redact_sender(sender_raw) if redact_pii else sender_raw
            sender_text = _md_cell(sender_display, max_chars=64) or "-"

            subject_raw = _doc_get(doc, "subject", "")
            subject_text = truncate_text(
                sanitize_trace_text(str(subject_raw or "")),
                max_chars=max_subject_chars,
                escape_markdown=True,
            )
            row_cells = [str(rank), doc_id_text, score_text, date_text, sender_text, subject_text]
            if include_body_preview:
                body_raw = _doc_get(doc, "body", "")
                if body_raw is None:
                    body_raw = ""
                body_preview = truncate_text(
                    sanitize_trace_text(str(body_raw)),
                    max_chars=max_body_chars,
                    escape_markdown=True,
                )
                row_cells.append(body_preview)
        lines.append("| " + " | ".join(row_cells) + " |")

    return "\n".join(lines)


def _save_figure(
    fig: Any,
    out_path: Path,
    *,
    dpi: int = 300,
    also_pdf: bool = False,
) -> tuple[Path, Path | None]:
    png_path = Path(out_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(png_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.05)
        pdf_path: Path | None = None
        if also_pdf:
            pdf_path = png_path.with_suffix(".pdf")
            fig.savefig(pdf_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.05)
    return png_path, pdf_path


_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def _parse_year_month(value: Any) -> tuple[int, int] | None:
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return None
    text = str(value).strip()
    if not text:
        return None
    match = _DATE_RE.match(text)
    if match is None:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        datetime(year, month, day)
    except ValueError:
        return None
    return year, month


def plot_timeline_distribution(
    docs: Sequence[dict[str, Any]],
    hit_indices: Sequence[Any],
    out_path: Path | str,
    *,
    title: str = "Email Timeline Distribution (Top-K vs Corpus)",
    dpi: int = 300,
    also_pdf: bool = False,
) -> dict[str, Any]:
    """Plot monthly corpus background vs Top-K hit date distribution."""
    docs_seq = list(docs) if docs is not None else []
    hits_seq = list(hit_indices) if hit_indices is not None else []

    corpus_counts: dict[tuple[int, int], int] = {}
    n_corpus_dated = 0
    n_corpus_skipped = 0
    for doc in docs_seq:
        ym = _parse_year_month(_doc_get(doc, "date"))
        if ym is None:
            n_corpus_skipped += 1
        else:
            n_corpus_dated += 1
            corpus_counts[ym] = corpus_counts.get(ym, 0) + 1

    hit_counts: dict[tuple[int, int], int] = {}
    n_hits_dated = 0
    n_hits_skipped = 0
    for raw_idx in hits_seq:
        valid, idx = _lookup_doc(docs_seq, raw_idx)
        if not valid:
            n_hits_skipped += 1
            continue
        ym = _parse_year_month(_doc_get(docs_seq[idx], "date"))
        if ym is None:
            n_hits_skipped += 1
        else:
            n_hits_dated += 1
            hit_counts[ym] = hit_counts.get(ym, 0) + 1

    fig, ax_left = plt.subplots(figsize=(10.5, 4.8))
    try:
        all_keys = sorted(set(corpus_counts) | set(hit_counts))
        if not all_keys:
            ax_left.text(
                0.5,
                0.5,
                "No valid dates available",
                ha="center",
                va="center",
                fontsize=12,
                transform=ax_left.transAxes,
            )
            ax_left.set_axis_off()
            ax_left.set_title(title)
        else:
            x = np.arange(len(all_keys), dtype=np.float64)
            labels = [f"{year:04d}-{month:02d}" for year, month in all_keys]
            corpus_vals = np.array([corpus_counts.get(k, 0) for k in all_keys], dtype=np.float64)
            hit_vals = np.array([hit_counts.get(k, 0) for k in all_keys], dtype=np.float64)

            if n_corpus_dated > 0:
                ax_left.bar(
                    x,
                    corpus_vals,
                    width=0.80,
                    color="#cbd5e1",
                    edgecolor="#64748b",
                    linewidth=0.4,
                    label="Corpus (dated docs)",
                    zorder=1,
                )
                ax_left.set_ylabel("Corpus documents")
                ax_right = ax_left.twinx()
                ax_right.bar(
                    x,
                    hit_vals,
                    width=0.42,
                    color="#dc2626",
                    alpha=0.85,
                    label="Top-K hits",
                    zorder=2,
                )
                ax_right.set_ylabel("Top-K hits")

                handles_left, labels_left = ax_left.get_legend_handles_labels()
                handles_right, labels_right = ax_right.get_legend_handles_labels()
                ax_left.legend(
                    handles_left + handles_right,
                    labels_left + labels_right,
                    loc="upper right",
                    frameon=False,
                    fontsize=8,
                )
            else:
                ax_left.bar(
                    x,
                    hit_vals,
                    width=0.65,
                    color="#dc2626",
                    alpha=0.85,
                    label="Top-K hits",
                )
                ax_left.set_ylabel("Top-K hits")
                ax_left.legend(loc="upper right", frameon=False, fontsize=8)

            ax_left.set_xticks(x)
            step = max(1, int(math.ceil(len(labels) / 18)))
            tick_positions = list(range(0, len(labels), step))
            ax_left.set_xticks([float(x[i]) for i in tick_positions])
            ax_left.set_xticklabels(
                [labels[i] for i in tick_positions],
                rotation=45,
                ha="right",
                fontsize=8,
            )
            ax_left.set_xlabel("Month (YYYY-MM)")
            ax_left.set_title(title)
            ax_left.grid(True, axis="y", linestyle=":", alpha=0.35)
        png_path, pdf_path = _save_figure(
            fig, Path(out_path), dpi=dpi, also_pdf=also_pdf
        )
    finally:
        plt.close(fig)

    return {
        "png": _openable_plot_path(png_path),
        "pdf": _openable_plot_path(pdf_path) if pdf_path is not None else None,
        "n_corpus_dated": int(n_corpus_dated),
        "n_corpus_skipped": int(n_corpus_skipped),
        "n_hits_dated": int(n_hits_dated),
        "n_hits_skipped": int(n_hits_skipped),
    }


def plot_pca_scatter(
    vectors: Any,
    hit_indices: Sequence[Any],
    out_path: Path | str,
    *,
    query_vector: Any = None,
    max_bg_points: int = 3000,
    seed: int = 42,
    title: str = "Embedding PCA Projection (Top-K Hits)",
    dpi: int = 300,
    also_pdf: bool = False,
) -> dict[str, Any]:
    """Pure-NumPy 2D PCA scatter of background sample, Top-K hits, and query."""
    try:
        arr = np.asarray(vectors, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.empty((0, 0), dtype=np.float64)

    if arr.ndim == 1 and arr.size == 0:
        arr = np.empty((0, 0), dtype=np.float64)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        arr = np.empty((0, 0), dtype=np.float64)

    n_docs = int(arr.shape[0]) if arr.ndim == 2 else 0
    dim = int(arr.shape[1]) if arr.ndim == 2 else 0

    ratios = [0.0, 0.0]
    n_bg_plotted = 0
    n_hits_plotted = 0

    if hit_indices is None:
        hit_seq: list[Any] = []
    elif isinstance(hit_indices, (int, np.integer)) and not isinstance(hit_indices, bool):
        hit_seq = [hit_indices]
    else:
        hit_seq = list(hit_indices)

    if n_docs <= 0 or dim <= 0:
        fig, ax = plt.subplots(figsize=(8.4, 5.6))
        try:
            ax.text(
                0.5,
                0.5,
                "No vectors available for PCA projection",
                ha="center",
                va="center",
                fontsize=12,
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            ax.set_title(title)
            png_path, pdf_path = _save_figure(
                fig, Path(out_path), dpi=dpi, also_pdf=also_pdf
            )
        finally:
            plt.close(fig)
        return {
            "png": _openable_plot_path(png_path),
            "pdf": _openable_plot_path(pdf_path) if pdf_path is not None else None,
            "explained_var_ratio": ratios,
            "n_bg_plotted": 0,
            "n_hits_plotted": 0,
        }

    try:
        max_bg = int(max_bg_points)
    except (TypeError, ValueError):
        max_bg = 3000
    sample_size = min(n_docs, max(1, max_bg))
    rng = np.random.default_rng(seed)
    if n_docs > sample_size:
        sample_idx = np.sort(rng.choice(n_docs, size=sample_size, replace=False))
    else:
        sample_idx = np.arange(n_docs, dtype=np.int64)

    x_bg = arr[sample_idx]
    mean_vec = x_bg.mean(axis=0, keepdims=True)
    centered_bg = x_bg - mean_vec

    try:
        _, singular_values, vt = np.linalg.svd(centered_bg, full_matrices=False)
    except np.linalg.LinAlgError:
        singular_values = np.zeros(0, dtype=np.float64)
        vt = np.zeros((0, dim), dtype=np.float64)

    total_var = float(np.sum(singular_values * singular_values)) if singular_values.size else 0.0
    components = np.zeros((2, dim), dtype=np.float64)
    n_components = min(2, int(vt.shape[0]))
    if n_components > 0:
        components[:n_components, :] = vt[:n_components, :]

    if total_var > 0.0 and singular_values.size:
        ratios = [
            float((singular_values[i] ** 2) / total_var) if i < singular_values.size else 0.0
            for i in range(2)
        ]
    else:
        ratios = [0.0, 0.0]

    bg_xy = (x_bg - mean_vec) @ components.T
    n_bg_plotted = int(bg_xy.shape[0])

    valid_hits: list[int] = []
    seen: set[int] = set()
    for raw_idx in hit_seq:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, np.integer)):
            continue
        idx = int(raw_idx)
        if idx < 0 or idx >= n_docs or idx in seen:
            continue
        seen.add(idx)
        valid_hits.append(idx)

    if valid_hits:
        hit_xy = (arr[valid_hits] - mean_vec) @ components.T
    else:
        hit_xy = np.empty((0, 2), dtype=np.float64)
    n_hits_plotted = len(valid_hits)

    query_xy: np.ndarray | None = None
    if query_vector is not None:
        try:
            qv = np.asarray(query_vector, dtype=np.float64)
            if qv.ndim == 2 and qv.shape[0] == 1:
                qv = qv.reshape(-1)
            if qv.ndim == 1 and qv.shape[0] == dim:
                query_xy = (qv.reshape(1, -1) - mean_vec) @ components.T
        except (TypeError, ValueError):
            query_xy = None

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    try:
        if n_bg_plotted > 0:
            ax.scatter(
                bg_xy[:, 0],
                bg_xy[:, 1],
                s=12,
                c="#94a3b8",
                alpha=0.35,
                edgecolors="none",
                label=f"Background sample (n={n_bg_plotted})",
                zorder=1,
            )
        if n_hits_plotted > 0:
            ax.scatter(
                hit_xy[:, 0],
                hit_xy[:, 1],
                s=70,
                c="#dc2626",
                edgecolors="#111827",
                linewidths=0.6,
                label=f"Top-K hits (n={n_hits_plotted})",
                zorder=4,
            )
            for rank, (hx, hy) in enumerate(hit_xy, start=1):
                ax.annotate(
                    f"#{rank}",
                    (float(hx), float(hy)),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color="#7f1d1d",
                    zorder=5,
                )
        if query_xy is not None:
            ax.scatter(
                [float(query_xy[0, 0])],
                [float(query_xy[0, 1])],
                marker="*",
                s=220,
                c="#2563eb",
                edgecolors="#1e3a8a",
                linewidths=0.6,
                label="Query vector",
                zorder=6,
            )

        ax.set_xlabel(f"PC1 ({ratios[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({ratios[1] * 100:.1f}%)")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.35)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="best", frameon=False, fontsize=8)
        png_path, pdf_path = _save_figure(
            fig, Path(out_path), dpi=dpi, also_pdf=also_pdf
        )
    finally:
        plt.close(fig)

    return {
        "png": _openable_plot_path(png_path),
        "pdf": _openable_plot_path(pdf_path) if pdf_path is not None else None,
        "explained_var_ratio": ratios,
        "n_bg_plotted": int(n_bg_plotted),
        "n_hits_plotted": int(n_hits_plotted),
    }


# ---------------------------------------------------------------------------
# 3. Batch experiment aggregation
# ---------------------------------------------------------------------------
def load_run_traces(
    runs_dir: Path | str,
    *,
    pattern: str = "*.json",
    source_batch: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load run trace JSON files from a single directory in deterministic order.

    Never scans subdirectories recursively so pilot/smoke folders cannot leak
    into frozen experiment batches.
    """
    directory = Path(runs_dir)
    if not directory.is_dir():
        return [], []

    batch_label = (
        str(source_batch).strip()
        if source_batch is not None and str(source_batch).strip()
        else directory.name
    )
    loaded: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    candidate_paths = sorted(directory.glob(pattern), key=lambda p: p.name)
    for path in candidate_paths:
        if path.name.startswith(".") or not path.is_file():
            continue
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            invalid.append(
                {"file": path.name, "source_batch": batch_label, "reason": "invalid_json"}
            )
            continue
        if not isinstance(data, dict):
            invalid.append(
                {"file": path.name, "source_batch": batch_label, "reason": "not_dict"}
            )
            continue
        record = dict(data)
        record["_source_file"] = path.name
        record["_source_batch"] = batch_label
        loaded.append(record)
    return loaded, invalid


def load_run_batches(
    runs_dirs: Sequence[Path | str | tuple[str, Path | str]],
    *,
    pattern: str = "*.json",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Load traces strictly from an explicit allow-list of batch directories.

    Raises ``ValueError`` immediately if two distinct batches contain the same
    ``(scenario_id, model, mode, codegen_mode, seed)`` key.
    """
    all_loaded: list[dict[str, Any]] = []
    all_invalid: list[dict[str, Any]] = []
    loaded_batches: list[str] = []
    seen_batch_keys: dict[tuple[str, str, str, str, Any], tuple[str, str]] = {}

    for item in runs_dirs:
        if isinstance(item, tuple):
            batch_label, raw_dir = str(item[0]).strip(), Path(item[1])
        else:
            raw_dir = Path(item)
            batch_label = raw_dir.name
        if not batch_label:
            raise ValueError(f"Empty batch label for directory: {raw_dir}")
        if not raw_dir.is_dir():
            continue
        loaded_batches.append(batch_label)
        traces, invalid = load_run_traces(
            raw_dir, pattern=pattern, source_batch=batch_label
        )
        for trace in traces:
            seed_key = _seed_match_key(trace.get("seed"))
            if seed_key is not None:
                s_id, model, mode, cg = _cell_key(trace)
                full_key = (s_id, model, mode, cg, seed_key)
                prev = seen_batch_keys.get(full_key)
                if prev is not None and prev[0] != batch_label:
                    raise ValueError(
                        "Cross-batch cell/seed collision detected for "
                        f"({s_id}, {model}, {mode}, {cg}, seed={trace.get('seed')}): "
                        f"batch '{prev[0]}' ({prev[1]}) vs batch '{batch_label}' "
                        f"({trace.get('_source_file')})"
                    )
                seen_batch_keys[full_key] = (
                    batch_label,
                    str(trace.get("_source_file") or ""),
                )
        all_loaded.extend(traces)
        all_invalid.extend(invalid)
    return all_loaded, all_invalid, loaded_batches


def _extract_reasoning_source_counts(
    trace: dict[str, Any], rounds: Sequence[dict[str, Any]]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for round_entry in rounds:
        src = round_entry.get("reasoning_tokens_source")
        if src is None or str(src).strip() == "":
            continue
        label = str(src).strip()
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        top_sources = trace.get("reasoning_tokens_sources")
        if isinstance(top_sources, list):
            for src in top_sources:
                if src is None or str(src).strip() == "":
                    continue
                label = str(src).strip()
                counts[label] = counts.get(label, 0) + 1
        elif isinstance(top_sources, str) and top_sources.strip():
            counts[top_sources.strip()] = max(1, len(rounds))
    return counts


def _extract_sampling_regime(trace: dict[str, Any]) -> str:
    temp = trace.get("temperature")
    top_p = trace.get("top_p")
    max_tokens = trace.get("max_tokens")
    model = str(trace.get("model") or "").strip()
    if temp is None and top_p is None:
        if model == "kimi-k3.1-pro":
            base = "server-fixed thinking (temp/top_p omitted)"
        else:
            base = "server-default (temp/top_p omitted)"
    else:
        parts: list[str] = []
        if _is_finite_number(temp):
            parts.append(f"T={float(temp):g}")
        if _is_finite_number(top_p):
            parts.append(f"top_p={float(top_p):g}")
        base = ", ".join(parts) if parts else "unknown"
    if _is_finite_number(max_tokens):
        return f"{base}, max_tok={int(float(max_tokens))}"
    return base


def _merge_source_counts(dicts: Sequence[dict[str, int]]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            iv = int(v)
            if iv > 0:
                merged[k] = merged.get(k, 0) + iv
    return dict(sorted(merged.items()))


def _summarize_sampling_regimes(regimes: Sequence[str], *, model: str = "") -> str:
    unique = sorted({str(r).strip() for r in regimes if str(r).strip()})
    if not unique:
        return str(_model_meta(model)["sampling_regime"]) if model else "unknown"
    if len(unique) == 1:
        return unique[0]
    if model == "deepseek-flash":
        return "V0/V1/V2: T=0; V1_rs5: T=0.7, max_tok=12288"
    return "; ".join(unique)


def _normalize_mode_safe(value: Any) -> str:
    try:
        return normalize_mode(value)
    except (ValueError, TypeError):
        return str(value or "unknown").strip() or "unknown"


def _cell_key(trace: dict[str, Any]) -> tuple[str, str, str, str]:
    scenario_id = str(trace.get("scenario_id") or "UNKNOWN").strip().upper()
    model = str(trace.get("model") or "unknown").strip()
    mode = _normalize_mode_safe(trace.get("mode"))
    codegen_mode = str(trace.get("codegen_mode") or "unknown").strip().lower()
    return scenario_id, model, mode, codegen_mode


def _rounds_of(trace: dict[str, Any]) -> list[dict[str, Any]]:
    rounds = trace.get("rounds")
    if not isinstance(rounds, list):
        return []
    return [r for r in rounds if isinstance(r, dict)]


def _sum_round_field(
    rounds: Sequence[dict[str, Any]], field: str
) -> float | int | None:
    total: float | int = 0
    found = False
    for round_entry in rounds:
        if not isinstance(round_entry, dict):
            continue
        value = round_entry.get(field)
        if not _is_finite_number(value):
            continue
        found = True
        f = float(value)
        if f.is_integer():
            total += int(f)
        else:
            total += f
    if not found:
        return None
    return total


def _resolve_token_field(
    trace: dict[str, Any],
    top_key: str,
    round_key: str,
    rounds: Sequence[dict[str, Any]],
) -> float | int | None:
    if top_key in trace and trace.get(top_key) is not None and _is_finite_number(trace.get(top_key)):
        f = float(trace[top_key])
        return int(f) if f.is_integer() else f
    return _sum_round_field(rounds, round_key)


def _extract_run_tokens(trace: dict[str, Any]) -> dict[str, Any]:
    rounds = _rounds_of(trace)
    prompt_tokens = _resolve_token_field(
        trace, "total_prompt_tokens", "prompt_tokens", rounds
    )
    completion_tokens = _resolve_token_field(
        trace, "total_completion_tokens", "completion_tokens", rounds
    )
    reasoning_tokens = _resolve_token_field(
        trace, "total_reasoning_tokens", "reasoning_tokens", rounds
    )
    total_tokens = _resolve_token_field(
        trace, "total_tokens", "total_tokens", rounds
    )
    latency = _resolve_token_field(
        trace, "total_llm_latency_s", "llm_latency_s", rounds
    )
    retries = _resolve_token_field(
        trace, "total_infra_retries", "infra_retries", rounds
    )
    reasoning_source_counts = _extract_reasoning_source_counts(trace, rounds)
    reasoning_source_label, reasoning_source_exact = _source_label_summary(
        reasoning_source_counts
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "total_llm_latency_s": float(latency) if _is_finite_number(latency) else None,
        "total_infra_retries": int(retries) if _is_finite_number(retries) else 0,
        "reasoning_tokens_source_counts": reasoning_source_counts,
        "reasoning_tokens_source": reasoning_source_label,
        "reasoning_tokens_source_is_exact": reasoning_source_exact,
        "reasoning_tokens_source_is_api_only": _reasoning_source_is_api_only(
            reasoning_source_counts
        ),
    }


def _seed_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, bool) or value is None:
        return 1, str(value or "")
    try:
        if isinstance(value, (int, np.integer)):
            return 0, int(value)
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            return 0, int(value)
        if isinstance(value, str) and value.strip():
            return 0, int(value.strip())
    except (TypeError, ValueError, OverflowError):
        pass
    return 1, str(value)


def _seed_match_key(value: Any) -> tuple[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("num", int(value))
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return None
        return ("num", int(f)) if f.is_integer() else ("float", f)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            try:
                return ("num", int(stripped))
            except (TypeError, ValueError, OverflowError):
                try:
                    f = float(stripped)
                    if math.isfinite(f) and f.is_integer():
                        return ("num", int(f))
                except (TypeError, ValueError, OverflowError):
                    pass
        return ("str", value)
    try:
        hash(value)
        return (type(value).__name__, value)
    except TypeError:
        return ("repr", repr(value))


def _round_number(round_entry: dict[str, Any], fallback: int) -> int:
    value = round_entry.get("round")
    if _is_finite_number(value):
        f = float(value)
        if f.is_integer():
            return int(f)
    return int(fallback)


def _extract_first_success_round(trace: dict[str, Any], rounds: Sequence[dict[str, Any]]) -> int | None:
    if "first_success_round" in trace:
        value = trace.get("first_success_round")
        if value is None or isinstance(value, bool):
            return None
        if _is_finite_number(value):
            f = float(value)
            if f.is_integer():
                return int(f)
        return None
    for pos, round_entry in enumerate(rounds, start=1):
        if round_entry.get("bucket") == "SUCCESS":
            return _round_number(round_entry, pos)
    return None


def _extract_regressed(trace: dict[str, Any], rounds: Sequence[dict[str, Any]]) -> bool:
    if "regressed_after_success" in trace and isinstance(
        trace.get("regressed_after_success"), bool
    ):
        return bool(trace["regressed_after_success"])
    seen_success = False
    for round_entry in rounds:
        bucket = round_entry.get("bucket")
        if bucket == "SUCCESS":
            seen_success = True
        elif seen_success:
            return True
    return False


def _extract_bucket(summary: Any, fallback: str | None) -> str | None:
    if isinstance(summary, dict):
        bucket = summary.get("bucket")
        if bucket in OUTCOME_BUCKETS:
            return str(bucket)
    return fallback if fallback in OUTCOME_BUCKETS else None


def _extract_rounds_used(trace: dict[str, Any], rounds: Sequence[dict[str, Any]]) -> float | int:
    value = trace.get("rounds_used")
    if _is_finite_number(value):
        f = float(value)
        return int(f) if f.is_integer() else f
    return len(rounds)


def _build_valid_run_info(trace: dict[str, Any]) -> dict[str, Any]:
    rounds = _rounds_of(trace)
    final_best = trace.get("final_best")
    final_last = trace.get("final_last")
    raw_final_bucket = trace.get("final_bucket")
    if raw_final_bucket not in OUTCOME_BUCKETS:
        raw_final_bucket = None
    best_bucket = _extract_bucket(final_best, raw_final_bucket)
    if best_bucket is None and isinstance(final_best, dict):
        best_bucket = _extract_bucket(final_best, None)
    fallback_bucket = raw_final_bucket if raw_final_bucket is not None else best_bucket
    last_bucket = _extract_bucket(final_last, fallback_bucket)

    best_fqps = _finite_float_or_zero(
        final_best.get("feasible_qps") if isinstance(final_best, dict) else None
    )
    last_fqps = _finite_float_or_zero(
        final_last.get("feasible_qps") if isinstance(final_last, dict) else None
    )
    oracle = _finite_float_or_zero(trace.get("oracle_best_feasible_qps"))

    best_norm_raw = (
        final_best.get("feasible_qps_normalized") if isinstance(final_best, dict) else None
    )
    last_norm_raw = (
        final_last.get("feasible_qps_normalized") if isinstance(final_last, dict) else None
    )
    best_norm = _finite_float_or_none(best_norm_raw)
    if best_norm is None and oracle > 0.0:
        best_norm = best_fqps / oracle
    last_norm = _finite_float_or_none(last_norm_raw)
    if last_norm is None and oracle > 0.0:
        last_norm = last_fqps / oracle

    first_success_round = _extract_first_success_round(trace, rounds)
    regressed = _extract_regressed(trace, rounds)
    tokens = _extract_run_tokens(trace)
    rounds_used = _extract_rounds_used(trace, rounds)
    source_batch = str(trace.get("_source_batch") or trace.get("source_batch") or "").strip()
    sampling_regime = _extract_sampling_regime(trace)

    return {
        "seed": trace.get("seed"),
        "created_at_utc": trace.get("created_at_utc"),
        "source_file": trace.get("_source_file"),
        "source_batch": source_batch,
        "sampling_regime": sampling_regime,
        "best_bucket": best_bucket,
        "last_bucket": last_bucket,
        "best_fqps": float(best_fqps),
        "last_fqps": float(last_fqps),
        "oracle": float(oracle),
        "best_fqps_norm": best_norm,
        "last_fqps_norm": last_norm,
        "first_success_round": first_success_round,
        "regressed_after_success": bool(regressed),
        "rounds": rounds,
        "rounds_used": rounds_used,
        "tokens": tokens,
    }


def _initialize_outcome_counts() -> dict[str, int]:
    return {bucket: 0 for bucket in OUTCOME_BUCKETS}


def _initialize_failure_counts() -> dict[str, int]:
    return {bucket: 0 for bucket in FAILURE_ONLY_BUCKETS}


def aggregate_experiment_runs(
    traces: Sequence[dict[str, Any]],
    *,
    invalid_files: Sequence[dict[str, Any]] | None = None,
    z: float = Z_95,
) -> dict[str, Any]:
    """Aggregate LLM run traces into per-cell metrics and macro summaries."""
    if isinstance(z, bool) or not _is_finite_number(z) or float(z) <= 0.0:
        raise ValueError("z must be a finite positive number")

    trace_list = list(traces) if traces is not None else []
    invalid_list = list(invalid_files) if invalid_files is not None else []

    exclusion_counts = {
        "total_input_records": 0,
        "invalid_json_files": int(len(invalid_list)),
        "invalid_trace_records": 0,
        "infra_error_runs": 0,
        "config_error_runs": 0,
        "duplicate_seed_runs": 0,
        "excluded_total": 0,
        "valid_runs": 0,
    }
    duplicate_seed_warnings: list[dict[str, Any]] = []
    excluded_error_tokens = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "infra_retries": 0,
    }

    # Cross-batch collision guard: never silently merge/overwrite identical
    # (scenario, model, mode, codegen, seed) keys arriving from two different
    # named source batches.
    seen_batch_keys: dict[tuple[str, str, str, str, Any], tuple[str, str]] = {}
    for trace in trace_list:
        if not isinstance(trace, dict):
            continue
        batch_label = str(
            trace.get("_source_batch") or trace.get("source_batch") or ""
        ).strip()
        if not batch_label:
            continue
        seed_key = _seed_match_key(trace.get("seed"))
        if seed_key is None:
            continue
        s_id, model, mode, cg = _cell_key(trace)
        full_key = (s_id, model, mode, cg, seed_key)
        prev = seen_batch_keys.get(full_key)
        if prev is not None and prev[0] != batch_label:
            raise ValueError(
                "Cross-batch cell/seed collision detected for "
                f"({s_id}, {model}, {mode}, {cg}, seed={trace.get('seed')}): "
                f"batch '{prev[0]}' ({prev[1]}) vs batch '{batch_label}' "
                f"({trace.get('_source_file')})"
            )
        seen_batch_keys[full_key] = (
            batch_label,
            str(trace.get("_source_file") or ""),
        )

    groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for trace in trace_list:
        if not isinstance(trace, dict):
            exclusion_counts["invalid_trace_records"] += 1
            continue
        key = _cell_key(trace)
        group = groups.get(key)
        if group is None:
            group = {
                "n_runs_total_in_cell": 0,
                "excluded_infra_error": 0,
                "excluded_config_error": 0,
                "excluded_invalid": 0,
                "excluded_duplicate_seed": 0,
                "valid_records": [],
            }
            groups[key] = group
        group["n_runs_total_in_cell"] += 1

        excluded, reason = is_excluded_run(trace)
        if excluded:
            if reason == "INFRA_ERROR":
                exclusion_counts["infra_error_runs"] += 1
                group["excluded_infra_error"] += 1
            elif reason == "CONFIG_ERROR":
                exclusion_counts["config_error_runs"] += 1
                group["excluded_config_error"] += 1
            else:
                exclusion_counts["invalid_trace_records"] += 1
                group["excluded_invalid"] += 1
            if reason in EXCLUDED_TERMINAL_STATUSES:
                err_tokens = _extract_run_tokens(trace)
                excluded_error_tokens["prompt_tokens"] += (
                    err_tokens["prompt_tokens"] or 0
                )
                excluded_error_tokens["completion_tokens"] += (
                    err_tokens["completion_tokens"] or 0
                )
                excluded_error_tokens["reasoning_tokens"] += (
                    err_tokens["reasoning_tokens"] or 0
                )
                excluded_error_tokens["total_tokens"] += (
                    err_tokens["total_tokens"] or 0
                )
                excluded_error_tokens["infra_retries"] += (
                    err_tokens["total_infra_retries"] or 0
                )
            continue
        group["valid_records"].append(trace)

    # Gate 2b R1: deduplicate valid runs sharing the same normalized seed within
    # a cell so duplicated/backup JSON files cannot silently inflate n_valid.
    for key in sorted(groups.keys()):
        scenario_id, model, mode, codegen_mode = key
        group = groups[key]
        raw_valid = group["valid_records"]
        if len(raw_valid) <= 1:
            continue
        # Deterministic ordering: keep the latest (created_at_utc, _source_file).
        ordered = sorted(
            enumerate(raw_valid),
            key=lambda pair: (
                str(pair[1].get("created_at_utc") or ""),
                str(pair[1].get("_source_file") or ""),
                pair[0],
            ),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        seen_seed_keys: set[tuple[str, Any]] = set()
        for _orig_idx, trace in ordered:
            seed_key = _seed_match_key(trace.get("seed"))
            if seed_key is not None and seed_key in seen_seed_keys:
                group["excluded_duplicate_seed"] += 1
                exclusion_counts["duplicate_seed_runs"] += 1
                duplicate_seed_warnings.append(
                    {
                        "scenario_id": scenario_id,
                        "model": model,
                        "mode": mode,
                        "codegen_mode": codegen_mode,
                        "seed": trace.get("seed"),
                        "dropped_file": sanitize_trace_text(
                            Path(str(trace.get("_source_file") or "")).name
                        ),
                    }
                )
                continue
            if seed_key is not None:
                seen_seed_keys.add(seed_key)
            kept.append(trace)
        group["valid_records"] = kept

    exclusion_counts["total_input_records"] = len(trace_list) + len(invalid_list)
    exclusion_counts["excluded_total"] = (
        exclusion_counts["invalid_json_files"]
        + exclusion_counts["invalid_trace_records"]
        + exclusion_counts["infra_error_runs"]
        + exclusion_counts["config_error_runs"]
        + exclusion_counts["duplicate_seed_runs"]
    )
    exclusion_counts["valid_runs"] = sum(
        len(group["valid_records"]) for group in groups.values()
    )

    cells: list[dict[str, Any]] = []
    run_infos_by_cell: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}

    for key in sorted(groups.keys()):
        scenario_id, model, mode, codegen_mode = key
        group = groups[key]
        valid_records = sorted(
            group["valid_records"],
            key=lambda t: (
                _seed_sort_key(t.get("seed")),
                str(t.get("created_at_utc") or ""),
                str(t.get("_source_file") or ""),
            ),
        )
        run_infos = [_build_valid_run_info(trace) for trace in valid_records]
        run_infos_by_cell[key] = run_infos

        n_valid = len(run_infos)
        n_runs_total_in_cell = int(group["n_runs_total_in_cell"])
        excluded_infra_error = int(group["excluded_infra_error"])
        excluded_config_error = int(group["excluded_config_error"])
        excluded_invalid = int(group["excluded_invalid"])
        excluded_duplicate_seed = int(group["excluded_duplicate_seed"])

        k_success = sum(1 for r in run_infos if r["best_bucket"] == "SUCCESS")
        success_count_str = f"{k_success}/{n_valid}"
        if n_valid > 0:
            pass_at_1: float | None = float(k_success / n_valid)
            low, high = wilson_ci(k_success, n_valid, z=z)
            pass_at_1_ci95: dict[str, float | None] = {"low": low, "high": high}
        else:
            pass_at_1 = None
            pass_at_1_ci95 = {"low": None, "high": None}
        pass_at_3 = pass_at_k(n_valid, k_success, 3)
        pass_pow_3 = pass_pow_k(n_valid, k_success, 3)

        round1_success_count = sum(
            1 for r in run_infos if r["first_success_round"] == 1
        )
        round1_success_rate = (
            float(round1_success_count / n_valid) if n_valid > 0 else None
        )

        final_last_success_count = sum(
            1 for r in run_infos if r["last_bucket"] == "SUCCESS"
        )
        if n_valid > 0:
            final_last_pass_at_1: float | None = float(
                final_last_success_count / n_valid
            )
            last_low, last_high = wilson_ci(final_last_success_count, n_valid, z=z)
            final_last_ci95: dict[str, float | None] = {
                "low": last_low,
                "high": last_high,
            }
        else:
            final_last_pass_at_1 = None
            final_last_ci95 = {"low": None, "high": None}

        n_runs_with_any_success = sum(
            1 for r in run_infos if r["first_success_round"] is not None
        )
        regressed_after_success_count = sum(
            1 for r in run_infos if r["regressed_after_success"]
        )
        regression_rate = (
            float(regressed_after_success_count / n_valid) if n_valid > 0 else None
        )
        regressed_given_success = sum(
            1
            for r in run_infos
            if r["regressed_after_success"] and r["first_success_round"] is not None
        )
        regression_rate_given_success = (
            float(regressed_given_success / n_runs_with_any_success)
            if n_runs_with_any_success > 0
            else None
        )

        best_gt_last_fqps_count = sum(
            1 for r in run_infos if r["best_fqps"] > r["last_fqps"] + 1e-9
        )
        best_gt_last_fqps_rate = (
            float(best_gt_last_fqps_count / n_valid) if n_valid > 0 else None
        )

        best_fqps_values = [float(r["best_fqps"]) for r in run_infos]
        last_fqps_values = [float(r["last_fqps"]) for r in run_infos]
        best_fqps_median = _median_or_none(best_fqps_values)
        best_fqps_min = float(min(best_fqps_values)) if best_fqps_values else None
        best_fqps_max = float(max(best_fqps_values)) if best_fqps_values else None
        best_fqps_norm_median = _median_or_none(
            [r["best_fqps_norm"] for r in run_infos if r["best_fqps_norm"] is not None]
        )
        last_fqps_median = _median_or_none(last_fqps_values)
        last_fqps_min = float(min(last_fqps_values)) if last_fqps_values else None
        last_fqps_max = float(max(last_fqps_values)) if last_fqps_values else None
        last_fqps_norm_median = _median_or_none(
            [r["last_fqps_norm"] for r in run_infos if r["last_fqps_norm"] is not None]
        )

        outcome_bucket_counts = _initialize_outcome_counts()
        for r in run_infos:
            bucket = r["best_bucket"]
            if bucket in outcome_bucket_counts:
                outcome_bucket_counts[bucket] += 1
        outcome_bucket_shares = {
            bucket: (float(count / n_valid) if n_valid > 0 else 0.0)
            for bucket, count in outcome_bucket_counts.items()
        }

        n_failed = n_valid - k_success
        failure_only_bucket_counts = _initialize_failure_counts()
        for r in run_infos:
            bucket = r["best_bucket"]
            if bucket in failure_only_bucket_counts:
                failure_only_bucket_counts[bucket] += 1
        failure_only_bucket_shares = {
            bucket: (float(count / n_failed) if n_failed > 0 else 0.0)
            for bucket, count in failure_only_bucket_counts.items()
        }

        round_outcome_bucket_counts = _initialize_outcome_counts()
        round_failure_only_bucket_counts = _initialize_failure_counts()
        for r in run_infos:
            for round_entry in r["rounds"]:
                bucket = round_entry.get("bucket")
                if bucket in round_outcome_bucket_counts:
                    round_outcome_bucket_counts[bucket] += 1
                if bucket in round_failure_only_bucket_counts:
                    round_failure_only_bucket_counts[bucket] += 1

        mean_rounds_used = (
            float(sum(float(r["rounds_used"]) for r in run_infos) / n_valid)
            if n_valid > 0
            else 0.0
        )

        def _sum_opt(values: Sequence[Any]) -> tuple[float | int, int]:
            present = [v for v in values if v is not None]
            return sum(present), len(values) - len(present)

        total_prompt_tokens, missing_prompt = _sum_opt(
            [r["tokens"]["prompt_tokens"] for r in run_infos]
        )
        total_completion_tokens, missing_completion = _sum_opt(
            [r["tokens"]["completion_tokens"] for r in run_infos]
        )
        total_reasoning_tokens, missing_reasoning = _sum_opt(
            [r["tokens"]["reasoning_tokens"] for r in run_infos]
        )
        total_tokens, missing_total = _sum_opt(
            [r["tokens"]["total_tokens"] for r in run_infos]
        )
        non_reasoning_completion_tokens = max(
            0, total_completion_tokens - total_reasoning_tokens
        )
        latency_present = [
            float(r["tokens"]["total_llm_latency_s"])
            for r in run_infos
            if r["tokens"]["total_llm_latency_s"] is not None
        ]
        total_llm_latency_s = float(sum(latency_present))
        total_infra_retries = int(
            sum(int(r["tokens"]["total_infra_retries"]) for r in run_infos)
        )
        n_prompt_present = n_valid - missing_prompt
        n_completion_present = n_valid - missing_completion
        n_reasoning_present = n_valid - missing_reasoning
        n_total_present = n_valid - missing_total
        tokens_missing_runs = max(
            missing_prompt, missing_completion, missing_reasoning, missing_total
        )
        source_counts = _merge_source_counts(
            [r["tokens"]["reasoning_tokens_source_counts"] for r in run_infos]
        )
        source_label, source_exact = _source_label_summary(source_counts)
        source_api_only = _reasoning_source_is_api_only(source_counts)
        source_batches = sorted(
            {r["source_batch"] for r in run_infos if r.get("source_batch")}
        )
        sampling_regime = _summarize_sampling_regimes(
            [r.get("sampling_regime", "") for r in run_infos], model=model
        )
        win_fqps_values = [
            float(r["best_fqps"]) for r in run_infos if r["best_bucket"] == "SUCCESS"
        ]
        win_fqps_median = _median_or_none(win_fqps_values)
        win_fqps_min = float(min(win_fqps_values)) if win_fqps_values else None
        win_fqps_max = float(max(win_fqps_values)) if win_fqps_values else None

        tokens_payload = {
            "total_prompt_tokens": (
                total_prompt_tokens if n_valid == 0 or n_prompt_present > 0 else None
            ),
            "total_completion_tokens": (
                total_completion_tokens
                if n_valid == 0 or n_completion_present > 0
                else None
            ),
            "total_reasoning_tokens": (
                total_reasoning_tokens
                if n_valid == 0 or n_reasoning_present > 0
                else None
            ),
            "non_reasoning_completion_tokens": non_reasoning_completion_tokens,
            "total_tokens": (
                total_tokens if n_valid == 0 or n_total_present > 0 else None
            ),
            "mean_prompt_tokens": (
                float(total_prompt_tokens / n_prompt_present)
                if n_prompt_present > 0
                else None
            ),
            "mean_completion_tokens": (
                float(total_completion_tokens / n_completion_present)
                if n_completion_present > 0
                else None
            ),
            "mean_reasoning_tokens": (
                float(total_reasoning_tokens / n_reasoning_present)
                if n_reasoning_present > 0
                else None
            ),
            "mean_total_tokens": (
                float(total_tokens / n_total_present)
                if n_total_present > 0
                else None
            ),
            "reasoning_share_of_completion": (
                float(total_reasoning_tokens / total_completion_tokens)
                if total_completion_tokens != 0 and n_reasoning_present > 0
                else None
            ),
            "reasoning_share_of_total": (
                float(total_reasoning_tokens / total_tokens)
                if total_tokens != 0 and n_reasoning_present > 0
                else None
            ),
            "tokens_per_success": (
                float(total_tokens / k_success)
                if k_success > 0 and n_total_present > 0
                else None
            ),
            "tokens_missing_runs": int(tokens_missing_runs),
            "total_llm_latency_s": total_llm_latency_s,
            "mean_llm_latency_s": (
                float(total_llm_latency_s / len(latency_present))
                if latency_present
                else None
            ),
            "total_infra_retries": total_infra_retries,
            "reasoning_tokens_source_counts": source_counts,
            "reasoning_tokens_source": source_label,
            "reasoning_tokens_source_is_exact": source_exact,
            "reasoning_tokens_source_is_api_only": source_api_only,
        }

        cells.append(
            {
                "scenario_id": scenario_id,
                "model": model,
                "mode": mode,
                "codegen_mode": codegen_mode,
                "source_batches": source_batches,
                "is_frontier_batch": bool(
                    source_batches
                    and all(b in FRONTIER_BATCH_NAMES for b in source_batches)
                ),
                "sampling_regime": sampling_regime,
                "qps_regime": "exp_v1_omp8",
                "n_valid": n_valid,
                "n_runs_total_in_cell": n_runs_total_in_cell,
                "excluded_infra_error": excluded_infra_error,
                "excluded_config_error": excluded_config_error,
                "excluded_invalid": excluded_invalid,
                "excluded_duplicate_seed": excluded_duplicate_seed,
                "k_success": k_success,
                "success_count_str": success_count_str,
                "pass_at_1": pass_at_1,
                "pass_at_1_ci95": pass_at_1_ci95,
                "pass_at_3": pass_at_3,
                "pass_pow_3": pass_pow_3,
                "any_success_in_cell": bool(k_success >= 1) if n_valid > 0 else None,
                "all_success_in_cell": bool(k_success == n_valid) if n_valid > 0 else None,
                "round1_success_count": round1_success_count,
                "round1_success_rate": round1_success_rate,
                "final_last_success_count": final_last_success_count,
                "final_last_pass_at_1": final_last_pass_at_1,
                "final_last_ci95": final_last_ci95,
                "n_runs_with_any_success": n_runs_with_any_success,
                "regressed_after_success_count": regressed_after_success_count,
                "regression_rate": regression_rate,
                "regression_rate_given_success": regression_rate_given_success,
                "best_gt_last_fqps_count": best_gt_last_fqps_count,
                "best_gt_last_fqps_rate": best_gt_last_fqps_rate,
                "best_fqps_values": best_fqps_values,
                "best_fqps_median": best_fqps_median,
                "best_fqps_min": best_fqps_min,
                "best_fqps_max": best_fqps_max,
                "best_fqps_norm_median": best_fqps_norm_median,
                "win_fqps_median": win_fqps_median,
                "win_fqps_min": win_fqps_min,
                "win_fqps_max": win_fqps_max,
                "last_fqps_values": last_fqps_values,
                "last_fqps_median": last_fqps_median,
                "last_fqps_min": last_fqps_min,
                "last_fqps_max": last_fqps_max,
                "last_fqps_norm_median": last_fqps_norm_median,
                "outcome_bucket_counts": outcome_bucket_counts,
                "outcome_bucket_shares": outcome_bucket_shares,
                "n_failed": n_failed,
                "failure_only_bucket_counts": failure_only_bucket_counts,
                "failure_only_bucket_shares": failure_only_bucket_shares,
                "round_outcome_bucket_counts": round_outcome_bucket_counts,
                "round_failure_only_bucket_counts": round_failure_only_bucket_counts,
                "mean_rounds_used": mean_rounds_used,
                "tokens": tokens_payload,
            }
        )

    cell_map = {
        (c["scenario_id"], c["model"], c["mode"], c["codegen_mode"]): c
        for c in cells
    }

    # V2 vs V1_resample5 comparisons
    comparison_triples = sorted(
        {
            (c["scenario_id"], c["model"], c["codegen_mode"])
            for c in cells
            if c["mode"] in ("V2", "V1_resample5")
        }
    )
    v2_comparisons: list[dict[str, Any]] = []
    comparison_keys = (
        "pass_at_1",
        "pass_at_1_last",
        "pass_at_3",
        "pass_pow_3",
        "best_fqps_median",
        "best_fqps_norm_median",
        "mean_total_tokens",
        "mean_reasoning_tokens",
    )

    def _cell_value(cell: dict[str, Any] | None, metric: str) -> Any:
        if cell is None:
            return None
        if metric == "pass_at_1_last":
            return cell["final_last_pass_at_1"]
        if metric == "mean_total_tokens":
            return cell["tokens"]["mean_total_tokens"]
        if metric == "mean_reasoning_tokens":
            return cell["tokens"]["mean_reasoning_tokens"]
        return cell.get(metric)

    for scenario_id, model, codegen_mode in comparison_triples:
        v2_key = (scenario_id, model, "V2", codegen_mode)
        v1_key = (scenario_id, model, "V1_resample5", codegen_mode)
        v2_cell = cell_map.get(v2_key)
        v1_cell = cell_map.get(v1_key)
        n_v2 = int(v2_cell["n_valid"]) if v2_cell is not None else 0
        n_v1 = int(v1_cell["n_valid"]) if v1_cell is not None else 0

        if v2_cell is None:
            available = False
            reason: str | None = "missing_v2"
        elif v1_cell is None:
            available = False
            reason = "missing_v1_resample5"
        elif n_v2 == 0 or n_v1 == 0:
            available = False
            reason = "zero_valid_runs"
        else:
            available = True
            reason = None

        deltas: dict[str, float | None] = {k: None for k in comparison_keys}
        if available:
            for metric in comparison_keys:
                v2_val = _cell_value(v2_cell, metric)
                v1_val = _cell_value(v1_cell, metric)
                if _is_finite_number(v2_val) and _is_finite_number(v1_val):
                    deltas[metric] = float(float(v2_val) - float(v1_val))

        paired_counts = {
            "n_paired_seeds": 0,
            "v2_wins_success": 0,
            "ties_success": 0,
            "v1r5_wins_success": 0,
            "v2_wins_fqps": 0,
            "ties_fqps": 0,
            "v1r5_wins_fqps": 0,
        }
        if available:
            v2_runs = run_infos_by_cell.get(v2_key, [])
            v1_runs = run_infos_by_cell.get(v1_key, [])
            v2_seed_map: dict[Any, list[dict[str, Any]]] = {}
            v1_seed_map: dict[Any, list[dict[str, Any]]] = {}
            for r in v2_runs:
                seed_key = _seed_match_key(r.get("seed"))
                if seed_key is not None:
                    v2_seed_map.setdefault(seed_key, []).append(r)
            for r in v1_runs:
                seed_key = _seed_match_key(r.get("seed"))
                if seed_key is not None:
                    v1_seed_map.setdefault(seed_key, []).append(r)
            shared_seeds = sorted(
                set(v2_seed_map) & set(v1_seed_map),
                key=lambda x: (str(x[0]), str(x[1])),
            )
            for seed_key in shared_seeds:
                v2_group = v2_seed_map[seed_key]
                v1_group = v1_seed_map[seed_key]
                if len(v2_group) != 1 or len(v1_group) != 1:
                    continue
                r2 = v2_group[0]
                r1 = v1_group[0]
                paired_counts["n_paired_seeds"] += 1
                s2 = r2["best_bucket"] == "SUCCESS"
                s1 = r1["best_bucket"] == "SUCCESS"
                if s2 and not s1:
                    paired_counts["v2_wins_success"] += 1
                elif s1 and not s2:
                    paired_counts["v1r5_wins_success"] += 1
                else:
                    paired_counts["ties_success"] += 1

                f2 = float(r2["best_fqps"])
                f1 = float(r1["best_fqps"])
                if f2 > f1 + 1e-9:
                    paired_counts["v2_wins_fqps"] += 1
                elif f1 > f2 + 1e-9:
                    paired_counts["v1r5_wins_fqps"] += 1
                else:
                    paired_counts["ties_fqps"] += 1

        entry = {
            "scenario_id": scenario_id,
            "model": model,
            "codegen_mode": codegen_mode,
            "available": bool(available),
            "reason": reason,
            "n_v2": n_v2,
            "n_v1_resample5": n_v1,
            "balanced_repeats": bool(available and n_v2 == n_v1),
            "unbalanced_warning": bool(available and n_v2 != n_v1),
            "deltas": deltas,
            "delta_pass_at_1": deltas["pass_at_1"],
            "delta_pass_at_1_last": deltas["pass_at_1_last"],
            "delta_pass_at_3": deltas["pass_at_3"],
            "delta_pass_pow_3": deltas["pass_pow_3"],
            "delta_best_fqps_median": deltas["best_fqps_median"],
            "delta_best_fqps_norm_median": deltas["best_fqps_norm_median"],
            "delta_mean_total_tokens": deltas["mean_total_tokens"],
            "delta_mean_reasoning_tokens": deltas["mean_reasoning_tokens"],
            "paired_seed_comparison": paired_counts,
        }
        v2_comparisons.append(entry)

    # Scope classification so C-only frontier models (e.g. kimi-k3.1-pro)
    # never contaminate A+B+C main-matrix denominators or macro comparisons.
    all_scenarios_present = sorted({c["scenario_id"] for c in cells if c["n_valid"] > 0})
    models_covering_all: set[str] = set()
    if all_scenarios_present:
        scenarios_by_model: dict[str, set[str]] = {}
        for c in cells:
            if c["n_valid"] <= 0:
                continue
            scenarios_by_model.setdefault(c["model"], set()).add(c["scenario_id"])
        full_set = set(all_scenarios_present)
        models_covering_all = {
            m
            for m, scens in scenarios_by_model.items()
            if scens == full_set
            and not all(
                c["is_frontier_batch"]
                for c in cells
                if c["model"] == m and c["n_valid"] > 0
            )
        }
        if not models_covering_all:
            models_covering_all = {
                m for m, scens in scenarios_by_model.items() if scens == full_set
            }
    main_matrix_cells = [
        c
        for c in cells
        if c["n_valid"] > 0
        and c["model"] in models_covering_all
        and not c["is_frontier_batch"]
    ]
    frontier_c_cells = [
        c for c in cells if c["n_valid"] > 0 and c["is_frontier_batch"]
    ]
    scenario_c_cells = [
        c for c in cells if c["n_valid"] > 0 and c["scenario_id"] == "C"
    ]

    def _scope_bucket_summary(scope_cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
        counts = _initialize_outcome_counts()
        n_valid_scope = 0
        ex_infra = 0
        ex_cfg = 0
        ex_inv = 0
        for sc in scope_cells:
            n_valid_scope += int(sc["n_valid"])
            ex_infra += int(sc["excluded_infra_error"])
            ex_cfg += int(sc["excluded_config_error"])
            ex_inv += int(sc["excluded_invalid"])
            for b in OUTCOME_BUCKETS:
                counts[b] += int(sc["outcome_bucket_counts"].get(b, 0))
        n_failed_scope = n_valid_scope - counts["SUCCESS"]
        return {
            "n_valid": n_valid_scope,
            "n_failed": n_failed_scope,
            "excluded_infra_error": ex_infra,
            "excluded_config_error": ex_cfg,
            "excluded_invalid": ex_inv,
            "counts": counts,
            "outcome_shares": {
                b: (float(counts[b] / n_valid_scope) if n_valid_scope > 0 else 0.0)
                for b in OUTCOME_BUCKETS
            },
            "failure_only_shares": {
                b: (
                    float(counts[b] / n_failed_scope)
                    if n_failed_scope > 0 and b in FAILURE_ONLY_BUCKETS
                    else 0.0
                )
                for b in FAILURE_ONLY_BUCKETS
            },
        }

    scope_buckets: dict[str, dict[str, Any]] = {
        "MAIN_ALL": _scope_bucket_summary(main_matrix_cells),
        "C_ONLY_ALL": _scope_bucket_summary(scenario_c_cells),
        "FRONTIER_C": _scope_bucket_summary(frontier_c_cells),
    }
    for sid in ("A", "B", "C"):
        scope_buckets[f"MAIN_SCEN_{sid}"] = _scope_bucket_summary(
            [c for c in main_matrix_cells if c["scenario_id"] == sid]
        )

    def _pool_runs_stats(
        pool_cells: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        pool_runs: list[dict[str, Any]] = []
        for pc in pool_cells:
            pk = (pc["scenario_id"], pc["model"], pc["mode"], pc["codegen_mode"])
            pool_runs.extend(run_infos_by_cell.get(pk, []))
        n_v = len(pool_runs)
        k_s = sum(1 for r in pool_runs if r["best_bucket"] == "SUCCESS")
        r1_s = sum(1 for r in pool_runs if r["first_success_round"] == 1)
        last_s = sum(1 for r in pool_runs if r["last_bucket"] == "SUCCESS")
        reg_s = sum(1 for r in pool_runs if r["regressed_after_success"])
        win_fqps = [float(r["best_fqps"]) for r in pool_runs if r["best_bucket"] == "SUCCESS"]
        all_fqps = [float(r["best_fqps"]) for r in pool_runs]
        tot_toks = [r["tokens"]["total_tokens"] for r in pool_runs if r["tokens"]["total_tokens"] is not None]
        comp_toks = [r["tokens"]["completion_tokens"] for r in pool_runs if r["tokens"]["completion_tokens"] is not None]
        reas_toks = [r["tokens"]["reasoning_tokens"] for r in pool_runs if r["tokens"]["reasoning_tokens"] is not None]
        latencies = [float(r["tokens"]["total_llm_latency_s"]) for r in pool_runs if r["tokens"]["total_llm_latency_s"] is not None]
        src_counts = _merge_source_counts(
            [r["tokens"]["reasoning_tokens_source_counts"] for r in pool_runs]
        )
        src_label, src_exact = _source_label_summary(src_counts)
        src_api_only = _reasoning_source_is_api_only(src_counts)
        counts = _initialize_outcome_counts()
        for r in pool_runs:
            b = r["best_bucket"]
            if b in counts:
                counts[b] += 1
        n_fail = n_v - k_s
        ci_lo, ci_hi = wilson_ci(k_s, n_v, z=z) if n_v > 0 else (None, None)
        sum_comp = sum(comp_toks)
        sum_reas = sum(reas_toks)
        sum_tot = sum(tot_toks)
        return {
            "n_valid": n_v,
            "k_success": k_s,
            "success_count_str": f"{k_s}/{n_v}",
            "success_rate": float(k_s / n_v) if n_v > 0 else None,
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "round1_success_count": r1_s,
            "round1_success_rate": float(r1_s / n_v) if n_v > 0 else None,
            "final_last_success_count": last_s,
            "final_last_rate": float(last_s / n_v) if n_v > 0 else None,
            "regressed_count": reg_s,
            "regression_rate": float(reg_s / n_v) if n_v > 0 else None,
            "best_fqps_median": _median_or_none(all_fqps),
            "best_fqps_min": float(min(all_fqps)) if all_fqps else None,
            "best_fqps_max": float(max(all_fqps)) if all_fqps else None,
            "win_fqps_median": _median_or_none(win_fqps),
            "win_fqps_min": float(min(win_fqps)) if win_fqps else None,
            "win_fqps_max": float(max(win_fqps)) if win_fqps else None,
            "mean_rounds_used": (
                float(sum(float(r["rounds_used"]) for r in pool_runs) / n_v)
                if n_v > 0
                else None
            ),
            "total_tokens": sum_tot if tot_toks else None,
            "mean_total_tokens": float(sum_tot / len(tot_toks)) if tot_toks else None,
            "total_completion_tokens": sum_comp if comp_toks else None,
            "total_reasoning_tokens": sum_reas if reas_toks else None,
            "mean_reasoning_tokens": (
                float(sum_reas / len(reas_toks)) if reas_toks else None
            ),
            "reasoning_share_of_completion": (
                float(sum_reas / sum_comp) if sum_comp > 0 and reas_toks else None
            ),
            "reasoning_share_of_total": (
                float(sum_reas / sum_tot) if sum_tot > 0 and reas_toks else None
            ),
            "mean_llm_latency_s": (
                float(sum(latencies) / len(latencies)) if latencies else None
            ),
            "reasoning_tokens_source_counts": src_counts,
            "reasoning_tokens_source": src_label,
            "reasoning_tokens_source_is_exact": src_exact,
            "reasoning_tokens_source_is_api_only": src_api_only,
            "source_batches": sorted(
                {r["source_batch"] for r in pool_runs if r.get("source_batch")}
            ),
            "sampling_regimes": sorted(
                {r["sampling_regime"] for r in pool_runs if r.get("sampling_regime")}
            ),
            "outcome_bucket_counts": counts,
            "outcome_bucket_shares": {
                b: (float(counts[b] / n_v) if n_v > 0 else 0.0)
                for b in OUTCOME_BUCKETS
            },
            "n_failed": n_fail,
            "failure_only_bucket_shares": {
                b: (
                    float(counts[b] / n_fail)
                    if n_fail > 0 and b in FAILURE_ONLY_BUCKETS
                    else 0.0
                )
                for b in FAILURE_ONLY_BUCKETS
            },
        }

    # Pivoted main-matrix summary (strictly ALL_MAIN models × mode)
    main_models = sorted({c["model"] for c in main_matrix_cells}, key=_model_sort_key)
    main_matrix_summary: list[dict[str, Any]] = []
    for model in main_models:
        modes = sorted(
            {c["mode"] for c in main_matrix_cells if c["model"] == model},
            key=_mode_sort_key,
        )
        meta = _model_meta(model)
        for mode in modes:
            mc = [
                c
                for c in main_matrix_cells
                if c["model"] == model and c["mode"] == mode
            ]
            pooled = _pool_runs_stats(mc)
            per_scen = {}
            for sid in ("A", "B", "C"):
                sc = [c for c in mc if c["scenario_id"] == sid]
                per_scen[sid] = _pool_runs_stats(sc) if sc else None
            per_cg = {}
            for cg in ("free", "template"):
                cc = [c for c in mc if c["codegen_mode"] == cg]
                per_cg[cg] = _pool_runs_stats(cc) if cc else None
            main_matrix_summary.append(
                {
                    "model": model,
                    "mode": mode,
                    "scenario_scope": "ALL_MAIN",
                    "scenarios_included": sorted({c["scenario_id"] for c in mc}),
                    "sampling_regime": _summarize_sampling_regimes(
                        pooled["sampling_regimes"], model=model
                    ),
                    "total_params": meta["total_params"],
                    "active_params": meta["active_params"],
                    "pooled": pooled,
                    "per_scenario": per_scen,
                    "per_codegen": per_cg,
                }
            )

    # Scenario C 4-tier summary (16 groups = model × mode, plus pooled V2 - V1_rs5 ladder)
    scen_c_models = sorted({c["model"] for c in scenario_c_cells}, key=_model_sort_key)
    scenario_c_tier_modes: list[dict[str, Any]] = []
    scenario_c_ladder: list[dict[str, Any]] = []
    for model in scen_c_models:
        meta = _model_meta(model)
        modes = sorted(
            {c["mode"] for c in scenario_c_cells if c["model"] == model},
            key=_mode_sort_key,
        )
        mode_map: dict[str, dict[str, Any]] = {}
        for mode in modes:
            mc = [
                c
                for c in scenario_c_cells
                if c["model"] == model and c["mode"] == mode
            ]
            pooled = _pool_runs_stats(mc)
            free_cells = [c for c in mc if c["codegen_mode"] == "free"]
            tmpl_cells = [c for c in mc if c["codegen_mode"] == "template"]
            entry = {
                "scenario_id": "C",
                "scenario_scope": "C_ONLY",
                "model": model,
                "mode": mode,
                "total_params": meta["total_params"],
                "active_params": meta["active_params"],
                "total_params_b": meta["total_params_b"],
                "active_params_b": meta["active_params_b"],
                "is_frontier": bool(meta["is_frontier"]),
                "sampling_regime": _summarize_sampling_regimes(
                    pooled["sampling_regimes"], model=model
                ),
                "pooled": pooled,
                "free": _pool_runs_stats(free_cells) if free_cells else None,
                "template": _pool_runs_stats(tmpl_cells) if tmpl_cells else None,
            }
            scenario_c_tier_modes.append(entry)
            mode_map[mode] = entry

        v1r5 = mode_map.get("V1_resample5")
        v2 = mode_map.get("V2")
        if v1r5 is not None or v2 is not None:
            k1 = v1r5["pooled"]["k_success"] if v1r5 else None
            n1 = v1r5["pooled"]["n_valid"] if v1r5 else 0
            k2 = v2["pooled"]["k_success"] if v2 else None
            n2 = v2["pooled"]["n_valid"] if v2 else 0
            delta_k = (k2 - k1) if (k1 is not None and k2 is not None and n1 == n2 and n1 > 0) else None
            r1 = v1r5["pooled"]["success_rate"] if v1r5 else None
            r2 = v2["pooled"]["success_rate"] if v2 else None
            delta_rate = (r2 - r1) if (r1 is not None and r2 is not None) else None
            scenario_c_ladder.append(
                {
                    "scenario_id": "C",
                    "model": model,
                    "tier_label": meta["tier_label"],
                    "compact_label": meta["compact_label"],
                    "total_params": meta["total_params"],
                    "active_params": meta["active_params"],
                    "total_params_b": meta["total_params_b"],
                    "active_params_b": meta["active_params_b"],
                    "sampling_regime": meta["sampling_regime"],
                    "v1_rs5_k": k1,
                    "v1_rs5_n": n1,
                    "v1_rs5_rate": r1,
                    "v1_rs5_ci95_low": v1r5["pooled"]["ci95_low"] if v1r5 else None,
                    "v1_rs5_ci95_high": v1r5["pooled"]["ci95_high"] if v1r5 else None,
                    "v2_k": k2,
                    "v2_n": n2,
                    "v2_rate": r2,
                    "v2_ci95_low": v2["pooled"]["ci95_low"] if v2 else None,
                    "v2_ci95_high": v2["pooled"]["ci95_high"] if v2 else None,
                    "delta_k": delta_k,
                    "delta_str": (
                        f"{delta_k:+d}/{n2}" if delta_k is not None else "n/a"
                    ),
                    "delta_rate": delta_rate,
                }
            )

    # Macro averages of V2 - V1_resample5 over available scenarios
    macro_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in v2_comparisons:
        if not entry["available"]:
            continue
        macro_groups.setdefault((entry["model"], entry["codegen_mode"]), []).append(entry)

    v2_macro: list[dict[str, Any]] = []
    for model, codegen_mode in sorted(
        macro_groups.keys(), key=lambda x: (_model_sort_key(x[0]), x[1])
    ):
        entries = macro_groups[(model, codegen_mode)]
        scenarios_included = sorted({e["scenario_id"] for e in entries})
        scope_full = scenarios_included == all_scenarios_present
        macro_deltas: dict[str, float | None] = {}
        delta_counts: dict[str, int] = {}
        for metric in comparison_keys:
            values = [
                e["deltas"][metric]
                for e in entries
                if e["deltas"][metric] is not None
            ]
            delta_counts[metric] = len(values)
            macro_deltas[metric] = _mean_or_none(values)
        paired_totals = {
            key: sum(int(e["paired_seed_comparison"].get(key, 0)) for e in entries)
            for key in (
                "n_paired_seeds",
                "v2_wins_success",
                "ties_success",
                "v1r5_wins_success",
                "v2_wins_fqps",
                "ties_fqps",
                "v1r5_wins_fqps",
            )
        }
        macro_record: dict[str, Any] = {
            "model": model,
            "codegen_mode": codegen_mode,
            "aggregation": "unweighted_scenario_mean",
            "scenario_scope": "ALL_MAIN" if scope_full else "PARTIAL_SCENARIOS",
            "comparable_group": (
                "full_matrix"
                if scope_full
                else f"subset_{'_'.join(scenarios_included)}"
            ),
            "scope_warning": (
                None
                if scope_full
                else (
                    f"Partial scenario coverage ({scenarios_included} vs "
                    f"{all_scenarios_present}); do not compare directly against "
                    "full-matrix macros."
                )
            ),
            "scenarios_included": scenarios_included,
            "n_scenarios_compared": len(scenarios_included),
            "macro_deltas": macro_deltas,
            "delta_counts": delta_counts,
            "paired_totals": paired_totals,
            "n_balanced_repeats": sum(
                1 for e in entries if e["balanced_repeats"]
            ),
            "unbalanced_warning": any(e["unbalanced_warning"] for e in entries),
        }
        for metric in comparison_keys:
            macro_record[f"macro_delta_{metric}"] = macro_deltas[metric]
        v2_macro.append(macro_record)

    # Model / mode / codegen macro summary across scenarios with valid runs
    model_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for cell in cells:
        if cell["n_valid"] <= 0:
            continue
        group_key = (cell["model"], cell["mode"], cell["codegen_mode"])
        model_groups.setdefault(group_key, []).append(cell)

    model_macro_summary: list[dict[str, Any]] = []
    for model, mode, codegen_mode in sorted(
        model_groups.keys(),
        key=lambda x: (_model_sort_key(x[0]), _mode_sort_key(x[1]), x[2]),
    ):
        group_cells = model_groups[(model, mode, codegen_mode)]
        scenarios_included = sorted({c["scenario_id"] for c in group_cells})
        scope_full = scenarios_included == all_scenarios_present
        macro_pass_at_1 = _mean_or_none([c["pass_at_1"] for c in group_cells])
        macro_pass_at_3 = _mean_or_none(
            [c["pass_at_3"] for c in group_cells if c["pass_at_3"] is not None]
        )
        macro_pass_pow_3 = _mean_or_none(
            [c["pass_pow_3"] for c in group_cells if c["pass_pow_3"] is not None]
        )
        macro_regression_rate = _mean_or_none(
            [c["regression_rate"] for c in group_cells]
        )
        outcome_counts = _initialize_outcome_counts()
        failure_counts = _initialize_failure_counts()
        for cell in group_cells:
            for bucket in OUTCOME_BUCKETS:
                outcome_counts[bucket] += int(
                    cell["outcome_bucket_counts"].get(bucket, 0)
                )
            for bucket in FAILURE_ONLY_BUCKETS:
                failure_counts[bucket] += int(
                    cell["failure_only_bucket_counts"].get(bucket, 0)
                )
        total_valid_runs_group = int(sum(c["n_valid"] for c in group_cells))
        total_k_success_group = int(sum(c["k_success"] for c in group_cells))
        src_counts = _merge_source_counts(
            [c["tokens"]["reasoning_tokens_source_counts"] for c in group_cells]
        )
        src_label, src_exact = _source_label_summary(src_counts)
        model_macro_summary.append(
            {
                "model": model,
                "mode": mode,
                "codegen_mode": codegen_mode,
                "aggregation": "unweighted_scenario_mean",
                "scenario_scope": "ALL_MAIN" if scope_full else "PARTIAL_SCENARIOS",
                "comparable_group": (
                    "full_matrix"
                    if scope_full
                    else f"subset_{'_'.join(scenarios_included)}"
                ),
                "scope_warning": (
                    None
                    if scope_full
                    else (
                        f"Partial scenario coverage ({scenarios_included} vs "
                        f"{all_scenarios_present}); do not compare directly against "
                        "full-matrix macros."
                    )
                ),
                "scenarios_included": scenarios_included,
                "n_scenarios": len(scenarios_included),
                "total_valid_runs": total_valid_runs_group,
                "total_k_success": total_k_success_group,
                "pooled_pass_at_1": (
                    float(total_k_success_group / total_valid_runs_group)
                    if total_valid_runs_group > 0
                    else None
                ),
                "macro_pass_at_1": macro_pass_at_1,
                "macro_pass_at_3": macro_pass_at_3,
                "macro_pass_pow_3": macro_pass_pow_3,
                "macro_regression_rate": macro_regression_rate,
                "total_tokens": sum(
                    c["tokens"]["total_tokens"] or 0 for c in group_cells
                ),
                "total_reasoning_tokens": sum(
                    c["tokens"]["total_reasoning_tokens"] or 0 for c in group_cells
                ),
                "reasoning_tokens_source_counts": src_counts,
                "reasoning_tokens_source": src_label,
                "reasoning_tokens_source_is_exact": src_exact,
                "outcome_bucket_counts": outcome_counts,
                "failure_only_bucket_counts": failure_counts,
            }
        )

    invalid_files_safe = []
    for entry in invalid_list:
        if isinstance(entry, dict):
            file_name = Path(str(entry.get("file") or "")).name
            reason = str(entry.get("reason") or "invalid")
        else:
            file_name = ""
            reason = "invalid"
        invalid_files_safe.append(
            {"file": sanitize_trace_text(file_name), "reason": sanitize_trace_text(reason)}
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "all_scenarios_present": all_scenarios_present,
        "main_matrix_models": main_models,
        "frontier_only_models": sorted(
            {c["model"] for c in frontier_c_cells} - set(main_models),
            key=_model_sort_key,
        ),
        "exclusion_counts": exclusion_counts,
        "duplicate_seed_warnings": duplicate_seed_warnings,
        "excluded_error_tokens": excluded_error_tokens,
        "invalid_files": invalid_files_safe,
        "cells": cells,
        "scope_buckets": scope_buckets,
        "main_matrix_summary": main_matrix_summary,
        "scenario_c_tier_modes": scenario_c_tier_modes,
        "scenario_c_ladder": scenario_c_ladder,
        "v2_vs_v1_resample5": v2_comparisons,
        "v2_vs_v1_resample5_macro": v2_macro,
        "model_macro_summary": model_macro_summary,
        "has_llm_runs": bool(exclusion_counts["valid_runs"] > 0),
    }


# ---------------------------------------------------------------------------
# 4. Bundle tables and figures
# ---------------------------------------------------------------------------
def _load_baseline_json(
    path: Path, warnings: list[str], label: str
) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        warnings.append(f"Missing baseline file: {p.name}")
        return None
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        warnings.append(f"Failed to parse baseline file {p.name}: {type(exc).__name__}")
        return None
    if not isinstance(data, dict):
        warnings.append(f"Baseline file {p.name} is not a JSON object")
        return None
    return data


def _build_table1(
    pareto_3k: dict[str, Any] | None,
    pareto_30k: dict[str, Any] | None,
) -> tuple[str, str]:
    headers = [
        "Dataset",
        "Channel",
        "Method",
        "QueryType",
        "n_queries",
        "hits",
        "keyword_hit_at_10",
        "mean_recall_at_k",
        "mrr_at_k",
        "avg_query_ms",
        "filter_violations",
    ]
    rows: list[dict[str, Any]] = []
    datasets = (("enron_3k", pareto_3k), ("enron_30k", pareto_30k))
    for dataset_name, data in datasets:
        if not isinstance(data, dict):
            continue
        channel2 = data.get("channel2_keyword_table1")
        if not isinstance(channel2, dict):
            continue
        for method_key in ("exact", "bm25_hybrid"):
            method_data = channel2.get(method_key)
            if not isinstance(method_data, dict):
                continue
            overall = {
                "Dataset": dataset_name,
                "Channel": "Channel 2 (Keyword/Metadata)",
                "Method": method_key,
                "QueryType": "overall",
                "n_queries": method_data.get("n_queries"),
                "hits": method_data.get("hits"),
                "keyword_hit_at_10": method_data.get("keyword_hit_at_10"),
                "mean_recall_at_k": method_data.get("mean_recall_at_k"),
                "mrr_at_k": method_data.get("mrr_at_k"),
                "avg_query_ms": method_data.get("avg_query_ms"),
                "filter_violations": method_data.get("filter_violations"),
            }
            rows.append(overall)
            per_type = method_data.get("per_type")
            if isinstance(per_type, dict):
                known_types = ["id_code", "rare_term", "metadata_filter"]
                extra_types = sorted(k for k in per_type if k not in known_types)
                for query_type in known_types + extra_types:
                    type_data = per_type.get(query_type)
                    if not isinstance(type_data, dict):
                        continue
                    rows.append(
                        {
                            "Dataset": dataset_name,
                            "Channel": "Channel 2 (Keyword/Metadata)",
                            "Method": method_key,
                            "QueryType": query_type,
                            "n_queries": type_data.get("count"),
                            "hits": type_data.get("hits"),
                            "keyword_hit_at_10": type_data.get("hit_rate"),
                            "mean_recall_at_k": type_data.get("mean_recall"),
                            "mrr_at_k": type_data.get("mrr"),
                            "avg_query_ms": None,
                            "filter_violations": None,
                        }
                    )

    md_lines = [
        "# Table 1 — Channel 2 Keyword/Metadata Results (Enron 3k and 30k)",
        "",
        "> Channel 2 (keyword/metadata queries, 30 queries) is reported separately "
        "from Channel 1 (semantic ANN Recall@10). Values in this table are never "
        "mixed with Channel 1 semantic Recall@10 or serving-memory metrics.",
        "",
    ]
    if rows:
        md_lines.append(_markdown_table(headers, rows))
    else:
        md_lines.append("No Channel 2 keyword/metadata results available.")
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


def _finite_or_none(value: Any) -> float | None:
    return _finite_float_or_none(value)


def _baseline_disclosure(non_llm: dict[str, Any], method_key: str, entry: dict[str, Any]) -> str:
    raw = entry.get("baseline_disclosure")
    if not raw:
        disclosures = non_llm.get("disclosures")
        if isinstance(disclosures, dict):
            raw = disclosures.get(method_key)
    text = str(raw or "")
    if method_key == "V_rule":
        if "post_hoc_expert_heuristic_upper_bound" not in text:
            text = "post_hoc_expert_heuristic_upper_bound"
        text += " — same-source post-hoc expert heuristic upper bound (not an independent generalization estimate)."
    elif method_key == "V_rand5":
        if not text:
            text = "Offline Monte Carlo random search over the Phase 1 Pareto grid."
        text += " Same-source candidate grid defined by the Phase 1 Pareto sweep."
    elif method_key == "V_const" and not text:
        text = "Constant-policy lookup over the frozen Phase 1 Pareto grid."
    return text


def _fmt_rate_ci(k: int | None, n: int | None, lo: float | None, hi: float | None) -> str:
    if k is None or n is None or n <= 0:
        return "n/a"
    if lo is None or hi is None:
        return f"{k}/{n} ({100.0 * k / n:.1f}%)"
    return f"{k}/{n} ({100.0 * k / n:.1f}%, [{100.0 * lo:.1f}, {100.0 * hi:.1f}]%)"


def _fmt_kn(stats: dict[str, Any] | None) -> str:
    if not isinstance(stats, dict) or not stats.get("n_valid"):
        return "n/a"
    return f"{stats['k_success']}/{stats['n_valid']}"


def _fmt_int_or_na(value: Any) -> str:
    if not _is_finite_number(value):
        return "n/a"
    return f"{int(round(float(value))):,}"


def _fmt_float_or_na(value: Any, decimals: int = 1) -> str:
    if not _is_finite_number(value):
        return "n/a"
    return f"{float(value):,.{decimals}f}"


def _build_table2_ablation(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
) -> tuple[str, str]:
    """Build pivoted Table 2 (non-LLM Phase 1 baselines + exp_v1 main matrix).

    Strictly excludes Scenario-C-only frontier batches (e.g. ``kimi-k3.1-pro``)
    and splits QPS into two separate regime columns:
      - ``Phase1DefaultThreadFQPS`` (populated ONLY for non-LLM baseline lookups)
      - ``ExpV1Omp8FQPSMedian`` (populated ONLY for ``exp_v1`` ``omp_threads=8`` runs)
    """
    headers = [
        "Kind",
        "Group",
        "Mode",
        "NValid",
        "A_k_n",
        "B_k_n",
        "C_k_n",
        "Free_k_n",
        "Tmpl_k_n",
        "SuccessBestSoFar",
        "Wilson95CI",
        "Round1PassAt1",
        "RegressionRate",
        "Phase1DefaultThreadFQPS",
        "ExpV1Omp8FQPSMedian",
        "MeanTotalTokens",
        "MeanReasoningTokens",
        "ReasoningSource",
        "SamplingRegime",
        "Disclosure",
    ]
    rows: list[dict[str, Any]] = []

    if isinstance(non_llm, dict):
        scenarios = non_llm.get("scenarios")
        if isinstance(scenarios, dict):
            for scenario_id in sorted(scenarios.keys()):
                scenario_entry = scenarios.get(scenario_id)
                if not isinstance(scenario_entry, dict):
                    continue
                for method_key in _BASELINE_ORDER:
                    method_data = scenario_entry.get(method_key)
                    if not isinstance(method_data, dict):
                        continue
                    disclosure = _baseline_disclosure(non_llm, method_key, method_data)
                    if method_key == "V_rand5":
                        failure_counts = method_data.get("failure_bucket_counts")
                        n_trials = method_data.get("n_trials")
                        success_count = (
                            int(float(failure_counts["SUCCESS"]))
                            if isinstance(failure_counts, dict)
                            and _is_finite_number(failure_counts.get("SUCCESS"))
                            else None
                        )
                        n_trials_i = int(float(n_trials)) if _is_finite_number(n_trials) else None
                        rate = _finite_or_none(method_data.get("expected_success_rate"))
                        if rate is None and success_count is not None and n_trials_i:
                            rate = float(success_count / n_trials_i)
                        sc_str = (
                            f"{success_count}/{n_trials_i} ({rate * 100:.1f}%)"
                            if success_count is not None and n_trials_i and rate is not None
                            else "n/a"
                        )
                        mean_qps = _finite_or_none(method_data.get("mean_best_feasible_qps"))
                        extra_mc = (
                            f" MC mean FQPS={mean_qps:,.1f} (Phase 1 default-thread)."
                            if mean_qps is not None
                            else ""
                        )
                        rows.append(
                            {
                                "Kind": "non_llm",
                                "Group": f"Scenario {scenario_id}",
                                "Mode": "V_rand5",
                                "NValid": n_trials_i,
                                "A_k_n": sc_str if scenario_id == "A" else "-",
                                "B_k_n": sc_str if scenario_id == "B" else "-",
                                "C_k_n": sc_str if scenario_id == "C" else "-",
                                "Free_k_n": "-",
                                "Tmpl_k_n": "-",
                                "SuccessBestSoFar": sc_str,
                                "Wilson95CI": "-",
                                "Round1PassAt1": "-",
                                "RegressionRate": "-",
                                "Phase1DefaultThreadFQPS": _finite_or_none(
                                    method_data.get("median_best_feasible_qps")
                                ),
                                "ExpV1Omp8FQPSMedian": None,
                                "MeanTotalTokens": 0,
                                "MeanReasoningTokens": 0,
                                "ReasoningSource": "n/a (0 LLM)",
                                "SamplingRegime": "MC k=5 over Pareto grid",
                                "Disclosure": disclosure + extra_mc,
                            }
                        )
                        continue

                    if method_key == "V_const":
                        bucket = method_data.get("best_bucket")
                        success = 1 if bucket == "SUCCESS" else 0
                        best_fqps = _finite_or_none(method_data.get("best_feasible_qps"))
                    else:
                        bucket = method_data.get("bucket")
                        success = 1 if bucket == "SUCCESS" else 0
                        best_fqps = _finite_or_none(method_data.get("feasible_qps"))
                        if best_fqps is None and isinstance(method_data.get("metrics"), dict):
                            best_fqps = _finite_or_none(method_data["metrics"].get("feasible_qps"))
                    sc_str = f"{success}/1 ({bucket})"
                    rows.append(
                        {
                            "Kind": "non_llm",
                            "Group": f"Scenario {scenario_id}",
                            "Mode": method_key,
                            "NValid": 1,
                            "A_k_n": sc_str if scenario_id == "A" else "-",
                            "B_k_n": sc_str if scenario_id == "B" else "-",
                            "C_k_n": sc_str if scenario_id == "C" else "-",
                            "Free_k_n": "-",
                            "Tmpl_k_n": "-",
                            "SuccessBestSoFar": sc_str,
                            "Wilson95CI": "-",
                            "Round1PassAt1": "-",
                            "RegressionRate": "-",
                            "Phase1DefaultThreadFQPS": best_fqps,
                            "ExpV1Omp8FQPSMedian": None,
                            "MeanTotalTokens": 0,
                            "MeanReasoningTokens": 0,
                            "ReasoningSource": "n/a (0 LLM)",
                            "SamplingRegime": "deterministic lookup",
                            "Disclosure": disclosure,
                        }
                    )

    has_llm_runs = bool(aggregation.get("has_llm_runs"))
    main_summary = aggregation.get("main_matrix_summary", [])
    frontier_only = aggregation.get("frontier_only_models", [])
    if has_llm_runs:
        for entry in main_summary:
            pooled = entry["pooled"]
            per_scen = entry["per_scenario"]
            per_cg = entry["per_codegen"]
            lo = pooled.get("ci95_low")
            hi = pooled.get("ci95_high")
            ci_str = (
                f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
                if _is_finite_number(lo) and _is_finite_number(hi)
                else "n/a"
            )
            r1_rate = pooled.get("round1_success_rate")
            r1_str = (
                f"{pooled['round1_success_count']}/{pooled['n_valid']} ({r1_rate * 100:.1f}%)"
                if _is_finite_number(r1_rate)
                else "n/a"
            )
            reg_rate = pooled.get("regression_rate")
            reg_str = (
                f"{pooled['regressed_count']}/{pooled['n_valid']} ({reg_rate * 100:.1f}%)"
                if _is_finite_number(reg_rate)
                else "n/a"
            )
            rows.append(
                {
                    "Kind": "exp_v1_main",
                    "Group": f"{entry['model']} ({entry['total_params']}/{entry['active_params']})",
                    "Mode": entry["mode"],
                    "NValid": pooled["n_valid"],
                    "A_k_n": _fmt_kn(per_scen.get("A")),
                    "B_k_n": _fmt_kn(per_scen.get("B")),
                    "C_k_n": _fmt_kn(per_scen.get("C")),
                    "Free_k_n": _fmt_kn(per_cg.get("free")),
                    "Tmpl_k_n": _fmt_kn(per_cg.get("template")),
                    "SuccessBestSoFar": (
                        f"{pooled['k_success']}/{pooled['n_valid']} "
                        f"({pooled['success_rate'] * 100:.1f}%)"
                        if _is_finite_number(pooled.get("success_rate"))
                        else "n/a"
                    ),
                    "Wilson95CI": ci_str,
                    "Round1PassAt1": r1_str,
                    "RegressionRate": reg_str,
                    "Phase1DefaultThreadFQPS": None,
                    "ExpV1Omp8FQPSMedian": pooled.get("best_fqps_median"),
                    "MeanTotalTokens": (
                        round(float(pooled["mean_total_tokens"]), 1)
                        if _is_finite_number(pooled.get("mean_total_tokens"))
                        else None
                    ),
                    "MeanReasoningTokens": (
                        round(float(pooled["mean_reasoning_tokens"]), 1)
                        if _is_finite_number(pooled.get("mean_reasoning_tokens"))
                        else None
                    ),
                    "ReasoningSource": pooled.get("reasoning_tokens_source", "unknown"),
                    "SamplingRegime": entry.get("sampling_regime", "unknown"),
                    "Disclosure": (
                        "Main matrix exp_v1 only (A+B+C, omp_threads=8). "
                        "SuccessBestSoFar = final_best delivery; Round1PassAt1 = round-1 pass rate."
                    ),
                }
            )

    md_lines = [
        "# Table 2 — Pivoted Ablation & Economics (Non-LLM Baselines + Main Matrix `exp_v1`)",
        "",
        "> **Scope isolation**: Contains **only** non-LLM Phase 1 baselines and the "
        "3-scenario main matrix (`exp_v1`, 216 valid runs when full). "
        "Scenario-C-only frontier runs"
        + (f" ({', '.join(frontier_only)})" if frontier_only else "")
        + " are **strictly excluded** from Table 2 and reported exclusively in Table 3.",
        ">",
        "> **QPS regime separation**: `Phase1DefaultThreadFQPS` comes from frozen "
        "Phase 1 Pareto lookups (FAISS default multi-threading); "
        "`ExpV1Omp8FQPSMedian` comes from Phase 3 `bridge_worker.py` (`omp_threads=8`). "
        "Never compare raw QPS values across these two columns.",
        ">",
        "> **Metric definitions**: `SuccessBestSoFar` = `final_best` delivered outcome "
        "after up to 5 rounds (`best-so-far`); `Round1PassAt1` = true first-round pass rate; "
        "`RegressionRate` = fraction of runs succeeding in an earlier round then failing later "
        "(protected by `best-so-far`); `est+exact_empty` = mix of char-ratio-estimated Ollama "
        "reasoning tokens and exact empty-content completions (`reasoning_tokens == completion_tokens`). "
        "For `V_rand5`, `Phase1DefaultThreadFQPS` is the median best FeasibleQPS across all 1,000 draws "
        "(which is >0 in Scene B because `exact`/`ivf_flat` are feasible yet `SUBOPTIMAL_PARAMS`, "
        "while Monte Carlo means are reported in Disclosure). Per-cell 80-row details live in "
        "`outputs/reports/supplementary/all_cells_80.csv`.",
        "",
    ]
    if not has_llm_runs:
        md_lines.append(
            "> Note: No valid LLM runs present in this bundle; only non-LLM reference "
            "baselines are shown."
        )
        md_lines.append("")
    if rows:
        md_lines.append(_markdown_table(headers, rows))
    else:
        md_lines.append("No ablation or economics data available.")
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


def _build_table2_failure_buckets(
    aggregation: dict[str, Any],
) -> tuple[str, str]:
    """Build strictly scoped failure-bucket table (NO mixed 240-run GLOBAL row)."""
    headers = [
        "Scope",
        "Scenario",
        "Model",
        "Mode",
        "NValid",
        "NFailed",
        "ExcludedInfra",
        "ExcludedConfig",
        "ExcludedInvalid",
        "SUCCESS",
        "MEMORY_EXCEEDED",
        "RECALL_BELOW_TARGET",
        "SUBOPTIMAL_PARAMS",
        "SYNTAX_OR_API_ERROR",
        "SuccessShare",
        "MemoryShareOfFail",
        "RecallShareOfFail",
        "SuboptShareOfFail",
        "SyntaxShareOfFail",
    ]
    rows: list[dict[str, Any]] = []
    scope_buckets = aggregation.get("scope_buckets", {})
    exclusion = aggregation.get("exclusion_counts", {})

    def _emit_scope(scope_label: str, scenario_label: str, model_label: str, mode_label: str, data: dict[str, Any]) -> None:
        if not data or int(data.get("n_valid", 0)) <= 0:
            return
        counts = data["counts"]
        out_sh = data["outcome_shares"]
        fail_sh = data["failure_only_shares"]
        rows.append(
            {
                "Scope": scope_label,
                "Scenario": scenario_label,
                "Model": model_label,
                "Mode": mode_label,
                "NValid": int(data["n_valid"]),
                "NFailed": int(data["n_failed"]),
                "ExcludedInfra": int(data.get("excluded_infra_error", 0)),
                "ExcludedConfig": int(data.get("excluded_config_error", 0)),
                "ExcludedInvalid": int(data.get("excluded_invalid", 0)),
                "SUCCESS": int(counts.get("SUCCESS", 0)),
                "MEMORY_EXCEEDED": int(counts.get("MEMORY_EXCEEDED", 0)),
                "RECALL_BELOW_TARGET": int(counts.get("RECALL_BELOW_TARGET", 0)),
                "SUBOPTIMAL_PARAMS": int(counts.get("SUBOPTIMAL_PARAMS", 0)),
                "SYNTAX_OR_API_ERROR": int(counts.get("SYNTAX_OR_API_ERROR", 0)),
                "SuccessShare": float(out_sh.get("SUCCESS", 0.0)),
                "MemoryShareOfFail": float(fail_sh.get("MEMORY_EXCEEDED", 0.0)),
                "RecallShareOfFail": float(fail_sh.get("RECALL_BELOW_TARGET", 0.0)),
                "SuboptShareOfFail": float(fail_sh.get("SUBOPTIMAL_PARAMS", 0.0)),
                "SyntaxShareOfFail": float(fail_sh.get("SYNTAX_OR_API_ERROR", 0.0)),
            }
        )

    _emit_scope("MAIN_ALL", "A+B+C", "exp_v1 (3 main models)", "ALL", scope_buckets.get("MAIN_ALL", {}))
    for sid in ("A", "B", "C"):
        _emit_scope(f"MAIN_SCEN_{sid}", sid, "exp_v1 (3 main models)", "ALL", scope_buckets.get(f"MAIN_SCEN_{sid}", {}))
    _emit_scope("FRONTIER_C", "C", "exp_v1_frontier_scenC (kimi-k3.1-pro)", "ALL", scope_buckets.get("FRONTIER_C", {}))
    _emit_scope("C_ONLY_ALL", "C", "all 4 tiers", "ALL", scope_buckets.get("C_ONLY_ALL", {}))

    for entry in aggregation.get("scenario_c_tier_modes", []):
        pooled = entry["pooled"]
        counts = pooled["outcome_bucket_counts"]
        out_sh = pooled["outcome_bucket_shares"]
        fail_sh = pooled["failure_only_bucket_shares"]
        rows.append(
            {
                "Scope": "SCEN_C_TIER_MODE",
                "Scenario": "C",
                "Model": entry["model"],
                "Mode": entry["mode"],
                "NValid": int(pooled["n_valid"]),
                "NFailed": int(pooled["n_failed"]),
                "ExcludedInfra": 0,
                "ExcludedConfig": 0,
                "ExcludedInvalid": 0,
                "SUCCESS": int(counts.get("SUCCESS", 0)),
                "MEMORY_EXCEEDED": int(counts.get("MEMORY_EXCEEDED", 0)),
                "RECALL_BELOW_TARGET": int(counts.get("RECALL_BELOW_TARGET", 0)),
                "SUBOPTIMAL_PARAMS": int(counts.get("SUBOPTIMAL_PARAMS", 0)),
                "SYNTAX_OR_API_ERROR": int(counts.get("SYNTAX_OR_API_ERROR", 0)),
                "SuccessShare": float(out_sh.get("SUCCESS", 0.0)),
                "MemoryShareOfFail": float(fail_sh.get("MEMORY_EXCEEDED", 0.0)),
                "RecallShareOfFail": float(fail_sh.get("RECALL_BELOW_TARGET", 0.0)),
                "SuboptShareOfFail": float(fail_sh.get("SUBOPTIMAL_PARAMS", 0.0)),
                "SyntaxShareOfFail": float(fail_sh.get("SYNTAX_OR_API_ERROR", 0.0)),
            }
        )

    md_lines = [
        "# Table 2b — Scoped Failure Buckets and Exclusion Accounting",
        "",
        "> **No mixed 240-run `GLOBAL` row**: `MAIN_ALL` covers only the balanced "
        "3-scenario main matrix (`exp_v1`, 216 valid runs). `FRONTIER_C` covers "
        "only the isolated Scenario C frontier slice (`exp_v1_frontier_scenC`, 24 runs). "
        "`C_ONLY_ALL` covers all 4 tiers strictly inside Scenario C (96 runs). "
        "Full per-cell 5-bucket details are exported to "
        "`outputs/reports/supplementary/failure_buckets_all_cells.csv`.",
        "",
        f"Excluded from capability denominators: INFRA_ERROR={exclusion.get('infra_error_runs', 0)}, "
        f"CONFIG_ERROR={exclusion.get('config_error_runs', 0)}, "
        f"invalid trace records={exclusion.get('invalid_trace_records', 0)}, "
        f"invalid JSON files={exclusion.get('invalid_json_files', 0)}, "
        f"duplicate seeds={exclusion.get('duplicate_seed_runs', 0)}.",
        "",
    ]
    if rows:
        md_lines.append(_markdown_table(headers, rows))
    else:
        md_lines.append("No valid LLM outcome buckets available.")
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


def _load_pilot_rows(pilot_paths: Sequence[Path | str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_p in pilot_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        fb = data.get("final_best") if isinstance(data.get("final_best"), dict) else {}
        metrics = fb.get("metrics") if isinstance(fb.get("metrics"), dict) else {}
        rounds = _rounds_of(data)
        src_counts = _extract_reasoning_source_counts(data, rounds)
        src_label, _ = _source_label_summary(src_counts)
        model_name = str(data.get("model") or "unknown")
        pilot_params = (
            "3B (pilot, n=1)"
            if "3b" in model_name.lower()
            else ("7B (pilot, n=1)" if "7b" in model_name.lower() else "non-reasoning pilot (n=1)")
        )
        rows.append(
            {
                "RowKind": "PILOT_NON_REASONING",
                "Model": model_name,
                "ParamsTotalActive": pilot_params,
                "Mode": str(data.get("mode") or "V2"),
                "SourceBatch": "pilot_archive",
                "Pooled_k_n": (
                    f"{1 if fb.get('bucket') == 'SUCCESS' else 0}/1 "
                    f"({fb.get('bucket')})"
                ),
                "Wilson95CI": "n=1 (pilot only)",
                "Free_k_n": (
                    f"{1 if fb.get('bucket') == 'SUCCESS' else 0}/1"
                    if data.get("codegen_mode") == "free"
                    else "-"
                ),
                "Tmpl_k_n": (
                    f"{1 if fb.get('bucket') == 'SUCCESS' else 0}/1"
                    if data.get("codegen_mode") == "template"
                    else "-"
                ),
                "Delta_V2_minus_V1rs5": "-",
                "Round1PassAt1": (
                    "1/1" if data.get("first_success_round") == 1 else "0/1"
                ),
                "WinFQPSMedian_omp8": (
                    fb.get("feasible_qps") if fb.get("bucket") == "SUCCESS" else None
                ),
                "MeanTotalTokens": data.get("total_tokens"),
                "MeanReasoningTokens": data.get("total_reasoning_tokens", 0) or 0,
                "ReasoningSource": "none",
                "SamplingRegime": _extract_sampling_regime(data),
                "Notes": (
                    f"Excluded from all denominators; fam={fb.get('strategy_family')}, "
                    f"mem={metrics.get('serving_peak_wset_mb')} MB, "
                    f"R={metrics.get('recall_at_10')}. "
                    "Confound: strict prose ban + generation gap vs Qwen3."
                ),
            }
        )
    return rows


def _build_table3_scenario_c_frontier(
    aggregation: dict[str, Any],
    *,
    pilot_rows: Sequence[dict[str, Any]] = (),
) -> tuple[str, str]:
    """Build Table 3 dedicated strictly to Scenario C (4 tiers + pilot footnote)."""
    headers = [
        "RowKind",
        "Model",
        "ParamsTotalActive",
        "Mode",
        "SourceBatch",
        "Pooled_k_n",
        "Wilson95CI",
        "Free_k_n",
        "Tmpl_k_n",
        "Delta_V2_minus_V1rs5",
        "Round1PassAt1",
        "WinFQPSMedian_omp8",
        "MeanTotalTokens",
        "MeanReasoningTokens",
        "ReasoningSource",
        "SamplingRegime",
        "Notes",
    ]
    rows: list[dict[str, Any]] = []
    ladder_map = {
        entry["model"]: entry for entry in aggregation.get("scenario_c_ladder", [])
    }

    for entry in aggregation.get("scenario_c_tier_modes", []):
        model = entry["model"]
        mode = entry["mode"]
        pooled = entry["pooled"]
        lo = pooled.get("ci95_low")
        hi = pooled.get("ci95_high")
        ci_str = (
            f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"
            if _is_finite_number(lo) and _is_finite_number(hi)
            else "n/a"
        )
        r1_str = (
            f"{pooled['round1_success_count']}/{pooled['n_valid']}"
            if pooled.get("n_valid")
            else "n/a"
        )
        ladder_entry = ladder_map.get(model)
        delta_str = (
            ladder_entry["delta_str"]
            if (mode == "V2" and ladder_entry is not None)
            else "-"
        )
        notes_parts: list[str] = []
        if entry["is_frontier"]:
            notes_parts.append("Isolated frontier slice (C only)")
        if model == "deepseek-flash" and mode in ("V1_resample5", "V2"):
            notes_parts.append("T differs: V1_rs5=0.7 vs V2=0.0")
        if model == "kimi-k3.1-pro":
            notes_parts.append("server-fixed thinking sampling")
        rows.append(
            {
                "RowKind": "FRONTIER_C" if entry["is_frontier"] else "MAIN_C",
                "Model": model,
                "ParamsTotalActive": f"{entry['total_params']} / {entry['active_params']}",
                "Mode": mode,
                "SourceBatch": "+".join(pooled.get("source_batches", [])) or "-",
                "Pooled_k_n": (
                    f"{pooled['k_success']}/{pooled['n_valid']} "
                    f"({pooled['success_rate'] * 100:.1f}%)"
                    if _is_finite_number(pooled.get("success_rate"))
                    else "n/a"
                ),
                "Wilson95CI": ci_str,
                "Free_k_n": _fmt_kn(entry.get("free")),
                "Tmpl_k_n": _fmt_kn(entry.get("template")),
                "Delta_V2_minus_V1rs5": delta_str,
                "Round1PassAt1": r1_str,
                "WinFQPSMedian_omp8": pooled.get("win_fqps_median"),
                "MeanTotalTokens": (
                    round(float(pooled["mean_total_tokens"]), 1)
                    if _is_finite_number(pooled.get("mean_total_tokens"))
                    else None
                ),
                "MeanReasoningTokens": (
                    round(float(pooled["mean_reasoning_tokens"]), 1)
                    if _is_finite_number(pooled.get("mean_reasoning_tokens"))
                    else None
                ),
                "ReasoningSource": pooled.get("reasoning_tokens_source", "unknown"),
                "SamplingRegime": entry.get("sampling_regime", "unknown"),
                "Notes": "; ".join(notes_parts),
            }
        )

    for p_row in pilot_rows:
        rows.append(dict(p_row))

    md_lines = [
        "# Table 3 — Scenario C Four-Tier Frontier Comparison (`enron_30k`, `R>=0.85`, `M<=70.0 MB`)",
        "",
        "> **Scope**: Strictly Scenario C (`omp_threads=8`). Combines `exp_v1` Scenario C "
        "(72 runs across 3 reasoning tiers) with the isolated `exp_v1_frontier_scenC` slice "
        "(24 runs, `kimi-k3.1-pro`). **Do not describe the 4-tier ladder as a controlled "
        "monotone scaling law**: vendors, model families, decoding regimes (`qwen3` `T=0.6`, "
        "`deepseek-flash` `T=0.0/0.7`, `kimi-k3.1-pro` server-fixed), and `n=6` Wilson CIs "
        "all differ.",
        ">",
        "> **Pilot non-reasoning rows (`PILOT_NON_REASONING`, `n=1`)**: Preserved for "
        "historical motivation only and **excluded from all statistical denominators**. "
        "`WinFQPSMedian_omp8` reports the median `effective_qps` (`omp_threads=8`) over "
        "`SUCCESS` runs only (blank when `0` successes).",
        "",
    ]
    if rows:
        md_lines.append(_markdown_table(headers, rows))
    else:
        md_lines.append("No Scenario C LLM runs available.")
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


def _export_supplementary_csvs(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
    supp_dir: Path,
) -> dict[str, str]:
    supp_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    # 1. All per-cell granular table (80 cells on frozen data)
    cell_headers = [
        "SourceBatch",
        "Scenario",
        "Model",
        "Mode",
        "CodegenMode",
        "NValid",
        "KSuccess",
        "SuccessRateBestSoFar",
        "WilsonCI95Low",
        "WilsonCI95High",
        "AnySuccessInCell_pass_at_3",
        "AllSuccessInCell_pass_pow_3",
        "Round1SuccessCount",
        "Round1SuccessRate",
        "FinalLastSuccessRate",
        "RegressionRate",
        "QPSRegime",
        "BestFQPSMedian",
        "BestFQPSMin",
        "BestFQPSMax",
        "WinFQPSMedian",
        "MeanRoundsUsed",
        "MeanTotalTokens",
        "MeanReasoningTokens",
        "ReasoningShareOfCompletion",
        "ReasoningShareOfTotal",
        "ReasoningTokensSource",
        "ReasoningSourceCounts",
        "SamplingRegime",
        "ExcludedInfra",
        "ExcludedConfig",
        "ExcludedInvalid",
        "ExcludedDupSeed",
    ]
    cell_rows: list[dict[str, Any]] = []
    sorted_cells = sorted(
        aggregation.get("cells", []),
        key=lambda c: (
            c.get("scenario_id", ""),
            _model_sort_key(c.get("model", "")),
            _mode_sort_key(c.get("mode", "")),
            c.get("codegen_mode", ""),
        ),
    )
    for c in sorted_cells:
        tok = c.get("tokens", {})
        ci = c.get("pass_at_1_ci95", {})
        cell_rows.append(
            {
                "SourceBatch": "+".join(c.get("source_batches", [])) or "",
                "Scenario": c.get("scenario_id"),
                "Model": c.get("model"),
                "Mode": c.get("mode"),
                "CodegenMode": c.get("codegen_mode"),
                "NValid": c.get("n_valid"),
                "KSuccess": c.get("k_success"),
                "SuccessRateBestSoFar": c.get("pass_at_1"),
                "WilsonCI95Low": ci.get("low"),
                "WilsonCI95High": ci.get("high"),
                "AnySuccessInCell_pass_at_3": c.get("pass_at_3"),
                "AllSuccessInCell_pass_pow_3": c.get("pass_pow_3"),
                "Round1SuccessCount": c.get("round1_success_count"),
                "Round1SuccessRate": c.get("round1_success_rate"),
                "FinalLastSuccessRate": c.get("final_last_pass_at_1"),
                "RegressionRate": c.get("regression_rate"),
                "QPSRegime": c.get("qps_regime", "exp_v1_omp8"),
                "BestFQPSMedian": c.get("best_fqps_median"),
                "BestFQPSMin": c.get("best_fqps_min"),
                "BestFQPSMax": c.get("best_fqps_max"),
                "WinFQPSMedian": c.get("win_fqps_median"),
                "MeanRoundsUsed": c.get("mean_rounds_used"),
                "MeanTotalTokens": tok.get("mean_total_tokens"),
                "MeanReasoningTokens": tok.get("mean_reasoning_tokens"),
                "ReasoningShareOfCompletion": tok.get("reasoning_share_of_completion"),
                "ReasoningShareOfTotal": tok.get("reasoning_share_of_total"),
                "ReasoningTokensSource": tok.get("reasoning_tokens_source"),
                "ReasoningSourceCounts": json.dumps(
                    tok.get("reasoning_tokens_source_counts", {}), ensure_ascii=False
                ),
                "SamplingRegime": c.get("sampling_regime"),
                "ExcludedInfra": c.get("excluded_infra_error"),
                "ExcludedConfig": c.get("excluded_config_error"),
                "ExcludedInvalid": c.get("excluded_invalid"),
                "ExcludedDupSeed": c.get("excluded_duplicate_seed"),
            }
        )
    p_cells = supp_dir / "all_cells_80.csv"
    _atomic_write_text(p_cells, _to_csv(cell_headers, cell_rows))
    outputs["supp_all_cells_csv"] = _rel_path(p_cells)

    # 2. All-cell 5-bucket breakdown
    fb_headers = [
        "SourceBatch",
        "Scenario",
        "Model",
        "Mode",
        "CodegenMode",
        "NValid",
        "NFailed",
        "Bucket",
        "Count",
        "OutcomeShare",
        "FailureOnlyShare",
    ]
    fb_rows: list[dict[str, Any]] = []
    for c in sorted_cells:
        counts = c.get("outcome_bucket_counts", {})
        out_sh = c.get("outcome_bucket_shares", {})
        fail_sh = c.get("failure_only_bucket_shares", {})
        for bucket in OUTCOME_ORDER_STACKED:
            fb_rows.append(
                {
                    "SourceBatch": "+".join(c.get("source_batches", [])) or "",
                    "Scenario": c.get("scenario_id"),
                    "Model": c.get("model"),
                    "Mode": c.get("mode"),
                    "CodegenMode": c.get("codegen_mode"),
                    "NValid": c.get("n_valid"),
                    "NFailed": c.get("n_failed"),
                    "Bucket": bucket,
                    "Count": int(counts.get(bucket, 0)),
                    "OutcomeShare": float(out_sh.get(bucket, 0.0)),
                    "FailureOnlyShare": (
                        float(fail_sh.get(bucket, 0.0))
                        if bucket in FAILURE_ONLY_BUCKETS
                        else 0.0
                    ),
                }
            )
    p_fb = supp_dir / "failure_buckets_all_cells.csv"
    _atomic_write_text(p_fb, _to_csv(fb_headers, fb_rows))
    outputs["supp_failure_buckets_all_cells_csv"] = _rel_path(p_fb)

    # 3. Scenario C ladder pairs (pooled n=6 + per-codegen n=3)
    lad_headers = [
        "Granularity",
        "Scenario",
        "Model",
        "CodegenMode",
        "TotalParams",
        "ActiveParams",
        "V1_rs5_k",
        "V1_rs5_n",
        "V1_rs5_rate",
        "V1_rs5_CI95Low",
        "V1_rs5_CI95High",
        "V2_k",
        "V2_n",
        "V2_rate",
        "V2_CI95Low",
        "V2_CI95High",
        "Delta_k_n",
        "DeltaRate",
        "SamplingRegime",
    ]
    lad_rows: list[dict[str, Any]] = []
    for entry in aggregation.get("scenario_c_ladder", []):
        lad_rows.append(
            {
                "Granularity": "pooled_free_plus_template",
                "Scenario": "C",
                "Model": entry["model"],
                "CodegenMode": "pooled",
                "TotalParams": entry["total_params"],
                "ActiveParams": entry["active_params"],
                "V1_rs5_k": entry["v1_rs5_k"],
                "V1_rs5_n": entry["v1_rs5_n"],
                "V1_rs5_rate": entry["v1_rs5_rate"],
                "V1_rs5_CI95Low": entry["v1_rs5_ci95_low"],
                "V1_rs5_CI95High": entry["v1_rs5_ci95_high"],
                "V2_k": entry["v2_k"],
                "V2_n": entry["v2_n"],
                "V2_rate": entry["v2_rate"],
                "V2_CI95Low": entry["v2_ci95_low"],
                "V2_CI95High": entry["v2_ci95_high"],
                "Delta_k_n": entry["delta_str"],
                "DeltaRate": entry["delta_rate"],
                "SamplingRegime": entry["sampling_regime"],
            }
        )
    cell_lookup = {
        (c["scenario_id"], c["model"], c["mode"], c["codegen_mode"]): c
        for c in aggregation.get("cells", [])
    }
    for comp in aggregation.get("v2_vs_v1_resample5", []):
        if comp.get("scenario_id") != "C":
            continue
        m = comp["model"]
        cg = comp["codegen_mode"]
        c1 = cell_lookup.get(("C", m, "V1_resample5", cg))
        c2 = cell_lookup.get(("C", m, "V2", cg))
        meta = _model_meta(m)
        k1 = c1["k_success"] if c1 else None
        n1 = c1["n_valid"] if c1 else 0
        k2 = c2["k_success"] if c2 else None
        n2 = c2["n_valid"] if c2 else 0
        dk = (k2 - k1) if (k1 is not None and k2 is not None and n1 == n2 and n1 > 0) else None
        lad_rows.append(
            {
                "Granularity": "per_codegen",
                "Scenario": "C",
                "Model": m,
                "CodegenMode": cg,
                "TotalParams": meta["total_params"],
                "ActiveParams": meta["active_params"],
                "V1_rs5_k": k1,
                "V1_rs5_n": n1,
                "V1_rs5_rate": c1["pass_at_1"] if c1 else None,
                "V1_rs5_CI95Low": c1["pass_at_1_ci95"]["low"] if c1 else None,
                "V1_rs5_CI95High": c1["pass_at_1_ci95"]["high"] if c1 else None,
                "V2_k": k2,
                "V2_n": n2,
                "V2_rate": c2["pass_at_1"] if c2 else None,
                "V2_CI95Low": c2["pass_at_1_ci95"]["low"] if c2 else None,
                "V2_CI95High": c2["pass_at_1_ci95"]["high"] if c2 else None,
                "Delta_k_n": f"{dk:+d}/{n2}" if dk is not None else "n/a",
                "DeltaRate": comp.get("delta_pass_at_1"),
                "SamplingRegime": meta["sampling_regime"],
            }
        )
    p_lad = supp_dir / "scenario_c_ladder_pairs.csv"
    _atomic_write_text(p_lad, _to_csv(lad_headers, lad_rows))
    outputs["supp_scenario_c_ladder_csv"] = _rel_path(p_lad)

    # 4. Non-LLM baselines detail (Phase 1 default-thread regime)
    nl_headers = [
        "Scenario",
        "Method",
        "QPSRegime",
        "NTrials",
        "ExpectedSuccessRate",
        "TheoreticalHypergeomRate",
        "Bucket",
        "MedianOrLookupFQPS",
        "MeanBestFQPS",
        "MeanBestFQPSNorm",
        "Disclosure",
    ]
    nl_rows: list[dict[str, Any]] = []
    if isinstance(non_llm, dict) and isinstance(non_llm.get("scenarios"), dict):
        for sid in sorted(non_llm["scenarios"].keys()):
            se = non_llm["scenarios"][sid]
            for mk in _BASELINE_ORDER:
                md = se.get(mk)
                if not isinstance(md, dict):
                    continue
                if mk == "V_rand5":
                    nl_rows.append(
                        {
                            "Scenario": sid,
                            "Method": mk,
                            "QPSRegime": "phase1_default_threads",
                            "NTrials": md.get("n_trials"),
                            "ExpectedSuccessRate": md.get("expected_success_rate"),
                            "TheoreticalHypergeomRate": md.get("theoretical_success_rate"),
                            "Bucket": "Monte Carlo",
                            "MedianOrLookupFQPS": md.get("median_best_feasible_qps"),
                            "MeanBestFQPS": md.get("mean_best_feasible_qps"),
                            "MeanBestFQPSNorm": md.get("mean_best_feasible_qps_normalized"),
                            "Disclosure": _baseline_disclosure(non_llm, mk, md),
                        }
                    )
                elif mk == "V_const":
                    nl_rows.append(
                        {
                            "Scenario": sid,
                            "Method": mk,
                            "QPSRegime": "phase1_default_threads",
                            "NTrials": 1,
                            "ExpectedSuccessRate": 1.0 if md.get("best_bucket") == "SUCCESS" else 0.0,
                            "TheoreticalHypergeomRate": None,
                            "Bucket": md.get("best_bucket"),
                            "MedianOrLookupFQPS": md.get("best_feasible_qps"),
                            "MeanBestFQPS": None,
                            "MeanBestFQPSNorm": md.get("best_feasible_qps_normalized"),
                            "Disclosure": _baseline_disclosure(non_llm, mk, md),
                        }
                    )
                else:
                    nl_rows.append(
                        {
                            "Scenario": sid,
                            "Method": mk,
                            "QPSRegime": "phase1_default_threads",
                            "NTrials": 1,
                            "ExpectedSuccessRate": 1.0 if md.get("bucket") == "SUCCESS" else 0.0,
                            "TheoreticalHypergeomRate": None,
                            "Bucket": md.get("bucket"),
                            "MedianOrLookupFQPS": md.get("feasible_qps"),
                            "MeanBestFQPS": None,
                            "MeanBestFQPSNorm": md.get("feasible_qps_normalized"),
                            "Disclosure": _baseline_disclosure(non_llm, mk, md),
                        }
                    )
    p_nl = supp_dir / "non_llm_baselines_detail.csv"
    _atomic_write_text(p_nl, _to_csv(nl_headers, nl_rows))
    outputs["supp_non_llm_detail_csv"] = _rel_path(p_nl)
    return outputs


def _pareto_rows(pareto_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(pareto_data, dict):
        return []
    raw_rows = pareto_data.get("channel1_results")
    if not isinstance(raw_rows, list):
        raw_rows = []
        frontiers = pareto_data.get("pareto_frontiers")
        if isinstance(frontiers, dict):
            for value in frontiers.values():
                if isinstance(value, list):
                    raw_rows.extend(value)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        if "ok" in row and not row.get("ok"):
            continue
        recall_raw = row.get("recall_at_10")
        if recall_raw is None:
            recall_raw = row.get("recall_at_k")
        recall = _finite_float_or_none(recall_raw)
        qps = _finite_float_or_none(row.get("effective_qps"))
        mem = _finite_float_or_none(row.get("serving_peak_wset_mb"))
        build = _finite_float_or_none(row.get("build_time_s"))
        if recall is None and qps is None and mem is None:
            continue
        rows.append(
            {
                "engine": str(row.get("engine") or "unknown"),
                "params": row.get("params") if isinstance(row.get("params"), dict) else {},
                "recall": recall,
                "qps": qps,
                "mem": mem,
                "build": build,
            }
        )
    return rows


def _render_fig1(
    pareto_3k: dict[str, Any] | None,
    pareto_30k: dict[str, Any] | None,
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    """Fig 1: 2-panel Pareto frontiers (A: 3k QPS-Recall, C: 30k Mem-Recall).

    Sized to exact A4 text width (6.4 in), Okabe-Ito palette, no suptitle,
    exact legend-matched build-time marker overlay, unobstructed Oracle stars,
    and SQ8-vs-PQ online-memory inversion callout.
    """
    rows_3k = _pareto_rows(pareto_3k)
    rows_30k = _pareto_rows(pareto_30k)
    scenario_a = SCENARIOS.get("A", {})
    scenario_c = SCENARIOS.get("C", {})
    r_target_a = float(scenario_a.get("r_target", 0.98))
    m_limit_a = float(scenario_a.get("m_limit", 120.0))
    b_limit_a = float(scenario_a.get("b_limit", 0.10))
    r_target_c = float(scenario_c.get("r_target", 0.85))
    m_limit_c = float(scenario_c.get("m_limit", 70.0))

    with plt.rc_context(_PUB_RC):
        fig, (ax_left, ax_right) = plt.subplots(
            1, 2, figsize=(FIG_W_FULL, 3.05), constrained_layout=False
        )
        try:
            # --- Panel (a): enron_3k (Scenario A) ---
            if rows_3k:
                feasible_a: list[dict[str, Any]] = []
                infeasible_build_a: list[dict[str, Any]] = []
                infeasible_recall_a: list[dict[str, Any]] = []
                for row in rows_3k:
                    if row["recall"] is None or row["qps"] is None or row["qps"] <= 0:
                        continue
                    ok_r = row["recall"] >= r_target_a
                    ok_m = row["mem"] is None or row["mem"] <= m_limit_a
                    ok_b = row["build"] is None or row["build"] <= b_limit_a
                    if ok_r and ok_m and ok_b:
                        feasible_a.append(row)
                    elif not ok_b:
                        infeasible_build_a.append(row)
                    else:
                        infeasible_recall_a.append(row)

                for engine in sorted({r["engine"] for r in rows_3k}):
                    st = ENGINE_STYLE.get(
                        engine, {"label": engine, "color": "#64748b", "marker": "o", "zorder": 2}
                    )
                    ef = [r for r in feasible_a if r["engine"] == engine]
                    eb = [r for r in infeasible_build_a if r["engine"] == engine]
                    er = [r for r in infeasible_recall_a if r["engine"] == engine]
                    if ef:
                        ax_left.scatter(
                            [r["qps"] for r in ef],
                            [r["recall"] for r in ef],
                            marker=st["marker"],
                            c=st["color"],
                            s=36,
                            edgecolors="#111827",
                            linewidths=0.45,
                            zorder=st["zorder"] + 1,
                        )
                    if er:
                        ax_left.scatter(
                            [r["qps"] for r in er],
                            [r["recall"] for r in er],
                            marker=st["marker"],
                            facecolors="none",
                            edgecolors=st["color"],
                            s=30,
                            linewidths=0.85,
                            alpha=0.78,
                            zorder=st["zorder"] - 0.5,
                        )
                    if eb:
                        ax_left.scatter(
                            [r["qps"] for r in eb],
                            [r["recall"] for r in eb],
                            marker=st["marker"],
                            facecolors="#e2e8f0",
                            edgecolors=st["color"],
                            s=36,
                            linewidths=0.9,
                            zorder=st["zorder"],
                        )
                        ax_left.scatter(
                            [r["qps"] for r in eb],
                            [r["recall"] for r in eb],
                            marker="x",
                            c="#334155",
                            s=15,
                            linewidths=0.8,
                            zorder=st["zorder"] + 0.2,
                        )

                if feasible_a:
                    oracle_a = max(feasible_a, key=lambda r: float(r["qps"]))
                    eng_name = str(oracle_a["engine"])
                    ax_left.scatter(
                        [oracle_a["qps"]],
                        [oracle_a["recall"]],
                        marker="*",
                        s=105,
                        c="#F0E442",
                        edgecolors="#111827",
                        linewidths=0.65,
                        zorder=10,
                    )
                    ax_left.annotate(
                        f"Oracle A\n({eng_name})",
                        (oracle_a["qps"], oracle_a["recall"]),
                        xytext=(13500.0, 0.89),
                        textcoords="data",
                        ha="center",
                        va="center",
                        fontsize=6.7,
                        fontweight="bold",
                        color="#111827",
                        bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "#cbd5e1", "lw": 0.5, "pad": 1.0},
                        arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 0.75, "shrinkB": 5},
                        zorder=11,
                    )

                ax_left.set_xscale("log")
                ax_left.set_ylim(0.38, 1.06)
                ax_left.axhline(r_target_a, color="#475569", linestyle="--", linewidth=0.9, zorder=1)
                ax_left.text(
                    0.99,
                    r_target_a + 0.014,
                    f"R ≥ {r_target_a:.2f}",
                    transform=ax_left.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.0,
                    color="#334155",
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.6},
                    zorder=8,
                )
                ax_left.set_xlabel("Effective QPS (log scale)")
                ax_left.set_ylabel("Recall@10")
                ax_left.set_title(
                    f"(a) enron_3k (Scene A: T_build ≤ {b_limit_a:.2f} s)",
                    loc="left",
                    pad=5,
                )
                ax_left.grid(True, linestyle=":", alpha=0.35, linewidth=0.6)
            else:
                ax_left.text(0.5, 0.5, "No enron_3k Pareto data", ha="center", va="center")
                ax_left.set_axis_off()

            # --- Panel (b): enron_30k (Scenario C) ---
            if rows_30k:
                feasible_c: list[dict[str, Any]] = []
                for engine in sorted({r["engine"] for r in rows_30k}):
                    st = ENGINE_STYLE.get(
                        engine, {"label": engine, "color": "#64748b", "marker": "o", "zorder": 2}
                    )
                    eng_rows = [
                        r
                        for r in rows_30k
                        if r["engine"] == engine and r["mem"] is not None and r["recall"] is not None
                    ]
                    if not eng_rows:
                        continue
                    ef = [r for r in eng_rows if r["recall"] >= r_target_c and r["mem"] <= m_limit_c]
                    ei = [r for r in eng_rows if not (r["recall"] >= r_target_c and r["mem"] <= m_limit_c)]
                    feasible_c.extend(ef)
                    if ef:
                        ax_right.scatter(
                            [r["mem"] for r in ef],
                            [r["recall"] for r in ef],
                            marker=st["marker"],
                            c=st["color"],
                            s=36,
                            edgecolors="#111827",
                            linewidths=0.45,
                            zorder=st["zorder"],
                        )
                    if ei:
                        ax_right.scatter(
                            [r["mem"] for r in ei],
                            [r["recall"] for r in ei],
                            marker=st["marker"],
                            facecolors="none",
                            edgecolors=st["color"],
                            s=30,
                            linewidths=0.85,
                            alpha=0.76,
                            zorder=st["zorder"] - 0.5,
                        )

                x_vals = [r["mem"] for r in rows_30k if r["mem"] is not None]
                x_min = min(x_vals, default=55.0)
                x_max = max(x_vals, default=108.0)
                x_lo = max(52.5, x_min - 7.5)
                x_hi = max(x_max, m_limit_c) + 3.5
                y_lo, y_hi = 0.25, 1.06
                ax_right.set_xlim(x_lo, x_hi)
                ax_right.set_ylim(y_lo, y_hi)

                ax_right.fill_between(
                    [x_lo, m_limit_c],
                    r_target_c,
                    y_hi,
                    color="#009E73",
                    alpha=0.10,
                    zorder=0,
                )
                ax_right.axvline(m_limit_c, color="#D55E00", linestyle="--", linewidth=1.0, zorder=1)
                ax_right.axhline(r_target_c, color="#475569", linestyle="--", linewidth=0.9, zorder=1)

                ax_right.text(
                    m_limit_c + 1.0,
                    0.29,
                    f"M ≤ {m_limit_c:.0f} MB",
                    fontsize=7.0,
                    color="#9A3412",
                    ha="left",
                    va="bottom",
                    bbox={"facecolor": "white", "alpha": 0.90, "edgecolor": "none", "pad": 0.8},
                    zorder=8,
                )
                ax_right.text(
                    x_lo + 0.9,
                    r_target_c + 0.024,
                    f"R ≥ {r_target_c:.2f}",
                    ha="left",
                    va="bottom",
                    fontsize=7.0,
                    color="#334155",
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.6},
                    zorder=8,
                )

                if feasible_c:
                    oracle_c = max(feasible_c, key=lambda r: float(r["qps"] or 0.0))
                    ax_right.scatter(
                        [oracle_c["mem"]],
                        [oracle_c["recall"]],
                        marker="*",
                        s=108,
                        c="#F0E442",
                        edgecolors="#111827",
                        linewidths=0.65,
                        zorder=10,
                    )
                    ax_right.annotate(
                        "Oracle C\n(ivf_sq8)",
                        (oracle_c["mem"], oracle_c["recall"]),
                        xytext=(x_lo + 0.8, 0.72),
                        textcoords="data",
                        ha="left",
                        va="center",
                        fontsize=6.6,
                        fontweight="bold",
                        color="#065F46",
                        bbox={"facecolor": "white", "alpha": 0.92, "edgecolor": "#009E73", "lw": 0.5, "pad": 0.9},
                        arrowprops={"arrowstyle": "->", "color": "#065F46", "lw": 0.75, "shrinkB": 5},
                        zorder=11,
                    )

                pq128_pts = [
                    r
                    for r in rows_30k
                    if r["engine"] == "ivf_pq"
                    and r.get("params", {}).get("m") == 128
                    and r["recall"] is not None
                    and r["recall"] >= 0.82
                    and r["mem"] is not None
                ]
                if pq128_pts:
                    pq_anchor = min(pq128_pts, key=lambda r: abs(float(r["mem"]) - 82.2))
                    ax_right.annotate(
                        "ivf_pq (m=128): 74–84 MB\n(>70 MB, lower R than SQ8)",
                        (pq_anchor["mem"], pq_anchor["recall"]),
                        xytext=(84.5, 0.50),
                        textcoords="data",
                        ha="center",
                        va="center",
                        fontsize=6.4,
                        color="#9A3412",
                        bbox={"facecolor": "white", "alpha": 0.94, "edgecolor": "#D55E00", "lw": 0.5, "pad": 1.0},
                        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.75, "shrinkA": 2, "shrinkB": 4},
                        zorder=11,
                    )

                ax_right.set_xlabel("Serving Peak Memory (MB)")
                ax_right.set_ylabel("Recall@10")
                ax_right.set_title(
                    f"(b) enron_30k (Scene C: M ≤ {m_limit_c:.0f} MB)",
                    loc="left",
                    pad=5,
                )
                ax_right.grid(True, linestyle=":", alpha=0.35, linewidth=0.6)
            else:
                ax_right.text(0.5, 0.5, "No enron_30k Pareto data", ha="center", va="center")
                ax_right.set_axis_off()

            build_fail_glyph = (
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#e2e8f0",
                       markeredgecolor="#475569", markeredgewidth=0.9, markersize=5.6),
                Line2D([0], [0], marker="x", color="none", markeredgecolor="#334155",
                       markeredgewidth=0.9, markersize=3.5),
            )
            legend_handles: list[Any] = []
            legend_labels: list[str] = []
            for eng in ("exact", "hnsw", "ivf_flat", "ivf_pq", "ivf_sq8"):
                st = ENGINE_STYLE[eng]
                legend_handles.append(
                    Line2D(
                        [0], [0], marker=st["marker"], color="none",
                        markerfacecolor=st["color"], markeredgecolor="#111827",
                        markeredgewidth=0.45, markersize=5.6,
                    )
                )
                legend_labels.append(st["label"])
            legend_handles.extend(
                [
                    Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569",
                           markeredgecolor="#111827", markersize=5.3),
                    Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                           markeredgecolor="#475569", markeredgewidth=0.9, markersize=5.3),
                    build_fail_glyph,
                    Line2D([0], [0], marker="*", color="none", markerfacecolor="#F0E442",
                           markeredgecolor="#111827", markeredgewidth=0.6, markersize=8.5),
                ]
            )
            legend_labels.extend(
                ["Feasible", "Infeasible (R/M)", "T_build > 0.10 s (A)", "Oracle (max QPS)"]
            )

            fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.28, wspace=0.24)
            fig.legend(
                handles=legend_handles,
                labels=legend_labels,
                handler_map={tuple: HandlerTuple(ndivide=1)},
                loc="lower center",
                bbox_to_anchor=(0.52, 0.012),
                ncol=5,
                frameon=False,
                columnspacing=0.95,
                handletextpad=0.35,
                fontsize=6.7,
            )
            return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
        finally:
            plt.close(fig)


def _non_llm_scenario_rates(non_llm: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {"A": {}, "B": {}, "C": {}}
    if not isinstance(non_llm, dict):
        return result
    scenarios = non_llm.get("scenarios")
    if not isinstance(scenarios, dict):
        return result
    for scenario_id in ("A", "B", "C"):
        entry = scenarios.get(scenario_id)
        if not isinstance(entry, dict):
            continue
        v_const = entry.get("V_const")
        if isinstance(v_const, dict):
            result[scenario_id]["V_const"] = (
                1.0 if v_const.get("best_bucket") == "SUCCESS" else 0.0
            )
        v_rand5 = entry.get("V_rand5")
        if isinstance(v_rand5, dict):
            rate = _finite_float_or_none(v_rand5.get("expected_success_rate"))
            if rate is None:
                failure_counts = v_rand5.get("failure_bucket_counts")
                n_trials = _finite_float_or_none(v_rand5.get("n_trials"))
                if (
                    isinstance(failure_counts, dict)
                    and n_trials is not None
                    and n_trials > 0
                    and _is_finite_number(failure_counts.get("SUCCESS"))
                ):
                    rate = float(float(failure_counts["SUCCESS"]) / n_trials)
            if rate is not None:
                result[scenario_id]["V_rand5"] = rate
        v_rule = entry.get("V_rule")
        if isinstance(v_rule, dict):
            result[scenario_id]["V_rule"] = (
                1.0 if v_rule.get("bucket") == "SUCCESS" else 0.0
            )
    return result


def _render_fig2(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    """Fig 2: 3-panel heatmaps (A / B / C) of best-so-far success counts k/3."""
    rates = _non_llm_scenario_rates(non_llm)
    cells = [c for c in aggregation.get("cells", []) if int(c.get("n_valid", 0)) > 0]
    has_llm_runs = bool(cells)
    cell_map = {
        (c["scenario_id"], c["model"], c["mode"], c["codegen_mode"]): c
        for c in cells
    }

    present_models = sorted({c["model"] for c in cells}, key=_model_sort_key)
    if not present_models:
        present_models = ["qwen3:4b", "qwen3:8b", "deepseek-flash", "kimi-k3.1-pro"]
    main_models = [m for m in present_models if not _model_meta(m)["is_frontier"]]
    frontier_models = [m for m in present_models if _model_meta(m)["is_frontier"]]
    ordered_models = main_models + frontier_models

    row_defs: list[tuple[str, str, bool]] = []
    for model in ordered_models:
        is_fr = bool(_model_meta(model)["is_frontier"])
        for cg in ("free", "template"):
            row_defs.append((model, cg, is_fr))

    modes = list(MODE_ORDER)
    n_rows = len(row_defs)
    n_cols = len(modes)

    cmap = LinearSegmentedColormap.from_list(
        "okabe_seq_blue",
        ["#f1f5f9", "#bae6fd", "#38bdf8", "#0072B2"],
        N=256,
    )

    with plt.rc_context(_PUB_RC):
        fig_h = max(3.35, 1.85 + 0.25 * n_rows)
        fig, axes = plt.subplots(1, 3, figsize=(FIG_W_FULL, fig_h), sharey=True)
        try:
            divider_y = (2 * len(main_models) - 0.5) if (main_models and frontier_models) else None
            for ax_idx, (ax, sid) in enumerate(zip(axes, ("A", "B", "C"))):
                mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
                for r_i, (model, cg, _is_fr) in enumerate(row_defs):
                    for c_i, mode in enumerate(modes):
                        cell = cell_map.get((sid, model, mode, cg))
                        if cell is not None and cell.get("pass_at_1") is not None:
                            mat[r_i, c_i] = float(cell["pass_at_1"])

                ax.set_facecolor("#f8fafc")
                im = ax.imshow(
                    np.ma.masked_invalid(mat),
                    cmap=cmap,
                    vmin=0.0,
                    vmax=1.0,
                    aspect="auto",
                    interpolation="nearest",
                )

                for r_i, (model, cg, is_fr) in enumerate(row_defs):
                    for c_i, mode in enumerate(modes):
                        rect = Rectangle(
                            (c_i - 0.5, r_i - 0.5),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="white",
                            linewidth=1.15,
                            zorder=3,
                        )
                        ax.add_patch(rect)
                        cell = cell_map.get((sid, model, mode, cg))
                        if cell is None or cell.get("pass_at_1") is None:
                            na_rect = Rectangle(
                                (c_i - 0.5, r_i - 0.5),
                                1.0,
                                1.0,
                                facecolor="#f1f5f9",
                                edgecolor="#cbd5e1",
                                hatch="///",
                                linewidth=0.5,
                                zorder=2,
                            )
                            ax.add_patch(na_rect)
                            na_txt = "N/A" if (is_fr and sid in ("A", "B")) or not has_llm_runs else "—"
                            ax.text(
                                c_i,
                                r_i,
                                na_txt,
                                ha="center",
                                va="center",
                                fontsize=6.8,
                                color="#475569",
                                zorder=4,
                            )
                        else:
                            val = float(cell["pass_at_1"])
                            label = f"{cell['k_success']}/{cell['n_valid']}"
                            # High contrast: dark text up to 2/3, white only on deep blue 3/3
                            txt_color = "white" if val >= 0.85 else "#0f172a"
                            ax.text(
                                c_i,
                                r_i,
                                label,
                                ha="center",
                                va="center",
                                fontsize=7.4,
                                fontweight="bold",
                                color=txt_color,
                                zorder=4,
                            )

                if divider_y is not None:
                    ax.axhline(
                        divider_y,
                        color="#1e293b",
                        linestyle="--",
                        linewidth=1.25,
                        zorder=5,
                    )

                ax.set_xticks(np.arange(n_cols))
                ax.set_xticklabels([MODE_DISPLAY.get(m, m) for m in modes], fontsize=6.6)
                ax.tick_params(axis="x", length=0, pad=4)
                ax.tick_params(axis="y", length=0, pad=4)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("#cbd5e1")
                    spine.set_linewidth(0.7)

                sc_meta = SCENARIOS.get(sid, {})
                ds = sc_meta.get("dataset", "") if isinstance(sc_meta, dict) else ""
                tag = chr(ord("a") + ax_idx)
                ax.set_title(
                    f"({tag}) Scene {sid}" + (f" ({ds.replace('enron_', '')})" if ds else ""),
                    loc="left",
                    fontsize=8.0,
                    pad=5,
                )

                # Compact 2-line non-LLM baseline strip using exact Table 2 names
                br = rates.get(sid, {})
                line1 = f"V_const:{'1/1' if br.get('V_const', 0) >= 0.5 else '0/1'}" if "V_const" in br else ""
                if "V_rand5" in br:
                    line1 = (line1 + " · " if line1 else "") + f"V_rand5:{br['V_rand5'] * 100:.1f}%"
                line2 = f"V_rule*:{'1/1' if br['V_rule'] >= 0.5 else '0/1'}" if "V_rule" in br else ""
                if line1 or line2:
                    strip_txt = line1 + ("\n" + line2 if line2 else "")
                    ax.text(
                        0.5,
                        -0.12,
                        strip_txt,
                        transform=ax.transAxes,
                        ha="center",
                        va="top",
                        fontsize=6.5,
                        linespacing=1.3,
                        color="#334155",
                        bbox={"facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.5, "pad": 1.8},
                    )

            y_labels = []
            for model, cg, is_fr in row_defs:
                cg_s = "free" if cg == "free" else "tmpl"
                prefix = "† " if is_fr else ""
                y_labels.append(f"{prefix}{model} | {cg_s}")
            axes[0].set_yticks(np.arange(n_rows))
            axes[0].set_yticklabels(y_labels, fontsize=6.9)

            fig.subplots_adjust(left=0.25, right=0.875, top=0.91, bottom=0.255, wspace=0.095)
            cax = fig.add_axes([0.895, 0.285, 0.017, 0.59])
            cbar = fig.colorbar(im, cax=cax)
            cbar.set_ticks([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
            cbar.set_ticklabels(["0/3", "1/3", "2/3", "3/3"])
            cbar.set_label("Success (best-so-far)", fontsize=7.0, labelpad=6)
            cbar.ax.tick_params(labelsize=6.8)
            cbar.outline.set_linewidth(0.6)

            note_line1 = "Cell values = best-so-far success (not round-1 pass@1)  ·  free = code, tmpl = JSON route"
            note_line2 = "† frontier C-only (N/A in A/B)  ·  *V_rule = post-hoc upper bound (Phase 1 baselines below panels)"
            fig.text(
                0.56,
                0.016,
                note_line1 + ("\n" + note_line2 if frontier_models else ""),
                ha="center",
                va="bottom",
                fontsize=6.6,
                linespacing=1.35,
                color="#475569",
                style="italic",
            )
            return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
        finally:
            plt.close(fig)


def _render_fig3(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    """Fig 3: Scenario C only (16 groups = 4 model tiers × 4 modes).

    Left: 16 horizontal 100%-stacked outcome bars (SUCCESS baseline-aligned + hatch).
    Right: Log-X token economics scatter (color=model, marker=mode, border=api vs
           estimated reasoning source, arrows connecting V1_rs5 -> V2).
    """
    tier_modes = list(aggregation.get("scenario_c_tier_modes", []))

    with plt.rc_context(_PUB_RC):
        fig, (ax_left, ax_right) = plt.subplots(
            1,
            2,
            figsize=(FIG_W_FULL, 3.98),
            gridspec_kw={"width_ratios": [1.14, 1.0]},
        )
        try:
            if tier_modes:
                models_in_c = sorted({e["model"] for e in tier_modes}, key=_model_sort_key)
                # Build y positions with a clean gap between model tiers (top = 4B, bottom = Kimi)
                y_positions: list[float] = []
                y_labels: list[str] = []
                tier_midpoints: list[tuple[float, str]] = []
                ordered_entries: list[dict[str, Any]] = []
                cursor = 0.0
                for m_idx, model in enumerate(models_in_c):
                    group = [e for e in tier_modes if e["model"] == model]
                    group.sort(key=lambda e: _mode_sort_key(e["mode"]))
                    g_ys = []
                    for e in group:
                        y_positions.append(cursor)
                        y_labels.append(MODE_DISPLAY.get(e["mode"], e["mode"]))
                        ordered_entries.append(e)
                        g_ys.append(cursor)
                        cursor += 1.0
                    tier_midpoints.append((float(np.mean(g_ys)), model))
                    if m_idx < len(models_in_c) - 1:
                        cursor += 0.65

                y_arr = np.array(y_positions, dtype=np.float64)
                lefts = np.zeros(len(ordered_entries), dtype=np.float64)
                for bucket in OUTCOME_ORDER_STACKED:
                    shares = np.array(
                        [
                            float(e["pooled"]["outcome_bucket_shares"].get(bucket, 0.0))
                            for e in ordered_entries
                        ],
                        dtype=np.float64,
                    )
                    counts = [
                        int(e["pooled"]["outcome_bucket_counts"].get(bucket, 0))
                        for e in ordered_entries
                    ]
                    ax_left.barh(
                        y_arr,
                        shares,
                        left=lefts,
                        height=0.76,
                        color=OUTCOME_COLORS[bucket],
                        hatch=OUTCOME_HATCHES[bucket],
                        edgecolor="white",
                        linewidth=0.45,
                        label=OUTCOME_SHORT_LABELS[bucket],
                    )
                    for idx, (sh, cnt) in enumerate(zip(shares, counts)):
                        if cnt > 0 and sh >= 0.14:
                            ax_left.text(
                                lefts[idx] + sh / 2.0,
                                y_arr[idx],
                                str(cnt),
                                ha="center",
                                va="center",
                                fontsize=6.4,
                                fontweight="bold",
                                color="#0f172a",
                                bbox={
                                    "boxstyle": "round,pad=0.14",
                                    "facecolor": "white",
                                    "edgecolor": "none",
                                    "alpha": 0.88,
                                },
                                zorder=5,
                            )
                    lefts += shares

                # High-contrast dark tier labels + matching Okabe-Ito color chip
                ax_left.set_yticks(y_arr)
                ax_left.set_yticklabels(y_labels, fontsize=6.7)
                ax_left.invert_yaxis()
                for mid_y, model in tier_midpoints:
                    meta = _model_meta(model)
                    ax_left.text(
                        -0.295,
                        mid_y,
                        meta["tiny_label"],
                        transform=ax_left.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=6.8,
                        fontweight="bold",
                        color="#0f172a",
                    )
                    ax_left.plot(
                        [-0.265],
                        [mid_y],
                        marker="s",
                        markersize=4.8,
                        color=meta["color"],
                        markeredgecolor="#111827",
                        markeredgewidth=0.4,
                        transform=ax_left.get_yaxis_transform(),
                        clip_on=False,
                        zorder=6,
                    )
                for m_idx in range(len(tier_midpoints) - 1):
                    y_gap = 0.5 * (
                        max(y for y, e in zip(y_positions, ordered_entries) if e["model"] == models_in_c[m_idx])
                        + min(y for y, e in zip(y_positions, ordered_entries) if e["model"] == models_in_c[m_idx + 1])
                    )
                    ax_left.axhline(y_gap, color="#cbd5e1", linestyle=":", linewidth=0.8)

                ax_left.set_xlim(0.0, 1.0)
                ax_left.set_xticks([0.0, 1 / 3, 2 / 3, 1.0])
                ax_left.set_xticklabels(["0%", "33%", "67%", "100%"], fontsize=6.9)
                ax_left.set_xlabel("Share of Scenario C Runs (n=6 / bar)")
                ax_left.set_title("(a) Outcome Buckets (Scene C, 16 groups)", loc="left", pad=5)

                # --- Panel (b): Token economics scatter (log-X) ---
                raw_pts = []
                for e in ordered_entries:
                    pooled = e["pooled"]
                    mt = _finite_or_none(pooled.get("mean_total_tokens"))
                    sr = _finite_or_none(pooled.get("success_rate"))
                    if mt is None or mt <= 0 or sr is None:
                        continue
                    raw_pts.append((float(mt), float(sr), e))

                # Separate crowded y=0/6 cluster cleanly with deterministic micro-jitter
                zero_pts = sorted([p for p in raw_pts if p[1] == 0.0], key=lambda item: item[0])
                jitter_map: dict[tuple[str, str], float] = {}
                pattern = [-0.036, 0.036, -0.018, 0.018]
                for z_i, (_, _, ze) in enumerate(zero_pts):
                    jitter_map[(ze["model"], ze["mode"])] = pattern[z_i % len(pattern)]

                pts_by_key: dict[tuple[str, str], tuple[float, float]] = {}
                for mt, sr, e in raw_pts:
                    pooled = e["pooled"]
                    model = e["model"]
                    mode = e["mode"]
                    meta = _model_meta(model)
                    color = meta["color"]
                    marker = MODE_MARKERS.get(mode, "o")
                    is_api = bool(pooled.get("reasoning_tokens_source_is_api_only"))
                    px = mt
                    py = sr + jitter_map.get((model, mode), 0.0)
                    pts_by_key[(model, mode)] = (px, py)

                    if is_api:
                        ax_right.scatter(
                            [px],
                            [py],
                            s=44,
                            marker=marker,
                            c=color,
                            edgecolors="#111827",
                            linewidths=1.2,
                            zorder=6,
                        )
                    else:
                        ax_right.scatter(
                            [px],
                            [py],
                            s=40,
                            marker=marker,
                            c=color,
                            edgecolors="#334155",
                            linewidths=0.55,
                            zorder=6,
                        )
                        ax_right.scatter(
                            [px],
                            [py],
                            s=96,
                            marker="o",
                            facecolors="none",
                            edgecolors="#334155",
                            linewidths=1.2,
                            linestyle="--",
                            zorder=5,
                        )

                # Connect V1_rs5 -> V2 underneath markers with well-separated arcs
                rad_map = {
                    "qwen3:4b": 0.28,
                    "qwen3:8b": -0.30,
                    "deepseek-flash": 0.24,
                    "kimi-k3.1-pro": -0.22,
                }
                for model in models_in_c:
                    p1 = pts_by_key.get((model, "V1_resample5"))
                    p2 = pts_by_key.get((model, "V2"))
                    if p1 is None or p2 is None:
                        continue
                    color = _model_meta(model)["color"]
                    ax_right.annotate(
                        "",
                        xy=p2,
                        xytext=p1,
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": color,
                            "lw": 1.25,
                            "alpha": 0.90,
                            "shrinkA": 7.0,
                            "shrinkB": 7.5,
                            "connectionstyle": f"arc3,rad={rad_map.get(model, 0.18)}",
                        },
                        zorder=2,
                    )

                ax_right.set_xscale("log")
                ax_right.set_xlim(3800.0, 60000.0)
                ax_right.xaxis.set_major_locator(mticker.FixedLocator([5000, 10000, 20000, 40000]))
                ax_right.xaxis.set_major_formatter(mticker.FixedFormatter(["5k", "10k", "20k", "40k"]))
                ax_right.xaxis.set_minor_locator(mticker.NullLocator())
                ax_right.set_yticks([k / 6.0 for k in range(5)])
                ax_right.set_yticklabels([f"{k}/6" for k in range(5)], fontsize=6.9)
                ax_right.set_ylim(-0.09, 0.78)
                ax_right.set_xlabel("Mean Total Tokens / Run (log scale)")
                ax_right.set_ylabel("Success (best-so-far, k/6)")
                ax_right.set_title("(b) Token Cost vs Success (Scene C)", loc="left", pad=5)
                ax_right.grid(True, which="major", linestyle=":", alpha=0.42, linewidth=0.6)

                # Dedicated orthogonal legends below axes (Option A: swatches / hollow / source)
                bucket_handles = [
                    Patch(
                        facecolor=OUTCOME_COLORS[b],
                        hatch=OUTCOME_HATCHES[b],
                        edgecolor="#334155",
                        linewidth=0.45,
                        label=OUTCOME_SHORT_LABELS[b],
                    )
                    for b in OUTCOME_ORDER_STACKED
                ]
                model_handles = [
                    Patch(
                        facecolor=_model_meta(m)["color"],
                        edgecolor="#111827",
                        linewidth=0.5,
                        label=_model_meta(m)["tiny_label"],
                    )
                    for m in models_in_c
                ]
                mode_handles = [
                    Line2D(
                        [0], [0], marker=MODE_MARKERS[md], color="none",
                        markerfacecolor="white", markeredgecolor="#111827",
                        markeredgewidth=1.0, markersize=5.4, label=MODE_DISPLAY[md],
                    )
                    for md in MODE_ORDER
                ]
                dashed_ring_handle = ax_right.scatter(
                    [], [], s=76, marker="o", facecolors="none",
                    edgecolors="#334155", linewidths=1.2, linestyle="--",
                    label="estimated (ring)",
                )
                source_handles = [
                    Line2D(
                        [0], [0], marker="o", color="none",
                        markerfacecolor="#e2e8f0", markeredgecolor="#111827",
                        markeredgewidth=1.25, markersize=5.4, label="api (exact)",
                    ),
                    dashed_ring_handle,
                    Line2D(
                        [0], [0], color="#475569", lw=1.15,
                        marker=">", markersize=3.8, label="V1_rs5→V2",
                    ),
                ]
                fig.subplots_adjust(left=0.225, right=0.975, top=0.92, bottom=0.315, wspace=0.28)
                # Subtle vertical divider separating (a) and (b) legends
                fig.add_artist(
                    Line2D(
                        [0.502, 0.502],
                        [0.015, 0.172],
                        transform=fig.transFigure,
                        color="#cbd5e1",
                        linewidth=0.8,
                    )
                )
                fig.text(
                    0.26,
                    0.158,
                    "Outcomes (a):",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    fontweight="bold",
                    color="#334155",
                )
                fig.legend(
                    handles=bucket_handles,
                    loc="lower center",
                    bbox_to_anchor=(0.26, 0.068),
                    ncol=3,
                    frameon=False,
                    columnspacing=0.75,
                    handletextpad=0.35,
                    handlelength=1.4,
                    fontsize=6.3,
                )
                fig.text(
                    0.26,
                    0.015,
                    "y micro-jittered ±0.2/6 at 0/6 in (b) for visibility.",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    color="#475569",
                    style="italic",
                )
                # Panel (b) 3 orthogonal legend rows with explicit titles
                fig.text(0.518, 0.130, "Model (color):", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#334155")
                fig.legend(
                    handles=model_handles,
                    loc="center left",
                    bbox_to_anchor=(0.642, 0.130),
                    ncol=4,
                    frameon=False,
                    columnspacing=0.85,
                    handletextpad=0.32,
                    handlelength=1.15,
                    fontsize=6.3,
                )
                fig.text(0.518, 0.080, "Mode (shape):", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#334155")
                fig.legend(
                    handles=mode_handles,
                    loc="center left",
                    bbox_to_anchor=(0.642, 0.080),
                    ncol=4,
                    frameon=False,
                    columnspacing=0.95,
                    handletextpad=0.32,
                    fontsize=6.3,
                )
                fig.text(0.518, 0.030, "Source:", ha="left", va="center", fontsize=6.2, fontweight="bold", color="#334155")
                fig.legend(
                    handles=source_handles,
                    loc="center left",
                    bbox_to_anchor=(0.642, 0.030),
                    ncol=3,
                    frameon=False,
                    columnspacing=0.85,
                    handletextpad=0.32,
                    fontsize=6.3,
                )
            else:
                ax_left.text(0.5, 0.5, "Awaiting Scenario C LLM runs", ha="center", va="center")
                ax_left.set_axis_off()
                ax_right.text(0.5, 0.5, "Awaiting Scenario C token data", ha="center", va="center")
                ax_right.set_axis_off()
            return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
        finally:
            plt.close(fig)


def _short_engine_tag(family: Any) -> str:
    raw = str(family or "").strip().lower()
    mapping = {
        "hnsw": "HNSW",
        "ivf_sq8": "SQ8",
        "ivf_pq": "PQ",
        "ivf_flat": "IVF",
        "exact": "Exact",
    }
    if raw in mapping:
        return mapping[raw]
    if "trunc" in raw:
        return "TRUNC"
    if "unparsed" in raw:
        return "PARSE"
    return raw[:5].upper() if raw else "?"


def _resolve_exemplar_traces(
    exemplar_paths: Sequence[Path | str] | None,
    loaded_traces: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if exemplar_paths:
        for raw_p in exemplar_paths:
            p = Path(raw_p)
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    rec = dict(data)
                    rec["_source_file"] = p.name
                    records.append(rec)
            except Exception:
                continue
        return records

    # Fallback: pick up to 1 Scenario C V2 trace per model tier from loaded_traces
    by_model: dict[str, list[dict[str, Any]]] = {}
    for t in loaded_traces:
        if not isinstance(t, dict):
            continue
        if str(t.get("scenario_id") or "").upper() != "C":
            continue
        if _normalize_mode_safe(t.get("mode")) != "V2":
            continue
        excl, _ = is_excluded_run(t)
        if excl:
            continue
        by_model.setdefault(str(t.get("model") or "unknown"), []).append(t)
    for model in sorted(by_model.keys(), key=_model_sort_key):
        cands = sorted(
            by_model[model],
            key=lambda x: (str(x.get("_source_file") or ""), str(x.get("seed") or "")),
        )
        records.append(cands[0])
    return records[:4]


def _render_fig4(
    aggregation: dict[str, Any],
    exemplar_traces: Sequence[dict[str, Any]],
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    """Fig 4: Scenario C 4-tier dumbbell gain (V1_rs5 vs V2) + V2 trajectories.

    Note: Panel (a) intentionally avoids claiming a monotone "scaling law"
    because vendors, architectures, decoding regimes, and n=6 Wilson CIs differ.
    """
    ladder = list(aggregation.get("scenario_c_ladder", []))
    scenario_c = SCENARIOS.get("C", {})
    m_limit_c = float(scenario_c.get("m_limit", 70.0))

    with plt.rc_context(_PUB_RC):
        fig, (ax_left, ax_right) = plt.subplots(
            1,
            2,
            figsize=(FIG_W_FULL, 3.35),
            gridspec_kw={"width_ratios": [1.0, 1.18]},
        )
        try:
            # --- Panel (a): Dumbbell V1_rs5 vs V2 ---
            if ladder:
                y_arr = np.arange(len(ladder), dtype=np.float64)
                for idx, entry in enumerate(ladder):
                    r1 = _finite_or_none(entry.get("v1_rs5_rate"))
                    r2 = _finite_or_none(entry.get("v2_rate"))
                    l1 = _finite_or_none(entry.get("v1_rs5_ci95_low"))
                    h1 = _finite_or_none(entry.get("v1_rs5_ci95_high"))
                    l2 = _finite_or_none(entry.get("v2_ci95_low"))
                    h2 = _finite_or_none(entry.get("v2_ci95_high"))
                    dk = entry.get("delta_k")

                    y1 = idx - 0.14
                    y2 = idx + 0.14
                    if r1 is not None and r2 is not None:
                        seg_c = "#009E73" if (dk is not None and dk >= 0) else "#D55E00"
                        ax_left.plot(
                            [r1, r2],
                            [y1, y2],
                            color=seg_c,
                            linewidth=1.5,
                            alpha=0.88,
                            zorder=2,
                        )
                    if r1 is not None:
                        xerr1 = (
                            [[max(0.0, r1 - l1)], [max(0.0, h1 - r1)]]
                            if (l1 is not None and h1 is not None)
                            else None
                        )
                        ax_left.errorbar(
                            [r1],
                            [y1],
                            xerr=xerr1,
                            fmt="o",
                            color="#64748b",
                            markerfacecolor="white",
                            markeredgecolor="#334155",
                            markeredgewidth=1.0,
                            ecolor="#94a3b8",
                            elinewidth=0.9,
                            capsize=2.2,
                            markersize=5.2,
                            zorder=4,
                        )
                    if r2 is not None:
                        xerr2 = (
                            [[max(0.0, r2 - l2)], [max(0.0, h2 - r2)]]
                            if (l2 is not None and h2 is not None)
                            else None
                        )
                        ax_left.errorbar(
                            [r2],
                            [y2],
                            xerr=xerr2,
                            fmt="D",
                            color="#0072B2",
                            markerfacecolor="#0072B2",
                            markeredgecolor="#111827",
                            markeredgewidth=0.5,
                            ecolor="#0072B2",
                            elinewidth=0.9,
                            capsize=2.2,
                            markersize=5.2,
                            zorder=5,
                        )

                    # Right-margin delta badge
                    delta_str = entry.get("delta_str", "n/a")
                    badge_c = "#065F46" if (dk is not None and dk > 0) else ("#9A3412" if (dk is not None and dk < 0) else "#475569")
                    ax_left.text(
                        1.175,
                        idx,
                        delta_str,
                        ha="center",
                        va="center",
                        fontsize=7.0,
                        fontweight="bold",
                        color=badge_c,
                        zorder=6,
                    )

                ax_left.text(
                    1.175,
                    len(ladder) - 0.34,
                    "Δ(V2−V1_rs5)",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    color="#475569",
                    fontweight="bold",
                )
                y_tick_labels = []
                for entry in ladder:
                    lbl = entry["tier_label"]
                    if entry["model"] == "deepseek-flash":
                        lbl = lbl.replace("deepseek-flash", "deepseek-flash*")
                    elif entry["model"] == "kimi-k3.1-pro":
                        lbl = lbl.replace("kimi-k3.1-pro", "kimi-k3.1-pro†")
                    y_tick_labels.append(lbl)
                ax_left.set_yticks(y_arr)
                ax_left.set_yticklabels(y_tick_labels, fontsize=6.6)
                ax_left.set_xlim(-0.08, 1.35)
                ax_left.set_ylim(-0.55, len(ladder) - 0.14)
                ax_left.set_xticks([0.0, 2 / 6, 4 / 6, 1.0])
                ax_left.set_xticklabels(["0/6", "2/6", "4/6", "6/6"], fontsize=6.9)
                ax_left.axvline(0.0, color="#e2e8f0", linewidth=0.6, zorder=0)
                ax_left.axvline(1.0, color="#e2e8f0", linewidth=0.6, zorder=0)
                ax_left.set_xlabel("Success Rate (best-so-far, Wilson 95% CI)")
                ax_left.set_title("(a) V2 vs V1_rs5 (Scene C, n=6/arm)", loc="left", pad=5)
                ax_left.grid(True, axis="x", linestyle=":", alpha=0.4, linewidth=0.6)
            else:
                ax_left.text(0.5, 0.5, "No V1_rs5 / V2 Scenario C data", ha="center", va="center")
                ax_left.set_axis_off()

            # --- Panel (b): Exemplar round-by-round trajectories (collision-free) ---
            if exemplar_traces:
                non_eval_y = 133.5
                ax_right.axhspan(53.0, m_limit_c, color="#009E73", alpha=0.07, zorder=0)
                ax_right.axhline(m_limit_c, color="#D55E00", linestyle="--", linewidth=1.0, zorder=1)
                ax_right.axhline(126.0, color="#94a3b8", linestyle=":", linewidth=0.8, zorder=1)
                # Keep M_limit label on empty left side away from R5 markers
                ax_right.text(
                    0.82,
                    m_limit_c - 1.5,
                    f"M ≤ {m_limit_c:.0f} MB",
                    fontsize=6.5,
                    color="#9A3412",
                    ha="left",
                    va="top",
                    bbox={"facecolor": "#f0fdf4", "alpha": 0.90, "edgecolor": "none", "pad": 0.7},
                    zorder=8,
                )
                ax_right.text(
                    0.82,
                    140.5,
                    "Trunc. / Parse Err (no mem)",
                    fontsize=6.3,
                    color="#475569",
                    ha="left",
                    va="bottom",
                    style="italic",
                )

                # Pre-collect all points to stagger coincident (round, y) pairs
                shown_traces = list(exemplar_traces[:4])
                parsed_trajs: list[list[dict[str, Any]]] = []
                max_round_seen = 5
                for t_idx, trace in enumerate(shown_traces):
                    rounds = _rounds_of(trace)
                    pts = []
                    for r_pos, r in enumerate(rounds):
                        rn = _round_number(r, r_pos + 1)
                        max_round_seen = max(max_round_seen, rn)
                        m_dict = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
                        mem = _finite_or_none(m_dict.get("serving_peak_wset_mb"))
                        pts.append(
                            {
                                "t_idx": t_idx,
                                "r_pos": r_pos,
                                "n_rounds": len(rounds),
                                "rn": float(rn),
                                "x": float(rn),
                                "y": float(non_eval_y if mem is None else mem),
                                "is_non_eval": mem is None,
                                "bucket": str(r.get("bucket") or ""),
                                "family": str(r.get("strategy_family") or ""),
                            }
                        )
                    parsed_trajs.append(pts)

                # Algorithmic horizontal stagger for overlapping points within same round
                all_pts = [p for traj in parsed_trajs for p in traj]
                for rn_val in sorted({p["rn"] for p in all_pts}):
                    same_r = sorted([p for p in all_pts if p["rn"] == rn_val], key=lambda p: (p["y"], p["t_idx"]))
                    used: list[list[dict[str, Any]]] = []
                    for p in same_r:
                        placed = False
                        for grp in used:
                            if abs(p["y"] - grp[0]["y"]) <= 3.2:
                                grp.append(p)
                                placed = True
                                break
                        if not placed:
                            used.append([p])
                    for grp in used:
                        if len(grp) > 1:
                            offsets = np.linspace(-0.085, 0.085, len(grp))
                            for gp, dx in zip(grp, offsets):
                                gp["x"] = gp["rn"] + float(dx)

                # Draw trajectory lines first (under markers)
                for t_idx, trace in enumerate(shown_traces):
                    color = _model_meta(str(trace.get("model") or "unknown"))["color"]
                    pts = parsed_trajs[t_idx]
                    if len(pts) >= 2:
                        ax_right.plot(
                            [p["x"] for p in pts],
                            [p["y"] for p in pts],
                            color=color,
                            linewidth=1.25,
                            alpha=0.88,
                            linestyle="-",
                            zorder=3,
                        )

                # Draw markers
                for t_idx, trace in enumerate(shown_traces):
                    color = _model_meta(str(trace.get("model") or "unknown"))["color"]
                    for p in parsed_trajs[t_idx]:
                        bkt = p["bucket"]
                        if bkt == "SUCCESS":
                            ax_right.scatter(
                                [p["x"]], [p["y"]], marker="*", s=98, c=color,
                                edgecolors="#111827", linewidths=0.55, zorder=7,
                            )
                        elif bkt == "SYNTAX_OR_API_ERROR" or p["is_non_eval"]:
                            ax_right.scatter(
                                [p["x"]], [p["y"]], marker="X", s=46, c=color,
                                edgecolors="#111827", linewidths=0.5, zorder=7,
                            )
                        elif bkt == "RECALL_BELOW_TARGET":
                            ax_right.scatter(
                                [p["x"]], [p["y"]], marker="s", s=34, c="white",
                                edgecolors=color, linewidths=1.35, zorder=6,
                            )
                        else:
                            ax_right.scatter(
                                [p["x"]], [p["y"]], marker="o", s=33, c=color,
                                edgecolors="#111827", linewidths=0.45, zorder=6,
                            )

                # Deduplicated, haloed engine annotations (one tag per round/cluster/engine)
                labeled_clusters: list[tuple[float, float, str]] = []
                for t_idx, trace in enumerate(shown_traces):
                    pts = parsed_trajs[t_idx]
                    for p in pts:
                        prev_fam = pts[p["r_pos"] - 1]["family"] if p["r_pos"] > 0 else None
                        should_label = (
                            p["r_pos"] == 0
                            or p["r_pos"] == p["n_rounds"] - 1
                            or p["family"] != prev_fam
                            or p["bucket"] == "SUCCESS"
                        )
                        if not should_label:
                            continue
                        tag = _short_engine_tag(p["family"])
                        if tag in ("TRUNC", "PARSE"):
                            continue
                        if any(
                            abs(p["rn"] - lr) < 0.01 and abs(p["y"] - ly) <= 4.0 and tag == lt
                            for lr, ly, lt in labeled_clusters
                        ):
                            continue
                        labeled_clusters.append((p["rn"], p["y"], tag))
                        # Smart placement avoiding neighboring points in same round
                        peers_above = any(
                            abs(q["rn"] - p["rn"]) < 0.01 and 1.0 < (q["y"] - p["y"]) <= 12.0
                            for q in all_pts
                        )
                        peers_below = any(
                            abs(q["rn"] - p["rn"]) < 0.01 and 1.0 < (p["y"] - q["y"]) <= 12.0
                            for q in all_pts
                        )
                        if p["y"] < m_limit_c:
                            dx_pt, dy_pt, ha_s, va_s = 0, -9.0, "center", "top"
                        elif tag == "HNSW" and peers_above:
                            dx_pt, dy_pt, ha_s, va_s = 0, -9.0, "center", "top"
                        elif tag == "PQ" and p["y"] >= 115.0:
                            dx_pt, dy_pt, ha_s, va_s = 0, -9.0, "center", "top"
                        elif tag == "IVF" and peers_below:
                            dx_pt, dy_pt, ha_s, va_s = 0, 7.0, "center", "bottom"
                        elif tag == "PQ" and (peers_above or peers_below):
                            dx_pt, dy_pt, ha_s, va_s = (8.0, 0.0, "left", "center") if p["y"] < 90 else (-8.0, 0.0, "right", "center")
                        else:
                            dx_pt, dy_pt, ha_s, va_s = 0, 7.5, "center", "bottom"
                        ax_right.annotate(
                            tag,
                            (p["x"], p["y"]),
                            xytext=(dx_pt, dy_pt),
                            textcoords="offset points",
                            ha=ha_s,
                            va=va_s,
                            fontsize=6.1,
                            fontweight="bold",
                            color="#0f172a",
                            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 0.7},
                            zorder=9,
                        )

                # Categorical y-axis break marks between 120 MB and Err track
                d_brk = 0.018
                ax_right.plot(
                    [-d_brk, d_brk], [0.768 - d_brk, 0.768 + d_brk],
                    transform=ax_right.transAxes, color="#334155", clip_on=False, lw=1.0, zorder=10,
                )
                ax_right.plot(
                    [-d_brk, d_brk], [0.790 - d_brk, 0.790 + d_brk],
                    transform=ax_right.transAxes, color="#334155", clip_on=False, lw=1.0, zorder=10,
                )
                ax_right.set_xticks(list(range(1, max_round_seen + 1)))
                ax_right.set_xlim(0.72, max_round_seen + 0.32)
                ax_right.set_ylim(53.0, 147.0)
                ax_right.set_yticks([60, 70, 80, 90, 100, 110, 120, non_eval_y])
                ax_right.set_yticklabels(["60", "70", "80", "90", "100", "110", "120", "Err*"], fontsize=6.8)
                ax_right.set_xlabel("V2 Iteration Round")
                ax_right.set_ylabel("Serving Peak Memory (MB)")
                ax_right.set_title("(b) Exemplar V2 Trajectories (Scene C)", loc="left", pad=5)
                ax_right.grid(True, axis="y", linestyle=":", alpha=0.35, linewidth=0.6)
            else:
                ax_right.text(0.5, 0.5, "Awaiting exemplar traces", ha="center", va="center")
                ax_right.set_axis_off()

            # Legends cleanly below figure
            left_handles = [
                Line2D(
                    [0], [0], marker="o", color="#94a3b8", markerfacecolor="white",
                    markeredgecolor="#334155", markeredgewidth=1.0, markersize=5.0,
                    lw=0.9, label="V1_rs5 (95% CI)",
                ),
                Line2D(
                    [0], [0], marker="D", color="#0072B2", markerfacecolor="#0072B2",
                    markeredgecolor="#111827", markeredgewidth=0.5, markersize=5.0,
                    lw=0.9, label="V2 (95% CI)",
                ),
                Line2D([0], [0], color="#009E73", lw=1.6, label="Gain (V2>V1_rs5)"),
                Line2D([0], [0], color="#D55E00", lw=1.6, label="Drop (V2<V1_rs5)"),
            ]
            right_model_handles = []
            for tr in exemplar_traces[:4]:
                m = str(tr.get("model") or "unknown")
                meta = _model_meta(m)
                cg_s = "free" if tr.get("codegen_mode") == "free" else "tmpl"
                right_model_handles.append(
                    Line2D(
                        [0], [0], color=meta["color"], lw=1.4,
                        label=f"{meta['tiny_label']} ({cg_s}, s{tr.get('seed')})",
                    )
                )
            event_handles = [
                Line2D([0], [0], marker="*", color="none", markerfacecolor="#475569", markeredgecolor="#111827", markersize=7.5, label="SUCCESS"),
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markeredgecolor="#111827", markersize=4.8, label="MEM>70"),
                Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor="#475569", markeredgewidth=1.2, markersize=4.8, label="R<0.85"),
                Line2D([0], [0], marker="X", color="none", markerfacecolor="#475569", markeredgecolor="#111827", markersize=5.2, label="Trunc/Err"),
            ]

            fig.subplots_adjust(left=0.17, right=0.99, top=0.90, bottom=0.28, wspace=0.33)
            fig.legend(
                handles=left_handles,
                loc="lower center",
                bbox_to_anchor=(0.24, 0.085),
                ncol=2,
                frameon=False,
                columnspacing=0.8,
                handletextpad=0.35,
                fontsize=6.4,
            )
            if right_model_handles:
                fig.legend(
                    handles=right_model_handles,
                    loc="lower center",
                    bbox_to_anchor=(0.72, 0.085),
                    ncol=2,
                    frameon=False,
                    columnspacing=0.8,
                    handletextpad=0.35,
                    fontsize=6.4,
                )
            fig.legend(
                handles=event_handles,
                loc="lower center",
                bbox_to_anchor=(0.72, 0.012),
                ncol=4,
                frameon=False,
                columnspacing=0.75,
                handletextpad=0.25,
                fontsize=6.3,
            )
            fig.text(
                0.24,
                0.010,
                "All 95% CIs overlap; exploratory (n=6/arm).\n*T differs (0.7 vs 0.0) · †server-fixed · Not a scaling law.",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color="#475569",
                style="italic",
                linespacing=1.25,
            )
            return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
        finally:
            plt.close(fig)


def export_report_bundle(
    *,
    runs_dir: Path | str | None = None,
    runs_dirs: Sequence[Path | str | tuple[str, Path | str]] | None = None,
    traces: Sequence[dict[str, Any]] | None = None,
    exemplar_traces: Sequence[Path | str] | None = None,
    pilot_traces: Sequence[Path | str] | None = None,
    baselines_dir: Path | str = REPO_ROOT / "outputs" / "baselines",
    out_figures_dir: Path | str = REPO_ROOT / "outputs" / "figures" / "report",
    out_reports_dir: Path | str = REPO_ROOT / "outputs" / "reports",
    dpi: int = 300,
) -> dict[str, Any]:
    """Export the 4-figure / 3-table bundle, supplementary CSVs, and summary JSON."""
    if runs_dir is not None and runs_dirs is not None:
        raise ValueError("Pass either runs_dir or runs_dirs, not both.")

    warnings: list[str] = []
    loaded_batches: list[str] = []
    using_default_batches = False
    if traces is not None:
        trace_records = list(traces)
        invalid_files: list[dict[str, Any]] = []
    elif runs_dirs is not None:
        trace_records, invalid_files, loaded_batches = load_run_batches(runs_dirs)
    elif runs_dir is not None:
        single = Path(runs_dir)
        trace_records, invalid_files = load_run_traces(single)
        if single.is_dir():
            loaded_batches = [single.name]
    else:
        using_default_batches = True
        default_dirs: list[tuple[str, Path]] = []
        for bname in DEFAULT_RUN_BATCHES:
            bpath = REPO_ROOT / "outputs" / "runs" / bname
            if bpath.is_dir():
                default_dirs.append((bname, bpath))
            else:
                warnings.append(f"Default batch directory not found: {bname}")
        trace_records, invalid_files, loaded_batches = load_run_batches(default_dirs)

    aggregation = aggregate_experiment_runs(
        trace_records, invalid_files=invalid_files
    )
    has_llm_runs = bool(aggregation["has_llm_runs"])

    baselines_path = Path(baselines_dir)
    out_figures = Path(out_figures_dir)
    out_reports = Path(out_reports_dir)
    supp_dir = out_reports / "supplementary"
    out_figures.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)
    supp_dir.mkdir(parents=True, exist_ok=True)

    pareto_3k = _load_baseline_json(
        baselines_path / "pareto_3k.json", warnings, "pareto_3k"
    )
    pareto_30k = _load_baseline_json(
        baselines_path / "pareto_30k.json", warnings, "pareto_30k"
    )
    non_llm = _load_baseline_json(
        baselines_path / "non_llm_baselines.json", warnings, "non_llm_baselines"
    )
    non_llm_loaded = non_llm is not None

    # Resolve pilot non-reasoning rows (Table 3 footnote only; excluded from denominators)
    if pilot_traces is not None:
        pilot_rows = _load_pilot_rows(pilot_traces)
    elif using_default_batches:
        default_pilot_paths = [
            REPO_ROOT / "outputs" / "runs" / rel for rel in DEFAULT_PILOT_TRACES
        ]
        pilot_rows = _load_pilot_rows(default_pilot_paths)
    else:
        pilot_rows = []

    # Resolve exemplar V2 trajectories for Fig 4b
    if exemplar_traces is not None:
        exemplar_records = _resolve_exemplar_traces(exemplar_traces, trace_records)
    elif using_default_batches:
        default_ex_paths = [
            REPO_ROOT / "outputs" / "runs" / rel for rel in DEFAULT_EXEMPLAR_TRACES
        ]
        existing_ex = [p for p in default_ex_paths if p.is_file()]
        exemplar_records = _resolve_exemplar_traces(
            existing_ex if existing_ex else None, trace_records
        )
    else:
        exemplar_records = _resolve_exemplar_traces(None, trace_records)

    table1_md = out_reports / "table1_channel2_bm25.md"
    table1_csv = out_reports / "table1_channel2_bm25.csv"
    table2_ablation_md = out_reports / "table2_ablation_and_economics.md"
    table2_ablation_csv = out_reports / "table2_ablation_and_economics.csv"
    table2_failure_md = out_reports / "table2_failure_buckets.md"
    table2_failure_csv = out_reports / "table2_failure_buckets.csv"
    table3_md = out_reports / "table3_scenario_c_frontier.md"
    table3_csv = out_reports / "table3_scenario_c_frontier.csv"
    summary_path = out_reports / "summary.json"

    fig1_png = out_figures / "fig1_pareto_frontiers.png"
    fig2_png = out_figures / "fig2_ablation_pass_rates.png"
    fig3_png = out_figures / "fig3_failure_buckets_and_cost.png"
    fig4_png = out_figures / "fig4_frontier_ladder_and_trajectories.png"

    table1_md_text, table1_csv_text = _build_table1(pareto_3k, pareto_30k)
    _atomic_write_text(table1_md, table1_md_text)
    _atomic_write_text(table1_csv, table1_csv_text)

    table2_md_text, table2_csv_text = _build_table2_ablation(aggregation, non_llm)
    _atomic_write_text(table2_ablation_md, table2_md_text)
    _atomic_write_text(table2_ablation_csv, table2_csv_text)

    failure_md_text, failure_csv_text = _build_table2_failure_buckets(aggregation)
    _atomic_write_text(table2_failure_md, failure_md_text)
    _atomic_write_text(table2_failure_csv, failure_csv_text)

    table3_md_text, table3_csv_text = _build_table3_scenario_c_frontier(
        aggregation, pilot_rows=pilot_rows
    )
    _atomic_write_text(table3_md, table3_md_text)
    _atomic_write_text(table3_csv, table3_csv_text)

    supp_artifacts = _export_supplementary_csvs(aggregation, non_llm, supp_dir)

    fig1_png_path, fig1_pdf_path = _render_fig1(
        pareto_3k, pareto_30k, fig1_png, int(dpi)
    )
    fig2_png_path, fig2_pdf_path = _render_fig2(
        aggregation, non_llm, fig2_png, int(dpi)
    )
    fig3_png_path, fig3_pdf_path = _render_fig3(
        aggregation, non_llm, fig3_png, int(dpi)
    )
    fig4_png_path, fig4_pdf_path = _render_fig4(
        aggregation, exemplar_records, fig4_png, int(dpi)
    )

    artifacts = {
        "summary_json": _rel_path(summary_path),
        "table1_channel2_bm25_md": _rel_path(table1_md),
        "table1_channel2_bm25_csv": _rel_path(table1_csv),
        "table2_ablation_and_economics_md": _rel_path(table2_ablation_md),
        "table2_ablation_and_economics_csv": _rel_path(table2_ablation_csv),
        "table2_failure_buckets_md": _rel_path(table2_failure_md),
        "table2_failure_buckets_csv": _rel_path(table2_failure_csv),
        "table3_scenario_c_frontier_md": _rel_path(table3_md),
        "table3_scenario_c_frontier_csv": _rel_path(table3_csv),
        "fig1_pareto_frontiers_png": _rel_path(fig1_png_path),
        "fig1_pareto_frontiers_pdf": _rel_path(fig1_pdf_path) if fig1_pdf_path else None,
        "fig2_ablation_pass_rates_png": _rel_path(fig2_png_path),
        "fig2_ablation_pass_rates_pdf": _rel_path(fig2_pdf_path) if fig2_pdf_path else None,
        "fig3_failure_buckets_and_cost_png": _rel_path(fig3_png_path),
        "fig3_failure_buckets_and_cost_pdf": _rel_path(fig3_pdf_path) if fig3_pdf_path else None,
        "fig4_frontier_ladder_and_trajectories_png": _rel_path(fig4_png_path),
        "fig4_frontier_ladder_and_trajectories_pdf": _rel_path(fig4_pdf_path) if fig4_pdf_path else None,
    }
    artifacts.update(supp_artifacts)
    warnings_safe = [sanitize_trace_text(w) for w in warnings]
    exemplar_names = [str(t.get("_source_file") or "") for t in exemplar_records]

    summary_payload = {
        "schema_version": SCHEMA_VERSION,
        "source_batches_loaded": loaded_batches,
        "exemplar_traces_used": exemplar_names,
        "pilot_rows_count": len(pilot_rows),
        "aggregation": aggregation,
        "non_llm_baselines_loaded": bool(non_llm_loaded),
        "has_llm_runs": has_llm_runs,
        "warnings": warnings_safe,
        "artifacts": artifacts,
    }
    _atomic_write_json(summary_path, summary_payload)

    return {
        "schema_version": SCHEMA_VERSION,
        "source_batches_loaded": loaded_batches,
        "exemplar_traces_used": exemplar_names,
        "summary_json": _rel_path(summary_path),
        "summary": _to_json_safe(summary_payload),
        "aggregation": aggregation,
        "non_llm_baselines_loaded": bool(non_llm_loaded),
        "has_llm_runs": has_llm_runs,
        "warnings": warnings_safe,
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Export the publication-grade 4-figure / 3-table retrieval report bundle."
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Single directory containing run trace JSON files (mutually exclusive with --runs-dirs).",
    )
    parser.add_argument(
        "--runs-dirs",
        nargs="+",
        default=None,
        help=(
            "Explicit allow-list of batch directories "
            "(default when omitted: outputs/runs/exp_v1 outputs/runs/exp_v1_frontier_scenC)."
        ),
    )
    parser.add_argument(
        "--exemplar-traces",
        nargs="+",
        default=None,
        help="Optional list of 3-4 Scenario C V2 trace JSON paths for Fig. 4b.",
    )
    parser.add_argument(
        "--pilot-traces",
        nargs="+",
        default=None,
        help="Optional list of non-reasoning pilot trace JSON paths for Table 3 footnote rows.",
    )
    parser.add_argument(
        "--baselines-dir",
        default=None,
        help="Directory containing baseline JSON files (default: outputs/baselines).",
    )
    parser.add_argument(
        "--out-figures-dir",
        default=None,
        help="Directory for report figures (default: outputs/figures/report).",
    )
    parser.add_argument(
        "--out-reports-dir",
        default=None,
        help="Directory for report tables and summary JSON (default: outputs/reports).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI (default: 300).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    baselines_dir = (
        Path(args.baselines_dir)
        if args.baselines_dir is not None
        else REPO_ROOT / "outputs" / "baselines"
    )
    out_figures_dir = (
        Path(args.out_figures_dir)
        if args.out_figures_dir is not None
        else REPO_ROOT / "outputs" / "figures" / "report"
    )
    out_reports_dir = (
        Path(args.out_reports_dir)
        if args.out_reports_dir is not None
        else REPO_ROOT / "outputs" / "reports"
    )
    runs_dir = Path(args.runs_dir) if args.runs_dir is not None else None
    runs_dirs = [Path(d) for d in args.runs_dirs] if args.runs_dirs else None
    exemplar_traces = (
        [Path(p) for p in args.exemplar_traces] if args.exemplar_traces else None
    )
    pilot_traces = (
        [Path(p) for p in args.pilot_traces] if args.pilot_traces else None
    )

    bundle = export_report_bundle(
        runs_dir=runs_dir,
        runs_dirs=runs_dirs,
        exemplar_traces=exemplar_traces,
        pilot_traces=pilot_traces,
        baselines_dir=baselines_dir,
        out_figures_dir=out_figures_dir,
        out_reports_dir=out_reports_dir,
        dpi=args.dpi,
    )
    exclusion = bundle["aggregation"]["exclusion_counts"]
    print(
        "Report bundle exported: "
        f"batches={bundle['source_batches_loaded']}, "
        f"valid_runs={exclusion['valid_runs']}, "
        f"excluded_total={exclusion['excluded_total']}, "
        f"has_llm_runs={bundle['has_llm_runs']}, "
        f"non_llm_baselines_loaded={bundle['non_llm_baselines_loaded']}, "
        f"warnings={len(bundle['warnings'])}, "
        f"artifacts={len(bundle['artifacts'])}"
    )
    return 0


__all__ = [
    "SCHEMA_VERSION",
    "EXCLUDED_TERMINAL_STATUSES",
    "FAILURE_ONLY_BUCKETS",
    "OUTCOME_BUCKETS",
    "OUTCOME_ORDER_STACKED",
    "MODEL_TIERS",
    "DEFAULT_RUN_BATCHES",
    "DEFAULT_PILOT_TRACES",
    "DEFAULT_EXEMPLAR_TRACES",
    "FIG_W_FULL",
    "Z_95",
    "wilson_ci",
    "pass_at_k",
    "pass_pow_k",
    "is_excluded_run",
    "redact_sender",
    "truncate_text",
    "render_topk_table_markdown",
    "plot_timeline_distribution",
    "plot_pca_scatter",
    "load_run_traces",
    "load_run_batches",
    "aggregate_experiment_runs",
    "export_report_bundle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
