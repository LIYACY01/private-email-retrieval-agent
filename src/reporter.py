"""Reporting, aggregation, and visualization utilities for the retrieval agent.

This module implements:
  - Wilson confidence intervals and unbiased ``pass@k`` / ``pass^k`` estimators.
  - Privacy-safe single-query Top-K Markdown tables plus timeline and PCA plots.
  - Batch trace loading and strict per-cell aggregation that excludes
    ``INFRA_ERROR`` / ``CONFIG_ERROR`` / invalid traces from all capability
    denominators while accounting for their token usage separately.
  - Export of the core 3-figure / 2-table report bundle with sanitized,
    relative-path-only artifacts.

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
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent_loop import normalize_mode, sanitize_trace_text  # noqa: E402
from src.baselines import FAILURE_BUCKETS, SCENARIOS  # noqa: E402

SCHEMA_VERSION = "1.0"
EXCLUDED_TERMINAL_STATUSES: tuple[str, ...] = ("INFRA_ERROR", "CONFIG_ERROR")
FAILURE_ONLY_BUCKETS: tuple[str, ...] = (
    "SYNTAX_OR_API_ERROR",
    "MEMORY_EXCEEDED",
    "RECALL_BELOW_TARGET",
    "SUBOPTIMAL_PARAMS",
)
OUTCOME_BUCKETS: tuple[str, ...] = FAILURE_BUCKETS
Z_95: float = 1.959963984540054

ENGINE_STYLE: dict[str, dict[str, Any]] = {
    "exact": {"label": "Exact Flat", "color": "#1f2937", "marker": "D", "zorder": 5},
    "hnsw": {"label": "HNSW", "color": "#2563eb", "marker": "o", "zorder": 4},
    "ivf_flat": {"label": "IVF-Flat", "color": "#d97706", "marker": "s", "zorder": 3},
    "ivf_pq": {"label": "IVF-PQ", "color": "#dc2626", "marker": "^", "zorder": 4},
    "ivf_sq8": {"label": "IVF-SQ8", "color": "#059669", "marker": "P", "zorder": 5},
}

OUTCOME_COLORS: dict[str, str] = {
    "SYNTAX_OR_API_ERROR": "#991b1b",
    "MEMORY_EXCEEDED": "#dc2626",
    "RECALL_BELOW_TARGET": "#f59e0b",
    "SUBOPTIMAL_PARAMS": "#3b82f6",
    "SUCCESS": "#059669",
}

_BASELINE_ORDER = ("V_const", "V_rand5", "V_rule")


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
    fig.savefig(png_path, dpi=int(dpi), bbox_inches="tight")
    pdf_path: Path | None = None
    if also_pdf:
        pdf_path = png_path.with_suffix(".pdf")
        fig.savefig(pdf_path, dpi=int(dpi), bbox_inches="tight")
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load run trace JSON files from a directory in deterministic order."""
    directory = Path(runs_dir)
    if not directory.is_dir():
        return [], []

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
            invalid.append({"file": path.name, "reason": "invalid_json"})
            continue
        if not isinstance(data, dict):
            invalid.append({"file": path.name, "reason": "not_dict"})
            continue
        record = dict(data)
        record["_source_file"] = path.name
        loaded.append(record)
    return loaded, invalid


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
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "total_llm_latency_s": float(latency) if _is_finite_number(latency) else None,
        "total_infra_retries": int(retries) if _is_finite_number(retries) else 0,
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

    return {
        "seed": trace.get("seed"),
        "created_at_utc": trace.get("created_at_utc"),
        "source_file": trace.get("_source_file"),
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
        }

        cells.append(
            {
                "scenario_id": scenario_id,
                "model": model,
                "mode": mode,
                "codegen_mode": codegen_mode,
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

    # Macro averages of V2 - V1_resample5 over available scenarios
    macro_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in v2_comparisons:
        if not entry["available"]:
            continue
        macro_groups.setdefault((entry["model"], entry["codegen_mode"]), []).append(entry)

    v2_macro: list[dict[str, Any]] = []
    for model, codegen_mode in sorted(macro_groups.keys()):
        entries = macro_groups[(model, codegen_mode)]
        scenarios_included = sorted({e["scenario_id"] for e in entries})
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
    for model, mode, codegen_mode in sorted(model_groups.keys()):
        group_cells = model_groups[(model, mode, codegen_mode)]
        scenarios_included = sorted({c["scenario_id"] for c in group_cells})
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
        model_macro_summary.append(
            {
                "model": model,
                "mode": mode,
                "codegen_mode": codegen_mode,
                "aggregation": "unweighted_scenario_mean",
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
        "exclusion_counts": exclusion_counts,
        "duplicate_seed_warnings": duplicate_seed_warnings,
        "excluded_error_tokens": excluded_error_tokens,
        "invalid_files": invalid_files_safe,
        "cells": cells,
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


def _build_table2_ablation(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
) -> tuple[str, str]:
    headers = [
        "Kind",
        "Scenario",
        "Dataset",
        "Model",
        "Mode",
        "CodegenMode",
        "Method",
        "NValid",
        "Bucket",
        "SuccessCount",
        "PassAt1",
        "PassAt3",
        "PassPow3",
        "FinalLastPassAt1",
        "BestFQPSMedian",
        "BestFQPSNormMedian",
        "MeanBestFQPS",
        "MeanBestFQPSNorm",
        "MeanTotalTokens",
        "MeanReasoningTokens",
        "RegressionRate",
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
                scenario_meta = scenario_entry.get("scenario")
                dataset = (
                    str(scenario_meta.get("dataset") or "")
                    if isinstance(scenario_meta, dict)
                    else ""
                )
                for method_key in _BASELINE_ORDER:
                    method_data = scenario_entry.get(method_key)
                    if not isinstance(method_data, dict):
                        continue
                    disclosure = _baseline_disclosure(non_llm, method_key, method_data)
                    if method_key == "V_rand5":
                        failure_counts = method_data.get("failure_bucket_counts")
                        n_trials = method_data.get("n_trials")
                        success_count = None
                        if isinstance(failure_counts, dict) and _is_finite_number(
                            failure_counts.get("SUCCESS")
                        ):
                            success_count = int(float(failure_counts["SUCCESS"]))
                        success_count_str = (
                            f"{success_count}/{int(float(n_trials))}"
                            if success_count is not None
                            and _is_finite_number(n_trials)
                            else None
                        )
                        pass_at_1 = _finite_or_none(method_data.get("expected_success_rate"))
                        if pass_at_1 is None and success_count is not None and _is_finite_number(n_trials) and float(n_trials) > 0:
                            pass_at_1 = float(success_count / float(n_trials))
                        rows.append(
                            {
                                "Kind": "non_llm",
                                "Scenario": scenario_id,
                                "Dataset": dataset,
                                "Model": "none",
                                "Mode": "V_rand5",
                                "CodegenMode": "none",
                                "Method": "V_rand5",
                                "NValid": int(float(n_trials)) if _is_finite_number(n_trials) else None,
                                "Bucket": "n/a (Monte Carlo)",
                                "SuccessCount": success_count_str,
                                "PassAt1": pass_at_1,
                                "PassAt3": None,
                                "PassPow3": None,
                                "FinalLastPassAt1": None,
                                "BestFQPSMedian": _finite_or_none(
                                    method_data.get("median_best_feasible_qps")
                                ),
                                "BestFQPSNormMedian": None,
                                "MeanBestFQPS": _finite_or_none(
                                    method_data.get("mean_best_feasible_qps")
                                ),
                                "MeanBestFQPSNorm": _finite_or_none(
                                    method_data.get("mean_best_feasible_qps_normalized")
                                ),
                                "MeanTotalTokens": 0,
                                "MeanReasoningTokens": 0,
                                "RegressionRate": None,
                                "Disclosure": disclosure,
                            }
                        )
                        continue

                    if method_key == "V_const":
                        bucket = method_data.get("best_bucket")
                        success = 1 if bucket == "SUCCESS" else 0
                        best_fqps = _finite_or_none(method_data.get("best_feasible_qps"))
                        best_norm = _finite_or_none(
                            method_data.get("best_feasible_qps_normalized")
                        )
                    else:
                        bucket = method_data.get("bucket")
                        success = 1 if bucket == "SUCCESS" else 0
                        best_fqps = _finite_or_none(method_data.get("feasible_qps"))
                        best_norm = _finite_or_none(
                            method_data.get("feasible_qps_normalized")
                        )
                        if best_fqps is None:
                            metrics = method_data.get("metrics")
                            if isinstance(metrics, dict):
                                best_fqps = _finite_or_none(metrics.get("feasible_qps"))
                    rows.append(
                        {
                            "Kind": "non_llm",
                            "Scenario": scenario_id,
                            "Dataset": dataset,
                            "Model": "none",
                            "Mode": method_key,
                            "CodegenMode": "none",
                            "Method": method_key,
                            "NValid": 1,
                            "Bucket": bucket,
                            "SuccessCount": f"{success}/1",
                            "PassAt1": float(success),
                            "PassAt3": None,
                            "PassPow3": None,
                            "FinalLastPassAt1": None,
                            "BestFQPSMedian": best_fqps,
                            "BestFQPSNormMedian": best_norm,
                            "MeanBestFQPS": None,
                            "MeanBestFQPSNorm": None,
                            "MeanTotalTokens": 0,
                            "MeanReasoningTokens": 0,
                            "RegressionRate": None,
                            "Disclosure": disclosure,
                        }
                    )

    has_llm_runs = bool(aggregation.get("has_llm_runs"))
    if has_llm_runs:
        for cell in aggregation.get("cells", []):
            scenario_id = cell.get("scenario_id", "")
            scenario_meta = SCENARIOS.get(str(scenario_id))
            dataset = (
                str(scenario_meta.get("dataset") or "")
                if isinstance(scenario_meta, dict)
                else ""
            )
            tokens = cell.get("tokens", {})
            rows.append(
                {
                    "Kind": "llm",
                    "Scenario": scenario_id,
                    "Dataset": dataset,
                    "Model": cell.get("model"),
                    "Mode": cell.get("mode"),
                    "CodegenMode": cell.get("codegen_mode"),
                    "Method": f"{cell.get('model')}/{cell.get('mode')}/{cell.get('codegen_mode')}",
                    "NValid": cell.get("n_valid"),
                    "Bucket": "best-so-far (see failure table)",
                    "SuccessCount": cell.get("success_count_str"),
                    "PassAt1": cell.get("pass_at_1"),
                    "PassAt3": cell.get("pass_at_3"),
                    "PassPow3": cell.get("pass_pow_3"),
                    "FinalLastPassAt1": cell.get("final_last_pass_at_1"),
                    "BestFQPSMedian": cell.get("best_fqps_median"),
                    "BestFQPSNormMedian": cell.get("best_fqps_norm_median"),
                    "MeanBestFQPS": None,
                    "MeanBestFQPSNorm": None,
                    "MeanTotalTokens": tokens.get("mean_total_tokens"),
                    "MeanReasoningTokens": tokens.get("mean_reasoning_tokens"),
                    "RegressionRate": cell.get("regression_rate"),
                    "Disclosure": (
                        "LLM agent cell; final_best best-so-far delivery. "
                        "INFRA_ERROR / CONFIG_ERROR / invalid traces excluded from denominators."
                    ),
                }
            )

    md_lines = [
        "# Table 2 — Ablation and Economics (Non-LLM Baselines and LLM Cells)",
        "",
        "> Non-LLM baselines are zero-LLM-token reference controls over the frozen "
        "Phase 1 Pareto grid. `V_const` is a constant-policy lookup; `V_rand5` is "
        "offline Monte Carlo random search over the same candidate grid; `V_rule` "
        "is explicitly disclosed as a same-source post-hoc expert heuristic upper "
        "bound, not an independent generalization estimate.",
        "",
    ]
    if not has_llm_runs:
        md_lines.append(
            "> Note: No valid LLM runs present in this bundle; only non-LLM reference "
            "baselines are shown. No LLM rows are fabricated."
        )
        md_lines.append("")
    if not isinstance(non_llm, dict):
        md_lines.append("> Note: Non-LLM baselines file was not available.")
        md_lines.append("")
    if rows:
        md_lines.append(_markdown_table(headers, rows))
    else:
        md_lines.append("No ablation or economics data available.")
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


def _build_table2_failure_buckets(
    aggregation: dict[str, Any],
) -> tuple[str, str]:
    headers = [
        "Scope",
        "Scenario",
        "Model",
        "Mode",
        "CodegenMode",
        "NValid",
        "NFailed",
        "ExcludedInfraError",
        "ExcludedConfigError",
        "ExcludedInvalid",
        "Bucket",
        "Count",
        "OutcomeShare",
        "FailureOnlyShare",
    ]
    rows: list[dict[str, Any]] = []
    exclusion = aggregation.get("exclusion_counts", {})
    cells = aggregation.get("cells", [])

    global_bucket_counts = _initialize_outcome_counts()
    global_valid = 0
    for cell in cells:
        global_valid += int(cell.get("n_valid", 0))
        cell_counts = cell.get("outcome_bucket_counts", {})
        for bucket in OUTCOME_BUCKETS:
            global_bucket_counts[bucket] += int(cell_counts.get(bucket, 0))
    global_success = global_bucket_counts.get("SUCCESS", 0)
    global_failed = global_valid - global_success

    for bucket in OUTCOME_BUCKETS:
        count = int(global_bucket_counts[bucket])
        outcome_share = float(count / global_valid) if global_valid > 0 else 0.0
        failure_share = (
            float(count / global_failed)
            if global_failed > 0 and bucket in FAILURE_ONLY_BUCKETS
            else 0.0
        )
        rows.append(
            {
                "Scope": "GLOBAL",
                "Scenario": "ALL",
                "Model": "ALL",
                "Mode": "ALL",
                "CodegenMode": "ALL",
                "NValid": global_valid,
                "NFailed": global_failed,
                "ExcludedInfraError": exclusion.get("infra_error_runs", 0),
                "ExcludedConfigError": exclusion.get("config_error_runs", 0),
                "ExcludedInvalid": exclusion.get("invalid_trace_records", 0),
                "Bucket": bucket,
                "Count": count,
                "OutcomeShare": outcome_share,
                "FailureOnlyShare": failure_share,
            }
        )

    for cell in cells:
        counts = cell.get("outcome_bucket_counts", {})
        n_valid = int(cell.get("n_valid", 0))
        n_failed = int(cell.get("n_failed", 0))
        for bucket in OUTCOME_BUCKETS:
            count = int(counts.get(bucket, 0))
            outcome_share = float(count / n_valid) if n_valid > 0 else 0.0
            failure_share = (
                float(count / n_failed)
                if n_failed > 0 and bucket in FAILURE_ONLY_BUCKETS
                else 0.0
            )
            rows.append(
                {
                    "Scope": "CELL",
                    "Scenario": cell.get("scenario_id"),
                    "Model": cell.get("model"),
                    "Mode": cell.get("mode"),
                    "CodegenMode": cell.get("codegen_mode"),
                    "NValid": n_valid,
                    "NFailed": n_failed,
                    "ExcludedInfraError": cell.get("excluded_infra_error", 0),
                    "ExcludedConfigError": cell.get("excluded_config_error", 0),
                    "ExcludedInvalid": cell.get("excluded_invalid", 0),
                    "Bucket": bucket,
                    "Count": count,
                    "OutcomeShare": outcome_share,
                    "FailureOnlyShare": failure_share,
                }
            )

    md_lines = [
        "# Table 2b — Failure Buckets and Exclusion Accounting",
        "",
        "> Mutually exclusive outcome buckets are computed over valid runs "
        "(final_best bucket, best-so-far delivery). `SUCCESS` is shown for "
        "completeness; failure-only shares are normalized over `n_failed`. "
        "Excluded runs (`INFRA_ERROR` / `CONFIG_ERROR` / invalid traces / invalid "
        "JSON files) never enter any capability denominator.",
        "",
        f"Excluded from capability denominators: INFRA_ERROR={exclusion.get('infra_error_runs', 0)}, "
        f"CONFIG_ERROR={exclusion.get('config_error_runs', 0)}, "
        f"invalid trace records={exclusion.get('invalid_trace_records', 0)}, "
        f"invalid JSON files={exclusion.get('invalid_json_files', 0)}.",
        "",
        _markdown_table(headers, rows),
    ]
    return "\n".join(md_lines) + "\n", _to_csv(headers, rows)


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
    rows_3k = _pareto_rows(pareto_3k)
    rows_30k = _pareto_rows(pareto_30k)
    scenario_a = SCENARIOS.get("A", {})
    scenario_c = SCENARIOS.get("C", {})
    r_target_a = float(scenario_a.get("r_target", 0.98))
    m_limit_a = float(scenario_a.get("m_limit", 120.0))
    b_limit_a = float(scenario_a.get("b_limit", 0.10))
    r_target_c = float(scenario_c.get("r_target", 0.85))
    m_limit_c = float(scenario_c.get("m_limit", 70.0))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    try:
        if rows_3k:
            feasible_pts: list[dict[str, Any]] = []
            infeasible_pts: list[dict[str, Any]] = []
            for row in rows_3k:
                if row["recall"] is None or row["qps"] is None:
                    continue
                is_feasible = (
                    row["recall"] >= r_target_a
                    and (row["mem"] is None or row["mem"] <= m_limit_a)
                    and (row["build"] is None or row["build"] <= b_limit_a)
                )
                if is_feasible:
                    feasible_pts.append(row)
                else:
                    infeasible_pts.append(row)

            for engine in sorted({r["engine"] for r in rows_3k}):
                style = ENGINE_STYLE.get(
                    engine,
                    {"label": engine, "color": "#64748b", "marker": "o", "zorder": 2},
                )
                eng_feasible = [
                    r for r in feasible_pts if r["engine"] == engine and r["qps"] > 0
                ]
                eng_infeasible = [
                    r for r in infeasible_pts if r["engine"] == engine and r["qps"] > 0
                ]
                if eng_feasible:
                    ax_left.scatter(
                        [r["qps"] for r in eng_feasible],
                        [r["recall"] for r in eng_feasible],
                        marker=style["marker"],
                        c=style["color"],
                        s=54,
                        edgecolors="#111827",
                        linewidths=0.5,
                        zorder=style["zorder"],
                    )
                if eng_infeasible:
                    ax_left.scatter(
                        [r["qps"] for r in eng_infeasible],
                        [r["recall"] for r in eng_infeasible],
                        marker=style["marker"],
                        facecolors="none",
                        edgecolors=style["color"],
                        s=54,
                        linewidths=1.0,
                        alpha=0.6,
                        zorder=style["zorder"],
                    )

            positive_qps = [r["qps"] for r in rows_3k if r["qps"] is not None and r["qps"] > 0]
            if positive_qps and min(positive_qps) > 0:
                ax_left.set_xscale("log")
                ax_left.set_xlabel("Effective QPS (log scale)")
            else:
                ax_left.set_xlabel("Effective QPS")
            ax_left.axhline(r_target_a, color="#64748b", linestyle="--", linewidth=1.0)
            ax_left.text(
                0.01,
                r_target_a,
                f" R_target = {r_target_a:.2f}",
                transform=ax_left.get_yaxis_transform(),
                va="bottom",
                fontsize=8,
                color="#475569",
            )
            ax_left.set_ylabel("Recall@10")
            ax_left.set_title(
                f"enron_3k (Scene A): R_target={r_target_a:.2f}, "
                f"B_limit={b_limit_a:.2f}s, M_limit={m_limit_a:.0f} MB"
            )
            ax_left.grid(True, linestyle=":", alpha=0.35)
            engine_handles = []
            present_engines = sorted({r["engine"] for r in rows_3k})
            for engine in present_engines:
                style = ENGINE_STYLE.get(
                    engine,
                    {"label": engine, "color": "#64748b", "marker": "o"},
                )
                engine_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker=style["marker"],
                        color="w",
                        markerfacecolor=style["color"],
                        markeredgecolor="#111827",
                        markersize=7,
                        label=style["label"],
                    )
                )
            engine_handles.extend(
                [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor="#1d4ed8",
                        markeredgecolor="#111827",
                        markersize=7,
                        label="Feasible",
                    ),
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor="none",
                        markeredgecolor="#6b7280",
                        markersize=7,
                        label="Infeasible",
                    ),
                ]
            )
            ax_left.legend(
                handles=engine_handles,
                loc="lower right",
                fontsize=7,
                frameon=False,
                ncol=2,
            )
        else:
            ax_left.text(
                0.5,
                0.5,
                "No valid enron_3k Pareto rows",
                ha="center",
                va="center",
                transform=ax_left.transAxes,
            )
            ax_left.set_axis_off()

        if rows_30k:
            for engine in sorted({r["engine"] for r in rows_30k}):
                style = ENGINE_STYLE.get(
                    engine,
                    {"label": engine, "color": "#64748b", "marker": "o", "zorder": 2},
                )
                eng_rows = [
                    r
                    for r in rows_30k
                    if r["engine"] == engine and r["mem"] is not None and r["recall"] is not None
                ]
                if not eng_rows:
                    continue
                ax_right.scatter(
                    [r["mem"] for r in eng_rows],
                    [r["recall"] for r in eng_rows],
                    marker=style["marker"],
                    c=style["color"],
                    s=54,
                    edgecolors="#111827",
                    linewidths=0.4,
                    zorder=style["zorder"],
                    label=style["label"],
                )

            x_min = min(
                [r["mem"] for r in rows_30k if r["mem"] is not None],
                default=0.0,
            )
            x_max = max(
                [r["mem"] for r in rows_30k if r["mem"] is not None],
                default=max(m_limit_c, 1.0),
            )
            y_min = min(
                [r["recall"] for r in rows_30k if r["recall"] is not None],
                default=0.0,
            )
            y_max = max(
                [r["recall"] for r in rows_30k if r["recall"] is not None],
                default=1.0,
            )
            pad_x = max(0.5, (x_max - x_min) * 0.05)
            pad_y = max(0.005, (y_max - y_min) * 0.08)
            ax_right.set_xlim(max(0.0, x_min - pad_x), max(x_max, m_limit_c) + pad_x)
            ax_right.set_ylim(max(0.0, y_min - pad_y), min(1.02, max(y_max, r_target_c) + pad_y))
            left_bound = max(0.0, x_min - pad_x)
            top_bound = min(1.02, max(y_max, r_target_c) + pad_y)
            if m_limit_c > left_bound:
                ax_right.fill_between(
                    [left_bound, m_limit_c],
                    r_target_c,
                    top_bound,
                    color="#10b981",
                    alpha=0.10,
                    zorder=0,
                    label="Feasible zone",
                )
            ax_right.axvline(m_limit_c, color="#dc2626", linestyle="--", linewidth=1.2)
            ax_right.text(
                m_limit_c,
                0.01,
                f" M_limit={m_limit_c:.1f} MB",
                transform=ax_right.get_xaxis_transform(),
                fontsize=8,
                color="#991b1b",
                va="bottom",
            )
            ax_right.axhline(r_target_c, color="#2563eb", linestyle="--", linewidth=1.2)
            ax_right.text(
                0.01,
                r_target_c,
                f" R_target={r_target_c:.2f}",
                transform=ax_right.get_yaxis_transform(),
                fontsize=8,
                color="#1e3a8a",
                va="bottom",
            )

            feasible_sq8 = [
                r
                for r in rows_30k
                if r["engine"] == "ivf_sq8"
                and r["recall"] is not None
                and r["mem"] is not None
                and r["recall"] >= r_target_c
                and r["mem"] <= m_limit_c
            ]
            if feasible_sq8:
                best_sq8 = max(
                    feasible_sq8,
                    key=lambda r: (r["qps"] if r["qps"] is not None else 0.0),
                )
                ax_right.annotate(
                    "ivf_sq8\nfeasible",
                    (best_sq8["mem"], best_sq8["recall"]),
                    xytext=(8, -18),
                    textcoords="offset points",
                    fontsize=7,
                    color="#065f46",
                    arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 0.8},
                    zorder=8,
                )

            ax_right.set_xlabel("Serving Peak Memory (MB)")
            ax_right.set_ylabel("Recall@10")
            ax_right.set_title(
                f"enron_30k (Scene C): R_target={r_target_c:.2f}, "
                f"M_limit={m_limit_c:.1f} MB"
            )
            ax_right.grid(True, linestyle=":", alpha=0.35)
            ax_right.legend(loc="best", fontsize=7, frameon=False, ncol=2)
        else:
            ax_right.text(
                0.5,
                0.5,
                "No valid enron_30k Pareto rows",
                ha="center",
                va="center",
                transform=ax_right.transAxes,
            )
            ax_right.set_axis_off()

        fig.suptitle("Fig. 1 — Channel 1 Pareto Frontiers (Semantic ANN)", fontsize=13)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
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


def _short_cell_label(cell: dict[str, Any]) -> str:
    return (
        f"{cell.get('scenario_id')}:{cell.get('model')}"
        f"|{cell.get('mode')}|{cell.get('codegen_mode')}"
    )


def _render_fig2(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    rates = _non_llm_scenario_rates(non_llm)
    has_llm_runs = bool(aggregation.get("has_llm_runs"))
    cells = list(aggregation.get("cells", []))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    try:
        base_colors = {"V_const": "#94a3b8", "V_rand5": "#f59e0b", "V_rule": "#10b981"}
        for ax, scenario_id in zip(axes, ("A", "B", "C")):
            positions: list[float] = []
            tick_labels: list[str] = []
            baseline_rates = rates.get(scenario_id, {})
            for name in _BASELINE_ORDER:
                if name not in baseline_rates:
                    continue
                pos = float(len(positions))
                positions.append(pos)
                tick_labels.append(name)
                ax.bar(
                    pos,
                    baseline_rates[name],
                    width=0.55,
                    color=base_colors.get(name, "#94a3b8"),
                    alpha=0.75,
                    edgecolor="#334155",
                    linewidth=0.4,
                    label=name,
                )

            scenario_cells = [
                c
                for c in cells
                if c.get("scenario_id") == scenario_id and int(c.get("n_valid", 0)) > 0
            ]
            scenario_cells.sort(
                key=lambda c: (
                    str(c.get("model", "")),
                    str(c.get("mode", "")),
                    str(c.get("codegen_mode", "")),
                )
            )
            llm_offset = float(len(positions)) + (0.9 if positions else 0.0)
            first_llm_plotted = False
            for idx, cell in enumerate(scenario_cells):
                pos = llm_offset + float(idx)
                positions.append(pos)
                tick_labels.append(_short_cell_label(cell))
                p1 = cell.get("pass_at_1")
                if p1 is not None and _is_finite_number(p1):
                    p1_f = float(p1)
                    ax.bar(
                        pos,
                        p1_f,
                        width=0.55,
                        color="#3b82f6",
                        alpha=0.30,
                        edgecolor="#1d4ed8",
                        linewidth=0.4,
                        zorder=2,
                    )
                    ci = cell.get("pass_at_1_ci95") or {}
                    lo = ci.get("low")
                    hi = ci.get("high")
                    if _is_finite_number(lo) and _is_finite_number(hi):
                        yerr = [
                            [max(0.0, p1_f - float(lo))],
                            [max(0.0, float(hi) - p1_f)],
                        ]
                    else:
                        yerr = None
                    ax.errorbar(
                        [pos],
                        [p1_f],
                        yerr=yerr,
                        fmt="o",
                        color="#1f2937",
                        ecolor="#111827",
                        capsize=3,
                        markersize=6,
                        zorder=5,
                        label="LLM pass@1 (Wilson 95% CI)" if not first_llm_plotted else None,
                    )
                    first_llm_plotted = True
                p3 = cell.get("pass_at_3")
                if p3 is not None and _is_finite_number(p3):
                    ax.scatter(
                        [pos],
                        [float(p3)],
                        marker="^",
                        s=68,
                        c="#d97706",
                        edgecolors="#78350f",
                        linewidths=0.4,
                        zorder=6,
                        label="pass@3" if not any(
                            h.get_label() == "pass@3" for h in ax.collections
                        ) else None,
                    )
                pow3 = cell.get("pass_pow_3")
                if pow3 is not None and _is_finite_number(pow3):
                    ax.scatter(
                        [pos],
                        [float(pow3)],
                        marker="v",
                        s=68,
                        c="#dc2626",
                        edgecolors="#7f1d1d",
                        linewidths=0.4,
                        zorder=6,
                        label="pass^3" if not any(
                            h.get_label() == "pass^3" for h in ax.collections
                        ) else None,
                    )

            if not positions:
                ax.text(
                    0.5,
                    0.5,
                    "No baseline or LLM data available",
                    ha="center",
                    va="center",
                    fontsize=9,
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
            else:
                ax.set_xticks(positions)
                ax.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=6.5)
                ax.set_ylim(-0.05, 1.12)
                ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
                ax.grid(True, axis="y", linestyle=":", alpha=0.35)
                ax.legend(loc="upper right", fontsize=6.5, frameon=False)

            scenario_meta = SCENARIOS.get(scenario_id, {})
            dataset = (
                scenario_meta.get("dataset", "")
                if isinstance(scenario_meta, dict)
                else ""
            )
            ax.set_title(
                f"Scenario {scenario_id}" + (f" ({dataset})" if dataset else ""),
                fontsize=10,
            )

        axes[0].set_ylabel("Pass / Success Rate")
        if has_llm_runs:
            fig.suptitle("Fig. 2 — Ablation Pass Rates Across Scenarios", fontsize=13)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        else:
            fig.suptitle("Fig. 2 — Ablation Pass Rates (Non-LLM Baselines Preview)", fontsize=13)
            fig.text(
                0.5,
                0.005,
                "No LLM runs present yet — non-LLM baselines preview",
                ha="center",
                va="bottom",
                fontsize=10,
                style="italic",
                color="#475569",
            )
            fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
        return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
    finally:
        plt.close(fig)


def _render_fig3(
    aggregation: dict[str, Any],
    non_llm: dict[str, Any] | None,
    out_png: Path,
    dpi: int,
) -> tuple[Path, Path | None]:
    has_llm_runs = bool(aggregation.get("has_llm_runs"))
    cells = list(aggregation.get("cells", []))
    cells_valid = [c for c in cells if int(c.get("n_valid", 0)) > 0]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    try:
        if has_llm_runs and cells_valid:
            x = np.arange(len(cells_valid), dtype=np.float64)
            bottoms = np.zeros(len(cells_valid), dtype=np.float64)
            for bucket in OUTCOME_BUCKETS:
                shares = np.array(
                    [
                        float(c.get("outcome_bucket_shares", {}).get(bucket, 0.0))
                        for c in cells_valid
                    ],
                    dtype=np.float64,
                )
                ax_left.bar(
                    x,
                    shares,
                    bottom=bottoms,
                    width=0.65,
                    color=OUTCOME_COLORS.get(bucket, "#64748b"),
                    edgecolor="white",
                    linewidth=0.35,
                    label=bucket,
                )
                bottoms += shares
            ax_left.set_xticks(x)
            ax_left.set_xticklabels(
                [_short_cell_label(c) for c in cells_valid],
                rotation=30,
                ha="right",
                fontsize=6.5,
            )
            ax_left.set_ylim(0.0, 1.0)
            ax_left.set_ylabel("Share of valid runs")
            ax_left.set_title("Outcome Bucket Distribution by LLM Cell")
            ax_left.grid(True, axis="y", linestyle=":", alpha=0.35)
            ax_left.legend(
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                fontsize=6.5,
                frameon=False,
            )

            plotted_points = 0
            point_entries: list[tuple[float, float, dict[str, Any]]] = []
            for cell in cells_valid:
                tokens = cell.get("tokens", {})
                mean_total = _finite_or_none(tokens.get("mean_total_tokens"))
                p1 = _finite_or_none(cell.get("pass_at_1"))
                if mean_total is None or p1 is None:
                    continue
                point_entries.append((float(mean_total), float(p1), cell))
            point_entries.sort(key=lambda item: (item[0], item[1]))
            x_span = (
                max(p[0] for p in point_entries) - min(p[0] for p in point_entries)
                if len(point_entries) >= 2
                else 1.0
            )
            placed: list[tuple[float, float, int]] = []
            for mean_total, p1, cell in point_entries:
                tokens = cell.get("tokens", {})
                share = _finite_or_none(tokens.get("reasoning_share_of_total"))
                if share is None:
                    share = _finite_or_none(tokens.get("reasoning_share_of_completion"))
                ax_right.scatter(
                    [mean_total],
                    [p1],
                    s=70,
                    c="#dc2626",
                    edgecolors="#111827",
                    linewidths=0.5,
                    zorder=4,
                )
                share_text = (
                    f"reasoning share {share * 100:.1f}%"
                    if share is not None
                    else "reasoning share n/a"
                )
                near_count = sum(
                    1
                    for px, py, _ in placed
                    if abs(mean_total - px) <= max(x_span * 0.28, 1.0)
                    and abs(p1 - py) <= 0.12
                )
                dx = -6 if (len(point_entries) > 1 and mean_total >= max(p[0] for p in point_entries) * 0.92 and near_count > 0) else 6
                ha = "right" if dx < 0 else "left"
                dy = 8 + 20 * near_count if p1 <= 0.85 else -22 - 20 * near_count
                placed.append((mean_total, p1, near_count))
                ax_right.annotate(
                    f"{_short_cell_label(cell)}\n{share_text}",
                    (mean_total, p1),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="bottom" if dy >= 0 else "top",
                    fontsize=6,
                    color="#334155",
                    arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if near_count > 0 else None,
                    zorder=5,
                )
                plotted_points += 1
            ax_right.margins(x=0.14, y=0.18)
            ax_right.set_xlabel("Mean Total Tokens per Valid Run")
            ax_right.set_ylabel("Pass@1 (final_best)")
            ax_right.set_title("Token Economics Pareto (Mean Tokens vs pass@1)")
            ax_right.grid(True, linestyle=":", alpha=0.35)
            if plotted_points == 0:
                ax_right.text(
                    0.5,
                    0.5,
                    "No valid LLM cells to plot",
                    ha="center",
                    va="center",
                    transform=ax_right.transAxes,
                )
        else:
            scenarios = (
                non_llm.get("scenarios")
                if isinstance(non_llm, dict)
                else None
            )
            scenario_ids: list[str] = []
            if isinstance(scenarios, dict):
                for scenario_id in ("A", "B", "C"):
                    entry = scenarios.get(scenario_id)
                    if isinstance(entry, dict) and isinstance(
                        entry.get("V_rand5"), dict
                    ) and isinstance(
                        entry["V_rand5"].get("failure_bucket_counts"), dict
                    ):
                        scenario_ids.append(scenario_id)
            if scenario_ids:
                x = np.arange(len(scenario_ids), dtype=np.float64)
                bottoms = np.zeros(len(scenario_ids), dtype=np.float64)
                for bucket in OUTCOME_BUCKETS:
                    shares = []
                    for scenario_id in scenario_ids:
                        counts = scenarios[scenario_id]["V_rand5"]["failure_bucket_counts"]
                        total = sum(
                            int(float(counts.get(b, 0)))
                            for b in OUTCOME_BUCKETS
                            if _is_finite_number(counts.get(b))
                        )
                        count = (
                            float(counts.get(bucket, 0))
                            if _is_finite_number(counts.get(bucket))
                            else 0.0
                        )
                        shares.append(count / total if total > 0 else 0.0)
                    ax_left.bar(
                        x,
                        shares,
                        bottom=bottoms,
                        width=0.6,
                        color=OUTCOME_COLORS.get(bucket, "#64748b"),
                        edgecolor="white",
                        linewidth=0.35,
                        label=bucket,
                    )
                    bottoms += np.array(shares, dtype=np.float64)
                ax_left.set_xticks(x)
                ax_left.set_xticklabels(
                    [f"Scenario {sid} (V_rand5)" for sid in scenario_ids],
                    fontsize=8,
                )
                ax_left.set_ylim(0.0, 1.0)
                ax_left.set_ylabel("Share of Monte Carlo trials")
                ax_left.set_title("V_rand5 Baseline Outcome Distribution (Non-LLM Preview)")
                ax_left.grid(True, axis="y", linestyle=":", alpha=0.35)
                ax_left.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.01, 1.0),
                    fontsize=6.5,
                    frameon=False,
                )
            else:
                ax_left.text(
                    0.5,
                    0.5,
                    "No LLM runs and no V_rand5 baseline data available",
                    ha="center",
                    va="center",
                    transform=ax_left.transAxes,
                )
                ax_left.set_axis_off()

            ax_right.text(
                0.5,
                0.5,
                "Awaiting LLM traces",
                ha="center",
                va="center",
                fontsize=12,
                color="#475569",
                transform=ax_right.transAxes,
            )
            ax_right.set_axis_off()
            ax_right.set_title("Token Economics (LLM runs required)")

        fig.suptitle("Fig. 3 — Failure Buckets and Token Economics", fontsize=13)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        return _save_figure(fig, out_png, dpi=dpi, also_pdf=True)
    finally:
        plt.close(fig)


def export_report_bundle(
    *,
    runs_dir: Path | str | None = None,
    traces: Sequence[dict[str, Any]] | None = None,
    baselines_dir: Path | str = REPO_ROOT / "outputs" / "baselines",
    out_figures_dir: Path | str = REPO_ROOT / "outputs" / "figures" / "report",
    out_reports_dir: Path | str = REPO_ROOT / "outputs" / "reports",
    dpi: int = 300,
) -> dict[str, Any]:
    """Export the core 3-figure / 2-table report bundle and summary JSON."""
    if traces is not None:
        trace_records = list(traces)
        invalid_files: list[dict[str, Any]] = []
    else:
        target_runs_dir = (
            Path(runs_dir)
            if runs_dir is not None
            else REPO_ROOT / "outputs" / "runs"
        )
        trace_records, invalid_files = load_run_traces(target_runs_dir)

    aggregation = aggregate_experiment_runs(
        trace_records, invalid_files=invalid_files
    )
    has_llm_runs = bool(aggregation["has_llm_runs"])

    baselines_path = Path(baselines_dir)
    out_figures = Path(out_figures_dir)
    out_reports = Path(out_reports_dir)
    out_figures.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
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

    table1_md = out_reports / "table1_channel2_bm25.md"
    table1_csv = out_reports / "table1_channel2_bm25.csv"
    table2_ablation_md = out_reports / "table2_ablation_and_economics.md"
    table2_ablation_csv = out_reports / "table2_ablation_and_economics.csv"
    table2_failure_md = out_reports / "table2_failure_buckets.md"
    table2_failure_csv = out_reports / "table2_failure_buckets.csv"
    summary_path = out_reports / "summary.json"

    fig1_png = out_figures / "fig1_pareto_frontiers.png"
    fig2_png = out_figures / "fig2_ablation_pass_rates.png"
    fig3_png = out_figures / "fig3_failure_buckets_and_cost.png"

    table1_md_text, table1_csv_text = _build_table1(pareto_3k, pareto_30k)
    _atomic_write_text(table1_md, table1_md_text)
    _atomic_write_text(table1_csv, table1_csv_text)

    table2_md_text, table2_csv_text = _build_table2_ablation(aggregation, non_llm)
    _atomic_write_text(table2_ablation_md, table2_md_text)
    _atomic_write_text(table2_ablation_csv, table2_csv_text)

    failure_md_text, failure_csv_text = _build_table2_failure_buckets(aggregation)
    _atomic_write_text(table2_failure_md, failure_md_text)
    _atomic_write_text(table2_failure_csv, failure_csv_text)

    fig1_png_path, fig1_pdf_path = _render_fig1(
        pareto_3k, pareto_30k, fig1_png, int(dpi)
    )
    fig2_png_path, fig2_pdf_path = _render_fig2(
        aggregation, non_llm, fig2_png, int(dpi)
    )
    fig3_png_path, fig3_pdf_path = _render_fig3(
        aggregation, non_llm, fig3_png, int(dpi)
    )

    artifacts = {
        "summary_json": _rel_path(summary_path),
        "table1_channel2_bm25_md": _rel_path(table1_md),
        "table1_channel2_bm25_csv": _rel_path(table1_csv),
        "table2_ablation_and_economics_md": _rel_path(table2_ablation_md),
        "table2_ablation_and_economics_csv": _rel_path(table2_ablation_csv),
        "table2_failure_buckets_md": _rel_path(table2_failure_md),
        "table2_failure_buckets_csv": _rel_path(table2_failure_csv),
        "fig1_pareto_frontiers_png": _rel_path(fig1_png_path),
        "fig1_pareto_frontiers_pdf": _rel_path(fig1_pdf_path) if fig1_pdf_path else None,
        "fig2_ablation_pass_rates_png": _rel_path(fig2_png_path),
        "fig2_ablation_pass_rates_pdf": _rel_path(fig2_pdf_path) if fig2_pdf_path else None,
        "fig3_failure_buckets_and_cost_png": _rel_path(fig3_png_path),
        "fig3_failure_buckets_and_cost_pdf": _rel_path(fig3_pdf_path) if fig3_pdf_path else None,
    }
    warnings_safe = [sanitize_trace_text(w) for w in warnings]

    summary_payload = {
        "schema_version": SCHEMA_VERSION,
        "aggregation": aggregation,
        "non_llm_baselines_loaded": bool(non_llm_loaded),
        "has_llm_runs": has_llm_runs,
        "warnings": warnings_safe,
        "artifacts": artifacts,
    }
    _atomic_write_json(summary_path, summary_payload)

    return {
        "schema_version": SCHEMA_VERSION,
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
        description="Export the core 3-figure / 2-table LLM retrieval report bundle."
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory containing run trace JSON files (default: outputs/runs).",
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

    bundle = export_report_bundle(
        runs_dir=runs_dir,
        baselines_dir=baselines_dir,
        out_figures_dir=out_figures_dir,
        out_reports_dir=out_reports_dir,
        dpi=args.dpi,
    )
    exclusion = bundle["aggregation"]["exclusion_counts"]
    print(
        "Report bundle exported: "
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
    "aggregate_experiment_runs",
    "export_report_bundle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
