"""Deterministic dataset profiler for the private email retrieval system.

Computes lightweight, privacy-safe numeric diagnostics from a frozen benchmark
snapshot (``docs.jsonl`` + ``vectors.npy``) and optionally renders three
300-DPI diagnostic PNG charts. No raw email text, subjects, senders, or bodies
leave this module; the returned profile contains only aggregate statistics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

ID_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d{4,}|[A-Z0-9]{2,}\d+[A-Z0-9-]*)\b")

_ID_CODE_SAMPLE_DOCS = 3000
_PCA_SAMPLE_DOCS = 5000
_METADATA_FIELDS = ("sender", "date", "subject")


def _load_docs(docs_path: Path) -> list[dict[str, Any]]:
    """Read ``docs.jsonl`` into a list of record dicts."""
    docs: list[dict[str, Any]] = []
    with docs_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object per line in {docs_path}")
            docs.append(record)
    return docs


def _compute_id_code_density(
    docs: list[dict[str, Any]], n_docs: int, rng: np.random.Generator
) -> tuple[float, int]:
    """Share of whitespace tokens matching ``ID_CODE_RE`` over sampled docs."""
    if n_docs <= _ID_CODE_SAMPLE_DOCS:
        sample_idx = np.arange(n_docs, dtype=np.int64)
    else:
        sample_idx = np.sort(
            rng.choice(n_docs, size=_ID_CODE_SAMPLE_DOCS, replace=False)
        )
    matched = 0
    total = 0
    for idx in sample_idx:
        doc = docs[int(idx)]
        subject = str(doc.get("subject") or "")
        body = str(doc.get("body") or "")
        tokens = f"{subject} {body}".split()
        total += len(tokens)
        for token in tokens:
            if ID_CODE_RE.search(token):
                matched += 1
    density = (matched / total) if total > 0 else 0.0
    return round(float(density), 6), int(sample_idx.shape[0])


def _metadata_completeness(docs: list[dict[str, Any]]) -> dict[str, float]:
    """Fraction of docs with a non-empty (whitespace-stripped) metadata field."""
    n_docs = len(docs)
    out: dict[str, float] = {}
    for field in _METADATA_FIELDS:
        if n_docs == 0:
            out[field] = 0.0
            continue
        present = sum(
            1 for doc in docs if str(doc.get(field) or "").strip()
        )
        out[field] = round(float(present / n_docs), 4)
    return out


def _pca_diagnostics(
    vectors: np.ndarray, seed: int
) -> dict[str, Any]:
    """PCA explained-variance diagnostics on up to 5000 sampled vectors."""
    n_docs, dim = vectors.shape
    rng = np.random.default_rng(seed)
    sample_size = min(n_docs, _PCA_SAMPLE_DOCS)
    sample_idx = rng.choice(n_docs, size=sample_size, replace=False)
    x = np.asarray(vectors[sample_idx], dtype=np.float64)
    x_centered = x - x.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(x_centered, full_matrices=False, compute_uv=False)
    variance = singular_values**2
    total_var = float(np.sum(variance))

    if total_var <= 0.0:
        var_ratio = np.zeros_like(variance, dtype=np.float64)
        cumsum = np.zeros_like(var_ratio)
        intrinsic_dim = 0
    else:
        var_ratio = variance / total_var
        cumsum = np.cumsum(var_ratio)
        reached = np.nonzero(cumsum >= 0.90)[0]
        intrinsic_dim = int(reached[0] + 1) if reached.size > 0 else int(len(cumsum))

    def _top_ratio(k: int) -> float:
        return round(float(np.sum(var_ratio[: min(k, var_ratio.size)])), 4)

    return {
        "sample_size": int(sample_size),
        "var_ratio": var_ratio,
        "cumsum": cumsum,
        "top16": _top_ratio(16),
        "top64": _top_ratio(64),
        "top128": _top_ratio(128),
        "est_intrinsic_dim_90pct": int(intrinsic_dim),
    }


def _sample_pairwise_cosines(
    vectors: np.ndarray, sample_pairs: int, seed: int
) -> np.ndarray:
    """Cosine similarities of random distinct document pairs (safe norms)."""
    n_docs = int(vectors.shape[0])
    n_pairs = int(sample_pairs)
    if n_docs < 2 or n_pairs <= 0:
        return np.zeros(0, dtype=np.float64)

    rng = np.random.default_rng(seed)
    first = rng.integers(0, n_docs, size=n_pairs, dtype=np.int64)
    second = rng.integers(0, n_docs - 1, size=n_pairs, dtype=np.int64)
    second = np.where(second >= first, second + 1, second)

    left = np.asarray(vectors[first], dtype=np.float32)
    right = np.asarray(vectors[second], dtype=np.float32)
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    valid = (left_norm > 0.0) & (right_norm > 0.0)

    if not np.any(valid):
        return np.zeros(0, dtype=np.float64)

    left_unit = left[valid] / left_norm[valid, None]
    right_unit = right[valid] / right_norm[valid, None]
    cosines = np.einsum("ij,ij->i", left_unit, right_unit)
    return np.clip(cosines.astype(np.float64), -1.0, 1.0)


def _cosine_stats(cosines: np.ndarray) -> dict[str, float]:
    """Summary percentile statistics for sampled pairwise cosines."""
    count = int(cosines.size)
    if count == 0:
        return {
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }
    return {
        "p10": float(np.percentile(cosines, 10)),
        "p50": float(np.percentile(cosines, 50)),
        "p90": float(np.percentile(cosines, 90)),
        "mean": float(np.mean(cosines)),
        "std": float(np.std(cosines)),
    }


def save_diagnostic_plots(
    plot_dir: str | Path,
    profile: dict[str, Any],
    body_lengths: np.ndarray | list[int],
    cumvar: np.ndarray,
    cosines: np.ndarray,
) -> list[Path]:
    """Save three 300-DPI diagnostic charts (body lengths, PCA, cosines)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = str(profile.get("dataset_name", "dataset"))
    lengths = np.asarray(body_lengths, dtype=np.float64)
    cumvar_arr = np.asarray(cumvar, dtype=np.float64)
    cosine_arr = np.asarray(cosines, dtype=np.float64)
    saved: list[Path] = []

    # 1) Body length histogram
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    if lengths.size > 0:
        ax.hist(lengths, bins=50, color="#4C72B0", alpha=0.85, edgecolor="white")
    avg_value = float(profile.get("avg_chars", 0.0))
    p50_value = float(profile.get("p50_chars", 0.0))
    p95_value = float(profile.get("p95_chars", 0.0))
    ax.axvline(avg_value, color="#C44E52", linestyle="-", linewidth=1.5,
               label=f"Avg = {avg_value:.1f}")
    ax.axvline(p50_value, color="#55A868", linestyle="--", linewidth=1.5,
               label=f"p50 = {p50_value:.1f}")
    ax.axvline(p95_value, color="#DD8452", linestyle="-.", linewidth=1.5,
               label=f"p95 = {p95_value:.1f}")
    ax.set_title(f"{dataset_name}: Email Body Length Distribution")
    ax.set_xlabel("Body length (characters)")
    ax.set_ylabel("Number of emails")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path_body = out_dir / f"{dataset_name}_body_length_hist.png"
    fig.savefig(path_body, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(path_body)

    # 2) PCA cumulative explained variance
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    if cumvar_arr.size > 0:
        comps = np.arange(1, cumvar_arr.size + 1)
        ax.plot(comps, cumvar_arr, color="#4C72B0", linewidth=1.6,
                label="Cumulative explained variance")
        top16 = float(profile.get("pca_var_ratio_top16", 0.0))
        top64 = float(profile.get("pca_var_ratio_top64", 0.0))
        intrinsic_dim = int(profile.get("est_intrinsic_dim_90pct", 0))
        if cumvar_arr.size >= 16:
            ax.axvline(16, color="#55A868", linestyle="--", linewidth=1.2,
                       label=f"Top-16 ({top16:.3f})")
            ax.scatter([16], [cumvar_arr[15]], color="#55A868", s=22, zorder=5)
        if cumvar_arr.size >= 64:
            ax.axvline(64, color="#DD8452", linestyle="--", linewidth=1.2,
                       label=f"Top-64 ({top64:.3f})")
            ax.scatter([64], [cumvar_arr[63]], color="#DD8452", s=22, zorder=5)
        if 0 < intrinsic_dim <= cumvar_arr.size:
            ax.axvline(intrinsic_dim, color="#8172B3", linestyle=":", linewidth=1.5,
                       label=f"90% dim = {intrinsic_dim}")
            ax.scatter([intrinsic_dim], [cumvar_arr[intrinsic_dim - 1]],
                       color="#8172B3", s=28, zorder=5)
    ax.axhline(0.90, color="#C44E52", linestyle="-.", linewidth=1.2,
               label="90% threshold")
    ax.set_title(f"{dataset_name}: PCA Cumulative Explained Variance")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path_pca = out_dir / f"{dataset_name}_pca_cumvar.png"
    fig.savefig(path_pca, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(path_pca)

    # 3) Sampled pairwise cosine similarity distribution
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    if cosine_arr.size > 0:
        ax.hist(cosine_arr, bins=50, color="#4C72B0", alpha=0.85, edgecolor="white")
    cos_p50 = float(profile.get("sample_cosine_p50", 0.0))
    cos_p90 = float(profile.get("sample_cosine_p90", 0.0))
    ax.axvline(cos_p50, color="#55A868", linestyle="--", linewidth=1.5,
               label=f"p50 = {cos_p50:.4f}")
    ax.axvline(cos_p90, color="#DD8452", linestyle="-.", linewidth=1.5,
               label=f"p90 = {cos_p90:.4f}")
    ax.set_title(f"{dataset_name}: Sampled Pairwise Cosine Similarity")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of pairs")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path_cos = out_dir / f"{dataset_name}_cosine_dist.png"
    fig.savefig(path_cos, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(path_cos)

    return saved


def profile_dataset(
    benchmark_dir: Path,
    sample_pairs: int = 2000,
    seed: int = 42,
    plot_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute the SPEC §4.1 numeric ``DataProfile`` for a frozen snapshot.

    Parameters
    ----------
    benchmark_dir:
        Directory containing ``docs.jsonl`` and ``vectors.npy``.
    sample_pairs:
        Number of random distinct document pairs used for cosine diagnostics.
    seed:
        Deterministic random seed for sampling.
    plot_dir:
        Optional directory for the three 300-DPI diagnostic PNG charts.

    Returns
    -------
    dict[str, Any]
        Aggregate-only profile (no raw email text or PII).
    """
    bench_dir = Path(benchmark_dir)
    docs_path = bench_dir / "docs.jsonl"
    vectors_path = bench_dir / "vectors.npy"
    if not docs_path.is_file():
        raise FileNotFoundError(f"Missing docs.jsonl in benchmark_dir: {bench_dir}")
    if not vectors_path.is_file():
        raise FileNotFoundError(f"Missing vectors.npy in benchmark_dir: {bench_dir}")

    docs = _load_docs(docs_path)
    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.ndim != 2:
        raise ValueError(
            f"vectors.npy must be 2-D, got shape {tuple(vectors.shape)}"
        )
    if len(docs) != int(vectors.shape[0]):
        raise ValueError(
            f"Row mismatch: docs.jsonl has {len(docs)} records but vectors.npy "
            f"has {vectors.shape[0]} rows"
        )

    n_docs, dim = int(vectors.shape[0]), int(vectors.shape[1])
    if n_docs == 0:
        raise ValueError(f"Benchmark snapshot is empty: {bench_dir}")

    body_lengths = np.asarray(
        [len(str(doc.get("body") or "")) for doc in docs], dtype=np.float64
    )
    avg_chars = float(np.mean(body_lengths))
    p50_chars = float(np.median(body_lengths))
    p95_chars = float(np.percentile(body_lengths, 95))

    id_rng = np.random.default_rng(seed)
    id_code_density, id_code_sample_docs = _compute_id_code_density(
        docs, n_docs, id_rng
    )
    metadata_completeness = _metadata_completeness(docs)

    pca = _pca_diagnostics(vectors, seed)
    cosines = _sample_pairwise_cosines(vectors, sample_pairs, seed)
    cosine_stats = _cosine_stats(cosines)

    profile: dict[str, Any] = {
        "dataset_name": bench_dir.name,
        "n_docs": n_docs,
        "dim": dim,
        "raw_vectors_mb": round(float(vectors.nbytes / (1024**2)), 2),
        "avg_chars": round(avg_chars, 2),
        "p50_chars": round(p50_chars, 2),
        "p95_chars": round(p95_chars, 2),
        "id_code_density": id_code_density,
        "metadata_completeness": metadata_completeness,
        "pca_var_ratio_top16": pca["top16"],
        "pca_var_ratio_top64": pca["top64"],
        "est_intrinsic_dim_90pct": pca["est_intrinsic_dim_90pct"],
        "sample_cosine_p50": round(cosine_stats["p50"], 4),
        "sample_cosine_p90": round(cosine_stats["p90"], 4),
        "sample_cosine_std": round(cosine_stats["std"], 4),
        # Lightweight numeric diagnostics (no raw text / PII).
        "pca_sample_size": pca["sample_size"],
        "pca_var_ratio_top128": pca["top128"],
        "id_code_sample_docs": id_code_sample_docs,
        "sample_pairs": int(cosines.size),
        "sample_cosine_mean": round(cosine_stats["mean"], 4),
        "sample_cosine_p10": round(cosine_stats["p10"], 4),
        "seed": int(seed),
    }

    if plot_dir is not None and str(plot_dir).strip() != "":
        save_diagnostic_plots(
            plot_dir=plot_dir,
            profile=profile,
            body_lengths=body_lengths,
            cumvar=pca["cumsum"],
            cosines=cosines,
        )

    return profile


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI: profile a snapshot and optionally save JSON + charts."""
    parser = argparse.ArgumentParser(
        description="Profile a frozen email retrieval benchmark snapshot."
    )
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--plot-dir", type=Path, default=None)
    parser.add_argument("--sample-pairs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    profile = profile_dataset(
        benchmark_dir=args.benchmark_dir,
        sample_pairs=args.sample_pairs,
        seed=args.seed,
        plot_dir=args.plot_dir,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[profiler] wrote {args.out_json}")

    print(json.dumps(profile, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
