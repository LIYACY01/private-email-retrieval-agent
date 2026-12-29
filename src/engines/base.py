"""Base abstractions and shared helpers for pluggable retrieval engines.

Extension points:
- New vector DB / ANN backends (for example ``ChromaEngine`` or
  ``IVFSQ8Engine``) can subclass :class:`BaseEngine` and implement
  ``build`` / ``save`` / ``load`` / ``search``.
- Register the new class in ``src.engines.ENGINE_REGISTRY`` to expose it via
  ``create_engine`` without touching callers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any

import numpy as np


class BaseEngine(ABC):
    """Abstract interface shared by every retrieval engine."""

    name: str = ""
    supports_metadata_filter: bool = False

    @abstractmethod
    def build(
        self,
        vectors: np.ndarray,
        docs: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> float:
        """Build the index in memory and return the build time in seconds."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> int:
        """Serialize artifacts into directory ``path`` and return bytes written."""
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load serialized artifacts from directory ``path``."""
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_vectors: np.ndarray,
        query_texts: list[str] | None = None,
        k: int = 10,
        filters: dict[str, Any] | list[dict[str, Any] | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, doc_indices)`` with shapes ``(Q, k)`` and dtypes.

        Dtypes are ``(float32, int64)``. Vector engines report cosine
        similarity scores; ``bm25_hybrid`` reports RRF fusion scores.
        """
        raise NotImplementedError


def ensure_vectors(
    arr: np.ndarray,
    name: str = "vectors",
    *,
    allow_1d: bool = False,
) -> np.ndarray:
    """Validate vectors as a 2D finite float32 contiguous array.

    A 1D array is promoted to a single row only when ``allow_1d=True``
    (used by query helpers); regular build inputs must already be 2D.
    """
    try:
        a = np.asarray(arr)
    except Exception as exc:  # pragma: no cover - defensive conversion guard
        raise ValueError(f"{name} must be convertible to a numpy array") from exc

    if a.dtype == object or not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
        raise ValueError(f"{name} must have a real numeric dtype, got {a.dtype}")

    if allow_1d and a.ndim == 1:
        a = a.reshape(1, -1)

    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {a.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {a.shape}")

    out = np.ascontiguousarray(a, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def ensure_query_vectors(
    arr: np.ndarray,
    dim: int,
    name: str = "query_vectors",
) -> np.ndarray:
    """Validate query vectors, promoting a 1D vector to shape ``(1, dim)``."""
    out = ensure_vectors(arr, name=name, allow_1d=True)
    if out.shape[1] != int(dim):
        raise ValueError(
            f"{name} dimension mismatch: expected {int(dim)}, got {out.shape[1]}"
        )
    return out


def l2_sq_to_cosine(distances_sq: np.ndarray) -> np.ndarray:
    """Convert squared L2 distances directly to cosine similarity.

    On unit-normalized vectors, ``||x - y||_2^2 = 2 - 2 * cos(x, y)``.
    FAISS L2 indices already return squared distances, so no extra squaring.
    """
    d = np.asarray(distances_sq, dtype=np.float32)
    return (np.float32(1.0) - d / np.float32(2.0)).astype(np.float32)


def prepare_save_dir(path: Path | str) -> Path:
    """Prepare a directory for engine serialization."""
    p = Path(path)
    if p.exists() and p.is_file():
        raise ValueError(f"Save path exists and is a regular file: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def dir_size_bytes(path: Path) -> int:
    """Return the recursive sum of file sizes inside ``path`` in bytes."""
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return int(p.stat().st_size)
    total = 0
    for item in p.rglob("*"):
        if item.is_file():
            total += int(item.stat().st_size)
    return total


def normalize_filters(
    filters: dict[str, Any] | list[dict[str, Any] | None] | None,
    n_queries: int,
) -> list[dict[str, Any] | None]:
    """Normalize ``None`` / single dict / per-query list into a list."""
    if n_queries < 0:
        raise ValueError(f"n_queries must be non-negative, got {n_queries}")
    if filters is None:
        return [None] * n_queries
    if isinstance(filters, dict):
        return [dict(filters) for _ in range(n_queries)]
    if isinstance(filters, (list, tuple)):
        if len(filters) != n_queries:
            raise ValueError(
                f"filters length ({len(filters)}) must match number of queries "
                f"({n_queries})"
            )
        out: list[dict[str, Any] | None] = []
        for i, item in enumerate(filters):
            if item is None:
                out.append(None)
            elif isinstance(item, dict):
                out.append(dict(item))
            else:
                raise ValueError(
                    f"filters[{i}] must be a dict or None, got {type(item).__name__}"
                )
        return out
    raise ValueError(
        "filters must be None, a dict, or a list of dict/None entries, "
        f"got {type(filters).__name__}"
    )


def _resolve_meta_file(path: Path | str) -> Path:
    p = Path(path)
    if p.exists():
        if p.is_dir():
            return p / "meta.json"
        return p
    if p.suffix.lower() == ".json":
        return p
    return p / "meta.json"


def read_meta(path: Path) -> dict[str, Any]:
    """Read JSON metadata from a directory (``dir/meta.json``) or a JSON file."""
    meta_path = _resolve_meta_file(path)
    with meta_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Metadata at {meta_path} must be a JSON object")
    return data


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    """Write JSON metadata to a directory (``dir/meta.json``) or a JSON file."""
    if not isinstance(meta, dict):
        raise ValueError("meta must be a dict")
    meta_path = _resolve_meta_file(path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def validate_k(k: int) -> int:
    """Validate ``k`` as a positive integer and return it as ``int``."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be a positive integer, got {k!r}")
    k_int = int(k)
    if k_int < 1:
        raise ValueError(f"k must be >= 1, got {k_int}")
    return k_int


def pad_search_results(
    scores: np.ndarray,
    indices: np.ndarray,
    k: int,
    *,
    pad_score: float = -1.0,
    pad_index: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad or truncate result rows to exactly ``k`` slots."""
    s = np.asarray(scores, dtype=np.float32)
    i = np.asarray(indices, dtype=np.int64)
    if s.ndim == 1:
        s = s.reshape(1, -1)
    if i.ndim == 1:
        i = i.reshape(1, -1)
    q, cols = s.shape
    if cols == k:
        return (
            np.ascontiguousarray(s, dtype=np.float32),
            np.ascontiguousarray(i, dtype=np.int64),
        )
    out_s = np.full((q, k), np.float32(pad_score), dtype=np.float32)
    out_i = np.full((q, k), int(pad_index), dtype=np.int64)
    take = min(cols, k)
    if take > 0:
        out_s[:, :take] = s[:, :take]
        out_i[:, :take] = i[:, :take]
    return out_s, out_i


def write_faiss_index(index: Any, path: Path | str) -> None:
    """Write a FAISS index via Unicode-safe streaming Python file I/O.

    Using ``PyCallbackIOWriter`` avoids Windows C++ ``fopen`` failures on
    non-ASCII paths without buffering a second full copy of the index in RAM.
    """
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


def read_faiss_index(path: Path | str) -> Any:
    """Read a FAISS index via Unicode-safe streaming Python file I/O.

    Using ``PyCallbackIOReader`` avoids Windows C++ ``fopen`` failures on
    non-ASCII paths and prevents doubling peak working-set memory during load.
    """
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


def run_vector_search(
    index: Any,
    query_vectors: np.ndarray,
    k: int,
    n_docs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Search a FAISS L2 index and return top-k cosine scores and indices.

    Invalid FAISS slots (``idx < 0``) are converted to padded slots with
    score ``-1.0`` and index ``-1``.
    """
    eff_k = min(int(k), int(n_docs))
    distances, indices = index.search(
        np.ascontiguousarray(query_vectors, dtype=np.float32), eff_k
    )
    distances = np.asarray(distances, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int64)
    scores = l2_sq_to_cosine(distances)
    invalid = indices < 0
    if np.any(invalid):
        scores = scores.copy()
        indices = indices.copy()
        scores[invalid] = np.float32(-1.0)
        indices[invalid] = -1
    return pad_search_results(scores, indices, int(k), pad_score=-1.0, pad_index=-1)
