"""IVF-PQ compressed ANN engine backed by ``faiss.IndexIVFPQ`` (L2 metric)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .base import (
    BaseEngine,
    dir_size_bytes,
    ensure_query_vectors,
    ensure_vectors,
    normalize_filters,
    prepare_save_dir,
    read_faiss_index,
    read_meta,
    run_vector_search,
    validate_k,
    write_faiss_index,
    write_meta,
)

_DEFAULTS: dict[str, Any] = {
    "nlist": 128,
    "m": 32,
    "nbits": 8,
    "nprobe": 16,
}
_ALLOWED_KEYS = frozenset(_DEFAULTS)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


def _resolve_params(
    params: dict[str, Any] | None, dim: int, n_docs: int
) -> dict[str, int]:
    if params is None:
        user: dict[str, Any] = {}
    elif isinstance(params, dict):
        user = dict(params)
    else:
        raise ValueError("params must be a dict or None")

    unknown = set(user) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(
            f"Unknown IVF-PQ parameter(s): {sorted(map(str, unknown))}"
        )
    merged = {**_DEFAULTS, **user}
    nlist = _positive_int(merged["nlist"], "nlist")
    m = _positive_int(merged["m"], "m")
    nbits = _positive_int(merged["nbits"], "nbits")
    nprobe = _positive_int(merged["nprobe"], "nprobe")

    dim = int(dim)
    n_docs = int(n_docs)
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    if dim % m != 0:
        raise ValueError(
            f"m ({m}) must divide vector dimension ({dim}) exactly"
        )
    if nbits < 1 or nbits > 16:
        raise ValueError(f"nbits must be in [1, 16], got {nbits}")
    if nlist > n_docs:
        raise ValueError(
            f"nlist ({nlist}) must be <= number of documents ({n_docs})"
        )
    min_docs = 1 << nbits
    if n_docs < min_docs:
        raise ValueError(
            f"n_docs ({n_docs}) must be >= 2**nbits ({min_docs}) for "
            "IVF-PQ training"
        )
    if nprobe > nlist:
        raise ValueError(f"nprobe ({nprobe}) must be <= nlist ({nlist})")
    return {"nlist": nlist, "m": m, "nbits": nbits, "nprobe": nprobe}


class IVFPQEngine(BaseEngine):
    """Inverted-file index with product quantization compression."""

    name = "ivf_pq"
    supports_metadata_filter = False

    def __init__(self) -> None:
        self._index: faiss.IndexIVFPQ | None = None
        self._dim: int = 0
        self._n_docs: int = 0
        self._params: dict[str, Any] = {}

    def _require_ready(self, action: str) -> None:
        if self._index is None:
            raise RuntimeError(
                f"{type(self).__name__}.{action}() called before build() or load()"
            )

    def build(
        self,
        vectors: np.ndarray,
        docs: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> float:
        vecs = ensure_vectors(vectors)
        dim = int(vecs.shape[1])
        n_docs = int(vecs.shape[0])
        effective = _resolve_params(params, dim, n_docs)

        start = time.perf_counter()
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFPQ(
            quantizer,
            dim,
            effective["nlist"],
            effective["m"],
            effective["nbits"],
            faiss.METRIC_L2,
        )
        index.train(vecs)
        index.add(vecs)
        index.nprobe = effective["nprobe"]
        elapsed = time.perf_counter() - start

        self._index = index
        self._dim = dim
        self._n_docs = n_docs
        self._params = dict(effective)
        return float(elapsed)

    def save(self, path: Path) -> int:
        self._require_ready("save")
        assert self._index is not None
        out_dir = prepare_save_dir(path)
        write_faiss_index(self._index, out_dir / "index.faiss")
        write_meta(
            out_dir / "meta.json",
            {
                "engine": self.name,
                "dim": self._dim,
                "n_docs": self._n_docs,
                "params": dict(self._params),
            },
        )
        return dir_size_bytes(out_dir)

    def load(self, path: Path) -> None:
        p = Path(path)
        index = read_faiss_index(p / "index.faiss")
        meta = read_meta(p / "meta.json")
        if meta.get("engine") != self.name:
            raise ValueError(
                f"Engine mismatch in {p}: expected {self.name!r}, "
                f"got {meta.get('engine')!r}"
            )
        if not isinstance(index, faiss.IndexIVFPQ):
            raise ValueError(f"Index at {p} is not an IndexIVFPQ")
        dim = int(meta.get("dim", index.d))
        n_docs = int(meta.get("n_docs", index.ntotal))
        if int(index.d) != dim:
            raise ValueError(
                f"Dimension mismatch in {p}: meta={dim}, index={int(index.d)}"
            )
        if int(index.ntotal) != n_docs:
            raise ValueError(
                f"Document count mismatch in {p}: meta={n_docs}, "
                f"index={int(index.ntotal)}"
            )
        effective = _resolve_params(meta.get("params"), dim, n_docs)
        index.nprobe = effective["nprobe"]

        self._index = index
        self._dim = dim
        self._n_docs = n_docs
        self._params = dict(effective)

    def search(
        self,
        query_vectors: np.ndarray,
        query_texts: list[str] | None = None,
        k: int = 10,
        filters: dict[str, Any] | list[dict[str, Any] | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._require_ready("search")
        assert self._index is not None
        k_int = validate_k(k)
        qv = ensure_query_vectors(query_vectors, self._dim)

        if filters is not None:
            normalized = normalize_filters(filters, int(qv.shape[0]))
            if any(bool(f) for f in normalized):
                raise ValueError(
                    "ivf_pq engine does not support metadata filters"
                )

        return run_vector_search(self._index, qv, k_int, self._n_docs)
