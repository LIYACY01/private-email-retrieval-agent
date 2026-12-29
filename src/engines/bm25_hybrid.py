"""Hybrid vector + BM25 retrieval engine using RRF fusion.

Metadata pre-filtering supports ``sender`` / ``sender_contains``,
``date_from``, ``date_to`` and ``date_range`` constraints.
"""

from __future__ import annotations

from collections.abc import Mapping
import pickle
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .base import (
    BaseEngine,
    dir_size_bytes,
    ensure_query_vectors,
    ensure_vectors,
    normalize_filters,
    prepare_save_dir,
    read_faiss_index,
    read_meta,
    validate_k,
    write_faiss_index,
    write_meta,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_DEFAULTS: dict[str, Any] = {
    "candidate_k": 50,
    "rrf_k": 60,
    "fusion": "rrf",
}
_ALLOWED_KEYS = frozenset(_DEFAULTS)
_FILTER_KEYS = frozenset(
    {"sender", "sender_contains", "date_from", "date_to", "date_range"}
)


def tokenize_text(text: Any) -> list[str]:
    """Tokenize text for BM25, preserving hyphenated codes like ``abc-1234``."""
    if text is None:
        return []
    return _TOKEN_RE.findall(str(text).lower())


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


def _resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        user: dict[str, Any] = {}
    elif isinstance(params, dict):
        user = dict(params)
    else:
        raise ValueError("params must be a dict or None")
    unknown = set(user) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(
            f"Unknown bm25_hybrid parameter(s): {sorted(map(str, unknown))}"
        )
    merged = {**_DEFAULTS, **user}
    fusion = merged["fusion"]
    if not isinstance(fusion, str) or fusion != "rrf":
        raise ValueError(f"fusion must be 'rrf', got {fusion!r}")
    candidate_k = _positive_int(merged["candidate_k"], "candidate_k")
    rrf_k = _positive_int(merged["rrf_k"], "rrf_k")
    return {"candidate_k": candidate_k, "rrf_k": rrf_k, "fusion": "rrf"}


def _doc_text(doc: Mapping[str, Any], key: str) -> str:
    value = doc.get(key)
    if value is None:
        return ""
    return str(value)


class BM25HybridEngine(BaseEngine):
    """Flat-L2 vector search fused with BM25Okapi via Reciprocal Rank Fusion."""

    name = "bm25_hybrid"
    supports_metadata_filter = True

    def __init__(self) -> None:
        self._index: faiss.IndexFlatL2 | None = None
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []
        self._doc_ids: list[int] = []
        self._senders_lower: list[str] = []
        self._dates: list[str] = []
        self._dim: int = 0
        self._n_docs: int = 0
        self._params: dict[str, Any] = {}

    def _require_ready(self, action: str) -> None:
        if (
            self._index is None
            or self._bm25 is None
            or self._n_docs == 0
            or len(self._doc_ids) != self._n_docs
        ):
            raise RuntimeError(
                f"{type(self).__name__}.{action}() called before build() or load()"
            )

    def build(
        self,
        vectors: np.ndarray,
        docs: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
    ) -> float:
        if docs is None:
            raise ValueError("bm25_hybrid requires non-empty docs")
        if not isinstance(docs, (list, tuple)):
            raise ValueError("docs must be a list of dicts")
        if len(docs) == 0:
            raise ValueError("bm25_hybrid requires non-empty docs")

        vecs = ensure_vectors(vectors)
        n_docs = int(vecs.shape[0])
        dim = int(vecs.shape[1])
        if len(docs) != n_docs:
            raise ValueError(
                f"docs length ({len(docs)}) must match vectors rows ({n_docs})"
            )
        effective = _resolve_params(params)

        doc_ids: list[int] = []
        senders_lower: list[str] = []
        dates: list[str] = []
        tokenized_corpus: list[list[str]] = []
        for i, doc in enumerate(docs):
            if not isinstance(doc, Mapping):
                raise ValueError(
                    f"docs[{i}] must be a mapping, got {type(doc).__name__}"
                )
            raw_id = doc.get("doc_id", i)
            if raw_id is None:
                raw_id = i
            try:
                doc_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"docs[{i}]['doc_id'] must be an integer, got {raw_id!r}"
                ) from exc
            doc_ids.append(doc_id)
            sender = doc.get("sender")
            senders_lower.append("" if sender is None else str(sender).lower())
            date = doc.get("date")
            dates.append("" if date is None else str(date))
            subject = _doc_text(doc, "subject")
            body = _doc_text(doc, "body")
            tokenized_corpus.append(
                tokenize_text(f"{subject} {body}")
            )

        if not any(tokenized_corpus):
            raise ValueError(
                "bm25_hybrid requires at least one token across documents"
            )

        start = time.perf_counter()
        index = faiss.IndexFlatL2(dim)
        index.add(vecs)
        bm25 = BM25Okapi(tokenized_corpus)
        elapsed = time.perf_counter() - start

        self._index = index
        self._bm25 = bm25
        self._tokenized_corpus = tokenized_corpus
        self._doc_ids = doc_ids
        self._senders_lower = senders_lower
        self._dates = dates
        self._dim = dim
        self._n_docs = n_docs
        self._params = dict(effective)
        return float(elapsed)

    def save(self, path: Path) -> int:
        self._require_ready("save")
        assert self._index is not None
        assert self._bm25 is not None
        out_dir = prepare_save_dir(path)
        write_faiss_index(self._index, out_dir / "index.faiss")
        payload = {
            "tokenized_corpus": self._tokenized_corpus,
            "bm25": self._bm25,
            "doc_ids": self._doc_ids,
            "senders_lower": self._senders_lower,
            "dates": self._dates,
        }
        with (out_dir / "bm25.pkl").open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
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
        with (p / "bm25.pkl").open("rb") as fh:
            payload = pickle.load(fh)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid bm25.pkl payload at {p}")
        required = (
            "tokenized_corpus",
            "bm25",
            "doc_ids",
            "senders_lower",
            "dates",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(f"bm25.pkl at {p} is missing keys: {missing}")
        meta = read_meta(p / "meta.json")
        if meta.get("engine") != self.name:
            raise ValueError(
                f"Engine mismatch in {p}: expected {self.name!r}, "
                f"got {meta.get('engine')!r}"
            )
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
        doc_ids = [int(x) for x in payload["doc_ids"]]
        senders_lower = [str(x) for x in payload["senders_lower"]]
        dates = [str(x) for x in payload["dates"]]
        tokenized_corpus = payload["tokenized_corpus"]
        bm25 = payload["bm25"]
        if not isinstance(tokenized_corpus, list) or not isinstance(
            bm25, BM25Okapi
        ):
            raise ValueError(f"Invalid BM25 artifacts in {p}")
        if (
            len(doc_ids) != n_docs
            or len(senders_lower) != n_docs
            or len(dates) != n_docs
            or len(tokenized_corpus) != n_docs
        ):
            raise ValueError(f"Metadata array length mismatch in {p}")
        effective = _resolve_params(meta.get("params"))

        self._index = index
        self._bm25 = bm25
        self._tokenized_corpus = list(tokenized_corpus)
        self._doc_ids = doc_ids
        self._senders_lower = senders_lower
        self._dates = dates
        self._dim = dim
        self._n_docs = n_docs
        self._params = dict(effective)

    def _evaluate_filter(
        self, filter_dict: dict[str, Any] | None
    ) -> tuple[bool, np.ndarray | None]:
        """Return ``(active, allowed_internal_indices)`` for one query."""
        if filter_dict is None or len(filter_dict) == 0:
            return False, None
        if not isinstance(filter_dict, dict):
            raise ValueError("filter must be a dict or None")
        unknown = set(filter_dict) - _FILTER_KEYS
        if unknown:
            raise ValueError(
                f"Unsupported filter key(s): {sorted(map(str, unknown))}"
            )

        sender_needles: list[str] = []
        for key in ("sender_contains", "sender"):
            value = filter_dict.get(key)
            if value is not None:
                needle = str(value).lower()
                if needle:
                    sender_needles.append(needle)

        lower_bounds: list[str] = []
        upper_bounds: list[str] = []
        for key in ("date_from",):
            value = filter_dict.get(key)
            if value is not None and str(value) != "":
                lower_bounds.append(str(value))
        for key in ("date_to",):
            value = filter_dict.get(key)
            if value is not None and str(value) != "":
                upper_bounds.append(str(value))
        if "date_range" in filter_dict:
            date_range = filter_dict["date_range"]
            if date_range is not None:
                if (
                    not isinstance(date_range, (list, tuple))
                    or len(date_range) != 2
                ):
                    raise ValueError(
                        "date_range must be a 2-element [start, end] sequence"
                    )
                start, end = date_range
                if start is not None and str(start) != "":
                    lower_bounds.append(str(start))
                if end is not None and str(end) != "":
                    upper_bounds.append(str(end))

        lower = max(lower_bounds) if lower_bounds else None
        upper = min(upper_bounds) if upper_bounds else None
        active = bool(sender_needles) or lower is not None or upper is not None
        if not active:
            return False, None

        allowed: list[int] = []
        for i in range(self._n_docs):
            sender = self._senders_lower[i]
            ok = True
            for needle in sender_needles:
                if needle not in sender:
                    ok = False
                    break
            if not ok:
                continue
            if lower is not None or upper is not None:
                date = self._dates[i]
                if not date:
                    continue
                if lower is not None and date < lower:
                    continue
                if upper is not None and date > upper:
                    continue
            allowed.append(i)
        return True, np.asarray(allowed, dtype=np.int64)

    def _vector_candidates(
        self,
        q_vec: np.ndarray,
        search_k: int,
        allowed_idx: np.ndarray | None,
    ) -> list[int]:
        """Return ranked internal vector candidates (best first)."""
        assert self._index is not None
        if search_k <= 0:
            return []
        query = np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32)
        if allowed_idx is None:
            _, indices = self._index.search(query, int(search_k))
            return [
                int(idx) for idx in np.asarray(indices[0], dtype=np.int64)
                if int(idx) >= 0
            ]

        allowed = np.ascontiguousarray(allowed_idx, dtype=np.int64)
        if allowed.size == 0:
            return []
        try:
            if not (
                hasattr(faiss, "SearchParameters")
                and hasattr(faiss, "IDSelectorArray")
            ):
                raise AttributeError("SearchParameters unavailable")
            selector = faiss.IDSelectorArray(allowed)
            search_params = faiss.SearchParameters(sel=selector)
            _, indices = self._index.search(
                query, int(search_k), params=search_params
            )
            return [
                int(idx) for idx in np.asarray(indices[0], dtype=np.int64)
                if int(idx) >= 0
            ]
        except Exception:
            # Safe fallback: reconstruct selected vectors and rank with numpy L2.
            vectors = np.stack(
                [
                    np.asarray(self._index.reconstruct(int(i)), dtype=np.float32)
                    for i in allowed
                ],
                axis=0,
            )
            diffs = vectors - query[0]
            dists = np.einsum("ij,ij->i", diffs, diffs)
            order = np.lexsort((allowed, dists))[: int(search_k)]
            return [
                int(idx) for idx in allowed[order] if int(idx) >= 0
            ]

    def _bm25_candidates(
        self,
        query_text: str | None,
        allowed_idx: np.ndarray | None,
        candidate_k: int,
    ) -> list[int]:
        """Return ranked internal BM25 candidates with strictly positive scores."""
        assert self._bm25 is not None
        tokens = tokenize_text(query_text)
        if not tokens:
            return []
        raw_scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        if allowed_idx is not None:
            if allowed_idx.size == 0:
                return []
            sub_scores = raw_scores[allowed_idx]
            mask = sub_scores > 0.0
            cand_indices = allowed_idx[mask]
            cand_scores = sub_scores[mask]
        else:
            mask = raw_scores > 0.0
            cand_indices = np.flatnonzero(mask).astype(np.int64)
            cand_scores = raw_scores[mask]
        if cand_indices.size == 0:
            return []
        order = np.lexsort((cand_indices, -cand_scores))[: int(candidate_k)]
        return [int(cand_indices[pos]) for pos in order]

    def search(
        self,
        query_vectors: np.ndarray,
        query_texts: list[str] | None = None,
        k: int = 10,
        filters: dict[str, Any] | list[dict[str, Any] | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._require_ready("search")
        assert self._index is not None
        assert self._bm25 is not None
        k_int = validate_k(k)
        qv = ensure_query_vectors(query_vectors, self._dim)
        n_queries = int(qv.shape[0])
        if query_texts is None:
            raise ValueError("bm25_hybrid search requires query_texts")
        if not isinstance(query_texts, (list, tuple)):
            raise ValueError("query_texts must be a list of strings")
        if len(query_texts) != n_queries:
            raise ValueError(
                f"query_texts length ({len(query_texts)}) must match "
                f"query_vectors rows ({n_queries})"
            )
        normalized_filters = normalize_filters(filters, n_queries)

        n_docs = self._n_docs
        candidate_k = int(self._params["candidate_k"])
        rrf_k = int(self._params["rrf_k"])

        out_scores = np.zeros((n_queries, k_int), dtype=np.float32)
        out_indices = np.full((n_queries, k_int), -1, dtype=np.int64)

        for q in range(n_queries):
            active, allowed_idx = self._evaluate_filter(normalized_filters[q])
            if active and (allowed_idx is None or allowed_idx.size == 0):
                continue

            if active:
                assert allowed_idx is not None
                vector_search_k = min(candidate_k, int(allowed_idx.size))
            else:
                vector_search_k = min(candidate_k, n_docs)
            vec_ids = self._vector_candidates(
                qv[q], vector_search_k, allowed_idx if active else None
            )
            bm25_ids = self._bm25_candidates(
                query_texts[q],
                allowed_idx if active else None,
                candidate_k,
            )

            rrf_scores: dict[int, float] = {}
            for rank, doc_idx in enumerate(vec_ids, start=1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (
                    rrf_k + rank
                )
            for rank, doc_idx in enumerate(bm25_ids, start=1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (
                    rrf_k + rank
                )
            if not rrf_scores:
                continue
            fused = sorted(
                rrf_scores.items(), key=lambda item: (-item[1], item[0])
            )[:k_int]
            for slot, (doc_idx, score) in enumerate(fused):
                out_scores[q, slot] = np.float32(score)
                out_indices[q, slot] = np.int64(self._doc_ids[doc_idx])

        return (
            np.ascontiguousarray(out_scores, dtype=np.float32),
            np.ascontiguousarray(out_indices, dtype=np.int64),
        )
