"""Pluggable retrieval engines for the private email retrieval system."""

from __future__ import annotations

from .base import BaseEngine
from .bm25_hybrid import BM25HybridEngine
from .exact import ExactEngine
from .hnsw import HNSWEngine
from .ivf_flat import IVFFlatEngine
from .ivf_pq import IVFPQEngine
from .ivf_sq8 import IVFSQ8Engine

ENGINE_REGISTRY: dict[str, type[BaseEngine]] = {
    "exact": ExactEngine,
    "bm25_hybrid": BM25HybridEngine,
    "hnsw": HNSWEngine,
    "ivf_flat": IVFFlatEngine,
    "ivf_pq": IVFPQEngine,
    "ivf_sq8": IVFSQ8Engine,
}


def create_engine(name: str) -> BaseEngine:
    """Instantiate a registered engine by name."""
    if not isinstance(name, str) or name not in ENGINE_REGISTRY:
        available = sorted(ENGINE_REGISTRY)
        raise ValueError(
            f"Unknown engine name: {name!r}. Available engines: {available}"
        )
    return ENGINE_REGISTRY[name]()


__all__ = [
    "BaseEngine",
    "ExactEngine",
    "BM25HybridEngine",
    "HNSWEngine",
    "IVFFlatEngine",
    "IVFPQEngine",
    "IVFSQ8Engine",
    "ENGINE_REGISTRY",
    "create_engine",
]
