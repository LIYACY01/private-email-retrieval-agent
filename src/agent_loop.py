"""LLM Agent state machine, hardened AST sandbox, and isolated runner (SPEC.md 4.4).

This module implements:
  - A strict AST whitelist (`validate_code_ast`) plus runtime defense-in-depth
    builtins for generated pure-FAISS/NumPy code.
  - A neutral 5-engine menu and compact ``DataProfile`` rendering for V0/V1/V2.
  - Stateless 4-block context reassembly (`build_round_messages`) with
    metric-only, engine-name-free feedback (``<= 600`` chars).
  - Deterministic ``template`` mode (Pydantic v2 + code renderer) and
    ``free`` mode response parsing.
  - A two-stage isolated subprocess bridge (Stage A build / Stage B serve)
    with Ground-Truth isolation and parent-side independent grading.
  - An LLM call wrapper with transient/InfraError stratification and
    ``reasoning_tokens`` extraction.
  - The main ``run_agent`` state machine with atomic trace persistence and
    resume support.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import (  # noqa: E402
    FAILURE_BUCKETS,
    ORACLE_RATIO_THRESHOLD,
    SCENARIOS,
    classify_failure_bucket,
    get_scenario,
    load_pareto_json,
    load_profile_json,
    rank_attempt_key,
    resolve_oracle_qps,
)
from src.engines.base import read_faiss_index, write_faiss_index  # noqa: E402
from src.evaluator import (  # noqa: E402
    DEFAULT_FAISS_OMP_THREADS,
    DEFAULT_FAST_REPS,
    DEFAULT_FAST_THRESHOLD_S,
    DEFAULT_K,
    DEFAULT_MIN_REPS,
    DEFAULT_TIMEOUT_S,
    STDERR_TAIL_CHARS,
    compute_recall_at_k,
    dir_size_mb,
    evaluate_feasibility_reasons,
    get_process_memory_mb,
    validate_pred_indices,
)

# ---------------------------------------------------------------------------
# A. Hardened AST whitelist
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = frozenset(
    {"numpy", "faiss", "math", "time", "json", "typing", "collections", "re"}
)
FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "pickle",
        "io",
        "builtins",
        "inspect",
        "gc",
        "threading",
        "multiprocessing",
        "signal",
        "tempfile",
        "glob",
        "http",
        "ftplib",
        "ssl",
        "codecs",
        "runpy",
        "marshal",
        "shelve",
        "sqlite3",
        "posix",
        "nt",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "__import__",
        "open",
        "compile",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "input",
        "breakpoint",
        "help",
        "memoryview",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
    }
)
FORBIDDEN_ATTRS = frozenset(
    {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "fromfile",
        "tofile",
        "memmap",
        "read_index",
        "write_index",
        "read_index_binary",
        "write_index_binary",
        "read_VectorTransform",
        "write_VectorTransform",
        "read_ProductQuantizer",
        "write_ProductQuantizer",
        "loadtxt",
        "genfromtxt",
        "savetxt",
        "fromregex",
        "frombuffer",
        "tobytes",
        "dump",
        "format_map",
        "system",
        "popen",
        "fdopen",
        "open",
        "eval",
        "exec",
        "unlink",
        "remove",
        "rmdir",
        "mkdir",
        "makedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "read_text",
        "write_text",
        "read_bytes",
        "write_bytes",
        "ctypeslib",
        "f2py",
        "distutils",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
    }
)

_REAL_IMPORT = builtins.__import__
_BANNED_RUNTIME_BUILTINS = (
    "open",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "input",
    "breakpoint",
    "dir",
    "memoryview",
)
_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "RuntimeError",
    "KeyError",
    "IndexError",
    "AttributeError",
    "ArithmeticError",
    "ZeroDivisionError",
    "OverflowError",
    "StopIteration",
    "NotImplementedError",
    "AssertionError",
    "FloatingPointError",
    "LookupError",
)


def _positional_capacity(args: ast.arguments) -> int:
    n = len(getattr(args, "posonlyargs", []) or []) + len(args.args or [])
    if args.vararg is not None:
        return n + 10_000
    return n


def validate_code_ast(
    code: str, *, require_entrypoints: bool = True
) -> tuple[bool, list[str]]:
    """Validate generated code against the hardened AST whitelist."""
    if not isinstance(code, str):
        return False, ["Code must be a string"]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return (
            False,
            [f"SyntaxError: {exc.msg} (line {exc.lineno})"],
        )

    errors: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                root = name.split(".")[0]
                if root not in ALLOWED_IMPORTS or root in FORBIDDEN_MODULES:
                    errors.append(f"Forbidden import: {name}")
                    continue
                for seg in name.split("."):
                    if seg.startswith("__") or seg in FORBIDDEN_ATTRS:
                        errors.append(f"Forbidden import segment: {name}")
                        break
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are forbidden")
                continue
            if not node.module:
                errors.append("ImportFrom is missing a module")
                continue
            root = node.module.split(".")[0]
            if root not in ALLOWED_IMPORTS or root in FORBIDDEN_MODULES:
                errors.append(f"Forbidden import: {node.module}")
                continue
            for alias in node.names:
                nm = alias.name
                if nm == "*":
                    errors.append(f"Star import is forbidden: {node.module}.*")
                elif nm.startswith("__") or nm in FORBIDDEN_ATTRS:
                    errors.append(f"Forbidden imported attribute: {node.module}.{nm}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") or attr in FORBIDDEN_ATTRS:
                errors.append(f"Forbidden attribute access: {attr}")
        elif isinstance(node, ast.Name):
            nm = node.id
            if nm.startswith("__") or nm in FORBIDDEN_NAMES:
                errors.append(f"Forbidden name: {nm}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__"):
                errors.append(f"Forbidden definition name: {node.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Name)
                and func.id == "type"
                and (len(node.args) != 1 or len(node.keywords) > 0)
            ):
                errors.append("Dynamic class creation via 3-arg type() is forbidden")

    if require_entrypoints:
        found_build = False
        found_search = False
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name == "build_index":
                    if _positional_capacity(stmt.args) >= 1:
                        found_build = True
                    else:
                        errors.append(
                            "build_index must accept at least 1 positional argument"
                        )
                elif stmt.name == "search_index":
                    if _positional_capacity(stmt.args) >= 3:
                        found_search = True
                    else:
                        errors.append(
                            "search_index must accept at least 3 positional arguments"
                        )
        if not found_build:
            errors.append("Missing top-level function build_index(vectors)")
        if not found_search:
            errors.append(
                "Missing top-level function search_index(index, query_vectors, k)"
            )

    return (len(errors) == 0, errors)


def _make_safe_import():
    def _safe_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] | list[str] = (),
        level: int = 0,
    ):
        if level and level > 0:
            raise ImportError("Relative imports are forbidden")
        if not name:
            raise ImportError("Empty module name")
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORTS or root in FORBIDDEN_MODULES:
            raise ImportError(f"Forbidden import: {name}")
        for seg in name.split("."):
            if seg.startswith("__") or seg in FORBIDDEN_ATTRS:
                raise ImportError(f"Forbidden import segment: {name}")
        if fromlist:
            for item in fromlist:
                if item == "*":
                    raise ImportError("Star imports are forbidden")
                if item.startswith("__") or item in FORBIDDEN_ATTRS:
                    raise ImportError(f"Forbidden imported attribute: {item}")
        return _REAL_IMPORT(name, globals_, locals_, fromlist, level)

    return _safe_import


def _make_safe_builtins() -> dict[str, Any]:
    """Build a restricted ``__builtins__`` mapping for generated code."""
    safe: dict[str, Any] = {}
    for nm in _SAFE_BUILTIN_NAMES:
        if hasattr(builtins, nm):
            safe[nm] = getattr(builtins, nm)
    safe["__import__"] = _make_safe_import()
    safe["__build_class__"] = builtins.__build_class__
    for banned in _BANNED_RUNTIME_BUILTINS:
        safe.pop(banned, None)
    return safe


# ---------------------------------------------------------------------------
# B. Compact DataProfile & strategy signature
# ---------------------------------------------------------------------------

COMPACT_PROFILE_KEYS = (
    "n_docs",
    "dim",
    "raw_vectors_mb",
    "avg_chars",
    "id_code_density",
    "metadata_completeness",
    "pca_var_ratio_top16",
    "pca_var_ratio_top64",
    "est_intrinsic_dim_90pct",
    "sample_cosine_p50",
    "sample_cosine_p90",
    "sample_cosine_std",
)


def compact_data_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Return only compact profile keys (no dataset name / seed / metadata)."""
    if not isinstance(profile, dict):
        return {}
    return {key: profile[key] for key in COMPACT_PROFILE_KEYS if key in profile}


_CONSTRUCTOR_FAMILIES = (
    ("IndexIVFPQ", "ivf_pq"),
    ("IndexIVFScalarQuantizer", "ivf_sq8"),
    ("IndexIVFFlat", "ivf_flat"),
    ("IndexHNSWFlat", "hnsw"),
    ("IndexFlatL2", "exact"),
    ("IndexFlatIP", "exact"),
)


def _extract_numeric_constants_from_code(code: str) -> list[Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    values: list[Any] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                values.append(val)
    return sorted(values, key=lambda v: (float(v), str(v)))


def _extract_params_from_entry(entry: dict[str, Any]) -> Any:
    """Extract a comparison-usable params signature from a history entry."""
    if not isinstance(entry, dict):
        return None
    if isinstance(entry.get("strategy_params"), (dict, list, tuple)):
        return entry["strategy_params"]
    td = entry.get("template_decision")
    if isinstance(td, dict):
        return {
            "algorithm": td.get("algorithm"),
            "params": td.get("params", {}),
        }
    code = entry.get("rendered_code")
    if isinstance(code, str) and code.strip():
        return {"constants": _extract_numeric_constants_from_code(code)}
    return None


def extract_strategy_signature(
    code_or_decision: str | dict[str, Any], codegen_mode: str
) -> tuple[str, str]:
    """Return ``(family, signature_key)`` for template or free outputs."""
    mode = str(codegen_mode).strip().lower()
    if mode == "template":
        decision: dict[str, Any]
        if isinstance(code_or_decision, dict):
            decision = code_or_decision
        elif hasattr(code_or_decision, "model_dump"):
            decision = code_or_decision.model_dump()
        elif isinstance(code_or_decision, str):
            try:
                parsed = json.loads(code_or_decision)
                decision = parsed if isinstance(parsed, dict) else {}
            except Exception:
                decision = {}
        else:
            decision = {}
        algorithm = str(decision.get("algorithm", "unknown"))
        params = decision.get("params")
        if not isinstance(params, dict):
            params = {}
        family = algorithm
        signature_key = f"{algorithm}:{json.dumps(params, sort_keys=True)}"
        return family, signature_key

    code = str(code_or_decision) if code_or_decision is not None else ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        family = "custom"
        digest = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()[:12]
        return family, f"{family}:{digest}"

    found_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            nm = None
            if isinstance(func, ast.Attribute):
                nm = func.attr
            elif isinstance(func, ast.Name):
                nm = func.id
            if nm:
                found_names.add(nm)

    family = "custom"
    for ctor_name, fam in _CONSTRUCTOR_FAMILIES:
        if ctor_name in found_names:
            family = fam
            break
    dump = ast.dump(tree, annotate_fields=True, include_attributes=False)
    ast_hash = hashlib.sha256(dump.encode("utf-8")).hexdigest()[:12]
    signature_key = f"{family}:{ast_hash}"
    return family, signature_key


# ---------------------------------------------------------------------------
# C. Neutral 5-engine menu & zero-leakage prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a systems engineer who writes compact, reliable Python code for "
    "in-memory vector similarity indexes. "
    "In free mode, output ONLY a single Python code block with the requested "
    "functions and no extra commentary. In template mode, output ONLY a single "
    "JSON object with no extra commentary. "
    "Use pure in-memory FAISS and NumPy only. Do not perform any file I/O. "
    "Do not use dunder names or double-underscore attributes. "
    "Do not import any module outside the allowed list."
)

NEUTRAL_ENGINE_MENU = """\
Candidate index options (all use L2 metric; vectors are L2-normalized float32):

1. exact -- faiss.IndexFlatL2(dim)
   Parameters: none.

2. hnsw -- faiss.IndexHNSWFlat(dim, M, faiss.METRIC_L2)
   Tunable parameters: M, efConstruction, efSearch (all positive integers).
   Set index.hnsw.efConstruction before index.add(vectors).
   Set index.hnsw.efSearch at query time.

3. ivf_flat -- faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)
   quantizer = faiss.IndexFlatL2(dim)
   Tunable parameters: nlist, nprobe (positive integers, nprobe <= nlist).
   Call index.train(vectors) before index.add(vectors).
   Set index.nprobe at query time.

4. ivf_pq -- faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_L2)
   quantizer = faiss.IndexFlatL2(dim)
   Tunable parameters: nlist, m, nbits, nprobe.
   Constraint: dim % m == 0. Call index.train(vectors) before index.add(vectors).
   Set index.nprobe at query time.

5. ivf_sq8 -- faiss.IndexIVFScalarQuantizer(quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
   quantizer = faiss.IndexFlatL2(dim)
   Tunable parameters: nlist, nprobe (positive integers, nprobe <= nlist).
   Call index.train(vectors) before index.add(vectors).
   Set index.nprobe at query time.

Notes:
- Always use faiss.METRIC_L2.
- For inverted-file options, call index.train(...) before index.add(...).
- The index is serialized via write_index/read_index between the build process
  and the serving process. Therefore query-time attributes (for example
  index.nprobe or index.hnsw.efSearch) MUST be set inside search_index.
"""

FORBIDDEN_RECOMMENDATION_TERMS = (
    "exact",
    "hnsw",
    "ivf_flat",
    "ivf_pq",
    "ivf_sq8",
    "indexflat",
    "indexhnsw",
    "indexivf",
    "scalarquantizer",
    "ivfpq",
    "ivfflat",
    "sq8",
    "bm25",
)

FEEDBACK_MAX_CHARS = 600


def _has_forbidden_recommendation_term(text: str) -> bool:
    low = str(text).lower()
    return any(term in low for term in FORBIDDEN_RECOMMENDATION_TERMS)


# ---------------------------------------------------------------------------
# D. Context management & metric-only feedback
# ---------------------------------------------------------------------------

_WIN_ABS_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/\s:\"']+\\)+")
_WIN_FWD_PATH_RE = re.compile(r"[A-Za-z]:/(?:[^/\s:\"']+/)+")
_POSIX_ABS_PATH_RE = re.compile(r"(?<![\w:])/(?:[^\s/\"'():,]+/)+")


def sanitize_trace_text(text: str) -> str:
    """Strip absolute local path prefixes so traces never leak host paths."""
    if text is None:
        return ""
    s = str(text)
    repo_str = str(REPO_ROOT)
    if repo_str:
        s = s.replace(repo_str + os.sep, "")
        s = s.replace(repo_str + "/", "")
        s = s.replace(repo_str, ".")
    s = _WIN_ABS_PATH_RE.sub("", s)
    s = _WIN_FWD_PATH_RE.sub("", s)
    s = _POSIX_ABS_PATH_RE.sub("", s)
    return s


def _fmt_optional(value: Any, digits: int = 2) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(f):
        return "n/a"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f"{f:.{digits}f}"


def _fmt_limit(value: Any) -> str:
    if value is None:
        return "unbounded"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isinf(f) and f > 0:
        return "unbounded"
    return f"{f:.4f}"


def format_metric_only_feedback(
    bucket: str,
    bucket_detail: str,
    metrics: dict[str, Any] | None,
    *,
    max_chars: int = FEEDBACK_MAX_CHARS,
) -> str:
    """Format concise metric-only feedback (<= max_chars, no engine names)."""
    metrics = metrics if isinstance(metrics, dict) else {}
    bucket_s = str(bucket)
    recall = metrics.get("recall_at_10")
    if recall is None:
        recall = metrics.get("recall_at_k")
    mem = metrics.get("serving_peak_wset_mb")
    build_s = metrics.get("build_time_s")
    qps = metrics.get("effective_qps")
    thresholds = metrics.get("thresholds")
    if not isinstance(thresholds, dict):
        thresholds = {}

    if bucket_s in ("MEMORY_EXCEEDED", "RECALL_BELOW_TARGET", "SUBOPTIMAL_PARAMS"):
        parts: list[str] = [f"Bucket: {bucket_s}."]
        detail_s = sanitize_trace_text(str(bucket_detail or "")).strip()
        if detail_s and not _has_forbidden_recommendation_term(detail_s):
            parts.append(detail_s.rstrip(".") + ".")
        else:
            r_t = thresholds.get("r_target")
            m_l = thresholds.get("m_limit")
            b_l = thresholds.get("b_limit")
            if bucket_s == "MEMORY_EXCEEDED" and mem is not None and m_l is not None:
                parts.append(
                    f"serving_peak_wset_mb={_fmt_optional(mem)} > {_fmt_optional(m_l)} MB."
                )
            elif (
                bucket_s == "RECALL_BELOW_TARGET"
                and recall is not None
                and r_t is not None
            ):
                parts.append(
                    f"Recall@10={_fmt_optional(recall, 4)} < {_fmt_optional(r_t, 4)}."
                )
            elif bucket_s == "SUBOPTIMAL_PARAMS":
                if build_s is not None and b_l is not None and b_l != math.inf:
                    parts.append(
                        f"build_time_s={_fmt_optional(build_s, 4)} > {_fmt_optional(b_l, 4)}."
                    )
                if qps is not None and thresholds.get("oracle_best_feasible_qps"):
                    ov = float(thresholds["oracle_best_feasible_qps"])
                    if ov > 0 and float(qps) < 0.5 * ov:
                        parts.append(
                            f"effective_qps={_fmt_optional(qps)} is below half of the target throughput."
                        )
        parts.append(
            "metrics: "
            f"Recall@10={_fmt_optional(recall, 4)}, "
            f"serving_peak_wset_mb={_fmt_optional(mem)}, "
            f"build_time_s={_fmt_optional(build_s, 4)}, "
            f"effective_qps={_fmt_optional(qps)}."
        )
        text = " ".join(parts)
        text = sanitize_trace_text(text)
        if _has_forbidden_recommendation_term(text):
            text = (
                f"Bucket: {bucket_s}. "
                f"metrics: Recall@10={_fmt_optional(recall, 4)}, "
                f"serving_peak_wset_mb={_fmt_optional(mem)}, "
                f"build_time_s={_fmt_optional(build_s, 4)}, "
                f"effective_qps={_fmt_optional(qps)}."
            )
        if len(text) > max_chars:
            text = text[: max_chars]
        return text

    # SYNTAX_OR_API_ERROR (and any other status): concise status + sanitized error
    status = metrics.get("status") or bucket_s
    err_src = (
        bucket_detail
        if bucket_detail not in (None, "")
        else metrics.get("error") or ""
    )
    err_s = sanitize_trace_text(str(err_src)).strip().replace("\n", " ")
    err_s = re.sub(r"\s+", " ", err_s)
    text = f"Status: {status}. Error: {err_s}" if err_s else f"Status: {status}."
    if len(text) > max_chars:
        text = text[: max_chars]
    return text


def _anti_deadlock_triggered(history: list[dict[str, Any]] | None) -> bool:
    if not history or len(history) < 2:
        return False
    last = history[-1] if isinstance(history[-1], dict) else {}
    prev = history[-2] if isinstance(history[-2], dict) else {}
    key_last = last.get("strategy_key")
    key_prev = prev.get("strategy_key")
    if key_last and key_prev and key_last == key_prev:
        return True
    fam_last = last.get("strategy_family")
    fam_prev = prev.get("strategy_family")
    if fam_last and fam_last == fam_prev:
        params_last = _extract_params_from_entry(last)
        params_prev = _extract_params_from_entry(prev)
        if params_last is not None and params_prev is not None:
            if params_last == params_prev:
                if fam_last != "custom" or params_last not in ({}, {"constants": []}):
                    return True
    return False


def _constraints_block(constraints: dict[str, Any]) -> str:
    lines = [
        "Constraints:",
        f"- n_docs = {constraints.get('n_docs')}",
        f"- dim = {constraints.get('dim')}",
        f"- k = {constraints.get('k')}",
        f"- r_target (Recall@10 must be >=) = {constraints.get('r_target')}",
        f"- m_limit (serving peak memory must be <=, MB) = "
        f"{_fmt_limit(constraints.get('m_limit'))}",
        f"- b_limit (build time must be <=, s) = "
        f"{_fmt_limit(constraints.get('b_limit'))}",
    ]
    return "\n".join(lines)


def _output_contract(codegen_mode: str) -> str:
    if str(codegen_mode).strip().lower() == "template":
        return (
            "Output contract:\n"
            "Return ONLY one JSON object with exactly these keys:\n"
            '{"algorithm": one of "exact" | "hnsw" | "ivf_flat" | "ivf_pq" | "ivf_sq8", '
            '"params": {string: integer}, "reasoning": "short string"}\n'
            "Do not add extra keys."
        )
    return (
        "Output contract:\n"
        "Return ONLY one Python code block with top-level functions:\n"
        "  def build_index(vectors): builds and returns a faiss.Index in memory\n"
        "  def search_index(index, query_vectors, k): returns an int64 array of "
        "shape (n_queries, k), or a (scores, indices) 2-tuple whose indices array "
        "is int64\n"
        "Allowed imports only: numpy, faiss, math, time, json, typing, "
        "collections, re. Use pure in-memory FAISS/NumPy. No file I/O, no "
        "double-underscore names or attributes."
    )


def _ledger_row(entry: dict[str, Any]) -> str:
    rnd = entry.get("round", "?")
    strategy = entry.get("strategy_key") or entry.get("strategy_family") or "n/a"
    if isinstance(strategy, str) and len(strategy) > 80:
        strategy = strategy[:77] + "..."
    bucket = entry.get("bucket", "n/a")
    metrics = entry.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    recall = metrics.get("recall_at_10")
    if recall is None:
        recall = metrics.get("recall_at_k")
    mem = metrics.get("serving_peak_wset_mb")
    build_s = metrics.get("build_time_s")
    qps = metrics.get("effective_qps")
    return (
        f"| {rnd} | {strategy} | {bucket} | {_fmt_optional(recall, 4)} | "
        f"{_fmt_optional(mem)} | {_fmt_optional(build_s, 4)} | "
        f"{_fmt_optional(qps)} |"
    )


def build_round_messages(
    mode: str,
    codegen_mode: str,
    constraints: dict[str, Any],
    profile: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
    best_so_far: dict[str, Any] | None = None,
    round_idx: int | None = None,
) -> list[dict[str, str]]:
    """Stateless 4-block reassembly; returns fresh system/user messages."""
    canonical = normalize_mode(mode)
    cg = str(codegen_mode).strip().lower()
    hist = list(history or [])
    t = int(round_idx) if round_idx is not None else len(hist) + 1

    blocks: list[str] = []

    # Block 1: fixed base + constraints + optional compact DataProfile + spec
    base_parts = [
        "Task: design and implement the best in-memory vector index for the "
        "given constraints. Maximize effective QPS while satisfying all hard "
        "constraints.",
        _constraints_block(constraints),
        "Engine menu:\n" + NEUTRAL_ENGINE_MENU.strip(),
    ]
    if canonical in ("V1", "V1_resample5", "V2") and isinstance(profile, dict):
        compact = compact_data_profile(profile)
        base_parts.append(
            "Data profile (JSON):\n" + json.dumps(compact, sort_keys=True)
        )
    base_parts.append(_output_contract(cg))
    blocks.append("\n\n".join(base_parts))

    if canonical == "V2":
        # Block 2: rounds 1 .. t-2 ledger table
        if len(hist) >= 2:
            ledger = [
                "Attempt ledger (earlier rounds):",
                "| Round | Strategy | Bucket | Recall@10 | PeakMem(MB) | Build(s) | QPS |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
            for entry in hist[:-1]:
                ledger.append(_ledger_row(entry))
            blocks.append("\n".join(ledger))

        # Block 3: most recent round t-1 full output + metric-only feedback
        if len(hist) >= 1:
            last = hist[-1]
            last_round = last.get("round", t - 1)
            if cg == "template":
                td = last.get("template_decision")
                if td is not None:
                    payload = json.dumps(td, sort_keys=True, ensure_ascii=False)
                else:
                    payload = str(last.get("response_content") or "")
                recent = (
                    f"Most recent attempt (round {last_round}, JSON):\n"
                    f"```json\n{payload}\n```"
                )
            else:
                code = last.get("rendered_code")
                if code is None:
                    code = last.get("response_content") or ""
                recent = (
                    f"Most recent attempt (round {last_round}, code):\n"
                    f"```python\n{code}\n```"
                )
            feedback = last.get("feedback_sent_to_next_round")
            if feedback is None:
                feedback = format_metric_only_feedback(
                    str(last.get("bucket", "")),
                    str(last.get("bucket_detail", "")),
                    last.get("metrics") if isinstance(last.get("metrics"), dict) else {},
                    max_chars=FEEDBACK_MAX_CHARS,
                )
            feedback = str(feedback)[:FEEDBACK_MAX_CHARS]
            recent += f"\nFeedback on round {last_round}:\n{feedback}"
            blocks.append(recent)

        # Block 4: best-so-far anchor & anti-deadlock nudge
        block4_parts: list[str] = []
        if isinstance(best_so_far, dict):
            bm = best_so_far.get("metrics")
            if not isinstance(bm, dict):
                bm = {}
            recall = bm.get("recall_at_10", bm.get("recall_at_k"))
            mem = bm.get("serving_peak_wset_mb")
            build_s = bm.get("build_time_s")
            fqps = best_so_far.get("feasible_qps")
            block4_parts.append(
                "Best-so-far: "
                f"round={best_so_far.get('round')}, "
                f"strategy={best_so_far.get('strategy_key') or best_so_far.get('strategy_family')}, "
                f"bucket={best_so_far.get('bucket')}, "
                f"recall={_fmt_optional(recall, 4)}, "
                f"peak_mem_mb={_fmt_optional(mem)}, "
                f"build_s={_fmt_optional(build_s, 4)}, "
                f"feasible_qps={_fmt_optional(fqps)}"
            )
        if _anti_deadlock_triggered(hist):
            block4_parts.append(
                "ANTI-DEADLOCK: Your last 2 attempts used the exact same "
                "configuration. You MUST change the index configuration or "
                "parameters substantially in this round."
            )
        if block4_parts:
            blocks.append("\n".join(block4_parts))

    user_content = "\n\n".join(blocks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# E. Template mode (Pydantic v2 + deterministic renderer)
# ---------------------------------------------------------------------------


class TemplateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: Literal["exact", "hnsw", "ivf_flat", "ivf_pq", "ivf_sq8"]
    params: dict[str, StrictInt] = Field(default_factory=dict)
    reasoning: str = ""


def _template_int_param(params: dict[str, Any], key: str) -> int:
    if key not in params:
        raise ValueError(f"Missing required parameter: {key}")
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Parameter {key} must be an integer, got {value!r}")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"Parameter {key} must be >= 1, got {ival}")
    return ival


def validate_template_params(
    decision: TemplateDecision, *, dim: int, n_docs: int
) -> None:
    """Strict per-algorithm key & bound checks matching ``src/engines/*.py``."""
    if not isinstance(decision, TemplateDecision):
        if isinstance(decision, dict):
            decision = TemplateDecision.model_validate(decision)
        elif hasattr(decision, "model_dump"):
            decision = TemplateDecision.model_validate(decision.model_dump())
        else:
            raise ValueError("decision must be a TemplateDecision")

    algo = decision.algorithm
    params: dict[str, Any] = dict(decision.params or {})
    dim_i = int(dim)
    n_docs_i = int(n_docs)

    for key, value in params.items():
        if isinstance(value, bool):
            raise ValueError(f"Parameter {key} must not be a boolean")
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"Parameter {key} must be an integer, got {value!r}")

    if algo == "exact":
        if params:
            raise ValueError(
                f"exact accepts no parameters, got: {sorted(map(str, params))}"
            )
        return

    if algo == "hnsw":
        expected = {"M", "efConstruction", "efSearch"}
        _check_param_keys(params, expected, "hnsw")
        for key in ("M", "efConstruction", "efSearch"):
            _template_int_param(params, key)
        return

    if algo in ("ivf_flat", "ivf_sq8"):
        expected = {"nlist", "nprobe"}
        _check_param_keys(params, expected, algo)
        nlist = _template_int_param(params, "nlist")
        nprobe = _template_int_param(params, "nprobe")
        if nlist > n_docs_i:
            raise ValueError(f"nlist ({nlist}) must be <= n_docs ({n_docs_i})")
        if nprobe > nlist:
            raise ValueError(f"nprobe ({nprobe}) must be <= nlist ({nlist})")
        if not (1 <= nprobe <= nlist <= n_docs_i):
            raise ValueError(
                f"Require 1 <= nprobe <= nlist <= n_docs, got nprobe={nprobe}, "
                f"nlist={nlist}, n_docs={n_docs_i}"
            )
        return

    if algo == "ivf_pq":
        expected = {"nlist", "m", "nbits", "nprobe"}
        _check_param_keys(params, expected, "ivf_pq")
        nlist = _template_int_param(params, "nlist")
        m = _template_int_param(params, "m")
        nbits = _template_int_param(params, "nbits")
        nprobe = _template_int_param(params, "nprobe")
        if dim_i <= 0 or dim_i % m != 0:
            raise ValueError(f"m ({m}) must divide vector dimension ({dim_i})")
        if not (1 <= nbits <= 16):
            raise ValueError(f"nbits must be in [1, 16], got {nbits}")
        min_docs = 1 << nbits
        if n_docs_i < min_docs:
            raise ValueError(
                f"n_docs ({n_docs_i}) must be >= 2**nbits ({min_docs})"
            )
        if nlist > n_docs_i:
            raise ValueError(f"nlist ({nlist}) must be <= n_docs ({n_docs_i})")
        if nprobe > nlist:
            raise ValueError(f"nprobe ({nprobe}) must be <= nlist ({nlist})")
        return

    raise ValueError(f"Unsupported algorithm: {algo}")


def _check_param_keys(params: dict[str, Any], expected: set[str], algo: str) -> None:
    keys = set(params)
    missing = expected - keys
    extra = keys - expected
    if missing:
        raise ValueError(f"Missing parameter(s) for {algo}: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unknown parameter(s) for {algo}: {sorted(map(str, extra))}")


def _extract_balanced_json(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)```", re.DOTALL)


def parse_template_response(
    text: str, *, dim: int, n_docs: int
) -> tuple[TemplateDecision | None, str | None]:
    """Extract and validate a TemplateDecision JSON object from LLM text."""
    if not isinstance(text, str) or not text.strip():
        return None, "Empty response; expected a JSON object"
    raw = text.strip()
    candidates: list[str] = []
    for m in re.finditer(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    for m in _FENCE_RE.finditer(text):
        candidates.append(m.group(2).strip())
    candidates.append(raw)
    balanced = _extract_balanced_json(text)
    if balanced:
        candidates.append(balanced)

    seen: set[str] = set()
    last_err: str | None = None
    for cand in candidates:
        cand = cand.strip()
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            decision = TemplateDecision.model_validate_json(cand)
        except Exception as exc:
            last_err = sanitize_trace_text(str(exc))[:400]
            continue
        try:
            validate_template_params(decision, dim=dim, n_docs=n_docs)
        except Exception as exc:
            last_err = sanitize_trace_text(str(exc))[:400]
            continue
        return decision, None
    return None, last_err or "Could not parse a valid JSON template decision"


def render_template_code(decision: TemplateDecision) -> str:
    """Deterministically render a pure-FAISS Python script for a decision."""
    if not isinstance(decision, TemplateDecision):
        decision = TemplateDecision.model_validate(decision)
    algo = decision.algorithm
    params = dict(decision.params)

    header = "import faiss\nimport numpy as np\n"
    helper = (
        "\n\ndef _pad_to_k(indices, k):\n"
        "    kk = int(indices.shape[1])\n"
        "    if kk == int(k):\n"
        "        return indices\n"
        "    out = np.full((indices.shape[0], int(k)), -1, dtype=np.int64)\n"
        "    take = int(min(kk, int(k)))\n"
        "    out[:, :take] = indices[:, :take]\n"
        "    return out\n"
    )

    if algo == "exact":
        body = (
            "\n\ndef build_index(vectors):\n"
            "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
            "    dim = int(x.shape[1])\n"
            "    index = faiss.IndexFlatL2(dim)\n"
            "    index.add(x)\n"
            "    return index\n"
            "\n\ndef search_index(index, query_vectors, k):\n"
            "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
            "    kk = int(min(int(k), int(index.ntotal)))\n"
            "    _distances, indices = index.search(q, kk)\n"
            "    indices = np.asarray(indices, dtype=np.int64)\n"
            "    return _pad_to_k(indices, int(k))\n"
        )
        return header + helper + body

    if algo == "hnsw":
        m_val = int(params["M"])
        efc = int(params["efConstruction"])
        efs = int(params["efSearch"])
        body = (
            f"\n\nHNSW_M = {m_val}\n"
            f"HNSW_EF_CONSTRUCTION = {efc}\n"
            f"HNSW_EF_SEARCH = {efs}\n"
            "\n\ndef build_index(vectors):\n"
            "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
            "    dim = int(x.shape[1])\n"
            "    index = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_L2)\n"
            "    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION\n"
            "    index.add(x)\n"
            "    return index\n"
            "\n\ndef search_index(index, query_vectors, k):\n"
            "    index.hnsw.efSearch = HNSW_EF_SEARCH\n"
            "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
            "    kk = int(min(int(k), int(index.ntotal)))\n"
            "    _distances, indices = index.search(q, kk)\n"
            "    indices = np.asarray(indices, dtype=np.int64)\n"
            "    return _pad_to_k(indices, int(k))\n"
        )
        return header + helper + body

    if algo == "ivf_flat":
        nlist = int(params["nlist"])
        nprobe = int(params["nprobe"])
        body = (
            f"\n\nIVF_NLIST = {nlist}\n"
            f"IVF_NPROBE = {nprobe}\n"
            "\n\ndef build_index(vectors):\n"
            "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
            "    dim = int(x.shape[1])\n"
            "    quantizer = faiss.IndexFlatL2(dim)\n"
            "    index = faiss.IndexIVFFlat(quantizer, dim, IVF_NLIST, faiss.METRIC_L2)\n"
            "    index.train(x)\n"
            "    index.add(x)\n"
            "    return index\n"
            "\n\ndef search_index(index, query_vectors, k):\n"
            "    index.nprobe = IVF_NPROBE\n"
            "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
            "    kk = int(min(int(k), int(index.ntotal)))\n"
            "    _distances, indices = index.search(q, kk)\n"
            "    indices = np.asarray(indices, dtype=np.int64)\n"
            "    return _pad_to_k(indices, int(k))\n"
        )
        return header + helper + body

    if algo == "ivf_pq":
        nlist = int(params["nlist"])
        m_val = int(params["m"])
        nbits = int(params["nbits"])
        nprobe = int(params["nprobe"])
        body = (
            f"\n\nIVF_NLIST = {nlist}\n"
            f"PQ_M = {m_val}\n"
            f"PQ_NBITS = {nbits}\n"
            f"IVF_NPROBE = {nprobe}\n"
            "\n\ndef build_index(vectors):\n"
            "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
            "    dim = int(x.shape[1])\n"
            "    quantizer = faiss.IndexFlatL2(dim)\n"
            "    index = faiss.IndexIVFPQ(quantizer, dim, IVF_NLIST, PQ_M, PQ_NBITS, faiss.METRIC_L2)\n"
            "    index.train(x)\n"
            "    index.add(x)\n"
            "    return index\n"
            "\n\ndef search_index(index, query_vectors, k):\n"
            "    index.nprobe = IVF_NPROBE\n"
            "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
            "    kk = int(min(int(k), int(index.ntotal)))\n"
            "    _distances, indices = index.search(q, kk)\n"
            "    indices = np.asarray(indices, dtype=np.int64)\n"
            "    return _pad_to_k(indices, int(k))\n"
        )
        return header + helper + body

    # ivf_sq8
    nlist = int(params["nlist"])
    nprobe = int(params["nprobe"])
    body = (
        f"\n\nIVF_NLIST = {nlist}\n"
        f"IVF_NPROBE = {nprobe}\n"
        "\n\ndef build_index(vectors):\n"
        "    x = np.ascontiguousarray(vectors, dtype=np.float32)\n"
        "    dim = int(x.shape[1])\n"
        "    quantizer = faiss.IndexFlatL2(dim)\n"
        "    index = faiss.IndexIVFScalarQuantizer(\n"
        "        quantizer, dim, IVF_NLIST, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2\n"
        "    )\n"
        "    index.train(x)\n"
        "    index.add(x)\n"
        "    return index\n"
        "\n\ndef search_index(index, query_vectors, k):\n"
        "    index.nprobe = IVF_NPROBE\n"
        "    q = np.ascontiguousarray(query_vectors, dtype=np.float32)\n"
        "    kk = int(min(int(k), int(index.ntotal)))\n"
        "    _distances, indices = index.search(q, kk)\n"
        "    indices = np.asarray(indices, dtype=np.int64)\n"
        "    return _pad_to_k(indices, int(k))\n"
    )
    return header + helper + body


def parse_free_response(text: str) -> tuple[str | None, str | None]:
    """Extract a ``build_index`` + ``search_index`` script from LLM text."""
    if not isinstance(text, str) or not text.strip():
        return None, "Could not find build_index and search_index definitions"
    blocks: list[tuple[str, str]] = []
    for m in _FENCE_RE.finditer(text):
        lang = (m.group(1) or "").strip().lower()
        blocks.append((lang, m.group(2)))
    for lang, body in blocks:
        if lang in ("python", "py", "python3"):
            if "def build_index" in body and "def search_index" in body:
                return body.strip(), None
    for _lang, body in blocks:
        if "def build_index" in body and "def search_index" in body:
            return body.strip(), None
    if "def build_index" in text and "def search_index" in text:
        return text.strip(), None
    return None, "Could not find build_index and search_index definitions"


# ---------------------------------------------------------------------------
# F. Two-stage isolated subprocess bridge
# ---------------------------------------------------------------------------


def _extract_indices_from_ret(ret: Any) -> np.ndarray:
    """Extract integer indices from either a 2D array or (scores, indices)."""
    candidate: Any = ret
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        try:
            first_arr = np.asarray(ret[0])
            second_arr = np.asarray(ret[1])
            if first_arr.ndim == 2 and second_arr.ndim == 2:
                candidate = ret[1]
        except Exception:
            candidate = ret
    arr = np.asarray(candidate)
    if arr.ndim != 2:
        raise ValueError(
            f"search output indices must be 2D, got shape {tuple(arr.shape)}"
        )
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"search output indices must have integer dtype, got {arr.dtype}"
        )
    return arr.astype(np.int64, copy=False)


def _exec_generated(code_path: Path) -> dict[str, Any]:
    code = Path(code_path).read_text(encoding="utf-8")
    ok, errs = validate_code_ast(code, require_entrypoints=True)
    if not ok:
        raise ValueError("AST validation failed: " + "; ".join(errs))
    ns: dict[str, Any] = {
        "__builtins__": _make_safe_builtins(),
        "__name__": "generated_code",
    }
    compiled = compile(code, "<generated_code>", "exec")
    exec(compiled, ns)
    if not callable(ns.get("build_index")) or not callable(ns.get("search_index")):
        raise ValueError("Generated code did not define required entrypoints")
    return ns


def _bridge_worker_build(config: dict[str, Any]) -> dict[str, Any]:
    """Stage A: build generated index in a clean subprocess and serialize."""
    if "gt_path" in config:
        raise ValueError("build worker must never receive gt_path")
    import faiss

    t_wall0 = time.perf_counter()
    ns = _exec_generated(Path(config["code_path"]))
    vectors_path = Path(config["vectors_path"])
    index_path = Path(config["index_path"])

    vectors = np.ascontiguousarray(np.load(vectors_path), dtype=np.float32)
    n_docs = int(vectors.shape[0])
    dim = int(vectors.shape[1])

    t0 = time.perf_counter()
    index = ns["build_index"](vectors.copy())
    build_time_s = time.perf_counter() - t0

    if not isinstance(index, faiss.Index):
        raise ValueError(
            f"build_index must return a faiss.Index, got {type(index).__name__}"
        )
    if int(index.ntotal) != n_docs:
        raise ValueError(
            f"Index ntotal mismatch: expected {n_docs}, got {int(index.ntotal)}"
        )
    if int(index.d) != dim:
        raise ValueError(
            f"Index dimension mismatch: expected {dim}, got {int(index.d)}"
        )

    write_faiss_index(index, index_path)
    mem = get_process_memory_mb()
    disk_bytes = int(index_path.stat().st_size) if index_path.is_file() else 0
    return {
        "ok": True,
        "status": "OK",
        "stage": "build",
        "build_time_s": round(float(build_time_s), 6),
        "build_peak_wset_mb": mem["peak_wset_mb"],
        "build_end_rss_mb": mem["rss_mb"],
        "index_disk_bytes": disk_bytes,
        "index_disk_mb": round(float(disk_bytes) / (1024.0 * 1024.0), 4),
        "n_docs": n_docs,
        "dim": dim,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _bridge_worker_serve(config: dict[str, Any]) -> dict[str, Any]:
    """Stage B: clean serving subprocess; never receives raw vectors or GT."""
    if "vectors_path" in config:
        raise ValueError("serve worker must never receive vectors_path")
    if "gt_path" in config:
        raise ValueError("serve worker must never receive gt_path (GT isolation)")
    import faiss

    omp_threads = int(config.get("omp_threads", DEFAULT_FAISS_OMP_THREADS))
    if omp_threads > 0:
        faiss.omp_set_num_threads(omp_threads)

    t_wall0 = time.perf_counter()
    ns = _exec_generated(Path(config["code_path"]))
    # Noise floor right after imports and definitions, BEFORE index load.
    base_wset_mb = get_process_memory_mb()["rss_mb"]

    index_path = Path(config["index_path"])
    query_vec_path = Path(config["query_vec_path"])
    pred_indices_path_raw = config.get("pred_indices_path")
    k = int(config.get("k", DEFAULT_K))
    min_reps = int(config.get("min_reps", DEFAULT_MIN_REPS))
    fast_reps = int(config.get("fast_reps", DEFAULT_FAST_REPS))
    fast_threshold_s = float(config.get("fast_threshold_s", DEFAULT_FAST_THRESHOLD_S))

    t_load0 = time.perf_counter()
    index = read_faiss_index(index_path)
    load_time_s = time.perf_counter() - t_load0
    after_load_rss_mb = get_process_memory_mb()["rss_mb"]

    query_vectors = np.ascontiguousarray(np.load(query_vec_path), dtype=np.float32)
    n_queries, dim = int(query_vectors.shape[0]), int(query_vectors.shape[1])
    if n_queries < 1:
        raise ValueError("query_vectors is empty")

    search_fn = ns["search_index"]

    # Warmup with synthetic random unit vectors unrelated to the queries.
    rng = np.random.default_rng(20261230)
    warmup_q = rng.normal(size=(min(16, n_queries), dim)).astype(np.float32)
    warmup_q /= np.maximum(np.linalg.norm(warmup_q, axis=1, keepdims=True), 1e-12)
    warmup_q = np.ascontiguousarray(warmup_q, dtype=np.float32)
    _ = _extract_indices_from_ret(search_fn(index, warmup_q, k))

    elapsed_list: list[float] = []
    canonical_indices: np.ndarray | None = None

    def _run_one_rep(rep_idx: int) -> float:
        nonlocal canonical_indices
        if rep_idx == 0:
            q_batch = np.ascontiguousarray(query_vectors.copy(), dtype=np.float32)
            ts0 = time.perf_counter()
            ret = search_fn(index, q_batch, k)
            dt = time.perf_counter() - ts0
            canonical_indices = _extract_indices_from_ret(ret)
            return dt
        perm = rng.permutation(n_queries)
        q_batch = np.ascontiguousarray(query_vectors[perm].copy(), dtype=np.float32)
        ts0 = time.perf_counter()
        ret = search_fn(index, q_batch, k)
        dt = time.perf_counter() - ts0
        _extract_indices_from_ret(ret)
        return dt

    for rep_i in range(max(1, min_reps)):
        elapsed_list.append(_run_one_rep(rep_i))

    if (sum(elapsed_list) / len(elapsed_list)) < fast_threshold_s and fast_reps > len(
        elapsed_list
    ):
        for rep_i in range(len(elapsed_list), fast_reps):
            elapsed_list.append(_run_one_rep(rep_i))

    assert canonical_indices is not None
    avg_search_s = sum(elapsed_list) / float(len(elapsed_list))
    effective_qps = float(n_queries) / max(avg_search_s, 1e-12)

    if pred_indices_path_raw:
        pred_path = Path(pred_indices_path_raw)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(pred_path, canonical_indices)

    end_mem = get_process_memory_mb()
    serving_peak_wset_mb = end_mem["peak_wset_mb"]
    serving_end_rss_mb = end_mem["rss_mb"]
    serving_wset_delta_mb = round(serving_end_rss_mb - base_wset_mb, 3)
    serving_peak_delta_mb = round(serving_peak_wset_mb - base_wset_mb, 3)
    disk_mb = round(float(index_path.stat().st_size) / (1024.0 * 1024.0), 4)

    return {
        "ok": True,
        "status": "OK",
        "stage": "serve",
        "loaded_raw_vectors": False,
        "loaded_gt": False,
        "omp_threads": omp_threads,
        "n_queries": n_queries,
        "k": k,
        "search_reps": len(elapsed_list),
        "load_time_s": round(load_time_s, 6),
        "avg_search_s": round(avg_search_s, 6),
        "effective_qps": round(effective_qps, 2),
        "base_wset_mb": base_wset_mb,
        "after_load_rss_mb": after_load_rss_mb,
        "serving_end_rss_mb": serving_end_rss_mb,
        "serving_peak_wset_mb": serving_peak_wset_mb,
        "serving_wset_delta_mb": serving_wset_delta_mb,
        "serving_peak_delta_mb": serving_peak_delta_mb,
        "index_disk_mb": disk_mb,
        "wall_time_s": round(time.perf_counter() - t_wall0, 4),
    }


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _read_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _run_bridge_subprocess(
    worker_mode: str,
    config: dict[str, Any],
    *,
    run_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    cfg_path = run_dir / f"{worker_mode}_config.json"
    res_path = run_dir / f"{worker_mode}_result.json"
    _write_json_file(cfg_path, config)

    env = os.environ.copy()
    for env_key in list(env):
        upper_key = env_key.upper()
        if any(
            tok in upper_key
            for tok in ("API_KEY", "SECRET", "ACCESS_TOKEN", "AUTH_TOKEN", "PASSWORD")
        ):
            env.pop(env_key, None)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = (
        f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
    )
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bridge-worker",
        worker_mode,
        "--config",
        str(cfg_path),
        "--result",
        str(res_path),
    ]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stderr = sanitize_trace_text(str(exc.stderr or ""))[-STDERR_TAIL_CHARS:]
        return {
            "ok": False,
            "status": "TIMEOUT",
            "stage": worker_mode,
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "error": f"{worker_mode} stage timed out after {timeout_s:.1f}s",
            "stderr_tail": stderr,
        }

    wall_s = round(time.perf_counter() - t0, 4)
    if res_path.is_file():
        try:
            payload = _read_json_file(res_path)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            payload.setdefault("wall_time_s", wall_s)
            if proc.returncode != 0:
                payload["ok"] = False
                payload.setdefault("status", "ERROR")
            return payload

    return {
        "ok": False,
        "status": "TIMEOUT" if proc.returncode == -1 else "ERROR",
        "stage": worker_mode,
        "returncode": int(proc.returncode),
        "wall_time_s": wall_s,
        "error": sanitize_trace_text(
            f"{worker_mode} subprocess exited with code {proc.returncode}"
        ),
        "stderr_tail": sanitize_trace_text(proc.stderr or "")[-STDERR_TAIL_CHARS:],
    }


def _default_agent_tmp_root() -> Path:
    return REPO_ROOT / ".local_data" / "agent_eval_tmp"


def evaluate_generated_code(
    code: str,
    benchmark_dir: Path | str,
    *,
    k: int = DEFAULT_K,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    r_target: float | None = None,
    m_limit: float = math.inf,
    b_limit: float = math.inf,
    min_reps: int = DEFAULT_MIN_REPS,
    fast_reps: int = DEFAULT_FAST_REPS,
    fast_threshold_s: float = DEFAULT_FAST_THRESHOLD_S,
    tmp_root: Path | str | None = None,
    keep_index: bool = False,
) -> dict[str, Any]:
    """Validate, execute (two isolated stages), and independently grade code."""
    ok_ast, errs = validate_code_ast(code, require_entrypoints=True)
    if not ok_ast:
        return {
            "ok": False,
            "status": "AST_REJECTED",
            "failed_stage": "ast",
            "error": "; ".join(errs),
            "feasible": False if r_target is not None else None,
            "feasible_qps": 0.0 if r_target is not None else None,
            "fail_reasons": ["AST_REJECTED"],
        }

    bench_dir = Path(benchmark_dir).resolve()
    vectors_path = bench_dir / "vectors.npy"
    query_vec_path = bench_dir / "queries_semantic_vec.npy"
    gt_path = bench_dir / "gt_semantic.npy"
    for req in (vectors_path, query_vec_path, gt_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark file: {req.name}")

    root_tmp = (
        Path(tmp_root).resolve() if tmp_root is not None else _default_agent_tmp_root()
    )
    root_tmp.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        tempfile.mkdtemp(prefix=f"agent_{bench_dir.name}_", dir=str(root_tmp))
    )
    code_path = run_dir / "generated_code.py"
    index_path = run_dir / "index.faiss"
    pred_path = run_dir / "pred_indices.npy"
    code_path.write_text(code, encoding="utf-8")

    try:
        # Stage A: offline build + serialization
        build_cfg = {
            "code_path": str(code_path),
            "vectors_path": str(vectors_path),
            "index_path": str(index_path),
        }
        build_res = _run_bridge_subprocess(
            "build", build_cfg, run_dir=run_dir, timeout_s=timeout_s
        )
        if not build_res.get("ok"):
            return {
                "ok": False,
                "status": build_res.get("status", "ERROR"),
                "failed_stage": "build",
                "error": sanitize_trace_text(
                    str(build_res.get("error", "build stage failed"))
                ),
                "stderr_tail": build_res.get("stderr_tail", ""),
                "build_stage": build_res,
                "serve_stage": None,
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
                "fail_reasons": ["BUILD_FAILED"],
            }

        # Stage B: clean serving subprocess (NO vectors_path, NO gt_path)
        serve_cfg = {
            "code_path": str(code_path),
            "index_path": str(index_path),
            "query_vec_path": str(query_vec_path),
            "pred_indices_path": str(pred_path),
            "k": int(k),
            "min_reps": int(min_reps),
            "fast_reps": int(fast_reps),
            "fast_threshold_s": float(fast_threshold_s),
            "omp_threads": DEFAULT_FAISS_OMP_THREADS,
        }
        serve_res = _run_bridge_subprocess(
            "serve", serve_cfg, run_dir=run_dir, timeout_s=timeout_s
        )
        if not serve_res.get("ok"):
            return {
                "ok": False,
                "status": serve_res.get("status", "ERROR"),
                "failed_stage": "serve",
                "error": sanitize_trace_text(
                    str(serve_res.get("error", "serve stage failed"))
                ),
                "stderr_tail": serve_res.get("stderr_tail", ""),
                "build_time_s": build_res.get("build_time_s"),
                "build_peak_wset_mb": build_res.get("build_peak_wset_mb"),
                "index_disk_mb": build_res.get("index_disk_mb"),
                "index_disk_bytes": build_res.get("index_disk_bytes"),
                "build_stage": build_res,
                "serve_stage": serve_res,
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
                "fail_reasons": ["SERVE_FAILED"],
            }

        # Parent-side independent grading
        if not pred_path.is_file():
            return {
                "ok": False,
                "status": "INVALID_OUTPUT",
                "failed_stage": "grade",
                "error": "serve stage did not write pred_indices.npy",
                "build_time_s": build_res.get("build_time_s"),
                "build_peak_wset_mb": build_res.get("build_peak_wset_mb"),
                "serving_peak_wset_mb": serve_res.get("serving_peak_wset_mb"),
                "effective_qps": serve_res.get("effective_qps"),
                "index_disk_mb": build_res.get("index_disk_mb"),
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
                "fail_reasons": ["INVALID_OUTPUT"],
            }

        pred_indices = np.load(pred_path)
        valid_ok, valid_err = validate_pred_indices(
            pred_indices,
            n_queries=int(serve_res["n_queries"]),
            k=int(k),
            n_docs=int(build_res["n_docs"]),
        )
        if not valid_ok:
            return {
                "ok": False,
                "status": "INVALID_OUTPUT",
                "failed_stage": "grade",
                "error": sanitize_trace_text(str(valid_err)),
                "build_time_s": build_res.get("build_time_s"),
                "build_peak_wset_mb": build_res.get("build_peak_wset_mb"),
                "serving_peak_wset_mb": serve_res.get("serving_peak_wset_mb"),
                "effective_qps": serve_res.get("effective_qps"),
                "index_disk_mb": build_res.get("index_disk_mb"),
                "feasible": False if r_target is not None else None,
                "feasible_qps": 0.0 if r_target is not None else None,
                "fail_reasons": ["INVALID_OUTPUT"],
            }

        gt_indices = np.load(gt_path)
        recall_val = round(float(compute_recall_at_k(pred_indices, gt_indices, k=k)), 6)

        result: dict[str, Any] = {
            "ok": True,
            "status": "OK",
            "failed_stage": None,
            "error": None,
            "dataset": bench_dir.name,
            "n_docs": build_res.get("n_docs"),
            "dim": build_res.get("dim"),
            "n_queries": serve_res.get("n_queries"),
            "k": int(k),
            "search_reps": serve_res.get("search_reps"),
            "build_time_s": build_res["build_time_s"],
            "build_peak_wset_mb": build_res["build_peak_wset_mb"],
            "build_end_rss_mb": build_res.get("build_end_rss_mb"),
            "index_disk_mb": build_res["index_disk_mb"],
            "index_disk_bytes": build_res["index_disk_bytes"],
            "loaded_raw_vectors": serve_res.get("loaded_raw_vectors", False),
            "loaded_gt": serve_res.get("loaded_gt", False),
            "omp_threads": serve_res.get("omp_threads"),
            "base_wset_mb": serve_res.get("base_wset_mb"),
            "after_load_rss_mb": serve_res.get("after_load_rss_mb"),
            "serving_end_rss_mb": serve_res.get("serving_end_rss_mb"),
            "serving_peak_wset_mb": serve_res["serving_peak_wset_mb"],
            "serving_wset_delta_mb": serve_res.get("serving_wset_delta_mb"),
            "serving_peak_delta_mb": serve_res.get("serving_peak_delta_mb"),
            "load_time_s": serve_res.get("load_time_s"),
            "avg_search_s": serve_res.get("avg_search_s"),
            "effective_qps": serve_res["effective_qps"],
            "recall_at_10": recall_val if int(k) == 10 else None,
            "recall_at_k": recall_val,
            "feasible": None,
            "feasible_qps": None,
            "fail_reasons": [],
        }
        if r_target is not None:
            feasible, fqps, reasons = evaluate_feasibility_reasons(
                result["effective_qps"],
                result["recall_at_k"],
                result["serving_peak_wset_mb"],
                result["build_time_s"],
                r_target=float(r_target),
                m_limit=float(m_limit),
                b_limit=float(b_limit),
            )
            result["thresholds"] = {
                "r_target": float(r_target),
                "m_limit": None if math.isinf(m_limit) else float(m_limit),
                "b_limit": None if math.isinf(b_limit) else float(b_limit),
            }
            result["feasible"] = feasible
            result["feasible_qps"] = round(float(fqps), 2)
            result["fail_reasons"] = reasons
        return result
    finally:
        if keep_index:
            pass
        elif run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)


def _bridge_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generated-code bridge worker.")
    parser.add_argument("--bridge-worker", choices=("build", "serve"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    config = _read_json_file(args.config)
    try:
        if args.bridge_worker == "build":
            payload = _bridge_worker_build(config)
        else:
            payload = _bridge_worker_serve(config)
    except Exception as exc:
        payload = {
            "ok": False,
            "status": "ERROR",
            "stage": args.bridge_worker,
            "error": sanitize_trace_text(f"{type(exc).__name__}: {exc}"),
            "stderr_tail": sanitize_trace_text(traceback.format_exc())[
                -STDERR_TAIL_CHARS:
            ],
        }
        _write_json_file(args.result, payload)
        return 1
    _write_json_file(args.result, payload)
    return 0


# ---------------------------------------------------------------------------
# G. LLM call wrapper (2B exception stratification & reasoning_tokens)
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    content: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    latency_s: float
    infra_retries: int
    raw_model: str | None


class InfraError(RuntimeError):
    """Raised on exhausted retryable transient LLM/transport failures."""


class ConfigError(RuntimeError):
    """Raised on non-retryable LLM configuration or permanent 4xx errors."""


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _sanitize_secret_text(text: str) -> str:
    s = sanitize_trace_text(str(text))
    s = re.sub(r"\bsk-[A-Za-z0-9_\-]{6,}\b", "[REDACTED]", s)
    s = re.sub(
        r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        s,
    )
    return s


def is_transient_llm_error(exc: Exception) -> bool:
    """Classify whether an LLM call exception is a transient infra failure."""
    try:
        import openai  # type: ignore
    except Exception:  # pragma: no cover
        openai = None  # type: ignore

    if openai is not None:
        status_error_cls = getattr(openai, "APIStatusError", None)
        if status_error_cls is not None and isinstance(exc, status_error_cls):
            status_code = getattr(exc, "status_code", None)
            if status_code is not None and (
                int(status_code) in (408, 429) or int(status_code) >= 500
            ):
                return True
            return False
        for cls_name in (
            "RateLimitError",
            "APITimeoutError",
            "APIConnectionError",
            "InternalServerError",
        ):
            cls = getattr(openai, cls_name, None)
            if cls is not None and isinstance(exc, cls):
                return True

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return False


def call_llm_with_retry(
    messages: list[dict[str, str]],
    *,
    client: Any,
    model: str,
    temperature: float,
    max_tokens: int = 4096,
    max_retries: int = 3,
    backoff_schedule: tuple[float, ...] = (2.0, 5.0, 10.0),
    jitter_max_s: float = 0.5,
    extra_body: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], Any] = time.sleep,
    rng: Any = None,
) -> LLMResponse:
    """Call an OpenAI-compatible chat endpoint with bounded transient retries."""
    max_retries_i = max(0, min(int(max_retries), 3))
    rng_obj = rng if rng is not None else random
    infra_retries = 0
    last_exc: Exception | None = None

    for attempt in range(max_retries_i + 1):
        if attempt > 0:
            if backoff_schedule:
                base = float(
                    backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)]
                )
            else:
                base = 0.0
            delay = base + float(rng_obj.uniform(0.0, float(jitter_max_s)))
            sleep_fn(delay)
            infra_retries += 1
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        t0 = time.perf_counter()
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            last_exc = exc
            transient = is_transient_llm_error(exc)
            if transient and attempt < max_retries_i:
                continue
            err_msg = _sanitize_secret_text(f"{type(exc).__name__}: {exc}")
            if transient:
                raise InfraError(
                    f"LLM call failed after {infra_retries + 1} attempt(s): {err_msg}"
                ) from exc
            raise ConfigError(f"LLM call failed (non-transient): {err_msg}") from exc
        latency_s = time.perf_counter() - t0

        choices = _get_field(response, "choices", None) or []
        choice = choices[0] if choices else None
        message = _get_field(choice, "message", None)
        content = _get_field(message, "content", None)
        if content is None:
            content = ""
        finish_reason = _get_field(choice, "finish_reason", None)
        usage = _get_field(response, "usage", None)
        prompt_tokens = int(_get_field(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(_get_field(usage, "completion_tokens", 0) or 0)
        total_tokens_raw = _get_field(usage, "total_tokens", None)
        if total_tokens_raw is None:
            total_tokens = prompt_tokens + completion_tokens
        else:
            total_tokens = int(total_tokens_raw)
        completion_details = _get_field(usage, "completion_tokens_details", None)
        reasoning_raw = _get_field(completion_details, "reasoning_tokens", 0)
        try:
            reasoning_tokens = int(reasoning_raw or 0)
        except (TypeError, ValueError):
            reasoning_tokens = 0
        raw_model = _get_field(response, "model", None)
        return LLMResponse(
            content=str(content),
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            latency_s=round(float(latency_s), 4),
            infra_retries=infra_retries,
            raw_model=str(raw_model) if raw_model is not None else None,
        )

    raise InfraError(  # pragma: no cover - loop always returns or raises
        f"LLM call failed: {_sanitize_secret_text(str(last_exc))}"
    )


def create_openai_client(
    base_url: str, api_key: str, *, timeout_s: float = 120.0
) -> Any:
    import openai

    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_s,
        max_retries=0,
    )


def resolve_llm_config(
    *,
    provider: str = "cloud",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Resolve provider/model/base_url/api_key/extra_body from args and .env."""
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except Exception:
        pass

    prov = str(provider).strip().lower()
    if prov == "cloud":
        resolved_url = base_url or os.environ.get("LLM_BASE_URL")
        resolved_key = api_key or os.environ.get("LLM_API_KEY")
        resolved_model = model or os.environ.get("LLM_MODEL")
        extra_body = None
    elif prov in ("ollama", "ollama_7b"):
        resolved_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        )
        resolved_key = api_key or "ollama"
        resolved_model = (
            model or os.environ.get("OLLAMA_MODEL") or "qwen2.5-coder:7b"
        )
        extra_body = {"options": {"num_ctx": 8192}}
    elif prov == "ollama_3b":
        resolved_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        )
        resolved_key = api_key or "ollama"
        resolved_model = (
            model or os.environ.get("OLLAMA_MODEL_SMALL") or "qwen2.5-coder:3b"
        )
        extra_body = {"options": {"num_ctx": 8192}}
    else:
        raise ValueError(f"Unknown provider: {provider!r}")

    return {
        "provider": prov,
        "model": resolved_model,
        "base_url": resolved_url,
        "api_key": resolved_key,
        "extra_body": extra_body,
    }


# ---------------------------------------------------------------------------
# H. Main state machine & atomic persistence
# ---------------------------------------------------------------------------

MODE_BUDGETS: dict[str, int] = {
    "V0": 1,
    "V1": 1,
    "V1_resample5": 5,
    "V2": 5,
}


def normalize_mode(mode: str) -> str:
    """Normalize mode aliases into canonical V0/V1/V1_resample5/V2."""
    raw = str(mode).strip().lower()
    raw = raw.replace("×", "x").replace("_", "-").replace(" ", "")
    mapping = {
        "v0": "V0",
        "v1": "V1",
        "v1-resamplex5": "V1_resample5",
        "v1-resample5": "V1_resample5",
        "v2": "V2",
    }
    if raw in mapping:
        return mapping[raw]
    raise ValueError(f"Unknown mode: {mode!r}")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(
                payload,
                fh,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
                allow_nan=False,
            )
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.floating,)):
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, Path):
        return sanitize_trace_text(str(value))
    return value


def _sanitize_for_trace(obj: Any) -> Any:
    if isinstance(obj, Path):
        return sanitize_trace_text(str(obj))
    if isinstance(obj, str):
        return sanitize_trace_text(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_trace(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_trace(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return _json_safe_value(obj)
    return obj


def is_completed_run(path: Path) -> bool:
    """True iff a valid JSON dict exists and is neither INFRA_ERROR nor CONFIG_ERROR."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("final_status") in ("INFRA_ERROR", "CONFIG_ERROR"):
        return False
    if data.get("final_bucket") in ("INFRA_ERROR", "CONFIG_ERROR"):
        return False
    return True


_METRIC_KEYS = (
    "recall_at_10",
    "recall_at_k",
    "serving_peak_wset_mb",
    "build_time_s",
    "build_peak_wset_mb",
    "effective_qps",
    "index_disk_mb",
    "serving_wset_delta_mb",
    "serving_peak_delta_mb",
    "load_time_s",
    "avg_search_s",
)


def _extract_metrics(eval_result: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(eval_result, dict):
        return None
    nested = eval_result.get("metrics")
    merged: dict[str, Any] = {}
    if isinstance(nested, dict):
        merged.update(nested)
    for key in _METRIC_KEYS:
        if key in eval_result and eval_result.get(key) is not None:
            merged.setdefault(key, eval_result.get(key))
    if "thresholds" in eval_result and isinstance(eval_result["thresholds"], dict):
        merged["thresholds"] = eval_result["thresholds"]
    if not any(k in merged for k in _METRIC_KEYS):
        return None
    return merged


def _pick_scenario_value(
    scenario: dict[str, Any], keys: tuple[str, ...], default: Any = None
) -> Any:
    for key in keys:
        if key in scenario and scenario[key] is not None:
            return scenario[key]
    thresholds = scenario.get("thresholds")
    if isinstance(thresholds, dict):
        for key in keys:
            if key in thresholds and thresholds[key] is not None:
                return thresholds[key]
    return default


def _resolve_benchmark_dir(
    explicit: Path | str | None, scenario: dict[str, Any]
) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    for key in (
        "benchmark_relpath",
        "benchmark_dir",
        "benchmark_path",
        "benchmark",
        "data_dir",
        "dataset_dir",
    ):
        val = scenario.get(key)
        if val:
            p = Path(str(val))
            if not p.is_absolute():
                cand = REPO_ROOT / p
                if cand.exists():
                    p = cand
            return p.resolve()
    dataset_name = _pick_scenario_value(
        scenario, ("dataset_name", "dataset", "snapshot", "benchmark_name")
    )
    if dataset_name:
        cand = REPO_ROOT / ".local_data" / "benchmarks" / str(dataset_name)
        if cand.exists():
            return cand.resolve()
        return cand
    raise ValueError(
        "benchmark_dir must be provided explicitly or resolvable from scenario"
    )


def _resolve_profile(
    explicit: dict[str, Any] | None,
    scenario_id: str | None,
    scenario: dict[str, Any],
) -> dict[str, Any] | None:
    if isinstance(explicit, dict):
        return explicit
    if scenario_id:
        try:
            prof = load_profile_json(scenario_id)
            if isinstance(prof, dict):
                return prof
        except Exception:
            pass
    for key in ("profile", "data_profile", "profile_data"):
        val = scenario.get(key)
        if isinstance(val, dict):
            return val
    profile_rel = scenario.get("profile_relpath")
    if profile_rel:
        cand = REPO_ROOT / str(profile_rel)
        if cand.is_file():
            try:
                return _read_json_file(cand)
            except Exception:
                pass
    dataset_name = _pick_scenario_value(
        scenario, ("dataset_name", "dataset", "snapshot")
    )
    if dataset_name:
        for suffix in ("3k", "30k"):
            if str(dataset_name).endswith(suffix):
                cand = REPO_ROOT / "outputs" / "baselines" / f"profile_{suffix}.json"
                if cand.is_file():
                    try:
                        return _read_json_file(cand)
                    except Exception:
                        pass
    return None


def _resolve_oracle(
    explicit: float | None,
    scenario_id: str | None,
    scenario: dict[str, Any],
    *,
    r_target: float,
    m_limit: float,
    b_limit: float,
) -> float:
    if explicit is not None:
        return float(explicit)
    if scenario_id:
        try:
            pareto = load_pareto_json(scenario_id)
            resolved = float(
                resolve_oracle_qps(
                    pareto, r_target=r_target, m_limit=m_limit, b_limit=b_limit
                )
            )
            if resolved > 0.0:
                return resolved
        except Exception:
            pass
    scen_oracle = _pick_scenario_value(
        scenario, ("oracle_best_feasible_qps", "oracle_qps")
    )
    if scen_oracle is not None:
        return float(scen_oracle)
    return 0.0


def _coerce_llm_response(resp: Any) -> LLMResponse:
    if isinstance(resp, LLMResponse):
        return resp
    if isinstance(resp, dict):
        return LLMResponse(
            content=str(resp.get("content", "") or ""),
            finish_reason=resp.get("finish_reason"),
            prompt_tokens=int(resp.get("prompt_tokens", 0) or 0),
            completion_tokens=int(resp.get("completion_tokens", 0) or 0),
            reasoning_tokens=int(resp.get("reasoning_tokens", 0) or 0),
            total_tokens=int(resp.get("total_tokens", 0) or 0),
            latency_s=float(resp.get("latency_s", 0.0) or 0.0),
            infra_retries=int(resp.get("infra_retries", 0) or 0),
            raw_model=resp.get("raw_model"),
        )
    raise TypeError(f"llm_fn must return LLMResponse or dict, got {type(resp).__name__}")


def _summarize_round(entry: dict[str, Any]) -> dict[str, Any]:
    metrics = entry.get("metrics")
    return {
        "round": entry.get("round"),
        "strategy_family": entry.get("strategy_family"),
        "strategy_key": entry.get("strategy_key"),
        "template_decision": entry.get("template_decision"),
        "rendered_code": entry.get("rendered_code"),
        "parsed_ok": entry.get("parsed_ok"),
        "eval_ok": entry.get("eval_ok"),
        "eval_status": entry.get("eval_status"),
        "bucket": entry.get("bucket"),
        "bucket_detail": entry.get("bucket_detail"),
        "feasible_qps": entry.get("feasible_qps"),
        "metrics": metrics,
    }


def run_agent(
    scenario_id: str | None = None,
    *,
    mode: str = "V2",
    codegen_mode: str = "free",
    provider: str = "cloud",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    max_rounds: int | None = None,
    early_stop: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    out_path: Path | str | None = None,
    resume: bool = False,
    seed: int = 42,
    benchmark_dir: Path | str | None = None,
    profile: dict[str, Any] | None = None,
    r_target: float | None = None,
    m_limit: float | None = None,
    b_limit: float | None = None,
    oracle_best_feasible_qps: float | None = None,
    llm_fn: Callable[[list[dict[str, str]], int], Any] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    client: Any = None,
    extra_body: dict[str, Any] | None = None,
    llm_timeout_s: float = 120.0,
    k: int = DEFAULT_K,
    min_reps: int = DEFAULT_MIN_REPS,
    fast_reps: int = DEFAULT_FAST_REPS,
    fast_threshold_s: float = DEFAULT_FAST_THRESHOLD_S,
) -> dict[str, Any]:
    """Run the V0/V1/V1_resample5/V2 agent loop and return a trace dict."""
    canonical_mode = normalize_mode(mode)
    cg_mode = str(codegen_mode).strip().lower()
    if cg_mode not in ("free", "template"):
        raise ValueError(f"codegen_mode must be 'free' or 'template', got {codegen_mode!r}")

    out_path_obj = Path(out_path) if out_path is not None else None
    if resume and out_path_obj is not None and is_completed_run(out_path_obj):
        existing = _read_json_file(out_path_obj)
        existing["skipped_resume"] = True
        return existing

    scenario: dict[str, Any] = {}
    if scenario_id is not None:
        scenario = get_scenario(scenario_id)
        if not isinstance(scenario, dict):
            scenario = {}

    if r_target is None:
        r_target = _pick_scenario_value(scenario, ("r_target", "recall_target"))
    if r_target is None:
        raise ValueError("r_target must be provided explicitly or via scenario_id")
    r_target_f = float(r_target)

    if m_limit is None:
        m_val = _pick_scenario_value(scenario, ("m_limit", "memory_limit"))
        m_limit_f = math.inf if m_val is None else float(m_val)
    else:
        m_limit_f = float(m_limit)

    if b_limit is None:
        b_val = _pick_scenario_value(scenario, ("b_limit", "build_limit"))
        b_limit_f = math.inf if b_val is None else float(b_val)
    else:
        b_limit_f = float(b_limit)

    bench_dir = _resolve_benchmark_dir(benchmark_dir, scenario)
    profile_dict = _resolve_profile(profile, scenario_id, scenario)
    oracle = _resolve_oracle(
        oracle_best_feasible_qps,
        scenario_id,
        scenario,
        r_target=r_target_f,
        m_limit=m_limit_f,
        b_limit=b_limit_f,
    )

    n_docs: int | None = None
    dim: int | None = None
    if isinstance(profile_dict, dict):
        if profile_dict.get("n_docs") is not None:
            n_docs = int(profile_dict["n_docs"])
        if profile_dict.get("dim") is not None:
            dim = int(profile_dict["dim"])
    if n_docs is None:
        sc_n = _pick_scenario_value(scenario, ("n_docs",))
        if sc_n is not None:
            n_docs = int(sc_n)
    if dim is None:
        sc_d = _pick_scenario_value(scenario, ("dim",))
        if sc_d is not None:
            dim = int(sc_d)
    if (n_docs is None or dim is None) and (bench_dir / "vectors.npy").is_file():
        try:
            mm = np.load(bench_dir / "vectors.npy", mmap_mode="r")
            if n_docs is None:
                n_docs = int(mm.shape[0])
            if dim is None:
                dim = int(mm.shape[1])
        except Exception:
            pass
    if n_docs is None or dim is None:
        raise ValueError("n_docs and dim must be resolvable from profile or benchmark")

    constraints = {
        "n_docs": int(n_docs),
        "dim": int(dim),
        "k": int(k),
        "r_target": float(r_target_f),
        "m_limit": float(m_limit_f),
        "b_limit": float(b_limit_f),
    }

    budget = MODE_BUDGETS[canonical_mode]
    if max_rounds is not None:
        rounds_budget = max(1, int(max_rounds))
    else:
        rounds_budget = budget

    if temperature is None:
        eff_temperature = 0.7 if canonical_mode == "V1_resample5" else 0.0
    else:
        eff_temperature = float(temperature)
    eff_early_stop = bool(early_stop) and canonical_mode != "V1_resample5"

    rng = random.Random(int(seed))

    resolved_cfg: dict[str, Any] | None = None
    llm_client = client
    llm_model = model
    eff_extra_body = extra_body
    if llm_fn is None and llm_client is None:
        resolved_cfg = resolve_llm_config(
            provider=provider, model=model, base_url=base_url, api_key=api_key
        )
        llm_model = resolved_cfg.get("model")
        if eff_extra_body is None:
            eff_extra_body = resolved_cfg.get("extra_body")
        try:
            llm_client = create_openai_client(
                str(resolved_cfg.get("base_url") or ""),
                str(resolved_cfg.get("api_key") or ""),
                timeout_s=llm_timeout_s,
            )
        except Exception as exc:
            err = ConfigError(
                "LLM client creation failed: "
                + _sanitize_secret_text(f"{type(exc).__name__}: {exc}")
            )
            payload = {
                "scenario_id": scenario_id,
                "mode": canonical_mode,
                "codegen_mode": cg_mode,
                "provider": provider,
                "model": llm_model,
                "temperature": eff_temperature,
                "seed": int(seed),
                "constraints": _json_safe_value(constraints),
                "oracle_best_feasible_qps": _json_safe_value(oracle),
                "rounds_budget": int(rounds_budget),
                "rounds": [],
                "rounds_used": 0,
                "final_status": "CONFIG_ERROR",
                "final_bucket": "CONFIG_ERROR",
                "infra_error": None,
                "config_error": str(err),
                "final_best": None,
                "final_last": None,
                "first_success_round": None,
                "early_stopped": False,
                "regressed_after_success": False,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_reasoning_tokens": 0,
                "total_tokens": 0,
                "total_llm_latency_s": 0.0,
                "total_infra_retries": 0,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            if out_path_obj is not None:
                atomic_write_json(out_path_obj, payload)
            return payload

    if llm_fn is None and llm_client is None:
        raise ValueError("Either llm_fn or a usable LLM client config is required")

    def _default_eval(
        code_arg: str,
        bd: Path,
        *,
        r_target: float,
        m_limit: float,
        b_limit: float,
        timeout_s: float,
    ) -> dict[str, Any]:
        return evaluate_generated_code(
            code_arg,
            bd,
            k=k,
            timeout_s=timeout_s,
            r_target=r_target,
            m_limit=m_limit,
            b_limit=b_limit,
            min_reps=min_reps,
            fast_reps=fast_reps,
            fast_threshold_s=fast_threshold_s,
        )

    active_eval_fn = eval_fn if eval_fn is not None else _default_eval

    rounds: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_key: Any = None
    first_success_round: int | None = None
    early_stopped = False
    regressed_after_success = False
    seen_success = False

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_tokens = 0
    total_llm_latency_s = 0.0
    total_infra_retries = 0

    def _build_terminal_payload(status: str, err_text: str) -> dict[str, Any]:
        is_cfg = status == "CONFIG_ERROR"
        return {
            "scenario_id": scenario_id,
            "mode": canonical_mode,
            "codegen_mode": cg_mode,
            "provider": provider,
            "model": llm_model,
            "temperature": eff_temperature,
            "seed": int(seed),
            "constraints": _json_safe_value(constraints),
            "oracle_best_feasible_qps": _json_safe_value(oracle),
            "rounds_budget": int(rounds_budget),
            "rounds": _sanitize_for_trace(rounds),
            "rounds_used": len(rounds),
            "final_status": status,
            "final_bucket": status,
            "infra_error": None if is_cfg else sanitize_trace_text(err_text),
            "config_error": sanitize_trace_text(err_text) if is_cfg else None,
            "final_best": _summarize_round(best_entry) if best_entry else None,
            "final_last": _summarize_round(rounds[-1]) if rounds else None,
            "first_success_round": first_success_round,
            "early_stopped": early_stopped,
            "regressed_after_success": regressed_after_success,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reasoning_tokens": total_reasoning_tokens,
            "total_tokens": total_tokens,
            "total_llm_latency_s": round(total_llm_latency_s, 4),
            "total_infra_retries": total_infra_retries,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    for round_num in range(1, rounds_budget + 1):
        history_before = list(rounds)
        best_so_far_prompt = (
            {
                "round": best_entry.get("round"),
                "strategy_family": best_entry.get("strategy_family"),
                "strategy_key": best_entry.get("strategy_key"),
                "bucket": best_entry.get("bucket"),
                "feasible_qps": best_entry.get("feasible_qps"),
                "metrics": best_entry.get("metrics"),
            }
            if best_entry is not None
            else None
        )
        anti_deadlock = _anti_deadlock_triggered(history_before)
        ledger_rows = (
            max(0, len(history_before) - 1)
            if canonical_mode == "V2" and len(history_before) >= 2
            else 0
        )

        messages = build_round_messages(
            canonical_mode,
            cg_mode,
            constraints,
            profile=profile_dict,
            history=history_before,
            best_so_far=best_so_far_prompt,
            round_idx=round_num,
        )
        prompt_chars = int(sum(len(m.get("content", "")) for m in messages))

        try:
            if llm_fn is not None:
                resp_raw = llm_fn(messages, round_num)
                resp = _coerce_llm_response(resp_raw)
            else:
                resp = call_llm_with_retry(
                    messages,
                    client=llm_client,
                    model=str(llm_model or ""),
                    temperature=eff_temperature,
                    max_tokens=int(max_tokens),
                    extra_body=eff_extra_body,
                    rng=rng,
                )
        except ConfigError as exc:
            payload = _sanitize_for_trace(
                _build_terminal_payload("CONFIG_ERROR", str(exc))
            )
            if out_path_obj is not None:
                atomic_write_json(out_path_obj, payload)
            return payload
        except InfraError as exc:
            payload = _sanitize_for_trace(
                _build_terminal_payload("INFRA_ERROR", str(exc))
            )
            if out_path_obj is not None:
                atomic_write_json(out_path_obj, payload)
            return payload
        except Exception as exc:
            # An unexpected LLM wrapper failure is infra-level, not a capability
            # deduction on the model under test.
            err = InfraError(
                _sanitize_secret_text(f"{type(exc).__name__}: {exc}")
            )
            payload = _sanitize_for_trace(
                _build_terminal_payload("INFRA_ERROR", str(err))
            )
            if out_path_obj is not None:
                atomic_write_json(out_path_obj, payload)
            return payload

        content = resp.content or ""
        total_prompt_tokens += int(resp.prompt_tokens)
        total_completion_tokens += int(resp.completion_tokens)
        total_reasoning_tokens += int(resp.reasoning_tokens)
        total_tokens += int(resp.total_tokens)
        total_llm_latency_s += float(resp.latency_s)
        total_infra_retries += int(resp.infra_retries)

        rendered_code: str | None = None
        template_decision: dict[str, Any] | None = None
        parse_err: str | None = None
        parse_status = "PARSE_ERROR"
        parsed_ok = False

        if resp.finish_reason == "length":
            parse_status = "LENGTH_TRUNCATED"
            parse_err = (
                "Output truncated at max_tokens (finish_reason=length). "
                "Return a shorter solution without extra commentary."
            )
            strategy_family = "truncated"
            strategy_key = "truncated:" + hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()[:12]
        elif not content.strip():
            parse_status = "EMPTY_OUTPUT"
            parse_err = (
                "Empty output received. Return only the requested code block "
                "or JSON object."
            )
            strategy_family = "empty"
            strategy_key = "empty:blank"
        elif cg_mode == "template":
            decision, parse_err = parse_template_response(
                content, dim=int(dim), n_docs=int(n_docs)
            )
            if decision is not None:
                parsed_ok = True
                template_decision = decision.model_dump()
                rendered_code = render_template_code(decision)
                strategy_family, strategy_key = extract_strategy_signature(
                    template_decision, "template"
                )
            else:
                strategy_family = "unparsed"
                strategy_key = "unparsed:" + hashlib.sha256(
                    content.encode("utf-8")
                ).hexdigest()[:12]
        else:
            code, parse_err = parse_free_response(content)
            if code is not None:
                parsed_ok = True
                rendered_code = code
                strategy_family, strategy_key = extract_strategy_signature(
                    code, "free"
                )
            else:
                strategy_family = "unparsed"
                strategy_key = "unparsed:" + hashlib.sha256(
                    content.encode("utf-8")
                ).hexdigest()[:12]

        if parsed_ok and rendered_code is not None:
            try:
                eval_result = active_eval_fn(
                    rendered_code,
                    bench_dir,
                    r_target=r_target_f,
                    m_limit=m_limit_f,
                    b_limit=b_limit_f,
                    timeout_s=timeout_s,
                )
                if not isinstance(eval_result, dict):
                    eval_result = {
                        "ok": False,
                        "status": "ERROR",
                        "error": "eval_fn did not return a dict",
                    }
            except Exception as exc:
                eval_result = {
                    "ok": False,
                    "status": "ERROR",
                    "failed_stage": "eval",
                    "error": sanitize_trace_text(f"{type(exc).__name__}: {exc}"),
                    "feasible": False,
                    "feasible_qps": 0.0,
                    "fail_reasons": ["EVAL_EXCEPTION"],
                }
        else:
            eval_result = {
                "ok": False,
                "status": parse_status,
                "failed_stage": "parse",
                "error": sanitize_trace_text(parse_err or "Failed to parse response"),
                "feasible": False,
                "feasible_qps": 0.0,
                "fail_reasons": [parse_status],
            }

        eval_ok = bool(eval_result.get("ok"))
        eval_status = eval_result.get("status")
        metrics = _extract_metrics(eval_result)
        if metrics is not None:
            metrics = _sanitize_for_trace(metrics)
            if "thresholds" not in metrics:
                metrics["thresholds"] = _json_safe_value(
                    {
                        "r_target": r_target_f,
                        "m_limit": None if math.isinf(m_limit_f) else m_limit_f,
                        "b_limit": None if math.isinf(b_limit_f) else b_limit_f,
                    }
                )

        fqps_raw = eval_result.get("feasible_qps")
        if fqps_raw is None:
            if metrics is not None and eval_ok:
                _f, fqps_calc, _r = evaluate_feasibility_reasons(
                    metrics.get("effective_qps"),
                    metrics.get("recall_at_10", metrics.get("recall_at_k")),
                    metrics.get("serving_peak_wset_mb"),
                    metrics.get("build_time_s"),
                    r_target=r_target_f,
                    m_limit=m_limit_f,
                    b_limit=b_limit_f,
                )
                fqps = float(fqps_calc or 0.0)
            else:
                fqps = 0.0
        else:
            fqps = float(fqps_raw or 0.0)
        fqps = round(fqps, 2)

        classify_input: dict[str, Any] = dict(eval_result)
        if metrics is not None:
            nested_metrics = dict(metrics)
            classify_input.setdefault("metrics", nested_metrics)
            for mk, mv in metrics.items():
                if mk == "thresholds":
                    continue
                classify_input.setdefault(mk, mv)
        classify_input["feasible_qps"] = fqps
        try:
            bucket, bucket_detail = classify_failure_bucket(
                classify_input,
                r_target=r_target_f,
                m_limit=m_limit_f,
                b_limit=b_limit_f,
                oracle_best_feasible_qps=oracle if oracle > 0 else None,
                oracle_ratio=ORACLE_RATIO_THRESHOLD,
            )
        except Exception:
            bucket = "SYNTAX_OR_API_ERROR" if not eval_ok else "SUBOPTIMAL_PARAMS"
            bucket_detail = sanitize_trace_text(
                str(eval_result.get("error") or eval_status or "")
            )
        bucket = str(bucket)
        bucket_detail = sanitize_trace_text(str(bucket_detail or ""))

        feedback_metrics = dict(metrics) if metrics is not None else {
            "status": eval_status,
            "error": eval_result.get("error"),
        }
        if metrics is not None:
            feedback_metrics.setdefault(
                "thresholds",
                {
                    "r_target": r_target_f,
                    "m_limit": None if math.isinf(m_limit_f) else m_limit_f,
                    "b_limit": None if math.isinf(b_limit_f) else b_limit_f,
                    "oracle_best_feasible_qps": oracle if oracle > 0 else None,
                },
            )
        else:
            feedback_metrics["status"] = eval_status or "ERROR"
        feedback_text = format_metric_only_feedback(
            bucket, bucket_detail, feedback_metrics, max_chars=FEEDBACK_MAX_CHARS
        )

        will_continue = round_num < rounds_budget
        if canonical_mode == "V2":
            if eff_early_stop and bucket == "SUCCESS":
                will_continue = False
        else:
            # Only V2 feeds prior attempts back to the model.
            will_continue = False
        feedback_for_next = feedback_text if will_continue else None

        round_entry: dict[str, Any] = {
            "round": round_num,
            "prompt_chars": prompt_chars,
            "history_ledger_rows": ledger_rows,
            "anti_deadlock_triggered": bool(anti_deadlock),
            "strategy_family": strategy_family,
            "strategy_key": strategy_key,
            "response_content": content,
            "reasoning_tokens": int(resp.reasoning_tokens),
            "prompt_tokens": int(resp.prompt_tokens),
            "completion_tokens": int(resp.completion_tokens),
            "total_tokens": int(resp.total_tokens),
            "finish_reason": resp.finish_reason,
            "llm_latency_s": float(resp.latency_s),
            "infra_retries": int(resp.infra_retries),
            "parsed_ok": bool(parsed_ok),
            "rendered_code": rendered_code,
            "template_decision": template_decision,
            "eval_ok": bool(eval_ok),
            "eval_status": eval_status,
            "metrics": metrics,
            "feasible_qps": fqps,
            "bucket": bucket,
            "bucket_detail": bucket_detail,
            "feedback_sent_to_next_round": feedback_for_next,
            "is_best_so_far": False,
        }

        # Track best-so-far using rank_attempt_key
        try:
            attempt_key = rank_attempt_key(bucket, metrics, fqps)
        except Exception:
            attempt_key = (bucket, fqps)
        is_new_best = best_entry is None
        if not is_new_best:
            try:
                is_new_best = bool(attempt_key > best_key)
            except Exception:
                is_new_best = fqps > float(best_entry.get("feasible_qps") or 0.0)
        if is_new_best:
            if best_entry is not None:
                prev_round = best_entry.get("round")
                for r_entry in rounds:
                    if r_entry.get("round") == prev_round:
                        r_entry["is_best_so_far"] = False
            round_entry["is_best_so_far"] = True
            best_entry = round_entry
            best_key = attempt_key

        if bucket == "SUCCESS":
            if first_success_round is None:
                first_success_round = round_num
            if seen_success is False:
                seen_success = True
        else:
            if seen_success:
                regressed_after_success = True

        rounds.append(round_entry)

        if canonical_mode == "V2" and eff_early_stop and bucket == "SUCCESS":
            if round_num < rounds_budget:
                early_stopped = True
            break

    best_summary = _summarize_round(best_entry) if best_entry is not None else None
    if best_summary is not None:
        if oracle > 0:
            best_summary["feasible_qps_normalized"] = round(
                float(best_summary.get("feasible_qps") or 0.0) / float(oracle), 4
            )
        else:
            best_summary["feasible_qps_normalized"] = None
    last_summary = _summarize_round(rounds[-1]) if rounds else None

    payload = {
        "scenario_id": scenario_id,
        "mode": canonical_mode,
        "codegen_mode": cg_mode,
        "provider": provider,
        "model": llm_model,
        "temperature": eff_temperature,
        "seed": int(seed),
        "constraints": _json_safe_value(constraints),
        "oracle_best_feasible_qps": _json_safe_value(oracle),
        "rounds_budget": int(rounds_budget),
        "rounds": _sanitize_for_trace(rounds),
        "rounds_used": len(rounds),
        "final_status": "COMPLETED",
        "final_bucket": best_summary.get("bucket") if best_summary else None,
        "infra_error": None,
        "final_best": best_summary,
        "final_last": last_summary,
        "first_success_round": first_success_round,
        "early_stopped": bool(early_stopped),
        "regressed_after_success": bool(regressed_after_success),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_reasoning_tokens": total_reasoning_tokens,
        "total_tokens": total_tokens,
        "total_llm_latency_s": round(total_llm_latency_s, 4),
        "total_infra_retries": total_infra_retries,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    payload = _sanitize_for_trace(payload)
    if out_path_obj is not None:
        atomic_write_json(out_path_obj, payload)
    return payload


__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_MODULES",
    "FORBIDDEN_NAMES",
    "FORBIDDEN_ATTRS",
    "validate_code_ast",
    "COMPACT_PROFILE_KEYS",
    "compact_data_profile",
    "extract_strategy_signature",
    "SYSTEM_PROMPT",
    "NEUTRAL_ENGINE_MENU",
    "FORBIDDEN_RECOMMENDATION_TERMS",
    "FEEDBACK_MAX_CHARS",
    "build_round_messages",
    "format_metric_only_feedback",
    "sanitize_trace_text",
    "TemplateDecision",
    "validate_template_params",
    "parse_template_response",
    "render_template_code",
    "parse_free_response",
    "evaluate_generated_code",
    "LLMResponse",
    "InfraError",
    "ConfigError",
    "is_transient_llm_error",
    "call_llm_with_retry",
    "create_openai_client",
    "resolve_llm_config",
    "MODE_BUDGETS",
    "normalize_mode",
    "atomic_write_json",
    "is_completed_run",
    "run_agent",
]


if __name__ == "__main__":
    raise SystemExit(_bridge_main())
