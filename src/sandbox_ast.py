"""Pure-stdlib hardened AST whitelist and subprocess env sanitizer.

Kept strictly dependency-free (no numpy / pydantic / faiss / openai) so the
lightweight isolated bridge worker can import it without inflating Stage B
baseline memory.
"""

from __future__ import annotations

import ast
import builtins
import os
from typing import Any, Mapping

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

_SENSITIVE_ENV_TOKENS = (
    "API_KEY",
    "SECRET",
    "ACCESS_TOKEN",
    "AUTH_TOKEN",
    "PASSWORD",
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


def strip_sensitive_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``env`` with secret-bearing variable names removed."""
    source = os.environ if env is None else env
    cleaned = dict(source)
    for env_key in list(cleaned):
        upper_key = env_key.upper()
        if any(tok in upper_key for tok in _SENSITIVE_ENV_TOKENS):
            cleaned.pop(env_key, None)
    return cleaned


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


__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_MODULES",
    "FORBIDDEN_NAMES",
    "FORBIDDEN_ATTRS",
    "strip_sensitive_env",
    "validate_code_ast",
    "_make_safe_import",
    "_make_safe_builtins",
]
