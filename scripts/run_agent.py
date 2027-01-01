"""Single-run CLI entrypoint for the retrieval agent (V0/V1/V1_resample5/V2).

Example:
    python scripts/run_agent.py --scenario A --mode V2 --codegen-mode free \
        --provider cloud --out outputs/runs/A_V2_free_model.json

Exit codes:
    0  completed run (including capability failure buckets such as
       MEMORY_EXCEEDED / RECALL_BELOW_TARGET / SYNTAX_OR_API_ERROR)
    2  INFRA_ERROR (retryable transient outage; batch drivers should retry)
    3  CONFIG_ERROR (non-retryable config or permanent 4xx error; do not retry)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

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
    normalize_mode,
    resolve_llm_config,
    run_agent,
)


def _safe_model_name(model: str | None) -> str:
    raw = str(model or "unknown").strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    return cleaned.strip("._") or "unknown"


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except Exception:
        return path.name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one retrieval-agent experiment cell (V0/V1/V1_resample5/V2)."
    )
    parser.add_argument("--scenario", choices=("A", "B", "C"), required=True)
    parser.add_argument(
        "--mode",
        type=str,
        default="V2",
        help="V0 | V1 | V1-resample5 | V1-resamplex5 | V1_resample5 | V2",
    )
    parser.add_argument(
        "--codegen-mode",
        choices=("free", "template"),
        default="free",
    )
    parser.add_argument(
        "--provider",
        choices=(
            "cloud",
            "opencode",
            "ollama",
            "ollama_7b",
            "ollama_3b",
            "ollama_qwen3_4b",
            "ollama_qwen3_8b",
        ),
        default="cloud",
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max completion tokens (default: 12288 cloud, 8192 ollama qwen3, 4096 other ollama).",
    )
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--llm-timeout-s",
        type=float,
        default=None,
        help="HTTP timeout per LLM call (default: 300s ollama, 180s cloud).",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _summary_line(
    payload: dict[str, Any],
    *,
    scenario: str,
    mode: str,
    codegen_mode: str,
    model: str | None,
    out_path: Path,
) -> str:
    best = payload.get("final_best")
    metrics: dict[str, Any] = {}
    if isinstance(best, dict) and isinstance(best.get("metrics"), dict):
        metrics = best["metrics"]
    recall = metrics.get("recall_at_10")
    if recall is None:
        recall = metrics.get("recall_at_k")
    peak = metrics.get("serving_peak_wset_mb")
    build_s = metrics.get("build_time_s")
    fqps = best.get("feasible_qps") if isinstance(best, dict) else None

    def _fmt(v: Any, digits: int = 2) -> str:
        if v is None:
            return "n/a"
        try:
            return f"{float(v):.{digits}f}"
        except (TypeError, ValueError):
            return str(v)

    return (
        f"scenario={scenario} mode={mode} codegen={codegen_mode} "
        f"model={model} bucket={payload.get('final_bucket')} "
        f"rounds={payload.get('rounds_used')} "
        f"R@10={_fmt(recall, 4)} peak_mem={_fmt(peak)}MB "
        f"build_s={_fmt(build_s, 4)} FQPS={_fmt(fqps)} "
        f"tokens={payload.get('total_tokens', 0)} "
        f"reasoning_tok={payload.get('total_reasoning_tokens', 0)} "
        f"out={_display_path(out_path)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        canonical_mode = normalize_mode(args.mode)
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # pragma: no cover

    cfg = resolve_llm_config(
        provider=args.provider, model=args.model, base_url=args.base_url
    )
    model_name = cfg.get("model")

    if args.out is not None:
        out_path = Path(args.out)
    else:
        safe_model = _safe_model_name(model_name)
        out_path = (
            REPO_ROOT
            / "outputs"
            / "runs"
            / f"{args.scenario}_{canonical_mode}_{args.codegen_mode}_{safe_model}.json"
        )

    eff_max_tokens = (
        default_max_tokens_for_provider(args.provider, model_name)
        if args.max_tokens is None
        else int(args.max_tokens)
    )
    eff_llm_timeout_s = (
        default_llm_timeout_for_provider(args.provider)
        if args.llm_timeout_s is None
        else float(args.llm_timeout_s)
    )
    payload = run_agent(
        scenario_id=args.scenario,
        mode=canonical_mode,
        codegen_mode=args.codegen_mode,
        provider=args.provider,
        model=model_name,
        base_url=cfg.get("base_url"),
        api_key=cfg.get("api_key"),
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=eff_max_tokens,
        max_rounds=args.max_rounds,
        early_stop=not args.no_early_stop,
        timeout_s=args.timeout_s,
        out_path=out_path,
        resume=args.resume,
        seed=args.seed,
        extra_body=cfg.get("extra_body"),
        llm_timeout_s=eff_llm_timeout_s,
    )

    print(
        _summary_line(
            payload,
            scenario=args.scenario,
            mode=canonical_mode,
            codegen_mode=args.codegen_mode,
            model=model_name,
            out_path=out_path,
        ),
        flush=True,
    )

    if (
        payload.get("final_status") == "CONFIG_ERROR"
        or payload.get("final_bucket") == "CONFIG_ERROR"
    ):
        return 3
    if (
        payload.get("final_status") == "INFRA_ERROR"
        or payload.get("final_bucket") == "INFRA_ERROR"
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
