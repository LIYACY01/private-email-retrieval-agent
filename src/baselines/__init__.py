"""Non-LLM baselines and shared scenario / failure-bucket helpers."""

from __future__ import annotations

from src.baselines.rule_router import RULE_ROUTER_DISCLOSURE, route_by_rules
from src.baselines.non_llm import (
    FAILURE_BUCKETS,
    GRID_DISCLOSURE,
    GRID_SOURCE,
    ORACLE_RATIO_THRESHOLD,
    SCENARIOS,
    SCHEMA_VERSION,
    classify_failure_bucket,
    get_scenario,
    load_pareto_json,
    load_profile_json,
    rank_attempt_key,
    resolve_oracle_qps,
    run_all_non_llm_baselines,
    run_v_const,
    run_v_rand5,
    run_v_rule,
)

__all__ = [
    "RULE_ROUTER_DISCLOSURE",
    "route_by_rules",
    "SCENARIOS",
    "FAILURE_BUCKETS",
    "ORACLE_RATIO_THRESHOLD",
    "GRID_SOURCE",
    "GRID_DISCLOSURE",
    "SCHEMA_VERSION",
    "get_scenario",
    "load_pareto_json",
    "load_profile_json",
    "resolve_oracle_qps",
    "classify_failure_bucket",
    "rank_attempt_key",
    "run_v_const",
    "run_v_rand5",
    "run_v_rule",
    "run_all_non_llm_baselines",
]
