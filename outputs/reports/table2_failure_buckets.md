# Table 2b — Scoped Failure Buckets and Exclusion Accounting

> **No mixed 240-run `GLOBAL` row**: `MAIN_ALL` covers only the balanced 3-scenario main matrix (`exp_v1`, 216 valid runs). `FRONTIER_C` covers only the isolated Scenario C frontier slice (`exp_v1_frontier_scenC`, 24 runs). `C_ONLY_ALL` covers all 4 tiers strictly inside Scenario C (96 runs). Full per-cell 5-bucket details are exported to `outputs/reports/supplementary/failure_buckets_all_cells.csv`.

Excluded from capability denominators: INFRA_ERROR=0, CONFIG_ERROR=0, invalid trace records=0, invalid JSON files=0, duplicate seeds=0.

| Scope | Scenario | Model | Mode | NValid | NFailed | ExcludedInfra | ExcludedConfig | ExcludedInvalid | SUCCESS | MEMORY_EXCEEDED | RECALL_BELOW_TARGET | SUBOPTIMAL_PARAMS | SYNTAX_OR_API_ERROR | SuccessShare | MemoryShareOfFail | RecallShareOfFail | SuboptShareOfFail | SyntaxShareOfFail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MAIN_ALL | A+B+C | exp_v1 (3 main models) | ALL | 216 | 104 | 0 | 0 | 0 | 112 | 41 | 28 | 23 | 12 | 0.5185 | 0.3942 | 0.2692 | 0.2212 | 0.1154 |
| MAIN_SCEN_A | A | exp_v1 (3 main models) | ALL | 72 | 23 | 0 | 0 | 0 | 49 | 0 | 7 | 10 | 6 | 0.6806 | 0.0000 | 0.3043 | 0.4348 | 0.2609 |
| MAIN_SCEN_B | B | exp_v1 (3 main models) | ALL | 72 | 23 | 0 | 0 | 0 | 49 | 1 | 9 | 10 | 3 | 0.6806 | 0.0435 | 0.3913 | 0.4348 | 0.1304 |
| MAIN_SCEN_C | C | exp_v1 (3 main models) | ALL | 72 | 58 | 0 | 0 | 0 | 14 | 40 | 12 | 3 | 3 | 0.1944 | 0.6897 | 0.2069 | 0.0517 | 0.0517 |
| FRONTIER_C | C | exp_v1_frontier_scenC (kimi-k3.1-pro) | ALL | 24 | 20 | 0 | 0 | 0 | 4 | 19 | 1 | 0 | 0 | 0.1667 | 0.9500 | 0.0500 | 0.0000 | 0.0000 |
| C_ONLY_ALL | C | all 4 tiers | ALL | 96 | 78 | 0 | 0 | 0 | 18 | 59 | 13 | 3 | 3 | 0.1875 | 0.7564 | 0.1667 | 0.0385 | 0.0385 |
| SCEN_C_TIER_MODE | C | qwen3:4b | V0 | 6 | 5 | 0 | 0 | 0 | 1 | 1 | 2 | 0 | 2 | 0.1667 | 0.2000 | 0.4000 | 0.0000 | 0.4000 |
| SCEN_C_TIER_MODE | C | qwen3:4b | V1 | 6 | 6 | 0 | 0 | 0 | 0 | 4 | 1 | 1 | 0 | 0.0000 | 0.6667 | 0.1667 | 0.1667 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:4b | V1_resample5 | 6 | 2 | 0 | 0 | 0 | 4 | 1 | 1 | 0 | 0 | 0.6667 | 0.5000 | 0.5000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:4b | V2 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:8b | V0 | 6 | 6 | 0 | 0 | 0 | 0 | 5 | 1 | 0 | 0 | 0.0000 | 0.8333 | 0.1667 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:8b | V1 | 6 | 6 | 0 | 0 | 0 | 0 | 5 | 1 | 0 | 0 | 0.0000 | 0.8333 | 0.1667 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:8b | V1_resample5 | 6 | 4 | 0 | 0 | 0 | 2 | 2 | 2 | 0 | 0 | 0.3333 | 0.5000 | 0.5000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | qwen3:8b | V2 | 6 | 3 | 0 | 0 | 0 | 3 | 0 | 1 | 2 | 0 | 0.5000 | 0.0000 | 0.3333 | 0.6667 | 0.0000 |
| SCEN_C_TIER_MODE | C | deepseek-flash | V0 | 6 | 6 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 1 | 0.0000 | 0.8333 | 0.0000 | 0.0000 | 0.1667 |
| SCEN_C_TIER_MODE | C | deepseek-flash | V1 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | deepseek-flash | V1_resample5 | 6 | 5 | 0 | 0 | 0 | 1 | 5 | 0 | 0 | 0 | 0.1667 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | deepseek-flash | V2 | 6 | 3 | 0 | 0 | 0 | 3 | 0 | 3 | 0 | 0 | 0.5000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | kimi-k3.1-pro | V0 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | kimi-k3.1-pro | V1 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | kimi-k3.1-pro | V1_resample5 | 6 | 6 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 |
| SCEN_C_TIER_MODE | C | kimi-k3.1-pro | V2 | 6 | 2 | 0 | 0 | 0 | 4 | 1 | 1 | 0 | 0 | 0.6667 | 0.5000 | 0.5000 | 0.0000 | 0.0000 |
