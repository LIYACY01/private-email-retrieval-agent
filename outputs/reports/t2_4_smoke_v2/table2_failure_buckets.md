# Table 2b — Failure Buckets and Exclusion Accounting

> Mutually exclusive outcome buckets are computed over valid runs (final_best bucket, best-so-far delivery). `SUCCESS` is shown for completeness; failure-only shares are normalized over `n_failed`. Excluded runs (`INFRA_ERROR` / `CONFIG_ERROR` / invalid traces / invalid JSON files) never enter any capability denominator.

Excluded from capability denominators: INFRA_ERROR=0, CONFIG_ERROR=0, invalid trace records=0, invalid JSON files=0.

| Scope | Scenario | Model | Mode | CodegenMode | NValid | NFailed | ExcludedInfraError | ExcludedConfigError | ExcludedInvalid | Bucket | Count | OutcomeShare | FailureOnlyShare |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLOBAL | ALL | ALL | ALL | ALL | 3 | 1 | 0 | 0 | 0 | SYNTAX_OR_API_ERROR | 0 | 0.0000 | 0.0000 |
| GLOBAL | ALL | ALL | ALL | ALL | 3 | 1 | 0 | 0 | 0 | MEMORY_EXCEEDED | 0 | 0.0000 | 0.0000 |
| GLOBAL | ALL | ALL | ALL | ALL | 3 | 1 | 0 | 0 | 0 | RECALL_BELOW_TARGET | 0 | 0.0000 | 0.0000 |
| GLOBAL | ALL | ALL | ALL | ALL | 3 | 1 | 0 | 0 | 0 | SUBOPTIMAL_PARAMS | 1 | 0.3333 | 1.0000 |
| GLOBAL | ALL | ALL | ALL | ALL | 3 | 1 | 0 | 0 | 0 | SUCCESS | 2 | 0.6667 | 0.0000 |
| CELL | A | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SYNTAX_OR_API_ERROR | 0 | 0.0000 | 0.0000 |
| CELL | A | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | MEMORY_EXCEEDED | 0 | 0.0000 | 0.0000 |
| CELL | A | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | RECALL_BELOW_TARGET | 0 | 0.0000 | 0.0000 |
| CELL | A | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SUBOPTIMAL_PARAMS | 0 | 0.0000 | 0.0000 |
| CELL | A | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SUCCESS | 1 | 1.0000 | 0.0000 |
| CELL | B | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SYNTAX_OR_API_ERROR | 0 | 0.0000 | 0.0000 |
| CELL | B | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | MEMORY_EXCEEDED | 0 | 0.0000 | 0.0000 |
| CELL | B | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | RECALL_BELOW_TARGET | 0 | 0.0000 | 0.0000 |
| CELL | B | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SUBOPTIMAL_PARAMS | 0 | 0.0000 | 0.0000 |
| CELL | B | deepseek-flash | V2 | free | 1 | 0 | 0 | 0 | 0 | SUCCESS | 1 | 1.0000 | 0.0000 |
| CELL | C | deepseek-flash | V2 | free | 1 | 1 | 0 | 0 | 0 | SYNTAX_OR_API_ERROR | 0 | 0.0000 | 0.0000 |
| CELL | C | deepseek-flash | V2 | free | 1 | 1 | 0 | 0 | 0 | MEMORY_EXCEEDED | 0 | 0.0000 | 0.0000 |
| CELL | C | deepseek-flash | V2 | free | 1 | 1 | 0 | 0 | 0 | RECALL_BELOW_TARGET | 0 | 0.0000 | 0.0000 |
| CELL | C | deepseek-flash | V2 | free | 1 | 1 | 0 | 0 | 0 | SUBOPTIMAL_PARAMS | 1 | 1.0000 | 1.0000 |
| CELL | C | deepseek-flash | V2 | free | 1 | 1 | 0 | 0 | 0 | SUCCESS | 0 | 0.0000 | 0.0000 |
