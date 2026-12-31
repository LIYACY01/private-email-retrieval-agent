# Table 1 — Channel 2 Keyword/Metadata Results (Enron 3k and 30k)

> Channel 2 (keyword/metadata queries, 30 queries) is reported separately from Channel 1 (semantic ANN Recall@10). Values in this table are never mixed with Channel 1 semantic Recall@10 or serving-memory metrics.

| Dataset | Channel | Method | QueryType | n_queries | hits | keyword_hit_at_10 | mean_recall_at_k | mrr_at_k | avg_query_ms | filter_violations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| enron_3k | Channel 2 (Keyword/Metadata) | exact | overall | 30 | 9 | 0.3000 | 0.2151 | 0.1722 | 0.2400 | 0 |
| enron_3k | Channel 2 (Keyword/Metadata) | exact | id_code | 10 | 1 | 0.1000 | 0.1000 | 0.0333 |  |  |
| enron_3k | Channel 2 (Keyword/Metadata) | exact | rare_term | 10 | 3 | 0.3000 | 0.0454 | 0.1750 |  |  |
| enron_3k | Channel 2 (Keyword/Metadata) | exact | metadata_filter | 10 | 5 | 0.5000 | 0.5000 | 0.3083 |  |  |
| enron_3k | Channel 2 (Keyword/Metadata) | bm25_hybrid | overall | 30 | 30 | 1.0000 | 0.9413 | 0.8667 | 3.2750 | 0 |
| enron_3k | Channel 2 (Keyword/Metadata) | bm25_hybrid | id_code | 10 | 10 | 1.0000 | 1.0000 | 0.8000 |  |  |
| enron_3k | Channel 2 (Keyword/Metadata) | bm25_hybrid | rare_term | 10 | 10 | 1.0000 | 0.8238 | 0.8000 |  |  |
| enron_3k | Channel 2 (Keyword/Metadata) | bm25_hybrid | metadata_filter | 10 | 10 | 1.0000 | 1.0000 | 1.0000 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | exact | overall | 30 | 9 | 0.3000 | 0.0895 | 0.1678 | 0.7870 | 0 |
| enron_30k | Channel 2 (Keyword/Metadata) | exact | id_code | 10 | 0 | 0.0000 | 0.0000 | 0.0000 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | exact | rare_term | 10 | 6 | 0.6000 | 0.1343 | 0.3200 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | exact | metadata_filter | 10 | 3 | 0.3000 | 0.1343 | 0.1833 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | bm25_hybrid | overall | 30 | 30 | 1.0000 | 0.7855 | 0.9833 | 36.6290 | 0 |
| enron_30k | Channel 2 (Keyword/Metadata) | bm25_hybrid | id_code | 10 | 10 | 1.0000 | 0.9000 | 1.0000 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | bm25_hybrid | rare_term | 10 | 10 | 1.0000 | 0.5914 | 0.9500 |  |  |
| enron_30k | Channel 2 (Keyword/Metadata) | bm25_hybrid | metadata_filter | 10 | 10 | 1.0000 | 0.8650 | 1.0000 |  |  |
