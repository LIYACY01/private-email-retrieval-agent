# TASKS.md — 机器学习理论期末报告（任务 4.1）进度与任务看板

> 唯一进度源。每完成一个任务立刻勾选并补充实测数字与产出路径。
> **当前阶段**：`Phase 4 / TS.2（实验 E1 + E4 云端）已完成验收 → 下一步进入 TS.3（本地 qwen3:8b 扩充 56 格）` ｜ **最新 Git Tag**：`v3-exp-frozen` ｜ **终极止损检查点**：`2027-01-04` ｜ **最终截止**：`2027-01-12`

---

## Phase 0：探测、冒烟与契约冻结（Day 1：2026-12-27）

- [x] **T0.1 实验硬件体检与数据目录隔离** — 已验证 GPU 实验机硬件就绪（i9-13900HX + 15.8 GB RAM + RTX 4060 8 GB + CUDA 13.0）；大体积数据与缓存统一隔离在 `.local_data/`（已加入 `.gitignore`）。
- [x] **T0.2 实验机依赖安装与功能验证** — Python 3.12 环境已装齐并验收 `faiss-cpu 1.16.1`、`rank-bm25 0.2.2`、`sentence-transformers 6.3.0`、`openai 3.76.1`、`python-dotenv 1.2.5`、`datasets 5.2.0`、`umap-learn 0.6.1`（原有 `torch 2.10.0+cu130` CUDA 完好；使用 `faiss.IndexHNSWFlat` 规避本地 C++ 编译需求）。
- [x] **T0.3 加大版 5 引擎机能冒烟测试** — 拉取缓存 `BAAI/bge-small-en-v1.5`；实测 RTX 4060 FP16 向量化 `748–757 封/秒`（3k≈4s, 30k≈40s, 50k≈66s，峰值显存 `373.7 MB`）；实测 10k/30k 全部 5 引擎并提前排掉 3 坑（离线建库与在线服务内存分测、HNSW 走归一化 L2、BM25 与纯向量真值拆分）。
- [x] **T0.4 落盘 `SPEC.md` v0.1、`TASKS.md`、`.gitignore` 与仓库初始化** — 已完成脱敏并建好私有远程仓库。
- [x] **T0.5 Gate 1 独立审查与拍板** — 独立盲审判定 `PASS WITH REVISIONS`（抓出 1 Blocker + 3 Major + 6 Minor）；已全量修订升级至 `SPEC.md` v0.2（改为严格 AST Import 白名单 + 场景 A 增设 `build_time_s <= 0.10s` + 拆清 BM25 独立评测通道 + 写死 Query 构造与指标公式 + 锁定 `serving_peak_wset_mb` 主门控），提交并打 Tag `v0-smoke`。

---

## Phase 1：固定基准数据与 5 引擎底盘（Day 2–4：12/28–12/30）

- [x] **T1.1 下载清洗 Enron 子集并冻结基准快照**（`scripts/prepare_data.py`）
  - 产出：`.local_data/benchmarks/{enron_3k, enron_30k}/` + `outputs/baselines/data_manifest.json`（含原始 CMU Enron SHA256 与所有冻结快照 SHA256）。
  - 实测：CMU 官方归档 `517,401` 封流式扫描（0 解析错，过滤短正文 `11,498`、精确去重 `267,497`、保留 `238,406` 封）；`seed=42` 留出 `500` 封 Holdout 池，`enron_3k` 为 `enron_30k` 前缀子集；RTX 4060 FP16 向量化 `30,225` 条耗时 `53.76s`（`562.3 封/秒`，峰值显存 `1298.1 MB`），`float32` L2 范数精确 `[1.000000, 1.000000]`；元数据完整度 `sender=100% / date=100% / subject=96.84%`。
  - 锚定分布（200 条 Holdout 语义查询 GT Top-1 余弦）：`enron_3k` `p25/p50/p75 = 0.7487 / 0.7807 / 0.8185`（min `0.6509`）；`enron_30k` `p25/p50/p75 = 0.7834 / 0.8104 / 0.8543`（min `0.6706`）。
  - 关键词/元数据专项集：`30` 条（`id_code: 10`, `rare_term: 10`, `metadata_filter: 10` = 5 sender + 5 date_range），已修复初跑双计数 bug 并更新 manifest 哈希。
- [x] **T1.2 并行编写确定性数据体检器与 5 个检索引擎**
  - 模块 A：`src/profiler.py`（实现 `profile_dataset`、`save_diagnostic_plots` 与 CLI 入口，零原文/PII 输出）。
  - 模块 B：`src/engines/{base.py, exact.py, bm25_hybrid.py, hnsw.py, ivf_flat.py, ivf_pq.py, __init__.py}`（统一 L2 度量与 $\cos = 1 - d_{L2}^2/2$；`BaseEngine` 预留 `ChromaEngine`/`IVFSQ8Engine` 扩展口；`base.py` 内置 `PyCallbackIOWriter/PyCallbackIOReader` Unicode 流式读写，彻底修复 Windows 中文路径下 FAISS C++ `fopen` 报错且零双倍峰值内存开销）。
  - 体检单产出：`outputs/baselines/profile_3k.json`、`profile_30k.json` + `outputs/figures/profiler/`（6 张 300 DPI PNG）。
  - 体检核心发现（`enron_3k` / `enron_30k`）：`raw_vectors_mb = 4.39 / 43.95 MB`；`id_code_density = 0.025341 / 0.024686`；`est_intrinsic_dim_90pct = 211 / 217`（高内在维度，预示低 `m` PQ 压缩损失明显）；`pca_var_ratio_top16 = 0.3386 / 0.3363`、`top64 = 0.6119 / 0.6065`；`sample_cosine p50/p90/std = 0.6557/0.7482/0.0740`（3k）vs `0.6543/0.7413/0.0732`（30k）。
  - 5 引擎冒烟验证（GPU 实验机，`build / save / load / search` 全通，冻结快照 SHA256 核验未改）：
    - `enron_3k`：`exact`（`build=0.003s`, `4.39MB`, `Recall@10=1.0000`, `max_cos_err=0.00e+00`）、`hnsw`（`0.638s`, `4.81MB`, `0.9735`）、`ivf_flat`（`0.059s`, `4.51MB`, `0.7555`）、`ivf_pq`（`0.642s`, `0.58MB`, `0.4925`）、`bm25_hybrid`（`0.340s`, `9.79MB`, 语义 `0.4440`，30 条关键词/元数据专项 **`hit@10=30/30`、0 过滤违规**，对比纯向量 `exact` 无过滤 `9/30`）。
    - `enron_30k`：`exact`（`0.025s`, `43.95MB`, `1.0000`）、`hnsw`（`1.633s`, `48.07MB`, `0.9115`）、`ivf_flat`（`0.541s`, `44.36MB`, `0.8625`）、`ivf_pq`（`5.695s`, `1.71MB`, `0.4040`）、`bm25_hybrid`（`3.448s`, `95.27MB`, 30 条关键词/元数据 **`hit@10=30/30`、0 过滤违规**）。
    - 异常校验：`ivf_pq(m=5)`、`bm25_hybrid(docs=None)`、未知引擎名均准确抛 `ValueError`；`bm25.pkl` 不含邮件原文。
  - **留给 T1.3/T1.4 的关键观察**：① `rank_bm25` 在 200 条长语义查询上耗时较大（3k `9.5s` / 30k `124.7s`），印证 `SPEC.md` 将其限定在通道 2（30 条短关键词查询）的正确性；② `ivf_pq` 默认 `m=32, nprobe=16` 在 30k 仅 `1.71MB`（比 HNSW 小 28×）但 `Recall@10=0.4040`，与 `est_intrinsic_dim_90pct=217` 互相印证，T1.4 需重点扫 `m` / `nprobe` 并在必要时评估 `IVF-SQ8`。
  - 脱敏扫描：`src/`、`outputs/baselines/profile_*.json` 敏感词 `0 hits`。
- [x] **T1.3 编写双阶段独立子进程评测器与单元测试**（`src/evaluator.py` + `tests/test_engines_and_eval.py`）
  - 模块：`src/evaluator.py`（严格实现 `SPEC.md` 4.3 双通道 + 双阶段隔离）：通道 1（200 条语义 Query × `{exact, hnsw, ivf_flat, ivf_pq}`，拒绝混入 `bm25_hybrid`）拆分为 Stage A `build_worker`（测 `build_time_s`/`build_peak_wset_mb`/`index_disk_mb`）与 Stage B `serve_worker`（结构性禁止传 `vectors_path`，不加载 `vectors.npy`，复用引擎 `PyCallbackIOWriter/Reader`，测 `base_wset_mb`/`serving_peak_wset_mb`/`serving_wset_delta_mb`/`recall_at_10`/`effective_qps`，单进程默认超时 60s）；通道 2（30 条关键词/元数据 Query × `exact` vs `bm25_hybrid`，汇报 `keyword_hit_at_10`、`mean_recall_at_k`、`mrr_at_k`、`filter_violations` 与分类型拆解）；含硬门槛 `FeasibleQPS` 打分函数。
  - 单测：`tests/test_engines_and_eval.py` 在 GPU 实验机 `kaggle` 环境实跑 **`16 passed in 23.28s`**（覆盖未知引擎、`ivf_pq` 整除与参数校验、`bm25_hybrid` 非空 `docs` 与过滤零违规、5 引擎中文路径存取往返、`exact` 与冻结 GT 零误差、`FeasibleQPS` 边界、双阶段隔离及删除 `vectors.npy` 后 Stage B 仍可独立服务、子进程超时捕获）。
  - 双阶段隔离关键实证（`enron_30k` 默认参数，直接证明为何必须拆分 Stage A / Stage B）：
    - `ivf_pq`（`nlist=128, m=32, nbits=8, nprobe=16`）：Stage A 建库峰值 `340.98 MB`（离线聚类尖峰）→ Stage B 在线服务峰值 **`61.29 MB`**（`delta=9.52 MB`、`disk=1.71 MB`、`Recall@10=0.4040`、`effective_qps=17,704.19`）。
    - `hnsw`（`M=16, efConstruction=200, efSearch=64`）：Stage A 建库峰值 `149.16 MB` → Stage B 在线服务峰值 **`102.28 MB`**（`delta=52.16 MB`、`disk=48.07 MB`、`Recall@10=0.9230`、`effective_qps=25,998.69`）。
    - 对比：`ivf_pq` 在线服务峰值比 `hnsw` 低 **`40.99 MB`（-40.1%）**，工作集增量小 **5.5×**，磁盘体积小 **28.1×**；`exact` 3k/30k 为 `56.98 / 96.79 MB`（`build=0.0028 / 0.0263s`、`Recall@10=1.0000`、`QPS=17,735.49 / 1,103.27`）。
  - 通道 2 专项实证（30 条关键词/元数据 Query）：`enron_3k` `exact` **`9/30`（30.0%, `0.271 ms/q`）** vs `bm25_hybrid` **`30/30`（100.0%, `3.348 ms/q`, `mrr=0.8667`, 0 过滤违规）**；`enron_30k` `exact` **`9/30`（30.0%, `0.902 ms/q`, `id_code=0/10`）** vs `bm25_hybrid` **`30/30`（100.0%, `36.475 ms/q`, `mrr=0.9833`, 0 过滤违规）**。
  - **留给 T1.4 的注意**：`ivf_pq` 在 Stage B 实测仅 `61.29 MB`、空间非常充裕，T1.4 重点扫 `m` / `nprobe` 看能否把 `Recall@10` 拉上 `0.85`（同时按 `SPEC.md` 5.1 备好 `IVF-SQ8` 方案），并校准场景 A/B/C 的 `M_limit` 与 `Oracle_Best_Feasible_QPS`。
- [x] **T1.4 跑基准帕累托前沿、文献双模型交叉审查、P0-4 评测加固并锁定 `SPEC.md` v1.0**（`scripts/run_baselines.py` + `src/engines/ivf_sq8.py` + `src/evaluator.py` P0-4 加固）
  - 产出：`outputs/baselines/pareto_3k.json`（`45/45` OK，`128.6s`）、`outputs/baselines/pareto_30k.json`（`61/61` OK，`495.2s`）、4 张 300 DPI PNG（`outputs/figures/baselines/`）；正式升格 `src/engines/ivf_sq8.py`（FAISS 原生 `QT_8bit`）进入通道 1 主引擎。
  - **文献调研 + 双模型独立交叉审查（Claude Sonnet 5.5 + DeepSeek Pro）**：对标 Google *Agent Quality*、*ABC (arXiv:2507.02825)*、Princeton *AI Agents That Matter*、Anthropic *Demystifying Evals* / $\tau$-bench (`pass^k`)、*SIEVE*、*Agentic AutoRAG*、*AIDE*、*AutoFaiss*，双判官 6 项高度一致 + Claude 独抓 `P0-4` 评测器防作弊补丁，已全部合入 `SPEC.md` v1.0：
    - **场景 A 定稿**：`enron_3k`, `R>=0.98`, `M<=120.0 MB`, `B<=0.10s`, `Oracle_A=26,541.59`（`{ivf_flat, exact}` 双可行，HNSW 被建库门槛拦截）。
    - **场景 B 定稿**：`enron_30k`, `R>=0.92`, `M<=150.0 MB`, `B=+inf`, `Oracle_B=25,270.87`（`hnsw(M=16, efC=200, efS=64)` 最优）。
    - **场景 C 定稿**：`enron_30k`, `R>=0.85`, **`M<=70.0 MB`**, `B=+inf`, `Oracle_C=1,572.43`（`ivf_sq8(nlist=128, nprobe=16)` 最优）。5× Stage B 稳定性实测：`ivf_sq8` 三档 `64.87±0.06 / 65.19±0.52 / 65.46±0.11 MB`（max `66.11 MB`），`ivf_pq(m=128)` 为 `74.58±0.21` / `82.76±0.21 MB`，`exact` 为 `96.79±0.13 MB`，`70.0 MB` 两侧留足 >7σ 隔离带。
    - **P0-4 评测加固**：`src/evaluator.py` 已实现 Stage B 彻底隔离 `gt_path`（父进程独立算 Recall）、每次 rep 打乱 Query 行序防缓存作弊、`validate_pred_indices` 拒收 `-1`/越界/重复 ID、固定 `faiss.omp_set_num_threads(8)`；`pytest` 全绿。
    - **通道 2 专项实测**：`enron_3k` `exact 9/30` vs `bm25_hybrid 30/30`；`enron_30k` `exact 9/30` vs `bm25_hybrid 30/30`（0 过滤违规）。
  - 里程碑已提交并打 Tag **`v1-engines`**（**任务 1.1 终极止损底牌 100% 锁死**）。

---

## Phase 2：自主 Agent 状态机与图文报告器（Day 5–7：12/31–01/02）

- [x] **T2.1 配置三档 Agent 大脑接入（方案 B：`qwen2.5-coder:3b` + `qwen2.5-coder:7b` + 云端 `deepseek-flash`）**
  - 本地两档模型（Ollama `0.40.26`，RTX 4060 Laptop 8 GB，`num_ctx=8192`，`Q4_K_M`，经 OpenAI 兼容接口 `http://127.0.0.1:11434/v1` 串行卸载实测）：
    - `qwen2.5-coder:3b`（`2.1 GB`）：`100% GPU`，`41.5 tok/s`（冷启动 `load_s=29.47s`），VRAM `3,165 / 4,792 MiB`，冒烟返回 `'OK'`。
    - `qwen2.5-coder:7b`（`4.7 GB`）：`100% GPU`，`51.4 tok/s`（热加载 `load_s=3.49s`），VRAM `5,769 / 2,188 MiB`，冒烟返回 `'OK'`。
  - 云端强模型：`.env` 已配置（`.gitignore` 排除，零密钥入库），`https://api.deepseek.com/v1` 返回可用模型 `['deepseek-flash', 'deepseek-v4-pro']`，锁定 `LLM_MODEL=deepseek-flash`，实测冒烟返回 `'OK'`（`latency=0.39s`，`prompt_tok=35`，`completion_tok=8`，含 `reasoning_tokens=6`）。
  - **T2.2 关键避坑记录**：`deepseek-flash` 默认带 `reasoning_tokens`（计入 `max_tokens` / `completion_tokens`），极小 `max_tokens=16` 曾触发 `content=''` 空输出；T2.2 `agent_loop.py` 必须设充足 `max_tokens`（如 `2048–4096`）并在日志中单列 `reasoning_tokens`。
- [x] **T2.2 实现 `src/baselines/`（`V_const`/`V_rand5`/`V_rule` 非 LLM 对照）、`src/agent_loop.py`（V0/V1/V1-resample×5/V2 + `best-so-far` + metric-only 反馈 + 加固 AST 白名单 + free/template 双模式）与 `scripts/run_agent.py`**
  - 产出：`src/baselines/{__init__.py, rule_router.py, non_llm.py}`、`src/agent_loop.py`、`scripts/run_agent.py`、`tests/test_agent_loop.py`、`outputs/baselines/non_llm_baselines.json`（`16,173` bytes，零 LLM 成本）。
  - 验收与实测（GPU 实验机 `kaggle` 环境，`pytest tests -v`）：**`59 passed in 40.71s`**（含原有 `test_engines_and_eval.py` 20 项 + 新增 `test_agent_loop.py` 39 项，覆盖非 LLM 基线、4 类互斥失败桶严格优先级与中性度、AST 防逃逸攻击向量、提示词防泄底、1D 无状态 4 区块上下文重组且零 `reasoning_tokens` 回传、2B 瞬态重试与 `INFRA_ERROR`/`CONFIG_ERROR` 隔离、`length` 截断与空输出扣轮、`best-so-far` 与回退率、原子落盘断点续跑，以及 Stage A/B 真子进程端到端桥接与父进程 `validate_pred_indices` 独立打分）。
  - 审校修补与 **Gate 2a 独立盲审（`dsh` DeepSeek Pro）**：
    - 首轮审校+单测修补：`finish_reason=="length"` → `LENGTH_TRUNCATED`、空输出 → `EMPTY_OUTPUT`、桥接子进程剥离敏感环境变量、Pydantic `dict[str, int]` → `StrictInt`（修复 JSON `true` 隐式强转）。
    - Gate 2a 盲审结论 `PASS WITH REVISIONS`（`BLOCKER: 0 | MAJOR: 1 | MINOR: 7`），未发现 GT 隔离绕过或实质性沙箱逃逸。已落地 5 项采纳修补并复测全绿：`MAJOR-1` 新增 `ConfigError`/`CONFIG_ERROR`/exit `3`（将永久 4xx 与可重试 `INFRA_ERROR`/exit `2` 彻底拆离且续跑不跳过）；`MINOR-2` 从 `FORBIDDEN_ATTRS` 移出纯内存 `json.dumps`/`loads`（保留 `dump`/`load` 封禁）；`MINOR-3` 封禁 `format_map`；`MINOR-6` `_sanitize_for_trace` 补 `Path` 脱敏；`MINOR-7` HTTP `408` 归入瞬态重试。其余 3 项（`MINOR-1` 内循环报错保留模型自身类名、`MINOR-4` 严守 FAISS `(D, I)` 顺序、`MINOR-5` 保持 `base_wset_mb` 与 Phase 1 冻结 JSON 一致）经独立判断维持原状。
  - 三场景零成本非 LLM 基线实测（`outputs/baselines/non_llm_baselines.json`，`n_trials=1000, k_draws=5, seed=42`）：
    - **场景 A**（`Oracle=26,541.59`）：`V_const` 最优 `always_exact`（`SUCCESS`, `FQPS=17,765.41`），`always_hnsw`/`always_ivf_flat` 均 `RECALL_BELOW_TARGET`；`V_rand5` 成功率 `28.9%`（超几何理论 `30.4%`, `mean FQPS=6,646.06`, `p50=0.00`）；`V_rule`（同源事后专家规则上界）选 `exact {}` → `SUCCESS`（`17,765.41`, `66.9%` Oracle）。
    - **场景 B**（`Oracle=25,270.87`）：`V_const` 最优 `always_hnsw`（`SUCCESS`, `25,270.87`），`always_exact` `SUBOPTIMAL_PARAMS`（`1,111.62`），`always_ivf_flat` `RECALL_BELOW_TARGET`；`V_rand5` 成功率 `29.6%`（理论 `29.6%`, `mean FQPS=8,924.84`）；`V_rule` 选 `hnsw(M=16, efC=200, efS=64)` → `SUCCESS`（`25,270.87`, `100.0%` Oracle）。
    - **场景 C**（`Oracle=1,572.43`）：`V_const` 三策略全部 `MEMORY_EXCEEDED`（`96.89 / 102.12 / 97.81 MB > 70.0 MB`, `FQPS=0.00`）；`V_rand5` 成功率 `30.8%`（理论 `29.6%`, `mean FQPS=403.28`, `p50=0.00`）；`V_rule` 选 `ivf_sq8(nlist=128, nprobe=16)` → `SUCCESS`（`1,572.43`, `100.0%` Oracle）。
  - 脱敏扫描：全部新文件与 `non_llm_baselines.json` 无真实主机名/用户名/Tailscale IP/盘符路径/密钥/Box 链接命中（仅 `src/agent_loop.py:643-644` 路径脱敏正则字符类 `\s:\"` 触发 2 处字符模式误报）。
  - 备忘：`python -m src.baselines.non_llm` 触发 `runpy` 包内预导入 `RuntimeWarning`（不影响退出码与结果），后续可按需加小入口或忽略。
- [x] **T2.3 实现 `src/reporter.py`** — 自动生成 Top-K 命中表、时间线/PCA 散点图、汇总 3 图 2 表脚本与 `pass@1`/`pass@3`/`pass^3` + Token 经济帕累托汇总。
  - 产出：`src/reporter.py`（`123,549` bytes）、`tests/test_reporter.py`（`50,652` bytes，31 项单测与回归测）。
  - 核心能力：单次检索业务展示（Top-K Markdown 默认脱敏 sender 且不泄正文、时间线分布图、纯 NumPy 2D PCA 散点图，300 DPI PNG/PDF）；批量汇总严格剔除 `INFRA_ERROR` 与 `CONFIG_ERROR`（不污染分母并单独记账 `excluded_error_tokens`），支持 `pass@1`（附 Wilson 95% CI，不报 3 样本 mean±std）、`pass@3`、`pass^3`、`round1_success_rate`、`final_best` vs `final_last` 与 `regressed_after_success` 回退率（含条件回退率）、`V2 − V1-resample×5` 配对净增益与不均衡告警、4 类互斥失败桶（同时给出 5 项总分布与 4 项纯失败分布，精确和为 `1.0`）、单列 `reasoning_tokens`；核心 3 图 2 表导出入口（`summary.json`、`table1_channel2_bm25.{md,csv}`、`table2_ablation_and_economics.{md,csv}`、`table2_failure_buckets.{md,csv}`、`fig1_pareto_frontiers.{png,pdf}`、`fig2_ablation_pass_rates.{png,pdf}`、`fig3_failure_buckets_and_cost.{png,pdf}`）优雅兼容空 `outputs/runs/`。
  - 验收与实测（GPU 实验机 `kaggle` 环境，`pytest tests -v`）：**`90 passed in 60.23s`**（含原有 59 项 + 新增 31 项）；冒烟导出至 `.local_data/smoke_report_baseline/`（`has_llm_runs=False, warnings=[]`，3 图 PNG+PDF 与 3 表 MD+CSV 及 `summary.json` 全部非空）与 `.local_data/smoke_single_query/`（基于真实 `enron_3k`，Top-K 表 sender 脱敏为 `p***@enron.com`、无正文泄露，时间线 `3000` 封全有日期、`0` 跳过，PCA `PC1=6.27% / PC2=4.02%`）。
  - **Gate 2b 独立盲审（`dsh` DeepSeek Pro）**：初审 `PASS WITH REVISIONS`（`BLOCKER: 0 | MAJOR: 1 | MINOR: 6`）。已全部修补并复测通过（90 passed）：修复单图返回路径契约差异（仓库外 `tmp_path` 返回可打开 POSIX 路径，bundle/`summary.json` 保持相对路径）；`R1`（MAJOR）按 `(scenario, model, mode, codegen, seed)` 确定性去重保留最新记录并记入 `duplicate_seed_runs` / `duplicate_seed_warnings`；`R2` `_seed_match_key` 统一 `42`/`42.0`/`"42"`；`R3` `is_excluded_run` 改用 `EXCLUDED_TERMINAL_STATUSES`；`R4` macro 汇总显式标注 `unweighted_scenario_mean` 并补 `pooled_pass_at_1`；`R5` `_csv_cell` 对非数字公式前缀做 `'` 中和；`R6` token 缺失与 `0` 解耦（`tokens_missing_runs`、`n_valid==0` 时 `mean_*` 为 `None`）。
  - 脱敏扫描：新增文件 `src/reporter.py` 与 `tests/test_reporter.py` 敏感词 **`0 hits`**（仅保留既有 `src/agent_loop.py:642-643` 正则字符类 `\s:\"` 2 处误报）。
- [x] **T2.4 Gate 2 独立审查 + 3 场景单条 V2 验收（已收口并打 Tag `v2-agent`）**
  - 代码与安全加固：独立重构 `src/bridge_worker.py` + `src/sandbox_ast.py`（Stage B 噪声底从 `63.4 MB` 压回 `48.2 MB` 彻底对齐 `evaluator.py`）；完成全链路 × `dsh` DeepSeek Pro 隔离盲审（`judge-t2_4-pipeline-deepseek-pro.md`）并修复全部暴露的 P0/P1 缺陷（Ollama `OLLAMA_CONTEXT_LENGTH=12288` + FlashAttention + `q8_0` KV 实测 `qwen3:4b` `3.64 GB` / `qwen3:8b` `5.75 GB` 100% GPU、`temperature=0.6`/`top_p=0.95`、`max_tokens=8192`、`llm_timeout_s=300s`、`message.reasoning` 提取 + `<think>` 剥离 + `reasoning_tokens_source`、Block 3 未解析散文截断 ≤400 字符 + `FORMAT_GUARD`）；全量单测 **`95 passed in 73.65s`**。
  - 3 场景与多模型实测验收（`outputs/runs/t2_4_smoke_v2/` & `t2_4_smoke_v3/`，已清理旧版 `t2_4_smoke/`）：场景 A/B 云端 `free` 均 `SUCCESS`（1 轮 `14,176.74` / 2 轮 `16,597.30`）；场景 C `template` 下 **`qwen3:4b` 3 轮 `SUCCESS`**（`R=0.9425`, `67.76 MB`, `FQPS=988.61`）与 **`deepseek-flash` 4 轮 `SUCCESS`**（`R=0.9305`, `66.91 MB`, `FQPS=943.14`）；`qwen3:8b` `free`/`template` 均 5/5 轮零语法错并自主发现 `ivf_sq8`；保留 `qwen2.5-coder:3b/7b` 预实验非推理对照并沉淀至 `report/WRITING_NOTES.md`。
  - 里程碑锁定：`SPEC.md` 升至 `v1.0.3`（锁定方案 X 全推理三档双模式主矩阵），全仓脱敏扫描 `0 HITS`，提交并打 Tag **`v2-agent`**。

---

## Phase 3：受控全矩阵实验与数据冻结（Day 8–10：01/03–01/05）

- [x] **T3.1 编写矩阵调度器并单轮试跑核对 Token 成本与日志格式**（`scripts/run_experiments.py` + `tests/test_run_experiments.py`）
  - 产出：`scripts/run_experiments.py`（完整支持方案 X 216 格矩阵、模型最外层串行排布、`outputs/baselines/non_llm_baselines.json` 启动核验、切片过滤 `--pilot`/`--resume`/`--models`/`--scenarios`/`--modes`/`--codegen-modes`/`--seeds`/`--out-dir`/`--dry-run`/`--check-status`，及 4 项过夜硬保险：Ollama 自动拉起与 `/api/ps` 严格校验 `ctx>=12288` + `100% GPU`、每格 1s 探活与崩溃自启 + 切模强制 `keep_alive=0` 卸载显存、连续 3 格 `CONFIG_ERROR`/5 格 `INFRA_ERROR` 自动熔断、原子落盘与 `runner_progress.jsonl` 实时进度/ETA）与 `tests/test_run_experiments.py`（12 项单测）。
  - 单测验收（GPU 实验机 `kaggle` 环境，`pytest tests -v`）：**`107 passed in 74.14s`**（原有 95 项 + 新增 12 项全绿）。
  - 精简 `--pilot` 端到端彩排（`outputs/runs/pilot_t3_1/`，独立隔离不污染 `exp_v1/`；12 格：`场景 A/C × V1 × qwen3:4b / qwen3:8b / deepseek-flash × free/template × seed=42`）：
    - 全程耗时 **`13m49s`**（`exit_code=0`，`12/12` 完成，`0 INFRA_ERROR`、`0 CONFIG_ERROR`，`SUCCESS=5/12`）；Ollama 托管按 `ctx=12288, fa=1, kv=q8_0, max_loaded=1` 自动拉起，实测 `qwen3:4b`（`3.64 GB`, `100.0% GPU`）→ `keep_alive=0` 卸载 → `qwen3:8b`（`5.75 GB`, `100.0% GPU`）→ 卸载 → 云端 `deepseek-flash` → 退出干净停机；
    - 账单与分模型耗时：`qwen3:4b` 4 格 `384.6s`（`26,988 tok` / 思考 `22,818`，场景 C `template` 1 轮 `SUCCESS` `FQPS=979.72`）；`qwen3:8b` 4 格 `381.1s`（`19,158 tok` / 思考 `14,974`，场景 A 双模式 `SUCCESS`）；`deepseek-flash` 4 格 `62.9s`（`12,537 tok` / 思考 `8,158`，场景 A 双模式 `SUCCESS`；总计 `58,683 tok` / 思考 `45,950`）；
    - **T3.2 全 216 格实测外推预算**：单本地模型约 `180–216` 轮 → `qwen3:4b` 约 **`4.8–5.8h`**、`qwen3:8b` 约 **`4.5–5.7h`**（双本地合计约 **`9.3–11.5h`**，建议按模型分两次或整夜挂机跑）；云端 `deepseek-flash` 约 **`0.8–1.4h`**（约 `550k–850k` tokens）；
    - 复跑与报表验收：`--pilot --check-status` 精确报 `completed=12/12`；`--pilot --resume` **`1.08s` 跳过 12/12 格（0 次 Ollama 启动）**；喂给 `python -m src.reporter` 导出至 `.local_data/pilot_t3_1_report/`，**`valid_runs=12, excluded_total=0, warnings=0`**，全部 13 个产物（3 图 PNG+PDF、3 表 MD+CSV、`summary.json`）均非空；脱敏扫描新增文件 `0 HITS`。
- [x] **T3.2a 运行主实验完整受控矩阵（216 格，落盘 `outputs/runs/exp_v1/`）** — 方案 X：3 场景 × `{V_const, V_rand5, V_rule, V0, V1, V1-resample×5, V2}` × 三档全推理模型 `qwen3:4b / qwen3:8b / deepseek-flash` × `free & template` 双模式 × 3 次重复；保留 `qwen2.5-coder:3b/7b` 预实验对照。
  - **执行与验收**（三段自动审查流水线 `--staged --resume`，`exit_code=0`，**全程 `11h03m42s`、`0` 重试**；本地已同步 `216/216` JSON）：
    - `completed=216/216`｜`INFRA_ERROR=0`｜`CONFIG_ERROR=0`｜`corrupt/invalid=0`｜`non_llm_baselines.json: OK`；两档本地模型切模均正常 `keep_alive=0` 卸载并停服，防休眠正常释放。
    - 总账单：`3,007,323` tokens（思考 `2,394,245`，占 `79.6%`）；总 `SUCCESS=112/216`（`51.9%`），桶分布：`SUCCESS=112`、`MEMORY_EXCEEDED=41`、`RECALL_BELOW_TARGET=28`、`SUBOPTIMAL_PARAMS=23`、`SYNTAX_OR_API_ERROR=12`。
  - **三档模型总览与耗时/Token**（单格 `n=3`，汇报精确计数；置信区间与汇总表待 `T3.3` 由 `src/reporter.py` 导出）：
    - **`deepseek-flash`**（`53m31s`, `748,190` tok / 思考 `561,457`=`75.0%`, `165` 轮, `12` 次截断, `0` 非截断语法错）：**`52/72`（`72.2%`）**｜A `24/24`、B `24/24`、C `4/24`｜`free 26/36`、`template 26/36`｜`V0 12/18`、`V1 12/18`、`V1_resample5 13/18`、`V2 15/18`｜桶：`SUCCESS=52, MEMORY=16, RECALL=3, SYNTAX=1`。
    - **`qwen3:8b`**（`5h14m44s`, `971,344` tok / 思考 `772,795`=`79.6%`, `177` 轮, **`0` 次截断**, `14` 轮语法错）：**`36/72`（`50.0%`）**｜A `15/24`、B `16/24`、C `5/24`｜`free 19/36`、`template 17/36`｜`V0 5/18`、`V1 4/18`、`V1_resample5 14/18`、`V2 13/18`｜桶：`SUCCESS=36, RECALL=12, MEMORY=12, SUBOPT=10, SYNTAX=2`。
    - **`qwen3:4b`**（`4h55m28s`, `1,287,789` tok / 思考 `1,059,993`=`82.3%`, `199` 轮, `10` 次截断, `47` 轮非截断语法错）：**`24/72`（`33.3%`）**｜A `10/24`、B `9/24`、C `5/24`｜`free 12/36`、`template 12/36`｜`V0 3/18`、`V1 2/18`、`V1_resample5 12/18`、`V2 7/18`｜桶：`SUCCESS=24, MEMORY=13, RECALL=13, SUBOPT=13, SYNTAX=9`。
  - **场景 C（`M<=70 MB`）核心对照（`V1_resample5` vs `V2`，单格 `n=3`）**：
    - `qwen3:4b`：`free` `1/3` vs `0/3`｜`template` `3/3` vs `0/3`（`V0 1/3 / 0/3`, `V1 0/3 / 0/3`）
    - `qwen3:8b`：`free` `2/3` vs `1/3`｜`template` `0/3` vs `2/3`（`V0 0/3 / 0/3`, `V1 0/3 / 0/3`）
    - `deepseek-flash`：`free` `1/3` vs `1/3`｜`template` `0/3` vs `2/3`（`V0 0/3 / 0/3`, `V1 0/3 / 0/3`）
  - **典型案例与口径锚点**（详见 `report/WRITING_NOTES.md` 第 5 节）：
    - `C_V2_template_qwen3_8b_s42.json`（3 轮 `ivf_sq8`, `R=0.8990`, `66.17 MB`, `QPS=2,588.5`）、`s43`（5 轮 `ivf_sq8`, `R=0.8990`, `66.17 MB`, `QPS=2,582.1`）、`s44`（5 轮 `ivf_sq8`, `R=0.9930`, `66.16 MB`, `SUBOPTIMAL_PARAMS`）；
    - `C_V2_template_qwen3_4b_s43.json`（5 轮全选 `ivf_sq8`，止步 `70.46 MB` 惜败 `0.46 MB`）与 `C_V1_resample5_template_qwen3_4b_s42..44.json`（均 `regressed_after_success=True`，靠 `best-so-far` 锁盘）；
    - **测量口径备忘**：`exp_v1` 统一 `omp_threads=8`，勿与 Phase 1 `pareto_*.json` 默认线程的原始 QPS 混比；Stage 1（无 Ollama 散热占用）场景 A `exact` 为 `~61–68k QPS` vs Stages 2/3（Ollama 满载共享散热）`~43–49k QPS`。
- [x] **T3.2b 定向补充：场景 C 跨厂商云端旗舰上限（24 格，独立落盘 `outputs/runs/exp_v1_frontier_scenC/`）** — 经 `provider="opencode"` 接入 `kimi-k3.1-pro`（2.8T MoE / 104B 激活，零数据留存 `zdr=True`，`max_tokens=12288`，`llm_timeout_s=240s`，省略 `temperature`/`top_p` 遵循官方固定思考采样）。
  - **冒烟与正式执行**：先跑 1 格 `C/V2/template/s42` 冒烟至 `.local_data/smoke_kimi/`（`SUCCESS`, `r=4`, `388.3s`, `39,489` tok / 思考 `34,379` `api`, `98.4 tok/s`, R2 触发 `12,288` 截断）；用户确认额度后放量跑满 24 格（`exit_code=0`，全程 **`1h38m49s`** / `5,933.13s`，`0` 重试，防休眠正常释放，未触碰 `exp_v1/` 216 格）。
  - **验收与账单**：`--check-status` 确认 **`completed=24/24`**｜`missing=0`｜`INFRA_ERROR=0`｜`CONFIG_ERROR=0`｜`corrupt/invalid=0`；`exp_v1/` 仍保持 `216` 文件完好。总账 **`604,755` tokens**（`prompt=74,621`, `completion=530,134`, `reasoning=522,695` = `86.4%`, 全部 `68` 轮 `reasoning_tokens_source="api"`），均速 **`98.4 tok/s`**，按 OpenCode Go 实扣比例估算正赛约 `~$5.56`（含冒烟约 `~$5.92`，占 5h `$12` 上限约半数、月 `$60` 约 `10%`）。
  - **核心结果（单格 `n=3`，汇报精确计数）**：**`4/24`（`16.7%`）**｜桶：`SUCCESS=4, MEMORY_EXCEEDED=19, RECALL_BELOW_TARGET=1, SYNTAX_OR_API_ERROR=0`｜`11/68`（`16.2%`）轮触发 `12,288` 截断、`0` 非截断语法错｜`free`：`V0 0/3, V1 0/3, V1_resample5 0/3, V2 2/3`｜`template`：`V0 0/3, V1 0/3, V1_resample5 0/3, V2 2/3`（注：无反馈 `template` `21/21` 轮 `100%` 盲选 `hnsw` 零截断，`V2 template s44` 因 `3/5` 轮截断失败）。
  - **四级公开参数阶梯闭环净增益（`V2 − V1_resample5`，`n=6` vs `6`）**：`qwen3:4b (4.0B)` **`-4/6`**（`0/6 vs 4/6`）→ `qwen3:8b (8.2B)` **`+1/6`**（`3/6 vs 2/6`）→ `deepseek-flash (552B/16B)` **`+2/6`**（`3/6 vs 1/6`）→ `kimi-k3.1-pro (2.8T/104B)` **`+4/6`**（`4/6 vs 0/6`）；获胜 `FQPS`：`kimi` `1,008.74–1,849.64` vs `deepseek-flash` `4,628.28–6,572.50`。
- [x] **T3.3 升级 `src/reporter.py`、导出全部出版级 300 DPI PNG + 矢量 PDF 图表与 3 张正文表并完成用户设计关卡 4** → 已打 Tag **`v3-exp-frozen`**。
  - **产出与验收**：升级 [src/reporter.py](src/reporter.py) 与 [tests/test_reporter.py](tests/test_reporter.py)（GPU 实验机 `kaggle` 环境实跑 **`114 passed in 95.90s`**）；`python -m src.reporter --dpi 300` 实出 **`valid_runs=240, excluded_total=0, warnings=0, artifacts=21`**，脱敏扫描 **`SANITIZE_HITS=0`**：
    - `outputs/figures/report/fig1_pareto_frontiers.{png,pdf}`（A4 `6.4 in`，Okabe-Ito，`T_build ≤ 0.10 s`，Oracle 星标 + `ivf_pq(m=128) > 70 MB` 反转标注）
    - `outputs/figures/report/fig2_ablation_pass_rates.{png,pdf}`（3 联热力图，`kimi` 仅限场景 C、A/B 斜线 `N/A`，2 行带框 `V_const/V_rand5/V_rule*` 参照）
    - `outputs/figures/report/fig3_failure_buckets_and_cost.{png,pdf}`（场景 C 16 组：`SUCCESS` 贴基线 + hatch 白胶囊计数 + 对数 X 轴 `5k/10k/20k/40k` + 虚线圆环 `estimated` + **方案 A 三行正交带标题图例**）
    - `outputs/figures/report/fig4_frontier_ladder_and_trajectories.{png,pdf}`（左 `V2 vs V1_rs5` 哑铃图 `-4/6 → +1/6 → +2/6 → +4/6` 附 Wilson 95% CI 与重叠声明；右 4 条统一按 `s43` 抽样单局轨迹 + `120–Err*` 纵轴断口）
    - `outputs/reports/table1_channel2_bm25.{md,csv}`、`table2_ablation_and_economics.{md,csv}`（仅 `exp_v1` 216 格，拆列 `Phase1DefaultThreadFQPS` 与 `ExpV1Omp8FQPSMedian`）、`table2_failure_buckets.{md,csv}`（无混合 240 行 `GLOBAL`）、`table3_scenario_c_frontier.{md,csv}`（含 `qwen2.5-coder:3b/7b` `n=1` 预实验附注行）、`summary.json` 及 `outputs/reports/supplementary/` 4 份明细 CSV。
  - **双视觉隔离盲审与用户关卡 4**：OpenCode Go `qwen3.8-flash`（Anthropic Messages 协议两轮）+ `agy` Claude Sonnet 5.5（`--mode plan` 两轮，v2 `PASS_WITH_REVISIONS`）问题已全部核实落地（含 Fig 3 方案 A 图例重做）；**设计关卡 4 用户拍板通过**：锁定当前 4 条 `s43` 轨迹、认可 5 条定性归因标签、放行 4 图 3 表冻结；同时补入 `WRITING_NOTES.md` 第 5.2 节 `seed` 口径诚实声明（`trial_id` 未传入 LLM API）与第 8 节全量 24 局 `V2` 路径频率统计（反 cherry-picking）。

---

## Phase 4：报告撰写、文数审计与打包提交（Day 11–16：01/06–01/12）

- [x] **T4.1 撰写中文期末报告**（[report/main.tex](report/main.tex) + [report/refs.bib](report/refs.bib)，XeLaTeX `ctexart`：3 页单栏前置 + 10 页双栏正文 + 2 页附录，共 **15 页**）
  - **产出与双版本脱敏编译**：`report/main.pdf`（公开匿名版，`15` 页，`MAIN_ANY_PII=False`）与 `report/report_submission.pdf`（被 `.gitignore` 排除的课程提交版，`15` 页，自动加载本地私有 `report/author_local.tex` 完整渲染封面信息）。
  - **内容与图表覆盖**：严格执行 [report/OUTLINE.md](report/OUTLINE.md)，嵌入 6 张冻结实测图（PCA 内生维、PQ vs SQ8 & Stage A/B 内存倒挂、Fig 1–4）+ 3 张原生 TikZ 矢量图（6 引擎原理对比、系统闭环与 GT 隔离架构、评测与 4 类互斥失败桶瀑布图）+ 3 张冻结主表（严格拆列 Phase 1/Phase 3 QPS、`MAIN_ALL 216` vs `FRONTIER_C 24` 分母隔离、`table1_channel2_bm25.md` 冻结耗时、底部 `qwen2.5-coder` `n=1` 附注行）+ 场景 C 24 局全量频率表与 13 篇 BibTeX 文献；附录 A/B 收录 5 段真实核心源码与一键复现指南。
  - **自检与脱敏验收**：`xelatex` + `bibtex` 0 错误、0 缺失字符、0 未定义/未引用标签；`latex-thesis-zh` `deai_check.py` 痕迹仅 `1.6%–1.7%`；逐页视觉预览确认 15 页版面与 3 张 TikZ 无重叠截断；`TEX_SANITIZE_HITS=0`（未触碰 `outputs/`，待进入 `T4.2` 独立跨模型盲审）。
- [x] **T4.2 Gate 3 多视角隔离盲审、逐项修订与双版本 PDF 验收**
  - **四道独立盲审证据**（全部落盘于 `.local_data/dsh-tasks/`，零触碰冻结 `outputs/`）：
    1. **文数与公式盲审（`dsh` DeepSeek Pro）**：`PASS WITH REVISIONS`（**`0 BLOCKER | 0 MAJOR | 5 MINOR`**），全 4 表、Wilson CI、216/24/96 分母隔离、Phase 1/Phase 3 QPS 拆列、`table1` 冻结耗时、`seed=trial_id`、禁单调 Scaling Law 与 `s43/s44` 原始 JSON 逐项吻合；采纳 4 项（Eq.(4) 补吞吐门说明、附录 A.1/A.2 改为 `src/` 逐字节选、`46.5× → 46.54×`、5× 复测值显式溯源 `SPEC.md`），驳回 1 项（不改冻结 `summary.json`）。
    2. **审稿门控脚本体检（`paper-audit` + `latex-thesis-zh`）**：`check_claim_forward` `0` 命中、`blind_review` clean；修订后 `deai_check --analyze` 正文 AI 痕迹清零（剩余 5 处均为 TikZ/表格代码行）。
    3. **中文去 AI 味与学术表达盲审（`agy` Claude Sonnet 5.5 `--mode plan`）**：全量采纳 25 项（含摘要 `48/48` 修正为 `deepseek-flash` 四模式合计、区分 `V1_rs5` 回退与 `V2` 构造性早停 0% 回退、修正图 1“非低维流形”线性 PCA 边界、校准 4B Capability Floor 与表 9 一致、去除内部代号 `T1.2`/`方案 A` 及口语词）及 3 处数值自洽核对（`3.9–4.3 MB` 隔离带、`60%–85%` 有效带宽、`21` 轮 = `V0/V1/V1_rs5` 合计）。
    4. **双视觉 PDF 版面终审（OpenCode Go `qwen3.8-flash` 全 15 页快筛 + `agy` Claude Sonnet 5.5 关键页细审）**：定位并根治 `1 BLOCKER`（附录 A.2 双栏代码盒越界）+ `5 MAJOR`（图 2 面板 4/6 裁切接触、图 4 GT 隔离墙文字穿线、图 6 单栏字号过小、图 8/9 漂移及第 12→13 页“截断损耗。”孤行）。
  - **终编与硬验收结果**：`report/main.pdf`（匿名版，**精确 15 页**，`MAIN_COVER_HAS_ANON=True`，**`MAIN_ANY_PII=False`**）与 `report/report_submission.pdf`（提交版，**精确 15 页**，`SUBMISSION_HAS_LOCAL_AUTHOR=True`，被 `.gitignore` 永久排除）；`xelatex` + `bibtex` **0 错误、0 Warning、0 Overfull hbox、0 缺失字符**；全仓 `report/main.tex` 与 `report/refs.bib` 脱敏正则扫描 **`0 HITS`**，`outputs/` 保持 `v3-exp-frozen` 零改动。
- [x] **TS.1（实验 E2）C++ 内存反转临界曲线（`N=10k→200k`）、预计算表开关实证与 `omp=8` 门控敏感性审计** — 零 LLM；细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.1`。
  - **新增文件与产物**（冻结基线零改动）：[scripts/run_supp_mechanics.py](scripts/run_supp_mechanics.py)、[tests/test_supp_mechanics.py](tests/test_supp_mechanics.py)、[outputs/baselines/supp_memory_crossover.json](outputs/baselines/supp_memory_crossover.json)（`119,235` B）、[outputs/baselines/supp_omp8_gate_sensitivity.json](outputs/baselines/supp_omp8_gate_sensitivity.json)（`79,062` B）、`outputs/figures/report/fig_supp_memory_crossover.{png,pdf}`（`143,893` B / `29,247` B，A4 `6.4 in` Okabe-Ito、`CIDFontType2` Type 42 矢量字体、300 DPI PNG + PDF，已逐元素视觉核验零重叠截断）。
  - **200k 向量缓存与一致性校验**（仅缓存于 GPU 主机 `.local_data/benchmarks/supp_enron_200k/vectors.npy`，`292.97 MiB`，不入 Git）：流式解析 `517,401` 封去重保留 `238,406` 封（`468.88s`）；与冻结 `enron_30k` **30,000/30,000 精确文本前缀一致**，256 封抽检重编码 **`min_cos = 1.000000`、`mean_cos = 1.000000`**；尾部 `170,000` 封 FP16 编码 `303.19s`（`560.7 docs/s`，峰值显存 `1,362.7 MB`，L2 范数精确 `[1.000000, 1.000000]`）。
  - **E2A（`enron_30k` `use_precomputed_table` 开关 5× Stage B，`omp_threads=8`）**：实测 `use_precomputed_table=0` 会触发 FAISS 自动建表，改用 `IO_FLAG_SKIP_PRECOMPUTE_TABLE` + `use_precomputed_table=-1` 实现加载期零分配。`ivf_pq(nlist=128, m=128, nprobe=64)` 开表 `81.16 ± 0.07 MiB`（`table=16.00 MiB`, `load_bump=20.84`, `search_bump=7.87`, `QPS=991.9`, `R@10=0.8525`）vs 关表 `65.18 ± 0.30 MiB`（`table=0.00 MiB`, `load_bump=4.70`, `search_bump=7.99`, `QPS=228.2`, `R@10=0.8525`）→ **内存差 `15.98 MiB`、开表吞吐 `×4.35`、Recall 零变化**；`nlist=64` 开表 `72.99 ± 0.18 MiB`（`QPS=664.1`）vs 关表 `64.95 ± 0.19 MiB`（`QPS=202.1`）→ **内存差 `8.04 MiB`、吞吐 `×3.29`**；`ivf_sq8(nlist=128, nprobe=16)` 为 `69.74 ± 0.17 MiB`（`load_bump=11.70`, `search_bump=5.51`, `QPS=1092.4`, `R@10=0.8590`；对照 `src/evaluator.py` `base_rss=50.32`, `load_bump=11.67`, `search_bump=5.42`, `QPS=1100.3`，增量一致、仅脚本 `base_rss` 高 `+2.1 MiB`）。
  - **E2B（`N=10k→200k` 3× Stage B 内存反转曲线）**：`N=10k/30k/60k/100k/150k/200k` 上 `SQ8 = 62.09 / 69.74 / 81.08 / 96.00 / 114.71 / 133.39 MiB` vs `PQ_ON = 78.46 / 80.90 / 85.14 / 90.59 / 97.14 / 103.81 MiB` vs `PQ_OFF = 62.58 / 65.22 / 69.16 / 74.22 / 81.21 / 87.81 MiB`（`ON − SQ8 = +16.37 / +11.16 / +4.07 / -5.41 / -17.57 / -29.58 MiB`）。磁盘斜率 `R²=1.0000`（`SQ8=3.7384`, `PQ=1.2970 MiB/10k` 零误差）；在线峰值斜率 `R²>=0.9998`，**实测交叉点 `N*`：OLS `77,159.7`、分段线性插值 `[60k, 100k]` `77,162.3`**（对比纯载荷理论 `67,060`〔含 `0.375 MiB` 子码本与 `16 MiB` 表、扣 `3,072 B` SQ8 元数据〕与仅表理论 `65,536`，多出的 `~10.1k` 正好来自 PQ 额外 `~2.4 MiB` 检索缓冲）。
  - **E2C（`omp_threads=8` 门控复测与 240 局离线敏感性审计，声明 `V2` 旧门限早停属保守下界）**：`Q_ref^{omp8}`（三场景 Top-1 排名均未变）为 `A=19,800.14`（`×0.75`）、`B=15,417.53`（`×0.61`）、`C=1,085.57`（`×0.69`）。`phase1_frozen` 回判 `240/240` 零翻转（`116 SUCCESS`）；切至 `omp8_ref_median`（`A=9,900.07`, `B=7,708.77`, `C=542.78`）仅 **`+3` 局翻转（全在场景 C `SUBOPTIMAL_PARAMS→SUCCESS`，`0` 局 `early_stop`）**，`116→119`，其中 **`qwen3:8b` 场景 C `V2` 由 `3/6` 升至 `5/6`（`V2−V1_rs5` 由 `+1/6` 升至 `+3/6`）**；切至 `phase3_global_max`（`A=73,604.5`, `B=53,273.7`, `C=6,572.5`〔自由写码 `by_residual=False` 跳过预计算表〕）则 `116→98`（`18` 局翻转，含 `8` 局 `early_stop`）。
  - **验证与脱敏**：GPU 主机全量 `pytest tests -v` **`121 passed in 88.81s`**（既有 `114` + 新增 `7`）；全部新增文件与产物脱敏扫描 **`SANITIZE_HITS=0`**。
- [x] **TS.2（实验 E1 + E4 云端）调度器 `--temperature` 透传 + `deepseek-flash` 场景 C 同温切片（`T=0.6`, 20 格）与基线扩充（`seeds 45..51`, 56 格）** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.2`。
  - **改动与单测**：[scripts/run_experiments.py](scripts/run_experiments.py) 仅新增可选 `--temperature` 与 `--top-p`（默认 `None`，透传至 `run_matrix` / `run_staged_matrix` 含重试 pass，零破坏既有行为）；[tests/test_run_experiments.py](tests/test_run_experiments.py) 新增 2 项回归单测（`test_sampling_override_defaults_none_and_forwards_cleanly`、`test_ts2_slice_counts`）。GPU 实验机全量 `pytest tests -v` **`123 passed in 89.85s`**（既有 `121` + 新增 `2`）。
  - **先冒烟再放量与隔离审计**：2 格冒烟（`.local_data/smoke_ds_t06`, `exit_code=0`, `4m32s`）核验 `temperature=0.6, top_p=0.95`、`reasoning_tokens_sources=["api"]` 无异常；正式两切片 `--check-status` 均为 **`completed=20/20`** 与 **`completed=56/56`**（合计 **`76/76` 完成、`0 INFRA_ERROR`、`0 CONFIG_ERROR`、`0` 非截断语法错、全部 `reasoning_tokens_sources=['api']`**）。冻结基线完好（`outputs/runs/exp_v1/` `216` 格、`outputs/runs/exp_v1_frontier_scenC/` `24` 格零改动）；全量 `80` 份新增/修改文件脱敏扫描 **`SANITIZE_HITS=0`**。
  - **切片 1（`outputs/runs/exp_v1_supp_ds_t06_scenC/`，20 格，`V2`, `T=0.6, top_p=0.95`, `exit_code=0`）vs `V2@T0.0`（合并 `exp_v1` `s42–s44` + 切片 2 `s45–s51`, 20 格）**：
    - `s42–s44`（同编号 `n=6`）：`T=0.0` **`3/6`（`50.0%`）**（`free 1/3, tmpl 2/3`，截断 `8/25=32.0%`，均 `38,403` tok）vs `T=0.6` **`5/6`（`83.3%`）**（`free 2/3, tmpl 3/3`，截断 `3/22=13.6%`，均 `25,280` tok）；
    - `s42–s51`（全量 `n=20`）：`T=0.0` **`11/20`（`55.0%`）**（`free 4/10, tmpl 7/10`，截断 `25/89=28.1%`，总 `786,193` / 均 `39,310` tok，思考 `84.4%`，`FQPS` `813.2–5,466.3`，全部 11 胜为 `ivf_sq8`）vs `T=0.6` **`12/20`（`60.0%`）**（`free 4/10, tmpl 8/10`，截断 `17/82=20.7%`，总 `652,782` / 均 `32,639` tok〔省 `17.0%`〕，思考 `82.5%`，`FQPS` `790.7–1,359.5`，`11` 胜 `ivf_sq8` + `1` 胜网格外 `ivf_pq(nlist=72, m=128, nbits=8, nprobe=32)`〔`C_V2_template_deepseek-flash_s42`, `69.637 MB`, `R=0.8505`〕）。配对：`free` `both=1/only0=3/only6=3/neither=3`；`template` `both=5/only0=2/only6=3/neither=0`。**关键洞察**：`s42–s44` 看似跳涨 `+33 pp`，扩至 `n=20` 后胜率差收窄为 `+1/20`（`+5 pp`），但 `T=0.6` 仍降低截断率（`28.1%→20.7%`）与均值 Token（`-17.0%`）；显著性待 `TS.4` Fisher 精确检验判定。
  - **切片 2（`outputs/runs/exp_v1_supp_scenC_ext/`，56 格默认采样，`1h36m34s`, `exit_code=0`, 总 `1,036,227` tok / 思考 `840,255`）合并 `exp_v1` `s42–s44` 后云端 `n=20/arm` 初步统计**：
    - `V0`（`T=0.0`）：**`0/20`（`0.0%`）**（`free 0/10, tmpl 0/10`，截断 `4/20=20.0%`，均 `6,754` tok；桶：`MEMORY_EXCEEDED=16, SYNTAX_OR_API_ERROR=4`）；
    - `V1`（`T=0.0`）：**`0/20`（`0.0%`）**（`free 0/10, tmpl 0/10`，截断 `0/20=0.0%`，均 `5,404` tok；桶：`MEMORY_EXCEEDED=19, SUBOPTIMAL_PARAMS=1`）；
    - `V1_resample5`（`T=0.7`）：**`4/20`（`20.0%`）**（`free 3/10, tmpl 1/10`，截断 `3/100=3.0%`，均 `23,520` tok；桶：`SUCCESS=4, MEMORY_EXCEEDED=15, SUBOPTIMAL_PARAMS=1`，`FQPS` `984.5–6,572.5`）；
    - `V2`（`T=0.0`）：**`11/20`（`55.0%`）**（`free 4/10, tmpl 7/10`，截断 `25/89=28.1%`，均 `39,310` tok；桶：`SUCCESS=11, RECALL_BELOW_TARGET=7, SUBOPTIMAL_PARAMS=1, MEMORY_EXCEEDED=1`）。
    - 注：`outputs/runs/exp_v1_supp_scenC_ext/` 已为 `TS.3`（`qwen3:8b`, 56 格）与 `TS.3b`（`qwen3:4b`, 56 格）预留共存目录（满配 `168` 格）。
  - **跨批次吞吐物理根因定位与 `SPEC.md` v1.0.7 审校拍板**：实测确认 GPU 实验主机电源方案始终为高性能（`PROCTHROTTLEMAX=100%`），`exp_v1`（`12-31`）与后续批次的 `~4.6×` 吞吐差源自 **Windows 11 混合架构（`i9-13900HX` `8P+16E`）对无窗口 SSH Session-0 后台子进程的默认 E 核簇调度**（实测默认/绑 E 核 `16..31` 建库 `0.930s`/`858.1 QPS` vs 绑 P 核 `0..15` + `HIGH_PRIORITY_CLASS` 建库 `0.247s`/`3,961.7 QPS` = `4.62×`，`Recall@10` 与 `serving_peak_wset_mb` 零变化）。保持 `TS.3/TS.3b` 与 `TS.2` 严格同机态对称，不改子进程优先级，已将 `G1/G2/G0` 三级门控 + 同机态配置重放、`free/template` 分层主检验、`Tokens/Success`、双口径截断率及 `E1` 零温度偏差定性同步写入 [SPEC.md](SPEC.md) `v1.0.7`（现已增补 `E5` 升至 `v1.0.8`）与 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md)。
- [ ] **TS.3（实验 E4 本地 8B）场景 C 本地 `qwen3:8b` 追加 `seeds 45..51`（56 格）扩充至每臂 `n=20`** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.3`（先 `--dry-run` 核验 56 格，同目录共存落盘 `outputs/runs/exp_v1_supp_scenC_ext/` 累计 `112/168`；Ollama `100% GPU` & `ctx=12288` 全程探活）。
- [ ] **TS.3b（实验 E4 本地 4B）场景 C 本地 `qwen3:4b` 追加 `seeds 45..51`（56 格）全对称扩充至每臂 `n=20`** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.3b`（确认 `qwen3:8b` 已卸载后跑 `--dry-run` 核验 56 格，同目录满配 `168/168`，正式检验 4B `V2 vs V1_rs5` 负增益反转）。
- [ ] **TS.3c（实验 E5 旗舰 `kimi` 核心对决）场景 C `kimi-k3.1-pro` 补跑 `V1_resample5 + V2` 追加 `seeds 45..51`（28 格，待用户后续自行执行）** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.3c` 与 [SPEC.md](SPEC.md) `v1.0.8` 第 5.3 节 `E5`（独立落盘 `outputs/runs/exp_v1_supp_frontier_scenC_ext/`，严禁写回 `exp_v1_frontier_scenC/`；按 OpenCode Go `5h $12` 滚动窗口分两批执行：先 `V2` 14 格 `~$6.0` / `~1.5h`，重置后再跑 `V1_resample5` 14 格 `~$5.0` / `~1.7h`；`V0/V1` 维持 `n=6` 独立参考）。
- [ ] **TS.4（实验 E3 + 统计汇总）单任务端到端图文检索交付实例 + `n=20` 分层/合并 Fisher 精确检验、三级门控校准与补充图导出** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.4` 与 [SPEC.md](SPEC.md) `v1.0.8` 第 5.3 节（产出 `outputs/reports/demo_single_query_topk.md`、`fig_demo_query_results.{png,pdf}`、`table_supp_scenC_n20.{md,csv}`、`supp_statistical_tests.json`、`fig_supp_scenC_n20.{png,pdf}`；含 `G1/G2/G0` 三级门控 + 同机态配置重放、`free/template` 分层主检验、`Tokens/Success` 与双口径截断率，及可选纳入 `TS.3c` `kimi` 核心对决 `n=20`；须过 `pytest` 与 **Gate 2b-supp** `dsh` DeepSeek Pro 盲审）。
- [ ] **TS.5 终稿 `report/main.tex` 五处审稿硬伤闭环修订 + 四道 Gate 3 独立盲审复验** — 细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 第 2 节 `TS.5`（核销瑕疵 #1–#5，融回表征–反馈耦合、`E1` 零显著温度偏差与桶迁移、Equal-Call `Tokens/Success`、混合架构 P/E 核会话校准；重过文数盲审、去 AI 味/主张前置体检、双视觉 PDF 版面终审与双版本匿名脱敏编译）。
- [ ] **T4.3 整理一键复现入口与 `README.md` 并打包提交** — 衔接 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md) 的 `TS.6`（`pytest` 全绿、脱敏扫描 `0 HITS`、打 Tag `v4-final-submission`、确认无 `.env` / `.local_data/` 残留，2027-01-12 前提交完成）。
