# SPEC.md (v1.0.8) — 私有邮件检索系统 Agent（任务 4.1）

> **状态**：`v1.0.8（在完整保留 v1.0.5 / v3-exp-frozen 冻结基线与 T4.2 15 页初版报告存档的前提下，第 5.3 节新增 E5：kimi-k3.1-pro 场景 C 核心对决 V1_resample5 + V2 扩充至 n=20/arm 共 28 格独立落盘，V0/V1 保持 n=6；完整沿用 v1.0.7 全部五项统计审校门禁）`。
> **对应课程要求**：《机器学习理论》期末报告任务 4.1（截止 **2027-01-12**；核心算法设计或分析 ≥ 5 页；提交 Word/PDF + 完整可复现代码）。

---

## 1. 目标与边界（What & Explicit Non-Goals）

### 1.1 系统目标
构建一个**独立可运行的纯 Python 私有邮件检索系统 Agent**（非聊天软件 Skill/Prompt）。用户通过单条 CLI 命令输入“邮件数据集目录 + 精度/内存/建库硬约束 + 查询问题”，系统自动执行确定性闭环：

```text
Profile（数据体检）→ Route/Propose（算法与超参决策）→ CodeGen（生成可执行检索程序）
→ Isolated Verify（严格 AST 白名单校验 + 双阶段隔离子进程实测 + 父进程独立打分）
→ Diagnose/Retry（metric-only 反馈：内循环修错 / 外循环调参或换算法，≤5轮，保留 best-so-far）
→ Report（输出 Top-K 业务命中表 + 性能/成本/聚类可视化图表）
```

### 1.2 明确不做什么（Non-Goals）
- **不微调/不自训练大模型**：Embedding 固定使用预训练 `BAAI/bge-small-en-v1.5`（RTX 4060 FP16 推理）；Agent 大脑通过 OpenAI 兼容接口调用现成云端 API 或本地 Ollama 模型。
- **不引入重型 Agent 框架 / 多 Agent 拆分 / 树搜索**：不使用 LangChain / LlamaIndex / AutoGen，不将 Diagnoser 与 Proposer 拆为多 LLM，不做完整 AIDE 树搜索（用宿主确定性 `best-so-far` 覆盖核心收益）。
- **不开发前端 Web UI / 移动端界面**：交付物为 CLI 程序、Markdown/PNG 图文报告与学术论文 PDF/Word。
- **1 月 12 日前不集成 Chroma DB / Yankee AI / AutoFaiss**：仅在 `src/engines/base.py` 预留 `BaseEngine` 插件接口供后续扩展；非 LLM 规则基线采用 20 行轻量启发式规则表实现。
- **不向云端上传原始邮件正文**：发给云端 LLM 的仅包含统计画像 `DataProfile` JSON、约束条件与执行指标/报错摘要，原始邮件与向量库全程留在本地。
- **Agent 决策空间聚焦通道 1（向量 ANN）**：本实验 Agent 的自动选型与代码生成范围限定为资源约束下的向量 ANN 索引（`exact` / `hnsw` / `ivf_flat` / `ivf_pq` / `ivf_sq8`）；通道 2（`bm25_hybrid` + 元数据预过滤）作为确定性业务能力验证（报告表 1），不在 LLM 自由写码决策空间内（诚实披露范围边界，不越界宣称）。
- **不做 OS 级容器沙箱与并发压测**：本机可信实验环境下采用「严格 AST 白名单 + 父子进程 GT 隔离 + 超时隔离子进程」，如实声明安全边界；吞吐指标为 200 条批查询均值延迟倒数（`effective_qps`），非多客户端并发压测。

---

## 2. 仓库目录与存储契约

| 目录 | 职责 | 进 Git / 提交打包 |
| :--- | :--- | :--- |
| `src/` | 核心源码：`profiler.py`、`engines/`、`evaluator.py`、`baselines/`（非 LLM 对照）、`agent_loop.py`、`reporter.py` | ✅ |
| `scripts/` | 入口脚本：`prepare_data.py`、`run_baselines.py`、`run_agent.py`、`run_experiments.py` | ✅ |
| `tests/` | 单元与契约测试（`pytest`） | ✅ |
| `outputs/` | 小体积实验产物：`baselines/`、`runs/`（轨迹 JSON）、`figures/`（300 DPI PNG/PDF）、`reports/` | ✅ |
| `report/` | 6–8 页中文期末报告源码与最终 PDF/Word | ✅ |
| `.local_data/` | 原始 Enron 数据、冻结基准快照（`benchmarks/enron_3k`, `enron_30k`）、临时索引与运行工作目录 | ❌（`.gitignore` 排除） |

> **硬件口径唯一性**：所有向量化、6 引擎基准与 Agent 实测**一律在同一台 GPU 实验主机（i9-13900HX + 15.8 GB RAM + RTX 4060 8 GB, Python 3.12 + CUDA 13.0）上运行**，严禁跨不同硬件混比耗时、QPS 或内存数据。

---

## 3. 固定基准数据集与真值契约（Control，Phase 1 已冻结）

1. **数据源、去重与冻结清单（CMU Enron Email Corpus, Klimt & Yang 2004）**：
   - 原始归档 `517,401` 封流式清洗（0 解析错，过滤 `< 30` 字符短正文 `11,498` 封，按 `(subject, body_prefix_200)` 精确去重 `267,497` 封，保留 `238,406` 封），原始文件及全部冻结快照 SHA256 已固化于 `outputs/baselines/data_manifest.json`。
   - **正式实验规模固定为两档只读快照**（`seed = 42` 确定性划分；Phase 0 冒烟中测算的 50k 仅作算力外推参考）：
     - 先留出 `500` 封 **Holdout 邮件**（不入检索库）；
     - **`enron_3k`**：`N = 3,000` 封（场景 A，为 `enron_30k` 前缀子集）；
     - **`enron_30k`**：`N = 30,000` 封（场景 B、C）。
2. **向量与距离度量统一**：
   - Embedding 模型固定 `BAAI/bge-small-en-v1.5`（384 维，RTX 4060 FP16 推理，导出 `float32` 严格 **L2 单位归一化** $\|x\|_2 = 1$）。
   - **全部 5 个 FAISS 向量引擎统一使用 L2 度量**（`IndexFlatL2`、`IndexHNSWFlat(d, M)`、`IndexIVFFlat(..., METRIC_L2)`、`IndexIVFPQ(..., METRIC_L2)`、`IndexIVFScalarQuantizer(..., QT_8bit, METRIC_L2)`）。单位球面上 $\|x - y\|_2^2 = 2 - 2\langle x, y\rangle$，对外展示余弦相似度 $\cos = 1 - d_{L2}^2 / 2$。
3. **两套 Query 集与真值分离**：
   - **主通道——语义评测集（`queries_semantic.json`，200 条）**：由 Holdout 抽取 200 封确定性拼接 `Subject + 首段前 200 字符` 构造，以 **`Exact Flat (IndexFlatL2)`** Top-10 为唯一 Ground Truth（`gt_semantic.npy`）。**口径声明**：`Recall@10` 为近似检索（ANN）相对暴力精确检索的召回率（`ann-benchmarks` 标准），非人工相关性标注。实测锚定分布良好：`enron_3k` GT Top-1 余弦 `p25/p50/p75 = 0.7487 / 0.7807 / 0.8185`；`enron_30k` 为 `0.7834 / 0.8104 / 0.8543`。
   - **专项通道——关键词与元数据业务集（`queries_keyword.json`，30 条）**：`id_code: 10` + `rare_term: 10` + `metadata_filter: 10`（5 sender + 5 date_range），专用于验证 `Exact` vs `BM25 Hybrid`（及元数据过滤）与生成表 1，绝不与通道 1 混测。

---

## 4. 模块接口契约（核心模块与 P0-4 防作弊加固）

### 4.1 `src/profiler.py`（确定性数据规律诊断器）
函数签名：`profile_dataset(benchmark_dir: Path, sample_pairs: int = 2000, seed: int = 42) -> dict`

核心实测基准特征（`enron_3k` / `enron_30k`）：
- `raw_vectors_mb`: `4.39` / `43.95 MB`
- `id_code_density`: `0.0253` / `0.0247`（匹配精确编号/长数字正则占比）
- `est_intrinsic_dim_90pct`: `211` / `217`（抽样 `min(N, 5000)` 向量 PCA 累计解释方差首次 `>= 0.90` 所需维度——高内在维度直接解释了低 `m` PQ 压缩损失剧烈）
- `pca_var_ratio_top16`: `0.3386` / `0.3363`；`top64`: `0.6119` / `0.6065`
- `sample_cosine p50/p90/std`: `0.6557/0.7482/0.0740`（3k）vs `0.6543/0.7413/0.0732`（30k）

### 4.2 `src/engines/`（6 个可插拔检索引擎）
`src/engines/base.py` 定义抽象基类 `BaseEngine`（`build / save / load / search`，内置 `PyCallbackIOWriter/Reader` 支持 Windows Unicode 路径流式读写；预留 `ChromaEngine` 扩展位）：

| 引擎名 | 归属通道 | 底层实现 | 超参契约 |
| :--- | :--- | :--- | :--- |
| `exact` | 通道 1 & 2 | `faiss.IndexFlatL2` | `{}` |
| `hnsw` | 通道 1 | `faiss.IndexHNSWFlat` | `{"M": int, "efConstruction": int, "efSearch": int}` |
| `ivf_flat` | 通道 1 | `faiss.IndexIVFFlat` | `{"nlist": int, "nprobe": int}` |
| `ivf_pq` | 通道 1 | `faiss.IndexIVFPQ` | `{"nlist": int, "m": int, "nbits": int, "nprobe": int}`（`384 % m == 0`） |
| **`ivf_sq8`** | **通道 1**（v1.0 正式升格） | **`faiss.IndexIVFScalarQuantizer (QT_8bit)`** | **`{"nlist": int, "nprobe": int}`** |
| `bm25_hybrid` | 通道 2 专项 | `IndexFlatL2 + BM25Okapi (RRF)` | `{"candidate_k": 50, "rrf_k": 60, "fusion": "rrf"}`（支持 `sender`/`date` 预过滤） |

### 4.3 `src/evaluator.py`（双通道 + 双阶段隔离 + P0-4 防作弊加固）
- **通道 1（主 ANN 评测：200 条语义 Query × `{exact, hnsw, ivf_flat, ivf_pq, ivf_sq8}`）**：
  1. **Stage A（离线建库子进程 `build_worker`）**：加载 `vectors.npy` → `build()` → `save(tmp_index)` → 记录 `build_time_s`、`build_peak_wset_mb`、`index_disk_mb` → 退出释放全部 C++ 堆内存。
  2. **Stage B（在线服务子进程 `serve_worker`）**：干净 Python 进程，**结构性禁止传入 `vectors_path` 且禁止传入 `gt_path`**（彻底隔离真值，符合 ABC Outcome Validity / $\tau$-bench 分离 Grader 原则）；固定 `faiss.omp_set_num_threads(8)` 抑制多核调度方差；用无关随机单位向量预热 1 轮；`rep=0` 按原始顺序跑出 `pred_indices.npy` 落盘，后续 `reps` 每轮**随机打乱 Query 行序并拷贝新数组**（防止字典/内存缓存作弊）；汇报 `effective_qps`、`serving_peak_wset_mb`（**主门控指标**）、`serving_wset_delta_mb`、`index_disk_mb`。
  3. **父进程独立打分（Grader）**：读取 `pred_indices.npy`，先校验严格合法性（形状 `(Q, k)`、所有 ID `∈ [0, N)` 拒收 `-1` 占位、单行无重复 ID，违规判 `INVALID_OUTPUT` → `SYNTAX_OR_API_ERROR`），再与 `gt_semantic.npy` 算 `recall_at_10` 与 `FeasibleQPS`。
- **通道 2（专项关键词/元数据评测：30 条 Query × `exact` vs `bm25_hybrid`）**：实测 `enron_3k` `9/30 → 30/30`、`enron_30k` `9/30 → 30/30`（`0` 过滤违规；`sender` 过滤按大小写不敏感子串匹配，日期按 ISO `YYYY-MM-DD` 字典序比较），单独汇报，绝不混入通道 1。

**硬底线门控得分（Feasible QPS，通道 1）**：
$$\text{FeasibleQPS} = \begin{cases} \text{effective\_qps}, & \text{if } \text{Recall@10} \ge R_{\text{target}} \ \land\ \text{serving\_peak\_wset\_mb} \le M_{\text{limit}} \ \land\ \text{build\_time\_s} \le B_{\text{limit}} \\ 0, & \text{otherwise} \end{cases}$$

### 4.4 `src/agent_loop.py`（自主纯 Python 状态机、受限执行器与非 LLM 对照）
1. **统一 LLM 接口**：`openai` Python SDK（`base_url` / `api_key` / `model` 由 `.env` + CLI 注入）。
2. **受控消融与强非 LLM 基线（对标 Princeton *AI Agents That Matter* & *AIDE*）**：
   - **`V_const`（常数策略基线，零成本查表）**：always-Exact / always-HNSW / always-IVF-Flat，直接查 `pareto_*.json` 验证平凡捷径得分。
   - **`V_rand5`（离线随机搜索 5 次基线，零成本蒙特卡洛）**：从 Phase 1 候选网格随机无放回抽 5 个配置取 `best-so-far`，重复 1,000 次得期望达标率与 Feasible QPS（报告显式声明候选网格由本文定义）。
   - **`V_rule`（20 行确定性专家规则表，零成本）**：`src/baselines/rule_router.py`（按 `N` / `M_limit` / `B_limit` 启发式路由；报告诚实标注为**同源事后专家规则上界**，用以界定「何时规则足够、何时需要 LLM Agent 自由写码与自修正」）。
   - **`V0`（LLM Baseline）**：仅给任务目标 + 约束 + 统一引擎菜单（含 `ivf_sq8`）+ 固定函数签名，无 `DataProfile`、无反馈（1 轮）。
   - **`V1`（LLM + Profiler）**：在 V0 上增加 `DataProfile` JSON（1 轮）。
   - **`V1-resample×5`（等轮次 Equal-Call 无反馈重采样对照）**：与 V1 相同输入，独立无反馈调用 5 次（`temperature > 0`）取 `best-so-far`——用 **`V2 − V1-resample×5`** 在相同最大评测轮次（5-attempt）下剥离“运行时反馈闭环净增益”与“独立重采样抽奖红利”；因有状态反馈与无状态重采样的单轮思考长度不同，经济学对比须并列单局 Token（中位数 `[min, max]` 与均值）及**单位成功期望 Token 成本（`Tokens / Success` = $\sum \text{Tok} / N_{\text{succ}}$）**。
   - **`V2`（Full Agent）**：完整状态机（`Profile → Route → CodeGen → Isolated Verify → Diagnose/Retry`，`max_rounds = 5`）：
     - **AIDE 式确定性交付规则**：首次命中 `SUCCESS` 立即提前终止；若 5 轮未提前终止，交付历史已验证 **`FeasibleQPS` 最高的一轮（`best-so-far`）**，日志同时记录 `final_best`、`final_last` 与回退率（成功后又变差的比例）；
     - **Metric-Only 防泄底硬约束**：外循环反馈只允许包含「失败桶 + 数值差值（如 `serving_peak_wset_mb=102.1 > 70.0 MB`）+ 精简结构化报错（≤600 字符）」，**严禁出现任何推荐引擎名**；任务 prompt 严禁包含场景→最优引擎映射列；V0/V1/V2 共享完全一致的候选引擎菜单，冻结后不得逐场景调词；
     - **防死锁**：连续 2 轮输出相同算法族与参数时注入硬提示强制更改策略。
   - **上下文管理（`1D`：AIDE 式无状态滚动账本，对标 JetBrains *The Complexity Trap*）**：
     - 全量轨迹（每轮完整代码、原始回复、完整 traceback、`reasoning_tokens`）全部外置落盘至 `outputs/runs/`，不回传模型；
     - 每轮独立重组固定 4 区块上下文（控长在 `~1,500–2,500` tokens，适配本地 `OLLAMA_CONTEXT_LENGTH=12288` + FlashAttention + `q8_0` KV Cache）：① 固定系统底板与约束/`DataProfile`；② 前 `1..t-2` 轮压缩为 **1 行 1 轮结构化尝试账本**（`Round | 声明策略 | 失败桶 | Recall | 内存MB | 建库s | QPS`）；③ 仅保留最近 1 轮（`t-1`）完整代码（若上轮未解析出代码/JSON，则硬截断至 `<= 400` 字符防散文溢窗）与 ≤600 字符精简报错/差值；④ 当前 `best-so-far` 锚点（若有）、`FORMAT_GUARD`（若上轮格式/截断失败）及防死锁提示（若触发）；严禁回传 `reasoning_tokens` 或思考文本。
   - **异常分层与轻量断点续跑（`2B + 断点续跑`）**：
     - **瞬态基建异常（`INFRA_ERROR`，不扣 5 轮预算、不计入模型能力分母）**：HTTP 408/429/5xx、网络超时、Ollama 连接/冷启动超时由 Harness 静默执行指数退避 + 抖动重试（最多 3 次，如 `2s → 5s → 10s`；默认超时云端 `180s`、本地 Ollama `300s`）；3 次全挂则标记 `INFRA_ERROR` 安全中止待补跑；永久 4xx / 密钥配置错误标 `CONFIG_ERROR` 不重试且续跑不跳过；
     - **模型能力与语义异常（扣 1 轮，归入 `SYNTAX_OR_API_ERROR`）**：空输出/`finish_reason=="length"`（云端默认 `max_tokens=12288`、本地 Qwen3 推理默认 `max_tokens=8192`、本地非推理默认 `4096`；**绝不对云端过度思考截断作免费豁免**，如实扣轮）、代码块/Pydantic JSON 解析失败、AST 违规、子进程崩溃/60s 超时、`INVALID_OUTPUT`，统一格式化为简短结构化反馈（≤600 字符）回传模型自修；
     - **跨 Provider 推理 Token 口径**：优先读取 `usage.completion_tokens_details.reasoning_tokens`（`api`）；对 Ollama `/v1` 未填该字段但返回 `message.reasoning`（或残留 `<think>` 块）的推理模型，剥离思考块不进解析器并记录精确空正文值（`exact_empty_content`）或字符比例估算值（`estimated_from_reasoning_field`），轨迹中单列 `reasoning_tokens_source` 保证文数审计透明；
     - **断点续跑**：每条 run 完成（非 `INFRA_ERROR`/`CONFIG_ERROR`）即原子落盘 JSON，批量实验重启自动跳过已成功落盘的格子。
3. **双模式 CodeGen（`--codegen-mode free | template`，方案 X 均列为一等对照）与加固 AST 白名单**：
   - **`free`（自由写码主模式）**：LLM 生成纯内存函数 `build_index(vectors)` 与 `search_index(index, query_vectors, k)`（通过轻量级 `src/bridge_worker.py` + 纯 stdlib `src/sandbox_ast.py` 执行，Stage B 基线内存 ~48.2 MB 与 `evaluator.py` 完全对齐）。执行前通过**严格 AST 白名单**：
     - 仅允许导入：`numpy`、`faiss`、`math`、`time`、`json`、`typing`、`collections`、`re`；
     - 严格拒绝系统/网络/文件模块（`os`/`sys`/`subprocess`/`socket`/`urllib`/`requests`/`shutil`/`pathlib`/`ctypes`/`importlib`/`pickle`）、高危内建（`eval`/`exec`/`__import__`/`open`/`compile`/`globals`/`locals`/`getattr`）、**一切文件 I/O 方法属性**（`load`/`save`/`fromfile`/`tofile`/`memmap`/`read_index`/`write_index`/`loadtxt`/`genfromtxt`/`dump`/`format_map`）以及**一切以 `__` 开头的双下划线属性访问**（防 `__class__.__subclasses__` 逃逸）。
   - **`template`（结构化路由一等对照模式）**：LLM 输出经 Pydantic `StrictInt` 校验的结构化决策 JSON（`algorithm ∈ {exact, hnsw, ivf_flat, ivf_pq, ivf_sq8}`、`params`、`reasoning`），由确定性模板渲染为同等 Python 脚本走同一验证链，用于定量剥离“自由写码语法/API 损耗”与“算法决策推理能力”。
4. **4 类互斥失败桶（严格优先级）**：
   1. `SYNTAX_OR_API_ERROR`（AST 拒检、语法/运行时异常、超时、返回值含 `-1`/越界/重复/形状错）；
   2. `MEMORY_EXCEEDED`（执行成功但 `serving_peak_wset_mb > M_limit`）；
   3. `RECALL_BELOW_TARGET`（内存达标但 `Recall@10 < R_target`）；
   4. `SUBOPTIMAL_PARAMS`（Recall 与内存均达标，但 `build_time_s > B_limit` 或 `FeasibleQPS < 0.50 × Oracle_Best_Feasible_QPS`）；全部达标为 `SUCCESS`。

---

## 5. 受控实验矩阵与 Phase 1 实测校准定稿（v1.0 冻结）

### 5.1 三组冲突场景定稿（基于 `pareto_3k.json` 45 点、`pareto_30k.json` 61 点及 5× Stage B 稳定性复测）

| 场景 | 基准快照 | `R_target` | 在线峰值上限 `M_limit` | 建库上限 `B_limit` | 实测 `Oracle_Best_Feasible_QPS` & 可行集 | 设计意图与边界披露 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **场景 A（小规模冷启动）** | `enron_3k` (3,000) | `>= 0.98` | **`120.0 MB`**（宽松，可行最大 `58.15 MB`） | **`<= 0.10s`** | **`26,541.59`**（`ivf_flat(nlist=64, nprobe=32)`）；`SUCCESS` 可行集（≥50% Oracle = `13,270.8`）：**`{ivf_flat, exact}`**（`exact=17,765.41` 为 Oracle 的 66.9%，均判 `SUCCESS`） | 检验冷启动建库预算下**避开重型建库索引**（HNSW 建库 `0.95–1.07s` 被干净拦截）；如实披露 `ivf_flat` 在 0.10s 内以更高 QPS 略超 `exact`，不倒推阈值凑唯一解 |
| **场景 B（中大规模高召回）** | `enron_30k` (30,000) | `>= 0.92` | **`150.0 MB`**（宽松，17 个可行配置最大 `106.23 MB`） | `+inf` | **`25,270.87`**（`hnsw(M=16, efC=200, efS=64)`, `R=0.9230`, `peakB=102.12 MB`）；≥50% Oracle = `12,635.4` 仅调优得当的 **`hnsw`** 达标 | 检验中大规模高召回下路由至图索引并调优有效 QPS（`exact=1,111.6`、`ivf_flat≤3,990` 均落入 `SUBOPTIMAL_PARAMS`） |
| **场景 C（中大规模严苛内存）** | `enron_30k` (30,000) | `>= 0.85` | **`70.0 MB`**（5× 复测验证见下表） | `+inf` | **`1,572.43`**（`ivf_sq8(nlist=128, nprobe=16)`, `R=0.8590`, `build=0.58s`, `peakB=64.87±0.06 MB`）；≥50% Oracle = `786.2` 仅 **`ivf_sq8`** 可行（`nlist=128/256, nprobe=16/32` 均过线） | 逼出默认 `hnsw`/`exact`/`ivf_pq` 内存超限告警，检验 V2 外循环诊断并切换至 **`ivf_sq8`**；披露高内在维（217）下 `ivf_pq(m≤96)` 全失败及“磁盘 11.4 MB 的 SQ8 在线内存反而比 4.4 MB 的 PQ 低 17.2 MB”的实测发现 |

**场景 C `M_limit = 70.0 MB` 的 5× Stage B 稳定性实测证据（`enron_30k`）**：

| 边界配置 | 5 次独立子进程 `serving_peak_wset_mb`（均值 ± 标准差 `[min, max]`） | `Recall@10` | `70.0 MB` 判定 |
| :--- | :--- | :--- | :--- |
| `ivf_sq8 (nlist=128, nprobe=16)` | **`64.87 ± 0.06 MB`** `[64.76, 64.93]` | `0.8590` | ✅ 稳定通过（余量 `+5.1 MB`） |
| `ivf_sq8 (nlist=128, nprobe=32)` | **`65.19 ± 0.52 MB`** `[64.82, 66.11]` | `0.9460` | ✅ 稳定通过（余量 `+3.9 MB`） |
| `ivf_sq8 (nlist=128, nprobe=64)` | **`65.46 ± 0.11 MB`** `[65.29, 65.59]` | `0.9850` | ✅ 稳定通过（余量 `+4.4 MB`） |
| `ivf_pq (nlist=64, m=128, nprobe=64)` | **`74.58 ± 0.21 MB`** `[74.32, 74.90]` | `0.8560` | ❌ 稳定拦截（超出 `+4.6 MB`） |
| `ivf_pq (nlist=128, m=128, nprobe=64)` | **`82.76 ± 0.21 MB`** `[82.47, 83.03]` | `0.8525` | ❌ 稳定拦截（超出 `+12.8 MB`） |
| `exact {}` | **`96.79 ± 0.13 MB`** `[96.60, 96.97]` | `1.0000` | ❌ 稳定拦截（超出 `+26.8 MB`） |

> 隔离带验证：`70.0 MB` 位于全部 `ivf_sq8` 最大值（`66.11 MB`）与全部非 SQ8 可行配置最小值（`74.32 MB`）正中，两侧均有 **> 7 倍标准差** 隔离带，无 OS 抖动误判风险。

### 5.2 模型梯度、双维度对比与可靠性指标（方案 X 定稿，对标 Anthropic / $\tau$-bench）
- **三档全推理主矩阵模型梯度（`free` 与 `template` 双模式一等并列，同一套冻结矩阵产出双维度对比）**：
  1. **本地 4B 推理（消费级轻量下限）**：Ollama `qwen3:4b`（Q4_K_M，开启 `OLLAMA_CONTEXT_LENGTH=12288` + `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`，实测 `3.64 GB` VRAM，`100% GPU`；采样遵循 Qwen3 Thinking 官方推荐 `temperature=0.6`, `top_p=0.95`, `top_k=20`，`max_tokens=8192`）；
  2. **本地 8B 推理（消费级 8 GB 甜点档）**：Ollama `qwen3:8b`（Q4_K_M，同上服务配置，实测 `5.75 GB` VRAM，`100% GPU`；同上采样与 `max_tokens=8192`）；
  3. **云端强推理（主矩阵云端标杆）**：OpenAI 兼容 API `deepseek-flash`（即 DeepSeek V4.1 Flash，稀疏 MoE 总参数 ~552B / Decode 激活 ~16B，`.env` 注入，`V0/V1/V2 temperature=0.0`、`V1_resample5 temperature=0.7`，`max_tokens=12288`）。
- **定向补充切片——场景 C 跨厂商云端旗舰上限（Isolated Scenario C Frontier Ceiling，24 格）**：
  - **动机**：主矩阵 `deepseek-flash` 在场景 A、B 已拿到 `48/48 (100%)` 饱和满分，所有区分度集中在严苛内存约束的场景 C；为检验闭环反馈对更大体量跨厂商旗舰是否仍具增量价值，新增独立隔离切片 **`outputs/runs/exp_v1_frontier_scenC/`**（绝不混写或污染 `exp_v1/` 216 格主矩阵）。
  - **选定模型与四级公开参数阶梯**：通过 OpenCode Go OpenAI 兼容端点（`provider="opencode"`，零数据留存 `zdr=True, training=False`）接入月之暗面旗舰 **`kimi-k3.1-pro`**（稀疏 LatentMoE 总参数 ~2.8T / 激活 104B），与主矩阵三档构成 **4.0B → 8.2B → 552B (16B active) → 2.8T (104B active)** 的四级全公开参数阶梯。
  - **控制变量与解码规范披露**：与 `deepseek-flash` 严格共享相同的 Prompt、AST 沙箱、双阶段隔离评测、`max_rounds=5` 与 `max_tokens=12288`；因 `kimi-k3.1-pro` 服务端锁定思考采样（与 `qwen3:4b/8b` 遵循官方非贪心推荐 `T=0.6` 同属“遵循各推理模型官方解码规范”），请求省略 `temperature`/`top_p` 并在轨迹与报告表中显式标注。
  - **覆盖范围**：仅跑场景 C 完整 24 格（`4 modes × 2 codegen × 3 seeds`），正式放量前必须先跑 1 格冒烟核对 `reasoning_tokens`、截断率与配额消耗。
- **保留预实验非推理对照（Pilot Non-Reasoning Diagnostic，不占主矩阵）**：完整保留 `qwen2.5-coder:3b` 与 `qwen2.5-coder:7b` 在场景 C 的实测轨迹（`outputs/runs/t2_4_smoke_v2/` & `t2_4_smoke_v3/`），在论文中作为本地选型演进动机与“无独立测试时思考通道（Test-Time Compute）的小模型容易陷入同族局部调参”的实证旁证（并诚实披露输出格式禁令与代际混杂边界，详见 `report/WRITING_NOTES.md`）。
- **三套核心对比视角**：
  - **对比 1（全离线本地推理 Scaling）**：`qwen3:4b` vs `qwen3:8b`——控制同代全推理家族与离线隐私前提，量化参数规模与测试时思考预算对 `free`/`template` 成功率与 QPS 的影响；
  - **对比 2（端云跨代推理对比）**：本地 `qwen3:4b`/`8b` vs 云端 `deepseek-flash`——三档统一为推理模型消除“推理 vs 非推理”混杂，验证消费级 8 GB 免费本地模型 + 特化 Harness（`V2`）能否追平或反超云端基线；
  - **对比 3（架构解耦：`free` 自由写码 vs `template` 结构化路由）**：量化剥离样板代码/FAISS API 语法损耗后对严苛约束场景的净提升。
- **显存执行纪律**：在 8 GB 显存 GPU 上，`qwen3:4b` 与 `qwen3:8b` 必须**按模型串行执行**（跑完一个调用 `keep_alive: 0` 卸载后再切换下一个，防止同时驻留触发显存溢出或掉进 CPU）。
- **重复次数与一致性汇报**：全矩阵每格运行 **`n_repeats = 3`**；强制并列汇报 **`pass@1`**（首轮通过率）、**`pass@3`**（3 次中至少 1 次成功）、**`pass^3`**（3 次全部 `SUCCESS` 的一致性率）、成功计数 `k/3`（附 Wilson 置信区间，不对 3 样本硬报 mean±std）、`FeasibleQPS`（`final_best` 与 `final_last` 中位数与极值范围）以及 **Token 成本–成功率帕累托表**（显式注明 `reasoning_tokens_source`）。

### 5.3 补充受控实验与机理核验契约（v1.0.8 隔离增补）

> **冻结与隔离硬红线**：严禁修改、覆盖或删除既有冻结基线——`outputs/runs/exp_v1/`（216 格）、`outputs/runs/exp_v1_frontier_scenC/`（24 格）、`outputs/baselines/pareto_3k.json`、`outputs/baselines/pareto_30k.json` 与 `outputs/baselines/non_llm_baselines.json`。`python -m src.reporter --dpi 300` 默认产物与 `pytest` 既有 `114 passed` 行为必须保持 100% 向后兼容。全部 GPU 向量化、FAISS 独立子进程评测与本地 Ollama 推理仍统一在同一台 GPU 实验主机上执行；扩样本结果无论是否显著，均须如实全量汇报，严禁挑种子或删改轨迹。分步实施细则见 [SUPPLEMENTARY_TASKS.md](SUPPLEMENTARY_TASKS.md)。

| 编号 | 对应任务 | 范围与样本 / 种子契约 | 隔离落盘路径（严禁写回 `exp_v1/`） | 核心核验与统计口径 |
| :--- | :--- | :--- | :--- | :--- |
| **`E1`** | `TS.2` | `deepseek-flash` × 场景 C × `V2` × `{free, template}` × `seeds 42..51`（共 **20 格**）；显式传 `--temperature 0.6 --top-p 0.95`（调度器新增可选参数，默认 `None` 保持既有行为零变化） | `outputs/runs/exp_v1_supp_ds_t06_scenC/` | 检验端云 `T=0.6` vs `T=0.0` 解码温度敏感性与失败桶迁移：`s42..s51`（20 格）与合并后 `V2@T0.0`（20 格）做 `n=20 vs 20` 同规模双侧 Fisher 精确检验、双口径截断率与 `Tokens / Success` 对照 |
| **`E2`** | `TS.1` | 零 LLM 纯确定性实测：（2A）冻结 `enron_30k` 上对比 `IVF-PQ(nlist=128, m=128, nbits=8, nprobe=64)` 的 `use_precomputed_table = 1` vs `0`、`IVF-PQ(nlist=64, m=128, nbits=8, nprobe=64)` 及 `IVF-SQ8(nlist=128, nprobe=16)`（各 5× Stage B）；（2B）$N \in \{10\text{k}, 30\text{k}, 60\text{k}, 100\text{k}, 150\text{k}, 200\text{k}\}$ 规模上对比 `IVF-SQ8(nlist=128, nprobe=16)` 与 `IVF-PQ(nlist=128, m=128, nbits=8, nprobe=64)`（每点 3× Stage B）；（2C）`omp_threads=8` 下复测场景 A/B/C Phase 1 最优配置（各 5× Stage B） | `outputs/baselines/supp_memory_crossover.json`、`outputs/baselines/supp_omp8_gate_sensitivity.json`、`outputs/figures/report/fig_supp_memory_crossover.{png,pdf}`（200k 向量仅缓存在 `.local_data/benchmarks/supp_enron_200k/`，不入 Git） | 沿用 `psutil` `peak_wset` 与 `omp_threads=8` 独立子进程口径；纠偏 PQ 子码本总体积为 $2^{\text{nbits}} \cdot d \cdot 4\text{ B} = 0.375\text{ MiB}$（`393,216 B`，与 $m$ 无关），随 $m$ 膨胀的是残差 ADC 预计算表 $4 \cdot \text{nlist} \cdot m \cdot 2^{\text{nbits}}$ 字节（`nlist=128/64` 对应 `16/8 MiB`）与距离缓冲；定位实测交叉规模 $N^*$；离线重判 240 局在 $0.5 \times Q_{\text{ref}}^{\text{omp8}}$ 与 Phase 3 全局最优 50% 门限下的达标变化（声明 `V2` 因旧门限已 `early_stop`，离线重判属保守下界审计） |
| **`E3`** | `TS.4` | 单查询端到端业务图文交付实例（固定查询演示，强制 `redact_pii=True, include_body_preview=False`） | `outputs/reports/demo_single_query_topk.md`、`outputs/figures/report/fig_demo_query_results.{png,pdf}` | 补齐任务 4.1“输出图文检索结果（图片和表格）”终端闭环：脱敏 Top-10 命中表 + 语料背景 vs 命中月度时间线分布图 + 2D PCA 语义投影散点图 |
| **`E4`** | `TS.2` / `TS.3` / `TS.3b` / `TS.4` | 场景 C 主矩阵三档模型全对称扩样本：`deepseek-flash`（默认采样，56 格）、`qwen3:8b`（56 格）与 `qwen3:4b`（56 格）× `{V0, V1, V1_resample5, V2}` × `{free, template}` × `seeds 45..51`（合计 **168 格**；`kimi-k3.1-pro` `V0/V1` 维持 `n=6` 独立基线锚点，核心对决 `V1_resample5/V2` 由下述 **`E5`** 独立扩充至 `n=20/arm`） | 轨迹：`outputs/runs/exp_v1_supp_scenC_ext/`；统计报表与图：`outputs/reports/table_supp_scenC_n20.{md,csv}`、`outputs/reports/supp_statistical_tests.json`、`outputs/figures/report/fig_supp_scenC_n20.{png,pdf}` | 与 `exp_v1/` 场景 C 既有 `seeds 42..44`（三档共 72 格）经严格去重与零交叉污染校验合并为三档模型全对称每臂 **`n = 20`**（10 `free` + 10 `template`）；详见下方五项精确统计与方法学门禁 |
| **`E5`** | `TS.3c` / `TS.4` | 旗舰上限核心对决定向扩充：`kimi-k3.1-pro`（`provider="opencode"`，省略 `temperature`/`top_p` 遵循固定思考采样）× 场景 C × **`{V1_resample5, V2}`** × `{free, template}` × `seeds 45..51`（共 **28 格**；**暂不扩充 `V0/V1`**，因既有 `0/6` 信息增量极低且受 OpenCode Go `5h $12` 窗口限制） | 轨迹：`outputs/runs/exp_v1_supp_frontier_scenC_ext/`（**严禁写回冻结的 `exp_v1_frontier_scenC/`**） | 与 `exp_v1_frontier_scenC/` 既有 `s42..s44` 中 `{V1_resample5, V2}`（12 格）合并为 **`n=20/arm`**（10 `free` + 10 `template`）；`V0/V1` 仍单独标明 `n=6` 参考；建议分两批执行避开 `5h $12` 限流（先 `V2` 14 格约 `~$6.0`，窗口重置后再跑 `V1_resample5` 14 格约 `~$5.0`） |

**`E1 & E4` 精确统计、门控校准与措辞门禁口径（v1.0.7 五项审校加固）**：
1. **混合架构 P/E 核会话吞吐隔离与三级门控校准（解 P0）**：实测确认 Windows 11 混合架构（`i9-13900HX` `8P+16E`）即使电源模式锁定高性能，无前台窗口的 SSH Session-0 后台服务默认将 `NORMAL_PRIORITY_CLASS` 子进程调度至 E 核簇（`ivf_sq8(256,32)` 建库 `~0.93s`、`~858–1,015 QPS`），而绑定 P 核簇 + `HIGH_PRIORITY_CLASS` 为 `0.247s`、`~3,962–4,712 QPS`（约 `4.6×` 吞吐阶跃，但 `Recall@10`、`index_disk_mb` 与 `serving_peak_wset_mb` 完全恒定）。为保持 `s45..s51` 跨模型严格同机态对称，不中途篡改评测子进程优先级，并在 `TS.4` 对全部场景 C 轨迹**强制并列汇报三级门控计数**：
   - **`G1`（`≥ 786.22 QPS`）**：Phase 1 冻结主门控（保持与 `exp_v1` 历史口径 100% 连贯）；
   - **`G2`（`≥ 542.78 QPS`）**：同机态 `omp=8` 50% 参考门控（$0.5 \times Q_{\text{ref}}^{\text{omp8}}$）；
   - **`G0`（纯硬约束可行率）**：仅核验 `Recall@10 >= 0.85 ∧ serving_peak_wset_mb <= 70.0 MB`（彻底硬件频率/核心调度无关）；
   - **禁止跨机态直接横比原始 `FQPS`**：跨批次比较达标配置吞吐时，须在单一固定核心亲和度机态下对唯一可行配置做确定性子进程重放校准（零 LLM 成本）。
2. **`free` / `template` 分层主视图与表征–反馈耦合（解 P1-A）**：图表必须以 **`free` 分层 `k/10` 与 `template` 分层 `k/10`**（各附分层 Wilson 95% CI 与分层双侧 Fisher `p` 值）为主视图，合并 `k/20` 明确标注为固定分层 **Poisson-Binomial** 汇总（合并 Wilson CI 仅作保守方差上界参考），严禁用 `template` 层的高显著性掩盖 `free` 层的样板/截断损耗。
3. **精确非参数检验主次层级（解 P1-C 伪配对）**：因云端 API 不接收随机种子（`seed` 仅作 `trial_id`），确立纯标准库 `math.comb` 实现的超几何**双侧 Fisher 精确检验**（$p = \sum_{x :\,P(x) \le P(x_{\text{obs}}) + 10^{-12}} P(x)$）为**主检验（Primary Test）**，同 `trial_id` 配对精确二项符号检验 / McNemar 精确 `p` 值列为**辅助参考（Secondary Reference）**。核心对比集覆盖：`qwen3:8b V2` vs `deepseek-flash {V0, V1, V1_resample5, V2@T0.0, V2@T0.6}`、三档主矩阵模型各自组内 `V2 vs V1_resample5`（含 `qwen3:4b` 负增益反转检验，分别给出分层与合并 `p` 值）、`deepseek-flash V2 T=0.6 vs T=0.0`，以及（`E5` 完成后）`kimi-k3.1-pro` 组内 `V2 vs V1_resample5`（`n=20 vs 20`）与 `kimi-k3.1-pro V2 vs deepseek-flash V2@{T0.0, T0.6}`。
4. **Equal-Call Token 经济学与双口径截断率（解 P1-C 预算与截断）**：Token 统计统一并列 **`中位数 [min, max]`、均值**及**单位成功期望 Token 成本（`Tokens / Success` = $\sum \text{Tok} / N_{\text{succ}}$，`0` 胜记 `N/A`）**；截断统计统一并列**轮级截断率**（截断轮数 / 总轮数）与**局级受创率**（至少发生 1 轮截断的局数 / 总局数）。
5. **代码盲审与正文措辞硬门禁（解 P1-B）**：新增统计检验与汇总脚本须通过 **Gate 2b-supp**（`dsh` DeepSeek Pro 隔离盲审）；正文严格按实测 `p` 值定性——仅当 `p < 0.05` 时方可表述为“统计显著”，当 `p >= 0.05` 时一律据实表述为“无统计显著差异 / 点估计趋势（附精确 `p` 值）”（如 `E1` `V2@T0.0` vs `V2@T0.6` 须据实定性为胜率对温度不敏感并解析失败桶迁移机理）。

---

## 6. 硬验收标准（Acceptance Criteria）与止损线

- [x] **AC-1（基准冻结与可溯源）**：`enron_3k` / `enron_30k`、`data_manifest.json`（含 CMU 原始 SHA256 与 GT Top-1 锚定分布）已冻结。
- [x] **AC-2（6 引擎单测与帕累托校准）**：`pytest tests/` 全绿；`pareto_3k.json` (45 点) / `pareto_30k.json` (61 点) 与 5× Stage B 稳定性实测已完成，`SPEC.md` v1.0 阈值与 `Oracle > 0` 已锁定。
- [x] **AC-3（BM25 专项通道有效）**：通道 2 实测 `bm25_hybrid` 在 3k/30k 均达 **`30/30`（100%，0 过滤违规）**，大幅超越纯向量 `exact`（`9/30`）。
- [x] **AC-4（AST 白名单 + P0-4 防作弊隔离）**：`evaluator.py`、`bridge_worker.py`、`sandbox_ast.py`、`agent_loop.py` 父进程 GT 隔离、Query 重排防缓存、`-1`/重复校验、`omp_threads` 固定与严格 AST 白名单（含禁 I/O 与 `__` 双下划线）已全部通过 95 项单测与 Gate 2 盲审。
- [x] **AC-5（Agent 闭环 + 非 LLM 基线跑通）**：`V_const` / `V_rand5` / `V_rule` 与 `scripts/run_agent.py`（场景 A/B/C 多模型 `free`/`template` V2 轨迹）及 `src/reporter.py` 报告导出全部跑通，打 Tag `v2-agent`。
- [x] **AC-6（受控矩阵冻结与出版级图表导出）**：`T3.2a`（216 格 `exp_v1/`）与 `T3.2b`（24 格 `exp_v1_frontier_scenC/`）已 0 报错冻结；`T3.3` 按严格主矩阵/场景 C 前沿分母隔离、Phase 1/Phase 3 QPS 线程口径拆列、`reasoning_tokens_source` 与采样规范全透传、A4 实宽（6.4 in）Okabe-Ito 配色导出 **4 张数据图（Fig 1 双子图 / Fig 2 三联热力图 / Fig 3 场景 C 16 组失败桶与 Token 经济学〔方案 A 正交图例〕 / Fig 4 四级阶梯闭环净增益 + `s43` 轨迹）+ 3 张正文表（Table 1 / 透视压缩 Table 2 / 场景 C 前沿与非推理预实验 Table 3）+ `table2_failure_buckets` + `supplementary/` 4 份明细 CSV**，已通过双视觉盲审、用户设计关卡 4 与 `114 passed` 单测，冻结于 Tag **`v3-exp-frozen`**（方法架构图 Fig A 于 Phase 4 采用 XeLaTeX TikZ 原生矢量绘制）。
- [ ] **AC-7（文数一致审计）**：Gate 3 独立审查逐项核对期末报告正文数字与 `outputs/` 原始 JSON，零幻觉、零文数不符。

### 止损与降级触发线
1. **一级降级**：方案 X 已将 `--codegen-mode template` 升格为一等对照；若某本地模型在 `free` 模式下语法/API 报错率 > 50%，保留该负结果作为 Capability Floor 论据，并以 `template` 结果承载核心闭环分析。
2. **二级降级**：若时间紧张，优先保证三档全推理模型在 `template` 全矩阵 + 场景 C `free` 的完整性（或缩减为本地 `qwen3:4b`/`8b` 二选一 + 云端 `deepseek-flash`）。
3. **2027-01-04 终极止损**：若届时 Agent 闭环仍不稳定，直接将 Phase 1 产出的 Enron 向量库与 6 引擎完整帕累托基准切为 **任务 1.1（检索算法的深度探讨）** 交卷（**当前已 100% 锁死**）。
