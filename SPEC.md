# SPEC.md (v0.2) — 私有邮件检索系统 Agent（任务 4.1）

> **状态**：`v0.2（Gate 1 独立盲审修订定稿，Phase 0 冻结）`；场景 C 在线内存上限 `M_limit` 与各场景 `Oracle_Best_Feasible_QPS` 将在 Phase 1 跑完 5 引擎实测基线后回填升级为 `v1.0`。
> **对应课程要求**：《机器学习理论》期末报告任务 4.1（截止 **2027-01-12**；核心算法设计或分析 ≥ 5 页；提交 Word/PDF + 完整可复现代码）。

---

## 1. 目标与边界（What & Explicit Non-Goals）

### 1.1 系统目标
构建一个**独立可运行的纯 Python 私有邮件检索系统 Agent**（非聊天软件 Skill/Prompt）。用户通过单条 CLI 命令输入“邮件数据集目录 + 精度/内存/建库硬约束 + 查询问题”，系统自动执行确定性闭环：

```text
Profile（数据体检）→ Route/Propose（算法与超参决策）→ CodeGen（生成可执行检索程序）
→ Isolated Verify（AST 白名单校验 + 双阶段子进程实测与硬门槛打分）
→ Diagnose/Retry（内循环修错 / 外循环调参或换算法，≤5轮）
→ Report（输出 Top-K 业务命中表 + 性能/聚类可视化图表）
```

### 1.2 明确不做什么（Non-Goals）
- **不微调/不自训练大模型**：Embedding 固定使用预训练 `BAAI/bge-small-en-v1.5`（RTX 4060 FP16 推理）；Agent 大脑通过 OpenAI 兼容接口调用现成云端 API 或本地 Ollama 模型。
- **不引入重型 Agent 框架**：不使用 LangChain / LlamaIndex / AutoGen，纯 Python 实现状态机以便精确消融。
- **不开发前端 Web UI / 移动端界面**：交付物为 CLI 程序、Markdown/PNG 图文报告与学术论文 PDF/Word。
- **1 月 12 日前不集成 Chroma DB / Yankee AI**：仅在 `src/engines/base.py` 预留 `BaseEngine` 插件接口，留待后续扩展适配其他向量数据库。
- **不向云端上传原始邮件正文**：发给云端 LLM 的仅包含统计画像 `DataProfile` JSON、约束条件与执行指标/报错摘要，原始邮件与向量库全程留在本地。
- **不做 OS 级容器沙箱**：本机可信实验环境下采用「严格 AST Import 白名单 + 超时隔离子进程 + 独立临时工作目录」防止生成代码误操作，如实声明安全边界，不夸大为多租户容器隔离。

---

## 2. 仓库目录与存储契约

| 目录 | 职责 | 进 Git / 提交打包 |
| :--- | :--- | :--- |
| `src/` | 核心源码：`profiler.py`、`engines/`、`evaluator.py`、`agent_loop.py`、`reporter.py` | ✅ |
| `scripts/` | 入口脚本：`prepare_data.py`、`run_baselines.py`、`run_agent.py`、`run_experiments.py` | ✅ |
| `tests/` | 单元与契约测试（`pytest`） | ✅ |
| `outputs/` | 小体积实验产物：`baselines/`、`runs/`（轨迹 JSON）、`figures/`（300 DPI PNG/PDF）、`reports/` | ✅ |
| `report/` | 6–8 页中文期末报告源码与最终 PDF/Word | ✅ |
| `.local_data/` | 原始 Enron 数据、冻结基准快照（`benchmarks/3k`, `30k`）、临时索引与运行工作目录 | ❌（`.gitignore` 排除） |

> **硬件口径唯一性**：所有向量化、5 引擎基准与 Agent 实测**一律在同一台 GPU 实验主机（i9-13900HX + 15.8 GB RAM + RTX 4060 8 GB, Python 3.12 + CUDA 13.0）上运行**，严禁跨不同硬件混比耗时、QPS 或内存数据。

---

## 3. 固定基准数据集与真值契约（Control）

1. **数据源、去重与冻结清单（Enron Email Dataset）**：
   - `scripts/prepare_data.py` 必须将原始数据源 URL、版本、原始文件 SHA256、清洗/去重规则（按 `(subject, body_prefix_200)` 精确去重，过滤有效正文 `< 30` 字符的空/垃圾邮件，正文截断至前 `1,500` 字符以匹配 `bge-small-en-v1.5` 512-token 窗口）与冻结快照 SHA256 一并写入 `outputs/baselines/data_manifest.json`。
   - 解析保留字段：`doc_id`（int, `0..N-1`）、`sender`、`date`（ISO `YYYY-MM-DD` 或空）、`subject`、`body`、`text_for_embed`。
   - **正式实验规模固定为两档只读快照**（`seed = 42` 确定性划分；Phase 0 冒烟中测算的 50k 仅作算力外推参考，不纳入正式实验）：
     - 先留出 `500` 封 **Holdout 邮件**（不入检索库）；
     - **`enron_3k`**：`N = 3,000` 封（场景 A）；
     - **`enron_30k`**：`N = 30,000` 封（场景 B、C）。
2. **向量与距离度量统一**：
   - Embedding 模型固定 `BAAI/bge-small-en-v1.5`（384 维，RTX 4060 FP16 推理，导出 `float32` 后执行严格 **L2 单位归一化** $\|x\|_2 = 1$）。
   - **全部 4 个 FAISS 向量引擎统一使用 L2 度量**（`IndexFlatL2`、`IndexHNSWFlat(d, M)`、`IndexIVFFlat(..., METRIC_L2)`、`IndexIVFPQ(..., METRIC_L2)`）。数学依据：单位球面上 $\|x - y\|_2^2 = 2 - 2\langle x, y\rangle$，最小化 L2 距离与最大化余弦相似度完全等价，且规避 FAISS `IndexHNSWFlat` 内积建图的图连通性退化问题。对外展示的语义相似度统一换算为 $\cos = 1 - d_{L2}^2 / 2$。
3. **两套 Query 集与真值分离（冻结构造规则）**：
   - **主通道——语义评测集（`queries_semantic.json`，200 条）**：
     - **确定性构造规则**：从 500 封 Holdout 邮件中按 `seed = 42` 抽取 200 封（过滤无主题或首段 `< 40` 字符者），确定性拼接 `Subject + 清洗后正文首段前 200 字符` 作为查询文本，冻结为只读 JSON 并记录 SHA256。
     - **真值口径与锚定校验**：统一以 **`Exact Flat (IndexFlatL2)`** 在对应快照上的 Top-10 作为唯一 Ground Truth（`gt_semantic.npy`）。**明确声明：`Recall@10` 度量的是近似检索（ANN）相对暴力精确检索的召回率（遵循 `ann-benchmarks` 标准），而非人工相关性标注。** Phase 1 必须统计并报告 `GT Top-1` 余弦相似度分布（p25/p50/p75），验证 Holdout 查询在语料库中锚定良好（非脱锚噪声）。
   - **专项通道——关键词与元数据业务集（`queries_keyword.json`，30 条）**：
     - 由入库邮件确定性抽取含精确专有名词/编号/发件人/日期的 30 条真实查询，以规则精确匹配的相关文档 ID 集合为真值，**专门用于评估 `Exact` vs `BM25 Hybrid`（及元数据预过滤）的命中率与生成报告表 1**，绝不与纯向量真值混测。

---

## 4. 模块接口契约（4 个核心模块）

### 4.1 `src/profiler.py`（确定性数据规律诊断器）
函数签名：`profile_dataset(benchmark_dir: Path, sample_pairs: int = 2000, seed: int = 42) -> dict`

输出 `DataProfile` JSON 必须包含以下字段及精确定义：
```json
{
  "dataset_name": "enron_30k",
  "n_docs": 30000,
  "dim": 384,
  "raw_vectors_mb": 43.95,
  "avg_chars": 920.5,
  "p50_chars": 680.0,
  "p95_chars": 1500.0,
  "id_code_density": 0.042,
  "metadata_completeness": {"sender": 0.99, "date": 0.99, "subject": 0.96},
  "pca_var_ratio_top16": 0.41,
  "pca_var_ratio_top64": 0.76,
  "est_intrinsic_dim_90pct": 128,
  "sample_cosine_p50": 0.51,
  "sample_cosine_p90": 0.67,
  "sample_cosine_std": 0.09
}
```
- **`est_intrinsic_dim_90pct` 精确定义**：按 `seed = 42` 抽取 `min(N, 5000)` 条 L2 归一化向量执行全量 PCA，取累计解释方差比首次 `>= 0.90` 对应的最小主成分数 `k`。
- **`id_code_density` 精确定义**：在全部（或抽样 3,000 封）清洗文本中，空白分词后命中正则 `r"\b(?:[A-Z]{2,}-\d+|\d{4,}|[A-Z0-9]{2,}\d+[A-Z0-9-]*)\b"`（精确编号/长数字/混合单号）的词数占总词数的比例。
- 同时支持将分布诊断图保存至指定路径（正文长度直方图、PCA 累计方差曲线、抽样余弦相似度分布图）。

### 4.2 `src/engines/`（可插拔检索引擎）
`src/engines/base.py` 定义抽象基类 `BaseEngine`：
- `name: str`（首期限定：`exact`、`bm25_hybrid`、`hnsw`、`ivf_flat`、`ivf_pq`；预留后续扩展如 `chroma` / `ivf_sq8`）
- `build(self, vectors: np.ndarray, docs: list[dict] | None, params: dict) -> float`（返回建库耗时秒；`bm25_hybrid` 要求 `docs` 非空，否则抛 `ValueError`）
- `save(self, path: Path) -> int`（序列化写入目录/文件，返回总字节数；`bm25_hybrid` 必须连同分词语料/BM25 统计结构一并持久化）
- `load(self, path: Path) -> None`（从磁盘加载索引，仅在在线查询子进程中调用）
- `search(self, query_vectors: np.ndarray, query_texts: list[str] | None, k: int = 10) -> tuple[np.ndarray, np.ndarray]`（返回 `(scores, doc_indices)`，形状 `(Q, k)`：向量引擎的 `scores` 为余弦相似度，`bm25_hybrid` 的 `scores` 为 RRF 融合得分）

关键超参契约：
- `exact`：`{}`
- `bm25_hybrid`：`{"candidate_k": 50, "rrf_k": 60, "fusion": "rrf"}`（向量 `IndexFlatL2` + `BM25Okapi` RRF 融合，可选 `sender`/`date_range` 元数据预过滤）
- `hnsw`：`{"M": int, "efConstruction": int, "efSearch": int}`
- `ivf_flat`：`{"nlist": int, "nprobe": int}`
- `ivf_pq`：`{"nlist": int, "m": int, "nbits": int, "nprobe": int}`（要求 `384 % m == 0`，默认 `nbits = 8`）

### 4.3 `src/evaluator.py`（双通道 + 双阶段独立子进程评测器）
> **核心工程设计**：FAISS 在 C++ 堆分配内存，Python `tracemalloc` 不可见；且 `IVF-PQ` 离线 `train()` 期间多线程聚类会产生瞬时内存尖峰。评测器严格分为**两条通道**，且每轮评测拆为**两个独立 `subprocess`**（每进程超时默认 `60s`）：

- **通道 1（主 ANN 向量评测：200 条语义 Query × `exact / hnsw / ivf_flat / ivf_pq`）**：
  1. **Stage A（离线建库子进程 `build_worker`）**：加载 `vectors.npy` → `build()` → `save(tmp_index)` → 记录 `build_time_s`、`build_peak_wset_mb`、`index_disk_mb` → 退出释放内存。
  2. **Stage B（在线服务子进程 `serve_worker`）**：干净 Python 进程，**绝不加载原始 `vectors.npy`**；先测 `base_wset_mb`（加载 `numpy + faiss` 后的工作集底噪）→ `load(tmp_index)` → 加载 `queries_semantic_vec.npy` → 预热 1 轮后执行重复计时检索（`reps = 5`，若单次 `< 0.05s` 自动增至 `reps = 20`）→ 汇报：
     - `recall_at_10`（相对 `gt_semantic.npy` 的 ANN 召回率）
     - `effective_qps`（`len(queries) / avg_search_s`，明确口径为 **200 条批查询均值延迟倒数**，非并发压测 QPS）
     - **`serving_peak_wset_mb`**（Windows `psutil.Process.memory_info().peak_wset / 1024^2`，**作为在线内存主门控指标**）
     - **`serving_wset_delta_mb`**（检索结束工作集 `rss - base_wset_mb`，Windows 语义下即工作集增量，作辅助诊断）
     - `index_disk_mb`（序列化体积，交叉核验索引真实大小）

- **通道 2（专项关键词/元数据业务评测：30 条专项 Query × `exact` vs `bm25_hybrid`）**：
  - 独立评估精确关键词/编号/元数据过滤的 Top-10 命中率（`keyword_hit_at_10`）与查询耗时，专门输出报告表 1 与 BM25 对比结论，**不与通道 1 的纯向量引擎混比在线内存或语义 Recall**。

**硬底线门控得分（Feasible QPS，适用于通道 1）**：
$$\text{FeasibleQPS} = \begin{cases} \text{effective\_qps}, & \text{if } \text{Recall@10} \ge R_{\text{target}} \ \land\ \text{serving\_peak\_wset\_mb} \le M_{\text{limit}} \ \land\ \text{build\_time\_s} \le B_{\text{limit}} \\ 0, & \text{otherwise} \end{cases}$$
*(无建库耗时硬限制的场景设 $B_{\text{limit}} = +\infty$。)*

### 4.4 `src/agent_loop.py`（自主纯 Python 状态机与受限执行器）
1. **统一 LLM 接口**：使用 `openai` Python SDK（`base_url` / `api_key` / `model` 由 `.env` + CLI 参数注入，支持云端 API 与本地 Ollama 零改动切换）。
2. **三种受控消融版本**：
   - **`V0`（Baseline）**：仅给任务描述 + 约束条件 + 固定函数接口说明，**不给 `DataProfile`、无验证反馈重跑**（1 轮）。
   - **`V1`（+ Profiler）**：在 V0 基础上喂入 `DataProfile` JSON，**无验证反馈重跑**（1 轮）。
   - **`V2`（Full Agent）**：完整状态机（`Profile → Route → CodeGen → Isolated Verify → Diagnose/Retry`），上限 `max_rounds = 5` 轮：
     - **内循环**：捕获静态白名单拒检、语法/API 报错或超时，截断回传关键 stderr traceback 令模型修复；
     - **外循环**：代码跑通但 `Feasible QPS == 0`（或次优），回传精确指标差值（Recall 差值、在线峰值内存超限量、建库超时量）令其调参或切换算法族；
     - **防死锁机制**：若连续 2 轮选择完全相同的算法族与参数，注入硬提示强制改变算法族或关键超参；
     - **归因透明化**：日志与汇总表强制同时汇报 **V2 Round 1（`Pass@1`）与 Final（`Round <= 5`）** 及反馈引发的有效改参率，区分“单次命中”与“反馈修复增益”。
3. **双模式 CodeGen 开关（`--codegen-mode free | template`）与严格 AST 白名单**：
   - **`free`（默认主模式）**：LLM 生成仅包含 `build_index(vectors: np.ndarray) -> faiss.Index` 与 `search_index(index: faiss.Index, query_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]` 两个纯内存接口函数的 Python 代码（**磁盘读写与计时全部由宿主评测框架接管**）。执行前通过**严格 AST 白名单校验**：
     - **仅允许导入**：`numpy`、`faiss`、`math`、`time`、`json`、`typing`、`collections`、`re`；
     - **严格拒绝**：`os`、`sys`、`subprocess`、`socket`、`urllib`、`requests`、`shutil`、`pathlib`、`ctypes`、`importlib`、`pickle` 等一切系统/网络/文件模块，以及 `eval`/`exec`/`__import__`/`open`/`compile`/`globals`/`locals`/`getattr` 等高危调用；
     - 通过校验后在独立临时工作目录（`.local_data/sandbox_tmp/`）下的超时隔离子进程（60s）中由宿主封装加载运行。
   - **`template`（一级降级 & 对照模式）**：LLM 输出经 Pydantic 严格校验的结构化决策 JSON（`algorithm`、`params`、`reasoning`），由确定性代码模板渲染为完全遵循上述签名的独立 Python 脚本，再经同一条白名单与子进程评测链执行。
4. **4 类互斥失败桶（按严格优先级唯一归类）**：
   1. `SYNTAX_OR_API_ERROR`：AST 白名单拒检、语法/运行时异常、超时、函数签名缺失或返回形状错误；
   2. `MEMORY_EXCEEDED`：执行成功，但 `serving_peak_wset_mb > M_limit`；
   3. `RECALL_BELOW_TARGET`：执行成功且内存达标，但 `Recall@10 < R_target`；
   4. `SUBOPTIMAL_PARAMS`：Recall 与内存达标，但满足以下任一条件：① 超出场景建库耗时限制（`build_time_s > B_limit`，如场景 A 误用重型建库索引）；或 ② `Feasible QPS < 0.50 × Oracle_Best_Feasible_QPS`。仅当 `Oracle_Best_Feasible_QPS > 0` 时启用比例判据（Phase 1 校准强制保证各场景 `Oracle > 0`，否则回退为绝对 QPS 门槛）；全部达标记为 `SUCCESS`。
5. **轨迹落盘（`outputs/runs/<exp_id>.json`）**：每条实验完整记录模型名、版本（V0/V1/V2）、模式（free/template）、场景、每轮 `prompt_tokens` / `completion_tokens` / 耗时 / 生成代码或决策 / 评测指标 / 失败桶 / 最终胜出轮次。

### 4.5 `src/reporter.py`（图文结果自动生成器）
- 单次一键运行：输出 `outputs/reports/<run_id>.md`，内嵌业务 Top-K 命中结果表（排名、相似度/得分、日期、发件人、主题、命中片段）与命中邮件时间线 / PCA 语义聚类散点图（300 DPI PNG）。
- 批量实验汇总：自动读取 `outputs/baselines/` 与 `outputs/runs/` 生成报告必备 3 图 2 表（架构图、帕累托前沿 + V2 迭代缩放图、4 类失败桶拆解图、业务命中表、综合评测总表）。

---

## 5. 受控实验矩阵与场景契约

### 5.1 三组严格互斥的冲突场景（v0.2 锁定维度，具体数值待 Phase 1 校准至 `v1.0`）

| 场景 | 基准快照 | `Recall@10` 门槛 | 在线峰值内存 `M_limit`（`serving_peak_wset_mb`） | 建库耗时 `B_limit` | 理论唯一最优引擎 | 设计意图 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **场景 A（小规模冷启动高精度）** | `enron_3k` (3,000) | `>= 0.98` | 宽松（`v1.0` 校准） | **`<= 0.10s`** | **Exact Flat**（另由通道 2 专项验证 BM25 Hybrid） | 卡住冷启动建库开销，防止 HNSW 垄断 A/B，验证小样本资源敏感性 |
| **场景 B（中大规模高召回）** | `enron_30k` (30,000) | `>= 0.92` | 宽松（保证 HNSW 可行） | 不限（`+inf`） | **HNSW**（合理 `M` / `efSearch`） | 验证 Agent 路由至图索引并优化有效 QPS 前沿 |
| **场景 C（中大规模严苛内存）** | `enron_30k` (30,000) | `>= 0.85` | **严苛**（`v1.0` 校准为 `IVF-PQ < M_limit < HNSW`） | 不限（`+inf`） | **IVF-PQ**（校准优先级见下注） | 逼出初始内存超限告警，检验 V2 外循环诊断与降级换算法能力 |

> **场景 C 实测校准优先级（锁死防漂移）**：Phase 1 在 `enron_30k` 实测完 5 引擎双阶段基线后，按以下唯一优先级在 `SPEC.md` v1.0 冻结场景 C 阈值并保证 `Oracle_Best_Feasible_QPS > 0`：① 优先调优 `IVF-PQ`（如 `m ∈ {32, 48, 64}`、`nprobe ∈ {16, 32, 64}`）使其达到 `Recall@10 >= 0.85`；② 若实测 `IVF-PQ` 无法在 30k 达到 `0.85`，则引入 FAISS 原生 `IVF-SQ8` 中间档（内存仅为 Flat 的 1/4、召回易达 `0.90+`）作为低内存最优引擎；③ 仅当前两步均不可行时才微调 `R_target`，并在 `v1.0` 与最终报告中完整披露。

### 5.2 模型梯度与重复次数
- **必做双模型**：① 云端强模型（OpenAI 兼容 API） vs ② 本地消费级 7B 模型（`qwen2.5-coder:7b`，RTX 4060 Q4 ~4.7 GB 显存；或套餐内强/弱双档）。
- **可选加分第 3 档**：本地 3B（`qwen2.5-coder:3b`，~2.0 GB 显存）测 Capability Floor。
- **重复次数**：全矩阵每格运行 **3 次**（汇报 Pass@1、最终达标率、Feasible QPS 均值/中位数、平均轮数、Token 消耗；报告中诚实说明小样本重复次数局限）。

---

## 6. 硬验收标准（Acceptance Criteria）与止损线

- [ ] **AC-1（基准冻结与可溯源）**：`enron_3k` 与 `enron_30k` 清洗、FP16 归一化向量、200 条确定性 Holdout 语义 Query（附 GT Top-1 余弦锚定分布报告）及 30 条关键词 Query 离线生成；`outputs/baselines/data_manifest.json` 完整记录原始源 URL/版本/哈希、去重参数与冻结快照 SHA256。
- [ ] **AC-2（5 引擎单测与帕累托校准）**：`pytest tests/` 全绿；`enron_3k` / `enron_30k` 双阶段子进程基线全部跑通，清晰呈现出 A（Exact）/ B（HNSW）/ C（低内存量化）三组互斥最优前沿，且将校准后的 `M_limit` 与各场景 `Oracle_Best_Feasible_QPS > 0` 回写冻结进 `SPEC.md` v1.0。
- [ ] **AC-3（BM25 专项通道有效）**：在通道 2 的 30 条关键词/精确编号/元数据 Query 上，实测验证 `bm25_hybrid` 相对纯向量 `exact` 的命中率优势并生成表 1 样例。
- [ ] **AC-4（AST 白名单校验与双阶段隔离）**：`evaluator.py` 能准确拦截非法 import/高危调用/语法错/超时并归类 `SYNTAX_OR_API_ERROR`；双阶段子进程实测证明 `IVF-PQ` 在线峰值工作集（`serving_peak_wset_mb`）显著低于 `HNSW`。
- [ ] **AC-5（Agent 闭环跑通）**：`scripts/run_agent.py` 在场景 A/B/C 各跑通至少 1 条完整 V2 轨迹（含场景 C 触发重试/换算法日志），并一键生成含 Top-K 表格与图表的可读报告。
- [ ] **AC-6（受控矩阵冻结）**：完成全部实验矩阵并冻结 `outputs/runs/` 与 300 DPI 核心 3 图 2 表（同时汇报 V2 Pass@1 vs Final；如实记录负结果与 Capability Floor）。
- [ ] **AC-7（文数一致审计）**：Gate 3 独立审查逐项核对期末报告正文数字与 `outputs/` 原始 JSON，零幻觉、零文数不符。

### 止损与降级触发线
1. **一级降级**：若本地 7B（或 3B）在 `free` 模式下语法/API 报错率 > 50%，保留该负结果作为 Capability Floor 论据，并同步启用 `--codegen-mode template` 跑完结构化路由对照组。
2. **二级降级**：若时间紧张，砍掉第二模型，保留单主力模型跑全 3 场景 × V0/V1/V2 消融。
3. **2027-01-04 终极止损**：若届时 Agent 闭环仍不稳定，直接将 Phase 1 产出的 Enron 向量库与 5 引擎完整帕累托基准切为 **任务 1.1（检索算法的深度探讨）** 交卷。
