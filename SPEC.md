# SPEC.md (v0.1) — 私有邮件检索系统 Agent（任务 4.1）

> **状态**：`v0.1 草稿`（待 Gate 1 独立审查 + 确认；场景 C 在线内存上限与精确阈值将在 Phase 1 跑完 5 引擎基准后回填升级为 `v1.0`）。
> **对应课程要求**：《机器学习理论》期末报告任务 4.1（截止 **2027-01-12**；核心算法设计或分析 ≥ 5 页；提交 Word/PDF + 完整可复现代码）。

---

## 1. 目标与边界（What & Explicit Non-Goals）

### 1.1 系统目标
构建一个**独立可运行的纯 Python 私有邮件检索系统 Agent**（非聊天软件 Skill/Prompt）。用户通过单条 CLI 命令输入“邮件数据集目录 + 精度/内存硬约束 + 查询问题”，系统自动执行确定性闭环：

```text
Profile（数据体检）→ Route/Propose（算法与超参决策）→ CodeGen（生成可执行检索程序）
→ Sandbox Verify（独立子进程实测与硬门槛打分）→ Diagnose/Retry（内循环修错 / 外循环调参或换算法，≤5轮）
→ Report（输出 Top-K 业务命中表 + 性能/聚类可视化图表）
```

### 1.2 明确不做什么（Non-Goals）
- **不微调/不自训练大模型**：Embedding 固定使用预训练 `BAAI/bge-small-en-v1.5`（RTX 4060 FP16 推理）；Agent 大脑通过 OpenAI 兼容接口调用现成云端 API 或本地 Ollama 模型。
- **不引入重型 Agent 框架**：不使用 LangChain / LlamaIndex / AutoGen，纯 Python 实现状态机以便精确消融。
- **不开发前端 Web UI / 移动端界面**：交付物为 CLI 程序、Markdown/PNG 图文报告与学术论文 PDF/Word。
- **1 月 12 日前不集成 Chroma DB / Yankee AI**：仅在 `src/engines/base.py` 预留 `BaseEngine` 插件接口，留待后续扩展适配其他向量数据库。
- **不向云端上传原始邮件正文**：发给云端 LLM 的仅包含统计画像 `DataProfile` JSON、约束条件与沙箱指标/报错摘要，原始邮件与向量库全程留在本地。

---

## 2. 仓库目录与存储契约

| 目录 | 职责 | 进 Git / 提交打包 |
| :--- | :--- | :--- |
| `src/` | 核心源码：`profiler.py`、`engines/`、`evaluator.py`、`agent_loop.py`、`reporter.py` | ✅ |
| `scripts/` | 入口脚本：`prepare_data.py`、`run_baselines.py`、`run_agent.py`、`run_experiments.py` | ✅ |
| `tests/` | 单元与契约测试（`pytest`） | ✅ |
| `outputs/` | 小体积实验产物：`baselines/`、`runs/`（轨迹 JSON）、`figures/`（300 DPI PNG/PDF）、`reports/` | ✅ |
| `report/` | 6–8 页中文期末报告源码与最终 PDF/Word | ✅ |
| `.local_data/` | 原始 Enron 数据、冻结基准快照（`benchmarks/3k`, `30k`）、临时索引与缓存 | ❌（`.gitignore` 排除） |

> **硬件口径唯一性**：所有向量化、5 引擎基准与 Agent 沙箱实测**一律在同一台 GPU 实验主机（i9-13900HX + 15.8 GB RAM + RTX 4060 8 GB, Python 3.12 + CUDA 13.0）上运行**，严禁跨不同硬件混比耗时、QPS 或内存数据。

---

## 3. 固定基准数据集与真值契约（Control）

1. **数据源与清洗（Enron Email Dataset）**：
   - 解析保留字段：`doc_id`（int, `0..N-1`）、`sender`、`date`（ISO `YYYY-MM-DD` 或空）、`subject`、`body`、`text_for_embed`（`Subject + Body` 清洗去冗余邮件头，过滤有效正文 `< 30` 字符的垃圾/空邮件，截断至前 `1,500` 字符以匹配 `bge-small-en-v1.5` 512-token 窗口）。
   - 使用固定随机种子 `seed = 42` 确定性划分：先留出 `500` 封 **Holdout 邮件** 供构造查询（绝不进入检索库，防原句自查泄漏），再从剩余邮件中冻结两档只读基准快照：
     - **`enron_3k`**：`N = 3,000` 封（场景 A）；
     - **`enron_30k`**：`N = 30,000` 封（场景 B、C）。
2. **向量与距离度量统一（来自 Phase 0 冒烟排雷）**：
   - Embedding 模型固定 `BAAI/bge-small-en-v1.5`（384 维，RTX 4060 FP16 推理，导出 `float32` 后执行严格 **L2 单位归一化** $\|x\|_2 = 1$）。
   - **全部 4 个 FAISS 向量引擎统一使用 L2 度量**（`IndexFlatL2`、`IndexHNSWFlat(d, M)`、`IndexIVFFlat(..., METRIC_L2)`、`IndexIVFPQ(..., METRIC_L2)`）。数学依据：单位球面上 $\|x - y\|_2^2 = 2 - 2\langle x, y\rangle$，最小化 L2 距离与最大化余弦相似度完全等价，且彻底规避 FAISS `IndexHNSWFlat` 使用内积度量时图连通性退化的已知问题。展示给用户的相似度统一换算为 $\cos = 1 - d_{L2}^2 / 2$。
3. **两套 Query 集与真值分离（防 BM25 口径冲突）**：
   - **语义评测集（`queries_semantic.json`，200 条）**：由 Holdout 邮件的主题 + 关键首句构造，统一以 **`Exact Flat (IndexFlatL2)`** 在对应快照上的 Top-10 作为唯一 Ground Truth（`gt_semantic.npy`）。用于主量化实验（Recall@10 / QPS / 帕累托前沿 / 消融）。
   - **关键词与元数据专项集（`queries_keyword.json`，30 条）**：包含精确人名/邮箱前缀、特定专有名词/编号、日期范围约束，以规则匹配的精确相关邮件集合为真值，**专门验证 BM25 Hybrid 与元数据预过滤的净价值**并用于生成报告 **表 1（Top-K 业务命中结果表）**，绝不与纯向量真值混测。

---

## 4. 模块接口契约（4 个核心模块）

### 4.1 `src/profiler.py`（确定性数据规律诊断器）
函数签名：`profile_dataset(benchmark_dir: Path, sample_pairs: int = 2000, seed: int = 42) -> dict`

输出 `DataProfile` JSON 必须包含以下字段：
```json
{
  "dataset_name": "enron_30k",
  "n_docs": 30000,
  "dim": 384,
  "raw_vectors_mb": 43.95,
  "avg_chars": 920.5,
  "p50_chars": 680.0,
  "p95_chars": 1500.0,
  "id_code_density": 0.142,
  "metadata_completeness": {"sender": 0.99, "date": 0.99, "subject": 0.96},
  "pca_var_ratio_top16": 0.41,
  "pca_var_ratio_top64": 0.76,
  "est_intrinsic_dim_90pct": 128,
  "sample_cosine_p50": 0.51,
  "sample_cosine_p90": 0.67,
  "sample_cosine_std": 0.09
}
```
同时支持将分布诊断图保存至指定路径（正文长度直方图、PCA 累计方差曲线、抽样余弦相似度分布图）。

### 4.2 `src/engines/`（可插拔检索引擎）
`src/engines/base.py` 定义抽象基类 `BaseEngine`：
- `name: str`（取值限定：`exact`、`bm25_hybrid`、`hnsw`、`ivf_flat`、`ivf_pq`；寒假扩展 `chroma` 时继承此类）
- `build(self, vectors: np.ndarray, docs: list[dict] | None, params: dict) -> float`（返回建库耗时秒）
- `save(self, path: Path) -> int`（序列化写入磁盘，返回总字节数）
- `load(self, path: Path) -> None`（从磁盘加载索引，仅在在线查询子进程中调用）
- `search(self, query_vectors: np.ndarray, query_texts: list[str] | None, k: int = 10) -> tuple[np.ndarray, np.ndarray]`（返回 `(cosine_scores, doc_indices)`，形状 `(Q, k)`）

关键超参契约：
- `exact`：`{}`
- `bm25_hybrid`：`{"alpha": 0.5, "candidate_k": 50, "fusion": "rrf"}`（向量 Exact/ANN + BM25 RRF 融合，可选发件人/日期预过滤）
- `hnsw`：`{"M": int, "efConstruction": int, "efSearch": int}`
- `ivf_flat`：`{"nlist": int, "nprobe": int}`
- `ivf_pq`：`{"nlist": int, "m": int, "nbits": int, "nprobe": int}`（`384 % m == 0`，默认 `nbits=8`）

### 4.3 `src/evaluator.py`（双阶段隔离独立子进程评测器）
> **核心防坑设计（来自 Phase 0 冒烟排雷 1）**：FAISS 在 C++ 堆分配内存，Python `tracemalloc` 完全不可见；且 `IVF-PQ` 离线 `train()` 期间 32 线程聚类会产生瞬时峰值内存远高于在线常驻内存。因此**严禁在同一进程内连续测建库与检索**。

每次评测拆成**两个独立 `subprocess`** 依次运行（每进程超时默认 `60s`）：
1. **Stage A（离线建库子进程 `build_worker`）**：加载 `vectors.npy` → `build()` → `save(tmp_index)` → 汇报 `build_time_s`、`build_peak_wset_mb`、`index_disk_mb` → 进程退出彻底释放内存。
2. **Stage B（在线服务子进程 `serve_worker`）**：干净 Python 进程，**绝不加载原始 `vectors.npy`**；先记录 `base_rss_mb`（加载 `numpy + faiss` 后的空载底噪）→ `load(tmp_index)` → 加载 `queries_semantic_vec.npy` → 预热 1 轮后执行计时检索（`reps = 5`，若单次 `< 0.05s` 自动增至 `reps = 20` 消除计时抖动）→ 汇报：
   - `recall_at_10`（vs `gt_semantic.npy`）
   - `qps`（`len(queries) / avg_search_s`）
   - `serving_peak_wset_mb`（Windows `psutil.Process.memory_info().peak_wset / 1024^2`）
   - `serving_rss_delta_mb`（检索结束 `rss_mb - base_rss_mb`，直接反映索引净内存增量）
   - `index_disk_mb`（序列化体积，交叉核验索引真实大小）

**硬底线门控得分（Feasible QPS）**：
$$\text{FeasibleQPS} = \begin{cases} \text{QPS}, & \text{if } \text{Recall@10} \ge R_{\text{target}} \ \land\ \text{ServingMemory} \le M_{\text{limit}} \\ 0, & \text{otherwise} \end{cases}$$
*(注：`ServingMemory` 主门控口径选用 `serving_peak_wset_mb` 还是 `serving_rss_delta_mb`，在 Phase 1 实测完 5 引擎在 `enron_30k` 上的双阶段子进程基线后于 `v1.0` 最终锁死，两项数据均全程记录在日志中。)*

### 4.4 `src/agent_loop.py`（自主纯 Python 状态机与沙箱闭环）
1. **统一 LLM 接口**：使用 `openai` Python SDK（`base_url` / `api_key` / `model` 由 `.env` + CLI 参数注入，支持云端 API 与本地 Ollama 零改动切换）。
2. **三种受控消融版本**：
   - **`V0`（Baseline）**：仅给任务描述 + 约束条件 + 固定函数接口说明，**不给 `DataProfile`、无沙箱反馈重跑**（仅 1 轮）。
   - **`V1`（+ Profiler）**：在 V0 基础上喂入 `DataProfile` JSON，**无沙箱反馈重跑**（仅 1 轮）。
   - **`V2`（Full Agent）**：完整状态机（`Profile → Route → CodeGen → Sandbox Verify → Diagnose/Retry`），上限 `max_rounds = 5` 轮：
     - **内循环**：捕获语法/导入/API 报错或超时，截断回传关键 stderr traceback 令模型修复；
     - **外循环**：代码跑通但 `Feasible QPS == 0`（或次优），回传精确差值（如“当前 `Recall@10=0.81 < 0.85`，或在线内存超限 `+18.4 MB`”）令其调参或切换算法族；
     - **防死锁机制**：若连续 2 轮选择完全相同的算法族与参数，注入硬提示强制改变算法族或关键超参。
3. **双模式 CodeGen 开关（`--codegen-mode free | template`）**：
   - `free`（默认主模式）：LLM 生成包含 `build_and_save(vectors, docs, index_path)` 与 `load_and_search(index_path, query_vectors, query_texts, k)` 两个入口函数的完整独立 Python 脚本；经 `ast` 静态白名单检查（禁 `os.system`、禁网络/任意文件删改）后交给 `evaluator.py` 在隔离沙箱子进程运行。
   - `template`（一级降级 & 对照模式）：LLM 输出经 Pydantic 严格校验的结构化决策 JSON（`algorithm`、`params`、`reasoning`），由确定性代码模板生成完整独立 Python 检索脚本再同样进沙箱执行。
4. **4 类互斥失败桶（按严格优先级唯一归类）**：
   1. `SYNTAX_OR_API_ERROR`：沙箱运行异常、超时、静态检查不通过、函数签名缺失或返回形状错误；
   2. `MEMORY_EXCEEDED`：执行成功，但在线内存超过 `M_limit`；
   3. `RECALL_BELOW_TARGET`：执行成功且内存达标，但 `Recall@10 < R_target`；
   4. `SUBOPTIMAL_PARAMS`：Recall 与内存均达标（`Feasible QPS > 0`），但 `Feasible QPS < 0.50 × Oracle_Best_Feasible_QPS`（该场景基准帕累托最优可行吞吐的一半）；达到 ≥ 50% 记为 `SUCCESS`。
5. **轨迹落盘（`outputs/runs/<exp_id>.json`）**：每条实验完整记录模型名、版本（V0/V1/V2）、模式（free/template）、场景、每轮 `prompt_tokens` / `completion_tokens` / 耗时 / 生成代码或决策 / 评测指标 / 失败桶 / 最终胜出轮次。

### 4.5 `src/reporter.py`（图文结果自动生成器）
- 单次一键运行：输出 `outputs/reports/<run_id>.md`，内嵌业务 Top-K 命中结果表（排名、余弦相似度、日期、发件人、主题、命中片段）与命中邮件时间线 / PCA 语义聚类散点图（300 DPI PNG）。
- 批量实验汇总：自动读取 `outputs/baselines/` 与 `outputs/runs/` 生成报告必备 3 图 2 表（架构图源码、帕累托前沿 + V2 迭代缩放图、4 类失败桶对比图、业务命中表、综合评测总表）。

---

## 5. 受控实验矩阵与场景契约

### 5.1 三组冲突场景（v0.1 框架，阈值于 Phase 1 实测后回填 `v1.0`）

| 场景 | 基准快照 | Recall@10 门槛 | 在线内存上限 `M_limit` | 预期理论最优引擎 | 设计意图 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **场景 A（小规模高精度）** | `enron_3k` (3,000) | `>= 0.98` | 宽松（`v1.0` 按实测校准） | **Exact Flat**（另附 30 条专项验证 BM25 Hybrid） | 防止小样本杀鸡用牛刀，验证资源与建库开销敏感性 |
| **场景 B（中大规模高召回）** | `enron_30k` (30,000) | `>= 0.92` | 宽松（保证 HNSW 可行） | **HNSW**（合理 `M` / `efSearch`） | 验证 Agent 自动路由至图索引并优化 QPS 前沿 |
| **场景 C（中大规模严苛内存）** | `enron_30k` (30,000) | `>= 0.85` | **严苛**（`v1.0` 校准为 `IVF-PQ < M_limit < HNSW`） | **IVF-PQ**（若实测 30k 下 PQ 难达 0.85，v1.0 公开记录调参或引入 `IVF-SQ8` 中间档） | 逼出初始内存超限告警，检验 V2 外循环诊断与降级换算法能力 |

### 5.2 模型梯度与重复次数
- **必做双模型**：① 云端强模型（OpenAI 兼容 API） vs ② 本地消费级 7B 模型（`qwen2.5-coder:7b`，RTX 4060 Q4 ~4.7 GB 显存；或按用户最终确认的套餐强/弱双档）。
- **可选加分第 3 档**：本地 3B（`qwen2.5-coder:3b`，~2.0 GB 显存）测 Capability Floor。
- **重复次数**：全矩阵每格运行 **3 次**（记录 Pass@1、最终达标率、Feasible QPS 均值/中位数、平均迭代轮数、Token 消耗）。

---

## 6. 硬验收标准（Acceptance Criteria）与止损线

- [ ] **AC-1（基准冻结）**：`enron_3k` 与 `enron_30k` 清洗、FP16 向量化、200 条语义 Query（无 Holdout 泄漏）及 30 条关键词 Query 离线生成并校验完整，SHA256 哈希写入清单。
- [ ] **AC-2（5 引擎单测与前沿）**：`pytest tests/` 全绿；`enron_30k` 5 引擎双阶段子进程基准全部跑通，清晰呈现出 `Exact / HNSW / IVF-Flat / IVF-PQ` 的 Recall-QPS-ServingMemory 帕累托前沿，并将场景 C `M_limit` 回写进 `SPEC.md` v1.0。
- [ ] **AC-3（BM25 专项有效）**：在 30 条关键词/精确编号/元数据 Query 上，实测验证 `bm25_hybrid` 相对纯向量 `exact` 的命中率优势。
- [ ] **AC-4（沙箱安全与隔离）**：`evaluator.py` 能正确拦截非法代码/语法错/超时并归类 `SYNTAX_OR_API_ERROR`，且双阶段子进程实测证明 `IVF-PQ` 在线服务内存显著低于 `HNSW`。
- [ ] **AC-5（Agent 闭环跑通）**：`scripts/run_agent.py` 在场景 A/B/C 各跑通至少 1 条完整 V2 轨迹（含场景 C 触发重试/换算法日志），并一键生成含 Top-K 表格与图表的可读报告。
- [ ] **AC-6（受控矩阵冻结）**：完成全部实验矩阵并冻结 `outputs/runs/` 与 300 DPI 核心 3 图 2 表（若强模型 V0 已过线或小模型自由写码崩盘，如实归入失败桶并记录边界结论/Capability Floor）。
- [ ] **AC-7（文数一致审计）**：Gate 3 独立审查逐项核对期末报告正文数字与 `outputs/` 原始 JSON，零幻觉、零文数不符。

### 止损与降级触发线
1. **一级降级**：若本地 7B（或 3B）在 `free` 模式下语法报错率 > 50%，保留该负结果作为 Capability Floor 论据，并同步启用 `--codegen-mode template` 跑完结构化路由对照组。
2. **二级降级**：若时间极度紧张，砍掉第二模型，保留单主力模型跑全 3 场景 × V0/V1/V2 消融。
3. **2027-01-04 终极止损**：若届时 Agent 闭环仍不稳定，直接将 Phase 1 产出的 Enron 向量库与 5 引擎完整帕累托基准切为 **任务 1.1（检索算法的深度探讨）** 交卷。
