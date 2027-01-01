# 期末报告写作蓝图与任务书（OUTLINE.md）

> **状态**：`已拍板锁定（Phase 4 / T4.1 唯一写作契约）`
> **对应课程**：《机器学习：数学理论与应用》期末报告——任务 4.1（私有邮件检索系统 Agent）
> **数据冻结锚点**：Git Tag `v3-exp-frozen`（`exp_v1` 216 格 + `exp_v1_frontier_scenC` 24 格 + `outputs/reports/` 冻结表 + `outputs/figures/` 冻结图，**严禁重跑实验或改动 `outputs/`**）

---

## 1. 标题、核心论点与隐私脱敏编译规范

- **正式中文标题**：《面向资源受限私有邮件检索的闭环自适应 Agent：算法选型、隔离评测与反馈增益边界》
- **一句话核心论点**：在常规检索约束下，轻量启发式规则或单轮大模型调用即可满足要求；但在严苛内存约束下，仅当推理模型具备充足的测试时推理容量并配合防泄底、防作弊的隔离 Harness 时，闭环自修正才能稳定触发跨算法族跃迁（`HNSW → PQ → SQ8`），并显著优于等预算无反馈重采样。
- **开源脱敏与双版本编译规范（硬红线）**：
  - 封面个人身份信息（姓名、学号、院系）**严禁硬编码**进任何受 Git 跟踪的文件（含 `report/main.tex`、`report/OUTLINE.md`、`TASKS.md`），仅保存在被 `.gitignore` 永久排除的本地私有文件 `report/author_local.tex` 中。
  - `report/main.tex` 通过 `\ifdefined\usepersonalauthor` 条件加载 `author_local.tex`：
    - 默认编译 `xelatex main.tex` → 生成匿名占位版 `report/main.pdf`（可安全入库与将来开源）；
    - 课程提交编译 `xelatex -jobname=report_submission "\def\usepersonalauthor{1}\input{main.tex}"` → 生成含真实封面信息的 `report/report_submission.pdf`（被 `.gitignore` 的 `report/*_submission.pdf` 永久排除，专用于课程提交）。

---

## 2. 总体版式与篇幅预算

- **排版引擎与版式**：XeLaTeX `ctexart`，A4 纸张：
  - **前置 3 页（单栏，罗马页码）**：封面（无页码）→ 前言与摘要（第 I 页）→ 自动目录（第 II 页）；
  - **正文 10 页（双栏 `twocolumn`，阿拉伯页码 `1–10`）**：宽图与宽表统一采用跨双栏 `figure*` / `table*` 保持 `6.4 in` 冻结矢量 PDF 1:1 清晰度，单幅小图与小表置单栏 `figure` / `table`；核心算法、理论机制与实验分析（§2–§5）约占 **`8.3` 页**（远超课程 ≥ 5 页要求）；
  - **附录 2 页（阿拉伯页码 `11–12`）**：核心算法与安全隔离精选代码 + 一键复现指南与补充明细索引。
- **写作风格与公式密度**：面向《机器学习：数学理论与应用》授课教师与助教，采用「直觉先行 → 轻公式锚定 → 实测反证」节奏；正文精选 **5–6 个核心公式**（单位球面 L2/余弦等价、PCA 累计解释方差内在维、BM25+RRF 融合式、`FeasibleQPS` 硬门槛、Wilson 95% CI 与净增益 $\Delta$、单路解码显存带宽比例式）；参考文献 10–12 篇。

---

## 3. 9 图 3 表全景布局（6 张已冻结 + 3 张 TikZ 矢量，零改 `outputs/`）

| 编号与名称 | 来源文件 / 绘制方式 | 排版宽度 | 落位章节 | 承载核心结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Fig 1（PCA 内生维）** | 复用冻结 `outputs/figures/profiler/enron_30k_pca_cumvar.png` | 单栏 `figure` | §2.1 | `Top-16=33.6%`、`Top-64=60.7%`、`90%` 需 `217` 维，证明低维降维假设失效 |
| **Fig B（6 引擎原理）** | `report/` XeLaTeX TikZ 原生绘制 | 跨双栏 `figure*` | §2.2 | 并排图解 6 类检索引擎的几何划分、量化压缩与双路融合机制 |
| **Fig 2（PQ vs SQ8 & Stage A/B）** | 复用冻结 `outputs/figures/baselines/enron_30k_pq_vs_sq8_sweep.png` | 跨双栏 `figure*` | §2.3 | 左：`ivf_pq(m≤96)` 全线塌方而 `ivf_sq8` 过线；右：Stage A `341 MB` vs Stage B `61 MB` 内存倒挂 |
| **Fig A（系统闭环架构）** | `report/` XeLaTeX TikZ 原生绘制 | 跨双栏 `figure*` | §3.1 | `Profile→Route→CodeGen→AST→Stage A/B→Parent Grader→Retry` 与 GT/原始向量隔离墙 |
| **Fig 3（A/C 帕累托）** | 复用冻结 `outputs/figures/report/fig1_pareto_frontiers.pdf` | 跨双栏 `figure*` | §4.1 | 场景 A 建库墙 `≤0.10 s` 拦截 HNSW；场景 C `70.0 MB` 隔离带（>7σ）切开 `ivf_sq8` 与 `ivf_pq(m=128)` |
| **Fig C（评测与失败桶瀑布）** | `report/` XeLaTeX TikZ 原生绘制 | 单栏/跨栏 | §4.4 | `INFRA_ERROR` 剔除分母 → 4 级严格优先级互斥失败桶与 `FeasibleQPS` 门控逻辑 |
| **Fig 4（三联消融热力图）** | 复用冻结 `outputs/figures/report/fig2_ablation_pass_rates.pdf` | 跨双栏 `figure*` | §5.2 | A/B 云端饱和（`48/48`）、区分度聚焦场景 C；`kimi` 仅限场景 C（A/B 斜线 `N/A`）+ 非 LLM 基线对照 |
| **Fig 5（失败桶与经济学）** | 复用冻结 `outputs/figures/report/fig3_failure_buckets_and_cost.pdf` | 跨双栏 `figure*` | §5.2 | 场景 C 16 组失败桶分布与对数 Token 散点（方案 A 正交图例严格区分 `api` vs `estimated`） |
| **Fig 6（四级阶梯与 `s43` 轨迹）** | 复用冻结 `outputs/figures/report/fig4_frontier_ladder_and_trajectories.pdf` | 跨双栏 `figure*` | §5.3 | 左：`V2−V1_rs5` 四级净增益 `-4/6→+1/6→+2/6→+4/6`；右：4 条统一按 `s43` 抽样的真实单局轨迹 |
| **Table 1（通道 2 互补）** | 源自冻结 `outputs/reports/table1_channel2_bm25.md`（精简版） | 单栏/跨栏 | §5.1 | `bm25_hybrid 30/30` 完胜 `exact 9/30`（编号 `0/10`），严格采用冻结延迟 `0.2400/3.2750` 与 `0.7870/36.6290 ms/q` |
| **Table 2（主矩阵透视）** | 源自冻结 `outputs/reports/table2_ablation_and_economics.md`（精简版） | 跨双栏 `table*` | §5.2 | 仅涵 `exp_v1` 216 格 + 非 LLM 基线；严格拆列 `Phase1DefaultThreadFQPS` 与 `ExpV1Omp8FQPSMedian` |
| **Table 3（场景 C 前沿）** | 源自冻结 `outputs/reports/table3_scenario_c_frontier.md` | 跨双栏 `table*` | §5.3 | 四级推理模型场景 C 对照 + 底部 `qwen2.5-coder:3b/7b`（`n=1`）预实验附注行（不进分母） |

*(注：LaTeX 实际编号将在 `.tex` 中统一按出现顺序编为「图 1–图 9」与「表 1–表 5/6」，正文所有辅助小表包括：6 引擎优缺点对比表、4 项本地工程避坑表、四级模型参数阶梯表、评测指标速查表、场景 C 24 局 `V2` 全量路径频率表。)*

---

## 4. 逐章内容大纲（重点落实五大核心论述点）

### 前置部分（单栏，3 页）
- **封面（无页码）**：南京大学《机器学习：数学理论与应用》期末实验报告、正式标题、作者信息占位（通过 `author_local.tex` 条件注入）、日期。
- **前言与摘要（第 I 页）**：中文摘要（~300 字）+ 5 个关键词 + 前言（课题动机、为什么私有邮件不能上云、从 `ivf_pq` 失效与 `qwen2.5-coder` 卡壳到最终定稿的实证演进导引）。
- **目录（第 II 页）**：`\tableofcontents` 自动目录。

### 正文部分（双栏，10 页）
- **第 1 章 引言与问题定义（0.7 页）**
  - 私有邮件检索在精度、内存、建库耗时与数据隐私间的四重冲突；
  - 四大研究问题（RQ1 内生维度与算法选型、RQ2 防作弊隔离评测、RQ3 推理容量与闭环增益边界、RQ4 自由写码 vs 结构化路由）；
  - 本文三项核心贡献。
- **第 2 章 向量几何诊断与六类检索引擎原理分析（2.1 页）** *(重点落实要求 1 & 2)*
  - **2.1 文本嵌入与 PCA 内生维度诊断**：`BAAI/bge-small-en-v1.5`（384 维 FP16 + L2 单位归一化）、单位球面 $\|x - y\|_2^2 = 2 - 2\langle x, y\rangle$ 等价性；PCA 累计解释方差曲线（`enron_30k_pca_cumvar.png`：`Top-16=33.6%`, `Top-64=60.7%`, `90%` 需 `211/217` 维），揭示文本语义向量分布分散、低维降维失效。
  - **2.2 六类检索引擎原理与优缺点对比**（TikZ 原理图 + 6 引擎复杂度/内存/核心超参/优缺点/适用场景全景表）：`Exact (IndexFlatL2)`、`HNSW (IndexHNSWFlat)`、`IVF-Flat`、`IVF-PQ`、`IVF-SQ8`、`BM25 Hybrid + RRF`（通道 2 专项）。
  - **2.3 机制推导：为何增补 `IVF-SQ8`？**：由 PCA `217` 维高内生维解释原有 `IVF-PQ`（`m≤96`）子空间过度压缩导致量化误差剧增、`Recall@10` 全线低于 `0.85`；强行调至 `m=128` 虽触及 `0.8525`，但码本与查询查找表开销使在线工作集反涨至 `82.76 MB`（超 `70 MB` 红线）；对比 `IVF-SQ8` 逐维 8-bit 标量量化（磁盘 `11.41 MB` > PQ `4.45 MB`，在线峰值工作集仅 `64.87±0.06 MB`、比 PQ 低 `17.2 MB` 且 Recall 达 `0.859–0.985`），引出**磁盘体积与在线内存反转**与 Stage A/B 双阶段内存倒挂实证（`enron_30k_pq_vs_sq8_sweep.png`）。
- **第 3 章 闭环检索 Agent 系统开发思路与架构（1.7 页）**
  - **3.1 闭环状态机与演进思路**（TikZ 架构图）：`Profile → Route → CodeGen → Verify → Diagnose/Retry`（最多 5 轮，零原文上云）；
  - **3.2 `1D` 无状态 4 区块滚动账本**：固定控长 ~1.5–2.5k tokens + 未解析散文 ≤400 字符硬截断 + `FORMAT_GUARD`；
  - **3.3 `metric-only` 防泄底反馈与 `AIDE best-so-far`**：只回传失败桶与数值差、严禁推荐引擎名、连续同策略防死锁、首次 `SUCCESS` 提前终止与历史最优锁盘；
  - **3.4 双模式 CodeGen 与严格 AST 白名单**：`free` 自由写码 vs `template`（Pydantic `StrictInt`）解耦；AST 仅放行 8 个白名单库，严禁文件 I/O 与一切 `__` 双下划线逃逸。
- **第 4 章 实验基准、模型阶梯选型与 Agent 评测体系（2.0 页）** *(重点落实要求 3、4、5)*
  - **4.1 冻结基准与三场景阈值校准**：Enron `517,401 → 238,406` 流式去重、`enron_3k`/`enron_30k` 与 500 Holdout、通道 1（200 语义）/ 通道 2（30 关键词与过滤）分离；`fig1_pareto_frontiers.pdf` 展示场景 A `≤0.10 s`、B `≥0.92`、C `≤70.0 MB`（>7σ 隔离带：`66.11` vs `74.32 MB`）；声明 Phase 1 默认线程与 Phase 3 `omp_threads=8` 拆列及 `seed=42/43/44` 在 LLM 试验中实为 `trial_id`。
  - **4.2 本地模型演进：为何舍弃 `qwen2.5-coder`、选择 `qwen3`？**：预实验非推理对照（`qwen2.5-coder:3b/7b` `reasoning_tokens=0`，陷入 `ivf_pq` 局部调参惯性未切 `ivf_sq8`，同卡换 `qwen3:4b/8b` 后均自主发现 `ivf_sq8`）；诚实披露“严禁散文契约没收草稿纸 + 代际基座差异”两大混杂边界；附 **4 项本地推理系统工程避坑小表**（Ollama 静默忽略 `num_ctx`、贪心 `T=0.0` 复读死循环、跨 Provider `reasoning_tokens_source` 对齐、Block 3 ≤400 字符截断）。
  - **4.3 四级模型选型与公开参数阶梯**：四级全公开参数表（`qwen3:4b` `4.0B` → `qwen3:8b` `8.2B` → `deepseek-flash` `~552B/16B` → `kimi-k3.1-pro` `~2.8T/104B` 仅补场景 C 24 格避免 A/B 饱和冗余），阐明本地 Scaling、端云推理对比与 `free/template` 架构解耦三视角。
  - **4.4 Agent 评测方法与全部指标定义**（TikZ 判定瀑布图 + 指标速查表）：Stage A/B 双阶段独立子进程 `peak_wset`、父进程独立打分 GT 隔离、Query 重排防缓存、`INFRA_ERROR`/`CONFIG_ERROR` 剔除能力分母；逐项释义 `Recall@10`（ANN 相对 Exact 口径）、`serving_peak_wset_mb`、`effective_qps`、`FeasibleQPS`、4 类互斥失败桶严格优先级、`Round1Pass@1` / `SuccessBestSoFar` / `pass@3` / `pass^3` + Wilson 95% CI、`RegressionRate`、闭环净增益 $\Delta = V2 - V1\text{-resample}\times 5$、`reasoning_tokens_source` 与三类非 LLM 基线（`V_const`/`V_rand5`/事后专家上界 `V_rule`）。
- **第 5 章 实验结果、案例测试过程与机理分析（2.5 页）**
  - **5.1 双通道双向互补验证**（`Table 1` 精简版）：30 条短词/编号/过滤题 `bm25_hybrid 30/30`（`0` 违规）完胜 `exact 9/30`（30k 编号 `0/10`），延迟严格引冻结值 `0.2400/3.2750` 与 `0.7870/36.6290 ms/q`；反向 200 条长语义题 `bm25_hybrid` 3k 仅 `0.4440`（`9.5 s`）、30k 耗时 `124.7 s`。
  - **5.2 主矩阵消融（`MAIN_ALL = 216`）与 Token 经济学**（`fig2`、`Table 2` 透视版、`fig3`）：严格隔离 `MAIN_ALL (216)` 与 `FRONTIER_C (24)`（绝不造混合 240 行总分）；展示 A/B 饱和与 C 区分度、`V_rule` 上界定位、`best-so-far` 将 `V1_rs5` `22.2%–50.0%` 的回退率清零、`free` vs `template` 错误转移现象。
  - **5.3 场景 C 四级阶梯、`s43` 逐轮案例测试过程与全量 24 局审计**（`fig4`、`Table 3` + 24 局频率小表）：
    - 净增益 `-4/6 → +1/6 → +2/6 → +4/6`，**严禁宣称单调 Scaling Law**（显式披露跨厂/跨采样规范/`deepseek-flash` 组内 `T=0.0 vs 0.7`/宽 Wilson CI）；
    - 拆解 `Fig 4b` 统一按 `s43` 抽样的 4 条单局案例测试过程 + 备选反例 `kimi s44`（`3/5` 轮截断 Overthinking 翻车）；
    - 紧跟 `WRITING_NOTES.md §8.1` 全量 24 局 `V2` 频率统计表（反 cherry-picking，严禁暗示 `4B` 全死磕 `SQ8` 或 `8B` 全跑满 5 轮）。
  - **5.4 端云延迟的物理归因（显存带宽瓶颈）**：`qwen3:4b ~64 tok/s`、`8b ~42 tok/s` vs 云端 `~207 tok/s`，以 $\text{tok/s} \propto \text{BW}/(\text{Weight}+\text{KV})$ 剖析 RTX 4060 Laptop `256 GB/s` 移动卡带宽上限与高带宽升级/思考预算双提速路径。
- **第 6 章 局限性、结论与展望（0.6 页）+ 参考文献（0.4 页，10–12 篇）**
  - 5 条有效性威胁集中披露（语义查询构造与 ANN 口径、`n=3` 统计功效与 `trial_id`、线程与硬件绑定、跨厂解码规范、离线调优 vs 在线检索定位）；
  - 3 条可落地结论与展望；10–12 篇经典与前沿参考文献。

### 附录部分（2 页，页码 `11–12`）
- **附录 A：核心算法与安全隔离精选代码（~1.2 页）**：精选 4 段真实源码片段（`src/sandbox_ast.py` AST 白名单、`src/bridge_worker.py` Stage B 无 `gt_path` 隔离、`src/agent_loop.py` `best-so-far` 闭环核心、`src/engines/bm25_hybrid.py` RRF 融合），直接满足课程报告代码审阅需求。
- **附录 B：一键复现指南与补充明细索引（~0.8 页）**：仓库目录树、Ollama `12288` 环境要点、4 条一键复现 CLI 命令及 `outputs/reports/supplementary/` 4 份明细 CSV 索引。

---

## 5. 文数一致与审核硬红线（T4.1 & T4.2 Gate 3）
1. 所有数字严格溯源至 `outputs/reports/{table1_channel2_bm25,table2_ablation_and_economics,table2_failure_buckets,table3_scenario_c_frontier}.md`、`outputs/baselines/`、`outputs/runs/` 与 `WRITING_NOTES.md`（存在历史旧值差异时一律以 `outputs/reports/` 冻结表为准）。
2. `T4.1` 完稿并本地 `xelatex` 编译出双版本 PDF 后，必须通过 **`T4.2`（`dsh` DeepSeek Pro 文数一致盲审）** + **双视觉 PDF 版面审（`qwen3.8-flash` + `agy` Claude Sonnet 5.5）**，再进入 `T4.3` 打包与全仓敏感词扫描（`0 HITS`）。
