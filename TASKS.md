# TASKS.md — 机器学习理论期末报告（任务 4.1）进度与任务看板

> 唯一进度源。每完成一个任务立刻勾选并补充实测数字与产出路径。
> **当前阶段**：`Phase 0 已通关 → 待启动 Phase 1` ｜ **最新 Git Tag**：`v0-smoke` ｜ **终极止损检查点**：`2027-01-04` ｜ **最终截止**：`2027-01-12`

---

## Phase 0：探测、冒烟与契约冻结（Day 1：2026-12-27）

- [x] **T0.1 实验硬件体检与数据目录隔离** — 已验证 GPU 实验机硬件就绪（i9-13900HX + 15.8 GB RAM + RTX 4060 8 GB + CUDA 13.0）；大体积数据与缓存统一隔离在 `.local_data/`（已加入 `.gitignore`）。
- [x] **T0.2 实验机依赖安装与功能验证** — Python 3.12 环境已装齐并验收 `faiss-cpu 1.16.1`、`rank-bm25 0.2.2`、`sentence-transformers 6.3.0`、`openai 3.76.1`、`python-dotenv 1.2.5`、`datasets 5.2.0`、`umap-learn 0.6.1`（原有 `torch 2.10.0+cu130` CUDA 完好；使用 `faiss.IndexHNSWFlat` 规避本地 C++ 编译需求）。
- [x] **T0.3 加大版 5 引擎机能冒烟测试** — 拉取缓存 `BAAI/bge-small-en-v1.5`；实测 RTX 4060 FP16 向量化 `748–757 封/秒`（3k≈4s, 30k≈40s, 50k≈66s，峰值显存 `373.7 MB`）；实测 10k/30k 全部 5 引擎并提前排掉 3 坑（离线建库与在线服务内存分测、HNSW 走归一化 L2、BM25 与纯向量真值拆分）。
- [x] **T0.4 落盘 `SPEC.md` v0.1、`TASKS.md`、`.gitignore` 与仓库初始化** — 已完成脱敏并建好私有远程仓库。
- [x] **T0.5 Gate 1 独立审查与拍板** — 独立盲审判定 `PASS WITH REVISIONS`（抓出 1 Blocker + 3 Major + 6 Minor）；已全量修订升级至 `SPEC.md` v0.2（改为严格 AST Import 白名单 + 场景 A 增设 `build_time_s <= 0.10s` + 拆清 BM25 独立评测通道 + 写死 Query 构造与指标公式 + 锁定 `serving_peak_wset_mb` 主门控），提交并打 Tag `v0-smoke`。

---

## Phase 1：固定基准数据与 5 引擎底盘（Day 2–4：12/28–12/30）

- [ ] **T1.1 下载清洗 Enron 子集并冻结基准快照**（`scripts/prepare_data.py`）
  - 产出：`.local_data/benchmarks/{3k, 30k}/`（清洗邮件、FP16 归一化 384 维向量、200 条 Holdout 语义 Query + Exact L2 真值、30 条关键词/元数据 Query）+ 只读清单 SHA256。
- [ ] **T1.2 并行编写确定性数据体检器与 5 个检索引擎**
  - 模块 A：`src/profiler.py`
  - 模块 B：`src/engines/{base.py, exact.py, bm25_hybrid.py, hnsw.py, ivf_flat.py, ivf_pq.py, __init__.py}`
- [ ] **T1.3 编写双阶段独立子进程评测器与单元测试**（`src/evaluator.py` + `tests/test_engines_and_eval.py`）
  - 验收：GPU 实验机跑 `pytest tests/` 全绿，实证 `IVF-PQ` 在线服务内存显著低于 `HNSW`。
- [ ] **T1.4 跑 5 引擎基准帕累托前沿并校准 `SPEC.md` v1.0**（`scripts/run_baselines.py`）
  - 产出：`outputs/baselines/pareto_3k.json`、`pareto_30k.json` 与帕累托初图；将实测校准后的场景 C `M_limit` 回写进 `SPEC.md` v1.0；打 Tag **`v1-engines`**（**锁死任务 1.1 终极止损底牌**）。

---

## Phase 2：自主 Agent 状态机与图文报告器（Day 5–7：12/31–01/02）

- [ ] **T2.1 配置 Agent 大脑接入（`.env` / 本地 Ollama 7B）** — 配置云端 API 凭据或本地 Ollama `qwen2.5-coder:7b`，跑通连通性冒烟。
- [ ] **T2.2 实现 `src/agent_loop.py`（V0/V1/V2 + 沙箱 + free/template 双模式）与 `scripts/run_agent.py`**
  - 验收：4 类互斥失败桶逻辑单测通过；支持 CLI 一键跑通完整流程。
- [ ] **T2.3 实现 `src/reporter.py`** — 自动生成 Top-K 命中表、时间线/PCA 散点图与汇总 3 图 2 表脚本。
- [ ] **T2.4 Gate 2 独立审查 + 3 场景单条 V2 验收** — 独立审计 `src/evaluator.py` 与 `src/agent_loop.py` 沙箱逻辑；场景 A/B/C 各跑通 1 条 V2 链路并产出可读报告；打 Tag **`v2-agent`**。

---

## Phase 3：受控全矩阵实验与数据冻结（Day 8–10：01/03–01/05）

- [ ] **T3.1 单轮试跑核对 Token 成本与日志格式**（`scripts/run_experiments.py --pilot`）
- [ ] **T3.2 运行完整受控矩阵（3 场景 × V0/V1/V2 × 双模型 × 3 次重复）**
  - **2027-01-04 硬止损检查点**：检查 V2 稳定性与失败桶分布，决定是否启用一级降级（`template` 对照）或切任务 1.1。
- [ ] **T3.3 导出全部 300 DPI 核心 3 图 2 表并冻结数据** — 挑出场景 C「专家 vs Agent 轨迹对照」样本；打 Tag **`v3-exp-frozen`**。

---

## Phase 4：报告撰写、文数审计与打包提交（Day 11–16：01/06–01/12）

- [ ] **T4.1 撰写 6–8 页中文期末报告**（`report/`，XeLaTeX PDF 或 Word）
- [ ] **T4.2 Gate 3 独立文数一致性审计** — 逐条对照报告正文数字与 `outputs/` 原始 JSON，清零偏差。
- [ ] **T4.3 整理一键复现入口与 `README.md` 并打包提交** — 确认无 `.env` / `.local_data/` 残留，2027-01-12 前提交完成。
