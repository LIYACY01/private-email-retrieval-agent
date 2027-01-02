# SUPPLEMENTARY_TASKS.md — 期末报告“满配版”补充实验与理论加固任务书

> **定位**：基于终稿盲审排查出的 **5 项理论/统计/题单闭合瑕疵**，在不破坏既有冻结基线（`v3-exp-frozen`：216 格主矩阵 + 24 格场景 C 旗舰切片 + 114 项单元测试）的前提下，通过**独立隔离补充实验 + 严密统计检验 + 终端业务图文交付补齐**，将报告打磨至《机器学习理论》课程顶配水准。
> **当前时间裕度**：距 `2027-01-12` 截止尚有约 10 天；全套补充实验总计约 **12.2–13.7 小时机器运行时间**（其中约 8.2–9.3 小时为本地 RTX 4060 免费自动挂机，分 `8B` / `4B` 两段跑；`deepseek-flash` 云端增量 `< ¥2 元` 已完成；`kimi-k3.1-pro` 定向补跑 **`V1_resample5 + V2` 共 28 格**预计约 **`3.2 h` / `~$11.1`**，分两批避开 OpenCode Go `5h $12` 滚动窗口限流；`kimi` `V0/V1` 维持 `n=6`）。
> **推进方式**：每次新开对话只需复制对应任务底部的**「新对话一键启动提示词」**（完成 `TS.0` 挂入 `TASKS.md` 后，也可直接输入 `继续` 或 `继续 TS.x`），每完成一个 Task 必须停下等待验收，严禁跨任务越权连跑。

---

## 0. 全局隔离与防退化硬红线（必守）

1. **既有冻结数据只读保护**：严禁修改、覆盖或删除 `outputs/runs/exp_v1/`（216 格）、`outputs/runs/exp_v1_frontier_scenC/`（24 格）、`outputs/baselines/pareto_3k.json`、`outputs/baselines/pareto_30k.json` 与 `outputs/baselines/non_llm_baselines.json`。
2. **补充产物独立目录落盘**：
   - 机理与敏感性基准 JSON：`outputs/baselines/supp_*.json`
   - 同温控参切片（`deepseek-flash`, `T=0.6`）：`outputs/runs/exp_v1_supp_ds_t06_scenC/`
   - 场景 C 扩样本切片（主矩阵三档 `qwen3:4b` / `qwen3:8b` / `deepseek-flash` 全对称追加 `seeds 45..51`，共 168 格，与既有 `42..44` 72 格凑齐 `10` 次重复 = 每臂 `n=20`）：`outputs/runs/exp_v1_supp_scenC_ext/`
   - 旗舰上限核心对决扩样本切片（`kimi-k3.1-pro` 场景 C 追加 `V1_resample5 + V2` `seeds 45..51` 共 28 格，与 `exp_v1_frontier_scenC/` 中 12 格凑齐 `n=20/arm`；`V0/V1` 保持 `n=6`）：`outputs/runs/exp_v1_supp_frontier_scenC_ext/`
   - 补充与单查询演示图表：`outputs/figures/report/fig_supp_*.{png,pdf}`、`outputs/figures/report/fig_demo_*.{png,pdf}`、`outputs/reports/table_supp_*.{md,csv}`、`outputs/reports/demo_*.md`
3. **向后兼容与单测全绿**：对 `scripts/run_experiments.py` 或 `src/reporter.py` 的任何扩展必须保持默认参数行为与既有 `114 passed` 单元测试 100% 兼容，新增逻辑须补齐对应 `pytest` 单测。
4. **硬件口径唯一性与诚实汇报**：所有向量化、FAISS 子进程内存/吞吐评测与本地 Ollama 推理必须在**同一台 GPU 实验主机**（i9-13900HX + 15.8 GB RAM + RTX 4060 Laptop 8 GB）上执行；扩充至 `n=20/arm` 后**无论双侧精确检验 `p` 值是否 `< 0.05`，必须如实汇报全部种子结果，严禁挑种子或删改轨迹**。
5. **脱敏红线**：所有入库文件严禁出现主机名、用户名、内网/组网 IP、SSH 别名、本机盘符绝对路径、API 密钥或课程网盘提交链接；每次提交前必跑正则脱敏扫描确认 `0 HITS`。

---

## 1. 任务总览与审稿硬伤映射表

| 任务号 | 任务名称 | 解决的盲审问题 | 预计耗时 & 成本 | 验收与复核方式 |
| :--- | :--- | :--- | :--- | :--- |
| **`TS.0`** | `T4.2` 基线存档与 `SPEC.md` v1.0.6 / `TASKS.md` 契约增补 | 前置防回滚保护 + 锁死补充实验口径 | ~5 min｜0 Token | Git 状态核验 + 脱敏扫描 `0 HITS` |
| **`TS.1`** | **实验 E2**：C++ 内存反转临界曲线（`N=10k→200k`）、预计算表开关实证与 `omp=8` 门控敏感性审计 | **瑕疵 #1**（子码本归因纠偏 + $N^* \approx 10^5$ 尺度边界）+ **瑕疵 #4 前半**（Gate 4 跨线程口径核验） | ~15–20 min｜0 Token | 独立子进程 `peak_wset` 5× 复测 + 离线 240 局重判核对 |
| **`TS.2`** | **实验 E1 + E4(云端)**：调度器 `--temperature` 透传 + `deepseek-flash` 场景 C 同温切片（`T=0.6`）与基线扩充至 `n=20` | **瑕疵 #3**（消除端云 `T=0.6` vs `T=0.0` 温度混杂）+ **瑕疵 #2 云端侧** | ~35–45 min｜~¥1.5–2 | 2 格冒烟 → `--check-status` 零 `INFRA/CONFIG_ERROR` + `pytest` |
| **`TS.3`** | **实验 E4(本地 8B)**：场景 C 本地 `qwen3:8b` 追加 `seeds 45..51` 扩充至每臂 `n=20`（56 格） | **瑕疵 #2 核心**（解决 `8B` `n=6` 统计功效不足，冲刺精确检验显著性） | ~4.3–5.0 h 挂机｜¥0 | Ollama `100% GPU` & `ctx=12288` 探活 + `56/56` 零报错落盘 |
| **`TS.3b`** | **实验 E4(本地 4B)**：场景 C 本地 `qwen3:4b` 追加 `seeds 45..51` 扩充至每臂 `n=20`（56 格） | **瑕疵 #2 对称性补齐**（消除主矩阵样本量不对称，正式检验 4B `V2 vs V1_rs5` 负增益反转） | ~3.9–4.3 h 挂机｜¥0 | Ollama `100% GPU` & `ctx=12288` 探活 + 目录 `168/168` 零报错落盘 |
| **`TS.3c`** | **实验 E5(旗舰 `kimi`)**：场景 C `kimi-k3.1-pro` 仅补 **`V1_resample5 + V2`** 追加 `seeds 45..51`（**28 格**，分 2 批避开 `5h $12` 限流） | **旗舰上限闭环检验**（把 `kimi` `V2 vs V1_rs5` 从 `n=6` 升至 `n=20/arm`；暂不补 `V0/V1`） | ~3.2 h（2 窗）｜`~$11.1` OpenCode Go | `--dry-run` → 分批 `--resume` → `28/28` 零报错 + 脱敏 `0 HITS` |
| **`TS.4`** | **实验 E3 + 统计汇总**：单任务端到端“图文检索结果”交付实例 + `n=20` Fisher 精确检验报表与补充图导出 | **瑕疵 #5**（补齐题单任务 4.1 终端业务图文输出与一键 CLI）+ 固化统计证据 | ~25 min｜0 Token | `pytest` 全绿 + **Gate 2b-supp**（DeepSeek Pro 盲审统计与 Fisher 检验代码） |
| **`TS.5`** | 终稿 `report/main.tex` 五处硬伤全量闭环修订 + 四道 Gate 3 独立盲审复验 | **瑕疵 #1–#5 全量闭环**（含 `V0/V1` 契约定义、静态画像零单轮增益剖析、Poisson-Binomial 说明） | ~45 min｜微量审稿额度 | **Gate 3**（DeepSeek Pro 文数盲审 + 去 AI 味体检 + 双视觉 PDF 版面终审） |
| **`TS.6`** | 衔接 `T4.3`：更新 `README.md`、一键复现终验、全仓脱敏扫描与最终打包 | 交付收口（`v4-final-submission`） | ~20 min｜0 Token | `pytest` 全绿 + 脱敏扫描 `0 HITS` + 提交包清单核验 |

---

## 2. 分步执行细则（按顺序逐项推进）

### [x] `TS.0`：`T4.2` 基线存档与 `SPEC.md` v1.0.6 / `TASKS.md` 契约增补

- **目标**：先把当前工作区已完成但未提交的 `T4.1/T4.2` 15 页 `v1` 报告成果安全存档进 Git（作为随时可回退的保底版本），再按“契约先行”原则把补充实验口径写入 `SPEC.md` 与 `TASKS.md`。
- **具体步骤**：
  1. 运行 `git status -s` 与全仓正则脱敏扫描，确认当前未提交的 `TASKS.md`、`report/main.tex`、`report/main.pdf` 均 `0 HITS` 且 `outputs/` 无意外改动，提交一次保底 Commit（例如 `docs(report): checkpoint T4.2 15-page v1 baseline after Gate 3 review`）。
  2. 编辑 `SPEC.md` 升级至 `v1.0.6`，新增 **第 5.3 节《补充受控实验与机理核验契约（v1.0.6 隔离增补）》**，明确写死：
     - `E1`（`deepseek-flash` 场景 C `V2` 同温 `temperature=0.6, top_p=0.95` 对照，`seeds 42..51` 共 20 格，落盘 `outputs/runs/exp_v1_supp_ds_t06_scenC/`）；
     - `E2`（`enron_30k` `IndexIVFPQ.use_precomputed_table` 开关实测 + `N ∈ {10k, 30k, 60k, 100k, 150k, 200k}` 的 `IVF-PQ(m=128)` vs `IVF-SQ8` Stage B 峰值内存交叉曲线 + `omp_threads=8` 同口径网格参考吞吐 $Q_{\text{ref}}^{\text{omp8}}$ 与既有 240 局离线门控敏感性复算）；
     - `E3`（单查询端到端 CLI 业务交付样例：脱敏 Top-10 命中表 + 月度时间线分布图 + 2D PCA 检索命中散点图）；
     - `E4`（场景 C 主矩阵全对称统计功效增强：对 `qwen3:4b`、`qwen3:8b` 与 `deepseek-flash` 三档主矩阵模型的 `{V0, V1, V1_resample5, V2}` × `{free, template}` 各追加独立重复编号 `seeds 45..51` 共 56 格，合计 **168 格**落盘 `outputs/runs/exp_v1_supp_scenC_ext/`，与既有 `exp_v1` 中场景 C 的 `seeds 42..44` 72 格合并构成每臂 `n = 20` 样本；`kimi-k3.1-pro` 暂维持 `n=6` 独立前沿上限锚点，是否扩充待后续另议；统一汇报双侧 Fisher 精确检验 `p` 值、同编号配对符号检验 `p` 值及分层/合并 Wilson 95% CI）。
  3. 编辑 `TASKS.md`，在 `T4.2` 与 `T4.3` 之间正式登记 `TS.1`、`TS.2`、`TS.3`、`TS.3b`、`TS.4`、`TS.5` 任务项（指向本文件细则），使后续新窗口输入 `继续` 即可自动定位。
- **验收标准**：Git 历史已保存 `T4.2` 保底提交；`SPEC.md` v1.0.6 与 `TASKS.md` 更新清晰且脱敏扫描 `0 HITS`。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.0`（`T4.2` 保底存档与 `SPEC.md` v1.0.6 / `TASKS.md` 契约增补）**，绝不提前跑实验。完成后汇报 Git 状态与修改摘要，停下等我验收。

---

### [x] `TS.1`（实验 E2）：C++ 内存反转临界曲线（`N=10k→200k`）、预计算表开关实证与 `omp=8` 门控敏感性审计

- **目标**：用纯确定性实测数据（零 LLM 开销）彻底焊死审稿意见 **#1** 与 **#4 前半部分**。
- **涉及文件**：
  - 新增脚本：`scripts/run_supp_mechanics.py`
  - 新增单测：`tests/test_supp_mechanics.py`
  - 产出数据与图表：`outputs/baselines/supp_memory_crossover.json`、`outputs/baselines/supp_omp8_gate_sensitivity.json`、`outputs/figures/report/fig_supp_memory_crossover.{png,pdf}`
- **具体步骤**：
  1. **实验 1A（C++ 残差预计算表实锤）**：在 GPU 实验主机上针对冻结 `enron_30k`，用独立 Stage B 子进程（复用 `src/evaluator.py` 相同 `psutil` `peak_wset` 口径与 `omp_threads=8`，每组 5 次独立子进程取均值±标准差）对比：
     - `IVF-PQ(nlist=128, m=128, nbits=8, nprobe=64)` + `use_precomputed_table = 1`（默认，预期 ~82.8 MB）；
     - 同一索引加载后在 Stage B 设 `use_precomputed_table = 0` 并触发重分配/不预计算表后的在线峰值工作集与 QPS 变化（注：FAISS 序列化文件本身不存 `precomputed_table`，它是在 `read_index` / `reset` / `precompute_table()` 时于 C++ 堆上按 $4\,\text{nlist}\cdot m\cdot 2^{\text{nbits}}$ 字节动态构建的；可在构建保存前或加载时对比 `use_precomputed_table = 0` vs `1`）；
     - `IVF-PQ(nlist=64, m=128, nbits=8, nprobe=64)`（8 MiB 表）与 `IVF-SQ8(nlist=128, nprobe=16)`（0 码本表，~64.9 MB）。
  2. **实验 1B（`N = 10k → 200k` 内存反转临界曲线）**：
     - 优先复用 GPU 实验主机 `.local_data/` 中的原始 Enron 归档（清洗后共 `238,406` 封有效邮件），按与 `scripts/prepare_data.py` 完全相同的清洗去重、`seed=42` 排除 500 封 Holdout 后的确定性顺序，用 `BAAI/bge-small-en-v1.5`（FP16 + L2 单位归一化）编码前 `200,000` 封缓存于 `.local_data/benchmarks/supp_enron_200k/vectors.npy`（30k 耗时 54s，200k 预计 ~5.5 分钟；严禁进 Git / 严禁同步大文件）；
     - 在 `N ∈ {10000, 30000, 60000, 100000, 150000, 200000}` 六个规模点上，用独立 Stage A / Stage B 子进程实测 `IVF-SQ8(nlist=128, nprobe=16)` 与 `IVF-PQ(nlist=128, m=128, nbits=8, nprobe=64)` 的 `index_disk_mb` 与 `serving_peak_wset_mb`（每点 3 次独立 Stage B 取均值±标准差），绘出理论线性预测线与实测交叉点 $N^*$（预期在 $N \approx 8\times 10^4 \sim 1.2\times 10^5$ 处发生交叉反转），按 A4 双栏规范（Okabe-Ito 配色、Type 42 字体、300 DPI PNG + 矢量 PDF）导出 `fig_supp_memory_crossover.{png,pdf}`。
  3. **实验 1C（`omp_threads=8` 同口径网格参考吞吐与 240 局敏感性审计）**：
     - 在 GPU 实验主机固定 `omp_threads=8` 下，对场景 A/B/C 在 Phase 1 帕累托可行集上的最优配置各跑 5 次独立 Stage B 复测，得到同线程口径参考吞吐 $Q_{\text{ref}}^{\text{omp8}}$；
     - 离线扫描已冻结的 `exp_v1`（216 格）与 `exp_v1_frontier_scenC`（24 格）全部轨迹 JSON：统计若将第 4 道门控阈值由 $0.5 \times Q_{\text{ref}}^{\text{Ph1}}$ 替换为 $0.5 \times Q_{\text{ref}}^{\text{omp8}}$（以及替换为 Phase 3 全局最高实测可行 QPS 的 50%），各模型各模式的最终 `best-so-far` 达标计数发生哪些具体变化（同时如实注明 `V2` 因在旧阈值下已触发 `early_stop`，离线重判属于保守下界审计）。
- **验收标准**：`pytest` 全绿；3 份产物非空且脱敏扫描 `0 HITS`；实测交叉点 $N^*$ 与理论复杂度推导完全自洽。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.1`（实验 E2：C++ 内存反转临界曲线、预计算表开关实证与 `omp=8` 门控敏感性审计）**。预计耗时超 2 分钟的远程 GPU 步骤启动前先报预计耗时，完成后汇报实测关键数字（开关表内存差、交叉点 $N^*$、240 局敏感性变化）并更新 `TASKS.md`，停下等我验收。

---

### [x] `TS.2`（实验 E1 + E4 云端部分）：调度器 `--temperature` 透传 + `deepseek-flash` 场景 C 同温切片与 `n=20` 扩充

- **目标**：消除端云 `T=0.6` vs `T=0.0` 控参双标质疑（瑕疵 **#3**），并率先完成场景 C 云端 `deepseek-flash` 的 `n=20/arm` 样本扩充（瑕疵 **#2** 云端侧）。
- **涉及文件**：
  - 轻量扩展：`scripts/run_experiments.py`（仅新增可选 `--temperature` 与 `--top-p` CLI 参数并透传给 `run_agent()`，默认值保持 `None` 以确保既有行为零变化）
  - 新增单测：`tests/test_run_experiments.py`（补充 `--temperature` / `--top-p` 透传与默认 `None` 回归单测）
  - 产出轨迹目录：
    1. `outputs/runs/exp_v1_supp_ds_t06_scenC/`（`deepseek-flash × C × V2 × {free, template} × seeds 42..51` + `--temperature 0.6 --top-p 0.95`，共 **20 格**）
    2. `outputs/runs/exp_v1_supp_scenC_ext/`（`deepseek-flash × C × {V0, V1, V1_resample5, V2(默认采样)} × {free, template} × seeds 45..51`，共 **56 格**）
- **具体步骤**：
  1. 修改 `scripts/run_experiments.py` 增补 `--temperature` 与 `--top-p` 可选参数，先跑 `pytest tests/test_run_experiments.py -v` 全绿。
  2. **小步冒烟（必做）**：在 GPU 实验主机先跑 2 格冒烟（`--models deepseek-flash --scenarios C --modes V2 --seeds 42 --temperature 0.6 --top-p 0.95 --out-dir .local_data/smoke_ds_t06`），核查落盘 JSON 中采样参数、`reasoning_tokens`（`api`）与截断情况无异常。
  3. **正式跑切片 1（同温 `T=0.6` 场景 C `V2`，20 格）**：输出至 `outputs/runs/exp_v1_supp_ds_t06_scenC/`（启用 `--resume`，预计 ~10–12 分钟）。其中 `s42..s44`（6 格）与 `exp_v1` 原 `T=0.0` 构成严格同编号控温对照，全部 `s42..s51`（20 格）构成 `n=20` 同温云端 `V2` 臂。
  4. **正式跑切片 2（默认采样场景 C 四模式扩充种子 `45..51`，56 格）**：输出至 `outputs/runs/exp_v1_supp_scenC_ext/`（启用 `--resume`，预计 ~25–30 分钟）。与 `exp_v1` 既有的 `s42..s44`（24 格）合并后，`deepseek-flash` 在场景 C 四种模式下均达到精确 `n=20/arm`（10 free + 10 template）。
  5. 对两个输出目录分别执行 `--check-status` 与脱敏正则扫描，确认 `20/20` 与 `56/56` 全部完成、`0 INFRA_ERROR`、`0 CONFIG_ERROR`、`0 HITS`。
- **验收标准**：`76/76` 新增云端轨迹零报错落盘；`exp_v1/` 原 216 个文件零改动；单测全绿。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.2`（调度器 `--temperature` 透传 + `deepseek-flash` 场景 C `T=0.6` 同温切片 20 格与基线扩充 56 格）**。务必先跑 2 格冒烟确认无误再放量，完成后汇报 `T=0.0 vs T=0.6` 胜率/截断率/Token 对比与 `n=20` 云端统计数字，更新 `TASKS.md` 并停下等我验收。

---

### [ ] `TS.3`（实验 E4 本地 8B 部分）：场景 C 本地 `qwen3:8b` 扩充 `seeds 45..51` 至每臂 `n=20`

- **目标**：补齐本地主力模型 `qwen3:8b` 在场景 C 下的 `seeds 45..51`（56 格），与既有 `exp_v1` 的 `seeds 42..44`（24 格）合成为完整的 `n=20/arm`（共 80 局本地 8B 场景 C 轨迹），解决审稿意见 **#2** 的核心端云统计功效瓶颈。
- **涉及目录**：
  - 写入同一扩充批次目录：`outputs/runs/exp_v1_supp_scenC_ext/`（文件名天然按模型区分 `C_<MODE>_<CODEGEN>_qwen3_8b_s<45..51>.json`，与 `TS.2` 的 `deepseek-flash` 56 格共存零冲突，完成后该目录累计 `112` 格）。
- **具体步骤**：
  1. 在 GPU 实验主机先执行 `--dry-run`：
     ```bash
     python scripts/run_experiments.py --models qwen3:8b --scenarios C \
       --modes V0 V1 V1_resample5 V2 --codegen-modes free template \
       --seeds 45 46 47 48 49 50 51 \
       --out-dir outputs/runs/exp_v1_supp_scenC_ext --resume --dry-run
     ```
     核验计划执行恰好 `56` 格。
  2. 正式启动运行（开启托管 Ollama 自动校验 `ctx>=12288`、`FlashAttention=1`、`q8_0` KV Cache、`100% GPU` 驻留及 Windows 防休眠；按 `exp_v1` 实测均速 `~106.7 s/轮` 估算总耗时约 **4.3–5.0 小时**，可挂机一次跑完，支持随时中断后 `--resume` 无损续跑）。
  3. 跑完后执行 `--check-status` 核验 `outputs/runs/exp_v1_supp_scenC_ext/` 下 `qwen3:8b` `56/56`（连同 `TS.2` 累计 `112/112`）全部 `completed`、`0 INFRA_ERROR`、`0 CONFIG_ERROR`，且 Ollama 服务已干净卸载显存停机；执行脱敏扫描确认 `0 HITS`。
- **验收标准**：`56/56` 本地 `qwen3:8b` 轨迹零报错落盘；GPU 驻留全程 100% 未掉 CPU；如实汇报合并 `s42..s51`（`n=20/arm`）后的初步胜率计数。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.3`（场景 C 本地 `qwen3:8b` 追加 `seeds 45..51` 共 56 格扩充至 `n=20/arm`）**。先跑 `--dry-run` 核验格子数再正式启动，完成后核验 `112/112` 状态与脱敏 `0 HITS`，汇报 `qwen3:8b` 在 `n=20/arm` 下的四模式胜率与截断率，更新 `TASKS.md` 并停下等我验收。

---

### [ ] `TS.3b`（实验 E4 本地 4B 部分）：场景 C 本地 `qwen3:4b` 扩充 `seeds 45..51` 至每臂 `n=20`

- **目标**：与 `TS.2`（`deepseek-flash`）、`TS.3`（`qwen3:8b`）完全对齐，补齐主矩阵下限模型 `qwen3:4b` 在场景 C 下的 `seeds 45..51`（56 格），使三档 `exp_v1` 主矩阵模型全部达成每臂 `n=20` 对称样本量，并正式检验 4B 的 `V2 vs V1_rs5` 负增益反转（原 `0/6` vs `4/6`，双侧 Fisher `p = 0.0606`）。
- **涉及目录**：
  - 写入同一扩充批次目录：`outputs/runs/exp_v1_supp_scenC_ext/`（文件名 `C_<MODE>_<CODEGEN>_qwen3_4b_s<45..51>.json`，与 `deepseek-flash` / `qwen3:8b` 共存零冲突，完成后该目录满配为 **`168` 格**）。
- **具体步骤**：
  1. 在 GPU 实验主机先执行 `--dry-run`（确认 `qwen3:8b` 已卸载停服，严禁双本地模型共驻 8 GB 显存）：
     ```bash
     python scripts/run_experiments.py --models qwen3:4b --scenarios C \
       --modes V0 V1 V1_resample5 V2 --codegen-modes free template \
       --seeds 45 46 47 48 49 50 51 \
       --out-dir outputs/runs/exp_v1_supp_scenC_ext --resume --dry-run
     ```
     核验计划执行恰好 `56` 格。
  2. 正式启动运行（开启托管 Ollama 自动校验 `ctx>=12288`、`FlashAttention=1`、`q8_0` KV Cache、`100% GPU` 驻留及 Windows 防休眠；按 `exp_v1` 实测均速 `~89.1 s/轮` 估算总耗时约 **3.9–4.3 小时**，支持中断后 `--resume` 无损续跑）。
  3. 跑完后执行 `--check-status` 核验 `outputs/runs/exp_v1_supp_scenC_ext/` 下 `qwen3:4b` `56/56`（三档主矩阵模型合计 **`168/168`**）全部 `completed`、`0 INFRA_ERROR`、`0 CONFIG_ERROR`，且 Ollama 已干净卸载停机；执行脱敏扫描确认 `0 HITS`。
- **验收标准**：`56/56` 本地 `qwen3:4b` 轨迹零报错落盘（目录满配 `168/168`）；GPU 驻留全程 100% 未掉 CPU；如实汇报合并 `s42..s51`（`n=20/arm`）后的四模式胜率、截断率及 `V2 vs V1_rs5` 计数。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.3b`（场景 C 本地 `qwen3:4b` 追加 `seeds 45..51` 共 56 格扩充至 `n=20/arm`）**。先跑 `--dry-run` 核验格子数并确认无残余 `qwen3:8b` 显存占用再正式启动，完成后核验目录满配 `168/168` 状态与脱敏 `0 HITS`，汇报 `qwen3:4b` 在 `n=20/arm` 下的四模式胜率与截断率，更新 `TASKS.md` 并停下等我验收。

---

### [ ] `TS.3c`（实验 E5 旗舰上限核心对决）：场景 C `kimi-k3.1-pro` 补跑 `V1_resample5 + V2`（`seeds 45..51`, 28 格）

- **目标**：针对已锁定的 2.8T 旗舰上限模型 `kimi-k3.1-pro`，**仅扩充核心闭环对决臂 `V1_resample5` 与 `V2`**（`seeds 45..51`，共 **28 格**），与冻结 `exp_v1_frontier_scenC/` 中既有 `s42..s44`（12 格）合成为精确 **`n=20/arm`**（10 `free` + 10 `template`），正式检验旗舰闭环净增益（原 `V2 4/6` vs `V1_rs5 0/6`）。`V0/V1` 因既有均为 `0/6`（信息增量极低）暂维持 `n=6` 独立参考，**暂不执行，留待用户自行按需启动**。
- **涉及目录（严禁写回冻结的 `exp_v1_frontier_scenC/`）**：
  - 独立新目录：`outputs/runs/exp_v1_supp_frontier_scenC_ext/`（满配 **`28`** 格：`V2` 14 格 + `V1_resample5` 14 格）。
- **额度与分批纪律（避开 OpenCode Go 滚动窗口限流）**：
  - OpenCode Go 对 `kimi-k3.1-pro` 设共享滚动限额：`5h $12` / `周 $30` / `月 $60`（按 `T3.2b` 实测 `~$5.56 / 24 格` 外推，并预留 `±15%–20%` 截断波动）。
  - 28 格合计估算 **`~$11.1`**（`~1.20M` tok，约占 `5h` 窗口 **`92%`**、周池 **`36.9%`**、月池 **`18.5%`**、总耗时 **`~3.2 h`**），贴近 `5h $12` 红线，**必须拆为两批执行（两批之间等待 5h 窗口重置）**：
    1. **批次 A（先跑 `V2` 14 格，`~0.65M` tok、`~$6.0`、`~50%` 5h 窗口、`~10.1%` 月池、预计 `~1.5 h`）**：
       ```bash
       python scripts/run_experiments.py --models kimi-k3.1-pro --scenarios C \
         --modes V2 --codegen-modes free template \
         --seeds 45 46 47 48 49 50 51 \
         --out-dir outputs/runs/exp_v1_supp_frontier_scenC_ext --resume
       ```
    2. **批次 B（待 5h 窗口重置后跑 `V1_resample5` 14 格，`~0.55M` tok、`~$5.0`、`~42%` 5h 窗口、`~8.4%` 月池、预计 `~1.7 h`）**：
       ```bash
       python scripts/run_experiments.py --models kimi-k3.1-pro --scenarios C \
         --modes V1_resample5 --codegen-modes free template \
         --seeds 45 46 47 48 49 50 51 \
         --out-dir outputs/runs/exp_v1_supp_frontier_scenC_ext --resume
       ```
- **具体步骤**：
  1. 执行两批前分别先跑 `--dry-run` 核验计划格数恰好为 **`14` 格**；并确认 `.env` 中 OpenCode Go 密钥可用且剩余 `5h` 额度 `>= 60%`（留足波动缓冲；建议后台文件重定向日志防止 SSH 断管）。
  2. 沿用 `provider="opencode"` 固定思考采样（自动省略 `temperature`/`top_p`、`max_tokens=12288`、`llm_timeout_s=240s`），零更改代码。
  3. 两批完成后执行 `--check-status` 核验 `outputs/runs/exp_v1_supp_frontier_scenC_ext/` 下满配 **`28/28` completed、`0 INFRA_ERROR`、`0 CONFIG_ERROR`**，确认 `exp_v1_frontier_scenC/` 仍为 `24` 格零改动、全量 `reasoning_tokens_sources=['api']`、脱敏扫描 **`0 HITS`**。
- **验收标准**：`28/28` 零报错落盘；如实汇报合并 `s42..s51` 后 `kimi-k3.1-pro` 的 `V1_resample5` 与 `V2` 分层/合并 `k/20`、截断率及实扣额度对照估算偏差。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.3c`（`kimi-k3.1-pro` 场景 C 核心对决 `V1_resample5 + V2` 追加 `seeds 45..51` 共 28 格；按 5h 窗口限制先跑批次 A `V2` 14 格，待我确认窗口额度重置后再跑批次 B `V1_resample5` 14 格）**。先 `--dry-run` 核验格数再执行，完成后核验目录状态、`exp_v1_frontier_scenC/` 零改动与脱敏 `0 HITS`，更新 `TASKS.md` 并停下等我验收。

---

### [ ] `TS.4`（实验 E3 + 统计检验汇总）：单任务端到端“图文检索结果”交付实例 + `n=20` 精确统计检验报表导出

- **目标**：补齐题单任务 4.1 要求的终端“输出图文检索结果（图片和表格）”展示实例与单任务一键 CLI（瑕疵 **#5**），并用无懈可击的精确非参数统计检验（双侧 Fisher 精确检验 + 配对符号检验）固化 `TS.2 + TS.3` 的全量数据（衔接 **Gate 2b-supp** 代码盲审）。
- **涉及文件**：
  - 新增/扩展脚本：
    1. `scripts/run_demo_query.py`（或为 `scripts/run_agent.py` 增加 `--query-index` + `--render-query-report-dir` 轻量选项）：串联“Agent 闭环选出最优可行索引（或复用一次真实单任务运行）→ 对指定邮件查询检索 Top-10 → 调用 `src/reporter.py` 已有的 `render_topk_table_markdown`（强制 `redact_pii=True, include_body_preview=False` 防隐私外泄）、`plot_timeline_distribution` 与 `plot_pca_scatter` 输出图文检索结果”；
    2. `scripts/export_supp_stats.py`（或在 `src/reporter.py` 中新增独立导出函数，**严禁改动默认 `python -m src.reporter --dpi 300` 产出的原 4 图 3 表文件名与主矩阵 216 格口径**）：合并 `exp_v1`（场景 C `s42..s44` 共 72 格）、`exp_v1_supp_scenC_ext`（`qwen3:4b`/`qwen3:8b`/`deepseek-flash` `s45..s51` 共 168 格）、`exp_v1_supp_ds_t06_scenC`（同温 `s42..s51` 共 20 格），以及（若 `TS.3c` 已完成）`exp_v1_frontier_scenC`（`V1_rs5 + V2` `s42..s44` 共 12 格）+ `exp_v1_supp_frontier_scenC_ext`（`s45..s51` 共 28 格）→ `kimi-k3.1-pro` 核心对决 `n=20/arm`（`kimi` `V0/V1` 始终保持 `n=6` 独立参考，绝不混入 `n=20` 分母），严格去重并校验无交叉污染，执行 `SPEC.md` v1.0.8 五项审校加固计算：
       - **分层主视图与合并汇总（解 P1-A）**：以 **`free` `k/10` 与 `template` `k/10` 分层指标**（各附分层 Wilson 95% CI 与分层双侧 Fisher `p` 值）为主视图，并列合并 `k/20`（固定分层 Poisson-Binomial 汇总）、`pass@1`、`pass@5`、`pass^3`；
       - **三级门控校准与同机态配置重放（解 P0）**：针对 Windows 11 混合架构（`8P+16E`）SSH Session-0 后台服务默认 E 核调度与 P 核簇的 `~4.6×` 吞吐阶跃（`Recall@10` 与 `serving_peak_wset_mb` 零变化），并列输出 **`G1`（`≥ 786.22 QPS` Phase 1 冻结门控）**、**`G2`（`≥ 542.78 QPS` 同机态 `omp=8` 50% 门控）** 与 **`G0`（纯 `Recall>=0.85 ∧ Mem<=70 MB` 硬件无关可行率）** 三级达标计数；对唯一 `G0` 可行配置在单一固定核心亲和度下做确定性子进程重放校准，**禁止跨 P/E 核批次直接横比原始 `FQPS`**；
       - **精确非参数检验主次层级（解 P1-C）**：以纯标准库 `math.comb` 超几何**双侧 Fisher 精确检验 `p` 值**为主检验（Primary Test），同 `trial_id` 配对精确二项符号检验 / McNemar 精确 `p` 值为辅助参考（Secondary Reference）；覆盖：`qwen3:8b V2` vs `deepseek-flash V0/V1/V1_rs5/V2@T0.0/V2@T0.6`，三档主矩阵模型各自的组内 `V2 vs V1_rs5`（拆列 `free` / `template` / 合并，含 `qwen3:4b` 负增益反转检验及 `V1_rs5 vs V1`），`deepseek-flash V2 T=0.6 vs T=0.0`，以及（若 `TS.3c` 已就绪）`kimi-k3.1-pro` 组内 `V2 vs V1_rs5`（`n=20 vs 20`）与 `kimi V2 vs deepseek-flash V2@{T0.0, T0.6}`；
       - **Equal-Call Token 经济学与双口径截断率（解 P1-C & P2）**：Token 统一并列 **`中位数 [min, max]`、均值**与**单位成功期望成本 `Tokens / Success`（$\sum \text{Tok}/N_{\text{succ}}$）**；截断统一并列**轮级截断率**与**局级受创率（`runs_with_>=1_trunc`）**；
  - 产出文件：
    - 业务图文实例：`outputs/reports/demo_single_query_topk.md` + `outputs/figures/report/fig_demo_query_results.{png,pdf}`（1×2 双子图：左为语料背景 vs Top-10 命中月度时间线分布，右为 2D PCA 语义投影散点图）
    - 补充统计图表：`outputs/reports/table_supp_scenC_n20.{md,csv}`、`outputs/reports/supp_statistical_tests.json`、`outputs/figures/report/fig_supp_scenC_n20.{png,pdf}`
  - 新增单测：`tests/test_supp_stats_and_demo.py`（重点单测双侧 Fisher 精确检验边界值与对称性、配对符号检验、`n=20` 批次合并无重计、Top-K 表 `redact_sender` 零明文邮箱/零正文泄露）。
- **跨模型盲审关卡（Gate 2b-supp，必做）**：
  - 按工作区 `dsh` 防卡死硬纪律（单行 Prompt 指向 `.local_data/dsh-tasks/` Brief 文件、禁内部子代理、禁重试失败 shell、180s 超时看门狗），调用 `dsh` DeepSeek Pro 独立盲审新增统计检验与汇总脚本，重点核查 Fisher 精确双侧求和定义（$\sum_{x: P(x) \le P(x_{\text{obs}}) + 10^{-12}} P(x)$）、分母隔离及配对逻辑无静默 Bug。
- **验收标准**：GPU 实验主机 `pytest tests -v` 全量通过；`Gate 2b-supp` 零 Major/Blocker 缺陷；全部新增报告/图表脱敏扫描 `0 HITS`。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.4`（单任务端到端“图文检索结果”交付实例 + 场景 C `n=20` 精确统计检验报表与图表导出 + `Gate 2b-supp` DeepSeek Pro 代码盲审）**。完成后汇报全部核心对比的精确 `k/20` 与双侧 Fisher `p` 值、单测通过数及盲审结论，更新 `TASKS.md` 并停下等我验收。

---

### [ ] `TS.5`：终稿 `report/main.tex` 五处硬伤全量闭环修订 + 四道 Gate 3 独立盲审复验

- **目标**：将 `TS.1–TS.4` 的全部实测证据与理论修正融回 `report/main.tex`，一次性消除盲审指出的全部 5 处逻辑/统计/题单瑕疵，并重过四道独立终审关卡产出零瑕疵双版本 PDF。
- **五处必改清单（逐条核销）**：
  1. **核销瑕疵 #1（第 2.3 节、摘要、结论 2）**：
     - 修正子码本复杂度归因：明确 PQ 子码本总体积为 $2^{\text{nbits}} d \cdot 4\text{ B} = 0.375\text{ MB}$（与 $m$ 无关），真正随 $m$ 膨胀的是残差 ADC 预计算表 $4\,\text{nlist}\cdot m\cdot 2^{\text{nbits}} = 16\text{ MiB}$ 与批查询距离缓冲；
     - 嵌入 `TS.1` 的 `use_precomputed_table` 开关实测数据与 `fig_supp_memory_crossover.pdf`（`N = 10k→200k` 交叉曲线），明确给出内存反转成立的语料规模边界 $N < N^* \approx 10^5$。
  2. **核销瑕疵 #2（摘要、第 4.4 节式 5、第 5.3 节、第 6.1 节）**：
     - 在第 4.4 节式 (5) 后明确区分单格同分布试验与跨场景/跨模式聚合格的固定分层 **Poisson-Binomial** 性质（层内方差和 $\le n\bar{p}(1-\bar{p})$，故合并 Wilson 区间作为保守方差上界参考），并将 `V1_rs5` 准确界定为**等轮次（Equal-Call, 5-attempt）无反馈重采样对照**，补充 **`Tokens / Success`（单位成功期望 Token 成本）** 与**轮级 + 局级双口径截断率**；
     - 在第 5.3 节与摘要/结论增补场景 C **`exp_v1` 三档模型全对称 `n=20/arm` 扩充对比结果，以 `free (n=10)` / `template (n=10)` 分层双侧 Fisher 精确检验为主视图**（提炼**「表征–反馈耦合效应」**：自由写码语法/截断噪声吞噬多轮调参红利，结构化模板剥离底层 API 噪声后释放显著闭环净增益；同时汇报 `qwen3:4b` 负增益反转、`qwen3:8b` 端云对比、`G1/G2/G0` 三级门控与混合架构 P/E 核会话吞吐校准；`kimi-k3.1-pro` 的 `V1_rs5/V2` 若已完成 `TS.3c` 则报 `n=20/arm`，其 `V0/V1` 始终注明维持 `n=6` 独立参考）：**严格按实测 `p` 值决定措辞**——凡 `p < 0.05` 的对比附上精确 `p` 值保留“显著提升 / 显著下降”，凡 `p >= 0.05` 的对比一律改用诚实的“无统计显著差异 / 点估计趋势（`p = ...`）”，彻底杜绝统计越界。
  3. **核销瑕疵 #3（表 4、第 5.3 节、摘要、结论 1）**：
     - 增补 `deepseek-flash` 场景 C `V2` 在同温 `T=0.6, top_p=0.95` 与原 `T=0.0` 的 `n=20 vs 20` 受控对照数据，**据实定性为“云端胜率对解码温度无统计显著敏感性（`11/20 vs 12/20, p=1.0000`；轮级截断 `28.1% vs 20.7%, p=0.2901`；均 Token `-17.0%`）”**，从而有力证伪“主实验受端云温度双标污染”的质疑，并解析 `T=0.6` 在 `free` 下跨族探索增多（`MEMORY_EXCEEDED` 上升）而在 `template` 下减少死磕（`8/10`）的失败桶迁移机理；同时对跨分词器及本地字符估算（`est` vs `api`）的 Token 对比使用“约省 XX%”并注明计量边界。
  4. **核销瑕疵 #4（第 4.1 / 4.3 / 4.4 节、表 2、第 5.2 节）**：
     - 在第 4.3 节正式定义 `V0`（无画像单轮）、`V1`（含 `DataProfile` 单轮）、`V1_rs5`（含画像无反馈 5 次独立重采样 `best-so-far`）、`V2`（含画像 + ≤5 轮纯指标反馈 + 首胜早停 + `best-so-far`）；并在第 5.2 节专门点明 **`V1` 相对 `V0` 无单轮正收益** 这一核心消融事实（证明静态数据体检无法单独打破大模型默认选 HNSW 的先验，必须与运行时反馈闭环耦合）；
     - 将表 2 中的 `Oracle` 在正文说明为“Phase 1 冻结网格参考吞吐 $Q_{\text{ref}}^{\text{Ph1}}$（代码字段沿用 `oracle`）”，并补入 `TS.1` 的 `omp=8` 同口径参考吞吐与 240 局离线门控敏感性核对结论。
  5. **核销瑕疵 #5（第 3.1 节、第 5 章案例展示、附录 B.2）**：
     - 在第 3.1 节交代图 4 模块 9 的终端交付契约（并明确自动闭环聚焦通道 1 向量索引寻优、通道 2 `bm25_hybrid` 作为带结构化过滤/编号查询的确定性分流能力）；
     - 在第 5 章（或附录）嵌入 `TS.4` 产出的单查询端到端交付实例（迷你脱敏 Top-K 邮件命中表 + `fig_demo_query_results.pdf` 时间线与 PCA 检索散点图），并在附录 B.2 增列单任务端到端一键 CLI 复现命令。
- **四道 Gate 3 终审硬门槛（全部通过方可收口）**：
  1. **`dsh` DeepSeek Pro 文数与公式一致性盲审**：逐项核对 `report/main.tex` 中全部新旧数字、比例、`p` 值、置信区间与 `outputs/` JSON/CSV 100% 一致（`0 BLOCKER, 0 MAJOR`）；
  2. **去 AI 味与主张前置脚本体检**：`latex-thesis-zh` `deai_check.py` 与 `check_claim_forward.py` 检查干净；
  3. **双视觉 PDF 版面隔离盲审**：OpenCode Go `qwen3.8-flash`（Anthropic Messages 协议全页快筛）+ `agy` Claude Sonnet 5.5（`--mode plan` 重点审新增图表页与表格排版）确认 0 重叠、0 截断、0 越界、0 孤行；
  4. **双版本编译与脱敏硬验**：`xelatex` + `bibtex` 编译公开匿名版 `report/main.pdf` 与本地提交版 `report/report_submission.pdf`，确认 `0 Error, 0 Warning, 0 Overfull hbox`，且 `report/main.pdf` 文本提取 `MAIN_ANY_PII=False`、`report/main.tex` 脱敏正则扫描 `0 HITS`。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次只执行 **`TS.5`（终稿 `report/main.tex` 五处审稿硬伤全量闭环修订 + 四道 Gate 3 独立盲审与双版本 PDF 终验）**。严格对照 `TS.5` 的五处必改清单逐条落盘并跑完文数盲审与双视觉版面盲审，完成后汇报页数、编译/脱敏状态与盲审结论，更新 `TASKS.md` 并停下等我终审。

---

### [ ] `TS.6`（衔接 `T4.3`）：更新 `README.md`、一键复现终验、全仓脱敏与提交打包

- **目标**：完成代码工程文档收口、全量测试与脱敏终检，生成可直接上传课程指定提交平台的最终提交包。
- **具体步骤**：
  1. 编写/更新根目录 `README.md`：清晰列出项目架构、环境依赖、单任务端到端检索 CLI 示例（含图文输出路径）、主实验（216+24 格）与补充实验（机理曲线 + 同温对照 + 场景 C `n=20` 扩充）的一键复现命令、以及双版本 PDF 编译方法。
  2. 在 GPU 实验主机执行全量 `pytest tests -v` 终验全绿，并验证 `python -m src.reporter --dpi 300` 与补充统计导出脚本均可一键零报错重跑。
  3. 对全部拟入库与拟打包文件执行严格正则脱敏扫描（主机名、用户名、组网 IP、SSH 别名、盘符路径、密钥、网盘链接），确认 **`0 HITS`**。
  4. 提交并打最终里程碑 Git Tag `v4-final-submission`（推送远程仓库前再次确认 `.gitignore` 已排除 `.env`、`.local_data/`、`AGENTS.md`、`MEMO.md`、`report/author_local.tex`、`report/*_submission.pdf`）；在 `.local_data/submission_bundle/` 下按课程提交要求组装干净的 `课程提交版 PDF + 完整可复现代码压缩包`（不含大体积 `.local_data/` 缓存与任何密钥）并输出文件清单与体积供人工最终核对。
- **新对话一键启动提示词**：
  > 请按工作区规则完成冷启动并读取 `SUPPLEMENTARY_TASKS.md`，本次执行最后一步 **`TS.6` / `T4.3`（整理 `README.md`、全量测试与脱敏终检、打 Tag `v4-final-submission` 并组装本地课程提交压缩包）**。推送远程前必须先确认脱敏扫描 `0 HITS`，完成后列出提交包文件清单与校验结果供我核对上传。
