# 期末报告写作素材与论证备忘（WRITING_NOTES.md）

> **用途**：沉淀实验推进中发现的高含金量学术论证、负结果演进逻辑、工程避坑实证与原始 JSON 数据锚点。**在 Phase 4（`T4.1` 撰写报告与 `T4.2` Gate 3 文数审计）启动前，AI 必须先读取本文件**，将下列素材有机融入论文对应章节。

---

## 1. 核心素材一：本地模型选型演进与“非推理 vs 推理”预实验对照

### 1.1 为什么从 `qwen2.5-coder:3b/7b` 演进为 `qwen3:4b/8b`？（问题驱动叙事）
本项目最初设计了消费级 8 GB 显卡本地代码模型梯队（`qwen2.5-coder:3b` / `7b`）与云端推理模型（`deepseek-flash`）的端云对照。在 Phase 2 场景 C（`enron_30k`，`Recall@10 >= 0.85`，`serving_peak_wset_mb <= 70.0 MB`）的预实验冒烟中，**同一 8 GB 显卡上出现了极具启发性的能力分水岭**：

| 预实验对照模型与模式 | 原始轨迹锚点（`outputs/runs/`） | 思考 / 总 Token | 实测耗时 | 最终判定与最佳指标 | 关键行为特征 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen2.5-coder:3b` (`free`) | `t2_4_smoke_v2/C_V2_free_qwen2.5-coder_3b_s42.json` | `0 / 7,258` | `12.0s` | `MEMORY_EXCEEDED`（`ivf_flat`, `98.08 MB`） | 2 次误把历史账本当 JSON 输出（`PARSE_ERROR`）、1 次 `NameError`，全程未离开 `ivf_flat` |
| `qwen2.5-coder:7b` (`free`) | `t2_4_smoke_v2/C_V2_free_qwen2.5-coder_7b_s42.json` | `0 / 7,408` | `20.1s` | `RECALL_BELOW_TARGET`（`ivf_pq(m=16)`, `R=0.3205`, `58.98 MB`） | 在 `ivf_pq(m=8)` 与 `m=16` 间反复横跳 5 轮，始终未切换算法族 |
| `qwen2.5-coder:7b` (`template`) | `t2_4_smoke_v3/C_V2_template_qwen2.5-coder_7b_s42.json` | `0 / 6,882` | `59.6s` | `RECALL_BELOW_TARGET`（`ivf_pq(m=32)`, `R=0.4110`, `69.72 MB`） | 5 轮零语法错，但一直局限于 `ivf_pq` 内部把 `m` 从 `8→16→32→64` 硬调（第 5 轮反撞 `109.43 MB`），始终未跨家族尝试 `ivf_sq8` |
| **`qwen3:4b` (`template`, 修复后)** | `t2_4_smoke_v3/C_V2_template_qwen3_4b_s42.json` | **`15,116 / 18,789`** | `316.7s` | ✅ **`SUCCESS`（3 轮）**：`ivf_sq8(1000,100)`，`R=0.9425`, `67.76 MB`, **`FQPS=988.61`** (62.9% Oracle) | 参数量仅为 7B 的约一半（`3.64 GB` VRAM, `100% GPU`）：第 1 轮 `ivf_pq` 超时 → 第 2 轮 `hnsw` 爆内存（`128.03 MB`）→ 第 3 轮自主切换 `ivf_sq8` 破局，**轮次、Token 与 FQPS 均小幅反超云端** |
| **`qwen3:8b` (`free`, 修复后)** | `t2_4_smoke_v3/C_V2_free_qwen3_8b_s42.json` | **`22,007 / 29,489`** | `580.5s` | `SUBOPTIMAL_PARAMS`（5 轮）：`ivf_sq8(200,150)`，`R=0.9940`, `65.97 MB`, `FQPS=206.57` | **5/5 轮零语法/解析/截断错**（`5.75 GB` VRAM, `100% GPU`），第 4 轮自主发现 `ivf_sq8` 过内存线，纯自由写码表现追平云端 `free` 模式 |
| **`qwen3:8b` (`template`, 修复后)** | `t2_4_smoke_v3/C_V2_template_qwen3_8b_s42.json` | **`18,982 / 25,560`** | `482.7s` | `SUBOPTIMAL_PARAMS`（5 轮）：`ivf_sq8(1000,200)`，`R=0.9820`, `67.98 MB`, `FQPS=542.71` (34.5% Oracle) | 第 3 轮自主切换 `ivf_sq8` 过内存线；第 4/5 轮误尝试 `exact`/`hnsw` 爆内存，**AIDE `best-so-far` 确定性交付规则成功兜底防回退** |
| **`deepseek-flash` (`template`, 云端)** | `t2_4_smoke_v3/C_V2_template_cloud_s42.json` | **`25,371 / 30,592`** | `153.8s` | ✅ **`SUCCESS`（4 轮）**：`ivf_sq8(512,64)`，`R=0.9305`, `66.91 MB`, `FQPS=943.14` (60.0% Oracle) | 经典 4 轮自修正：`hnsw` (106 MB) → `ivf_pq(m=96)` (83.5 MB) → 第 3 轮思考超 12k 截断 → 第 4 轮切 `ivf_sq8` 达标 |
| `deepseek-flash` (`free`, 云端) | `t2_4_smoke_v2/C_V2_free_cloud_s42.json` | `46,034 / 53,429` | `226.2s` | `SUBOPTIMAL_PARAMS`（5 轮）：`ivf_sq8(64,24)`，`R=0.9530`, `66.01 MB`, `FQPS=402.86` | 第 2 轮发现 `ivf_sq8`，但第 3 轮过度思考撞 `12,288` 截断白损一轮 |

### 1.2 写作归因红线（必须这样严谨表述，避免审稿人抓混杂变量）
- **保留全部 `qwen2.5-coder:3b/7b` 轨迹作为“预实验非推理对照（Pilot Non-Reasoning Diagnostic）”**，绝不删除隐藏。
- **严禁武断写成**“7B 失败全部是因为没有推理能力”。
- **推荐学术表述**：
  1. **核心机制**：在严格纯代码 / 纯 JSON 格式契约下，缺乏独立测试时思考通道（Test-Time Compute / hidden reasoning trace）的非推理小模型（`reasoning_tokens = 0`）极易陷入同算法族内的局部超参微调惯性（如 `ivf_pq` 调 `m`），难以结合体检统计量（`est_intrinsic_dim_90pct = 217`）完成**跨算法族（`ivf_pq → ivf_sq8`）的离散架构跃迁**。
  2. **诚实披露两大混杂边界（Limitations / Threats to Validity）**：① 严格禁止输出散文的 `SYSTEM_PROMPT` 实际上没收了非推理模型的显式 CoT 草稿纸，而推理模型拥有独立的 `<think>` 思考通道不受格式禁令影响；② `qwen2.5-coder` 与 `qwen3` 存在一代预训练数据与基座架构差异，不能将全部增益 100% 归因于推理链本身。
  3. **主矩阵对齐理由**：因此正式受控主矩阵将本地两档升级为 `qwen3:4b` 与 `qwen3:8b`，使「本地 4B / 本地 8B / 云端 `deepseek-flash`」**三档统一为推理模型**，消除“推理 vs 非推理”混杂变量；同时保留 `qwen2.5-coder:3b/7b` 预实验负结果作为模型选型动机与 Test-Time Compute 价值的直观旁证。
  4. *(可选加分点)*：若 Phase 3 主矩阵完成后仍有空闲时间，可对同一权重 `qwen3:4b` 或 `qwen3:8b` 关闭 thinking 模式补跑 1 条场景 C 对照，在同一基座权重上纯净剥离思考链净增益。

---

## 2. 核心素材二：本地推理 Agent 的 4 项系统工程避坑实证（适合写入“系统实现与实验配置”节）

在将 `qwen3:4b/8b` 接入本机 8 GB 显存闭环的过程中，冒烟对比（`t2_4_smoke_v2` vs `t2_4_smoke_v3`）暴露出 4 项极易导致静默失真或彻底失效的系统工程坑——证明**“推理模型 + 特化 Harness 工程”缺一不可**：

1. **Ollama OpenAI 兼容层静默忽略 `options.num_ctx` 导致 KV 溢窗失忆**：
   - 现象：`t2_4_smoke_v2` 中请求体传了 `options.num_ctx=8192`，实测 `/api/ps` 显示实际窗口仍锁定在默认 `ctx=4096`，导致思考刚超 3,000 token 就将 System Prompt 顶出 KV Cache，`qwen3:8b` 失忆输出通用教程散文。
   - 解决与实证：服务端显式配置 `OLLAMA_CONTEXT_LENGTH=12288` + `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0`，实测 `qwen3:4b`（`3.64 GB`）与 `qwen3:8b`（`5.75 GB`）均在 8 GB 显存上实现 **`100% GPU` 驻留、`ctx=12288`**，彻底消除失忆散文。
2. **推理模型严禁贪心解码（`temperature=0.0`）**：
   - 现象：`t2_4_smoke_v2` 中 `qwen3:4b` 在 `temperature=0.0` 下 5/5 轮陷入思考复读死循环，全部撞 `6144` 截断、输出空字符串（耗时 `470.8s`）。
   - 解决与实证：改为 Qwen3 官方 Thinking 写码推荐采样参数（`temperature=0.6`, `top_p=0.95`, `top_k=20`）并设 `max_tokens=8192` 后，`qwen3:4b (template)` 3 轮拿下 `SUCCESS`，`qwen3:8b (free)` 达到 5/5 轮零语法错、零截断。
3. **跨 Provider 推理 Token 口径对齐（防经济学图表失真）**：
   - 现象：云端 `deepseek-flash` 通过 `usage.completion_tokens_details.reasoning_tokens` 上报思考开销（占输出 95–98%），而 Ollama `/v1` 将思考文本放在 `message.reasoning`、不填 `completion_tokens_details`，导致初版日志将本地 Qwen3 误记为 `reasoning_tokens=0`。
   - 解决：在 Harness 中统一提取 `message.reasoning` 并剥离残留 `<think>` 块，按空正文精确等于 `completion_tokens`、非空正文按字符比例估算，并在轨迹中显式标注 `reasoning_tokens_source`（`api` / `exact_empty_content` / `estimated_from_reasoning_field`），保证 Token 经济学对比透明可审计。
4. **`1D` 无状态上下文对未解析长散文的防膨胀截断**：
   - 现象：未解析（`PARSE_ERROR`）轮次若把 3,500 字原始回复原样塞入 Block 3，会使下一轮上下文暴涨至 >2,100 prompt tokens 引发窗口溢出。
   - 解决：对未解析输出在 Block 3 硬截断至 `<= 400` 字符并在 Block 4 注入 `FORMAT_GUARD`，死守 `1D` 恒定上下文预算承诺。

---

## 3. 其余已验证高含金量写作亮点索引（持续追加）

- **Phase 1 反直觉实证①（高内在维导致 PQ 失效 + SQ8 在线内存反超 PQ）**：Enron 384 维向量的 90% PCA 内在维度高达 `211–217` 维，`ivf_pq(m<=96)` 全部不达 `Recall@10 >= 0.85`；而磁盘更大的 `ivf_sq8`（`11.41 MB`）在线峰值内存（`64.87±0.06 MB`）反而比 `ivf_pq(m=128)`（磁盘 `4.45 MB`，在线 `82.76±0.21 MB`）低 `17.2 MB`（见 `outputs/figures/baselines/enron_30k_pq_vs_sq8_sweep.png`）。
- **Phase 1 反直觉实证②（为什么必须双阶段隔离子进程测内存）**：`ivf_pq(m=32)` 离线建库峰值内存高达 `340.98 MB`（全场最高），但独立在线服务进程仅 `61.29 MB`（全场最低），单进程测内存会彻底颠倒算法内存排序。
- **Phase 1 通道 2 业务实证**：30 条编号/罕见词/元数据查询上，`bm25_hybrid` 在 3k/30k 均达 `30/30`（100%、0 过滤违规），纯向量 `exact` 仅 `9/30`（编号类 `0/10`）。
- **Phase 2 公平性实证（过度思考不豁免）**：云端 `deepseek-flash` 在场景 C 出现单轮思考耗尽 `12,288` token 的 `LENGTH_TRUNCATED`（Overthinking 现象），评测框架坚持如实扣 1 轮计入能力失败桶而非给云端开免费重试外挂，保证端云公平。
- **Phase 2 架构实证（`free` 自由写码 vs `template` 结构化路由）**：自由写码模式在严苛场景 C 下易受语法/参数边界错与过度思考拖累；`template` 结构化路由剥离样板代码噪声后，使本地 4B 与云端模型均成功稳定破局，同时 `AIDE best-so-far` 确定性交付规则在 `qwen3:8b (template)` 中实证避免了第 4/5 轮探索失败引发的性能回退。

---

## 4. 端云耗时差异的硬件本质：显存带宽瓶颈与硬件可扩展性分析（适合写入“系统效率与讨论”节）

### 4.1 为什么本地推理模型比云端慢？（实测解码吞吐对比）
基于 `t2_4_smoke_v3` 与 `t2_4_smoke_v2` 的真实 `completion_tokens / total_llm_latency_s` 计算：
- **本地 `qwen3:4b`（Q4_K_M，权重 ~2.5 GB）**：`25,895 / 409.76s ≈ 63.2 tok/s`（`template` 下 `15,369 / 240.00s ≈ 64.0 tok/s`）；
- **本地 `qwen3:8b`（Q4_K_M，权重 ~5.0 GB）**：`22,727 / 548.40s ≈ 41.4 tok/s`（`template` 下 `19,342 / 454.87s ≈ 42.5 tok/s`）；
- **云端 `deepseek-flash`**：`25,668 / 124.04s ≈ 206.9 tok/s`（`free` 下 `46,791 / 226.22s ≈ 206.8 tok/s`）。

### 4.2 精确的物理归因：核心是“显存带宽瓶颈”，换高带宽显卡可近似线性加速
- **单路自回归解码（`batch_size = 1`）是典型的访存密集型（Memory-Bandwidth Bound）任务，而非算力（FLOPS）密集型**：每生成 1 个 token，GPU 都需将整份模型权重从显存读入片上缓存一次，单路理论速度近似受限于 $\text{tok/s} \propto \frac{\text{Memory Bandwidth}}{\text{Model Weight Bytes} + \text{KV Cache Bytes}}$。
- 本实验使用的消费级移动显卡 RTX 4060 Laptop（8 GB, 128-bit GDDR6）显存带宽约为 **`256 GB/s`**，`qwen3:4b`（`~64 tok/s`）与 `qwen3:8b`（`~42 tok/s`）已接近该显卡 60%–75% 的实测有效带宽天花板（说明部署本身未发生 CPU offload 或软件低效，纯粹受限于移动卡带宽）。
- **硬件升级的直接加速效应**：
  1. 若升级至高显存带宽桌面显卡（如显存带宽约 `1,008 GB/s` 的 RTX 4090，约为 RTX 4060 Laptop 的 **3.9×**，或 `1,792 GB/s` 级旗舰卡），同等 `qwen3:4b/8b` 单路本地推理吞吐可近似线性提升至 **`150–250+ tok/s`**，在延迟上直接追平甚至反超当前云端 API（`~207 tok/s`），且无需牺牲本地隐私；
  2. 更大显存（16–24 GB）同时放宽了 KV Cache 预算，可免去 `q8_0` KV 量化或承载 14B/32B 更强本地推理模型。
- **双因素视角（论文表述防片面）**：端到端任务延迟取决于 **$\text{Total Reasoning + Output Tokens} \div \text{Decode Speed}$**。硬件带宽决定了分母（`tok/s`），而模型推理效率决定了分子（例如场景 C `template` 下 `qwen3:4b` 仅消耗 `15,116` 思考 token、显著少于云端的 `25,371` token，使总耗时差距从解码速度的 `3.2×` 缩小至约 `2.0×`）。因此未来工程优化可从**高带宽硬件**与**思考预算控制 / 投机解码**两条路径并行提速。

---

## 5. 双向检索互补对比与关键局限性 / 口径边界（T3.2 期间补充沉淀）

### 5.1 传统关键词混合（`bm25_hybrid`）vs 纯向量（`exact` / `hnsw`）双向互补对比
在表 1（通道 2 业务验证）及正文说明中，应并列展示**两个方向的对称实证**，避免单向吹捧任一范式：

| 测试任务 | 纯向量 `exact`（或 `hnsw`） | `bm25_hybrid`（BM25 + 向量 RRF + 过滤） | 实测结论 | 口径说明 |
| :--- | :--- | :--- | :--- | :--- |
| **30 条短词/编号/过滤题**（`enron_3k` & `30k`） | **`9/30`（`30.0%`）**（`enron_30k` 精确编号类 `0/10`、`0.902 ms/q`） | **`30/30`（`100.0%`）**（`0` 过滤违规；`30k` `36.475 ms/q`，慢约 `40×`） | **传统关键词混合完胜** | 精确匹配与元数据过滤是硬业务需求，不能仅靠纯向量（见 `table1_channel2_bm25`） |
| **200 条长语义相似题**（`T1.2` 冒烟实测） | `enron_3k`：`exact` **`1.0000`** / `hnsw` **`0.9735`**（毫秒级） | `enron_3k`：语义 `Recall@10` 仅 **`0.4440`**（`9.5s`）；`enron_30k` 耗时高达 **`124.7s`** | **纯向量 ANN 完胜** | ⚠️ **诚实标注**：`0.4440` 相对纯向量 `Exact` 真值计算（非人工相关性），且 `rank_bm25` 为纯 Python 实现，故主通道（200 条）不将 BM25 混入 Agent 决策空间 |

### 5.2 报告必须诚实披露的局限性（Limitations / Threats to Validity）
1. **语义查询形态与真值口径（`ann-benchmarks` 边界）**：
   - 主通道 200 条语义查询由 Holdout 邮件确定性拼接 `Subject + 正文前 200 字符` 构造（更贴近“以文搜文 / 邮件查重 / RAG 召回”，而非真人搜索框 3–5 词短问句）。
   - `Recall@10` 定义为近似检索（ANN）相对暴力精确检索（`Exact`）的重合率，**不等同于人工相关性评估**；正文需与通道 2（30 条短词/编号/过滤专项）清晰分离并明确声明该边界。
2. **单格重复次数与统计功效（`n=3` 限制）**：
   - 受单张消费级 8 GB GPU 连续运行时间约束（全 216 格约 10–11 小时），主矩阵单格固定 `n_repeats = 3`。单格 Wilson 95% 置信区间极宽（如 `0/3 = [0.0%, 56.1%]`、`2/3 = [20.8%, 93.9%]`、`3/3 = [43.9%, 100.0%]`），且实际已出现单次冒烟与正赛翻转案例（`qwen3:4b` 场景 C `V2 template`：`T2.4` 冒烟 `SUCCESS` → `exp_v1` `0/3`）。
   - **写作铁律**：严禁对 `n=3` 单格报 `mean ± std` 或宣称单格“显著”；统一汇报精确计数 `k/3` + Wilson 95% CI，核心趋势推断放在聚合层面（`n=18 / 36 / 72`）与逐轮轨迹证据上（若后续定向补测场景 C 争议格，单独注明补测批次与合并口径）。
   - **`seed` 口径诚实声明（`agent_loop.py` 源码核验）**：Phase 1 数据划分与 `V_rand5` 中的 `seed=42` 为真随机种子（严格可复现）；但大模型实验中的 `seed=42/43/44` **并未传入云端/本地 LLM API 请求体**，仅用于试验编号（`trial_id`）及瞬态网络重试抖动（`uniform` jitter，正赛 `0` 重试未触发）。三局分化来源于 `qwen3`（`T=0.6`）、`kimi-k3.1-pro`（服务端固定思考采样）、`deepseek-flash V1_rs5`（`T=0.7`）及云端 MoE 集群并行浮点非确定性（`T=0.0` 下仍出现差异）。报告中须写为“3 次独立重复运行编号”，不得宣称 API 级确定性复现。
3. **跨阶段 OpenMP 线程口径（严禁跨表混比原始 QPS）**：
   - Phase 1 冻结基线（`outputs/baselines/pareto_3k.json` / `pareto_30k.json`）生成于 P0-4 加固补丁之前（JSON 无 `omp_threads` 字段，运行在 FAISS 默认多线程调度下，存在线程争用开销），例如 `exact` 实测 `17,765.41 QPS`（3k）/ `1,111.62 QPS`（30k）。
   - Phase 3 主实验（`exp_v1`）统一通过 `bridge_worker.py` 固定 **`faiss.omp_set_num_threads(8)`**，消除了默认多线程争用，使 `exact` 达 `~45,047–64,125 QPS`（3k）/ `~6,523–6,677 QPS`（30k）。
   - **写作铁律**：`exp_v1` 内部三档模型横向对比 100% 公平同构；**严禁直接将 `exp_v1` 的原始 `effective_qps` 与 Phase 1 `pareto_*.json` 的原始 QPS 混表比较**（Phase 1 `Oracle_Best_Feasible_QPS` 仅作为冻结门控阈值说明）。
4. **本地推理模型 Capability Floor 初步锚点（待 `qwen3:8b` 收官后补全三档）**：
   - `qwen3:4b`（全 72 格已完成，耗时 `4h55m28s`，`24/72 = 33.3%`）在场景 C `template` 出现与云端 `deepseek-flash` **镜像反转**：`deepseek-flash` 为 **`V2 2/3 > V1_resample5 0/3`**，而 `qwen3:4b` 为 **`V1_resample5 3/3 > V2 0/3`**（`V2` 中 `s43` 5 轮全选对 `ivf_sq8` 却微调过慢，停在 `70.46 MB` 惜败 `0.46 MB`；`s42` 执着 `ivf_flat`；`s44` 连续 `unparsed`）。
   - `qwen3:4b` 下 `free` 与 `template` 总成功率持平（均 `12/36 = 33.3%`），`template` 消除了代码/FAISS 运行报错但错误转移为 `PARSE_ERROR` 参数越界/缺参（如 `nbits=32`、`nlist=104000000`、漏 `nprobe`）。
   - 严禁把“模型在 `V1_resample5` 靠高方差抽中、`regressed_after_success=True`”写成“模型稳定学会了”，应如实归功于独立重采样 + `best-so-far` 确定性锁盘。
5. **跨设备/跨精度不可混跑声明 & 单次调优实用性边界**：
   - 所有检索耗时、QPS 与 OS 级 `serving_peak_wset_mb` 均严格绑定在同一台 Windows GPU 主机上（Linux 容器 `ru_maxrss` 基线不同且场景 C 隔离带仅 `4–5 MB`，不可跨 OS 混跑）。
   - 实际使用中应明确区分**离线一次性的建库调优（分钟级）**与**在线检索（毫秒级，零 LLM 开销）**；常规已知场景下 `20` 行专家规则 `V_rule` 仍碾压大模型耗时，Agent 的真实增量价值在于**新数据/严苛未知硬件约束下的自动化探索验证**。

---

## 6. 四级公开参数阶梯与场景 C 跨厂商云端旗舰补充设计（`SPEC.md` v1.0.4）

### 6.1 四级全公开参数量与架构阶梯（适合写入“实验设置”模型配置表）
| 档位与模型 | 部署与量化 | 架构 | 总参数量（Total） | 单 Token 激活参数（Active） | 解码采样规范 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| ① `qwen3:4b` | 本地 8 GB GPU (Q4_K_M) | Dense (36L) | `4.0B` *(非嵌入 3.6B)* | `4.0B` | 官方非贪心 `T=0.6, top_p=0.95, top_k=20`, `max_tokens=8192` |
| ② `qwen3:8b` | 本地 8 GB GPU (Q4_K_M) | Dense (36L) | `8.2B` *(非嵌入 6.95B)* | `8.2B` | 同上 |
| ③ `deepseek-flash` *(V4.1 Flash)* | 云端 API | 稀疏 MoE (非对称 CED) | `~552B` *(+196B Engram)* | `~8B` (Prefill) / `~16B` (Decode) | `V0/V1/V2: T=0.0`, `V1_rs5: T=0.7`, `max_tokens=12288` |
| ④ `kimi-k3.1-pro` *(仅场景 C 24 格)* | 云端 API (`zdr=True`) | 稀疏 LatentMoE (896 选 16+2) | `~2.8T (2,800B)` | `104B` | 服务端官方固定思考采样（省略 `temp`/`top_p`），`max_tokens=12288` |

### 6.2 为何只补场景 C、为何选 `kimi-k3.1-pro` 而非 `kimi-k3.2-flash` / `glm-5.4`？
1. **避免饱和场景冗余**：主矩阵中 `deepseek-flash` 在场景 A、B 已达 `48/48 (100%)` 满分饱和，所有挑战性与区分度集中在严苛内存约束的场景 C，因此定向补充仅覆盖场景 C（24 格，独立目录 `outputs/runs/exp_v1_frontier_scenC/`）。
2. **参数透明与能力跃迁**：`kimi-k3.1-pro` 官方公开精确总参数（`2.8T`）与激活参数（`104B`），使四档模型按激活算力形成 `4.0B → 8.2B → 16B → 104B`、按总容量形成 `4.0B → 8.2B → 552B → 2.8T` 的清晰阶梯；且在深度多约束系统迭代任务中高于同档 Flash 模型（并避免未公开参数且更易话痨触发 `12,288` 截断的 `kimi-k3.2-flash`）。
3. **方法学披露**：报告需如实注明“所有模型共享同一套 Prompt、AST 沙箱、双阶段隔离评测与云端 `max_tokens=12,288`；解码采样统一遵循各推理模型官方规范（`qwen3` 固定非贪心 `0.6/0.95`、`kimi-k3.1-pro` 服务端固定思考采样、`deepseek-flash` 控制 `0.0/0.7`）”。

---

## 7. 已锁定的论文图表架构与出版排版铁律（T3.3 双模型盲审定稿）

基于 `dsh` DeepSeek Pro + `agy` Claude Sonnet 5.5（多模态直审预览图）联合盲审与用户拍板，6–8 页中文 XeLaTeX 报告固定采用 **5 图 3 表**（总占 ~2.5–3.0 页）：
- **Fig A（方法节，XeLaTeX TikZ 原生矢量）**：系统闭环状态机与 AST/双阶段 GT 隔离架构图（不进 `src/reporter.py`）。
- **Fig 1（实验设置节，2 子图 A + C）**：`enron_3k`（场景 A）与 `enron_30k`（场景 C）基准帕累托前沿，标 Oracle 星标与 `ivf_pq(m=128) > 70 MB` 反转（场景 B HNSW 领先由正文交代）。
- **Fig 2（结果节，3 联热力图 A / B / C）**：行 = 模型档位 × `free/template`，列 = `V0/V1/V1_rs5/V2`，格内直标 `k/3`；`kimi-k3.1-pro` 仅在场景 C 独立分组，A/B 填斜线 `N/A`。
- **Fig 3（结果节，仅场景 C 16 组 = 4 档模型 × 4 模式）**：左 16 条水平 100% 堆叠失败桶（`SUCCESS` 贴基线对齐 + hatch）；右对数 X 轴 Token 经济学散点（颜色=模型、形状=模式、边框区分 `api` vs `estimated`）。
- **Fig 4（结果/讨论高光图，场景 C 四级阶梯 + 典型轨迹）**：左 `V1_rs5` vs `V2` 哑铃图（`-4/6 → +1/6 → +2/6 → +4/6`，附 Wilson 95% CI，**严禁宣称“单调 Scaling Law”**，须披露跨厂/跨采样规范与 `deepseek-flash` 组内 `T=0.0/0.7` 差异）；右 3–4 条逐轮自修正轨迹（由用户设计关卡 4 最终挑定）。
- **Table 1 / Table 2 / Table 3**：Table 1 保留通道 2 专项；Table 2 仅涵 `exp_v1` 216 格透视汇总（Phase 1 默认线程 QPS 与 Phase 3 `omp_threads=8` QPS 严格拆列，80 格明细归入 `outputs/reports/supplementary/`）；Table 3 专列场景 C 四级模型对比并附 `qwen2.5-coder:3b/7b`（`n=1`）非推理预实验附注行。
- **排版铁律**：A4 实宽 `6.3–6.5 in`、字号 ≥ 7–8 pt、去图内 `suptitle`（标题放 LaTeX caption）、Okabe-Ito 色盲友好配色 + hatch 纹理、`pdf.fonttype=42` 导出矢量 PDF + 300 DPI PNG、图例一律置数据区外。
- **Fig 3 正交图例规范（方案 A，用户拍板）**：避免颜色与形状串味，右图底部图例拆为 3 行带标题的正交维度——`Model (color)` 用纯扁矩形色块（禁圆形）、`Mode (shape)` 用白底纯黑空心几何轮廓（`○ V0 / □ V1 / △ V1_rs5 / ◇ V2`）、`Source` 独立标 `api (exact)` / 虚线环 `estimated (ring)` / `V1_rs5→V2` 箭头，与左侧 `Outcomes (a)` 之间以细竖线隔开。

---

## 8. 场景 C 全部 24 局 `V2` 路径统计与 `Fig 4b` 代表性披露红线（反 Cherry-picking）

> **用途**：Phase 4 撰写“定性轨迹与失败归因”小节及 `Fig 4b` 图注时**必须严格遵循**——`Fig 4b` 展示的是统一按 `seed=43` 抽样的 **4 条真实单局录像，绝非平均路径**。

### 8.1 全量 24 局 `V2` 行为频率（`exp_v1` 18 局 + `exp_v1_frontier_scenC` 6 局）

| 模型（`n=6`） | 最终胜率 | R1 首轮选择分布 | 遇 `LENGTH_TRUNCATED` | 尝试过 `ivf_sq8` | 典型主流路径 vs `s43` 入图单局代表性 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`deepseek-flash`** | `3/6` | **`hnsw: 6/6`** | **`5/6`** | `4/6` | **极强代表性**：`tmpl s43` 与 `tmpl s44` 完全同构（`HNSW → PQ → TRUNC → SQ8*`） |
| **`kimi-k3.1-pro`** | `4/6` | **`hnsw: 6/6`** | **`4/6`** | `4/6` | **极强代表性**：`4` 个赢局中 `3` 个走 `HNSW → PQ → (TRUNC) → SQ8*`；`free s43` 额外展示 `R4` 召回不足后 `R5` 补齐；反例 `tmpl s44` 展示 `3/5` 轮截断失败 |
| **`qwen3:8b`** | `3/6` | `hnsw: 4/6`, `ivf_sq8: 2/6` | **`0/6`** | **`5/6`** | **大方向代表、路径偏长**：符合“零截断 + 高概率发现 `ivf_sq8`”，但 `tmpl s43` 历遍 5 个家族才破局（另两赢局仅 2–3 轮） |
| **`qwen3:4b`** | `0/6` | `TRUNC: 2`, `hnsw: 2`, `ivf_sq8: 1`, `ivf_flat: 1` | `3/6` | `3/6` | **局部典型（须明示非全貌）**：`tmpl s43` 仅展示“选对 `SQ8` 但步长过小、差 `0.46 MB` 惜败”1 种死法；其余 5 局主表现为乱跳、`TRUNC`（`3/6`）与 `PARSE_ERROR`（`1/6`） |

**云端两档合计（`deepseek-flash + kimi-k3.1-pro`，`n=12`）**：
- `12/12`（`100%`）首轮全从 `HNSW` 起步撞 `70 MB` 内存墙；
- `9/12`（`75%`）至少触发 `1` 次 `12,288`-token 过度思考截断；
- `8/12`（`67%`）自主切换至 `ivf_sq8`；全部 `7` 个赢局中 **`5/7` 为 `HNSW → PQ → … → SQ8` 路线**（其中 **`4/7`** 中途经历截断自愈）。

### 8.2 写作硬红线与备选反例锚点
1. **`Fig 4b` 图注必写**：明确注明“4 条统一按 `seed=43` 选取的单局真实轨迹案例（非平均趋势）”；正文必须紧跟 8.1 节的全量频率统计，**严禁暗示 `qwen3:4b` 6 局全部死磕 `ivf_sq8`**，也**严禁暗示 `qwen3:8b` 每局都走满 5 轮**。
2. **5 条关卡 4 候选轨迹锚点与已拍板定性归因标签（2027-01-01 用户拍板：`Fig 4b` 维持统一按 `s43` 抽样的前 4 条）**：
   - `outputs/runs/exp_v1/C_V2_template_qwen3_4b_s43.json`（`MEMORY_EXCEEDED`, `72.28 → 70.46 → 71.53 MB`, `29,887` tok）→ **选对家族但步子太小、差 `0.46 MB` 惜败**（仅代表 `4B` 6 局里最可惜的 1 种死法）
   - `outputs/runs/exp_v1/C_V2_template_qwen3_8b_s43.json`（`SUCCESS`, `FQPS=2,582.09`, `24,842` tok）→ **靠跨家族试错最终破局**（前 4 轮连续撞内存墙，末轮切入 `SQ8`，`0` 截断）
   - `outputs/runs/exp_v1/C_V2_template_deepseek-flash_s43.json`（`SUCCESS`, `FQPS=4,628.28`, `29,287` tok, `R3` 截断自愈）→ **双障自愈（撞内存墙 + 过度思考截断后切对 `SQ8`）**
   - `outputs/runs/exp_v1_frontier_scenC/C_V2_free_kimi-k3.1-pro_s43.json`（`SUCCESS`, `FQPS=1,010.91`, `48,260` tok, `R3` 截断 + `R4` 召回修正）→ **三段式闭环自修正（内存 → 截断 → 召回调参）**
   - `outputs/runs/exp_v1_frontier_scenC/C_V2_template_kimi-k3.1-pro_s44.json`（正文备选反例：`MEMORY_EXCEEDED`, `3/5` 轮满 `12,288` 截断，`61,175` tok）→ **过度思考耗尽预算（`Overthinking` 截断翻车）**


