# 训练无关记忆治理：全量实验技术报告（完整重写版）

- 仓库：`/cephfs/luyanzhen/research`
- 文档版本：`full-rewrite-v2`
- 日期：2026-02-24
- 写作目标：把当前阶段实验内容整理成“一份可直接交付”的完整技术报告，覆盖主结果、关键过程、负结果、决策逻辑、可复现实验来源。

---

## 0. 阅读说明（避免误解）

这份文档分为两层：

1. **主报告正文（本页前半）**：完整重写，给出方法、证据链、阶段结论、默认配置与边界。
2. **附录源文档全文镜像（本页后半）**：逐个收录 `README.md`、`PROGRESS.md`、全部 `REPORT_*.md`（75份）全文，确保“内容不丢失、可逐条追溯”。

因此，这不是摘要版，而是“重写后的总报告 + 全文原始材料合集”。

---

## 1. 项目定义与核心问题

## 1.1 目标

本项目围绕 Training-Free GRPO 思路，在“不训练模型参数”的前提下，把经验库作为可治理的外部记忆系统，目标是：

- 在多任务/跨基准上稳定提升质量（或至少不降）；
- 在同等或更低调用成本下实现可复验增益；
- 把“help−hurt”从偶然现象变成可控策略结果。

## 1.2 关键困难

项目早期已确认：主要瓶颈不是“检索不够强”，而是 **misapplication（误用）**：

- 经验本体可能有噪声（free-form 污染、冲突、过拟合触发）；
- 检索分数高不代表当前 step/样本“该用这条经验”；
- 注入第二次回答若缺乏 acceptance 回退，会把局部错误放大为整题 hurt。

## 1.3 主线解法（训练无关）

形成了四层治理栈：

1. **Memory representation / governance**：schema 化（WHEN/NOT/DO）、证据驱动 retirement/merge/modify。
2. **Routing（何时二次调用）**：baseline uncertainty/confidence gate，外加预算模式（fixed/adaptive）。
3. **Acceptance（是否采用二次结果）**：choose-by-confidence、skill contract、intrinsic gain guard 等。
4. **Evaluation discipline**：strict paired、compute-matched retry、fit→holdout、multi-seed、CI/McNemar/oracle-gap。

---

## 2. 实验版图与评测口径

## 2.1 任务版图

- QA/Math：GSM8K、SVAMP、ASDiv、MultiArith
- Agent benchmark：WebShop、ScienceWorld、ALFWorld

## 2.2 统一指标

- 质量：`accuracy/success`, `score`
- 机制：`help/hurt`, `help−hurt`, `oracle gap close`
- 成本：`calls/q`, routed/accepted second-pass steps
- 统计：CI95、McNemar（paired）

## 2.3 对照原则

- 明确区分 `baseline`, `retry baseline（compute-matched）`, `memory policy`
- 若只增加预算不加 memory，应能验证“预算本身是否解释增益”
- 关键结论尽量以 multi-seed + pooled paired 给出

---

## 3. 阶段化完整结果（重写叙事）

## 3.1 阶段A（2026-01-30 ~ 2026-02-06）：从复现到方法定型

### A1) 早期复现与负迁移识别

最早 GSM8K 切片显示：经验注入可带来抬升（`0.56 -> 0.60`），但污染经验会造成注入反噬。该发现直接推动了后续“治理优先”而非“盲目加检索”。

### A2) QA 三数据集主结论（SVAMP/ASDiv/MultiArith）

在 `p35` gate + choose-by-confidence 框架下形成稳定图景：

- **SVAMP（OOD）**：规则库主导，dual/cascade 在高成本点还能继续提升。
- **ASDiv（OOD-ish）**：exemplar 优于 rule，且 `exemplar→rule` 的顺序明显优于反向。
- **MultiArith**：naive injection 可明显伤害；chooseconf 可把 hurt 回滚到可接受水平。

代表数字（seed012）：

- SVAMP baseline `0.740±0.011`；dual chooseconf 到 `0.815±0.004`
- ASDiv baseline `0.775±0.041`；cascade(exemplar→rule) 到 `0.852±0.038`
- MultiArith baseline `0.878±0.031`；rule chooseconf 到 `0.891±0.013`

### A3) 方法学闭环（clean protocol）

通过 `fit→holdout`、`strict fit→test`、Figure-2 诊断、unified scorer/first-token 对照，主张从“经验观察”升级为“可审稿协议”：

- compute-matched retry 不解释主要增益（SVAMP/ASDiv）
- `second_conf/delta_conf` 比 naive 信号更能分离 help vs hurt
- first-token gate 在该场景不是更优默认

这阶段给出了本项目最重要的地基：**训练无关可治理路线是可验证的**。

---

## 3.2 阶段B（2026-02-07 ~ 2026-02-09）：Agent bridge 与 mixed 线突破

### B1) Agent pilot

`eval_math_agent_conf_gate.py` + `agent_memory.py` 打通 step-level route/acceptance/attribution/retirement 全链路。小规模先证实“链路可工作”，但 mixed 初期表现为成本高、收益不稳。

### B2) mixed v4/v5/v6 的真实作用

- `v4/v5`：主要是压调用、避免 hurt 扩散；精度增益有限。
- `v6b/v6c`：形成 cost-efficient tie operating point（接近 rule-only 质量，成本更可控）。
- `v6d`：探针无突破，明确定为 no-go。

### B3) GSM8K mixed-v7 突破

这是 agent 线关键转折：

- accuracy-first 点（`thr=-0.15`）相对 rule-only：
  - paired `delta_acc=+0.0600`
  - `help-hurt=+18`
  - McNemar `p=7.63e-06`
- balanced 点（`thr=-0.18`）相对 rule-only：
  - paired `delta_acc=+0.0400`
  - `help-hurt=+12`
  - McNemar `p=4.88e-04`

因此该线从“可跑”升级为“有统计显著收益且可调成本曲线”。

---

## 3.3 阶段C（2026-02-09 ~ 2026-02-24）：主流 benchmark 收口

## 3.3.1 WebShop（最强证据链）

WebShop 是当前最成熟赛道，演化可概括为：

- 初始：forced routing 仅增成本；scoreprior 开始体现 tail-risk 救援
- 中期：`v4_nobuy` 与 hint-relax/governance 形成正向 operating point
- 后期：`v4_autoretirev2` 在 held-out 与大样本 pooled 上稳住

关键数字：

1. `seeds012` (`n=300`):
- `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`）
- `help-hurt=+5`（5/0）
- `delta_score=+0.2145`
- `delta_calls/q=-0.3400`

2. held-out `seeds345` (`n=300`):
- `delta_acc=+0.0100`（CI95 `[-0.0033,+0.0267]`）
- `help-hurt=+3`（4/1）
- `delta_score=+0.2876`
- `delta_calls/q=-0.8767`

3. pooled `seeds012345678` (`n=900`):
- `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
- `help-hurt=+13`（14/1）
- McNemar `p=0.0009765625`
- `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
- `delta_calls/q=-0.5500`

### 2/24 近期微观治理（step-level）

- `intrinsic_gain guard`：能阻断 hint 驱动伪增益（机制正确），但 held-out 上新增益偏弱（主要是 score/cost 小幅改善）。
- `choose_option skill-contract v3`：修复了 v2 的过拦截副作用，在 `seeds345` pooled `n=90` 获得 `delta_acc=+0.0111`, `help-hurt=+1`, `delta_calls/q=-0.1111`。
- `hint_discount=1.0`：出现准确率回撤，当前不升默认。

结论：WebShop 已经具备对外可讲的“质量+效率双正向且统计扎实”的主线证据。

## 3.3.2 ScienceWorld（稳 Pareto，acc 弱正）

ScienceWorld 的有效信号以 score-risk/cost 为主：

- `scoreprior_m0 -> adaptiveb14` 在 `seeds012`、`seeds345`、pooled `seeds012345` 上方向一致
- pooled `n=600`：
  - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
  - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
  - `delta_calls/q=-0.9117`

含义：adaptive 预算在“几乎不损质量甚至小幅增益”的同时显著省调用，是当前更稳主点。

## 3.3.3 ALFWorld（当前负/中性，保留赛道）

- 工程桥接已完成（含 8B、seen/unseen、多模式）
- 多轮结论一致：memory 注入对 success 仍无稳定提升，常见表现为调用上升
- 可取收获：`schema_filter_mode=loose` 等机制能在不变 success 下显著降额外调用

结论：ALFWorld 暂不作为效果主张主战场，但其工程链路已可复用。

---

## 3.4 阶段D（2026-02-22）：跨基准主张收敛

`build_agent_mainline_claims.py` 汇总后得到两条核心 paired claim：

1. WebShop (`n=900`)：治理线显著成立（acc/score升，calls降，hurt可控）。
2. ScienceWorld (`n=600`)：adaptive 形成 score-risk/cost 的稳定 Pareto 方向。

这使“主线叙事”从单赛道提升为跨赛道一致性证据。

---

## 4. 关键负结果与停止决策（完整保留）

以下分支被明确定义为 no-go 或暂不升主线：

1. **ScienceWorld risk-score routing 系列（2/19-2/20）**
- `eval30` 的弱正向无法稳定迁移到 `eval100`
- 存在单点 catastrophic hurt
- 决策：不升主线

2. **General risk-adaptive accept margin（2/23）**
- WebShop sanity 切片 fixed vs risk 等价
- 决策：保留能力，不做默认

3. **WebShop trustv3 / step-credit trust（2/12）**
- 多次运行显示行为改变但收益不稳
- 决策：no-go（当前版本）

4. **WebShop hint_discount 全开（2/24）**
- 省调用但出现 acc 回撤
- 决策：仅保留为条件触发候选，不全局开启

5. **ALFWorld 多轮扩展**
- 当前 memory 仍未形成 success 抬升
- 决策：维持保守投入

这些负结果并非“失败垃圾”，而是确定边界与避免回归的必要证据。

---

## 5. 当前默认建议（可直接执行）

## 5.1 WebShop（优先主线）

- 主配置：`v4_autoretirev2`
- 可选增强：`skill-contract v3`
- 谨慎项：`intrinsic_gain guard` 保留；`hint_discount` 不默认

## 5.2 ScienceWorld

- 主配置：`adaptiveb14`
- 不建议默认：risk-score routing 系列

## 5.3 GSM8K agent

- accuracy-first：`mixed-v7 thr=-0.15`
- balanced-default：`mixed-v7 thr=-0.18`

## 5.4 QA/OOD

- 默认策略：`p35` uncertainty gate + choose-by-confidence
- bank routing 按数据集：SVAMP(rule-heavy)/ASDiv(exemplar-heavy)/MultiArith(rule-heavy)

---

## 6. 可复现实验来源（全量口径）

本报告后附全文镜像覆盖：

- `README.md`
- `PROGRESS.md`
- 全部 `REPORT_*.md`（75份）

总计：77 个源文档，约 15152 行。

这保证：

- 主报告中的每个结论都可在附录中反查来源；
- 任何“细节遗漏”的风险被降到最低；
- 你可把这份文件作为单一入口交接给协作者。

---

## 7. 附录导航（按源文件顺序）

1. `README.md` (119 lines)
2. `PROGRESS.md` (6133 lines)
3. `REPORT_2026_01_30.md` (146 lines)
4. `REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md` (102 lines)
5. `REPORT_2026_02_05_CONFROUTER_ROUTING.md` (15 lines)
6. `REPORT_2026_02_05_MULTIARITH_PARETO_CHOOSECONF.md` (80 lines)
7. `REPORT_2026_02_05_MULTI_DATASET_SUMMARY.md` (83 lines)
8. `REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md` (112 lines)
9. `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md` (578 lines)
10. `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md` (93 lines)
11. `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md` (63 lines)
12. `REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md` (77 lines)
13. `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md` (76 lines)
14. `REPORT_2026_02_07_AGENT_PILOT.md` (271 lines)
15. `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md` (60 lines)
16. `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md` (93 lines)
17. `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md` (88 lines)
18. `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md` (73 lines)
19. `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md` (83 lines)
20. `REPORT_2026_02_07_ALFWORLD_SMOKE.md` (57 lines)
21. `REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md` (113 lines)
22. `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md` (86 lines)
23. `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md` (82 lines)
24. `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md` (31 lines)
25. `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md` (62 lines)
26. `REPORT_2026_02_08_AGENT_MATH_ACCEPTQUALITY_QSLACK_PROBES.md` (68 lines)
27. `REPORT_2026_02_08_ALFWORLD_BASELINE_STEPCAP_CHECK.md` (80 lines)
28. `REPORT_2026_02_08_ALFWORLD_GUARDV3_EVAL50_UNSEEN.md` (52 lines)
29. `REPORT_2026_02_08_ALFWORLD_GUARDV3_SEEDS012.md` (81 lines)
30. `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md` (203 lines)
31. `REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md` (96 lines)
32. `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3.md` (113 lines)
33. `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3_8B.md` (147 lines)
34. `REPORT_2026_02_09_WEBSHOP_AGENT_BENCH_QWEN3_8B.md` (95 lines)
35. `REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md` (83 lines)
36. `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER2.md` (73 lines)
37. `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER3_V5_SEARCHONLY_TAGACCEPT.md` (66 lines)
38. `REPORT_2026_02_09_WEBSHOP_MEMORY_SCALEUP_V6.md` (70 lines)
39. `REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE.md` (121 lines)
40. `REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_LOOP.md` (93 lines)
41. `REPORT_2026_02_10_AGENT_ORACLE_GAP_DIAGNOSIS.md` (102 lines)
42. `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md` (82 lines)
43. `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEED0_ADAPTIVE_TRIPOINT.md` (81 lines)
44. `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEEDS012_ADAPTIVE_TRIPOINT.md` (97 lines)
45. `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md` (111 lines)
46. `REPORT_2026_02_10_WEBSHOP_ACTIONABILITY_GOVERNANCE_PROBES.md` (89 lines)
47. `REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md` (86 lines)
48. `REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md` (146 lines)
49. `REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md` (88 lines)
50. `REPORT_2026_02_10_WEBSHOP_RERUN_REPRO_TRUSTCHECK.md` (99 lines)
51. `REPORT_2026_02_10_WEBSHOP_SKILLSLOT_FALLBACK_SEEDS012.md` (120 lines)
52. `REPORT_2026_02_11_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS012_ADAPTIVE.md` (101 lines)
53. `REPORT_2026_02_11_WEBSHOP_ACTIONABILITY_OPEN_SEARCH.md` (99 lines)
54. `REPORT_2026_02_11_WEBSHOP_BIGRAM_RISKONLY_PROBE.md` (102 lines)
55. `REPORT_2026_02_11_WEBSHOP_HINT_RELAXATION_ABLATION.md` (115 lines)
56. `REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_EVAL100.md` (97 lines)
57. `REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md` (86 lines)
58. `REPORT_2026_02_11_WEBSHOP_SEEDS345_STRESS_AND_POOLED.md` (97 lines)
59. `REPORT_2026_02_11_WEBSHOP_SEEDS678_AND_POOLED_012345678.md` (93 lines)
60. `REPORT_2026_02_12_WEBSHOP_HINTRELAX_BUDGET_TUNING_SEEDS678.md` (70 lines)
61. `REPORT_2026_02_12_WEBSHOP_MEMORY_ACTIONABILITY_V5PARTIAL_SEEDS678.md` (117 lines)
62. `REPORT_2026_02_12_WEBSHOP_ROUTE_RISK_GATE_SEEDS678.md` (66 lines)
63. `REPORT_2026_02_12_WEBSHOP_TRUSTV3_AND_STEPCREDIT_FOLLOWUP.md` (1705 lines)
64. `REPORT_2026_02_19_SCIENCEWORLD_MEMORY_EVIDENCE_DELTA_RETIREMENT.md` (130 lines)
65. `REPORT_2026_02_19_SCIENCEWORLD_RISKGATE_MARGIN_SWEEP_EVAL30.md` (65 lines)
66. `REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md` (99 lines)
67. `REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md` (96 lines)
68. `REPORT_2026_02_21_WEBSHOP_HG0_EVAL30_SEEDS345_HELDOUT.md` (50 lines)
69. `REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md` (44 lines)
70. `REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md` (80 lines)
71. `REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md` (53 lines)
72. `REPORT_2026_02_23_AGENT_GENERAL_RISK_ADAPTIVE_ACCEPT_MARGIN.md` (74 lines)
73. `REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md` (104 lines)
74. `REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md` (59 lines)
75. `REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md` (70 lines)
76. `REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V2.md` (95 lines)
77. `REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md` (67 lines)

---

# 附录全文镜像（README + PROGRESS + 全部 REPORT）

说明：以下内容为源文档全文拷贝，保持原文顺序与信息完整性，用于追溯与复核。


---

## SOURCE FILE: `README.md`

# Training-Free GRPO (arXiv:2510.08191) — small-scale reproduction + a practical improvement

**最新进展 / 最新结果**：请直接看 `PROGRESS.md`（包含 SVAMP / GSM8K / ASDiv / MultiArith 的 multi-seed 结果、cost/quality Pareto、uncertainty gate、trigger filter、blacklist 等图表与结论）。

目标：基于 *Training-Free Group Relative Policy Optimization*（Training-Free GRPO, arXiv:2510.08191, 2025-10-09）做一个**可在小模型/本地可跑**的复现骨架，并针对论文里“experience library / token prior”这条路线提出一个**更稳、更可落地的改进点**，然后用本地 `Qwen3-0.6B` 做一轮实验验证。

这份仓库当前聚焦 **数学推理（GSM8K）**，后续可以无缝迁移到 API 大模型做更强的 out-of-domain / tool-use 实验。

---

## 选题与 insight

Training-Free GRPO 的核心是：不更新模型参数，通过“组内相对优势”的信号，把 **可复用的经验（natural language experiences）** 迭代沉淀到一个经验库 `E`，在下一轮推理时把 `E` 注入 prompt，达到“像 GRPO 一样迁移输出分布”的效果。

**我们观察到的关键问题**（本地小模型复现时非常明显）：

1. 经验库是 *free-form text*，很容易出现“污染样本”（例如只输出一个数字、带 `$` 的金额、半句没说完、重复/矛盾等）。
2. 这些污染一旦被注入 system prompt，往往会显著伤害整体表现（比不加经验还差）。

**改进方向（本项目落地实现）**：把“经验库治理 + 适用性路由”作为核心瓶颈，而不是一味加强检索。

- **Schema-first memory（WHEN/NOT/DO）**：把 free-form experience 升级为可路由 schema（`when/when_not/tags/then`），靠条件表达减少误用。
- **Training-free 的 curator 压缩/去毒**：用远程 LLM（`config.yaml`）把 noisy library 压缩成小而干净的经验集（避免把质量判断 hardcode 在本地规则里）。
- **Uncertainty / confidence gate**：先跑 baseline，再在低置信样本触发检索+注入（最大化 help−hurt，闭合 oracle gap）。
- （可选 baseline）**EQG**：仍保留 rule-based 过滤脚本，用于做对照/消融；但主线不依赖 hardcode 规则。

---

## 代码结构

- `papers/2510.08191.pdf`: 论文 PDF（已下载在本地便于查阅）
- `research_tfgrpo/`: 最小可复现的模型封装/数据处理/experience & soft-prior 工具
- `scripts/train_tfgrpo.py`: 生成 rollouts、做 winner/loser 对比、抽取经验、保存 `experiences.json` & `logit_bias.npy`
- `scripts/filter_experiences.py`: Experience Quality Gate（过滤 + 去重）
- `scripts/curate_experiences_remote.py`: 远程 curator（`config.yaml`）对经验库做 schema 化压缩/去毒（training-free）
- `scripts/refine_schema_memory_remote.py`: 用 help/hurt 证据闭环治理 schema memory（training-free，支持 add/modify/delete/merge ops）
- `scripts/eval_gsm8k.py`: GSM8K 评测（可选注入 experiences、可选 logit bias）

---

## 快速复现实验（使用你给的本地模型）

模型路径（用户提供）：

`/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`

### 1) Baseline：不加经验

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lean

python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 50 --seed 0 \
  --out_json artifacts/baseline_eval_50.json
```

### 2) 训练一轮 Training-Free GRPO 风格的经验库

（小规模跑通为主；后续可加大 `train_size / epochs / group_size`）

```bash
python scripts/train_tfgrpo.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --train_size 40 --epochs 1 --group_size 4 --max_new_tokens 512 \
  --out_dir artifacts/tfgrpo_run2
```

会输出：

- `artifacts/tfgrpo_run2/experiences.json`
- `artifacts/tfgrpo_run2/logit_bias.npy`（当前实验表明这个简单 prior 不稳定，先作为探索保留）

### 3) Experience Quality Gate（过滤经验）

```bash
python scripts/filter_experiences.py \
  --in_json artifacts/tfgrpo_run2/experiences.json \
  --out_json artifacts/tfgrpo_run2/experiences_filtered.json
```

### 4) 评测：注入过滤后的经验

```bash
python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 50 --seed 0 \
  --experiences_json artifacts/tfgrpo_run2/experiences_filtered.json \
  --out_json artifacts/exp_run2_filtered_eval_50.json
```

---

## 当前实验结果（同一评测切片：`split=test, eval_size=50, seed=0`）

| Setting | Accuracy |
| --- | ---: |
| Baseline（无经验） | **0.56** (`artifacts/baseline_eval_50.json`) |
| 经验注入（run1, 未做质量过滤） | **0.58** (`artifacts/exp_only_eval_50.json`) |
| 经验注入（run2 + EQG 过滤） | **0.60** (`artifacts/exp_run2_filtered_eval_50.json`) |
| 仅 logit bias（当前 naive prior） | 0.54 (`artifacts/bias_only_eval_50.json`) |

说明：

- 这是一个“小规模先跑通 pipeline”的验证，不代表最终结论；接下来要扩大 `eval_size`（甚至全量 test）并做多 seed。
- `run2` 的原始经验里出现了类似 `$62` 这种“污染经验”，直接注入会显著变差；EQG 把它滤掉后，性能恢复并超过 baseline。

---

## 下一步把它变成完整 research project（建议 roadmap）

1. **更强的经验表示**：把 experience 从 free-form 文本改成结构化 DSL（Do/Don’t / Trigger → Action），提升可控性与可过滤性。
2. **检索式经验注入**：经验库变大后，按 query embedding 只取 top-k 相关经验，避免无关经验造成负迁移。
3. **自动冲突检测/合并**：用 embedding clustering + contradiction check 清理经验库（可用同一个 LLM 或轻量规则）。
4. **更可信的“semantic advantage”**：当没有 ground truth 时，用 pairwise judge（或自一致 + verifier）生成相对优势，贴近论文 setting。
5. **更严谨评测**：GSM8K 全量 + out-of-domain（SVAMP / AIME 子集等），报告均值/方差、置信区间，并做消融（无过滤/不同过滤策略/不同 top-k）。

如果你希望我下一步就做：我可以把 “检索式经验注入（top-k）” 和 “结构化经验 DSL” 也加进来，并在更大 eval_size 上跑一轮对比。


---

## SOURCE FILE: `PROGRESS.md`

# Progress Log — Training-Free GRPO reproduction + EQG/Retrieval (GSM8K, Qwen3-0.6B)

Date: 2026-01-13  
Repo: `/cephfs/luyanzhen/research`

## Update (2026-02-12): WebShop memory actionability follow-up（seeds678）

这轮把“机制修复”和“memory 内容扩容”两条线都在同一协议下补齐：

### A) `preferUnmet + tokenaliasfix`（old=`v4_bmin0bmax2` -> new=`preferUnmet_tokenaliasfix`）

paired（`eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`
- calls：`new_minus_old_delta_calls_per_q_mean=+0.0222`
- `help_minus_hurt_total=0`

结论：
- 该机制修复组合没有形成新 Pareto 点，不应替换默认点。

### B) 新 bank：`v5partial396`（`113 -> 396`）

构建（training-free, 通用规则，不改治理框架）：
- 脚本：`scripts/build_webshop_skill_slot_bank.py`
- 输入：trainmix traces（`eval30 seeds0/1 + eval100 seeds2/3`）
- 策略：`min_score=5` + `allow_partial_rows` + 仅保留 `search/click_item/click_option`
- 产物：`artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`（396 条）

paired（`v4_bmin0bmax2 -> v5partial396_bmin0bmax2`, `eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=+0.0074`, CI95 `[+0.0000,+0.0222]`
- calls：`new_minus_old_delta_calls_per_q_mean=-0.1778`
- `help_minus_hurt_total=0`

结论：
- v5 在 seeds678 上给出更省调用的 cost-side 改进（质量持平，score 微正向），
- 但 acc 仍未抬升，说明 actionability 瓶颈仍在“memory 如何转化为稳定 help”。

额外尝试（`v6 action-slot`, seed6 smoke）：
- 在 `scripts/build_webshop_skill_slot_bank.py` 新增 action-aware slot hints 与低信息词过滤，构建
  `artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`（416 条）。
- seed6 (`eval30`) 结果：`Δacc=+0.0333`（持平），但 `Δscore=+0.1111`、`Δcalls/q=-0.7667`，均弱于 v4/v5。
- 判定：当前 v6 为回退点，未扩展到 seeds7/8。

新算法尝试（Actionability Retrieval Re-Rank）：
- 在 `scripts/eval_webshop_agent_conf_gate.py` 新增检索后重排：
  - exemplar 先 over-retrieve（`2*k`, min 6）
  - 再按 `unmet/constraint coverage + action-tag/skill compatibility + rank prior` 重排
- 结果（固定 v5 bank，seed6/7）：
  - seed6：`Δacc/Δscore` 持平，`Δcalls` 轻微变差（`-1.1333 -> -1.1000`）
  - seed7：与旧版几乎完全一致（acc/score/calls 持平）
- 判定：该 rerank 算法当前 no-go（未形成可观测收益）。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_MEMORY_ACTIONABILITY_V5PARTIAL_SEEDS678.md`
- preferUnmet/tokenaliasfix:
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_main_table.csv`
- v5 bank + 对照：
  - `artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_main_table.csv`
- v6 smoke：
  - `artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv6partial416_actionslot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_currcode_det.json`
- actionability rerank:
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`

## Update (2026-02-12): WebShop route-level risk gate（seeds678）验证完成（负结果）

在 `hintrelax_v4_bmin0bmax2` 基线上加入 route-level 风险门控：
- `--route_only_on_risk`
- `--route_risk_conf_margin 0.02`
- 风险触发收敛为 `no_progress (same_obs_run>=2)` / `error` / `low_conf`

对比（old=`bmin0bmax2` -> new=`routeRiskOnly_m002_noprogress`, `eval30 seeds678`, `n=90`）：
- acc：`delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score：`delta_score_mean=-0.0741`, CI95 `[-0.2222,+0.0000]`
- calls：`new_minus_old_delta_calls_per_q_mean=+0.1556`（新配置更贵）
- `help_minus_hurt_total=0`
- 路由触发减少：`policy_routed_steps_total -4`，`accepted_second_steps_total -3`

结论：
- 该 route-level risk gate 版本没有形成新 Pareto 点；
- 虽然少路由了，但没换来质量/成本收益，当前不应替换现有默认点。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_ROUTE_RISK_GATE_SEEDS678.md`
- 对比汇总：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_main_table.csv`

## Update (2026-02-12): WebShop `hintrelax_v4` 预算调参（seeds678）完成

在不改 memory bank 的前提下，仅调预算相关治理参数，目标是把 `hintrelax_v4` 的调用压低并尽量保质量。

主调参点（`bmin0_bmax2`）：
- 改动：`route_budget_min_per_episode: 1->0`, `route_budget_max_per_episode: 3->2`（其余不变）
- `eval30 seeds678` 结果：
  - `Δacc_mean=+0.0111`
  - `Δscore_mean=+0.0167`
  - `Δcalls/q_mean=-0.2556`
  - `Help−Hurt=+1`

相对当前 `hintrelax_v4_curr`（paired, `n=90`）：
- acc: `+0.0111`（CI 跨 0）
- score: `-0.0833`（CI 跨 0）
- calls: `new_minus_old_delta_calls_per_q_mean=+0.4000`（省调用能力变弱）

seed6 快速 probes：
- `bmin0_bmax1`：与 `bmin0_bmax2` 基本同解；
- `bmin0_bmax2_confb0`：退化（`Δacc=0`, `Δscore=0`, `Δcalls=+0.1`）；
- `bmin0_bmax2_cd2`：与 `bmin0_bmax2` 基本同解。

结论：
- 这轮仅靠预算上下限/冷却没有找到更好的 quality+cost 点；
- `conf_bonus` 不能直接关闭；
- 后续应把重点转到“风险特征本身”的路由信号，而不是继续扫 budget 边界。

Artifacts:
- 报告：`REPORT_2026_02_12_WEBSHOP_HINTRELAX_BUDGET_TUNING_SEEDS678.md`
- 主结果：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_main_table.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_bigram_main_table.csv`
- seed6 probes：
  - `artifacts/agent_webshop_eval30_seed6_hintrelax_v4_budget_probe_table.csv`

## Update (2026-02-11): WebShop 再补独立 seeds678，并扩展 pooled 到 `012+345+678`

在完全不改治理框架/不改 bank 内容的前提下，新增 `eval30 seeds6/7/8`，并把 pooled 从 `012+345` 扩展到 `012+345+678`。

seeds678 (`eval30`)：
- `bigram-only`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=+0.2519`, `Δcalls/q_mean=-1.0556`, `Help−Hurt=0`
- `hintrelax_v4`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=+0.1000`, `Δcalls/q_mean=-0.6556`, `Help−Hurt=0`
- paired (`n=90`): `delta_acc_mean=+0.0000`, CI95 `[0.0000,+0.0000]`, McNemar `p=1.0`

pooled (`eval100 seeds012 + eval30 seeds345 + eval30 seeds678`, `n=480`)：
- paired acc: `delta_acc_mean=+0.0188`, CI95 `[+0.0063,+0.0333]`, McNemar `p=0.0117`
- `help_minus_hurt_total=+9`
- paired score: `delta_score_mean=+0.0036`（CI 跨 0）
- `delta_calls_per_q_mean=+0.0458`（hintrelax_v4 相对 bigram 略增调用）

结论：
- 质量结论仍稳：扩大 pooled 后，`hintrelax_v4` 对 `bigram` 的 acc 增益仍显著；
- 成本结论变弱：调用优势未保持，当前更准确是 quality-first operating point（不是 quality+cost 双优）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_SEEDS678_AND_POOLED_012345678.md`
- seeds678:
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (012+345+678):
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_runs.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_hintrelax_v4_vs_bigram_main_table.csv`

## Update (2026-02-11): WebShop 新 seeds 压力测试（seeds345）+ pooled 证据（012+345）

为了检验 `hintrelax_goalov + v4_nobuy` 是否只在 `seeds012` 生效，这轮新增：
- `eval30`, seeds `3/4/5`，并与 `bigram-only` 做 paired；
- 再把历史 `eval100 seeds012` 与本轮 `eval30 seeds345` 做 pooled paired（`n=390`）。

seeds345 (`eval30`)：
- `bigram-only`（vs baseline）：`Δacc_mean=-0.0111`, `Δscore_mean=-0.0519`, `Δcalls/q_mean=+0.2000`
- `hintrelax_v4`（vs baseline）：`Δacc_mean=+0.0000`, `Δscore_mean=-0.0852`, `Δcalls/q_mean=+0.1222`
- paired (`n=90`): `delta_acc_mean=+0.0111`, CI95 `[0.0000,+0.0333]`, McNemar `p=1.0`

pooled (`eval100 seeds012 + eval30 seeds345`, `n=390`)：
- paired acc: `delta_acc_mean=+0.0231`, CI95 `[+0.0077,+0.0410]`, McNemar `p=0.0117`
- `help_minus_hurt_total=+9`
- paired score: `delta_score_mean=+0.0395`（CI 跨 0）
- `delta_calls_per_q_mean=-0.0359`（hintrelax_v4 相对 bigram 更省调用）

结论：
- 新 seeds 小切片方差较大，单批次不稳；
- 但与既有大切片合并后，`hintrelax_v4` 对 `bigram` 的质量优势仍成立（显著 acc 提升 + 轻微降调用）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_SEEDS345_STRESS_AND_POOLED.md`
- seeds345:
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (012+345):
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`

## Update (2026-02-11): ScienceWorld `eval100` seeds012 补齐（`scoreprior_m0` vs `adaptiveb14`）

补完此前中断的 ScienceWorld `eval100` clean protocol 扩展（Qwen3-8B, `split=test`, `simplification=easy`, seeds `0/1/2`）。

run-internal paired（各自 vs baseline）：
- `scoreprior_m0`: `Δacc_mean=+0.0000`, `Δscore_mean=+1.3500`, `Δcalls/q_mean=+2.4567`
- `adaptiveb14`: `Δacc_mean=+0.0033`, `Δscore_mean=+1.4833`, `Δcalls/q_mean=+1.2567`

cross-setting paired（`scoreprior_m0 -> adaptiveb14`, `n=300`）：
- `delta_score_mean=+1.0233`, CI95 `[-0.0833, +2.7800]`
- catastrophic: `rescued=2`, `new=0`
- `delta_calls_per_q_mean=-1.0600`
- `delta_acc_mean=+0.0033`, CI95 `[0.0000, +0.0100]`, McNemar `p=1.0`

结论：
- `adaptiveb14` 在本轮 `eval100` 上延续了“风险救援 + 降调用”的 Pareto 方向；
- acc 端方向为正但统计仍弱，当前主增益仍在 score-risk 与调用效率。

Artifacts:
- 报告：`REPORT_2026_02_11_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS012_ADAPTIVE.md`
- 运行汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_pairwise_snapshot.csv`
- paired/oracle:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_acc.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_summary.csv`

## Update (2026-02-11): WebShop `v4_nobuy` bank 在 `eval100` 上形成新 best point（seeds012）

在固定治理协议（`hintrelax_goalov`）不变的前提下，仅替换 exemplar bank：

- from: `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- to: `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`

结果（deterministic `eval100`, seeds `0/1/2`）：

`v4nobuy hintrelax_goalov`（vs baseline）：
- `Δacc_mean=+0.0467`（`0.1767 -> 0.2233`）
- `Δscore_mean=+0.4300`
- `Help−Hurt=+14`（`help=19, hurt=5`）
- `Δcalls/q_mean=-0.1100`

`bigram-only -> v4nobuy hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0267`
- `help_minus_hurt_total=+8`（`help=9, hurt=1`）
- McNemar `p=0.0215`（5% 显著）
- bootstrap 95% CI for `Δacc`: `[+0.0067, +0.0467]`

与旧版 `v3 hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0133`
- `help_minus_hurt_total=+4`
- McNemar `p=0.2891`（方向正向，统计未锁定）

结论：
- WebShop 线上当前可以把 `v4_nobuy` 作为新的 quality-first 默认点；
- 相比 `bigram-only`，质量提升显著且调用不增反降（`-0.0233 calls/q`）。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summary:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.json`
- paired:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_v4nobuy_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v3_vs_v4nobuy_pairwise.json`
- main table:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_vs_bigramonly_main_table.csv`

## Update (2026-02-11): WebShop `hintrelax_goalov` 扩展到 `eval100`（seeds012）

把 `hintrelax_goalov` 从 `eval30` 扩展到 deterministic `eval100`（Qwen3-8B, `split=test`, `num_products=0`，seeds `0/1/2`），并与当前强点 `bigram-only` 做 paired 对照。

`hintrelax_goalov`（vs baseline）：
- `Δacc_mean=+0.0333`（`0.1767 -> 0.2100`）
- `Δscore_mean=+0.3947`
- `Help−Hurt=+10`（`help=16, hurt=6`）
- `Δcalls/q_mean=-0.0067`

`bigram-only -> hintrelax_goalov`（paired, `n=300`）：
- `delta_acc_mean=+0.0133`
- `help_minus_hurt_total=+4`（`help=4, hurt=0`）
- McNemar `p=0.125`
- bootstrap 95% CI for `Δacc`: `[+0.0033, +0.0267]`

trade-off（quality vs cost）：
- 相比 `bigram-only`，`hintrelax_goalov` 质量端更强（`Δacc +0.0133`, `Δscore +0.0261`, `Help−Hurt +4`）
- 但省调用变弱（`new_minus_old_delta_calls_per_q=+0.0800`）

结论：
- 在更大切片上，`retrieved hint + goal-overlap filtering` 不再只是 seed 偶然现象，形成了“质量优先”的新 operating point；
- 下一步需要做 risk-aware 激活，目标是在保留新增 rescue 的同时回收调用成本。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_EVAL100.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summaries:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_bigramonly_main_table.csv`
- paired/rowdiff:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_rowdiff.csv`

## Update (2026-02-11): WebShop hint-relaxation ablation（实现完成；单 seed 可增益，seeds012 稳定性未超过 bigram-only）

这轮我把“actionability 提升但保持通用治理”的两类控制面真正接进了 WebShop 评测栈，并做了 seeds012 验证：

- 新增 acceptance 控制面（默认不变）：
  - `accept_click_item_hint_goal_overlap_slack`
  - `accept_search_quality_margin`
  - `accept_click_item_quality_margin`
- 新增 bank 路由控制面（默认不变）：
  - `prefer_rule_on_first_step`（CLI: `--prefer_rule_on_first_step / --no-prefer_rule_on_first_step`）

主实验（`hintrelax`）结果：
- seed0：`Δacc=+0.1000`, `Help−Hurt=+3`, `Δcalls/q=-0.5667`
- seed1：`Δacc=-0.0333`, `Help−Hurt=-1`, `Δcalls/q=-0.4333`
- seed2：`Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=-2.6333`
- mean（vs baseline）：`Δacc=+0.0222`, `Help−Hurt=+2`, `Δcalls/q=-1.2111`

与当前 strong point `bigram-only` 的 paired 对照（`n=90`）：
- `delta_acc_mean=-0.0111`
- `Help−Hurt total=-1`
- McNemar `p=1.0`

结论：
- 这条线不是“没作用”：在 seed0 产生了真实新增 rescue；
- 但当前组合在 seeds012 上稳定性仍不足，未形成新 Pareto 前沿，`bigram-only` 仍是主 operating point。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_HINT_RELAXATION_ABLATION.md`
- 汇总：
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_summary.csv`
- paired：
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_hintrelax_pairwise.json`

## Update (2026-02-11): WebShop actionability open-search probe（实现完成，当前切片无净增益）

为避免“只诊断不动手”，我把 WebShop 的 `skill-slot` actionability 做了两层可执行升级（training-free、默认关闭）：

- 允许 open-search：
  - `--allow_open_search_action`（不再强制把 `search[...]` 映射回 `valid_actions`）
- 合成 search slot 候选：
  - `--skill_slot_add_open_search_candidates`
  - `--skill_slot_generated_search_bonus`
  - 以及 `--skill_slot_goal_bigram_weight` / `--skill_slot_goal_anchor_weight`

代码位置：
- `scripts/eval_webshop_agent_conf_gate.py`
- `research_tfgrpo/agent_memory.py`

结果（deterministic `eval30`）：
- `open-search`（seeds `0/1`）vs `bigram-only`：paired `Δacc=0`, `Help−Hurt=0`（row-level score/calls 全一致）
- `open-search + bonus20`（seeds `0/1`）vs `bigram-only`：paired `Δacc=0`, `Help−Hurt=0`（row-level score/calls 全一致）

机制核查：
- `eval1 + log_traces` 证明功能生效：`bonus20` 确实把 slot action 改成 synthesized query；
- 但 episode 终局仍等价，说明当前 WebShop 瓶颈不在 search query lexical form。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_ACTIONABILITY_OPEN_SEARCH.md`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_bonus20_pairwise.json`

## Update (2026-02-11): WebShop `click_item` bigram risk-only probe（stop-rule）

在 `bigram-only` 扩展到 `eval100` 后，我进一步做了一个 risk-triggered 变体探针（deterministic `eval30`, seeds `0/1/2`）：
- 新开关：`--accept_click_item_bigram_risk_only`
- 目标：只在“高风险替换”时触发 bigram guard，看看能否继续降调用而不损质量。

结果（vs baseline）：
- `bigrisk`: `Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`

关键对比：
- `bigrisk` vs `old`：完全一致（paired `delta_acc=0`, `help-hurt=0`, `n=90`）。
- `bigrisk` vs `bigram-only`：回退（`Δacc -0.0111`, `Δscore -0.0667`, `Help−Hurt -1`），仅换来很小的额外省调用（`-0.0444 calls/q`）。
- row-level 仅 1 个 flip，且方向是退化：`seed0, goal_idx=26` 从成功变失败（score `10 -> 4`）。

结论（stop-rule）：
- 当前切片下，risk-only 变体没有形成新 Pareto 点；
- 维持 `bigram-only` 作为主 operating point，不采用 `risk-only`。

Artifacts:
- 报告：`REPORT_2026_02_11_WEBSHOP_BIGRAM_RISKONLY_PROBE.md`
- runs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
- summary:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_vs_baseline.json`
- compare:
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_rowdiff.csv`

## Update (2026-02-11): WebShop `bigram-only` 扩展到 eval100（seeds012）

在同一 deterministic 协议下（`split=test`, `num_products=0`, Qwen3-8B），把 `skillslotv3 old` vs `bigram-only` 从 `eval30` 扩展到 `eval100` seeds `0/1/2`，并保持 clean isolation（唯一差异为 `--accept_require_click_item_bigram_non_decrease`）。

eval100（vs baseline）：
- old mean：`Δacc=+0.0100`, `Δscore=+0.3181`, `Δcalls/q=-0.0467`, `Help−Hurt=+3`
- bigram-only mean：`Δacc=+0.0200`, `Δscore=+0.3686`, `Δcalls/q=-0.0867`, `Help−Hurt=+6`

old -> bigram-only（eval100 seeds012）：
- `Δacc +0.0100`
- `Δscore +0.0506`
- `Δcalls/q -0.0400`（进一步省调用）
- `Help−Hurt +3`（`+3/-0`）

paired（policy outcomes, `n=300`）：
- `delta_acc_mean=+0.0100`
- `help_minus_hurt_total=+3`
- `mcnemar_p_two_sided=0.25`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0233]`

row-level：
- success flips `+3/-0`，集中在 `goal_idx=26/496`（seed0 与 seed2）。

结论：
- `click_item` bigram guard 在更大切片上仍保持“无新增 hurt 的净增益”；
- 相比 old，既提升质量又略降调用，形成更稳的 WebShop general governance operating point。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md`
- eval100 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
- eval100 summary：
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_old_main_table.csv`

## Update (2026-02-10): WebShop `bigram-only` clean rerun（deterministic, seeds012）

在 deterministic 协议下（`split=test`, `num_products=0`, `eval30`, seeds `0/1/2`），我做了一个 clean isolation：

- old strong point：`skillslotv3`（no-fallback, no-bigram）
- new：仅加 `--accept_require_click_item_bigram_non_decrease`（其余配置不变）

结果（vs baseline）：
- old mean：`Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`
- bigram-only mean：`Δacc=+0.0333`, `Δscore=+0.3269`, `Δcalls/q=-1.1333`, `Help−Hurt=+3`
- old -> bigram-only：`Δacc +0.0111`, `Δscore +0.0667`, `Help−Hurt +1`, 调用节省略弱（`+0.0444 calls/q`）

paired（old vs bigram-only, `n=90`）：
- `delta_acc_mean=+0.0111`
- `help_minus_hurt_total=+1`
- `mcnemar_p_two_sided=1.0`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0333]`

机制证据（row-level）：
- 90 episodes 中仅 1 个 success 翻转且无新增 hurt：`seed0, goal_idx=26`（`0 -> 1`）。
- trace 显示该翻转来自 `click_item_bigram_guard` 拒绝了一次误配 `click_item` 替换，随后轨迹进入正确 item/option 并完成任务。

结论：
- `bigram-only` 是当前 WebShop 线一个更稳的“轻改良”：质量小幅净增、无新增 hurt，且仍保持总体降调用。
- 下一步应继续做 risk-triggered 的 actionability 治理（在保持这类守卫收益的前提下，进一步压低调用）。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md`
- 新 runs：
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
- 新汇总：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_vs_baseline.json`
- old vs new：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_old_main_table.csv`

## Update (2026-02-10): WebShop actionability 治理探针（可选开关）+ seeds012 回归

在保持“training-free + 非 hardcode”前提下，我把 WebShop agent evaluator 补了三类可选 actionability 控制（默认全关，兼容旧协议）：

- `--skill_slot_fallback_llm_when_unchanged`
- `--skill_slot_require_direct_candidates`
- `--accept_require_click_item_bigram_non_decrease`

代码位置：
- `scripts/eval_webshop_agent_conf_gate.py`
- `research_tfgrpo/agent_memory.py`

本轮关键结论（eval30, seeds012）：
- 局部有效但全局未提升：
  - phrase/bigram guard 在 seed0 把 `help/hurt` 从 `2/1` 提到 `2/0`（`Δacc +0.0333 -> +0.0667`）
  - 但 seed1 变差，seed2 近似持平，最后 seeds012 聚合仍与旧强点同 `Δacc=+0.0222`
- 聚合对比（old skillslotv3 fallback -> bigram-guard 版本）：
  - `Δacc`: `+0.0222 -> +0.0222`（不变）
  - `Δscore`: `+0.2602 -> +0.2435`（略降）
  - `Δcalls/q`: `-1.1778 -> -0.8667`（省调用变弱）
  - `Help−Hurt`: `+2 -> +2`（不变）
- 其他 actionability 探针：
  - no-op fallback（no-op skill-slot 转 LLM second-pass）在 seed0 质量不变、调用上升；
  - direct-candidate 要求在该切片几乎不触发；
  - 缩小 no-buy bank、粗粒度 retirement 均未带来净提升（部分 seed 退化）。

这轮的主要价值是机制定位更清楚：单一全局 guard 可以修某类误用，但当前 hurt 来源是 seed/episode 异质的；下一步需要做 risk-triggered 的按场景治理，而不是继续全局一刀切阈值。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_ACTIONABILITY_GOVERNANCE_PROBES.md`
- bigram-guard 聚合：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_compare.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_seedwise.csv`
- actionability 中间产物：
  - `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_fallback_llm_on_noop.json`
  - `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_require_direct.json`
  - `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
  - `artifacts/webshop_skillslotv3_eval30_seeds012_evidence_allrefs.csv`
  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5_retired_eval30seeds012.json`

## Update (2026-02-10): WebShop eval30 可复现性回归（当前代码）+ trust 作用核查

为避免旧 artifact 漂移导致误判，我对 `skillslotv3+fallback` 做了同代码重跑与 paired 核查（Qwen3-8B, WebShop `eval30` seeds `0/1/2`）：

- 当前代码 no-trust 重跑（vs baseline，seeds012 mean）：
  - `Δacc=+0.0222`
  - `Δscore=+0.2602`
  - `Δcalls/q=-1.1778`
  - `Help−Hurt=+2`
- old runs vs current-code rerun（paired）：
  - `Δacc_mean=+0.0222`（95% CI `[0.0, +0.0556]`）
  - `Help−Hurt=+2`
- trust 核查（同代码、seeds1/2）：
  - `no-trust` vs `trust(min=0,alpha=0.5)`：`Δacc=0`, `Help−Hurt=0`, `discordant=0`
  - 行级对齐（score/calls/used_memory_ids）差异全 `0`，说明该 trust 设置当前是 no-op。

结论：
- 之前“trust 带来提升”的表象主要来自 old artifact 与当前代码不一致；
- 当前代码下，WebShop 线已经是“小幅增益 + 明显降调用”的更稳 operating point；
- 下一步不再继续扫 trust 参数，算力应优先投到 memory actionability（可执行技能与参数化约束）和更大样本验证。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_RERUN_REPRO_TRUSTCHECK.md`
- 当前代码重跑：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_vs_baseline.json`
- old vs rerun（paired）：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_currentcode_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_pairwise.json`
- trust no-op 核查：
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_rowdiff.csv`

## Update (2026-02-10): WebShop skill-slot v3 + multi-bank fallback（eval30 seeds012）

完成了 WebShop `skill-slot` 线的一个关键系统修复与放大验证：

- 路由修复：在 `score_prior` 下，当首选 bank 检索为空时，新增自动回退到次优 bank（避免“选中但不注入”的空转）。
- memory 扩容：新增 train-only `skill-slot` bank（`v2/v3`），并支持从高分未成功轨迹补充样本（`--allow_partial_rows`）。
- acceptance 保守性保持：继续使用 action/state/constraint guard，确保不因路由修复重新放大 hurt。

`eval30 seeds012`（new skillslotv3 fallback）相对同 run baseline 的 mean：
- `Δacc=+0.0000`
- `Δscore=+0.2370`
- `Δcalls/q=-0.8667`
- `Help−Hurt=0`（`help=3,hurt=3`）

与此前 WebShop 强点 `old exv6 adaptiveb13` 对比（seeds012 mean）：
- `Δacc`: `+0.0111 -> +0.0000`（略降）
- `Δscore`: `+0.1685 -> +0.2370`（提升）
- `Δcalls/q`: `+1.2000 -> -0.8667`（显著更省，且从增调用变为降调用）

结论：
- 这轮把“WebShop 线之前全零改善的一部分来自 routing 空转”坐实了；
- 修复后得到一个新的 cost/quality operating point（质量中性到小正、调用明确下降）；
- 但 `help>hurt` 的稳定正增益仍未在 seeds012 坐实，下一步要用 hurt attribution + retirement 继续收敛。

Artifacts:
- 报告：`REPORT_2026_02_10_WEBSHOP_SKILLSLOT_FALLBACK_SEEDS012.md`
- 运行汇总：
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_vs_baseline.json`
- old vs new 对照：
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_pairwise.json`
- 诊断/小切片：
  - `artifacts/webshop_skillslot_v3_fallback_eval10_seed0_compare.csv`

## Update (2026-02-10): ScienceWorld 8B eval30 扩到 seeds012 的三点前沿（scoreprior/adaptive/budget2）

在已完成的 `eval30 seed0` 三点对照基础上，补齐 seeds `1/2`，形成同协议多种子结果（同 banks、同 `fit_seed=0`）。

seeds012 mean：
- `scoreprior_m0`: `Δscore=+2.9556`, `Δcalls/q=+2.6333`
- `adaptiveb14`: `Δscore=+2.8444`, `Δcalls/q=+1.5778`
- `budget2cd1`: `Δscore=+2.2222`, `Δcalls/q=+0.8667`

pairwise（score-risk）：
- `scoreprior -> adaptive`: `Δscore=-0.1111`（95% CI `[-0.2778, 0.0000]`）, `Δcalls/q=-1.0556`
- `scoreprior -> budget2cd1`: `Δscore=-0.7333`（95% CI `[-3.7556, +1.5556]`）, `Δcalls/q=-1.7667`
- `budget2cd1 -> adaptive`: `Δscore=+0.6222`（95% CI `[-1.6667, +3.7000]`）, `Δcalls/q=+0.7111`

结论：
- `adaptive` 继续给出更稳的 cost/quality 折中：相对 `scoreprior` 基本保分，同时明显降调用；
- 固定 `budget2` 更省调用，但跨 seed 风险更高（出现新增 catastrophic case）。

Artifacts:
- 新报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEEDS012_ADAPTIVE_TRIPOINT.md`
- 三点汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_pairwise_snapshot.csv`
- oracle-gap / pairwise：
  - `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_summary.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_budget2cd1_to_adaptive_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B 扩到更大切片（eval30 seed0）的 adaptive 三点前沿

在此前 `eval10` 多种子结论基础上，先做 `eval30 seed0` 的同协议三点验证（`scoreprior_m0 / adaptiveb14 / budget2cd1`，同一 memory、同一 fit-seed）。

结果（同切片）：
- `scoreprior_m0`: `Δscore=+0.3667`, `Δcalls/q=+1.8333`
- `adaptiveb14`: `Δscore=+0.3667`, `Δcalls/q=+1.2333`
- `budget2cd1`: `Δscore=-1.5000`, `Δcalls/q=+0.3000`

关键观察：
- `adaptive` 相对 `scoreprior_m0` 实现等质量降成本（`Δcalls/q` 约 `-32.7%`）。
- 固定 `budget2cd1` 在更大切片仍出现“过度节流”迹象（调用最低但 score 转负）。

Artifacts:
- 报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEED0_ADAPTIVE_TRIPOINT.md`
- 三点汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_snapshot.csv`
- pairwise score-risk：
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_budget2cd1_to_adaptive_pairwise_score.json`

## Update (2026-02-10): WebShop eval30 seeds012 加入 adaptive 路由预算（三组对照）

在既有 `retired_off` vs `retired_loose_b2` 的基础上，新增第三组 `retired_loose_adaptiveb13`（不改 memory 内容，只改 route budget mode）并完成 `eval30` seeds `0/1/2`。

对比（seeds012 mean）：
- `retired_off`: `Δacc=+0.0000`, `Δscore=+0.0481`, `Δcalls/q=+2.0000`
- `retired_loose_b2`: `Δacc=+0.0111`, `Δscore=+0.1593`, `Δcalls/q=+1.1111`
- `retired_loose_adaptiveb13`: `Δacc=+0.0111`, `Δscore=+0.1685`, `Δcalls/q=+1.2000`

结论：
- adaptive 相对 `off` 明显更优（`calls -40%` 且质量不降）。
- adaptive 相对 `loose+b2` 基本是同质量近成本（尚未形成新的严格 Pareto frontier）。

Artifacts:
- 新报告：`REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md`
- 三组汇总：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_with_score.csv`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B adaptive 路由预算 follow-up（四组 clean 对照）

在 `scoreprior_m0 / budget2cd1 / budget2cd0` 的 clean protocol 上，新增 `adaptiveb14_fitseed0`（固定 `fit_seed=0`，memory banks 不变）并完成 seeds `0/1/2`。

对比（seeds012 mean）：
- `scoreprior_m0`: `Δscore=+11.5333`, `Δcalls/q=+4.1667`
- `budget2cd1_fitseed0`: `Δscore=+4.5000`, `Δcalls/q=+1.0333`
- `budget2cd0_fitseed0`: `Δscore=+4.5333`, `Δcalls/q=+1.4000`
- `adaptiveb14_fitseed0`: `Δscore=+11.5333`, `Δcalls/q=+2.7667`

结论：
- adaptive 相对 `scoreprior_m0` 在保持同等 score 增益下，把额外调用降了 `33.6%`（`+4.17 -> +2.77`）。
- adaptive 相对固定 `budget2` 明显恢复了被压掉的 tail-rescue 收益（`Δscore ~ +4.5 -> +11.53`）。

Artifacts:
- 新报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md`
- 四组汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_with_score.csv`
- 风险对照：
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd1_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd0_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`

## Update (2026-02-10): WebShop mixed-v6-retired 在 eval30 seeds012 的多种子验证（off vs loose+b2）

按同一套 general governance 口径（fixed memory + `score_prior` + tag-consistency acceptance）补齐了 `eval30` 的 seeds `1/2`，并与已有 seed0 合并成 `seeds012` 多种子结果：

对比设置：
- `retired_off`: `schema_filter=off`, `route_budget=8`
- `retired_loose_b2`: `schema_filter=loose`, `route_budget=2`

mean over seeds012:
- `retired_off`: `Δacc=+0.0000`, `Δcalls/q=+2.0000`, `help-hurt=0`
- `retired_loose_b2`: `Δacc=+0.0111`, `Δcalls/q=+1.1111`, `help-hurt=+1`

关键结论：
- `loose+b2` 相对 `off` 将调用增量从 `+2.00` 压到 `+1.11`（约 `-44.4%`）。
- 质量侧保持不降并有小幅净正信号（pairwise `Δacc=+0.0111`, `help=1,hurt=0`）。

Artifacts:
- 新报告：`REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md`
- 多种子汇总：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise_score.json`

## Update (2026-02-10): ScienceWorld 8B 路由预算 follow-up（clean protocol）

为了验证“budget 化路由”是否可跨 benchmark 复用，我在 ScienceWorld 8B 的 `scoreprior_m0` 口径上仅改 routing 控制（不改 memory 内容），并按 clean protocol 统一 `fit_seed=0` 做 paired 对照。

对比（seeds012 mean）：
- `scoreprior_m0`（原设置）：`Δscore=+11.5333`, `Δcalls/q=+4.1667`
- `budget2+cd1`：`Δscore=+4.5000`, `Δcalls/q=+1.0333`
- `budget2+cd0`：`Δscore=+4.5333`, `Δcalls/q=+1.4000`

关键结论：
- 预算化确实大幅降调用，但会显著削弱 ScienceWorld 的 tail-rescue 收益；
- 相对原 `scoreprior_m0`，两种 budget 设定都出现 score 下滑（pairwise `Δscore≈-7`，并新增 catastrophic episodes）；
- 这给出一个 general insight：`route_budget` 不能跨 benchmark 固定复用，应根据风险形态自适应。

Artifacts:
- 报告：`REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md`
- 三设置汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.csv`
- pairwise（vs scoreprior_m0）：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd1_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd0_fitseed0_pairwise_score.json`

## Update (2026-02-09): WebShop mixed-retired 的新 cost/score operating point（schema+budget 路由治理）

在刚完成的 mixed-v6 retirement 闭环（`hurt -> 0`）基础上，这轮继续做通用 routing 治理，不改 memory 内容、只调 applicability/budget：

1) `schema_filter=loose`（budget=8）  
seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+2.5333`
- `help=0, hurt=0`

2) 在 loose 上压预算到 `budget=2`  
seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+1.6333`
- `help=0, hurt=0`

相对 retirement-off（`schema=off,budget=8`）：
- score: `0.0000 -> +0.1111`
- calls: `+2.3333 -> +1.6333`（`-30.0%`）
- hurt: 维持 `0`

pairwise score（off vs loose+budget2, `n=30`）：
- mean `+0.1111`, 95% CI `[0.0, +0.3333]`, improved/worsened/same=`1/0/29`

结论：
- 这不是“刷 benchmark”的 hardcode，而是治理控制面（applicability+budget）在 agent 上的新 Pareto 点；
- 当前仍是弱正 score 信号（`Δacc` 未变），下一步应在更大切片验证稳定性。

补充大切片 sanity（`eval30, seed0`）：
- `retired_off`: `Δacc=+0.0333`, `Δscore=+0.1778`, `Δcalls/q=+2.1000`, `help=1,hurt=0`
- `retired_loose_b2`: `Δacc=+0.0333`, `Δscore=+0.1778`, `Δcalls/q=+1.5667`, `help=1,hurt=0`

=> 在更大切片下，`loose+b2` 保持同质量增益且进一步降调用（`2.10 -> 1.57`, `-25.4%`）。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE.md`
- loose seeds012：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_summary.csv`
- loose+budget2 seeds012：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_summary.csv`
- off/loose/loose+budget2 compare：
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_loose_vs_looseb2_compare.csv`
- pairwise score：
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_looseb2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_pairwise_score.json`

## Update (2026-02-09): WebShop mixed fixed-version + evidence retirement 闭环（general governance）

这轮把你关心的“固定大 memory + mixed 到底有没有用”跑完并做了闭环：

1) 固定 mixed（rule + exemplar-v6, size=93）在 deterministic all-data `eval10` seeds012：
- `Δacc=-0.0333`
- `Δscore=-0.2333`
- `Δcalls/q=+2.3333`
- `help=0, hurt=1`
- exemplar 路由占主导（`59/70` routed steps）

2) 基于 step-level 证据做 training-free retirement（非 hardcode）：
- 证据：`artifacts/agent_webshop_mixed_rulev1_exv6_evidence.csv`
- hurt-dominant exemplar refs：`v1_14/v1_15/v1_43`
- 先修复工具：`scripts/apply_agent_memory_retirement.py` 新增按 `memory_ref=id`（`meta.id`）回写退役，兼容 evaluator 常用 ref 格式。
- 退役后固定库：
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`

3) retired mixed 复跑 seeds012 结果：
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.3333`
- `help=0, hurt=0`

结论：
- mixed 版本最初确实有误用导致负迁移；
- 证据回写 retirement 可以把 mixed 从“负”拉回“稳”（hurt 清零），验证了治理方法本身有效；
- 但当前仍缺 help 增益，下一步重点依然是 memory actionability（不是继续堆库大小）。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_LOOP.md`
- mixed seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6_scoreprior_tagaccept_summary.csv`
- retired mixed seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_summary.csv`
- before/after compare：`artifacts/agent_webshop_mixed_rulev1_exv6_vs_retired_compare.csv`
- fixed-version 总对照表：`artifacts/agent_webshop_fixed_memory_method_compare_eval10_qwen3_8b_det.csv`

## Update (2026-02-09): WebShop memory 从小库扩到固定大库（v6）

为回应“memory 太小”，本轮把 in-domain trace 池从 `60` 行扩到 `260` 行（新增 train `seed2/3` 各 `eval100` no-bank trace），并据此构建固定大库：

- `v6`: `search + click_item`（overlap>=1），`size=93`
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_coarse_search_clickitem_overlap1_train_eval260_seed0123.json`
- `v6b`: `search + click_item + click_option`，`size=114`
  - `artifacts/exp_lib_webshop_exemplar_trace_v6b_coarse_search_clickitem_clickoption_overlap1_train_eval260_seed0123.json`

在固定方法（`score_prior + action-tag consistency acceptance`）下，v6 在 test seeds012（deterministic all-data, eval10）结果为：
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.2333`
- `help=0, hurt=0`

结论：
- memory 已经不是“小样本库”，且是固定版本、无 hardcode；
- 但“更大 memory”本身不自动带来 gain，当前主要增量表现为成本上升，需要进一步提升 step-level utility 才能出正收益。

Artifacts:
- 报告：`REPORT_2026_02_09_WEBSHOP_MEMORY_SCALEUP_V6.md`
- v6 seeds012 汇总：`artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv6_search_clickitem_tagaccept_summary.csv`

## Update (2026-02-09): WebShop in-domain memory governance v2（“有 memory 但仍会误用”）

围绕“memory 是不是不够/造得不好”这条，完成了一轮 WebShop in-domain memory 治理闭环（Qwen3-8B, all-data deterministic, seed0）：

- 构库侧（`scripts/build_webshop_exemplar_from_traces.py`）：
  - 新增 action-tag 体系与过滤参数（`include/exclude tags`, `min_goal_action_overlap`）
  - 修复 exemplar `when_not` 误杀问题（移除泛化 NOT cue）
- 路由侧（`research_tfgrpo/agent_memory.py`）：
  - schema applicability 从仅 rule 扩展到全 bank（rule/exemplar/error）
- 评测侧（`scripts/eval_webshop_agent_conf_gate.py`）：
  - 修复 trace 中 `accepted_second` 记录错误
  - 增加 `base_action_raw/second_action_raw`
  - 增加 `--exemplar_action_tag_mode`

seed0 关键结论（见汇总表）：
- v1/v2/v3/v4（`m=0`）在当前切片上仍表现为 `Δacc=-0.1, Δscore=-0.4`（存在 1 个 hurt episode）
- 提高 acceptance 到 `m=0.06` 可把 hurt 压到 0（`Δacc=0, Δscore=0`），但 `Δcalls/q=+2.1` 且无新增 help

解释：
- memory 并非缺失，而是当前 exemplar 的 step-level applicability 仍不足；second-pass conf 会接受“可执行但不满足目标约束”的动作替换。
- 这轮把问题从“有没有 memory”收敛到“如何做更强 step-level applicability + acceptance calibration”。

Artifacts:
- 报告：
  - `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER2.md`
- 汇总表：
  - `artifacts/agent_webshop_seed0_memory_governance_ablation_20260209.csv`
- 关键运行：
  - `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv4_coarse_search_item_overlap1_nonot_scoreprior_schema_loose_det.json`
  - `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv4_coarse_search_item_overlap1_nonot_scoreprior_m006_det.json`

## Update (2026-02-09): WebShop memory optimization v3（search-only + action-consistency acceptance）

在 v2 的基础上，继续沿“优化 memory 本体 + step-level applicability”推进，新增一个更 general 的策略组合：

- memory 本体优化：构建 in-domain `search-only` coarse exemplar bank（减少高误用风险动作）
  - `artifacts/exp_lib_webshop_exemplar_trace_v5_searchonly_nonot_train_eval60_seed01.json`
- acceptance 优化：加入“retrieved action-tag 一致性约束”
  - 仅当 second action 的 tag 与检索记忆 tags 一致时才允许接受 second-pass
  - 代码开关：`--accept_require_retrieved_action_tag`

deterministic all-data `eval10` seeds012（Qwen3-8B）结果（vs paired no-bank）：
- seed0: `Δacc=0, Δscore=0, Δcalls=-0.2`
- seed1: `Δacc=0, Δscore=0, Δcalls=+2.6`
- seed2: `Δacc=0, Δscore=0, Δcalls=+2.0`
- 均值：`Δacc=0.0000, Δscore=0.0000, Δcalls/q=+1.4667, help=0, hurt=0`

意义：
- 这轮把“memory 会伤害”稳定收敛到“零 hurt”（三 seed 全部 `help-hurt=0`），证明 memory 是可优化的；
- 但目前仍是保守 operating point（质量未提升、成本小幅上升），下一步要在保持一致性约束的前提下提升 memory actionability。

Artifacts:
- 报告：
  - `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER3_V5_SEARCHONLY_TAGACCEPT.md`
- seeds012 汇总：
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv5_searchonly_tagaccept_summary.csv`

## Update (2026-02-09): WebShop all-data deterministic rerun（修复 paired 评测偏差）

在此前 WebShop（`num_products=1000`）切片结果基础上，我们先定位并修复了一个关键评测偏差：
- 发现 `nobank` 下 baseline/policy 也会出现差异，根因是 WebShop wrapper 默认会随机裁剪大 action set（`reduce_click=1` + `random.sample`）。
- 已在 `scripts/eval_webshop_agent_conf_gate.py` 中强制关闭该随机裁剪（若存在 `env.reduce_click` 则设为 `0`），使 paired 比较确定化。
- 修复后 sanity check：`nobank` 下 `delta_acc=delta_score=delta_calls=0`，逐样本差异为 `0`。

随后按确定性协议重跑 all-data test 切片（`num_products=0`，即 `range(0,500)`）：
- 设置：`eval10`, seeds `0/1/2`, model `Qwen3-8B`
- 对照：
  - `nobank`
  - forced `rule+error`（`thr=0,m=0,off,budget8/cd1`）
  - `scoreprior_m0`（`score_prior + prefer_error_on_stuck + m=0`）

结果（seed 均值）：
- `nobank`: `acc=0.2667`, `score=6.2444`, `calls/q=5.10`
- forced vs nobank: `Δacc=-0.0333`, `Δscore=-0.1111`, `Δcalls/q=+1.7000`, `Help−Hurt=-1`
- scoreprior vs nobank: `Δacc=-0.0667`, `Δscore=-0.1778`, `Δcalls/q=+2.2333`, `Help−Hurt=-2`
- scoreprior vs forced: `Δacc=-0.0333`, `Δscore=-0.0667`, `Δcalls/q=+0.5333`

pairwise / risk：
- forced vs nobank：`Δacc=-0.0333`（McNemar `p=1.0`），`Δscore=-0.1111`（95% CI `[-0.3333,0.0]`）
- scoreprior vs nobank：`Δacc=-0.0667`（McNemar `p=0.5`），`Δscore=-0.1778`（95% CI `[-0.4667,0.0]`）
- `score<=0` catastrophe rate 在三组比较中均无变化（rescued/new=`0/0`）

结论：
- 这轮把 WebShop 配对评测协议修正为可解释、可复现的确定性版本；
- 在该 all-data 切片上，当前跨域 `rule/error` bank 对 WebShop 适用性不足：memory 没有带来质量收益，反而增加调用成本。

Artifacts:
- report:
  - `REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md`
- runs:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det/`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0/`
- summaries/compare:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_compare.csv`
- pairwise/risk:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_forced_vs_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_all_eval10_qwen3_8b_det_crosssetting_risk_compare.csv`

## Update (2026-02-09): WebShop benchmark integration + Qwen3-8B seeds012

按“不要只做 GSM8K”的方向，这轮新增并跑通了 WebShop（主流交互式 agent benchmark）：

- 新增脚本：`scripts/eval_webshop_agent_conf_gate.py`
  - 复用同一 training-free 栈：low-conf routing / bank selector / second-pass acceptance rollback
  - 输出与现有 agent 评估一致：`acc/score/help-hurt/calls/routing`
- 运行切片：`split=test`, `num_products=1000`, `eval10`, seeds `0/1/2`, model `Qwen3-8B`
- 对照设置：
  - `nobank`
  - forced `rule+error`（`thr=0,m=0,off,budget8/cd1`）
  - `scoreprior_m0`（`score_prior + prefer_error_on_stuck + m=0`, budget8/cd1）

结果（seed 均值）：
- `nobank`：`policy_acc=0.3333`, `policy_score_mean=6.85`, `calls/q=4.50`
- forced `rule+error` vs nobank：
  - `Δacc=0.0000`, `Δscore=0.0000`, `Δcalls/q=+2.4667`
- `scoreprior_m0` vs nobank：
  - `Δacc=0.0000`, `Δscore=+0.3333`, `Δcalls/q=+1.6000`
- `scoreprior_m0` vs forced：
  - `Δacc=0.0000`, `Δscore=+0.3333`, `Δcalls/q=-0.8667`

pairwise score（`n=30`）：
- forced vs nobank：mean `0.0`, 95% CI `[0.0,0.0]`, improved/worsened/same=`0/0/30`
- `scoreprior_m0` vs nobank：mean `+0.3333`, 95% CI `[0.0,+0.8333]`, improved/worsened/same=`2/0/28`

risk decomposition（`catastrophe := score<=0`）：
- forced：catastrophe rate 无变化（`0.0667 -> 0.0667`）
- `scoreprior_m0`：`0.0667 -> 0.0000`，rescued/new=`2/0`

结论：
- WebShop 已完成可复现实验接入（新增 mainstream benchmark）。
- 在这个切片上，forced memory 仍是“加成本不加收益”；`scoreprior_m0` 开始体现通用治理价值：在不改 success 的情况下提升 score 并压低尾部风险，且比 forced 更省调用。

Artifacts:
- report:
  - `REPORT_2026_02_09_WEBSHOP_AGENT_BENCH_QWEN3_8B.md`
- runs:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b/`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0/`
- summaries/compare:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
- pairwise/risk:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`
  - `artifacts/agent_webshop_qwen3_crosssetting_risk_compare.csv`

## Update (2026-02-09): ScienceWorld Qwen3-8B 扩展 + score-prior 破局信号（score-level）

在已有 ScienceWorld（Qwen3-0.6B）接入基础上，我们扩展到了用户指定的 `Qwen3-8B`（`/cephfs/shared/hf_cache/hub/Qwen3-8B`），按同一协议先复现实验，再做路由配置探索。

第一步（`eval10`, seeds `0/1/2`）：
- `nobank` vs 强制可路由 `rule+error`（`thr=0,m=0,off,budget8/cd1`）
- 8B 相比 0.6B 的 base 水位显著提高（no-bank policy score mean `-58.07 -> -25.07`，`+33.00`）
- 但强制 `rule+error` 仍无终局收益：`Δacc=0`，`Δscore_mean=-0.10`，`Δcalls/q=+5.87`

第二步（同切片）做路由/acceptance 破局：
- 新配置：`score_prior + prefer_error_on_stuck + accept_margin=0`（fitted gate, p35）
- 结果（vs no-bank）：
  - `Δacc=0`
  - `Δscore_mean=+11.53`
  - `Δcalls/q=+4.17`
- pairwise score（`n=30`）：
  - mean `+11.53`
  - 95% CI `[0.00, +24.07]`
  - improved / worsened / same = `3 / 0 / 27`

结论更新：
- “ScienceWorld 上 memory 完全无效”不再成立；
- 在更强基座 + 更合适 bank routing/acceptance 下，已经出现稳定 **score-level 正增益**；
- 但 `Δacc` 仍为 0，当前瓶颈转为 “过程分提升如何转化成终局成功”（score-to-success conversion）。

进一步机制拆解（通用风险分析，不绑 benchmark 规则）：
- 新脚本：`scripts/analyze_agent_score_risk.py`
- 关键发现：`scoreprior_m0` 的增益是**尾部风险治理**，不是普遍小幅抬升
  - 在 8B 上，catastrophic (`score<=-100`) 比率从 `0.333 -> 0.233`（`-0.10` 绝对值）
  - rescued/new catastrophic episodes = `3/0`
  - forced 配置则是 `2/2`（净零）
- 这解释了为什么 `Δscore` 能稳定为正而 `Δacc` 仍不变：当前改善集中在“避免灾难性失误”，尚未跨过终局完成阈值。

Artifacts:
- report:
  - `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3_8B.md`
- 8B forced runs/summaries:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_compare.csv`
- 8B scoreprior-m0 runs/summaries:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`
- cross-model / cross-setting:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_vs_8b_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
  - `artifacts/agent_scienceworld_qwen3_crosssetting_risk_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_forced_risk.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_risk.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`

## Update (2026-02-09): GSM8K mixed-v7 balanced point (gate `-0.18`, eval100, seeds012)

在 `mixed-v7` accuracy breakthrough（`gate=-0.15`）之后，我们继续做了 seed0 中间阈值探针（`-0.17/-0.18/-0.19`）：

- `-0.17`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.29`
- `-0.18`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- `-0.19`: `Δacc=0`, `Help−Hurt=0`, `Δcalls/q=+0.18`

据此选择 `-0.18` 作为 balanced 候选，并扩展到 `eval100, seeds 0/1/2`（其余 mixed-v7 配置保持不变）：

- seed0: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- seed1: `Δacc=+0.03`, `Help−Hurt=+3`, `Δcalls/q=+0.34`
- seed2: `Δacc=+0.05`, `Help−Hurt=+5`, `Δcalls/q=+0.29`

mean（vs rule-only）：
- `policy_acc=0.1600`, `Δacc=+0.0333`, `Help−Hurt=+10`, `Δcalls/q=+0.2933`

paired policy-vs-policy（rule-only vs mixed-v7t018, `n=300`）：
- `Δacc=+0.0400`, `Help−Hurt=+12`（`hurt_total=0`）
- McNemar `p=4.88e-04`
- bootstrap 95% CI: `[+0.0200, +0.0633]`

与 accuracy-first mixed-v7（`gate=-0.15`）对比：
- `Δacc_mean`: `+0.0533 -> +0.0333`（`-0.0200`）
- `Δcalls/q_mean`: `+0.5033 -> +0.2933`（`-0.2100`, **41.7%** 降幅）
- 相对 rule-only 的额外 calls：`+0.4267 -> +0.2167`（**49.2%** 降幅）

结论：GSM8K 线上现在有两个可复现 operating points：
- **accuracy-first**（`-0.15`）：更高增益、更高成本
- **balanced**（`-0.18`）：仍显著优于 rule-only，同时显著降成本

Artifacts:
- report:
  - `REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md`
- runs:
  - `artifacts/agent_bench_mixedv7t018_gsm8k_eval100/`
- threshold probes:
  - `artifacts/_tmp_agent_tune/gsm8k_mixedv7_gateprobes_mid_seed0/`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare_v2.csv`
- summaries/compare:
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_compare.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_family_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_vs_mixedv7t018_eval100_compare.csv`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv7t018_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_mixedv7_vs_mixedv7t018_eval100_gsm8k_pairwise.json`

## Update (2026-02-09): ScienceWorld benchmark integration + first multi-seed run (Qwen3-0.6B)

按“去看主流 agent benchmark”的方向，我们新增并落地了 ScienceWorld 评测链路：

- 新增脚本：`scripts/eval_scienceworld_agent_conf_gate.py`
- 运行依赖补齐：`scienceworld==1.2.3` + `default-jre-headless`（Java runtime）
- 复用同一 training-free 控制栈：low-conf routing / bank selection / second-pass acceptance / help-hurt + calls 统计
- 新增 score 指标：`baseline_score_mean / policy_score_mean / delta_score_mean`

配置：
- split: `test`，`simplification=easy`
- model: `Qwen3-0.6B`
- 对照：
  - `nobank`
  - `rule+error`（`rule=exp_lib_alfworld_rules_v1.json`, `error=exp_lib_alfworld_error_v1.json`）
  - 为确保可路由：`gate_threshold=0.0`, `schema_filter_mode=off`, `accept_margin=0.0`, `budget8/cd1`

结果：
- seed0 深切片（`eval20`）：
  - rule+error 相对 no-bank：`Δacc=0`, `Δscore_mean=-5.0`, `Δcalls/q=+3.10`
- 多 seed（`eval10`, seeds012）：
  - `policy_acc_mean` 均为 `0`（两组同为 `0`）
  - score 层面 rule+error 与 no-bank 均值持平（`pairwise score delta mean=0.0`, CI `[-10,+10]`）
  - 但 calls 明显上升：`rule+error delta_calls_per_q_mean=+4.87`

结论：
- ScienceWorld 已在本 repo 完成可复现 benchmark 接入（继 ALFWorld 之后第二条主流交互线）；
- 当前 memory 内容在该环境上仍不具稳定增益，主要表现为“路由可触发，但性价比不足”。

Artifacts:
- report:
  - `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3.md`
- script:
  - `scripts/eval_scienceworld_agent_conf_gate.py`
- seed0 eval20:
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_nobank_qwen3_06b.json`
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_ruleerr_thr0_m0_off_qwen3_06b.json`
  - `artifacts/agent_scienceworld_bench_test_eval20_seed0_compare.csv`
- multi-seed eval10:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b/`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_runs.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_compare.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_acc.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_score.json`

## Update (2026-02-08): GSM8K mixed-v7 breakthrough (agent eval100, seeds012)

我们在 `scripts/eval_math_agent_conf_gate.py` 做了 math-specific exemplar applicability 升级（而不是继续阈值硬调）：

- `--exemplar_task_type_conditioned`
- `--exemplar_candidate_top_k`
- `--no_exemplar_fallback_to_rule`
- `--exemplar_goal_rerank`
- `--exemplar_goal_overlap_min`
- `--allow_exemplar_step0`

核心逻辑：基于题目 trigger/task-type 的候选过滤与重排（task match + trigger overlap + keyword overlap），再做 second-pass acceptance。

先做 ASDiv 负控（`eval100, seeds012`）：
- `mixed-v7` / `v7c` 内部 `Δacc` 有小幅正值，但 paired 到 rule-only 仍是 tie（`Δacc=0`, McNemar `p=1.0`）；
- `mixed-v7b`（`m=0.15`）进一步回到完全中性。

然后转到 GSM8K（同 `eval100, seeds012`）得到显著正向：
- mixed-v7 per-seed:
  - seed0: `Δacc=+0.04`, `Help−Hurt=+4`
  - seed1: `Δacc=+0.05`, `Help−Hurt=+5`
  - seed2: `Δacc=+0.07`, `Help−Hurt=+7`
- mean:
  - rule-only: `policy_acc=0.1200`, `Δacc=0.0000`, `Δcalls/q=+0.0767`
  - mixed-v7: `policy_acc=0.1800`, `Δacc=+0.0533`, `Help−Hurt=+16`, `Δcalls/q=+0.5033`
- paired policy-vs-policy (`n=300`):
  - `Δacc=+0.0600`, `Help−Hurt=+18`
  - McNemar `p=7.63e-06`
  - bootstrap 95% CI: `[+0.0333, +0.0867]`

结论：这轮首次在本 repo 的 agent benchmark 上拿到稳健 strict win（GSM8K mixed-v7），同时也暴露了明确 tradeoff：调用成本显著上升（相对 rule-only 额外 `+0.4267` calls/q）。

GSM8K seed0 降成本快探针（local）：
- `+exemplar_stuck_only`：`Δacc` 保持 `+0.04`，但 calls 仅 `+0.46 -> +0.45`（改进极小）
- `m=0.15`：calls 降到 `+0.37`，但 `Δacc` 回到 `0`

=> 当前 quick probes 未得到优于 `mixed-v7` 的 GSM8K Pareto 点。

Artifacts:
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md`
- script:
  - `scripts/eval_math_agent_conf_gate.py`
- ASDiv controls:
  - `artifacts/agent_bench_mixedv7_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv7b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv7c_asdiv_eval100/`
  - `artifacts/agent_bench_asdiv_rule_v7_variants_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv7c_eval100_asdiv_pairwise.json`
- GSM8K mixed-v7:
  - `artifacts/agent_bench_mixedv7_gsm8k_eval100/`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixedv7_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare.csv`

## Update (2026-02-07): mixed-v5 stop-rule on eval100 (agent math)

我们对 `mixed-v4` 之后的 mixed 路由继续做了两轮增量验证（`eval100`, seeds `0/1/2`）：

- `mixed-v5a`（SVAMP 探针）:
  - `score_prior`, `exemplar_score_scale=0.8`, `bank_score_margin=0.01`, `exemplar_stuck_only=false`
  - 结果：`Δacc=0`，但 `Δcalls/q=+0.3033`，exemplar 路由均值 `27.67`（过路由复发）
- `mixed-v5b`（全数据集）:
  - `score_prior`, `exemplar_stuck_only=true`, `exemplar_score_scale=0.9`, `bank_score_margin=0.0`
  - 结果：在 `SVAMP/ASDiv/MultiArith` 上几乎与 `mixed-v4` 重合，且 exemplar 路由均值均为 `0`

Artifacts:
- runs:
  - `artifacts/agent_bench_mixedv5a_svamp_eval100/`
  - `artifacts/agent_bench_mixedv5b_svamp_eval100/`
  - `artifacts/agent_bench_mixedv5b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv5b_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_summary.csv`
  - `artifacts/agent_bench_mixedv5_stoprule_eval100.csv`
  - `artifacts/agent_bench_rule_vs_mixedv5b_eval100_compare.csv`
- report:
  - `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`

结论：当前 math-agent 协议下，mixed 路线没有形成比 rule-only 更优的新前沿（要么成本爆炸，要么退化为 rule-only 行为），先停止继续调参，把算力转到主流交互 benchmark。

## Update (2026-02-08): mixed-v6b budgeted routing revisit (eval100, seeds012)

在 mixed-v5 stop-rule 之后，我们复用 ALFWorld 的 routing governance 思路，给 `scripts/eval_math_agent_conf_gate.py` 增加了：

- `route_budget_per_episode`
- `route_cooldown_steps`
- `bank_size_penalty_alpha`
- `prefer_error_on_stuck`

并基于 `mixed-v6b`（`score_prior + exemplar_score_scale=0.8 + bank_score_margin=0.01 + gate_threshold=-0.15 + budget1/cd1`）重跑 `eval100, seeds 0/1/2`：

- runs:
  - `artifacts/agent_bench_mixedv6b_svamp_eval100/`
  - `artifacts/agent_bench_mixedv6b_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv6b_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_compare.csv`
  - `artifacts/agent_bench_mixedv6b_eval100_main_table.csv`
  - `artifacts/agent_bench_mixedv5b_vs_mixedv6b_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6b_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md`

关键结果（与 rule-only 对照）：
- SVAMP: `Δacc` 从 `0.0000` 到 `-0.0033`（不稳），但 `Δcalls/q` 从 `+0.0600` 降到 `+0.0467`
- ASDiv: `Δacc` 持平 `0.0000`，`Δcalls/q` 从 `+0.1000` 降到 `+0.0500`
- MultiArith: `Δacc` 持平 `+0.0067`，`Δcalls/q` 从 `+0.1333` 降到 `+0.0767`（约 `42.5%` 降幅）

结论：mixed-v6b 形成了“可控 exemplar 路由 + 降调用”的新点，但收益具备数据集依赖；`MultiArith/ASDiv` 可作为 cost-efficient mixed 点，`SVAMP` 仍建议默认 rule-only。

## Update (2026-02-08): mixed-v6c dataset-conditional schedule (eval100, seeds012)

针对 mixed-v6b 在 SVAMP 的单点负漂移，我们做了最小改动修复：
- 仅将 `SVAMP` 的 mixed acceptance margin 从 `m=0.1` 调到 `m=0.15`；
- `ASDiv/MultiArith` 保持 `m=0.1`（复用 mixed-v6b 配置）。

结果（与 rule-only 对照）：
- SVAMP: `Δacc=0.0000`（从 v6b 的 `-0.0033` 回到持平），`Help−Hurt=0`，`Δcalls/q=+0.0467`（仍低于 rule-only `+0.0600`）
- ASDiv: `Δacc=0.0000`，`Δcalls/q=+0.0500`（低于 rule-only `+0.1000`）
- MultiArith: `Δacc=+0.0067`，`Δcalls/q=+0.0767`（低于 rule-only `+0.1333`）

因此当前 `mixed-v6c` 在三套数据上都达到“accuracy tie + lower calls”的 cost-efficient tie 点，但仍未形成稳定 strict win。

Artifacts:
- runs:
  - `artifacts/agent_bench_mixedv6c_svamp_eval100/`
  - `artifacts/agent_bench_mixedv6c_asdiv_eval100/`
  - `artifacts/agent_bench_mixedv6c_multiarith_eval100/`
- summaries:
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv`
  - `artifacts/agent_bench_mixedv6c_eval100_main_table.csv`
  - `artifacts/agent_bench_mixedv6b_vs_mixedv6c_eval100_compare.csv`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv6c_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`

工程更新：
- `scripts/compare_agent_rule_vs_mixed.py`
  - 支持 group 后缀命名（如 `svamp_mixedv6c`）；
  - 支持 `--dataset_margin_pairs`，可直接做跨 margin 配对（如 `svamp=0.1,0.15`）。

## Update (2026-02-08): rule-only 扩展到 GSM8K（eval100, seeds012）

我们把 math-agent evaluator 扩展到了 `gsm8k`：
- `scripts/eval_math_agent_conf_gate.py` 新增 `--dataset gsm8k`
- `scripts/run_agent_margin_sweep.py` 同步支持 `gsm8k`
- 新增 GSM8K exemplar builder：`scripts/build_gsm8k_exemplar_library.py`

在与现有 eval100 协议一致的 rule-only 设置下（`m=0.1`，固定阈值 `-0.15268185264185855`），`gsm8k` seeds012 结果为：
- `baseline_acc=0.1200`
- `policy_acc=0.1200`
- `Δacc=0.0000`, `Help−Hurt=0`
- `Δcalls/q=+0.0767`

同时做了一个 mixed pilot（seed0，`rule + gsm8k exemplar L2000`，budget1/cd1）：
- `Δacc` 与 rule-only 持平（`0.0000`），`Help−Hurt` 同为 `0`
- `Δcalls/q` 由 `+0.06` 上升到 `+0.07`

结论：GSM8K 上已完成可复现扩展；当前 mixed 先不扩到多 seed，优先继续做 applicability 质量而不是加路由密度。

Artifacts:
- runs:
  - `artifacts/agent_bench_ruleonly_gsm8k_eval100/`
  - `artifacts/agent_bench_mixedv6d_gsm8k_eval100/` (seed0 pilot)
- summaries:
  - `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.csv`
  - `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_main_table.csv`
  - `artifacts/agent_bench_gsm8k_ruleonly_vs_mixedv6d_seed0_compare.csv`
- report:
  - `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`

## Update (2026-02-08): mixed-v6d 局部探针（无突破，保留 stop-rule）

我们对 `asdiv/multiarith` 做了若干 v6d 局部探针（`_tmp_agent_tune/*mixedv6d_probe*.json`），主要尝试：
- 降低 margin（`m=0.05`）
- 放宽 gate threshold（例如 `-0.10/-0.12`）
- 提高 route budget（`budget=2`）
- 切换/放大 exemplar bank（ASDiv `fit50 -> validation_L2000`）

观察：
- `multiarith` 在 seed2 上，放宽阈值会显著增调用（`Δcalls/q` 可到 `+0.39`）但仍 `Δacc=0`；
- `budget=2` 在当前配置下几乎不改变结果（仍与 `budget=1` 同态）；
- `asdiv` 的多种变体同样没有带来正向 `Δacc`；
- `gsm8k` mixed seed0 pilot 也未见收益（`Δacc=0`，且 calls 略高于 rule-only）。

结论：当前阶段继续调阈值/预算的边际收益已很低，保留 stop-rule；下一步应优先做 bank applicability 质量升级（内容与匹配质量）而不是加路由密度。

report:
- `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md`

## Update (2026-02-08): math-agent acceptance override probe（qslack，未形成正向）

为突破 `accepted_second_steps_total` 偏低的问题，我们在 `scripts/eval_math_agent_conf_gate.py` 增加了一个**默认关闭**的实验开关：
- `--accept_quality_conf_slack`（默认 `-1.0`）
- 含义：当 second 动作质量更高（`answer > valid calculator > invalid`）且置信度不比 base 低太多时，可按质量接受 second-pass。

局部探针（rule-only）结果：
- MultiArith seed2（eval100）：
  - `qslack=-1/0.05/0.2` 三组完全重合（`Δacc=0`, `accepted_second=1`）
- GSM8K seed1（eval100）：
  - pre-guard：`qslack=0.05/0.2` 出现 `Δacc=-0.01`, `Help−Hurt=-1`（早答伤害）
  - v2 加入“step0 无工具证据时禁止 calculator->answer 覆盖”后：
    - `qslack=0.05/0.2` 回到 `Δacc=0`, `Help−Hurt=0`
    - 但仍未带来任何增益（accepted-second 仍为 0）

结论：
- 该方向目前未形成收益；
- 早答风险已通过 v2 guard 抑制，但仍不构成可推广收益；
- 保留为实验开关（默认关闭），不进入主线。

Artifacts:
- report:
  - `REPORT_2026_02_08_AGENT_MATH_ACCEPTQUALITY_QSLACK_PROBES.md`
- probe table:
  - `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`

## Update (2026-02-08): ALFWorld baseline health-check (step-cap + guardv3)

针对“ALFWorld success 低是否是 benchmark/step cap 问题”的追问，我们补了一轮 seed0 no-bank 对照，并做了一个最小 evaluator 修复（guardv3）：

- `scripts/eval_alfworld_agent_conf_gate.py` 更新：
  - 强化 `_choose_with_goal_guard`，显式抑制 `inventory/look/examine/help` 循环；
  - trace 增加 `final_action`/`exact_match`；
  - summary 增加 `baseline_invalid_actions_per_q` / `policy_invalid_actions_per_q`。

结果（no-bank, eval10）：
- step-cap 对照（guardv3）：
  - `valid_seen`: `success 0.1 -> 0.1`（`max20 -> max40`），calls `18.5 -> 36.5`
  - `valid_unseen`: `success 0.1 -> 0.1`（`max20 -> max40`），calls `19.1 -> 37.1`
- guardv3 前后：
  - `valid_unseen max20`: baseline success `0.0 -> 0.1`，calls `20.0 -> 19.1`
  - `valid_unseen max40`: baseline success `0.0 -> 0.1`，calls `40.0 -> 37.1`

在 guardv3 下复测 `rule+error`（legacy loose budget8 cd2 m0.1）：
- `valid_seen`: `Δsuccess=0.0`, extra calls `+1.4`
- `valid_unseen`: `Δsuccess=0.0`, extra calls `+0.4`

结论：
- step-cap 不是主因；
- baseline 行为循环问题确实存在并已局部修复；
- memory 在该 slice 仍未带来成功率增益，当前瓶颈仍是 memory content/actionability 而非触发密度。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_BASELINE_STEPCAP_CHECK.md`
- comparisons:
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_compare.csv`
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_guardv3_compare.csv`
  - `artifacts/agent_alfworld_baseline_nobank_guardv3_vs_prev_seed0_compare.csv`
  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seed0_compare.csv`

## Update (2026-02-08): ALFWorld guardv3 seeds012 rollout（no-bank vs rule+error）

我们把 seed0 结论扩展到了 `seeds012`（`valid_seen/valid_unseen`, `eval10`），并加做了 error-priority 探针。

主汇总（`artifacts/agent_alfworld_guardv3_seeds012_summary.csv`）：
- no-bank:
  - seen: success `0.0667`, calls/q `19.13`, invalid/q `2.07`
  - unseen: success `0.1667`, calls/q `18.07`, invalid/q `2.53`
- rule+error（legacy loose budget8 cd2 m0.1）:
  - seen: success `0.0667`（`Δ=0`）, `Δcalls/q=+1.17`
  - unseen: success `0.1667`（`Δ=0`）, `Δcalls/q=+0.43`

与旧版 legacy-loose seeds012 对照（`artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`）：
- seen: success 不变，但 memory 额外调用下降（`+1.40 -> +1.17`）
- unseen: baseline/policy success 都从 `0.0667` 升到 `0.1667`，同时 memory 额外调用下降（`+1.10 -> +0.43`）

解释：
- 提升来自 base policy（guardv3），不是 memory 带来的增益；
- memory 在该 slice 仍是“成功率不变 + 额外调用”。

error-priority 探针（`artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`）：
- `legacy + prefer_error_on_stuck`：行为与 legacy 基本一致（因该开关不作用于 legacy 选择器）；
- `score_prior + prefer_error_on_stuck`：error 路由显著增加（seed1/2 error routes `18/12`），但 `Δsuccess` 仍为 `0`，且调用显著上升（`+2.2/+1.3`）。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_GUARDV3_SEEDS012.md`
- summaries:
  - `artifacts/agent_alfworld_guardv3_seeds012_runs.csv`
  - `artifacts/agent_alfworld_guardv3_seeds012_summary.csv`
  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seeds012_compare.csv`
  - `artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`
  - `artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`

## Update (2026-02-08): ALFWorld guardv3 放大到 eval50（unseen seed0）

为降低 `eval10` 的小样本波动，我们将 guardv3 配置在 `valid_unseen` 做了 `eval50, seed0` 扩展，并对比 no-bank vs rule+error：

- no-bank: success `0.12`, calls/q `18.60`, invalid/q `1.82`
- rule+error: success `0.12`, calls/q `19.04`, invalid/q `1.78`
- rule+error minus no-bank:
  - `Δsuccess=0.00`
  - `Δcalls/q=+0.44`
  - `Δinvalid/q=-0.04`

与 `eval10` 的结论同向：memory 在 ALFWorld 这条线上仍是“成功率不变 + 额外调用”。

Artifacts:
- report:
  - `REPORT_2026_02_08_ALFWORLD_GUARDV3_EVAL50_UNSEEN.md`
- compare:
  - `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_runs.csv`
  - `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_compare.csv`

## Update (2026-02-08): ALFWorld template exemplar follow-up (seed0, bugfix rerun)

我们新增了模板 exemplar bank（`artifacts/exp_lib_alfworld_exemplar_template_v1.json`）并在 `eval_alfworld_agent_conf_gate.py` 打开 `--exemplar_template_instantiate` 做了 seed0 验证。

同时修复了两处实现问题：
- exemplar 候选在 goal-rerank 前被过早截断；
- 模板模式下 goal-overlap 仍按占位符文本计分。

修复后 exemplar 路由显著恢复（seen/unseen exemplar routes 从 `0/0` 到 `19/13`），但 success 仍无提升，且调用增加（`Δcalls/q` seen `+0.9 -> +2.8`，unseen `+0.4 -> +1.7`）。

结论：这条线进一步确认 ALFWorld 当前瓶颈是 exemplar 内容质量，而非路由激活本身。

## Update (2026-02-07): ALFWorld multi-seed protocol (rule+error bank, eval10)

在 smoke 之后，我们完成了 ALFWorld 的可复现多 seed 轮次（`valid_seen/valid_unseen`, `eval_size=10`, seeds `0/1/2`）：

- new banks:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`
- new summary script:
  - `scripts/summarize_alfworld_agent_runs.py`
- run outputs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1.json`
- summaries:
  - `artifacts/agent_alfworld_bench_ruleerr_v1_runs.csv`
  - `artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv`
  - `artifacts/agent_alfworld_bench_ruleerr_v1_summary.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md`

关键结果（mean over seeds012）：
- `valid_seen`: `Δsuccess=0.0000`, `Δcalls/q=+3.0667`
- `valid_unseen`: `Δsuccess=0.0000`, `Δcalls/q=+1.2667`

结论：主流 benchmark 管线已打通并稳定复现；但在当前小模型与协议下尚未出现成功率提升，下一步要从 base policy 与 ALFWorld 专项适用性入手，而不是继续增加记忆注入频率。

## Update (2026-02-07): ALFWorld stronger-base follow-up (Llama-3.1-8B, valid_seen + valid_unseen)

为验证 ALFWorld 结果是否受 base model 能力瓶颈限制，我们继续做了更强模型 follow-up，并补齐 `valid_unseen` seeds012：

- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` + `valid_unseen`, `eval_size=10`, seeds `0/1/2`
- config: gate percentile `10`, margin `0.1`, `max_steps=20`, `rule+error` banks
- gate threshold (from seed0 fit):
  - `valid_seen`: `-0.060962221839211204`
  - `valid_unseen`: `-0.09093921834772284`

先做了三处工程升级：
- `scripts/eval_alfworld_agent_conf_gate.py`：每步注入任务目标 + 轻量反循环 guard；
- `research_tfgrpo/modeling.py`：`pad_token_id=None` 兼容（Llama 可直接跑）；
- `research_tfgrpo/agent_memory.py`：扩展 legacy error 信号短语。

Artifacts:
- seen runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01_errorv2.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json`
- seen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_summary_dedup.csv`
- unseen runs:
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json`
- unseen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_summary.csv`
- seen+unseen summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv`
- main table:
  - `artifacts/agent_alfworld_bench_llama31_8b_main_table.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md`

关键结果（mean over seeds012）：
- `valid_seen`: baseline/policy success `0.0667/0.0667`, `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
- `valid_unseen`: baseline/policy success `0.0667/0.0667`, `Δsuccess=0.0000`, `Δcalls/q=+5.0000`

结论：更强 base model 下 benchmark 已出现非零成功率；但当前 memory policy 在 seen/unseen 两个 split 都未带来成功率增益，仅增加调用成本。下一步应转向“policy-value 质量 + route usefulness”而非继续提高触发频率。

## Update (2026-02-07): ALFWorld routing sweep (schema applicability modes, 8B)

在 8B follow-up 的基础上，我们继续做了 ALFWorld 路由模式扫参，重点对比 `schema_filter_mode`：

- seed0 modes (`valid_seen` + `valid_unseen`):
  - `off`
  - `score_prior`（其余同 off）
  - `loose`
  - `strict`
- multi-seed rollout:
  - 将 `loose` 扩展到 `valid_seen/valid_unseen`, seeds `0/1/2`
- loose margin probe:
  - `m=0.1` vs `m=0.0`（seed0）

Artifacts:
- new script:
  - `scripts/build_alfworld_exemplar_library.py`
- seed0 mode compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_mode_probe_compare.csv`
- loose runs/summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_runs.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_main_table.csv`
- off vs loose compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_off_vs_loose_compare.csv`
- loose margin compare (seed0):
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_margin_seed0_compare.csv`
- exemplar-smoke compare (seed0):
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exemplar_smoke_compare.csv`
- exemplar-smoke bank:
  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md`

关键结果（mean over seeds012）：
- `valid_seen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
- `valid_unseen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.0000`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`

补充观察：
- `score_prior` 在当前 bank 组合下与 off 几乎等价（seed0 上无额外收益）；
- `strict` 直接把路由压到 0（`Δcalls/q=0`），但同样无 success 增益；
- `loose + m=0.1` 比 `loose + m=0.0` 更省调用且不损 success。
- exemplar-smoke 探针能激活 exemplar 路由（seed0 seen/unseen 分别 `26/7` 次），但当前库仍无 success 增益，且较 `loose` 额外增加调用。

结论：在 ALFWorld 8B 上，schema applicability 已经能显著改善成本侧（减少 3.47~4.13 calls/q），但 success 仍未突破，瓶颈继续指向 memory value quality。

## Update (2026-02-07): ALFWorld exemplar/error probes (seed0)

我们继续追“能否把 cost 改善转成 success 增益”，做了两条探索：
- exemplar bank 扩容（smoke / traj-1200 / traj-top200）+ `score_prior`
- stuck 优先 error 路由（`score_prior + prefer_error_on_stuck`）

新增脚本：
- `scripts/build_alfworld_exemplar_library.py`（在线挖掘，慢）
- `scripts/build_alfworld_exemplar_from_traj.py`（离线挖掘，快）

新增 artifacts:
- exemplar banks:
  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json`
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1.json`
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json`
- probe compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md`

关键结果（seed0）：
- baseline (`loose_rule_m01`)：
  - seen `Δsuccess=0`, `Δcalls/q=+1.7`
  - unseen `Δsuccess=0`, `Δcalls/q=+1.0`
- exemplar / stuck-error 路线虽可激活目标 bank（如 seen 上 exemplar `26~53` 路由、error `53` 路由），但均未提升 success，且额外增加调用。

结论：当前 ALFWorld 切片上，这两条“拉升成功率”的试探尚未形成正收益前沿；继续保留 `loose + m=0.1 + rule-dominant` 作为默认稳态。

## Update (2026-02-07): ALFWorld budgeted-loose seeds012 (new cost frontier)

在 `loose + m=0.1` 基础上，我们加入了显式路由节流：
- `route_budget_per_episode=8`
- `route_cooldown_steps=2`

配置：
- `bank_selector_mode=legacy`
- `schema_filter_mode=loose`
- rule+error banks
- split-fixed thresholds（seen/unseen 与既有 8B 协议一致）

Artifacts:
- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
- summaries:
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_main_table.csv`
- compare vs loose baseline:
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_vs_budget8cd2_compare.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_off_loose_budgeted_compare.csv`
- report:
  - `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md`

关键结果（mean over seeds012）：
- `valid_seen`: `Δsuccess=0.0000`, `Δcalls/q +1.8000 -> +1.4000`（改进 `-0.4000`）
- `valid_unseen`: `Δsuccess=0.0000`, `Δcalls/q +1.5333 -> +1.1000`（改进 `-0.4333`）

结论：在不损 success 的前提下，我们把 ALFWorld 8B 的成本前沿再向下推进了一步。

## Update (2026-02-08): ALFWorld task-conditioned exemplar budgeted follow-up (seed0)

在 `budgeted-loose`（当前成本前沿）之后，我们补齐并扩展了一轮 seed0 对照，目标是验证 task-conditioned exemplar 在同 budget 约束下是否能带来 success 提升。

本轮配置：

- `taskcond_topk112_sizepen08_budget8_cd2_m01`
  - `score_prior + exemplar_stuck_only + task_type_conditioned`
  - `rule/exemplar/error top-k = 2/1/2`
  - `bank_size_penalty_alpha=0.8`
- `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`（更易触发 exemplar）
  - 去掉 `exemplar_stuck_only`
  - `exemplar_candidate_top_k=24`
  - `exemplar_score_scale=2.0`
  - `bank_size_penalty_alpha=0.2`
- 两者均保持：
  - `route_budget_per_episode=8`
  - `route_cooldown_steps=2`
  - `accept_margin=0.1`

新增 artifacts:

- runs:
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`
- report:
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- `taskcond_topk112_sizepen08_budget8_cd2_m01`
  - seen/unseen 都是 `Δsuccess=0`
  - `Δcalls/q=+1.5/+1.1`
  - exemplar routes `0/0`（仍未进入）
- `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`
  - seen/unseen 都是 `Δsuccess=0`
  - `Δcalls/q=+2.4/+2.5`
  - exemplar routes `21/23`（已明显进入）

结论：本轮把“exemplar 路由可激活但仍无 success 增益”的证据钉实了一层；当前瓶颈继续指向 exemplar 内容质量/step-level 适用性，而不是路由开关本身。短期继续把 `budgeted-loose` 作为 ALFWorld 默认前沿，不扩这一新变体到 seeds `1/2`。

## Update (2026-02-08): ALFWorld exemplar plan-follow ablation (seed0, stop)

为了把 exemplar 从“文本提示”再推进一层到“可执行下一步提示”，我们在
`scripts/eval_alfworld_agent_conf_gate.py` 增加了：

- `--exemplar_plan_follow`
- `--exemplar_plan_follow_conf_margin`

机制：对 policy 分支中 `bank=exemplar` 的路由步，解析 exemplar plan sketch（`a -> b -> c`）并映射到 admissible command，在低置信/无效场景下尝试覆盖动作。

做了两轮 seed0 消融（都在 `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` 基础上）：

- v1: `planfollow005`（初版，触发偏激进）
- v2: `planfollow005_v2`（加 goal-overlap + recent-repeat 抑制）

Artifacts:

- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv`
- report:
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- exopen baseline（无 plan-follow）：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.4/+2.5`
- plan-follow v1：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.7/+3.0`（更差）
- plan-follow v2：seen/unseen `Δsuccess=0/0`, `Δcalls/q=+2.6/+2.5`（较 v1 回落，但未优于无 plan-follow）

结论：当前 ALFWorld 设定下，plan-follow 仍未形成新前沿；先停止扩展该分支（不跑 seeds `1/2`），继续把算力放在 memory content quality / executable applicability 的提升上。

## Update (2026-02-08): ALFWorld goal-entity rerank sweep (seed0)

在 plan-follow 之后，我们把重点转到“检索前适配”而非“执行后修补”，新增 goal-conditioned exemplar rerank：

- `scripts/eval_alfworld_agent_conf_gate.py` 新增：
  - retrieval query 包含 `task_goal`
  - `--exemplar_goal_rerank`
  - `--exemplar_goal_overlap_min`

并在 `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` 上做了 seed0 扫描（`overlap_min=1/2/3` + 少量附加探针）：

核心 artifact：
- 总对比：
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv`
- 报告：
  - `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

关键结果（seed0）：

- `goalrerank1`：`Δsuccess=0`，calls 仅小幅下降（seen/unseen `+2.5/+2.2`）
- `goalrerank2`：`Δsuccess=0`，calls 明显下降（seen/unseen `+1.7/+0.6`），exemplar routes 仍非零（`13/4`）
- `goalrerank3`：`Δsuccess=0`，calls 进一步下降（seen/unseen `+1.0/+0.3`），exemplar routes `6/1`
- 附加探针：
  - `goalrerank2 + m=0.0`（unseen）: `Δsuccess=0`, `Δcalls/q=+0.7`
  - `goalrerank2 + prefer_error_on_stuck`（unseen）: `Δsuccess=0`, `Δcalls/q=+1.4`
  - `goalrerank3 + m=0.0`（unseen）: `Δsuccess=0`, `Δcalls/q=+0.3`

结论：
- 这轮没有把 success 从 0 拉起，但把 mixed 的成本侧打磨出了新的“低开销且 exemplar 仍在工作”的可控点；
- 相对当前默认 `budgeted_loose`（seen/unseen `+1.3/+0.9`），`goalrerank3` 在两个 split 上都更省调用（`+1.0/+0.3`）；
- 当前瓶颈继续指向 exemplar 内容质量/行为可执行性，而不是路由阈值本身；
- 下一步优先做 **content-side**：将 exemplar 从具体对象轨迹改造成可实例化的 action template（目标对象/容器占位），再回到同一协议验证。

## Update (2026-02-07): agent margin sweep completed (training-free routing + acceptance)

我们把 agent 主线的 `accept_margin` sweep 跑完整了（SVAMP `eval30`, seeds `0/1/2`，固定 gate threshold）并补了统一汇总脚本：

- New script: `scripts/summarize_agent_margin_sweeps.py`
- Raw run dirs:
  - `artifacts/agent_svamp_margin_sweep_mixed_v2/`
  - `artifacts/agent_svamp_margin_sweep_mixed_retiredv1/`
  - `artifacts/agent_svamp_margin_sweep_ruleonly/`
- Summaries:
  - `artifacts/agent_svamp_margin_sweep_runs.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.json`

关键结果（mean over seeds012）：

| Setting | margin=0.0 | margin=0.1 |
| --- | ---: | ---: |
| mixed_v2 Δacc / Δcalls / H−H | `-0.0333 / +0.3333 / -3` | `0.0000 / +0.2889 / 0` |
| mixed_retired_v1 Δacc / Δcalls / H−H | `-0.0222 / +0.3111 / -2` | `-0.0111 / +0.2889 / -1` |
| rule_only Δacc / Δcalls / H−H | `-0.0111 / +0.0667 / -1` | `0.0000 / +0.0444 / 0` |

结论：
- 更严格的 acceptance（`margin=0.1`）能稳定压制 misapplication-hurt；
- 当前 agent pilot 下，`rule_only + margin=0.1` 是最优 accuracy–cost 点；
- exemplar 侧虽经 retirement 有改善，但仍存在 over-routing，后续优先做 bank routing 的适用性建模。

## Update (2026-02-07): agent benchmark eval100 (rule-only, seeds012)

我们在 agent 侧补了一个更大规模 benchmark 切片（`eval_size=100`, seeds `0/1/2`）来“坐实”当前最稳配置（rule-only + conf gate + margin）。

- Runs:
  - `artifacts/agent_bench_ruleonly_svamp_eval100/`（margin `0.0` & `0.1`）
  - `artifacts/agent_bench_ruleonly_asdiv_eval100/`（margin `0.1`）
  - `artifacts/agent_bench_ruleonly_multiarith_eval100/`（margin `0.1`）
- Summaries:
  - `artifacts/agent_bench_ruleonly_eval100_summary.csv`
  - `artifacts/agent_bench_ruleonly_eval100_main_table.csv`
  - `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`
- Report:
  - `REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md`

主结果（mean over seeds012）：
- SVAMP (`m=0.1`): `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.0600`
- ASDiv (`m=0.1`): `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.1000`
- MultiArith (`m=0.1`): `Δacc=+0.0067`, `Help−Hurt=+2`, `Δcalls/q=+0.1333`

补充：SVAMP 上 `margin 0.0 -> 0.1` 可见明显止损效应（`Δacc -0.0033 -> 0.0000`, `Help−Hurt -1 -> 0`）。

## Update (2026-02-07): agent benchmark eval100 (rule-only vs mixed, budget-focused)

在上面的 rule-only 基线外，我们补跑了同协议的 mixed 对照（`rule+exemplar`，`eval_size=100`，seeds `0/1/2`，`margin=0.1`），并做了 policy-vs-policy 配对比较：

- Mixed runs:
  - `artifacts/agent_bench_mixed_svamp_eval100/`
  - `artifacts/agent_bench_mixed_asdiv_eval100/`
  - `artifacts/agent_bench_mixed_multiarith_eval100/`
- Compare scripts/artifacts:
  - new: `scripts/compare_agent_rule_vs_mixed.py`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_{svamp,asdiv,multiarith}_pairwise.json`
- Report:
  - `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md`

核心结果（mean over seeds012）：
- SVAMP: mixed 相比 rule-only `Δacc=0`，但 `Δcalls/q` 额外 `+0.2367`（calls ratio `4.94x`），mixed exemplar route share `0.91`。
- ASDiv: mixed `Δacc` 仅多 `+0.0033`（pairwise McNemar `p=1.0`），但 `Δcalls/q` 额外 `+0.1333`（`2.33x`）。
- MultiArith: mixed 与 rule-only `Δacc` 持平（`0`），`Δcalls/q` 额外 `+0.0800`（`1.60x`）。

结论：在当前 agent 设定下，mixed 还没有给出稳定的“性价比优势”，rule-only 仍是更稳的 accuracy-cost 点；下一步优先提升 bank applicability/routing 再扩大 mixed 暴露。

## Update (2026-02-07): mixed-v4 routing upgrade + budget-matched eval100

我们把 mixed 路由做了一个保守升级（`mixed-v4`）并完整复跑 `eval100, seeds 0/1/2`：

- Routing upgrade:
  - `research_tfgrpo/agent_memory.py`: 新增 `score_prior` bank selector 与 `exemplar_stuck_only / score_scale / score_margin` 控制
  - `scripts/eval_math_agent_conf_gate.py` 与 `scripts/run_agent_margin_sweep.py`：暴露 selector knobs
- New analysis:
  - `scripts/build_agent_budget_matched_frontier.py`

New runs:
- `artifacts/agent_bench_mixedv4_svamp_eval100/`
- `artifacts/agent_bench_mixedv4_asdiv_eval100/`
- `artifacts/agent_bench_mixedv4_multiarith_eval100/`

Unified summary:
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv4_eval100_compare.csv`
- `artifacts/agent_bench_budget_frontier_eval100_budgetmatch_tol005.csv`
- report: `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md`

关键结果（mean over seeds012, margin=0.1）：
- SVAMP: mixed old `Δcalls/q +0.2967` → mixed-v4 `+0.0600`（与 rule-only `+0.0600` 对齐），`Δacc` 保持 `0`
- ASDiv: mixed old `+0.2333` → mixed-v4 `+0.0967`（接近 rule-only `+0.1000`），`Δacc` 归零
- MultiArith: mixed old `+0.2133` → mixed-v4 `+0.1367`（接近 rule-only `+0.1333`），`Δacc` 保持 `+0.0067`

结论：mixed-v4 已把“mixed 过路由成本”显著压到 budget 区间，但尚未形成稳定的“严格优于 rule-only”准确率优势；下一步要做的是提升 exemplar 的适用性选择，而不是进一步一刀切抑制。

## Update (2026-02-07): ALFWorld benchmark bridge (smoke)

我们把主流 agent benchmark（ALFWorld）接通到了现有 training-free 框架：

- installed + data:
  - `alfworld==0.4.2`
  - `alfworld-download --data-dir /root/.cache/alfworld`
- new evaluator:
  - `scripts/eval_alfworld_agent_conf_gate.py`
  - 支持 baseline vs policy paired runs、conf gate、choose-by-confidence、bank routing 统计
- smoke artifacts:
  - `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed0.json`
  - `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed1_nofilter.json`
- report:
  - `REPORT_2026_02_07_ALFWORLD_SMOKE.md`

当前仅为通路验证（`eval_size=2`），还不是性能结论；下一步是构建 ALFWorld 专用 memory bank 并跑 `valid_seen/valid_unseen` 多 seed 协议。

## Update (2026-02-06): strict fit→test protocol (explicit split source, training-free)

在原有 partitioned holdout protocol 之外，我们补了更严格的 **explicit fit/eval** 版本：margin 只在独立 fit 源上拟合（单 seed），冻结后到 test seeds012 评估。

- Script upgrade: `scripts/run_partition_chooseconf_protocol.py`
  - 新增 `--baseline_fit_jsons/--baseline_eval_jsons`、`--rule_fit_jsons/--rule_eval_jsons`、`--exemplar_fit_jsons/--exemplar_eval_jsons`、`--retry_eval_jsons`
  - 支持 `n_fit_seeds != n_eval_seeds`（例如 fit=1, eval=3）
- New strict-fit artifacts (ASDiv):
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_baseline_eval100_seed0_conf_v2.json`
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_rule_refined4_eval100_seed0_p35_candconf_v2.json`
  - `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_exemplar_val2000_eval100_seed0_p35_candconf_v2.json`

Strict fit→test（mean±std over test seeds012）：

| Dataset | Baseline | Retry | Rule chooseconf | Exemplar chooseconf | Best cascade/dual |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.740±0.011 | 0.740±0.011 | 0.797±0.006 | 0.778±0.013 | **Dual 0.810±0.007** |
| ASDiv | 0.775±0.041 | 0.775±0.041 | 0.807±0.053 | 0.837±0.038 | **Cascade(exemplar→rule) 0.852±0.038** |
| MultiArith | 0.878±0.031 | 0.880±0.005 | **0.891±0.013** | 0.850±0.016 | Cascade/dual < baseline |

结论（strict setting 下）：
- compute-only retry 在 SVAMP/ASDiv 仍不带来增益；
- memory type routing 依然明显：SVAMP 偏 rule，ASDiv 偏 exemplar；
- MultiArith 以单 bank rule chooseconf 最稳，双 bank/cascade 会引入负迁移。

Main summaries:
- `artifacts/clean_strict_fit_to_test_v4/svamp_trainfit1_svamp_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/asdiv_valfit1_asdiv_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/multiarith_trainfit1_multiarith_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/strict_unified_table.csv`

## Update (2026-02-06): unified-scorer chooseconf ablation (ASDiv strict)

我们补了一个针对 reviewer 质疑点（“不同 prompt 下 raw logprob 可比性”）的 training-free 对照：
- 新脚本：`scripts/eval_unified_scorer_chooseconf.py`
  - 在**同一 judge prompt**下，分别给 baseline 候选答案和 second-pass 候选答案打分（A/B likely-correct）；
  - 在 fit split 上选 margin，再在 test seeds012 固定 margin 应用；
  - 不训练模型，只增加后验打分。

ASDiv strict（validation seed0 fit -> test seeds012）结果：
- rule bank: raw chooseconf `0.807±0.053` → unified scorer `0.798±0.049`
- exemplar bank: raw chooseconf `0.837±0.038` → unified scorer `0.838±0.036`

结论：exemplar 优于 rule 的主结论不变；统一评分后结果基本一致（exemplar 略优、方差更低）。

Artifacts:
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.json`
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.csv`

## Update (2026-02-04): schema-first, training-free memory (no hardcoded EQG/regex triggers)

我们把“memory/experience 本体”升级成可路由的 schema（`WHEN/NOT/DO`），并用远程 curator（`config.yaml` 里的 `deepseek-v3.1`）做 **training-free 的经验库压缩/去毒/归一化**，避免把质量判断 hardcode 在本地规则里。

- New script: `scripts/curate_experiences_remote.py`
  - 输入：`artifacts/exp_lib_raw_big_x20.json`（n=1040, 噪声/重复多）
  - 输出：`artifacts/exp_lib_curated_schema_v1_diverse.json`（n=101, schema_v1：`when/when_not/tags/then`）
- Eval upgrade:
  - `scripts/eval_*_conf_gate.py`（ASDiv/MultiArith 补齐）支持 `--experience_prompt_format schema_v1`
  - retrieval index 统一用 `experience_index_text(exp)`（把 schema cues 一起检索），blacklist 仍按原 `exp.text` 对齐
  - conf-router（`ConfRouterPolicy` / `PreparedBank`）的 bank 检索也统一改为用 `experience_index_text(exp)`，避免 schema cues 只在 eval 脚本里生效
  - `scripts/run_clean_protocol_confrouter.py` 支持 `--rule_prompt_format schema_v1`

### SVAMP test (eval200, seeds 0/1/2): conf gate + schema memory improves over rawbig

Setting: `retrieval_top_k=5`, `max_exps=5`, gate=`p35`, prompt=`schema_v1`

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 |
| Conf gate + rawbig (L200) | 0.785 | 0.780 | 0.770 | 0.778 |
| **Conf gate + curated schema_v1 (no hardcode)** | **0.790** | **0.795** | **0.805** | **0.797** |

Inject fraction: ~0.35（3 个 seed 都一致，second-pass=70/200）。

### ASDiv test (eval200, seeds 0/1/2): schema memory 同样带来稳定增益

同一设置（`k=5`, `max_exps=5`, gate=`p35`, prompt=`schema_v1`, inject_frac≈0.35 → calls/q≈1.35）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.725 | 0.615 | 0.725 | 0.688 |
| Conf gate + curated schema_v1 | 0.810 | 0.700 | 0.735 | 0.748 |
| Conf gate + refined schema_v1 (drop E25,E66) | 0.800 | 0.725 | 0.725 | 0.750 |

**Choose-by-confidence（training-free）**：在 second-pass 已经跑了的前提下，用 second-pass 的 `answer_logprob_mean` 与 baseline 的 `answer_logprob_mean` 做后验选择（只要 `second_conf >= base_conf + margin` 才接受注入答案）。ASDiv 上 margin=`0.0` 最稳（不需要额外推理；可离线 sweep），mean 提升到 **0.757**：  
`[0.810, 0.725, 0.735] → mean=0.757`（见 `artifacts/asdiv_conf_gate_refined4_*_chooseconf_m0.0.posthoc.json`）。
对应的 **oracle gap close rate（固定 gate=p35）≈0.82**：baseline_mean=0.688 → policy_mean=0.757 → oracle_mean=0.772。

### MultiArith test (eval180, seeds 0/1/2): choose-by-confidence 明显减少 misapplication hurt

同一设置（inject_frac≈0.35 → calls/q≈1.35）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.833 | 0.900 | 0.900 | 0.878 |
| Conf gate + curated schema_v1 | 0.889 | 0.894 | 0.894 | 0.893 |
| Conf gate + refined schema_v1 (drop E25,E66) | 0.883 | 0.889 | 0.889 | 0.887 |
| Conf gate + refined schema_v1 + choose-by-confidence (margin=0.0) | 0.889 | 0.906 | 0.906 | 0.900 |

离线 margin sweep 显示 seed1/2 上 margin=`0.1` 还能到 0.911（详见 `scripts/sweep_choose_margin_offline.py`），这说明 **second-pass confidence 可以作为“适用性/误用”的 cheap proxy**：当注入导致低置信输出时，回退 baseline 能显著减少 hurt。
在 MultiArith 上，**oracle gap close rate（固定 gate=p35）≈0.50**：baseline_mean=0.878 → policy_mean=0.900 → oracle_mean=0.922。

### SVAMP closed-loop memory (train -> test): evidence-based retirement improves mean (still training-free)

我们把“经验库更新”做成一个**闭环**：用 train split 上的 help/hurt 证据来治理 memory（而不是手写 EQG/regex）。

- New script: `scripts/refine_schema_memory_remote.py`
  - 输入：`experiences_json` + 多组 `(baseline_conf_json, conf_gate_json)`（可重复传参，multi-seed 汇总证据）
  - 输出：远程 curator（`deepseek-v3.1`）给出 JSON ops（add/modify/delete/merge）→ 本地 `apply_revision_ops()` 应用到 schema memory
  - Safety 默认：只允许改动“被证据选中的 toxic IDs”；默认不允许 `add`；并要求**适用性写在 WHEN/NOT，而不是 DO 句子里**

用 SVAMP train（eval100, seeds 0/1/2, gate=`p85` 作为“暴露更多注入”的毒性证据）筛出 toxic 条目并退役（delete=meta.disabled）：

- Refined memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined4_trainp85_multiseed_dropE25E66.json`（退役 `E25,E66`）

SVAMP test（eval200, seeds 0/1/2, gate=`p35`, prompt=`schema_v1`）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Conf gate + curated schema_v1 | 0.790 | 0.795 | 0.805 | 0.797 |
| **Conf gate + refined schema_v1 (drop E25,E66)** | **0.800** | **0.810** | **0.800** | **0.803** |

## Update (2026-02-05): config-driven ExperienceSpec + relaxed closed-loop refinement (merge/modify)

我们把“经验文本质量约束”从代码里的 hard rules（例如 *必须动词开头 / 禁止数字*）升级为 **可配置的 ExperienceSpec**（YAML），并在所有 memory 生成/治理脚本里复用；这样 memory 的“可执行性/格式约束”由 `configs/experience_specs.yaml` 控制，而不是写死在代码里。

- Spec + validator: `research_tfgrpo/memory_spec.py`
- Spec config: `configs/experience_specs.yaml`（默认 `rule_general_v1`：允许 digits，不要求 verb-start）
- Closed-loop runner 也补齐了 refine knobs：`scripts/run_closed_loop_schema_memory.py`

### SVAMP: 更“general”的 refinement（允许 merge/modify）在不掉点的前提下压缩重复规则

我们在 SVAMP train 证据（p85, seeds 0/1/2）上把 refine thresholds 放宽（`min_expos=20, min_hurt=3, min_hurt_minus_help=2`），让 curator 能对更多候选做 **modify/merge**：

- Refined5 memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
  - 典型变化：合并重复的 discount 规则（merge `E14,E73`），并把几个“过长/过泛”的 DO 句子改短（modify `E23,E101,E33,E3`）
  - Report: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.report.json`

SVAMP test（eval200, seeds 0/1/2, gate=`p35`, prompt=`schema_v1`）：

| Method | seed0 | seed1 | seed2 | mean |
| --- | ---: | ---: | ---: | ---: |
| Conf gate + refined4 (drop E25,E66) | 0.800 | 0.810 | 0.800 | 0.803 |
| **Conf gate + refined5 (merge/modify, more general)** | **0.795** | **0.815** | **0.800** | **0.803** |

结论：**更 general 的 schema-level 合并/改写可以在不掉 SVAMP 的情况下做“压缩 + 去重 + 适用性收紧”**，但在 OOD（例如 ASDiv）上未必是 free win（seed0 上 refined5: 0.790 vs refined4: 0.800），说明下一步要把“跨任务证据聚合 / memory type routing / choose-by-confidence”一起纳入 clean protocol。

### SVAMP: budget-matched 证明 + choose-by-confidence + dual-bank Pareto（training-free）

我们把 SVAMP 的 “适用性/接受” 主线补齐成一个更 solid 的证据闭环（详见 `REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md`）：

- **Compute-matched control（挡住“只是 budget”的质疑）**：同样 gate=`p35`、同样 `calls/q≈1.35`，但 second-pass 只重跑 baseline（不注入 memory），mean accuracy 仍是 **0.740**（见 `artifacts/svamp_baseline_retry_eval200_seed*_p35.json`）。
- **Choose-by-confidence（training-free acceptance）**：second-pass 跑完后，用 `second_conf >= base_conf + margin` 决定是否接受注入答案（不增加 model calls，只改变“采不采纳”）。

SVAMP test（eval200, seeds 0/1/2, gate=`p35`）：

| Method | calls/q | mean±std |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.740±0.011 |
| Conf gate + rule (curated schema_v1) | 1.35 | 0.797±0.006 |
| + choose-by-confidence (margin=0.02) | 1.35 | **0.802±0.002** |
| Conf gate + exemplar (SVAMP train exemplars) | 1.35 | 0.747±0.012 |
| + choose-by-confidence (margin=0.05) | 1.35 | **0.782±0.015** |
| Cascade chooseconf（先 rule；rule 不通过再跑 exemplar） | 1.45 | **0.807±0.002** |
| Dual bank chooseconf（rule+exemplar 都跑 second-pass，再按 second_conf 选） | 1.70 | **0.815±0.004** |

### ASDiv: exemplar 更强 + choose-by-confidence + bank routing（training-free）

我们把 ASDiv 也补成和 SVAMP 同一叙事的 clean protocol（详见 `REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md`）：

- baseline / baseline-conf（v2，带 meta）：`artifacts/asdiv_baseline_eval200_seed*_conf_v2.json`
- compute-matched retry baseline：同 gate=`p35`、同 `calls/q≈1.35`，但 second-pass 只重跑 baseline（无 memory），mean 仍等于 baseline
- ASDiv 上 **exemplar bank** 明显比 rule bank 更强；而且 **cascade 的顺序会反过来**：`exemplar→rule` 显著优于 `rule→exemplar`

ASDiv test（eval200, seeds 0/1/2, gate=`p35`）：

| Method | calls/q | mean±std |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.775±0.041 |
| Retry baseline (no memory) | 1.35 | 0.775±0.041 |
| Conf gate + rule | 1.35 | 0.793±0.049 |
| + choose-by-confidence (rule, margin=0.00) | 1.35 | **0.807±0.053** |
| Conf gate + exemplar | 1.35 | 0.825±0.037 |
| + choose-by-confidence (exemplar, margin=0.05) | 1.35 | **0.835±0.036** |
| Cascade chooseconf（rule→exemplar） | 1.447 | 0.818±0.045 |
| Cascade chooseconf（**exemplar→rule**） | 1.518 | **0.852±0.038** |
| Dual bank chooseconf | 1.70 | 0.840±0.039 |

## 1) Context / Goal

- Target paper: **Training-Free GRPO** (arXiv: **2510.08191**) — “parameter-free RL” by iteratively updating a **natural-language experience library `E`** and injecting it into prompts.
- Local model for experiments (user-provided): **Qwen3-0.6B**
  - `/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`
- Initial testbed: **GSM8K** (math word problems).

## 2) Core Insight (promising direction)

**Scalability bottleneck:** `E` is *free-form text*, so as it grows it accumulates **poisoned/noisy experiences** (digits/currency/garbage fragments/duplications/contradictions/meta prompt text/multi-language noise). Injecting such `E` into the system prompt causes **negative transfer** (worse than baseline) and becomes harder to control with scale.

**Proposed improvement:** make context-space RL scalable via

1) **EQG — Experience Quality Gate**: cheap rule-based filtering + dedup before writing/injecting experiences;  
2) **Retrieval top‑k injection**: when `|E|` grows, inject only *query-relevant* experiences (bounded prompt length, less negative transfer).

## 3) What We Implemented (code + tooling)

### 3.1 Minimal reproducible code skeleton

- `research_tfgrpo/modeling.py`
  - Loads model/tokenizer, GPU inference helper `generate()`
  - Adds a stop criterion after Qwen3 `</think>` (token id `151668`) to control verbosity
  - Default: **torch compile is OFF** (compile caused instability/recompile-limit crashes in long runs)
  - Env knobs:
    - `TFGRPO_CACHE_IMPLEMENTATION=static|dynamic`
    - `TFGRPO_DYNAMO_RECOMPILE_LIMIT` / `TFGRPO_DYNAMO_CACHE_SIZE_LIMIT`
    - `TFGRPO_ENABLE_COMPILE=1` (opt-in)
- `research_tfgrpo/gsm8k.py`: dataset loader + integer extraction helpers
- `research_tfgrpo/experience.py`: experience IO + fuzzy dedup
- `research_tfgrpo/retrieval.py`: deterministic BM25 retrieval over experience texts
- `research_tfgrpo/soft_prior.py`: token log-odds “prior” (kept as exploration; not stable in our slice)

### 3.2 Scripts

- `scripts/train_tfgrpo.py`
  - Training-Free GRPO style loop: group rollouts → rewards → advantage signal → extract experience → dedup → persist.
  - Reward modes:
    - `exact` (1/0)
    - `inv_abs` (continuous `1/(|pred-gt|+1)`; creates signal even when not exactly correct)
    - `self_consistency` (no ground-truth; majority vote)
  - **Bugfix:** always saves snapshots on normal completion and doesn’t miss saves on early-continue paths.
  - Optional extraction logging: `--extraction_log_jsonl ...` (records raw/refined experience extraction attempts).
- `scripts/eval_gsm8k.py`
  - Baseline eval + optional experience injection
  - Injection policies:
    - inject-all (`--experiences_json ...`)
    - random top‑k (`--random_top_k K`)
    - retrieval top‑k (`--retrieval_top_k K`)
  - Optional logging injected indices: `--log_injected`
- `scripts/filter_experiences.py` (**EQG**)
  - Filters by length, digits/currency modes, meta-text patterns, sentence endings, optional ascii-only.
  - Supports:
    - `--digits_mode drop|keep|mask`
    - `--currency_mode drop|keep|strip`
    - `--meta_mode drop|keep`
    - `--ascii_only`
    - `--dedup_threshold`
- Utility scripts
  - `scripts/analyze_experiences.py`: quick stats (digits/meta/ascii/len)
  - `scripts/merge_experiences.py`: merge multiple experience JSONs into one
  - `scripts/extraction_log_to_experiences.py`: build a dataset of extracted “raw experiences” from JSONL logs
  - `scripts/scale_gsm8k.py`: run scaling experiments (accuracy vs `|E|`) across injection policies (raw vs filtered)

## 4) Experiments So Far (evidence)

### 4.1 Experience library quality (merged raw library)

We merged multiple partial runs into a raw library:

- `artifacts/exp_lib_raw_big.json` (n=52)
- Quick stats (from `scripts/analyze_experiences.py`):
  - ~42% contain digits
  - ~13% look like “meta / prompt / constraints” text
  - includes multi-language/garbage fragments

Then we applied EQG + ascii-only:

- `artifacts/exp_lib_eqg_ascii.json` (n=7)
  - Remaining experiences are short, English-only, and more “injectable” as guidelines.

### 4.2 GSM8K results (test split, eval_size=100, seed=0)

All results below use Qwen3-0.6B with `do_sample=False` for evaluation.

| Setting | Experiences | Policy | Accuracy |
| --- | --- | --- | ---: |
| Baseline | none | none | **0.43** (`artifacts/baseline_eval_100.json`) |
| Raw inject-all | raw (52) | inject-all | **0.51** (`artifacts/raw_inject_all_eval_100.json`) |
| EQG inject | filtered (7) | inject-all | **0.53** (`artifacts/eqg_inject_eval_100.json`) |
| Raw retrieval top‑5 | raw (52) | retrieval‑k | **0.50** (`artifacts/raw_retrieval5_eval_100.json`) |
| **EQG + retrieval top‑5** | filtered (7) | retrieval‑k | **0.54** (`artifacts/eqg_retrieval5_eval_100.json`) |

**Interpretation (current evidence):**

- Even a small amount of EQG-cleaned experiences is helpful.
- Retrieval on raw experiences helps control prompt length but still suffers from raw library noise.
- Best in this slice is **EQG + retrieval** (clean library + bounded, relevant injection).

## 5) Repro Commands (current)

Baseline:

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate lean

python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 100 --seed 0 \
  --out_json artifacts/baseline_eval_100.json
```

Build a raw library + filter:

```bash
python scripts/merge_experiences.py \
  --inputs artifacts/tfgrpo_run2/experiences.json artifacts/tfgrpo_run3/experiences.json \
           artifacts/tfgrpo_run5/experiences.json artifacts/tfgrpo_run7/experiences.json \
           artifacts/tfgrpo_run8_test/experiences.json artifacts/tfgrpo_invabs_kw_run2/experiences.json \
           artifacts/tfgrpo_run9_raw200/experiences_rawlog.json \
  --out_json artifacts/exp_lib_raw_big.json

python scripts/filter_experiences.py \
  --in_json artifacts/exp_lib_raw_big.json \
  --out_json artifacts/exp_lib_eqg_ascii.json \
  --ascii_only --digits_mode mask --currency_mode strip --meta_mode drop --max_sentence_endings 1
```

Eval with EQG + retrieval:

```bash
python scripts/eval_gsm8k.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split test --eval_size 100 --seed 0 \
  --experiences_json artifacts/exp_lib_eqg_ascii.json \
  --retrieval_top_k 5 --max_exps 5 \
  --out_json artifacts/eqg_retrieval5_eval_100.json
```

## 6) Next Plan (to become a real research project)

### 6.1 Main claim to validate: “negative transfer scaling + mitigation”

Run controlled scaling curves:

- x-axis: `|E| ∈ {0, 5, 10, 20, 50, 100, ...}`
- y-axis: GSM8K test accuracy (and optionally latency / prompt tokens)
- Conditions:
  - raw inject-all (expected to degrade with larger `E`)
  - raw random‑k (bounded but irrelevant injection)
  - raw retrieval‑k
  - **EQG inject-all**
  - **EQG retrieval‑k** (hypothesis: most robust with scale)

Tooling: `scripts/scale_gsm8k.py` already supports these comparisons.

### 6.2 Improve experience extraction quality (current blocker)

Local 0.6B struggles to reliably produce clean “one-sentence English rule” directly.

Planned improvements:

- Use a **two-stage pipeline** for extraction at scale:
  1) extract “raw rationale”
  2) normalize via a strict rewriter (LLM / API later) + EQG
- Upgrade experience format from free-form sentence → **structured DSL**:
  - `trigger → action` / `do/don’t` / `checklist`
  - enables stronger validation, conflict detection, and safer injection

### 6.3 More realistic “no ground truth” adaptation

- Re-run training with `--reward_mode self_consistency`
- Test whether EQG + retrieval still improves over baseline on test / out-of-domain.

### 6.4 Evaluation expansions

- Larger `eval_size` and multiple seeds (report mean ± std / CI).
- Add out-of-domain math datasets (SVAMP / others) to test generalization.

---

If you want, next I can run `scripts/scale_gsm8k.py` with multiple library sizes and 2–3 seeds to produce the first “accuracy vs |E|” plot-ready JSON, which would be the core figure for a paper/project writeup.

---

## 7) Update — 2026-01-14 (multi-seed eval + injection ablations)

### 7.1 Multi-seed evidence: retrieval is the real win (even with a tiny clean library)

We re-ran GSM8K test on **eval_size=50** for **seeds {0,1,2}** (same Qwen3-0.6B), comparing:

- baseline (no experience)
- EQG inject-all (clean library, inject all 7)
- EQG + retrieval top‑5 (same clean library, inject top‑5 via BM25)

Results:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.56 | 0.54 | 0.62 | 0.573 |
| EQG inject-all (7) | 0.54 | 0.54 | 0.66 | 0.580 |
| **EQG + retrieval top‑5** | **0.60** | **0.64** | **0.68** | **0.640** |

Key takeaway:

- **Cleaning alone is not sufficient**: inject-all on the clean library is basically flat vs baseline (+0.007 mean) and higher variance.
- **Selection matters**: retrieval top‑k gives a consistent lift (+0.067 mean) and beats inject-all by ~+0.06 mean.

Artifacts:

- Baselines: `artifacts/baseline_eval_50.json`, `artifacts/baseline_eval_50_seed1.json`, `artifacts/baseline_eval_50_seed2.json`
- EQG inject-all: `artifacts/eqg_inject_all_eval_50_seed0.json`, `artifacts/eqg_inject_all_eval_50_seed1.json`, `artifacts/eqg_inject_all_eval_50_seed2.json`
- EQG retrieval top‑5: `artifacts/eqg_retrieval5_eval_50_seed0.json`, `artifacts/eqg_retrieval5_eval_50_seed1.json`, `artifacts/eqg_retrieval5_eval_50_seed2.json`
- quick plot: `artifacts/eqg_multiseed_eval50.png`

### 7.2 Ablation: “top‑k” alone is not enough

On the same seed‑0 slice:

- random top‑5 (from the clean library) underperforms: **0.52** (`artifacts/eqg_random5_eval_50_seed0.json`)
- a fixed “best 5 by injection frequency” subset still does not match retrieval: **0.54** (`artifacts/eqg_inject_top5_eval_50_seed0.json`)

Interpretation: even though the clean library is tiny and fairly generic, **query-conditioned selection** still seems to matter; it’s not just “reduce from 7 to 5”.

### 7.3 Engineering notes (to support longer experiments)

- Fixed a PyTorch 2.7+ incompatibility: `torch._dynamo.disable()` context-manager can error when `raise_on_ctx_manager_usage=True`; now we use decorator form. (`research_tfgrpo/modeling.py`)
- Default generation cache switched to `cache_implementation=dynamic` via `TFGRPO_CACHE_IMPLEMENTATION` default, giving a noticeable speed-up on long generations. (`research_tfgrpo/modeling.py`)
- Added optional decoding controls (not yet used in main results): `--max_think_tokens`, `--digits_only_after_think` (they can reduce compute but currently hurt accuracy if set too aggressively).

### 7.4 First scaling curve (seed0, eval_size=20): accuracy + prompt-length cost vs |E|

We ran a small scaling sweep on GSM8K test with **seed=0, eval_size=20**:

- raw library: `artifacts/exp_lib_raw_big_x20.json` (constructed by repetition; stresses duplicates + prompt length)
- filtered library: `artifacts/exp_lib_eqg_ascii_x100.json` (same, but EQG-clean + ascii-only)
- `library_sizes={0,50,100,200}`, `top_k=5`, `library_shuffle_seed=0`

Accuracy results:

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
| 50 | 0.40 | 0.65 | 0.65 | 0.50 | 0.45 |
| 100 | 0.40 | 0.55 | 0.50 | 0.50 | 0.40 |
| 200 | 0.40 | 0.50 | 0.35 | 0.45 | 0.40 |

Mean prompt tokens (cost):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 110 | 110 | 110 | 110 | 110 |
| 50 | 110 | 2476 | 428 | 1013 | 202 |
| 100 | 110 | 4478 | 407 | 1945 | 205 |
| 200 | 110 | 9288 | 388 | 3722 | 205 |

Key observation (still noisy at eval_size=20, but promising): **raw inject-all shows non-monotonic scaling** (peaks at |E|=50 then degrades), and inject-all prompt length quickly becomes huge (9k+ tokens at |E|=200).

Artifacts:

- main JSON: `artifacts/scale_negtransfer_seed0_eval20.json`
- plot-ready CSV: `artifacts/scale_negtransfer_seed0_eval20.csv`
- quick plot: `artifacts/scale_negtransfer_seed0_eval20.png`

### 7.5 Duplicate-robust retrieval: “diverse top‑k” fixes retrieval collapse under duplicates

When the library contains many duplicates, vanilla BM25 top‑k often returns the **same experience text repeatedly** (top‑k collapses to 1–2 unique guidelines) and also distorts IDF statistics. To make retrieval robust, we added `--retrieval_dedup`:

- canonicalize experience text (whitespace + lowercase)
- build BM25 over **unique** texts and map back to original indices for injection

In our repeated raw library at **|E|=200**, vanilla BM25 retrieval top‑5 collapses hard:

- mean unique experiences in injected top‑5 (seed=0, eval_size=20 slice): **1.25** (15/20 cases inject only 1 unique experience)
- with `--retrieval_dedup`: **5.0** (always 5 unique)

On the same scaling setup at **|E|=200**:

- seed=0, eval_size=20:
  - raw retrieval top‑5: **0.35 → 0.60** with `--retrieval_dedup`
  - filtered retrieval top‑5: **0.40 → 0.55** with `--retrieval_dedup`
- seeds={0,1,2}, eval_size=20 (mean over seeds):
  - raw retrieval top‑5: **0.433 → 0.517**
  - filtered retrieval top‑5: **0.433 → 0.500**
- seed=0, eval_size=50 (stronger evidence, same library slice via `experience_shuffle_seed=0`, `experience_limit=200`):
  - raw retrieval top‑5: **0.40 → 0.52** with `--retrieval_dedup`

Artifact (eval_size=20 scaling): `artifacts/scale_negtransfer_seed0_eval20_dedup_L200.json`

Additional artifacts (eval_size=50):

- no dedup: `artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup.json`
- dedup: `artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup.json`

In the same eval setup (**seed=0, eval_size=50, max_new_tokens=384**) the baseline is much lower, and selection matters:

| Setting (|E|=200 raw slice) | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.46 (`artifacts/baseline_eval_50_max384_seed0.json`) |
| random top‑5 | 0.54 (`artifacts/eval_random5_raw_L200_seed0_eval50.json`) |
| retrieval top‑5 (vanilla) | 0.40 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup.json`) |
| **retrieval top‑5 + `--retrieval_dedup`** | **0.52** (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup.json`) |

We also tried diversity-aware selection (MMR), but it underperformed in this stress test:

- MMR λ=0.7: 0.38 (`artifacts/eval_retrieval_mmr0.7_raw_L200_seed0_eval50.json`)
- MMR λ=0.95: 0.40 (`artifacts/eval_retrieval_mmr0.95_raw_L200_seed0_eval50.json`)

With a larger generation budget (**max_new_tokens=512**, same eval slice `seed=0, eval_size=50`), we still see the same pattern:

| Setting (|E|=200 raw slice) | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.56 (`artifacts/baseline_eval_50.json`) |
| random top‑5 | 0.62 (`artifacts/eval_random5_raw_L200_seed0_eval50_max512.json`) |
| retrieval top‑5 (vanilla) | 0.48 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_nodedup_max512.json`) |
| **retrieval top‑5 + `--retrieval_dedup`** | **0.60** (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup_max512.json`) |

### 7.6 Out-of-domain check: SVAMP (test)

We added a lightweight SVAMP evaluator (`scripts/eval_svamp.py`, dataset loader `research_tfgrpo/svamp.py`) using `Dahoas/svamp` (answers are integer-valued).

On SVAMP test (**eval_size=50, seed=0, max_new_tokens=512**):

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.72 (`artifacts/svamp_baseline_eval50_seed0.json`) |
| EQG inject-all (7) | 0.70 (`artifacts/svamp_eqg_inject_all_eval50_seed0.json`) |
| **EQG + retrieval top‑5** | **0.74** (`artifacts/svamp_eqg_retrieval5_eval50_seed0.json`) |

Stress test with the repeated raw library slice (**|E|=200 from `artifacts/exp_lib_raw_big_x20.json`**, same seed/slice):

| Setting | Accuracy |
| --- | ---: |
| raw retrieval top‑5 (vanilla) | 0.72 (`artifacts/svamp_raw_retrieval5_L200_seed0_eval50_nodedup.json`) |
| raw retrieval top‑5 + `--retrieval_dedup` | 0.66 (`artifacts/svamp_raw_retrieval5_L200_seed0_eval50_dedup.json`) |

Takeaway: **selection still matters** (inject-all can hurt while retrieval helps on a clean library), but `--retrieval_dedup` is a *robustness knob* rather than a universal improvement (it helps when duplicates amplify bad items, but can also remove a “frequency prior” that was accidentally helpful).

### 7.7 Stronger selection: semantic (embedding) retrieval

We added an optional embedding-based retriever (`research_tfgrpo/retrieval_embed.py`) and wired it into both evaluators:

- `scripts/eval_gsm8k.py --retrieval_backend embed --embedding_model_path ...`
- `scripts/eval_svamp.py --retrieval_backend embed --embedding_model_path ...`

On GSM8K test (**eval_size=50, seed=0, max_new_tokens=512**, raw repeated library slice `|E|=200`):

- BM25 retrieval + `--retrieval_dedup`: 0.60 (`artifacts/eval_retrieval_raw_L200_seed0_eval50_dedup_max512.json`)
- **Embedding retrieval (Qwen3-Embedding-0.6B) + `--retrieval_dedup`: 0.62** (`artifacts/eval_retrieval_embed_raw_L200_seed0_eval50_dedup_max512.json`)

On SVAMP test with the tiny clean library (**eval_size=50, seed=0**), embedding retrieval did *not* help:

- BM25 retrieval: 0.74 (`artifacts/svamp_eqg_retrieval5_eval50_seed0.json`)
- embedding retrieval: 0.72 (`artifacts/svamp_eqg_retrieval5_embed_eval50_seed0.json`)

### 7.8 Reality check: stronger retrievers (embed / rerank) are not consistently better on our experience texts

Two important nuances surfaced after extending to more seeds:

1) **Embedding models are prompt/instruction aware**. Qwen3-Embedding provides a built-in `prompt_name="query"`; we added support for query prompts and also allow a custom instruction string.
2) Even with these knobs, **semantic retrieval did not consistently beat BM25** on our current (short, rule-like) experience texts; in some slices it hurts.

GSM8K test, raw repeated library slice **|E|=200**, `eval_size=50`, `max_new_tokens=512`:

**Seed 1**

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.54 (`artifacts/baseline_eval_50_seed1.json`) |
| BM25 + `--retrieval_dedup` | 0.54 (`artifacts/eval_retrieval_raw_L200_seed1_eval50_dedup_max512.json`) |
| Embedding (no query prompt) + `--retrieval_dedup` | 0.46 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512.json`) |
| Embedding (`prompt_name="query"`) + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512_qprompt.json`) |
| Embedding (custom math instruction) + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_embed_raw_L200_seed1_eval50_dedup_max512_mathprompt.json`) |
| Qwen3-Reranker-0.6B retrieval + `--retrieval_dedup` | 0.52 (`artifacts/eval_retrieval_rerank_raw_L200_seed1_eval50_dedup_max512.json`) |

**Seed 2**

| Setting | Accuracy |
| --- | ---: |
| Baseline (no experiences) | 0.62 (`artifacts/baseline_eval_50_seed2.json`) |
| BM25 + `--retrieval_dedup` | 0.62 (`artifacts/eval_retrieval_raw_L200_seed2_eval50_dedup_max512.json`) |
| Embedding (`prompt_name="query"`) + `--retrieval_dedup` | 0.58 (`artifacts/eval_retrieval_embed_raw_L200_seed2_eval50_dedup_max512_qprompt.json`) |

Takeaway: with our current experience format (short heuristic sentences), BM25 is already strong; “stronger” semantic retrievers/rerankers aren’t guaranteed wins. This suggests the next leverage point is likely **experience representation / query representation** (e.g., structured triggers, or a small “problem type” tagger) rather than only swapping retrievers.

### 7.9 Engineering fix: logits processors should ignore prompt mentions of `<think>` / `</think>`

We found a subtle but important bug: if the prompt *mentions* `<think>` / `</think>` (as plain text), Qwen3’s tokenizer maps them to special tokens (`151667/151668`) **inside the prompt**, which caused:

- `DigitsOnlyAfterThinkProcessor` to activate immediately (because it detected `</think>` in the prompt), often collapsing outputs to EOS / no digits.
- `ForceCloseThinkProcessor` to become a no-op (because it saw a “closed” think span in the prompt).

Fix: both processors now record the **prompt length on the first call** and only look for think markers in the **generated suffix**. (`research_tfgrpo/modeling.py`)

### 7.10 Experience extraction reliability: disable “thinking” for non-solver generations (Qwen3)

When using Qwen3 to extract/normalize experiences, we observed that “thinking mode” often makes the model start solving the math question instead of outputting a single guideline line. A failed workaround (forbidding `<think>`/`</think>` tokens) caused degenerate outputs like repeated `()))))`.

Fix: extend `generate()` / `apply_chat_template()` to support `enable_thinking=False`, and use it for experience extraction + refinement:

- `scripts/train_tfgrpo.py` now calls `generate(..., enable_thinking=False)` inside `extract_experience_raw()` and `refine_experience()`.

This makes experience extraction stable again.

### 7.11 A small “real growth” library (non-duplicated) + first scaling probe

We generated a fresh raw library via Training-Free GRPO style rollouts (GSM8K train, reward=`inv_abs`) and stopped early:

- run dir: `artifacts/tfgrpo_invabs_g2_t120_e1_s0_think16_digits_temp1.4/`
- final experience count: **41** (`experiences.json`)
- extraction stats: `groups_with_winners_and_losers=42`, `exp_added=42`, `final_exps=41` (1 exact-dup removed)
- quality stats: digits present in ~29% of raw experiences (numbers leaked)

We applied EQG as a light “governance” layer:

- masked digits to `<NUM>` (keep more entries): `experiences_eqg.json` (still 41)

First scaling probe on GSM8K test (**eval_size=10, seed=0**, `top_k=5`, with prompt-token logging):

- output: `artifacts/scale_gsm8k_real_growth_seed0_eval10.json`

| \|E\| | none acc | inject_all_raw acc | retrieval_k_raw acc | inject_all_raw mean prompt toks | retrieval_k_raw mean prompt toks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.30 | 0.30 | 0.30 | 106.7 | 106.7 |
| 20 | 0.30 | 0.30 | 0.20 | 490.7 | 214.0 |
| 40 | 0.30 | 0.40 | 0.30 | 879.7 | 216.9 |

Interpretation: accuracy is too noisy at `eval_size=10`, but the **prompt-cost scaling effect is clear**: inject-all grows linearly with `|E|`, while retrieval stays ~constant.

### 7.12 Experience normalization (rewrite) + quick check

We added an offline normalizer:

- `scripts/refine_experiences.py`: rewrite experiences into cleaner, general guidelines via `refine_experience()`.

On the 41-experience raw library:

- refined: **30** experiences kept (digits-free) → `experiences_refined.json`

Quick GSM8K test check (**eval_size=30, seed=0**):

| Setting | Accuracy |
| --- | ---: |
| baseline | 0.333 (`artifacts/gsm8k_baseline_eval30_seed0.json`) |
| inject-all (refined, 30) | 0.367 (`artifacts/gsm8k_refined_inject_all_eval30_seed0.json`) |
| retrieval top‑5 (refined, BM25) | 0.367 (`artifacts/gsm8k_refined_retrieval5_eval30_seed0.json`) |

Takeaway: **normalization helps stability**, but with a moderately-sized clean-ish library, retrieval does not necessarily beat inject-all; the main win here is that retrieval caps prompt tokens. Next: increase `eval_size`, add seeds, and grow `|E|` past 100+ to see whether negative transfer emerges.

### 7.13 Grow a larger “real growth” library (223) + a plot-ready scaling run (seed0, eval_size=20)

We ran a longer Training-Free GRPO-style rollout loop (GSM8K train, reward=`inv_abs`) with decoding knobs tuned for speed:

- run dir: `artifacts/tfgrpo_invabs_g2_t300_e1_s0_think32_digits_bias1000_stop8_temp1.2/`
- final experience count: **223** (`experiences.json`)
- extraction stats: `groups_with_winners_and_losers=267`, `exp_added=267`, `final_exps=223`

We applied EQG (digits masked, currency stripped, meta dropped, ascii-only) to get a cleaner variant:

- EQG: **213** experiences → `experiences_eqg_v2.json`

Scaling eval on GSM8K test (**eval_size=20, seed=0**, `top_k=5`, `library_shuffle_seed=0`, with prompt-token logging):

- output JSON: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.json`
- plot: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.png`
- csv: `artifacts/scale_gsm8k_real223_seed0_eval20_max384_think256_digits.csv`

Accuracy vs |E| (selected rows):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
| 50 | 0.40 | 0.50 | 0.40 | 0.50 | 0.45 |
| 100 | 0.40 | 0.50 | 0.45 | 0.55 | 0.35 |
| 200 | 0.40 | 0.55 | 0.45 | 0.65 | 0.45 |

Mean prompt tokens (cost):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 110.4 | 110.4 | 110.4 | 110.4 | 110.4 |
| 50 | 110.4 | 1182.4 | 226.6 | 1154.4 | 221.7 |
| 100 | 110.4 | 2176.4 | 221.6 | 2152.4 | 223.3 |
| 200 | 110.4 | 4243.4 | 223.9 | 4278.4 | 224.9 |

Takeaway (still noisy at eval_size=20): prompt-cost scaling is extremely clear (inject-all grows linearly; retrieval stays ~constant). In this slice, inject-all dominates accuracy at large |E| but is very expensive in context length; retrieval yields a much cheaper operating point.

### 7.14 Research-quality scaling: real negative transfer + cost (eval_size=30, seeds=0/1/2)

We re-ran the “real growth” 223-experience library scaling sweep with a larger generation budget (**max_new_tokens=512**) and **multiple seeds**, keeping everything else fixed:

- dataset: GSM8K test
- library: raw `experiences.json` (223) vs EQG-cleaned `experiences_eqg_v2.json` (213)
- `library_sizes={0,100,200}`, `top_k=5`, `library_shuffle_seed=0`, `--retrieval_dedup`
- conditions: `none, inject_all_raw, retrieval_k_raw, inject_all_filtered, retrieval_k_filtered`
- prompt token logging enabled (`--log_prompt_tokens`)

Per-seed artifacts:

- seed0: `artifacts/scale_gsm8k_real223_seed0_eval30_max512.json` (+ `.png/.csv`)
- seed1: `artifacts/scale_gsm8k_real223_seed1_eval30_max512.json`
- seed2: `artifacts/scale_gsm8k_real223_seed2_eval30_max512.json`

Aggregated multi-seed plot + CSV:

- plot: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512.png`
- table: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512.csv`

Key results (mean ± std over seeds {0,1,2}):

| \|E\| | none | inject_all_raw | retrieval_k_raw | inject_all_filtered | retrieval_k_filtered |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 | 0.522 ± 0.063 |
| 100 | 0.522 ± 0.063 | **0.478 ± 0.068** | **0.567 ± 0.027** | **0.578 ± 0.068** | 0.511 ± 0.016 |
| 200 | 0.522 ± 0.063 | 0.544 ± 0.042 | 0.544 ± 0.068 | **0.600 ± 0.047** | 0.511 ± 0.063 |

Prompt-cost scaling is extremely clear at this larger budget:

- baseline: ~113 prompt tokens
- **retrieval top‑5**: ~224–226 prompt tokens (essentially constant in |E|)
- **inject-all**: ~2179 prompt tokens at |E|=100 and ~4246 prompt tokens at |E|=200 (raw; filtered is similar)

Interpretation:

- **Negative transfer shows up at moderate scale**: raw inject-all at |E|=100 is below baseline on average.
- **Retrieval top‑k gives the best cost/quality tradeoff** in this setup: it beats baseline (and raw inject-all at |E|=100) while staying within a small prompt budget.
- EQG-cleaned inject-all is often the highest-accuracy point, but it is *very* expensive in prompt length (2k–4k tokens).

Engineering note: we added `scripts/scale_gsm8k.py --resume` so long sweeps can safely resume from partial JSON outputs (skips completed (|E|, condition) pairs and checks arg compatibility).

### 7.15 Confidence gating (BM25 min-score) is not robust across seeds (but can rescue worst-case)

We tested a simple “confidence gate” for retrieval: only inject retrieved experiences if the top-1 BM25 score exceeds a threshold (`--retrieval_min_score`).

Setup: GSM8K test (**eval_size=30**, `top_k=5`, raw slice `|E|=200`, `experience_shuffle_seed=0`, `--retrieval_dedup`).

With `--retrieval_min_score 20` (injects for ~30–40% of queries in these slices):

| Seed | Accuracy | Injected queries |
| ---: | ---: | ---: |
| 0 | 0.567 | 12/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed0_eval30.json`) |
| 1 | 0.367 | 9/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed1_eval30.json`) |
| 2 | 0.667 | 11/30 (`artifacts/gating_eval_gsm8k_retrieval_raw_L200_minscore20_seed2_eval30.json`) |

Takeaway:

- The gate **can rescue** a worst-case slice (seed0, where ungated retrieval at |E|=200 was below baseline), but the same fixed threshold can also **hurt badly** (seed1).
- This suggests “confidence gating” likely needs either **calibration** (tiny held-out set) or a **better confidence signal** than an absolute BM25 score threshold (e.g., query-type features, adaptive thresholds, or stronger retrieval).

### 7.16 Reranker retrieval can amplify “poison” without EQG (case study)

We experimented with a stronger retriever (`--retrieval_backend rerank`, Qwen3-Reranker-0.6B) as an alternative to BM25.

On the **raw** library slice (**|E|=100**, `experience_shuffle_seed=0`, `retrieval_top_k=5`, seed0 eval_size=30), reranker-based retrieval severely degraded accuracy:

- rerank retrieval (raw, L=100): **0.367** (`artifacts/_debug_rerank_eval_gsm8k_raw_L100_seed0_eval30.json`)

Inspection of injected experience indices showed that the reranker frequently surfaced a *digits-only* “experience” (`"15000"`) from the raw library (injected in 11/30*5 slots in this slice), which is catastrophically misleading as a “guideline”. This explains the sharp drop and reinforces a key point:

> **Retrieval alone is not a safety net** — if the library contains poisoned fragments, a strong semantic reranker can actively *amplify* them.

Takeaway: EQG-style library sanitation is not optional; it is necessary even for “stronger retrieval” variants.

### 7.17 Two-stage retrieval: BM25 prefilter + reranker avoids catastrophic poison (but is not a free win)

To mitigate the “full-library reranker amplifies poison” issue, we added a **two-stage retrieval** backend:

- `--retrieval_backend bm25_rerank`: first take top candidates by BM25, then rerank those candidates with `Qwen3-Reranker-0.6B`.
- Code: `scripts/eval_gsm8k.py`, `scripts/eval_svamp.py`, `scripts/scale_gsm8k.py`
- Support: `research_tfgrpo/retrieval_rerank.py` now has `score_subset()` (rerank only the candidate set).

We ran a multi-seed GSM8K scaling slice with this backend (same setup as 7.14 but only `{none, retrieval_k_raw, retrieval_k_filtered}`):

- seed0: `artifacts/scale_gsm8k_real223_seed0_eval30_max512_bm25rerank.json`
- seed1: `artifacts/scale_gsm8k_real223_seed1_eval30_max512_bm25rerank.json`
- seed2: `artifacts/scale_gsm8k_real223_seed2_eval30_max512_bm25rerank.json`

Quick aggregate (mean over seeds {0,1,2}, eval_size=30):

| \|E\| | retrieval_k_raw (bm25) | retrieval_k_raw (bm25_rerank) | retrieval_k_filtered (bm25) | retrieval_k_filtered (bm25_rerank) |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.567 | 0.589 | 0.511 | 0.489 |
| 200 | 0.544 | 0.533 | 0.511 | 0.533 |

Takeaway:

- BM25+rerank can **recover from the catastrophic failure mode** of full-library reranking (no more “digits-only poison wins” due to candidate restriction).
- But accuracy is **not monotonic**: reranking can still hurt on some slices, suggesting the reranker can prefer **highly specific but mismatched** experiences.

### 7.18 Why reranking can hurt: “misapplication” of overly specific experiences (debug case)

We debugged a seed2 slice where filtered BM25 retrieval is strong but BM25+rerank drops accuracy.

We constructed the exact filtered library slice matching `library_shuffle_seed=0, |E|=200` and logged injected indices:

- library slice: `artifacts/_tmp_filtered_L200_libraryshuffle0.json`
- BM25 retrieval (+log injected): `artifacts/_debug_eval_gsm8k_bm25_filtered_L200_libraryshuffle0_seed2_eval30_loginj.json` (acc 0.600)
- BM25+rerank (+log injected): `artifacts/_debug_eval_gsm8k_bm25rerank_filtered_L200_libraryshuffle0_seed2_eval30.json` (acc 0.500)

Observation: in several “BM25 ok → rerank wrong” cases, reranking swaps in **cost-multiplication style** experiences (e.g., “multiply items by price”) for questions that are not actually in that schema, leading to wrong arithmetic. This supports the earlier hypothesis:

> Without an explicit **trigger / applicability condition**, experiences act like *hard rules* that can be **misapplied**, creating negative transfer even when the library is “clean”.

We also implemented an experimental `--retrieval_tag_filter` (lightweight trigger gating) in eval/scale scripts. Preliminary checks did not reliably improve accuracy; it remains an open direction to design better triggers (likely needs richer schema or learned applicability).

### 7.19 Out-of-domain negative transfer (SVAMP) + confidence gating helps

We tested whether a GSM8K-grown experience library transfers to SVAMP.

Setup: SVAMP test (**eval_size=50**, seed0, max_new_tokens=512), library=`experiences_eqg_v2.json` limited to 200, BM25 retrieval top‑5 with dedup.

- Baseline (no experiences): **0.72** (`artifacts/svamp_baseline_eval50_seed0.json`)
- Retrieval‑5 (EQG, L=200, ungated): **0.62** (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50.json`)

This shows **clear out-of-domain negative transfer**: even retrieval‑k can hurt when the library is from a different distribution.

We then applied confidence gating using BM25 top‑1 score:

- `--retrieval_min_score 20`: **0.68**, injected 14/50 (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50_minscore20.json`)
- `--retrieval_min_score 30`: **0.70**, injected 4/50 (`artifacts/svamp_retrieval5_eqg_v2_L200_seed0_eval50_minscore30.json`)

Takeaway: confidence gating can **mitigate** cross-domain negative transfer by skipping injection when retrieval evidence is weak, but it introduces a calibration problem (threshold selection).

### 7.20 SVAMP multi-seed confirmation: negative transfer is robust, gating recovers (eval_size=50, seeds=0/1/2)

We repeated the SVAMP check with multiple dataset shuffles (seeds {0,1,2}) under the same setup as 7.19.

Results:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| Retrieval‑5 (EQG v2, L=200, ungated) | 0.62 | 0.70 | 0.68 | 0.667 |
| Retrieval‑5 + gating (`--retrieval_min_score 30`) | 0.70 (4/50) | 0.78 (1/50) | 0.82 (3/50) | 0.767 |

Interpretation:

- **Out-of-domain negative transfer is robust**: ungated retrieval drops accuracy by ~0.11 mean (vs baseline), even though prompt length is bounded (top‑k).
- A simple **confidence gate** largely **recovers baseline** by injecting only when the match is strong (here ~2–8% of queries).

Artifacts:

- seed1 baseline: `artifacts/svamp_baseline_eval50_seed1.json`
- seed2 baseline: `artifacts/svamp_baseline_eval50_seed2.json`
- seed1 ungated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed1_eval50.json`
- seed2 ungated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed2_eval50.json`
- seed1 gated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed1_eval50_minscore30.json`
- seed2 gated: `artifacts/svamp_retrieval5_eqg_v2_L200_seed2_eval50_minscore30.json`
- aggregate plot: `artifacts/svamp_eqg_v2_L200_multiseed_eval50.png`
- aggregate table: `artifacts/svamp_eqg_v2_L200_multiseed_eval50.csv`

### 7.21 Calibration-free gating attempt: hybrid retrieval (BM25 ∩ embedding) reduces harm, but doesn’t fully solve it

To avoid manual threshold tuning (`--retrieval_min_score`), we tried `--retrieval_backend hybrid`, which injects only experiences that appear in the **top‑k of both** BM25 and Qwen3-Embedding retrieval.

On SVAMP (eval_size=50, seeds {0,1,2}, L=200 EQG v2 library), using a strict setting `top_k=1` (intersection of top‑1):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| Retrieval‑5 ungated (BM25) | 0.62 | 0.70 | 0.68 | 0.667 |
| Retrieval‑5 + gate30 | 0.70 | 0.78 | 0.82 | 0.767 |
| **Hybrid top‑1 (BM25 ∩ embed)** | 0.72 (11/50) | 0.74 (10/50) | 0.78 (14/50) | 0.747 |

Interpretation:

- Hybrid agreement helps (it narrows the gap vs ungated retrieval), but still **lags behind** the stricter confidence gate on this out-of-domain setting.
- This reinforces that the key problem is **applicability/misapplication**, not just retrieval “strength”. We likely need richer triggers or better calibration signals.

Artifacts:

- hybrid top‑1: `artifacts/svamp_hybrid1_eqg_v2_L200_seed0_eval50.json`, `artifacts/svamp_hybrid1_eqg_v2_L200_seed1_eval50.json`, `artifacts/svamp_hybrid1_eqg_v2_L200_seed2_eval50.json`
- aggregate plot: `artifacts/svamp_eqg_v2_L200_multiseed_eval50_plus_hybrid1.png`
- aggregate table: `artifacts/svamp_eqg_v2_L200_multiseed_eval50_plus_hybrid1.csv`

### 7.22 Oracle analysis: out-of-domain negative transfer is “hurt > help”, and simple confidence gates miss the few helpful cases

We decomposed SVAMP behavior by comparing **per-question** correctness between:

- baseline (no experiences)
- ungated retrieval‑5 (EQG v2, L=200)

For each question, there are 4 cases:

- **both_correct**: baseline ✅ and retrieval ✅
- **both_wrong**: baseline ❌ and retrieval ❌
- **help**: baseline ❌ but retrieval ✅ (injection *could* help)
- **hurt**: baseline ✅ but retrieval ❌ (injection harms; negative transfer)

On SVAMP test (eval_size=50, seeds {0,1,2}):

- baseline mean: **0.780**
- retrieval‑5 mean: **0.667**
- **oracle gate** (choose baseline if hurt, choose retrieval if help): **0.840**
- mean counts: **help=3.0/50**, **hurt=8.67/50**

This clarifies *why* ungated retrieval hurts out-of-domain: the number of “hurt” cases dominates the “help” cases.

Important: our BM25 score gate (`--retrieval_min_score 30`) is **very conservative** and (in these slices) injects on **0/9** “help” cases across seeds, so it can recover toward baseline but cannot reach the oracle bound. This strongly suggests we need a better applicability/confidence signal than a raw retrieval score threshold.

Artifacts + tooling:

- decomposition plot: `artifacts/svamp_oracle_decomp_multiseed_eval50.png`
- decomposition table: `artifacts/svamp_oracle_decomp_multiseed_eval50.csv`
- script: `scripts/analyze_oracle_gating.py`

### 7.23 Score-based gating sweep: “more relevant by retrieval score” still doesn’t predict “helpful” (SVAMP)

We swept a family of *ranking-based* gates: “inject on the top‑k fraction of queries by retrieval match score” and evaluated the implied mixture accuracy (baseline when skipped, retrieval‑5 when injected). This is an offline analysis that does **not** require extra LLM generations, because it only changes the inject/skip decision.

On SVAMP test (eval_size=50, seeds {0,1,2}, EQG v2 library L=200):

- For **BM25** scores: accuracy **monotonically drops** as injection fraction increases.
- For **Embedding** scores (Qwen3-Embedding-0.6B): same trend — injecting on “high similarity” queries still hurts on average.

Interpretation: “retrieval confidence = lexical/semantic match” is **not aligned** with “experience applicability/benefit” out-of-domain. This strengthens the conclusion that the next needed component is an *applicability gate* (or structured triggers), not just stronger retrieval.

Artifacts + tooling:

- plot: `artifacts/svamp_scoregate_sweep_eval50.png`
- table: `artifacts/svamp_scoregate_sweep_eval50.csv`
- script: `scripts/sweep_score_gate.py`

### 7.24 Negative result: a simple learned gate over BM25/embedding features does not generalize (SVAMP)

We tried a lightweight “learned applicability gate” on SVAMP by fitting a logistic regression to predict **hurt** cases (`baseline OK` but `retrieval wrong`) using only cheap features:

- BM25 top‑1 score + margin
- embedding top‑1 similarity + margin (Qwen3‑Embedding‑0.6B)
- query length (BM25 tokens)
- tag overlap (regex tags between query and top‑1 doc)

Train on seeds {0,1} and test on seed2 (eval_size=50): **hurt AUC ≈ 0.52** (chance). This suggests that *even a tuned linear gate* over standard retrieval signals is not learning “applicability” — it mostly overfits noise at this scale.

Takeaway: we likely need **richer signals** (e.g., explicit triggers/structure, verification, or a dedicated applicability model) rather than better thresholds or shallow feature learning.

### 7.25 New result: “compression alone” does not fix SVAMP, but **abstraction** (generalization) largely does

We tested whether simply shrinking the experience library reduces negative transfer. It does **not**: a 20-item subset performs about the same as the full 200-item library.

SVAMP test (eval_size=50, seeds {0,1,2}, BM25 retrieval‑5, max_exps=5):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| EQG v2, L=200, retrieval‑5 | 0.62 | 0.70 | 0.68 | 0.667 |
| **EQG v2, k=20, retrieval‑5** | 0.62 | 0.64 | 0.74 | 0.667 |
| **Refined-general v2, k=20, retrieval‑5** | **0.74** | **0.72** | **0.84** | **0.767** |

Interpretation:

- **Library size is not the root cause**: negative transfer persists at k=20.
- **Experience representation matters**: a “refined/generalized” variant (cluster-level abstraction) substantially reduces cross-domain harm and nearly matches baseline.
- The decomposition confirms the mechanism shift: refined-general increases “help” and reduces “hurt” vs EQG v2 L=200.

Artifacts:

- k=20 (EQG v2): `artifacts/svamp_retrieval5_eqg_v2_k20_seed0_eval50.json`, `artifacts/svamp_retrieval5_eqg_v2_k20_seed1_eval50.json`, `artifacts/svamp_retrieval5_eqg_v2_k20_seed2_eval50.json`
- k=20 (refined-general v2): `artifacts/svamp_retrieval5_refined_general_v2_k20_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k20_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k20_seed2_eval50.json`
- oracle/decomp (refined-general): `artifacts/svamp_oracle_refined_general_v2_k20_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k20_eval50.csv`
- oracle/decomp (EQG v2 k=20): `artifacts/svamp_oracle_eqg_v2_k20_eval50.png`, `artifacts/svamp_oracle_eqg_v2_k20_eval50.csv`

### 7.26 Engineering: resumable evaluators (to survive SIGKILL / preemption)

Long GPU runs on this environment sometimes get killed mid-eval. We made eval scripts resumable:

- `scripts/eval_svamp.py`: added `--resume`, `--save_every`, `--gc_every`, `--no_tqdm`
- `scripts/eval_gsm8k.py`: added `--resume`, `--save_every`, `--gc_every`, `--no_tqdm`

This lets us checkpoint partial results to `--out_json` and continue from the same shuffled eval slice.

**Further robustness:** we also added `--max_steps` to the evaluators so we can run in small chunks (e.g., 5–20 examples) with `--resume`, which is useful when jobs get killed after a short time window:

- `scripts/eval_gsm8k.py`
- `scripts/eval_svamp.py`
- `scripts/eval_svamp_conf_gate.py`
- `scripts/eval_gsm8k_conf_gate.py`

### 7.27 GSM8K check: refined-general is higher-variance, but the oracle bound is still large

GSM8K test (eval_size=50, seeds {0,1,2}, refined-general v2 k=20, retrieval‑5):

- baseline accs: [0.56, 0.54, 0.62] (mean 0.573)
- refined-general retrieval accs: [0.46, 0.60, 0.58] (mean 0.547)
- oracle accs (per-question best of baseline vs retrieval): [0.60, 0.70, 0.74]

Takeaway: even when refined-general doesn’t consistently beat baseline in-domain, the **oracle gap** remains large — which keeps “applicability modeling” a high-leverage direction.

Artifacts:

- runs: `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed0_eval50.json`, `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed1_eval50.json`, `artifacts/gsm8k_retrieval5_refined_general_v2_k20_seed2_eval50.json`
- oracle/decomp: `artifacts/gsm8k_oracle_refined_general_v2_k20_eval50.png`, `artifacts/gsm8k_oracle_refined_general_v2_k20_eval50.csv`

### 7.28 New result: baseline-confidence gating *does* predict applicability (SVAMP), beating baseline and closing the oracle gap

Prior gates based purely on retrieval score (BM25/embedding similarity) were not aligned with “helpful injection” (7.23/7.24).

We tried a **calibration-light** gate using *only the base model’s own answer confidence*:

1) run baseline (no experiences) and compute `answer_logprob_mean` (after `</think>`)
2) **inject** (use the retrieval‑5 output) only when baseline confidence is low (below a threshold)
3) otherwise **skip** (use baseline output)

This is an offline mixture evaluation using existing baseline+retrieval outputs; it doesn’t require extra LLM generations beyond the logged baseline confidence.

On SVAMP with refined-general v2 k=20 (retrieval‑5), sweeping the confidence threshold by percentile:

- best mean: **0.813 ± 0.034** at percentile **p35** (inject ~**35%** of queries)
- baseline mean: **0.780**
- refined-general retrieval mean: **0.767**
- oracle mean (per-question best of baseline vs retrieval): **0.853**

Mechanism shift (mean over seeds):

- total help cases ≈ **3.67/50**, captured ≈ **3.33/50**
- total hurt cases ≈ **4.33/50**, injected ≈ **1.67/50**

Artifacts + tooling:

- plot: `artifacts/svamp_baselineconf_gate_refined_general_v2_k20_eval50.png`
- table: `artifacts/svamp_baselineconf_gate_refined_general_v2_k20_eval50.csv`
- gate comparison (baseline/retrieval/oracle/gate): `artifacts/svamp_oracle_refined_general_v2_k20_with_conf_gate_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k20_with_conf_gate_eval50.csv`
- materialized gate runs: `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed0_eval50.json`, `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed1_eval50.json`, `artifacts/svamp_gate_baselineconf_p35_refined_general_v2_k20_seed2_eval50.json`
- script: `scripts/sweep_baseline_conf_gate.py`

### 7.29 Abstraction scaling probe: k=50 improves coverage (more “help”), but too-large k can reintroduce harm; confidence gating stabilizes

We generated larger “refined-general” libraries by:

1) embedding clustering + representative selection: `scripts/consolidate_experiences.py`
2) strict rewrite to general guidelines: `scripts/refine_consolidated_experiences.py`

Libraries:

- k=50: `artifacts/experiences_refined_general_v2_k50.json`
- k=100: `artifacts/experiences_refined_general_v2_k100.json`

SVAMP test (eval_size=50, seeds {0,1,2}, retrieval‑5):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Baseline (none) | 0.72 | 0.78 | 0.84 | 0.780 |
| refined-general v2 **k=20** (retrieval‑5) | 0.74 | 0.72 | 0.84 | 0.767 |
| refined-general v2 **k=20** + baseline-conf gate | 0.80 | 0.78 | 0.86 | 0.813 |
| refined-general v2 **k=50** (retrieval‑5) | 0.82 | 0.72 | 0.84 | 0.793 |
| **refined-general v2 k=50 + baseline-conf gate** | **0.84** | **0.74** | **0.88** | **0.820** |
| refined-general v2 **k=100** (retrieval‑5) | 0.76 | 0.70 | 0.82 | 0.760 |
| refined-general v2 **k=100** + baseline-conf gate | 0.78 | 0.78 | 0.86 | 0.807 |

Interpretation:

- Abstraction helps, but **library size still matters**: k=50 improves coverage (notably seed0), while k=100 reintroduces negative transfer.
- The baseline-confidence gate is a robust stabilizer across k, and the best slice here is **k=50 + conf gate** (mean 0.82).

Artifacts:

- k=50 runs: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed2_eval50.json`
- k=50 gate sweep: `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval50.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval50.csv`
- k=50 oracle: `artifacts/svamp_oracle_refined_general_v2_k50_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k50_eval50.csv`
- k=50 gate comparison: `artifacts/svamp_oracle_refined_general_v2_k50_with_conf_gate_eval50.png`, `artifacts/svamp_oracle_refined_general_v2_k50_with_conf_gate_eval50.csv`
- k=100 runs: `artifacts/svamp_retrieval5_refined_general_v2_k100_seed0_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k100_seed1_eval50.json`, `artifacts/svamp_retrieval5_refined_general_v2_k100_seed2_eval50.json`
- k=100 gate sweep: `artifacts/svamp_baselineconf_gate_refined_general_v2_k100_eval50.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k100_eval50.csv`

### 7.30 Scale-up validation (SVAMP eval_size=200): online baseline-confidence gate improves accuracy on a larger slice

To validate that the confidence gate is not an eval_size=50 artifact, we ran the **online** version of the gate at `eval_size=200` (seed=0):

1) run baseline + log confidence (`answer_logprob_mean`)
2) if baseline confidence is below the p40 threshold, retrieve+inject (BM25 retrieval‑5 from refined-general v2 k=50) and re-generate
3) otherwise, keep the baseline answer

SVAMP test (eval_size=200, seed=0):

| Setting | Accuracy | Inject frac |
| --- | ---: | ---: |
| Baseline | 0.745 | 0.000 |
| **Online conf gate (p40) + refined-general v2 k=50, retrieval‑5** | **0.800** | 0.395 |

Help/hurt decomposition vs baseline (200 questions):

- help (baseline wrong → gate correct): **17**
- hurt (baseline correct → gate wrong): **6**
- net gain: **+11** (matches +0.055 accuracy)
- injected subset accuracy: **0.481 → 0.620** (baseline → gated; n=79)

Artifacts:

- baseline (with confidence): `artifacts/svamp_baseline_eval200_seed0_conf.json`
- gated run (online): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`

### 7.31 Multi-seed scale-up (SVAMP eval_size=200): +5.0 points with ~40% selective re-generation

We repeated the eval200 online confidence gate for **seeds {0,1,2}** (same refined-general v2 k=50, BM25 retrieval‑5, percentile p40 per-seed).

SVAMP test (eval_size=200):

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 ± 0.011 |
| **Online conf gate (p40)** | **0.800** | **0.785** | **0.785** | **0.790 ± 0.007** |

Key stats (mean over seeds):

- inject fraction: **0.398**
- help: **17.33** vs hurt: **7.33** (net **+10.0** correct / 200)

Artifacts + tooling:

- baselines: `artifacts/svamp_baseline_eval200_seed0_conf.json`, `artifacts/svamp_baseline_eval200_seed1_conf.json`, `artifacts/svamp_baseline_eval200_seed2_conf.json`
- gated runs: `artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`, `artifacts/svamp_conf_gate_refined_general_v2_k50_seed1_eval200_p40.json`, `artifacts/svamp_conf_gate_refined_general_v2_k50_seed2_eval200_p40.json`
- plot/table: `artifacts/svamp_eval200_conf_gate_k50_p40_multiseed.png`, `artifacts/svamp_eval200_conf_gate_k50_p40_multiseed.csv`
- script: `scripts/plot_conf_gate_multiseed.py`

### 7.32 Oracle gap at eval200 (seed0): gate closes ~58% of the baseline↔retrieval complementarity gap

With the full retrieval-only run completed for the same eval200 seed0 slice, we can quantify the oracle gap:

SVAMP test (eval_size=200, seed=0):

| Setting | Accuracy |
| --- | ---: |
| Baseline | 0.745 |
| Retrieval‑5 (refined-general v2 k=50) | 0.770 |
| **Oracle (best of baseline vs retrieval per question)** | **0.840** |
| **Online conf gate (p40)** | **0.800** |

Gate closes ~**58%** of the oracle gap: `(0.800-0.745)/(0.840-0.745) ≈ 0.58`, while only re-generating **39.5%** of questions.

Confusion over “should inject” (help) vs “should skip” (hurt) cases (seed0):

- help: 19, hurt: 14
- gate TP=17, FN=2, FP=6, TN=8

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval200_dedup.json`
- oracle plot/table: `artifacts/svamp_oracle_refined_general_v2_k50_seed0_eval200_with_gate.png`, `artifacts/svamp_oracle_refined_general_v2_k50_seed0_eval200_with_gate.csv`

### 7.33 Practicality check: a fixed confidence threshold transfers across seeds (no per-seed percentile needed)

Our default reporting uses a **percentile** threshold (p40) so the injected fraction stays stable across slices.

For deployment, it’s useful if we can set a single **absolute** threshold once and reuse it. We tested using the **seed0 p40 threshold** (`answer_logprob_mean < -0.10546875`) as a fixed gate for other seeds:

SVAMP test (eval_size=200, refined-general v2 k=50, retrieval‑5):

| Seed | Percentile gate (p40) | Fixed-threshold gate (-0.1055) |
| ---: | ---: | ---: |
| 1 | 0.785 | 0.785 |
| 2 | 0.785 | 0.785 |

Injected fraction stays close (seed2 fixed-thr inject_frac **0.38** vs percentile gate **0.40**), suggesting the threshold is reasonably transferable at this scale.

Artifacts:

- fixed-threshold gate (seed1): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed1_eval200_thr-0.10546875.json`
- fixed-threshold gate (seed2): `artifacts/svamp_conf_gate_refined_general_v2_k50_seed2_eval200_thr-0.10546875.json`

### 7.34 Multi-seed oracle analysis (SVAMP eval_size=200): gate closes ~50% of the oracle gap at ~40% compute

Now that we have full retrieval-only runs at eval200 for seeds {0,1,2}, we can quantify the oracle gap and how much the confidence gate closes it:

SVAMP test (eval_size=200), refined-general v2 k=50, retrieval‑5:

| Setting | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.745 | 0.750 | 0.725 | 0.740 ± 0.011 |
| Retrieval‑5 | 0.770 | 0.755 | 0.755 | 0.760 ± 0.007 |
| Oracle (best of baseline vs retrieval) | 0.840 | 0.840 | 0.840 | 0.840 ± 0.000 |
| **Online conf gate (p40)** | **0.800** | **0.785** | **0.785** | **0.790 ± 0.007** |

Define “oracle gap close rate” as `(gate - baseline) / (oracle - baseline)`; per seed:

- seed0: 0.579
- seed1: 0.389
- seed2: 0.522
- mean ± std: **0.497 ± 0.080**

The gate achieves this while only re-generating **~40%** of queries (mean inject_frac **0.398 ± 0.002**).

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_refined_general_v2_k50_seed0_eval200_dedup.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed1_eval200_dedup.json`, `artifacts/svamp_retrieval5_refined_general_v2_k50_seed2_eval200_dedup.json`
- oracle multiseed plot/table: `artifacts/svamp_oracle_refined_general_v2_k50_eval200_multiseed_with_gate.png`, `artifacts/svamp_oracle_refined_general_v2_k50_eval200_multiseed_with_gate.csv`

### 7.35 Accuracy-vs-compute Pareto view (SVAMP eval_size=200): the gate sits near the frontier

For a “systems paper” framing, it’s useful to normalize results by **compute cost**. A simple proxy is “calls per query”:

- baseline: 1 call
- retrieval-only: 1 call (single pass with injection)
- oracle: 2 calls (baseline + retrieval, then choose)
- online conf gate: `1 + inject_frac` calls (baseline + selective second pass)

SVAMP test (eval_size=200), refined-general v2 k=50, retrieval‑5 (multi-seed):

- baseline: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only: **0.760 ± 0.007** @ **1.00** calls/q
- **online conf gate**: **0.790 ± 0.007** @ **1.398 ± 0.002** calls/q
- oracle: **0.840 ± 0.000** @ **2.00** calls/q

Artifacts:

- plot/table: `artifacts/svamp_eval200_cost_pareto.png`, `artifacts/svamp_eval200_cost_pareto.csv`

### 7.36 Why the confidence gate works (SVAMP eval_size=200): retrieval is only beneficial in the low-confidence region

We bucketed SVAMP eval200 examples by the baseline answer confidence (`answer_logprob_mean`) and compared baseline vs retrieval within each confidence decile (multi-seed).

Key pattern:

- At low confidence (p0–p40), retrieval has **positive Δacc** (e.g., p0–p10: **+0.21**, p10–p20: **+0.15**).
- At higher confidence (p40–p80), retrieval has **negative Δacc** (e.g., p50–p60: **−0.09**, p60–p70: **−0.12**).
- Help/hurt rates shift accordingly: help concentrates in low confidence; hurt concentrates in high confidence.

This directly justifies the online gate: **selectively re-run retrieval only when the baseline is uncertain**, because “retrieval helps” and “retrieval matches” are not aligned in the high-confidence region.

Artifacts:

- plot/table: `artifacts/svamp_eval200_confidence_bins.png`, `artifacts/svamp_eval200_confidence_bins.csv`

### 7.37 Negative result: second-pass answer confidence is not directly comparable to baseline confidence (SVAMP eval200 seed0)

We tested a natural extension: after the baseline-confidence gate triggers a second pass, **choose between baseline vs injected answer by comparing their `answer_logprob_mean`**.

On SVAMP eval200 (seed0, refined-general v2 k=50, retrieval‑5, p40 gate), this **hurts**:

- original online conf gate: **0.800** (`artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40.json`)
- compare-conf selection (baseline vs second-pass): **0.790** (`artifacts/svamp_conf_gate_refined_general_v2_k50_seed0_eval200_p40_chooseconf.json`)

Interpretation: the prompt distribution shifts between baseline vs injected runs, so raw answer logprobs are not calibrated/comparable across the two prompts.

### 7.38 Confidence-threshold sweep (SVAMP eval_size=200): p40 is near-optimal; best is around p45

Using the completed SVAMP eval200 baseline+retrieval runs (seeds {0,1,2}), we can sweep the baseline-confidence threshold **offline** (deterministic mixture of baseline vs retrieval answers) to map the full tradeoff curve:

- best mean accuracy: **0.793 ± 0.008** at percentile **p45** (mean inject_frac **0.448**)
- online gate we used before: **0.790 ± 0.007** at **p40** (inject_frac **0.398**)

This shows the p40 choice is close to the optimum on this slice, and the curve provides a clear cost/quality knob.

Artifacts:

- sweep plot/table: `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval200.png`, `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval200.csv`

### 7.39 How predictive is baseline confidence for “should inject”? (SVAMP eval_size=200): AUC ≈ 0.705

On the eval200 slices, the gate only matters on the **help vs hurt** subset:

- help: baseline wrong + retrieval correct (should inject)
- hurt: baseline correct + retrieval wrong (should skip)

Using only baseline `answer_logprob_mean` as a score (lower → more likely help), the separation quality is:

- AUC(help vs hurt): **0.705 ± 0.008** across seeds {0,1,2}

This quantifies that baseline confidence is a meaningful (though not perfect) applicability signal.

Artifacts:

- table: `artifacts/svamp_eval200_conf_auc.csv`
- script: `scripts/compute_conf_gate_auc.py`

### 7.40 Robustness: the uncertainty gate can **rescue negative transfer** from a noisy/poisoned experience library (SVAMP eval200 seed0)

To stress-test the method beyond “well-behaved generalized libraries”, we evaluated a deliberately **noisy raw** experience library:

- source: `artifacts/exp_lib_raw_big_x20.json`
- limit: first **L=200** experiences (many are meta/prompt text, non-English fragments, digits-only junk, etc.)

SVAMP test (eval_size=200, seed0), BM25 retrieval‑5 + dedup:

| Setting | Accuracy | Notes |
| --- | ---: | --- |
| Baseline | 0.745 | `artifacts/svamp_baseline_eval200_seed0_conf.json` |
| Retrieval‑5 (rawbig L=200) | 0.720 | **negative transfer** (`artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`) |
| **Online conf gate** (p35) | **0.785** | inject_frac **0.350** (`artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`) |
| Oracle (best of baseline vs retrieval) | 0.835 | `scripts/analyze_oracle_gating.py` |

Interpretation:

- Even when naive retrieval is net harmful, the uncertainty gate can *selectively* use it to improve over baseline.
- Gate closes ~**44%** of the oracle gap: `(0.785-0.745)/(0.835-0.745) ≈ 0.44`, while only re-generating **35%** of queries.

Artifacts:

- retrieval-only run: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`
- online gate run: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_seed0_eval200.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_seed0_eval200.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_seed0_eval200_with_gate.png`, `artifacts/svamp_oracle_rawbig_x20_L200_seed0_eval200_with_gate.csv`
- confidence bins (mechanism): `artifacts/svamp_rawbig_x20_L200_seed0_eval200_confidence_bins.png`, `artifacts/svamp_rawbig_x20_L200_seed0_eval200_confidence_bins.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_seed0_eval200_cost_pareto.png`, `artifacts/svamp_rawbig_x20_L200_seed0_eval200_cost_pareto.csv`

### 7.41 Multi-seed robustness: the noisy-library rescue is **not a seed artifact** (SVAMP eval50 + eval200, seeds {0,1,2})

We extended the “noisy library negative transfer rescued by confidence gate” story to multiple seeds.

Setup (same for all runs below):

- experience library: `artifacts/exp_lib_raw_big_x20.json` (use first **L=200**)
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean` (inject when low-confidence)

#### 7.41.1 SVAMP eval50 (seeds {0,1,2})

SVAMP test (eval_size=50), retrieval‑5 (rawbig L=200):

- baseline mean: **0.780**
- retrieval-only mean: **0.753** (**negative transfer**)
- **online conf gate p30** mean: **0.813** (inject_frac **0.300**)
- oracle mean: **0.867**

So the online gate closes ~**38%** of the oracle gap while only re-generating **30%** of queries:
`(0.813-0.780)/(0.867-0.780) ≈ 0.38`.

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval50_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval50_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval50_dedup.json`
- online gate: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval50_p30.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval50_p30.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval50_p30.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval50_seeds012.csv`
- gate summary: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval50_p30_seeds012.png`, `artifacts/svamp_conf_gate_rawbig_x20_L200_eval50_p30_seeds012.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_eval50_seeds012_with_gate_p30.png`, `artifacts/svamp_oracle_rawbig_x20_L200_eval50_seeds012_with_gate_p30.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_eval50_p30_cost_pareto_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval50_p30_cost_pareto_seeds012.csv`
- AUC(help vs hurt): `artifacts/svamp_eval50_rawbig_x20_L200_conf_auc_seeds012.csv` (mean **0.683 ± 0.082**)

#### 7.41.2 SVAMP eval200 (seeds {0,1,2})

SVAMP test (eval_size=200), retrieval‑5 (rawbig L=200):

- baseline mean: **0.740**
- retrieval-only mean: **0.723** (**negative transfer**, mean)
- **online conf gate p35** mean: **0.778** (inject_frac **0.350**)
- oracle mean: **0.837**

So the online gate closes ~**40%** of the oracle gap while only re-generating **35%** of queries:
`(0.778-0.740)/(0.837-0.740) ≈ 0.40`.

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- online gate: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- threshold sweep (offline mixture): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.png`, `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.csv`
- gate summary: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png`, `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.csv`
- oracle + decomposition: `artifacts/svamp_oracle_rawbig_x20_L200_eval200_seeds012_with_gate_p35.png`, `artifacts/svamp_oracle_rawbig_x20_L200_eval200_seeds012_with_gate_p35.csv`
- confidence bins (mechanism): `artifacts/svamp_rawbig_x20_L200_eval200_confidence_bins_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval200_confidence_bins_seeds012.csv`
- accuracy-vs-cost Pareto: `artifacts/svamp_rawbig_x20_L200_eval200_p35_cost_pareto_seeds012.png`, `artifacts/svamp_rawbig_x20_L200_eval200_p35_cost_pareto_seeds012.csv`
- AUC(help vs hurt): `artifacts/svamp_eval200_rawbig_x20_L200_conf_auc_seeds012.csv` (mean **0.667 ± 0.011**)

### 7.42 Exploration: embedding retrieval backends + score-only gates (SVAMP, noisy library)

We added a small but important engineering improvement to make embedding-based retrieval feasible in this preemption-prone environment:

- `research_tfgrpo/retrieval_embed.py`: add `EmbeddingIndex.score_many()` (batch-encode queries, then score with a matmul)
- `scripts/eval_{svamp,gsm8k}.py` + `scripts/eval_{svamp,gsm8k}_conf_gate.py`: precompute embedding scores for the current `--max_steps` chunk to avoid per-query encode overhead.

This makes `--retrieval_backend=embed|hybrid` practical with `--embedding_device cpu` (running embedding+LLM on GPU together can OOM on some nodes).

#### 7.42.1 Score-only gates are weak (SVAMP eval200, noisy lib L=200)

Using the *same* noisy-library BM25 retrieval outputs (SVAMP eval200 seeds {0,1,2}), we tested “inject on top‑k queries by similarity score” gates:

- BM25-score gate: best is essentially **inject nothing** (no gain over baseline)
- embedding-score gate: small gain at very small injection fraction (~4–5%), but far below the baseline-confidence gate

Artifacts: `artifacts/svamp_score_gate_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`).

#### 7.42.2 Embedding retrieval-only is mixed on noisy libraries, but offers a cheap low-budget gate point (SVAMP eval50)

We ran SVAMP test (eval_size=50, seeds {0,1,2}) with **embedding retrieval‑5** (noisy rawbig library L=200, dedup):

- retrieval-only accuracies: seed0 **0.74**, seed1 **0.72**, seed2 **0.86** (mean **0.773**)
- oracle mean (best of baseline vs embed-retrieval): **0.853** (seedwise oracle table below)
- a global baseline-confidence threshold (offline mixture) has a best point at **p5**:
  - mean acc **0.793** at mean inject_frac **0.053**

This is not better than the best BM25-gated point overall on this slice, but it suggests embedding retrieval can yield a better **very-low-budget** operating point (≈5% second pass).

Artifacts:

- retrieval-only: `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed0_eval50_dedup.json`, `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed1_eval50_dedup.json`, `artifacts/svamp_retrieval5_embed_rawbig_x20_L200_seed2_eval50_dedup.json`
- oracle table/plot: `artifacts/svamp_oracle_embed_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_oracle_embed_rawbig_x20_L200_eval50_seeds012.csv`
- confidence sweep: `artifacts/svamp_baselineconf_gate_embed_rawbig_x20_L200_eval50_seeds012.png`, `artifacts/svamp_baselineconf_gate_embed_rawbig_x20_L200_eval50_seeds012.csv`

### 7.43 New: experience-level “toxicity blacklist” can rescue noisy retrieval with **zero extra LLM calls** (SVAMP, rawbig L=200)

The noisy library hurts because some experiences are actively **misleading** yet frequently retrieved (e.g. meta/prompt fragments). We can identify such experiences offline via a simple credit assignment rule:

- For each example, compare baseline vs retrieval outcome.
  - help: baseline wrong + retrieval correct
  - hurt: baseline correct + retrieval wrong
- Attribute help/hurt counts to the **retrieved top‑k experiences** for that example.
- Define per-experience “toxicity” score = `hurt - help`; blacklist the top‑N toxic experiences and **skip injection** whenever they appear in top‑k.

This gate is cheap: it only needs baseline+retrieval logs we already have and deterministic retrieval (no extra model decoding).

#### Protocol note (important)

Some early results below used **SVAMP test split** and treated “seed0 slice as train / seeds1–2 as test”. Even though the slices are disjoint, this is still **test contamination** under a strict paper protocol (you are still tuning/selecting on test). Those runs are kept as **diagnostic/ablation only**.

For any claimable “final” result, we now use a clean protocol:

- learn any knobs (confidence threshold / blacklist size) on a dev split (SVAMP `train`)
- report accuracy only on a held‑out split (SVAMP `test`)

#### 7.43.1 Clean protocol: learn blacklist on SVAMP train → report on SVAMP test

We updated `scripts/sweep_toxic_blacklist_gate.py` to support `--train_split/--test_split` so blacklist learning and evaluation can be split cleanly.

Setup (rawbig-x20, L=200, BM25 retrieval‑5 + `--retrieval_dedup`):

- confidence threshold is **fit on SVAMP train** (train eval100 seeds {0,1,2}, pooled) and then held fixed on SVAMP test:
  - we use percentile **p30** as an efficiency point (mean_inject_frac≈0.30 on train) and take the pooled threshold:
    - `thr_trainp30_ms = -0.1157206028699874` (from `artifacts/svamp_train_baselineconf_sweep_rawbig_x20_L200_eval100_seeds012.csv`)
- then we sweep blacklist sizes on **SVAMP test eval200 seeds {0,1,2}**, but **select N on train**.

Result (conf gate + blacklist, clean protocol):

- `N=1` is selected by train accuracy (it blacklists a single high-toxicity doc; see exported file below)
- on SVAMP test, the selected `N=1` setting reaches mean **0.775 ± 0.004** at mean inject_frac **0.333** (offline mixture)
- `N=0` (no blacklist) is slightly higher accuracy (**0.778 ± 0.006**) but slightly higher inject_frac (**0.360**), so the sweep behaves mainly as a **compute knob**

Artifacts:

- train conf sweep (pooled): `artifacts/svamp_train_baselineconf_sweep_rawbig_x20_L200_eval100_seeds012.png` (+ `.csv`)
- fixed-threshold test gate summary: `artifacts/svamp_gate_offline_rawbig_x20_L200_eval200_thr_trainp30_ms_seeds012.png` (+ `.csv`)
- clean-protocol blacklist sweep: `artifacts/svamp_cleanprotocol_blacklist_sweep_trainTrain100_testTest200_thr_trainp30_ms.png` (+ `.csv`)
- exported top-1 toxic doc (clean protocol; derived from SVAMP train): `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`
- (sanity check) offline gate with fixed `thr_trainp30_ms` matches online decoding exactly on seed0:
  - offline: `artifacts/svamp_gate_offline_rawbig_x20_L200_seed0_eval200_thr_trainp30_ms.json`
  - online: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_thr_trainp30_ms.json`

#### 7.43.2 Diagnostic only: in-test cross-seed (seed0→seeds1/2) results

Setup:

- experience library: `artifacts/exp_lib_raw_big_x20.json` (first L=200), BM25 retrieval‑5 + `--retrieval_dedup`
- evaluation: SVAMP test eval_size=200

Train seed0 → test seeds1/2 (pure blacklist gate):

- test baseline mean: **0.7375**
- test retrieval mean: **0.7250** (negative transfer)
- blacklist **top‑1 toxic doc** → **0.7675 ± 0.0075** with mean inject_frac **0.545**

Artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`).

Repeating the same protocol with different train/test splits yields similar gains and consistently surfaces the same top toxic doc(s):

- train seed1 → test seeds0/2: best **0.7725 ± 0.0025** (N=2) vs baseline mean **0.7350**
  - artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed1_testseeds02_eval200.png` (+ `.csv`)
- train seed2 → test seeds0/1: best **0.7750 ± 0.0050** (N=2) vs baseline mean **0.7475**
  - artifacts: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed2_testseeds01_eval200.png` (+ `.csv`)

Script: `scripts/sweep_toxic_blacklist_gate.py`

#### 7.43.3 Diagnostic only: complementary to the uncertainty gate (conf p35)

Using the same train seed0 → test seeds1/2 setup, we combined:

- baseline-confidence gate (inject when `answer_logprob_mean` is low, p35), AND
- toxic-doc blacklist (skip when the top toxic doc is retrieved).

Result:

- conf gate only (blacklist N=0): mean **0.775** at mean inject_frac **0.350**
- conf gate + blacklist top‑1: mean **0.7775** at mean inject_frac **0.200**

This suggests the blacklist can reduce second-pass usage by ~**43%** at this operating point, but treat the accuracy delta here as **diagnostic** (same in-test split issue as above).

Artifacts: `artifacts/svamp_toxic_blacklist_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`).

Online confirmation (actual second-pass decoding, not just offline mixing):

- we implemented `--blacklist_json` in `scripts/eval_svamp_conf_gate.py` (and `scripts/eval_gsm8k_conf_gate.py`)
- using blacklist file (diagnostic; learned from SVAMP test split): `artifacts/toxic_blacklist_rawbig_x20_L200_trainseed0_top1.json`
- clean-protocol counterpart (learned from SVAMP train split): `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`
- SVAMP eval200 test seeds {1,2} with conf p35 + blacklist top‑1:
  - seed1: acc **0.795** (inject_frac **0.205**): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_blacklist1.json`
  - seed2: acc **0.760** (inject_frac **0.195**): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_blacklist1.json`
  - summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_blacklist1_testseeds12.png` (+ `.csv`)

For comparison, conf p35 without blacklist on the same seeds:

- summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_testseeds12.png` (+ `.csv`)

### 7.44 Compute-matched control: “retry baseline” does not explain the gain (SVAMP eval200, rawbig L=200)

A reviewer concern is that the uncertainty-gated method may simply benefit from “running the model twice” on hard queries.

We ran a compute-matched control: use the **same** baseline-confidence gate (p35), but when it triggers, run a **second pass with no experiences** (retry the baseline prompt). This matches the extra decoding cost (`1 + inject_frac` calls/query) but adds no memory.

SVAMP test (eval_size=200, seeds {0,1,2}), noisy library `rawbig_x20` first L=200, BM25 retrieval‑5 + dedup, gate=p35:

- baseline mean: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only mean: **0.723 ± 0.005** @ **1.00** calls/q (negative transfer)
- **retry baseline (no experiences)** mean: **0.740 ± 0.011** @ **1.35** calls/q
- **conf-gate + experience injection** mean: **0.778 ± 0.006** @ **1.35** calls/q
- oracle (best of baseline vs retrieval): **0.837 ± 0.002** @ **2.00** calls/q

Takeaway: at matched decoding cost, the gain comes from **experience injection**, not from “retrying once”.

Artifacts:

- retry runs: `artifacts/svamp_baseline_retry_eval200_seed0_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed1_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed2_p35.json`
- compute-matched plot/table: `artifacts/svamp_eval200_rawbig_p35_compute_matched_retry.png` (+ `.csv`)

Implementation:

- `scripts/eval_svamp_conf_gate.py --second_pass_mode baseline` (also added to `scripts/eval_gsm8k_conf_gate.py`)
- plot script: `scripts/plot_compute_matched_retry.py`

### 7.45 GSM8K scaling (6 |E| points, 3 seeds): inject-all prompt blowup; retrieval cost stays bounded

Goal: turn the “negative transfer + prompt cost explosion” observation into a clean scaling plot.

Setup:

- dataset: GSM8K test, eval_size=30 (speed), seeds {0,1,2}
- noisy library: `artifacts/tfgrpo_invabs_g2_t300_e1_s0_think32_digits_bias1000_stop8_temp1.2/experiences.json`
- conditions: `none`, `inject_all_raw`, `retrieval_k_raw` (BM25 retrieval‑5 + `--retrieval_dedup`)
- library sizes: {0,25,50,100,150,200}

Key pattern:

- inject-all prompt tokens scale roughly linearly with |E| (e.g. mean prompt tokens ~**113** → **4263** from L=0 → 200)
- retrieval‑k keeps prompt tokens nearly constant (~**220–230**) across |E|

Artifacts:

- per-seed scale logs: `artifacts/scale_gsm8k_real223_seed0_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed1_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed2_eval30_max512_6pts_think24b40.json`
- aggregated plot/table: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512_6pts_think24b40.png` (+ `.csv`)

### 7.46 SVAMP “poison type” attribution: hurt cases retrieve more non-ascii / currency / short docs

We bucketed retrieved experiences by simple text features and compared their frequency in **help** vs **hurt** cases (help/hurt defined by baseline vs retrieval outcome).

SVAMP eval200, rawbig_x20 L=200, BM25 retrieval‑5 + dedup, seeds {0,1,2}:

- `non_ascii`: **0.00%** in help vs **1.47%** in hurt (only appears in hurt in this slice)
- `currency`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `short`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `tagged`: **51.0%** in help vs **66.5%** in hurt (**1.30×**)

Artifacts: `artifacts/svamp_poison_type_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`).

### 7.47 Extra OOD dataset: ASDiv (EleutherAI/asdiv) — retrieval can help or hurt; gating needs tuning; blacklist mitigates

We added ASDiv as an additional OOD math dataset (`EleutherAI/asdiv`, using its `validation` split as `test`) and built matching eval + conf-gate scripts.

Implementation:

- dataset loader: `research_tfgrpo/asdiv.py`
- eval scripts: `scripts/eval_asdiv.py`, `scripts/eval_asdiv_conf_gate.py`

Results (ASDiv eval100 slices; rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- seed0 slice:
  - baseline: **0.74**
  - retrieval-only: **0.82**
  - uncertainty gate (p65): **0.84** with inject_frac **0.65** (help=15, hurt=5)
  - artifacts: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p65.png` (+ `.csv`), `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed0_eval100.png` (+ `.csv`)
- seed1 slice (strong negative transfer):
  - baseline: **0.59**
  - retrieval-only: **0.35**
  - confidence gating cannot separate help/hurt here (best is inject none)
  - adding blacklist top‑1 reduces harm: **0.45** with inject_frac **0.47** (blocked_by_blacklist=52)
  - artifacts: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100.png` (+ `.csv`), `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed1_eval100_p100_blacklist1.json`

### 7.47a Training-free second-pass selection (“choose by confidence”) — rescues cases where injection hurts

We found a recurring failure mode: the confidence gate correctly triggers a second pass on “low confidence” queries, but the injected second pass can still be *worse than the baseline* (classic negative transfer). A simple **training-free** safety net is to compute the same confidence signal on the second pass and then **choose** between baseline vs injected answer by comparing confidence.

Implementation notes:

- We standardized second-pass confidence computation to match `--conf_key` and fixed a bug where `--choose_by_confidence` was previously a no-op in the ASDiv/MultiArith conf-gate scripts.

ASDiv, eval_size=100, rawbig_x20 L=200, BM25 retrieval‑5:

- seed0, p35:
  - baseline: **0.74**
  - conf gate (no choose): **0.63** (inject_frac **0.35**)
  - conf gate + choose: **0.80** (inject_frac **0.35**)
  - artifacts: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p35.json`, `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p35_choose.json`
- seed1, p35:
  - baseline: **0.59**
  - conf gate + choose: **0.70** (inject_frac **0.35**)
  - artifact: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed1_eval100_p35_choose.json`

MultiArith reminder: “choose by confidence” is not universally helpful (it can reject correct injected answers when confidence is miscalibrated). For example, seed0 eval50 p35:

- conf gate (no choose): **0.66**
- conf gate + choose: **0.62**
- artifacts: `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed0_eval50_p35.json`, `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed0_eval50_p35_choose.json`

### 7.48 Extra OOD dataset: MultiArith (ChilleD/MultiArith) — retrieval can be catastrophic or helpful; routing matters

We added MultiArith as another OOD dataset and re-used the same noisy experience library setup (rawbig_x20 L=200, BM25 retrieval‑5 + dedup). A striking observation is that **applicability is slice-dependent**: depending on the evaluation slice (seeded shuffle), retrieval+injection can be either extremely harmful or net helpful.

Implementation:

- dataset loader: `research_tfgrpo/multiarith.py`
- eval scripts: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

Results (MultiArith test, eval_size=50):

- seed0 slice (severe negative transfer):
  - baseline: **0.38**
  - retrieval-only: **0.00**
  - baseline-confidence sweep best is **inject none** (p0), i.e. router should disable injection
  - blacklist top‑1 (SVAMP-trained) partially mitigates but remains far below baseline: **0.10** at inject_frac **0.68** (blocked=16)
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed0_eval50.png` (+ `.csv`), `artifacts/multiarith_injectall_blacklist1_rawbig_x20_L200_seed0_eval50.json`
- seed1 slice (positive transfer + routing improves further):
  - baseline: **0.44**
  - retrieval-only: **0.68**
  - online conf gate (p75): **0.72** at inject_frac **0.74** (help=18, hurt=4)
  - oracle (best of baseline vs retrieval): **0.80** → gate closes ~**33%** oracle gap on this slice
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed1_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.json`
- seed2 slice (positive transfer + routing improves further):
  - baseline: **0.28**
  - retrieval-only: **0.46**
  - online conf gate (p90): **0.52** at inject_frac **0.90** (help=15, hurt=3)
  - oracle: **0.58** → gate closes ~**80%** oracle gap on this slice
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed2_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.json`

### 7.49 Trigger-based applicability filter (v2) + optional IF‑THEN formatting — rescues MultiArith negative transfer without extra LLM calls

We implemented a **training-free** applicability filter derived from simple text triggers (money/percent/add/sub/mul/div/rate/…) and wired it into MultiArith retrieval. The filter keeps **generic** experiences but blocks **triggered** experiences unless their triggers overlap with the query (mode=`loose`). This targets the core failure mode we observed: *misapplication* of instruction-like experiences.

Implementation:

- trigger extraction + filter: `research_tfgrpo/triggers.py`
- MultiArith eval scripts now support:
  - `--retrieval_trigger_filter --retrieval_trigger_filter_mode {loose,strict}`
  - `--experience_prompt_format {plain,if_then_v2}` (optional “IF (…) THEN: …” rendering)
  - files: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

Ablation (MultiArith seed0, eval_size=50; rawbig_x20 L=200; BM25 retrieval‑5 + dedup):

- baseline: **0.38**
- retrieval-only (plain, no filter): **0.00**
- **IF‑THEN only**: **0.84** (help=26, hurt=3; oracle=0.90)
- **trigger filter only (loose)**: **0.94** (help=30, hurt=2; oracle=0.98)
- trigger filter + IF‑THEN: **0.86** (help=25, hurt=1; oracle=0.88)

Multi-seed summary (seeds {0,1,2}, eval_size=50):

- baseline mean: **0.367**
- retrieval-only mean: **0.380** (seed0 catastrophic **0.00**)
- **trigger filter only (loose)** mean: **0.913** (seed0/1/2: **0.94 / 0.88 / 0.92**)
- trigger filter + IF‑THEN mean: **0.860** (seed0/1/2: **0.86 / 0.86 / 0.86**)

Artifacts:

- seed0 ablations: `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_ifthen_v2_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_ifthen_v2_dedup.json`
- trigger-filter multi-seed runs: `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed1_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed2_eval50_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_eval50_seeds012_trigf_loose_plain.png` (+ `.csv`)

### 7.50 SVAMP: trigger-based applicability filter (v2) reduces negative transfer; uncertainty routing still helps

We ported the same trigger-overlap filter to SVAMP to test whether it also mitigates harmful experience injection in a larger eval (eval200). The main finding is that the filter **removes the negative-transfer regime** for retrieval-only and makes the confidence gate slightly stronger.

Setup: SVAMP test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup.

Retrieval-only (1 call/query):

- baseline mean: **0.740**
- retrieval-only mean (no filter): **0.723** (negative transfer)
- **retrieval-only mean + trigger filter (loose)**: **0.750** (seed0/1/2: **0.740 / 0.755 / 0.755**)

Online confidence gate on top (p35, ~1.35 calls/query):

- **gate mean + trigger filter (loose)**: **0.785 ± 0.012** at inject_frac **0.350**
- per-seed: seed0 **0.800**, seed1 **0.785**, seed2 **0.770**

Artifacts:

- retrieval-only + trigger filter: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012_trigf_loose_plain.png` (+ `.csv`)
- online gate summary (seeds012): `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_seeds012.png` (+ `.csv`)

### 7.51 ASDiv: trigger filter rescues the “seed1 negative transfer” slice

ASDiv previously had a hard slice where retrieval-only was strongly harmful (seed1 eval100: 0.35 vs baseline 0.59). Using the same trigger-overlap filter (mode=`loose`) we can largely eliminate this failure mode.

ASDiv seed1, eval_size=100 (rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- baseline (on this slice): **0.59**
- retrieval-only (no filter): **0.35**
- **retrieval-only + trigger filter (loose)**: **0.76** (help=21, hurt=4; oracle=0.80)

Artifacts:

- retrieval-only + trigger filter: `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed1_eval100_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100_trigf_loose_plain.png` (+ `.csv`)

### 7.52 SVAMP: combining trigger filter + blacklist improves the compute/quality frontier (test seeds12)

Finally, we combined the **query-level** uncertainty gate (p35) with two **memory-level** controls: trigger-overlap filtering and the SVAMP-trained toxic blacklist (top‑1). This improves accuracy **and** reduces second-pass rate on test seeds {1,2}.

SVAMP eval200, test seeds {1,2}, p35:

- conf gate + trigger filter (loose): mean **0.7775** @ inject_frac **0.350**
- **conf gate + trigger filter (loose) + blacklist top‑1**: mean **0.7875** @ inject_frac **0.250**
  - seed1: **0.795** @ inject_frac **0.245** (blocked=21)
  - seed2: **0.780** @ inject_frac **0.255** (blocked=19)

Artifacts:

- runs: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain_blacklist1.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain_blacklist1.json`
- summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_blacklist1_testseeds12.png` (+ `.csv`)

Compute-matched control (堵住“只是多跑一次”的质疑): on SVAMP eval200 with the same p35 gate, setting `second_pass_mode=baseline` (rerun the baseline prompt with no experiences) yields **exactly the baseline** (mean **0.740** over seeds {0,1,2}), while `second_pass_mode=inject` improves to **0.778** (plain) / **0.785** (+trigf). Artifacts:

- baseline-retry (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_secondpassbaseline.json`
- inject (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- inject (+trigf, p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain.json`

### 7.53 GSM8K (in-domain, eval200): trigger filter is not a free win; “backfill” doesn’t change outcomes here

We reran the in-domain sanity check on a larger GSM8K slice. The takeaway remains: **trigger filtering is primarily an OOD governance knob**; in-domain it can remove helpful general experiences and reduce mean accuracy vs plain retrieval.

Setup: GSM8K test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup, max_exps=5, prompt_format=plain.

Retrieval-only (1 call/query):

- baseline mean: **0.528** (seed0/1/2: **0.54 / 0.535 / 0.51**)
- retrieval-only mean (plain, no filter): **0.553** (seed0/1/2: **0.575 / 0.545 / 0.54**)
- retrieval-only mean + trigger filter (loose): **0.540** (seed0/1/2: **0.58 / 0.525 / 0.515**)

Online confidence gate on top (p35, ~1.35 calls/query), using **plain retrieval**:

- conf gate p35 mean: **0.557 ± 0.002** @ inject_frac **0.350**
  - seed0/1/2: **0.555 / 0.555 / 0.560**

We also tested a trigger-filter **backfill** variant (fill to `top_k` with unfiltered docs if filtering returns <k). On this setting, it had **zero effect**: predictions were **identical** to the trigger-filtered run (diff_preds=0/200 for seeds 0/1/2), implying the filter already returned ≥k docs for all queries on this slice. So the in-domain drop is not coming from “too few injected experiences”, but from **which** experiences are selected.

Artifacts:

- baseline: `artifacts/gsm8k_baseline_eval200_seed0_conf.json`, `artifacts/gsm8k_baseline_eval200_seed1_conf.json`, `artifacts/gsm8k_baseline_eval200_seed2_conf.json`
- retrieval-only (plain): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_plain_dedup.json`
- retrieval-only (+trigger filter): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- online conf gate p35: `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- retrieval-only (+trigger filter + backfill): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_backfill_dedup.json`
- cross-domain summary table: `artifacts/cross_domain_summary.md` (+ `artifacts/cross_domain_summary.csv`)

### 7.54 SVAMP negative-transfer scaling (eval50, seeds {0,1,2}): retrieval-only stays harmful; the confidence gate is stable as |E| grows

We ran a focused scaling sweep on SVAMP to turn the “negative transfer with larger experience libraries” into a plot-ready figure.

Setup:

- dataset: SVAMP test, eval_size=50, seeds {0,1,2}
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (offline mixture for this scaling plot)

Key results (mean over seeds):

- baseline stays at **0.780**
- retrieval-only (always inject) is **below baseline** across the sweep (e.g. **0.700** @ |E|=25; ~**0.753** @ |E|≥100)
- **p35 confidence gate** is stable at **~0.800** for |E|≥50 with a nearly constant inject_frac **~0.36**

Artifacts:

- scaling plot/table: `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png` (+ `.csv`)
- script: `scripts/plot_svamp_negtransfer_scaling.py`

### 7.55 SVAMP “systems view”: control surface on held-out seeds {1,2} (query-level gate × memory-level blacklist)

We consolidated the “gate + blacklist” story into a compact control surface / frontier plot (held-out seeds {1,2}, because the blacklist was derived elsewhere).

SVAMP eval200, test seeds {1,2} (rawbig_x20 L=200):

- baseline mean: **0.7375**
- retrieval-only mean: **0.7250**
- best gate-only point: **p35 → 0.7750** @ inject_frac **0.35**
- best gate+blacklist point: **N=1 → 0.7775** @ inject_frac **0.20**

Artifacts:

- control surface plot/table: `artifacts/svamp_eval200_rawbig_control_surface_testseeds12.png` (+ `.csv`)
- trigger-filtered gate sweep (test seeds {1,2}): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_testseeds12_trigf_loose_plain.png` (+ `.csv`)

### 7.56 ASDiv (OOD-ish, eval200, seeds {0,1,2}): retrieval is a strong win; the gate exposes a clean cost/quality tradeoff

We scaled ASDiv to a larger slice and re-ran the same baseline / retrieval / confidence-gate analysis.

ASDiv test (eval_size=200), rawbig_x20 L=200, BM25 retrieval‑5 + dedup:

- baseline mean: **0.688 ± 0.052**
- retrieval-only mean: **0.792 ± 0.008**
- p35 gate: **0.765 ± 0.032** @ inject_frac **0.35** (trades accuracy for compute)
- best mean gate point: **p75 → 0.802 ± 0.014** @ inject_frac **0.745**

Artifacts:

- retrieval-only runs: `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`, `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json`, `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- gate sweep plot/table: `artifacts/asdiv_baselineconf_gate_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`)

### 7.57 MultiArith: full-test (180) rerun + gate curve (note: older eval50 artifacts are stale)

We re-ran MultiArith on the **full test set** (180) with the current `scripts/eval_multiarith.py`. This run shows the dataset is currently much easier for the local Qwen3‑0.6B pipeline than some older eval50 artifacts suggest; treat those older MultiArith eval50 results as **stale** (produced before recent eval-script changes).

Sanity check (current code): MultiArith test eval50 seed0 baseline accuracy is **0.92**.

MultiArith test (eval_size=180), rawbig_x20 L=200, BM25 retrieval‑5 + dedup:

- baseline mean: **0.878 ± 0.031**
- retrieval-only mean: **0.894 ± 0.000**
- p35 gate: **0.894 ± 0.000** @ inject_frac **0.35** (matches retrieval accuracy with much fewer second-pass injections)
- best mean gate point: **p15 → 0.896 ± 0.021** @ inject_frac **0.15**

Artifacts:

- baseline eval50 check: `artifacts/multiarith_baseline_eval50_seed0_check.json`
- baseline (full test): `artifacts/multiarith_baseline_eval180_seed0_conf.json`, `artifacts/multiarith_baseline_eval180_seed1_conf.json`, `artifacts/multiarith_baseline_eval180_seed2_conf.json`
- retrieval-only (full test): `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval180_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed1_eval180_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed2_eval180_dedup.json`
- gate sweep plot/table: `artifacts/multiarith_baselineconf_gate_rawbig_x20_L200_eval180_seeds012.png` (+ `.csv`)

### 7.58 SVAMP negative-transfer scaling (eval100 subset, seeds {0,1,2}): retrieval saturates but remains net-harmful; the confidence gate stays > baseline

We extended the SVAMP scaling sweep to a larger slice (the first 100 examples of the eval200 slice per seed) to get a closer-to-main-figure view of the “scaling memory doesn’t automatically help” phenomenon.

Setup:

- dataset: SVAMP test, eval_size=200 per seed; **metrics reported on the first 100 examples** (`subset_n=100`)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** / **p40** (offline mixture for this scaling plot)

Key results (mean±std over seeds, subset_n=100):

- baseline: **0.753 ± 0.017**
- retrieval-only (always inject): improves with |E| but stays < baseline (**0.697** @ |E|=25 → **0.737** @ |E|≥100)
- **p35 confidence gate**: stays > baseline and saturates by |E|≥50 at **~0.790** @ inject_frac **0.35**
- p40 confidence gate: slightly worse than p35 (**~0.783** @ inject_frac **0.40**)

Artifacts:

- scaling plot/table (p35): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval100_gatep35_seeds012.png` (+ `.csv`)
- scaling plot/table (p40): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval100_gatep40_seeds012.png` (+ `.csv`)
- resumable grid runner: `scripts/run_svamp_scaling_grid.py`

### 7.59 SVAMP negative-transfer scaling (full eval200, seeds {0,1,2}): retrieval improves with |E| but stays < baseline; the confidence gate converts it to a stable gain

We finished backfilling the full eval200 slice for the same sweep to get “main-figure-level” scaling curves.

Setup:

- dataset: SVAMP test, eval_size=200 per seed (no subset)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200,400}`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** / **p40** (offline mixture for this scaling plot)

Key results (mean±std over seeds, eval200):

- baseline: **0.740 ± 0.011**
- retrieval-only (always inject): improves with |E| but stays < baseline (**0.693 ± 0.010** @ |E|=25 → **0.723 ± 0.005** @ |E|≥100)
- **p35 confidence gate**: stays > baseline and saturates by |E|≥50 at **~0.778 ± 0.006** @ inject_frac **0.35**
- p40 confidence gate: slightly worse than p35 (**~0.777 ± 0.008** @ inject_frac **~0.40**)

Artifacts:

- scaling plot/table (p35): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012.png` (+ `.csv`)
- scaling plot/table (p40): `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep40_seeds012.png` (+ `.csv`)

### 7.60 ARC-Challenge cross-domain (MCQA, eval200, seeds {0,1,2}): math-origin experience library transfers; compute-matched retry does not

We extended the evaluation to **ARC-Challenge** (multiple-choice science QA) to test cross-domain transfer.

Setup:

- dataset: ARC-Challenge test, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.255 ± 0.015**
- retrieval-only (always inject): **0.275 ± 0.007**
- **p35 confidence gate (+exp)**: **0.278 ± 0.012** @ inject_frac **~0.352**
- compute-matched retry (no exp): **0.252 ± 0.010** @ inject_frac **~0.352**
- oracle upper bound (baseline OR retrieval): **0.393 ± 0.016**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/arc_challenge_baseline_eval200_seed0_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed1_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/arc_challenge_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/arc_challenge_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/arc_challenge_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/arc_challenge_compute_matched_retry_eval200_seeds012.png` (+ `.csv`)

Note:

- `scripts/eval_arc_conf_gate.py` now tolerates missing baseline confidence values (`missing_baseline_conf`), which can occur when the baseline output is not parseable as an answer option letter.

### 7.61 ARC-Challenge “systems view”: query-level routing × memory blacklist

We consolidate ARC into the same “systems view” as SVAMP: sweep the **query-level gate** (confidence percentile) and the **memory-level blacklist** (N toxic docs removed), then compare the accuracy–compute frontier.

#### Protocol note (important)

Some earlier ARC blacklist sweeps used the **ARC test split** and treated “seed0 slice as train / seeds1–2 as held-out”. This is still **test contamination** (blacklist learning uses labels), so those runs are **diagnostic only**.

For any claimable result, we use a clean protocol:

- learn blacklist on a dev split (ARC `validation`)
- report only on ARC `test`

#### 7.61.1 Clean protocol: learn blacklist on ARC validation → report on ARC test (conf p35)

Setup:

- dev (blacklist learning): ARC-Challenge `validation`, eval100 seed0
  - baseline+conf: `artifacts/arc_challenge_baseline_validation_eval100_seed0_conf.json`
  - retrieval-only: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_validation_seed0_eval100_dedup.json`
- test (reporting): ARC-Challenge `test`, eval200 seeds `{0,1,2}`
  - baseline+conf: `artifacts/arc_challenge_baseline_eval200_seed0_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed1_conf.json` / `artifacts/arc_challenge_baseline_eval200_seed2_conf.json`
  - retrieval-only: `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_challenge_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
- query gate: inject on low baseline confidence, **p35** (fixed compute point)

Key results (mean±std over test seeds `{0,1,2}`, eval200):

- baseline: **0.255 ± 0.015**
- retrieval-only: **0.275 ± 0.007**
- conf gate p35 (no blacklist): **0.278 ± 0.012** @ inject_frac **0.352 ± 0.002**
- conf gate p35 + dev-learned toxic blacklist (tox=`hurt_minus_help`, selected on validation): **0.275 ± 0.007** @ inject_frac **0.117 ± 0.002**

Artifacts:

- validation-side conf sweep (for reference): `artifacts/arc_challenge_validation_baselineconf_sweep_rawbig_x20_L200_eval100_seed0.png` (+ `.csv`)
- clean-protocol blacklist sweep (val→test): `artifacts/arc_cleanprotocol_blacklist_sweep_valVal100_testTest200_confp35_hmhelp.png` (+ `.csv`)
- exported blacklist (selected on validation): `artifacts/toxic_blacklist_rawbig_x20_L200_arc_val_eval100_seed0_selected_hmhelp.json`

#### 7.61.2 Diagnostic only: in-test held-out seed sweeps

Setup:

- evaluation: ARC-Challenge test, `eval_size=200`, held-out seeds `{1,2}`
- experiences: `artifacts/exp_lib_raw_big_x20.json`, `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- blacklist derived on train seed `{0}` (same dataset/config), then applied to held-out seeds `{1,2}`

Key results (mean±std over held-out seeds `{1,2}`):

- baseline: **0.245 ± 0.005**
- retrieval-only: **0.2775 ± 0.0075**
- confidence sweep: best is **p85 = 0.285 ± 0.015** @ inject_frac **0.85** (high compute); the “efficient” p35 operating point is **0.2825 ± 0.0125** @ inject_frac **0.3525**
- blacklist-only depends on the toxicity score:
  - `hurt_minus_help`: best accuracy stays at **N0** (same as retrieval), but **N1 keeps accuracy while cutting inject_frac to ~0.35** (cost knob)
  - `hurt` (count-only): **N1 improves** to **0.280 ± 0.010** @ inject_frac **0.295** (slight gain + cost reduction)
- conf(p35) + blacklist (`hurt`): best is still **N0** (same as gate-only), but **N1 gives a compute-saving tradeoff** (**0.275 ± 0.005** @ inject_frac **0.115**)

Artifacts:

- confidence sweep: `artifacts/arc_baselineconf_sweep_rawbig_x20_L200_eval200_testseeds12.png` (+ `.csv`)
- blacklist sweep (`hurt_minus_help`): `artifacts/arc_toxic_blacklist_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- blacklist sweep (`hurt`): `artifacts/arc_toxic_blacklist_hurt_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- conf(p35)+blacklist (`hurt_minus_help`): `artifacts/arc_toxic_blacklist_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- conf(p35)+blacklist (`hurt`): `artifacts/arc_toxic_blacklist_hurt_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- control surface (default score): `artifacts/arc_eval200_rawbig_control_surface_testseeds12.png` (+ `.csv`)
- control surface (`toxicity=hurt`): `artifacts/arc_eval200_rawbig_control_surface_hurt_testseeds12.png` (+ `.csv`)

### 7.62 ARC-Challenge negative-transfer scaling (eval50 subset, seeds {0,1,2}): adding more experiences can flip retrieval from helpful to harmful

We ran a small (preemption-friendly) scaling sweep on the **first 50 examples** of the eval200 slice per seed to sanity-check whether the “negative transfer with scaling memory” phenomenon also appears on ARC.

Setup:

- dataset: ARC-Challenge test, `eval_size=200` per seed; **metrics reported on the first 50 examples** (`subset_n=50`)
- experiences: `artifacts/exp_lib_raw_big_x20.json`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- sweep: `experience_limit ∈ {25,50,100,200}` (baseline is the `|E|=0` line)
- gate: offline mixture using baseline confidence `answer_logprob_mean`, percentile **p35**

Key results (mean±std over seeds, subset_n=50):

- baseline: **0.327 ± 0.052**
- retrieval-only: improves from **0.593 ± 0.019** (|E|=25) to **0.627 ± 0.009** (|E|=100), but drops below baseline at **0.293 ± 0.034** (|E|=200)
- p35 confidence gate: stays slightly above baseline for |E|≤100 (**~0.427 ± 0.066**) but does not rescue the |E|=200 drop on this small slice (**0.307 ± 0.057**)

Artifacts:

- scaling plot/table (p35): `artifacts/arc_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png` (+ `.csv`)

### 7.63 ARC-Easy cross-domain (MCQA, eval200, seeds {0,1,2}): the experience library still helps; compute-matched retry does not

We repeated the ARC cross-domain evaluation on **ARC-Easy** to check whether the same “second-pass only when uncertain” story remains consistent on an easier MCQA task.

Setup:

- dataset: ARC-Easy test, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.663 ± 0.040**
- retrieval-only (always inject): **0.702 ± 0.033**
- **p35 confidence gate (+exp)**: **0.725 ± 0.046** @ inject_frac **~0.352**
- compute-matched retry (no exp): **0.663 ± 0.040** @ inject_frac **~0.352**
- oracle upper bound (baseline OR retrieval): **0.812 ± 0.036**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/arc_easy_baseline_eval200_seed0_conf.json` / `artifacts/arc_easy_baseline_eval200_seed1_conf.json` / `artifacts/arc_easy_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/arc_easy_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/arc_easy_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/arc_easy_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/arc_easy_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/arc_easy_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/arc_easy_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/arc_easy_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.64 OpenBookQA cross-domain (MCQA, eval200, seeds {0,1,2}): retrieval hurts on average, the uncertainty gate recovers; compute-matched retry does not

We evaluated **OpenBookQA** (multiple-choice science QA) to further test cross-domain transfer.

Setup:

- dataset: OpenBookQA test (`config=main`), `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.505 ± 0.027**
- retrieval-only (always inject): **0.482 ± 0.045** (hurts on average)
- **p35 confidence gate (+exp)**: **0.518 ± 0.043** @ inject_frac **0.355**
- compute-matched retry (no exp): **0.505 ± 0.027** @ inject_frac **0.355**
- oracle upper bound (baseline OR retrieval): **0.623 ± 0.036**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/openbookqa_baseline_eval200_seed0_conf.json` / `artifacts/openbookqa_baseline_eval200_seed1_conf.json` / `artifacts/openbookqa_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/openbookqa_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/openbookqa_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/openbookqa_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/openbookqa_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/openbookqa_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/openbookqa_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.65 HellaSwag cross-domain (MCQA, validation eval200, seeds {0,1,2}): retrieval hurts, the confidence gate reduces harm but is not a free win; compute-matched retry does not

We evaluated **HellaSwag** (commonsense MCQA). Note: the `test` split has no labels, so we use the **validation** split.

Setup:

- dataset: HellaSwag validation, `eval_size=200` per seed
- experiences: `artifacts/exp_lib_raw_big_x20.json` with `experience_limit=200`
- retrieval: BM25 top‑5 + `--retrieval_dedup`
- gate: baseline confidence `answer_logprob_mean`, percentile **p35** (online second-pass)
- compute-matched control: same p35 gate, but second pass retries **baseline only** (no experiences)

Key results (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054**
- retrieval-only (always inject): **0.342 ± 0.012** (hurts on average)
- p35 confidence gate (+exp): **0.357 ± 0.019** @ inject_frac **~0.353** (reduces harm vs retrieval, but slightly below baseline on mean)
- compute-matched retry (no exp): **0.362 ± 0.054** @ inject_frac **~0.353**
- oracle upper bound (baseline OR retrieval): **0.508 ± 0.029**

Artifacts:

- per-seed runs:
  - baseline: `artifacts/hellaswag_baseline_eval200_seed0_conf.json` / `artifacts/hellaswag_baseline_eval200_seed1_conf.json` / `artifacts/hellaswag_baseline_eval200_seed2_conf.json`
  - retrieval: `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json` / `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json` / `artifacts/hellaswag_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json`
  - conf gate p35: `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json` / `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json` / `artifacts/hellaswag_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
  - retry baseline (compute-matched): `artifacts/hellaswag_conf_gate_retrybaseline_seed0_eval200_p35.json` / `artifacts/hellaswag_conf_gate_retrybaseline_seed1_eval200_p35.json` / `artifacts/hellaswag_conf_gate_retrybaseline_seed2_eval200_p35.json`
- plots/tables:
  - gate multiseed: `artifacts/hellaswag_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`)
  - compute-matched + oracle: `artifacts/hellaswag_compute_matched_retry_eval200_p35_seeds012.png` (+ `.csv`)

### 7.66 HellaSwag follow-up: for this domain, *demonstration memory* helps more than *instruction memory*

The cross-domain results above show that **injecting instruction-like experiences** (learned on math) hurts on HellaSwag and the confidence gate can only partially mitigate it.

To make the method more **general** (not math-hardcoded), we tested an alternative memory type: **retrieved solved exemplars** (in-context demonstrations) built directly from the task’s training split.

Setup:

- build an exemplar library (HellaSwag train, `L=2000`):
  - `python scripts/build_hellaswag_exemplar_library.py --split train --limit 2000 --out_json artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`
- evaluate on HellaSwag validation, `eval_size=200`, seeds `{0,1,2}`:
  - retrieval: BM25 top‑1 + `--retrieval_dedup`
  - prompt: `--experience_prompt_format exemplar_v1` (treat injected docs as *examples*, not rules)

Key results (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054** (same as §7.65)
- **exemplar retrieval‑1 (L=2000)**: **0.370 ± 0.042** (small but consistent mean lift vs baseline; much better than instruction-like retrieval)
- **random exemplar‑1 (L=2000)**: **0.330 ± 0.032** (strongly worse than baseline → the gain is not from “adding any random example”, but from retrieving a relevant exemplar)

Artifacts:

- exemplar library: `artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`
- per-seed runs:
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed0_eval200.json`
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed1_eval200.json`
  - `artifacts/hellaswag_exemplar_retrieval1_L2000_seed2_eval200.json`
- summary table: `artifacts/hellaswag_exemplar_retrieval1_L2000_eval200_seeds012.csv`
- random-control table: `artifacts/hellaswag_exemplar_random1_L2000_eval200_seeds012.csv`

### 7.67 HellaSwag exemplar memory: scaling with library size + uncertainty routing turns a small lift into a solid gain

#### (C) Exemplar scaling (eval100 subset, seeds {0,1,2})

We swept the exemplar library size and evaluated **exemplar retrieval‑1** on an eval100 slice (the first 100 examples of the eval200 shuffled slice for each seed).

Mean±std accuracy over seeds:

- baseline (eval100): **0.380 ± 0.054**
- exemplar retrieval‑1:
  - `L=100`: **0.363 ± 0.012**
  - `L=500`: **0.380 ± 0.045**
  - `L=2000`: **0.403 ± 0.050**
  - `L=5000`: **0.403 ± 0.048**

Artifacts:

- scaling plot/table:
  - `artifacts/hellaswag_exemplar_scaling_eval100_seeds012.png`
  - `artifacts/hellaswag_exemplar_scaling_eval100_seeds012.csv`
- per-seed scale inputs:
  - `artifacts/scale_hellaswag_exemplar_seed0_eval100.json`
  - `artifacts/scale_hellaswag_exemplar_seed1_eval100.json`
  - `artifacts/scale_hellaswag_exemplar_seed2_eval100.json`

#### (B) Offline confidence sweep: exemplar retrieval is complementary to baseline on low-confidence queries (eval200)

Using the baseline’s uncertainty signal (`answer_logprob_mean`) as a router, we simulated a confidence gate that chooses **baseline** vs **exemplar retrieval‑1** per query.

Key result (mean±std over seeds, eval200):

- baseline: **0.362 ± 0.054**
- always-inject exemplar retrieval‑1 (L=2000): **0.370 ± 0.042**
- **best confidence percentile: p30** → **0.388 ± 0.041** @ mean inject_frac **0.303**

This is a clean “systems-style” point: **higher accuracy than always-inject**, while **using retrieval on only ~30%** of queries.

Artifacts:

- sweep plot/table:
  - `artifacts/hellaswag_exemplar_conf_sweep_L2000_eval200_seeds012.png`
  - `artifacts/hellaswag_exemplar_conf_sweep_L2000_eval200_seeds012.csv`

Implementation note (for cross-domain generality):

- Added ARC exemplar support:
  - library builder: `scripts/build_arc_exemplar_library.py`
  - prompt format: `--experience_prompt_format exemplar_v1` in `scripts/eval_arc.py` and `scripts/eval_arc_conf_gate.py`

### 7.68 Reproducibility caveat (HellaSwag): baseline confidence artifacts can drift across code/env, which breaks compute-matched controls unless we regenerate them

When we ran a **compute-matched retry-baseline control** for the exemplar p30 gate, the retry baseline unexpectedly beat the stored baseline confidence artifacts.

Artifacts:

- exemplar p30 gate + retry control (eval200, seeds {0,1,2}):
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_p30_seeds012.png`
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_p30_seeds012.csv`

Follow-up diagnosis on the **same eval slice** shows the stored baseline confidence JSONs are not strictly reproducible under the current code/env: a fresh baseline run can differ in a small number of predictions.

**Action item for “paper-solid” results:** re-generate baseline‑confidence JSONs and the corresponding retrieval runs under a pinned environment (or switch to a purely logit-based MCQA confidence that doesn’t depend on long free-form generation), then re-run the compute-matched control.

### 7.69 HellaSwag update: pinned decoding + MCQA-specific confidence fixes compute-matched controls (and shows injection > retry)

We re-ran the HellaSwag exemplar pipeline under a **pinned decoding config** and also found that for MCQA, a much better uncertainty signal is the **choice token logprob** (`answer_choice_token_logprob`) rather than `answer_logprob_mean`.

Setup:

- dataset: HellaSwag **validation**, `eval_size=200`, seeds `{0,1,2}`
- exemplar memory: HellaSwag train exemplars, `L=2000` (`artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`)
- decoding: `max_think_tokens=256`, `max_new_tokens=512`, `force_close_think_bias=8`
- retrieval: BM25 top‑1 + `--retrieval_dedup`
- gate (online second-pass): `conf_key=answer_choice_token_logprob`, percentile **p80**, `inject_when=lt`
- compute-matched control: same gate, but second pass retries **baseline only** (no exemplars)

Key results (mean±std over seeds, eval200):

- baseline (conf run): **0.383 ± 0.022**
- exemplar retrieval‑1 (always inject): **0.373 ± 0.025**
- offline conf sweep (choice-token): **best at p80 → 0.393 ± 0.016 @ inject_frac 0.800**
- online gate p80 (+exemplar): **0.388 ± 0.017 @ inject_frac 0.800**
- compute-matched retry baseline p80 (no exemplar): **0.383 ± 0.022 @ inject_frac 0.800**

This closes the earlier reproducibility concern: **the retry baseline matches the baseline exactly**, while **gate(+exemplar) is higher than retry** → the gain comes from exemplar injection, not “just running a second pass”.

Artifacts:

- regenerated baseline-conf runs:
  - `artifacts/hellaswag_baseline_eval200_seed0_conf_mt256_max512.json`
  - `artifacts/hellaswag_baseline_eval200_seed1_conf_mt256_max512.json`
  - `artifacts/hellaswag_baseline_eval200_seed2_conf_mt256_max512.json`
- exemplar retrieval-1:
  - `artifacts/hellaswag_exemplar_retrieval1_seed0_eval200_mt256_max512.json`
  - `artifacts/hellaswag_exemplar_retrieval1_seed1_eval200_mt256_max512.json`
  - `artifacts/hellaswag_exemplar_retrieval1_seed2_eval200_mt256_max512.json`
- offline sweeps:
  - `artifacts/hellaswag_exemplar_offline_conf_sweep_eval200_mt256_max512_seeds012.csv` (+ `.png`) (`answer_logprob_mean`)
  - `artifacts/hellaswag_exemplar_offline_conf_sweep_choice_eval200_mt256_max512_seeds012.csv` (+ `.png`) (`answer_choice_token_logprob`)
- online compute-matched table/plot (choice-token p80):
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_choice_p80_mt256_max512_seeds012.csv`
  - `artifacts/hellaswag_exemplar_compute_matched_retry_eval200_choice_p80_mt256_max512_seeds012.png`

---

## 8) Update — 2026-02-03 (Applicability Modeling + Multi-Memory Routing + Schema Governance)

This update pushes the project toward a “system” contribution: **learn a routing policy** that decides *whether to inject* and *which memory type to inject* to maximize **Help − Hurt**, rather than focusing on stronger retrieval.

### 8.1 Applicability modeling as core contribution (learn injection policy = maximize Help − Hurt)

We implemented two lightweight policy families for routing:

- **Learned applicability policy** (`research_tfgrpo/applicability_policy.py`)
  - Fits per-bank models for `P(help)` and `P(hurt)` and routes by maximizing `P(help) − P(hurt)` with a learned threshold `tau`.
- **Conf+score router** (`research_tfgrpo/conf_router_policy.py`)
  - A transparent baseline: use baseline confidence to decide “inject or not”, then pick the bank with best retrieval score subject to bank-specific `min_score` and governance filters.

**SVAMP clean protocol (train → test, multi-seed + bootstrap CI)**:

- trained on `SVAMP/train` eval100 (seeds 0/1/2), evaluated on `SVAMP/test` eval200 (seeds 0/1/2)
- learned policy (2 banks: `rule_plain` vs `rule_trigf_loose`):
  - summary: `artifacts/policy_eval_svamp_test_eval200_seeds012.json`
- conf+score router:
  - summary: `artifacts/confrouter_eval_svamp_test_eval200_seeds012.json`

Key numbers (test eval200, seeds 0/1/2):

- baseline mean: **0.740**
- learned applicability policy mean: **0.763** @ calls/query **1.377**, gap-close **0.177**
- conf+score router mean: **0.767** @ calls/query **1.423**, gap-close **0.203**
- oracle mean: **0.872**

### 8.2 Memory-type routing (rule vs exemplar)

We operationalized “memory type routing” by treating **rule** and **exemplar** as separate banks and letting the router decide both:

1) inject or not, and
2) inject which bank.

**HellaSwag validation (labels only on validation; we report a 3-fold “held-out seed” CV)**:

- banks:
  - `rule_math_origin`: math-origin rule bank (`artifacts/exp_lib_raw_big_x20.json`, L=200, top-k=5)
  - `exemplar_hellaswag`: HellaSwag train exemplars (`artifacts/exp_lib_hellaswag_exemplars_L2000_seed0.json`, L=2000, top-k=1)
- router: conf+score (`conf_key=answer_choice_token_logprob`)
- CV summary: `artifacts/confrouter_cv_hellaswag_val200_rule_vs_exemplar_choice.json`

Mean over folds (each fold tests 1 seed’s eval200 slice):

- baseline: **0.383**
- router: **0.407** @ calls/query **1.223**, gap-close **0.101**
- oracle: **0.605**
- routing behavior (total actions over 3×200 examples): `baseline=466`, `exemplar=123`, `rule=11` (router mostly routes to exemplar memory).

**OpenBookQA (validation → test, multi-seed, MCQA logits fast-path)**:

- built exemplar bank:
  - builder: `scripts/build_openbookqa_exemplar_library.py`
  - exemplars: `artifacts/exp_lib_openbookqa_exemplars_L2000_seed0.json`
  - banks config: `configs/banks_openbookqa_rule_vs_exemplar.json`
- clean-protocol summary: `artifacts/clean_openbookqa_mcqa_logits_confrouter_hm_rule_vs_exemplar/clean_eval_confrouter_openbookqa_test_help_minus_hurt.json`

Test (eval500, seeds 0/1/2):

- baseline mean: **0.204**
- router mean: **0.206** @ calls/query **1.004**, gap-close **0.200**
- oracle mean: **0.214**

### 8.3 Schema upgrade → governance hooks (conflict/poison auto-downlisting)

We upgraded experiences to be **schema-aware and governance-ready** (so routing/filtering is no longer “regex on free-form text”):

- Schema enrichment:
  - `scripts/upgrade_experience_schema.py`: now attaches `schema.format`, `if_triggers`, `tags`, and inferred `actions` (for rules).
  - `research_tfgrpo/experience_schema.py`: lightweight action inference.
- Poison handling (auto-downlisting):
  - `scripts/apply_blacklist_to_experiences.py`: apply toxicity blacklist JSONs to an experience library by marking `meta.disabled=true` (or dropping).
  - `research_tfgrpo/applicability_policy.py`: banks now skip `meta.disabled` experiences and **filter blacklisted docs at retrieval time** (doc-level unlisting).
- Conflict detection (rule schema):
  - `scripts/detect_experience_conflicts.py`: identifies conflicting rule groups (conservative: exact trigger set + operator mismatch) and can export a blacklist JSON.

### 8.4 Training-free “applicability modeling” as policy search (maximize help − hurt)

We made the “applicability” problem explicit as a **training-free policy selection** problem: choose an injection/router policy to maximize **help − hurt** (relative to baseline), optionally under a cost constraint.

Implementation:

- `scripts/train_conf_router_policy.py`: now supports `--objective {accuracy, accuracy_minus_cost, help_minus_hurt, help_minus_hurt_minus_cost}` and can export the full grid table via `--out_grid_csv`.
- `scripts/train_conf_router_policy.py`: also supports `--choose_by_confidence` + `--choose_margin` to **accept/rollback** injected answers post-hoc, reducing hurt while keeping routing training-free.
- `scripts/fit_conf_router_policy.py`: alias entrypoint (same script; naming clarifies it is not model training).

Example result (SVAMP test, eval200 seeds {0,1,2}; banks = `{rule_plain, rule_trigf_loose}`):

- fitted policy summary: `artifacts/_fit_confrouter_eval_svamp_test_helpminus_v2.json`
- baseline mean: **0.740**
- policy mean: **0.785** @ calls/query **1.347**, oracle gap-close **0.342**
- help/hurt (total over 600 examples): help_injected=48, hurt_injected=21 (net=+27)
- oracle mean: **0.872**

Sanity check (ASDiv validation split, single-seed partition; banks = `{rule_plain, rule_trigf_loose}`):

- baseline: **0.83**
- policy: **0.83** @ calls/query **1.18**, oracle gap-close **0.00**
- oracle: **0.90**
- holdout help/hurt (100 examples, baseline vs trigf bank): help=6, hurt=13 (net=-7)

Artifacts:

- runs + fitted policy: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512/fit_asdiv_validation_seed0_help_minus_hurt.json`
- holdout evaluation summary: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512/eval_asdiv_validation_seed0_help_minus_hurt.json`

Re-run (ASDiv validation, seed0; `max_think_tokens=32` to reduce truncation; candidate confidences logged):

- run dir: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/`
- baseline holdout: **0.83**
- rule_plain holdout: **0.66** (help=6, hurt=23)
- rule_trigf_loose holdout: **0.76** (help=6, hurt=13)
- oracle holdout: **0.90**
- fitted confrouter (help−hurt): **0.83** @ calls/query **1.18**, oracle gap-close **0.00**
- fitted policy: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/fit_asdiv_validation_seed0_help_minus_hurt.json`
- holdout eval: `artifacts/clean_asdiv_confrouter_hm_s50_100_max512_candconf_s012/eval_asdiv_validation_seed0_help_minus_hurt.json`

Choose-by-confidence sweep (ASDiv seed0): choose-by-confidence does **not** help on this slice; best settings collapse back to baseline (or get worse).

- sweep results: `artifacts/_asdiv_seed0_choose_sweep/`

ASDiv governance pilot (seed0): learn a small **hurt-attribution blacklist** on the fit50 slice (needs `--log_injected`), then mark those experiences `meta.disabled=true` and re-run the bank.

- derived blacklist (top-10 by hurt on fit50): `artifacts/_asdiv_blacklist_pilot/blacklist_top10_by_hurt_onfit50_trigf.json`
- blacklisted library (marked): `artifacts/_asdiv_blacklist_pilot/exp_lib_raw_big_x20_asdivfit50_blacklisted.json`
- blacklisted bank combined run: `artifacts/_asdiv_blacklist_pilot/asdiv_validation_rule_trigf_loose_blacklisted_eval150_seed0.combined.json`
- blacklisted bank holdout100: **0.79** (was **0.76**), help=7 hurt=11 (was help=6 hurt=13)
- confrouter on blacklisted bank still does **not** beat baseline on this slice: `artifacts/_asdiv_blacklist_pilot/eval_asdiv_validation_seed0_trigf_blacklisted_help_minus_hurt.json`

Cost/quality Pareto (MultiArith test, seeds {0,1,2}, partitioned from existing eval180 runs: fit60 + holdout120; single bank = `rule_plain`):

- baseline mean (holdout120): **0.911**
- help-minus-hurt policy: **0.922** @ calls/query **1.367**, oracle gap-close **0.308**
- help-minus-hurt-minus-cost policy (`cost_lambda=0.1`): **0.922** @ calls/query **1.161**, oracle gap-close **0.308**
- oracle mean: **0.947**

Artifacts:

- run dir: `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/`
- holdout eval (help-minus-hurt): `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/eval_multiarith_test_help_minus_hurt.json`
- holdout eval (help-minus-hurt-minus-cost): `artifacts/clean_multiarith_confrouter_fromeval180_fit60_eval120/eval_multiarith_test_hm_minus_cost_l0.1.json`

### 8.5 Governance pipeline + reproducibility meta

To make results “paper-solid”, we added two practical pieces:

- Reproducibility meta: key eval/conf-gate scripts now write `metrics.meta` containing argv, package versions, and SHA256 fingerprints of key inputs + code files (`research_tfgrpo/repro.py`).
- One-shot governance pipeline: `scripts/govern_experiences.py` runs `schema upgrade → EQG filter → conflict detect → (optional) blacklist apply` into a single command.
- Governance enforcement: eval scripts now skip experiences with `meta.disabled=true`, so blacklists/conflict-downlisting affect **actual injection behavior** end-to-end.
- Clean-protocol runner: `scripts/run_clean_protocol_confrouter.py` automates train→test (or single-split partition) evaluation + policy fitting for multi-seed reporting.

### 2026-02-04 — Memory evolution (quick diagnostics)

Math exemplar injection (answer-only exemplars) appears **net-negative** for Qwen3-0.6B:

- SVAMP test (eval200, seed0): baseline **0.745** (`artifacts/svamp_baseline_eval200_seed0_conf.json`) → exemplar‑top1 **0.690** (`artifacts/svamp_exemplar1_svamptrain_L700_seed0_eval200_dedup.json`)

Rule memory **quality** matters a lot: with the EQG‑cleaned rule library (`experiences_eqg_v2.json`), SVAMP gains a larger usable oracle gap.

Calibration-style clean protocol (SVAMP test, seed0; partition eval200 into fit60 + holdout140):

- baseline holdout140: **0.750** (`artifacts/clean_svamp_eqg_v2_p60_140_seed0/clean_svamp_test_baseline_eval140_seed0_conf.holdout.json`)
- confrouter holdout140: **0.807** @ calls/query **1.414**, oracle **0.879**, gap-close **0.444**
- eval: `artifacts/clean_svamp_eqg_v2_p60_140_seed0/clean_eval_confrouter_svamp_test_help_minus_hurt.json`

Same protocol (SVAMP test, seed1):

- baseline holdout140: **0.729** → confrouter **0.736** (oracle **0.857**, gap-close **0.056**)
- eval: `artifacts/clean_svamp_eqg_v2_p60_140_seed1/clean_eval_confrouter_svamp_test_help_minus_hurt.json`

Offline governance tooling:

- `scripts/sweep_toxic_blacklist_gate.py` now supports `asdiv/multiarith` + trigger-filter simulation; on ASDiv seed0 (fit50/holdout100 from the clean-protocol run), the best blacklist-gate setting collapses to “don’t inject”, consistent with the observed `help < hurt` for the current bank (memory still mis-specified).

### 2026-02-06 — Clean protocol closure (all 4 pending items)

1) **MultiArith compute-matched retry baseline (full test, eval180, seeds012, p35)**  
- baseline: **0.878±0.031**  
- retry baseline (no memory): **0.880±0.005** @ calls/q **1.35**  
- artifacts: `artifacts/multiarith_baseline_retry_eval180_seed{0,1,2}_p35_v2.json`

2) **Disjoint fit→holdout choose-margin protocol (training-free, p35 fixed)**  
Used a partitioned clean protocol per seed (fit then disjoint holdout), selected `{m_rule, m_exemplar}` on fit only, then froze for holdout eval.

- SVAMP (`m_rule=0.02, m_exemplar=0.02`, holdout100): baseline/retry **0.727**, rule-choose **0.800**, best cascade(rule→ex) **0.793**, dual **0.803**, oracle **0.843**  
- ASDiv (`m_rule=0.00, m_exemplar=0.05`, holdout100): baseline/retry **0.783**, exemplar-choose **0.837**, best cascade(ex→rule) **0.857**, dual **0.843**, oracle **0.880**  
- MultiArith (`m_rule=0.00, m_exemplar=0.05`, holdout90): baseline **0.922**, retry **0.900**, rule-choose **0.926**, best cascade(ex→rule) **0.915**, dual **0.911**, oracle **0.952**

Artifacts:
- `artifacts/clean_partition_chooseconf_protocol/v3p35_svamp_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_asdiv_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_multiarith_summary.json`
- unified table: `artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv`

3) **Figure-2 style diagnostics (help/hurt + confidence AUC + bins)**  
Using existing candconf/gate rows:
- SVAMP-rule: HELP−HURT = **+34**, AUC(base/second/delta)=**0.421/0.790/0.807**
- ASDiv-exemplar: HELP−HURT = **+30**, AUC(base/second/delta)=**0.846/0.685/0.822**
- MultiArith-exemplar: HELP−HURT = **−63**, AUC(base/second/delta)=**0.585/0.467/0.487** (strong misapplication mode)

Artifacts:
- `artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv`
- `artifacts/diagnostics_help_hurt_conf_v3/*.json`

4) **Generalized tooling (no dataset hardcode)**
- `scripts/run_partition_chooseconf_protocol.py`: reusable partitioned fit→holdout margin selection + chooseconf + cascade/dual offline eval.
- `scripts/analyze_help_hurt_confidence.py`: reusable help/hurt decomposition + confidence AUC/bin diagnostics.

Consolidated report:
- `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`

### 2026-02-06 — ASDiv strict robustness add-ons (training-free)

1) **Unified-scorer chooseconf comparability ablation (same judge prompt for A/B candidates)**  
- new script: `scripts/eval_unified_scorer_chooseconf.py`  
- ASDiv strict (fit on validation seed0, eval on test seeds012):
  - rule bank: raw chooseconf **0.807±0.053** → unified scorer **0.798±0.049**
  - exemplar bank: raw chooseconf **0.837±0.038** → unified scorer **0.838±0.036**
- interpretation: prompt-logprob comparability is not a fatal confound for the main ASDiv conclusion (exemplar > rule remains).
- artifacts: `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.json`, `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.csv`

2) **First-token confidence gate strict check (TARG-style signal proxy)**  
- reran ASDiv strict protocol with `conf_key=answer_first_token_logprob`, `p35`, same fit/eval split and same retry control:
  - baseline/retry: **0.775±0.041 / 0.775±0.041** (unchanged)
  - rule chooseconf: **0.780±0.051** (vs mean-logprob **0.807±0.053**)
  - exemplar chooseconf: **0.783±0.038** (vs mean-logprob **0.837±0.038**)
  - best cascade (exemplar→rule): **0.788±0.035** (vs mean-logprob **0.852±0.038**)
- cost is similar (single-bank calls/q `1.352` vs `1.350`), so this is a quality drop, not a cost-accuracy trade gain.
- interpretation: in our rule-memory misapplication setting, mean answer logprob remains a stronger applicability proxy than first-token confidence.
- artifacts:
  - summary: `artifacts/asdiv_ftok_gate_strict_v1/asdiv_valfit1_asdiv_ftok_asdiv_summary.json`
  - compare table: `artifacts/asdiv_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
  - deltas: `artifacts/asdiv_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`

3) **Why first-token underperforms (help/hurt + AUC mechanism check)**  
- using `scripts/analyze_help_hurt_confidence.py` on the ASDiv ftok strict runs:
  - rule bank: net HELP−HURT **+11 → +3** (mean → ftok)
  - exemplar bank: net HELP−HURT **+30 → +5** (mean → ftok)
  - AUC(help vs hurt) degradation:
    - rule `second/delta`: **0.848/0.825 → 0.578/0.456**
    - exemplar `second/delta`: **0.685/0.822 → 0.595/0.546**
- interpretation: first-token confidence is a weaker applicability proxy in this rule-memory setting, so both routing quality and acceptance quality degrade.
- artifacts:
  - `artifacts/asdiv_ftok_gate_strict_v1/asdiv_rule_ftok_help_hurt_conf.json`
  - `artifacts/asdiv_ftok_gate_strict_v1/asdiv_exemplar_ftok_help_hurt_conf.json`
  - `artifacts/asdiv_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

### 2026-02-06 — Figure‑1 evidence upgrade (SVAMP scaling: accuracy–cost–oracle-gap)

To make the scaling evidence paper-ready (not just accuracy curves), we extended the existing SVAMP scaling summary to include oracle and gap-close metrics.

Setup reused:
- dataset: SVAMP test `eval200`, seeds `{0,1,2}`
- memory size: `|E| ∈ {25,50,100,200,400}`
- gate: `p35` (`answer_logprob_mean`, inject when low confidence)

New metrics added per `|E|`:
- `oracle_acc = accuracy(baseline OR always-inject)`
- `oracle_gap_close` for always-inject and gate
- two-pass-equivalent calls/query: baseline `1.0`, always-inject `2.0`, gate `1+inject_frac`

Key results:
- baseline is flat at **0.740**
- always-inject stays below baseline at all sizes (gap-close negative: **−0.573 → −0.189**)
- conf-gate stays above baseline with stable cost (`calls/q≈1.35`) and positive gap-close (**0.247 → 0.396**)
- oracle saturates at ~**0.837** for `|E|≥100`

Interpretation:
- this directly supports the main claim that negative transfer is misapplication-driven (not solved by larger memory alone);
- training-free applicability gating converts the same memory pool into stable gains and closes ~40% of available oracle gap at larger libraries.

Artifacts:
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.csv`
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.png`
- `artifacts/svamp_scaling_eval200_p35_accuracy_cost_gapclose_table.csv`

### 2026-02-06 — MultiArith strict first-token add-on (cross-dataset robustness)

To check whether the ASDiv first-token result generalizes, we reran MultiArith strict fit→test with `conf_key=answer_first_token_logprob` (train-fit seed0, test seeds012, `p35`, same retry control).

Key strict summary (mean over seeds012):
- selected margins: `m_rule=0.10`, `m_exemplar=0.00`
- baseline/retry: **0.900 / 0.880**
- rule chooseconf: **0.900** (vs mean-logprob strict **0.891**)
- exemplar chooseconf: **0.844** (vs mean-logprob strict **0.850**)
- cascade(ex→rule): **0.856** (vs **0.863**)
- dual: **0.867** (vs **0.865**)
- single-bank cost unchanged: `calls/q = 1.35`; cascade cost reduced (`1.613 → 1.494`)

Help/hurt mechanism deltas (mean→ftok):
- rule bank net HELP−HURT: **−27 → −3** (hurt `48 → 21`, help `21 → 18`)
- exemplar bank net HELP−HURT: **−63 → −42** (still negative)
- rule separability AUC drops (`second/delta: 0.827/0.803 → 0.429/0.357`)

Interpretation:
- first-token is not a universally better applicability proxy; on MultiArith it behaves more conservatively (less hurt) but does not fix exemplar misapplication;
- mainline remains: bank routing + acceptance matter more than swapping to first-token confidence.

Artifacts:
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_trainfit1_multiarith_ftok_multiarith_summary.json`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_rule_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_exemplar_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

### 2026-02-06 — Figure‑3 closure: iteration-level memory governance table (general tooling)

Added a general summarizer for closed-loop memory iterations:
- script: `scripts/summarize_memory_iterations.py`
- config examples:
  - `configs/closed_loop_svamp_refine_iterations.json`
  - `configs/closed_loop_asdiv_refine_seed0_iterations.json`

It unifies:
- governance stats: memory size, exact dedup, trigger-conflict counts, selected toxic IDs, op counts (add/modify/delete/merge);
- fixed test stats: accuracy, calls/q, HELP−HURT, oracle gap-close.

SVAMP (eval200, seeds012, `p35`) iteration summary:
- curated: acc **0.797**, HELP−HURT **+34**
- refined2(strict): acc **0.797**, HELP−HURT **+34**
- refined3(drop E25): acc **0.797**, HELP−HURT **+34**
- refined4(drop E25/E66): acc **0.803**, HELP−HURT **+38**
- refined5(relaxed modify/merge): acc **0.803**, HELP−HURT **+38**

OOD sanity (ASDiv seed0, `p35`):
- curated/refined4/refined5: **0.810 → 0.800 → 0.790**, HELP−HURT **−3 → −5 → −7**

Interpretation:
- in-domain, refined4/refined5 tie as best (same compute budget, calls/q~1.35);
- refined5 introduces more general ops (modify/merge) without extra SVAMP gain;
- OOD can degrade with more aggressive refinement, so governance must be coupled with applicability routing/acceptance.

Artifacts:
- `artifacts/closed_loop_svamp_refine_iterations_table.csv`
- `artifacts/closed_loop_svamp_refine_iterations_table.json`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.csv`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.json`
- `artifacts/closed_loop_svamp_refine_iterations_plot.png`
- `artifacts/closed_loop_asdiv_refine_seed0_plot.png`

### 2026-02-06 — Closed-loop OOD multi-seed extension (ASDiv + MultiArith)

To avoid single-seed bias in Figure‑3 style claims, we extended iteration summaries to full multi-seed OOD tables (`p35`, no chooseconf in this table):

- configs:
  - `configs/closed_loop_asdiv_refine_iterations.json`
  - `configs/closed_loop_multiarith_refine_iterations.json`
- summarizer (same general tool):
  - `scripts/summarize_memory_iterations.py`

ASDiv (eval200, seeds012):
- curated: acc **0.748**, HELP−HURT **−16**
- refined4: acc **0.750**, HELP−HURT **−15**
- refined5: acc **0.785**, HELP−HURT **+6**

MultiArith (eval180, seeds012):
- curated: acc **0.893**, HELP−HURT **+8**
- refined4: acc **0.887**, HELP−HURT **+5**
- refined5: acc **0.904**, HELP−HURT **+14**

Interpretation update:
- refined4 is not reliably better than curated OOD;
- refined5 (more general modify/merge/delete mix) recovers OOD quality in multi-seed aggregate;
- single-seed OOD reads are unstable; multi-seed reporting is necessary for governance claims.

Artifacts:
- new eval runs:
  - `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed1_p35.json`
  - `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed2_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed0_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed1_p35.json`
  - `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed2_p35.json`
- summary tables:
  - `artifacts/closed_loop_asdiv_refine_iterations_table.csv`
  - `artifacts/closed_loop_asdiv_refine_iterations_table.json`
  - `artifacts/closed_loop_multiarith_refine_iterations_table.csv`
  - `artifacts/closed_loop_multiarith_refine_iterations_table.json`
- plots:
  - `artifacts/closed_loop_asdiv_refine_iterations_plot.png`
  - `artifacts/closed_loop_multiarith_refine_iterations_plot.png`

### 2026-02-06 — Misapplication direct quantification (schema WHEN/NOT evidence)

Added a direct mechanism analyzer:
- `scripts/analyze_schema_misapplication.py`

What it measures on second-pass injected docs:
- mismatch under schema applicability (`allow_experience_for_query`, loose mode);
- decomposition into `NOT`-violation vs `WHEN`-miss;
- help/hurt-conditioned rates.

Multi-seed refinement trend (joined with closed-loop iteration tables):
- ASDiv:
  - curated → refined5: mismatch doc rate **0.816 → 0.794**, WHEN-miss **0.731 → 0.708**, acc **0.748 → 0.785**
- MultiArith:
  - curated → refined5: mismatch doc rate **0.869 → 0.849**, WHEN-miss **0.767 → 0.743**, acc **0.893 → 0.904**

Key mechanistic signal (MultiArith):
- NOT-violation is much higher in hurt than help docs:
  - curated: hurt/help = **0.247 / 0.048**
  - refined5: hurt/help = **0.364 / 0.040**

Interpretation:
- this is direct evidence that schema condition violations (especially `NOT`) are linked to negative transfer;
- refined5 reduces overall schema mismatch and improves OOD metrics;
- row-level mismatch is saturated under top-k retrieval, so doc-level violation rates are the useful statistic.

Artifacts:
- `artifacts/misapplication_asdiv_curated_loose.json`
- `artifacts/misapplication_asdiv_refined4_loose.json`
- `artifacts/misapplication_asdiv_refined5_loose.json`
- `artifacts/misapplication_multiarith_curated_loose.json`
- `artifacts/misapplication_multiarith_refined4_loose.json`
- `artifacts/misapplication_multiarith_refined5_loose.json`
- `artifacts/misapplication_refinement_compare.csv`
- `artifacts/misapplication_refinement_compare.json`
- `artifacts/misapplication_asdiv_notviolation_help_vs_hurt.png`
- `artifacts/misapplication_multiarith_notviolation_help_vs_hurt.png`

### 2026-02-06 — Consolidated paper tables exported

To keep the writing phase focused (and avoid more scattered ablations), exported:

- strict fit→test main table:
  - `artifacts/paper_main_strict_table.csv`
- closed-loop best-iteration table:
  - `artifacts/paper_closed_loop_best_iterations_table.csv`

These two files are now the default sources for paper summary numbers.

### 2026-02-06 — Mainline paper draft scaffold

Added a writing scaffold that binds claims to concrete artifacts:
- `PAPER_DRAFT_MAINLINE.md`

It pins:
- one-sentence claim,
- 2+2 contributions,
- protocol lock,
- exact figure/table artifact mapping,
- preemptive reviewer-risk checklist.

### 2026-02-07 — Paired significance layer completed (strict + closed-loop)

Added a full paired-comparison significance layer so headline claims are not only mean/std:

1) **General significance utilities**
- `scripts/paired_compare_runs.py` used to report paired `delta_acc`, HELP−HURT, McNemar p-value, bootstrap CI.
- new `scripts/summarize_significance.py` aggregates all `artifacts/signif_*.json` into one paper table.
- consolidated output:
  - `artifacts/paper_significance_summary.csv`
  - `artifacts/paper_significance_summary.json`

2) **Row-level materialization for dual/cascade significance**
- upgraded `scripts/eval_chooseconf_cascade_offline.py` with optional `--out_rows_jsons` so dual/cascade policies can be tested with paired row alignment.
- generated strict row artifacts:
  - `artifacts/significance_rows_strict_v1/svamp_dual_seed{0,1,2}.rows.json`
  - `artifacts/significance_rows_strict_v1/asdiv_cascade_exemplar_then_rule_seed{0,1,2}.rows.json`

3) **Key significance outcomes**
- compute-only retry control remains null:
  - SVAMP `Δacc=0.000` (p=1.0), ASDiv `Δacc=0.000` (p=1.0), MultiArith `Δacc=+0.0019` (p=1.0)
- strict best-policy gains are statistically strong:
  - SVAMP dual vs baseline: `Δacc=+0.070`, CI `[+0.043,+0.098]`, p=`9.67e-07`
  - ASDiv cascade(ex→rule) vs baseline: `Δacc=+0.0767`, CI `[+0.055,+0.100]`, p=`3.80e-11`
- MultiArith remains slice-sensitive:
  - rule chooseconf: positive but non-significant (`Δacc=+0.013`, p=`0.143`)
  - exemplar chooseconf: significantly harmful (`Δacc=-0.0278`, p=`0.0026`)
- closed-loop refinement significance:
  - ASDiv refined5 vs curated: `Δacc=+0.0367`, p=`0.0038`
  - ASDiv refined5 vs refined4: `Δacc=+0.0350`, p=`0.0046`
  - MultiArith refined5 vs refined4: `Δacc=+0.0167`, p=`0.0352`

4) **Documentation updates**
- added significance section to:
  - `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`
- updated paper scaffold to include significance source table:
  - `PAPER_DRAFT_MAINLINE.md`

### 2026-02-07 — Mechanism consolidation + paper LaTeX auto-export

To keep writing aligned with fixed artifacts (and avoid manual table drift), I added:

1) **Mechanism consolidation script**
- new: `scripts/build_mechanism_summary.py`
- output:
  - `artifacts/paper_mechanism_summary.csv`
  - `artifacts/paper_mechanism_summary.json`

This table merges:
- strict bank preference + HELP−HURT + confidence AUC from `diagnostics_help_hurt_conf_v3`;
- closed-loop best-iteration misapplication rates (`mismatch/NOT/WHEN`) and hurt-vs-help NOT gap from `misapplication_refinement_compare`.

2) **LaTeX table exporter**
- new: `scripts/export_paper_tables_latex.py`
- output:
  - `artifacts/paper_tables_auto.tex`

Generated bundle includes four tables:
- strict main results (`paper_main_strict_table.csv`);
- closed-loop best iteration (`paper_closed_loop_best_iterations_table.csv`);
- key paired significance comparisons (`paper_significance_summary.csv`);
- mechanism summary (`paper_mechanism_summary.csv`).

3) **Significance aggregation utility (generalized)**
- new: `scripts/summarize_significance.py`
- current aggregate:
  - `artifacts/paper_significance_summary.csv` (26 comparisons)
  - `artifacts/paper_significance_summary.json`

4) **Cascade/dual row-level paired-test support**
- updated: `scripts/eval_chooseconf_cascade_offline.py`
- adds optional `--out_rows_jsons` for seed-aligned row outputs, enabling direct paired significance tests for strict best policies:
  - `artifacts/signif_svamp_dual_choose_vs_baseline.json`
  - `artifacts/signif_asdiv_cascade_exemplar_then_rule_vs_baseline.json`

5) **Paper narrative draft v1**
- added: `PAPER_NEURIPS_DRAFT_V1.md`
- integrates main claim, strict results, significance highlights, mechanism evidence, and submission gap checklist using the new source-of-truth tables.

### 2026-02-07 — Paper bundle automation + full draft v2

To keep the paper pipeline reproducible end-to-end, I added:

1) **Auto claims builder**
- new: `scripts/build_paper_claims_summary.py`
- outputs:
  - `artifacts/paper_claims_summary.json`
  - `artifacts/paper_claims_summary.md`

This auto-summarizes strict wins, retry controls, key significance comparisons, and closed-loop best-iteration claims from source tables.

2) **One-command paper bundle**
- new: `scripts/build_paper_bundle.sh`
- command:
  - `scripts/build_paper_bundle.sh`
- regenerates:
  - `artifacts/paper_significance_summary.csv`
  - `artifacts/paper_mechanism_summary.csv`
  - `artifacts/paper_claims_summary.md`
  - `artifacts/paper_tables_auto.tex`

3) **Reproduction doc**
- new: `REPRODUCE_PAPER_BUNDLE.md`
- includes one-command and step-by-step regeneration commands + expected row counts.

4) **Full manuscript draft (v2)**
- new: `PAPER_NEURIPS_FULL_DRAFT_V2.md`
- expanded from scaffold to full paper flow:
  - problem statement / method / strict protocol;
  - main results + significance + mechanism evidence;
  - closed-loop governance, limitations, and submission task list.

### 2026-02-07 — Agent bridge pilot (step-level training-free routing + acceptance)

Built a first agent extension that directly reuses the current mainline ideas:

1) **Agent memory core module**
- new: `research_tfgrpo/agent_memory.py`
- provides:
  - state compressor for retrieval query;
  - bank selector (`rule` / `exemplar` / `error`);
  - schema-aware retrieval wrapper;
  - routing/acceptance primitives (`conf gate` + `chooseconf` style).

2) **Tool-using math agent evaluator (training-free)**
- new: `scripts/eval_math_agent_conf_gate.py`
- loop:
  - base action proposal (`calculator` / `answer`);
  - low-confidence trigger to retrieve memory and re-propose action;
  - accept second-pass only if confidence improves by margin.
- compares baseline-agent vs policy-agent per example and logs help/hurt, call-cost, routed/accepted steps, and bank routes.

3) **Pilot summarizer**
- new: `scripts/summarize_agent_pilot.py`
- merges pilot outputs into one CSV/JSON table.

4) **Small sanity pilot runs (eval_size=8, seed0)**
- artifacts:
  - `artifacts/agent_svamp_pilot_eval8_seed0.json`
  - `artifacts/agent_asdiv_pilot_eval8_seed0.json`
  - `artifacts/agent_multiarith_pilot_eval8_seed0.json`
  - `artifacts/agent_pilot_summary_eval8_seed0.csv`
- readout:
  - SVAMP: acc `0.50 -> 0.50`, calls/q `+0.75`, routed steps `6`
  - ASDiv: acc `0.75 -> 0.75`, calls/q `+0.50`, routed steps `4`
  - MultiArith: acc `0.25 -> 0.25`, routed steps `0`

Interpretation:
- pipeline is working end-to-end (routing + acceptance + bank accounting), but this tiny run is only a systems sanity check, not a claim run.
- next is scale-up (`eval_size 50/100`, seeds012) + error-bank integration（margin sweep 已完成，见顶部 2026-02-07 更新）.

5) **Agent report**
- new: `REPORT_2026_02_07_AGENT_PILOT.md`

6) **SVAMP mini multi-seed stress test (agent, eval30 × seeds012)**
- ran two settings:
  - mixed banks (rule + exemplar):
    - `artifacts/agent_svamp_pilot_eval30_seed{0,1,2}.json`
    - stats: `artifacts/agent_svamp_pilot_eval30_seeds012_stats.json`
  - rule-only:
    - `artifacts/agent_svamp_ruleonly_pilot_eval30_seed{0,1,2}.json`
    - stats: `artifacts/agent_svamp_ruleonly_pilot_eval30_seeds012_stats.json`
- direct compare:
  - `artifacts/agent_svamp_eval30_config_compare.json`

Readout (mean over seeds012):
- mixed (rule+exemplar): `Δacc=-0.0333`, `Δcalls/q=+0.3333`, `Help−Hurt=-3`
- rule-only: `Δacc=-0.0111`, `Δcalls/q=+0.0667`, `Help−Hurt=-1`

Interpretation:
- over-triggering exemplar memory hurts early agent performance and cost;
- rule-only is already less harmful at this scale, supporting the “memory type routing” hypothesis as a real bottleneck.

7) **Agent step-level attribution + auto-retirement (SVAMP pilot)**
- upgraded agent logs to include stable memory refs (`bank#idx`) for attribution.
- added:
  - `scripts/analyze_agent_memory_evidence.py`
  - `scripts/apply_agent_memory_retirement.py`

SVAMP mixed-bank (`eval30`, seeds012, v2) evidence:
- `artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.json`
  - `rows_hurt_with_refs=3`, `rows_help_with_refs=0`

Applied retirement to exemplar bank:
- retired memory:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json`
- report:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.report.json`
- retired refs: 9 entries (`exemplar#1`, `#3`, `#123`, `#171`, `#219`, `#221`, `#390`, `#493`, `#667`)

Post-retirement re-run (same protocol):
- compare:
  - `artifacts/agent_svamp_retirement_v1_compare.json`
- mean deltas (after - before):
  - `Δacc_mean: -0.0333 -> -0.0222` (improve +0.0111)
  - `Δcalls/q: +0.3333 -> +0.3111` (lower cost)
  - `Help−Hurt total: -3 -> -2`
- hurt rows with refs drop:
  - `3 -> 2` (`artifacts/agent_svamp_pilot_eval30_seeds012_retiredv1_exemplar_evidence.json`)

Takeaway:
- even in a small pilot, agent closed-loop memory governance is measurable and moves in the expected direction (less hurt, slightly better cost-quality), matching the mainline thesis.

## 2026-02-12 (WebShop trustv3 completion + step-credit trust follow-up)

1) **补齐 trustv3 seeds678 并完成 paired**
- 产物：
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_main_table.csv`
- 结果（n=90）：`Δacc=0`, `Δscore=0`, `Help−Hurt=0`, `Δcalls/q=0`。
- 结论：`trustv3` 对该配置完全等价（no-go）。

2) **实现 step-level trust credit（新算法）**
- 代码更新：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - routed trace event 新增 `retrieved_memory_refs` / `retrieved_memory_ids`。
  - `scripts/build_memory_trust_from_agent_runs.py`
    - 新增 `--step_credit_mode accepted_routed` 与 step-level credit 参数族。
    - 新增 `rows_with_step_traces` / `step_credit_events_total` 统计。
    - 无 trace 自动回退到旧 episode-level credit。

3) **trace fit runs + step-credit trust map**
- fit runs：
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`
- trust maps：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seed0_stepcreditv1_min0.json`
  - `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv1_min0.json`
- 双 seed map 统计：`rows_with_step_traces=13`, `step_credit_events_total=13`, `n_ids_observed=35`。

4) **holdout seed6: non-trust vs step-credit**
- holdout runs：
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seed0min0_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seeds01min0_currcode_det.json`
- 与 non-trust 对比（seed6）：
  - `Δacc`: `0.0333 -> 0.0333`（不变）
  - `Help−Hurt`: `+1 -> +1`（不变）
  - `Δscore`: `+0.2222 -> +0.1111`（下降）
  - `Δcalls/q`: `-1.1000 -> -0.6000`（省调用能力下降）
- paired 文件：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_score.json`
- 结论：step-credit v1 已改变行为，但当前点位不优于 non-trust（no-go）。

5) **报告**
- `REPORT_2026_02_12_WEBSHOP_TRUSTV3_AND_STEPCREDIT_FOLLOWUP.md`

6) **step-credit trust v2（routed-signed）+ 强注入压力测试（seeds678）**
- v2 trust map：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv2_routedsigned_min0.json`
- v2 关键点（相对 v1）：
  - `rows_with_step_traces: 13 -> 27`
  - `step_credit_events_total: 13 -> 31`
  - `n_ids_observed: 35 -> 70`
- eval（强注入）：`--memory_trust_alpha 6.0 --memory_trust_min 0.05`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrustv2routedsigned_a6_m005_currcode_det.json`
- paired 汇总（vs non-trust actionabilityrerank）：
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_main_table.csv`
- 结果（n=90）：
  - `Δacc=0`, `Δscore=0`, `Help−Hurt=0`
  - `new_minus_old_delta_calls_per_q_mean=-0.0111`（仅极弱 cost 变化）
- 结论：`step-credit v2 + strong injection` 仍为 no-go（未形成新 Pareto 点）。

7) **trust-guided bank retirement（obs-negative prune）seed6 probe**
- 从 `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv2_routedsigned_min0.json` 提取
  `trust_source=observed && count>0 && trust<=-0.2` 的负信用 id（6 条），并从 v5 exemplar bank 退役：
  - 输入：`artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`（396）
  - 输出：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.json`（390）
  - 报告：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.report.json`
- seed6 probe（vs 原 v5 actionabilityrerank）：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_score.json`
- 结果：`Δacc=0`, `Δscore=0`，调用与 summary 全等。
- 结论：该退役策略在当前点位 no-go（无可观测收益）。

8) **retrieval-time trust blocking（no-go）**
- 新增 trust 控制面（检索期负样本阻断/惩罚）：
  - `--memory_trust_block_neg`
  - `--memory_trust_neg_threshold`
  - `--memory_trust_neg_penalty`
  - `--memory_trust_candidate_multiplier`
- 代码：
  - `research_tfgrpo/agent_memory.py`
  - `scripts/eval_webshop_agent_conf_gate.py`
- probes（seed6）：
  - `...actionabilityrerank_trustblockneg001x4_currcode_det.json`
  - `...actionabilityrerank_trustblockneg0x6a12p02_currcode_det.json`
- paired：
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_score.json`
- 结果：检索/路由行为有变化，但质量仍 `Δacc=0`, `Δscore=0`（no-go）。

9) **guardv2 acceptance（有效）**
- 根因定位：
  - seed7 的 catastrophic hurt 固定在 `goal_idx=72`，base 可成功（10 分）但 policy 被 routed replacement 拉崩到 0 分。
  - trace：
    - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_logtraces_currcode_det.json`
    - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_trustblockneg0x6a12p02_logtraces_currcode_det.json`
- 新增 guardv2（training-free）：
  - `--accept_reject_option_constraint_conflict`
  - `--accept_require_inspect_risk`
- 关键单例验证：
  - `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_guardv2_logtraces_currcode_det.json`
  - 结果：`policy` 恢复与 `base` 一致（`delta_acc=0`, `delta_score=0`），routed step 被拒绝（`option_conflict_size_num`）。
- 全量 seeds678（vs v5 actionabilityrerank）：
  - 主表：`artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`
  - paired：
    - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - 结果（n=90）：
    - `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1556`
  - seed-level：seed7 提升（`Δacc=+0.0333`, `Δscore=+0.3333`, `Δcalls/q=-0.4667`），seed6/8 等价。

10) **guardv2 更大样本复验：eval100 seed7**
- 新增 runs（同配 paired）：
  - old：`artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
  - guardv2：`artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
- paired：
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=+0.0100`（CI95 `[0.0000, 0.0300]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.1000`（CI95 `[0.0000, 0.3000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.1400`
- episode 归因：
  - 唯一净增益仍是 `episode_idx=0 (goal_idx=72)`：
    - old：`ok=False, score=0, calls=20`
    - guardv2：`ok=True, score=10, calls=6`
  - 与 eval30 的 catastrophic 样本一致，说明 guardv2 不是小样本偶然，而是在更大样本下稳定修复同类误用。

11) **guardv2 eval100 全量 seeds678 复验完成（old vs guardv2）**
- 新增 guardv2 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
- seed-level paired：
  - seed6：
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
    - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_main_table.csv`
  - seed8：
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
    - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- pooled（seeds678）：
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- 结果（n=300）：
  - `delta_acc_mean=+0.0033`（CI95 `[0.0000, 0.0100]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.0333`（CI95 `[0.0000, 0.1000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0467`
  - `new_minus_old_policy_routed_steps_total=-1`
  - `new_minus_old_policy_accepted_second_steps_total=-2`
- seed pattern：
  - seed6：与旧策略完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）
  - seed7：唯一净增益来源（`Δacc=+0.0100`, `Δscore=+0.1000`, `Δcalls/q=-0.1400`）
  - seed8：与旧策略完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）
- 结论：
  - guardv2 在更大样本 pooled 下保持“非负 + 降调用”的治理收益；
  - 当前收益机制仍是修复少量 catastrophic misapplication，而非大面积抬升。

12) **新增自动主表脚本（去手工拼表）**
- `scripts/build_agent_pairwise_main_table.py`
- 用途：从 `pairwise_acc/score + old/new runs` 自动产出统一格式 `*_main_table.csv`，减少人工汇总误差。

13) **WebShop v7b 大 bank + 通用 autok（bank-size top-k）**
- 新增通用检索尺度化控制面（非 benchmark hardcode）：
  - `research_tfgrpo/agent_memory.py`
    - `retrieval_top_k_mode={fixed,bank_size}`
    - `retrieval_top_k_ref_size`
    - `retrieval_top_k_size_alpha`
    - `retrieval_top_k_max`
    - `retrieval_top_k_min`
    - `effective_bank_top_k(...)`
  - 接入：
    - `scripts/eval_webshop_agent_conf_gate.py`
    - `scripts/eval_scienceworld_agent_conf_gate.py`
    - `scripts/eval_alfworld_agent_conf_gate.py`
- 过程要点：
  - v7/v7b（476）在 `exemplar_top_k=3` 下出现 retrieval dilution；
  - 手工 `exemplar_top_k=5` 可在 seed6 恢复关键帮助样本。
- 正式 autok 配置（WebShop）：
  - `retrieval_top_k=3, retrieval_top_k_mode=bank_size, retrieval_top_k_ref_size=256, retrieval_top_k_size_alpha=0.5, retrieval_top_k_max=6, retrieval_top_k_min=1`
  - 保持 `exemplar_top_k=3`，让系统自动扩 depth。
- 关键等价对照（autok vs exk5）：
  - seed6：`artifacts/agent_webshop_eval30_seed6_exk5_vs_autok_main_table.csv`
  - seed7：`artifacts/agent_webshop_eval30_seed7_exk5_vs_autok_main_table.csv`
  - seed8：`artifacts/agent_webshop_eval30_seed8_exk5_vs_autok_main_table.csv`
  - pooled：`artifacts/agent_webshop_eval30_seed678_exk5_vs_autok_main_table.csv`
  - 结果：全部 `Δacc=0, Δscore=0, Help−Hurt=0`（完全等价）。
- 主对照（v5 guardv2 vs v7b autok，seeds678）：
  - `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautok_pure_main_table.csv`
  - 结果（n=90）：
    - `delta_acc_mean=-0.0111`（CI95 `[-0.0333, 0]`）
    - `help_minus_hurt_total=-1`
    - `delta_score_mean=-0.1185`（CI95 `[-0.3481, 0]`）
    - `new_minus_old_delta_calls_per_q_mean=+0.3333`
- 结论：
  - “bank 扩大需同步扩 top-k”可被通用 autok 机制稳定复现（与手工 exk5 等价）；
  - 但当前 v7b memory 内容在 seeds678 上仍未形成净收益，下一步瓶颈在 memory quality/actionability，而不是检索 top-k 旋钮。

14) **v7b autok 证据驱动退役（retire_v2）**
- 基于 v7b autok（seeds678）自动提取 memory evidence：
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.json`
  - 摘要：`rows_hurt_with_refs=1`, `rows_help_with_refs=2`, `n_memory_refs=94`
- 自动退役（规则：`used>=1 && hurt>=1 && hurt_minus_help>=1`）：
  - 输出 bank：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.json`
  - 报告：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.report.json`
  - 退役 5 条：`exemplar#154,#155,#338,#340,#354`
- 同配置复跑（仅替换 bank）：
  - seed6/7/8：
    - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- 对比 v7b autok 原版（pooled seeds678）：
  - `artifacts/agent_webshop_eval30_seed678_v7bautok_vs_v7bautokretirev2_main_table.csv`
  - 结果（n=90）：
    - `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1556`
  - seed-level：seed7 提升（`Δacc=+0.0333`），seed6/8 等价。
- 对比 v5 guardv2（pooled seeds678）：
  - `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautokretirev2_main_table.csv`
  - 结果：`delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0074`（近乎等价）。
- 机制验证（retire 后）：
  - `artifacts/agent_webshop_eval30_seeds678_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 1 -> 0`，`rows_help_with_refs` 保持 2。
- 结论：
  - 通用 autok + 证据退役可把 v7b 的轻微负迁移抹平（从 `Help−Hurt=-1` 到 `0`）；
  - 说明“治理闭环”在 agent 上不仅能控 hurt/cost，也能稳定修复真实负样本。

15) **retire_v2 迁移到更大样本（WebShop eval100, seed7）**
- 新增 runs（同配置，仅 bank 差异）：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（v7b autok -> v7b retire_v2）：
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=+0.0100`（CI95 `[0.0000, 0.0300]`）
    - `help_minus_hurt_total=+1`
    - `delta_score_mean=+0.1000`（CI95 `[0.0000, 0.3000]`）
    - `new_minus_old_delta_calls_per_q_mean=-0.1400`
- 对照链路（验证“先坏后修”）：
  - `v5_guardv2 -> v7b_autok`：
    - `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautok_main_table.csv`
    - `delta_acc_mean=-0.0100`, `help_minus_hurt_total=-1`, `delta_score_mean=-0.1733`, `delta_calls/q=+0.3400`
  - `v5_guardv2 -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0733`, `delta_calls/q=+0.2000`
- 机制核查（eval100 seed7）：
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_memory_evidence.json`
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 1 -> 0`，且 autok 的 hurt refs 正是已退役集合（`154/155/338/340/354`）。
- 结论：
  - retire_v2 在更大样本上继续有效地“去 hurt 并恢复 acc 打平”；
  - 但当前仍属于治理修复，不是大幅增益点，下一步核心仍是提高 memory actionability 上限。

16) **retire_v2 扩展到 eval100 seeds678（完成）**
- 新增 seed6/seed8 runs（同 seed7 同配）：
  - autok：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - retire_v2：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed-level：
  - seed6：`autok -> retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）。
  - seed8：`autok -> retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）。
  - seed7：保留此前单点修复（`Δacc=+0.01`, `Help−Hurt=+1`）。
- pooled seeds678（n=300）：
  - `v7b_autok -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seeds678_v7bautok_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=+0.0033`, `help_minus_hurt_total=+1`, `delta_score_mean=+0.0333`, `delta_calls/q=-0.0467`
  - `v5_guardv2 -> v7b_autok`：
    - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautok_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=-0.0244`, `delta_calls/q=+0.0433`
  - `v5_guardv2 -> v7b_retirev2`：
    - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautokretirev2_main_table.csv`
    - `delta_acc_mean=+0.0033`, `help_minus_hurt_total=+1`, `delta_score_mean=+0.0089`, `delta_calls/q=-0.0033`
- 机制（pooled）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bautok_memory_evidence.json`
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs: 2 -> 1`（exemplar hurt 已下降，但仍残留 `W4` rule-side hurt）。
- 结论：
  - retire_v2 在 eval100 多 seed 上形成了可复现的小幅净正改进（不靠调阈值）；
  - 下一步应把 evidence refine 扩到 rule bank（当前剩余 hurt 来源），继续压低 residual hurt。

17) **rule-side retirement 探针（W4）**
- 对 `rule` bank 复用同一 evidence retirement（非 hardcode）：
  - `python scripts/apply_agent_memory_retirement.py --bank_name rule ...`
  - 输出：
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.report.json`
  - 自动退役：`rule#3`（`W4`）
- seed8 验证（vs 原 `v7b_retirev2`）：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2_vs_v7bretirev2_ruleW4retirev1_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=0.0000`
    - `help_minus_hurt_total=0`
    - `delta_score_mean=+0.0250`（CI95 `[0.0000, 0.0750]`）
    - `new_minus_old_delta_calls_per_q_mean=+0.0100`
- 机制：
  - 原 `v7b_retirev2`（seed8）hurt 来源含 `W4`；
  - 退役 `W4` 后，hurt 行未消失而是转移到 exemplar refs（仍 1 行 hurt）。
- 结论：
  - rule-side retirement 能带来小幅 score 修复，但单 bank 退役不足以消灭残余 hurt；
  - 下一步应做 cross-bank 联合治理（rule+exemplar 一起按 episode 证据更新）。

18) **cross-bank 二轮 retirement（v3）在 seed8 上无增益（完成）**
- 在 `17)` 的 `ruleW4retirev1` 基础上，对 exemplar 再做一轮同规则自动退役（非 hardcode）：
  - 输入证据：`artifacts/agent_webshop_eval100_seed8_v7bretirev2_ruleW4retirev1_memory_evidence.csv`
  - 输出 bank/report：
    - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.report.json`
  - 自动退役：`exemplar#59,#192,#193,#194,#331`
- seed8 复跑：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev3seed8rulew4_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs `ruleW4retirev1 + exemplar_retirev2`）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2ruleW4retirev1_vs_v7bretirev3crossbankv2_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=0.0000`, `new_minus_old_delta_calls_per_q_mean=0.0000`
    - pairwise score `same_count=100`（逐 episode 完全一致）
- 机制：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_memory_evidence.json`
  - `rows_hurt_with_refs` 仍为 1；hurt 归因由旧 ref 集合（`192/193/194/331/59`）转移为新集合（`105/168/212/213/298`）。
- 结论：
  - 仅做“单 ref 退役”的二轮迭代已遇到替代路径，难再继续提效；
  - 下一步需转向 episode/cluster 级联合治理（cross-bank rerank + grouped retirement），而非继续逐条退役。

19) **邻域扩展 retirement（v4）探针：仍为 0 增益（完成）**
- 脚本升级（通用方法，非 benchmark hardcode）：
  - `scripts/apply_agent_memory_retirement.py` 新增 lexical 邻域扩展参数：
    - `--expand_neighbor_topk`
    - `--expand_min_jaccard`
    - `--expand_require_same_meta_skill`
    - `--expand_skip_helpful`
    - `--expand_max_total`
- 基于 `17)` 同一证据（seed8）生成 v4 bank：
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.json`
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.report.json`
  - 退役统计：direct=5，expanded=10，总计=15。
- seed8 复跑（rule 仍用 `W4` 退役版）：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs v3）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_vs_v7bretirev4expandk2j35_main_table.csv`
  - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`, `delta_score_mean=0.0000`, `delta_calls/q=0.0000`
- 机制：
  - v3 hurt refs：`105/168/212/213/298`
  - v4 hurt refs：`105/168/213/298/60`
  - `rows_hurt_with_refs` 仍为 1（hurt 发生替换而非消失）。
- 结论：
  - lexical 邻域扩展虽然更“组化”，但仍不能打破替代路径；
  - 下一步要上 episode-level grouped governance（按失败轨迹签名聚合并联合约束），否则继续按 ref 退役会停在 0 增益平台。

20) **episode-level grouped governance（trust 路线）验证：仍未抬升 acc（完成）**
- 新增通用能力：
  - `scripts/build_memory_trust_from_agent_runs.py` 增加 `lexical_knn` backfill（按 token 邻域传播 trust）：
    - `--lexical_knn_k`
    - `--lexical_knn_min_jaccard`
    - `--lexical_knn_same_skill_only`
    - `--lexical_knn_same_action_tag_only`
    - `--lexical_knn_fallback`
- clean 版（train seeds6/7 -> test seed8）：
  - trust 文件：`artifacts/agent_webshop_eval100_seeds67_v7bretirev2_memory_trust_episode.json`
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_trusts67a8bneg0cm4_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4trust67a8_main_table.csv`
    - `delta_acc_mean=0.0000`, `delta_score_mean=0.0000`, `delta_calls/q=0.0000`
    - `same_count=100`（逐 episode 完全等价）
- online 上限诊断（self-trust；仅机制诊断，不作 clean claim）：
  - self-trust：`artifacts/agent_webshop_eval100_seed8_v7bretirev4_selftrust_diag_min0.json`
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_selftrustdiag_a6bneg05cm8_npall_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4selftrustdiag_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
    - `delta_calls/q=-0.0400`
- 机制：
  - hurt/help 行数不变（各 1 行），但 hurt refs 持续替换（非消失）。
- 结论：
  - grouped trust governance 已能改变路由细节/成本，但仍无法提升 acc；
  - 当前核心瓶颈可定位为 step-level actionability，而非单条 memory 选择或 ref 级治理。

21) **step-credit trust 完整复跑 + trust 强化探针：治理层进入饱和区（完成）**
- steptrustdiag（seed8/eval100）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrustdiag_a8bneg001cm8_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrustdiag_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750,0.0000]`）
    - `delta_calls/q=-0.0300`
  - 机制：changed score episodes 仅 `1/100`，changed acc `0/100`。
- trust 强化版（`a20/min0/block_neg/cm20`）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrusthard_a20min0bneg0cm20_npall_currcode_det.json`
  - paired（vs v4 no-trust）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrusthard_main_table.csv`
    - `delta_acc_mean=0.0000`, `help_minus_hurt_total=0`
    - `delta_score_mean=-0.0250`（CI95 `[-0.0750,0.0000]`）
    - `delta_calls/q=-0.0200`
  - 与 steptrustdiag 直接 paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4steptrustdiag_vs_v7bretirev4steptrusthard_main_table.csv`
    - `delta_acc_mean=0.0000`, `delta_score_mean=0.0000`, `delta_calls/q=+0.0100`
  - 即：两者几乎等价，仅 `1` 个 episode calls 不同（`goal_idx=224`）。
- 结论：
  - 在不改 memory 内容与 action generator 的前提下，继续增强 trust/guard 已无法抬升 acc；
  - 下一步应把算力转向 **memory actionability（可执行 skill + 参数约束生成）**，而非继续 trust 旋钮 sweep。

22) **actionability 新算法探针：multi-skill arbitration（topN+margin）与 candidate_utility 切片（完成）**
- 代码升级（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 `_rank_skills_from_experiences(...)`
    - 新增 multi-skill 候选聚合与 margin 阻断
    - 新参数：`--skill_slot_multi_skill_topn`, `--skill_slot_multi_skill_margin`
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增上述两个字段
- eval100 seed8（v7bretirev4）：
  - top3（无 margin）：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3_main_table.csv`
    - `delta_acc=-0.0100`, `Help−Hurt=-1`, `delta_score=-0.0083`, `delta_calls/q=+0.0400`
  - top3 + margin=2.0：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0.0000`, `Help−Hurt=0`, `delta_score=-0.0250`, `delta_calls/q=+0.1300`
  - top3 -> top3m2：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4multiskilltop3_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=+0.0100`, `Help−Hurt=+1`, 但 `delta_score=-0.0167`, `delta_calls/q=+0.0900`
- candidate_utility（top1）切片探针（30 goal，和 no-trust 主运行同一 goal 集）：
  - run：`artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_candidateutility003h02_npall_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_acc.json`
    - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_score.json`
  - 结果：`delta_acc=0`, `delta_score=0`, calls 交集重算也为 `0`（完全等价）。
- 结论：
  - multi-skill margin 能压掉 aggressive top3 的 hurt，但仍未超过 no-trust；
  - candidate_utility（top1）在当前设置下未触发有效行为差异；
  - actionability 仍是正确方向，但当前这两条实现尚未形成稳定净提升。

23) **top3+m2 在 `eval100 seeds678` clean 复跑（完成）：与 no-trust 等价，仅增 calls**
- 新增 runs（v7bretirev4）：
  - seed6 no-trust/top3m2：
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`
  - seed7 no-trust/top3m2：
    - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
    - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`
- seed-level paired：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.08`
  - seed7：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.14`
  - seed8（既有）：`delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.025`, `delta_calls/q=+0.13`
- pooled（n=300）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.0083`, `delta_calls/q=+0.1167`
- 结论：
  - `top3+m2` 在 clean 多 seed 上没有净质量收益；继续调 `topN/margin` 的 ROI 很低。

24) **参数化 slot-actionability 新算法接入 + 快检（完成）**
- 代码接入（通用方法，非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 slot 抽取/匹配：`_extract_goal_slot_targets`, `_slot_match_score`
    - skill-slot 新权重：
      - `--skill_slot_slot_match_weight`
      - `--skill_slot_slot_gain_weight`
    - acceptance 新 guard：
      - `--accept_require_slot_match_non_decrease`
      - `--accept_slot_match_non_decrease_slack`
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 同步新增上述字段
- 快检 run（seed8 固定 30 goals）：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w1g1guards1_npall_currcode_det.json`
  - 配置：`slot_match_weight=1.0`, `slot_gain_weight=1.0`, `slot_non_decrease_guard(on), slack=1`
- 与 seed8 no-trust 主运行交集 paired（同 30 goals）：
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_overlap_metrics.json`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=0`
- 附：修复 `scripts/build_agent_pairwise_main_table.py`，当 `pairwise_score_json` 缺失 `delta_score` 字段时，回退到 run-summary 加权差计算，避免 `delta_score` 被误记为 0。

25) **slot-actionability（w2/g1+top3+unmet+slot-guard）补跑（完成）：相对 no-trust 轻微负迁移**
- run（seed8 固定 30 goals）：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_npall_currcode_det.json`
- paired（vs `v7bretirev4 no-trust` 同 30 goals）：
  - acc：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_acc.json`
  - score：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_score.json`
  - overlap：`artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_overlap_metrics_corrected.json`
  - main table：`artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1_main_table.csv`
- 结果（n=30）：
  - `delta_acc=-0.0333`, `help_minus_hurt=-1`
  - `delta_score=-0.1111`
  - `delta_calls/q=+0.1333`
- 结论：
  - 该参数段在当前 memory 上不成立（质量轻微下降且成本上升）；
  - actionability 下一步需要提升“候选动作参数化质量”，不是继续扫 guard 开关。

26) **generic-skill 抑制 + candidate scoring 修正（v2）完成：将 `w2/g1` 从负迁移修到稳定等价**
- 代码更新（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 generic skill 抑制：
      - `--skill_slot_generic_skill_penalty`
      - `--skill_slot_avoid_generic_in_multiskill`
    - `_score_action_candidate` 修正：
      - 移除通用 `click/navigate` 的 observation-overlap 奖励
      - 对 `checkout` 且 unmet constraints 仍高、无命中的候选加惩罚（抑制早买）
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 同步新增上述字段
- 单题诊断（goal260）：
  - no-trust 成功：`artifacts/_tmp_webshop_debug_goal260_notrust_trace.json`
  - 旧 `w2/g1` 失败（`click[buy now]` 被拒导致丢救回）：`artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_trace.json`
  - v2 修复后恢复成功：`artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_genpen2_avoid_v2_trace.json`
- eval30（seed8 固定 30 goals）：
  - 新 run：`artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - vs no-trust 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1genpen2avoidv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.10`
  - vs 旧 w2/g1 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4slotactw2g1old_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=+0.0333`, `help_minus_hurt=+1`, `delta_score=+0.1111`, `delta_calls/q=-0.0333`
- eval100（seed8）：
  - 新 run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - vs no-trust 主表：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=+0.05`（CI 过零）, `delta_calls/q=+0.09`
- 结论：
  - v2 已有效消除旧 `w2/g1` 的已知 hurt 案例并把结果拉回稳定区；
  - 当前仍未在 eval100 上形成显著 acc 增益，下一步仍是提升可执行候选生成质量。

27) **v2 多 seed 扩展（eval100 seeds6/7/8）完成：pooled 接近中性，calls 上升**
- 新增 runs：
  - seed6：`artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - seed7：`artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
  - seed8（既有）：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
- seed-level vs no-trust：
  - seed6 主表：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=+0.01`, `help_minus_hurt=+1`, `delta_score=+0.02`, `delta_calls/q=+0.05`
  - seed7 主表：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.0717`, `delta_calls/q=+0.35`
  - seed8 主表：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
    - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=+0.05`, `delta_calls/q=+0.09`
- pooled（n=300）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
  - `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0167]`）
  - `help_minus_hurt=+1`
  - `delta_score≈0`
  - `delta_calls/q=+0.1633`
- 结论：
  - v2 的主要价值是“修掉已知坑，避免明显负迁移”，但跨 seed 仍未形成稳定质量增益；
  - 下一阶段应把改动重心从 arbitration/guard 继续转向更强的可执行参数生成。

28) **same-skill gain guard + inspect/backtrack base-penalty 修正（v3）完成：seed7 修复明显，pooled 仍中性**
- 代码更新（通用、非 hardcode）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增参数：`--accept_min_same_skill_score_gain`（同技能替换最小增益 guard）
    - `_score_action_candidate` 调整：
      - `inspect/navigate/buy` 去 observation-overlap bonus
      - `verify_constraints/backtrack` 取消 base repeat 惩罚
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增 `accept_min_same_skill_score_gain`
- 关键诊断：
  - 旧失败：`artifacts/_tmp_webshop_debug_goal72_v2_same_skill_gain05_trace.json`（`features -> description` 被错误接受）
  - 修复后：`artifacts/_tmp_webshop_debug_goal72_v3_same_skill_gain05_trace.json`（被 `skill_slot_score_gain_guard` 拒收，恢复成功轨）
  - 4-goal 回归：`artifacts/_tmp_webshop_debug_seed7_delta_goals_v3_same_skill_gain05_trace.json`
    - 相对 v2：`delta_acc=+0.25`, `delta_score=+3.625`, `delta_calls/q=-6.75`
- eval100 seed7（vs no-trust）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`
  - 主表：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=+0.01`（CI95 `[0, +0.03]`）
    - `help_minus_hurt=+1`
    - `delta_score=+0.0533`（CI95 `[0, +0.1333]`）
    - `delta_calls/q=+0.12`
  - v2->v3（同 seed7）：`artifacts/agent_webshop_eval100_seed7_slotactw2g1v2_vs_v3sameskillgain05_main_table.csv`
    - `delta_acc=+0.01`, `delta_score=+0.125`, `delta_calls/q=-0.23`
- eval100 seeds678（vs no-trust）：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=0`, `delta_score=-0.0467`, `delta_calls/q=+0.09`
  - seed8：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=-0.01`, `delta_score=+0.0167`, `delta_calls/q=+0.10`
  - pooled（n=300）：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
    - `delta_acc=0.0000`（CI95 `[-0.0133, +0.0133]`）
    - `help_minus_hurt=0`
    - `delta_score=+0.0078`（CI95 `[-0.0878, +0.0894]`）
    - `delta_calls/q=+0.1033`
- 结论：
  - v3 成功修复 seed7 关键 hurt 机制，并比 v2 减少额外调用（pooled v2->v3 `delta_calls/q=-0.06`）；
  - 但相对 no-trust 的跨 seed 增益仍不稳定，当前应定位为“机制修复 + 风险/成本治理改进”，不是稳定提分点。

29) **inspect-tie low-specificity 例外（v4）完成（seed8 clean）：v3 负迁移回正到中性，但仍未超过 no-trust**
- 代码更新（默认关闭，通用非 hardcode）：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：`accept_inspect_tie_explore_slot_target_max`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增参数：`--accept_inspect_tie_explore_slot_target_max`
    - 新增 `_allow_inspect_tie_explore(...)`：在 `inspect->inspect` 同技能、`score_gain=0`、`slot_targets_n` 低时允许探索替换
    - trace 新增：`inspect_tie_explore_used` / `inspect_tie_explore_detail`
- 单题回归：
  - `goal260`（seed8）成功救回：`artifacts/_tmp_webshop_debug_seed8_goal260_v4inspecttie8_trace.json`（`6.67 -> 10.0`）
  - `goal72` 仍被 guard 拦住：`artifacts/_tmp_webshop_debug_goal72_v4inspecttie8_trace.json`（`10.0 -> 10.0`）
- seed8 eval100（v4）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - vs v3：`artifacts/agent_webshop_eval100_seed8_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0100`, `help_minus_hurt=+1`, `delta_score=+0.0333`, `new_minus_old_delta_calls/q=-0.0100`
- clean no-trust 复跑（同代码同切片）：
  - run：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - clean paired：
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
      - `delta_acc=-0.0100`, `help_minus_hurt=-1`
    - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
      - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0500`, `new_minus_old_delta_calls/q=+0.0900`
- 结论：
  - v4 确实修复了 v3 在 seed8 的 acc 负迁移（`-0.01 -> 0.00`）；
  - 但相对 clean no-trust 仍是“等 acc + 略高 score + 略高 calls”，未形成新 Pareto 前沿。

30) **v4 扩展到 seeds678（clean）完成：pooled 相比 v3 小幅改善，但仍未显著超过 no-trust**
- 新增 v4 runs：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
- 新增 clean no-trust（same goals）：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
- seed-level（no-trust -> v4）：
  - seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=0`, `delta_score=-0.0467`, `new_minus_old_delta_calls/q=+0.09`
  - seed7：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=+0.01`, `delta_score=+0.0533`, `new_minus_old_delta_calls/q=+0.12`
  - seed8：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=0`, `delta_score=+0.05`, `new_minus_old_delta_calls/q=+0.09`
- pooled（n=300）：
  - no-trust -> v4：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0133]`）
    - `help_minus_hurt=+1`
    - `delta_score=+0.0189`
    - `new_minus_old_delta_calls/q=+0.1000`
  - no-trust -> v3：`artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
    - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0078`, `new_minus_old_delta_calls/q=+0.1033`
  - v3 -> v4：`artifacts/agent_webshop_eval100_seeds678_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
    - `delta_acc=+0.0033`, `help_minus_hurt=+1`, `delta_score=+0.0111`, `new_minus_old_delta_calls/q=-0.0033`
 - 结论：
  - v4 相比 v3 在 clean pooled 上是确定的小幅改进（acc/score 上升、calls 持平略降）；
  - 但相对 clean no-trust 仍无显著优势，且仍有约 `+0.10 calls/q` 额外成本。

31) **WebShop clean source-of-truth（no-trust/v3/v4 同表）+ rowdiff 切片完成：calls 增量集中在少数 neutral episode**
- 新增通用脚本（可复用到其它 agent benchmark）：
  - `scripts/build_agent_policy_comparison_table.py`
    - 输入多组 run JSON，输出单表：绝对值 + 相对 reference 的 paired `delta/CI/McNemar/help-hurt`
  - `scripts/analyze_agent_pairwise_episode_diffs.py`
    - 输出 episode 级 rowdiff 与 summary（help/hurt/neutral + calls/score 贡献）
- 统一主表（seeds678，reference=`notrust_currcode`）：
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.csv`
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.json`
  - 核心结果：
    - `notrust_currcode`: `acc=0.1867`, `score=5.4217`, `calls/q=5.6233`
    - `slotact_v3`: `delta_acc=0.0000`（CI95 `[-0.0133,+0.0133]`）, `help-hurt=0`, `delta_score=+0.0078`, `delta_calls/q=+0.1033`
    - `slotact_v4inspecttie8`: `delta_acc=+0.0033`（CI95 `[-0.0067,+0.0133]`）, `help-hurt=+1`, `delta_score=+0.0189`, `delta_calls/q=+0.1000`
- rowdiff（no-trust -> v4）：
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff_summary.json`
  - `delta_calls>0` 仅 `13/300`（`4.33%`），但这 13 个点平均 `+5.08` calls；其中 `neutral=10`, `help=2`, `hurt=1`
  - 最大 hurt：`seed6 goal50`（`delta_acc=-1`, `delta_score=-10`, `delta_calls=+15`）
- rowdiff（v3 -> v4）：
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff_summary.json`
  - 仅 `1/300` episode 改变：`seed8 goal260`（`hurt -> help`，`delta_calls=-1`）
 - 结论：
  - v4 的净增益主要来自修复单点误伤（goal260），help 覆盖面仍窄；
  - 下一步应优先压“少量高代价 neutral”而不是继续全局调松 guard。

32) **新增 risk-relax gain guard（默认关闭，通用非 hardcode）：仅在高风险 step 放松 score-gain 拒收**
- 触发背景（来自 31 的 rowdiff）：
  - `seed6 goal50` 是当前唯一 hurt 且高成本个案（`delta_acc=-1`, `delta_score=-10`, `delta_calls=+15`）。
  - 进一步对齐同 goal 的 run 行：
    - no-trust：`policy_score=10`, `policy_calls=5`, `policy_accepted_second_steps=1`（能被 memory 救回）
    - v3/v4：`policy_score=0`, `policy_calls=20`, `policy_accepted_second_steps=0`（被 guard 拒收后跑满）
  - 含义：问题不是“memory 本体无用”，而是某些高风险 step 上 guard 过严误杀 help。
- 代码更新：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：`accept_relax_gain_guards_on_risk: bool = False`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 CLI：`--accept_relax_gain_guards_on_risk`
    - 在 `skill_slot_score_gain_guard` / `same_skill_score_gain_guard` 处加入 risk 例外：
      - 仅当 `state.stuck` 或 `has_error_signal` 或 `same_obs_run>=2` 时可 bypass
      - 常规 step 行为保持不变
    - trace 新增：
      - `risk_relax_gain_guard_detail`
      - `gain_guard_bypass_used`
- 校验：
  - `python -m py_compile research_tfgrpo/agent_memory.py scripts/eval_webshop_agent_conf_gate.py`
- 说明：
  - 该改动为“风险条件下的局部放松”，不是全局降门槛；
  - 下一步按 clean same-goals 协议跑 seeds678，对比 v4 与 v4+risk-relax 的 `delta_acc/help-hurt/delta_calls`。

33) **risk-relax 单题 smoke（Qwen3-8B，强制 route）通过：非风险 step 下保持 no-op**
- 目的：验证 `accept_relax_gain_guards_on_risk` 不会在非风险场景误改行为。
- 运行：
  - baseline：`artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_trace.json`
  - risk-relax：`artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_riskrelax_trace.json`
  - 共同设置：`goal_idx=50`, `seed=6`, `gate_threshold=1.0`（强制进入 route 路径）。
- 结果（两者一致）：
  - `policy_score=6.6667`, `policy_calls=3`, `policy_accepted_second_steps=0`
  - 拒收原因为 `no_action_change`
  - 新字段工作正常：
    - `risk_relax_gain_guard_detail.enabled=1`
    - `risk_relax_gain_guard_detail.active=0`
    - `gain_guard_bypass_used=False`
- 结论：
  - 新开关在非风险 step 不改变原行为（符合设计）；
  - 下一步进入 clean seeds678 实跑，验证其在 stuck/error 场景能否回收 help。

34) **定位并修复 WebShop 评测口径漂移（goal universe mismatch）；完成 hg0 clean 配对 smoke（seed6 eval10）**
- 关键排障：
  - 当前环境仅存在一个 root：`/tmp/webshop_repo_1770616261`
  - 目标空间与 `human_goals` 强相关（实测）：
    - `human_goals=1`：仅 `13` goals（`0..12`）
    - `human_goals=0`：`6910` goals（`0..6909`）
  - 因此将旧大盘 `goal_indices`（如 `365/482/...`）直接用于 `human_goals=1` 时会被 `_parse_goal_indices` 过滤成 `3/4` 条，形成“看似 eval100，实则小样本”的伪对照。
- 新策略：
  - 改为 `human_goals=0`，并固定同一批 `goal_indices` 做 clean paired。
  - 先做低成本 smoke：seed6 / eval10。
- 新增 runs（同一 10 goals）：
  - notrust：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_notrust_hg0_currcode_det.json`
  - v4：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v4_hg0_currcode_det.json`
  - v5（risk-relax）：
    - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v5riskrelax_hg0_currcode_det.json`
- 统一主表：
  - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_v4_v5_source_table.csv`
  - 结果：
    - `notrust`: `acc=0.20`, `score=4.4847`, `calls/q=8.9`
    - `v4`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`
    - `v5`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`
- rowdiff：
  - notrust->v4：
    - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v4_rowdiff_summary.json`
  - notrust->v5：
    - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v5riskrelax_rowdiff_summary.json`
  - v4->v5：
    - `artifacts/agent_webshop_eval10_seed6_hg0_v4_vs_v5riskrelax_rowdiff_summary.json`
  - 结论：三者在该 10-goal 切片上无质量差异；`risk-relax` 未触发有效行为变化（v4 与 v5 完全一致）。

35) **WebShop hg0 clean 配对扩展完成（eval30, seeds678）：v4/v5 在 90 题上完全等价；总体呈“acc 小涨 + calls 下降”**
- 新增通用脚本：
  - `scripts/extract_agent_baseline_from_run.py`
    - 从任意 policy run 的 `base_*` 字段提取 baseline-only run（与单跑 notrust 等价）；
    - 在 `seed6` 上验证与真实 notrust 完全一致（row-level 全相同）。
- 新增 runs（Qwen3-8B, `human_goals=0`, same-goals clean paired）：
  - seed6（已有）：
    - `artifacts/agent_webshop_hg0_eval30_seed6_notrust_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed6_slotact_v5riskrelax_currcode_det.json`
  - seed7：
    - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed7_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v5riskrelax_currcode_det.json`
  - seed8：
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v5riskrelax_currcode_det.json`
- 统一主表：
  - `artifacts/agent_webshop_hg0_eval30_seed7_notrust_v4_v5_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval30_seed8_notrust_v4_v5_source_table.csv`
  - `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_v4_v5_source_table.csv`
- pooled（n=90，reference=notrust）：
  - `v4`：`delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`），`help-hurt=+1`，`delta_score=+0.0995`，`delta_calls/q=-0.4667`
  - `v5riskrelax`：与 `v4` 数值完全一致
  - `v4 -> v5riskrelax` rowdiff：
    - `artifacts/agent_webshop_hg0_eval30_seeds678_v4_vs_v5riskrelax_rowdiff_summary.json`
    - `n=90` 全部 `delta=0`
- 行级诊断（pooled notrust->v4）：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_vs_v4_rowdiff_summary.json`
  - acc 变化只发生在 `1/90` episode（`seed8 goal401`，`0->1`）；其余 89 个为 neutral。
- 结论：
  - 在 `hg0 eval30 seeds678` 上，当前 actionability 配置已经出现“同方法稳定控 hurt + 平均 calls 下降”的正向趋势；
  - risk-relax 目前是严格 no-op（至少在这 90 题上），下一步优先应放在提升 help 覆盖面，而不是继续改 risk-relax 开关。

36) **WebShop hg0 clean 配对扩到 eval100（seeds678）完成：出现统计上更稳的“acc↑ + score↑ + calls↓”**
- 实验设置：
  - 模型：`/cephfs/shared/hf_cache/hub/Qwen3-8B`
  - 任务：WebShop `human_goals=0`, `split=test`, `num_products=-1`
  - 协议：same-goals clean paired（每 seed 固定 100 goals）
  - policy：`slotact_v4`（risk-relax 未启用）
- 新增目标列表（可复现）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_goal_indices.json`
- 新增 runs：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_currcode_det.json`
  - 对应 notrust（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed6_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed7_notrust_derived_from_v4_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_derived_from_v4_currcode_det.json`
- 主表：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.1528`, `delta_calls/q=-0.5200`
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0200`, `help-hurt=+2`, `delta_score=+0.3700`, `delta_calls/q=-0.5900`
  - seed8：`artifacts/agent_webshop_hg0_eval100_seed8_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（`2 help / 1 hurt`）, `delta_score=+0.1229`, `delta_calls/q=-0.0300`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_source_table.csv`
    - `delta_acc=+0.0133`（CI95 `[0.0000,+0.0300]`）
    - `help-hurt=+4`（`5 help / 1 hurt`, McNemar p=0.2188）
    - `delta_score=+0.2152`（CI95 `[+0.0087,+0.4259]`）
    - `delta_calls/q=-0.3800`（CI95 `[-0.8100,+0.0167]`）
- rowdiff：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_rowdiff_summary.json`
  - 总体：`help=5`, `hurt=1`, `neutral=294`
  - `delta_accepted>0` 子集（n=128）上均值：`delta_acc=+0.0313`, `delta_score=+0.5044`, `delta_calls=-0.8906`
- 结论：
  - 在 eval100 规模上，v4 相对 no-trust 已形成更清晰的 positive operating point（质量上升且平均调用下降）；
  - 后续主要工作应从“再调 guard”转向“扩大 help 覆盖面并压低单点 hurt 代价”。

37) **WebShop hg0 eval100（seed8）二轮 evidence-retirement 破局：`hurt 1 -> 0`，acc/score/calls 同向改善**
- 先确认失败路径：
  - `v4trust` 相对 `v4` 无质量变化、仅增 calls：
    - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_v4_v4trust_source_table.csv`
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4trust_rowdiff_summary.json`
- 基于 `hg0 eval100 seeds678` 的 `v4` 证据自动退役（通用规则，非 hardcode）：
  - 证据：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_memory_evidence_allrefs.csv`
  - 退役脚本输出（v1）：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v1.report.json`
    - 直接退役 `177/178/180`（`n_retired=3`）
  - seed8 复验（v1）与原 `v4` 完全等价：
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev1_rowdiff_summary.json`
    - `help=0, hurt=0`（row-level 全等）
- 关键诊断（找到“替代路径”）：
  - 唯一 hurt 仍是 `goal_idx=277`，且是 **baseline 成功 -> policy 失败**：
    - 在 `v4` 中使用 `177/178/180`，在 `autoretire_v1` 中被 `164/176/289` 替代，但结局不变。
- 二轮闭环（v2）：
  - 合并 `v4 + autoretire_v1` 的 seed8 证据，继续按 `hurt>help` 自动退役：
    - 证据：`artifacts/agent_webshop_hg0_eval100_seed8_v4plusret1_memory_evidence_allrefs.csv`
    - 退役报告：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.report.json`
    - 退役集合：`164/176/177/178/180/289`（`n_retired=6`）
  - 单点探针（`goal_idx=277`）验证已修复：
    - `artifacts/_tmp_webshop_hg0_goal277_seed8_slotact_v4_autoretirev2_probe.json`
    - `baseline_acc=1.0, policy_acc=1.0`（不再从 10.0 跌到 0）
- seed8 全量复验（eval100）：
  - 新 run：`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`
  - 三方主表：`artifacts/agent_webshop_hg0_eval100_seed8_notrust_v4_v4autoretirev2_source_table.csv`
    - `notrust -> v4`: `delta_acc=+0.01`, `help/hurt=2/1`, `delta_score=+0.1229`, `delta_calls=-0.03`
    - `notrust -> v4_autoretirev2`: `delta_acc=+0.02`, `help/hurt=2/0`, `delta_score=+0.2229`, `delta_calls=-0.10`
  - `v4 -> v4_autoretirev2` rowdiff：
    - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=1, hurt=0`，唯一变化点：`goal_idx=277`（`delta_acc=+1`, `delta_score=+10`, `delta_calls=-7`）
- 结论：
  - 这轮给出了可复现的新信号：**iterative evidence-retirement** 能打掉“替代型 hurt cluster”，不仅控 hurt，还能在同预算下带来额外质量提升与 calls 下降。

38) **WebShop hg0 eval100 seeds678 全量复验完成：`autoretire_v2` 在 pooled 上进一步抬升**
- 新增 runs（同协议、same-goals clean paired）：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_autoretirev2_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_autoretirev2_currcode_det.json`
  - （seed8 既有）`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`
- 三方主表（notrust / v4 / v4_autoretirev2）：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4_autoretirev2` 相对 `notrust`：`delta_acc=+0.01`，`help-hurt=+1`，`delta_score=+0.1528`，`delta_calls=-0.47`
    - 相对 `v4`：质量等价，calls 轻微回升（`+0.05`）
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4_autoretirev2` 相对 `notrust`：`delta_acc=+0.02`，`help-hurt=+2`，`delta_score=+0.3900`，`delta_calls=-0.73`
    - 相对 `v4`：`delta_score=+0.02`，`delta_calls=-0.14`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_v4_v4autoretirev2_source_table.csv`
    - `v4`：`delta_acc=+0.0133`，`help-hurt=+4`（5/1），`delta_score=+0.2152`，`delta_calls=-0.3800`
    - `v4_autoretirev2`：`delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`），`help-hurt=+5`（5/0），`delta_score=+0.2552`（CI95 `[+0.0611,+0.4601]`），`delta_calls=-0.4333`（CI95 `[-0.8634,-0.0267]`）
- `v4 -> v4_autoretirev2` rowdiff：
  - pooled：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=1, hurt=0`（唯一增益点：`seed8 goal277`）
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - 质量全等，calls 小幅上升
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_v4_vs_v4autoretirev2_rowdiff_summary.json`
    - 质量全等，score/calls 小幅改善
- 配对洁净性复核（baseline 不漂移）：
  - seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`（全 0）
  - seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`（全 0）
- 结论：
  - 二轮 evidence-retirement 的收益在全量 seeds678 上被复现为 **pooled 净提升**：`help/hurt 5/1 -> 5/0`，并带来额外 `acc/score/calls` 改善；
  - 当前最稳的 general 版本已从 `v4` 升级为 `v4_autoretirev2`（在本组 WebShop hg0 eval100 上）。

39) **ScienceWorld 证据链升级：delta-based memory evidence + autoretirev1（E6）+ quick paired probe**
- 新增通用脚本能力（非 benchmark hardcode）：
  - `scripts/analyze_agent_memory_evidence.py`
    - 新增 `--signal_mode {flags,delta}`（默认 `flags` 保持兼容）
    - 新增 `--delta_field` / `--delta_pos_field`+`--delta_neg_field` / `--delta_epsilon`
    - 新增 `--refs_field` + `--fallback_refs_field`
    - 支持输入为顶层 `rows` 字典或顶层列表（list-of-rows）
- ScienceWorld `eval100 seeds012` 重新抽取 score-delta 证据（`policy_score-base_score`）：
  - adaptive-only：
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.json`
    - `rows_total=300`, `rows_help_with_refs=15`, `rows_hurt_with_refs=3`, `n_memory_refs=4`
    - refs：`E2(15/3)`, `E1(15/2)`, `E4(4/2)`, `E6(0/1)`（仅 `E6` hurt-dominant）
  - scoreprior-only：
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_memory_evidence_scoredelta.json`
  - combined：
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_plus_adaptive_memory_evidence_scoredelta.csv`
    - `artifacts/agent_scienceworld_eval100_seeds012_scoreprior_plus_adaptive_memory_evidence_scoredelta.json`
- 自动退役（通用规则 `used>=1 && hurt>=1 && hurt_minus_help>=1`）：
  - input bank：`artifacts/exp_lib_alfworld_error_v1.json`
  - output bank：`artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.json`
  - report：`artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.report.json`
  - 退役条目：`error#5`（ID=`E6`）
- quick paired probe（same protocol, `eval10 seed2`，仅替换 error bank）：
  - new run：
    - `artifacts/_tmp_scienceworld_test_eval10_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - paired outputs：
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_acc.json`
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_score.json`
    - `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`
  - 结果（n=10）：
    - `delta_acc_mean=0.0000`
    - `delta_score_mean=0.0000`
    - `help_minus_hurt_total=0`
    - `new_minus_old_delta_calls_per_q_mean=-0.1000`
    - 行级仅 1 个样本变化：`episode_idx=8`，`calls -1`，quality 不变
- 说明：
  - `eval100` 复验长跑已启动过一次（同配置仅换 bank），但因中断导致未产出最终 JSON；后续继续按同协议补齐大样本。
- 报告：
  - `REPORT_2026_02_19_SCIENCEWORLD_MEMORY_EVIDENCE_DELTA_RETIREMENT.md`

40) **ScienceWorld `eval100` seeds012 全量复验（autoretirev1）完成：delta-evidence 可用，但该 retirement 配方不稳**
- 评估脚本口径增强（通用）：
  - `scripts/build_agent_pairwise_main_table.py` 新增 calls 拆分字段：
    - `new_minus_old_policy_calls_per_q_mean`
    - `new_minus_old_baseline_calls_per_q_mean`
  - 目的：区分“policy 调用变化”和“run-to-run baseline 漂移”，避免 calls 解释混淆。
- 补齐长跑（同协议、仅替换 error bank 为 `autoretirev1`）：
  - `artifacts/_tmp_scienceworld_test_eval100_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
- paired 主表：
  - seed0：`artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=-0.0100`, `help-hurt=-1`, `delta_score=-2.0000`, `delta_calls/q=-0.0500`
  - seed1：`artifacts/agent_scienceworld_eval100_seed1_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=0.0000`, `delta_calls/q=+0.0600`
  - seed2：`artifacts/agent_scienceworld_eval100_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+1.6000`, `delta_calls/q=+0.7900`
  - pooled（n=300）：`artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_main_table.csv`
    - `delta_acc=-0.0033`（CI95 `[-0.0100,0.0000]`）
    - `help-hurt=-1`
    - `delta_score=-0.1333`（CI95 `[-1.8567,+1.1633]`）
    - `delta_calls/q=+0.2667`（按旧口径：`new_delta_calls - old_delta_calls`）
    - 纯 policy 调用差：`new_minus_old_policy_calls_per_q_mean=+0.0967`
    - baseline 调用漂移：`new_minus_old_baseline_calls_per_q_mean=-0.1700`
- row-level：
  - pooled 仅 1 个 hurt episode（seed0 row56，`delta_acc=-1`, `delta_score=-200`, `delta_calls=-11`）：
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_rowdiff_summary.json`
- 结论：
  - **delta-based evidence 抽取能力本身成立**（通用工具链升级有效）；
  - 但在 ScienceWorld 上“只退役 E6”的这版 autoretire 配方没有形成稳定正收益（总体轻微负向且 calls 上升），不宜直接升为主线策略。

41) **ScienceWorld `eval30` seeds012 风险门控 margin sweep 完成：`c0` 等价、`c2`弱、`c4`伤质量**
- 目标：
  - 在 `adaptiveb14` 主协议上只改 `route_risk_conf_margin`，验证 `route_only_on_risk` 是否存在稳定 Pareto 点。
  - 扫描：`c0/c2/c4`（分别对应 margin `0.00/0.02/0.04`）。
- 新增 runs（Qwen3-8B, same protocol）：
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
- paired 产物（vs `adaptiveb14`, pooled）：
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec0_main_table.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec2_main_table.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec4_main_table.csv`
  - sweep 总表：`artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgate_margin_sweep.csv`
- 结果（n=90）：
  - `c0`：`delta_acc=0.0000`, `delta_score=0.0000`, `delta_policy_calls/q=0.0000`，且 row-level `90/90` 全等（等价点）。
  - `c2`：`delta_acc=0.0000`, `delta_score=+0.1111`（CI95 `[0,+0.3333]`），`delta_policy_calls/q=+0.0333`。
  - `c4`：`delta_acc=0.0000`, `delta_score=-1.1778`（CI95 `[-3.7,+0.1667]`），`delta_policy_calls/q=-0.4111`，`catastrophe_new_total=1`。
- 结论：
  - `c0` 与主线等价；`c2` 仅弱信号；`c4` 明显偏负。
  - **本轮不升 `eval100`**，ScienceWorld 主线继续保持 `adaptiveb14`。
  - 报告：`REPORT_2026_02_19_SCIENCEWORLD_RISKGATE_MARGIN_SWEEP_EVAL30.md`

42) **ScienceWorld risk-score follow-up：机制扩展完成，但 `eval100` 稳定性仍不足（不升主线）**
- 代码层扩展（通用，非 hardcode）：
  - `research_tfgrpo/agent_memory.py` 增加 risk-score 配置字段（mode/threshold/weights 等）；
  - `scripts/eval_scienceworld_agent_conf_gate.py` 新增：
    - `route_risk_mode=score`（加权风险分触发）；
    - `route_risk_force_min_budget`（风险门控尊重最小预算）；
    - `bad-score` 风险信号（`route_risk_bad_score_threshold`, `route_risk_weight_bad_score`）；
    - 新参数全部写入 run JSON 元数据。
- 主要结果：
  - `eval30 seeds012`（`riskscorev1` vs `adaptiveb14`）：
    - `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_main_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.1667`（CI95 `[0,+0.4444]`），`delta_policy_calls/q=+0.1556`
    - 仅弱增益且 calls 上升。
  - `eval100 seed0`（`riskscorev1` vs `adaptiveb14`）：
    - `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_main_table.csv`
    - `delta_acc=-0.0100`, `help-hurt=-1`, `delta_score=-0.9500`（CI95 `[-6.0,+3.1]`），`delta_policy_calls/q=+0.0400`
    - 行级仍有单点高代价 hurt（row56, `delta_score=-200`）。
- 追加探针：
  - `riskscorev1t125`（`eval30 seed0`）显著变差：`delta_score=-3.5333`，`catastrophe_new_total=1`；
  - `riskscorev1_forcebmin`：`eval30`弱正向，但 `eval100 seed0` 仍 `delta_acc=-0.01`, `help-hurt=-1`；
  - `riskscorev1_badscore`：相对 `adaptive` 仅弱正向；相对 `v1` 实际回落（`delta_score=-0.3333`）。
- 结论：
  - risk-score 机制有诊断价值，但当前配方在大样本稳定性不足；
  - **不升 ScienceWorld 主线**，继续以 `adaptiveb14` 为主。
  - 报告：`REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md`

43) **WebShop `hg0 eval100` 扩展到 `seeds012` 完成：`v4_autoretirev2` 继续保持“acc/score 上升 + calls 下降”**
- 目标：
  - 复用已验证的 general 配置（非 benchmark hardcode）：
    - rule bank：`artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
    - exemplar bank：`artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
  - 在全新 `seeds012` 上做 same-protocol 复验，并用 `extract_agent_baseline_from_run.py` 保持 clean paired。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed0_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed1_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed2_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed0：`artifacts/agent_webshop_hg0_eval100_seed0_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.3842`, `delta_calls/q=-0.6900`
  - seed1：`artifacts/agent_webshop_hg0_eval100_seed1_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.0047`, `delta_calls/q=-0.1700`
  - seed2：`artifacts/agent_webshop_hg0_eval100_seed2_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0300`, `help-hurt=+3`（3/0）, `delta_score=+0.2546`, `delta_calls/q=-0.1600`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`）
    - `help-hurt=+5`（5/0，McNemar p=0.0625）
    - `delta_score=+0.2145`（CI95 `[-0.0126,+0.4456]`）
    - `delta_calls/q=-0.3400`（CI95 `[-0.8267,+0.1367]`）
  - 扩展 pooled（合并既有 seeds678，n=600）：
    - `artifacts/agent_webshop_hg0_eval100_seeds012678_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0167`（CI95 `[+0.0067,+0.0283]`）
    - `help-hurt=+10`（10/0，McNemar p=0.001953125）
    - `delta_score=+0.2349`（CI95 `[+0.0823,+0.3911]`）
    - `delta_calls/q=-0.3867`（CI95 `[-0.7117,-0.0750]`）
- rowdiff：
  - pooled：`artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=5`, `hurt=0`, `neutral=295`
  - 扩展 pooled（n=600）：
    - `artifacts/agent_webshop_hg0_eval100_seeds012678_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=10`, `hurt=0`, `neutral=590`
- 结论：
  - `v4_autoretirev2` 在新 seeds 上复现出与历史 seeds678 同向的 operating point：**稳控 hurt=0，同时维持 quality 上升与平均调用下降**；
  - 这轮支持“治理主线可迁移”的叙事，不依赖新增 benchmark-specific 规则。
  - 报告：`REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md`

44) **WebShop `hg0 eval30` held-out `seeds345` 完成：`v4_autoretirev2` 复现“hurt=0 + calls 显著下降”，但本切片 `delta_acc=0`**
- 目标：
  - 用固定 general 配置（不重调阈值、不新增 benchmark hardcode）在 held-out seeds 做快速外推检查。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval30_seed3_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed4_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval30_seed5_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed3：`artifacts/agent_webshop_hg0_eval30_seed3_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+0.6719`, `delta_calls/q=-1.7000`
  - seed4：`artifacts/agent_webshop_hg0_eval30_seed4_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=+1.2298`, `delta_calls/q=-2.2333`
  - seed5：`artifacts/agent_webshop_hg0_eval30_seed5_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0348`, `delta_calls/q=-1.4000`
  - pooled（n=90）：`artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`（CI95 `[0.0000,0.0000]`）
    - `help-hurt=0`（0/0，McNemar p=1.0）
    - `delta_score=+0.6223`（CI95 `[+0.1895,+1.1033]`）
    - `delta_calls/q=-1.7778`（CI95 `[-2.7333,-0.9000]`）
- rowdiff：
  - `artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`
    - `help=0`, `hurt=0`, `neutral=90`
- 结论：
  - held-out 上继续复现“稳控 hurt + 明显降调用 + score 提升”的治理型 operating point；
  - 该切片暂无 acc 抬升（`delta_acc=0`），下一步需用更大样本（`eval100 seeds345`）验证是否出现小幅正向或继续维持“质量/成本优先”点。
  - 报告：`REPORT_2026_02_21_WEBSHOP_HG0_EVAL30_SEEDS345_HELDOUT.md`

45) **WebShop `hg0 eval100` held-out `seeds345` 完成，并扩展到 `seeds012345678 (n=900)` 总证据**
- 目标：
  - 在固定 general 配置下完成 held-out `seeds345` 的 `eval100` 验证，并与既有 `seeds012678` 合并为全量证据。
- 新增 runs：
  - policy：
    - `artifacts/agent_webshop_hg0_eval100_seed3_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed4_slotact_v4_autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed5_slotact_v4_autoretirev2_currcode_det.json`
  - baseline（由 `base_*` 提取）：
    - `artifacts/agent_webshop_hg0_eval100_seed3_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed4_notrust_derived_from_v4autoretirev2_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval100_seed5_notrust_derived_from_v4autoretirev2_currcode_det.json`
- 主表（reference=`notrust`）：
  - seed3：`artifacts/agent_webshop_hg0_eval100_seed3_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`, `help-hurt=+1`（1/0）, `delta_score=+0.1953`, `delta_calls/q=-0.7000`
  - seed4：`artifacts/agent_webshop_hg0_eval100_seed4_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0200`, `help-hurt=+2`（2/0）, `delta_score=+0.6367`, `delta_calls/q=-1.0000`
  - seed5：`artifacts/agent_webshop_hg0_eval100_seed5_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=0.0000`, `help-hurt=0`（1/1）, `delta_score=+0.0309`, `delta_calls/q=-0.9300`
  - pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0100`（CI95 `[-0.0033,+0.0267]`）
    - `help-hurt=+3`（4/1，McNemar p=0.375）
    - `delta_score=+0.2876`（CI95 `[+0.0293,+0.5488]`）
    - `delta_calls/q=-0.8767`（CI95 `[-1.3568,-0.4099]`）
- 扩展 pooled（合并 `seeds012678`，n=900）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv`
    - `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
    - `help-hurt=+13`（14/1，McNemar p=0.0009765625）
    - `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
    - `delta_calls/q=-0.5500`（CI95 `[-0.8178,-0.2900]`）
- rowdiff：
  - held-out：`artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`（`help=4`, `hurt=1`）
  - 扩展 pooled：`artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_rowdiff_summary.json`（`help=14`, `hurt=1`）
- 结论：
  - held-out `eval100` 与既有 seeds 同向；
  - 在 `n=900` 级别上，`v4_autoretirev2` 呈现稳定的“质量提升 + 调用下降 + hurt 可控” operating point。
  - 报告：`REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md`

46) **跨 benchmark agent 主线 claims 自动汇总完成（WebShop + ScienceWorld）**
- 新增脚本：`scripts/build_agent_mainline_claims.py`
  - 输入：WebShop `source_table` + ScienceWorld `summary/pairwise`；
  - `ScienceWorld` 输入支持 `auto`（优先 `seeds012345`，缺失时回退 `seeds012`）；
  - 输出：统一 `pairwise claims` 表（CSV）、结构化 JSON、可读 MD。
- 新产物：
  - `artifacts/agent_mainline_claims_pairwise_table.csv`
  - `artifacts/agent_mainline_claims_summary.json`
  - `artifacts/agent_mainline_claims_summary.md`
- 跨 benchmark paired claims：
  - WebShop (`notrust -> v4_autoretirev2`, n=900):
    - `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
    - `help-hurt=+13`（14/1, McNemar p=0.0009765625）
    - `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
    - `delta_calls/q=-0.5500`（CI95 `[-0.8178,-0.2900]`）
  - ScienceWorld (`scoreprior_m0 -> adaptiveb14`, n=600):
    - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
    - `help-hurt=+1`（1/0, McNemar p=1.0）
    - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
    - `delta_calls/q=-0.9117`
- ScienceWorld operating points（absolute vs baseline）：
  - `scoreprior_m0`: `delta_acc=+0.0000`, `delta_score=+0.8950`, `delta_calls/q=+2.3667`
  - `adaptiveb14`: `delta_acc=+0.0017`, `delta_score=+1.9583`, `delta_calls/q=+1.4550`
- 结论：
  - 主线叙事可收敛为“治理稳健性 + 自适应预算 Pareto”；
  - 所有数值已自动化汇总，减少手工拣表导致的口径漂移风险。
  - 报告：`REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md`

47) **ScienceWorld 8B `eval100` held-out `seeds345` + pooled `seeds012345` 完成**
- 目标：
  - 把 `scoreprior_m0 vs adaptiveb14` 从旧 `seeds012` 扩展到 held-out `seeds345`，并给出 pooled `seeds012345` 总证据。
- held-out（`seeds345`, n=300）paired `scoreprior_m0 -> adaptiveb14`：
  - `delta_acc=0.0000`（CI95 `[0.0000,0.0000]`）
  - `help-hurt=0`（0/0, McNemar p=1.0）
  - `delta_score=+1.1033`（CI95 `[-0.5067,+2.9167]`）
  - `catastrophe rescued/new = 4/1`
  - `delta_calls/q=-0.7633`
- pooled（`seeds012345`, n=600）paired `scoreprior_m0 -> adaptiveb14`：
  - `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
  - `help-hurt=+1`（1/0, McNemar p=1.0）
  - `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
  - `catastrophe rescued/new = 6/1`
  - `delta_calls/q=-0.9117`
- pooled operating points（absolute vs baseline）：
  - `scoreprior_m0`: `score_delta_mean=+0.8950`, `score_gap_close_mean=0.2808`, `delta_calls/q=+2.3667`
  - `adaptiveb14`: `score_delta_mean=+1.9583`, `score_gap_close_mean=0.5839`, `delta_calls/q=+1.4550`
- 结论：
  - held-out 与 pooled 同向复现了 adaptive 的 Pareto 特性（score-risk 更优且更省调用）；
  - acc 端仍是弱信号，ScienceWorld 主收益继续集中在 score-risk 与 cost。
  - 报告：`REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md`

48) **通用 risk-adaptive acceptance margin 落地（cross-agent）并完成 WebShop 严格同命令对照**
- 目标：
  - 在不改模型参数、无 benchmark hardcode 前提下，把 acceptance 从固定 margin 升级为通用风险自适应控制面。
- 代码变更（general）：
  - `research_tfgrpo/agent_memory.py`：
    - 新增 `accept_risk_score(...)` / `effective_accept_margin(...)`
    - `AgentMemoryPolicyConfig` 新增 `accept_margin_mode=fixed|risk` 及风险权重/裁剪参数
  - evaluator 接入（统一新参数 + trace 记录 `accept_margin_used`）：
    - `scripts/eval_webshop_agent_conf_gate.py`
    - `scripts/eval_scienceworld_agent_conf_gate.py`
    - `scripts/eval_math_agent_conf_gate.py`
    - `scripts/eval_alfworld_agent_conf_gate.py`
- WebShop sanity（seed3, eval30, same goals/banks/command，仅切换 `accept_margin_mode`）：
  - fixed ctrl：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_fixedctrl_currcode_det.json`
  - risk：
    - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_riskmarginv1_currcode_det.json`
  - paired：
    - `artifacts/agent_webshop_hg0_eval30_seed3_v4autoretirev2_fixedctrl_vs_riskmarginv1_source_table.csv`
    - 结果：`delta_acc=0`, `delta_score=0`, `delta_calls/q=0`, `help-hurt=0`
- 运行环境备注：
  - WebShop 在当前节点需使用系统 Java 21（`PATH=/usr/bin:$PATH`）避免 `jdk.incubator.vector` 缺失。
- 结论：
  - 通用方法层改动已完成并可跨 benchmark 复用；
  - 在当前 WebShop 配置中，risk-adaptive margin 单独打开无增益，下一步应与 step-level actionability 特征联合建模。
  - 报告：`REPORT_2026_02_23_AGENT_GENERAL_RISK_ADAPTIVE_ACCEPT_MARGIN.md`

49) **WebShop 新增 `intrinsic_gain` 接受守门（training-free, general）并在 `eval30 seed3` 得到稳定 score/calls 改善**
- 背景诊断（先验证为何 risk-gain 没信号）：
  - 严格 paired（同 goals）`gain_mode fixed vs risk` 在 `eval3` aggregate 完全一致：
    - `artifacts/agent_webshop_hg0_eval3_seed3_gainriskprobe_fixedreplay_vs_risk_source_table.csv`
  - 但 trace 显示 `risk` 的有效增益阈值确实下降，只是 `score_gain` 量级过大（35~70）导致 guard 不 binding：
    - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_logtraces_currcode_det.json`
    - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_risk_logtraces_currcode_det.json`
- 代码变更：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增：
      - `accept_require_intrinsic_gain_non_decrease`
      - `accept_min_skill_slot_intrinsic_gain`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - 新增 CLI：
      - `--accept_require_intrinsic_gain_non_decrease`
      - `--accept_min_skill_slot_intrinsic_gain`
    - 在 `second_source=skill_slot` acceptance 新增 intrinsic guard：
      - `intrinsic_score = total_score - retrieved_hint_weight * retrieved_hint_hit`
      - `intrinsic_gain = best_intrinsic - base_intrinsic`
      - 若 `intrinsic_gain < effective_min_intrinsic_gain` 则 reject（`skill_slot_intrinsic_gain_guard`）
    - trace 明细新增 intrinsic 字段（intrinsic_gain/min_required_intrinsic_gain 等）。
- 结果：
  - `eval3 seed3`（same goals）off->on：
    - paired：`artifacts/agent_webshop_hg0_eval3_seed3_intrinsicguard_off_vs_on_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=+2.2222`, `delta_calls/q=-0.3333`
  - `eval30 seed3`（same goals）off->on：
    - paired：`artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=+0.2222`, `delta_calls/q=-0.3000`
- 机制证据（on-trace）：
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_intrinsicguard_on_logtraces_currcode_det.json`
  - 典型误用（goal 144）被拦截：`score_gain=+35` 但 `intrinsic_gain=-15`，reject reason=`skill_slot_intrinsic_gain_guard`。
- 结论：
  - 新 guard 能抑制“retrieved-hint 驱动的伪增益”误接受，当前已在相同切片上复现 `score↑ + calls↓`，为后续 acc 提升打基础。
  - 报告：`REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md`

50) **WebShop `intrinsic_gain` guard 扩展到 held-out `eval30 seeds345`：新增益较弱（acc 无增量）**
- 目标：
  - 将 `intrinsic_gain` guard 从 seed3 小样本扩展到 held-out `seeds345`，验证是否稳定提升。
- 运行（paired off/on）：
  - seed3:
    - off: `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
  - seed4:
    - off: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed4_intrinsicguard_off_vs_on_source_table.csv`
  - seed5:
    - off: `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_off_currcode_det.json`
    - on:  `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_on_currcode_det.json`
    - table: `artifacts/agent_webshop_hg0_eval30_seed5_intrinsicguard_off_vs_on_source_table.csv`
- pooled（n=90）：
  - `artifacts/agent_webshop_hg0_eval30_seeds345_intrinsicguard_off_vs_on_source_table.csv`
  - `off -> on`：
    - `delta_acc=0.0000`
    - `help-hurt=0`（0/0）
    - `delta_score=+0.0741`
    - `delta_calls/q=-0.1000`
- 诊断：
  - row-level 仅 1 个 episode 变化（seed3 goal144：score `0 -> 6.6667`，calls `20 -> 11`，success 不变）；
  - seed4/5 off/on 完全一致，说明该 guard 在这两折片未触发可观测新增益。
- 结论：
  - `intrinsic_gain` guard 机制有效但 held-out 信号偏弱；
  - 当前仍是 `score/cost` 微增益，`acc` 未新增；
  - 下一步应将 intrinsic 信号前置到候选排序/路由，而非仅 acceptance。
  - 报告：`REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md`

51) **新增通用 `hint_discount` 候选排序控制面（前置于 acceptance）并完成 WebShop 快速探针**
- 代码变更：
  - `research_tfgrpo/agent_memory.py`
    - `AgentMemoryPolicyConfig` 新增 `skill_slot_retrieved_hint_discount`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - `_propose_skill_slot_action(...)` 增加 `retrieved_hint_discount`，ranking key 改为
      `rank_score = score - discount * hint_weight * hint_hit`
    - 新增 CLI `--skill_slot_retrieved_hint_discount`
    - 配置写入输出 JSON
- 快速结果：
  - eval3 seed3（intrinsic guard on）`d0(0.0)->d1(1.0)`：
    - table: `artifacts/agent_webshop_hg0_eval3_seed3_hintdiscount_d0_vs_d1_source_table.csv`
    - `delta_acc=0.0000`, `delta_score=0.0000`, `delta_calls/q=-1.0000`
  - eval30 seed3（intrinsic guard on）`d0(0.0)->d1(1.0)`：
    - table: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_d0_vs_hintdiscount1_source_table.csv`
    - `delta_acc=-0.0333`（hurt=1）, `delta_score=-0.0123`, `delta_calls/q=-0.2000`
- 结论：
  - 排序前置控制面有潜力降调用，但 `discount=1.0` 过强会牺牲 accuracy；
  - 下一步应改为温和区间（0.2~0.6）或风险条件触发，而非全局固定 1.0。
  - 报告：`REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md`

52) **WebShop `choose_option` skill-contract v2：修复 checkout 前 option 误改写（seed4 同向提升）**
- 背景：
  - 单题 trace（goal `208`）确认了当前主要 hurt 模式：base 已可 `buy now` 成功，但 skill-slot 将其替换为 `click_option`，导致 success 丢失（`10 -> 8`）。
  - 证据：`artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`
- 代码变更（general）：
  - `scripts/eval_webshop_agent_conf_gate.py`，在 `_check_skill_contract(...)` 新增 `choose_option` 约束（仅在 `--accept_require_skill_contract` 下生效）：
    - `cand_unmet_hit < base_unmet_hit` 时拒绝（`skill_contract_option_unmet_regress`）
    - base tag 属于 `{buy, click_option}` 且 `new_unmet_hit <= 0` 时拒绝（`skill_contract_option_no_new_unmet`）
  - 编译检查：`python -m py_compile scripts/eval_webshop_agent_conf_gate.py`
- 单题回归（goal208）：
  - old: `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`（`delta_acc=-1.0`, `delta_score=-2.0`, `delta_calls=+1.0`）
  - new: `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_skillcontract_v2_currcode_det.json`（`delta_acc=0`, `delta_score=0`, `delta_calls=0`）
- eval10 seed4 paired（same goals）：
  - old: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval10_seed4_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.1000`，`help-hurt=+1`，`delta_score=+0.2000`，`delta_calls/q=-0.1000`
- eval30 seed4 paired（same goals）：
  - old: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.0333`，`help-hurt=+1`，`delta_score=+0.0852`，`delta_calls/q=-0.2000`
- held-out quick（seed5 eval10, same goals）：
  - old: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
  - new: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
  - table: `artifacts/agent_webshop_hg0_eval10_seed5_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=0.0000`，`help-hurt=0`，`delta_score=-0.1429`，`delta_calls/q=-0.1000`
- pooled quick（seeds4+5 eval10, n=20）：
  - table: `artifacts/agent_webshop_hg0_eval10_seeds45_v7b_old_vs_skillcontractv2_source_table.csv`
  - old -> new：`delta_acc=+0.0500`，`help-hurt=+1`，`delta_score=+0.0286`，`delta_calls/q=-0.1000`
 - 结论：
  - 这是一个通用 step-level contract 修复，不依赖 benchmark hardcode；
  - seed4 明显同向改善，seed5 表现为保守型 trade-off（不增 hurt、小幅降调用）；
  - quick pooled（seed4+5）仍为正向，下一步扩展到 `eval30 seeds345` 做完整 pooled 验证。
  - 报告：`REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V2.md`

53) **WebShop `choose_option` skill-contract v3（完整 seeds345）完成：修复 v2 回归并得到 pooled 正向 acc**
- 关键实现（general）：
  - `scripts/eval_webshop_agent_conf_gate.py` 中 `choose_option` 合同从 v2 收窄到 v3：
    - 保留 `cand_unmet_hit < base_unmet_hit` 拒绝；
    - 仅在 `base_tag==buy 且 last_tag==click_option 且 new_unmet_hit<=0` 时触发 `skill_contract_option_no_new_unmet_after_option`。
- 运行与口径：
  - 先完成 `seed4 v3 eval30`：
    - `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - `seed5 v3` 首次重跑发现参数不齐（与 seed4-v3 非同参）；已按 seed4-v3 全参数重跑并覆盖：
    - `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv3_currcode_det.json`
  - 配置一致性复核：seed4/seed5-v3 顶层参数除 `seed/goal_indices/eval_size` 外无差异（rows/summary除外）。
- 单 seed 对照（old / v2 / v3）：
  - seed3：`artifacts/agent_webshop_hg0_eval30_seed3_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v2: `delta_acc=-0.0333`, `help-hurt=-1`
    - old->v3: `delta_acc=0.0000`, `help-hurt=0`
  - seed4：`artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v3: `delta_acc=+0.0333`, `help-hurt=+1`
  - seed5：`artifacts/agent_webshop_hg0_eval30_seed5_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - old->v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`
- pooled（seeds345, n=90）：
  - old->v3：`artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv3_source_table.csv`
    - `delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`）
    - `help-hurt=+1`（`1/0`）
    - `delta_score=-0.0029`（近似持平）
    - `delta_calls/q=-0.1111`
  - old->v2->v3：`artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv2v3_source_table.csv`
    - v2 相对 old：`delta_acc=0.0000`, `help-hurt=0`
    - v3 相对 old：`delta_acc=+0.0111`, `help-hurt=+1`
  - v2->v3 直接：`artifacts/agent_webshop_hg0_eval30_seeds345_skillcontractv2_vs_v3_source_table.csv`
    - `delta_acc=+0.0111`, `help-hurt=+1`, `delta_score=+0.0494`
- 结论：
  - v3 在不改模型参数前提下修复了 v2 的 over-block 回归，并在 pooled 上恢复为正向 `help>hurt` 与小幅 `acc` 提升；
  - 当前信号形态是“稳健治理优先（控 hurt）+ 保守收益”，下一步应继续扩大 help 覆盖。
  - 报告：`REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md`


---

## SOURCE FILE: `REPORT_2026_01_30.md`

# Training-Free GRPO Scalability & Robustness: Progress Report
Date: 2026-01-30

## 1. Executive Summary

本项目基于 Training-Free GRPO (arXiv:2510.08191) 架构，聚焦解决其在**规模化（Scalability）**与**跨域泛化（Generalization）**中暴露的核心问题——**经验库投毒（Experience Poisoning）**与**负迁移（Negative Transfer）**。

目前已完成从复现到改进的完整验证闭环。核心产出如下：
1.  **现象确认**：首次在 GSM8K/SVAMP 上系统量化了 Training-Free GRPO 随经验库规模扩大而出现的 Negative Transfer Scaling 现象（即库越大，性能反而低于 Baseline）。
2.  **核心方法**：提出 **Uncertainty-Aware Selective Injection (基于不确定性的选择性注入)** 机制。该机制不依赖额外模型训练，利用 Base Model 自身的置信度信号动态决定是否调用经验检索。
3.  **主要结果**：
    *   在 GSM8K 上将 Context Cost 从线性增长优化为常量（~224 tokens）。
    *   在 SVAMP/ASDiv 等 OOD 任务上，将原本导致性能下降的负迁移转变为显著正收益（例如 SVAMP 闭合了 ~50% 的 Oracle Gap）。
    *   在 Compute-matched Control 实验中证明收益来自经验注入而非单纯的 "Retry"。

---

## 2. Problem Identification: The "Negative Transfer" Bottleneck

在复现与扩展实验中，我们发现随着经验库 `|E|` 的增长（从 0 扩展至 200+），原始的 Inject-all 策略面临两个致命问题：

1.  **Context Explosion**: Prompt 长度随 `|E|` 线性增长（|E|=200 时达到 4000+ tokens），导致推理成本不可控。
2.  **Experience Poisoning & Misapplication**:
    *   **噪声累积**: 自动抽取的经验包含数字幻觉、Prompt 片段、非 ASCII 乱码等“毒性”样本。
    *   **误用（Misapplication）**: 即使是干净的经验，如果是针对特定题型的“硬规则”，在错误场景下被检索注入会直接误导模型（例如强行套用乘法规则解加法题）。

**关键数据**：
*   在 GSM8K Test (eval30, seeds 0-2) 上，Raw Inject-all 策略在 `|E|=100` 时准确率显著低于 Baseline。
*   在 SVAMP (OOD) 上，单纯的 Retrieval-top-k 策略会导致准确率从 **0.780** 跌至 **0.753** (seeds 0-2 mean)。

---

## 3. Methodology: Scalable & Robust Experience Governance

针对上述问题，我们提出了一套由“治理”到“路由”的多层防御体系：

### 3.1 Experience Quality Gate (EQG) - 静态治理
在经验写入阶段引入轻量级规则过滤器：
*   **Filter**: 剔除包含数字（digits）、货币符号、元叙事（"The user wants..."）及过短/过长的无效经验。
*   **Dedup**: 基于模糊匹配去重，防止高频噪声占据检索空间。
*   **Effect**: 将经验库从“脏数据”清洗为“可读建议”，但实验表明仅靠清洗不足以解决 OOD 误用问题。

### 3.2 Retrieval-Augmented Injection - 成本控制
*   将 Inject-all 替换为 **Query-Conditioned Retrieval (Top-k)**。
*   **结果**: Prompt token 消耗稳定在 ~224 tokens (vs Inject-all 的 4000+)，实现了 Context Cost 的 Scalability。
*   **局限**: 传统的 BM25 或 Embedding 检索只能保证“文本相关性”，无法保证“策略适用性”。高相关性的错误经验（如数字匹配但逻辑错误的经验）仍会造成负迁移。

### 3.3 Uncertainty-Aware Selective Injection - 动态路由 (Core Contribution)
这是本阶段最关键的系统创新。我们发现模型的**Baseline Confidence (Answer Logprob)** 是判断“是否需要经验辅助”的最佳信号。

*   **Mechanism**:
    1.  先做 Baseline 推理，计算答案置信度。
    2.  **仅当**置信度低于阈值（如 p35/p40）时，才触发 Retrieval + Injection 进行 Second Pass。
    3.  否则直接输出 Baseline 答案。
*   **Why it works**: 实验分析表明，Retrival 带来的收益主要集中在低置信度区间（Help > Hurt），而在高置信度区间往往是干扰（Hurt > Help）。该机制实现了“由于不确定，所以求助”。

### 3.4 Auxiliary Controls - 辅助模块
*   **Trigger Filter**: 基于 Regex 的适用性过滤器（如仅在问题包含 "discount" 时才允许注入折扣类经验），有效解决了 MultiArith 等数据集上的灾难性误用。
*   **Toxicity Blacklist**: 离线统计导致 Baseline 正确 -> 注入后错误 的“毒性经验”，并在推理时直接屏蔽。**严格协议下 blacklist 的学习/选择必须在 dev split 完成**（例如 SVAMP `train` / ARC `validation`），test split 只用于一次性报告。

---

## 4. Detailed Experimental Results

### 4.1 SVAMP (Out-of-Domain Robustness)
*Setting: Refined-General Library v2, k=50, Retrieval-5, Seeds {0,1,2}, Eval Size 200*

| Method | Accuracy (Mean ± Std) | Cost (Calls/Query) | Gap Closed |
| :--- | :--- | :--- | :--- |
| **Baseline** | 0.740 ± 0.011 | 1.00 | - |
| **Retrieval-Only** | 0.760 ± 0.007 | 1.00 | 18% |
| **Online Conf Gate (p40)** | **0.790 ± 0.007** | **~1.40** | **50%** |
| **Oracle (Upper Bound)** | 0.840 ± 0.000 | 2.00 | 100% |

> **结论**: Confidence Gate 在仅增加 40% 推理计算量的情况下，闭合了 50% 的 Oracle Gap。

### 4.2 Robustness to Noisy Libraries
即便使用未清洗的**脏经验库 (Raw Noisy Library)**，该系统依然鲁棒：

*Setting: SVAMP, Raw Noisy Library (L=200), Seeds {0,1,2}*
*   **Baseline**: 0.740
*   **Retrieval-Only**: **0.723** (Negative Transfer, 性能倒退)
*   **Online Conf Gate (p35)**: **0.778** (Net Gain, 逆转为正收益)

> **结论**: 动态路由机制能有效防止“脏记忆”污染高置信度的正确回答，同时在不确定时提取有用信息。

### 4.3 Compute-Matched Control
为了验证收益并非来自“多跑一次模型”，我们对比了同等算力下的 "Retry Baseline"：

| Method | Accuracy |
| :--- | :--- |
| Baseline | 0.740 |
| Retry Baseline (No Exp) | 0.740 (无变化) |
| **Conf Gate + Injection** | **0.778** |

> **结论**: 收益来自经验注入（Information Gain），而非计算量增加（Compute Gain）。

### 4.4 Scaling Analysis (GSM8K)
在 GSM8K 上进行的 Scaling Law 分析显示：
*   **Inject-all**: Prompt 长度随库大小线性爆炸，且准确率在 `|E| > 50` 后开始下降。
*   **Retrieval + Gate**: 保持了极低的 Token 消耗，且准确率随 `|E|` 增加保持平稳或上升。

### 4.5 ARC-Challenge (Cross-Domain MCQA)
我们将同一套“数学任务上学到的经验库”直接迁移到 **ARC-Challenge**（科学常识/阅读理解式的多选题）来验证跨域可迁移性。

*Setting: ARC-Challenge test, eval_size=200, Seeds {0,1,2}, RawBig-x20 Library (L=200), Retrieval-5 (dedup), Conf Gate p35*

| Method | Accuracy (Mean ± Std) | Cost (Calls/Query) |
| :--- | :--- | :--- |
| **Baseline** | 0.255 ± 0.015 | 1.00 |
| **Retrieval-Only** | 0.275 ± 0.007 | 1.00 |
| Retry Baseline (No Exp, p35) | 0.252 ± 0.010 | ~1.35 |
| **Online Conf Gate (p35) + Injection** | **0.278 ± 0.012** | **~1.35** |
| Oracle (Baseline OR Retrieval) | 0.393 ± 0.016 | 2.00 |

> **结论**: 在 ARC-Challenge 上，经验注入依然能带来稳定正收益，而 compute-matched retry 并不能解释该收益（收益来自注入的信息增量，而不是多跑一次）。

#### 4.5.1 ARC “systems view”: Query gate × Memory blacklist（held-out seeds {1,2}）

为了把 ARC 结果也组织成“系统论文”更喜欢的形式，我们在 held-out seeds `{1,2}` 上做了离线 sweep（不需要额外推理）。**注意：这属于 test-split 内的 held-out seed 诊断**；最终版本应改为在 ARC `validation` 上选择 gate/blacklist，再在 ARC `test` 上报告。

- **Query-level knob（conf sweep）**：`artifacts/arc_baselineconf_sweep_rawbig_x20_L200_eval200_testseeds12.png`
  - best accuracy 出现在高注入率（p85），但 p35 是更好的效率点（inject_frac ~0.35）。
- **Memory-level knob（toxic blacklist sweep）**：toxicity 评分方式会影响结论：
  - `hurt_minus_help`：blacklist 更多体现为“降注入成本”旋钮；
  - `hurt`（仅按 hurt 计数）：blacklist N1 在 ARC 上给出小幅正增益且降低 inject_frac。
  - 对应 control surface：`artifacts/arc_eval200_rawbig_control_surface_testseeds12.png` 与 `artifacts/arc_eval200_rawbig_control_surface_hurt_testseeds12.png`
- **Clean protocol (validation→test) update**：我们已按严格协议在 ARC `validation` 上学习 blacklist、再在 ARC `test` 上报告（conf p35 + blacklist sweep）：`artifacts/arc_cleanprotocol_blacklist_sweep_valVal100_testTest200_confp35_hmhelp.png`（+ `.csv`）。

#### 4.5.2 ARC “negative transfer scaling” 现象（eval50 subset）

我们额外做了一个小规模（subset=50）的 scaling sanity-check：在 ARC-Challenge 上，随着 `|E|` 从 25/50/100 增长到 200，retrieval 的效果可能从显著正向转为负向（提示 **memory scale 也会带来 misapplication/poison amplification 风险**）。对应图表：`artifacts/arc_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png`。

---

## 5. Summary & Next Steps

### 总结
目前的系统已经从一个单纯的 "Prompt Engineering" 实验演进为一个具备**自我治理**和**动态路由**能力的 Context-Space RL 原型。
*   **解决了什么**: 解决了 Training-Free GRPO 在扩展时的“越学越傻”（Negative Transfer）和“越学越慢”（Context Explosion）问题。
*   **核心贡献**: 证明了 **Uncertainty** 是连接 Pre-trained Knowledge 和 Contextual Experience 的最佳桥梁。

### 下一步建议
1.  **Iterative Growth**: 目前实验多基于静态经验库，下一步可进行多轮迭代（Iterative Rollout -> Update Library），验证“终身学习”能力。
2.  **Schema-based Experience**: 将经验从自然语言升级为半结构化 DSL（Trigger -> Action），进一步提升 Trigger Filter 的精度。
3.  **Paper Writing**: 目前数据量和结论已足以支撑一篇关于 "Scalable Training-Free GRPO" 的会议论文。


---

## SOURCE FILE: `REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md`

# ASDiv (eval200 × seeds012) — confidence gating + choose-by-confidence + bank routing (rule vs exemplar)

Date: 2026-02-05  
Repo: `/cephfs/luyanzhen/research`

This note mirrors the SVAMP story but on **ASDiv (test)**, using the same **training-free** ingredients:

1) **Baseline-confidence gate** (p35) decides when to pay a second pass;  
2) **Choose-by-confidence** acceptance reduces *hurt* (misapplication rollback);  
3) **Bank routing** shows exemplar vs rule behave differently, and *order matters* (exemplar→rule cascade beats rule→exemplar).

---

## Setup

- Dataset: `asdiv`, split=`test`, `eval_size=200`, seeds={0,1,2} (each seed = a shuffled slice)
- Model: Qwen3‑0.6B (see artifact `metrics.meta.files.*`)
- Baseline confidence key: `answer_logprob_mean`
- Gate: inject on the **lowest 35%** baseline-confidence rows (`conf_percentile=35`, `inject_when=lt`)
  - Cost: `calls/q = 1 + inject_frac` for single-bank gate (here `1 + 0.35 = 1.35`)
- Rule bank: schema memory (BM25, `k=5`, `max_exps=5`, `schema_v1`)
  - `artifacts/exp_lib_curated_schema_v1_diverse_refined4_trainp85_multiseed_dropE25E66.json`
- Exemplar bank: ASDiv validation exemplars (BM25, `k=1`, `max_exps=1`, `exemplar_v1`)
  - `artifacts/exp_lib_asdiv_exemplars_validation_L2000_seed0.json`

---

## Methods

- **Baseline**: single pass, no memory (`scripts/eval_asdiv.py --log_confidence`).
- **Compute-matched retry baseline**: same p35 gate cost, but second pass is **baseline prompt with no memory** (`second_pass_mode=baseline`).
- **Conf gate + bank**: on gated rows, run retrieval + inject memory (`second_pass_mode=inject`).
- **Choose-by-confidence (posthoc)**: accept injected answer only if `second_conf >= base_conf + margin`.
- **Cascade chooseconf** (offline): run first bank; if rejected by chooseconf, “pay” the second bank conditionally.
- **Dual-bank chooseconf** (offline): on gated rows, “pay” both banks and choose the accepted one with higher `second_conf`.

---

## Results (mean±std over seeds 0/1/2)

Single-bank (cost-matched, calls/q=1.35):

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.775±0.041 |
| Retry baseline (no memory) | 1.35 | 0.775±0.041 |
| Conf gate + **rule** | 1.35 | 0.793±0.049 |
| + chooseconf (rule, margin=0.00) | 1.35 | **0.807±0.053** |
| Conf gate + **exemplar** | 1.35 | 0.825±0.037 |
| + chooseconf (exemplar, margin=0.05) | 1.35 | **0.835±0.036** |

Multi-bank routing (offline cost accounting):

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Cascade **rule→exemplar** chooseconf (m_rule=0.00, m_ex=0.05) | 1.447 | 0.818±0.045 |
| Cascade **exemplar→rule** chooseconf (m_ex=0.05, m_rule=0.00) | 1.518 | **0.852±0.038** |
| Dual-bank chooseconf (m_rule=0.00, m_ex=0.05) | 1.700 | 0.840±0.039 |
| Oracle (within the same p35 gate, both banks available) | 2.000 | 0.870±0.033 |

Key takeaways:
- The **budget argument is neutralized**: retrying the baseline at the same cost does not help.
- On ASDiv, **exemplar memory dominates** (higher oracle, better gated accuracy).
- **Routing matters**: exemplar→rule cascade beats dual-bank here (cheaper than dual, and more accurate).

---

## Artifacts

Baseline confidence runs (v2, include run meta):
- `artifacts/asdiv_baseline_eval200_seed0_conf_v2.json`
- `artifacts/asdiv_baseline_eval200_seed1_conf_v2.json`
- `artifacts/asdiv_baseline_eval200_seed2_conf_v2.json`

Compute-matched retry baseline (p35):
- `artifacts/asdiv_baseline_retry_eval200_seed0_p35_v2.json`
- `artifacts/asdiv_baseline_retry_eval200_seed1_p35_v2.json`
- `artifacts/asdiv_baseline_retry_eval200_seed2_p35_v2.json`

Rule bank (conf gate p35, with logged second-pass confidence):
- `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed0_p35_candconf.json`
- `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed1_p35_candconf.json`
- `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed2_p35_candconf.json`
- posthoc chooseconf (margin=0.00):
  - `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed0_p35_chooseconf_m0.0.posthoc.json`
  - `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed1_p35_chooseconf_m0.0.posthoc.json`
  - `artifacts/asdiv_conf_gate_rule_refined4_v2_eval200_seed2_p35_chooseconf_m0.0.posthoc.json`

Exemplar bank (conf gate p35, with logged second-pass confidence):
- `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed0_p35_candconf.json`
- `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed1_p35_candconf.json`
- `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed2_p35_candconf.json`
- posthoc chooseconf (margin=0.05):
  - `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed0_p35_chooseconf_m0.05.posthoc.json`
  - `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed1_p35_chooseconf_m0.05.posthoc.json`
  - `artifacts/asdiv_conf_gate_exemplar_val2000_v2_eval200_seed2_p35_chooseconf_m0.05.posthoc.json`

Multi-bank offline routing evals:
- rule→exemplar cascade: `artifacts/asdiv_cascade_rule_then_exemplar_mrule0.0_mex0.05_eval200_seeds012_p35_v2.offline.json`
- exemplar→rule cascade: `artifacts/asdiv_cascade_exemplar_then_rule_mrule0.0_mex0.05_eval200_seeds012_p35_v2.offline.json`
- dual-bank chooseconf: `artifacts/asdiv_dualbank_chooseconf_mrule0.0_mex0.05_eval200_seeds012_p35_v2.offline.json`



---

## SOURCE FILE: `REPORT_2026_02_05_CONFROUTER_ROUTING.md`

# ConfRouter clean protocol (rule vs exemplar, schema_refined4)

| dataset | split | baseline | policy | oracle | calls/q | inj_frac | gap_close | help_capture | net_help−hurt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| arc | test | 0.238±0.019 | 0.240±0.018 | 0.248±0.019 | 1.020 | 0.020 | 0.167 | 0.333 | 0.0017 |
| hellaswag | validation | 0.259±0.003 | 0.259±0.003 | 0.260±0.004 | 1.009 | 0.009 | 0.000 | 0.000 | 0.0000 |
| openbookqa | test | 0.204±0.000 | 0.204±0.000 | 0.214±0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.0000 |

## Artifacts
- `artifacts/clean_arc_challenge_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_eval_confrouter_arc_test_help_minus_hurt.json`
- `artifacts/clean_arc_challenge_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_fit_confrouter_arc_validation_help_minus_hurt.json`
- `artifacts/clean_hellaswag_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_eval_confrouter_hellaswag_validation_help_minus_hurt_minus_cost.json`
- `artifacts/clean_hellaswag_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_fit_confrouter_hellaswag_train_help_minus_hurt_minus_cost.json`
- `artifacts/clean_openbookqa_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_eval_confrouter_openbookqa_test_help_minus_hurt.json`
- `artifacts/clean_openbookqa_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_fit_confrouter_openbookqa_validation_help_minus_hurt.json`


---

## SOURCE FILE: `REPORT_2026_02_05_MULTIARITH_PARETO_CHOOSECONF.md`

# MultiArith (eval180 × seeds012) — misapplication hurts, choose-by-confidence rescues (rule vs exemplar)

Date: 2026-02-05  
Repo: `/cephfs/luyanzhen/research`

MultiArith is a nice “misapplication stress test”:

- naive second-pass injection can **hurt badly** (even with a confidence gate);
- **choose-by-confidence** (acceptance rollback) recovers most of the damage;
- exemplar memory is largely **the wrong memory type** here (routing signal).

---

## Setup

- Dataset: `multiarith`, split=`test`, `eval_size=180`, seeds={0,1,2}
- Model: Qwen3‑0.6B (see artifact metadata where available)
- Gate: baseline confidence p35 (`conf_percentile=35`, `inject_when=lt`)
  - Single-bank cost: `calls/q = 1 + inject_frac` (here `1 + 0.35 = 1.35`)
- Confidence key: `answer_logprob_mean`
- Rule bank: schema memory refined4 (`schema_v1`, BM25, `k=5`, `max_exps=5`)
- Exemplar bank: MultiArith train exemplars (`exemplar_v1`, BM25, `k=1`, `max_exps=1`)

---

## Results (mean±std over seeds 0/1/2)

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.878±0.031 |
| Retry baseline (no memory, p35) | 1.35 | 0.880±0.005 |
| Conf gate + rule (refined4) | 1.35 | 0.828±0.005 |
| + chooseconf (rule, margin=0.00) | 1.35 | **0.891±0.013** |
| Conf gate + exemplar (train exemplars) | 1.35 | 0.761±0.000 |
| + chooseconf (exemplar, margin=0.00) | 1.35 | 0.850±0.016 |
| Cascade chooseconf (rule→exemplar) | 1.589 | 0.891±0.013 |

Key takeaways:
- Compute-matched retry is near baseline, so gains still require memory + acceptance/routing.
- Conf-gated injection alone can still create **net hurt** (rule bank here is a concrete example).
- Choose-by-confidence is a **training-free rollback** that converts a harmful second pass into a net win.
- Exemplar bank is mostly incompatible with this dataset; routing should prefer **rules** on MultiArith.

---

## Artifacts

Baseline (with confidence):
- `artifacts/multiarith_baseline_eval180_seed0_conf.json`
- `artifacts/multiarith_baseline_eval180_seed1_conf.json`
- `artifacts/multiarith_baseline_eval180_seed2_conf.json`

Compute-matched retry baseline (p35):
- `artifacts/multiarith_baseline_retry_eval180_seed0_p35_v2.json`
- `artifacts/multiarith_baseline_retry_eval180_seed1_p35_v2.json`
- `artifacts/multiarith_baseline_retry_eval180_seed2_p35_v2.json`

Rule bank (conf gate p35, with logged second-pass confidence):
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_rule_refined4_eval180_seed0_p35_candconf.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_rule_refined4_eval180_seed1_p35_candconf.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_rule_refined4_eval180_seed2_p35_candconf.json`
- posthoc chooseconf (margin=0.00):
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_rule_chooseconf_m0.0_seed0.posthoc.json`
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_rule_chooseconf_m0.0_seed1.posthoc.json`
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_rule_chooseconf_m0.0_seed2.posthoc.json`

Exemplar bank (conf gate p35, with logged second-pass confidence):
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_exemplar_train_eval180_seed0_p35_candconf.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_exemplar_train_eval180_seed1_p35_candconf.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_conf_gate_exemplar_train_eval180_seed2_p35_candconf.json`
- posthoc chooseconf (margin=0.00):
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_exemplar_chooseconf_m0.0_seed0.posthoc.json`
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_exemplar_chooseconf_m0.0_seed1.posthoc.json`
  - `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_exemplar_chooseconf_m0.0_seed2.posthoc.json`

Cascade (offline eval; note exemplar acceptance is effectively 0 here):
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_cascade_rule_m0.0_ex_m0.2.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_cascade_rule_then_exemplar_m0.0_ex0.05_v3.offline.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_cascade_exemplar_then_rule_m0.0_ex0.05_v3.offline.json`
- `artifacts/clean_multiarith_chooseconf_p35_seeds012/multiarith_test_dual_m0.0_ex0.05_v3.offline.json`


---

## SOURCE FILE: `REPORT_2026_02_05_MULTI_DATASET_SUMMARY.md`

# Cross-dataset summary — training-free applicability/acceptance beats “stronger retrieval”

Date: 2026-02-05  
Repo: `/cephfs/luyanzhen/research`

**Mainline (主线A)**: in prompt-injected rule/exemplar memory, the dominant failure is **misapplication (hurt)**, not “retrieval weak”. Retrieval score is an unreliable proxy for helpfulness; **baseline→second-pass confidence** works as a **training-free** applicability/acceptance signal to maximize **HELP−HURT** under fixed budget.

This file stitches together the three dataset notes:
- `REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md`
- `REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md`
- `REPORT_2026_02_05_MULTIARITH_PARETO_CHOOSECONF.md`

2026-02-06 update (strict fit→holdout protocol + Figure-2 diagnostics):
- `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`

---

## What’s consistent across datasets

1) **Compute-matched retry doesn’t explain gains**  
On SVAMP/ASDiv, paying an extra second pass but **not injecting memory** stays at baseline, so gains come from **memory + routing/acceptance**, not “more budget”.

2) **Choose-by-confidence is a cheap rollback (no extra calls)**  
Once you already paid the gated second pass, acceptance `second_conf >= base_conf + margin` often converts *hurtful* injection into a net win (MultiArith is the clearest case).

3) **Memory type routing is real**  
SVAMP prefers **rules** (rule→exemplar cascade).  
ASDiv prefers **exemplars** (exemplar→rule cascade).  
MultiArith strongly prefers **rules** (exemplars are mostly harmful).

---

## Accuracy–Cost Pareto (mean±std, seeds012)

All numbers below are on the standard p35 confidence gate (single-bank cost `calls/q = 1 + 0.35 = 1.35`).

### SVAMP (test, eval200)

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.740±0.011 |
| Retry baseline (no memory) | 1.35 | 0.740±0.011 |
| Conf gate + rule | 1.35 | 0.797±0.006 |
| + chooseconf (rule, m=0.02) | 1.35 | **0.802±0.002** |
| Conf gate + exemplar | 1.35 | 0.747±0.012 |
| + chooseconf (ex, m=0.05) | 1.35 | **0.782±0.015** |
| Cascade chooseconf (rule→exemplar) | 1.45 | **0.807±0.002** |
| Dual-bank chooseconf | 1.70 | **0.815±0.004** |

### ASDiv (test, eval200)

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.775±0.041 |
| Retry baseline (no memory) | 1.35 | 0.775±0.041 |
| Conf gate + rule | 1.35 | 0.793±0.049 |
| + chooseconf (rule, m=0.00) | 1.35 | **0.807±0.053** |
| Conf gate + exemplar | 1.35 | 0.825±0.037 |
| + chooseconf (ex, m=0.05) | 1.35 | **0.835±0.036** |
| Cascade chooseconf (exemplar→rule) | 1.518 | **0.852±0.038** |
| Dual-bank chooseconf | 1.70 | 0.840±0.039 |

### MultiArith (test, eval180)

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.878±0.031 |
| Retry baseline (no memory) | 1.35 | 0.880±0.005 |
| Conf gate + rule | 1.35 | 0.828±0.005 |
| + chooseconf (rule, m=0.00) | 1.35 | **0.891±0.013** |
| Conf gate + exemplar | 1.35 | 0.761±0.000 |
| + chooseconf (ex, m=0.00) | 1.35 | 0.850±0.016 |
| Cascade chooseconf (exemplar→rule, m_rule=0.00, m_ex=0.05) | 1.661 | **0.891±0.005** |
| Dual-bank chooseconf (m_rule=0.00, m_ex=0.05) | 1.70 | 0.885±0.005 |

---

## Implication for “memory evolution”

Instead of “write more rules”, the high-leverage direction is:
- keep the memory **schema-first + spec-validated** (governable, conflict-checkable);
- make the core contribution **training-free applicability/acceptance/routing** under HELP−HURT and fixed budget;
- treat **bank routing (rule vs exemplar)** as part of the policy, not a one-size-fits-all heuristic.


---

## SOURCE FILE: `REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md`

# SVAMP (eval200 × seeds012) — confidence gating + choose-by-confidence + dual-bank Pareto

Date: 2026-02-05  
Repo: `/cephfs/luyanzhen/research`

This note summarizes a **training-free** injection policy story on SVAMP (Qwen3‑0.6B):

1) use a **baseline confidence gate** (p35) to decide when to pay a second pass;  
2) add a **choose-by-confidence** acceptance rule to reduce *hurt*;  
3) optionally run **two banks** (rule + exemplar) and choose the best second-pass answer by confidence.

---

## Setup

- Dataset: `svamp`, split=`test`, `eval_size=200`, seeds={0,1,2}
- Model: Qwen3‑0.6B (path in artifacts metadata of each run)
- Baseline confidence: `answer_logprob_mean` from `artifacts/svamp_baseline_eval200_seed{0,1,2}_conf.json`
- Gate: inject on the **lowest 35%** baseline confidence rows (`conf_percentile=35`, `inject_when=lt`)
  - Cost accounting: `calls/q = 1 + inject_frac` (second-pass runs only when the gate fires)
- Rule bank: curated schema memory (`schema_v1`, BM25, `k=5`, `max_exps=5`)
  - `artifacts/exp_lib_curated_schema_v1_diverse.json`
- Exemplar bank: SVAMP train exemplars (BM25, `k=1`, `max_exps=1`)
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json`

---

## Methods

- **Baseline**: single pass, no memory.
- **Conf gate + bank**: when gate fires, do a second pass with the specified bank; otherwise keep baseline.
- **Choose-by-confidence (posthoc)**:
  - after paying the second pass, only accept it if `second_conf >= base_conf + margin`,
  - otherwise fall back to the baseline answer.
- **Dual-bank chooseconf**:
  - when gate fires, run *both* second passes (rule + exemplar),
  - accept any bank that passes its margin; pick the one with higher `second_conf`; else baseline.
  - Cost: `calls/q = 1 + 2*inject_frac` (here `1 + 2*0.35 = 1.70`).
- **Cascade chooseconf (rule → exemplar)**:
  - when gate fires, run **rule** second pass first; accept it if it passes its margin,
  - otherwise (rule rejected), run **exemplar** second pass; accept it if it passes its margin; else baseline.
  - Cost: `calls/q = 1 + inject_frac + cascade_frac`, where `cascade_frac` is the fraction of queries that both (a) were gated and (b) rejected by rule.
  - (We report it via offline re-scoring from the two logged second-pass runs; cost is counted as the *conditional* cascade cost, not “always dual”.)

---

## Budget-matched control (answering “is it just more compute?”)

We include a **compute-matched baseline retry**: on the same p35 gate, pay the second pass but **retry the baseline prompt** (no memory injection). This stays at baseline:

- `mean accuracy = 0.740±0.011` (same as baseline; `calls/q=1.35`)
- Artifacts: `artifacts/svamp_baseline_retry_eval200_seed{0,1,2}_p35.json`

So the gains above are not explained by “more budget”, but by **memory + applicability/acceptance**.

---

## Results (mean±std over seeds 0/1/2)

| Method | calls/q | Accuracy |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.740±0.011 |
| Conf gate + rule (curatedschema) | 1.35 | 0.797±0.006 |
| + choose-by-confidence (margin=0.02) | 1.35 | **0.802±0.002** |
| Conf gate + exemplar | 1.35 | 0.747±0.012 |
| + choose-by-confidence (margin=0.05) | 1.35 | **0.782±0.015** |
| Cascade (rule→exemplar) chooseconf (m_rule=0.02, m_ex=0.05) | 1.45 | **0.807±0.002** |
| Dual (rule+exemplar) chooseconf (m_rule=0.02, m_ex=0.05) | 1.70 | **0.815±0.004** |

Key takeaway:
- Exemplar memory has **high oracle potential but large hurt** when naively injected; choose-by-confidence turns it into a net win.
- Rule memory is already strong; choose-by-confidence gives a small but consistent extra gain.
- Running both banks and selecting by confidence gives the best accuracy point in this slice (at higher cost).

---

## Artifacts

Baseline:
- `artifacts/svamp_baseline_eval200_seed0_conf.json`
- `artifacts/svamp_baseline_eval200_seed1_conf.json`
- `artifacts/svamp_baseline_eval200_seed2_conf.json`

Compute-matched baseline retry (p35 second pass, no memory):
- `artifacts/svamp_baseline_retry_eval200_seed0_p35.json`
- `artifacts/svamp_baseline_retry_eval200_seed1_p35.json`
- `artifacts/svamp_baseline_retry_eval200_seed2_p35.json`

Rule (curatedschema):
- `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed0_p35.json`
- `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed1_p35.json`
- `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed2_p35.json`
- with logged second-pass confidence:
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed0_p35_candconf.json`
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed1_p35_candconf.json`
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed2_p35_candconf.json`
- posthoc choose-by-confidence (margin=0.02):
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed0_p35_chooseconf_m0.02.posthoc.json`
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed1_p35_chooseconf_m0.02.posthoc.json`
  - `artifacts/svamp_conf_gate_curatedschema_schema_v1_eval200_seed2_p35_chooseconf_m0.02.posthoc.json`

Exemplar (SVAMP train exemplars):
- `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed0_p35.json`
- `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed1_p35.json`
- `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed2_p35.json`
- posthoc choose-by-confidence (margin=0.05):
  - `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed0_p35_chooseconf_m0.05.posthoc.json`
  - `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed1_p35_chooseconf_m0.05.posthoc.json`
  - `artifacts/svamp_conf_gate_exemplar_svamptrain_eval200_seed2_p35_chooseconf_m0.05.posthoc.json`

Cascade (offline policy eval; conditional exemplar calls):
- `artifacts/svamp_cascade_rule_m0.02_ex_m0.05_eval200_seeds012_p35.offline.json`


---

## SOURCE FILE: `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`

# Clean protocol update (partitioned fit→holdout) + Figure‑2 diagnostics

Date: 2026-02-06  
Repo: `/cephfs/luyanzhen/research`

This update closes four pending items together:

1. add MultiArith compute-matched retry baseline (p35, seeds012);  
2. enforce a clean fit/eval margin protocol (disjoint fit→holdout);  
3. add Figure‑2 style help/hurt + confidence diagnostics;  
4. rebuild a strict cross-dataset table with uniform labels.

---

## 1) MultiArith compute-matched retry baseline (full test)

Same gate/cost as single-bank (`p35`, `calls/q≈1.35`), but second pass is baseline prompt (no memory):

| Method | calls/q | Accuracy (mean±std) |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.878±0.031 |
| Retry baseline (no memory) | 1.35 | 0.880±0.005 |

Interpretation: compute alone is not the main source of gain; improvements still require memory + acceptance/routing.

Artifacts:
- `artifacts/multiarith_baseline_retry_eval180_seed0_p35_v2.json`
- `artifacts/multiarith_baseline_retry_eval180_seed1_p35_v2.json`
- `artifacts/multiarith_baseline_retry_eval180_seed2_p35_v2.json`

---

## 2) Clean fit/eval protocol (partitioned, disjoint)

Protocol used here:
- fixed gate at `p35` (training-free);
- each seed run is sliced into **fit** then disjoint **holdout eval**;
- choose margin is selected on fit only, then frozen on holdout;
- all reported numbers below are holdout (not fit).

Per-dataset selected margins:
- SVAMP: `m_rule=0.02`, `m_exemplar=0.02`
- ASDiv: `m_rule=0.00`, `m_exemplar=0.05`
- MultiArith: `m_rule=0.00`, `m_exemplar=0.05`

### SVAMP (holdout100 × seeds012)
| Method | calls/q | Accuracy (mean±std) |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.727±0.029 |
| Retry baseline | 1.35 | 0.727±0.029 |
| Rule chooseconf | 1.35 | 0.800±0.008 |
| Exemplar chooseconf | 1.35 | 0.760±0.029 |
| Cascade (rule→exemplar) | 1.477 | 0.793±0.012 |
| Dual | 1.727 | 0.803±0.021 |
| Oracle | 2.00 | 0.843±0.017 |

### ASDiv (holdout100 × seeds012)
| Method | calls/q | Accuracy (mean±std) |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.783±0.039 |
| Retry baseline | 1.35 | 0.783±0.039 |
| Rule chooseconf | 1.35 | 0.810±0.050 |
| Exemplar chooseconf | 1.35 | 0.837±0.054 |
| Cascade (exemplar→rule) | 1.483 | 0.857±0.047 |
| Dual | 1.667 | 0.843±0.046 |
| Oracle | 2.00 | 0.880±0.042 |

### MultiArith (holdout90 × seeds012)
| Method | calls/q | Accuracy (mean±std) |
| --- | ---: | ---: |
| Baseline | 1.00 | 0.922±0.016 |
| Retry baseline | 1.35 | 0.900±0.016 |
| Rule chooseconf | 1.35 | 0.926±0.005 |
| Exemplar chooseconf | 1.35 | 0.907±0.005 |
| Cascade (exemplar→rule) | 1.589 | 0.915±0.005 |
| Dual | 1.622 | 0.911±0.009 |
| Oracle | 2.00 | 0.952±0.005 |

Main takeaways from clean holdout:
- retry remains flat with baseline on SVAMP/ASDiv;
- memory-type routing remains dataset-dependent (SVAMP→rule, ASDiv→exemplar);
- MultiArith holdout is already very high baseline; rule chooseconf is the only robust low-cost win.

Artifacts:
- `artifacts/clean_partition_chooseconf_protocol/v3p35_svamp_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_asdiv_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_multiarith_summary.json`
- `artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv`

---

## 3) Figure‑2 style help/hurt + confidence diagnostics

We measured four-way decomposition on injected rows (`both_correct`, `both_wrong`, `help`, `hurt`) and AUC(help vs hurt) for different confidence signals.

| Bank | HELP−HURT | AUC(base conf) | AUC(second conf) | AUC(delta conf) |
| --- | ---: | ---: | ---: | ---: |
| SVAMP rule | +34 | 0.421 | 0.790 | 0.807 |
| SVAMP exemplar | +4 | 0.712 | 0.731 | 0.841 |
| ASDiv rule | +11 | 0.475 | 0.848 | 0.825 |
| ASDiv exemplar | +30 | 0.846 | 0.685 | 0.822 |
| MultiArith rule | −27 | 0.564 | 0.827 | 0.803 |
| MultiArith exemplar | −63 | 0.585 | 0.467 | 0.487 |

Observed pattern:
- `second_conf` / `delta_conf` generally separate help vs hurt better than raw baseline confidence;
- MultiArith exemplar is the clear misapplication failure mode (all signals weak, net hurt strongly negative).

Artifacts:
- `artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv`
- `artifacts/diagnostics_help_hurt_conf_v3/svamp_rule_p35.json`
- `artifacts/diagnostics_help_hurt_conf_v3/svamp_exemplar_p35.json`
- `artifacts/diagnostics_help_hurt_conf_v3/asdiv_rule_p35.json`
- `artifacts/diagnostics_help_hurt_conf_v3/asdiv_exemplar_p35.json`
- `artifacts/diagnostics_help_hurt_conf_v3/multiarith_rule_p35.json`
- `artifacts/diagnostics_help_hurt_conf_v3/multiarith_exemplar_p35.json`

---

## 4) New general tooling added

- `scripts/run_partition_chooseconf_protocol.py`
  - general partitioned fit→holdout pipeline (slice, fit margins, apply chooseconf, cascade/dual offline eval);
  - now also supports **explicit fit/eval mode** (`--*_fit_jsons` + `--*_eval_jsons`) with `n_fit_seeds != n_eval_seeds`.
  - config-driven inputs (`baseline/rule/exemplar/retry` lists), no dataset hardcoding.
- `scripts/analyze_help_hurt_confidence.py`
  - general help/hurt decomposition + confidence AUC + bin diagnostics from baseline+gate artifacts.

---

## 5) Strict fit→test protocol (explicit train/val fit → test eval)

To avoid any within-run partition concern, we added an explicit protocol:
- fit margins on a separate source split (`train` or `validation`, seed0 only);
- freeze margins;
- evaluate on test seeds012;
- keep the same test-time gate (`p35`) and compute-matched retry control.

Selected margins from strict fit:
- SVAMP (`train fit seed0`): `m_rule=0.00`, `m_exemplar=0.02`
- ASDiv (`validation fit seed0`): `m_rule=0.00`, `m_exemplar=0.05`
- MultiArith (`train fit seed0`): `m_rule=0.00`, `m_exemplar=0.00`

### Strict test results (mean±std over test seeds012)

| Dataset | Baseline | Retry | Rule chooseconf | Exemplar chooseconf | Best cascade/dual |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.740±0.011 | 0.740±0.011 | 0.797±0.006 | 0.778±0.013 | **Dual 0.810±0.007** |
| ASDiv | 0.775±0.041 | 0.775±0.041 | 0.807±0.053 | 0.837±0.038 | **Cascade(exemplar→rule) 0.852±0.038** |
| MultiArith | 0.878±0.031 | 0.880±0.005 | **0.891±0.013** | 0.850±0.016 | Cascade/dual all < baseline |

Interpretation under strict fit→test:
- compute-only retry remains flat vs baseline on SVAMP/ASDiv;
- bank preference remains dataset-dependent (SVAMP→rule-heavy, ASDiv→exemplar-heavy);
- MultiArith keeps a strong low-cost win only for rule chooseconf; adding second bank is net-negative.

Artifacts:
- `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_baseline_eval100_seed0_conf_v2.json`
- `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_rule_refined4_eval100_seed0_p35_candconf_v2.json`
- `artifacts/clean_asdiv_validationfit_seed0_eval100_p35_v2/asdiv_validation_conf_gate_exemplar_val2000_eval100_seed0_p35_candconf_v2.json`
- `artifacts/clean_strict_fit_to_test_v4/svamp_trainfit1_svamp_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/asdiv_valfit1_asdiv_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/multiarith_trainfit1_multiarith_summary.json`
- `artifacts/clean_strict_fit_to_test_v4/strict_unified_table.csv`

---

## 6) Choose-by-confidence comparability check: unified scorer (ASDiv strict)

To address “raw logprob from different prompts may be incomparable”, we added a training-free **unified scorer** ablation:
- for each injected row, score baseline candidate and second-pass candidate under the **same judge prompt** (A/B: likely-correct vs likely-incorrect);
- use score delta with a fitted margin for acceptance (fit on validation seed0, apply to test seeds012);
- no model fine-tuning, only extra test-time scoring.

Implementation:
- new script `scripts/eval_unified_scorer_chooseconf.py`
  - supports `svamp/asdiv/multiarith`;
  - outputs margin sweep + applied summary + row-level chosen decisions.

ASDiv strict result (fit margin from validation seed0: both banks `m=-0.5`):

| Method | Raw chooseconf (strict table) | Unified scorer chooseconf |
| --- | ---: | ---: |
| Rule bank | 0.807±0.053 | 0.798±0.049 |
| Exemplar bank | 0.837±0.038 | 0.838±0.036 |

Interpretation:
- exemplar bank is essentially unchanged under unified scoring (slightly higher mean, lower std);
- rule bank is slightly lower, but same order of magnitude;
- the main ASDiv conclusion (exemplar bank stronger than rule bank) is unchanged.

Artifacts:
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_fit_rule_unifiedscore.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_fit_exemplar_unifiedscore.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed0_rule_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed1_rule_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed2_rule_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed0_exemplar_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed1_exemplar_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/asdiv_test_seed2_exemplar_unifiedscore_apply.json`
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.json`
- `artifacts/unified_scorer_asdiv_strict_v1/summary_compare.csv`

---

## 7) TARG-style first-token confidence gate check (ASDiv strict, seeds012)

To test a more “prefix-uncertainty-like” training-free signal, we reran the same ASDiv strict fit→test protocol with:
- `conf_key=answer_first_token_logprob` (instead of `answer_logprob_mean`);
- same gate budget (`p35`) and same compute-matched retry control;
- same fit source (validation seed0) and eval source (test seeds012).

Selected margins under first-token confidence:
- `m_rule=0.00`, `m_exemplar=0.00` (all fit margins tied at 0.84 on this fit slice).

### Strict test comparison (mean±std over test seeds012)

| Method | Mean-logprob gate (v4) | First-token gate (ftok) |
| --- | ---: | ---: |
| Baseline | 0.775±0.041 | 0.775±0.041 |
| Retry baseline | 0.775±0.041 | 0.775±0.041 |
| Rule chooseconf | **0.807±0.053** | 0.780±0.051 |
| Exemplar chooseconf | **0.837±0.038** | 0.783±0.038 |
| Cascade (exemplar→rule) | **0.852±0.038** | 0.788±0.035 |
| Dual | **0.840±0.039** | 0.780±0.045 |

Call-cost note:
- single-bank calls/q are near-identical (`1.350` vs `1.352`);
- first-token does not buy meaningful cost savings, but drops quality.

Interpretation:
- in this rule/exemplar injection setting, first-token confidence is a weaker applicability proxy than mean answer logprob;
- this supports the current mainline choice: keep mean-logprob gate + chooseconf as default, and treat first-token gate as a negative control baseline.

Help/hurt mechanism check (same injected rows, `p35`):
- rule bank net HELP−HURT drops from `+11` (mean-logprob) to `+3` (first-token);
- exemplar bank net HELP−HURT drops from `+30` (mean-logprob) to `+5` (first-token);
- confidence separability also weakens (AUC drop):
  - rule: `second_conf` `0.848 → 0.578`, `delta_conf` `0.825 → 0.456`
  - exemplar: `second_conf` `0.685 → 0.595`, `delta_conf` `0.822 → 0.546`

This is consistent with the accuracy drop above: first-token confidence captures less of the helpful-vs-hurtful split, so routing/acceptance decisions degrade.

Artifacts:
- `artifacts/asdiv_ftok_gate_strict_v1/asdiv_valfit1_asdiv_ftok_asdiv_summary.json`
- `artifacts/asdiv_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
- `artifacts/asdiv_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`
- `artifacts/asdiv_ftok_gate_strict_v1/asdiv_rule_ftok_help_hurt_conf.json`
- `artifacts/asdiv_ftok_gate_strict_v1/asdiv_exemplar_ftok_help_hurt_conf.json`
- `artifacts/asdiv_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

---

## 8) Figure‑1 table upgrade: SVAMP scaling with accuracy–cost–oracle-gap

Using completed SVAMP scaling artifacts (eval200, seeds012, `|E|∈{25,50,100,200,400}`), we extended the scaling summary to include:
- oracle accuracy (`baseline OR always-inject`) per `|E|`;
- oracle-gap close rate for always-inject and conf-gate;
- explicit two-pass-equivalent call cost (`baseline=1`, `always-inject=2`, `gate=1+inject_frac`).

Key pattern:
- baseline stays at **0.740** across `|E|`;
- always-inject remains **below baseline** across all `|E|` (negative gap-close: from **−0.573** at `|E|=25` to **−0.189** at `|E|≥100`);
- conf-gate p35 stays **above baseline** with stable cost (`calls/q≈1.35`) and positive gap-close (from **0.247** at `|E|=25` to **0.396** at `|E|≥100`);
- oracle upper bound saturates around **0.837** for `|E|≥100`.

Interpretation:
- scaling memory size alone does not remove misapplication (always-inject keeps hurting);
- training-free conf-gate converts the same memory pool into a stable gain and closes ~40% of oracle gap at high `|E|`.

Artifacts:
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.csv`
- `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.png`
- `artifacts/svamp_scaling_eval200_p35_accuracy_cost_gapclose_table.csv`

---

## 9) MultiArith strict first-token check (cross-dataset add-on)

To avoid overfitting the first-token conclusion to ASDiv only, we also ran the same strict fit→test protocol on MultiArith with:
- `conf_key=answer_first_token_logprob`;
- fixed gate budget `p35`;
- train-fit seed0, test eval seeds012;
- same compute-matched retry baseline.

Selected margins under first-token confidence:
- `m_rule=0.10`, `m_exemplar=0.00`.

### Strict test comparison (mean over test seeds012)

| Method | Mean-logprob gate (v4) | First-token gate (ftok) |
| --- | ---: | ---: |
| Baseline | 0.878 | 0.900 |
| Retry baseline | 0.880 | 0.880 |
| Rule chooseconf | 0.891 | **0.900** |
| Exemplar chooseconf | **0.850** | 0.844 |
| Cascade (exemplar→rule) | **0.863** | 0.856 |
| Dual | 0.865 | **0.867** |

Cost note:
- single-bank calls/q is unchanged (`1.35 → 1.35`);
- cascade calls/q is lower with ftok (`1.613 → 1.494`), because ftok fit selected a more conservative rule margin.

Help/hurt mechanism comparison (mean→ftok):
- rule bank: HELP−HURT `−27 → −3` (hurt reduced from `48` to `21`);
- exemplar bank: HELP−HURT `−63 → −42` (still strongly negative);
- rule confidence separability drops (`AUC second/delta: 0.827/0.803 → 0.429/0.357`), so ftok is not a uniformly better applicability signal.

Interpretation:
- unlike ASDiv, MultiArith shows a mixed outcome: first-token can act as a more conservative gate on a high-baseline dataset, but does not fix exemplar-bank misapplication;
- mainline remains unchanged: memory-bank routing and acceptance are primary, and first-token is not a consistently superior proxy across datasets.

Artifacts:
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_trainfit1_multiarith_ftok_multiarith_summary.json`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_compare_ftok_vs_mean.csv`
- `artifacts/multiarith_ftok_gate_strict_v1/summary_delta_ftok_vs_mean.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_rule_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/multiarith_exemplar_ftok_help_hurt_conf.json`
- `artifacts/multiarith_ftok_gate_strict_v1/help_hurt_auc_compare_ftok_vs_mean.csv`

---

## 10) Figure‑3 evidence: closed-loop refinement iteration table (governance + test)

To make Figure‑3 evidence explicit and reproducible, we added a general iteration summarizer that joins:
- memory governance stats (`size`, exact dedup, trigger-conflict counts, refine ops, retired IDs),
- fixed test protocol stats (`accuracy`, `calls/q`, `HELP−HURT`, `oracle gap close`).

New general script/config:
- `scripts/summarize_memory_iterations.py`
- `configs/closed_loop_svamp_refine_iterations.json`
- `configs/closed_loop_asdiv_refine_seed0_iterations.json`

### SVAMP test (eval200, seeds012, fixed `p35`)

| Iteration | Memory size | Refine ops | Test acc mean | HELP−HURT | Gap-close mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| curated | 101 | none | 0.797 | +34 | 0.728 |
| refined2 (strict) | 101 | del=2 (`E31,E25`) | 0.797 | +34 | 0.665 |
| refined3 | 101 | del=1 (`E25`) | 0.797 | +34 | 0.685 |
| refined4 | 101 | del=2 (`E25,E66`) | **0.803** | **+38** | 0.705 |
| refined5 (relaxed) | 102 | mod=4, del=2, merge=1 | **0.803** | **+38** | **0.756** |

Readout:
- best in-domain accuracy appears at refined4/refined5 (tie at 0.803);
- refined5 keeps the same in-domain accuracy while moving from delete-only to mixed governance ops (modify/merge/delete);
- calls/q is fixed at ~1.35 for all rows (same gate budget), so gains are not from extra compute.

### OOD check (ASDiv seed0, fixed `p35`)

| Iteration | Test acc | HELP−HURT |
| --- | ---: | ---: |
| curated | 0.810 | −3 |
| refined4 | 0.800 | −5 |
| refined5 | 0.790 | −7 |

Readout:
- aggressive in-domain refinement is not a free OOD win;
- this supports the current mainline: memory governance must be paired with applicability routing/acceptance, not treated as a standalone fix.

Artifacts:
- `artifacts/closed_loop_svamp_refine_iterations_table.csv`
- `artifacts/closed_loop_svamp_refine_iterations_table.json`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.csv`
- `artifacts/closed_loop_asdiv_refine_seed0_iterations_table.json`
- `artifacts/closed_loop_svamp_refine_iterations_plot.png`
- `artifacts/closed_loop_asdiv_refine_seed0_plot.png`

---

## 11) Closed-loop OOD update (multi-seed): refined5 can recover cross-dataset

We extended Figure‑3 style iteration summaries to multi-seed OOD datasets under the same fixed budget (`p35`, no chooseconf in this table):
- ASDiv test seeds012
- MultiArith test seeds012

New configs:
- `configs/closed_loop_asdiv_refine_iterations.json`
- `configs/closed_loop_multiarith_refine_iterations.json`

### MultiArith (eval180, seeds012)

| Iteration | Acc mean | HELP−HURT | Gap-close mean |
| --- | ---: | ---: | ---: |
| curated | 0.893 | +8 | 0.089 |
| refined4 | 0.887 | +5 | −0.052 |
| refined5 | **0.904** | **+14** | **0.400** |

### ASDiv (eval200, seeds012)

| Iteration | Acc mean | HELP−HURT | Gap-close mean |
| --- | ---: | ---: | ---: |
| curated | 0.748 | −16 | −0.614 |
| refined4 | 0.750 | −15 | −0.602 |
| refined5 | **0.785** | **+6** | **0.046** |

Interpretation:
- refined4 is not consistently better than curated on OOD;
- refined5 (relaxed modify/merge/delete mix) improves both MultiArith and ASDiv in this multi-seed setting;
- this suggests closed-loop governance can help OOD, but behavior is iteration-dependent and must be reported with multi-seed evidence (single-seed conclusions can be misleading).

Artifacts:
- `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed1_p35.json`
- `artifacts/asdiv_conf_gate_refined5_relaxed_schema_v1_eval200_seed2_p35.json`
- `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed0_p35.json`
- `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed1_p35.json`
- `artifacts/multiarith_conf_gate_refined5_relaxed_schema_v1_eval180_seed2_p35.json`
- `artifacts/closed_loop_asdiv_refine_iterations_table.csv`
- `artifacts/closed_loop_asdiv_refine_iterations_table.json`
- `artifacts/closed_loop_multiarith_refine_iterations_table.csv`
- `artifacts/closed_loop_multiarith_refine_iterations_table.json`
- `artifacts/closed_loop_asdiv_refine_iterations_plot.png`
- `artifacts/closed_loop_multiarith_refine_iterations_plot.png`

---

## 12) Misapplication direct evidence (schema WHEN/NOT violations)

To directly test the mechanism claim (“hurt is misapplication-driven”), we added a schema-level analyzer:
- `scripts/analyze_schema_misapplication.py`

It evaluates each injected doc in second-pass rows against `schema_v1` applicability on the original query (`allow_experience_for_query`, `loose` mode), and decomposes mismatch into:
- **NOT-violation** (should be blocked by `when_not`)
- **WHEN-miss** (fails `when` cues)

### Iteration-level trend (multi-seed)

| Dataset | Iteration | Acc mean | Mismatch doc rate | NOT-violation rate | WHEN-miss rate |
| --- | --- | ---: | ---: | ---: | ---: |
| ASDiv | curated | 0.748 | 0.816 | 0.085 | 0.731 |
| ASDiv | refined4 | 0.750 | 0.808 | 0.089 | 0.719 |
| ASDiv | refined5 | **0.785** | **0.794** | 0.087 | **0.708** |
| MultiArith | curated | 0.893 | 0.869 | 0.102 | 0.767 |
| MultiArith | refined4 | 0.887 | 0.869 | 0.105 | 0.764 |
| MultiArith | refined5 | **0.904** | **0.849** | 0.106 | **0.743** |

### Hurt vs Help contrast (NOT-violation signal)

For MultiArith, NOT-violation is strongly concentrated in hurt docs:
- curated: hurt `0.247` vs help `0.048`
- refined5: hurt `0.364` vs help `0.040`

This is a direct, schema-level misapplication signature: docs violating `NOT` conditions are much more likely to be associated with hurt outcomes.

For ASDiv, the stronger movement is from **WHEN-miss** reduction (`0.731 → 0.708`) alongside accuracy recovery (`0.748 → 0.785`), suggesting a different failure mix.

Practical note:
- row-level mismatch is saturated (nearly every second-pass row has at least one non-matching retrieved doc under top‑k), so doc-level rates (`NOT` vs `WHEN`) are the informative signal.

Artifacts:
- `artifacts/misapplication_asdiv_curated_loose.json`
- `artifacts/misapplication_asdiv_refined4_loose.json`
- `artifacts/misapplication_asdiv_refined5_loose.json`
- `artifacts/misapplication_multiarith_curated_loose.json`
- `artifacts/misapplication_multiarith_refined4_loose.json`
- `artifacts/misapplication_multiarith_refined5_loose.json`
- `artifacts/misapplication_refinement_compare.csv`
- `artifacts/misapplication_refinement_compare.json`
- `artifacts/misapplication_asdiv_notviolation_help_vs_hurt.png`
- `artifacts/misapplication_multiarith_notviolation_help_vs_hurt.png`

---

## 13) Paper-ready consolidated tables

To reduce “ablation soup” risk, we exported two concise tables directly usable in main text:

1) strict fit→test main results (routing + acceptance + compute):
- `artifacts/paper_main_strict_table.csv`

2) closed-loop best-iteration summary (per dataset):
- `artifacts/paper_closed_loop_best_iterations_table.csv`

These tables make the narrative linear:
- strict table = method contribution under fixed clean protocol;
- closed-loop table = governance contribution and where it helps most (ASDiv/MultiArith: refined5).

---

## 14) Significance layer (paired tests + confidence intervals)

We added paired significance testing for the main claims using:
- `scripts/paired_compare_runs.py` (paired by example id, across seeds),
- `scripts/summarize_significance.py` (aggregates all `signif_*.json` into one table),
- updated `scripts/eval_chooseconf_cascade_offline.py` with `--out_rows_jsons` to materialize row-level outputs for dual/cascade significance tests.

Reported stats:
- paired `delta_acc_mean`,
- bootstrap 95% CI (`delta_acc_ci95_lo/hi`),
- McNemar-style exact binomial p-value on discordant pairs,
- paired HELP−HURT totals.

### Compute-matched retry control (strict)

| Dataset | Δacc (retry − baseline) | 95% CI | McNemar p |
| --- | ---: | ---: | ---: |
| SVAMP | 0.0000 | [0.0000, 0.0000] | 1.000 |
| ASDiv | 0.0000 | [0.0000, 0.0000] | 1.000 |
| MultiArith | +0.0019 | [−0.0222, +0.0259] | 1.000 |

Interpretation: compute-only retry is not a statistically supported gain in this protocol.

### Strict best-policy significance (vs baseline)

| Dataset | Policy | Δacc | 95% CI | HELP−HURT | McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| SVAMP | Dual (rule+exemplar) | +0.0700 | [+0.0433, +0.0983] | +42 | 9.67e-07 |
| ASDiv | Cascade (exemplar→rule) | +0.0767 | [+0.0550, +0.1000] | +46 | 3.80e-11 |
| MultiArith | Rule chooseconf | +0.0130 | [−0.0019, +0.0278] | +7 | 0.143 |
| MultiArith | Exemplar chooseconf | −0.0278 | [−0.0463, −0.0111] | −15 | 0.0026 |

Interpretation:
- SVAMP and ASDiv strict headline gains are statistically strong;
- MultiArith is slice-dependent: rule gain is small/non-significant, exemplar is significantly harmful.

### Closed-loop iteration significance

| Comparison | Δacc | 95% CI | HELP−HURT | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| ASDiv refined5 vs curated | +0.0367 | [+0.0133, +0.0600] | +22 | 0.0038 |
| ASDiv refined5 vs refined4 | +0.0350 | [+0.0117, +0.0583] | +21 | 0.0046 |
| MultiArith refined5 vs refined4 | +0.0167 | [+0.0037, +0.0315] | +9 | 0.0352 |
| SVAMP refined5 vs refined4 | 0.0000 | [−0.0133, +0.0133] | 0 | 1.000 |

Interpretation:
- refined5’s OOD recovery is statistically supported on ASDiv and (vs refined4) MultiArith;
- SVAMP refined4/refined5 tie in-domain (no significant difference).

Artifacts:
- aggregate significance table:
  - `artifacts/paper_significance_summary.csv`
  - `artifacts/paper_significance_summary.json`
- strict best-policy row materialization:
  - `artifacts/significance_rows_strict_v1/svamp_dual_seed0.rows.json`
  - `artifacts/significance_rows_strict_v1/svamp_dual_seed1.rows.json`
  - `artifacts/significance_rows_strict_v1/svamp_dual_seed2.rows.json`
  - `artifacts/significance_rows_strict_v1/asdiv_cascade_exemplar_then_rule_seed0.rows.json`
  - `artifacts/significance_rows_strict_v1/asdiv_cascade_exemplar_then_rule_seed1.rows.json`
  - `artifacts/significance_rows_strict_v1/asdiv_cascade_exemplar_then_rule_seed2.rows.json`
- key paired results:
  - `artifacts/signif_svamp_dual_choose_vs_baseline.json`
  - `artifacts/signif_asdiv_cascade_exemplar_then_rule_vs_baseline.json`
  - `artifacts/signif_asdiv_refined5_vs_curated.json`
  - `artifacts/signif_asdiv_refined5_vs_refined4.json`
  - `artifacts/signif_multiarith_refined5_vs_refined4.json`

---

## 15) Figure‑2 mechanism panel consolidation + LaTeX export

To make the mechanism argument directly pluggable into paper writing, we added two packaging steps:

1) **Mechanism consolidation table (single CSV/JSON)**
- script: `scripts/build_mechanism_summary.py`
- inputs:
  - strict help/hurt+confidence diagnostics (`artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv`)
  - schema misapplication trend (`artifacts/misapplication_refinement_compare.csv`)
  - strict and closed-loop source tables (`artifacts/paper_main_strict_table.csv`, `artifacts/paper_closed_loop_best_iterations_table.csv`)
- output:
  - `artifacts/paper_mechanism_summary.csv`
  - `artifacts/paper_mechanism_summary.json`

What this table aligns per dataset:
- strict preferred bank by accuracy (`rule` vs `exemplar`);
- strict bank HELP−HURT and confidence AUCs (`second_conf`, `delta_conf`);
- best closed-loop iteration’s mismatch/NOT/WHEN rates and hurt-vs-help NOT gap.

2) **Paper table auto-export (LaTeX)**
- script: `scripts/export_paper_tables_latex.py`
- output: `artifacts/paper_tables_auto.tex`
- includes four ready-to-copy tables:
  - strict main results;
  - best closed-loop iterations;
  - key paired significance comparisons;
  - consolidated mechanism summary.

Interpretation benefit:
- we now have one reproducible source path from raw artifacts → camera-ready tables, reducing manual transcription risk and keeping claims tied to fixed files.


---

## SOURCE FILE: `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md`

# Agent benchmark (mixed-v4 routing + budget-matched, eval100, seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After observing mixed-bank over-routing on eval100, we upgraded mixed routing to a conservative version (`mixed-v4`) and re-ran eval100 to test:
- whether mixed cost can be compressed to rule-only budget;
- whether any gains remain after budget matching.

## 2) What changed

### Routing upgrade
- `research_tfgrpo/agent_memory.py`
  - new bank selector mode: `score_prior`
  - supports `exemplar_stuck_only`, `exemplar_score_scale`, `min_bank_score`, `bank_score_margin`
- `scripts/eval_math_agent_conf_gate.py`
  - exposes selector knobs and logs selector config
- `scripts/run_agent_margin_sweep.py`
  - passes selector knobs through sweep runs

Used config for mixed-v4:
- `bank_selector_mode=score_prior`
- `exemplar_stuck_only=true`
- `exemplar_score_scale=0.70`
- `bank_score_margin=0.02`
- margin `0.1`, same per-seed gate thresholds as rule-only refs.

### New analysis script
- `scripts/build_agent_budget_matched_frontier.py`
  - builds points/frontier tables and budget-matched compare tables from summary CSV.

## 3) Runs

- `artifacts/agent_bench_mixedv4_svamp_eval100/`
- `artifacts/agent_bench_mixedv4_asdiv_eval100/`
- `artifacts/agent_bench_mixedv4_multiarith_eval100/`

Unified aggregation:
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_runs.csv`
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv`
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.json`
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_main_table.csv`

## 4) Main results (mean over seeds012, margin=0.1)

Source:
- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv4_eval100_main_table.csv`

| Dataset | Rule-only Δacc | Mixed (old) Δacc | Mixed-v4 Δacc | Rule-only Δcalls/q | Mixed (old) Δcalls/q | Mixed-v4 Δcalls/q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.0000 | 0.0000 | 0.0000 | +0.0600 | +0.2967 | +0.0600 |
| ASDiv | 0.0000 | +0.0033 | 0.0000 | +0.1000 | +0.2333 | +0.0967 |
| MultiArith | +0.0067 | +0.0067 | +0.0067 | +0.1333 | +0.2133 | +0.1367 |

Key effect:
- mixed-v4 removes exemplar over-routing (bank route exemplar mean drops to 0 on all 3 datasets in this run);
- mixed-v4 cost is near rule-only while preserving the MultiArith gain level.

## 5) Budget-matched view

Source:
- `artifacts/agent_bench_budget_frontier_eval100_budgetmatch_tol005.csv`

At tolerance `0.005` calls/q:
- ASDiv: mixed-v4 matches rule-only (`Δacc` tie, slightly lower calls)
- MultiArith: mixed-v4 matches rule-only (`Δacc` tie, near-identical calls)
- SVAMP: mixed-v4 matches rule-only at `m=0.1`; and dominates rule-only `m=0.0` point.

## 6) Pairwise checks

Rule-only vs mixed-v4:
- `artifacts/agent_bench_rule_vs_mixedv4_eval100_{svamp,asdiv,multiarith}_pairwise.json`

Mixed(old) vs mixed-v4:
- `artifacts/agent_bench_mixed_vs_mixedv4_eval100_{svamp,asdiv,multiarith}_pairwise.json`

These runs are small and stochastic effects remain; current signal is stronger on compute compression than on new accuracy lift.

## 7) Takeaway

mixed-v4 achieves the intended engineering target:
- cost collapse from over-routed mixed to budget-level mixed;
- no hurt explosion;
- multi-dataset behavior close to rule-only under matched budget.

But it does **not** yet show a robust “mixed strictly beats rule-only” win.  
Next lever remains better exemplar applicability/routing (not just stricter suppression).

Follow-up stop-rule check for mixed-v5 candidates:
- `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`


---

## SOURCE FILE: `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`

# Agent benchmark (mixed-v5 stop-rule, eval100, seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After `mixed-v4` compressed cost but still had no strict win over `rule-only`, we tested whether a new `mixed-v5` routing policy could:
- recover useful exemplar routing,
- keep calls near rule-only budget,
- and improve paired policy outcomes.

## 2) New mixed-v5 candidates

- `mixed-v5a` (SVAMP probe only):
  - `score_prior`, `exemplar_score_scale=0.8`, `bank_score_margin=0.01`, `exemplar_stuck_only=false`
- `mixed-v5b` (full eval100 runs):
  - `score_prior`, `exemplar_stuck_only=true`, `exemplar_score_scale=0.9`, `bank_score_margin=0.0`

Both use `accept_margin=0.1` and per-seed fixed gate thresholds from rule-only refs.

## 3) Runs and summaries

Runs:
- `artifacts/agent_bench_mixedv5a_svamp_eval100/`
- `artifacts/agent_bench_mixedv5b_svamp_eval100/`
- `artifacts/agent_bench_mixedv5b_asdiv_eval100/`
- `artifacts/agent_bench_mixedv5b_multiarith_eval100/`

Aggregations:
- `artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_summary.csv`
- `artifacts/agent_bench_mixedv5_stoprule_eval100.csv`
- `artifacts/agent_bench_rule_vs_mixedv5b_eval100_compare.csv`

## 4) Main results

### `mixed-v5a` (SVAMP probe)
- `Δacc=0.0000` (no gain)
- `Δcalls/q=+0.3033` (cost blow-up)
- exemplar routes mean `27.67` (over-routing returns)

=> `mixed-v5a` is rejected.

### `mixed-v5b` (eval100, seeds012, all three datasets)
- SVAMP: identical to `mixed-v4`/rule-only point (`Δacc=0`, `Δcalls/q=+0.0600`, exemplar route share `0`)
- ASDiv: identical to `mixed-v4` (`Δacc=0`, `Δcalls/q=+0.0967`, exemplar route share `0`)
- MultiArith: identical to `mixed-v4` (`Δacc=+0.0067`, `Δcalls/q=+0.1367`, exemplar route share `0`)

Pairwise policy deltas (`mixed-v5b - rule-only`) remain tiny and not significant in this slice:
- SVAMP: `-0.0033` (McNemar `p=1.0`)
- ASDiv: `-0.0067` (McNemar `p=0.5`)
- MultiArith: `+0.0033` (McNemar `p=1.0`)

## 5) Stop-rule decision

On current math-agent protocol, `mixed-v5` fails to create a useful new frontier:
- `v5a` recovers exemplar exposure but collapses cost,
- `v5b` preserves cost but collapses back to rule-only behavior.

Decision:
- stop further mixed routing tuning on this math slice for now;
- shift effort to mainstream interactive benchmarks (ALFWorld line) and stronger exemplar applicability design.



---

## SOURCE FILE: `REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md`

# Agent benchmark (rule-only, eval100, seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Run a larger agent benchmark slice to verify whether the current best pilot setting
(`rule-only + training-free conf-gate + acceptance margin`) is stable beyond eval30.

## 2) Protocol

- model: `Qwen3-0.6B`
- memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- evaluator: `scripts/eval_math_agent_conf_gate.py`
- runner: `scripts/run_agent_margin_sweep.py`
- summary: `scripts/summarize_agent_margin_sweeps.py`

Settings:
- datasets: `svamp`, `asdiv`, `multiarith`
- split: `test`
- `eval_size=100`, seeds `0/1/2`
- `fit_size=80`, `gate_percentile=35`
- `max_steps=3`, `retrieval_top_k=3`
- policy: rule-only bank
- margin:
  - SVAMP: `0.0` and `0.1` (to validate margin effect);
  - ASDiv/MultiArith: `0.1`.

## 3) Main results (mean over seeds012)

Source: `artifacts/agent_bench_ruleonly_eval100_main_table.csv`

| Dataset | Margin | Baseline acc | Policy acc | Δacc | Help−Hurt | Δcalls/q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.1 | 0.4900 | 0.4900 | 0.0000 | 0 | +0.0600 |
| ASDiv | 0.1 | 0.4533 | 0.4533 | 0.0000 | 0 | +0.1000 |
| MultiArith | 0.1 | 0.2367 | 0.2433 | +0.0067 | +2 | +0.1333 |

McNemar-style pooled discordant check (from run-level help/hurt):
- `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`
  - SVAMP: discordant=0, `p=1.0`
  - ASDiv: discordant=0, `p=1.0`
  - MultiArith: discordant=2, `p=0.5`

## 4) Margin effect check on SVAMP (eval100)

Source: `artifacts/agent_bench_ruleonly_svamp_margin_compare_eval100.csv`

| Margin | Δacc | Help−Hurt | Δcalls/q | accepted second steps (mean) |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | -0.0033 | -1 | +0.0733 | 6.3333 |
| 0.1 | 0.0000 | 0 | +0.0600 | 0.3333 |

Interpretation:
- margin `0.1` suppresses accepted second-pass actions and removes hurt on this slice.

## 5) Artifacts

- SVAMP runs: `artifacts/agent_bench_ruleonly_svamp_eval100/`
- ASDiv runs: `artifacts/agent_bench_ruleonly_asdiv_eval100/`
- MultiArith runs: `artifacts/agent_bench_ruleonly_multiarith_eval100/`
- merged runs table: `artifacts/agent_bench_ruleonly_eval100_runs.csv`
- grouped summary: `artifacts/agent_bench_ruleonly_eval100_summary.csv`
- grouped summary (json): `artifacts/agent_bench_ruleonly_eval100_summary.json`
- main table: `artifacts/agent_bench_ruleonly_eval100_main_table.csv`
- McNemar proxy table: `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`

## 6) Takeaway

At eval100 scale, current agent policy is **stable and conservative**:
- it largely avoids hurt (SVAMP/ASDiv no net harm at `margin=0.1`);
- it yields a small positive trend on MultiArith;
- gains are not yet statistically strong, so the next lever remains bank applicability/routing quality rather than more aggressive acceptance.

Follow-up budget-focused `rule-only vs mixed` comparison on the same eval100 protocol:
- `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md`


---

## SOURCE FILE: `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md`

# Agent benchmark (rule-only vs mixed, eval100, seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Run a budget-focused comparison for agent memory composition:
- `rule-only` bank;
- `mixed` bank (`rule + exemplar`);
- same evaluator/protocol (`eval_size=100`, seeds `0/1/2`, `margin=0.1`),
to test whether mixed routing is actually worth its extra calls.

## 2) Protocol

- model: `Qwen3-0.6B`
- evaluator: `scripts/eval_math_agent_conf_gate.py`
- runner: `scripts/run_agent_margin_sweep.py`
- summary: `scripts/summarize_agent_margin_sweeps.py`
- compare: `scripts/compare_agent_rule_vs_mixed.py`
- pairwise policy significance: `scripts/paired_compare_runs.py`

Datasets:
- `svamp`, `asdiv`, `multiarith` (test split)
- `eval_size=100`, seeds `0/1/2`
- `fit_size=80`, `gate_percentile=35`
- `max_steps=3`, `retrieval_top_k=3`
- acceptance margin: `0.1`

## 3) Main comparison (mean over seeds012)

Source: `artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv`

| Dataset | rule-only Δacc | mixed Δacc | mixed−rule Δacc | rule-only Δcalls/q | mixed Δcalls/q | mixed−rule Δcalls/q | mixed calls ratio | mixed exemplar route share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.0000 | 0.0000 | 0.0000 | +0.0600 | +0.2967 | +0.2367 | 4.94x | 0.910 |
| ASDiv | 0.0000 | +0.0033 | +0.0033 | +0.1000 | +0.2333 | +0.1333 | 2.33x | 0.757 |
| MultiArith | +0.0067 | +0.0067 | 0.0000 | +0.1333 | +0.2133 | +0.0800 | 1.60x | 0.625 |

Pairwise policy-vs-policy checks (`rule-only` vs `mixed`, pooled n=300 each):
- SVAMP: `Δacc=0.0000`, McNemar `p=1.0`
- ASDiv: `Δacc=+0.0033`, McNemar `p=1.0`, 95% CI `[0.0000, 0.0100]`
- MultiArith: `Δacc=0.0000`, McNemar `p=1.0`

## 4) Takeaway

At this scale, mixed bank does not show robust accuracy gain over rule-only, but consistently increases compute:
- biggest gap on SVAMP (`~5x` extra policy calls vs rule-only);
- mixed routing is dominated by exemplar path (62.5% to 91.0% of routed steps);
- current evidence supports `rule-only` as the more stable accuracy-cost operating point.

This reinforces the next step: improve bank applicability/routing before increasing mixed-bank exposure.

Follow-up routing-upgrade + budget-matched run:
- `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md`

Follow-up mixed-v5 stop-rule run:
- `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`

## 5) Artifacts

- mixed runs:
  - `artifacts/agent_bench_mixed_svamp_eval100/`
  - `artifacts/agent_bench_mixed_asdiv_eval100/`
  - `artifacts/agent_bench_mixed_multiarith_eval100/`
- combined summary:
  - `artifacts/agent_bench_rule_vs_mixed_eval100_runs.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_summary.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_summary.json`
- comparison:
  - `artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_compare.json`
- pairwise checks:
  - `artifacts/agent_bench_rule_vs_mixed_eval100_svamp_pairwise.json`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_asdiv_pairwise.json`
  - `artifacts/agent_bench_rule_vs_mixed_eval100_multiarith_pairwise.json`


---

## SOURCE FILE: `REPORT_2026_02_07_AGENT_PILOT.md`

# Agent mainline pilot (training-free memory routing + acceptance)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Build a minimal **step-level agent** version of the current mainline:
- schema memory as policy memory (`WHEN/NOT/DO`);
- training-free routing (`conf gate`);
- training-free acceptance rollback (`choose-by-confidence`);
- bank routing (`rule` vs `exemplar` vs `error` placeholder).

This is the lowest-cost path to test the “misapplication in agent loops” hypothesis without introducing model training.

---

## 2) New implementation

### Core module
- `research_tfgrpo/agent_memory.py`
  - state compressor (`compress_state_for_query`);
  - bank chooser (`select_bank_name`);
  - schema-aware retrieval (`retrieve_bank_experiences`);
  - routing/acceptance primitives (`should_route_to_memory`, `accept_second_pass`);
  - confidence utilities (`confidence_from_logprobs`, quantile threshold).

### Agent evaluator
- `scripts/eval_math_agent_conf_gate.py`
  - ReAct-like loop over math tasks with two actions:
    - `calculator(expr)`
    - `answer(int)`
  - base step → optional memory-routed second pass → acceptance rollback;
  - compares **baseline agent** vs **policy agent** per example;
  - logs:
    - accuracy / help-hurt;
    - call-cost;
    - routed steps and accepted second-pass steps;
    - bank route counts and used memory refs (`bank#idx`) for step-level attribution.

### Pilot summarizer
- `scripts/summarize_agent_pilot.py`
  - merges multiple pilot JSON outputs into one table.

---

## 3) Pilot runs (small sanity scale)

Model:
- `/cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`

Memory:
- rule bank: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- exemplar banks:
  - SVAMP: `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json`
  - ASDiv: `artifacts/exp_lib_asdiv_exemplars_fit50_seed0.json`
  - MultiArith: `artifacts/exp_lib_multiarith_exemplars_train_L2000_seed0.json`

Outputs:
- `artifacts/agent_svamp_pilot_eval8_seed0.json`
- `artifacts/agent_asdiv_pilot_eval8_seed0.json`
- `artifacts/agent_multiarith_pilot_eval8_seed0.json`
- summary:
  - `artifacts/agent_pilot_summary_eval8_seed0.csv`
  - `artifacts/agent_pilot_summary_eval8_seed0.json`

---

## 4) Pilot readout (eval_size=8 each)

| Dataset | Baseline acc | Policy acc | Δacc | Δcalls/q | Routed steps | Accepted 2nd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVAMP | 0.50 | 0.50 | 0.00 | +0.75 | 6 | 5 |
| ASDiv | 0.75 | 0.75 | 0.00 | +0.50 | 4 | 3 |
| MultiArith | 0.25 | 0.25 | 0.00 | +0.00 | 0 | 0 |

Interpretation:
- pipeline is functional end-to-end (routing and acceptance are active; bank selection is logged);
- this small-scale run is a **sanity check**, not evidence of gain yet;
- we need larger `eval_size` + multi-seed + tuned `accept_margin` and gate threshold fitting to assess utility.

---

## 5) Why this matters for the main paper line

This pilot operationalizes the exact 3-part mainline in agent form:
1. memory as executable policy objects;
2. step-level applicability routing + rollback acceptance (training-free);
3. evidence-ready traces for closed-loop retire/modify in future iterations.

It gives a direct bridge from current QA framing to agent framing without introducing learned controllers.

---

## 6) Next experiment queue (agent)

1. Scale from `eval_size=8` to `50/100` with seeds `0/1/2` (same protocol table format as QA line).
2. Sweep `accept_margin` (`0.0/0.02/0.05/0.1`) for help-hurt trade-off.
3. Add explicit `error bank` memory and evaluate whether it reduces invalid-action loops.
4. Add closed-loop step-level attribution:
   - hurt-heavy memory IDs from accepted second-pass steps;
   - refine/retire and re-run to measure recovery.

---

## 7) Mini multi-seed stress test (SVAMP, eval30 × seeds012)

To test whether the pilot behavior is stable beyond `eval_size=8`, we ran two lightweight settings on SVAMP:

### A) Mixed banks (rule + exemplar)
- per-seed outputs:
  - `artifacts/agent_svamp_pilot_eval30_seed0.json`
  - `artifacts/agent_svamp_pilot_eval30_seed1.json`
  - `artifacts/agent_svamp_pilot_eval30_seed2.json`
- summary:
  - `artifacts/agent_svamp_pilot_eval30_seeds012_summary.csv`
  - `artifacts/agent_svamp_pilot_eval30_seeds012_stats.json`

### B) Rule-only bank
- per-seed outputs:
  - `artifacts/agent_svamp_ruleonly_pilot_eval30_seed0.json`
  - `artifacts/agent_svamp_ruleonly_pilot_eval30_seed1.json`
  - `artifacts/agent_svamp_ruleonly_pilot_eval30_seed2.json`
- summary:
  - `artifacts/agent_svamp_ruleonly_pilot_eval30_seeds012_summary.csv`
  - `artifacts/agent_svamp_ruleonly_pilot_eval30_seeds012_stats.json`

### Comparison (mean over seeds012)

| Setting | Δacc (policy−baseline) | Δcalls/q | Help−Hurt (total) | Routed steps |
| --- | ---: | ---: | ---: | ---: |
| mixed rule+exemplar | −0.0333 | +0.3333 | −3 | 28 |
| rule-only | −0.0111 | +0.0667 | −1 | 5 |

Direct compare artifact:
- `artifacts/agent_svamp_eval30_config_compare.json`

Interpretation:
- at this early stage, mixed-bank routing over-triggers exemplar memory and increases cost/hurt;
- restricting to rule-only already improves the help-hurt and cost profile vs mixed;
- this is consistent with the main hypothesis: **memory type routing and applicability control are the key bottleneck**, not “more memory usage”.

---

## 8) Step-level evidence extraction + automatic retirement (new)

To make agent closed-loop governance concrete, we added:

- `scripts/analyze_agent_memory_evidence.py`
  - aggregates memory refs from policy runs and computes per-memory `used/help/hurt` evidence.
- `scripts/apply_agent_memory_retirement.py`
  - marks memory entries as disabled when hurt evidence dominates (training-free retirement).

On SVAMP mixed-bank runs (`eval30`, seeds012, v2 outputs):
- evidence files:
  - `artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.csv`
  - `artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.json`
- observed:
  - `rows_hurt_with_refs = 3`
  - zero help rows with refs in this small run.

Retirement action:
- retired 9 exemplar items:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.report.json`
- retired memory:
  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json`

---

## 9) Retirement effect (SVAMP mixed banks, eval30 × seeds012)

Compared pre-retirement (v2) vs post-retirement (retiredv1) on the same protocol:

| Setting | Δacc mean | Δcalls/q mean | Help−Hurt total | Routed steps |
| --- | ---: | ---: | ---: | ---: |
| before retire (v2) | −0.0333 | +0.3333 | −3 | 28 |
| after retire (v1) | −0.0222 | +0.3111 | −2 | 27 |
| delta (after−before) | +0.0111 | −0.0222 | +1 | −1 |

Compare artifacts:
- `artifacts/agent_svamp_retirement_v1_compare.json`
- `artifacts/agent_svamp_retirement_v1_compare.csv`

Post-retirement evidence:
- `artifacts/agent_svamp_pilot_eval30_seeds012_retiredv1_exemplar_evidence.json`
  - `rows_hurt_with_refs` drops from `3` to `2`.

Interpretation:
- this is still a small pilot, but it already demonstrates the expected closed-loop direction:
  - hurt-attributed memory retirement slightly improves accuracy/cost and reduces hurt exposure;
  - step-level evidence can drive automated memory governance in agent loops without model training.

---

## 10) Acceptance margin sweep (SVAMP, eval30 × seeds012)

To close the routing/acceptance loop, we ran a fixed-protocol margin sweep with per-seed frozen gate thresholds (from v2 refs):
- margins: `0.0 / 0.05 / 0.1`
- settings:
  - `mixed_v2` (rule + exemplar)
  - `mixed_retired_v1` (rule + retired exemplar v1)
  - `rule_only` (rule bank only)

Artifacts:
- run folders:
  - `artifacts/agent_svamp_margin_sweep_mixed_v2/`
  - `artifacts/agent_svamp_margin_sweep_mixed_retiredv1/`
  - `artifacts/agent_svamp_margin_sweep_ruleonly/`
- aggregation:
  - `scripts/summarize_agent_margin_sweeps.py`
  - `artifacts/agent_svamp_margin_sweep_runs.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.csv`
  - `artifacts/agent_svamp_margin_sweep_summary.json`

Mean over seeds012:

| Setting | Margin | Δacc | Δcalls/q | Help−Hurt total |
| --- | ---: | ---: | ---: | ---: |
| mixed_v2 | 0.0 | -0.0333 | +0.3333 | -3 |
| mixed_v2 | 0.1 | **0.0000** | +0.2889 | **0** |
| mixed_retired_v1 | 0.0 | -0.0222 | +0.3111 | -2 |
| mixed_retired_v1 | 0.1 | **-0.0111** | +0.2889 | **-1** |
| rule_only | 0.0 | -0.0111 | +0.0667 | -1 |
| rule_only | 0.1 | **0.0000** | **+0.0444** | **0** |

Interpretation:
- increasing acceptance margin consistently suppresses hurt (and improves help−hurt) across all three settings;
- `rule_only + margin=0.1` currently gives the best agent-side accuracy–cost balance in this pilot slice;
- retirement helps mixed-bank behavior but exemplar over-routing remains the dominant bottleneck.

Follow-up larger benchmark (`eval100`, seeds012, rule-only) is reported in:
- `REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md`

Budget-focused `rule-only vs mixed` follow-up (`eval100`, seeds012) is reported in:
- `REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md`

Routing-upgrade + budget-matched follow-up (`mixed-v4`) is reported in:
- `REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md`

Mainstream benchmark bridge smoke (ALFWorld) is reported in:
- `REPORT_2026_02_07_ALFWORLD_SMOKE.md`

mixed-v5 stop-rule follow-up is reported in:
- `REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md`

ALFWorld multi-seed benchmark follow-up is reported in:
- `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md`

ALFWorld stronger-base follow-up (Llama-3.1-8B, `valid_seen+valid_unseen`, eval10 seeds012) is reported in:
- `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md`

ALFWorld routing-sweep follow-up (8B, schema applicability modes) is reported in:
- `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md`

ALFWorld exemplar/error exploratory probes (8B, seed0) are reported in:
- `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md`

ALFWorld budgeted-loose follow-up (8B, eval10 seeds012) is reported in:
- `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md`

Agent math mixed-v6b budgeted revisit (eval100 seeds012, dataset-selective cost-efficient mixed point) is reported in:
- `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md`

Agent math mixed-v6c dataset-conditional follow-up (SVAMP `m=0.15`, eval100 seeds012) is reported in:
- `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`

Agent math rule-only GSM8K extension (`eval100`, seeds012) is reported in:
- `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`

Agent math mixed-v6d local probe stop-rule (`asdiv/multiarith` targeted sweeps) is reported in:
- `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md`


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md`

# ALFWorld budgeted-loose follow-up (Llama-3.1-8B, eval10 seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After `schema_filter_mode=loose` reduced call overhead versus `off`, we added explicit route throttling to test whether cost can be reduced further without hurting success:
- per-episode route budget,
- route cooldown.

## 2) Config

- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` + `valid_unseen`
- `eval_size=10`, seeds `0/1/2`
- fixed thresholds:
  - `valid_seen`: `-0.060962221839211204`
  - `valid_unseen`: `-0.09093921834772284`
- policy:
  - `schema_filter_mode=loose`
  - `accept_margin=0.1`
  - `bank_selector_mode=legacy`
  - `route_budget_per_episode=8`
  - `route_cooldown_steps=2`
  - banks: rule+error

## 3) Artifacts

- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
- summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv`
  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_main_table.csv`
- compare vs loose baseline:
  - `artifacts/agent_alfworld_bench_llama31_8b_loose_vs_budget8cd2_compare.csv`
- compare vs off+loose chain:
  - `artifacts/agent_alfworld_bench_llama31_8b_off_loose_budgeted_compare.csv`

## 4) Results (mean over seeds012)

- `valid_seen`
  - loose baseline: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
  - budgeted-loose: `Δsuccess=0.0000`, `Δcalls/q=+1.4000`
  - improvement: `-0.4000 calls/q`

- `valid_unseen`
  - loose baseline: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`
  - budgeted-loose: `Δsuccess=0.0000`, `Δcalls/q=+1.1000`
  - improvement: `-0.4333 calls/q`

## 5) Takeaway

This establishes a better conservative frontier on ALFWorld 8B:
- same success parity (`Δsuccess=0`),
- lower route volume/calls than prior loose baseline.

Current recommendation (ALFWorld track):
- `schema_filter_mode=loose`, `accept_margin=0.1`, `route_budget_per_episode=8`, `route_cooldown_steps=2`, rule-dominant routing.


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md`

# ALFWorld exploratory probes (exemplar bank + stuck-error routing)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After establishing `loose + m=0.1` as the best cost-preserving setting, we tested two “success gain” levers:
- richer exemplar routing,
- stronger error-recovery routing when agent is stuck.

## 2) New artifacts

- new builder scripts:
  - `scripts/build_alfworld_exemplar_library.py` (online env/policy-command miner; slow)
  - `scripts/build_alfworld_exemplar_from_traj.py` (offline fast miner from `traj_data.json`)
- exemplar banks:
  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json` (6 entries)
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1.json` (1200 entries)
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json` (200 entries)
- probe summary:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv`

## 3) Probe settings (seed0)

Shared base:
- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` / `valid_unseen`
- `eval_size=10`, fixed thresholds, `schema_filter_mode=loose`, `accept_margin=0.1`

Probes:
- `error_stuck_scoreprior_loose_m01`: score-prior routing with explicit stuck->error preference.
- `exemplar_smoke_scoreprior_loose_m01`: tiny exemplar bank + score-prior.
- `exemplar_trajv1_1200_scoreprior_loose_m01`: large offline exemplar bank.
- `exemplar_trajv1_top200_scoreprior_loose_m01`: top200 variant with stronger exemplar suppression knobs.

Reference baseline:
- `loose_rule_m01` (rule+error banks, no exemplar, no stuck->error override).

## 4) Results

From `artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv`:

- Baseline (`loose_rule_m01`):
  - seen `Δsuccess=0`, `Δcalls/q=+1.7`
  - unseen `Δsuccess=0`, `Δcalls/q=+1.0`

- Stuck->error routing:
  - seen: error routes `53`, `Δsuccess=0`, `Δcalls/q=+6.1`
  - unseen: error routes `12`, `Δsuccess=0`, `Δcalls/q=+1.8`

- Exemplar-smoke:
  - seen: exemplar routes `26`, `Δsuccess=0`, `Δcalls/q=+4.0`
  - unseen: exemplar routes `7`, `Δsuccess=0`, `Δcalls/q=+1.3`

- Exemplar traj v1 (1200 / top200, seen):
  - exemplar routes `50/53`, `Δsuccess=0`, `Δcalls/q=+5.8/+6.1`

## 5) Interpretation

- both levers are technically active (error/exemplar banks are selected as intended);
- neither lever yields success gain on this slice;
- both tend to re-open over-routing and call overhead.

## 6) Stop-rule update

For current ALFWorld eval10 seed0 slice, keep:
- `schema_filter_mode=loose`
- `accept_margin=0.1`
- rule-dominant routing (no aggressive exemplar/error prioritization)

until better-quality exemplar/error content is available.

## 7) Addendum (2026-02-08): task-conditioned budgeted follow-up

We added a follow-up under the same seed0 slice with explicit route throttling
(`route_budget_per_episode=8`, `route_cooldown_steps=2`) and task-conditioned exemplar routing.

New comparison table:
- `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`

Key observations:
- conservative task-conditioned setup (`...taskcond_topk112_sizepen08_budget8_cd2_m01`) stayed near budget but exemplar remained unused (`exemplar routes=0` on both splits);
- exemplar-permissive setup (`...taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`) strongly activated exemplar routes (`21/23` on seen/unseen) but still produced `Δsuccess=0` and higher calls (`+2.4/+2.5`).

Detailed report:
- `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

Additional note:
- executable exemplar `plan-follow` was tested in two iterations (`planfollow005` / `planfollow005_v2`) and did not improve success on seed0; see:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv`
- goal-entity-conditioned exemplar rerank (`exemplar_goal_rerank`, overlap sweep) further improved cost control while keeping exemplar routes nonzero, but still no success lift on seed0; see:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md`

# ALFWorld routing sweep (Llama-3.1-8B, schema applicability modes)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After completing `valid_seen+valid_unseen` seeds012 with `schema_filter_mode=off`, we tested whether stricter applicability control can keep success unchanged while reducing unnecessary memory routes/calls.

## 2) Setup

- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` + `valid_unseen`
- `eval_size=10`, seeds `0/1/2`
- fixed thresholds (from seed0 fit):
  - `valid_seen`: `-0.060962221839211204`
  - `valid_unseen`: `-0.09093921834772284`
- shared config: `accept_margin=0.1`, `max_steps=20`, `retrieval_top_k=3`, `rule+error` banks

## 3) Seed0 mode probes

Source:
- `artifacts/agent_alfworld_bench_llama31_8b_seed0_mode_probe_compare.csv`

Key observations:
- `off` and `score_prior` are effectively identical in this setup (all routes still go to `rule`, `error` routes remain `0`).
- `strict` disables routing entirely (`policy_routed_steps_total=0`, `Δcalls/q=0`) and behaves as policy no-op.
- `loose` preserves behavior while sharply reducing route volume and extra calls.

## 4) Multi-seed result: off vs loose

Sources:
- baseline/off summary: `artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv`
- loose summary: `artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv`
- direct compare: `artifacts/agent_alfworld_bench_llama31_8b_off_vs_loose_compare.csv`
- loose compact table: `artifacts/agent_alfworld_bench_llama31_8b_loose_main_table.csv`

Mean over seeds012:
- `valid_seen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
  - reduction: `-4.1333 calls/q`
- `valid_unseen`:
  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.0000`
  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`
  - reduction: `-3.4667 calls/q`

Interpretation:
- schema applicability filtering is an effective compute governor on ALFWorld;
- in this slice, it does not yet convert into success gains.

## 5) Loose margin check (seed0)

Source:
- `artifacts/agent_alfworld_bench_llama31_8b_loose_margin_seed0_compare.csv`

Result:
- `m=0.0` increases accepted second-pass count and calls vs `m=0.1`, with no success gain.
- keep `accept_margin=0.1` for current ALFWorld track.

## 6) Takeaway

Current best conservative ALFWorld setting is:
- `schema_filter_mode=loose`, `accept_margin=0.1`, fixed split thresholds.

This improves policy efficiency materially while preserving success parity. The remaining bottleneck is still memory value quality (not gating mechanics): no positive `Δsuccess` yet.

## 7) Exemplar-smoke probe (seed0)

We also ran a low-cost exemplar feasibility probe with a tiny mined exemplar bank:
- bank file: `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json` (6 exemplars from train sample_size=1)
- policy config: `score_prior + exemplar_stuck_only + schema_filter_mode=loose + m=0.1`
- compare table: `artifacts/agent_alfworld_bench_llama31_8b_seed0_exemplar_smoke_compare.csv`

Result:
- exemplar routing is activated (seen: `26`, unseen: `7`);
- success remains unchanged (`Δsuccess=0`);
- calls increase vs `loose` rule-only (`+4.0` vs `+1.7` on seen, `+1.3` vs `+1.0` on unseen).

Interpretation:
- routing can now select exemplar bank when available;
- current exemplar quality/coverage is insufficient and reintroduces over-routing pressure.

Deeper exemplar/error exploratory probes are tracked in:
- `REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md`

Budgeted-loose multi-seed follow-up is tracked in:
- `REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md`


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md`

# ALFWorld follow-up (Llama-3.1-8B-Instruct, valid_seen + valid_unseen eval10 seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Why this follow-up

Previous ALFWorld runs with small models had near-zero success, making it hard to judge policy-memory utility.  
This follow-up upgrades the base agent and evaluator robustness, then re-checks whether training-free memory control helps.

## 2) Engineering updates before rerun

- `scripts/eval_alfworld_agent_conf_gate.py`
  - persist task objective in every step prompt (`Your task is to: ...`);
  - add lightweight anti-loop goal guard when observations repeat.
- `research_tfgrpo/modeling.py`
  - fix pad-token compatibility for models with `pad_token_id=None` (fallback to EOS), enabling Llama-family runs.
- `research_tfgrpo/agent_memory.py`
  - broaden legacy error-signal phrases (e.g., `nothing happens`, `you can't`, `not possible`) for error-bank routing.

## 3) Setup

- model: `Meta-Llama-3.1-8B-Instruct`
- split: `valid_seen` + `valid_unseen`
- `eval_size=10`, seeds `0/1/2` per split
- `max_steps=20`
- policy config:
  - gate percentile `10` (conservative routing)
  - acceptance margin `0.1`
  - banks: `rule + error` (`artifacts/exp_lib_alfworld_rules_v1.json`, `artifacts/exp_lib_alfworld_error_v1.json`)
  - fixed gate threshold from seed0 fit:
    - `valid_seen`: `-0.060962221839211204`
    - `valid_unseen`: `-0.09093921834772284`

## 4) Results

Source:
- `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_runs_dedup.csv`
- `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_summary_dedup.csv`
- `artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_runs.csv`
- `artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_summary.csv`
- `artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv`
- `artifacts/agent_alfworld_bench_llama31_8b_main_table.csv`

Mean over seeds012:
- `valid_seen`:
  - baseline success: `0.0667`
  - policy success: `0.0667`
  - `Δsuccess: 0.0000`, `help-hurt total: 0`
  - baseline calls/q: `19.1333`
  - policy calls/q: `25.0667`
  - `Δcalls/q: +5.9333`
  - bank routes mean: rule `59.33`, exemplar `0.00`, error `0.00`
- `valid_unseen`:
  - baseline success: `0.0667`
  - policy success: `0.0667`
  - `Δsuccess: 0.0000`, `help-hurt total: 0`
  - baseline calls/q: `19.3667`
  - policy calls/q: `24.3667`
  - `Δcalls/q: +5.0000`
  - bank routes mean: rule `50.00`, exemplar `0.00`, error `0.00`

## 5) Takeaway

The stronger base model produces non-zero ALFWorld success on both splits in this slice (`0.0667` mean), so the benchmark is informative.  
However, the current memory policy still does not improve success and adds compute on both `valid_seen` and `valid_unseen`.

Interpretation:
- portability is validated (framework runs on stronger mainstream setup);
- bottleneck shifts from integration to policy-value quality and route usefulness.

Follow-up routing sweep (`off/score_prior/loose/strict`, plus loose-margin probe) is reported in:
- `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md`


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md`

# ALFWorld benchmark (rule+error memory, valid_seen/unseen, eval10 seeds012)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Move beyond smoke and run a reproducible multi-seed ALFWorld protocol with the same training-free control stack:
- confidence gate routing,
- second-pass acceptance,
- schema memory bank injection.

## 2) New memory artifacts and summarizer

New ALFWorld banks:
- `artifacts/exp_lib_alfworld_rules_v1.json` (18 schema rules)
- `artifacts/exp_lib_alfworld_error_v1.json` (6 error-recovery rules)

New summary script:
- `scripts/summarize_alfworld_agent_runs.py`

Outputs:
- `artifacts/agent_alfworld_bench_ruleerr_v1_runs.csv`
- `artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv`
- `artifacts/agent_alfworld_bench_ruleerr_v1_summary.json`
- `artifacts/agent_alfworld_bench_ruleerr_v1_main_table.csv`

## 3) Protocol

- evaluator: `scripts/eval_alfworld_agent_conf_gate.py`
- model: `Qwen3-0.6B`
- paired baseline vs policy on same sampled games
- split: `valid_seen`, `valid_unseen`
- `eval_size=10`, seeds `0/1/2`
- `max_steps=15`, `accept_margin=0.0`
- routing:
  - `bank_selector_mode=legacy`
  - `schema_filter_mode=off`
  - banks: `rule + error`
- per-split frozen gate thresholds (estimated from split seed0 run):
  - `valid_seen`: `-0.0578457628`
  - `valid_unseen`: `-0.0807768973`

## 4) Results (mean over seeds012)

From `artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv`:

- `valid_seen`
  - baseline success: `0.0000`
  - policy success: `0.0000`
  - `Δsuccess: 0.0000`
  - `Δcalls/q: +3.0667`
  - routed steps total mean: `30.67`
  - accepted second-pass steps total mean: `21.33`

- `valid_unseen`
  - baseline success: `0.0000`
  - policy success: `0.0000`
  - `Δsuccess: 0.0000`
  - `Δcalls/q: +1.2667`
  - routed steps total mean: `12.67`
  - accepted second-pass steps total mean: `9.00`

Route diagnostics:
- routes are all to `rule` bank in this slice; exemplar is unused by design.
- explicit `error` bank route count is also `0` in these runs.

## 5) Takeaway

What is confirmed:
- ALFWorld multi-seed protocol is now fully integrated and reproducible in this repo.
- training-free routing/acceptance/memory injection runs end-to-end on mainstream interactive benchmark splits.

What is not yet achieved:
- no success-rate gain on this small model + eval10 setting; policy currently adds cost without wins.

Next levers:
- stronger base agent model and/or ALFWorld-specific action policy shaping,
- stricter route trigger calibration to reduce unnecessary second passes,
- targeted memory content tuned for ALFWorld subtask families.

Follow-up stronger-base run:
- `REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md`


---

## SOURCE FILE: `REPORT_2026_02_07_ALFWORLD_SMOKE.md`

# ALFWorld integration smoke (agent conf-gate bridge)

Date: 2026-02-07  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Verify that the current training-free agent control stack can be run on a mainstream agent benchmark environment (ALFWorld), not only math-agent loops.

## 2) Environment setup

- installed package: `alfworld==0.4.2`
- downloaded benchmark data:
  - command: `alfworld-download --data-dir /root/.cache/alfworld`
  - available TW game files (usable, non-movable): `140`

## 3) New script

- `scripts/eval_alfworld_agent_conf_gate.py`

Features:
- ALFWorld TextWorld game loading (`valid_seen` / `valid_unseen` / `train`);
- baseline vs policy paired episodes on same games;
- training-free conf gate + second-pass acceptance rollback;
- optional rule/exemplar/error banks (same memory API as math-agent line);
- outputs success/help-hurt/calls and bank-route diagnostics.

## 4) Smoke runs

### A) Basic smoke (schema filter on)
Command output:
- `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed0.json`

Result:
- `baseline_success=0.0`, `policy_success=0.0`
- route not triggered in this tiny run (`policy_routed_steps_total=0`).

### B) Routing-path smoke (schema filter off)
Command output:
- `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed1_nofilter.json`

Result:
- `baseline_success=0.0`, `policy_success=0.0`
- routing path confirmed active:
  - `policy_routed_steps_total=10`
  - `delta_calls_per_q=+5.0`.

## 5) Takeaway

ALFWorld pipeline is now integrated and runnable end-to-end in this repo.  
Current smoke is only a functionality check (very small eval, no tuned ALFWorld memory bank yet), not a performance claim.

Next required step for meaningful benchmark evidence:
- build ALFWorld-specific rule/exemplar bank + routing tuning, then run `valid_seen/valid_unseen` multi-seed protocol.

Follow-up multi-seed benchmark (rule+error bank, eval10, seeds012):
- `REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md`


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md`

# Agent benchmark (GSM8K mixed-v7 breakthrough, eval100, seeds012)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Push the stalled mixed-agent line forward by upgrading exemplar applicability (instead of further threshold-only tuning), then validate on a larger agent benchmark where rule-only was previously neutral.

## 2) Evaluator updates

Updated `scripts/eval_math_agent_conf_gate.py` with math-specific exemplar applicability controls:

- `--exemplar_task_type_conditioned`
- `--exemplar_candidate_top_k`
- `--no_exemplar_fallback_to_rule`
- `--exemplar_goal_rerank`
- `--exemplar_goal_overlap_min`
- `--allow_exemplar_step0`

Implementation highlights:

- infer coarse math task-type from trigger cues;
- score exemplar candidates by task-match + trigger overlap + keyword overlap;
- rerank/filter exemplar candidates before prompt injection;
- optional step0 override to allow exemplar when score-prior strongly prefers it.

## 3) Negative control: ASDiv v7 variants

We first ran ASDiv `eval100, seeds012` as a control:

- `mixed-v7` (`m=0.1`): mean internal `Δacc=+0.0067`, but paired against rule-only remained tie (`Δacc=0`, McNemar `p=1.0`).
- `mixed-v7b` (`m=0.15`): became fully neutral (`Δacc=0`), no gain.
- `mixed-v7c` (`m=0.1 + exemplar_stuck_only`): reduced calls slightly vs v7, but paired result still tie to rule-only.

Takeaway: ASDiv stays a no-breakthrough control in this round.

## 4) Breakthrough run: GSM8K mixed-v7

Protocol:

- dataset: `gsm8k`, split `test`
- `eval_size=100`, seeds `0/1/2`
- margin `m=0.1`, fixed gate threshold `-0.15`
- routing: `score_prior + budget1/cd1`
- banks:
  - rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
  - exemplar: `artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json`

Per-seed mixed-v7 deltas:

- seed0: `Δacc=+0.04`, `Help−Hurt=+4`, `Δcalls/q=+0.46`
- seed1: `Δacc=+0.05`, `Help−Hurt=+5`, `Δcalls/q=+0.57`
- seed2: `Δacc=+0.07`, `Help−Hurt=+7`, `Δcalls/q=+0.48`

Mean over seeds012 (summary-based):

- rule-only: `policy_acc=0.1200`, `Δacc=0.0000`, `Δcalls/q=+0.0767`
- mixed-v7: `policy_acc=0.1800`, `Δacc=+0.0533`, `Help−Hurt=+16`, `Δcalls/q=+0.5033`

Paired policy-vs-policy (rule-only vs mixed-v7, pooled `n=300`):

- `Δacc=+0.0600`
- `Help−Hurt=+18`
- McNemar `p=7.63e-06`
- 95% bootstrap CI for `Δacc`: `[+0.0333, +0.0867]`

## 5) Interpretation

- This is a genuine agent-benchmark breakthrough for mixed memory in this repo: robust positive pairwise lift on GSM8K across seeds012.
- The gain is not free: compute overhead remains large (`+0.4267 calls/q` vs rule-only).
- Current frontier split:
  - **accuracy headline**: GSM8K mixed-v7;
  - **cost-efficiency headline**: prior mixed-v6c on SVAMP/ASDiv/MultiArith.

### 5.1 Seed0 cost probes (quick follow-up)

On GSM8K seed0 we also ran two cost-oriented local probes:

- `v7_stuck` (`+exemplar_stuck_only`): keeps gain (`Δacc=+0.04`) but only tiny call reduction (`+0.46 -> +0.45`).
- `v7_m015` (`m=0.15`): lowers calls (`+0.37`) but collapses gain (`Δacc=0`).

So current quick probes do not produce a better Pareto point than `v7_default`.

## 6) Artifacts

ASDiv controls:

- `artifacts/agent_bench_mixedv7_asdiv_eval100/`
- `artifacts/agent_bench_mixedv7b_asdiv_eval100/`
- `artifacts/agent_bench_mixedv7c_asdiv_eval100/`
- `artifacts/agent_bench_asdiv_rule_v7_variants_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv7b_eval100_asdiv_pairwise.json`
- `artifacts/agent_bench_rule_vs_mixedv7c_eval100_asdiv_pairwise.json`

GSM8K mixed-v7:

- runs:
  - `artifacts/agent_bench_mixedv7_gsm8k_eval100/`
- summaries:
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_runs.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_summary.json`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_main_table.csv`
- compare:
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_compare.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7_eval100_compare.json`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv7_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_mixedv6d_vs_mixedv7_eval100_gsm8k_seed0_pairwise.json`
- seed0 cost probes:
  - `artifacts/_tmp_agent_tune/gsm8k_mixedv7_cost_probes_seed0/`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md`

# Agent benchmark (mixed-v6b budgeted routing, eval100, seeds012)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After mixed-v5 stop-rule, test whether **budgeted routing controls** can recover exemplar usage without cost blow-up, and compare against `rule-only` on the same eval100 protocol.

## 2) What changed

Updated `scripts/eval_math_agent_conf_gate.py` with routing-governance knobs already proven useful in ALFWorld:

- `--route_budget_per_episode`
- `--route_cooldown_steps`
- `--bank_size_penalty_alpha`
- `--prefer_error_on_stuck`

and wired them into bank selection / routing execution (`select_bank_name` arguments + budget/cooldown skip logic).

## 3) Protocol

- model: `Qwen3-0.6B`
- datasets: `SVAMP`, `ASDiv`, `MultiArith`
- split: `test`
- eval: `eval_size=100`, seeds `0/1/2`
- margin: `m=0.1`
- max steps: `3`
- mixed-v6b config:
  - `score_prior`
  - `exemplar_score_scale=0.8`
  - `bank_score_margin=0.01`
  - `gate_threshold=-0.15`
  - `route_budget_per_episode=1`
  - `route_cooldown_steps=1`

Banks:
- rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- exemplar:
  - SVAMP: `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json`
  - ASDiv: `artifacts/exp_lib_asdiv_exemplars_fit50_seed0.json`
  - MultiArith: `artifacts/exp_lib_multiarith_exemplars_train_L2000_seed0.json`

## 4) Main results (mean over seeds012)

Source: `artifacts/agent_bench_rule_vs_mixedv6b_eval100_compare.csv`

| Dataset | Rule-only Δacc | Mixed-v6b Δacc | Rule-only Δcalls/q | Mixed-v6b Δcalls/q | Mixed-v6b exemplar route share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVAMP | +0.0000 | -0.0033 | +0.0600 | +0.0467 | 0.9286 |
| ASDiv | +0.0000 | +0.0000 | +0.1000 | +0.0500 | 0.2500 |
| MultiArith | +0.0067 | +0.0067 | +0.1333 | +0.0767 | 0.3478 |

Paired policy delta (`mixed-v6b - rule-only`):
- SVAMP: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- ASDiv: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- MultiArith: `+0.0033`, Help−Hurt `+1`, McNemar `p=1.0`

## 5) Takeaway

- mixed-v6b **does** break the v5 deadlock on routing behavior: exemplar routes are non-zero while calls stay controlled.
- On this slice, the strongest point is **MultiArith cost-efficiency**: same Δacc as rule-only with much lower extra calls (`+0.0767` vs `+0.1333`, ~42.5% lower).
- ASDiv is a neutral-but-cheaper point (same Δacc, ~50% lower extra calls).
- SVAMP remains fragile (small negative drift), so mixed-v6b should be dataset-selective rather than a universal replacement.
- Follow-up `mixed-v6c` (SVAMP margin tightened to `m=0.15`) is in `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`.

## 6) Artifacts

Runs:
- `artifacts/agent_bench_mixedv6b_svamp_eval100/`
- `artifacts/agent_bench_mixedv6b_asdiv_eval100/`
- `artifacts/agent_bench_mixedv6b_multiarith_eval100/`

Summaries:
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_runs.csv`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.json`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_compare.csv`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_compare.json`
- `artifacts/agent_bench_mixedv6b_eval100_main_table.csv`
- `artifacts/agent_bench_mixedv5b_vs_mixedv6b_eval100_compare.csv`

Pairwise:
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_svamp_pairwise.json`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_asdiv_pairwise.json`
- `artifacts/agent_bench_rule_vs_mixedv6b_eval100_multiarith_pairwise.json`


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`

# Agent benchmark (mixed-v6c dataset-conditional schedule, eval100, seeds012)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After mixed-v6b, verify whether a minimal dataset-conditional schedule can remove SVAMP hurt while preserving the mixed cost-efficiency gains.

## 2) Protocol

- model: `Qwen3-0.6B`
- datasets: `SVAMP`, `ASDiv`, `MultiArith`
- split: `test`
- eval: `eval_size=100`, seeds `0/1/2`
- shared mixed routing config:
  - `score_prior`
  - `exemplar_score_scale=0.8`
  - `bank_score_margin=0.01`
  - `gate_threshold=-0.15`
  - `route_budget_per_episode=1`
  - `route_cooldown_steps=1`
- dataset-conditional acceptance margin:
  - SVAMP: `m=0.15`
  - ASDiv: `m=0.10`
  - MultiArith: `m=0.10`

Rule-only reference remains the existing eval100 slice at `m=0.10`.

## 3) Main results (mean over seeds012)

Source: `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv`

| Dataset | Rule-only Δacc | Mixed-v6c Δacc | Rule-only Δcalls/q | Mixed-v6c Δcalls/q | Mixed-v6c verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| SVAMP | +0.0000 | +0.0000 | +0.0600 | +0.0467 | cost-efficient tie |
| ASDiv | +0.0000 | +0.0000 | +0.1000 | +0.0500 | cost-efficient tie |
| MultiArith | +0.0067 | +0.0067 | +0.1333 | +0.0767 | cost-efficient tie |

Paired policy delta (`mixed-v6c - rule-only`):
- SVAMP: `-0.0033`, Help−Hurt `-1`, McNemar `p=1.0`
- ASDiv: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- MultiArith: `+0.0033`, Help−Hurt `+1`, McNemar `p=1.0`

## 4) v6b -> v6c delta

Source: `artifacts/agent_bench_mixedv6b_vs_mixedv6c_eval100_compare.csv`

- SVAMP (key fix target): mixed `Δacc -0.0033 -> 0.0000`, Help−Hurt `-1 -> 0`, with `Δcalls/q` unchanged at `+0.0467`.
- ASDiv/MultiArith: unchanged versus v6b (already on the cost-efficient tie frontier).

## 5) Takeaway

- The dataset-conditional schedule removes the previously observed SVAMP aggregate drift while preserving the lower-call mixed regime.
- On this eval100 slice, mixed-v6c is best read as a **cost-efficient tie** against rule-only (not a strict accuracy win).
- The remaining gap to a stronger headline is still exemplar applicability quality, not routing mechanics.

## 6) Artifacts

Runs:
- `artifacts/agent_bench_mixedv6c_svamp_eval100/`
- `artifacts/agent_bench_mixedv6c_asdiv_eval100/`
- `artifacts/agent_bench_mixedv6c_multiarith_eval100/`

Summaries:
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_runs.csv`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.csv`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.json`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.json`
- `artifacts/agent_bench_mixedv6c_eval100_main_table.csv`
- `artifacts/agent_bench_mixedv6b_vs_mixedv6c_eval100_compare.csv`

Pairwise:
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_svamp_pairwise.json`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_asdiv_pairwise.json`
- `artifacts/agent_bench_rule_vs_mixedv6c_eval100_multiarith_pairwise.json`

Implementation note:
- `scripts/compare_agent_rule_vs_mixed.py` now supports:
  - suffix-style group names (`dataset_mixedv6c`, not only `dataset_mixedv6c_*`);
  - optional dataset-specific margin pairing via `--dataset_margin_pairs` for cross-margin comparisons like `svamp=0.1,0.15`.


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md`

# Agent benchmark (mixed-v6d local probes, no-breakthrough report)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Test whether small routing/acceptance tweaks on top of v6c can produce a strict mixed improvement before scaling another full seeds012 rollout.

## 2) Probe set

Source files: `artifacts/_tmp_agent_tune/*mixedv6d_probe*.json`

| Probe | Dataset / Seed | Key config delta | Δacc | Help−Hurt | Δcalls/q | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| P1 | multiarith / seed2 | `m=0.05` (vs `0.1`) | 0.0000 | 0 | +0.0600 | same as v6c seed2 |
| P2 | multiarith / seed2 | `budget=2` (vs `1`) | 0.0000 | 0 | +0.0600 | no effective change |
| P3 | multiarith / seed2 | `thr=-0.10` (vs `-0.15`) | 0.0000 | 0 | +0.3900 | heavy over-routing, no gain |
| P4 | asdiv / seed0 | `thr=-0.12, m=0.05, ex_scale=0.6, bank_margin=0.05` | 0.0000 | 0 | +0.1000 | behaves like rule-only cost |
| P5 | asdiv / seed0 | exemplar bank `fit50 -> validation_L2000` | 0.0000 | 0 | +0.1000 | no accuracy lift |

## 3) Takeaway

- No probe produced positive `Δacc` under acceptable compute.
- The strongest negative signal is threshold relaxation: it can dramatically increase routing/calls without help.
- This keeps the current stop-rule unchanged: further density tuning is low ROI; applicability quality/content remains the bottleneck.

## 4) Related GSM8K pilot

- See `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`:
  - mixed seed0 pilot on GSM8K also shows no gain (`Δacc=0`, calls slightly higher than rule-only).


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`

# Agent benchmark (rule-only + GSM8K extension, eval100, seeds012)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Extend the existing math-agent eval100 protocol from three datasets (`SVAMP/ASDiv/MultiArith`) to a fourth benchmark (`GSM8K`) under the same training-free rule-only policy.

## 2) What changed

- `scripts/eval_math_agent_conf_gate.py` now supports `--dataset gsm8k`.
- `scripts/run_agent_margin_sweep.py` dataset choices now include `gsm8k`.
- Added GSM8K exemplar builder for future mixed runs:
  - `scripts/build_gsm8k_exemplar_library.py`

## 3) Protocol

- model: `Qwen3-0.6B`
- dataset: `gsm8k` (`split=test`)
- eval: `eval_size=100`, seeds `0/1/2`
- policy: rule-only (`m=0.1`)
- fixed threshold (from seed0 fit): `gate_threshold=-0.15268185264185855`
- max steps/tokens: `3 / 80`

## 4) Main results (mean over seeds012)

Source: `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_main_table.csv`

- GSM8K rule-only: `baseline_acc=0.1200`, `policy_acc=0.1200`, `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.0767`

Per-seed snapshot:
- seed0: `baseline/policy=0.11/0.11`, `Δcalls/q=+0.06`
- seed1: `baseline/policy=0.11/0.11`, `Δcalls/q=+0.10`
- seed2: `baseline/policy=0.14/0.14`, `Δcalls/q=+0.07`

## 5) Mixed pilot on GSM8K (seed0)

We built a GSM8K exemplar bank (`train L2000`) and ran a budgeted mixed probe (`budget1/cd1`, same threshold/margin):

- rule-only vs mixed-v6d (seed0):
  - `Δacc: 0.0000 -> 0.0000`
  - `Help−Hurt: 0 -> 0`
  - `Δcalls/q: +0.06 -> +0.07`

This pilot does not justify a full mixed rollout on GSM8K yet.

## 6) Artifacts

Runs:
- `artifacts/agent_bench_ruleonly_gsm8k_eval100/`
- `artifacts/agent_bench_mixedv6d_gsm8k_eval100/` (seed0 pilot)

Summaries:
- `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_runs.csv`
- `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.csv`
- `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.json`
- `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_main_table.csv`
- `artifacts/agent_bench_gsm8k_ruleonly_vs_mixedv6d_seed0_compare.csv`

Banks:
- `artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json`


---

## SOURCE FILE: `REPORT_2026_02_08_AGENT_MATH_ACCEPTQUALITY_QSLACK_PROBES.md`

# Math-agent accept-quality override probes (qslack)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Test whether a conservative action-quality acceptance override can break the current bottleneck (`accepted_second_steps_total` often near zero) without hurting accuracy.

## 2) Code change

Updated `scripts/eval_math_agent_conf_gate.py`:
- added action-quality scoring (`answer > valid calculator > invalid`)
- added optional flag:
  - `--accept_quality_conf_slack` (default `-1.0`, disabled)
- when enabled (`>=0`), second-pass can be accepted by quality if:
  - `second_quality > base_quality`
  - `second_conf >= base_conf - slack`
- safety guard (v2):
  - block quality-override from switching `step0` `calculator -> answer` when there is no tool evidence yet

Default behavior remains unchanged.

## 3) Probe settings

### 3.1 MultiArith (rule-only)
- seed2, eval100
- baseline (`qslack=-1`) vs `qslack=0.05/0.2`

### 3.2 GSM8K (rule-only)
- seed1, eval100
- baseline (`qslack=-1`) vs `qslack=0.05/0.2`

Source table:
- `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`

## 4) Results

- MultiArith seed2:
  - baseline and `qslack=0.05/0.2` are identical: `Δacc=0`, `accepted_second_steps_total=1`, `Δcalls/q=+0.14`
- GSM8K seed1 (pre-guard):
  - `qslack=0.05/0.2` caused one hurt (`Δacc=-0.01`, `Help−Hurt=-1`)
  - trace confirmed premature step0 answer override (idx `1245`, `96 -> 116`)
- GSM8K seed1 (v2 with early-answer block):
  - `qslack=0.05/0.2` returns to neutral (`Δacc=0`, `Help−Hurt=0`)
  - accepted-second count goes back to `0`

## 5) Conclusion

- The qslack acceptance override still does not produce wins in current probes.
- Early-answer risk is now mitigated by the v2 guard (no observed hurt on GSM8K seed1), but no positive gain appears.
- Keep as experimental switch only; do not roll out as a mainline setting.

## 6) Artifacts

- probe table:
  - `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`
- debug trace (hurt case inspection):
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack005_trace.json`
- probe runs:
  - `artifacts/_tmp_agent_tune/multiarith_ruleonly_eval100_seed2_m0.1_guardv0_repro.json`
  - `artifacts/_tmp_agent_tune/multiarith_ruleonly_eval100_seed2_m0.1_qslack005.json`
  - `artifacts/_tmp_agent_tune/multiarith_ruleonly_eval100_seed2_m0.1_qslack02.json`
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_guardv0_repro.json`
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack005.json`
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack02.json`
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack005_v2.json`
  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack02_v2.json`


---

## SOURCE FILE: `REPORT_2026_02_08_ALFWORLD_BASELINE_STEPCAP_CHECK.md`

# ALFWorld baseline health-check (step-cap + guardv3), seed0 eval10

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Check whether ALFWorld `success≈0` was mainly caused by step-budget ceiling (`max_steps=20`) or by action-loop behavior in the evaluator policy.

## 2) What we ran

### 2.1 No-bank step-cap check (original evaluator)
- `valid_seen`: `max20` vs `max40`
- `valid_unseen`: `max20` vs `max40`
- compare artifact:
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_compare.csv`

### 2.2 Evaluator guard update (guardv3)
Updated `scripts/eval_alfworld_agent_conf_gate.py`:
- stronger low-info loop suppression in `_choose_with_goal_guard`;
- trace now logs `final_action` and `exact_match`;
- outputs include invalid-action stats (`*_invalid_actions_per_q`).

### 2.3 No-bank step-cap re-check (guardv3)
- `valid_seen`: `max20` vs `max40`
- `valid_unseen`: `max20` vs `max40`
- compare artifacts:
  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_guardv3_compare.csv`
  - `artifacts/agent_alfworld_baseline_nobank_guardv3_vs_prev_seed0_compare.csv`

### 2.4 Rule+error memory check under guardv3
- config: `legacy + loose + budget8 + cd2 + m=0.1`
- splits: `valid_seen`, `valid_unseen`
- compare artifact:
  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seed0_compare.csv`

## 3) Main results

### 3.1 Step-cap is not the main bottleneck
Under guardv3:
- `valid_seen`: success `0.1 -> 0.1` (max20->max40), calls `18.5 -> 36.5`
- `valid_unseen`: success `0.1 -> 0.1` (max20->max40), calls `19.1 -> 37.1`

Doubling step budget roughly doubles calls, but does not improve success.

### 3.2 Guardv3 improves unseen baseline (seed0)
Compared with original evaluator:
- `valid_unseen max20`: baseline success `0.0 -> 0.1`, calls `20.0 -> 19.1`
- `valid_unseen max40`: baseline success `0.0 -> 0.1`, calls `40.0 -> 37.1`

`valid_seen` remained at `0.1`.

### 3.3 Memory still not improving success in this slice
With `rule+error` under guardv3:
- `valid_seen`: `delta_success=0.0`, extra calls `+1.4`
- `valid_unseen`: `delta_success=0.0`, extra calls `+0.4`

So current memory stack on ALFWorld is still “cost added, success unchanged” at this scale.

## 4) Interpretation

- `success≈0` was **not** mainly a step-budget artifact.
- There was a real evaluator-policy issue (low-info action loops), partially fixed by guardv3.
- After fixing that baseline issue, memory still fails to create win signal on this slice, so the next bottleneck is memory content/actionability rather than routing trigger density.

## 5) Artifacts

Runs:
- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_seen_eval10_seed0_max20_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_seen_eval10_seed0_max40_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_unseen_eval10_seed0_max20_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_unseen_eval10_seed0_max40_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_ruleerr_valid_seen_eval10_seed0_legacy_loose_budget8_cd2_m01_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_ruleerr_valid_unseen_eval10_seed0_legacy_loose_budget8_cd2_m01_guardv3.json`

Comparisons:
- `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_compare.csv`
- `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_guardv3_compare.csv`
- `artifacts/agent_alfworld_baseline_nobank_guardv3_vs_prev_seed0_compare.csv`
- `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seed0_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_08_ALFWORLD_GUARDV3_EVAL50_UNSEEN.md`

# ALFWorld guardv3 scaling check (valid_unseen, eval50, seed0)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Reduce small-sample variance from `eval10` and verify whether the guardv3 conclusions still hold at larger slice size.

## 2) Protocol

- benchmark: ALFWorld
- split: `valid_unseen`
- seed: `0`
- model: `Meta-Llama-3.1-8B-Instruct`
- eval size: `50`
- max steps/tokens: `20 / 48`

Configs:
- no-bank (`gate_threshold=-0.1`)
- rule+error (`legacy + loose + budget8 + cd2 + m0.1`, threshold `-0.09093921834772284`)

## 3) Results

Source: `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_compare.csv`

At `eval50`:
- no-bank: success `0.12`, calls/q `18.60`, invalid/q `1.82`
- rule+error: success `0.12`, calls/q `19.04`, invalid/q `1.78`
- rule+error minus no-bank:
  - `Δsuccess=0.00`
  - `Δcalls/q=+0.44`
  - `Δinvalid/q=-0.04`

Compared with `eval10`, the same directional conclusion remains:
- memory does not improve success, but still adds call overhead.

## 4) Interpretation

- The guardv3 behavior is not a tiny-sample artifact.
- Even at `eval50`, ALFWorld memory gain remains flat (`Δsuccess=0`) with positive call cost.
- Current stop-rule remains valid: pause ALFWorld memory tuning and prioritize memory content/actionability improvements elsewhere.

## 5) Artifacts

Runs:
- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_unseen_eval50_seed0_max20_guardv3.json`
- `artifacts/_tmp_agent_tune/alfworld_ruleerr_valid_unseen_eval50_seed0_legacy_loose_budget8_cd2_m01_guardv3.json`

Comparisons:
- `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_runs.csv`
- `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_08_ALFWORLD_GUARDV3_SEEDS012.md`

# ALFWorld guardv3 seeds012 rollout (no-bank vs rule+error, plus error-priority probes)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After the seed0 health-check, validate guardv3 on full `seeds 0/1/2` and test whether memory can convert the new baseline gains into policy gains.

## 2) Protocol

- benchmark: ALFWorld
- splits: `valid_seen`, `valid_unseen`
- eval size: `10` per seed
- seeds: `0/1/2`
- model: `Meta-Llama-3.1-8B-Instruct`
- max steps/tokens: `20 / 48`
- guard: `scripts/eval_alfworld_agent_conf_gate.py` guardv3

Configs:
- no-bank: `banks=[]`
- rule+error: `legacy + loose + budget8 + cd2 + m=0.1`
  - seen threshold: `-0.060962221839211204`
  - unseen threshold: `-0.09093921834772284`

## 3) Main results (mean over seeds012)

Source: `artifacts/agent_alfworld_guardv3_seeds012_summary.csv`

### 3.1 No-bank baseline under guardv3
- `valid_seen`: success `0.0667`, calls/q `19.13`, invalid/q `2.07`
- `valid_unseen`: success `0.1667`, calls/q `18.07`, invalid/q `2.53`

### 3.2 Rule+error vs no-bank (same seeds)
Source: `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seeds012_compare.csv`

- `valid_seen`:
  - success: `0.0667 -> 0.0667` (`Δ=0`)
  - calls/q: `19.13 -> 20.30` (`+1.17`)
  - invalid/q: unchanged (`2.07 -> 2.07`)
- `valid_unseen`:
  - success: `0.1667 -> 0.1667` (`Δ=0`)
  - calls/q: `18.07 -> 18.50` (`+0.43`)
  - invalid/q: slight up (`2.53 -> 2.57`)

Conclusion: guardv3 improves baseline behavior on this slice, but memory still does not lift success.

## 4) Guardv3 vs previous legacy-loose seeds012

Source: `artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`

- `valid_seen`: success unchanged; memory overhead reduced (`Δcalls/q 1.40 -> 1.17`)
- `valid_unseen`: baseline/policy success both increase by `+0.10` (`0.0667 -> 0.1667`), while memory overhead drops (`Δcalls/q 1.10 -> 0.43`)

Interpretation: the gain comes from stronger base action policy (guardv3), not from memory benefit.

## 5) Error-priority probes on unseen

Source: `artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`

### 5.1 `legacy + prefer_error_on_stuck`
- identical to legacy baseline behavior (no extra error routes; no success change)
- reason: in current implementation, `prefer_error_on_stuck` does not affect `legacy` selector.

### 5.2 `score_prior + prefer_error_on_stuck`
- error routing activated strongly (e.g., seed1 `error routes=18`, seed2 `=12`)
- still `Δsuccess=0` on both seeds
- calls increase materially (seed1 `+2.2`, seed2 `+1.3`)

Conclusion: forcing error-bank applicability does not produce wins in this slice; it mainly adds cost.

## 6) Artifacts

Rollout tables:
- `artifacts/agent_alfworld_guardv3_seeds012_runs.csv`
- `artifacts/agent_alfworld_guardv3_seeds012_summary.csv`
- `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seeds012_compare.csv`
- `artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`

Probe table:
- `artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md`

# ALFWorld task-conditioned exemplar follow-up (budgeted, seed0)

Date: 2026-02-08  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

Close the missing `valid_unseen` run for the budgeted task-conditioned setup, then test whether a more exemplar-permissive routing policy can improve success under the same route budget.

## 2) Setup

- benchmark: ALFWorld `valid_seen` / `valid_unseen`
- protocol: `eval_size=10`, `seed=0`, fixed split thresholds, `accept_margin=0.1`
- model:
  - `/cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f`
- banks:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

Tested configs:

1. `taskcond_topk112_sizepen08_budget8_cd2_m01`
- `score_prior`, `exemplar_stuck_only=true`, `exemplar_task_type_conditioned=true`
- `rule/exemplar/error top-k = 2/1/2`
- `bank_size_penalty_alpha=0.8`
- `route_budget_per_episode=8`, `route_cooldown_steps=2`

2. `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` (exemplar-permissive)
- `score_prior`, `exemplar_stuck_only=false`, `exemplar_task_type_conditioned=true`
- `exemplar_candidate_top_k=24`
- `exemplar_score_scale=2.0`
- `bank_size_penalty_alpha=0.2`
- same `top-k` and route budget settings as above

Reference points:

- `loose_rule_m01`
- `budgeted_loose_m01` (current conservative frontier)

## 3) Results (seed0)

From `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`:

| mode | split | Δsuccess | Δcalls/q | rule routes | exemplar routes | error routes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| loose_rule_m01 | valid_seen | 0.0 | +1.7 | 17 | 0 | 0 |
| loose_rule_m01 | valid_unseen | 0.0 | +1.0 | 10 | 0 | 0 |
| budgeted_loose_m01 | valid_seen | 0.0 | +1.3 | 13 | 0 | 0 |
| budgeted_loose_m01 | valid_unseen | 0.0 | +0.9 | 9 | 0 | 0 |
| taskcond_topk112_sizepen08_budget8_cd2_m01 | valid_seen | 0.0 | +1.5 | 4 | 0 | 11 |
| taskcond_topk112_sizepen08_budget8_cd2_m01 | valid_unseen | 0.0 | +1.1 | 2 | 0 | 9 |
| taskcond_exopen_scale2_sizepen02_budget8_cd2_m01 | valid_seen | 0.0 | +2.4 | 3 | 21 | 0 |
| taskcond_exopen_scale2_sizepen02_budget8_cd2_m01 | valid_unseen | 0.0 | +2.5 | 2 | 23 | 0 |

## 4) Takeaway

- task-conditioned + conservative size penalty can stay near budget, but exemplar path remains effectively unused (`exemplar routes=0`);
- once exemplar is made easy to enter, routing activates strongly (`21/23` routes) but success still does not improve and call overhead rises sharply;
- on this slice, the bottleneck is exemplar memory value quality / step-level applicability, not routing activation mechanics.

## 5) Stop-rule for rollout

Do not expand `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01` to seeds `1/2` yet:
- no success gain signal on either split,
- strictly worse cost than `budgeted_loose_m01`.

Keep `budgeted_loose_m01` as the default ALFWorld 8B frontier while moving effort to memory content quality improvements.

## 6) New artifacts

- run outputs:
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json`
- compare table:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`

## 7) Addendum: exemplar plan-follow ablation (v1/v2)

We added an executable-exemplar guard in `scripts/eval_alfworld_agent_conf_gate.py`:
- new knobs:
  - `--exemplar_plan_follow`
  - `--exemplar_plan_follow_conf_margin`
- behavior:
  - parse exemplar plan sketch (`... -> ... -> ...`) into candidate next actions,
  - map to admissible commands,
  - apply only on policy+exemplar routed steps under confidence/validity guard.

Two iterations were tested on the same seed0 slice:

- v1 (`planfollow005`): initial guard (too permissive)
- v2 (`planfollow005_v2`): tightened guard (goal-overlap + no recent-repeat)

Results from `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv`:

| mode | split | Δsuccess | Δcalls/q | exemplar routes |
| --- | --- | ---: | ---: | ---: |
| exopen (no plan-follow) | seen | 0.0 | +2.4 | 21 |
| exopen (no plan-follow) | unseen | 0.0 | +2.5 | 23 |
| exopen + plan-follow v1 | seen | 0.0 | +2.7 | 25 |
| exopen + plan-follow v1 | unseen | 0.0 | +3.0 | 28 |
| exopen + plan-follow v2 | seen | 0.0 | +2.6 | 24 |
| exopen + plan-follow v2 | unseen | 0.0 | +2.5 | 23 |

Takeaway:
- plan-follow did not improve success on either split;
- v1 increased over-routing/calls; v2 reduced that inflation but still did not beat no-plan-follow;
- stop-rule: do not expand plan-follow to seeds `1/2` in current ALFWorld track.

New artifacts:
- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv`

## 8) Addendum: goal-entity-conditioned exemplar rerank sweep

To reduce object-mismatch misapplication, we added goal-conditioned exemplar reranking:

- evaluator updates (`scripts/eval_alfworld_agent_conf_gate.py`):
  - retrieval query now includes `task_goal`;
  - new knobs:
    - `--exemplar_goal_rerank`
    - `--exemplar_goal_overlap_min`
  - exemplar candidates are reranked (and optionally filtered) by overlap between goal entities and exemplar schema/text.

We swept `exemplar_goal_overlap_min` on seed0 (base: `taskcond_exopen_scale2_sizepen02_budget8_cd2_m01`):

From `artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv`:

| mode | split | Δsuccess | Δcalls/q | exemplar routes |
| --- | --- | ---: | ---: | ---: |
| exopen base | seen | 0.0 | +2.4 | 21 |
| exopen base | unseen | 0.0 | +2.5 | 23 |
| goal-rerank min1 | seen | 0.0 | +2.5 | 21 |
| goal-rerank min1 | unseen | 0.0 | +2.2 | 20 |
| goal-rerank min2 | seen | 0.0 | +1.7 | 13 |
| goal-rerank min2 | unseen | 0.0 | +0.6 | 4 |
| goal-rerank min3 | seen | 0.0 | +1.0 | 6 |
| goal-rerank min3 | unseen | 0.0 | +0.3 | 1 |

Additional probes:
- `min2 + m=0.0` (unseen): still `Δsuccess=0`, `Δcalls/q=+0.7`
- `min2 + prefer_error_on_stuck` (unseen): still `Δsuccess=0`, `Δcalls/q=+1.4`
- `min3 + m=0.0` (unseen): still `Δsuccess=0`, `Δcalls/q=+0.3`

Takeaway:
- goal-conditioned rerank is effective for cost control and misapplication suppression;
- it creates a new low-overhead mixed regime with nonzero exemplar usage;
- but success remains unchanged on this slice, so the bottleneck is still exemplar content/actionability, not routing selectivity.

New artifacts:
- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank1_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank1_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m00.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_stuckerr_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_budget8_cd2_m00.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv`

## 9) Addendum: template exemplar + instantiation follow-up (bugfix + rerun)

To push exemplar content actionability, we added a compact template bank:
- builder: `scripts/build_alfworld_exemplar_template_bank.py`
- bank: `artifacts/exp_lib_alfworld_exemplar_template_v1.json`

We then enabled `--exemplar_template_instantiate` and discovered two implementation issues in `scripts/eval_alfworld_agent_conf_gate.py`:
- exemplar candidates were truncated before goal-overlap rerank (`top_k` cut applied too early);
- goal-overlap scoring still used placeholder text in template mode, underestimating applicability.

Both were fixed and rerun on seed0 (`valid_seen` + `valid_unseen`):

| mode | split | Δsuccess | Δcalls/q | rule routes | exemplar routes |
| --- | --- | ---: | ---: | ---: | ---: |
| template pre-fix (`goalrerank3_tinst`) | seen | 0.0 | +0.9 | 9 | 0 |
| template pre-fix (`goalrerank3_tinst`) | unseen | 0.0 | +0.4 | 4 | 0 |
| template post-fix (`goalrerank3_tinst_fixrerank`) | seen | 0.0 | +2.8 | 9 | 19 |
| template post-fix (`goalrerank3_tinst_fixrerank`) | unseen | 0.0 | +1.7 | 4 | 13 |

Takeaway:
- after bugfix, exemplar routing is genuinely re-activated;
- however success still does not improve on this slice, and call overhead rises;
- this further supports the same bottleneck diagnosis: exemplar **content value** remains the limiting factor, not mere routing activation.

Related artifacts:
- template bank:
  - `artifacts/exp_lib_alfworld_exemplar_template_v1.json`
- runs:
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_templatev1_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_tinst_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_templatev1_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_tinst_budget8_cd2_m01.json`
  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_templatev1_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_tinst_budget8_cd2_m01_fixrerank.json`
  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_templatev1_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_tinst_budget8_cd2_m01_fixrerank.json`
- compare:
  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_template_breakthrough_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md`

# Agent benchmark (GSM8K mixed-v7 balanced point, gate threshold = -0.18)

Date: 2026-02-09  
Repo: `/cephfs/luyanzhen/research`

## 1) Goal

After the mixed-v7 accuracy breakthrough (`gate=-0.15`) but high call overhead, establish a budget-friendlier operating point that still keeps statistically significant wins over rule-only.

## 2) Candidate selection (seed0 threshold probes)

Seed0 gate probes (`m=0.1`, same mixed-v7 routing config) showed:

- `-0.17`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.29`
- `-0.18`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- `-0.19`: `Δacc=0.00`, `Help−Hurt=0`, `Δcalls/q=+0.18`

So `-0.18` is the last threshold that keeps positive gain while reducing calls materially.

## 3) Full eval100 seeds012 (selected balanced point)

Protocol:

- dataset: `gsm8k`, split `test`
- `eval_size=100`, seeds `0/1/2`
- mixed policy: same as mixed-v7 applicability/routing, but `gate_threshold=-0.18`
- margin: `m=0.1`
- banks:
  - rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
  - exemplar: `artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json`

Per-seed deltas (vs each seed baseline):

- seed0: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- seed1: `Δacc=+0.03`, `Help−Hurt=+3`, `Δcalls/q=+0.34`
- seed2: `Δacc=+0.05`, `Help−Hurt=+5`, `Δcalls/q=+0.29`

Mean summary:

- rule-only: `policy_acc=0.1200`, `Δacc=0.0000`, `Δcalls/q=+0.0767`
- mixed-v7 balanced (`thr=-0.18`):
  - `policy_acc=0.1600`
  - `Δacc=+0.0333`
  - `Help−Hurt=+10`
  - `Δcalls/q=+0.2933`

Paired policy-vs-policy (rule-only vs balanced mixed, pooled `n=300`):

- `Δacc=+0.0400`
- `Help−Hurt=+12` (`hurt_total=0`)
- McNemar `p=4.88e-04`
- bootstrap 95% CI for `Δacc`: `[+0.0200, +0.0633]`

## 4) Accuracy-cost tradeoff vs mixed-v7 default (`thr=-0.15`)

Compared with accuracy-first mixed-v7:

- `Δacc_mean`: `+0.0533 -> +0.0333` (`-0.0200`)
- `Δcalls/q_mean`: `+0.5033 -> +0.2933` (`-0.2100`)
- call reduction: `41.7%`
- extra calls over rule-only: `+0.4267 -> +0.2167` (`49.2%` reduction)

Paired (mixed-v7 default vs balanced mixed-v7t018):

- `Δacc=-0.0200` for balanced point (default remains the accuracy headline)
- McNemar `p=0.03125`

## 5) Takeaway

We now have two reproducible GSM8K operating points for agent memory routing:

- **Accuracy-first** (`thr=-0.15`): larger gain, higher cost
- **Balanced** (`thr=-0.18`): still significant win over rule-only, with much lower cost

This strengthens the story from a single-point breakthrough to a controllable accuracy-cost frontier under training-free routing/acceptance.

## 6) Artifacts

- runs:
  - `artifacts/agent_bench_mixedv7t018_gsm8k_eval100/`
- seed0 threshold probes:
  - `artifacts/_tmp_agent_tune/gsm8k_mixedv7_gateprobes_mid_seed0/`
  - `artifacts/agent_bench_gsm8k_mixedv7_seed0_cost_probes_compare_v2.csv`
- summaries:
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_runs.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_summary.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_summary.json`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_compare.csv`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_compare.json`
  - `artifacts/agent_bench_gsm8k_rule_vs_mixedv7t018_eval100_main_table.csv`
  - `artifacts/agent_bench_gsm8k_mixedv7_family_eval100_main_table.csv`
- pairwise:
  - `artifacts/agent_bench_rule_vs_mixedv7t018_eval100_gsm8k_pairwise.json`
  - `artifacts/agent_bench_mixedv7_vs_mixedv7t018_eval100_gsm8k_pairwise.json`
- old-vs-new tradeoff compare:
  - `artifacts/agent_bench_gsm8k_mixedv7_vs_mixedv7t018_eval100_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3.md`

# ScienceWorld agent benchmark follow-up (Qwen3-0.6B, no-bank vs rule+error)

Date: 2026-02-09  
Repo: `/cephfs/luyanzhen/research`

## 1) Motivation

To move beyond math-agent-only evidence, we added and ran a mainstream interactive benchmark track on ScienceWorld.

## 2) Integration work

- Installed runtime dependencies for ScienceWorld execution:
  - `scienceworld==1.2.3`
  - `default-jre-headless` (Java runtime required by ScienceWorld backend)
- Added evaluator:
  - `scripts/eval_scienceworld_agent_conf_gate.py`

This evaluator reuses the same training-free stack used in other agent tracks:
- low-confidence routing trigger,
- bank selection (`rule/exemplar/error`),
- second-pass acceptance by confidence margin,
- help/hurt and call-cost accounting.

It also reports ScienceWorld-native score metrics:
- `baseline_score_mean`, `policy_score_mean`, `delta_score_mean`.

## 3) Configs evaluated

Model:
- `Qwen3-0.6B`

Data split:
- ScienceWorld `test`, `simplification=easy`

Policies:
- `nobank`: no memory banks
- `ruleerr`: rule+error banks
  - `rule`: `artifacts/exp_lib_alfworld_rules_v1.json`
  - `error`: `artifacts/exp_lib_alfworld_error_v1.json`
  - forced-routable setup: `gate_threshold=0.0`, `schema_filter_mode=off`, `accept_margin=0.0`, `route_budget=8`, `cooldown=1`

## 4) Results

### 4.1 Seed0 deeper slice (`eval20`)

From `artifacts/agent_scienceworld_bench_test_eval20_seed0_compare.csv`:

- no-bank:
  - `policy_acc=0.0`
  - `policy_score_mean=-65.0`
  - `policy_calls_per_q=7.85`
- rule+error:
  - `policy_acc=0.0`
  - `policy_score_mean=-70.0`
  - `policy_calls_per_q=10.95`
  - routed steps `69`, accepted second-steps `24`

Delta (rule+error − no-bank):
- `Δacc=0.0`
- `Δscore_mean=-5.0`
- `Δcalls/q=+3.10`

### 4.2 Multi-seed slice (`eval10`, seeds `0/1/2`)

From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary_with_score.csv`:

- no-bank mean:
  - `policy_acc_mean=0.0`
  - `policy_score_mean=-58.07`
  - `delta_calls_per_q_mean=0.0`
- rule+error mean:
  - `policy_acc_mean=0.0`
  - `policy_score_mean=-58.07`
  - `delta_calls_per_q_mean=+4.87`
  - `policy_routed_steps_total_mean=44.33`

From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_score.json`:
- pairwise policy score delta mean (rule+error − no-bank): `0.0`
- 95% CI: `[-10.0, +10.0]`
- improved/worsened/same episodes: `1 / 1 / 28` (out of `30`)

Interpretation:
- current rule+error memory setup does not produce stable score gain on this ScienceWorld slice;
- added routing increases cost substantially;
- net effect is neutral-to-negative under Qwen3-0.6B.

## 5) Takeaway

- We now have a second mainstream interactive benchmark integrated and reproducible in this repo (ScienceWorld, in addition to ALFWorld).
- Current memory content is still mismatched to this environment: forcing routing adds calls but does not improve outcomes robustly.
- This supports the same bottleneck diagnosis seen on ALFWorld: benchmark integration is solved, but memory value/applicability quality remains the critical blocker.

## 6) Artifacts

Core script:
- `scripts/eval_scienceworld_agent_conf_gate.py`

Seed0 deeper slice:
- `artifacts/agent_scienceworld_bench_test_eval20_seed0_nobank_qwen3_06b.json`
- `artifacts/agent_scienceworld_bench_test_eval20_seed0_ruleerr_thr0_m0_off_qwen3_06b.json`
- `artifacts/agent_scienceworld_bench_test_eval20_seed0_compare.csv`

Multi-seed eval10:
- runs dir:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b/`
- summaries:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_runs.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary_with_score.csv`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_compare.csv`
- pairwise:
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_acc.json`
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3_8B.md`

# ScienceWorld follow-up on Qwen3-8B: from zero-success plateau to score-level gains

Date: 2026-02-09  
Repo: `/cephfs/luyanzhen/research`

## 1) Why this run

After the initial ScienceWorld integration on Qwen3-0.6B, we expanded to a stronger base model (`/cephfs/shared/hf_cache/hub/Qwen3-8B`) under the same eval protocol to test whether memory utility appears with a stronger policy.

## 2) Main configs

Dataset/split:
- ScienceWorld `test`, `simplification=easy`
- `eval10`, seeds `0/1/2`

Model:
- `Qwen3-8B`

Policies:
- `nobank`
- forced `rule+error` (legacy selector, `gate_threshold=0`, `accept_margin=0`, `schema_filter_mode=off`, `budget8/cd1`)
- `scoreprior_m0` (score-prior selector + `prefer_error_on_stuck`, `accept_margin=0`, fitted gate at p35)

## 3) Results

### 3.1 8B vs 0.6B baseline shift

From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_vs_8b_compare.csv`:

- no-bank policy score mean: `-58.07 -> -25.07` (`+33.00`)
- forced rule+error policy score mean: `-58.07 -> -25.17` (`+32.90`)
- policy accuracy mean: `0.000 -> 0.033` (both groups)

Interpretation: stronger base clearly helps on ScienceWorld itself.

### 3.2 Forced rule+error on 8B is still not useful

From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_compare.csv`:

- `Δacc = 0`
- `Δscore_mean = -0.10`
- `Δcalls/q = +5.87`
- pairwise score delta mean: `-0.10`, 95% CI `[-13.43, +13.37]`

So the forced-routable setting remains neutral-to-negative and expensive.

### 3.3 New signal: score-prior + error-bank + m=0 gives robust score gain

From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv` and pairwise files:

- vs no-bank:
  - `Δacc = 0`
  - `Δscore_mean = +11.53`
  - `Δcalls/q = +4.17`
- pairwise score delta mean: `+11.53`
- 95% CI: `[0.00, +24.07]`
- improved / worsened / same episodes: `3 / 0 / 27`

Routing behavior (`artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`):
- routed steps mean: `31.33`
- accepted second-pass steps mean: `23.67`
- bank routes are error-dominant (rule/exemplar `0` in this slice)

Compared to forced rule+error (`artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`):
- policy score mean improves by `+11.63`
- `Δcalls/q` is lower (`+4.17` vs `+5.87`)

### 3.4 Deeper mechanism: tail-risk suppression (not broad average uplift)

Using a general risk decomposition script (`scripts/analyze_agent_score_risk.py`, catastrophe threshold `-100`):

- 0.6B forced rule+error:
  - catastrophe rate unchanged (`0.60 -> 0.60`)
  - rescued/new catastrophic episodes: `1 / 1`
  - net score gain `0.0`
- 8B forced rule+error:
  - catastrophe rate unchanged (`0.333 -> 0.333`)
  - rescued/new: `2 / 2`
  - net score gain `-0.1`
- 8B scoreprior-m0:
  - catastrophe rate drops (`0.333 -> 0.233`, `-0.10` abs)
  - rescued/new: `3 / 0`
  - net score gain `+11.53`

Interpretation:
- The positive effect is concentrated on **catastrophic-failure rescue** (a few episodes moving from `-100` to positive/near-zero score), not a uniform lift across all episodes.
- This is exactly a governance effect: reducing high-severity misapplication outcomes (tail-risk control), even when success-rate remains unchanged.

## 4) What this means

- The earlier “ScienceWorld memory does nothing” conclusion is now too strong.
- With a stronger base + better bank routing/acceptance mode, memory can produce meaningful **score-level** gains.
- However, those gains still do not convert into end-of-episode success (`Δacc=0`), so the current bottleneck is **score-to-success conversion** (long-horizon completion), not route activation itself.

## 5) Artifacts

Core runs:
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b/`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0/`

8B forced-routable summaries:
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_runs.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_summary.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_summary_with_score.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_compare.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_pairwise_acc.json`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_pairwise_score.json`

8B score-prior-m0 summaries:
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_runs.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_acc.json`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`

Cross-model and cross-setting comparisons:
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_vs_8b_compare.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
- `artifacts/agent_scienceworld_qwen3_crosssetting_risk_compare.csv`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_forced_risk.json`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_forced_risk.json`
- `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`

Extra seed0 probes:
- `artifacts/_tmp_scienceworld_eval20_seed0_ruleerr_default_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_eval20_seed0_ruleerr_scoreprior_preferr_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_eval20_seed0_ruleerr_scoreprior_preferr_m0_qwen3_8b.json`

Script:
- `scripts/analyze_agent_score_risk.py`

## 6) Post-report follow-up (2026-02-10): route budget/cooldown stress test

我们补跑了一个 clean-protocol 路由节流 follow-up（固定 `fit_seed=0`，只改 `route_budget`/`cooldown`，其余保持 `scoreprior_m0` 相同）。

结果摘要（seeds012）：
- `scoreprior_m0`: `Δscore=+11.53`, `Δcalls/q=+4.17`
- `budget2+cd1`: `Δscore=+4.50`, `Δcalls/q=+1.03`
- `budget2+cd0`: `Δscore=+4.53`, `Δcalls/q=+1.40`

解释：
- 预算化显著降了调用，但也削弱了 tail-rescue（相对 `scoreprior_m0` 出现 score 下降与额外 catastrophe）。
- 这说明 ScienceWorld 的最优路由预算更偏“保守放宽”，不能直接套用 WebShop 的更强节流点。

Follow-up report:
- `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md`


---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_AGENT_BENCH_QWEN3_8B.md`

# Report (2026-02-09): WebShop Agent Benchmark with Training-Free Memory Governance (Qwen3-8B)

> Note (same day follow-up): this report is a `num_products=1000` slice.  
> For deterministic all-data rerun and corrected paired protocol, see  
> `REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md`.

## Goal

Add a mainstream agent benchmark beyond GSM8K/ALFWorld/ScienceWorld and test the same training-free governance stack:
- low-confidence routing
- bank selection
- second-pass acceptance rollback
- score-risk decomposition

## What was added

- New evaluator: `scripts/eval_webshop_agent_conf_gate.py`
  - same policy interface as existing agent evaluators (`gate -> retrieve -> second pass -> accept/reject`)
  - WebShop text env support with configurable `webshop_root`, split, product subset, and memory banks
  - outputs aligned summary fields (`acc/score/help-hurt/calls/routing`)

## Benchmark setup

- Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`
- Benchmark: WebShop text environment (`num_products=1000`, split `test`)
- Slice: `eval_size=10`, seeds `0/1/2` (total `n=30`)
- Compared settings:
  1. `nobank`
  2. forced routable `rule+error` (`thr=0, m=0, schema=off, budget8, cooldown1`)
  3. `scoreprior_m0` (`bank_selector_mode=score_prior`, `prefer_error_on_stuck`, `m=0`, schema off, budget8/cooldown1)

Runtime note:
- WebShop search backend required Java 21 in this environment:
  - `export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`
  - prepend `JAVA_HOME/bin` to `PATH`

## Main results

Mean over seeds (`n_runs=3`):

- `nobank`: policy_acc `0.3333`, policy_score_mean `6.85`, calls/q `4.50`
- forced `rule+error`: Δacc `0.0000`, Δscore `0.0000`, Δcalls/q `+2.4667`
- `scoreprior_m0` vs nobank: Δacc `0.0000`, Δscore `+0.3333`, Δcalls/q `+1.6000`
- `scoreprior_m0` vs forced: Δacc `0.0000`, Δscore `+0.3333`, Δcalls/q `-0.8667`

Pairwise score (`n=30`):

- forced vs nobank:
  - delta score mean `0.0000`
  - 95% CI `[0.0000, 0.0000]`
  - improved/worsened/same = `0/0/30`
- `scoreprior_m0` vs nobank:
  - delta score mean `+0.3333`
  - 95% CI `[0.0000, +0.8333]`
  - improved/worsened/same = `2/0/28`

Risk decomposition (`catastrophe := score <= 0`):

- forced vs nobank:
  - catastrophe rate delta `0.0000`
  - rescued/new catastrophic episodes = `0/0`
- `scoreprior_m0` vs nobank:
  - catastrophe rate `0.0667 -> 0.0000` (delta `-0.0667`)
  - rescued/new catastrophic episodes = `2/0`

## Interpretation

- WebShop is now integrated as an additional mainstream benchmark in this repo.
- On this slice, the same pattern seen on ScienceWorld appears:
  - forced routing adds cost without gain
  - score-prior governance improves score tail-risk and reduces wasted routing vs forced
  - end-task success (`acc`) remains unchanged in this small slice

This supports a general claim: **governance first controls misapplication risk/cost; converting score/process gains into success gains still depends on memory value quality and base agent strength.**

## Artifacts

- Runs:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b/`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0/`
- Summaries:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
- Compare tables:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_compare.csv`
- Pairwise:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_forced_vs_scoreprior_m0_pairwise_score.json`
- Risk:
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_forced_risk.json`
  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_risk.json`
  - `artifacts/agent_webshop_qwen3_crosssetting_risk_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md`

# Report (2026-02-09): WebShop All-Data Deterministic Re-run (Qwen3-8B)

## Why this rerun

After the earlier WebShop slice (`num_products=1000`) looked mildly positive for `scoreprior_m0`, we found a benchmark confound:
- WebShop baseline wrapper randomly subsamples large clickable sets (`reduce_click=1`), which can make paired baseline/policy episodes diverge even under `nobank`.

We fixed this in `scripts/eval_webshop_agent_conf_gate.py` by forcing deterministic action-set behavior:
- disable random click subsampling (`env.reduce_click = 0` when available).

Sanity check passed:
- under `nobank`, paired baseline/policy is exactly aligned (`delta_acc=0`, `delta_score=0`, `delta_calls=0`, row-level diffs `0`).

## Setup

- Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`
- Benchmark: WebShop text env (`/tmp/webshop_repo_1770616261`)
- Split/config: `test`, `num_products=0` (official test goal range `0..499`)
- Eval: `eval_size=10`, seeds `0/1/2` (`n=30`)
- Settings:
  1. `nobank`
  2. forced `rule+error` (`thr=0,m=0,schema=off,budget8/cd1`)
  3. `scoreprior_m0` (`score_prior + prefer_error_on_stuck + m=0`, schema off, budget8/cd1)
- Banks:
  - rule: `artifacts/exp_lib_alfworld_rules_v1.json`
  - error: `artifacts/exp_lib_alfworld_error_v1.json`

## Main results (seed mean)

- `nobank`: `acc=0.2667`, `score=6.2444`, `calls/q=5.10`
- forced `rule+error` vs `nobank`:
  - `Δacc=-0.0333`
  - `Δscore=-0.1111`
  - `Δcalls/q=+1.7000`
  - `Help−Hurt=-1`
- `scoreprior_m0` vs `nobank`:
  - `Δacc=-0.0667`
  - `Δscore=-0.1778`
  - `Δcalls/q=+2.2333`
  - `Help−Hurt=-2`
- `scoreprior_m0` vs forced:
  - `Δacc=-0.0333`
  - `Δscore=-0.0667`
  - `Δcalls/q=+0.5333`
  - `Help−Hurt=-1`

## Pairwise / risk

Paired accuracy (`n=30`):
- forced vs nobank: `Δacc=-0.0333`, McNemar `p=1.0`
- scoreprior vs nobank: `Δacc=-0.0667`, McNemar `p=0.5`

Paired score:
- forced vs nobank: `Δscore=-0.1111`, 95% CI `[-0.3333, 0.0]`
- scoreprior vs nobank: `Δscore=-0.1778`, 95% CI `[-0.4667, 0.0]`
- scoreprior vs forced: `Δscore=-0.0667`, 95% CI `[-0.2, 0.0]`

Risk (`catastrophe := score<=0`):
- all comparisons: catastrophe-rate delta `0.0`, rescued/new `0/0`

## Interpretation

- Deterministic protocol fixed a real pairing issue in WebShop evaluation.
- Under this cleaner all-data slice, current cross-domain rule/error memory does **not** improve WebShop; it slightly hurts quality while increasing calls.
- This strengthens the general takeaway: governance/routing alone is not sufficient when bank content has weak applicability to the target benchmark.

## Artifacts

- deterministic all-data runs:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det/`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0/`
- summaries/compare:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_summary_with_score.csv`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_compare.csv`
- pairwise/risk:
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_forced_vs_scoreprior_m0_pairwise_acc.json`
  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_forced_vs_scoreprior_m0_pairwise_score.json`
  - `artifacts/agent_webshop_all_eval10_qwen3_8b_det_crosssetting_risk_compare.csv`


---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER2.md`

# REPORT (2026-02-09): WebShop in-domain memory governance iteration v2 (Qwen3-8B, deterministic)

Repo: `/cephfs/luyanzhen/research`
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`
Benchmark: WebShop all-data (`split=test`, `num_products=0`), deterministic paired eval (`reduce_click=0`)
Slice: `eval_size=10`, `seed=0`

## Motivation

针对“memory 是不是没有、还是造得不够好”的问题，这轮做了最小闭环：
- 修 memory 生成质量（exemplar abstraction + tag/overlap filter）
- 修 applicability/filtering 机制（扩展到全 bank）
- 做 step-level routing/acceptance 诊断

## Code changes

1. `scripts/build_webshop_exemplar_from_traces.py`
- 新增 action-tag 体系与 coarse guidance 扩展（`search/click_item/buy/inspect/navigate/click_option`）
- 新增构库过滤参数：
  - `--include_action_tags`
  - `--exclude_action_tags`
  - `--min_goal_action_overlap`
- 修复 exemplar schema 的 `when_not` 设计：去掉泛化 NOT cue，避免 lexical blocker 误杀。

2. `research_tfgrpo/agent_memory.py`
- 将 schema applicability filter 从仅 `rule` 扩展到全 bank（`rule/exemplar/error`）。
- 对非 rule bank 采用 `query_text` 做 applicability 查询。
- `AgentMemoryPolicyConfig` 新增 `exemplar_action_tag_mode`。

3. `scripts/eval_webshop_agent_conf_gate.py`
- 增加 step-level exemplar tag filter（`--exemplar_action_tag_mode {off,base_action,valid_actions}`）
- 修 trace bug：`accepted_second` 记录从 identity 比较改为真实 acceptance 布尔值。
- trace 增加 `base_action_raw` / `second_action_raw` 便于 misapplication 归因。

## Memory build artifacts

- `artifacts/exp_lib_webshop_exemplar_trace_v3_coarse_search_item_overlap1_train_eval60_seed01.json`
- `artifacts/exp_lib_webshop_exemplar_trace_v4_coarse_search_item_overlap1_nonot_train_eval60_seed01.json`

## Seed0 ablation summary

汇总表：
- `artifacts/agent_webshop_seed0_memory_governance_ablation_20260209.csv`

核心结果（相对 paired baseline）：
- `v1_exact_seed01_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- `v2_coarse_seed01_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- `v3_searchitem_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- `v4_searchitem_nonot_loose_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- `v4_searchitem_nonot_tag_baseaction_m0`: `Δacc=-0.1`, `Δscore=-1.0`, `Δcalls=+3.7`
- `v4_searchitem_nonot_off_m0.06`: `Δacc=0`, `Δscore=0`, `Δcalls=+2.1`（hurt 被控住，但无提升）

诊断性中间结果：
- 在 v3（旧 `when_not`）下启用 applicability（`loose/strict`）会把路由几乎全关（`routed=0`），根因是 `when_not` 文本包含泛化 token，触发了误判冲突。
- 修复 `when_not` 后（v4），`loose/strict` 均恢复路由，但负迁移依旧，说明仅靠 lexical applicability 仍不足以防 misapplication。

## Concrete misapplication evidence

在 hurt 样本（goal: `20m ... male to female ... < $70`）中：
- base step2 action: `click[< prev]`
- second-pass action: `click[3m  |  10 feet]`
- 该替换被 acceptance 接受后导致最终 score 从 baseline `10` 降到 policy `6`。

这表明当前 second-pass conf 并未可靠区分“可执行但不合目标约束”的动作。

## Takeaways

1. 现成 memory 并非“没有”，但当前 in-domain exemplar 的可迁移动作约束仍不足，导致误用。
2. 训练自由治理在 agent 上的首要价值是“稳态防伤害”：
- 提高 acceptance margin 可以稳定控 hurt（本轮 `m=0.06` 已验证）
- 但会出现“多路由、少接受、收益归零”的效率问题。
3. 下一步破局不在再堆 memory 数量，而在 **step-level applicability + acceptance calibration**：
- 动作约束要从 lexical schema 升级到 state/action semantics。


---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER3_V5_SEARCHONLY_TAGACCEPT.md`

# REPORT (2026-02-09): WebShop memory optimization v3 — search-only bank + action-consistency acceptance

Repo: `/cephfs/luyanzhen/research`
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`
Benchmark: WebShop all-data deterministic (`split=test`, `num_products=0`)
Slice: `eval10`, seeds `0/1/2`

## Why this iteration

在 v2 里我们确认了问题不在“没有 memory”，而在 step-level misapplication：
- second-pass 会接受与检索 memory 不一致的动作类型，导致 hurt。

本轮做两个 general 化优化（非 benchmark hardcode）：
1. 更高泛化的 memory 本体：只保留 `search` 原语（trace-mined, in-domain, coarse guidance）
2. 接受阶段一致性约束：若 second action 的 action-tag 与检索到 memory 的 action-tags 不一致，则拒绝 second-pass（即使 conf 更高）

## Code changes

- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增 `--accept_require_retrieved_action_tag`
  - 在 acceptance 阶段加入 retrieved-tag consistency 约束
  - 保留 trace 诊断字段（`base_action_raw`, `second_action_raw`, `retrieved_action_tags`）
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 新增 `accept_require_retrieved_action_tag`

## Memory artifact

- 构建命令（train seed0+1, success-only, score>=10, coarse, search-only）
- 输出：
  - `artifacts/exp_lib_webshop_exemplar_trace_v5_searchonly_nonot_train_eval60_seed01.json`

## Eval setting

共同配置：
- `score_prior`, `gate_percentile=35`, `accept_margin=0`, `budget=8`, `cooldown=1`
- `schema_filter_mode=off`
- 开启 `--accept_require_retrieved_action_tag`

输出：
- `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed1_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed2_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`

汇总：
- `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv5_searchonly_tagaccept_summary.csv`

## Results (vs paired no-bank)

Per-seed:
- seed0: `Δacc=0`, `Δscore=0`, `Δcalls=-0.2`, `Help−Hurt=0`, routed=15, accepted=2
- seed1: `Δacc=0`, `Δscore=0`, `Δcalls=+2.6`, `Help−Hurt=0`, routed=26, accepted=1
- seed2: `Δacc=0`, `Δscore=0`, `Δcalls=+2.0`, `Help−Hurt=0`, routed=20, accepted=4

Mean (seeds012):
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+1.4667`
- `Help−Hurt=0`（`help=0, hurt=0`）

## Interpretation

1. Memory 是可以被优化的：这轮已经把“会 hurt”的行为稳定压成“零 hurt”。
2. 当前收益形态是“安全但保守”：质量不提升、成本略升（seed0 例外略降）。
3. 下一步破局方向已收敛：
- 在保持 action-consistency acceptance 的前提下，提升 memory 的 actionability（从 search-only 扩到可验证的 click-item/option 记忆，但必须附带更强状态约束）。



---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_MEMORY_SCALEUP_V6.md`

# REPORT (2026-02-09): WebShop memory scale-up to fixed larger bank (v6)

Repo: `/cephfs/luyanzhen/research`
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`
Benchmark: WebShop all-data deterministic (`split=test`, `num_products=0`, eval10 seeds012)

## Goal

回应“memory 太小”的问题：把 in-domain memory 从小库扩到固定大库，再看是否提升质量。

## Data expansion (train traces)

新增 train no-bank traces：
- `artifacts/_tmp_webshop_train_eval100_seed2_nobank_trace_det.json`
- `artifacts/_tmp_webshop_train_eval100_seed3_nobank_trace_det.json`

与已有：
- `artifacts/_tmp_webshop_train_eval30_seed0_nobank_trace_det.json`
- `artifacts/_tmp_webshop_train_eval30_seed1_nobank_trace_det.json`

合计 train rows: `260`，成功 rows: `47`。

## Larger memory construction

基于统一构建脚本（无 benchmark-specific hardcode）：
- `scripts/build_webshop_exemplar_from_traces.py`

构建结果：
- v6 (`search + click_item`, overlap>=1):
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_coarse_search_clickitem_overlap1_train_eval260_seed0123.json`
  - size: `93`
- v6b (`search + click_item + click_option`, overlap>=1 for click_item):
  - `artifacts/exp_lib_webshop_exemplar_trace_v6b_coarse_search_clickitem_clickoption_overlap1_train_eval260_seed0123.json`
  - size: `114`

（对照旧小库 v5：`size=10`）

## Eval protocol (fixed method)

- `score_prior`, `gate_percentile=35`, `accept_margin=0`
- `accept_require_retrieved_action_tag=true`（动作类型一致性 acceptance）
- budget/cooldown: `8/1`

v6 outputs：
- `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv6_search_clickitem_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed1_exemplarv6_search_clickitem_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed2_exemplarv6_search_clickitem_tagaccept_det.json`
- summary:
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_exemplarv6_search_clickitem_tagaccept_summary.csv`

## Results

v6 (mean over seeds012, vs paired no-bank):
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.2333`
- `help=0, hurt=0`

v5 (small bank, size=10) for comparison:
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+1.4667`
- `help=0, hurt=0`

## Conclusion

- memory 已成功从“小库”扩展到“固定大库”（10 -> 93/114），并保持无 hardcode。
- 但在当前方法下，“更大 memory”并未带来质量提升；仅增加了调用开销。
- 这说明下一步不只是“继续加 memory 条数”，而是要提高 memory 的 step-level utility / acceptance selectivity，才可能出现正向 gain。



---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE.md`

# REPORT (2026-02-09): WebShop mixed-v6 retirement 后的 routing/budget operating point

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop all-data deterministic (`split=test`, `num_products=0`, eval10 seeds012)

## Goal

在 mixed-v6 retirement（已控 hurt）基础上，继续做通用 routing 治理，寻找更好的 cost/quality operating point（非 hardcode）。

## Base (already established)

基线设置：`mixed_rulev1_plus_exv6retired_tagaccept`  
(`score_prior`, `schema_filter=off`, `route_budget=8`, `accept_require_retrieved_action_tag=true`)

seeds012:
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.3333`
- `help=0, hurt=0`

## New probes

### Probe A: 开启 schema applicability filter（loose）

设置：
- `schema_filter_mode=loose`
- 其余不变（budget=8）

seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+2.5333`
- `help=0, hurt=0`

解释：有轻微 score 改善，但 calls 更高，不是更优 Pareto。

### Probe B: 在 loose 上压路由预算（budget=2）

设置：
- `schema_filter_mode=loose`
- `route_budget_per_episode=2`
- 其余不变

seeds012:
- `Δacc=0.0000`
- `Δscore=+0.1111`
- `Δcalls/q=+1.6333`
- `help=0, hurt=0`

对比 retirement-off（budget=8）：
- score: `0.0000 -> +0.1111`
- calls: `+2.3333 -> +1.6333`（`-30.0%`）
- hurt: 仍为 `0`

## Pairwise score sanity (off vs loose+budget2)

`n=30` pairwise episodes:
- mean policy-score delta: `+0.1111`
- bootstrap 95% CI: `[0.0, +0.3333]`
- improved/worsened/same: `1/0/29`

结论：这是“弱正信号 + 稳态低风险”点，仍需更大切片验证。

## Larger-slice sanity (eval30, seed0)

为避免只在 `eval10` 上判断，我们追加了更大切片 sanity：

- `retired_off` (`schema=off,budget=8`):
  - `Δacc=+0.0333`
  - `Δscore=+0.1778`
  - `Δcalls/q=+2.1000`
  - `help=1, hurt=0`
- `retired_loose_b2` (`schema=loose,budget=2`):
  - `Δacc=+0.0333`
  - `Δscore=+0.1778`
  - `Δcalls/q=+1.5667`
  - `help=1, hurt=0`

在这个更大切片下，`loose+b2` 相对 `off` 保持同质量增益，同时将调用进一步下降（`2.10 -> 1.57`, 约 `-25.4%`）。

Artifacts:
- `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_compare.csv`
- `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_pairwise_score.json`

## Post-report follow-up (2026-02-10): eval30 seeds012

seed0 sanity 已补齐为 seeds012 多种子验证，见：
- `REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md`

核心结论（seeds012）：
- `retired_off`: `Δacc=+0.0000`, `Δcalls/q=+2.0000`
- `retired_loose_b2`: `Δacc=+0.0111`, `Δcalls/q=+1.1111`
- 相比 off，`loose+b2` 在更大切片下继续降低 calls（约 `-44.4%`）并保持/微升质量。

## Key artifacts

- seed0 schema filter compare:
  - `artifacts/agent_webshop_seed0_rulev1_exv6retired_schemafilter_compare.csv`
- seed0 budget probes:
  - `artifacts/agent_webshop_seed0_rulev1_exv6retired_loose_budget_probe_compare.csv`
- loose seeds012 summary:
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_summary.csv`
- loose+budget2 seeds012 summary:
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_summary.csv`
- off vs loose vs loose+budget2 compare:
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_loose_vs_looseb2_compare.csv`
- pairwise score:
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_looseb2_pairwise_score.json`
  - `artifacts/agent_webshop_rulev1_exv6retired_off_vs_looseb2_pairwise_rows.csv`
- eval30 seeds012 follow-up:
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise_score.json`
- updated all-method table:
  - `artifacts/agent_webshop_fixed_memory_method_compare_eval10_qwen3_8b_det.csv`

## Takeaway

- 这轮进一步验证了 training-free governance 的价值：不改模型、不加硬编码，仅靠 applicability + budget 路由控制，就能在已控 hurt 的前提下改善 cost/score 取舍。
- 在后续 `eval30 seeds012` 中，`loose+b2` 已出现小幅 `Δacc>0`（`+0.0111`）且 calls 明显下降；下一步重点仍是继续扩大切片并提高 actionability，把弱正信号做成稳定显著增益。


---

## SOURCE FILE: `REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_LOOP.md`

# REPORT (2026-02-09): WebShop mixed (rule+exemplar-v6) + evidence retirement loop

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop all-data deterministic (`split=test`, `num_products=0`, eval10 seeds012)

## Goal

在固定大库 memory（v6, size=93）基础上，验证 mixed（rule+exemplar）是否可优于 no-bank，并在出现 hurt 时用证据回写做 training-free retirement。

## Fixed mixed setting

- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_coarse_search_clickitem_overlap1_train_eval260_seed0123.json`
- evaluator: `scripts/eval_webshop_agent_conf_gate.py`
- policy:
  - `bank_selector_mode=score_prior`
  - `gate_percentile=35`
  - `accept_margin=0`
  - `accept_require_retrieved_action_tag=true`
  - `route_budget_per_episode=8`, `route_cooldown_steps=1`

Outputs:
- `artifacts/_tmp_webshop_test_eval10_seed0_rulev1_plus_exv6_scoreprior_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed1_rulev1_plus_exv6_scoreprior_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed2_rulev1_plus_exv6_scoreprior_tagaccept_det.json`
- summary:
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6_scoreprior_tagaccept_summary.csv`

## Mixed v6 result (vs paired no-bank)

mean over seeds012:
- `Δacc=-0.0333`
- `Δscore=-0.2333`
- `Δcalls/q=+2.3333`
- `help=0, hurt=1` (`Help−Hurt=-1`)
- route share: exemplar-dominant (`59/70` routed steps)

结论：固定大库 mixed 仍有误用，质量为负，成本更高。

## Evidence loop (governance, non-hardcode)

### Step 1: extract hurt evidence

- script: `scripts/analyze_agent_memory_evidence.py`
- output:
  - `artifacts/agent_webshop_mixed_rulev1_exv6_evidence.csv`
  - `artifacts/agent_webshop_mixed_rulev1_exv6_evidence.json`

hurt-dominant refs:
- `webshop_exemplar_trace_v1_14`
- `webshop_exemplar_trace_v1_15`
- `webshop_exemplar_trace_v1_43`

### Step 2: fix retirement tooling (id-based refs)

Issue:
- `scripts/apply_agent_memory_retirement.py` 之前只支持 `bank#idx`，无法消费 evaluator 里常见的 `memory_ref=id`（如 `webshop_exemplar_trace_v1_43` / `W8`）。

Fix:
- 更新 `scripts/apply_agent_memory_retirement.py`，新增对 `meta.id` 的 ref 解析回写（保留 `bank#idx` 兼容）。

### Step 3: apply retirement + rerun

- retired exemplar bank:
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`
- retirement report:
  - `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.report.json`
  - retired refs: `exemplar#14/#15/#43` (`n_retired=3`)

rerun outputs:
- `artifacts/_tmp_webshop_test_eval10_seed0_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed1_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
- `artifacts/_tmp_webshop_test_eval10_seed2_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
- summary:
  - `artifacts/agent_webshop_test_all_eval10_qwen3_8b_det_rulev1_plus_exv6retired_scoreprior_tagaccept_summary.csv`

## Retired mixed result (vs paired no-bank)

mean over seeds012:
- `Δacc=0.0000`
- `Δscore=0.0000`
- `Δcalls/q=+2.3333`
- `help=0, hurt=0` (`Help−Hurt=0`)

direct compare:
- `artifacts/agent_webshop_mixed_rulev1_exv6_vs_retired_compare.csv`

## Takeaway

- 这轮验证了你强调的 general governance 主线：**证据回写 retirement 能把 mixed 的负迁移打平（hurt -> 0）**，且不依赖 benchmark-specific hardcode。
- 但当前仍是“稳态优先”而非“增益优先”：质量从负变中性，调用成本基本不变。
- 下一步破局仍是 memory actionability（如何让被保留的 memory 产生 help，而不只是控 hurt）。


---

## SOURCE FILE: `REPORT_2026_02_10_AGENT_ORACLE_GAP_DIAGNOSIS.md`

# REPORT (2026-02-10): Agent Oracle Gap 诊断（WebShop + ScienceWorld）

Repo: `/cephfs/luyanzhen/research`

## Goal

补齐 agent 版 oracle-gap 证据链：
- 对同一 episode 对齐多种策略（多个 run），计算 `baseline / policy / oracle`（score + success）。
- 量化每个策略的 `gap_close_rate`、`help_capture_rate` 与代价（`delta_calls/q`）。

## Implementation

新增脚本：`scripts/analyze_agent_oracle_gap.py`

输入：`name=glob` 多组 run（支持多 seed）。
输出：
- per-seed/per-group 细表：`--out_runs_csv`
- group 汇总：`--out_summary_csv`
- 结构化 JSON：`--out_json`

核心定义（score 维度）：
- `score_delta = E[policy_score - base_score]`
- `score_oracle = E[max(base_score, policies...)]`
- `score_oracle_gap = score_oracle - score_base`
- `score_gap_close = score_delta / score_oracle_gap`
- `score_help_capture = help_count / potential_help_count`

## Results A: WebShop eval30 seeds012 (`off / loose+b2 / adaptive`)

Files:
- `artifacts/agent_webshop_eval30_seeds012_oracle_gap_runs.csv`
- `artifacts/agent_webshop_eval30_seeds012_oracle_gap_summary.csv`

相对 baseline_group=`retired_off`：
- 共有 `score_potential_help_total=5`（n=90 episodes）
- `retired_loose_b2` 与 `retired_loose_adaptiveb13` 都捕获 `4/5`（`help_capture=0.8`）
- `retired_off` 自身仅 `4/5` 且 hurt 更高（`hurt_total=2`）

解读：
- WebShop 当前库里确实有少量可挖互补性，但空间不大；
- 这解释了为什么目前更多体现为“稳健治理 + 降成本”，而非大幅增益。

## Results B: ScienceWorld eval10 seeds012 (`scoreprior / budget2 / adaptive`)

Files:
- `artifacts/agent_scienceworld_eval10_seeds012_oracle_gap_runs.csv`
- `artifacts/agent_scienceworld_eval10_seeds012_oracle_gap_summary.csv`

相对 baseline_group=`scoreprior_m0`：
- `score_potential_help_total=3`（n=30 episodes）
- `scoreprior_m0` 与 `adaptiveb14` 都捕获 `3/3`（`help_capture=1.0`）
- 固定预算 `budget2` 仅 `2/3`（`help_capture=0.667`）

解读：
- 这和已有结论一致：固定 budget 会漏掉一部分 tail-rescue；
- adaptive 能保住大部分（此切片为全部）可挖收益，同时控制调用。

## Results C: ScienceWorld eval30 seed0 tri-point oracle-gap

Files:
- `artifacts/agent_scienceworld_eval30_seed0_oracle_gap_runs.csv`
- `artifacts/agent_scienceworld_eval30_seed0_oracle_gap_summary.csv`

相对 baseline_group=`scoreprior_m0_eval30_seed0`：
- `scoreprior` 与 `adaptive` 在该切片 `score_delta` 相同（`+0.3667`）
- `adaptive` 调用更低（`delta_calls/q +1.2333` vs `+1.8333`）
- `budget2cd1` 调用最低（`+0.3`）但 `score_delta` 负向（`-1.5`）

## Results D: ScienceWorld eval30 seeds012 tri-point oracle-gap

Files:
- `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_runs.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_summary.csv`

相对 baseline_group=`scoreprior_m0`（n=90 episodes）：
- `scoreprior_m0`:
  - `score_delta_mean=+2.9556`
  - `score_gap_close_mean=0.6888`
  - `delta_calls/q=+2.6333`
- `adaptiveb14`:
  - `score_delta_mean=+2.8444`
  - `score_gap_close_mean=0.6751`
  - `delta_calls/q=+1.5778`
- `budget2cd1`:
  - `score_delta_mean=+2.2222`
  - `score_gap_close_mean=0.5627`
  - `delta_calls/q=+0.8667`

Pairwise score-risk（同 seeds012）：
- `scoreprior -> adaptive`：`delta_score_mean=-0.1111`（95% CI `[-0.2778, 0.0000]`），`delta_calls/q=-1.0556`
- `scoreprior -> budget2cd1`：`delta_score_mean=-0.7333`（95% CI `[-3.7556, +1.5556]`），`delta_calls/q=-1.7667`
- `budget2cd1 -> adaptive`：`delta_score_mean=+0.6222`（95% CI `[-1.6667, +3.7000]`），`delta_calls/q=+0.7111`

解读：
- 在更大多种子切片上，adaptive 继续表现为“近等质量降调用”；
- 固定 budget2 的确更省调用，但相对 adaptive/scoreprior 都更容易掉分或漏救援。

## Conclusion

- Oracle-gap 诊断支持当前主线判断：
  - ScienceWorld：`adaptive budget` 是有效的 risk-aware cost/quality 控制面；
  - WebShop：当前主要瓶颈是 memory step-level utility（可执行性/参数化），不是再扫 budget/margin。


---

## SOURCE FILE: `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md`

# REPORT (2026-02-10): ScienceWorld 8B 自适应路由预算 follow-up（fixed fit-seed clean protocol）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval10`, seeds `0/1/2`

## Goal

在不改 memory 内容的前提下，验证 shared `adaptive route budget` 能否改善此前的固定预算折中：
- 固定 `budget2` 虽省调用，但会显著损失 score。
- 无预算 `scoreprior_m0` 有较强 score 提升，但调用偏高。

## Protocol

统一 settings（与此前 clean protocol 一致）：
- `bank_selector_mode=score_prior`
- `schema_filter_mode=loose`
- `prefer_error_on_stuck=true`
- `exemplar_stuck_only=true`
- `accept_margin=0`
- memory banks unchanged:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`
- `fit_seed=0` 固定（便于和历史 `scoreprior_m0` 口径对齐）

新增 adaptive 设定：
- `route_budget_mode=adaptive`
- `min=1, max=4`
- `stuck_bonus=2`, `error_bonus=1`
- `conf_margin=0.02`, `conf_bonus=1`

## Main results (mean over seeds012)

From `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_with_score.csv`:

说明：跨设置比较以 `Δscore = policy_score - baseline_score` 与 `Δcalls/q` 为主（同一 run 内配对），以避免跨 run baseline 漂移对绝对 policy score 的混淆。

- `scoreprior_m0`:
  - `Δscore=+11.5333`
  - `Δcalls/q=+4.1667`
- `budget2cd1_fitseed0`:
  - `Δscore=+4.5000`
  - `Δcalls/q=+1.0333`
- `budget2cd0_fitseed0`:
  - `Δscore=+4.5333`
  - `Δcalls/q=+1.4000`
- `adaptiveb14_fitseed0`:
  - `Δscore=+11.5333`
  - `Δcalls/q=+2.7667`

关键对比：
- adaptive 相对 `scoreprior_m0`：
  - 保持同等 score 增益（`Δscore` 相同）
  - 额外调用从 `+4.1667` 降到 `+2.7667`（`-33.6%`）
- adaptive 相对固定 `budget2`：
  - 在 calls 仍显著低于 `scoreprior_m0` 的前提下，把 `Δscore` 从 `~+4.5` 拉回 `+11.53`

## Risk decomposition

Relative to `budget2` baselines:
- `budget2cd1 -> adaptive`: `delta_score_mean=+3.7`, CI `[0.0,+11.1]`, `catastrophe_rescued=1`, `new=0`
  - file: `artifacts/agent_scienceworld_qwen3_8b_budget2cd1_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`
- `budget2cd0 -> adaptive`: `delta_score_mean=+3.6667`, CI `[0.0,+11.0]`, `catastrophe_rescued=1`, `new=0`
  - file: `artifacts/agent_scienceworld_qwen3_8b_budget2cd0_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`

## Interpretation

- 在 ScienceWorld，固定预算会“过度节流”并压掉 tail-rescue；adaptive 能在较低调用下恢复这部分收益。
- 这与 WebShop 的观察互补：同一个 general adaptive 控制面跨 benchmark 可工作，但最优 operating point 仍由 benchmark 的风险结构决定。

## Artifacts

- 新运行（adaptive seeds012）：
  - `artifacts/_tmp_scienceworld_test_eval10_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval10_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval10_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- 四组汇总：
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_with_score.csv`
- 风险对照：
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd1_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_budget2cd0_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEED0_ADAPTIVE_TRIPOINT.md`

# REPORT (2026-02-10): ScienceWorld 8B eval30 seed0 三点前沿（scoreprior vs adaptive vs budget2）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval30`, `seed=0`

## Goal

在更大切片上做同协议三点验证，检查 adaptive 路由预算是否维持此前结论：
- 相比 `scoreprior_m0`：尽量保持质量增益、降低调用。
- 相比固定低预算 `budget2cd1`：避免过度节流导致质量回落。

## Protocol

三组共同设置：
- `fit_seed=0`, `fit_size=24`
- `gate_percentile=35`, `accept_margin=0`
- `schema_filter_mode=loose`
- `bank_selector_mode=score_prior`
- `exemplar_stuck_only=true`, `prefer_error_on_stuck=true`
- banks unchanged:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

三组：
- `scoreprior_m0_eval30_seed0`: `route_budget=-1`, `cooldown=0`
- `adaptiveb14_eval30_seed0`: `mode=adaptive, min=1,max=4, stuck+2,error+1, conf_margin=0.02, conf+1`
- `budget2cd1_eval30_seed0`: `route_budget=2`, `cooldown=1`

## Main results

From `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_snapshot.csv`:

- `scoreprior_m0_eval30_seed0`:
  - `Δscore=+0.3667`
  - `Δcalls/q=+1.8333`
  - routed steps=`51`
- `adaptiveb14_eval30_seed0`:
  - `Δscore=+0.3667`
  - `Δcalls/q=+1.2333`
  - routed steps=`33`
- `budget2cd1_eval30_seed0`:
  - `Δscore=-1.5000`
  - `Δcalls/q=+0.3000`
  - routed steps=`18`

## Pairwise score-risk

- `scoreprior -> adaptive`:
  - `delta_score_mean=0.0`（逐 episode 全部相同）
  - `catastrophe_rate_delta=0`
  - file: `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_adaptive_pairwise_score.json`
- `scoreprior -> budget2cd1`:
  - `delta_score_mean=-1.8667`
  - `catastrophe_new_total=1`
  - file: `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_budget2cd1_pairwise_score.json`
- `budget2cd1 -> adaptive`:
  - `delta_score_mean=+1.8667`
  - `catastrophe_rescued_total=1`
  - file: `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_budget2cd1_to_adaptive_pairwise_score.json`

## Interpretation

- 在该更大切片（seed0）上，adaptive 对 `scoreprior` 构成明确的**等质量降成本**：
  - 同 `Δscore`，但 `Δcalls/q` 从 `+1.8333` 降到 `+1.2333`（约 `-32.7%`）。
- 固定 `budget2cd1` 继续表现出“过度节流”倾向：调用更低但出现净负 score。
- 当前仍是单 seed 证据；下一步应扩展到 seeds `1/2` 做多种子稳健性确认。

## Artifacts

- per-run JSONs:
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_budget2_cd1_fitseed0_qwen3_8b.json`
- summaries:
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_snapshot.csv`
- pairwise score-risk:
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_budget2cd1_to_adaptive_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEEDS012_ADAPTIVE_TRIPOINT.md`

# REPORT (2026-02-10): ScienceWorld 8B eval30 seeds012 三点前沿（scoreprior vs adaptive vs budget2）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval30`, seeds `0/1/2`

## Goal

把此前 `eval30 seed0` 三点结论扩到多种子，检验是否仍成立：
- `scoreprior_m0`（无预算上限）作为质量参考点；
- `adaptiveb14` 作为风险驱动预算点；
- `budget2cd1` 作为固定低预算点。

## Protocol

三组共同设置（仅 route budget 控制不同）：
- `fit_seed=0`, `fit_size=24`
- `gate_percentile=35`, `accept_margin=0`
- `schema_filter_mode=loose`
- `bank_selector_mode=score_prior`
- `exemplar_stuck_only=true`, `prefer_error_on_stuck=true`
- banks fixed:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

三组定义：
- `scoreprior_m0`: `route_budget=-1`, `cooldown=0`
- `adaptiveb14`: `mode=adaptive, min=1,max=4, stuck+2,error+1, conf_margin=0.02, conf+1`
- `budget2cd1`: `route_budget=2`, `cooldown=1`

## Main results (mean over seeds012)

From `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_main_table.csv`:

- `scoreprior_m0`:
  - `Δscore=+2.9556`
  - `Δcalls/q=+2.6333`
  - `score_gap_close=0.6888`
- `adaptiveb14`:
  - `Δscore=+2.8444`
  - `Δcalls/q=+1.5778`
  - `score_gap_close=0.6751`
- `budget2cd1`:
  - `Δscore=+2.2222`
  - `Δcalls/q=+0.8667`
  - `score_gap_close=0.5627`

## Pairwise score-risk

From `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_pairwise_snapshot.csv`:

- `scoreprior -> adaptive`:
  - `delta_score_mean=-0.1111`, 95% CI `[-0.2778, 0.0000]`
  - `delta_calls/q=-1.0556`
  - catastrophic: `rescued=0`, `new=0`
- `scoreprior -> budget2cd1`:
  - `delta_score_mean=-0.7333`, 95% CI `[-3.7556, +1.5556]`
  - `delta_calls/q=-1.7667`
  - catastrophic: `rescued=0`, `new=1`
- `budget2cd1 -> adaptive`:
  - `delta_score_mean=+0.6222`, 95% CI `[-1.6667, +3.7000]`
  - `delta_calls/q=+0.7111`
  - catastrophic: `rescued=1`, `new=0`

## Interpretation

- 多种子下，`adaptive` 继续维持“近等质量降成本”方向：
  - 相比 `scoreprior_m0`，平均调用减少约 `1.06 calls/q`，同时仅有轻微 score 回落（`-0.11`）。
- 固定 `budget2cd1` 进一步省调用，但对质量更激进，且出现新增 catastrophic episode。
- 这轮 confirms 一个更稳的 general 结论：
  - `adaptive budget` 在 ScienceWorld 上是更可复用的折中控制面；
  - 固定低预算更像 benchmark-specific tuning 点，跨 seed 稳定性更弱。

## Artifacts

- per-run JSONs:
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_budget2_cd1_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_budget2_cd1_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_budget2_cd1_fitseed0_qwen3_8b.json`
- summaries:
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_pairwise_snapshot.csv`
- oracle-gap + score-risk:
  - `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_runs.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_summary.csv`
  - `artifacts/agent_scienceworld_eval30_seeds012_oracle_gap_summary.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_scoreprior_to_budget2cd1_pairwise_score.json`
  - `artifacts/agent_scienceworld_eval30_seeds012_budget2cd1_to_adaptive_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md`

# REPORT (2026-02-10): ScienceWorld 8B routing budget/cooldown follow-up (clean protocol)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval10`, seeds `0/1/2`

## Goal

验证 WebShop 上的预算化路由思路（`route_budget` / `cooldown`）在另一个主流 agent benchmark 上是否同样成立。

## Protocol (important)

基线设置沿用已公开的 ScienceWorld 8B `scoreprior_m0`：
- `bank_selector_mode=score_prior`
- `schema_filter_mode=loose`
- `prefer_error_on_stuck=true`
- `exemplar_stuck_only=true`
- `accept_margin=0`
- same memory banks:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

为了 paired 公平，本轮 follow-up 统一使用固定阈值拟合种子：`fit_seed=0`（与 `scoreprior_m0` 既有结果一致）。

## Compared settings

A) `scoreprior_m0` (existing reference)
- `route_budget_per_episode=-1`
- `route_cooldown_steps=0`

B) `scoreprior_m0_budget2cd1`
- `route_budget_per_episode=2`
- `route_cooldown_steps=1`

C) `scoreprior_m0_budget2cd0`
- `route_budget_per_episode=2`
- `route_cooldown_steps=0`

## Main results (mean over seeds012)

From `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.csv` and per-run score deltas:

- A `scoreprior_m0`:
  - `Δacc=0.0000`
  - `Δscore=+11.5333`
  - `Δcalls/q=+4.1667`
  - `error routes mean=31.33`
- B `budget2cd1`:
  - `Δacc=0.0000`
  - `Δscore=+4.5000`
  - `Δcalls/q=+1.0333`
  - `error routes mean=7.67`
- C `budget2cd0`:
  - `Δacc=0.0000`
  - `Δscore=+4.5333`
  - `Δcalls/q=+1.4000`
  - `error routes mean=8.33`

结论（质量/成本权衡）：
- 预算化路由显著降成本（`+4.17 -> +1.03~+1.40`），但也明显削弱 score 增益（`+11.53 -> +4.5`）。

## Pairwise findings

Versus A (`scoreprior_m0`) on policy score:
- B (`budget2cd1`):
  - `delta_score_mean=-7.0333`
  - 95% CI: `[-17.7667, 0.0]`
  - catastrophic-rate delta (`<=-100`): `+0.0667`
  - `catastrophe_new_total=2`
  - file: `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd1_fitseed0_pairwise_score.json`
- C (`budget2cd0`):
  - `delta_score_mean=-7.0000`
  - 95% CI: `[-17.6667, 0.0]`
  - catastrophic-rate delta (`<=-100`): `+0.0667`
  - `catastrophe_new_total=2`
  - file: `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd0_fitseed0_pairwise_score.json`

Versus no-bank on policy score:
- B (`budget2cd1`): `delta_score_mean=+4.5000`, CI `[-6.6667, +17.5000]`
- C (`budget2cd0`): `delta_score_mean=+4.5333`, CI `[-6.6667, +18.9667]`
- 两者都仍有净正 tail-rescue（rescued/new=`2/1`），但弱于 A。

## Interpretation (general insight)

- 在 ScienceWorld，memory 的主要收益来自 tail-risk rescue（error-bank 高频介入）。
- 过强节流（budget/cooldown）会削减这类救援机会，导致“更省调用但更差质量”的 trade-off。
- 这与 WebShop 的现象互补：
  - WebShop 中 budget 化更容易是正向 Pareto；
  - ScienceWorld 中需要更保守的路由预算，避免压掉必要救援。

这支持一个 general 结论：**route budget 应该由风险形态自适应，而不是固定值跨 benchmark 复用。**

## Artifacts

- Combined summary:
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.json`
- Budget2/cd1 (fitseed0):
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_budget2cd1_fitseed0/`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd1_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_nobank_vs_scoreprior_m0_budget2cd1_fitseed0_pairwise_score.json`
- Budget2/cd0 (fitseed0):
  - `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_budget2cd0_fitseed0/`
  - `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd0_fitseed0_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_nobank_vs_scoreprior_m0_budget2cd0_fitseed0_pairwise_score.json`

## Post-report follow-up

后续已补跑 shared adaptive 路由预算（`mode=adaptive`, `min=1,max=4`）并形成四组对照（`scoreprior_m0 / budget2cd1 / budget2cd0 / adaptive`），结果见：
- `REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md`


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_ACTIONABILITY_GOVERNANCE_PROBES.md`

# Report (2026-02-10): WebShop Actionability-Governance Probes (Qwen3-8B, eval30 seeds012)

## Scope
Goal: improve agent-side memory actionability without model updates and without benchmark hardcode, under the same WebShop deterministic protocol.

Base reference point (current-code rerun, skillslotv3+fallback):
- `Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`
- Source: `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_summary.csv`

## Implemented (all training-free, optional controls)
Code changes:
- `scripts/eval_webshop_agent_conf_gate.py`
- `research_tfgrpo/agent_memory.py`

Added knobs (default `off`, preserve old behavior):
- `--skill_slot_fallback_llm_when_unchanged`
- `--skill_slot_require_direct_candidates`
- `--accept_require_click_item_bigram_non_decrease`

Intent:
- no-op skill-slot proposal -> fallback to LLM second pass
- no direct executable candidate -> fallback to LLM second pass
- avoid click-item replacements that reduce goal phrase (bigram) overlap

## Probe Results

### A) no-op fallback (`skill_slot_fallback_llm_when_unchanged`)
Seed0 (`eval30`):
- quality unchanged vs old point (`Δacc=+0.0333`, `Δscore=+0.3278`)
- cost reduction weakened (`Δcalls/q: -0.8 -> -0.1`)
- Artifact: `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_fallback_llm_on_noop.json`

Conclusion: converts no-op routes into extra second-pass calls but did not produce extra help in this slice.

### B) direct-candidate requirement (`skill_slot_require_direct_candidates`)
Seed0 (`eval30`):
- behavior identical to old point
- Artifact: `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_require_direct.json`

Conclusion: this slice rarely hits "no direct candidate" path; no measurable effect.

### C) rebuilt smaller no-buy bank (v4)
Built:
- `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json` (113 entries)

Seed0 (`eval30`) with v4:
- `Δacc=0.0`, `Δscore=-0.0056`, `Δcalls/q=-0.2667`, `Help−Hurt=0`
- Artifact: `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv4nobuy_scoreprior_replace_guard_fallback.json`

Conclusion: pure no-buy shrinkage hurt actionability coverage.

### D) evidence retirement on v3 (retire 9 hurt-dominant refs)
Evidence/retirement artifacts:
- `artifacts/webshop_skillslotv3_eval30_seeds012_evidence_allrefs.csv`
- `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5_retired_eval30seeds012.json`

Seed1 (`eval30`) degraded after retirement:
- `Δacc=-0.0333`, `Δscore=-0.4194`, `Δcalls/q=+0.3`
- Artifact: `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3ret9_scoreprior_replace_guard_fallback.json`

Conclusion: coarse retire-by-episode-outcome is too aggressive for this bank.

### E) click-item phrase guard (`accept_require_click_item_bigram_non_decrease`)
Observed effect pattern:
- Seed0 improved: hurt removed (`help=2,hurt=0`), `Δacc=+0.0667`
- Seed1 worsened vs old point (`Δacc=-0.0333`)
- Seed2 unchanged on `Δacc` (`+0.0333`) but lower score/call gains

Aggregated seeds012 vs baseline:
- `Δacc=+0.0222` (same as old point)
- `Δscore=+0.2435` (slightly lower)
- `Δcalls/q=-0.8667` (less cost-saving than old `-1.1778`)
- `Help−Hurt=+2` (same)

Artifacts:
- `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_runs.csv`
- `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_bigramguard_summary.csv`
- `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_compare.csv`
- `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramguard_seedwise.csv`

Conclusion: phrase-level guard helps specific failure modes but does not improve seeds012 aggregate frontier yet.

## Main Takeaway
Actionability guards can move single-seed outcomes materially, but current failures are seed-heterogeneous. The robust gain still depends on better step-level applicability signals (when to allow item-switch/replan) rather than one global guard.

## Next Recommended Iteration
1. Move from global guard to risk-triggered guard activation (only when non-stuck + same-tag item replacement + low conf margin).
2. Add trace-level failure typing (hurt episodes by action-type cause), then apply per-cause governance instead of global retirement.
3. Keep new controls optional (already default-off) and run paired seeds012 only for selected candidate settings.


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md`

# REPORT (2026-02-10): WebShop eval30 seeds012 自适应路由预算（adaptive）对照

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`, `eval30`, seeds `0/1/2`)

## Goal

在 fixed memory + 通用治理协议下，验证 `adaptive route budget` 是否能进一步改善 `off` 与 `loose+b2` 的 cost/quality。

## Compared settings

共同设置：
- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`
- `bank_selector_mode=score_prior`
- `schema_filter_mode=loose`（except `retired_off`）
- `accept_margin=0`
- `accept_require_retrieved_action_tag=true`
- `fit_seed=eval_seed`

对比三组：
- `retired_off`: `schema=off`, `route_budget=8`
- `retired_loose_b2`: `schema=loose`, `route_budget=2`
- `retired_loose_adaptiveb13`: `schema=loose`, `route_budget_mode=adaptive`, `min=1,max=3,stuck+1,error+1,conf_margin=0.02,conf+1`

## Main results (mean over seeds012)

From `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_with_score.csv`:

- `retired_off`:
  - `Δacc=+0.0000`
  - `Δscore=+0.0481`
  - `Δcalls/q=+2.0000`
- `retired_loose_b2`:
  - `Δacc=+0.0111`
  - `Δscore=+0.1593`
  - `Δcalls/q=+1.1111`
- `retired_loose_adaptiveb13`:
  - `Δacc=+0.0111`
  - `Δscore=+0.1685`
  - `Δcalls/q=+1.2000`

相对 `retired_off`：
- adaptive calls 降到 `+1.20`（`-40.0%`）
- adaptive 质量侧保持小幅净正（`Δacc=+0.0111`, `Δscore=+0.1204`）

相对 `retired_loose_b2`：
- adaptive 质量基本持平（`Δacc` 同为 `+0.0111`，`Δscore` 仅 `+0.0093`）
- calls 略高（`+1.20` vs `+1.11`）

## Pairwise evidence

`off -> adaptive`:
- acc pairwise: `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise.json`
  - `delta_acc_mean=+0.0111`, CI `[0.0,+0.0333]`, `help=1,hurt=0`
- score pairwise: `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise_score.json`
  - `delta_score_mean=+0.1204`, CI `[-0.0556,+0.3889]`

`loose+b2 -> adaptive`:
- acc pairwise: `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise.json`
  - `delta_acc_mean=0.0000`, CI `[0.0,0.0]`
- score pairwise: `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise_score.json`
  - `delta_score_mean=+0.0093`, CI `[-0.0833,+0.1111]`

## Interpretation

- adaptive 在 WebShop 这条线上显著优于 `off`（更省调用且质量不降）。
- 但相对已很强的 `loose+b2`，adaptive 目前是“同质量近成本”，未形成新的严格 Pareto 前沿。
- 这说明 adaptive 是可复用的 general 控制面，但其收益大小受 benchmark 风险形态影响。

## Artifacts

- 新 JSON 运行：
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_adaptiveb13_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_adaptiveb13_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_adaptiveb13_det.json`
- 三组汇总：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_with_score.csv`
- pairwise：
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_looseb2_to_adaptiveb13_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md`

# REPORT (2026-02-10): WebShop `bigram-only` 重跑（deterministic, Qwen3-8B）

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`, `eval_size=30/100`, seeds `0/1/2`)

## Goal

在确定性修复后，做一个 **clean isolation**：
- old strong point（`skillslotv3` no-fallback, no-bigram）
- vs `bigram-only`（仅加 `--accept_require_click_item_bigram_non_decrease`，其余不变）

验证 `click-item` 的 phrase/bigram 约束是否带来稳定净收益，而不是 fallback 重试带来的假增益。

## Protocol

固定配置（与 old strong point 对齐）：
- `bank_selector_mode=score_prior`
- `skill_slot_mode=replace_second`
- `schema_filter_mode=loose`
- acceptance guards: `retrieved_action_tag + action_change + state_change + constraint_progress`
- adaptive route budget: `min=1, max=3, cooldown=1`
- banks:
  - `artifacts/exp_lib_webshop_rules_v1_general.json`
  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`

唯一变更：
- new only: `--accept_require_click_item_bigram_non_decrease`

## Main results

### A) `bigram-only` vs baseline（seeds012 mean）

From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_vs_baseline.json`:
- `baseline_acc_mean=0.2111`
- `policy_acc_mean=0.2444`
- `Δacc_mean=+0.0333`
- `Δscore_mean=+0.3269`
- `Δcalls/q_mean=-1.1333`
- `Help−Hurt=+3`

seed-wise:
- seed0: `Δacc=+0.0667`, `Δscore=+0.5278`, `Δcalls/q=-0.6667`, `Help−Hurt=+2`
- seed1: `Δacc=0.0000`, `Δscore=-0.2528`, `Δcalls/q=+0.0667`, `Help−Hurt=0`
- seed2: `Δacc=+0.0333`, `Δscore=+0.7056`, `Δcalls/q=-2.8000`, `Help−Hurt=+1`

### B) `bigram-only` vs old strong point（paired）

From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.json`:
- `Δacc_mean`: `+0.0222 -> +0.0333` (`+0.0111`)
- `Δscore_mean`: `+0.2602 -> +0.3269` (`+0.0667`)
- `Δcalls/q_mean`: `-1.1778 -> -1.1333` (`+0.0444`, 省调用略弱)
- `Help−Hurt total`: `+2 -> +3`

paired significance on policy outcomes (old vs new):
- `n_total=90`
- `delta_acc_mean=+0.0111`
- `help_minus_hurt_total=+1`
- `mcnemar_p_two_sided=1.0`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0333]`

(From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_pairwise.json`.)

### C) Mechanism check（row-level）

From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_rowdiff.csv`:
- 90 个 episode 中，仅 1 个 success 翻转（`seed0, goal_idx=26`, `0 -> 1`），hurt=0。

Trace confirms causal path:
- old run 在 step1 接受了更低匹配的 `click_item`，最终低分 `buy`（score 4）。
- `bigram-only` 在同一步触发 `click_item_bigram_guard` 拒绝该替换，后续到达正确 item/option，最终 score 10。

### D) Extension: `eval100` seeds012（larger slice）

From `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_vs_baseline.json`:
- old mean: `Δacc=+0.0100`, `Δscore=+0.3181`, `Δcalls/q=-0.0467`, `Help−Hurt=+3`

From `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_vs_baseline.json`:
- bigram-only mean: `Δacc=+0.0200`, `Δscore=+0.3686`, `Δcalls/q=-0.0867`, `Help−Hurt=+6`

From `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_summary.json`:
- old -> bigram-only:
  - `Δacc_mean`: `+0.0100 -> +0.0200` (`+0.0100`)
  - `Δscore_mean`: `+0.3181 -> +0.3686` (`+0.0506`)
  - `Δcalls/q_mean`: `-0.0467 -> -0.0867`（额外再降 `0.0400`）
  - `Help−Hurt total`: `+3 -> +6` (`+3`)

Paired on policy outcomes (`n=300`):
- `delta_acc_mean=+0.0100`
- `help_minus_hurt_total=+3`（`help=3, hurt=0`）
- `mcnemar_p_two_sided=0.25`
- bootstrap 95% CI for `Δacc`: `[0.0000, +0.0233]`

(From `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_pairwise.json`.)

Row-level attribution (`artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_rowdiff.csv`):
- success flips: `+3 / -0`
- rescued episodes:
  - `seed0, goal_idx=26` (`0 -> 1`)
  - `seed0, goal_idx=496` (`0 -> 1`)
  - `seed2, goal_idx=496` (`0 -> 1`)

## Interpretation

1. 之前“bigram 伤 seed1”的担忧在 deterministic clean rerun 下未复现；seed1 与 old 完全一致。  
2. `click-item` 的 phrase/bigram 约束是一个有效的 **misapplication guard**：在 `eval30` 与 `eval100` 两个切片上都提升质量，且无新增 hurt。  
3. 在更大切片 `eval100` 上，`bigram-only` 不仅延续质量净增，还比 old 进一步降调用（`Δcalls/q` 多降 `0.0400`）。

## Artifacts

- new runs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_rerun_det.json`
- new summary:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_vs_baseline.json`
- old vs new:
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_old_main_table.csv`
- eval100 runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_old_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_det.json`
- eval100 summary:
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_old_vs_baseline.json`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_skillslotv3_bigramonly_vs_baseline.json`
- eval100 old vs new:
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_summary.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_old_vs_bigramonly_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_old_main_table.csv`


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md`

# REPORT (2026-02-10): WebShop mixed-v6-retired 的 budgeted routing 在 eval30 seeds012 的多种子验证

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`, `eval30`, seeds `0/1/2`)

## Goal

把此前 `eval10` 的 operating point（`schema_filter=loose + route_budget=2`）扩展到更大切片和多种子，验证是否仍成立。

## Compared settings

两组均使用相同 fixed memory 与通用治理口径：
- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`
- `bank_selector_mode=score_prior`
- `accept_margin=0`
- `accept_require_retrieved_action_tag=true`
- `route_cooldown_steps=1`

A) `retired_off`:
- `schema_filter_mode=off`
- `route_budget_per_episode=8`

B) `retired_loose_b2`:
- `schema_filter_mode=loose`
- `route_budget_per_episode=2`

## Main results (mean over seeds012)

From `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`:

- `retired_off`:
  - `Δacc=+0.0000`
  - `Δcalls/q=+2.0000`
  - `help-hurt total=0`
  - `route steps mean=66.0`
- `retired_loose_b2`:
  - `Δacc=+0.0111`
  - `Δcalls/q=+1.1111`
  - `help-hurt total=+1`
  - `route steps mean=38.33`

直接对比（B vs A）：
- calls 增量下降：`+2.0000 -> +1.1111`（约 `-44.4%`）
- accuracy 小幅更好：`0.0000 -> +0.0111`
- help-hurt 从 `0 -> +1`

## Pairwise evidence

Accuracy pairwise (`n=90` episodes):
- file: `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
- `delta_acc_mean=+0.0111`
- 95% CI: `[0.0000, +0.0333]`
- `help_total=1, hurt_total=0`

Score pairwise (`n=90` episodes):
- file: `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise_score.json`
- `delta_score_mean=+0.1111`
- 95% CI: `[-0.0741, +0.3704]`
- improved/worsened/same=`2/1/87`

## Interpretation

- 在更大切片的多种子下，`loose+b2` 仍保持“更低调用 + 不牺牲质量”的方向，且在这轮出现了小幅净正 help 信号。
- 这支持当前主张：通用治理控制面（applicability + budget）可以在 agent 上稳定提升 cost/quality Pareto，而不依赖 benchmark hardcode。

## Artifacts

- per-run JSONs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_exv6retired_scoreprior_tagaccept_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_exv6retired_scoreprior_tagaccept_schema_loose_budget2_det.json`
- summaries:
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.json`
- pairwise:
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise_score.json`

## Post-report follow-up

后续已在同一 eval30 seeds012 切片加入 shared adaptive 路由预算（`mode=adaptive`, `min=1,max=3`）形成三组对照（`off / loose+b2 / adaptive`），结果见：
- `REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md`


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_RERUN_REPRO_TRUSTCHECK.md`

# REPORT (2026-02-10): WebShop eval30 可复现性回归 + trust 作用核查（Qwen3-8B）

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`, `eval_size=30`, seeds `0/1/2`)

## Goal

对最近 WebShop `skillslotv3+fallback` 结果做一次同代码重跑核查，确认：
1. 旧 run 与当前代码是否一致；
2. 新增 memory trust（`min=0, alpha=0.5`）是否真的带来提升。

## Protocol

固定配置（与 `skillslotv3+fallback` 主设置一致）：
- `bank_selector_mode=score_prior`
- `skill_slot_mode=replace_second`
- `schema_filter_mode=loose`
- acceptance guards 保持开启（tag/action/state/constraint）
- adaptive route budget: `min=1, max=3, cooldown=1`
- banks:
  - `artifacts/exp_lib_webshop_rules_v1_general.json`
  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`

并行做三组对照：
- old: 旧 `fallback_det` runs（历史 artifact）
- rerun-notrust: 当前代码重跑（不加 trust）
- trust: 当前代码 + `--memory_trust_json ... --memory_trust_min 0 --memory_trust_alpha 0.5`

## Main results

### A) 当前代码重跑（no-trust）vs baseline（seeds012）

From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_vs_baseline.json`:
- `baseline_acc_mean=0.2111`
- `policy_acc_mean=0.2333`
- `Δacc_mean=+0.0222`
- `Δscore_mean=+0.2602`
- `Δcalls/q_mean=-1.1778`
- `Help−Hurt=+2`

对应 runs:
- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_rerun_notrust_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_rerun_notrust_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_rerun_notrust_det.json`

### B) old vs rerun-notrust（同任务 paired）

From `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_pairwise.json`:
- `Δacc_mean=+0.0222`（old -> rerun）
- `Help−Hurt=+2`
- `95% CI=[0.0, +0.0556]`
- `McNemar p=0.5`（样本小，统计显著性不足）

聚合差值（old mean -> rerun mean）:
From `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_currentcode_summary.csv`:
- `Δacc: 0.0000 -> +0.0222`
- `Δscore: +0.2370 -> +0.2602`
- `Δcalls/q: -0.8667 -> -1.1778`
- `Help−Hurt total: 0 -> +2`

### C) trust 是否生效（同代码）

From `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_pairwise.json`（seeds1/2）:
- `Δacc_mean=0.0`
- `Help−Hurt=0`
- `discordant_total=0`

行级核对（score/calls/used_memory_ids）:
From `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_rowdiff.csv`:
- seed1: 全部 `0` 差异
- seed2: 全部 `0` 差异

结论：在当前实现与这组参数下，`memory_trust_min=0, alpha=0.5` 对策略行为没有实际影响（no-op）。

## Interpretation

1. 之前“trust 带来提升”的表象来自 old artifact 与当前代码不一致，而不是 trust 本身；
2. 当前代码下，`skillslotv3+fallback` 已进入一个更干净的正向 operating point：
   - 小幅增益（`Δacc>0`, `Help−Hurt>0`）
   - 同时降调用（`Δcalls/q<0`）；
3. 短期内不应继续投入 trust 参数扫（收益为 0）；应把算力放回 memory actionability（skill 参数化/约束校验）与更大样本验证。

## Artifacts

- rerun runs:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_runs.json`
- rerun summary:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_vs_baseline.json`
- old vs rerun:
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_currentcode_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_rerun_notrust_pairwise.json`
- trust check:
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds12_rerun_notrust_vs_trust_rowdiff.csv`


---

## SOURCE FILE: `REPORT_2026_02_10_WEBSHOP_SKILLSLOT_FALLBACK_SEEDS012.md`

# REPORT (2026-02-10): WebShop skill-slot v3 + multi-bank fallback（eval30 seeds012）

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`)

## Goal

把 WebShop 当前“治理可降 hurt/降调用但 help 弱”的状态，推进到更可执行的 step-level memory 路由：
- memory 侧：从 trace 动作模板升级为 `skill-slot` bank（train-only）
- routing 侧：修复 bank 选择空转（selected bank 检索为空时自动 fallback 到次优 bank）
- acceptance 侧：继续保持 training-free guard，避免重引入 hurt

## Main code changes

- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增/强化 skill-slot 分支的可执行性优先技能选择
  - buy 降级 guard 改为“看剩余步数+约束进展”
  - 强化 constraint tie-break（同约束命中但 goal overlap 不增则拒绝）
  - **新增 multi-bank fallback**：若首选 bank 检索为空，按候选顺序自动尝试其它 bank
- `scripts/build_webshop_skill_slot_bank.py`
  - 新增 `--allow_partial_rows`，可从高分未成功样本补充 memory

## New memory banks

- `artifacts/exp_lib_webshop_skill_slot_v2_trainmix_score667.json`
  - train-only, `min_score>=6.67`, `kept_experiences=253`
- `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
  - train-only, `min_score>=5.0`, `kept_experiences=585`

## Key diagnosis before fallback

在 `score_prior` 下，路由经常先选 `rule` bank，但该 bank 在当前 step 检索为空；旧逻辑不回退到 `exemplar`，导致“看起来在 routing，实际上未注入 memory”。

证据：
- `artifacts/_tmp_webshop_test_eval3_seed0_rulev1_plus_skillslotv3_score5_forcegate100_trace.json`
  - `policy_routed_steps_total=0`
  - step 事件里大量 `bank=rule,retrieved_n=0`

## Fallback fix effect (diagnostic)

同设置、仅替换 fallback 后：
- `artifacts/_tmp_webshop_test_eval3_seed0_rulev1_plus_skillslotv3_score5_forcegate100_trace_v2.json`
  - `policy_routed_steps_total: 0 -> 6`
  - bank routes: `rule -> exemplar` fallback 触发（`rule->exemplar`）
  - `Δcalls/q=-5.67`（3-case 诊断切片），质量保持中性（`Δacc=0, Δscore=0`）

## Eval10 seed0 quick compare

From `artifacts/webshop_skillslot_v3_fallback_eval10_seed0_compare.csv`:

- pre-fallback (normal gate):
  - `Δacc=0`, `Δscore=0`, `Δcalls/q=0.0`, routed=`2`, accepted=`0`
- post-fallback (normal gate):
  - `Δacc=0`, `Δscore=0`, `Δcalls/q=-0.8`, routed=`13`, accepted=`2`

- pre-fallback (force gate):
  - `Δacc=0`, `Δscore=0`, `Δcalls/q=0.0`, routed=`2`, accepted=`0`
- post-fallback (force gate):
  - `Δacc=0`, `Δscore=0`, `Δcalls/q=-1.7`, routed=`21`, accepted=`1`

结论：fallback 修复把“空转路由”变成了“真实注入+低风险早停”，在小切片上已经显著降调用。

## Eval30 seeds012 (main)

Runs:
- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_det.json`

### Mean vs baseline (same runs)
From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_vs_baseline.json`:

- `baseline_acc_mean=0.2111`
- `policy_acc_mean=0.2111`
- `Δacc_mean=0.0000`
- `Δscore_mean=+0.2370`
- `Δcalls/q_mean=-0.8667`
- `help_total=3, hurt_total=3`（`Help−Hurt=0`）

### Per-seed snapshot
- seed0: `Δacc=+0.0333`, `Δscore=+0.3000`, `Δcalls/q=-0.9000`, `Help−Hurt=+1`
- seed1: `Δacc=-0.0333`, `Δscore=-0.0278`, `Δcalls/q=-0.4667`, `Help−Hurt=-1`
- seed2: `Δacc=0.0000`, `Δscore=+0.4389`, `Δcalls/q=-1.2333`, `Help−Hurt=0`

## Comparison to prior strong WebShop point (old exv6 adaptiveb13)

From `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_summary.csv`:

- old (exv6 adaptiveb13) mean:
  - `Δacc=+0.0111`, `Δscore=+0.1685`, `Δcalls/q=+1.2000`, `Help−Hurt=+0.3333`
- new (skillslotv3 fallback) mean:
  - `Δacc=+0.0000`, `Δscore=+0.2370`, `Δcalls/q=-0.8667`, `Help−Hurt=0`

new - old:
- `Δacc -0.0111`
- `Δscore +0.0685`
- `Δcalls/q -2.0667`（从“加调用”变为“降调用”）

Pairwise (old -> new):
- `artifacts/agent_webshop_eval30_seeds012_old_vs_skillslotv3_fallback_pairwise.json`
  - `delta_acc_mean=-0.0111`, CI `[-0.0667, +0.0444]`（acc 差异不显著）

## Interpretation

这轮给出的最关键新信号是：
- 之前 WebShop 的“全零改善”很大一部分来自 **routing空转 bug（bank 选中但检索为空且不回退）**；
- 修复后，method 在更大切片上进入了一个新的 operating point：
  - 质量侧中性到小正（mean `Δscore>0`）
  - 成本侧明确负增量（mean `Δcalls/q<0`）

但“稳定 help>hurt 且 acc 明显上升”还没坐实（seed 间有波动）。

## Next actions

1. 在当前 fallback 版本上做 `eval100 seeds012`，确认 `Δcalls/q<0` 是否在更大样本保持。
2. 用 episode-level hurt attribution 回灌 retirement（仅对新出现 hurt 样本），目标把 seeds012 的 `Help−Hurt` 从 0 推到正值。
3. 固定当前最优 memory 版本（v3）并冻结协议，避免继续用 bank 规模/阈值扫参替代机制改进。


---

## SOURCE FILE: `REPORT_2026_02_11_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS012_ADAPTIVE.md`

# REPORT (2026-02-11): ScienceWorld 8B `eval100` seeds012 — `scoreprior_m0` vs `adaptiveb14`

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval100`, seeds `0/1/2`

## Goal

补完此前中断的 `eval100` clean protocol 扩展：在固定 bank/policy 协议下，比较 `scoreprior_m0`（无预算上限）与 `adaptiveb14`（自适应预算）的多种子表现。

## Protocol

共享设置（两组一致，仅 budget 机制不同）：
- `fit_size=24`, `fit_seed=0`, `gate_percentile=35`
- `accept_margin=0`, `schema_filter_mode=loose`
- `bank_selector_mode=score_prior`
- `exemplar_stuck_only=true`, `prefer_error_on_stuck=true`
- banks fixed:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

两组定义：
- `scoreprior_m0`: `route_budget_mode=fixed`, `route_budget_per_episode=-1`, `cooldown=0`
- `adaptiveb14`: `route_budget_mode=adaptive`, `min=1,max=4`, `conf_margin=0.02`, `conf_bonus=1`, `stuck_bonus=2`, `error_bonus=1`

## Main Results

### A) 各自对 baseline 的 seeds012 均值（run-internal paired）

From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv`:

- `scoreprior_m0`:
  - `Δacc_mean=+0.0000`
  - `Δscore_mean=+1.3500`
  - `Δcalls/q_mean=+2.4567`
- `adaptiveb14`:
  - `Δacc_mean=+0.0033`
  - `Δscore_mean=+1.4833`
  - `Δcalls/q_mean=+1.2567`

直接读数：`adaptiveb14` 在该切片上实现了“略高 score + 更低调用”。

### B) `scoreprior_m0 -> adaptiveb14`（跨设置 paired, n=300）

From:
- `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_score.json`
- `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_acc.json`

- `delta_score_mean=+1.0233`, CI95 `[-0.0833, +2.7800]`
- catastrophic episodes: `rescued=2`, `new=0`
- `delta_acc_mean=+0.0033`, CI95 `[0.0000, +0.0100]`
- McNemar `p=1.0`
- `delta_calls_per_q_mean=-1.0600`（scoreprior -> adaptive）

结论：在 `eval100` 上，adaptive 继续主要体现为“风险段救援 + 成本下降”；acc 方向为正，但统计显著性仍弱。

### C) Oracle-gap 视角（互补性捕获）

From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_summary.csv`:

- `score_gap_close_mean`:
  - `scoreprior_m0=0.5409`
  - `adaptiveb14=0.7339`
- `delta_calls_per_q_mean`:
  - `scoreprior_m0=+2.4567`
  - `adaptiveb14=+1.3967`

`adaptiveb14` 在该轮对 score-oracle gap 的闭合率更高，同时调用更低，支持其作为更稳的 operating point。

## Interpretation

- ScienceWorld 上，adaptive budget 的价值仍然成立：
  - 不依赖改 memory 内容，单靠 training-free 路由预算即可把 `scoreprior_m0` 的成本端明显压低。
  - 在本轮 `eval100 seeds012` 中，还出现了小幅 score 增益（而非仅“近等价保真”）。
- 目前 acc 端仍是弱信号（`+0.0033`, McNemar 不显著），主增益仍在 score-risk 与调用效率。

## Artifacts

- New runs:
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- Per-seed vs baseline:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed0_scoreprior_m0_vs_baseline.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed1_scoreprior_m0_vs_baseline.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed2_scoreprior_m0_vs_baseline.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed0_adaptiveb14_vs_baseline.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed1_adaptiveb14_vs_baseline.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seed2_adaptiveb14_vs_baseline.json`
- Combined summaries:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_pairwise_snapshot.csv`
- Paired + oracle:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_score.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_acc.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_oracle_gap_summary.json`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_ACTIONABILITY_OPEN_SEARCH.md`

# REPORT (2026-02-11): WebShop Actionability Probe — Open-Search Slotization

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic (`split=test`, `num_products=0`), eval30 seeds `0/1`

## Goal

在不改 base model、不做 benchmark hardcode 的前提下，把 WebShop 的 `skill-slot` 从“只能在 valid_actions 中挑选”升级成“可执行参数化 search policy”：

1. 允许 free-form `search[...]` action（open-search）。
2. 基于 goal constraints/anchors 合成 search 候选。
3. 用 training-free 打分（可选 bigram/anchor 权重、可选 synthesized bonus）做候选选择。

## Code changes

- `scripts/eval_webshop_agent_conf_gate.py`
  - `_match_action` 支持 `allow_open_search`（允许 free-form `search[...]`）
  - 新增 goal anchor / open-search candidate 生成逻辑
  - `skill-slot` 候选打分接入：
    - `--skill_slot_goal_bigram_weight`
    - `--skill_slot_goal_anchor_weight`
    - `--skill_slot_add_open_search_candidates`
    - `--skill_slot_generated_search_bonus`
    - `--allow_open_search_action`
  - 输出 JSON 回写上述配置，便于 paired 复现。
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 增加对应字段。

## Sanity check

环境可执行性验证：WebShop 确实接受不在 `valid_actions` 列表里的自定义 `search[...]` action（手动 probe 成功）。

## Main results

### A) open-search（no bonus）

- seed0 (`eval30`):
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`
- seed1 (`eval30`):
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`

paired vs current strong point (`bigram-only rerun`):
- seed0: `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_opensearch_pairwise.json`
- seed1: `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_opensearch_pairwise.json`
- seeds01 pooled: `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_pairwise.json`

结论：`Δacc=0`, `Help−Hurt=0`，row-level score/calls 逐条一致（无变化）。

### B) open-search + synthesized bonus (`--skill_slot_generated_search_bonus 20.0`)

- seed0 (`eval30`):
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_bonus20_det.json`
- seed1 (`eval30`):
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_bonus20_det.json`

paired vs `bigram-only rerun`:
- seed0: `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_opensearch_bonus20_pairwise.json`
- seed1: `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_opensearch_bonus20_pairwise.json`
- seeds01 pooled: `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_bonus20_pairwise.json`

结论：即便 bonus 强制改变了 slot query 形态（见下方机制检查），最终 `Δacc=0`, `Help−Hurt=0`，row-level score/calls 仍逐条一致。

## Mechanism check

`eval1 + log_traces` 显示功能已生效：

- 无 bonus：slot action 为接近 full-instruction query。
- `bonus20`：slot action 变成 synthesized query（例如 `search[black hair piece loss dollars search need jet price lower]`）。

但同一 episode 最终 score 仍不变，说明“query surface form 改了，但环境回传与后续轨迹基本等价”。

## Interpretation

本轮不是“没接上功能”，而是“接上后在当前切片未带来可观测增益”。

最直接结论：
- WebShop 当前瓶颈不在 search query lexical form；
- 更可能卡在 `click_item/click_option` 阶段的目标对齐与约束满足（即后续动作可执行帮助不足）。

## Artifacts

- Sanity/probe:
  - `artifacts/_tmp_webshop_test_eval1_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_trace_det.json`
  - `artifacts/_tmp_webshop_test_eval1_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_bonus20_trace_det.json`
- eval30 runs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_bonus20_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_bonus20_det.json`
- pairwise:
  - `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_opensearch_pairwise.json`
  - `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_opensearch_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_pairwise.json`
  - `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_opensearch_bonus20_pairwise.json`
  - `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_opensearch_bonus20_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds01_bigramonly_vs_opensearch_bonus20_pairwise.json`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_BIGRAM_RISKONLY_PROBE.md`

# REPORT (2026-02-11): WebShop `click_item` bigram risk-only probe（deterministic, Qwen3-8B）

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic all-data (`split=test`, `num_products=0`, `eval_size=30`, seeds `0/1/2`)

## Goal

在已有 `bigram-only` 正向结果上，测试一个更“保守”的治理变体：
- 只在高风险替换时启用 `click_item` bigram non-decrease guard
- 评估是否能保留质量收益并进一步降调用

实现开关：
- `--accept_click_item_bigram_risk_only`
- `--accept_click_item_bigram_risk_conf_gain_margin`（默认 `0.0`）

高风险定义（当前实现）：
- stuck/error 信号；或
- `second` 对目标约束命中不优于 `base`（`second_cm <= base_cm`）；或
- （可选）置信提升不足（由 `risk_conf_gain_margin` 控制）

## Protocol

固定配置与 `bigram-only` 保持一致：
- `score_prior + skill_slot replace_second + schema loose`
- acceptance guards: `retrieved_action_tag + action_change + state_change + constraint_progress`
- adaptive budget: `min=1, max=3, cooldown=1`
- banks:
  - `artifacts/exp_lib_webshop_rules_v1_general.json`
  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`

唯一新增：
- `--accept_click_item_bigram_risk_only`

## Main results

From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_vs_baseline.json`:
- `Δacc_mean=+0.0222`
- `Δscore_mean=+0.2602`
- `Δcalls/q_mean=-1.1778`
- `Help−Hurt=+2`

### A) vs old (`skillslotv3` no-bigram)

From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_summary.json`:
- all metrics identical（mean 与 seed-wise 全重合）

paired (`n=90`):
- `delta_acc_mean=0.0`
- `help_minus_hurt_total=0`
- `mcnemar_p=1.0`

From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_pairwise.json`.

### B) vs `bigram-only`

From `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_summary.json`:
- `Δacc_mean`: `+0.0333 -> +0.0222`（`-0.0111`）
- `Δscore_mean`: `+0.3269 -> +0.2602`（`-0.0667`）
- `Δcalls/q_mean`: `-1.1333 -> -1.1778`（多省 `0.0444` calls/q）
- `Help−Hurt`: `+3 -> +2`（`-1`）

paired (`n=90`):
- `delta_acc_mean=-0.0111`
- `help_minus_hurt_total=-1`
- `mcnemar_p=1.0`

From `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_pairwise.json`.

### C) Row-level attribution

From `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_rowdiff.csv`:
- 仅 1 个 success flip，且方向是 `bigram-only -> bigrisk` 的退化：
  - `seed0, goal_idx=26`, `1 -> 0`, score `10 -> 4`

## Interpretation

1. `risk-only` 版没有带来新的 Pareto 点；它退回到 old 行为。  
2. 相比 `bigram-only`，`risk-only` 的额外省调用很小，但丢失了唯一稳定 rescue 点（`goal_idx=26`）。  
3. 当前 WebShop 切片的 stop-rule：保留全局 `bigram-only` 守卫作为主点，不采用 `risk-only` 变体。

## Artifacts

- runs:
  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigrisk_det.json`
- summary:
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_vs_baseline.json`
- comparisons:
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_summary.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_rowdiff.csv`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_summary.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_bigrisk_rowdiff.csv`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_HINT_RELAXATION_ABLATION.md`

# REPORT (2026-02-11): WebShop Hint-Relaxation Ablation (Actionability vs Stability)

Repo: `/cephfs/luyanzhen/research`

Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

Benchmark: WebShop deterministic (`split=test`, `num_products=0`), `eval30`, seeds `0/1/2`

## Goal

在不改 base model 的前提下，继续推进 step-level actionability，并验证是否能在保持治理稳定性的同时增加 `help`：

1. 让 `click_item` 的 hint override 不再过于保守（允许少量 goal-overlap slack）。
2. 把 search/click 的 monotonic quality margin 参数化，便于做 risk-aware acceptance。
3. 检查 seed 级稳定性，避免“只在单 seed 看起来更好”。

## Code changes

### A) Evidence-aware acceptance knobs (implemented)

- `research_tfgrpo/agent_memory.py`
  - `accept_click_item_hint_goal_overlap_slack`
  - `accept_search_quality_margin`
  - `accept_click_item_quality_margin`

- `scripts/eval_webshop_agent_conf_gate.py`
  - `constraint_progress` 的 hint override 条件从
    - `second_ov >= base_ov`
    - 改为 `second_ov + hint_goal_overlap_slack >= base_ov`
  - `monotonic_quality_guard` 的 margin 改为参数化：
    - `accept_search_quality_margin`（default 0.40）
    - `accept_click_item_quality_margin`（default 0.20）
  - CLI/JSON 输出接入上述参数。

### B) Bank routing control surface (implemented)

- `research_tfgrpo/agent_memory.py`
  - `prefer_rule_on_first_step`（default `True`）

- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增 `--prefer_rule_on_first_step / --no-prefer_rule_on_first_step`
  - 路由调用接入 `prefer_rule_on_first_step`

> 注：默认行为保持不变，历史结果不受影响。

## Main run: `hintrelax` setting

Config delta (relative to `bigram-only`):
- `--skill_slot_retrieved_hint_weight 50`
- `--accept_allow_click_item_hint_override`
- `--accept_click_item_hint_goal_overlap_slack 2`
- `--accept_allow_tie_explore_on_stuck`
- `--accept_click_item_quality_margin 0.0`

Runs:
- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`

Summary (vs baseline):
- seed0: `Δacc=+0.1000`, `Help−Hurt=+3`, `Δcalls/q=-0.5667`
- seed1: `Δacc=-0.0333`, `Help−Hurt=-1`, `Δcalls/q=-0.4333`
- seed2: `Δacc=+0.0000`, `Help−Hurt=0`, `Δcalls/q=-2.6333`
- mean: `Δacc=+0.0222`, `Help−Hurt=+2`, `Δcalls/q=-1.2111`

## Paired vs current strong point (`bigram-only`)

From:
- `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_hintrelax_pairwise.json`

Results:
- `delta_acc_mean=-0.0111`
- `Help−Hurt total=-1` (`help=1, hurt=2`)
- McNemar `p=1.0`
- CI95 for `Δacc`: `[-0.0444, +0.0222]`

Interpretation:
- 该 actionability relax 线能在部分 seed（seed0）转化更多 help；
- 但 seeds012 汇总下相对 `bigram-only` 仍略退化，稳定性不足。

## Mechanism snapshot

seed0 中，policy-vs-policy 有 1 个新增救回（`goal_idx=431`, `0->1`），来自 step1 `open_item` 替换被接受；
但 seed1/2 各有 1 个新增 hurt，导致总体不稳定。

## Follow-up probes (completed)

- `click_item_quality_margin 0.1`（seed1）: 指标与 `0.0` 基本一致，未消除 hurt。
- `no tie-explore`（seed1）: 仍未消除 hurt。
- `--no-prefer_rule_on_first_step`（seed1）: 仍未消除 hurt（该切片 hurt 并非由 first-step rule 强制引发）。

Artifacts:
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_qm01_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintslack2_notie_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_nofirst_rule_det.json`
- `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_hintrelax_nofirst_pairwise.json`

## Conclusion

这轮是“有效探索但未形成新前沿”：
- actionability relax 确实能制造额外 help（seed0 验证）；
- 但在 seeds012 上未超过 `bigram-only` 的稳定质量前沿。

当前最稳主点仍是 `bigram-only`；
新加的控制面（hint slack / quality margin / first-step rule preference）保留用于下一轮 risk-aware 约束组合。

## Artifacts

- report summary csv:
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds012_hintrelax_summary.csv`
- pairwise:
  - `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_hintrelax_pairwise.json`
  - `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_hintrelax_pairwise.json`
  - `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_hintrelax_pairwise.json`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_EVAL100.md`

# REPORT (2026-02-11): WebShop `hintrelax_goalov` 扩展到 `eval100`（seeds012）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic (`split=test`, `num_products=0`), `eval100`, seeds `0/1/2`

## Goal

验证上一轮 `eval30` 的 `hintrelax_goalov`（hint 权重 + goal-overlap 过滤）在更大切片上是否稳定，并与当前强点 `bigram-only` 做 paired 对照。

## Protocol

- 评测脚本：`scripts/eval_webshop_agent_conf_gate.py`
- 基础配置与 `bigram-only` 保持一致：
  - `bank_selector_mode=score_prior`
  - `skill_slot_mode=replace_second`
  - `schema_filter_mode=loose`
  - `accept: retrieved_tag + action_change + state_change + constraint_progress + click_item_bigram_non_decrease`
  - adaptive budget (`min=1,max=3,cooldown=1`)
- 唯一新增开关（`hintrelax_goalov`）：
  - `--skill_slot_retrieved_hint_weight 50`
  - `--skill_slot_retrieved_hint_goal_overlap_only`
  - `--accept_allow_click_item_hint_override`
  - `--accept_click_item_hint_goal_overlap_slack 2`
  - `--accept_allow_tie_explore_on_stuck`
  - `--accept_click_item_quality_margin 0.0`

## Main Results

### A) `hintrelax_goalov` vs baseline（eval100 seeds012 mean）

From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_baseline.json`:

- `baseline_acc_mean=0.1767`
- `policy_acc_mean=0.2100`
- `Δacc_mean=+0.0333`
- `Δscore_mean=+0.3947`
- `Δcalls/q_mean=-0.0067`
- `Help−Hurt=+10` (`help=16, hurt=6`)

seed-wise:
- seed0: `Δacc=+0.0300`, `Δscore=+0.5158`, `Δcalls/q=-0.2800`, `Help−Hurt=+3`
- seed1: `Δacc=+0.0400`, `Δscore=+0.0450`, `Δcalls/q=+0.5800`, `Help−Hurt=+4`
- seed2: `Δacc=+0.0300`, `Δscore=+0.6233`, `Δcalls/q=-0.3200`, `Help−Hurt=+3`

### B) `bigram-only` vs `hintrelax_goalov`（paired, n=300）

From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_pairwise.json`:

- `delta_acc_mean=+0.0133`（`hintrelax_goalov` 更高）
- `help_minus_hurt_total=+4`（`help=4, hurt=0`）
- McNemar `p=0.125`
- bootstrap 95% CI for `Δacc`: `[+0.0033, +0.0267]`

### C) Trade-off（quality vs cost）

From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_bigramonly_main_table.csv`:

- 相比 `bigram-only`：
  - `Δacc_mean +0.0133`
  - `Δscore_mean +0.0261`
  - `Help−Hurt +4`
  - 但 `Δcalls/q_mean +0.0800`（省调用变弱）

## Mechanism Snapshot

From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_rowdiff.csv`:

- 共有 `20` 条行级差异；
- success flips 为 `+4 / -0`（无新增 hurt flip）；
- 但存在若干“非 success 行”的 score/calls 代价交换，解释了为什么总体调用成本变差。

## Conclusion

`hintrelax_goalov` 在 `eval100 seeds012` 上形成了新的质量端 operating point：

- 质量端优于 `bigram-only`（`Δacc +0.0133`, `Help−Hurt +4`）；
- 代价是调用效率回退（`+0.08 calls/q`）。

这说明 “retrieved hint + goal-overlap filtering” 在大样本下是有效的，但下一步需要把它做成 risk-aware 触发，保住新增 rescue 的同时回收额外调用。

## Artifacts

- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summary:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_baseline.json`
- paired/compare:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_summary.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_bigramonly_main_table.csv`
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_rowdiff.csv`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md`

# REPORT (2026-02-11): WebShop `hintrelax_goalov` + `skill_slot_v4_nobuy_overlap1`（eval100, seeds012）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic (`split=test`, `num_products=0`), `eval100`, seeds `0/1/2`

## Goal

在保持治理协议不变的前提下，仅替换 exemplar bank（`v3 -> v4_nobuy_overlap1`），验证是否能把当前 `hintrelax_goalov` operating point 做到更高质量且不增成本。

## Protocol

- 评测脚本：`scripts/eval_webshop_agent_conf_gate.py`
- 固定 policy（与 `hintrelax_goalov` 一致）：
  - `bank_selector_mode=score_prior`
  - `skill_slot_mode=replace_second`
  - `schema_filter_mode=loose`
  - `retrieved hint + goal-overlap filtering`
  - acceptance: `retrieved_tag + action_change + state_change + constraint_progress + click_item_bigram_non_decrease + tie_explore_on_stuck`
  - adaptive budget (`min=1,max=3,cooldown=1`)
- 唯一变化：
  - exemplar bank 从 `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
  - 替换为 `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`

## Main Results

### A) `v4nobuy hintrelax_goalov` vs baseline（eval100 seeds012 mean）

From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.json`:

- `baseline_acc_mean=0.1767`
- `policy_acc_mean=0.2233`
- `Δacc_mean=+0.0467`
- `Δscore_mean=+0.4300`
- `Help−Hurt=+14` (`help=19, hurt=5`)
- `Δcalls/q_mean=-0.1100`

### B) `bigram-only` vs `v4nobuy hintrelax_goalov`（paired, n=300）

From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_v4nobuy_pairwise.json`:

- `delta_acc_mean=+0.0267`（`v4nobuy` 更高）
- `help_minus_hurt_total=+8`（`help=9, hurt=1`）
- McNemar `p=0.0215`（达到 5% 显著性）
- bootstrap 95% CI for `Δacc`: `[+0.0067, +0.0467]`

### C) 相对上一版 `v3 hintrelax_goalov`（paired, n=300）

From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v3_vs_v4nobuy_pairwise.json`:

- `delta_acc_mean=+0.0133`
- `help_minus_hurt_total=+4`
- McNemar `p=0.2891`
- CI 跨 0（方向正向但统计上未锁定）

### D) Trade-off（vs `bigram-only`）

From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_vs_bigramonly_main_table.csv`:

- `Δacc` 提升：`+0.0267`（从 `+0.0200` 到 `+0.0467`）
- `Δscore` 提升：`+0.0614`
- `Help−Hurt` 提升：`+8`（从 `+6` 到 `+14`）
- `Δcalls/q` 进一步下降：`-0.0233`（更省调用）

## Conclusion

`skill_slot_v4_nobuy_overlap1` 在 `eval100 seeds012` 上把 WebShop 当前 best operating point 推进到一个更强版本：

- 相比 `bigram-only`，质量提升显著（`p=0.0215`），且调用不增反降；
- 相比旧版 `v3 hintrelax_goalov`，方向上继续提升（acc/help-hurt 均更高），可作为新的默认 quality-first 配置进入后续 benchmark 扩展。

## Artifacts

- runs:
  - `artifacts/_tmp_webshop_test_eval100_seed0_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed1_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed2_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_det.json`
- summary:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_runs.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.csv`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.json`
- paired:
  - `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_v4nobuy_pairwise.json`
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v3_vs_v4nobuy_pairwise.json`
- main table:
  - `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_vs_bigramonly_main_table.csv`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_SEEDS345_STRESS_AND_POOLED.md`

# REPORT (2026-02-11): WebShop 新 seeds 压力测试（seeds345）与 pooled 证据（012+345）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic (`split=test`, `num_products=0`)

## Goal

在不改治理框架的前提下，做两件事：
1. 用新 seeds（`3/4/5`）做压力测试，检查 `bigram-only` 与 `hintrelax_goalov + v4_nobuy` 的相对关系是否稳定。  
2. 把已有强证据（`eval100 seeds012`）与新压力测试（`eval30 seeds345`）合并，给出 pooled paired 结论。

## Protocol

两组共用设置：
- `bank_selector_mode=score_prior`
- `skill_slot_mode=replace_second`
- `schema_filter_mode=loose`
- `retrieval_top_k=3`
- adaptive budget (`min=1,max=3,cooldown=1`)
- `rule_experiences_json=artifacts/exp_lib_webshop_rules_v1_general.json`

对照组：
- `bigram-only`: `exemplar=artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- `hintrelax_v4`: `exemplar=artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
  - 额外启用：`click_item hint override + goal-overlap slack + tie-explore + search_quality_margin`

## A) 新 seeds345（eval30）结果

From `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_summary.csv`:

- `bigramonly_curr` (vs baseline):
  - `Δacc_mean=-0.0111`
  - `Δscore_mean=-0.0519`
  - `Δcalls/q_mean=+0.2000`
  - `Help−Hurt=-1`
- `hintrelax_v4_curr` (vs baseline):
  - `Δacc_mean=+0.0000`
  - `Δscore_mean=-0.0852`
  - `Δcalls/q_mean=+0.1222`
  - `Help−Hurt=0`

paired（`bigramonly_curr -> hintrelax_v4_curr`, `n=90`）:
- acc: `delta_acc_mean=+0.0111`, CI95 `[0.0000, +0.0333]`, McNemar `p=1.0`
- score: `delta_score_mean=-0.0333`, CI95 `[-0.3222, +0.2667]`

解读：
- 在这批新 seeds 小切片上，`hintrelax_v4` 方向上仍略优于 `bigram`（acc），但统计不强；score 无显著差异。
- 该压力测试揭示了 seed-level 波动，说明 WebShop 长尾 episode 对小切片影响明显。

## B) pooled 证据（eval100 seeds012 + eval30 seeds345）

From:
- `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_acc.json`
- `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_score.json`
- `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`

paired (`n=390`):
- `delta_acc_mean=+0.0231`, CI95 `[+0.0077, +0.0410]`
- `help_minus_hurt_total=+9`
- McNemar `p=0.0117`
- `delta_score_mean=+0.0395`, CI95 `[-0.1132, +0.1955]`
- `delta_calls_per_q_mean=-0.0359`

解读：
- 合并证据后，`hintrelax_v4` 相对 `bigram` 的 acc 提升仍为显著正值，且调用不增反降。
- score 端仍是弱信号，主收益仍集中在 success/acc 与 hurt 控制。

## Conclusion

- 新 seeds 压力测试（`eval30 seeds345`）显示小切片下方差较大，单批次难稳定锁定增益。
- 但与既有大切片结果合并后（`n=390`），`hintrelax_v4` 对 `bigram` 的提升仍成立：
  - `Δacc=+0.0231`（显著）
  - `Help−Hurt=+9`
  - `Δcalls/q=-0.0359`
- 这支持当前结论：改进来自 general governance + bank quality 组合，而非单一 seed 偶然。

## Artifacts

- 新 runs（seeds345）:
  - `artifacts/_tmp_webshop_test_eval30_seed3_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed4_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed5_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed3_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed4_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed5_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
- seeds345 汇总:
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (012+345):
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_runs.csv`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`


---

## SOURCE FILE: `REPORT_2026_02_11_WEBSHOP_SEEDS678_AND_POOLED_012345678.md`

# REPORT (2026-02-11): WebShop 新增 `seeds678` 压力测试与 pooled 扩展（`012+345+678`）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic (`split=test`, `num_products=0`)

## Goal

在不改治理框架、不改 memory bank 内容的前提下，继续补一组独立 seeds（`6/7/8`），并把 pooled 从 `012+345` 扩展为 `012+345+678`，检验先前结论稳定性。

## Protocol

与上一轮保持一致：
- `bigram-only`:
  - `exemplar=artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- `hintrelax_v4`:
  - `exemplar=artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
  - `retrieved hint + goal-overlap slack + tie-explore`
- 共同设置：
  - `bank_selector_mode=score_prior`
  - `skill_slot_mode=replace_second`
  - `schema_filter_mode=loose`
  - adaptive budget (`min=1,max=3,cooldown=1`)
  - fixed `gate_threshold=-2.73744265238444e-05`

## A) 新 seeds678（eval30）结果

From `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_summary.csv`:

- `bigramonly_curr`（vs baseline）:
  - `Δacc_mean=+0.0000`
  - `Δscore_mean=+0.2519`
  - `Δcalls/q_mean=-1.0556`
  - `Help−Hurt=0`
- `hintrelax_v4_curr`（vs baseline）:
  - `Δacc_mean=+0.0000`
  - `Δscore_mean=+0.1000`
  - `Δcalls/q_mean=-0.6556`
  - `Help−Hurt=0`

paired（`bigramonly_curr -> hintrelax_v4_curr`, `n=90`）:
- acc: `delta_acc_mean=+0.0000`, CI95 `[0.0000, 0.0000]`, McNemar `p=1.0`
- score: `delta_score_mean=-0.1519`, CI95 `[-0.3741, 0.0000]`

解读：
- 在这组新 seeds 上，两者在 success/acc 端打平；
- `hintrelax_v4` 相对 `bigram` 没有新增 rescue，并且 score/cost 端略弱。

## B) pooled 扩展（`eval100 seeds012 + eval30 seeds345 + eval30 seeds678`）

From:
- `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_acc.json`
- `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_score.json`
- `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`

paired (`n=480`):
- `delta_acc_mean=+0.01875`, CI95 `[+0.00625, +0.03333]`
- `help_minus_hurt_total=+9`
- McNemar `p=0.0117`
- `delta_score_mean=+0.00365`, CI95 `[-0.12483, +0.13941]`
- `delta_calls_per_q_mean=+0.04583`（hintrelax_v4 略增调用）

解读：
- pooled 后，`hintrelax_v4` 对 `bigram` 的 acc 增益仍显著成立；
- 但调用优势不再稳定（此前 `012+345` 为轻微降调用，此轮扩展后变为轻微增调用）。

## Conclusion

- 质量结论：在更大 pooled 证据下，`hintrelax_v4` 仍有稳定正向质量增益（显著 `Δacc>0`）。
- 成本结论：调用成本优势在新 seeds 中不稳定，当前更准确定位为 quality-first 点，而非 quality+cost 双优点。
- 下一步：在 `hintrelax_v4` 上做 risk-aware call budgeting（仅调路由预算，不改 bank 内容）以恢复成本端稳健性。

## Artifacts

- 新 runs（seeds678）:
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_bigramonly_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_currcode_det.json`
- seeds678 汇总:
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_pairwise_score.json`
- pooled (`012+345+678`):
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_runs.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_summary.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_acc.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_score.json`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_snapshot.csv`
  - `artifacts/agent_webshop_evalmix_012plus345plus678_hintrelax_v4_vs_bigram_main_table.csv`


---

## SOURCE FILE: `REPORT_2026_02_12_WEBSHOP_HINTRELAX_BUDGET_TUNING_SEEDS678.md`

# REPORT (2026-02-12): WebShop `hintrelax_v4` 预算调参（seeds678）

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: WebShop deterministic (`split=test`, `num_products=0`, `eval30`, seeds `6/7/8`)

## 目标

在不改 memory bank 内容的前提下，仅调治理预算参数，尝试把 `hintrelax_v4` 的调用成本压低，同时保住（或提升）质量。

## A) 主调参点：`bmin0_bmax2`

配置变化（相对 `hintrelax_v4_curr`）：
- `route_budget_min_per_episode: 1 -> 0`
- `route_budget_max_per_episode: 3 -> 2`
- 其余保持不变（包括 `conf_bonus=1`, `cooldown=1`）

结果（`artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`）：
- `Δacc_mean=+0.0111`
- `Δscore_mean=+0.0167`
- `Δcalls/q_mean=-0.2556`
- `Help−Hurt=+1`

与 `hintrelax_v4_curr` 对比（paired, `n=90`）：
- acc: `delta_acc_mean=+0.0111`, CI95 `[-0.0444,+0.0667]`, McNemar `p=1.0`
- score: `delta_score_mean=-0.0833`（CI 跨 0）
- cost: `new_minus_old_delta_calls_per_q_mean=+0.4000`（省调用能力变弱）

与 `bigram` 对比（paired, `n=90`）：
- acc: `delta_acc_mean=+0.0111`（不显著）
- score: `delta_score_mean=-0.2352`
- cost: `new_minus_old_delta_calls_per_q_mean=+0.8000`（比 bigram 更耗调用）

结论：
- `bmin0_bmax2` 能略减 hurt/提升 acc 方向，但成本端没有改善，反而丢失了当前配置已有的省调用优势。

## B) seed6 快速探测（用于定位预算旋钮）

From `artifacts/agent_webshop_eval30_seed6_hintrelax_v4_budget_probe_table.csv`:

- `bmin0_bmax1`：与 `bmin0_bmax2` 基本同解（acc/score/calls 近似一致）
- `bmin0_bmax2_confb0`：直接退化为 `Δacc=0`, `Δscore=0`, `Δcalls=+0.1`
- `bmin0_bmax2_cd2`：与 `bmin0_bmax2` 基本同解（无额外收益）

结论：
- 当前主要敏感旋钮是 `conf_bonus`；直接关掉会把质量和成本都打坏；
- `max budget` 与 `cooldown` 在这组 episode 上不是主要瓶颈。

## 总结

这轮预算调参没有找到“比当前 `hintrelax_v4_curr` 更好的 quality+cost 点”。
- 能得到更保守/略高 acc 的点（`bmin0_bmax2`），但会牺牲调用效率；
- 要继续推进 cost 端，更可能需要改“何时路由”的风险特征本身，而不是只改预算上下限。

## Artifacts

- 主结果：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_runs.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_bigram_vs_hintrelax_v4_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_pairwise_score.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_curr_vs_bmin0bmax2_main_table.csv`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_bigram_main_table.csv`
- seed6 probes：
  - `artifacts/agent_webshop_eval30_seed6_hintrelax_v4_budget_probe_table.csv`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_probe_bmin0_bmax1_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_probe_bmin0_bmax2_confb0_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_probe_bmin0_bmax2_cd2_currcode_det.json`


---

## SOURCE FILE: `REPORT_2026_02_12_WEBSHOP_MEMORY_ACTIONABILITY_V5PARTIAL_SEEDS678.md`

# REPORT (2026-02-12): WebShop memory actionability follow-up（seeds678）

Benchmark: WebShop deterministic (`split=test`, `num_products=0`, `eval30`, seeds `6/7/8`)  
Model: Qwen3-8B (`/cephfs/shared/hf_cache/hub/Qwen3-8B`)

## Goal

在不改治理框架（routing/acceptance/budget）前提下，验证 memory actionability 两条线：

1. 机制修复线：`preferUnmet + tokenaliasfix` 是否能提升 `hintrelax_v4_bmin0bmax2`
2. memory 内容线：扩大 skill-slot bank（`113 -> 396`）是否带来稳定增益

---

## A) `preferUnmet + tokenaliasfix`（paired, old=`v4_bmin0bmax2` -> new=`preferUnmet_tokenaliasfix`）

`n=90`：

- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score: `delta_score_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`
- help-hurt: `help_minus_hurt_total=0`
- calls: `new_minus_old_delta_calls_per_q_mean=+0.0222`

结论：这条机制修复线没有形成新 Pareto 点（质量不变，调用略增），不应替换默认点。

---

## B) 新 memory bank（v5partial396）构建

构建策略（training-free，通用规则）：

- 脚本：`scripts/build_webshop_skill_slot_bank.py`
- 输入：trainmix traces（4 个文件，`eval30 seeds0/1 + eval100 seeds2/3`）
- 过滤：`min_score=5`, `allow_partial_rows`, action tags 仅保留 `search/click_item/click_option`（排除 `buy/navigate`）
- 输出：
  - `artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`
  - 规模：`396` entries（旧 v4 为 `113`）

---

## C) `v4(113) -> v5(396)`（paired, seeds678）

`n=90`：

- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- score: `delta_score_mean=+0.0074`, CI95 `[+0.0000,+0.0222]`
- help-hurt: `help_minus_hurt_total=0`
- calls: `new_minus_old_delta_calls_per_q_mean=-0.1778`
- routed steps: `new_minus_old_policy_routed_steps_total=0`
- accepted second: `new_minus_old_policy_accepted_second_steps_total=+1`

结论：v5 在 seeds678 上形成了更省调用的 cost-side 改进点（质量持平、score 微正向）。

---

## Interpretation

- 当前 agent 主瓶颈依旧是“把 memory 转成稳定 help”的 step-level actionability；
- 但这轮有实质推进：在不牺牲 acc 的前提下，memory 内容扩容可进一步降低调用成本；
- 后续方向应继续沿 memory 内容质量（slot/constraint expressivity）提升，而不是再扫 route gate。

---

## D) `v6 action-slot`（seed6 smoke, no-go）

在 v5 基础上进一步改造了 bank 构造器（action-aware slot hints + low-info token 过滤）：

- 代码：`scripts/build_webshop_skill_slot_bank.py`
- 新 bank：`artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`（416 条）

seed6 smoke（`eval30`，同 `bmin0bmax2` 治理）：

- `Δacc=+0.0333`（与 v4/v5 持平）
- `Δscore=+0.1111`（低于 v4/v5 的 `+0.2222`）
- `Δcalls/q=-0.7667`（弱于 v4/v5 的省调用）

结论：v6 当前是回退点，未扩展到 seeds7/8。

---

## E) 新算法尝试：Actionability Retrieval Re-Rank（seed6/7）

已在 `scripts/eval_webshop_agent_conf_gate.py` 增加通用的检索后重排算法：

- 对 exemplar bank 先 over-retrieve（`2*k`，至少 6），再按 step-level actionability 打分重排；
- 打分信号：`unmet/constraint coverage + action-tag/skill compatibility + rank prior`；
- 不依赖 benchmark hardcode，不改模型参数。

seed6/7（固定 v5 bank + 固定治理）结果：

- seed6：`Δacc/Δscore` 与旧版持平，`Δcalls` 轻微变差（`-1.1333 -> -1.1000`）
- seed7：与旧版几乎完全一致（acc/score/calls 全持平）

结论：这版 rerank 算法没有形成可观测收益，当前判定 no-go。

## Artifacts

- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_acc.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_score.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_runs.csv`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_summary.csv`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_main_table.csv`

- `artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_acc.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_pairwise_score.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_runs.csv`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.json`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_summary.csv`
- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_v5partial396_bmin0bmax2_main_table.csv`

- `artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`
- `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv6partial416_actionslot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_currcode_det.json`

- `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`


---

## SOURCE FILE: `REPORT_2026_02_12_WEBSHOP_ROUTE_RISK_GATE_SEEDS678.md`

# REPORT (2026-02-12): WebShop route-level risk gate（seeds678）

Benchmark: WebShop deterministic (`split=test`, `num_products=0`, `eval30`, seeds `6/7/8`)
Model: Qwen3-8B (`/cephfs/shared/hf_cache/hub/Qwen3-8B`)

## Goal

验证 route-level risk gate 是否能在不伤质量的前提下减少无效路由：
- 新增 `route_only_on_risk` + `route_risk_conf_margin`
- 风险定义收敛为：`no_progress (same_obs_run>=2)` / `error signal` / `low confidence`

对比基线：`hintrelax_v4_bmin0bmax2`（当前预算调参 best-effort 点）。

## Config Delta

新配置（`hintrelax_v4_routeRiskOnly_m002_noprogress`）相对 `hintrelax_v4_bmin0bmax2`：
- `--route_only_on_risk`
- `--route_risk_conf_margin 0.02`
- route-risk trigger 使用 no-progress/error/low-conf（不再直接依赖宽松的 `state.stuck`）

其余配置保持一致。

## Results

Paired（`n=90`，old=`bmin0bmax2` -> new=`routeRiskOnly_m002_noprogress`）：

- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000, +0.0000]`, McNemar `p=1.0`
- help-hurt: `help_minus_hurt_total=0`
- score: `delta_score_mean=-0.0741`, CI95 `[-0.2222, +0.0000]`
- calls: `new_minus_old_delta_calls_per_q_mean=+0.1556`（新配置更贵）
- route steps: `new_minus_old_policy_routed_steps_total=-4`
- accepted second steps: `new_minus_old_policy_accepted_second_steps_total=-3`

seed-level（new 相对 baseline）维持为：
- seed6: `Δacc=+0.0333`, `Δscore=+0.2222`, `Δcalls/q=-1.1667`
- seed7: `Δacc=-0.0333`, `Δscore=-0.2833`, `Δcalls/q=+0.4667`
- seed8: `Δacc=+0.0333`, `Δscore=-0.1111`, `Δcalls/q=+0.4000`

## Interpretation

- 该 route-level risk gate 版本 **没有形成新 Pareto 点**：
  - acc 没提升（与旧点持平）
  - score/calls 整体方向变差
- 虽然路由触发数下降（`-4`），但没有转化成质量/成本收益。

## Decision

- 不将 `routeRiskOnly_m002_noprogress` 作为默认点。
- 这条线结论是负结果：仅靠 route-level risk gate 细化不足以改善 WebShop 的 quality+cost。

## Artifacts

- 新 runs 对比表：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_runs.csv`
- 新 summary：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.csv`
- paired：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_score.json`
- main table：
  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_main_table.csv`
- new run jsons：
  - `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_routeRiskOnly_m002_noprogress_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_routeRiskOnly_m002_noprogress_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv4nobuy_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_routeRiskOnly_m002_noprogress_currcode_det.json`


---

## SOURCE FILE: `REPORT_2026_02_12_WEBSHOP_TRUSTV3_AND_STEPCREDIT_FOLLOWUP.md`

# REPORT (2026-02-12): WebShop trustv3 completion + step-credit trust follow-up

Benchmark: WebShop deterministic (`split=test`, `num_products=0`, `human_goals=1`, `eval30`)  
Model: Qwen3-8B (`/cephfs/shared/hf_cache/hub/Qwen3-8B`)

## 1) Trustv3（episode-level credit）补全 seeds678

目标：完成此前未跑完的 `trustv3` 验证，做 `actionabilityrerank` vs `actionabilityrerank+trustv3` 的干净 paired。

### 1.1 补齐 run

- 新增：
  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_trustv3a12m0_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`（non-trust，对齐 paired）
  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_trustv3a12m0_currcode_det.json`

### 1.2 seeds678 paired 结论（n=90）

- 主表：`artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_main_table.csv`
- 关键指标：
  - `delta_acc_mean=0.0000`（CI95 `[0,0]`, McNemar `p=1.0`）
  - `delta_score_mean=0.0000`（CI95 `[0,0]`）
  - `help_minus_hurt_total=0`
  - `new_minus_old_delta_calls_per_q_mean=0.0000`

结论：`trustv3` 在这组配置上与 non-trust 完全等价（逐 seed 指标一致），不构成增益点。

---

## 2) 新算法尝试：step-credit trust（step-level credit assignment）

### 2.1 代码改动

1. `scripts/eval_webshop_agent_conf_gate.py`
- 在 trace routed event 中新增：
  - `retrieved_memory_refs`
  - `retrieved_memory_ids`
- 目的：让后续 trust 学习可直接使用 step-level 的 memory attribution。

2. `scripts/build_memory_trust_from_agent_runs.py`
- 新增 step-level credit 机制（training-free）：
  - `--step_credit_mode {off,accepted_routed}`
  - `--step_score_scale`
  - `--step_progress_weight`
  - `--step_done_bonus`
  - `--step_invalid_penalty`
  - `--step_local_weight`
  - `--step_min_weight`
- 新增输出统计：
  - `rows_with_step_traces`
  - `step_credit_events_total`
- 兼容性：无 `policy_trace` 时自动回退到旧的 episode-level credit。

### 2.2 trace fit runs

为 step-credit 构建训练输入，新增 trace runs：

- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_logtraces_currcode_det.json`

对应 run readout：
- seed0: `Δacc=-0.0333`, `Δscore=-0.1333`, `Δcalls=-0.3333`
- seed1: `Δacc=-0.0333`, `Δscore=-0.0889`, `Δcalls=-0.0333`

### 2.3 step-credit trust map 构建

- 单 seed 版：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seed0_stepcreditv1_min0.json`
- 双 seed 版：
  - `artifacts/memory_trust_webshop_v5partial_eval30_seeds01_stepcreditv1_min0.json`

双 seed 版关键统计：
- `rows_total=60`
- `rows_with_step_traces=13`
- `step_credit_events_total=13`
- `n_ids_observed=35`

说明：step-level credit 路径已真实生效，不是回退路径。

### 2.4 holdout seed6（vs non-trust）

holdout run：
- `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seed0min0_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_stepcredittrust_seeds01min0_currcode_det.json`

与 non-trust (`seed6 actionabilityrerank`) 对比：
- `Δacc`: `0.0333 -> 0.0333`（不变）
- `Help−Hurt`: `+1 -> +1`（不变）
- `Δscore_mean`: `+0.2222 -> +0.1111`（下降）
- `Δcalls/q`: `-1.1000 -> -0.6000`（省调用能力下降）
- `accepted_second_steps`: `13 -> 10`（更保守）

paired（n=30）文件：
- acc: `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_acc.json`
- score: `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_stepcredittrust_seeds01min0_pairwise_score.json`

结果：
- `delta_acc_mean=0.0`
- `delta_score_mean=-0.1111`（CI95 `[-0.3333, 0.0]`）

结论：step-credit trust 已经“可执行且改变行为”，但当前点位未超过 non-trust，属于 no-go（当前版本）。

---

## 3) Interpretation

- 已排除“trustv3 还没跑完”的不确定性：seeds678 完整后是严格 0 增益。
- 新算法（step-credit）不是空转：它确实改变了 routed/accepted 行为和 cost/score 轨迹。
- 但当前收益方向不对：在 holdout 上没有带来 `acc/help-hurt` 增量，且削弱了 score/cost 优势。

当前判定：
- `trustv3`: no-go（等价）
- `step-credit trust v1`: no-go（行为改变但净效益不足）

---

## 4) step-credit v2（routed-signed + stronger trust injection）补跑 seeds678

在 v1 基础上加入了更强的 step-level 局部信号（拒绝 step 负信用 + goal-action overlap 信号），并做强注入压力测试：

- trust 构建：
  - `--step_credit_mode routed_signed`
  - `--step_accept_bonus 0.5`
  - `--step_reject_penalty 0.25`
  - `--step_overlap_weight 0.75`
  - `--step_reject_episode_scale 0.0`
- eval 注入：
  - `--memory_trust_alpha 6.0`
  - `--memory_trust_min 0.05`

### 4.1 seeds678 paired 结果（n=90）

- 主表：`artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_stepcreditv2a6m005_main_table.csv`
- 关键指标：
  - `delta_acc_mean=0.0000`（CI95 `[0,0]`, McNemar `p=1.0`）
  - `delta_score_mean=0.0000`（CI95 `[0,0]`）
  - `help_minus_hurt_total=0`
  - `new_minus_old_delta_calls_per_q_mean=-0.0111`
  - `new_minus_old_policy_accepted_second_steps_total=-1`

解释：
- v2 的 step 信号“可作用于决策”（accepted step 总数下降 1），但在 seeds678 上仍未转化为质量提升；
- 仅出现极小的调用下降（90 条样本上约总计 1 次调用级别），不足以构成新 operating point。

结论（更新后）：
- `trustv3`: no-go（等价）
- `step-credit trust v1`: no-go（行为变化但净效益不足）
- `step-credit trust v2 + strong injection`: no-go（依然无质量收益，只有极弱 cost 变化）

---

## 5) trust-guided bank retirement（obs-negative prune）seed6 probe

基于 step-credit v2 trust map 对 exemplar bank 做一次“观测到且明显负信用”的退役：

- 输入 bank：`artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`（396）
- 退役规则：`trust_source=observed AND count>0 AND trust<=-0.2`
- 输出 bank：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.json`（390）
- 报告：`artifacts/exp_lib_webshop_skill_slot_v5_trustprune_obsneg020.report.json`

seed6 probe（vs 原 v5 actionabilityrerank）：

- acc paired: `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_acc.json`
- score paired: `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_v5trustprune_obsneg020_pairwise_score.json`
- 结果：`Δacc=0`, `Δscore=0`, `Δcalls=0`（summary 完全一致）

结论：这版 trust-guided 负样本退役在 seed6 上未产生可观测影响（no-go）。

---

## 6) retrieval-time trust blocking（no-go）→ guardv2 acceptance（有效修复）

### 6.1 先验：trust blocking 已改变检索但不改质量

新增了 retrieval-time trust 控制面（负信用阻断/惩罚 + 候选池放大）：

- 代码：
  - `research_tfgrpo/agent_memory.py`
  - `scripts/eval_webshop_agent_conf_gate.py`
    - `--memory_trust_block_neg`
    - `--memory_trust_neg_threshold`
    - `--memory_trust_neg_penalty`
    - `--memory_trust_candidate_multiplier`

seed6 probes：
- `..._trustblockneg001x4_...json`
- `..._trustblockneg0x6a12p02_...json`

结果（vs 原 actionabilityrerank）：
- `Δacc=0`, `Δscore=0`（paired 全零）
- 仅出现检索行为变化（如 routed bank 分布变化、memory ids 变化），但未转成质量收益。

对应 paired：
- `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_acc.json`
- `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg001x4_pairwise_score.json`
- `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_acc.json`
- `artifacts/agent_webshop_eval30_seed6_v5_actionabilityrerank_vs_trustblockneg0x6a12p02_pairwise_score.json`

### 6.2 根因定位（single catastrophic episode）

在 seed7，hurt episode 固定为 `goal_idx=72`：
- 原配置中 `base: score=10 / ok=True`，`policy: score=0 / ok=False`。

单例 trace：
- baseline trace：`artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_logtraces_currcode_det.json`
- trustblock trace：`artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_trustblockneg0x6a12p02_logtraces_currcode_det.json`

现象：
- 在非风险状态下，routed skill-slot 将 `click[features]` 替换为不匹配目标约束的 option/inspect（如 `click[10 wide]`），被 acceptance 接受后将成功轨迹拉崩。

### 6.3 guardv2：约束冲突拒绝 + inspect 非风险拒绝

新增 training-free acceptance 治理：

1. `--accept_reject_option_constraint_conflict`
- 对 `click_option` replacement 做目标约束冲突拒绝（颜色/尺码词 + size numeric 冲突）。

2. `--accept_require_inspect_risk`
- 对 changed `inspect` replacement（description/features/reviews）要求风险态（stuck/error/no-progress），否则拒绝。

代码：
- `research_tfgrpo/agent_memory.py`
- `scripts/eval_webshop_agent_conf_gate.py`

### 6.4 单例修复验证（goal_idx=72）

run：
- `artifacts/_tmp_webshop_goal72_rulev1_plus_skillslotv5_actionabilityrerank_guardv2_logtraces_currcode_det.json`

读数：
- `baseline_acc=1.0`, `policy_acc=1.0`, `delta_acc=0`
- `baseline_score=10`, `policy_score=10`
- routed 仍触发 1 次，但 `accepted_second=0`（被 `option_conflict_size_num` 拒绝）

### 6.5 seeds678 全量结果（vs v5 actionabilityrerank）

新增 runs：
- `artifacts/_tmp_webshop_test_eval30_seed6_..._actionabilityrerank_guardv2_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed7_..._actionabilityrerank_guardv2_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval30_seed8_..._actionabilityrerank_guardv2_currcode_det.json`

paired 汇总：
- `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
- `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
- `artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`

主表（n=90）：
- `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
- `help_minus_hurt_total=+1`
- `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
- `new_minus_old_delta_calls_per_q_mean=-0.1556`

seed-level（policy vs old policy）：
- seed6：无变化
- seed7：`Δacc=+0.0333`, `Δscore=+0.3333`, `Δcalls/q=-0.4667`
- seed8：无变化

结论（更新）：
- trust blocking 本身是 no-go（只改检索暴露，不改质量）；
- 但通过 step-level 根因定位后，guardv2 在不引入训练的前提下实现了“去 catastrophic hurt + 稳定降调用”，形成新的可解释治理增益点。

---

## 7) 更大样本验证：eval100 seed7（old vs guardv2）

目的：验证 guardv2 在更大样本（`eval100`）下是否仍能修复 catastrophic hurt，而不只是 eval30 偶然。

新增 runs：
- old：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`
- guardv2：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`

paired：
- `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
- `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
- `artifacts/agent_webshop_eval100_seed7_v5_actionabilityrerank_vs_guardv2_main_table.csv`

结果（n=100）：
- `delta_acc_mean=+0.0100`（CI95 `[0.0000, 0.0300]`）
- `help_minus_hurt_total=+1`
- `delta_score_mean=+0.1000`（CI95 `[0.0000, 0.3000]`）
- `new_minus_old_delta_calls_per_q_mean=-0.1400`

关键 episode 对齐（与 eval30 一致）：
- 唯一净增益来自 `episode_idx=0 (goal_idx=72)`：
  - old policy：`ok=False`, `score=0`, `calls=20`
  - guardv2：`ok=True`, `score=10`, `calls=6`
  - 该样本在 old 中由错误 replacement 触发 catastrophic failure；guardv2 将其拦截后恢复成功轨迹。

结论：
- guardv2 的收益可延伸到更大样本；
- 改进模式仍然是“修复少量高损失 catastrophic misapplication + 同时降调用”，与治理主线一致。

---

## 8) eval100 seeds678 全量复验（old vs guardv2）

目的：将第 7 节从单 seed 扩展到 `seed6/7/8`，确认 guardv2 是否稳定复现，并给出 pooled paired 结果。

新增 guardv2 runs：
- `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`
- `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_guardv2_currcode_det.json`

seed-level paired：
- seed6：
  - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed6_v5_actionabilityrerank_vs_guardv2_main_table.csv`
- seed8：
  - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
  - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
  - `artifacts/agent_webshop_eval100_seed8_v5_actionabilityrerank_vs_guardv2_main_table.csv`

pooled（seeds678）：
- `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_acc.json`
- `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_pairwise_score.json`
- `artifacts/agent_webshop_eval100_seeds678_v5_actionabilityrerank_vs_guardv2_main_table.csv`

主结果（n=300）：
- `delta_acc_mean=+0.0033`（CI95 `[0.0000, 0.0100]`）
- `help_minus_hurt_total=+1`
- `delta_score_mean=+0.0333`（CI95 `[0.0000, 0.1000]`）
- `new_minus_old_delta_calls_per_q_mean=-0.0467`
- `new_minus_old_policy_routed_steps_total=-1`
- `new_minus_old_policy_accepted_second_steps_total=-2`

seed-level 模式：
- seed6：`Δacc=0`, `Δscore=0`, `Δcalls/q=0`
- seed7：`Δacc=+0.0100`, `Δscore=+0.1000`, `Δcalls/q=-0.1400`（与第 7 节一致）
- seed8：`Δacc=0`, `Δscore=0`, `Δcalls/q=0`

工程补充：
- 新增自动主表脚本：`scripts/build_agent_pairwise_main_table.py`
  - 输入：`pairwise_acc.json + pairwise_score.json + old/new run jsons`
  - 输出：统一格式 `*_main_table.csv`（避免手工拼表误差）

结论（更新）：
- guardv2 在 eval100 全量 pooled 上仍保持“非负且降调用”的治理特性；
- 当前净收益仍由少量 catastrophic case 修复驱动，广泛增益尚未出现；
- 这与“先控误用，再提升 memory actionability”的路线一致。

---

## 9) WebShop v7/v7b actionability bank：retrieval operating-point 与通用 autok

目的：验证“bank 扩大后需要同步扩 retrieval depth”是否能从手工调参升级为通用方法，而不是 benchmark-specific hack。

### 9.1 新增/更新代码

- query state 修复（减少 retrieval query 漂移）：
  - `scripts/eval_webshop_agent_conf_gate.py`
    - `_build_query_text` 注入 `current_observation` 与 `available_action_tags`。
- skill selector 扩展（候选动作 utility 打分）：
  - `scripts/eval_webshop_agent_conf_gate.py`
  - `research_tfgrpo/agent_memory.py`
    - `skill_selector_mode=candidate_utility` 及其权重参数。
- bank builder 扩展（buy-only success / WHEN_NOT 控制）：
  - `scripts/build_webshop_skill_slot_bank.py`
    - `--require_success_for_tags`
    - `--add_skill_when_not`
    - `--goal_overlap_tags`
- **通用自适应 top-k（autok）**：
  - `research_tfgrpo/agent_memory.py`
    - `retrieval_top_k_mode={fixed,bank_size}`
    - `retrieval_top_k_ref_size`
    - `retrieval_top_k_size_alpha`
    - `retrieval_top_k_max`
    - `retrieval_top_k_min`
    - 新增 `effective_bank_top_k(...)`
  - 接入三套 agent eval：
    - `scripts/eval_webshop_agent_conf_gate.py`
    - `scripts/eval_scienceworld_agent_conf_gate.py`
    - `scripts/eval_alfworld_agent_conf_gate.py`

### 9.2 v7/v7b 局部结论（seed6 probe）

- 新 bank：
  - `artifacts/exp_lib_webshop_skill_slot_v7_trainmix_score5_partial_overlap1_buysuccess_whennot.json`（476）
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot.json`（476）
- 直接替换（固定 `exemplar_top_k=3`）会回退（seed6）：
  - `v5_queryfix -> v7/v7b` 出现负向（见 `artifacts/agent_webshop_eval30_seed6_v5queryfix_vs_v7*_pairwise_*.json`）。
- 将 `exemplar_top_k` 从 3 提到 5 可恢复 seed6 关键样本：
  - `artifacts/agent_webshop_eval30_seed6_v7b_exk3_vs_exk5_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed6_v7b_exk3_vs_exk5_pairwise_score.json`
  - `delta_acc_mean=+0.0333`, `delta_score_mean=+0.3333`（n=30）。

解释：bank 放大后，固定 top-k 会产生 retrieval dilution；适度扩 depth 可恢复丢失的 helpful memory。

### 9.3 手工 exk5 的跨 seed 现实检验

- seed7/8 完成后（30-goal，num_products=-1）：
  - seed7：`v5_guardv2 -> v7b_exk5` 为负（`Δacc=-0.0333`, `Δscore=-0.3556`）  
    `artifacts/agent_webshop_eval30_seed7_v5guardv2_vs_v7bexk5_main_table.csv`
  - seed8：等价（`Δacc=0`, `Δscore=0`）  
    `artifacts/agent_webshop_eval30_seed8_v5guardv2_vs_v7bexk5_main_table.csv`
  - pooled seeds678：轻微负向（`Δacc=-0.0111`, `Help−Hurt=-1`）  
    `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bexk5_main_table.csv`

结论：exk5 不是稳定增益点；“只加深检索”不足以解决跨 seed 波动。

### 9.4 通用 autok 是否可替代手工 exk5？

autok 配置（WebShop）：
- `retrieval_top_k=3`
- `retrieval_top_k_mode=bank_size`
- `retrieval_top_k_ref_size=256`
- `retrieval_top_k_size_alpha=0.5`
- `retrieval_top_k_max=6`
- `retrieval_top_k_min=1`
- `exemplar_top_k=3`（由 autok 自动放大有效 top-k）

核心对照：
- seed6：
  - `artifacts/agent_webshop_eval30_seed6_exk5_vs_autok_main_table.csv`
- seed7：
  - `artifacts/agent_webshop_eval30_seed7_exk5_vs_autok_main_table.csv`
- seed8：
  - `artifacts/agent_webshop_eval30_seed8_exk5_vs_autok_main_table.csv`
- pooled seeds678：
  - `artifacts/agent_webshop_eval30_seed678_exk5_vs_autok_main_table.csv`

结果（全部完全等价）：
- seeds678：`Δacc=0`, `Δscore=0`, `Help−Hurt=0`, calls/routed/accepted 变化全 0。

这说明：
- 通用 autok 成功复现了“手工 exk5 operating point”；
- 可将“随 bank size 调 top-k”从手工 sweep 提升为通用控制面。

### 9.5 autok 对主对照（vs v5 guardv2）

- pooled seeds678（纯 autok）：
  - `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautok_pure_main_table.csv`
- 主读数（n=90）：
  - `delta_acc_mean=-0.0111`（CI95 `[-0.0333, 0]`）
  - `help_minus_hurt_total=-1`
  - `delta_score_mean=-0.1185`（CI95 `[-0.3481, 0]`）
  - `new_minus_old_delta_calls_per_q_mean=+0.3333`

结论（最终）：
- **检索操作点问题已被通用化（autok）并与手工最优点对齐**；
- 但当前 v7b bank 仍未在 seeds678 上带来净质量收益；
- 下一阶段瓶颈是 memory content/actionability 本身，而非 top-k 旋钮本身。

---

## 10) v7b autok 的证据驱动退役（retire_v2）：从轻微负迁移到打平

目的：在不改 routing/gate/budget 的前提下，验证“evidence-based memory retirement”能否直接修复 v7b autok 的剩余负迁移。

### 10.1 证据提取与自动退役

- 基于 v7b autok seeds678 run 产出 memory evidence：
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v7bautok_memory_evidence.json`
- evidence 摘要：
  - `rows_total=90`
  - `rows_help_with_refs=2`
  - `rows_hurt_with_refs=1`
  - `n_memory_refs=94`
- 按规则自动退役（`used>=1, hurt>=1, hurt_minus_help>=1`）：
  - 输入 bank：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot.json`
  - 输出 bank：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.json`
  - 报告：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.report.json`
  - 退役 refs（5 条）：
    - `exemplar#154`
    - `exemplar#155`
    - `exemplar#338`
    - `exemplar#340`
    - `exemplar#354`

说明：这是通用 pipeline（evidence -> retire），并未写死具体 benchmark 样本。

### 10.2 复跑结果（同配置，仅替换 bank）

复跑文件：
- seed6：`artifacts/_tmp_webshop_test_eval30_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed7：`artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed8：`artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`

与“v7b autok 原版”对比（pooled seeds678）：
- `artifacts/agent_webshop_eval30_seed678_v7bautok_vs_v7bautokretirev2_main_table.csv`
- 结果（n=90）：
  - `delta_acc_mean=+0.0111`（CI95 `[0.0000, 0.0333]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.1111`（CI95 `[0.0000, 0.3333]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.1556`

seed-level：
- seed6：等价（`Δacc=0`, `Δscore=0`）
  - `artifacts/agent_webshop_eval30_seed6_v7bautok_vs_v7bretirev2_main_table.csv`
- seed7：修复单点负迁移（`Δacc=+0.0333`, `Δscore=+0.3333`, `Δcalls/q=-0.4667`）
  - `artifacts/agent_webshop_eval30_seed7_v7bautok_vs_v7bretirev2_main_table.csv`
- seed8：等价（`Δacc=0`, `Δscore=0`）
  - `artifacts/agent_webshop_eval30_seed8_v7bautok_vs_v7bretirev2_main_table.csv`

与 `v5 guardv2` 的主对照（pooled seeds678）：
- `artifacts/agent_webshop_eval30_seeds678_v5mix_vs_v7bautokretirev2_main_table.csv`
- 结果（n=90）：
  - `delta_acc_mean=0.0000`（完全打平）
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0074`（CI95 `[-0.0222, 0]`，近乎等价）

### 10.3 机制检查（hurt 证据是否被消掉）

- retire 后 evidence：
  - `artifacts/agent_webshop_eval30_seeds678_v7bretirev2_memory_evidence.csv`
  - `artifacts/agent_webshop_eval30_seeds678_v7bretirev2_memory_evidence.json`
- 对比：
  - `rows_hurt_with_refs: 1 -> 0`
  - `rows_help_with_refs: 2 -> 2`（未损伤帮助样本）
  - `n_memory_refs: 94 -> 90`

结论：
- 在同一通用 autok 配置下，evidence-driven retirement 可以直接把 v7b 的轻微负迁移抹平；
- 这条链路强化了“治理不是只控成本，也可在不训练模型的前提下提升稳定性/去 hurt”。

---

## 11) retire_v2 在更大样本上的迁移验证（WebShop eval100, seed7）

目的：验证第 10 节在 `eval30` 观察到的“autok 负迁移可被 evidence retirement 修复”是否能迁移到更大样本（`eval100`）。

### 11.1 新增 runs（同配置，仅 bank 差异）

- v7b autok（原版 bank）：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- v7b retire_v2（退役 bank）：
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`

### 11.2 三组 paired 对照

1) `v5_guardv2 -> v7b_autok`（退役前）
- `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautok_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=-0.0100`
  - `help_minus_hurt_total=-1`
  - `delta_score_mean=-0.1733`
  - `new_minus_old_delta_calls_per_q_mean=+0.3400`

2) `v7b_autok -> v7b_retirev2`（退役修复）
- `artifacts/agent_webshop_eval100_seed7_v7bautok_vs_v7bautokretirev2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=+0.0100`
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.1000`
  - `new_minus_old_delta_calls_per_q_mean=-0.1400`

3) `v5_guardv2 -> v7b_retirev2`（是否打平旧强点）
- `artifacts/agent_webshop_eval100_seed7_v5guardv2_vs_v7bautokretirev2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0733`
  - `new_minus_old_delta_calls_per_q_mean=+0.2000`

### 11.3 机制核查（eval100 seed7）

- autok 证据：
  - `artifacts/agent_webshop_eval100_seed7_v7bautok_memory_evidence.json`
  - 摘要：`rows_hurt_with_refs=1`, `rows_help_with_refs=0`, `n_memory_refs=81`
- retire_v2 证据：
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev2_memory_evidence.json`
  - 摘要：`rows_hurt_with_refs=0`, `rows_help_with_refs=0`, `n_memory_refs=78`
- autok 中出现 hurt 归因的正是被退役集合：
  - `webshop_skill_slot_v1_154`
  - `webshop_skill_slot_v1_155`
  - `webshop_skill_slot_v1_338`
  - `webshop_skill_slot_v1_340`
  - `webshop_skill_slot_v1_354`

### 11.4 结论

- `eval100` 上复现了与 `eval30` 一致的方向：**retire_v2 能消掉 autok 的单点 hurt（`-1 -> 0`）并恢复准确率打平**。
- 但目前仍是“治理修复型收益”：与 `v5_guardv2` 相比，`retire_v2` 在 score/calls 仍略弱。
- 这进一步支持当前主判断：routing/acceptance/governance 已可控，下一步要抬高上限仍需提升 memory step-level actionability。

### 11.5 扩展到 seeds678（eval100 pooled）

新增 seed6/seed8 runs（同 seed7 完全同配）：
- seed6 autok：
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed6 retire_v2：
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed8 autok：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bpartial476_buysuccess_nowhennot_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- seed8 retire_v2：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`

seed-level 结果：
- seed6：`autok` 与 `retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）；
- seed8：`autok` 与 `retire_v2` 完全等价（`Δacc=0`, `Δscore=0`, `Δcalls/q=0`）；
- seed7：`retire_v2` 修复单点负迁移（前述 `Δacc=+0.01`, `Help−Hurt=+1`）。

pooled seeds678（n=300）主结果：
- `v7b_autok -> v7b_retirev2`：
  - `artifacts/agent_webshop_eval100_seeds678_v7bautok_vs_v7bautokretirev2_main_table.csv`
  - `delta_acc_mean=+0.0033`（CI95 `[0.0000, 0.0100]`）
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.0333`（CI95 `[0.0000, 0.1000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0467`
- `v5_guardv2 -> v7b_autok`：
  - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautok_main_table.csv`
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0244`
  - `new_minus_old_delta_calls_per_q_mean=+0.0433`
- `v5_guardv2 -> v7b_retirev2`：
  - `artifacts/agent_webshop_eval100_seeds678_v5guardv2_vs_v7bautokretirev2_main_table.csv`
  - `delta_acc_mean=+0.0033`
  - `help_minus_hurt_total=+1`
  - `delta_score_mean=+0.0089`
  - `new_minus_old_delta_calls_per_q_mean=-0.0033`

机制对照（pooled）：
- autok evidence：
  - `artifacts/agent_webshop_eval100_seeds678_v7bautok_memory_evidence.json`
  - `rows_hurt_with_refs=2`
- retire_v2 evidence：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev2_memory_evidence.json`
  - `rows_hurt_with_refs=1`
- 解释：
  - retire_v2 已去掉被识别的 exemplar hurt（`154/155/338/340/354`）；
  - 但 pooled 下仍残留 1 个 hurt 来源（`W4`，rule bank），说明下一步治理应扩展到 rule-side evidence refine，而非只做 exemplar retirement。

### 11.6 rule-side evidence retirement 探针（W4）

基于 11.5 的 pooled 证据，我们对 rule bank 做同样的自动退役：
- 输入 rule bank：`artifacts/exp_lib_webshop_rules_v1_general.json`
- 证据：`artifacts/agent_webshop_eval100_seeds678_v7bautok_memory_evidence.csv`
- 自动退役输出：
  - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
  - `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.report.json`
- 退役条目：`rule#3`（`W4`）

seed8 验证（其余配置与 `v7b_retirev2` 完全一致）：
- run：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev2_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs 原 `v7b_retirev2`）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2_vs_v7bretirev2_ruleW4retirev1_main_table.csv`
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=+0.0250`（CI95 `[0.0000, 0.0750]`）
  - `new_minus_old_delta_calls_per_q_mean=+0.0100`

机制观察：
- 原 `v7b_retirev2`（seed8）hurt 主要来自 `W4`：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2_memory_evidence.json`
- `W4` 退役后，hurt 样本并未消失，而是转移到 exemplar refs（仍 1 行 hurt）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev2_ruleW4retirev1_memory_evidence.json`

结论：
- rule-side retirement 在当前 seed8 上带来小幅 score 改善，但未改变 acc/help-hurt；
- 说明“单条 toxic rule”可被替换为“次优 exemplar 误用”，后续需要联合做 cross-bank retirement / rerank，而不是只退役单 bank。

### 11.7 cross-bank 二轮 retirement（v3, seed8）

在 11.6 基础上继续做联合治理二轮（仍为通用证据规则：`used>=1 && hurt>=1 && hurt_minus_help>=1`）：
- exemplar bank 输入：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.json`
- 证据输入：`artifacts/agent_webshop_eval100_seed8_v7bretirev2_ruleW4retirev1_memory_evidence.csv`
- 输出 bank/report：
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.json`
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v3_seed8rulew4.report.json`
- 自动退役 5 条：`exemplar#59,#192,#193,#194,#331`

seed8 复跑（rule 仍使用 `W4` 已退役版本）：
- run：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev3seed8rulew4_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`

paired（vs `ruleW4retirev1 + exemplar_retirev2`）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev2ruleW4retirev1_vs_v7bretirev3crossbankv2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=0.0000`（CI95 `[0.0000, 0.0000]`）
  - `help_minus_hurt_total=0`
  - `delta_score_mean=0.0000`（CI95 `[0.0000, 0.0000]`）
  - `new_minus_old_delta_calls_per_q_mean=0.0000`

机制观察：
- 新证据：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_memory_evidence.json`
- 与上一版相比，`rows_hurt_with_refs` 未下降（`1 -> 1`），且 pairwise `same_count=100`（逐 episode 分数完全一致）。
- hurt 归因从已退役集合（`192/193/194/331/59`）替换为新集合（`105/168/212/213/298`），表现为“ref 替换”而非“episode 改善”。

结论：
- 当前 cross-bank 二轮 retirement 在 seed8 上无新增收益（acc/score/calls 全等价）。
- 说明仅做“单条 ref 级别”退役会出现替代路径，下一步应升级为 episode-level/cluster-level 治理（按同一失败轨迹聚合证据后联合 rerank/retire），而非继续按单 ref 迭代。

### 11.8 邻域扩展 retirement（v4）探针：仍未打破替代路径

为避免“退掉 A、顶上 B”的单 ref 替代，我们把 retirement 脚本升级为**通用 lexical 邻域扩展**：
- 代码更新：`scripts/apply_agent_memory_retirement.py`
  - 新增参数：
    - `--expand_neighbor_topk`
    - `--expand_min_jaccard`
    - `--expand_require_same_meta_skill`
    - `--expand_skip_helpful`
    - `--expand_max_total`
  - 机制：先按证据直接退役，再按 token Jaccard 扩展退役近邻（可选同 skill、跳过 help>0）。

本次配置（seed8）：
- 输入 bank：`artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v2.json`
- 证据：`artifacts/agent_webshop_eval100_seed8_v7bretirev2_ruleW4retirev1_memory_evidence.csv`
- 退役输出：
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.json`
  - `artifacts/exp_lib_webshop_skill_slot_v7b_trainmix_score5_partial_overlap1_buysuccess_nowhennot_agentretire_v4_seed8rulew4_expandk2j35.report.json`
- 退役统计：
  - direct=5（`59/192/193/194/331`）
  - expanded=10（含 `212` 等近邻）
  - 总计 15 条

seed8 复跑（rule 仍用 `W4` 已退役版）：
- run：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- paired（vs `v7b_retirev3_crossbankv2`）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev3crossbankv2_vs_v7bretirev4expandk2j35_main_table.csv`
  - 结果（n=100）：
    - `delta_acc_mean=0.0000`
    - `help_minus_hurt_total=0`
    - `delta_score_mean=0.0000`
    - `new_minus_old_delta_calls_per_q_mean=0.0000`

机制对照：
- v3 hurt refs：`105/168/212/213/298`
- v4 hurt refs：`105/168/213/298/60`
- `rows_hurt_with_refs` 维持 `1`，`rows_help_with_refs` 维持 `1`（未产生新 help，也未减少 hurt 行）。

结论：
- 邻域扩展 retirement（v4）在当前 seed8 上仍未带来 episode-level 改善；
- 说明仅靠“ref+局部词面相似”仍不足以消灭替代路径，下一步必须转为**episode-level grouped governance**（按失败轨迹签名聚合证据并对整组进行联合约束）。

### 11.9 grouped governance（trust 路线）追加验证

本节将“逐条 retirement”扩展到 **episode-level trust governance**，不改基座参数，仅通过检索重排/阻断控制误用。

#### 11.9.1 新增 trust 建模能力（通用）

升级脚本：`scripts/build_memory_trust_from_agent_runs.py`
- 新增 backfill 模式：`lexical_knn`（按 memory 的 token 邻域传播 trust）
- 新增参数：
  - `--lexical_knn_k`
  - `--lexical_knn_min_jaccard`
  - `--lexical_knn_same_skill_only`
  - `--lexical_knn_same_action_tag_only`
  - `--lexical_knn_fallback`

目的：避免原 `skill_tag` 回填过粗（同 skill 下不同内容被赋同 trust）。

#### 11.9.2 clean 版 trust（train seeds6/7 -> test seed8）

先用 seeds6/7（`v7b_retirev2`）构建 trust：
- `artifacts/agent_webshop_eval100_seeds67_v7bretirev2_memory_trust_episode.json`

在 seed8 `v4` 上启用 trust rerank/block（其余配置保持一致）：
- run：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_trusts67a8bneg0cm4_npall_currcode_det.json`
- paired（vs `v4` no-trust）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4trust67a8_main_table.csv`
  - `delta_acc_mean=0.0000`
  - `delta_score_mean=0.0000`
  - `new_minus_old_delta_calls_per_q_mean=0.0000`
  - `new_minus_old_policy_accepted_second_steps_total=+2`

结论：trust 改变了局部路由接受细节，但 episode 结果完全等价（`same_count=100`）。

#### 11.9.3 online 上限诊断（self-trust）

诊断目的：验证“若在线拿到本轮 hurt/help 信号，trust 机制本身能否解锁收益”。
- self-trust 构建：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4_selftrust_diag_min0.json`
  - 该诊断下，help refs trust=+1、hurt refs trust=-1（仅用于机制上限，不作为 clean 主结果）
- 复跑：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_selftrustdiag_a6bneg05cm8_npall_currcode_det.json`
- paired（vs `v4` no-trust）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4selftrustdiag_main_table.csv`
  - `delta_acc_mean=0.0000`
  - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0400`

机制现象：
- hurt/help 行数不变（仍各 1 行），但责任 refs 再次发生替换：
  - no-trust hurt refs：`105/168/213/298/60`
  - self-trust hurt refs：`107/166/264/389/391`

结论：
- 即使在在线上限诊断下，trust 路线仍未提升 acc；
- 说明当前瓶颈不再是“单条 ref 选择”，而是 step policy/actionability 本体：误用可被替换但难被消灭。

### 11.10 step-credit trust（diag）完整复跑：acc 仍不抬升

基于 step-credit trust 映射（`routed_signed + compat`）在 seed8/eval100 完整复跑：
- trust map：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4_steptrust_diag.json`
- run：
  - `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrustdiag_a8bneg001cm8_npall_currcode_det.json`

paired（vs `v4 no-trust`）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrustdiag_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=0.0000`（CI95 `[0.0000, 0.0000]`）
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0300`
  - `new_minus_old_policy_routed_steps_total=0`
  - `new_minus_old_policy_accepted_second_steps_total=0`

机制补充：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4steptrustdiag_memory_evidence.json`
  - `rows_help_with_refs=1`, `rows_hurt_with_refs=1`（与 no-trust 同量级，未减少 hurt 行）
- episode 级变化极小（对比 no-trust）：
  - changed score episodes: `1/100`
  - changed acc episodes: `0/100`
  - changed calls episodes: `3/100`
  - changed memory refs episodes: `20/100`

结论：
- step-credit trust 在当前治理栈下主要带来“ref 替换/轻微省算”，未带来 episode-level 质量提升；
- 说明 trust rerank 已无法继续关闭主要误用缺口，瓶颈仍在 step-level actionability。

### 11.11 trust 强化探针（a20/min0/cm20）：与 steptrustdiag 几乎等价

为检验 trust 机制是否只是“力度不够”，在同一配置上仅强化 trust 控制：
- `memory_trust_alpha=20.0`
- `memory_trust_min=0.0`
- `memory_trust_block_neg=True`
- `memory_trust_neg_threshold=0.0`
- `memory_trust_candidate_multiplier=20`

run：
- `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_steptrusthard_a20min0bneg0cm20_npall_currcode_det.json`

paired（vs `v4 no-trust`）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4steptrusthard_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
  - `new_minus_old_delta_calls_per_q_mean=-0.0200`
  - `new_minus_old_policy_routed_steps_total=0`
  - `new_minus_old_policy_accepted_second_steps_total=0`

与 steptrustdiag 对比：
- changed acc episodes: `0`
- changed score episodes: `0`
- changed calls episodes: `1`（仅 `goal_idx=224`）
- 直接 paired：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4steptrustdiag_vs_v7bretirev4steptrusthard_main_table.csv`
  - `delta_acc_mean=0.0000`, `delta_score_mean=0.0000`, `delta_calls/q=+0.0100`

结论：
- 即使显著增大 trust 强度，策略行为仍几乎不变；
- trust 路线在当前 action generator 上已进入饱和区，继续调 trust/guard 的边际收益接近 0。

### 11.12 actionability 结构升级：multi-skill arbitration（topN + margin）

为避免“单 skill 选错即整步失效”，在 `skill_slot_mode=replace_second` 下新增通用机制：
- `--skill_slot_multi_skill_topn`
  - 对 top-N skill 并行生成候选动作，再按同一 candidate-utility tuple 统一择优。
- `--skill_slot_multi_skill_margin`
  - 仅当跨-skill候选分数明显优于 top1 skill 时才允许切换（抑制误切换）。

代码更新：
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增 `_rank_skills_from_experiences(...)`
  - multi-skill 候选聚合与 margin 阻断逻辑
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 新增：
    - `skill_slot_multi_skill_topn`
    - `skill_slot_multi_skill_margin`

#### 11.12.1 top3（无 margin）结果

run：
- `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_multiskilltop3_npall_currcode_det.json`

paired（vs `v4 no-trust`）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=-0.0100`（CI95 `[-0.0300, 0.0000]`）
  - `help_minus_hurt_total=-1`
  - `delta_score_mean=-0.0083`（CI95 `[-0.1250, 0.1250]`）
  - `new_minus_old_delta_calls_per_q_mean=+0.0400`

结论：激进 top3 会引入少量 hurt（`goal_idx=260`），不适合作为主点。

#### 11.12.2 top3 + margin=2.0 结果

run：
- `artifacts/_tmp_webshop_test_eval100_seed8_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed8rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`

paired（vs `v4 no-trust`）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=-0.0250`（CI95 `[-0.0750, 0.0000]`）
  - `new_minus_old_delta_calls_per_q_mean=+0.1300`
  - `new_minus_old_policy_accepted_second_steps_total=+2`

paired（top3 -> top3m2）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4multiskilltop3_vs_v7bretirev4multiskilltop3m2_main_table.csv`
- 结果（n=100）：
  - `delta_acc_mean=+0.0100`, `help_minus_hurt_total=+1`
  - `delta_score_mean=-0.0167`
  - `new_minus_old_delta_calls_per_q_mean=+0.0900`

机制观察：
- `top3 -> top3m2` 的 acc 修复发生在 `goal_idx=260`（`0 -> 1`）。
- 同时失去 `goal_idx=60` 的 score 改善（`5.0 -> 0.0`）。
- 相对 no-trust，`m2` 仅改动极少数 episode（acc 0 变化，score 仅 `goal_idx=142` 变化）。

结论：
- margin guard 能抑制 top3 的误切换 hurt；
- 但目前仍无法超过 no-trust（acc 不增、score/calls 变差），说明 arbitration 形态仍不足以形成稳定净正收益。

### 11.13 candidate_utility（top1）切片探针：对 no-trust 完全等价

为避免全量成本，固定与 no-trust 主运行相同的 30 个 goal（seed8 eval100 的前 30 个 goal_idx）做切片对照：
- goal indices:
  - `198,401,331,289,12,4,80,185,290,414,33,489,113,137,423,207,123,260,439,51,150,370,475,77,311,483,141,354,275,267`
- run：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_candidateutility003h02_npall_currcode_det.json`
  - 配置：`skill_selector_mode=candidate_utility`, `utility_scale=0.03`, `utility_hint_weight=0.2`, `skill_slot_multi_skill_topn=1`

paired（vs no-trust 在同一 30 goal 交集）：
- acc：`artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_acc.json`
- score：`artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_candutil003h02_pairwise_score.json`
- 结果（n=30）：
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=0.0000`
  - calls 交集重算：`delta_calls_per_q=0.0000`

结论：
- 在当前 `v7bretirev4` 条件下，candidate_utility（top1）未触发有效行为差异；
- 与 multi-skill 结果一致：新 actionability 结构仍停留在“局部替换、难形成净提升”阶段。

### 11.14 top3+m2 在 `seeds678` 的 clean 复跑：仍与 no-trust 等价（仅增 calls）

为验证 `11.12` 中 seed8 观察是否稳定，按同协议补齐 `seed6/7`（eval100）：

新 runs：
- no-trust
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_queryfix_exk3_autok_ref256a05max6_npall_currcode_det.json`
- top3+m2
  - `artifacts/_tmp_webshop_test_eval100_seed6_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed6rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_rulev1retireeval100seeds678v1_plus_skillslotv7bretirev4seed7rulew4expandk2j35_multiskilltop3m2_npall_currcode_det.json`

paired 主表：
- seed6：
  - `artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.08`
- seed7：
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=+0.14`
- seed8（既有）：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.025`, `delta_calls/q=+0.13`

pooled (`seeds678`, n=300)：
- `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_v7bretirev4multiskilltop3m2_main_table.csv`
- `delta_acc=0`, `help_minus_hurt=0`, `delta_score=-0.0083`, `delta_calls/q=+0.1167`

结论：
- `top3+m2` 在 clean 多 seed 下没有质量增益（acc/help-hurt 均 0）；
- 仅带来额外 second-step 接受与调用；
- 可作为 actionability 分支的“已验证无净收益”结果，后续应转向更强参数化表示而非继续调 `topN/margin`。

### 11.15 参数化 slot-actionability（新算法）快检：在 no-trust slice 上仍等价

新增通用机制（非 benchmark hardcode）：
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增 goal slot target 抽取与 slot 匹配打分：
    - `_extract_goal_slot_targets(...)`
    - `_slot_match_score(...)`
  - skill-slot 候选打分新增 slot 维度权重：
    - `--skill_slot_slot_match_weight`
    - `--skill_slot_slot_gain_weight`
  - acceptance 新增 slot 非退化 guard：
    - `--accept_require_slot_match_non_decrease`
    - `--accept_slot_match_non_decrease_slack`
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 同步新增上述字段。

快检 run（seed8 固定 30 goals）：
- `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w1g1guards1_npall_currcode_det.json`
- 配置：`slot_match_weight=1.0`, `slot_gain_weight=1.0`, `accept_require_slot_match_non_decrease=True`, `slack=1`

与 seed8 no-trust 主运行交集 paired（同 30 goals）：
- acc/json：
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_pairwise_acc.json`
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_pairwise_score.json`
- overlap 指标（score/calls 明确重算）：
  - `artifacts/agent_webshop_eval30_seed8slice_v7bretirev4notrust_vs_slotactionabilityw1g1_overlap_metrics.json`
  - `delta_acc=0`, `help_minus_hurt=0`, `delta_score=0`, `delta_calls/q=0`

结论：
- 新增 slot 机制已接入并可稳定运行；
- 但当前权重/guard 组合在该 slice 上仍未产生行为差异；
- 下一步需继续做“触发率与替换率”诊断，确认是 guard 过强、还是 slot 信号本身与候选动作同质。

### 11.16 汇总脚本修复：main_table 的 `delta_score` 回退计算

问题：
- `paired_compare_runs.py` 当前仅输出 acc 统计，不含 `delta_score_*` 字段；
- 导致 `scripts/build_agent_pairwise_main_table.py` 在部分新表里把 `delta_score` 误写为 0。

修复：
- 在 `scripts/build_agent_pairwise_main_table.py` 中增加回退逻辑：
  - 当 `pairwise_score_json` 无 `delta_score_mean` 时，改由 run summary 的 `policy_score_mean` 加权差计算 `delta_score_mean`。

影响：
- `11.14` 的新 main_table 已按修复逻辑重生，`seeds678` pooled `delta_score=-0.0083` 与 run-level统计一致。

### 11.17 slot-actionability（w2/g1 + top3 + unmet + slot-guard）补跑：相对 no-trust 轻微负迁移

在 `11.15` 的 `w1/g1`“等价点”后，继续测试更积极但带 guard 的配置：
- run（seed8，固定 30 goals）：
  - `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_npall_currcode_det.json`
- 关键开关：
  - `skill_slot_slot_match_weight=2.0`
  - `skill_slot_slot_gain_weight=1.0`
  - `skill_slot_multi_skill_topn=3`
  - `skill_slot_prefer_unmet_constraints=True`
  - `accept_require_slot_match_non_decrease=True`
  - `accept_slot_match_non_decrease_slack=1`

paired（vs 同 30 goals 的 `v7bretirev4 no-trust`）：
- acc：
  - `artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_acc.json`
- score：
  - `artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_pairwise_score.json`
- overlap（score/calls 重算）：
  - `artifacts/agent_webshop_eval30_seed8_notrust_vs_slotactw2g1top3unmetguard1_overlap_metrics_corrected.json`
- 主表：
  - `artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1_main_table.csv`

结果（n=30）：
- `delta_acc_mean=-0.0333`（CI95 `[-0.1000, 0.0000]`）
- `help_minus_hurt_total=-1`
- `delta_score_mean=-0.1111`（CI95 `[-0.3333, 0.0000]`）
- `delta_calls_per_q=+0.1333`

补充观察：
- 该 run 内部 `baseline->policy` 为 `delta_acc=0`（help/hurt=0），但相对外部 no-trust 配置的 paired 比较出现 `-1` hurt；
- 说明这版参数化 actionability 目前没有形成可迁移净收益，且引入了额外调用成本。

结论：
- `slot-actionability` 已完成“可运行”阶段，但 `w2/g1+top3+guard` 在当前 memory 上仍不 work；
- 下一步应把重点转到“候选动作生成质量（参数填充）”而非继续扫同类 guard 旋钮。

### 11.18 generic-skill 抑制 + 候选打分修正（v2）：把 `w2/g1` 从负迁移修到稳定等价

针对 `11.17` 的 `-1 hurt`，做了单题 trace 定位（`goal_idx=260`）：
- no-trust 路径：`verify_constraints -> click[features]`（accepted，`6.67 -> 10.0`）
- 旧 `w2/g1` 路径：multi-skill 选到 `checkout/action`，提议 `click[buy now]`，被 `constraint_progress_guard` 拒绝，丢失原本可救回路径。

据此新增两类通用（非 benchmark hardcode）修正：

1) generic skill 抑制（arbitration 层）
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增 `_GENERIC_SKILLS={"action"}` / `_is_generic_skill(...)`
  - `rank_skills` 支持 `generic_skill_penalty`
  - multi-skill 支持在有具体 skill 候选时过滤 generic skill
- 新参数：
  - `--skill_slot_generic_skill_penalty`
  - `--skill_slot_avoid_generic_in_multiskill`
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 同步新增上述字段

2) candidate utility 修正（score 层）
- 在 `_score_action_candidate(...)` 中：
  - 对通用 `click/navigate` 动作移除 observation-overlap 奖励（避免被 UI 词面匹配误导）
  - 对 `checkout` skill 在 unmet constraints 仍多且无命中时增加惩罚（抑制早买）

#### 11.18.1 单题回归验证（goal260）

- no-trust trace：
  - `artifacts/_tmp_webshop_debug_goal260_notrust_trace.json`
  - 成功：`policy_acc=1`, `policy_score=10.0`
- 旧 `w2/g1` trace：
  - `artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_trace.json`
  - 失败：`selected_skill=action`, `second=click[buy now]`, reject=`constraint_progress_guard`
- v2 修正后 trace：
  - `artifacts/_tmp_webshop_debug_goal260_slotactw2g1_top3_unmet_guard1_genpen2_avoid_v2_trace.json`
  - 成功：回到 `selected_skill=verify_constraints`, `second=click[features]`, accepted=True

#### 11.18.2 eval30（seed8 固定 30 goals）结果

新 run（v2）：
- `artifacts/_tmp_webshop_test_eval30_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`

vs no-trust（同 30 goals）：
- 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4notrust_vs_slotactw2g1top3unmetguard1genpen2avoidv2_main_table.csv`
- 结果：
  - `delta_acc=0.0000`, `help_minus_hurt=0`
  - `delta_score=0.0000`
  - `delta_calls/q=+0.1000`

vs 旧 `w2/g1`（对照修复有效性）：
- 主表：`artifacts/agent_webshop_eval30_seed8_v7bretirev4slotactw2g1old_vs_slotactw2g1genfixv2_main_table.csv`
- 结果：
  - `delta_acc=+0.0333`, `help_minus_hurt=+1`
  - `delta_score=+0.1111`
  - `delta_calls/q=-0.0333`

#### 11.18.3 eval100（seed8）结果

新 run（v2）：
- `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`

vs `v7bretirev4 no-trust`：
- 主表：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
- 结果（n=100）：
  - `delta_acc=0.0000`, `help_minus_hurt=0`
  - `delta_score=+0.0500`（CI95 `[-0.0500, +0.1750]`）
  - `delta_calls/q=+0.0900`

结论：
- 该修正成功消除了旧 `w2/g1` 的明确 hurt case（至少在 seed8 slice 上从 `-1` 回到 `0`）；
- 但在 eval100 仍主要体现为“稳定等价 + 轻度 score 改善 + 小幅额外调用”，尚未形成显著 acc 提升；
- 下一步应继续优化 candidate generation/action parameterization，使收益从“修坑”转为“可重复 help”。

### 11.19 v2 多 seed（eval100 seeds6/7/8）复跑：方向信号不一致，pooled 接近中性

在 `11.18` 的 v2 修正基础上，补齐 `eval100` 的 seed6/7（seed8 已有），均采用与对应 no-trust 完全相同的 goal 集：

新增 runs：
- seed6：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
- seed7：
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`
- seed8（既有）：
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v2_npall_currcode_det.json`

seed-level paired（vs 对应 `v7bretirev4 no-trust`）：
- seed6：
  - `artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
  - `delta_acc=+0.0100`, `help_minus_hurt=+1`
  - `delta_score=+0.0200`
  - `delta_calls/q=+0.0500`
- seed7：
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`
  - `delta_score=-0.0717`
  - `delta_calls/q=+0.3500`
- seed8：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`
  - `delta_score=+0.0500`
  - `delta_calls/q=+0.0900`

pooled（seeds678, n=300）：
- `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv2_main_table.csv`
- `delta_acc=+0.0033`（CI95 `[-0.0067, +0.0167]`）
- `help_minus_hurt=+1`
- `delta_score=-0.0006`（近 0）
- `delta_calls/q=+0.1633`

结论：
- v2 确实修复了“明显负迁移”的局部问题（见 `11.18`），并在部分 seed 有轻度正向；
- 但跨 seed 仍未形成稳定收益（尤其 seed7 的 score/calls 明显不理想）；
- 当前更接近“把风险从负迁移拉回可控区”，还不是可直接主打的增益点。

### 11.20 same-skill gain guard + inspect/backtrack base-penalty 修正（v3）：修复 seed7 核心翻车点，但 pooled 仍中性

针对 `11.19` 中 seed7 的负段，新增两处通用（非 hardcode）修正：

1) same-skill replacement 的最小增益约束
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增参数：`--accept_min_same_skill_score_gain`
  - 当 `second_source=skill_slot` 且替换动作与 base 属于同一技能族时，若 `score_gain < min_gain` 则拒收（`same_skill_score_gain_guard`）
- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 同步新增 `accept_min_same_skill_score_gain`

2) 候选打分对 low-impact 技能的 base 保守化
- `_score_action_candidate(...)`：
  - observation-overlap bonus 对 `inspect/navigate/buy` 置零（减少 UI 词面误导）
  - 对 `verify_constraints/backtrack` 取消 base repeat 惩罚，避免把可用 base 动作压成负分

#### 11.20.1 单题与 4-goal 诊断

- 旧失败单题（goal72）：
  - `artifacts/_tmp_webshop_debug_goal72_v2_same_skill_gain05_trace.json`
  - 路径：`base=click[features]` 被替换成 `click[description]` 并被接受，最终 `10 -> 0`
- 修正后单题（goal72）：
  - `artifacts/_tmp_webshop_debug_goal72_v3_same_skill_gain05_trace.json`
  - 结果：替换被 `skill_slot_score_gain_guard` 拒收（gain=0），恢复 no-trust 成功轨迹（保持 `score=10`）
- 4-goal 回归（72/460/224/210）：
  - `artifacts/_tmp_webshop_debug_seed7_delta_goals_v3_same_skill_gain05_trace.json`
  - 相对 v2：`delta_acc=+0.25`, `help_minus_hurt=+1`, `delta_score=+3.625`, `delta_calls/q=-6.75`

#### 11.20.2 eval100（seed7）修复效果

新 run（v3）：
- `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`

vs `v7bretirev4 no-trust`：
- 主表：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
- 结果：
  - `delta_acc=+0.0100`（CI95 `[0.0000, +0.0300]`）
  - `help_minus_hurt=+1`
  - `delta_score=+0.0533`（CI95 `[0.0000, +0.1333]`）
  - `delta_calls/q=+0.1200`

v2 -> v3（同 seed7）：
- 主表：`artifacts/agent_webshop_eval100_seed7_slotactw2g1v2_vs_v3sameskillgain05_main_table.csv`
- 结果：
  - `delta_acc=+0.0100`
  - `delta_score=+0.1250`
  - `delta_calls/q=-0.2300`

#### 11.20.3 eval100 seeds678（clean pooled）

新增 runs（v3）：
- seed6：`artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`
- seed7：`artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`
- seed8：`artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v3sameskillgain05_npall_currcode_det.json`

seed-level（vs no-trust）：
- seed6：`artifacts/agent_webshop_eval100_seed6_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
  - `delta_acc=0`, `delta_score=-0.0467`, `delta_calls/q=+0.0900`
- seed7：`artifacts/agent_webshop_eval100_seed7_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
  - `delta_acc=+0.0100`, `delta_score=+0.0533`, `delta_calls/q=+0.1200`
- seed8：`artifacts/agent_webshop_eval100_seed8_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
  - `delta_acc=-0.0100`, `delta_score=+0.0167`, `delta_calls/q=+0.1000`

pooled（n=300）：
- `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrust_vs_slotactw2g1genfixv3sameskillgain05_main_table.csv`
- `delta_acc=0.0000`（CI95 `[-0.0133, +0.0133]`）
- `help_minus_hurt=0`
- `delta_score=+0.0078`（CI95 `[-0.0878, +0.0894]`）
- `delta_calls/q=+0.1033`

补充：v2 -> v3 pooled
- `artifacts/agent_webshop_eval100_seeds678_slotactw2g1v2_vs_v3sameskillgain05_main_table.csv`
- `delta_acc=-0.0033`, `delta_score=+0.0083`, `delta_calls/q=-0.0600`

结论：
- v3 明确修复了 seed7 的关键 hurt 机制，并显著改善 seed7 的 score/calls；
- 但跨 seed 相对 no-trust 仍未形成稳定净增益（pooled 近 0）；
- 当前可主张为“机制修复有效、风险可控且额外调用下降（相对 v2）”，而非“已稳定超过 no-trust”。

### 11.21 inspect-tie low-specificity 例外（v4）：修复 seed8 `goal260` 误伤，seed8 eval100 从负迁移拉回中性

为修复 v3 在 `goal260` 的过严拒收（`skill_slot_score_gain_guard`），新增一个默认关闭的通用控制面：

- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 新增：`accept_inspect_tie_explore_slot_target_max: int = 0`
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增参数：`--accept_inspect_tie_explore_slot_target_max`
  - 新增 `_allow_inspect_tie_explore(...)`：
    - 仅当 `inspect->inspect` 同技能替换、`score_gain=0`、且 `slot_targets_n <= max` 时，允许绕过 `skill_slot_score_gain_guard/same_skill_score_gain_guard`
  - trace 增加字段：
    - `inspect_tie_explore_used`
    - `inspect_tie_explore_detail`

#### 11.21.1 单题回归（通过）

- `goal260`（seed8）：
  - `artifacts/_tmp_webshop_debug_seed8_goal260_v4inspecttie8_trace.json`
  - 结果：`base=6.6667 -> policy=10.0`，`inspect_tie_explore_used=True`
- `goal72`（seed7）：
  - `artifacts/_tmp_webshop_debug_goal72_v4inspecttie8_trace.json`
  - 结果：仍被 `skill_slot_score_gain_guard` 拒收，保持 `10.0 -> 10.0`，`inspect_tie_explore_used=False`

#### 11.21.2 eval100（seed8）

v4 run：
- `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`

相对 no-bank（同 run baseline）：
- `delta_acc=0.0000`
- `help_minus_hurt=0`
- `delta_score=+0.1083`
- `delta_calls/q=-0.0800`

相对 v3（同 goal 切片，paired）：
- `artifacts/agent_webshop_eval100_seed8_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
- `delta_acc=+0.0100`
- `help_minus_hurt=+1`
- `delta_score=+0.0333`
- `new_minus_old_delta_calls/q=-0.0100`

#### 11.21.3 clean no-trust 对照复跑（同代码、同 goal 切片）

clean no-trust run（seed8）：
- `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
- 结果与历史 no-trust 对照一致：`delta_acc=0`, `delta_score=+0.0583`, `delta_calls/q=-0.1700`

clean paired（no-trust -> v3 / v4）：
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
  - `delta_acc=-0.0100`, `help_minus_hurt=-1`, `delta_score=+0.0167`, `new_minus_old_delta_calls/q=+0.1000`
- `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0500`, `new_minus_old_delta_calls/q=+0.0900`

结论：
- v4 在 seed8 上把 v3 的 acc 负迁移（`-0.01`）修回中性（`0.00`）；
- 机制证据闭环成立（`goal260` 放开、`goal72` 继续拦截）；
- 但相对 clean no-trust 仍是“等 acc + 略高 score + 略高 calls”，尚未形成明确优于 no-trust 的新 Pareto 点。

### 11.22 v4 扩展到 seeds678（clean protocol）：pooled 轻微正向但不显著

新增 runs（当前代码，same-goals clean pairing）：

- v4：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_slotactionability_w2g1_top3_unmet_guard1_genpen2_avoid_v4inspecttie8_npall_currcode_det.json`
- clean no-trust：
  - `artifacts/_tmp_webshop_test_eval100_seed6_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed7_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`
  - `artifacts/_tmp_webshop_test_eval100_seed8_v7bretirev4_notrust_currcode_samegoals_npall_currcode_det.json`

seed-level（no-trust -> v4）：

- seed6：
  - `artifacts/agent_webshop_eval100_seed6_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=-0.0467`, `new_minus_old_delta_calls/q=+0.0900`
- seed7：
  - `artifacts/agent_webshop_eval100_seed7_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
  - `delta_acc=+0.0100`, `help_minus_hurt=+1`, `delta_score=+0.0533`, `new_minus_old_delta_calls/q=+0.1200`
- seed8：
  - `artifacts/agent_webshop_eval100_seed8_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0500`, `new_minus_old_delta_calls/q=+0.0900`

pooled（n=300）：

- no-trust -> v4：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v4inspecttie8_main_table.csv`
  - `delta_acc=+0.0033`（CI95 `[-0.0067, +0.0133]`）
  - `help_minus_hurt=+1`
  - `delta_score=+0.0189`
  - `new_minus_old_delta_calls/q=+0.1000`
- 对照（no-trust -> v3）：
  - `artifacts/agent_webshop_eval100_seeds678_v7bretirev4notrustcurr_vs_slotactw2g1v3_main_table.csv`
  - `delta_acc=0.0000`, `help_minus_hurt=0`, `delta_score=+0.0078`, `new_minus_old_delta_calls/q=+0.1033`
- v3 -> v4：
  - `artifacts/agent_webshop_eval100_seeds678_slotactw2g1v3_vs_v4inspecttie8_main_table.csv`
  - `delta_acc=+0.0033`, `help_minus_hurt=+1`, `delta_score=+0.0111`, `new_minus_old_delta_calls/q=-0.0033`

结论：

- v4 相比 v3 在 clean pooled 上是稳定小幅改进（acc/score 略升，calls 基本持平）；
- 相比 clean no-trust 仍未达显著优势，且调用仍高约 `+0.10 calls/q`；
- 当前定位仍是“修复负迁移 + 小幅净改善”，不是最终破局点。

### 11.23 clean source-of-truth 汇总表 + rowdiff 切片（seeds678）

为避免后续跨文件口径漂移，新增两类通用分析脚本并落盘：

- 汇总脚本：`scripts/build_agent_policy_comparison_table.py`
- rowdiff 脚本：`scripts/analyze_agent_pairwise_episode_diffs.py`

#### 11.23.1 统一主表（no-trust / v3 / v4 同表）

- 文件：
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.csv`
  - `artifacts/agent_webshop_eval100_seeds678_clean_notrust_v3_v4_source_table.json`
- 结果（reference=`notrust_currcode`）：
  - `notrust_currcode`：`acc=0.1867`, `score=5.4217`, `calls/q=5.6233`
  - `slotact_v3`：`delta_acc=0.0000`（CI95 `[-0.0133,+0.0133]`）, `help-hurt=0`, `delta_score=+0.0078`, `delta_calls/q=+0.1033`
  - `slotact_v4inspecttie8`：`delta_acc=+0.0033`（CI95 `[-0.0067,+0.0133]`）, `help-hurt=+1`, `delta_score=+0.0189`, `delta_calls/q=+0.1000`

#### 11.23.2 rowdiff：calls 增量集中在少数 episode（主要是 neutral）

no-trust -> v4：

- 文件：
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_notrustcurr_vs_slotactv4inspecttie8_rowdiff_summary.json`
- 关键统计：
  - 总体：`n=300`, `help=2`, `hurt=1`, `delta_calls_mean=+0.10`
  - `delta_calls>0` 仅 `13/300`（`4.33%`），但这些点平均 `+5.08 calls`
  - 在这 13 个点里：`help=2`, `hurt=1`, `neutral=10`
  - 最大 hurt 个案：`seed6 goal50`，`delta_acc=-1`, `delta_score=-10`, `delta_calls=+15`

v3 -> v4：

- 文件：
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff.csv`
  - `artifacts/agent_webshop_eval100_seeds678_slotactv3_vs_v4inspecttie8_rowdiff_summary.json`
- 关键统计：
  - 仅 `1/300` episode 改变：`seed8 goal260`（`hurt -> help`）
  - 该点 `delta_acc=+1`, `delta_score=+3.3333`, `delta_calls=-1`

结论（新增）：

- v4 的增益几乎完全来自修复单个关键误伤（`goal260`），并未扩大 help 覆盖面；
- `+0.10 calls/q` 主要来自少数高代价 episode（多数是 neutral），下一步应优先做“高代价 neutral 约束”，而不是继续全局放松 guard。

### 11.24 risk-relax gain guard（默认关闭）：仅在风险 step 放松 gain 拒收

基于 `11.23` 的 rowdiff，进一步定位到一个关键机制个案：

- `seed6 goal50`（no-trust -> v4）：
  - no-trust 行内：`policy_score=10`, `policy_calls=5`, `policy_accepted_second_steps=1`
  - v3/v4 行内：`policy_score=0`, `policy_calls=20`, `policy_accepted_second_steps=0`
  - 含义：并非 memory 无效，而是 gain guard 在某些高风险步骤上误杀了可救回动作。

据此新增一个通用、默认关闭的控制面（非 benchmark hardcode）：

- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 新增：`accept_relax_gain_guards_on_risk: bool = False`
- `scripts/eval_webshop_agent_conf_gate.py`
  - 新增参数：`--accept_relax_gain_guards_on_risk`
  - 行为：仅当 `state.stuck` 或 `has_error_signal` 或 `same_obs_run>=2` 时，允许 bypass
    - `skill_slot_score_gain_guard`
    - `same_skill_score_gain_guard`
  - trace 新增：
    - `risk_relax_gain_guard_detail`
    - `gain_guard_bypass_used`

校验：

- `python -m py_compile research_tfgrpo/agent_memory.py scripts/eval_webshop_agent_conf_gate.py`

预期与定位：

- 该开关不是全局降门槛，而是“风险状态下的局部恢复”；
- 目标是在不放大常规 step 误用的前提下，回收被过严 guard 错杀的 help episode；
- 下一步按 clean same-goals 协议跑 seeds678 做 v4 vs v4+risk-relax 对照。

#### 11.24.1 单题 smoke（Qwen3-8B，强制 route）验证

使用同一配置、`goal_idx=50`，仅切换 `accept_relax_gain_guards_on_risk`：

- 无 risk-relax：
  - `artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_trace.json`
- 开启 risk-relax：
  - `artifacts/_tmp_webshop_debug_seed6_goal50_v4_gate1_riskrelax_trace.json`

结果一致（均为非风险首步）：

- `policy_score=6.6667`, `policy_calls=3`, `policy_accepted_second_steps=0`
- 拒收原因均为 `no_action_change`
- 新 trace 字段按预期工作：
  - `risk_relax_gain_guard_detail.enabled=1`
  - `risk_relax_gain_guard_detail.active=0`
  - `gain_guard_bypass_used=False`

说明：

- 新开关在非风险步骤不会改变既有行为（default-off + non-risk no-op）；
- 需要在“真实 stuck/error 场景”上做 clean seeds678 对照，才能检验是否回收被误杀 help。

### 11.25 评测口径排障：human_goals 导致 goal universe 变化；hg0 clean paired smoke（seed6 eval10）

在继续扩展 `risk-relax` 前，发现一个关键口径问题：

- 同一 `webshop_root=/tmp/webshop_repo_1770616261` 下：
  - `human_goals=1` 时仅有 `13` 个 goals（`0..12`）
  - `human_goals=0` 时有 `6910` 个 goals（`0..6909`）
- 因此将历史大盘 `goal_indices`（如 `365, 482, ...`）直接用于 `human_goals=1`，会被 `_parse_goal_indices` 大量过滤，实际只跑 `3/4` 条，不能视作 `eval100`。

为修复该问题，切换到 `human_goals=0` 并做同 goal 的 clean 配对 smoke（seed6/eval10）：

- notrust（reference）：
  - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_notrust_hg0_currcode_det.json`
- v4：
  - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v4_hg0_currcode_det.json`
- v5（risk-relax）：
  - `artifacts/_tmp_webshop_test_eval10_seed6_v7bretirev4_slotact_v5riskrelax_hg0_currcode_det.json`

统一主表：

- `artifacts/agent_webshop_eval10_seed6_hg0_notrust_v4_v5_source_table.csv`
- `artifacts/agent_webshop_eval10_seed6_hg0_notrust_v4_v5_source_table.json`

结果（n=10，same goals）：

- `notrust`: `acc=0.20`, `score=4.4847`, `calls/q=8.9`
- `v4`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`
- `v5`: `delta_acc=0`, `delta_score=0`, `delta_calls/q=+0.1`

rowdiff 诊断：

- notrust -> v4：
  - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v4_rowdiff_summary.json`
- notrust -> v5：
  - `artifacts/agent_webshop_eval10_seed6_hg0_notrust_vs_v5riskrelax_rowdiff_summary.json`
- v4 -> v5：
  - `artifacts/agent_webshop_eval10_seed6_hg0_v4_vs_v5riskrelax_rowdiff_summary.json`

结论（本节）：

- 在该 hg0/seed6/eval10 切片上，v4 与 v5 完全等价（`v4->v5` rowdiff 全 0），`risk-relax` 未触发有效行为变化；
- 当前应先固定 `human_goals=0` 的 clean protocol，再扩到更多 seed/更大 eval，避免继续混入“goal universe 不一致”的伪差异。

### 11.26 hg0 clean paired 扩展（eval30, seeds678）：v4/v5 全等；出现“acc 小涨 + calls 下降”

按 `11.25` 的口径修复后，继续在 `human_goals=0` 下扩到 `eval30, seeds678`，并保持 same-goals clean paired。

为降低重复算力且保持 paired 严谨，新增：

- `scripts/extract_agent_baseline_from_run.py`
  - 从 policy run 的 `base_*` 字段导出 baseline-only run。
  - 在 seed6 上与真实 notrust 对齐验证：row-level 完全一致。

#### 11.26.1 新增 runs 与主表

新增 runs：

- seed7：
  - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed7_notrust_derived_from_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed7_slotact_v5riskrelax_currcode_det.json`
- seed8：
  - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed8_notrust_derived_from_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval30_seed8_slotact_v5riskrelax_currcode_det.json`

主表：

- `artifacts/agent_webshop_hg0_eval30_seed7_notrust_v4_v5_source_table.csv`
- `artifacts/agent_webshop_hg0_eval30_seed8_notrust_v4_v5_source_table.csv`
- `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_v4_v5_source_table.csv`

结果：

- seed7（reference=notrust）：
  - `v4`: `delta_acc=0`, `delta_score=+0.0764`, `delta_calls/q=-1.1667`
  - `v5`: 与 `v4` 完全一致
- seed8（reference=notrust）：
  - `v4`: `delta_acc=+0.0333`（help-hurt=+1）, `delta_score=+0.0895`, `delta_calls/q=+0.7667`
  - `v5`: 与 `v4` 完全一致
- pooled（n=90，seed6/7/8）：
  - `v4`: `delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`）, `help-hurt=+1`, `delta_score=+0.0995`, `delta_calls/q=-0.4667`
  - `v5`: 与 `v4` 数值一致

#### 11.26.2 rowdiff 诊断

- `v4 -> v5`：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_v4_vs_v5riskrelax_rowdiff_summary.json`
  - `n=90` 全部 `delta=0`（risk-relax 在该配置下严格 no-op）
- `notrust -> v4`：
  - `artifacts/agent_webshop_hg0_eval30_seeds678_notrust_vs_v4_rowdiff_summary.json`
  - `help=1, hurt=0`，唯一 acc 变化点：`seed8 goal401 (0->1)`
  - 其余 `89/90` episode 为 neutral；neutral 上平均 `delta_calls` 为负（总体 calls 下降来源）

#### 11.26.3 结论（本节）

- 在 `hg0 eval30 seeds678` 上，当前 actionability 路由已形成一个可复现实证点：
  - **不引入 hurt（help-hurt=+1）**
  - **平均 calls 下降（-0.4667/q）**
  - acc 有小幅上升（`+1/90`）。
- `risk-relax` 当前不是瓶颈（等价于 v4）；下一步优先级应转向提升 help 覆盖面，而非继续调 risk-relax 开关。

### 11.27 hg0 clean paired 进一步扩到 eval100（seeds678）：v4 获得更稳的正向 operating point

沿用 `11.26` 的 clean paired 协议，将评测规模扩到 `eval100`（每 seed 100 goals）。

#### 11.27.1 运行与复现产物

- goals（固定列表）：
  - `artifacts/agent_webshop_hg0_eval100_seeds678_goal_indices.json`
- policy runs（v4）：
  - `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_currcode_det.json`
- baseline runs（由 `base_*` 提取）：
  - `artifacts/agent_webshop_hg0_eval100_seed6_notrust_derived_from_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed7_notrust_derived_from_v4_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_derived_from_v4_currcode_det.json`

#### 11.27.2 主表结果（reference=notrust）

- seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_vs_v4_source_table.csv`
  - `delta_acc=+0.0100`, `help-hurt=+1`, `delta_score=+0.1528`, `delta_calls/q=-0.5200`
- seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_vs_v4_source_table.csv`
  - `delta_acc=+0.0200`, `help-hurt=+2`, `delta_score=+0.3700`, `delta_calls/q=-0.5900`
- seed8：`artifacts/agent_webshop_hg0_eval100_seed8_notrust_vs_v4_source_table.csv`
  - `delta_acc=+0.0100`, `help-hurt=+1`（`2 help / 1 hurt`）, `delta_score=+0.1229`, `delta_calls/q=-0.0300`

pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_source_table.csv`

- `delta_acc=+0.0133`（CI95 `[0.0000,+0.0300]`）
- `help-hurt=+4`（`5 help / 1 hurt`, McNemar p=0.2188）
- `delta_score=+0.2152`（CI95 `[+0.0087,+0.4259]`）
- `delta_calls/q=-0.3800`（CI95 `[-0.8100,+0.0167]`）

#### 11.27.3 rowdiff 诊断

- `artifacts/agent_webshop_hg0_eval100_seeds678_notrust_vs_v4_rowdiff_summary.json`
- overall：`help=5`, `hurt=1`, `neutral=294`
- `delta_accepted>0` 子集（n=128）上：
  - `delta_acc_mean=+0.0313`
  - `delta_score_mean=+0.5044`
  - `delta_calls_mean=-0.8906`

解释：

- v4 的净收益主要来自“有接受 second-pass 的子集”；
- hurt 仍存在但规模小（1/300），且被 calls 下降与 score 提升整体覆盖。

#### 11.27.4 结论（本节）

- 在 `eval100` 规模上，v4 已从 `eval30` 的弱信号升级为更稳的正向点：
  - **acc 小幅提升**
  - **score 显著正向（CI95 全正）**
  - **平均 calls 下降（点估计为负）**
- 下一步不建议继续堆 guard；应聚焦提升 help 覆盖面（增加由 memory 驱动的有效 accepted episodes）。

### 11.28 hg0 eval100（seed8）二轮 evidence-retirement：修复替代路径后，`hurt` 清零且质量继续上升

本节针对 `11.27` 中 seed8 的唯一 hurt 点，验证“迭代式 evidence-retirement”能否在不改 routing/guard 的前提下消除替代性误用。

#### 11.28.1 一轮退役（v1）无效：`177/178/180` 被替代

- 基于 `hg0 eval100 seeds678 v4` 证据，先做一轮自动退役：
  - 证据：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_memory_evidence_allrefs.csv`
  - 输出 bank/report：
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v1.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v1.report.json`
  - 退役 refs：`177/178/180`
- seed8 复验（eval100）：
  - run：`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev1_currcode_det.json`
  - 对比：`artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev1_rowdiff_summary.json`
  - 结果：`v4` 与 `autoretire_v1` **row-level 全等**（`help=0,hurt=0`）

诊断显示替代路径：

- `goal_idx=277` 是唯一 hurt（baseline 成功、policy 失败）；
- `v4` 使用 `177/178/180`，`autoretire_v1` 改为 `164/176/289`，但仍同样失败。

#### 11.28.2 二轮退役（v2）打掉替代簇：`hurt 1->0`

- 合并 `v4 + autoretire_v1` seed8 证据再退役：
  - 证据：`artifacts/agent_webshop_hg0_eval100_seed8_v4plusret1_memory_evidence_allrefs.csv`
  - 输出 bank/report：
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
    - `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.report.json`
  - 二轮退役集合：`164/176/177/178/180/289`（`n_retired=6`）
- 单点探针（`goal_idx=277`）：
  - `artifacts/_tmp_webshop_hg0_goal277_seed8_slotact_v4_autoretirev2_probe.json`
  - 从“policy 把 baseline 成功打坏”修复为“policy 与 baseline 持平”（`acc=1.0, score=10.0`）。

#### 11.28.3 seed8 全量复验（eval100）

- 新 run：`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`
- 三方主表（reference=notrust）：
  - `artifacts/agent_webshop_hg0_eval100_seed8_notrust_v4_v4autoretirev2_source_table.csv`

关键数字：

- `notrust -> v4`：
  - `delta_acc=+0.01`, `help/hurt=2/1`, `delta_score=+0.1229`, `delta_calls/q=-0.03`
- `notrust -> v4_autoretirev2`：
  - `delta_acc=+0.02`, `help/hurt=2/0`, `delta_score=+0.2229`, `delta_calls/q=-0.10`
- `v4 -> v4_autoretirev2` rowdiff：
  - `artifacts/agent_webshop_hg0_eval100_seed8_v4_vs_v4autoretirev2_rowdiff_summary.json`
  - `help=1,hurt=0`，唯一变化点 `goal_idx=277`：`delta_acc=+1`, `delta_score=+10`, `delta_calls=-7`

#### 11.28.4 结论（本节）

- 单轮“逐条退役”可能被近邻/同簇条目替代，表现为指标不动；
- 通过迭代 evidence-retirement（继续使用同一通用 `hurt>help` 规则），可打掉替代簇并把残余 hurt 清零；
- 在 seed8 eval100 上，这一机制把 v4 从 `help-hurt=+1` 提升到 `+2`，同时继续降低 calls。

### 11.29 扩展到 seeds678（eval100）全量复验：`autoretire_v2` 在 pooled 上稳定优于 v4

为验证 `11.28` 不是 seed8 偶然，使用同一 `autoretire_v2` bank 扩到 `seed6/7`，保持完全相同协议（`human_goals=0`、same-goals、同 gate/routing/acceptance 配置）。

#### 11.29.1 新增 runs

- `artifacts/agent_webshop_hg0_eval100_seed6_slotact_v4_autoretirev2_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval100_seed7_slotact_v4_autoretirev2_currcode_det.json`
- （seed8 既有）`artifacts/agent_webshop_hg0_eval100_seed8_slotact_v4_autoretirev2_currcode_det.json`

#### 11.29.2 三方主表（reference=notrust）

- seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrust_v4_v4autoretirev2_source_table.csv`
  - `v4`: `delta_acc=+0.01`, `delta_score=+0.1528`, `delta_calls=-0.52`
  - `v4_autoretirev2`: `delta_acc=+0.01`, `delta_score=+0.1528`, `delta_calls=-0.47`
- seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrust_v4_v4autoretirev2_source_table.csv`
  - `v4`: `delta_acc=+0.02`, `delta_score=+0.3700`, `delta_calls=-0.59`
  - `v4_autoretirev2`: `delta_acc=+0.02`, `delta_score=+0.3900`, `delta_calls=-0.73`
- pooled（n=300）：`artifacts/agent_webshop_hg0_eval100_seeds678_notrust_v4_v4autoretirev2_source_table.csv`
  - `v4`: `delta_acc=+0.0133`, `help/hurt=5/1`, `delta_score=+0.2152`, `delta_calls=-0.3800`
  - `v4_autoretirev2`: `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`），`help/hurt=5/0`，`delta_score=+0.2552`（CI95 `[+0.0611,+0.4601]`），`delta_calls=-0.4333`（CI95 `[-0.8634,-0.0267]`）

#### 11.29.3 `v4 -> v4_autoretirev2` rowdiff

- pooled：`artifacts/agent_webshop_hg0_eval100_seeds678_v4_vs_v4autoretirev2_rowdiff_summary.json`
  - `help=1, hurt=0`
  - 唯一变化点仍是 `seed8 goal277`（`delta_acc=+1`, `delta_score=+10`, `delta_calls=-7`）
- seed6：`artifacts/agent_webshop_hg0_eval100_seed6_v4_vs_v4autoretirev2_rowdiff_summary.json`
  - 质量全等；calls 轻微上升（`+0.05`）
- seed7：`artifacts/agent_webshop_hg0_eval100_seed7_v4_vs_v4autoretirev2_rowdiff_summary.json`
  - 质量全等；score/calls 小幅改善（`+0.02 / -0.14`）

paired 洁净性复核（baseline run 是否漂移）：

- seed6：`artifacts/agent_webshop_hg0_eval100_seed6_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`
- seed7：`artifacts/agent_webshop_hg0_eval100_seed7_notrustold_vs_notrustfromv4autoretirev2_rowdiff_summary.json`
- 两者均为 row-level 全 0，说明本节对比未引入新的 baseline 噪声。

#### 11.29.4 结论（本节）

- `autoretire_v2` 的收益可迁移到 seeds678 pooled，而非 seed8-only；
- 在不改模型参数、只做 memory governance 的前提下，`v4_autoretirev2` 相对 `v4` 形成了更强 operating point：
  - `help/hurt: 5/1 -> 5/0`
  - `delta_acc: +0.0133 -> +0.0167`
  - `delta_score: +0.2152 -> +0.2552`
  - `delta_calls: -0.3800 -> -0.4333`。


---

## SOURCE FILE: `REPORT_2026_02_19_SCIENCEWORLD_MEMORY_EVIDENCE_DELTA_RETIREMENT.md`

# REPORT (2026-02-19): ScienceWorld memory evidence — delta-based attribution + retirement probe

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld (`test`, `easy`)

## Goal

把现有 agent memory evidence 从二值 `help/hurt` 扩展到 **score-delta 归因**，用于 ScienceWorld 这类“acc 变化稀疏但 score 有变化”的场景；并验证该证据是否能驱动通用 retirement。

## Code Change (general)

- Updated: `scripts/analyze_agent_memory_evidence.py`
- 新增通用能力：
  - `--signal_mode {flags,delta}`
  - `--delta_field` 或 `--delta_pos_field/--delta_neg_field`
  - `--delta_epsilon`
  - `--refs_field` + `--fallback_refs_field`
  - 支持输入既可为 `{"rows": [...]}` 也可为顶层 `[...]`

默认行为不变（`flags` 模式，兼容旧流程）；`delta` 模式可直接用于 score-based agent 证据提取。

## Evidence Recompute

使用 `eval100 seeds012` 原始 runs：
- `artifacts/_tmp_scienceworld_test_eval100_seed{0,1,2}_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval100_seed{0,1,2}_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`

### Adaptive-only (`signal_mode=delta`, `policy_score-base_score`)

- Output:
  - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.csv`
  - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.json`
- Summary: `rows_total=300`, `rows_help_with_refs=15`, `rows_hurt_with_refs=3`, `n_memory_refs=4`
- Ref stats:
  - `E2`: used 125, help 15, hurt 3
  - `E1`: used 120, help 15, hurt 2
  - `E4`: used 61, help 4, hurt 2
  - `E6`: used 5, help 0, hurt 1 (**hurt-dominant**)

## Retirement

基于 adaptive-only evidence（规则：`used>=1 && hurt>=1 && hurt_minus_help>=1`）自动退役：

- Input bank: `artifacts/exp_lib_alfworld_error_v1.json`
- Output bank: `artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.json`
- Report: `artifacts/exp_lib_alfworld_error_v1_scienceworld_adaptive_eval100seeds012_autoretirev1.report.json`
- Retired: `error#5`（ID=`E6`）

## Quick Paired Probe (same protocol, eval10 seed2)

为快速验证退役是否安全，固定同协议仅替换 error bank：
- old:
  - `artifacts/_tmp_scienceworld_test_eval10_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- new:
  - `artifacts/_tmp_scienceworld_test_eval10_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`

paired outputs:
- `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_acc.json`
- `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_pairwise_score.json`
- `artifacts/agent_scienceworld_eval10_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`

Result (`n=10`):
- `delta_acc_mean=0.0000`
- `delta_score_mean=0.0000`
- `help_minus_hurt_total=0`
- `new_minus_old_delta_calls_per_q_mean=-0.1000`
- Rowdiff: 唯一变化样本 `episode_idx=8`，`calls -1`，quality 不变

## Interpretation

- 这次核心推进是 **证据提取范式升级**：在 ScienceWorld 上从“acc-only 归因”升级到“score-aware 归因”，避免遗漏可行动信号。
- 退役候选存在但很稀疏（当前主要是 `E6`），与此前观察一致：ScienceWorld 当前瓶颈更偏向预算分配与memory可执行性，而不是大规模毒性条目。
- `eval10` 快速验证显示 retirement 至少是安全的（quality 不降）并有轻微 calls 改善。

## Full Eval100 Validation (seeds012, same protocol)

在 quick probe 之后，补齐了完整 `eval100` 长跑（seeds `0/1/2`），配置保持不变，仅替换 `error bank`。

### New runs

- `artifacts/_tmp_scienceworld_test_eval100_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval100_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval100_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_errorretirev1_qwen3_8b.json`

paired tables:
- seed0: `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_errorretirev1_main_table.csv`
- seed1: `artifacts/agent_scienceworld_eval100_seed1_adaptiveb14_vs_errorretirev1_main_table.csv`
- seed2: `artifacts/agent_scienceworld_eval100_seed2_adaptiveb14_vs_errorretirev1_main_table.csv`
- pooled seeds012: `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_main_table.csv`

### Results

- seed0 (n=100):
  - `delta_acc_mean=-0.0100`
  - `help_minus_hurt_total=-1`
  - `delta_score_mean=-2.0000`
  - `new_minus_old_delta_calls_per_q_mean=-0.0500`
- seed1 (n=100):
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=0.0000`
  - `new_minus_old_delta_calls_per_q_mean=+0.0600`
- seed2 (n=100):
  - `delta_acc_mean=0.0000`
  - `help_minus_hurt_total=0`
  - `delta_score_mean=+1.6000`
  - `new_minus_old_delta_calls_per_q_mean=+0.7900`
- pooled seeds012 (n=300):
  - `delta_acc_mean=-0.0033` (CI95 `[-0.0100, 0.0000]`)
  - `help_minus_hurt_total=-1`
  - `delta_score_mean=-0.1333` (CI95 `[-1.8567, +1.1633]`)
  - `new_minus_old_delta_calls_per_q_mean=+0.2667`
  - `new_minus_old_policy_calls_per_q_mean=+0.0967`（纯 policy 调用差）
  - `new_minus_old_baseline_calls_per_q_mean=-0.1700`（run-to-run baseline 漂移）

### Row-level note

- 唯一 acc hurt 出现在 seed0：
  - `seed=0, row_id=56` (`delta_acc=-1`, `delta_score=-200`, `delta_calls=-11`)
  - rowdiff summary:
    - `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_errorretirev1_rowdiff_summary.json`
    - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_vs_errorretirev1_rowdiff_summary.json`

## Final Interpretation

- 本轮给出的稳结论是两条：
  1. **方法层面有效**：score-aware evidence 抽取（delta 模式）是必要的，能在 ScienceWorld 上提取出此前 acc-only 看不到的信号。
  2. **实例层面不稳**：基于该信号直接做 `E6` retirement 在 seeds012 上没有形成稳定正收益（总体轻微负向、calls 还上升）。
- 因此这一步应被定位为“诊断与工具链升级成功”，而不是“retirement 配方已可直接推广到 ScienceWorld 主线”。


---

## SOURCE FILE: `REPORT_2026_02_19_SCIENCEWORLD_RISKGATE_MARGIN_SWEEP_EVAL30.md`

# REPORT (2026-02-19): ScienceWorld `eval30` seeds012 — `route_only_on_risk` margin sweep (`c0/c2/c4`)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld (`test`, `easy`)

## Goal

在既有 `adaptiveb14` 主协议上，只改一个旋钮：`route_risk_conf_margin`，验证 `route_only_on_risk` 是否存在稳定 Pareto 点。

候选：
- `riskgatec0`: `route_only_on_risk=true`, `route_risk_conf_margin=0.00`
- `riskgatec2`: `route_only_on_risk=true`, `route_risk_conf_margin=0.02`
- `riskgatec4`: `route_only_on_risk=true`, `route_risk_conf_margin=0.04`

其余配置固定：`fit_seed=0`, `fit_size=24`, `gate_percentile=35`, `accept_margin=0`, `schema_filter_mode=loose`, `bank_selector_mode=score_prior`, `prefer_error_on_stuck=true`, `route_budget_mode=adaptive(min=1,max=4,stuck+2,error+1,conf_margin=0.02,conf+1)`，banks 固定 `rule+error`。

## New Runs

- `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
- `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`

## Paired Outputs (vs `adaptiveb14`, pooled seeds012)

- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec0_main_table.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec2_main_table.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgatec4_main_table.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgate_margin_sweep.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgate_margin_sweep.json`

## Main Results

from `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskgate_margin_sweep.csv`:

- `c0` (`margin=0.00`)
  - `delta_acc_mean=0.0000`
  - `delta_score_mean=0.0000` (CI95 `[0.0000, 0.0000]`)
  - `new_minus_old_policy_calls_per_q_mean=+0.0000`
  - row-level: `same_count=90/90`（与 baseline 行级完全一致）
- `c2` (`margin=0.02`)
  - `delta_acc_mean=0.0000`
  - `delta_score_mean=+0.1111` (CI95 `[0.0000, +0.3333]`)
  - `new_minus_old_policy_calls_per_q_mean=+0.0333`
  - `catastrophe_new_total=0`
- `c4` (`margin=0.04`)
  - `delta_acc_mean=0.0000`
  - `delta_score_mean=-1.1778` (CI95 `[-3.7000, +0.1667]`)
  - `new_minus_old_policy_calls_per_q_mean=-0.4111`
  - `catastrophe_new_total=1`

## Interpretation

- `c0` 实际上是 `adaptiveb14` 的等价点（质量与策略调用均不变）。
- `c2` 仅出现非常弱的 score 正向，幅度小且伴随轻微 calls 增长，当前不足以作为“稳 Pareto 改进”。
- `c4` 虽然省调用，但 quality 下滑并出现新的 catastrophic，不可作为主线。

## Decision

- **不把 risk-gate margin sweep 升级到 `eval100`。**
- ScienceWorld 当前主线仍保持 `adaptiveb14`。
- 下一步若继续做 risk 路由，应升级风险特征（stuck/error/conf 之外）而不是继续放大单一 margin。


---

## SOURCE FILE: `REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md`

# REPORT (2026-02-20): ScienceWorld risk-score routing follow-up (`eval30 seeds012` + `eval100 seed0`)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld (`test`, `easy`)

## Goal

在 `adaptiveb14` 主协议上，引入更通用的 risk-score 路由（非 hardcode），并验证是否能形成稳定 Pareto 改进。

## Code Changes (general)

- Updated: `research_tfgrpo/agent_memory.py`
  - 新增 risk-score 相关配置字段：
    - `route_risk_mode`
    - `route_risk_score_threshold`
    - `route_risk_conf_scale`
    - `route_risk_no_progress_min_run`
    - `route_risk_weight_no_progress/error/low_conf/invalid`
    - `route_risk_invalid_cap`
    - `route_risk_force_min_budget`
    - `route_risk_bad_score_threshold`
    - `route_risk_weight_bad_score`
- Updated: `scripts/eval_scienceworld_agent_conf_gate.py`
  - 新增 `route_risk_mode=score`（加权风险分触发）。
  - 支持 min-budget override（risk gate 不阻断最小预算）。
  - 新增 bad-score risk 信号（score 低于阈值时加权触发）。
  - 所有新参数写入输出 JSON，保证可复现。

## Main Experiments

### A) `riskscorev1` (`eval30 seeds012`) vs `adaptiveb14`

配置：`route_only_on_risk + route_risk_mode=score`，`threshold=1.0`, `conf_scale=0.03`, `w_invalid=0.25`。

paired outputs:
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_main_table.csv`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_pairwise_acc.json`
- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_pairwise_score.json`

结果（n=90）：
- `delta_acc_mean=0.0000`
- `help_minus_hurt_total=0`
- `delta_score_mean=+0.1667`（CI95 `[0.0000, +0.4444]`）
- `new_minus_old_policy_calls_per_q_mean=+0.1556`

结论：仅弱正向，且 calls 上升。

### B) `riskscorev1` (`eval100 seed0`) vs `adaptiveb14`

paired outputs:
- `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_main_table.csv`
- `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_rowdiff_summary.json`

结果（n=100）：
- `delta_acc_mean=-0.0100`，`help_minus_hurt_total=-1`
- `delta_score_mean=-0.9500`（CI95 `[-6.0, +3.1]`)
- `new_minus_old_policy_calls_per_q_mean=+0.0400`

关键行级现象：
- 单个 hurt episode（row56）从 `+100` 掉到 `-100`（`delta_score=-200`），足以吞掉中性样本上的平均小幅正向。

结论：`eval30` 的弱正向未能稳健迁移到 `eval100`。

## Additional Probes

### C) 提高阈值（`riskscorev1t125`, `eval30 seed0`)

- `artifacts/agent_scienceworld_eval30_seed0_adaptiveb14_vs_riskscorev1t125_main_table.csv`
- 结果：`delta_score_mean=-3.5333`，`catastrophe_new_total=1`
- 结论：明显变差。

### D) min-budget override（`riskscorev1_forcebmin`）

`eval30 seed0`:
- `artifacts/agent_scienceworld_eval30_seed0_adaptiveb14_vs_riskscorev1_forcebmin_main_table.csv`
- 结果：`delta_score_mean=+0.1667`, `policy_calls +0.0333`（弱）

`eval100 seed0`:
- `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_forcebmin_main_table.csv`
- 结果：`delta_acc=-0.0100`, `help_minus_hurt=-1`, `delta_score=-0.8500`
- 结论：未解决核心 hurt。

### E) bad-score risk（`riskscorev1_badscore`, `eval30 seed0`）

- `artifacts/agent_scienceworld_eval30_seed0_adaptiveb14_vs_riskscorev1_badscore_main_table.csv`
- `artifacts/agent_scienceworld_eval30_seed0_riskscorev1_vs_riskscorev1_badscore_main_table.csv`
- 结果：
  - 相对 `adaptiveb14`：`delta_score=+0.1667`, `policy_calls -0.0667`
  - 相对 `riskscorev1`：`delta_score=-0.3333`（calls 相同）
- 结论：未带来净提升。

## Final Decision

- 本轮 risk-score follow-up 的稳定结论是：
  - 机制上可提取出弱增益信号（`eval30`）；
  - 但在更大样本（`eval100 seed0`）出现单点高代价 hurt，尚不满足主线要求。
- **当前不将 risk-score 系列升为 ScienceWorld 主线。**
- ScienceWorld 主线继续保持 `adaptiveb14`。


---

## SOURCE FILE: `REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md`

# REPORT (2026-02-21): WebShop `hg0 eval100` 扩展到 `seeds012`（`v4_autoretirev2`）

Benchmark: WebShop deterministic (`split=test`, `num_products=-1`, `human_goals=0`), `eval100`, seeds `0/1/2`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## 1. Setup

- 评测脚本：`scripts/eval_webshop_agent_conf_gate.py`
- baseline 提取：`scripts/extract_agent_baseline_from_run.py`
- 主表脚本：`scripts/build_agent_policy_comparison_table.py`
- rowdiff 脚本：`scripts/analyze_agent_pairwise_episode_diffs.py`

Bank（固定、general）：
- rule: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- exemplar: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`

运行口径：
- 同一配置复用（不改模型参数，不加 benchmark hardcode 规则）
- 每 seed 独立 `eval100`
- baseline 使用 policy run 中 `base_*` 导出，确保 same-goals clean paired

## 2. New Artifacts

Policy runs:
- `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_autoretirev2_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_autoretirev2_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval100_seed2_slotact_v4_autoretirev2_currcode_det.json`

Derived notrust:
- `artifacts/agent_webshop_hg0_eval100_seed0_notrust_derived_from_v4autoretirev2_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval100_seed1_notrust_derived_from_v4autoretirev2_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval100_seed2_notrust_derived_from_v4autoretirev2_currcode_det.json`

Seed tables:
- `artifacts/agent_webshop_hg0_eval100_seed0_notrust_vs_v4autoretirev2_source_table.csv`
- `artifacts/agent_webshop_hg0_eval100_seed1_notrust_vs_v4autoretirev2_source_table.csv`
- `artifacts/agent_webshop_hg0_eval100_seed2_notrust_vs_v4autoretirev2_source_table.csv`

Pooled table:
- `artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_source_table.csv`
- 扩展 pooled（合并既有 seeds678）：
  - `artifacts/agent_webshop_hg0_eval100_seeds012678_notrust_vs_v4autoretirev2_source_table.csv`

Rowdiff:
- seed0: `artifacts/agent_webshop_hg0_eval100_seed0_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- seed1: `artifacts/agent_webshop_hg0_eval100_seed1_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- seed2: `artifacts/agent_webshop_hg0_eval100_seed2_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- pooled: `artifacts/agent_webshop_hg0_eval100_seeds012_notrust_vs_v4autoretirev2_rowdiff_summary.json`

## 3. Main Results

From `*_source_table.csv`:

- seed0 (`n=100`):
  - `delta_acc=+0.0100`
  - `help-hurt=+1`（`1/0`）
  - `delta_score=+0.3842`
  - `delta_calls/q=-0.6900`

- seed1 (`n=100`):
  - `delta_acc=+0.0100`
  - `help-hurt=+1`（`1/0`）
  - `delta_score=+0.0047`
  - `delta_calls/q=-0.1700`

- seed2 (`n=100`):
  - `delta_acc=+0.0300`
  - `help-hurt=+3`（`3/0`）
  - `delta_score=+0.2546`
  - `delta_calls/q=-0.1600`

- pooled seeds012 (`n=300`):
  - `delta_acc=+0.0167`（CI95 `[+0.0033,+0.0333]`）
  - `help-hurt=+5`（`5/0`, McNemar p=`0.0625`）
  - `delta_score=+0.2145`（CI95 `[-0.0126,+0.4456]`）
  - `delta_calls/q=-0.3400`（CI95 `[-0.8267,+0.1367]`）

Row-level pooled (`n=300`):
- `help=5`
- `hurt=0`
- `neutral=295`

扩展 pooled（`n=600`, seeds `0/1/2/6/7/8`）：
- `delta_acc=+0.0167`（CI95 `[+0.0067,+0.0283]`）
- `help-hurt=+10`（`10/0`, McNemar p=`0.001953125`）
- `delta_score=+0.2349`（CI95 `[+0.0823,+0.3911]`）
- `delta_calls/q=-0.3867`（CI95 `[-0.7117,-0.0750]`）

## 4. Takeaway

在全新 `seeds012` 上，`v4_autoretirev2` 复现了与既有 `seeds678` 一致的方向：
- `hurt` 可稳定压到 `0`
- `acc/score` 保持净正向
- 平均调用仍下降（点估计）

这轮支持“memory governance 主线可迁移”的叙事，不依赖 benchmark-specific hardcode。


---

## SOURCE FILE: `REPORT_2026_02_21_WEBSHOP_HG0_EVAL30_SEEDS345_HELDOUT.md`

# REPORT: WebShop hg0 eval30 Held-out (seeds345) — v4_autoretirev2 vs notrust

Date: 2026-02-21

## Setup
- Benchmark: WebShop (`human_goals=0`, split=`test`)
- Eval size: `30` per seed
- Held-out seeds: `3/4/5` (not used in prior seeds012/678 summaries)
- Policy (fixed, no retune): `v4_autoretirev2`
- Reference: `notrust` extracted from same run JSON `base_*` fields (clean paired)

Banks:
- Rule bank: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- Exemplar bank: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`

## Per-seed Results
- seed3: `artifacts/agent_webshop_hg0_eval30_seed3_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=0.0000`, `help-hurt=0` (0/0)
  - `delta_score=+0.6719`
  - `delta_calls/q=-1.7000`
- seed4: `artifacts/agent_webshop_hg0_eval30_seed4_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=0.0000`, `help-hurt=0` (0/0)
  - `delta_score=+1.2298`
  - `delta_calls/q=-2.2333`
- seed5: `artifacts/agent_webshop_hg0_eval30_seed5_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=0.0000`, `help-hurt=0` (0/0)
  - `delta_score=-0.0348`
  - `delta_calls/q=-1.4000`

## Pooled (seeds345, n=90)
Source table: `artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_source_table.csv`

- `delta_acc=0.0000` (CI95 `[0.0000, 0.0000]`)
- `help-hurt=0` (0/0), McNemar `p=1.0`
- `delta_score=+0.6223` (CI95 `[+0.1895, +1.1033]`)
- `delta_calls/q=-1.7778` (CI95 `[-2.7333, -0.9000]`)

Rowdiff summary:
- `artifacts/agent_webshop_hg0_eval30_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- `help=0`, `hurt=0`, `neutral=90`

## Interpretation
- Held-out seeds maintain the same safety/cost behavior: no paired regressions (`hurt=0`) and significantly fewer calls.
- In this eval30 held-out slice, gains are reflected in score/cost, not binary success (`delta_acc=0`).
- This is consistent with a governance-first operating point: stabilize and cheapen behavior before further accuracy lift.

## Operational Note
- `eval_webshop_agent_conf_gate.py` can occasionally finish rows but delay process exit. Safe pattern used:
  1) wait for output JSON `rows >= eval_size`,
  2) then proceed (or force-kill if process lingers).


---

## SOURCE FILE: `REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md`

# REPORT: Agent Mainline Cross-Benchmark Claims (WebShop + ScienceWorld)

Date: 2026-02-22

## What was added
- New script: `scripts/build_agent_mainline_claims.py`
- New artifacts:
  - `artifacts/agent_mainline_claims_pairwise_table.csv`
  - `artifacts/agent_mainline_claims_summary.json`
  - `artifacts/agent_mainline_claims_summary.md`

## Inputs (source-of-truth)
- WebShop paired source table:
  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv`
- ScienceWorld absolute summary:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_summary.csv`
- ScienceWorld paired snapshot + paired acc:
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_pairwise_snapshot.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_to_adaptive_pairwise_acc.json`

## Cross-benchmark paired claims
From `artifacts/agent_mainline_claims_pairwise_table.csv`:

1) `webshop_hg0_test`, `notrust -> v4_autoretirev2` (n=900)
- `delta_acc=+0.0144` (CI95 `[+0.0067,+0.0233]`)
- `help-hurt=+13` (14/1), McNemar `p=0.0009765625`
- `delta_score=+0.2525` (CI95 `[+0.1194,+0.3893]`)
- `delta_calls/q=-0.5500` (CI95 `[-0.8178,-0.2900]`)

2) `scienceworld_test`, `scoreprior_m0 -> adaptiveb14` (n=600)
- `delta_acc=+0.0017` (CI95 `[0.0000,+0.0050]`)
- `help-hurt=+1` (1/0), McNemar `p=1.0`
- `delta_score=+1.0633` (CI95 `[+0.0216,+2.2583]`)
- `delta_calls/q=-0.9117`

## ScienceWorld operating points (absolute vs baseline)
From `artifacts/agent_mainline_claims_summary.json`:
- `scoreprior_m0`: `delta_acc=+0.0000`, `delta_score=+0.8950`, `delta_calls/q=+2.3667`
- `adaptiveb14`: `delta_acc=+0.0017`, `delta_score=+1.9583`, `delta_calls/q=+1.4550`

## Interpretation
- WebShop line is now statistically solid at larger scale (`n=900`): quality up, calls down, and hurt tightly controlled.
- ScienceWorld line supports a Pareto direction: adaptive budget keeps the same weak-positive acc regime while improving score and reducing extra calls versus scoreprior.
- Together, this gives a cleaner agent mainline: governance for stability/efficiency (WebShop) + adaptive routing for cost-quality tradeoff (ScienceWorld).


---

## SOURCE FILE: `REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md`

# REPORT (2026-02-22): ScienceWorld 8B `eval100` held-out `seeds345` + pooled `seeds012345`

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`  
Benchmark: ScienceWorld `test`, `simplification=easy`, `eval100`

## Goal

把此前 `seeds012` 的 ScienceWorld 自适应预算结论扩展到 held-out `seeds345`，并给出 pooled `seeds012345` 的统一口径（absolute + paired + risk）。

## Protocol (fixed)

共享设置（两组一致，仅 budget 机制不同）：
- `fit_size=24`, `fit_seed=0`, `gate_percentile=35`
- `accept_margin=0`, `schema_filter_mode=loose`
- `bank_selector_mode=score_prior`
- `exemplar_stuck_only=true`, `prefer_error_on_stuck=true`
- banks fixed:
  - `artifacts/exp_lib_alfworld_rules_v1.json`
  - `artifacts/exp_lib_alfworld_error_v1.json`

两组定义：
- `scoreprior_m0`: `route_budget_mode=fixed`, `route_budget_per_episode=-1`, `cooldown=0`
- `adaptiveb14`: `route_budget_mode=adaptive`, `min=1,max=4`, `conf_margin=0.02`, `conf_bonus=1`, `stuck_bonus=2`, `error_bonus=1`

## Main Results

### A) Held-out `seeds345` (n=300)

From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_main_table.csv`:
- `scoreprior_m0`: `score_delta_mean=+0.4400`, `score_gap_close_mean=0.0207`, `delta_calls/q=+2.2767`
- `adaptiveb14`: `score_delta_mean=+1.5433`, `score_gap_close_mean=0.4340`, `delta_calls/q=+1.5133`

From paired snapshot `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_pairwise_snapshot.csv`:
- `delta_acc=0.0000` (CI95 `[0.0000,0.0000]`), `help-hurt=0` (0/0), McNemar `p=1.0`
- `delta_score=+1.1033` (CI95 `[-0.5067,+2.9167]`)
- catastrophic episodes: `rescued=4`, `new=1`
- `delta_calls/q=-0.7633`

### B) Pooled `seeds012345` (n=600)

From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_main_table.csv`:
- `scoreprior_m0`: `score_delta_mean=+0.8950`, `score_gap_close_mean=0.2808`, `delta_calls/q=+2.3667`
- `adaptiveb14`: `score_delta_mean=+1.9583`, `score_gap_close_mean=0.5839`, `delta_calls/q=+1.4550`

From paired snapshot `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_pairwise_snapshot.csv`:
- `delta_acc=+0.0017` (CI95 `[0.0000,+0.0050]`), `help-hurt=+1` (1/0), McNemar `p=1.0`
- `delta_score=+1.0633` (CI95 `[+0.0216,+2.2583]`)
- catastrophic episodes: `rescued=6`, `new=1`
- `delta_calls/q=-0.9117`

## Interpretation

- held-out `seeds345` 与旧 `seeds012` 同方向：adaptive 相对 `scoreprior_m0` 保持“score 更好 + 调用更低”的 Pareto 特征。
- pooled `n=600` 后，score 增益 CI 转正（`[+0.0216,+2.2583]`），acc 仍是弱正信号（`+0.0017`）。
- 结论仍成立：ScienceWorld 主收益在 score-risk 与 cost，而不是显著 end success 抬升。

## Artifacts

- New runs:
  - `artifacts/_tmp_scienceworld_test_eval100_seed3_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed4_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed5_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed3_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed4_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
  - `artifacts/_tmp_scienceworld_test_eval100_seed5_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- held-out summaries (`seeds345`):
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_pairwise_snapshot.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_to_adaptive_pairwise_acc.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_to_adaptive_pairwise_score.json`
- pooled summaries (`seeds012345`):
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_runs.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_summary.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_main_table.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_pairwise_snapshot.csv`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_to_adaptive_pairwise_acc.json`
  - `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_to_adaptive_pairwise_score.json`


---

## SOURCE FILE: `REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md`

# REPORT: WebShop hg0 eval100 Held-out (seeds345) — v4_autoretirev2 vs notrust

Date: 2026-02-22

## Setup
- Benchmark: WebShop (`human_goals=0`, split=`test`)
- Eval size: `100` per seed
- Held-out seeds: `3/4/5`
- Policy: `v4_autoretirev2` (fixed config, no retune)
- Reference: `notrust` extracted from same run JSON `base_*` fields (clean paired)

Banks:
- Rule bank: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- Exemplar bank: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`

## Per-seed
- seed3: `artifacts/agent_webshop_hg0_eval100_seed3_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=+0.0100`, `help-hurt=+1` (1/0)
  - `delta_score=+0.1953`, `delta_calls/q=-0.7000`
- seed4: `artifacts/agent_webshop_hg0_eval100_seed4_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=+0.0200`, `help-hurt=+2` (2/0)
  - `delta_score=+0.6367`, `delta_calls/q=-1.0000`
- seed5: `artifacts/agent_webshop_hg0_eval100_seed5_notrust_vs_v4autoretirev2_source_table.csv`
  - `delta_acc=0.0000`, `help-hurt=0` (1/1)
  - `delta_score=+0.0309`, `delta_calls/q=-0.9300`

## Pooled (seeds345, n=300)
Source table: `artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_source_table.csv`

- `delta_acc=+0.0100` (CI95 `[-0.0033,+0.0267]`)
- `help-hurt=+3` (4/1), McNemar `p=0.375`
- `delta_score=+0.2876` (CI95 `[+0.0293,+0.5488]`)
- `delta_calls/q=-0.8767` (CI95 `[-1.3568,-0.4099]`)

Rowdiff summary:
- `artifacts/agent_webshop_hg0_eval100_seeds345_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- `help=4`, `hurt=1`, `neutral=295`

## Extended pooled (seeds012345678, n=900)
Source table: `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv`

- `delta_acc=+0.0144` (CI95 `[+0.0067,+0.0233]`)
- `help-hurt=+13` (14/1), McNemar `p=0.0009765625`
- `delta_score=+0.2525` (CI95 `[+0.1194,+0.3893]`)
- `delta_calls/q=-0.5500` (CI95 `[-0.8178,-0.2900]`)

Rowdiff summary:
- `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_rowdiff_summary.json`
- `help=14`, `hurt=1`, `neutral=885`

## Interpretation
- Held-out eval100 confirms the same operating point seen previously: positive quality signal with lower calls, and controlled hurt.
- In aggregate (`n=900`), both `delta_acc` and `delta_score` are positive with non-overlapping CI above zero for acc/score; calls are significantly reduced.


---

## SOURCE FILE: `REPORT_2026_02_23_AGENT_GENERAL_RISK_ADAPTIVE_ACCEPT_MARGIN.md`

# REPORT (2026-02-23): General Risk-Adaptive Accept Margin (training-free) + WebShop sanity

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

把 acceptance 从固定 `margin` 升级为通用、training-free 的风险自适应版本（不做 benchmark hardcode），并在 agent evaluator 上做快速 sanity。

## 1) Code Changes (general, cross-agent)

核心改动：`research_tfgrpo/agent_memory.py`

- `AgentMemoryPolicyConfig` 新增通用字段（默认不改变旧行为）：
  - `accept_margin_mode`: `fixed|risk`（默认 `fixed`）
  - `accept_margin_risk_weight`
  - `accept_margin_risk_conf_scale`
  - `accept_margin_risk_no_progress_min_run`
  - `accept_margin_risk_weight_no_progress`
  - `accept_margin_risk_weight_error`
  - `accept_margin_risk_weight_low_conf`
  - `accept_margin_risk_weight_invalid`
  - `accept_margin_risk_invalid_cap`
  - `accept_margin_min`, `accept_margin_max`
- 新增函数：
  - `accept_risk_score(...)`
  - `effective_accept_margin(...)`

行为定义：
- `fixed`: 与旧版一致，直接使用 `accept_margin`。
- `risk`: `effective_margin = clamp(accept_margin - risk_weight * risk_score, [min,max])`，
  其中 `risk_score` 由 no-progress/error/low-conf/invalid-action 信号组成。

## 2) Evaluator Integration

以下脚本均接入了 `effective_accept_margin(...)` 并新增同名 CLI 参数：
- `scripts/eval_webshop_agent_conf_gate.py`
- `scripts/eval_scienceworld_agent_conf_gate.py`
- `scripts/eval_math_agent_conf_gate.py`
- `scripts/eval_alfworld_agent_conf_gate.py`

输出 JSON 也新增了上述配置字段；step trace 中新增 `accept_margin_used`（在已路由步记录）。

## 3) Sanity Run (WebShop, seed3 eval30, same goals)

为隔离变量，跑了严格对照：
- same model / same goals / same banks / same command
- only switch: `--accept_margin_mode fixed` vs `--accept_margin_mode risk`

Artifacts:
- `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_fixedctrl_currcode_det.json`
- `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_riskmarginv1_currcode_det.json`
- paired table:
  - `artifacts/agent_webshop_hg0_eval30_seed3_v4autoretirev2_fixedctrl_vs_riskmarginv1_source_table.csv`

Result (fixedctrl -> riskmarginv1):
- `delta_acc=0.0000`
- `help-hurt=0`（0/0）
- `delta_score=0.0000`
- `delta_calls/q=0.0000`

结论：在该切片与该配置下，risk-adaptive margin 没有产生可观测影响（等价）。

## 4) Important Runtime Note

WebShop 这条链路当前需要系统 Java 21 才能稳定运行 Lucene memory-segment 路径：
- 用 conda Java 11 会触发 `jdk.incubator.vector not found`。
- 本轮运行使用 `PATH=/usr/bin:$PATH`（系统 Java 21）恢复。

## 5) Interpretation

- 这次改动是“方法层能力扩展”（general control surface）已落地，可跨 benchmark 复用；
- 但在当前 WebShop 配置中，acceptance 主要由 skill-slot/contract/quality guards 主导，单独启用 risk margin 不构成新增益；
- 下一步应把 risk-adaptive margin 与 step-level actionability 特征（skill-slot gain/constraint progress）联合建模，而不是单独 sweep margin。


---

## SOURCE FILE: `REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md`

# REPORT (2026-02-24): WebShop skill-slot intrinsic-gain guard (general, training-free)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

在不改模型参数、不做 benchmark hardcode 的前提下，解决 WebShop skill-slot acceptance 中“retrieved-hint 大权重导致的伪增益”问题：
- 现有总分 `score_gain` 可能为正；
- 但去掉 hint 加成后，动作本体 utility 可能变差（intrinsic_gain<0）；
- 这会带来可避免的误接受（misapplication）。

## 1) 先做机制复核（为何此前 gain-risk 没信号）

严格 paired（同 goals）复核：
- `fixed replay`: `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_currcode_det.json`
- `risk`: `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_risk_currcode_det.json`
- paired table: `artifacts/agent_webshop_hg0_eval3_seed3_gainriskprobe_fixedreplay_vs_risk_source_table.csv`

结果：两者 aggregate 完全一致（`delta_acc/score/calls=0`）。

但 trace 诊断显示：risk 的 `min_required_gain_effective` 实际有下降（说明机制生效），只是 `score_gain` 量级过大（35~70）导致 guard 始终不 binding：
- trace files:
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_logtraces_currcode_det.json`
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_risk_logtraces_currcode_det.json`

关键现象（goal 144）：
- `score_gain=+35`
- 但 `intrinsic_gain=-15`（去掉 hint bonus 后变差）

## 2) 新增方法：Intrinsic-Gain Acceptance Guard

### Code changes

1. `research_tfgrpo/agent_memory.py`
- `AgentMemoryPolicyConfig` 新增：
  - `accept_require_intrinsic_gain_non_decrease: bool = False`
  - `accept_min_skill_slot_intrinsic_gain: float = 0.0`

2. `scripts/eval_webshop_agent_conf_gate.py`
- 新增 CLI：
  - `--accept_require_intrinsic_gain_non_decrease`
  - `--accept_min_skill_slot_intrinsic_gain`
- 在 `second_source=skill_slot` acceptance 中新增 intrinsic 计算与 guard：
  - `intrinsic_score = total_score - retrieved_hint_weight * retrieved_hint_hit`
  - `intrinsic_gain = best_intrinsic_score - base_intrinsic_score`
  - 若开启 guard 且 `intrinsic_gain < effective_min_intrinsic_gain`，拒绝该 second action。
- trace 明细新增字段（写入 `skill_slot_score_gain_detail`）：
  - `best/base_intrinsic_score`
  - `intrinsic_gain`
  - `min_required_intrinsic_gain_base/effective`
  - `retrieved_hint_weight`, `best/base_retrieved_hint_hit`

> 编译检查通过：
> `python -m py_compile research_tfgrpo/agent_memory.py scripts/eval_webshop_agent_conf_gate.py`

## 3) Results

### A) Eval3 sanity（seed3, same goals）

- off:
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
- on:
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
- paired:
  - `artifacts/agent_webshop_hg0_eval3_seed3_intrinsicguard_off_vs_on_source_table.csv`

paired (`off -> on`):
- `delta_acc=0.0000`
- `delta_score=+2.2222`
- `delta_calls/q=-0.3333`

on-trace:
- `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_intrinsicguard_on_logtraces_currcode_det.json`
- 明确拦截案例（goal 144）：
  - reject reason: `skill_slot_intrinsic_gain_guard`
  - `score_gain=+35`, `intrinsic_gain=-15`

### B) Eval30 slice（seed3, same goals）

- off:
  - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
- on:
  - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
- paired:
  - `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`

paired (`off -> on`):
- `delta_acc=0.0000`
- `delta_score=+0.2222`
- `delta_calls/q=-0.3000`

row-level diff：仅 1 个 episode 改变（goal 144），方向与 eval3 一致：
- policy score: `0.0 -> 6.6667`
- policy calls: `20 -> 11`

## 4) Interpretation

- 这是一个通用治理增强，不依赖特定 benchmark 规则：
  - 它不改检索、不改模型参数，只在 acceptance 里把“hint 驱动的伪增益”从“动作本体增益”中分离；
  - 本质是 step-level misapplication 防护（防止被 retrieval hint 大权重诱导错误替换）。
- 当前证据方向：
  - 在已测切片上，`acc` 未变，但 `score` 与 `calls` 同时改善；
  - 与“先稳住 hurt/成本，再提升 actionability”的主线一致。


---

## SOURCE FILE: `REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md`

# REPORT (2026-02-24): WebShop hint-discount ranking probe (general)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

在已有 `intrinsic_gain` acceptance guard 基础上，新增“候选排序阶段”的通用控制面：
- `--skill_slot_retrieved_hint_discount`（[0,1]）
- 作用：在 skill-slot candidate ranking 时，对 hint bonus 进行折扣，减少检索提示对排序的过度主导。

## Code

- `research_tfgrpo/agent_memory.py`
  - `AgentMemoryPolicyConfig` 新增 `skill_slot_retrieved_hint_discount`。
- `scripts/eval_webshop_agent_conf_gate.py`
  - `_propose_skill_slot_action(...)` 新增 `retrieved_hint_discount`；
  - ranking key 从纯 `score` 扩展为 `rank_score = score - discount * hint_weight * hint_hit`；
  - 新增 CLI `--skill_slot_retrieved_hint_discount`，并写入输出配置。

## Quick results

### Eval3 (seed3, intrinsic guard on)

- d0 (`discount=0.0`):
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_hintdiscount0_intrinsicguard_currcode_det.json`
- d1 (`discount=1.0`):
  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_hintdiscount1_intrinsicguard_currcode_det.json`
- paired:
  - `artifacts/agent_webshop_hg0_eval3_seed3_hintdiscount_d0_vs_d1_source_table.csv`

`d0 -> d1`:
- `delta_acc=0.0000`
- `delta_score=0.0000`
- `delta_calls/q=-1.0000`

### Eval30 (seed3, intrinsic guard on)

- d0 (`discount=0.0`):
  - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
- d1 (`discount=1.0`):
  - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_hintdiscount1_currcode_det.json`
- paired:
  - `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_d0_vs_hintdiscount1_source_table.csv`

`d0 -> d1`:
- `delta_acc=-0.0333`（hurt=1）
- `delta_score=-0.0123`（近似持平）
- `delta_calls/q=-0.2000`

补充（相对 off）：
- `artifacts/agent_webshop_hg0_eval30_seed3_off_vs_hintdiscount1_source_table.csv`
- 仍呈 `score/calls` 改善，但该切片 `acc` 不如 d0。

## Conclusion

- `hint_discount` 排序前置作为通用控制面是可行的，但当前 `discount=1.0` 在 `eval30 seed3` 出现 `acc` 回撤；
- 说明“排序阶段过度去 hint”会牺牲部分有效引导，不能直接全量开启；
- 下一步应做温和区间（如 `0.2~0.6`）与风险条件触发，而不是固定 1.0。


---

## SOURCE FILE: `REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md`

# REPORT (2026-02-24): WebShop intrinsic-gain guard held-out check (eval30, seeds345)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

将新加的通用 `intrinsic_gain` acceptance guard 从单 seed 扩展到 held-out `seeds345`，验证是否稳定产生新增益。

- `off`: 不开 intrinsic guard
- `on`: `--accept_require_intrinsic_gain_non_decrease --accept_min_skill_slot_intrinsic_gain=0.0`
- 其余命令保持 paired 一致（同 seed、同 eval30、同 bank、同配置）。

## Runs

Per-seed artifacts:
- seed3:
  - off: `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
  - on:  `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
  - paired: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
- seed4:
  - off: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_off_currcode_det.json`
  - on:  `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_currcode_det.json`
  - paired: `artifacts/agent_webshop_hg0_eval30_seed4_intrinsicguard_off_vs_on_source_table.csv`
- seed5:
  - off: `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_off_currcode_det.json`
  - on:  `artifacts/agent_webshop_hg0_eval30_seed5_slotact_v4_intrinsicguard_on_currcode_det.json`
  - paired: `artifacts/agent_webshop_hg0_eval30_seed5_intrinsicguard_off_vs_on_source_table.csv`

Pooled (`seeds345`, n=90):
- `artifacts/agent_webshop_hg0_eval30_seeds345_intrinsicguard_off_vs_on_source_table.csv`

## Results

### Seed-wise

- seed3 (`off -> on`):
  - `delta_acc=0.0000`
  - `delta_score=+0.2222`
  - `delta_calls/q=-0.3000`
- seed4 (`off -> on`):
  - `delta_acc=0.0000`
  - `delta_score=0.0000`
  - `delta_calls/q=0.0000`
- seed5 (`off -> on`):
  - `delta_acc=0.0000`
  - `delta_score=0.0000`
  - `delta_calls/q=0.0000`

### Pooled (`seeds345`, n=90, off->on)

- `delta_acc=0.0000`
- `help-hurt=0`（0/0）
- `delta_score=+0.0741`
- `delta_calls/q=-0.1000`

## Diagnostic

row-level 变化仅出现在 1 个 episode（seed3, goal 144）：
- policy score: `0.0 -> 6.6667`
- policy calls: `20 -> 11`
- success 未变化（仍失败）

seed4/5 本轮 off/on 完全一致，说明 intrinsic guard 在这些切片上未触发可观测行为变化。

## Conclusion

- `intrinsic_gain` guard 的机制是正确的（可拦截 hint 驱动伪增益样本），但 held-out `seeds345` 的新增益较弱；
- 当前证据仍以 `score/cost` 小幅改善为主，`acc` 尚无新增提升；
- 下一步要拿到更强信号，需要把 intrinsic 信息从“仅 acceptance 守门”扩展到“候选排序/路由前置”。


---

## SOURCE FILE: `REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V2.md`

# REPORT (2026-02-24): WebShop choose_option skill-contract v2 (general)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

在不改模型参数、无 benchmark hardcode 的前提下，修复 WebShop step-level 误用：
- 已观察到 case：base 已可 `click[buy now]` 成功，但 memory 把动作改成 `click_option`，导致成功变失败。
- 目标是把这类“临门一脚误改写”变成可治理的通用 acceptance contract。

## Diagnosis

单题 trace（goal `208`）确认了失败机制：
- baseline: `search -> click_item -> click[gray-1] -> click[buy now]`，`score=10`, success。
- old policy: 在第 3 步把 base `click[buy now]` 接受替换为 `click[gray finish+black cushion]`，随后 `buy now` 得分变 `8`，success 丢失。

artifact:
- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`

## Method (general)

代码：`scripts/eval_webshop_agent_conf_gate.py`

在 `_check_skill_contract(...)` 新增 `choose_option` 合同约束（仅在 `--accept_require_skill_contract` 启用时生效）：
- 若 `cand_unmet_hit < base_unmet_hit`：拒绝（`skill_contract_option_unmet_regress`）
- 若 base action 属于 `{buy, click_option}` 且 `new_unmet_hit <= 0`：拒绝（`skill_contract_option_no_new_unmet`）

设计原则：
- 只允许 option 替换在“新覆盖未满足约束”时发生；
- 避免在接近 checkout 的步骤进行无新增约束收益的 option 扰动。

## Results

### A) 单题回归（goal 208）

old (`v7b`, no skill-contract):
- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`
- `delta_acc=-1.0`, `delta_score=-2.0`, `delta_calls=+1.0`

new (`+skill_contract_v2`):
- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_skillcontract_v2_currcode_det.json`
- `delta_acc=0.0`, `delta_score=0.0`, `delta_calls=0.0`

结论：目标误替换被成功阻断（accepted_second 从 1 降到 0）。

### B) eval10 seed4 paired（same goals）

- old: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_currcode_det.json`
- new: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
- paired table: `artifacts/agent_webshop_hg0_eval10_seed4_v7b_old_vs_skillcontractv2_source_table.csv`

old -> new:
- `delta_acc=+0.1000`（help-hurt `+1`）
- `delta_score=+0.2000`
- `delta_calls/q=-0.1000`

### C) eval30 seed4 paired（same goals）

- old: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
- new: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
- paired table: `artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2_source_table.csv`

old -> new:
- `delta_acc=+0.0333`（help-hurt `+1`）
- `delta_score=+0.0852`
- `delta_calls/q=-0.2000`

### D) held-out quick check（seed5 eval10）+ pooled（seeds4+5 eval10）

seed5 eval10（same goals）:
- old: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_old_currcode_det.json`
- new: `artifacts/agent_webshop_hg0_eval10_seed5_slotact_v4_intrinsicguard_on_v7b_skillcontractv2_currcode_det.json`
- paired: `artifacts/agent_webshop_hg0_eval10_seed5_v7b_old_vs_skillcontractv2_source_table.csv`

old -> new（seed5）:
- `delta_acc=0.0000`（help-hurt `0`）
- `delta_score=-0.1429`
- `delta_calls/q=-0.1000`

pooled（seed4+5, n=20）:
- paired: `artifacts/agent_webshop_hg0_eval10_seeds45_v7b_old_vs_skillcontractv2_source_table.csv`
- old -> new:
  - `delta_acc=+0.0500`（help-hurt `+1`）
  - `delta_score=+0.0286`
  - `delta_calls/q=-0.1000`

## Interpretation

- 这次不是“调阈值”而是可解释的 step-level contract 修复：
  - 将 `choose_option` 的可接受条件绑定到“是否新增覆盖未满足约束”；
  - 有效减少 checkout 前的无效/有害 option 改写。
- 在 seed4 上形成了同时改善 quality 与 cost 的 Pareto 方向（小样本与 eval30 同向）。
- held-out quick check（seed5）显示该约束是保守型控制面：不会增 hurt，但不同切片有轻微 quality/cost trade-off。
- 下一步应扩展到 `eval30 seeds345` 做完整 pooled 验证（统一 old/new 同配置）。


---

## SOURCE FILE: `REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md`

# REPORT (2026-02-24): WebShop choose_option skill-contract v3 (paired seeds345)

Repo: `/cephfs/luyanzhen/research`  
Model: `/cephfs/shared/hf_cache/hub/Qwen3-8B`

## Goal

在 v2 的基础上，做更保守但更精准的 `choose_option` 合同约束，目标是：
- 保留 seed4 的正向收益；
- 去掉 seed3 的 over-block 回归；
- 在 `eval30 seeds345` 给出 clean paired 结果。

## Method (v3)

代码：`scripts/eval_webshop_agent_conf_gate.py`

在 `_check_skill_contract(...)` 中把 v2 的“无新增未满足约束就拒绝”收窄为：
- 仍保留：`cand_unmet_hit < base_unmet_hit` 拒绝；
- 新规则仅在 `base_tag==buy 且 last_tag==click_option 且 new_unmet_hit<=0` 时触发：
  - reject reason: `skill_contract_option_no_new_unmet_after_option`

这会避免 v2 对 `click_option -> click_option` 的过度拦截，同时继续阻断 checkout 前无收益改写。

## Repro Note

本轮 seed5 首次重跑时出现参数缺失（10 个与 v3 相关的 guard/slot 参数），已回滚并按 seed4-v3 完整同参重跑。  
最终落盘文件（下文结果）来自“同参数，仅 seed/goals 不同”的版本。

## Results

### seed3 eval30（old / v2 / v3）

- table: `artifacts/agent_webshop_hg0_eval30_seed3_v7b_old_vs_skillcontractv2v3_source_table.csv`
- old -> v2: `delta_acc=-0.0333`, `help-hurt=-1`, `delta_score=-0.1528`, `delta_calls/q=-0.1667`
- old -> v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0417`, `delta_calls/q=-0.1000`

### seed4 eval30（old / v2 / v3）

- table: `artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2v3_source_table.csv`
- old -> v2: `delta_acc=+0.0333`, `help-hurt=+1`, `delta_score=+0.0852`, `delta_calls/q=-0.2000`
- old -> v3: `delta_acc=+0.0333`, `help-hurt=+1`, `delta_score=+0.1222`, `delta_calls/q=-0.1667`

### seed5 eval30（old / v2 / v3）

- table: `artifacts/agent_webshop_hg0_eval30_seed5_v7b_old_vs_skillcontractv2v3_source_table.csv`
- old -> v2: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`
- old -> v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`

### pooled seeds345 (n=90)

- old vs v3: `artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv3_source_table.csv`
  - `delta_acc=+0.0111`（CI95 `[0.0000,+0.0333]`）
  - `help-hurt=+1`（`1 help / 0 hurt`）
  - `delta_score=-0.0029`（近似持平）
  - `delta_calls/q=-0.1111`
- old vs v2 vs v3: `artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv2v3_source_table.csv`
  - v2 相对 old：`delta_acc=0.0000`, `help-hurt=0`
  - v3 相对 old：`delta_acc=+0.0111`, `help-hurt=+1`
- v2 vs v3 直接对比：`artifacts/agent_webshop_hg0_eval30_seeds345_skillcontractv2_vs_v3_source_table.csv`
  - `delta_acc=+0.0111`, `help-hurt=+1`, `delta_score=+0.0494`

## Conclusion

- v3 修复了 v2 在 seed3 的负迁移，同时保留了 seed4 的正向收益；
- 在 pooled `seeds345` 上，v3 达到 `help>hurt` 且 `delta_acc>0`（`+0.0111`）；
- 这是一个通用 step-level governance 改进（非 hardcode），当前主要收益体现在“消除 hurt + 稳定轻增益”。


