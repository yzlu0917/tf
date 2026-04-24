# 训练无关记忆治理项目总技术报告（约2000行版）

- 仓库：`/cephfs/luyanzhen/research`
- 报告日期：2026-02-24
- 文档目的：在保持可读性的前提下，把项目阶段性结果“讲清楚、讲完整、可追溯”。
- 文档定位：中长版主报告（不是超短摘要，也不是全量原文拼接）。
- 与其他文档关系：
- 本文件：主阅读与技术决策用。
- `EXPERIMENT_TECHNICAL_REPORT_READABLE.md`：短版。
- `EXPERIMENT_TECHNICAL_REPORT.md`：全量档案版（含全文镜像）。

---

## A. 导读

### A1. 这个项目到底在解决什么

本项目研究的是：
- 在不训练模型参数（training-free）的情况下，如何用“外部记忆（rules/exemplars/errors）”改善模型决策。
- 目标不是单纯提高某个分数，而是同时优化三件事：
- 质量（accuracy/success/score）
- 稳定性（help > hurt）
- 成本（calls下降或可控）

### A2. 为什么难

经验库系统最容易出现的问题不是“检索不到”，而是“检索到了但不该用”。
这会导致：
- second-pass 被误接受
- 局部动作替换破坏全局路径
- 最终出现 hurt 或灾难分数

### A3. 项目最终形成的技术路线

核心是四层治理：
- Memory 层：经验表示与治理（schema、retire/merge/modify）
- Routing 层：何时触发二次调用（uncertainty gate、budget）
- Acceptance 层：何时接受二次结果（chooseconf、contracts、intrinsic guard）
- Evaluation 层：严谨对照（paired、retry control、strict fit→test、多seed、显著性）

### A4. 当前最可靠的跨基准结论（截至 2026-02-24）

1. WebShop 主线成立且统计扎实（n=900）
- `notrust -> v4_autoretirev2`
- `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
- `help-hurt=+13`（14/1）, McNemar `p=0.0009765625`
- `delta_score=+0.2525`
- `delta_calls/q=-0.5500`

2. ScienceWorld 主线是分数/成本 Pareto（n=600）
- `scoreprior_m0 -> adaptiveb14`
- `delta_acc=+0.0017`（弱正）
- `delta_score=+1.0633`（CI95 转正）
- `delta_calls/q=-0.9117`

3. GSM8K agent 线出现显著突破，并形成可调 operating points
- accuracy-first：更高 acc 增益，成本更高
- balanced：仍显著优于 rule-only，成本明显下降

### A5. 如何阅读本报告

建议按这个顺序：
- 先看 B（方法与口径）
- 再看 C（阶段性结论）
- 然后看 D（每份报告逐条证据）
- 最后看 E（当前默认配置与行动建议）

---

## B. 方法、口径、对照

### B1. 核心术语

- baseline：不使用 memory 的原始策略
- policy：使用 routing + memory + acceptance 的策略
- retry baseline：只增加一次调用，但不注入 memory 的对照（计算预算对照）
- help/hurt：paired episode 层面的正/负变化
- calls/q：平均每题调用数
- oracle gap：策略距离可达上界的差距

### B2. 为什么必须用 compute-matched control

如果不加这类对照，很容易把“多调用一次”误判为“memory 有效”。
项目在 SVAMP/ASDiv 多次证明：
- retry baseline 基本贴近 baseline
- 真正贡献来自“memory + routing + acceptance”组合

### B3. 为什么必须做 paired

很多增益是小幅但稳定增益。
非paired容易被样本漂移掩盖。
项目统一采用同 goals 对比，避免“跑了不同题”造成假信号。

### B4. 为什么要看 score，不只看 acc

在 ScienceWorld/WebShop 等任务里：
- acc/success 变化稀疏
- score 能更敏感地反映 tail-risk rescue 与过程质量

因此项目长期使用 acc+score+calls 联合判断，而非单指标。

### B5. 为什么要保留负结果

负结果不是噪声。
它们决定了边界：
- 哪些开关不能默认开
- 哪些机制只在局部有效
- 哪些路线暂时应停

---

## C. 阶段总线（重写版）

### C1. 阶段1：QA线从“可跑”到“可验证”（1/30~2/06）

关键里程碑：
- 发现负迁移核心来自 misapplication
- 在 SVAMP/ASDiv/MultiArith 上建立 gate + chooseconf 主线
- 建立 strict fit→holdout / fit→test 协议

结论：
- memory 不是越多越好，关键是“何时用、用后是否接受”
- 数据集偏好不同（rule vs exemplar）

### C2. 阶段2：Agent bridge 与 mixed 迭代（2/07~2/09）

关键里程碑：
- agent memory pipeline 完整落地
- mixed v4/v5/v6 主要价值：把调用和 hurt 收住
- mixed-v7 在 GSM8K 上首次显著胜出

结论：
- 先治理，再追求更高上限
- “可控前沿”比“单次最佳点”更重要

### C3. 阶段3：主流 benchmark 收口（2/09~2/24）

关键里程碑：
- WebShop 从小样本推进到 n=900 强证据
- ScienceWorld adaptive 路由在 pooled 上稳住 score/cost 优势
- ALFWorld 形成“工程可用、收益不足”的清晰结论

结论：
- WebShop 是当前 strongest evidence line
- ScienceWorld 是 stable Pareto line
- ALFWorld 暂不作为效果主叙事

### C4. 阶段4：最近一周精修（2/19~2/24）

关键里程碑：
- cross-benchmark claims 脚本化收口
- ScienceWorld risk-score follow-up 负结果确认
- WebShop intrinsic/contract/ranking 三条微观治理线验证

结论：
- intrinsic guard 与 contract v3 是可保留增量
- hint-discount 全开不可默认

---

## D. 分报告逐条证据（75份）

说明：
- 本节按时间顺序逐条覆盖全部 `REPORT_*.md`
- 每条包含：范围、核心结果、结论、产物索引（节选）
- 目标：既可读，又能快速回到原报告深挖

## [00a] README.md（项目入口）
- 类型：仓库总说明
- 角色：定义项目问题、复现实验入口、当前主线方向
- 关键章节（摘录）：
- 1:# Training-Free GRPO (arXiv:2510.08191) — small-scale reproduction + a practical improvement
- 11:## 选题与 insight
- 20:**改进方向（本项目落地实现）**：把“经验库治理 + 适用性路由”作为核心瓶颈，而不是一味加强检索。
- 41:## 快速复现实验（使用你给的本地模型）
- 关键结果（摘录）：
- 97:| Setting | Accuracy |
- 99:| Baseline（无经验） | **0.56** (`artifacts/baseline_eval_50.json`) |
- 100:| 经验注入（run1, 未做质量过滤） | **0.58** (`artifacts/exp_only_eval_50.json`) |
- 101:| 经验注入（run2 + EQG 过滤） | **0.60** (`artifacts/exp_run2_filtered_eval_50.json`) |
- 备注：README 适合项目上手；最终结论以后续多seed/paired报告为准。

## [00b] PROGRESS.md（长程实验台账）
- 类型：持续更新主日志
- 角色：记录完整实验轨迹、里程碑、负结果、脚本演化
- 规模：6000+行（本仓库最完整过程证据）
- 关键章节（摘录）：
- 6:## Update (2026-02-12): WebShop memory actionability follow-up（seeds678）
- 147:## Update (2026-02-11): WebShop 再补独立 seeds678，并扩展 pooled 到 `012+345+678`
- 215:## Update (2026-02-11): ScienceWorld `eval100` seeds012 补齐（`scoreprior_m0` vs `adaptiveb14`）
- 245:## Update (2026-02-11): WebShop `v4_nobuy` bank 在 `eval100` 上形成新 best point（seeds012）
- 291:## Update (2026-02-11): WebShop `hintrelax_goalov` 扩展到 `eval100`（seeds012）
- 4680:### 2026-02-07 — Agent bridge pilot (step-level training-free routing + acceptance)
- 4771:## 2026-02-12 (WebShop trustv3 completion + step-credit trust follow-up)
- 备注：若要追溯某个结论是怎么形成的，优先从 PROGRESS 对应日期回查。


## [01] REPORT_2026_01_30.md
- 日期：2026-01-30
- 标题：# Training-Free GRPO Scalability & Robustness: Progress Report
- 范围与章节（摘录）：
- 4:## 1. Executive Summary
- 18:## 2. Problem Identification: The "Negative Transfer" Bottleneck
- 33:## 3. Methodology: Scalable & Robust Experience Governance
- 37:### 3.1 Experience Quality Gate (EQG) - 静态治理
- 关键指标（摘录）：
- 123:  - best accuracy 出现在高注入率（p85），但 p35 是更好的效率点（inject_frac ~0.35）。
- 结论与决策（摘录）：
- 75:> **结论**: Confidence Gate 在仅增加 40% 推理计算量的情况下，闭合了 50% 的 Oracle Gap。
- 85:> **结论**: 动态路由机制能有效防止“脏记忆”污染高置信度的正确回答，同时在不确定时提取有用信息。
- 96:> **结论**: 收益来自经验注入（Information Gain），而非计算量增加（Compute Gain）。
- 关键产物（摘录）：
- 122:- **Query-level knob（conf sweep）**：`artifacts/arc_baselineconf_sweep_rawbig_x20_L200_eval200_testseeds12.png`
- 127:  - 对应 control surface：`artifacts/arc_eval200_rawbig_control_surface_testseeds12.png` 与 `artifacts/arc_eval200_rawbig_control_surface_hurt_testseeds12.png`
- 128:- **Clean protocol (validation→test) update**：我们已按严格协议在 ARC `validation` 上学习 blacklist、再在 ARC `test` 上报告（conf p35 + blacklist sweep）：`artifacts/arc_cleanprotocol_blacklist_sweep_valVal100_testTest200_confp35_hmhelp.png`（+ `.csv`）。
- 132:我们额外做了一个小规模（subset=50）的 scaling sanity-check：在 ARC-Challenge 上，随着 `|E|` 从 25/50/100 增长到 200，retrieval 的效果可能从显著正向转为负向（提示 **memory scale 也会带来 misapplication/poison amplification 风险**）。对应图表：`artifacts/arc_negtransfer_scaling_rawbig_x20_eval50_gatep35_seeds012.png`。
- 备注：建议结合原文件查看完整命令和参数。

## [02] REPORT_2026_02_05_ASDIV_PARETO_CHOOSECONF.md
- 日期：2026-02-05-
- 标题：# ASDiv (eval200 × seeds012) — confidence gating + choose-by-confidence + bank routing (rule vs exemplar)
- 范围与章节（摘录）：
- 14:## Setup
- 28:## Methods
- 39:## Results (mean±std over seeds 0/1/2)
- 68:## Artifacts
- 关键指标（摘录）：
- 20:  - Cost: `calls/q = 1 + inject_frac` for single-bank gate (here `1 + 0.35 = 1.35`)
- 41:Single-bank (cost-matched, calls/q=1.35):
- 43:| Method | calls/q | Accuracy |
- 54:| Method | calls/q | Accuracy |
- 63:- On ASDiv, **exemplar memory dominates** (higher oracle, better gated accuracy).
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- 22:  - `artifacts/exp_lib_curated_schema_v1_diverse_refined4_trainp85_multiseed_dropE25E66.json`
- 24:  - `artifacts/exp_lib_asdiv_exemplars_validation_L2000_seed0.json`
- 71:- `artifacts/asdiv_baseline_eval200_seed0_conf_v2.json`
- 72:- `artifacts/asdiv_baseline_eval200_seed1_conf_v2.json`
- 备注：建议结合原文件查看完整命令和参数。

## [03] REPORT_2026_02_05_CONFROUTER_ROUTING.md
- 日期：2026-02-05-
- 标题：# ConfRouter clean protocol (rule vs exemplar, schema_refined4)
- 范围与章节（摘录）：
- 9:## Artifacts
- 关键指标（摘录）：
- 3:| dataset | split | baseline | policy | oracle | calls/q | inj_frac | gap_close | help_capture | net_help−hurt |
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- 10:- `artifacts/clean_arc_challenge_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_eval_confrouter_arc_test_help_minus_hurt.json`
- 11:- `artifacts/clean_arc_challenge_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_fit_confrouter_arc_validation_help_minus_hurt.json`
- 12:- `artifacts/clean_hellaswag_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_eval_confrouter_hellaswag_validation_help_minus_hurt_minus_cost.json`
- 13:- `artifacts/clean_hellaswag_mcqa_logits_confrouter_schema_refined4_rule_vs_exemplar/clean_fit_confrouter_hellaswag_train_help_minus_hurt_minus_cost.json`
- 备注：建议结合原文件查看完整命令和参数。

## [04] REPORT_2026_02_05_MULTIARITH_PARETO_CHOOSECONF.md
- 日期：2026-02-05-
- 标题：# MultiArith (eval180 × seeds012) — misapplication hurts, choose-by-confidence rescues (rule vs exemplar)
- 范围与章节（摘录）：
- 14:## Setup
- 26:## Results (mean±std over seeds 0/1/2)
- 46:## Artifacts
- 关键指标（摘录）：
- 19:  - Single-bank cost: `calls/q = 1 + inject_frac` (here `1 + 0.35 = 1.35`)
- 28:| Method | calls/q | Accuracy |
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- 49:- `artifacts/multiarith_baseline_eval180_seed0_conf.json`
- 50:- `artifacts/multiarith_baseline_eval180_seed1_conf.json`
- 51:- `artifacts/multiarith_baseline_eval180_seed2_conf.json`
- 54:- `artifacts/multiarith_baseline_retry_eval180_seed0_p35_v2.json`
- 备注：建议结合原文件查看完整命令和参数。

## [05] REPORT_2026_02_05_MULTI_DATASET_SUMMARY.md
- 日期：2026-02-05-
- 标题：# Cross-dataset summary — training-free applicability/acceptance beats “stronger retrieval”
- 范围与章节（摘录）：
- 18:## What’s consistent across datasets
- 33:## Accuracy–Cost Pareto (mean±std, seeds012)
- 37:### SVAMP (test, eval200)
- 50:### ASDiv (test, eval200)
- 关键指标（摘录）：
- 35:All numbers below are on the standard p35 confidence gate (single-bank cost `calls/q = 1 + 0.35 = 1.35`).
- 39:| Method | calls/q | Accuracy |
- 52:| Method | calls/q | Accuracy |
- 65:| Method | calls/q | Accuracy |
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- （本报告未列出具体 artifacts）
- 备注：建议结合原文件查看完整命令和参数。

## [06] REPORT_2026_02_05_SVAMP_PARETO_CHOOSECONF.md
- 日期：2026-02-05-
- 标题：# SVAMP (eval200 × seeds012) — confidence gating + choose-by-confidence + dual-bank Pareto
- 范围与章节（摘录）：
- 14:## Setup
- 28:## Methods
- 47:## Budget-matched control (answering “is it just more compute?”)
- 58:## Results (mean±std over seeds 0/1/2)
- 关键指标（摘录）：
- 20:  - Cost accounting: `calls/q = 1 + inject_frac` (second-pass runs only when the gate fires)
- 38:  - Cost: `calls/q = 1 + 2*inject_frac` (here `1 + 2*0.35 = 1.70`).
- 42:  - Cost: `calls/q = 1 + inject_frac + cascade_frac`, where `cascade_frac` is the fraction of queries that both (a) were gated and (b) rejected by rule.
- 51:- `mean accuracy = 0.740±0.011` (same as baseline; `calls/q=1.35`)
- 60:| Method | calls/q | Accuracy |
- 71:- Exemplar memory has **high oracle potential but large hurt** when naively injected; choose-by-confidence turns it into a net win.
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- 18:- Baseline confidence: `answer_logprob_mean` from `artifacts/svamp_baseline_eval200_seed{0,1,2}_conf.json`
- 22:  - `artifacts/exp_lib_curated_schema_v1_diverse.json`
- 24:  - `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json`
- 52:- Artifacts: `artifacts/svamp_baseline_retry_eval200_seed{0,1,2}_p35.json`
- 备注：建议结合原文件查看完整命令和参数。

## [07] REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md
- 日期：2026-02-06-
- 标题：# Clean protocol update (partitioned fit→holdout) + Figure‑2 diagnostics
- 范围与章节（摘录）：
- 15:## 1) MultiArith compute-matched retry baseline (full test)
- 33:## 2) Clean fit/eval protocol (partitioned, disjoint)
- 46:### SVAMP (holdout100 × seeds012)
- 57:### ASDiv (holdout100 × seeds012)
- 关键指标（摘录）：
- 17:Same gate/cost as single-bank (`p35`, `calls/q≈1.35`), but second pass is baseline prompt (no memory):
- 19:| Method | calls/q | Accuracy (mean±std) |
- 47:| Method | calls/q | Accuracy (mean±std) |
- 58:| Method | calls/q | Accuracy (mean±std) |
- 69:| Method | calls/q | Accuracy (mean±std) |
- 94:We measured four-way decomposition on injected rows (`both_correct`, `both_wrong`, `help`, `hurt`) and AUC(help vs hurt) for different confidence signals.
- 结论与决策（摘录）：
- 24:Interpretation: compute alone is not the main source of gain; improvements still require memory + acceptance/routing.
- 152:Interpretation under strict fit→test:
- 187:Interpretation:
- 关键产物（摘录）：
- 27:- `artifacts/multiarith_baseline_retry_eval180_seed0_p35_v2.json`
- 28:- `artifacts/multiarith_baseline_retry_eval180_seed1_p35_v2.json`
- 29:- `artifacts/multiarith_baseline_retry_eval180_seed2_p35_v2.json`
- 85:- `artifacts/clean_partition_chooseconf_protocol/v3p35_svamp_summary.json`
- 备注：建议结合原文件查看完整命令和参数。

## [08] REPORT_2026_02_07_AGENT_BENCH_MIXEDV4_BUDGET_MATCHED.md
- 日期：2026-02-07-
- 标题：# Agent benchmark (mixed-v4 routing + budget-matched, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 12:## 2) What changed
- 14:### Routing upgrade
- 30:### New analysis script
- 关键指标（摘录）：
- 52:| Dataset | Rule-only Δacc | Mixed (old) Δacc | Mixed-v4 Δacc | Rule-only Δcalls/q | Mixed (old) Δcalls/q | Mixed-v4 Δcalls/q |
- 67:At tolerance `0.005` calls/q:
- 68:- ASDiv: mixed-v4 matches rule-only (`Δacc` tie, slightly lower calls)
- 69:- MultiArith: mixed-v4 matches rule-only (`Δacc` tie, near-identical calls)
- 80:These runs are small and stochastic effects remain; current signal is stronger on compute compression than on new accuracy lift.
- 结论与决策（摘录）：
- 82:## 7) Takeaway
- 92:Follow-up stop-rule check for mixed-v5 candidates:
- 关键产物（摘录）：
- 36:- `artifacts/agent_bench_mixedv4_svamp_eval100/`
- 37:- `artifacts/agent_bench_mixedv4_asdiv_eval100/`
- 38:- `artifacts/agent_bench_mixedv4_multiarith_eval100/`
- 41:- `artifacts/agent_bench_rule_mixed_mixedv4_eval100_runs.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [09] REPORT_2026_02_07_AGENT_BENCH_MIXEDV5_STOPRULE.md
- 日期：2026-02-07-
- 标题：# Agent benchmark (mixed-v5 stop-rule, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 13:## 2) New mixed-v5 candidates
- 22:## 3) Runs and summaries
- 35:## 4) Main results
- 关键指标（摘录）：
- 38:- `Δacc=0.0000` (no gain)
- 39:- `Δcalls/q=+0.3033` (cost blow-up)
- 45:- SVAMP: identical to `mixed-v4`/rule-only point (`Δacc=0`, `Δcalls/q=+0.0600`, exemplar route share `0`)
- 46:- ASDiv: identical to `mixed-v4` (`Δacc=0`, `Δcalls/q=+0.0967`, exemplar route share `0`)
- 47:- MultiArith: identical to `mixed-v4` (`Δacc=+0.0067`, `Δcalls/q=+0.1367`, exemplar route share `0`)
- 50:- SVAMP: `-0.0033` (McNemar `p=1.0`)
- 结论与决策（摘录）：
- 1:# Agent benchmark (mixed-v5 stop-rule, eval100, seeds012)
- 关键产物（摘录）：
- 25:- `artifacts/agent_bench_mixedv5a_svamp_eval100/`
- 26:- `artifacts/agent_bench_mixedv5b_svamp_eval100/`
- 27:- `artifacts/agent_bench_mixedv5b_asdiv_eval100/`
- 28:- `artifacts/agent_bench_mixedv5b_multiarith_eval100/`
- 备注：建议结合原文件查看完整命令和参数。

## [10] REPORT_2026_02_07_AGENT_BENCH_RULEONLY_EVAL100.md
- 日期：2026-02-07-
- 标题：# Agent benchmark (rule-only, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 11:## 2) Protocol
- 30:## 3) Main results (mean over seeds012)
- 46:## 4) Margin effect check on SVAMP (eval100)
- 关键指标（摘录）：
- 34:| Dataset | Margin | Baseline acc | Policy acc | Δacc | Help−Hurt | Δcalls/q |
- 40:McNemar-style pooled discordant check (from run-level help/hurt):
- 50:| Margin | Δacc | Help−Hurt | Δcalls/q | accepted second steps (mean) |
- 67:- McNemar proxy table: `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`
- 结论与决策（摘录）：
- 55:Interpretation:
- 69:## 6) Takeaway
- 关键产物（摘录）：
- 14:- memory: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- 32:Source: `artifacts/agent_bench_ruleonly_eval100_main_table.csv`
- 41:- `artifacts/agent_bench_ruleonly_eval100_mcnemar.csv`
- 48:Source: `artifacts/agent_bench_ruleonly_svamp_margin_compare_eval100.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [11] REPORT_2026_02_07_AGENT_BENCH_RULE_VS_MIXED_EVAL100.md
- 日期：2026-02-07-
- 标题：# Agent benchmark (rule-only vs mixed, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 14:## 2) Protocol
- 30:## 3) Main comparison (mean over seeds012)
- 45:## 4) Takeaway
- 关键指标（摘录）：
- 34:| Dataset | rule-only Δacc | mixed Δacc | mixed−rule Δacc | rule-only Δcalls/q | mixed Δcalls/q | mixed−rule Δcalls/q | mixed calls ratio | mixed exemplar route share |
- 41:- SVAMP: `Δacc=0.0000`, McNemar `p=1.0`
- 42:- ASDiv: `Δacc=+0.0033`, McNemar `p=1.0`, 95% CI `[0.0000, 0.0100]`
- 43:- MultiArith: `Δacc=0.0000`, McNemar `p=1.0`
- 47:At this scale, mixed bank does not show robust accuracy gain over rule-only, but consistently increases compute:
- 50:- current evidence supports `rule-only` as the more stable accuracy-cost operating point.
- 结论与决策（摘录）：
- 45:## 4) Takeaway
- 57:Follow-up mixed-v5 stop-rule run:
- 关键产物（摘录）：
- 32:Source: `artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv`
- 63:  - `artifacts/agent_bench_mixed_svamp_eval100/`
- 64:  - `artifacts/agent_bench_mixed_asdiv_eval100/`
- 65:  - `artifacts/agent_bench_mixed_multiarith_eval100/`
- 备注：建议结合原文件查看完整命令和参数。

## [12] REPORT_2026_02_07_AGENT_PILOT.md
- 日期：2026-02-07-
- 标题：# Agent mainline pilot (training-free memory routing + acceptance)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 18:## 2) New implementation
- 20:### Core module
- 28:### Agent evaluator
- 关键指标（摘录）：
- 36:    - accuracy / help-hurt;
- 71:| Dataset | Baseline acc | Policy acc | Δacc | Δcalls/q | Routed steps | Accepted 2nd |
- 98:2. Sweep `accept_margin` (`0.0/0.02/0.05/0.1`) for help-hurt trade-off.
- 130:| Setting | Δacc (policy−baseline) | Δcalls/q | Help−Hurt (total) | Routed steps |
- 140:- restricting to rule-only already improves the help-hurt and cost profile vs mixed;
- 174:| Setting | Δacc mean | Δcalls/q mean | Help−Hurt total | Routed steps |
- 结论与决策（摘录）：
- 77:Interpretation:
- 138:Interpretation:
- 188:Interpretation:
- 关键产物（摘录）：
- 53:- rule bank: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- 55:  - SVAMP: `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json`
- 56:  - ASDiv: `artifacts/exp_lib_asdiv_exemplars_fit50_seed0.json`
- 57:  - MultiArith: `artifacts/exp_lib_multiarith_exemplars_train_L2000_seed0.json`
- 备注：建议结合原文件查看完整命令和参数。

## [13] REPORT_2026_02_07_ALFWORLD_BUDGETED_LOOSE_EVAL10.md
- 日期：2026-02-07-
- 标题：# ALFWorld budgeted-loose follow-up (Llama-3.1-8B, eval10 seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 12:## 2) Config
- 28:## 3) Artifacts
- 41:## 4) Results (mean over seeds012)
- 关键指标（摘录）：
- 44:  - loose baseline: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
- 45:  - budgeted-loose: `Δsuccess=0.0000`, `Δcalls/q=+1.4000`
- 46:  - improvement: `-0.4000 calls/q`
- 49:  - loose baseline: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`
- 50:  - budgeted-loose: `Δsuccess=0.0000`, `Δcalls/q=+1.1000`
- 51:  - improvement: `-0.4333 calls/q`
- 结论与决策（摘录）：
- 53:## 5) Takeaway
- 关键产物（摘录）：
- 31:  - `artifacts/agent_alfworld_bench_valid_seen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
- 32:  - `artifacts/agent_alfworld_bench_valid_unseen_eval10_seed{0,1,2}_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json`
- 34:  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv`
- 35:  - `artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_main_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [14] REPORT_2026_02_07_ALFWORLD_EXEMPLAR_ERROR_PROBES.md
- 日期：2026-02-07-
- 标题：# ALFWorld exploratory probes (exemplar bank + stuck-error routing)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 12:## 2) New artifacts
- 24:## 3) Probe settings (seed0)
- 40:## 4) Results
- 关键指标（摘录）：
- 45:  - seen `Δsuccess=0`, `Δcalls/q=+1.7`
- 46:  - unseen `Δsuccess=0`, `Δcalls/q=+1.0`
- 49:  - seen: error routes `53`, `Δsuccess=0`, `Δcalls/q=+6.1`
- 50:  - unseen: error routes `12`, `Δsuccess=0`, `Δcalls/q=+1.8`
- 53:  - seen: exemplar routes `26`, `Δsuccess=0`, `Δcalls/q=+4.0`
- 54:  - unseen: exemplar routes `7`, `Δsuccess=0`, `Δcalls/q=+1.3`
- 结论与决策（摘录）：
- 59:## 5) Interpretation
- 关键产物（摘录）：
- 18:  - `artifacts/exp_lib_alfworld_exemplar_v1_smoke.json` (6 entries)
- 19:  - `artifacts/exp_lib_alfworld_exemplar_traj_v1.json` (1200 entries)
- 20:  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json` (200 entries)
- 22:  - `artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [15] REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_ROUTING_SWEEP.md
- 日期：2026-02-07-
- 标题：# ALFWorld routing sweep (Llama-3.1-8B, schema applicability modes)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Setup
- 20:## 3) Seed0 mode probes
- 30:## 4) Multi-seed result: off vs loose
- 关键指标（摘录）：
- 27:- `strict` disables routing entirely (`policy_routed_steps_total=0`, `Δcalls/q=0`) and behaves as policy no-op.
- 40:  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.9333`
- 41:  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.8000`
- 42:  - reduction: `-4.1333 calls/q`
- 44:  - off: `Δsuccess=0.0000`, `Δcalls/q=+5.0000`
- 45:  - loose: `Δsuccess=0.0000`, `Δcalls/q=+1.5333`
- 结论与决策（摘录）：
- 48:Interpretation:
- 61:## 6) Takeaway
- 80:Interpretation:
- 关键产物（摘录）：
- 23:- `artifacts/agent_alfworld_bench_llama31_8b_seed0_mode_probe_compare.csv`
- 33:- baseline/off summary: `artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv`
- 34:- loose summary: `artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv`
- 35:- direct compare: `artifacts/agent_alfworld_bench_llama31_8b_off_vs_loose_compare.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [16] REPORT_2026_02_07_ALFWORLD_LLAMA31_8B_VALIDSEEN.md
- 日期：2026-02-07-
- 标题：# ALFWorld follow-up (Llama-3.1-8B-Instruct, valid_seen + valid_unseen eval10 seeds012)
- 范围与章节（摘录）：
- 6:## 1) Why this follow-up
- 11:## 2) Engineering updates before rerun
- 21:## 3) Setup
- 35:## 4) Results
- 关键指标（摘录）：
- 49:  - `Δsuccess: 0.0000`, `help-hurt total: 0`
- 50:  - baseline calls/q: `19.1333`
- 51:  - policy calls/q: `25.0667`
- 52:  - `Δcalls/q: +5.9333`
- 57:  - `Δsuccess: 0.0000`, `help-hurt total: 0`
- 58:  - baseline calls/q: `19.3667`
- 结论与决策（摘录）：
- 63:## 5) Takeaway
- 68:Interpretation:
- 关键产物（摘录）：
- 30:  - banks: `rule + error` (`artifacts/exp_lib_alfworld_rules_v1.json`, `artifacts/exp_lib_alfworld_error_v1.json`)
- 38:- `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_runs_dedup.csv`
- 39:- `artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_summary_dedup.csv`
- 40:- `artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_runs.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [17] REPORT_2026_02_07_ALFWORLD_RULEERR_EVAL10.md
- 日期：2026-02-07-
- 标题：# ALFWorld benchmark (rule+error memory, valid_seen/unseen, eval10 seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 13:## 2) New memory artifacts and summarizer
- 28:## 3) Protocol
- 44:## 4) Results (mean over seeds012)
- 关键指标（摘录）：
- 52:  - `Δcalls/q: +3.0667`
- 60:  - `Δcalls/q: +1.2667`
- 结论与决策（摘录）：
- 68:## 5) Takeaway
- 关键产物（摘录）：
- 16:- `artifacts/exp_lib_alfworld_rules_v1.json` (18 schema rules)
- 17:- `artifacts/exp_lib_alfworld_error_v1.json` (6 error-recovery rules)
- 23:- `artifacts/agent_alfworld_bench_ruleerr_v1_runs.csv`
- 24:- `artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [18] REPORT_2026_02_07_ALFWORLD_SMOKE.md
- 日期：2026-02-07-
- 标题：# ALFWorld integration smoke (agent conf-gate bridge)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Environment setup
- 17:## 3) New script
- 28:## 4) Smoke runs
- 关键指标（摘录）：
- 26:- outputs success/help-hurt/calls and bank-route diagnostics.
- 46:  - `delta_calls_per_q=+5.0`.
- 结论与决策（摘录）：
- 48:## 5) Takeaway
- 关键产物（摘录）：
- 32:- `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed0.json`
- 40:- `artifacts/agent_alfworld_smoke_valid_seen_eval2_seed1_nofilter.json`
- 备注：建议结合原文件查看完整命令和参数。

## [19] REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md
- 日期：2026-02-08-
- 标题：# Agent benchmark (GSM8K mixed-v7 breakthrough, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Evaluator updates
- 28:## 3) Negative control: ASDiv v7 variants
- 38:## 4) Breakthrough run: GSM8K mixed-v7
- 关键指标（摘录）：
- 32:- `mixed-v7` (`m=0.1`): mean internal `Δacc=+0.0067`, but paired against rule-only remained tie (`Δacc=0`, McNemar `p=1.0`).
- 33:- `mixed-v7b` (`m=0.15`): became fully neutral (`Δacc=0`), no gain.
- 52:- seed0: `Δacc=+0.04`, `Help−Hurt=+4`, `Δcalls/q=+0.46`
- 53:- seed1: `Δacc=+0.05`, `Help−Hurt=+5`, `Δcalls/q=+0.57`
- 54:- seed2: `Δacc=+0.07`, `Help−Hurt=+7`, `Δcalls/q=+0.48`
- 58:- rule-only: `policy_acc=0.1200`, `Δacc=0.0000`, `Δcalls/q=+0.0767`
- 结论与决策（摘录）：
- 36:Takeaway: ASDiv stays a no-breakthrough control in this round.
- 68:## 5) Interpretation
- 关键产物（摘录）：
- 47:  - rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- 48:  - exemplar: `artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json`
- 89:- `artifacts/agent_bench_mixedv7_asdiv_eval100/`
- 90:- `artifacts/agent_bench_mixedv7b_asdiv_eval100/`
- 备注：建议结合原文件查看完整命令和参数。

## [20] REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md
- 日期：2026-02-08-
- 标题：# Agent benchmark (mixed-v6b budgeted routing, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) What changed
- 21:## 3) Protocol
- 44:## 4) Main results (mean over seeds012)
- 关键指标（摘录）：
- 48:| Dataset | Rule-only Δacc | Mixed-v6b Δacc | Rule-only Δcalls/q | Mixed-v6b Δcalls/q | Mixed-v6b exemplar route share |
- 55:- SVAMP: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- 56:- ASDiv: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- 57:- MultiArith: `+0.0033`, Help−Hurt `+1`, McNemar `p=1.0`
- 62:- On this slice, the strongest point is **MultiArith cost-efficiency**: same Δacc as rule-only with much lower extra calls (`+0.0767` vs `+0.1333`, ~42.5% lower).
- 63:- ASDiv is a neutral-but-cheaper point (same Δacc, ~50% lower extra calls).
- 结论与决策（摘录）：
- 8:After mixed-v5 stop-rule, test whether **budgeted routing controls** can recover exemplar usage without cost blow-up, and compare against `rule-only` on the same eval100 protocol.
- 59:## 5) Takeaway
- 关键产物（摘录）：
- 38:- rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- 40:  - SVAMP: `artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json`
- 41:  - ASDiv: `artifacts/exp_lib_asdiv_exemplars_fit50_seed0.json`
- 42:  - MultiArith: `artifacts/exp_lib_multiarith_exemplars_train_L2000_seed0.json`
- 备注：建议结合原文件查看完整命令和参数。

## [21] REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md
- 日期：2026-02-08-
- 标题：# Agent benchmark (mixed-v6c dataset-conditional schedule, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Protocol
- 30:## 3) Main results (mean over seeds012)
- 45:## 4) v6b -> v6c delta
- 关键指标（摘录）：
- 34:| Dataset | Rule-only Δacc | Mixed-v6c Δacc | Rule-only Δcalls/q | Mixed-v6c Δcalls/q | Mixed-v6c verdict |
- 41:- SVAMP: `-0.0033`, Help−Hurt `-1`, McNemar `p=1.0`
- 42:- ASDiv: `-0.0067`, Help−Hurt `-2`, McNemar `p=0.5`
- 43:- MultiArith: `+0.0033`, Help−Hurt `+1`, McNemar `p=1.0`
- 49:- SVAMP (key fix target): mixed `Δacc -0.0033 -> 0.0000`, Help−Hurt `-1 -> 0`, with `Δcalls/q` unchanged at `+0.0467`.
- 55:- On this eval100 slice, mixed-v6c is best read as a **cost-efficient tie** against rule-only (not a strict accuracy win).
- 结论与决策（摘录）：
- 52:## 5) Takeaway
- 关键产物（摘录）：
- 32:Source: `artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv`
- 47:Source: `artifacts/agent_bench_mixedv6b_vs_mixedv6c_eval100_compare.csv`
- 61:- `artifacts/agent_bench_mixedv6c_svamp_eval100/`
- 62:- `artifacts/agent_bench_mixedv6c_asdiv_eval100/`
- 备注：建议结合原文件查看完整命令和参数。

## [22] REPORT_2026_02_08_AGENT_BENCH_MIXEDV6D_PROBES.md
- 日期：2026-02-08-
- 标题：# Agent benchmark (mixed-v6d local probes, no-breakthrough report)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Probe set
- 22:## 3) Takeaway
- 28:## 4) Related GSM8K pilot
- 关键指标（摘录）：
- 14:| Probe | Dataset / Seed | Key config delta | Δacc | Help−Hurt | Δcalls/q | Notes |
- 20:| P5 | asdiv / seed0 | exemplar bank `fit50 -> validation_L2000` | 0.0000 | 0 | +0.1000 | no accuracy lift |
- 24:- No probe produced positive `Δacc` under acceptable compute.
- 31:  - mixed seed0 pilot on GSM8K also shows no gain (`Δacc=0`, calls slightly higher than rule-only).
- 结论与决策（摘录）：
- 22:## 3) Takeaway
- 26:- This keeps the current stop-rule unchanged: further density tuning is low ROI; applicability quality/content remains the bottleneck.
- 关键产物（摘录）：
- 12:Source files: `artifacts/_tmp_agent_tune/*mixedv6d_probe*.json`
- 备注：建议结合原文件查看完整命令和参数。

## [23] REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md
- 日期：2026-02-08-
- 标题：# Agent benchmark (rule-only + GSM8K extension, eval100, seeds012)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) What changed
- 17:## 3) Protocol
- 26:## 4) Main results (mean over seeds012)
- 关键指标（摘录）：
- 30:- GSM8K rule-only: `baseline_acc=0.1200`, `policy_acc=0.1200`, `Δacc=0.0000`, `Help−Hurt=0`, `Δcalls/q=+0.0767`
- 33:- seed0: `baseline/policy=0.11/0.11`, `Δcalls/q=+0.06`
- 34:- seed1: `baseline/policy=0.11/0.11`, `Δcalls/q=+0.10`
- 35:- seed2: `baseline/policy=0.14/0.14`, `Δcalls/q=+0.07`
- 42:  - `Δacc: 0.0000 -> 0.0000`
- 43:  - `Help−Hurt: 0 -> 0`
- 结论与决策（摘录）：
- （结论以正文叙述为主）
- 关键产物（摘录）：
- 28:Source: `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_main_table.csv`
- 51:- `artifacts/agent_bench_ruleonly_gsm8k_eval100/`
- 52:- `artifacts/agent_bench_mixedv6d_gsm8k_eval100/` (seed0 pilot)
- 55:- `artifacts/agent_bench_ruleonly_eval100_plusgsm8k_runs.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [24] REPORT_2026_02_08_AGENT_MATH_ACCEPTQUALITY_QSLACK_PROBES.md
- 日期：2026-02-08-
- 标题：# Math-agent accept-quality override probes (qslack)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Code change
- 24:## 3) Probe settings
- 26:### 3.1 MultiArith (rule-only)
- 关键指标（摘录）：
- 8:Test whether a conservative action-quality acceptance override can break the current bottleneck (`accepted_second_steps_total` often near zero) without hurting accuracy.
- 40:  - baseline and `qslack=0.05/0.2` are identical: `Δacc=0`, `accepted_second_steps_total=1`, `Δcalls/q=+0.14`
- 42:  - `qslack=0.05/0.2` caused one hurt (`Δacc=-0.01`, `Help−Hurt=-1`)
- 45:  - `qslack=0.05/0.2` returns to neutral (`Δacc=0`, `Help−Hurt=0`)
- 结论与决策（摘录）：
- 48:## 5) Conclusion
- 关键产物（摘录）：
- 35:- `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`
- 57:  - `artifacts/agent_math_accept_quality_qslack_probes_v2_compare.csv`
- 59:  - `artifacts/_tmp_agent_tune/gsm8k_ruleonly_eval100_seed1_m0.1_qslack005_trace.json`
- 61:  - `artifacts/_tmp_agent_tune/multiarith_ruleonly_eval100_seed2_m0.1_guardv0_repro.json`
- 备注：建议结合原文件查看完整命令和参数。

## [25] REPORT_2026_02_08_ALFWORLD_BASELINE_STEPCAP_CHECK.md
- 日期：2026-02-08-
- 标题：# ALFWorld baseline health-check (step-cap + guardv3), seed0 eval10
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) What we ran
- 12:### 2.1 No-bank step-cap check (original evaluator)
- 18:### 2.2 Evaluator guard update (guardv3)
- 关键指标（摘录）：
- （该报告无标准指标行，偏说明/流程类）
- 结论与决策（摘录）：
- 60:## 4) Interpretation
- 关键产物（摘录）：
- 16:  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_compare.csv`
- 28:  - `artifacts/agent_alfworld_baseline_nobank_stepcap_seed0_guardv3_compare.csv`
- 29:  - `artifacts/agent_alfworld_baseline_nobank_guardv3_vs_prev_seed0_compare.csv`
- 35:  - `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seed0_compare.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [26] REPORT_2026_02_08_ALFWORLD_GUARDV3_EVAL50_UNSEEN.md
- 日期：2026-02-08-
- 标题：# ALFWorld guardv3 scaling check (valid_unseen, eval50, seed0)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Protocol
- 23:## 3) Results
- 38:## 4) Interpretation
- 关键指标（摘录）：
- 28:- no-bank: success `0.12`, calls/q `18.60`, invalid/q `1.82`
- 29:- rule+error: success `0.12`, calls/q `19.04`, invalid/q `1.78`
- 32:  - `Δcalls/q=+0.44`
- 结论与决策（摘录）：
- 38:## 4) Interpretation
- 42:- Current stop-rule remains valid: pause ALFWorld memory tuning and prioritize memory content/actionability improvements elsewhere.
- 关键产物（摘录）：
- 25:Source: `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_compare.csv`
- 47:- `artifacts/_tmp_agent_tune/alfworld_baseline_nobank_valid_unseen_eval50_seed0_max20_guardv3.json`
- 48:- `artifacts/_tmp_agent_tune/alfworld_ruleerr_valid_unseen_eval50_seed0_legacy_loose_budget8_cd2_m01_guardv3.json`
- 51:- `artifacts/agent_alfworld_guardv3_unseen_seed0_eval10_vs_eval50_runs.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [27] REPORT_2026_02_08_ALFWORLD_GUARDV3_SEEDS012.md
- 日期：2026-02-08-
- 标题：# ALFWorld guardv3 seeds012 rollout (no-bank vs rule+error, plus error-priority probes)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Protocol
- 26:## 3) Main results (mean over seeds012)
- 30:### 3.1 No-bank baseline under guardv3
- 关键指标（摘录）：
- 31:- `valid_seen`: success `0.0667`, calls/q `19.13`, invalid/q `2.07`
- 32:- `valid_unseen`: success `0.1667`, calls/q `18.07`, invalid/q `2.53`
- 39:  - calls/q: `19.13 -> 20.30` (`+1.17`)
- 43:  - calls/q: `18.07 -> 18.50` (`+0.43`)
- 52:- `valid_seen`: success unchanged; memory overhead reduced (`Δcalls/q 1.40 -> 1.17`)
- 53:- `valid_unseen`: baseline/policy success both increase by `+0.10` (`0.0667 -> 0.1667`), while memory overhead drops (`Δcalls/q 1.10 -> 0.43`)
- 结论与决策（摘录）：
- 46:Conclusion: guardv3 improves baseline behavior on this slice, but memory still does not lift success.
- 55:Interpretation: the gain comes from stronger base action policy (guardv3), not from memory benefit.
- 70:Conclusion: forcing error-bank applicability does not produce wins in this slice; it mainly adds cost.
- 关键产物（摘录）：
- 28:Source: `artifacts/agent_alfworld_guardv3_seeds012_summary.csv`
- 35:Source: `artifacts/agent_alfworld_guardv3_nobank_vs_ruleerr_seeds012_compare.csv`
- 50:Source: `artifacts/agent_alfworld_guardv3_vs_prev_legacy_loose_seeds012_compare.csv`
- 59:Source: `artifacts/agent_alfworld_guardv3_unseen_preferrstuck_probes_compare.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [28] REPORT_2026_02_08_ALFWORLD_TASKCOND_BUDGETED_SEED0.md
- 日期：2026-02-08-
- 标题：# ALFWorld task-conditioned exemplar follow-up (budgeted, seed0)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Setup
- 41:## 3) Results (seed0)
- 56:## 4) Takeaway
- 关键指标（摘录）：
- 45:| mode | split | Δsuccess | Δcalls/q | rule routes | exemplar routes | error routes |
- 97:| mode | split | Δsuccess | Δcalls/q | exemplar routes |
- 135:| mode | split | Δsuccess | Δcalls/q | exemplar routes |
- 147:- `min2 + m=0.0` (unseen): still `Δsuccess=0`, `Δcalls/q=+0.7`
- 148:- `min2 + prefer_error_on_stuck` (unseen): still `Δsuccess=0`, `Δcalls/q=+1.4`
- 149:- `min3 + m=0.0` (unseen): still `Δsuccess=0`, `Δcalls/q=+0.3`
- 结论与决策（摘录）：
- 56:## 4) Takeaway
- 106:Takeaway:
- 109:- stop-rule: do not expand plan-follow to seeds `1/2` in current ALFWorld track.
- 关键产物（摘录）：
- 17:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 18:  - `artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json`
- 19:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 43:From `artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [29] REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md
- 日期：2026-02-09-
- 标题：# Agent benchmark (GSM8K mixed-v7 balanced point, gate threshold = -0.18)
- 范围与章节（摘录）：
- 6:## 1) Goal
- 10:## 2) Candidate selection (seed0 threshold probes)
- 20:## 3) Full eval100 seeds012 (selected balanced point)
- 54:## 4) Accuracy-cost tradeoff vs mixed-v7 default (`thr=-0.15`)
- 关键指标（摘录）：
- 8:After the mixed-v7 accuracy breakthrough (`gate=-0.15`) but high call overhead, establish a budget-friendlier operating point that still keeps statistically significant wins over rule-only.
- 14:- `-0.17`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.29`
- 15:- `-0.18`: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- 16:- `-0.19`: `Δacc=0.00`, `Help−Hurt=0`, `Δcalls/q=+0.18`
- 34:- seed0: `Δacc=+0.02`, `Help−Hurt=+2`, `Δcalls/q=+0.25`
- 35:- seed1: `Δacc=+0.03`, `Help−Hurt=+3`, `Δcalls/q=+0.34`
- 结论与决策（摘录）：
- 68:## 5) Takeaway
- 关键产物（摘录）：
- 29:  - rule: `artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json`
- 30:  - exemplar: `artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json`
- 80:  - `artifacts/agent_bench_mixedv7t018_gsm8k_eval100/`
- 82:  - `artifacts/_tmp_agent_tune/gsm8k_mixedv7_gateprobes_mid_seed0/`
- 备注：建议结合原文件查看完整命令和参数。

## [30] REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3.md
- 日期：2026-02-09-
- 标题：# ScienceWorld agent benchmark follow-up (Qwen3-0.6B, no-bank vs rule+error)
- 范围与章节（摘录）：
- 6:## 1) Motivation
- 10:## 2) Integration work
- 27:## 3) Configs evaluated
- 42:## 4) Results
- 关键指标（摘录）：
- 25:- `baseline_score_mean`, `policy_score_mean`, `delta_score_mean`.
- 49:  - `policy_acc=0.0`
- 53:  - `policy_acc=0.0`
- 59:- `Δacc=0.0`
- 60:- `Δscore_mean=-5.0`
- 61:- `Δcalls/q=+3.10`
- 结论与决策（摘录）：
- 82:Interpretation:
- 87:## 5) Takeaway
- 关键产物（摘录）：
- 38:  - `rule`: `artifacts/exp_lib_alfworld_rules_v1.json`
- 39:  - `error`: `artifacts/exp_lib_alfworld_error_v1.json`
- 46:From `artifacts/agent_scienceworld_bench_test_eval20_seed0_compare.csv`:
- 65:From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_summary_with_score.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [31] REPORT_2026_02_09_SCIENCEWORLD_AGENT_BENCH_QWEN3_8B.md
- 日期：2026-02-09-
- 标题：# ScienceWorld follow-up on Qwen3-8B: from zero-success plateau to score-level gains
- 范围与章节（摘录）：
- 6:## 1) Why this run
- 10:## 2) Main configs
- 24:## 3) Results
- 26:### 3.1 8B vs 0.6B baseline shift
- 关键指标（摘录）：
- 32:- policy accuracy mean: `0.000 -> 0.033` (both groups)
- 40:- `Δacc = 0`
- 41:- `Δscore_mean = -0.10`
- 42:- `Δcalls/q = +5.87`
- 52:  - `Δacc = 0`
- 53:  - `Δscore_mean = +11.53`
- 结论与决策（摘录）：
- 34:Interpretation: stronger base clearly helps on ScienceWorld itself.
- 85:Interpretation:
- 关键产物（摘录）：
- 28:From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_06b_vs_8b_compare.csv`:
- 38:From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_compare.csv`:
- 49:From `artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_compare.csv` and pairwise files:
- 59:Routing behavior (`artifacts/agent_scienceworld_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`):
- 备注：建议结合原文件查看完整命令和参数。

## [32] REPORT_2026_02_09_WEBSHOP_AGENT_BENCH_QWEN3_8B.md
- 日期：2026-02-09-
- 标题：# Report (2026-02-09): WebShop Agent Benchmark with Training-Free Memory Governance (Qwen3-8B)
- 范围与章节（摘录）：
- 7:## Goal
- 15:## What was added
- 22:## Benchmark setup
- 37:## Main results
- 关键指标（摘录）：
- 20:  - outputs aligned summary fields (`acc/score/help-hurt/calls/routing`)
- 41:- `nobank`: policy_acc `0.3333`, policy_score_mean `6.85`, calls/q `4.50`
- 42:- forced `rule+error`: Δacc `0.0000`, Δscore `0.0000`, Δcalls/q `+2.4667`
- 43:- `scoreprior_m0` vs nobank: Δacc `0.0000`, Δscore `+0.3333`, Δcalls/q `+1.6000`
- 44:- `scoreprior_m0` vs forced: Δacc `0.0000`, Δscore `+0.3333`, Δcalls/q `-0.8667`
- 57:Risk decomposition (`catastrophe := score <= 0`):
- 结论与决策（摘录）：
- 66:## Interpretation
- 关键产物（摘录）：
- 79:  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b/`
- 80:  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0/`
- 82:  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_summary_with_score.csv`
- 83:  - `artifacts/agent_webshop_bench_test_eval10_qwen3_8b_scoreprior_m0_summary_with_score.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [33] REPORT_2026_02_09_WEBSHOP_ALLDATA_DETERMINISTIC_QWEN3_8B.md
- 日期：2026-02-09-
- 标题：# Report (2026-02-09): WebShop All-Data Deterministic Re-run (Qwen3-8B)
- 范围与章节（摘录）：
- 3:## Why this rerun
- 14:## Setup
- 28:## Main results (seed mean)
- 47:## Pairwise / risk
- 关键指标（摘录）：
- 12:- under `nobank`, paired baseline/policy is exactly aligned (`delta_acc=0`, `delta_score=0`, `delta_calls=0`, row-level diffs `0`).
- 30:- `nobank`: `acc=0.2667`, `score=6.2444`, `calls/q=5.10`
- 32:  - `Δacc=-0.0333`
- 33:  - `Δscore=-0.1111`
- 34:  - `Δcalls/q=+1.7000`
- 35:  - `Help−Hurt=-1`
- 结论与决策（摘录）：
- 61:## Interpretation
- 关键产物（摘录）：
- 25:  - rule: `artifacts/exp_lib_alfworld_rules_v1.json`
- 26:  - error: `artifacts/exp_lib_alfworld_error_v1.json`
- 70:  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det/`
- 71:  - `artifacts/agent_webshop_bench_test_all_eval10_qwen3_8b_det_scoreprior_m0/`
- 备注：建议结合原文件查看完整命令和参数。

## [34] REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER2.md
- 日期：2026-02-09-
- 标题：# REPORT (2026-02-09): WebShop in-domain memory governance iteration v2 (Qwen3-8B, deterministic)
- 范围与章节（摘录）：
- 8:## Motivation
- 15:## Code changes
- 35:## Memory build artifacts
- 40:## Seed0 ablation summary
- 关键指标（摘录）：
- 46:- `v1_exact_seed01_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- 47:- `v2_coarse_seed01_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- 48:- `v3_searchitem_off_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- 49:- `v4_searchitem_nonot_loose_m0`: `Δacc=-0.1`, `Δscore=-0.4`, `Δcalls=+1.7`
- 50:- `v4_searchitem_nonot_tag_baseaction_m0`: `Δacc=-0.1`, `Δscore=-1.0`, `Δcalls=+3.7`
- 51:- `v4_searchitem_nonot_off_m0.06`: `Δacc=0`, `Δscore=0`, `Δcalls=+2.1`（hurt 被控住，但无提升）
- 结论与决策（摘录）：
- 66:## Takeaways
- 关键产物（摘录）：
- 37:- `artifacts/exp_lib_webshop_exemplar_trace_v3_coarse_search_item_overlap1_train_eval60_seed01.json`
- 38:- `artifacts/exp_lib_webshop_exemplar_trace_v4_coarse_search_item_overlap1_nonot_train_eval60_seed01.json`
- 43:- `artifacts/agent_webshop_seed0_memory_governance_ablation_20260209.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [35] REPORT_2026_02_09_WEBSHOP_MEMORY_GOVERNANCE_ITER3_V5_SEARCHONLY_TAGACCEPT.md
- 日期：2026-02-09-
- 标题：# REPORT (2026-02-09): WebShop memory optimization v3 — search-only bank + action-consistency acceptance
- 范围与章节（摘录）：
- 8:## Why this iteration
- 17:## Code changes
- 26:## Memory artifact
- 32:## Eval setting
- 关键指标（摘录）：
- 50:- seed0: `Δacc=0`, `Δscore=0`, `Δcalls=-0.2`, `Help−Hurt=0`, routed=15, accepted=2
- 51:- seed1: `Δacc=0`, `Δscore=0`, `Δcalls=+2.6`, `Help−Hurt=0`, routed=26, accepted=1
- 52:- seed2: `Δacc=0`, `Δscore=0`, `Δcalls=+2.0`, `Help−Hurt=0`, routed=20, accepted=4
- 55:- `Δacc=0.0000`
- 56:- `Δscore=0.0000`
- 57:- `Δcalls/q=+1.4667`
- 结论与决策（摘录）：
- 60:## Interpretation
- 关键产物（摘录）：
- 30:  - `artifacts/exp_lib_webshop_exemplar_trace_v5_searchonly_nonot_train_eval60_seed01.json`
- 40:- `artifacts/_tmp_webshop_test_eval10_seed0_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`
- 41:- `artifacts/_tmp_webshop_test_eval10_seed1_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`
- 42:- `artifacts/_tmp_webshop_test_eval10_seed2_exemplarv5_searchonly_scoreprior_m0_tagaccept_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [36] REPORT_2026_02_09_WEBSHOP_MEMORY_SCALEUP_V6.md
- 日期：2026-02-09-
- 标题：# REPORT (2026-02-09): WebShop memory scale-up to fixed larger bank (v6)
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Data expansion (train traces)
- 23:## Larger memory construction
- 38:## Eval protocol (fixed method)
- 关键指标（摘录）：
- 54:- `Δacc=0.0000`
- 55:- `Δscore=0.0000`
- 56:- `Δcalls/q=+2.2333`
- 60:- `Δacc=0.0000`
- 61:- `Δscore=0.0000`
- 62:- `Δcalls/q=+1.4667`
- 结论与决策（摘录）：
- 65:## Conclusion
- 关键产物（摘录）：
- 14:- `artifacts/_tmp_webshop_train_eval100_seed2_nobank_trace_det.json`
- 15:- `artifacts/_tmp_webshop_train_eval100_seed3_nobank_trace_det.json`
- 18:- `artifacts/_tmp_webshop_train_eval30_seed0_nobank_trace_det.json`
- 19:- `artifacts/_tmp_webshop_train_eval30_seed1_nobank_trace_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [37] REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE.md
- 日期：2026-02-09-
- 标题：# REPORT (2026-02-09): WebShop mixed-v6 retirement 后的 routing/budget operating point
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Base (already established)
- 22:## New probes
- 24:### Probe A: 开启 schema applicability filter（loose）
- 关键指标（摘录）：
- 17:- `Δacc=0.0000`
- 18:- `Δscore=0.0000`
- 19:- `Δcalls/q=+2.3333`
- 31:- `Δacc=0.0000`
- 32:- `Δscore=+0.1111`
- 33:- `Δcalls/q=+2.5333`
- 结论与决策（摘录）：
- 63:结论：这是“弱正信号 + 稳态低风险”点，仍需更大切片验证。
- 91:核心结论（seeds012）：
- 118:## Takeaway
- 关键产物（摘录）：
- 83:- `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_compare.csv`
- 84:- `artifacts/agent_webshop_eval30_seed0_retired_off_vs_looseb2_pairwise_score.json`
- 99:  - `artifacts/agent_webshop_seed0_rulev1_exv6retired_schemafilter_compare.csv`
- 101:  - `artifacts/agent_webshop_seed0_rulev1_exv6retired_loose_budget_probe_compare.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [38] REPORT_2026_02_09_WEBSHOP_MIXED_V6_RETIREMENT_LOOP.md
- 日期：2026-02-09-
- 标题：# REPORT (2026-02-09): WebShop mixed (rule+exemplar-v6) + evidence retirement loop
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Fixed mixed setting
- 30:## Mixed v6 result (vs paired no-bank)
- 41:## Evidence loop (governance, non-hardcode)
- 关键指标（摘录）：
- 33:- `Δacc=-0.0333`
- 34:- `Δscore=-0.2333`
- 35:- `Δcalls/q=+2.3333`
- 36:- `help=0, hurt=1` (`Help−Hurt=-1`)
- 81:- `Δacc=0.0000`
- 82:- `Δscore=0.0000`
- 结论与决策（摘录）：
- 39:结论：固定大库 mixed 仍有误用，质量为负，成本更高。
- 89:## Takeaway
- 关键产物（摘录）：
- 13:- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- 14:- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_coarse_search_clickitem_overlap1_train_eval260_seed0123.json`
- 24:- `artifacts/_tmp_webshop_test_eval10_seed0_rulev1_plus_exv6_scoreprior_tagaccept_det.json`
- 25:- `artifacts/_tmp_webshop_test_eval10_seed1_rulev1_plus_exv6_scoreprior_tagaccept_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [39] REPORT_2026_02_10_AGENT_ORACLE_GAP_DIAGNOSIS.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): Agent Oracle Gap 诊断（WebShop + ScienceWorld）
- 范围与章节（摘录）：
- 5:## Goal
- 11:## Implementation
- 28:## Results A: WebShop eval30 seeds012 (`off / loose+b2 / adaptive`)
- 43:## Results B: ScienceWorld eval10 seeds012 (`scoreprior / budget2 / adaptive`)
- 关键指标（摘录）：
- 7:补齐 agent 版 oracle-gap 证据链：
- 8:- 对同一 episode 对齐多种策略（多个 run），计算 `baseline / policy / oracle`（score + success）。
- 9:- 量化每个策略的 `gap_close_rate`、`help_capture_rate` 与代价（`delta_calls/q`）。
- 13:新增脚本：`scripts/analyze_agent_oracle_gap.py`
- 23:- `score_oracle = E[max(base_score, policies...)]`
- 24:- `score_oracle_gap = score_oracle - score_base`
- 结论与决策（摘录）：
- 55:- 这和已有结论一致：固定 budget 会漏掉一部分 tail-rescue；
- 98:## Conclusion
- 关键产物（摘录）：
- 31:- `artifacts/agent_webshop_eval30_seeds012_oracle_gap_runs.csv`
- 32:- `artifacts/agent_webshop_eval30_seeds012_oracle_gap_summary.csv`
- 46:- `artifacts/agent_scienceworld_eval10_seeds012_oracle_gap_runs.csv`
- 47:- `artifacts/agent_scienceworld_eval10_seeds012_oracle_gap_summary.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [40] REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ADAPTIVE_ROUTE_FOLLOWUP.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): ScienceWorld 8B 自适应路由预算 follow-up（fixed fit-seed clean protocol）
- 范围与章节（摘录）：
- 7:## Goal
- 13:## Protocol
- 32:## Main results (mean over seeds012)
- 58:## Risk decomposition
- 关键指标（摘录）：
- 36:说明：跨设置比较以 `Δscore = policy_score - baseline_score` 与 `Δcalls/q` 为主（同一 run 内配对），以避免跨 run baseline 漂移对绝对 policy score 的混淆。
- 39:  - `Δscore=+11.5333`
- 40:  - `Δcalls/q=+4.1667`
- 42:  - `Δscore=+4.5000`
- 43:  - `Δcalls/q=+1.0333`
- 45:  - `Δscore=+4.5333`
- 结论与决策（摘录）：
- 66:## Interpretation
- 关键产物（摘录）：
- 22:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 23:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 34:From `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_adaptive_compare_with_score.csv`:
- 62:  - file: `artifacts/agent_scienceworld_qwen3_8b_budget2cd1_fitseed0_to_adaptiveb14_fitseed0_pairwise_score.json`
- 备注：建议结合原文件查看完整命令和参数。

## [41] REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEED0_ADAPTIVE_TRIPOINT.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): ScienceWorld 8B eval30 seed0 三点前沿（scoreprior vs adaptive vs budget2）
- 范围与章节（摘录）：
- 7:## Goal
- 13:## Protocol
- 30:## Main results
- 47:## Pairwise score-risk
- 关键指标（摘录）：
- 35:  - `Δscore=+0.3667`
- 36:  - `Δcalls/q=+1.8333`
- 39:  - `Δscore=+0.3667`
- 40:  - `Δcalls/q=+1.2333`
- 43:  - `Δscore=-1.5000`
- 44:  - `Δcalls/q=+0.3000`
- 结论与决策（摘录）：
- 9:在更大切片上做同协议三点验证，检查 adaptive 路由预算是否维持此前结论：
- 62:## Interpretation
- 关键产物（摘录）：
- 22:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 23:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 32:From `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_vs_adaptive_vs_budget2_snapshot.csv`:
- 52:  - file: `artifacts/agent_scienceworld_qwen3_8b_eval30_seed0_scoreprior_to_adaptive_pairwise_score.json`
- 备注：建议结合原文件查看完整命令和参数。

## [42] REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_EVAL30_SEEDS012_ADAPTIVE_TRIPOINT.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): ScienceWorld 8B eval30 seeds012 三点前沿（scoreprior vs adaptive vs budget2）
- 范围与章节（摘录）：
- 7:## Goal
- 14:## Protocol
- 31:## Main results (mean over seeds012)
- 48:## Pairwise score-risk
- 关键指标（摘录）：
- 36:  - `Δscore=+2.9556`
- 37:  - `Δcalls/q=+2.6333`
- 40:  - `Δscore=+2.8444`
- 41:  - `Δcalls/q=+1.5778`
- 44:  - `Δscore=+2.2222`
- 45:  - `Δcalls/q=+0.8667`
- 结论与决策（摘录）：
- 9:把此前 `eval30 seed0` 三点结论扩到多种子，检验是否仍成立：
- 65:## Interpretation
- 70:- 这轮 confirms 一个更稳的 general 结论：
- 关键产物（摘录）：
- 23:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 24:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 33:From `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_main_table.csv`:
- 50:From `artifacts/agent_scienceworld_qwen3_8b_eval30_seeds012_scoreprior_vs_adaptive_vs_budget2_pairwise_snapshot.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [43] REPORT_2026_02_10_SCIENCEWORLD_QWEN3_8B_ROUTE_BUDGET_FOLLOWUP.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): ScienceWorld 8B routing budget/cooldown follow-up (clean protocol)
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol (important)
- 25:## Compared settings
- 39:## Main results (mean over seeds012)
- 关键指标（摘录）：
- 44:  - `Δacc=0.0000`
- 45:  - `Δscore=+11.5333`
- 46:  - `Δcalls/q=+4.1667`
- 49:  - `Δacc=0.0000`
- 50:  - `Δscore=+4.5000`
- 51:  - `Δcalls/q=+1.0333`
- 结论与决策（摘录）：
- 59:结论（质量/成本权衡）：
- 83:## Interpretation (general insight)
- 91:这支持一个 general 结论：**route budget 应该由风险形态自适应，而不是固定值跨 benchmark 复用。**
- 关键产物（摘录）：
- 20:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 21:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 41:From `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_budget_route_compare_summary.csv` and per-run score deltas:
- 70:  - file: `artifacts/agent_scienceworld_qwen3_8b_scoreprior_m0_vs_budget2cd1_fitseed0_pairwise_score.json`
- 备注：建议结合原文件查看完整命令和参数。

## [44] REPORT_2026_02_10_WEBSHOP_ACTIONABILITY_GOVERNANCE_PROBES.md
- 日期：2026-02-10-
- 标题：# Report (2026-02-10): WebShop Actionability-Governance Probes (Qwen3-8B, eval30 seeds012)
- 范围与章节（摘录）：
- 3:## Scope
- 10:## Implemented (all training-free, optional controls)
- 25:## Probe Results
- 27:### A) no-op fallback (`skill_slot_fallback_llm_when_unchanged`)
- 关键指标（摘录）：
- 7:- `Δacc=+0.0222`, `Δscore=+0.2602`, `Δcalls/q=-1.1778`, `Help−Hurt=+2`
- 29:- quality unchanged vs old point (`Δacc=+0.0333`, `Δscore=+0.3278`)
- 30:- cost reduction weakened (`Δcalls/q: -0.8 -> -0.1`)
- 47:- `Δacc=0.0`, `Δscore=-0.0056`, `Δcalls/q=-0.2667`, `Help−Hurt=0`
- 58:- `Δacc=-0.0333`, `Δscore=-0.4194`, `Δcalls/q=+0.3`
- 65:- Seed0 improved: hurt removed (`help=2,hurt=0`), `Δacc=+0.0667`
- 结论与决策（摘录）：
- 33:Conclusion: converts no-op routes into extra second-pass calls but did not produce extra help in this slice.
- 40:Conclusion: this slice rarely hits "no direct candidate" path; no measurable effect.
- 50:Conclusion: pure no-buy shrinkage hurt actionability coverage.
- 关键产物（摘录）：
- 8:- Source: `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_summary.csv`
- 31:- Artifact: `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_fallback_llm_on_noop.json`
- 38:- Artifact: `artifacts/_tmp_webshop_test_eval30_seed0_skillslotv3_require_direct.json`
- 44:- `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json` (113 entries)
- 备注：建议结合原文件查看完整命令和参数。

## [45] REPORT_2026_02_10_WEBSHOP_ADAPTIVE_ROUTE_EVAL30_SEEDS012.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): WebShop eval30 seeds012 自适应路由预算（adaptive）对照
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Compared settings
- 27:## Main results (mean over seeds012)
- 52:## Pairwise evidence
- 关键指标（摘录）：
- 32:  - `Δacc=+0.0000`
- 33:  - `Δscore=+0.0481`
- 34:  - `Δcalls/q=+2.0000`
- 36:  - `Δacc=+0.0111`
- 37:  - `Δscore=+0.1593`
- 38:  - `Δcalls/q=+1.1111`
- 结论与决策（摘录）：
- 66:## Interpretation
- 关键产物（摘录）：
- 14:- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- 15:- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`
- 29:From `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_vs_adaptive_with_score.csv`:
- 55:- acc pairwise: `artifacts/agent_webshop_eval30_seeds012_retired_off_to_adaptiveb13_pairwise.json`
- 备注：建议结合原文件查看完整命令和参数。

## [46] REPORT_2026_02_10_WEBSHOP_BIGRAMONLY_RERUN.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): WebShop `bigram-only` 重跑（deterministic, Qwen3-8B）
- 范围与章节（摘录）：
- 9:## Goal
- 17:## Protocol
- 32:## Main results
- 34:### A) `bigram-only` vs baseline（seeds012 mean）
- 关键指标（摘录）：
- 38:- `policy_acc_mean=0.2444`
- 39:- `Δacc_mean=+0.0333`
- 40:- `Δscore_mean=+0.3269`
- 41:- `Δcalls/q_mean=-1.1333`
- 42:- `Help−Hurt=+3`
- 45:- seed0: `Δacc=+0.0667`, `Δscore=+0.5278`, `Δcalls/q=-0.6667`, `Help−Hurt=+2`
- 结论与决策（摘录）：
- 105:## Interpretation
- 关键产物（摘录）：
- 26:  - `artifacts/exp_lib_webshop_rules_v1_general.json`
- 27:  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 36:From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigramonly_vs_baseline.json`:
- 51:From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigramonly_summary.json`:
- 备注：建议结合原文件查看完整命令和参数。

## [47] REPORT_2026_02_10_WEBSHOP_MIXED_V6_RETIREMENT_BUDGETED_ROUTE_EVAL30_SEEDS012.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): WebShop mixed-v6-retired 的 budgeted routing 在 eval30 seeds012 的多种子验证
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Compared settings
- 29:## Main results (mean over seeds012)
- 49:## Pairwise evidence
- 关键指标（摘录）：
- 34:  - `Δacc=+0.0000`
- 35:  - `Δcalls/q=+2.0000`
- 36:  - `help-hurt total=0`
- 39:  - `Δacc=+0.0111`
- 40:  - `Δcalls/q=+1.1111`
- 41:  - `help-hurt total=+1`
- 结论与决策（摘录）：
- 63:## Interpretation
- 关键产物（摘录）：
- 14:- rule bank: `artifacts/exp_lib_webshop_rules_v1_general.json`
- 15:- exemplar bank: `artifacts/exp_lib_webshop_exemplar_trace_v6_retired_from_mixed_seed0123.json`
- 31:From `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_summary.csv`:
- 52:- file: `artifacts/agent_webshop_eval30_seeds012_retired_off_vs_looseb2_pairwise.json`
- 备注：建议结合原文件查看完整命令和参数。

## [48] REPORT_2026_02_10_WEBSHOP_RERUN_REPRO_TRUSTCHECK.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): WebShop eval30 可复现性回归 + trust 作用核查（Qwen3-8B）
- 范围与章节（摘录）：
- 9:## Goal
- 15:## Protocol
- 32:## Main results
- 34:### A) 当前代码重跑（no-trust）vs baseline（seeds012）
- 关键指标（摘录）：
- 38:- `policy_acc_mean=0.2333`
- 39:- `Δacc_mean=+0.0222`
- 40:- `Δscore_mean=+0.2602`
- 41:- `Δcalls/q_mean=-1.1778`
- 42:- `Help−Hurt=+2`
- 52:- `Δacc_mean=+0.0222`（old -> rerun）
- 结论与决策（摘录）：
- 76:结论：在当前实现与这组参数下，`memory_trust_min=0, alpha=0.5` 对策略行为没有实际影响（no-op）。
- 78:## Interpretation
- 关键产物（摘录）：
- 24:  - `artifacts/exp_lib_webshop_rules_v1_general.json`
- 25:  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 36:From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_fallback_rerun_notrust_vs_baseline.json`:
- 45:- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_fallback_rerun_notrust_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [49] REPORT_2026_02_10_WEBSHOP_SKILLSLOT_FALLBACK_SEEDS012.md
- 日期：2026-02-10-
- 标题：# REPORT (2026-02-10): WebShop skill-slot v3 + multi-bank fallback（eval30 seeds012）
- 范围与章节（摘录）：
- 9:## Goal
- 16:## Main code changes
- 26:## New memory banks
- 33:## Key diagnosis before fallback
- 关键指标（摘录）：
- 48:  - `Δcalls/q=-5.67`（3-case 诊断切片），质量保持中性（`Δacc=0, Δscore=0`）
- 55:  - `Δacc=0`, `Δscore=0`, `Δcalls/q=0.0`, routed=`2`, accepted=`0`
- 57:  - `Δacc=0`, `Δscore=0`, `Δcalls/q=-0.8`, routed=`13`, accepted=`2`
- 60:  - `Δacc=0`, `Δscore=0`, `Δcalls/q=0.0`, routed=`2`, accepted=`0`
- 62:  - `Δacc=0`, `Δscore=0`, `Δcalls/q=-1.7`, routed=`21`, accepted=`1`
- 77:- `policy_acc_mean=0.2111`
- 结论与决策（摘录）：
- 64:结论：fallback 修复把“空转路由”变成了“真实注入+低风险早停”，在小切片上已经显著降调用。
- 106:## Interpretation
- 关键产物（摘录）：
- 28:- `artifacts/exp_lib_webshop_skill_slot_v2_trainmix_score667.json`
- 30:- `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 38:- `artifacts/_tmp_webshop_test_eval3_seed0_rulev1_plus_skillslotv3_score5_forcegate100_trace.json`
- 45:- `artifacts/_tmp_webshop_test_eval3_seed0_rulev1_plus_skillslotv3_score5_forcegate100_trace_v2.json`
- 备注：建议结合原文件查看完整命令和参数。

## [50] REPORT_2026_02_11_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS012_ADAPTIVE.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): ScienceWorld 8B `eval100` seeds012 — `scoreprior_m0` vs `adaptiveb14`
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol
- 26:## Main Results
- 28:### A) 各自对 baseline 的 seeds012 均值（run-internal paired）
- 关键指标（摘录）：
- 33:  - `Δacc_mean=+0.0000`
- 34:  - `Δscore_mean=+1.3500`
- 35:  - `Δcalls/q_mean=+2.4567`
- 37:  - `Δacc_mean=+0.0033`
- 38:  - `Δscore_mean=+1.4833`
- 39:  - `Δcalls/q_mean=+1.2567`
- 结论与决策（摘录）：
- 55:结论：在 `eval100` 上，adaptive 继续主要体现为“风险段救援 + 成本下降”；acc 方向为正，但统计显著性仍弱。
- 70:## Interpretation
- 关键产物（摘录）：
- 19:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 20:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 30:From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv`:
- 46:- `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_score.json`
- 备注：建议结合原文件查看完整命令和参数。

## [51] REPORT_2026_02_11_WEBSHOP_ACTIONABILITY_OPEN_SEARCH.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop Actionability Probe — Open-Search Slotization
- 范围与章节（摘录）：
- 9:## Goal
- 17:## Code changes
- 32:## Sanity check
- 36:## Main results
- 关键指标（摘录）：
- 50:结论：`Δacc=0`, `Help−Hurt=0`，row-level score/calls 逐条一致（无变化）。
- 64:结论：即便 bonus 强制改变了 slot query 形态（见下方机制检查），最终 `Δacc=0`, `Help−Hurt=0`，row-level score/calls 仍逐条一致。
- 结论与决策（摘录）：
- 50:结论：`Δacc=0`, `Help−Hurt=0`，row-level score/calls 逐条一致（无变化）。
- 64:结论：即便 bonus 强制改变了 slot query 形态（见下方机制检查），最终 `Δacc=0`, `Help−Hurt=0`，row-level score/calls 仍逐条一致。
- 75:## Interpretation
- 关键产物（摘录）：
- 41:  - `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`
- 43:  - `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_opensearch_det.json`
- 46:- seed0: `artifacts/agent_webshop_eval30_seed0_bigramonly_vs_opensearch_pairwise.json`
- 47:- seed1: `artifacts/agent_webshop_eval30_seed1_bigramonly_vs_opensearch_pairwise.json`
- 备注：建议结合原文件查看完整命令和参数。

## [52] REPORT_2026_02_11_WEBSHOP_BIGRAM_RISKONLY_PROBE.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop `click_item` bigram risk-only probe（deterministic, Qwen3-8B）
- 范围与章节（摘录）：
- 9:## Goal
- 24:## Protocol
- 37:## Main results
- 45:### A) vs old (`skillslotv3` no-bigram)
- 关键指标（摘录）：
- 40:- `Δacc_mean=+0.0222`
- 41:- `Δscore_mean=+0.2602`
- 42:- `Δcalls/q_mean=-1.1778`
- 43:- `Help−Hurt=+2`
- 51:- `delta_acc_mean=0.0`
- 60:- `Δacc_mean`: `+0.0333 -> +0.0222`（`-0.0111`）
- 结论与决策（摘录）：
- 78:## Interpretation
- 82:3. 当前 WebShop 切片的 stop-rule：保留全局 `bigram-only` 守卫作为主点，不采用 `risk-only` 变体。
- 关键产物（摘录）：
- 31:  - `artifacts/exp_lib_webshop_rules_v1_general.json`
- 32:  - `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 39:From `artifacts/agent_webshop_eval30_seeds012_skillslotv3_bigrisk_vs_baseline.json`:
- 47:From `artifacts/agent_webshop_eval30_seeds012_old_vs_bigrisk_summary.json`:
- 备注：建议结合原文件查看完整命令和参数。

## [53] REPORT_2026_02_11_WEBSHOP_HINT_RELAXATION_ABLATION.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop Hint-Relaxation Ablation (Actionability vs Stability)
- 范围与章节（摘录）：
- 9:## Goal
- 17:## Code changes
- 19:### A) Evidence-aware acceptance knobs (implemented)
- 35:### B) Bank routing control surface (implemented)
- 关键指标（摘录）：
- 61:- seed0: `Δacc=+0.1000`, `Help−Hurt=+3`, `Δcalls/q=-0.5667`
- 62:- seed1: `Δacc=-0.0333`, `Help−Hurt=-1`, `Δcalls/q=-0.4333`
- 63:- seed2: `Δacc=+0.0000`, `Help−Hurt=0`, `Δcalls/q=-2.6333`
- 64:- mean: `Δacc=+0.0222`, `Help−Hurt=+2`, `Δcalls/q=-1.2111`
- 72:- `delta_acc_mean=-0.0111`
- 73:- `Help−Hurt total=-1` (`help=1, hurt=2`)
- 结论与决策（摘录）：
- 77:Interpretation:
- 98:## Conclusion
- 关键产物（摘录）：
- 56:- `artifacts/_tmp_webshop_test_eval30_seed0_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`
- 57:- `artifacts/_tmp_webshop_test_eval30_seed1_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`
- 58:- `artifacts/_tmp_webshop_test_eval30_seed2_rulev1_plus_skillslotv3_score5_scoreprior_replace_guard_hintrelax_det.json`
- 69:- `artifacts/agent_webshop_eval30_seeds012_bigramonly_vs_hintrelax_pairwise.json`
- 备注：建议结合原文件查看完整命令和参数。

## [54] REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_EVAL100.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop `hintrelax_goalov` 扩展到 `eval100`（seeds012）
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol
- 28:## Main Results
- 30:### A) `hintrelax_goalov` vs baseline（eval100 seeds012 mean）
- 关键指标（摘录）：
- 35:- `policy_acc_mean=0.2100`
- 36:- `Δacc_mean=+0.0333`
- 37:- `Δscore_mean=+0.3947`
- 38:- `Δcalls/q_mean=-0.0067`
- 39:- `Help−Hurt=+10` (`help=16, hurt=6`)
- 42:- seed0: `Δacc=+0.0300`, `Δscore=+0.5158`, `Δcalls/q=-0.2800`, `Help−Hurt=+3`
- 结论与决策（摘录）：
- 73:## Conclusion
- 关键产物（摘录）：
- 32:From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_baseline.json`:
- 48:From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_pairwise.json`:
- 57:From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_vs_bigramonly_main_table.csv`:
- 67:From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_rowdiff.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [55] REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop `hintrelax_goalov` + `skill_slot_v4_nobuy_overlap1`（eval100, seeds012）
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol
- 25:## Main Results
- 27:### A) `v4nobuy hintrelax_goalov` vs baseline（eval100 seeds012 mean）
- 关键指标（摘录）：
- 32:- `policy_acc_mean=0.2233`
- 33:- `Δacc_mean=+0.0467`
- 34:- `Δscore_mean=+0.4300`
- 35:- `Help−Hurt=+14` (`help=19, hurt=5`)
- 36:- `Δcalls/q_mean=-0.1100`
- 42:- `delta_acc_mean=+0.0267`（`v4nobuy` 更高）
- 结论与决策（摘录）：
- 65:## Conclusion
- 关键产物（摘录）：
- 22:  - exemplar bank 从 `artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 23:  - 替换为 `artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
- 29:From `artifacts/agent_webshop_eval100_seeds012_hintrelax_goalov_v4nobuy_summary.json`:
- 40:From `artifacts/agent_webshop_eval100_seeds012_bigramonly_vs_hintrelax_goalov_v4nobuy_pairwise.json`:
- 备注：建议结合原文件查看完整命令和参数。

## [56] REPORT_2026_02_11_WEBSHOP_SEEDS345_STRESS_AND_POOLED.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop 新 seeds 压力测试（seeds345）与 pooled 证据（012+345）
- 范围与章节（摘录）：
- 7:## Goal
- 13:## Protocol
- 28:## A) 新 seeds345（eval30）结果
- 51:## B) pooled 证据（eval100 seeds012 + eval30 seeds345）
- 关键指标（摘录）：
- 33:  - `Δacc_mean=-0.0111`
- 34:  - `Δscore_mean=-0.0519`
- 35:  - `Δcalls/q_mean=+0.2000`
- 36:  - `Help−Hurt=-1`
- 38:  - `Δacc_mean=+0.0000`
- 39:  - `Δscore_mean=-0.0852`
- 结论与决策（摘录）：
- 11:2. 把已有强证据（`eval100 seeds012`）与新压力测试（`eval30 seeds345`）合并，给出 pooled paired 结论。
- 69:## Conclusion
- 76:- 这支持当前结论：改进来自 general governance + bank quality 组合，而非单一 seed 偶然。
- 关键产物（摘录）：
- 21:- `rule_experiences_json=artifacts/exp_lib_webshop_rules_v1_general.json`
- 24:- `bigram-only`: `exemplar=artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 25:- `hintrelax_v4`: `exemplar=artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
- 30:From `artifacts/agent_webshop_eval30_seeds345_bigramonly_vs_hintrelax_v4_curr_summary.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [57] REPORT_2026_02_11_WEBSHOP_SEEDS678_AND_POOLED_012345678.md
- 日期：2026-02-11-
- 标题：# REPORT (2026-02-11): WebShop 新增 `seeds678` 压力测试与 pooled 扩展（`012+345+678`）
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol
- 26:## A) 新 seeds678（eval30）结果
- 49:## B) pooled 扩展（`eval100 seeds012 + eval30 seeds345 + eval30 seeds678`）
- 关键指标（摘录）：
- 31:  - `Δacc_mean=+0.0000`
- 32:  - `Δscore_mean=+0.2519`
- 33:  - `Δcalls/q_mean=-1.0556`
- 34:  - `Help−Hurt=0`
- 36:  - `Δacc_mean=+0.0000`
- 37:  - `Δscore_mean=+0.1000`
- 结论与决策（摘录）：
- 9:在不改治理框架、不改 memory bank 内容的前提下，继续补一组独立 seeds（`6/7/8`），并把 pooled 从 `012+345` 扩展为 `012+345+678`，检验先前结论稳定性。
- 67:## Conclusion
- 69:- 质量结论：在更大 pooled 证据下，`hintrelax_v4` 仍有稳定正向质量增益（显著 `Δacc>0`）。
- 关键产物（摘录）：
- 15:  - `exemplar=artifacts/exp_lib_webshop_skill_slot_v3_trainmix_score5.json`
- 17:  - `exemplar=artifacts/exp_lib_webshop_skill_slot_v4_trainmix_score5_nobuy_overlap1.json`
- 28:From `artifacts/agent_webshop_eval30_seeds678_bigramonly_vs_hintrelax_v4_curr_summary.csv`:
- 52:- `artifacts/agent_webshop_evalmix_012plus345plus678_bigram_vs_hintrelax_v4_pairwise_acc.json`
- 备注：建议结合原文件查看完整命令和参数。

## [58] REPORT_2026_02_12_WEBSHOP_HINTRELAX_BUDGET_TUNING_SEEDS678.md
- 日期：2026-02-12-
- 标题：# REPORT (2026-02-12): WebShop `hintrelax_v4` 预算调参（seeds678）
- 范围与章节（摘录）：
- 7:## 目标
- 11:## A) 主调参点：`bmin0_bmax2`
- 37:## B) seed6 快速探测（用于定位预算旋钮）
- 49:## 总结
- 关键指标（摘录）：
- 19:- `Δacc_mean=+0.0111`
- 20:- `Δscore_mean=+0.0167`
- 21:- `Δcalls/q_mean=-0.2556`
- 22:- `Help−Hurt=+1`
- 25:- acc: `delta_acc_mean=+0.0111`, CI95 `[-0.0444,+0.0667]`, McNemar `p=1.0`
- 26:- score: `delta_score_mean=-0.0833`（CI 跨 0）
- 结论与决策（摘录）：
- 34:结论：
- 45:结论：
- 关键产物（摘录）：
- 18:结果（`artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`）：
- 39:From `artifacts/agent_webshop_eval30_seed6_hintrelax_v4_budget_probe_table.csv`:
- 58:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_runs.csv`
- 59:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_summary.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [59] REPORT_2026_02_12_WEBSHOP_MEMORY_ACTIONABILITY_V5PARTIAL_SEEDS678.md
- 日期：2026-02-12-
- 标题：# REPORT (2026-02-12): WebShop memory actionability follow-up（seeds678）
- 范围与章节（摘录）：
- 6:## Goal
- 15:## A) `preferUnmet + tokenaliasfix`（paired, old=`v4_bmin0bmax2` -> new=`preferUnmet_tokenaliasfix`）
- 28:## B) 新 memory bank（v5partial396）构建
- 41:## C) `v4(113) -> v5(396)`（paired, seeds678）
- 关键指标（摘录）：
- 19:- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- 20:- score: `delta_score_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`
- 21:- help-hurt: `help_minus_hurt_total=0`
- 22:- calls: `new_minus_old_delta_calls_per_q_mean=+0.0222`
- 45:- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000,+0.0000]`, McNemar `p=1.0`
- 46:- score: `delta_score_mean=+0.0074`, CI95 `[+0.0000,+0.0222]`
- 结论与决策（摘录）：
- 24:结论：这条机制修复线没有形成新 Pareto 点（质量不变，调用略增），不应替换默认点。
- 52:结论：v5 在 seeds678 上形成了更省调用的 cost-side 改进点（质量持平、score 微正向）。
- 56:## Interpretation
- 关键产物（摘录）：
- 36:  - `artifacts/exp_lib_webshop_skill_slot_v5_trainmix_score5_partial_overlap1_nonav_nobuy.json`
- 69:- 新 bank：`artifacts/exp_lib_webshop_skill_slot_v6_trainmix_score5_partial_overlap1_nonav_nobuy_actionslot.json`（416 条）
- 98:- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_acc.json`
- 99:- `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_preferUnmet_tokenaliasfix_pairwise_score.json`
- 备注：建议结合原文件查看完整命令和参数。

## [60] REPORT_2026_02_12_WEBSHOP_ROUTE_RISK_GATE_SEEDS678.md
- 日期：2026-02-12-
- 标题：# REPORT (2026-02-12): WebShop route-level risk gate（seeds678）
- 范围与章节（摘录）：
- 6:## Goal
- 14:## Config Delta
- 23:## Results
- 39:## Interpretation
- 关键指标（摘录）：
- 27:- acc: `delta_acc_mean=+0.0000`, CI95 `[+0.0000, +0.0000]`, McNemar `p=1.0`
- 28:- help-hurt: `help_minus_hurt_total=0`
- 29:- score: `delta_score_mean=-0.0741`, CI95 `[-0.2222, +0.0000]`
- 30:- calls: `new_minus_old_delta_calls_per_q_mean=+0.1556`（新配置更贵）
- 32:- accepted second steps: `new_minus_old_policy_accepted_second_steps_total=-3`
- 35:- seed6: `Δacc=+0.0333`, `Δscore=+0.2222`, `Δcalls/q=-1.1667`
- 结论与决策（摘录）：
- 39:## Interpretation
- 49:- 这条线结论是负结果：仅靠 route-level risk gate 细化不足以改善 WebShop 的 quality+cost。
- 关键产物（摘录）：
- 54:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_runs.csv`
- 56:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.json`
- 57:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_summary.csv`
- 59:  - `artifacts/agent_webshop_eval30_seeds678_hintrelax_v4_bmin0bmax2_vs_routeRiskOnly_m002_noprogress_pairwise_acc.json`
- 备注：建议结合原文件查看完整命令和参数。

## [61] REPORT_2026_02_12_WEBSHOP_TRUSTV3_AND_STEPCREDIT_FOLLOWUP.md
- 日期：2026-02-12-
- 标题：# REPORT (2026-02-12): WebShop trustv3 completion + step-credit trust follow-up
- 范围与章节（摘录）：
- 6:## 1) Trustv3（episode-level credit）补全 seeds678
- 10:### 1.1 补齐 run
- 17:### 1.2 seeds678 paired 结论（n=90）
- 30:## 2) 新算法尝试：step-credit trust（step-level credit assignment）
- 关键指标（摘录）：
- 21:  - `delta_acc_mean=0.0000`（CI95 `[0,0]`, McNemar `p=1.0`）
- 22:  - `delta_score_mean=0.0000`（CI95 `[0,0]`）
- 24:  - `new_minus_old_delta_calls_per_q_mean=0.0000`
- 62:- seed0: `Δacc=-0.0333`, `Δscore=-0.1333`, `Δcalls=-0.3333`
- 63:- seed1: `Δacc=-0.0333`, `Δscore=-0.0889`, `Δcalls=-0.0333`
- 87:- `Δacc`: `0.0333 -> 0.0333`（不变）
- 结论与决策（摘录）：
- 17:### 1.2 seeds678 paired 结论（n=90）
- 26:结论：`trustv3` 在这组配置上与 non-trust 完全等价（逐 seed 指标一致），不构成增益点。
- 101:结论：step-credit trust 已经“可执行且改变行为”，但当前点位未超过 non-trust，属于 no-go（当前版本）。
- 关键产物（摘录）：
- 13:  - `artifacts/_tmp_webshop_test_eval30_seed7_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_trustv3a12m0_currcode_det.json`
- 14:  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_currcode_det.json`（non-trust，对齐 paired）
- 15:  - `artifacts/_tmp_webshop_test_eval30_seed8_rulev1_plus_skillslotv5partial_overlap1_score5_scoreprior_replace_guard_hintrelax_goalov_bmin0_bmax2_actionabilityrerank_trustv3a12m0_currcode_det.json`
- 19:- 主表：`artifacts/agent_webshop_eval30_seeds678_v5_actionabilityrerank_vs_trustv3_main_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [62] REPORT_2026_02_19_SCIENCEWORLD_MEMORY_EVIDENCE_DELTA_RETIREMENT.md
- 日期：2026-02-19-
- 标题：# REPORT (2026-02-19): ScienceWorld memory evidence — delta-based attribution + retirement probe
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Code Change (general)
- 23:## Evidence Recompute
- 29:### Adaptive-only (`signal_mode=delta`, `policy_score-base_score`)
- 关键指标（摘录）：
- 64:- `delta_acc_mean=0.0000`
- 65:- `delta_score_mean=0.0000`
- 67:- `new_minus_old_delta_calls_per_q_mean=-0.1000`
- 95:  - `delta_acc_mean=-0.0100`
- 97:  - `delta_score_mean=-2.0000`
- 98:  - `new_minus_old_delta_calls_per_q_mean=-0.0500`
- 结论与决策（摘录）：
- 70:## Interpretation
- 125:## Final Interpretation
- 127:- 本轮给出的稳结论是两条：
- 关键产物（摘录）：
- 26:- `artifacts/_tmp_scienceworld_test_eval100_seed{0,1,2}_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_qwen3_8b.json`
- 27:- `artifacts/_tmp_scienceworld_test_eval100_seed{0,1,2}_ruleerr_scoreprior_preferr_exstuck_m0_loose_qwen3_8b.json`
- 32:  - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.csv`
- 33:  - `artifacts/agent_scienceworld_eval100_seeds012_adaptiveb14_memory_evidence_scoredelta.json`
- 备注：建议结合原文件查看完整命令和参数。

## [63] REPORT_2026_02_19_SCIENCEWORLD_RISKGATE_MARGIN_SWEEP_EVAL30.md
- 日期：2026-02-19-
- 标题：# REPORT (2026-02-19): ScienceWorld `eval30` seeds012 — `route_only_on_risk` margin sweep (`c0/c2/c4`)
- 范围与章节（摘录）：
- 7:## Goal
- 18:## New Runs
- 27:## Paired Outputs (vs `adaptiveb14`, pooled seeds012)
- 35:## Main Results
- 关键指标（摘录）：
- 40:  - `delta_acc_mean=0.0000`
- 41:  - `delta_score_mean=0.0000` (CI95 `[0.0000, 0.0000]`)
- 45:  - `delta_acc_mean=0.0000`
- 46:  - `delta_score_mean=+0.1111` (CI95 `[0.0000, +0.3333]`)
- 48:  - `catastrophe_new_total=0`
- 50:  - `delta_acc_mean=0.0000`
- 结论与决策（摘录）：
- 55:## Interpretation
- 关键产物（摘录）：
- 20:- `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- 21:- `artifacts/_tmp_scienceworld_test_eval30_seed1_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- 22:- `artifacts/_tmp_scienceworld_test_eval30_seed2_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec0_qwen3_8b.json`
- 23:- `artifacts/_tmp_scienceworld_test_eval30_seed0_ruleerr_scoreprior_preferr_exstuck_m0_loose_adaptiveb14_fitseed0_riskgatec4_qwen3_8b.json`
- 备注：建议结合原文件查看完整命令和参数。

## [64] REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md
- 日期：2026-02-20-
- 标题：# REPORT (2026-02-20): ScienceWorld risk-score routing follow-up (`eval30 seeds012` + `eval100 seed0`)
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Code Changes (general)
- 30:## Main Experiments
- 32:### A) `riskscorev1` (`eval30 seeds012`) vs `adaptiveb14`
- 关键指标（摘录）：
- 42:- `delta_acc_mean=0.0000`
- 44:- `delta_score_mean=+0.1667`（CI95 `[0.0000, +0.4444]`）
- 56:- `delta_acc_mean=-0.0100`，`help_minus_hurt_total=-1`
- 57:- `delta_score_mean=-0.9500`（CI95 `[-6.0, +3.1]`)
- 61:- 单个 hurt episode（row56）从 `+100` 掉到 `-100`（`delta_score=-200`），足以吞掉中性样本上的平均小幅正向。
- 70:- 结果：`delta_score_mean=-3.5333`，`catastrophe_new_total=1`
- 结论与决策（摘录）：
- 47:结论：仅弱正向，且 calls 上升。
- 63:结论：`eval30` 的弱正向未能稳健迁移到 `eval100`。
- 71:- 结论：明显变差。
- 关键产物（摘录）：
- 37:- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_main_table.csv`
- 38:- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_pairwise_acc.json`
- 39:- `artifacts/agent_scienceworld_eval30_seeds012_adaptiveb14_vs_riskscorev1_pairwise_score.json`
- 52:- `artifacts/agent_scienceworld_eval100_seed0_adaptiveb14_vs_riskscorev1_main_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [65] REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md
- 日期：2026-02-21-
- 标题：# REPORT (2026-02-21): WebShop `hg0 eval100` 扩展到 `seeds012`（`v4_autoretirev2`）
- 范围与章节（摘录）：
- 6:## 1. Setup
- 22:## 2. New Artifacts
- 50:## 3. Main Results
- 89:## 4. Takeaway
- 关键指标（摘录）：
- 55:  - `delta_acc=+0.0100`
- 56:  - `help-hurt=+1`（`1/0`）
- 57:  - `delta_score=+0.3842`
- 58:  - `delta_calls/q=-0.6900`
- 61:  - `delta_acc=+0.0100`
- 62:  - `help-hurt=+1`（`1/0`）
- 结论与决策（摘录）：
- 89:## 4. Takeaway
- 关键产物（摘录）：
- 14:- rule: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- 15:- exemplar: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
- 25:- `artifacts/agent_webshop_hg0_eval100_seed0_slotact_v4_autoretirev2_currcode_det.json`
- 26:- `artifacts/agent_webshop_hg0_eval100_seed1_slotact_v4_autoretirev2_currcode_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [66] REPORT_2026_02_21_WEBSHOP_HG0_EVAL30_SEEDS345_HELDOUT.md
- 日期：2026-02-21-
- 标题：# REPORT: WebShop hg0 eval30 Held-out (seeds345) — v4_autoretirev2 vs notrust
- 范围与章节（摘录）：
- 5:## Setup
- 16:## Per-seed Results
- 30:## Pooled (seeds345, n=90)
- 42:## Interpretation
- 关键指标（摘录）：
- 18:  - `delta_acc=0.0000`, `help-hurt=0` (0/0)
- 19:  - `delta_score=+0.6719`
- 20:  - `delta_calls/q=-1.7000`
- 22:  - `delta_acc=0.0000`, `help-hurt=0` (0/0)
- 23:  - `delta_score=+1.2298`
- 24:  - `delta_calls/q=-2.2333`
- 结论与决策（摘录）：
- 42:## Interpretation
- 关键产物（摘录）：
- 13:- Rule bank: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- 14:- Exemplar bank: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
- 17:- seed3: `artifacts/agent_webshop_hg0_eval30_seed3_notrust_vs_v4autoretirev2_source_table.csv`
- 21:- seed4: `artifacts/agent_webshop_hg0_eval30_seed4_notrust_vs_v4autoretirev2_source_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [67] REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md
- 日期：2026-02-22-
- 标题：# REPORT: Agent Mainline Cross-Benchmark Claims (WebShop + ScienceWorld)
- 范围与章节（摘录）：
- 5:## What was added
- 12:## Inputs (source-of-truth)
- 21:## Cross-benchmark paired claims
- 36:## ScienceWorld operating points (absolute vs baseline)
- 关键指标（摘录）：
- 25:- `delta_acc=+0.0144` (CI95 `[+0.0067,+0.0233]`)
- 26:- `help-hurt=+13` (14/1), McNemar `p=0.0009765625`
- 27:- `delta_score=+0.2525` (CI95 `[+0.1194,+0.3893]`)
- 28:- `delta_calls/q=-0.5500` (CI95 `[-0.8178,-0.2900]`)
- 31:- `delta_acc=+0.0017` (CI95 `[0.0000,+0.0050]`)
- 32:- `help-hurt=+1` (1/0), McNemar `p=1.0`
- 结论与决策（摘录）：
- 41:## Interpretation
- 关键产物（摘录）：
- 8:  - `artifacts/agent_mainline_claims_pairwise_table.csv`
- 9:  - `artifacts/agent_mainline_claims_summary.json`
- 10:  - `artifacts/agent_mainline_claims_summary.md`
- 14:  - `artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [68] REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md
- 日期：2026-02-22-
- 标题：# REPORT (2026-02-22): ScienceWorld 8B `eval100` held-out `seeds345` + pooled `seeds012345`
- 范围与章节（摘录）：
- 7:## Goal
- 11:## Protocol (fixed)
- 26:## Main Results
- 28:### A) Held-out `seeds345` (n=300)
- 关键指标（摘录）：
- 31:- `scoreprior_m0`: `score_delta_mean=+0.4400`, `score_gap_close_mean=0.0207`, `delta_calls/q=+2.2767`
- 32:- `adaptiveb14`: `score_delta_mean=+1.5433`, `score_gap_close_mean=0.4340`, `delta_calls/q=+1.5133`
- 35:- `delta_acc=0.0000` (CI95 `[0.0000,0.0000]`), `help-hurt=0` (0/0), McNemar `p=1.0`
- 36:- `delta_score=+1.1033` (CI95 `[-0.5067,+2.9167]`)
- 37:- catastrophic episodes: `rescued=4`, `new=1`
- 38:- `delta_calls/q=-0.7633`
- 结论与决策（摘录）：
- 9:把此前 `seeds012` 的 ScienceWorld 自适应预算结论扩展到 held-out `seeds345`，并给出 pooled `seeds012345` 的统一口径（absolute + paired + risk）。
- 52:## Interpretation
- 56:- 结论仍成立：ScienceWorld 主收益在 score-risk 与 cost，而不是显著 end success 抬升。
- 关键产物（摘录）：
- 19:  - `artifacts/exp_lib_alfworld_rules_v1.json`
- 20:  - `artifacts/exp_lib_alfworld_error_v1.json`
- 30:From `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_main_table.csv`:
- 34:From paired snapshot `artifacts/agent_scienceworld_qwen3_8b_eval100_seeds345_scoreprior_vs_adaptive_pairwise_snapshot.csv`:
- 备注：建议结合原文件查看完整命令和参数。

## [69] REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md
- 日期：2026-02-22-
- 标题：# REPORT: WebShop hg0 eval100 Held-out (seeds345) — v4_autoretirev2 vs notrust
- 范围与章节（摘录）：
- 5:## Setup
- 16:## Per-seed
- 27:## Pooled (seeds345, n=300)
- 39:## Extended pooled (seeds012345678, n=900)
- 关键指标（摘录）：
- 18:  - `delta_acc=+0.0100`, `help-hurt=+1` (1/0)
- 19:  - `delta_score=+0.1953`, `delta_calls/q=-0.7000`
- 21:  - `delta_acc=+0.0200`, `help-hurt=+2` (2/0)
- 22:  - `delta_score=+0.6367`, `delta_calls/q=-1.0000`
- 24:  - `delta_acc=0.0000`, `help-hurt=0` (1/1)
- 25:  - `delta_score=+0.0309`, `delta_calls/q=-0.9300`
- 结论与决策（摘录）：
- 51:## Interpretation
- 关键产物（摘录）：
- 13:- Rule bank: `artifacts/exp_lib_webshop_rules_v1_general_agentretire_eval100seeds678_v1.json`
- 14:- Exemplar bank: `artifacts/exp_lib_webshop_skill_slot_v7bretirev4_hg0eval100seeds678_autoretire_v2_seed8loop.json`
- 17:- seed3: `artifacts/agent_webshop_hg0_eval100_seed3_notrust_vs_v4autoretirev2_source_table.csv`
- 20:- seed4: `artifacts/agent_webshop_hg0_eval100_seed4_notrust_vs_v4autoretirev2_source_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [70] REPORT_2026_02_23_AGENT_GENERAL_RISK_ADAPTIVE_ACCEPT_MARGIN.md
- 日期：2026-02-23-
- 标题：# REPORT (2026-02-23): General Risk-Adaptive Accept Margin (training-free) + WebShop sanity
- 范围与章节（摘录）：
- 6:## Goal
- 10:## 1) Code Changes (general, cross-agent)
- 34:## 2) Evaluator Integration
- 44:## 3) Sanity Run (WebShop, seed3 eval30, same goals)
- 关键指标（摘录）：
- 57:- `delta_acc=0.0000`
- 58:- `help-hurt=0`（0/0）
- 59:- `delta_score=0.0000`
- 60:- `delta_calls/q=0.0000`
- 结论与决策（摘录）：
- 62:结论：在该切片与该配置下，risk-adaptive margin 没有产生可观测影响（等价）。
- 70:## 5) Interpretation
- 关键产物（摘录）：
- 51:- `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_fixedctrl_currcode_det.json`
- 52:- `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_autoretirev2_riskmarginv1_currcode_det.json`
- 54:  - `artifacts/agent_webshop_hg0_eval30_seed3_v4autoretirev2_fixedctrl_vs_riskmarginv1_source_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

## [71] REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md
- 日期：2026-02-24-
- 标题：# REPORT (2026-02-24): WebShop skill-slot intrinsic-gain guard (general, training-free)
- 范围与章节（摘录）：
- 6:## Goal
- 13:## 1) 先做机制复核（为何此前 gain-risk 没信号）
- 31:## 2) 新增方法：Intrinsic-Gain Acceptance Guard
- 33:### Code changes
- 关键指标（摘录）：
- 20:结果：两者 aggregate 完全一致（`delta_acc/score/calls=0`）。
- 69:- `delta_acc=0.0000`
- 70:- `delta_score=+2.2222`
- 71:- `delta_calls/q=-0.3333`
- 89:- `delta_acc=0.0000`
- 90:- `delta_score=+0.2222`
- 结论与决策（摘录）：
- 97:## 4) Interpretation
- 关键产物（摘录）：
- 16:- `fixed replay`: `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_currcode_det.json`
- 17:- `risk`: `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_risk_currcode_det.json`
- 18:- paired table: `artifacts/agent_webshop_hg0_eval3_seed3_gainriskprobe_fixedreplay_vs_risk_source_table.csv`
- 24:  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_gainriskprobe_fixed_replay_logtraces_currcode_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [72] REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md
- 日期：2026-02-24-
- 标题：# REPORT (2026-02-24): WebShop hint-discount ranking probe (general)
- 范围与章节（摘录）：
- 6:## Goal
- 12:## Code
- 21:## Quick results
- 23:### Eval3 (seed3, intrinsic guard on)
- 关键指标（摘录）：
- 33:- `delta_acc=0.0000`
- 34:- `delta_score=0.0000`
- 35:- `delta_calls/q=-1.0000`
- 47:- `delta_acc=-0.0333`（hurt=1）
- 48:- `delta_score=-0.0123`（近似持平）
- 49:- `delta_calls/q=-0.2000`
- 结论与决策（摘录）：
- 55:## Conclusion
- 关键产物（摘录）：
- 26:  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_hintdiscount0_intrinsicguard_currcode_det.json`
- 28:  - `artifacts/agent_webshop_hg0_eval3_seed3_slotact_v4_hintdiscount1_intrinsicguard_currcode_det.json`
- 30:  - `artifacts/agent_webshop_hg0_eval3_seed3_hintdiscount_d0_vs_d1_source_table.csv`
- 40:  - `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [73] REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md
- 日期：2026-02-24-
- 标题：# REPORT (2026-02-24): WebShop intrinsic-gain guard held-out check (eval30, seeds345)
- 范围与章节（摘录）：
- 6:## Goal
- 14:## Runs
- 33:## Results
- 35:### Seed-wise
- 关键指标（摘录）：
- 38:  - `delta_acc=0.0000`
- 39:  - `delta_score=+0.2222`
- 40:  - `delta_calls/q=-0.3000`
- 42:  - `delta_acc=0.0000`
- 43:  - `delta_score=0.0000`
- 44:  - `delta_calls/q=0.0000`
- 结论与决策（摘录）：
- 66:## Conclusion
- 关键产物（摘录）：
- 18:  - off: `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_off_currcode_det.json`
- 19:  - on:  `artifacts/agent_webshop_hg0_eval30_seed3_slotact_v4_intrinsicguard_on_currcode_det.json`
- 20:  - paired: `artifacts/agent_webshop_hg0_eval30_seed3_intrinsicguard_off_vs_on_source_table.csv`
- 22:  - off: `artifacts/agent_webshop_hg0_eval30_seed4_slotact_v4_intrinsicguard_off_currcode_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [74] REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V2.md
- 日期：2026-02-24-
- 标题：# REPORT (2026-02-24): WebShop choose_option skill-contract v2 (general)
- 范围与章节（摘录）：
- 6:## Goal
- 12:## Diagnosis
- 21:## Method (general)
- 33:## Results
- 关键指标（摘录）：
- 39:- `delta_acc=-1.0`, `delta_score=-2.0`, `delta_calls=+1.0`
- 43:- `delta_acc=0.0`, `delta_score=0.0`, `delta_calls=0.0`
- 54:- `delta_acc=+0.1000`（help-hurt `+1`）
- 55:- `delta_score=+0.2000`
- 56:- `delta_calls/q=-0.1000`
- 65:- `delta_acc=+0.0333`（help-hurt `+1`）
- 结论与决策（摘录）：
- 45:结论：目标误替换被成功阻断（accepted_second 从 1 降到 0）。
- 88:## Interpretation
- 关键产物（摘录）：
- 19:- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`
- 38:- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_logtraces_currcode_det.json`
- 42:- `artifacts/_tmp_webshop_goal208_v7b_intrinsicguard_skillcontract_v2_currcode_det.json`
- 49:- old: `artifacts/agent_webshop_hg0_eval10_seed4_slotact_v4_intrinsicguard_on_v7b_currcode_det.json`
- 备注：建议结合原文件查看完整命令和参数。

## [75] REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md
- 日期：2026-02-24-
- 标题：# REPORT (2026-02-24): WebShop choose_option skill-contract v3 (paired seeds345)
- 范围与章节（摘录）：
- 6:## Goal
- 13:## Method (v3)
- 24:## Repro Note
- 29:## Results
- 关键指标（摘录）：
- 34:- old -> v2: `delta_acc=-0.0333`, `help-hurt=-1`, `delta_score=-0.1528`, `delta_calls/q=-0.1667`
- 35:- old -> v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0417`, `delta_calls/q=-0.1000`
- 40:- old -> v2: `delta_acc=+0.0333`, `help-hurt=+1`, `delta_score=+0.0852`, `delta_calls/q=-0.2000`
- 41:- old -> v3: `delta_acc=+0.0333`, `help-hurt=+1`, `delta_score=+0.1222`, `delta_calls/q=-0.1667`
- 46:- old -> v2: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`
- 47:- old -> v3: `delta_acc=0.0000`, `help-hurt=0`, `delta_score=-0.0893`, `delta_calls/q=-0.0667`
- 结论与决策（摘录）：
- 62:## Conclusion
- 关键产物（摘录）：
- 33:- table: `artifacts/agent_webshop_hg0_eval30_seed3_v7b_old_vs_skillcontractv2v3_source_table.csv`
- 39:- table: `artifacts/agent_webshop_hg0_eval30_seed4_v7b_old_vs_skillcontractv2v3_source_table.csv`
- 45:- table: `artifacts/agent_webshop_hg0_eval30_seed5_v7b_old_vs_skillcontractv2v3_source_table.csv`
- 51:- old vs v3: `artifacts/agent_webshop_hg0_eval30_seeds345_v7b_old_vs_skillcontractv3_source_table.csv`
- 备注：建议结合原文件查看完整命令和参数。

---

## E. 当前总判断与落地建议（最终版）

### E1. 哪些结论可以“对外讲”

1. WebShop：治理线在大样本（n=900）上已达统计稳健。
2. ScienceWorld：adaptive 路由在 score/cost 上形成稳定 Pareto。
3. GSM8K：mixed-v7 系列已证明 mixed memory 有显著增益可能，并有平衡点。

### E2. 哪些结论暂时不能“对外强讲”

1. ALFWorld memory 增益：当前 success 端证据不足。
2. ScienceWorld risk-score 分支：未形成稳健迁移。
3. WebShop hint-discount 全开：存在准确率回撤风险。

### E3. 默认配置（2026-02-24 口径）

- WebShop：`v4_autoretirev2`（可叠加 `skill-contract v3`）
- ScienceWorld：`adaptiveb14`
- GSM8K：
- accuracy-first：`mixed-v7 thr=-0.15`
- balanced-default：`mixed-v7 thr=-0.18`
- QA/OOD：`p35 gate + choose-by-confidence` + 数据集条件化 bank routing

### E4. 下一步最值钱工作（按优先级）

1. WebShop：把 intrinsic 信息前移到候选排序/路由，而不只做 acceptance 守门。
2. ScienceWorld：在保持 adaptive 框架下，集中做“score->success 转化”能力。
3. GSM8K：在 `thr=-0.18` 附近做更细粒度成本-收益曲线，探索更优平衡点。
4. 全局：统一导出一份 paper-ready 主表（acc/score/calls/help-hurt/CI/McNemar）并固定版本号。

### E5. 文档关系（你可以这样用）

- 快速汇报：看 `EXPERIMENT_TECHNICAL_REPORT_READABLE.md`
- 正式技术审阅：看本文件（约2000行）
- 原始证据审计：看 `EXPERIMENT_TECHNICAL_REPORT.md`（全量档案）
