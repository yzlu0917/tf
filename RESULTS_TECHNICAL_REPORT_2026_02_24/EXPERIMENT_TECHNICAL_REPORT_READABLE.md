# 训练无关记忆治理：可读版技术报告（精简但完整）

- 项目目录：`/cephfs/luyanzhen/research`
- 报告日期：2026-02-24
- 报告定位：保留核心实验链和关键证据，控制篇幅，保证可读性与可追溯性

---

## 1. 一页结论

本项目的核心问题不是“检索不够强”，而是“记忆误用（misapplication）导致 hurt”。

截至 2026-02-24，最可靠结论有三条：

1. WebShop 主线已形成强证据（大样本）：
- `notrust -> v4_autoretirev2`（`n=900`）
- `delta_acc=+0.0144`（CI95 `[+0.0067,+0.0233]`）
- `help-hurt=+13`（14/1），McNemar `p=0.0009765625`
- `delta_score=+0.2525`（CI95 `[+0.1194,+0.3893]`）
- `delta_calls/q=-0.5500`（CI95 `[-0.8178,-0.2900]`）

2. ScienceWorld 主线是“分数/风险/成本改进”，不是明显 acc 抬升：
- `scoreprior_m0 -> adaptiveb14`（`n=600`）
- `delta_acc=+0.0017`（CI95 `[0.0000,+0.0050]`）
- `delta_score=+1.0633`（CI95 `[+0.0216,+2.2583]`）
- `delta_calls/q=-0.9117`

3. GSM8K agent 线已经跨过“无增益”门槛，且有可调前沿：
- accuracy-first（`thr=-0.15`）对 rule-only：paired `delta_acc=+0.0600`, `p=7.63e-06`
- balanced（`thr=-0.18`）对 rule-only：paired `delta_acc=+0.0400`, `p=4.88e-04`
- balanced 点相对 accuracy-first 减少额外调用约 `41.7%`

一句话概括：
- 主线收益来自 **training-free 路由 + 接受 + 治理**，不是“多跑一次”或“盲目加检索”。

---

## 2. 项目问题定义与方法框架

## 2.1 目标

在不训练模型参数的前提下，让记忆库变成可控策略模块：
- 提升质量（或至少不降）
- 控制成本（calls）
- 降低 hurt

## 2.2 关键瓶颈

在多次实验中稳定出现：
- 检索 score 高，不代表该 memory 对当前样本有帮助
- 二次注入会放大局部错误
- 没有 acceptance 回退时，hurt 累积明显

## 2.3 治理栈（最终落地）

1. Memory 层：schema 化与证据治理
- WHEN/NOT/DO 结构化经验
- evidence-based retirement / merge / modify

2. Routing 层：何时调用 memory
- baseline uncertainty/confidence gate
- budget 控制（fixed/adaptive）

3. Acceptance 层：是否采用 second-pass
- choose-by-confidence
- action-level contract
- intrinsic gain guard

4. Evaluation 层：防伪提升
- strict paired
- compute-matched retry
- multi-seed + pooled
- CI / McNemar / oracle-gap

---

## 3. 时间线（关键里程碑）

## 3.1 阶段A：QA 线方法定型（1/30 - 2/06）

### 关键判断

- 早期 GSM8K 小切片从 `0.56 -> 0.60` 证明链路可跑
- 同时确认“污染经验会反噬”

### 三数据集主结果（p35 gate）

| Dataset | Baseline | Retry(no memory) | 主线最优点 | calls/q |
| --- | ---: | ---: | ---: | ---: |
| SVAMP | `0.740±0.011` | `0.740±0.011` | Dual chooseconf `0.815±0.004` | `1.70` |
| ASDiv | `0.775±0.041` | `0.775±0.041` | Cascade(ex→rule) `0.852±0.038` | `1.518` |
| MultiArith | `0.878±0.031` | `0.880±0.005` | Rule chooseconf `0.891±0.013` | `1.35` |

解释：
- retry 与 baseline 近乎重合，说明“多预算本身”不是主要增益来源
- choose-by-confidence 能显著降低误注入伤害
- bank 类型要按数据集路由（SVAMP 偏 rule，ASDiv 偏 exemplar，MultiArith 偏 rule）

### clean protocol 固化

2/06 之后采用：
- fit→holdout 与 strict fit→test
- help/hurt 分解 + confidence AUC
- first-token gate 等负对照

主线结论在严格协议下保持成立。

## 3.2 阶段B：Agent bridge 与 GSM8K 突破（2/07 - 2/09）

### 先导阶段

- `agent_memory.py` + `eval_math_agent_conf_gate.py` 完成 step-level 闭环
- mixed v4/v5/v6 主要作用是“降调用/控 hurt”，acc 提升有限

### 突破点：GSM8K mixed-v7

- mixed-v7（`thr=-0.15`）对 rule-only（`n=300`）
- paired `delta_acc=+0.0600`
- `help-hurt=+18`
- McNemar `p=7.63e-06`

### 平衡点：mixed-v7t018

- paired `delta_acc=+0.0400`
- `help-hurt=+12`，`hurt_total=0`
- McNemar `p=4.88e-04`
- 相比 `thr=-0.15`，额外调用下降 `41.7%`

这一步把“单点突破”变成“可调的准确率-成本前沿”。

## 3.3 阶段C：主流 benchmark 收口（2/09 - 2/24）

### WebShop

关键演化：
- 早期：forced routing 增成本不增益
- 中期：`v4_nobuy` 把 quality-first 点显著抬升
- 后期：`v4_autoretirev2` 在 held-out 与大样本稳定

`v4_nobuy`（`eval100 seeds012`）对 baseline：
- `baseline_acc=0.1767 -> policy_acc=0.2233`
- `Δacc=+0.0467`
- `Δscore=+0.4300`
- `Help−Hurt=+14`
- `Δcalls/q=-0.1100`

对 `bigram-only` 的 paired（`n=300`）：
- `delta_acc=+0.0267`
- `help-hurt=+8`
- McNemar `p=0.0215`

`v4_autoretirev2` 大样本结论见第1节（`n=900`）。

### ScienceWorld

`scoreprior_m0 -> adaptiveb14`：
- held-out `seeds345` 与已知 `seeds012` 同方向
- pooled `seeds012345` (`n=600`)：
  - `delta_acc=+0.0017`
  - `delta_score=+1.0633`（CI95 转正）
  - `delta_calls/q=-0.9117`

结论：adaptive 预算是更优 Pareto 点，收益集中在 score-risk/cost。

### ALFWorld

- 工程和评测链路已打通
- 多轮结果仍表现为 success 基本不变、调用增加
- `schema_filter_mode=loose` 有助于在不降 success 下压额外调用

结论：目前保留赛道，不作为主效果叙事核心。

---

## 4. 最近一周（2/19-2/24）重要增量

## 4.1 跨基准收口（2/22）

`build_agent_mainline_claims.py` 形成统一 paired 口径：
- WebShop：统计显著，质量升、调用降、hurt 受控
- ScienceWorld：score 与成本 Pareto 改善

## 4.2 ScienceWorld risk-score 路由 follow-up（负结果，2/20）

- `eval30 seeds012` 出现弱正向，但 calls 上升
- `eval100 seed0` 出现 `delta_acc=-0.0100`, `delta_score=-0.9500`
- 存在单个 catastrophic hurt（`+100 -> -100`）

决策：risk-score 分支不升主线。

## 4.3 WebShop intrinsic gain guard（2/24）

机制：把 `score_gain` 拆成“动作本体 intrinsic_gain”与 hint 奖励，防止伪增益接受。

结果：
- seed3 可拦截典型错案（goal 144）
- `eval30 seeds345` pooled：
  - `delta_acc=0.0000`
  - `delta_score=+0.0741`
  - `delta_calls/q=-0.1000`

结论：机制正确，但当前新增益偏弱（主要是 score/cost）。

## 4.4 WebShop choose_option contract v3（2/24）

目标：修复 v2 的过度拦截，同时保留正向点。

`eval30 seeds345` pooled (`n=90`)：
- `delta_acc=+0.0111`
- `help-hurt=+1`（1/0）
- `delta_score=-0.0029`（近持平）
- `delta_calls/q=-0.1111`

结论：v3 比 v2 更稳，属于可保留的 step-level 治理升级。

## 4.5 WebShop hint-discount ranking（2/24）

- `discount=1.0` 在 seed3 `eval30`：`delta_acc=-0.0333`（hurt=1）
- 虽有 calls 改善，但损伤质量

决策：不能全量开启，后续只考虑温和区间和风险条件触发。

---

## 5. 负结果与边界（必须记住）

1. 更激进的 routing 并不天然更好。
- 典型表现：calls 上升，质量不涨甚至掉点。

2. 预算化不是万能解。
- ScienceWorld 上固定预算会漏救援，adaptive 才是更稳点。

3. 纯 trust / step-credit 路线在当前版本不稳。
- 行为能改变，但难稳定转化为质量收益。

4. 排序去 hint 过强会伤质量。
- hint-discount 全开是反例。

5. ALFWorld 当前收益不足。
- 不应强行拿来做效果主论点。

---

## 6. 当前推荐配置（落地版）

## 6.1 WebShop（默认主线）

- 主策略：`v4_autoretirev2`
- 可加：`choose_option skill-contract v3`
- 谨慎开关：
  - `intrinsic_gain guard`（可开，偏稳健）
  - `hint_discount`（暂不默认）

## 6.2 ScienceWorld（默认主线）

- `adaptiveb14` 作为默认 operating point
- 不升：risk-score routing 系列

## 6.3 GSM8K agent

- accuracy-first：`mixed-v7, thr=-0.15`
- balanced-default：`mixed-v7, thr=-0.18`

## 6.4 QA/OOD

- 默认：`p35 gate + choose-by-confidence`
- 数据集路由：SVAMP(rule)、ASDiv(exemplar)、MultiArith(rule)

---

## 7. 文档与证据索引（精选）

## 7.1 核心汇总

- `README.md`
- `PROGRESS.md`
- `REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md`

## 7.2 QA 主线

- `REPORT_2026_02_05_MULTI_DATASET_SUMMARY.md`
- `REPORT_2026_02_06_CLEAN_PROTOCOL_PARTITION_FIG2.md`

## 7.3 Agent 数学线

- `REPORT_2026_02_08_AGENT_BENCH_GSM8K_MIXEDV7_BREAKTHROUGH.md`
- `REPORT_2026_02_09_AGENT_BENCH_GSM8K_MIXEDV7_BALANCED_THR018.md`

## 7.4 WebShop / ScienceWorld 关键证据

- `REPORT_2026_02_11_WEBSHOP_HINT_RELAX_GOALOV_V4NOBUY_EVAL100.md`
- `REPORT_2026_02_21_WEBSHOP_HG0_EVAL100_SEEDS012_V4AUTORETIREV2.md`
- `REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md`
- `REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md`

## 7.5 最近增量与负结果

- `REPORT_2026_02_20_SCIENCEWORLD_RISK_SCORE_FOLLOWUP.md`
- `REPORT_2026_02_24_AGENT_WEBSHOP_INTRINSIC_GAIN_GUARD.md`
- `REPORT_2026_02_24_WEBSHOP_INTRINSIC_GUARD_EVAL30_SEEDS345.md`
- `REPORT_2026_02_24_WEBSHOP_SKILL_CONTRACT_OPTION_V3.md`
- `REPORT_2026_02_24_WEBSHOP_HINT_DISCOUNT_RANKING_PROBE.md`

---

## 8. 附：和“全量版”的关系

- 本文件是“主阅读版”（可读、可汇报、可决策）。
- 全量归档版仍在：
  - `RESULTS_TECHNICAL_REPORT_2026_02_24/EXPERIMENT_TECHNICAL_REPORT.md`
- 使用建议：
  - 日常沟通看本文件。
  - 需要审计细节时再跳转全量版。

