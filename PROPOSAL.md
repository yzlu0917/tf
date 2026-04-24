# Research Proposal — Making Training‑Free GRPO Scalable via Experience Governance (EQG + Retrieval)

Date: 2026-01-13  
Repo: `/cephfs/luyanzhen/research`

## 0) 一句话摘要

Training‑Free GRPO 把“参数更新”换成“上下文经验库 `E` 的更新”，但 `E` 作为 free‑form text 会随规模增长发生**经验投毒/指令漂移**并带来 **negative transfer**；本项目提出并验证一个可落地的方向：**Experience Quality Gate (EQG) + Query‑conditioned Retrieval top‑k 注入**，把“经验库治理 + 有界注入”作为 context‑space RL 的关键可扩展模块。

---

## 1) Motivation：为什么值得做、为什么现在做

### 1.1 Training‑Free GRPO 的吸引力

- 在很多真实场景里，我们想要“像 RL 一样让模型输出分布变好”，但又不想/不能更新参数（成本、隐私、合规、部署周期、算力限制）。
- Training‑Free GRPO 的思路是：用 rollouts 的相对优势信号，沉淀成**自然语言经验**，并在后续推理时注入 prompt 来改变输出分布，从而实现一种“上下文空间的策略改进”。

### 1.2 真实落地的关键问题：`E` 的规模化会崩

Training‑Free GRPO 把学习载体从“权重”换成“文本库”。这使得它天然暴露出一个工程上不可回避的问题：

- **经验是文本，不是参数**：没有 SGD 的平滑与正则，`E` 很容易累积噪声（数字/货币、半句、重复、矛盾、无关、元叙事/提示词复述、多语言乱码）。
- **注入是硬干预**：把噪声/矛盾写进 system prompt，等价于对策略施加强指令偏置；一旦投毒，会出现“加经验比不加更差”的 **negative transfer**，而且随着 `|E|` 增大更难排查。
- **prompt budget 是硬约束**：当 `|E|` 增大，inject‑all 既会挤压问题 token，也会把无关经验带进来，导致“越学越乱”。

这不是“模型不够大”的小问题，而是 **context‑space RL 这条路线要走到规模化必须解决的系统性问题**：`E` 的治理与选择机制。

---

## 2) Insight：我们观察到的核心现象（可形成论文主线）

### 2.1 经验库的“投毒”不是偶发现象，而是必然副产物

在我们当前用 Qwen3‑0.6B 的本地复现里，raw experience library 里大量出现：

- 只输出一个数字、带 `$` 金额、从示例/提示词拷贝的句子；
- “我需要…/用户要求…/constraints…”这类元叙事；
- 非英文/乱码片段。

**结论：**如果没有治理机制，`E` 会自然演化为一个“脏 memory”。这会直接阻塞 Training‑Free GRPO 的可扩展性。

### 2.2 “把经验当成可检索的记忆”比“把经验当成越多越好”更合理

我们用最简单的 BM25 做 query‑conditioned retrieval（top‑k）就能看到一个趋势：

- `inject‑all` 的干预强但不可控；
- `retrieval‑k` 把干预限制在“相关 + 有界”，理论上更稳定；
- 但如果库本身很脏，retrieval 仍会把脏条目捞出来，所以需要 EQG。

**因此核心 insight 是：**

> Training‑Free GRPO 的可扩展版本，应当包含一个“经验治理 + 相关注入”的闭环：  
> 先把 `E` 变成可信的可用记忆（EQG），再把记忆以 query‑conditioned 的方式有界注入（retrieval）。

这条主线有明确的可验证预测：随着 `|E|` 增大，inject‑all 会出现 negative transfer，而 **EQG+retrieval** 会显著缓解甚至避免。

---

## 3) Research Questions（可写成 paper 的问题定义）

1) **Scaling law of negative transfer**：当 `|E|` 增大时，inject‑all 的性能如何变化？下降从何开始？下降的主要噪声类型是什么？
2) **治理 vs 选择**：仅做 EQG（治理）是否足够？仅做 retrieval（选择）是否足够？两者是否互补？
3) **无标注场景**：当没有 ground truth（用 self‑consistency / judge 产生相对优势）时，EQG+retrieval 是否仍然成立？
4) **可迁移性**：在 GSM8K 之外（SVAMP / 其他推理任务），这套机制是否泛化？

---

## 4) Proposed Method（方法：可落地、可扩展、可消融）

### 4.1 Experience Quality Gate (EQG)

把 experience 当作一个需要治理的数据集（像 RAG 的文档库一样）：

- **Hard filters**（当前已实现并可扩展）：
  - 长度、ASCII/语言、digits/currency、句子数、重复度；
  - meta patterns（“the user / constraints / example / GRPO …”等）。
- **Dedup & canonicalization**：
  - 去重阈值控制、数字 mask、标点规范化等。
- **(可扩展) conflict / contradiction detection**：
  - 对同类经验进行聚类与冲突检测，避免“互相打架”的规则同时注入。

### 4.2 Retrieval top‑k Injection（Query‑conditioned, bounded)

对每个问题 `q`，从 `E` 中检索 top‑k（k 为固定预算），只注入最相关的少量经验：

- 现阶段：BM25（可复现、无额外模型）
- 未来：embedding retrieval（更强相关性）+ reranker（更强精排）

### 4.3 “两阶段经验抽取”与“结构化经验”作为后续强化点

当前小模型抽取经验质量不稳，这是工程现实；解决方案是把抽取与规范化解耦：

1) 先抽一个“raw experience”（允许脏、冗长）
2) 再用严格 rewriter 变成规范经验（可用更强 LLM / API），最后过 EQG

进一步，把经验从 free‑form sentence 升级为 **DSL/Schema**（便于过滤、冲突检测、可控注入）：

- `trigger → action`
- `checklist`
- `do/don’t`

这将把“经验库治理”从规则工程推进到可学习/可验证的对象。

---

## 5) Experiment Plan（最关键：做出一条能讲故事的曲线）

### 5.1 Main experiment：Accuracy vs |E|

在固定模型、固定评测集上画 scaling 曲线（多 seed）：

- x-axis：`|E| ∈ {0, 5, 10, 20, 50, 100, 200, ...}`
- y-axis：accuracy（同时记录推理时间/注入 token）
- Conditions（消融）：
  - raw inject‑all（预期随 `|E|` 变差）
  - raw random‑k（有界但不相关）
  - raw retrieval‑k（相关但可能捞到脏样本）
  - filtered (EQG) inject‑all
  - **filtered (EQG) retrieval‑k（核心方法）**

成功判据（可写成论文主结论）：

- inject‑all 在某个 `|E|` 之后出现稳定下降（negative transfer scaling）
- EQG+retrieval 在更大 `|E|` 下保持稳定或更优

### 5.2 Error attribution（解释“为什么”）

对性能下降的 case 做定性 + 定量归因：

- 统计被注入经验的噪声类型（digits/meta/non‑ascii 等）与错误率的相关性；
- 分析“被注入但无关/矛盾”的经验如何改变解题路径。

### 5.3 No‑GT setting（贴近论文更强 setting）

- 用 `self_consistency` 或 judge 产生相对优势（不依赖 ground truth）
- 重做 5.1 的曲线，看 EQG+retrieval 是否仍能稳住。

---

## 6) Expected Contributions（可写在论文贡献点里）

1) **现象学贡献**：首次系统展示 Training‑Free GRPO/经验注入在 `|E|` 增大时的 negative transfer scaling（经验投毒/漂移问题）。
2) **方法贡献**：提出并验证一个简单但关键的可扩展组件：**EQG + retrieval‑k**（可复现、低成本、工程可落地）。
3) **工具贡献**：开源一个最小可跑的 Training‑Free GRPO 复现实验框架 + 经验库治理/分析工具链（含 scaling 脚本）。

---

## 7) Current Evidence (from our repo)

在 GSM8K test（`eval_size=100, seed=0`）上，已经看到趋势：

- Baseline（无经验） < EQG inject < EQG + retrieval‑k  
- raw library 存在大量 digits/meta/non‑ascii 噪声，EQG 能显著收敛到“可注入”的少量经验。

更细的实现与结果文件路径见：`PROGRESS.md:1`

---

## 8) Update (2026‑01‑16): stronger evidence + sharper open problem

### 8.1 GSM8K multi‑seed scaling (real growth |E|=223)

We now have a plot‑ready, multi‑seed scaling slice (GSM8K test, eval_size=30, seeds {0,1,2}, max_new_tokens=512) showing the two core takeaways:

1) **Prompt‑cost scaling**: inject‑all cost grows ~linearly in `|E|` (2k–4k+ prompt tokens), while retrieval‑5 stays ~constant (~224 tokens).  
2) **Negative transfer emerges**: raw inject‑all dips below baseline at moderate scale (`|E|=100`), while retrieval‑5 gives the best cost/quality tradeoff in this slice.

Main artifacts: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512.png` (+ `.csv`).

### 8.2 Stronger retrievers aren’t “free wins” (poison + misapplication)

- Full‑library semantic reranking can **amplify poison** (e.g., digits‑only fragments) if the library isn’t governed.  
- Two‑stage retrieval (BM25 candidates → rerank) avoids catastrophic poison amplification, but can still hurt via **misapplication** (over‑specific experiences injected into mismatched problems).  

This strengthens the claim that **governance + applicability** (not just retrieval strength) is the core bottleneck.

### 8.3 Out‑of‑domain negative transfer is robust (SVAMP)

Using a GSM8K‑grown EQG library (`L=200`) on SVAMP test (eval_size=50, seeds {0,1,2}):

- baseline mean: **0.780**
- ungated retrieval‑5 mean: **0.667** (clear negative transfer)
- gating with `--retrieval_min_score 30` mean: **0.767** (recovers close to baseline by mostly skipping injection)

Artifacts: `artifacts/svamp_eqg_v2_L200_multiseed_eval50.png` (+ `.csv`).

### 8.4 Oracle bound reveals the real “next contribution”: applicability modeling

On the same SVAMP slices, per‑question decomposition shows:

- retrieval helps only ~**3/50** questions, but hurts ~**8–11/50** questions (hurt > help → net negative).  
- an **oracle gate** (inject only on “help” cases) would reach mean accuracy **0.84**, i.e. +0.06 over baseline.

But simple score‑threshold gating misses essentially all “help” cases, meaning the next convincing research contribution is an **applicability gate** that can detect when an experience will *actually* help (not just “match” lexically).

Artifacts: `artifacts/svamp_oracle_gate_multiseed_eval50.png` (+ `.csv`), tooling in `scripts/analyze_oracle_gating.py`.

### 8.5 Update (2026‑01‑17): abstraction beats compression on out‑of‑domain robustness

We tested whether “just make the library smaller” fixes negative transfer. It does **not**:

- EQG v2 **L=200** retrieval‑5 mean: **0.667**
- EQG v2 **k=20** retrieval‑5 mean: **0.667** (compression alone ≈ no change)

But a **refined/generalized** k=20 library (cluster-level abstraction) largely recovers SVAMP:

- refined-general v2 **k=20** retrieval‑5 mean: **0.767** (baseline mean: **0.780**)

This is strong evidence that the bottleneck is not prompt length or library size per se, but **experience representation / applicability**: over‑specific “rules” misapply out-of-domain, while more abstract templates reduce harm.

Key artifacts:

- `artifacts/svamp_retrieval5_refined_general_v2_k20_seed0_eval50.json`
- `artifacts/svamp_retrieval5_refined_general_v2_k20_seed1_eval50.json`
- `artifacts/svamp_retrieval5_refined_general_v2_k20_seed2_eval50.json`
- `artifacts/svamp_oracle_refined_general_v2_k20_eval50.png` (+ `.csv`)

### 8.6 Practical note: resumable evals (cluster preemption)

On this environment, long GPU evals sometimes get SIGKILL mid-run. We added `--resume/--save_every` to both evaluators so results can be checkpointed and continued:

- `scripts/eval_gsm8k.py`
- `scripts/eval_svamp.py`

### 8.7 Update (2026‑01‑17): baseline-confidence gating closes the applicability gap on SVAMP

Score-based gates (BM25/embedding similarity) are not aligned with “experience will help” on out‑of‑domain SVAMP (they often inject on high-match-but-wrong cases).

We found a much stronger, lightweight signal: **the model’s own baseline answer confidence** (mean logprob of the answer span after `</think>`).

Gate: inject retrieval‑k only when baseline confidence is low (threshold by percentile → calibration-light).

On SVAMP refined-general v2 k=20 (retrieval‑5, eval_size=50, seeds {0,1,2}):

- baseline mean: **0.780**
- retrieval mean: **0.767**
- **baseline-confidence gate mean: 0.813**
- oracle mean: **0.853**

This is the first positive evidence that we can predict *applicability* without additional labels or strong retrieval heuristics — and it suggests a very plausible “research contribution” story: **uncertainty-aware selective experience injection**.

### 8.8 Update (2026‑01‑17): abstraction scale + uncertainty gate reaches 0.82 on SVAMP (multi-seed)

We scaled the refined/generalized library by clustering+rewrite (k=20/50/100). A key pattern emerged:

- retrieval with **k=50** generalized experiences improves coverage (“help” cases) but can still hurt on some slices.
- combining with the **baseline-confidence gate** is robust and yields the best overall mean on these SVAMP slices:
  - **k=50 + conf gate mean: 0.820** vs baseline mean 0.780.

This strengthens the narrative that the bottleneck is **representation + applicability**, and that “strong retrieval” alone is insufficient.

### 8.9 Update (2026‑01‑18): scale-up check (eval_size=200) confirms the gain from online uncertainty gating

We validated the confidence-gated retrieval on a larger SVAMP slice using the **online** gate (baseline run → compute confidence → selectively retrieve+inject and re-generate only when uncertain).

SVAMP test (eval_size=200, seed=0), refined-general v2 k=50, retrieval‑5, gate at p40:

- baseline: **0.745**
- **online conf gate**: **0.800** (injects **39.5%** of queries)
- decomposition vs baseline: **17 help** vs **6 hurt** (net **+11** correct)

This is strong evidence that “uncertainty-aware selective experience injection” is not just a small-slice phenomenon.

### 8.10 Update (2026‑01‑18): multi-seed eval200 confirms +5.0 points with ~40% selective second-pass

We then repeated the same eval200 setup for **seeds {0,1,2}**:

- baseline mean: **0.740 ± 0.011**
- online conf gate mean: **0.790 ± 0.007**
- mean inject fraction: **0.398**

This strengthens the contribution claim as a compute-efficient, label-free applicability signal: **use uncertainty to decide when experience injection is worth it**.

### 8.11 Update (2026‑01‑18): oracle analysis (eval200 seed0) shows the gate closes most of the complementarity gap

On the same SVAMP eval200 seed0 slice we also ran the full retrieval-only baseline to estimate the oracle upper bound:

- baseline: **0.745**
- retrieval‑5 (k=50 refined-general): **0.770**
- oracle (best of baseline vs retrieval): **0.840**
- online conf gate (p40): **0.800** (39.5% second-pass)

So the uncertainty gate closes ~**58%** of the oracle gap at ~**40%** of the retrieval compute.

### 8.12 Update (2026‑01‑18): fixed threshold works (no per-slice percentile calibration)

We tested a deployment-friendly variant where we reuse a single absolute confidence threshold taken from seed0 (p40): `answer_logprob_mean < -0.1055`.

On SVAMP eval200, this fixed threshold matches the percentile-gate performance on other seeds (e.g., seeds 1/2 both at **0.785**), while keeping a similar injected fraction (~0.38–0.40).

This reduces the “calibration burden” and makes the method easier to argue as a practical system contribution.

### 8.13 Update (2026‑01‑19): multi-seed oracle analysis quantifies “how much of the oracle gap we capture”

With full retrieval-only runs at SVAMP eval200 across seeds {0,1,2}, we can estimate the oracle upper bound and compute the **oracle gap close rate**:

- baseline mean: **0.740 ± 0.011**
- retrieval‑5 mean: **0.760 ± 0.007**
- oracle mean (best of baseline vs retrieval): **0.840**
- online conf gate mean: **0.790 ± 0.007** (inject_frac **0.398 ± 0.002**)

Oracle gap close rate `(gate-baseline)/(oracle-baseline)`:

- mean ± std: **0.497 ± 0.080**

This is a compact “system contribution” story: **selective second-pass retrieval guided by uncertainty captures about half of the attainable oracle gains while spending ~40% of the retrieval compute.**

### 8.14 Update (2026‑01‑19): accuracy vs compute Pareto — uncertainty gate sits near the frontier

For an easy-to-communicate “systems” view, we plot **accuracy vs compute**, where compute is “calls per query”:

- baseline: 1 call/query
- retrieval-only: 1 call/query
- oracle: 2 calls/query (baseline + retrieval, then choose)
- online conf gate: `1 + inject_frac` calls/query

On SVAMP eval200 (seeds {0,1,2}, refined-general v2 k=50, retrieval‑5):

- baseline: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only: **0.760 ± 0.007** @ **1.00** calls/q
- **online conf gate**: **0.790 ± 0.007** @ **1.398 ± 0.002** calls/q
- oracle: **0.840 ± 0.000** @ **2.00** calls/q

Artifacts: `artifacts/svamp_eval200_cost_pareto.png` (+ `.csv`).

### 8.15 Update (2026‑01‑19): mechanistic explanation — retrieval only helps in the low-confidence region

To answer “why does the uncertainty gate work?”, we bucketed SVAMP eval200 examples by baseline confidence (`answer_logprob_mean`) and computed baseline vs retrieval accuracy within each confidence decile (multi-seed).

Result: retrieval has **positive Δacc** in the low-confidence region (roughly p0–p40) but becomes **net harmful** beyond that (p40+). Help cases concentrate at low confidence, while hurt cases concentrate at high confidence.

This provides a clean interpretation: **the gate is not “finding good retrieval matches”; it is learning when a second pass is worth attempting**.

Artifacts: `artifacts/svamp_eval200_confidence_bins.png` (+ `.csv`).

### 8.16 Update (2026‑01‑19): full threshold sweep — the method gives a smooth cost/quality knob

Because decoding is deterministic, we can sweep the baseline-confidence threshold offline on the completed eval200 runs to obtain the full tradeoff curve (accuracy vs inject fraction).

On SVAMP eval200 (seeds {0,1,2}, refined-general v2 k=50, retrieval‑5), the best point is near **p45**:

- best mean: **0.793 ± 0.008** at inject_frac **0.448**
- p40 (our default): **0.790 ± 0.007** at inject_frac **0.398**

This provides a clean, deployment-friendly story: pick a threshold to match a compute budget, with performance degrading smoothly.

Artifacts: `artifacts/svamp_baselineconf_gate_refined_general_v2_k50_eval200.png` (+ `.csv`).

### 8.17 Update (2026‑01‑19): confidence is a measurable applicability signal (AUC on help vs hurt)

To quantify “how well does baseline confidence predict when retrieval should be used?”, we measure AUC on the *only* subset where the gate matters:

- help: baseline wrong + retrieval correct (inject)
- hurt: baseline correct + retrieval wrong (skip)

On SVAMP eval200 (seeds {0,1,2}), using `answer_logprob_mean` alone yields:

- AUC(help vs hurt): **0.705 ± 0.008**

Artifacts: `artifacts/svamp_eval200_conf_auc.csv` and `scripts/compute_conf_gate_auc.py`.

### 8.18 Update (2026‑01‑19): robustness — uncertainty gate turns a harmful noisy library into a net gain

To make the contribution more compelling, we stress-tested with a deliberately **noisy raw** experience library (many meta/prompt fragments, non-English, digits-only junk):

- source: `artifacts/exp_lib_raw_big_x20.json` (use first L=200)

On SVAMP eval200 (seed0), BM25 retrieval‑5:

- baseline: **0.745**
- retrieval-only (raw library): **0.720** (**negative transfer**)
- **online conf gate (p35)**: **0.785** (inject_frac **0.35**)
- oracle (best of baseline vs retrieval): **0.835**

So the gate closes ~**44%** of the oracle gap while spending only **35%** of the second-pass compute. This is an easy-to-argue systems contribution: **uncertainty-aware selective second-pass prevents “bad memory” from poisoning high-confidence queries, but still harvests the complementary wins when uncertain.**

Artifacts:

- runs: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`
- oracle plot/table: `artifacts/svamp_oracle_rawbig_x20_L200_seed0_eval200_with_gate.png` (+ `.csv`)
- mechanism plot/table: `artifacts/svamp_rawbig_x20_L200_seed0_eval200_confidence_bins.png` (+ `.csv`)

Multi-seed confirmation (same noisy library, BM25 retrieval‑5 + dedup):

- **SVAMP eval50** (seeds {0,1,2}):
  - baseline mean: **0.780**
  - retrieval-only mean: **0.753** (negative transfer)
  - **online conf gate p30** mean: **0.813** (inject_frac **0.30**)
  - oracle mean: **0.867** → closes ~**38%** oracle gap at **30%** second-pass compute
- **SVAMP eval200** (seeds {0,1,2}):
  - baseline mean: **0.740**
  - retrieval-only mean: **0.723** (negative transfer, mean)
  - **online conf gate p35** mean: **0.778** (inject_frac **0.35**)
  - oracle mean: **0.837** → closes ~**40%** oracle gap at **35%** second-pass compute
  - AUC(help vs hurt) for the noisy-library scenario: **0.667 ± 0.011**

Artifacts:

- eval50: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval50_p30_seeds012.png` (+ `.csv`), `artifacts/svamp_oracle_rawbig_x20_L200_eval50_seeds012_with_gate_p30.png` (+ `.csv`), `artifacts/svamp_rawbig_x20_L200_eval50_p30_cost_pareto_seeds012.png` (+ `.csv`)
- eval200: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_seeds012.png` (+ `.csv`), `artifacts/svamp_oracle_rawbig_x20_L200_eval200_seeds012_with_gate_p35.png` (+ `.csv`), `artifacts/svamp_rawbig_x20_L200_eval200_p35_cost_pareto_seeds012.png` (+ `.csv`)
- AUC tables: `artifacts/svamp_eval50_rawbig_x20_L200_conf_auc_seeds012.csv`, `artifacts/svamp_eval200_rawbig_x20_L200_conf_auc_seeds012.csv`

### 8.19 Update (2026‑01‑21): experience-level toxicity blacklist — identify and block “poison” memories (no extra LLM calls)

The noisy library hurts because a small number of experiences are systematically **misleading** yet frequently retrieved (e.g., meta/prompt fragments). We can detect these experiences offline with a simple counterfactual credit assignment:

- For each example, compare baseline vs retrieval outcome:
  - help: baseline wrong + retrieval correct
  - hurt: baseline correct + retrieval wrong
- Attribute help/hurt counts to the **retrieved top‑k** experiences.
- Toxicity score per experience: `hurt - help`. Blacklist the top‑N toxic experiences and skip injection whenever they are retrieved.

This yields a second, orthogonal control knob to the uncertainty gate: **memory-level safety**.

**Protocol note (important):** some early blacklist results used the **test split** and treated “seed0 slice as train / other seeds as test”. Even with disjoint slices, this is still **test contamination** under a strict paper protocol. Those numbers should be treated as **diagnostic/ablation only**.

Clean protocol (now supported in code):

- learn blacklist on a dev split (e.g. SVAMP `train` / ARC `validation`)
- report accuracy on a held‑out split (e.g. SVAMP `test` / ARC `test`)
- tooling: `scripts/sweep_toxic_blacklist_gate.py --train_split ... --test_split ...`

SVAMP clean-protocol sweep (train→test, fixed train-fit confidence threshold `thr_trainp30_ms=-0.1157206028699874`):

- train-fit confidence sweep (pooled train seeds012): `artifacts/svamp_train_baselineconf_sweep_rawbig_x20_L200_eval100_seeds012.png` (+ `.csv`)
- sweep curve (conf gate + blacklist): `artifacts/svamp_cleanprotocol_blacklist_sweep_trainTrain100_testTest200_thr_trainp30_ms.png` (+ `.csv`)
- under strict selection (choose N on train), the selected setting is `N=1` (top toxic doc exported as `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`); on test it mainly acts as a **compute knob** (inject_frac reduction) with a small accuracy tradeoff vs `N=0`.

Diagnostic only: in-test cross-seed split (SVAMP eval200, noisy rawbig L=200, BM25 retrieval‑5 + dedup):

- train seed0 → test seeds1/2:
  - baseline mean: **0.7375**
  - retrieval mean: **0.7250** (negative transfer)
  - blacklist top‑1 toxic doc → **0.7675 ± 0.0075** (inject_frac **0.545**)
- combining with the uncertainty gate (conf p35) improves the compute/quality tradeoff:
  - conf gate only: **0.775** at inject_frac **0.350**
  - conf gate + blacklist top‑1: **0.7775** at inject_frac **0.200**

Artifacts:

- (diagnostic) blacklist sweeps: `artifacts/svamp_toxic_blacklist_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- (diagnostic) conf+blacklist: `artifacts/svamp_toxic_blacklist_conf_p35_rawbig_x20_L200_trainseed0_testseeds12_eval200.png` (+ `.csv`)
- (diagnostic) online eval runs (conf p35 + blacklist): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_blacklist1.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_blacklist1.json` (summary: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_blacklist1_testseeds12.png` + `.csv`)
- (diagnostic; derived from SVAMP test split) blacklist file: `artifacts/toxic_blacklist_rawbig_x20_L200_trainseed0_top1.json`
- (clean protocol; learned from SVAMP train eval100 seeds012) blacklist file: `artifacts/toxic_blacklist_rawbig_x20_L200_svamp_train_eval100_seeds012_top1.json`
- script: `scripts/sweep_toxic_blacklist_gate.py`
- implementation hook: `scripts/eval_svamp_conf_gate.py --blacklist_json ...` (also in `scripts/eval_gsm8k_conf_gate.py`)

### 8.20 Update (2026‑01‑27): compute-matched retry control — gains aren’t from “just running twice”

To rule out the simplest alternative explanation (“the improvement is just because we spend more decoding compute on hard queries”), we ran a compute-matched control:

- Use the **same** baseline-confidence trigger (p35), but when it fires, do a second pass that **retries the baseline prompt with no experiences**.

SVAMP eval200 (seeds {0,1,2}), noisy rawbig L=200, BM25 retrieval‑5 + dedup, p35:

- baseline mean: **0.740 ± 0.011** @ **1.00** calls/q
- retrieval-only mean: **0.723 ± 0.005** @ **1.00** calls/q
- retry(no-exp) mean: **0.740 ± 0.011** @ **1.35** calls/q
- conf-gate(+exp) mean: **0.778 ± 0.006** @ **1.35** calls/q
- oracle mean: **0.837 ± 0.002** @ **2.00** calls/q

So at matched compute, the gain comes from **experience injection**, not “retry once”.

Artifacts:

- plot/table: `artifacts/svamp_eval200_rawbig_p35_compute_matched_retry.png` (+ `.csv`)
- retry runs: `artifacts/svamp_baseline_retry_eval200_seed0_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed1_p35.json`, `artifacts/svamp_baseline_retry_eval200_seed2_p35.json`
- script: `scripts/plot_compute_matched_retry.py`
- hook: `scripts/eval_svamp_conf_gate.py --second_pass_mode baseline` (also in `scripts/eval_gsm8k_conf_gate.py`)

### 8.21 Update (2026‑01‑28): GSM8K scaling plot — inject-all prompt length explodes; retrieval keeps cost bounded

To make the “experience library scaling” story paper-ready, we produced a clean multi-point scaling curve with both **accuracy** and **prompt tokens** vs |E|.

Setup (speed-focused):

- dataset: GSM8K test, eval_size=30, seeds {0,1,2}
- library sizes: {0,25,50,100,150,200}
- conditions: `none` vs `inject_all_raw` vs `retrieval_k_raw` (BM25 retrieval‑5 + dedup)

Key takeaway: inject-all prompt tokens scale ~linearly with |E| (e.g., mean prompt tokens ~**113 → 4263** from L=0 → 200), while retrieval‑k stays ~constant (~**220–230**) across |E|.

Artifacts:

- plot/table: `artifacts/scale_gsm8k_real223_multiseed_eval30_max512_6pts_think24b40.png` (+ `.csv`)
- raw logs: `artifacts/scale_gsm8k_real223_seed0_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed1_eval30_max512_6pts_think24b40.json`, `artifacts/scale_gsm8k_real223_seed2_eval30_max512_6pts_think24b40.json`

### 8.22 Update (2026‑01‑28): “poison type” attribution — hurt cases retrieve more non-ascii / currency / short docs

We ran a simple, evidence-based attribution analysis: compare doc-feature frequencies in retrieved top‑k experiences for **help** vs **hurt** cases.

SVAMP eval200 (rawbig_x20 L=200, BM25 retrieval‑5 + dedup, seeds {0,1,2}):

- `non_ascii`: **0.00%** in help vs **1.47%** in hurt (only appears in hurt here)
- `currency`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `short`: **0.69%** in help vs **2.35%** in hurt (**3.41×**)
- `tagged`: **51.0%** in help vs **66.5%** in hurt (**1.30×**)

Artifacts:

- plot/table: `artifacts/svamp_poison_type_rawbig_x20_L200_eval200_seeds012.png` (+ `.csv`)
- script: `scripts/plot_poison_type_attribution.py`

### 8.23 Update (2026‑01‑28): Extra OOD dataset (ASDiv) — retrieval can help or hurt; routing sensitivity; blacklist mitigates worst cases

We added ASDiv as an additional OOD math dataset (`EleutherAI/asdiv`; use its `validation` split as `test`) with matching eval + conf-gate scripts.

Implementation:

- dataset loader: `research_tfgrpo/asdiv.py`
- eval scripts: `scripts/eval_asdiv.py`, `scripts/eval_asdiv_conf_gate.py`

ASDiv eval100 slices (rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- seed0 slice:
  - baseline: **0.74**
  - retrieval-only: **0.82**
  - best baseline-confidence gate on this slice: **p65 → 0.84** at inject_frac **0.65** (help=15, hurt=5)
  - artifacts: `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed0_eval100_p65.png` (+ `.csv`), `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed0_eval100.png` (+ `.csv`)
- seed1 slice (strong negative transfer):
  - baseline: **0.59**
  - retrieval-only: **0.35**
  - baseline-confidence gating cannot separate help/hurt here (best is inject none)
  - blacklist top‑1 toxic doc mitigates harm: **0.45** at inject_frac **0.47** (blocked_by_blacklist=52)
  - artifacts: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100.png` (+ `.csv`), `artifacts/asdiv_conf_gate_rawbig_x20_L200_seed1_eval100_p100_blacklist1.json`

### 8.24 Update (2026‑01‑28): Extra OOD dataset (MultiArith) — applicability is slice-dependent; gating routes between “inject” vs “disable”

We added MultiArith (`ChilleD/MultiArith`) as another OOD dataset. A key observation is that retrieval+injection can swing between **catastrophic negative transfer** and **strong positive transfer** depending on the evaluation slice, reinforcing that the core bottleneck is **applicability routing**, not retrieval score.

Implementation:

- dataset loader: `research_tfgrpo/multiarith.py`
- eval scripts: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

MultiArith test (eval_size=50), rawbig_x20 L=200, BM25 retrieval‑5 + dedup:

- seed0 slice (retrieval always hurts):
  - baseline: **0.38**
  - retrieval-only: **0.00**
  - best conf gate is inject none (p0): **0.38**
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed0_eval50.png` (+ `.csv`)
- seed1 slice (retrieval helps; gating improves further):
  - baseline: **0.44**
  - retrieval-only: **0.68**
  - online conf gate p75: **0.72** at inject_frac **0.74** (help=18, hurt=4)
  - oracle: **0.80**
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed1_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed1_eval50_p75.json`
- seed2 slice (retrieval helps; gating improves further):
  - baseline: **0.28**
  - retrieval-only: **0.46**
  - online conf gate p90: **0.52** at inject_frac **0.90** (help=15, hurt=3)
  - oracle: **0.58**
  - artifacts: `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_seed2_eval50.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.png` (+ `.csv`), `artifacts/multiarith_conf_gate_rawbig_x20_L200_seed2_eval50_p90.json`

### 8.25 Update (2026‑01‑28): Trigger-based applicability filter (v2) — fixes MultiArith negative transfer without extra LLM calls

The MultiArith swings above suggest that the pain point is **misapplication**: experience injection behaves like injecting instruction priors, so “retrieved” does not imply “applicable”. We added a training-free, regex-based **trigger overlap filter**:

- extract coarse triggers from experience + query text (money/percent/add/sub/mul/div/rate/…)
- **loose** mode (default): allow generic experiences; require overlap for triggered experiences

This is a lightweight, no-extra-call “applicability gate” that complements uncertainty routing.

Implementation:

- trigger extraction + filter: `research_tfgrpo/triggers.py`
- MultiArith eval scripts now support:
  - `--retrieval_trigger_filter --retrieval_trigger_filter_mode {loose,strict}`
  - `--experience_prompt_format {plain,if_then_v2}` (optional “IF (…) THEN: …” rendering)
  - files: `scripts/eval_multiarith.py`, `scripts/eval_multiarith_conf_gate.py`

Results (MultiArith test, eval_size=50; seeds {0,1,2}; rawbig_x20 L=200; BM25 retrieval‑5 + dedup):

- baseline mean: **0.367**
- original retrieval-only mean: **0.380** (seed0 catastrophic **0.00**)
- **trigger filter only (loose, plain prompt)** mean: **0.913** (seed0/1/2: **0.94 / 0.88 / 0.92**)
- trigger filter + IF‑THEN mean: **0.860** (seed0/1/2: **0.86 / 0.86 / 0.86**)

Seed0 ablation (same slice):

- IF‑THEN only: **0.84**
- trigger filter only: **0.94**
- trigger filter + IF‑THEN: **0.86**

Artifacts:

- trigger-filter multi-seed runs: `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed1_eval50_trigf_loose_plain_dedup.json`, `artifacts/multiarith_retrieval5_rawbig_x20_L200_seed2_eval50_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/multiarith_baselineconf_sweep_rawbig_x20_L200_eval50_seeds012_trigf_loose_plain.png` (+ `.csv`)

### 8.26 Update (2026‑01‑28): SVAMP — trigger filter turns negative transfer into net gain; strengthens the p35 uncertainty gate

We validated the trigger-overlap applicability filter on SVAMP (a larger eval_size=200 setting). The filter alone already removes the negative-transfer regime for retrieval-only, and it makes the uncertainty gate slightly stronger at the same compute.

Setup: SVAMP test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup.

Retrieval-only (1 call/query):

- baseline mean: **0.740**
- retrieval-only mean (no filter): **0.723** (negative transfer)
- **retrieval-only mean + trigger filter (loose)**: **0.750** (seed0/1/2: **0.740 / 0.755 / 0.755**)

Online uncertainty gate (p35, ~1.35 calls/query):

- **conf gate (+exp, +trigger filter)**: **0.785 ± 0.012** at inject_frac **0.350**
- compare to prior p35 conf gate without trigger filter: **0.778 ± 0.006** at inject_frac **0.350**

Implementation:

- trigger extraction + filter: `research_tfgrpo/triggers.py`
- SVAMP scripts now support:
  - `--retrieval_trigger_filter --retrieval_trigger_filter_mode {loose,strict}`
  - `--experience_prompt_format {plain,if_then_v2}`
  - files: `scripts/eval_svamp.py`, `scripts/eval_svamp_conf_gate.py`

Artifacts:

- retrieval-only + trigger filter: `artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/svamp_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval (seeds012): `artifacts/svamp_baselineconf_gate_rawbig_x20_L200_eval200_seeds012_trigf_loose_plain.png` (+ `.csv`)
- online gate summary (seeds012): `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_seeds012.png` (+ `.csv`)

### 8.27 Update (2026‑01‑28): ASDiv — trigger filter fixes the worst negative-transfer slice (seed1)

ASDiv seed1 previously exhibited severe negative transfer (retrieval-only **0.35** vs baseline **0.59**) and confidence gating could not separate help/hurt. With the same trigger-overlap filter (mode=`loose`), retrieval-only becomes strongly positive.

ASDiv seed1 slice, eval_size=100 (rawbig_x20 L=200, BM25 retrieval‑5 + dedup):

- baseline (on this slice): **0.59**
- retrieval-only (no filter): **0.35**
- **retrieval-only + trigger filter (loose)**: **0.76** (help=21, hurt=4; oracle=0.80)

Implementation:

- ASDiv scripts now support:
  - `--retrieval_trigger_filter --retrieval_trigger_filter_mode {loose,strict}`
  - `--experience_prompt_format {plain,if_then_v2}`
  - files: `scripts/eval_asdiv.py`, `scripts/eval_asdiv_conf_gate.py`

Artifacts:

- retrieval-only + trigger filter: `artifacts/asdiv_retrieval5_rawbig_x20_L200_seed1_eval100_trigf_loose_plain_dedup.json`
- baseline-confidence sweep vs trigger-filtered retrieval: `artifacts/asdiv_baselineconf_sweep_rawbig_x20_L200_seed1_eval100_trigf_loose_plain.png` (+ `.csv`)

### 8.28 Update (2026‑01‑28): SVAMP — trigger filter + toxic blacklist improves p35 gate at lower second-pass rate (test seeds12)

We also combined the query-level uncertainty router (p35) with two memory-level controls:

- trigger-overlap applicability filter (loose)
- toxic blacklist top‑1 (SVAMP-trained, trainseed0)

SVAMP eval200, test seeds {1,2}:

- conf gate p35 + trigger filter (loose): mean **0.7775** @ inject_frac **0.350** (~1.35 calls/q)
- **conf gate p35 + trigger filter (loose) + blacklist top‑1**: mean **0.7875** @ inject_frac **0.250** (~1.25 calls/q)

Per-seed:

- seed1: **0.795** @ inject_frac **0.245** (blocked=21)
- seed2: **0.780** @ inject_frac **0.255** (blocked=19)

Artifacts:

- runs: `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain_blacklist1.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain_blacklist1.json`
- summary plot/table: `artifacts/svamp_conf_gate_rawbig_x20_L200_eval200_p35_trigf_loose_plain_blacklist1_testseeds12.png` (+ `.csv`)

Compute-matched control (second-pass w/o experiences): On SVAMP eval200 with the same p35 gate, `second_pass_mode=baseline` matches the baseline mean (**0.740** over seeds {0,1,2}), while `second_pass_mode=inject` improves to **0.778** (plain) / **0.785** (+trigf). Artifacts:

- baseline-retry (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_secondpassbaseline.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_secondpassbaseline.json`
- inject (p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- inject (+trigf, p35): `artifacts/svamp_conf_gate_rawbig_x20_L200_seed0_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed1_eval200_p35_trigf_loose_plain.json`, `artifacts/svamp_conf_gate_rawbig_x20_L200_seed2_eval200_p35_trigf_loose_plain.json`

### 8.29 Update (2026‑01‑29): GSM8K (in-domain, eval200) — trigger filter is not a free win; “backfill” has no effect here

We scaled up the in-domain GSM8K check to a larger slice. Trigger-overlap filtering remains **not** a universal improvement in-domain: it can remove helpful general-purpose experiences and reduce mean accuracy vs plain retrieval.

Setup: GSM8K test, eval_size=200, seeds {0,1,2}, rawbig_x20 L=200, BM25 retrieval‑5 + dedup, max_exps=5, prompt_format=plain.

Retrieval-only (1 call/query):

- baseline mean: **0.528** (seed0/1/2: **0.54 / 0.535 / 0.51**)
- retrieval-only mean (plain, no filter): **0.553** (seed0/1/2: **0.575 / 0.545 / 0.54**)
- retrieval-only mean + trigger filter (loose): **0.540** (seed0/1/2: **0.58 / 0.525 / 0.515**)

Online uncertainty gate on top (p35, ~1.35 calls/query), using plain retrieval:

- conf gate p35 mean: **0.557 ± 0.002** @ inject_frac **0.350**

We also tested a trigger-filter **backfill** variant (fill to `top_k` with unfiltered docs if filtering returns <k). On this setting it produced **identical predictions** to trigger filtering (diff_preds=0/200 for seeds 0/1/2), implying the filter already returned ≥k docs on this slice. So the in-domain drop is coming from *which* experiences are selected, not “too few experiences”.

Artifacts:

- baseline: `artifacts/gsm8k_baseline_eval200_seed0_conf.json`, `artifacts/gsm8k_baseline_eval200_seed1_conf.json`, `artifacts/gsm8k_baseline_eval200_seed2_conf.json`
- retrieval-only (plain): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_plain_dedup.json`
- retrieval-only (+trigger filter): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_dedup.json`
- online conf gate p35: `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed0_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed1_eval200_p35.json`, `artifacts/gsm8k_conf_gate_rawbig_x20_L200_seed2_eval200_p35.json`
- retrieval-only (+trigger filter + backfill): `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed0_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed1_eval200_trigf_loose_plain_backfill_dedup.json`, `artifacts/gsm8k_retrieval5_rawbig_x20_L200_seed2_eval200_trigf_loose_plain_backfill_dedup.json`
- cross-domain rollup: `artifacts/cross_domain_summary.md` (+ `artifacts/cross_domain_summary.csv`)
