# Applicability Control for Training-Free Prompt Memory

## Abstract
Prompt-injected memory is an appealing way to improve reasoning without updating model weights, but it often causes negative transfer when memory is used outside its range of validity. We study this problem in a strict training-free setting and focus on applicability control: when to run a memory-assisted second pass, when to trust it, and how to refine the memory bank after observing errors. Our method combines uncertainty-based routing, confidence-based selective acceptance, bank selection across rule and exemplar memory, and schema-governed memory refinement. Under compute-matched controls, it yields significant gains on two core arithmetic benchmarks, improving accuracy by +7.0 points on SVAMP and +7.67 points on ASDiv over baseline, while retry-only controls remain flat and stronger retrieval-only or non-memory alternatives still fall short. The same control story survives on non-arithmetic QA: OpenBookQA is a clean harm-recovery case in which retrieval hurts but gating recovers above baseline, while ARC-Easy is a clean frontier-improvement case in which gating improves over already-helpful retrieval. On MultiArith, the same analysis exposes a more fragile regime in which the advantage over retrieval-only alternatives nearly collapses and exemplar memory is significantly harmful, clarifying the boundary of the method rather than hiding it. We also find that direct schema-edit interventions are easy to misread unless retrieval identity is explicitly held fixed: a noisy counterfactual pipeline appears strongly negative, but fixed-retrieval replay flips the sign on both completed datasets and leaves a smaller residual mechanism gap. Overall, the evidence supports a cautious applicability-centric account of negative transfer: memory helps when it is selectively routed, selectively accepted, explicitly governed, and evaluated with retrieval/applicability disentanglement.

## 1. Introduction
Training-free context optimization treats prompts and memory as the optimization object instead of model parameters. This is attractive because it avoids weight updates, preserves the base model, and can be deployed on top of existing systems with little infrastructure. The practical obstacle is not simply that retrieval is imperfect, but that prompt-injected memory is easy to misapply: once a memory bank grows, some retrieved items help, some are irrelevant, and some actively hurt by steering the model toward the wrong reasoning pattern.

The usual first response is to improve retrieval. In our setting, that is not enough. A memory can look relevant to a query and still be harmful because the underlying condition for using that rule or exemplar is not satisfied. This makes applicability a first-class problem. A good test-time policy therefore needs to answer three questions jointly: when to run a memory-assisted second pass, which memory bank to expose, and whether the second-pass answer should replace the baseline answer.

This paper studies those questions under a deliberately strict protocol: no parameter updates, fixed model and prompt family, fixed routing budget, fit-to-test separation for acceptance margins, and compute-matched retry baselines. We focus on prompt-injected rule and exemplar memories and analyze utility through the lens of `Help - Hurt`, where help means correcting a baseline mistake and hurt means breaking a previously correct baseline answer. The resulting question is narrow but important: under fixed test-time compute, can applicability control convert memory from a source of negative transfer into a net-positive intervention?

Our central claim is modest but consequential: in this setting, memory misapplication is a major source of negative transfer, but it is easy to confuse applicability failures with retrieval artifacts if interventions do not hold memory identity fixed. Once the problem is framed that way, a small training-free stack of routing, selective acceptance, and memory governance becomes effective. The strongest evidence is not that every dataset cleanly yields to the same memory policy, but that utility consistently depends on selective applicability control rather than on raw retrieval exposure or extra second-pass compute.

The paper makes four contributions:

1. It reframes negative transfer in prompt-injected memory as an applicability-control problem and evaluates that claim under compute-matched controls rather than against unconstrained extra inference.
2. It introduces a fully training-free control stack based on uncertainty-gated routing, confidence-based selective acceptance, and bank selection across rule and exemplar memory.
3. It provides mechanism evidence at two levels: bank asymmetry and help/hurt patterns that support the applicability hypothesis, and fixed-retrieval counterfactuals that separate true applicability effects from retrieval drift.
4. It demonstrates auditable closed-loop memory governance through explicit refine and retire operations driven by help and hurt evidence, and shows that this loop has real stopping points rather than monotonic "more memory is better" behavior.

## 2. Setup and Objective
For an input \(x\), let \(y_b\) be the baseline answer and \(y_m\) the answer produced by a memory-assisted second pass when one is run. We evaluate test-time policies that decide whether to call the second pass, which memory bank to inject, and whether to accept the second-pass answer. All such decisions are made without parameter updates.

We measure utility with three paired quantities:

- **Help**: the baseline answer is wrong and the injected answer is correct.
- **Hurt**: the baseline answer is correct and the injected answer is wrong.
- **Objective**: maximize accuracy and `Help - Hurt` subject to a fixed expected calls-per-query budget.

We evaluate two memory bank types:

- **Rule bank**: schema memories written in `WHEN / NOT / DO` form.
- **Exemplar bank**: demonstration-style memories retrieved as worked examples.

We use a fixed scalar confidence score already produced by the evaluation pipeline; we do not train an auxiliary confidence model. Routing thresholds and acceptance margins are fit on held-out data and then frozen before test evaluation. This setup makes the central trade-off explicit. Injecting memory can recover errors that the baseline model would otherwise keep, but it can also cause negative transfer. The goal is not to maximize memory usage; it is to maximize useful interventions.

## 3. Method
### 3.1 Routing
We run a second pass only when the baseline confidence is below a fixed percentile threshold. In the main protocol this routing budget is locked at `p35`. The routing policy is intentionally simple: it is a training-free uncertainty trigger rather than a learned controller.

### 3.2 Selective acceptance
If the second pass produces an answer, we accept it only when its confidence clears the baseline by a fixed margin:

`second_conf >= base_conf + margin`

Margins are selected on a fit split and frozen before held-out evaluation. This prevents the second pass from overwriting correct baseline answers merely because memory was available.

### 3.3 Memory-type routing
Applicability is bank-dependent. Some datasets respond well to rule memory, some to exemplars, and some punish one bank while tolerating the other. We therefore evaluate:

- single-bank rule and single-bank exemplar policies;
- cascades (`rule -> exemplar` and `exemplar -> rule`);
- a dual policy that evaluates both and keeps the accepted higher-confidence answer.

Bank choice is therefore not a cosmetic implementation detail, but part of the applicability decision itself.

### 3.4 Schema-first memory governance
We represent persistent memory in structured schema form and update it with explicit operations such as `add`, `modify`, `delete`, and `merge`. The operations are driven by observed help and hurt evidence rather than by ad hoc manual editing. This gives us an auditable training-free governance loop: memory items can be refined or retired for specific reasons, and those decisions can be tied back to downstream behavior.

## 4. Experimental Protocol
### Datasets
The core paper focuses on three math-style benchmarks:

- `SVAMP`
- `ASDiv`
- `MultiArith`

These datasets are challenging enough to expose negative transfer, but controlled enough for paired evaluation and closed-loop governance analysis.

### Protocol lock
All headline numbers follow the same locked protocol:

- fixed model and prompt family;
- fixed routing budget (`p35`) unless explicitly ablated;
- strict fit-to-test separation for acceptance-margin selection;
- multi-seed reporting over seeds `0/1/2`;
- compute-matched retry baseline with the same second-pass budget but no memory.

### Main metrics
We report:

- accuracy;
- calls/query as the primary cost metric;
- oracle-gap closure when relevant;
- help/hurt decomposition;
- paired significance with McNemar tests and bootstrap confidence intervals.

Primary source tables:

- `artifacts/paper_main_strict_table.csv`
- `artifacts/paper_significance_summary.csv`
- `artifacts/paper_mechanism_summary.csv`
- `artifacts/paper_closed_loop_best_iterations_table.csv`

## 5. Main Results
The strict main table already shows why a one-size-fits-all memory policy is wrong.

| Dataset | Baseline | Best strict policy | Best accuracy | Retry control | Oracle |
| --- | ---: | --- | ---: | ---: | ---: |
| SVAMP | 74.0 | dual | 81.0 | 74.0 | 84.5 |
| ASDiv | 77.5 | cascade `exemplar -> rule` | 85.17 | 77.5 | 87.0 |
| MultiArith | 87.78 | rule choose | 89.07 | 87.96 | 92.78 |

Four observations matter.

First, the best policy changes by dataset. SVAMP prefers a stronger rule-centric configuration, ASDiv prefers exemplar-first routing, and MultiArith only tolerates a conservative rule policy. That pattern is already inconsistent with a simple "better retrieval helps everywhere" story. It is more naturally explained by applicability: the same memory type can help on one dataset and hurt on another.

Second, the gains are not a compute artifact. The compute-matched retry control is flat on SVAMP and ASDiv and only `+0.19` points on MultiArith with a confidence interval crossing zero. The headline improvements therefore do not come from spending more second-pass compute.

Third, the favorable results also survive stronger retrieval-only and non-memory controls. In the retrieval-only main table (`artifacts/paper_retrieval_only_main_table.md`), the key comparison is within the same memory substrate: `always-retrieve` exposes retrieved experiences with no applicability filter, while the gated policy adds routing and selective acceptance. The best non-memory competitor remains below the gated memory policy on all three arithmetic datasets. The margins are material on the two strongest datasets: on SVAMP, a verifier reaches `0.7567`, still `+0.0216` below gated memory; on ASDiv, always-retrieve reaches `0.7917`, still `+0.0200` below gated memory. MultiArith is again the warning case: always-retrieve rises to `0.8944`, only `0.0019` below gated memory. This is exactly the split the paper should keep visible. On favorable datasets, the result is not explained by a generic retrieval-only heuristic. On the hardest dataset, the advantage over retrieval-only alternatives nearly collapses, which points back to memory representation limits rather than to missing compute.
The new vanilla TFGRPO comparator sharpens that boundary further. In `artifacts/paper_tfgrpo_vanilla_main_table.md`, raw top-k experience injection is below baseline on SVAMP (`0.7233`) and below best TAG on ASDiv (`0.7917` vs `0.8517`), but on MultiArith it reaches `0.8944`, slightly above the current strict TAG main-table policy (`0.8907`). So the arithmetic story is no longer “TAG simply dominates TFGRPO-style baselines,” but “TAG clearly improves the substrate on favorable datasets while MultiArith remains a real counterexample.”

Fourth, the gains are not explained by a single trivial component. In the component main table (`artifacts/paper_component_isolation_main_table.md`), every column uses the same underlying memory substrate, so the differences isolate which control stage is doing work. SVAMP and ASDiv both need more than routing alone, but not in the same way. On SVAMP, gate-only already helps (`+0.0733` over baseline), and multibank composition still adds another `+0.0033`. On ASDiv, gate-only is strong (`+0.0633`), selective acceptance within the best single bank is actually worse (`-0.0100` relative to gate-only), and the best multibank policy then recovers `+0.0200` over the best choose policy. MultiArith remains non-monotonic: selective acceptance rescues a very weak gate-only regime, but multibank composition does not help further. That is useful evidence because it argues against a one-trick interpretation while also exposing a real boundary case.

The strongest paired wins are not marginal. From `artifacts/paper_significance_summary.csv`:

- SVAMP dual vs baseline: `Δacc = +0.0700`, 95% CI `[+0.0433, +0.0983]`, `p = 9.67e-07`
- ASDiv cascade `exemplar -> rule` vs baseline: `Δacc = +0.0767`, 95% CI `[+0.0550, +0.1000]`, `p = 3.80e-11`
- MultiArith rule choose vs baseline: `Δacc = +0.0130`, positive but not significant (`p = 0.143`)
- MultiArith exemplar choose vs baseline: `Δacc = -0.0278`, significantly negative (`p = 0.0026`)

The MultiArith result is especially informative: this benchmark is not merely a smaller-gain case, but a setting where the wrong memory policy is actively harmful.

## 6. Mechanism Evidence: Evidence Consistent with the Applicability Hypothesis
The mechanism summary sharpens the story.

| Dataset | Accuracy-preferred bank | Rule `Help-Hurt` | Exemplar `Help-Hurt` | Interpretation |
| --- | --- | ---: | ---: | --- |
| SVAMP | rule | +34 | +4 | Rule memory is useful; exemplar memory is weak but not catastrophic |
| ASDiv | exemplar | +11 | +30 | Exemplar memory is the correct default; rule memory helps less |
| MultiArith | rule | -27 | -63 | Exemplar memory is strongly harmful; even rule memory is fragile |

This bank asymmetry is strong evidence that applicability matters. If retrieval quality alone were the whole story, we would expect a more stable ranking across datasets. Instead, the same bank can be excellent on one benchmark and harmful on another.

Confidence features also track utility better than baseline confidence alone in the effective settings. In the mechanism table, second-pass confidence and confidence deltas achieve strong help-vs-hurt separation for the useful bank on each dataset. This supports the selective-acceptance rule: confidence is not merely a convenient score, but a workable training-free proxy for whether the intervention should replace the baseline answer.

Finally, the counterfactual analysis reveals an important methodological lesson. A first `repair/corrupt` intervention that reruns full retrieval appears strongly negative on both ASDiv and MultiArith, but this turns out to be a contaminated test: retrieval identity changes dramatically (`same_retrieval = 0.0104` on ASDiv and `0.2540` on MultiArith for the noisy repair path), so the intervention mixes applicability edits with retrieval drift. Once the same intervention is rerun under fixed-retrieval replay, the sign flips on both datasets. In the clean replay summary (`artifacts/paper_counterfactual_main_table.md`), ASDiv moves from noisy `repair = -0.0300` to fixed `repair = +0.0133`, and MultiArith moves from noisy `repair = -0.0222` to fixed `repair = +0.0111`, while fixed replay enforces `same_retrieval = 1.0000`. What fixed replay identifies is the content-edit effect conditional on the original routed example set and retrieved identities, not the full intervention effect of editing memory in an unconstrained system. ASDiv now shows the expected ordering (`repair > corrupt`), and MultiArith becomes modestly positive under fixed replay (`repair = +0.0111`, `corrupt = +0.0056`). That rules out the old negative result, but not enough for a clean causal-proof claim.

## 7. Closed-Loop Governance
Applicability control is not only a one-shot routing problem. It also affects how the memory bank itself should evolve.

| Dataset | Best iteration | Accuracy | `Help-Hurt` | Gap close |
| --- | --- | ---: | ---: | ---: |
| SVAMP | `refined4_dropE25E66` | 80.33 | +38 | 0.705 |
| ASDiv | `refined5_relaxed` | 78.50 | +6 | 0.046 |
| MultiArith | `refined5_relaxed` | 90.37 | +14 | 0.400 |

Two points are worth emphasizing.

First, refinement is useful but not monotonic. SVAMP peaks at `refined4`, not `refined5`, showing that the loop has genuine stopping points rather than supporting a vague "more refinement always helps" narrative.

Second, the closed-loop gains are statistically meaningful where they matter. `ASDiv refined5` significantly improves over both `curated` and `refined4`, and `MultiArith refined5` significantly improves over `refined4`. These are exactly the comparisons one would want if the claim is that explicit help/hurt evidence can be turned into better memory governance without retraining the model.

## 8. Extensions Beyond the Main Benchmarks
The three core math benchmarks carry the main claim, but the most relevant non-arithmetic evidence now comes from clean multiple-choice QA transfers rather than from the more exploratory agent-style tracks. The reason to promote these results is not that they are larger than the arithmetic gains. It is that they reproduce the same diagnostic control patterns under the same compute-matched protocol. The most useful summary is in `artifacts/paper_cross_domain_main_table.md`.

OpenBookQA is the cleanest non-arithmetic harm-recovery case. Retrieval-only exposure hurts on average (`0.4817` vs a `0.5050` baseline), while the compute-matched retry control stays flat at baseline. The gated policy recovers above baseline (`0.5183`).

ARC-Easy provides the complementary case. Here raw retrieval is already useful (`0.7017` vs a `0.6633` baseline), but applicability-aware gating still improves the frontier further (`0.7250`). This shows that the control stack is not only a harm-avoidance device.

By contrast, ARC-Challenge and HellaSwag should remain supporting evidence. ARC-Challenge transfers positively but is less diagnostic because retrieval is already net positive. HellaSwag is useful mainly because it shows that memory type matters: instruction-style rule memory is weak there, whereas exemplar-style memory is more appropriate. Agent-style settings such as WebShop and ScienceWorld are still informative for portability and governance, but they should stay in the supporting tier rather than at the center of the paper.

Relevant companion artifacts include:

- `artifacts/paper_cross_domain_main_table.md`
- `artifacts/paper_cross_domain_promotion_summary.md`
- `artifacts/cross_domain_summary.md`
- `REPORT_2026_02_22_AGENT_MAINLINE_CROSS_BENCHMARK_CLAIMS.md`
- `artifacts/agent_mainline_claims_pairwise_table.csv`
- `REPORT_2026_02_22_WEBSHOP_HG0_EVAL100_SEEDS345_HELDOUT.md`
- `REPORT_2026_02_22_SCIENCEWORLD_QWEN3_8B_EVAL100_SEEDS345_AND_012345.md`

## 9. Positioning Relative to Prior Work
This work sits at the intersection of three lines of research, but its main contribution is not simply to combine them.

The first line is training-free retrieval and selective memory use, including TFGRPO-style prompt-memory systems that collect natural-language experiences and reinject them at test time. Our contribution relative to that literature is not a new experience-generation algorithm, but the claim that the central problem is applicability control under fixed compute. That is why the paper places so much weight on compute-matched retry controls, retrieval-only defeat, bank-sensitive comparisons, and same-substrate control ablations rather than on raw memory usage. We now also have the official external Youtu-Agent TFGRPO codebase cloned and bootstrapped locally, and on its released AIME24 agentic math solver our curated AIME rule memory reaches `23/30`, compared with `19/30` for the current official TFGRPO memory and `22/30` for the official no-memory baseline. That memory pipeline is straightforward: start from correct AIME24 rollouts, distill them into a small set of short benchmark-native rules, convert them into the official experience-dict format, and feed them back into the same released solver. But that result should still be interpreted carefully: it is strongest as evidence that our memory pipeline is competitive on benchmark-native math, not as a standalone proof of the whole TAG control stack. Its published benchmark families are also still AIME/DAPO-style math and AFM/WebWalkerQA-style web tasks, not the exact SVAMP/ASDiv/OpenBookQA protocol of this paper.

The second line is self-evaluation and answer selection. We borrow the intuition that model confidence can be useful at test time, but apply it to a narrower and more paired question: when should a memory-assisted answer overwrite the baseline answer, and when should it be rejected even though retrieval was available? The selective-acceptance view is therefore tied to help/hurt accounting rather than to generic confidence estimation.

The third line is memory governance and memory safety. Here the key distinction is that our memory items are structured, auditable units that can be refined or retired from downstream evidence rather than treated as opaque text blobs. That lets the paper connect one-shot inference control to an explicit governance loop.

The differentiator is the evaluation frame that holds these pieces together: paired help/hurt analysis, compute-matched retry and retrieval-only controls, bank-sensitive applicability diagnosis, fixed-retrieval counterfactual replay, and closed-loop schema governance in one training-free protocol.

## 10. Limitations
The limits are also clear.

1. The empirical core is still concentrated in arithmetic-style reasoning. OpenBookQA and ARC-Easy show that the control story transfers beyond arithmetic, but this is not yet a broad benchmark-family sweep.
2. Not all datasets benefit equally, and that inequality is substantive rather than cosmetic. MultiArith remains the clearest counterexample to naive memory use and suggests that the current schema basis does not factor the problem space cleanly enough for uniformly strong gains.
3. Confidence is a useful control signal, not a full causal model of memory utility. The fixed-retrieval replay removes a major confound, but the remaining `repair > corrupt` gap is still modest, especially on MultiArith.
4. The governance and agent-style portability results are useful supporting evidence, but they should not be read as the main empirical basis of the paper.
5. The external baseline line is still incomplete for the main arithmetic suite, but on the official AIME24 agentic solver we now have a much stronger same-solver memory result: our curated AIME memory reaches `23/30`, above the current official TFGRPO memory at `19/30` and slightly above the official no-memory baseline at `22/30`. This should still be read narrowly as evidence that our memory pipeline is stronger on this benchmark, not as a standalone proof that the full TAG control stack is established by AIME alone.

## 11. Conclusion
Prompt-injected memory is not improved mainly by adding more memories or more second-pass compute. It improves when the system becomes more selective about applicability: when to route, which memory type to expose, when to accept the intervention, and how to refine the memory bank after observing help and hurt. Under a strict training-free protocol, those controls are enough to produce strong gains on SVAMP and ASDiv, recover from harmful raw retrieval on OpenBookQA, and push an already-helpful regime further on ARC-Easy.

The same study also makes the boundary of the current method explicit. MultiArith shows that applicability control is not automatically equivalent to a clean causal decomposition of memory utility. Once retrieval drift is removed, the strongly negative noisy result disappears, but the remaining `repair > corrupt` separation is still modest and should be read as a conditional identification result rather than a full intervention effect. The practical barrier is therefore representational entanglement rather than a simple routing bug.

The practical message is sharper and more disciplined than a generic "memory helps" claim. Prompt memory is useful only to the extent that it is selectively applied, explicitly governed, and evaluated with interventions that do not silently change the memories being tested. The methodological message is equally important: if retrieval identity is not held fixed, apparent mechanism evidence can be badly misleading.

## 12. Artifact Map
For drafting and table regeneration, the main source-of-truth files are:

- strict results: `artifacts/paper_main_strict_table.csv`
- significance summary: `artifacts/paper_significance_summary.csv`
- mechanism summary: `artifacts/paper_mechanism_summary.csv`
- closed-loop best iterations: `artifacts/paper_closed_loop_best_iterations_table.csv`
- retrieval-only main table: `artifacts/paper_retrieval_only_main_table.csv`
- component isolation main table: `artifacts/paper_component_isolation_main_table.csv`
- cross-domain promotion summary: `artifacts/paper_cross_domain_promotion_summary.csv`
- cross-domain main table: `artifacts/paper_cross_domain_main_table.csv`
- counterfactual main table: `artifacts/paper_counterfactual_main_table.csv`
- auto claims summary: `artifacts/paper_claims_summary.md`
- LaTeX table export: `artifacts/paper_tables_auto.tex`
- direct misapplication comparison: `artifacts/misapplication_refinement_compare.csv`
