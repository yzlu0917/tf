# Best-Paper Strategy for Prompt-Injected Memory

## Goal
This document is not a paper draft. It is the strategy for turning the current project into something that could plausibly compete at the top end of NeurIPS rather than merely clear the submission bar.

## Honest starting point
The current project already has a real idea:

- prompt-injected memory often fails through negative transfer;
- fixed extra compute alone does not explain the gains;
- training-free controls can improve outcomes by routing memory selectively, accepting it selectively, and refining the memory bank from evidence.

That is good. It is not yet a best-paper story.

Right now the work still reads like:

- an interesting training-free control stack;
- with strong wins on two arithmetic benchmarks;
- mixed evidence on a third benchmark;
- and exploratory portability results outside the main domain.

That profile can support a solid paper. It does not yet support a "this redefines how people should think about prompt memory" paper.

## The only thesis worth pushing
If this project is going to reach for a best-paper bar, it should center on one thesis only:

**Negative transfer in prompt-injected memory is governed primarily by applicability, not by retrieval exposure alone, and applicability can be measured and controlled at test time without weight updates.**

This is the thesis to optimize for. Everything else is secondary.

The paper should not try to co-headline:

- routing;
- acceptance;
- governance;
- rule vs exemplar routing;
- agent transfer;
- and many benchmark-specific implementation stories.

Those are ingredients. They are not the headline.

## What would make this thesis feel best-paper level
The thesis becomes top-tier only if the paper does all four of the following.

1. It introduces a crisp problem definition that other people will reuse.
The reusable concept is not "our pipeline." It is something like:
`applicability-controlled prompt memory` or `negative-transfer-aware prompt memory`.

2. It gives a clean evaluation frame.
This frame should make future work comparable:
- fixed second-pass budget;
- paired help/hurt accounting;
- compute-matched retry control;
- explicit separation between retrieval match, applicability, and utility.

3. It shows evidence that changes how the reader thinks.
The key intellectual move is:
`retrieval match != applicability != utility`.
If one figure can make this obvious, the paper becomes much stronger.

4. It shows that the insight is not a narrow artifact of one benchmark.
Arithmetic can remain the main testbed, but there must be at least one additional domain or task family where the same diagnosis still matters.

## Current strongest evidence
The current source-of-truth tables support these claims:

- SVAMP: baseline `0.7400` to best `0.8100`, delta `+0.0700`, retry unchanged.
- ASDiv: baseline `0.7750` to best `0.8517`, delta `+0.0767`, retry unchanged.
- MultiArith: best rule policy is only `+0.0130` and not significant, while exemplar use is significantly harmful.
- Closed-loop governance improves selected settings relative to weaker bank versions.

The best use of these results is not to oversell generality. It is to show:

- strong wins exist;
- naive memory can be harmful;
- compute alone does not explain gains;
- the sign and magnitude of utility depend on applicability.

The latest counterfactual readout sharpens this substantially.

- A first `repair/corrupt` intervention that reran full retrieval produced strongly negative results on both `ASDiv` and `MultiArith`.
- That result is now known to be methodologically invalid as a causal mechanism test, because retrieval identity changed dramatically during the intervention (`same_retrieval` near `0.01` on ASDiv and only `0.25-0.57` on MultiArith).
- Once the intervention was rerun under a clean `fixed-retrieval replay`, the sign flipped:
  - `ASDiv`: `repair +0.0133`, `corrupt +0.0033`
  - `MultiArith`: `repair +0.0111`, `corrupt +0.0056`
- In the clean replay, retrieval identity is exactly fixed (`same_retrieval = 1.0`), so the earlier negative result should be treated as evidence of retrieval confounding, not as evidence against the applicability thesis.

The implication is important: the project now has evidence that the retrieval-vs-applicability distinction is real, but it still does **not** have a decisive causal separation between `repair` and `corrupt`. The current edit specs move outcomes in the right direction only modestly, and `corrupt` remains too close to `repair` to support a best-paper-level mechanism claim by itself.

## What must be cut from the main story
If the goal is best-paper level clarity, the following must not sit in the center of the paper:

- long version-by-version policy histories;
- benchmark-specific tuning narratives;
- detailed agent logs;
- artifact manifests;
- anything that reads like internal lab bookkeeping.

The current agent bridge material is valuable, but it should be treated as one short transfer section or appendix evidence, not as the main body.

## Best-paper section architecture
Use this section order unless new evidence forces a different center of gravity.

1. Introduction
Problem, failure mode, gap in prior work, thesis, contributions.

2. Applicability-Controlled Prompt Memory
Define retrieval match, applicability, utility, help, hurt, and compute-matched control.
This section should coin the reusable framing.

3. Method
One clean pipeline figure or algorithm:
- baseline prediction;
- uncertainty-based routing;
- memory-bank exposure;
- selective acceptance;
- optional governance update.

4. Experimental Setup
Model family, prompting, memory bank construction, retrieval setup, confidence definition, threshold fitting, paired testing, datasets, and baselines.

5. Main Results
One main table plus three takeaways:
- strong wins on two datasets;
- compute-matched retry is flat;
- wrong memory policy can be harmful.

6. Mechanism Results
This section must carry the intellectual weight of the paper:
- usefulness by bank and dataset;
- confidence separation of help vs hurt;
- applicability-violation diagnostics;
- one figure that separates retrieval from applicability from utility.

7. Governance Results
Short, focused, and causal-looking:
- before refinement;
- after refinement;
- what evidence triggered the change;
- what changed downstream.

8. Transfer Beyond Arithmetic
One compact section only.
If the evidence stays mixed, say so.

9. Related Work
Contrastive prose, not category bullets.

10. Limitations and Broader Implications
Be direct about domain limits and the fact that confidence is a proxy.

## Must-run experiments before submission
These are the experiments most likely to change the paper's ceiling.

### Tier 1: non-negotiable
1. Cross-domain main-result replication.
Run the full locked protocol on at least two non-arithmetic benchmarks with the same fit/test separation, the same compute-matched retry control, and the same evaluation frame. If the core thesis only survives on SVAMP and ASDiv, the paper will read as a narrow benchmark story.

2. Fixed-retrieval, fixed-compute counterfactual applicability intervention.
Hold the retrieved memory set fixed. Then edit only the applicability conditions of the memory, ideally through explicit `repair` and `corrupt` counterfactual schema edits to `WHEN/NOT`. The goal is to show directional flips in help and hurt when applicability alone changes. This is the single most important experiment because it moves the mechanism claim from correlation toward causal evidence.

Status update:

- This experiment has now been implemented in a clean replay form.
- The main positive result is that fixing retrieval identity removes the spurious negative effect seen in the noisy intervention.
- The remaining gap is sharper `repair > corrupt` separation. That is the next immediate target.

3. Directly defeat the retrieval-only explanation.
Add stronger baselines that compete with the applicability thesis directly:
- retrieval-score gating;
- similarity reranking;
- random compute-matched retry;
- retrieval-only exposure without selective acceptance.
The current claim that the story is "not retrieval alone" becomes much stronger only if these baselines fail cleanly.

4. Second model-family robustness.
Repeat the main protocol with a different base model or prompt family. The key question is not just whether average gains remain positive, but whether the qualitative pattern survives:
- strong gains on the favorable datasets;
- flat retry controls;
- harmful wrong-bank behavior on the fragile dataset.
Without this, a reviewer can still dismiss the result as a calibration artifact.

5. Component isolation ablation under exactly matched budget.
Run:
- routing only;
- selective acceptance only;
- bank selection only;
- full stack;
- full stack plus governance.
Best-paper-level claims need more than "the whole system works." They need to show which conceptual layer actually matters.

### Tier 2: highly valuable
1. Governance as a clean before/after case study.
Replace "best iteration" storytelling with one auditable intervention: identify a hurt-heavy schema, edit its applicability condition, and show the downstream change.

2. Confidence robustness.
Show that the claim is not a single-threshold accident:
- threshold sweeps;
- stability bands;
- fit/test robustness across margins.

3. Human or LLM adjudication on a sample of help/hurt cases.
This would strengthen the claim that the diagnostic really tracks applicability failures rather than incidental confidence artifacts.

### Tier 3: optional
1. Agent-style transfer if it becomes clean enough.
2. More datasets within the same task family.
3. Cost-normalized frontier plots across more operating points.

## Killer figure
The paper needs one figure that a reviewer remembers.

The best candidate is a two-dimensional applicability map:

- x-axis: retrieval relevance or similarity score;
- y-axis: applicability score or schema-violation-derived applicability confidence;
- point color: `help`, `hurt`, or `neutral`;
- overlay: the selective-acceptance boundary used by the policy.

If the figure clearly shows a hurt-heavy region with high retrieval relevance but low applicability, it will make the core thesis visually obvious: retrieval match is not the same thing as safe or useful memory use.

An optional companion panel can show the fixed-budget frontier:
- baseline;
- retry-only;
- retrieval-only;
- routing-only;
- routing plus selective acceptance;
- full stack with governance.

## Evidence needed to upgrade the claim
To move from "interesting systems paper" to "major conceptual contribution," the paper needs to prove at least three things together:

1. Applicability is not just another name for retrieval quality.
2. The same applicability framing predicts both gains and failures.
3. Training-free control of applicability produces robust improvement under a locked budget and a reusable evaluation protocol.

The single most valuable piece of evidence would be a cross-domain, fixed-retrieval, fixed-compute counterfactual schema-edit experiment showing that repairing applicability conditions systematically converts harmful interventions into helpful ones. If that lands cleanly, the paper stops being just a good system and starts making a conceptual statement about prompt-memory failure mechanisms.

The project is now one step closer than before, but not there yet. The clean fixed-retrieval replay has established that the old negative intervention was confounded. What it has **not** yet established is a strong enough directional gap between `repair` and `corrupt` to make the mechanism claim feel unavoidable.

## Writing policy for the next draft
When rewriting the next full draft:

- one claim per section;
- no long benchmark diaries;
- no version-name archaeology in the main text;
- no artifact inventories beyond a short reproducibility statement;
- every result paragraph must answer "what does this change in the reader's mental model?"

## Concrete next steps
1. Decide the non-arithmetic validation benchmark to promote into the main paper.
2. Tighten the fixed-retrieval applicability edit specs so that `repair` and `corrupt` diverge more strongly under the clean replay.
3. Prepare one clean ablation table: routing only, acceptance only, governance only, full method.
4. Replace the current "best iteration" governance story with one auditable before/after case study.
5. Rewrite the paper around the new section architecture using the clean counterfactual evidence, not the noisy intervention result.
