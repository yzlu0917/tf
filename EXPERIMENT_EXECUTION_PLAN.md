# Experiment Execution Plan for Best-Paper Push

## Objective
This document converts [PAPER_BESTPAPER_STRATEGY.md](/cephfs/luyanzhen/research/PAPER_BESTPAPER_STRATEGY.md) into an execution plan.

The target claim is:

**Under a fixed second-pass budget, negative transfer in prompt-injected memory is primarily controlled by applicability rather than retrieval exposure alone, and applicability can be measured and controlled at test time without weight updates.**

The plan below is designed to determine whether that claim can be elevated to a top-tier paper claim or whether the paper should be scoped down.

## Decision rule
There are only two acceptable outcomes from this plan:

1. The evidence becomes strong enough to support a broad conceptual paper.
2. The evidence stays mixed, and the paper is intentionally narrowed into a strong but more modest systems paper.

The bad outcome is to keep a broad claim without running the experiments that would actually justify it.

## Core workstreams
The execution plan is split into five mandatory workstreams and two optional ones.

### Mandatory workstreams
1. Cross-domain validation
2. Counterfactual applicability intervention
3. Retrieval-only explanation defeat
4. Model-family robustness
5. Component isolation

### Optional workstreams
1. Governance case study
2. Portability appendix

## Workstream 1: Cross-domain validation
### Purpose
Test whether the main applicability thesis survives outside the current arithmetic-heavy core.

### Claim tested
The paper is not just about a narrow arithmetic quirk; the applicability framing remains useful in at least one additional task family.

### Required design
- Run the full locked protocol on at least `2` non-arithmetic benchmarks.
- Keep the following fixed relative to the core paper:
  - fit/test separation
  - compute-matched retry control
  - paired evaluation
  - same routing and selective-acceptance logic
- Report the same metrics:
  - accuracy or task success
  - calls/query
  - help/hurt
  - paired significance where meaningful

### Minimum acceptable result
- At least `1` non-arithmetic benchmark must preserve the qualitative thesis:
  - retry-only stays weak or flat
  - applicability-aware control improves the frontier or clearly reduces hurt
- The second benchmark may be mixed, but it must still be interpretable under the same framework.

### Failure meaning
If both non-arithmetic benchmarks fail to preserve the diagnosis, the main paper should not sell a broad conceptual claim. It should become an arithmetic-centered paper with transfer as negative or mixed evidence.

### Outputs
- `artifacts/` main table in the same format as the arithmetic results
- one compact cross-domain summary table for the paper
- one appendix table with full paired stats

### Main-paper status
- If successful: main text
- If mixed: appendix or short transfer section only

## Workstream 2: Counterfactual applicability intervention
### Purpose
Turn the mechanism argument from correlation toward causal evidence.

### Claim tested
Holding retrieval and compute fixed, changing only applicability conditions changes help/hurt in the predicted direction.

### Required design
- Start with a fixed set of retrieved memories for each query.
- Construct explicit counterfactual edits to memory applicability conditions:
  - `repair`: make `WHEN/NOT` conditions more appropriate
  - `corrupt`: make `WHEN/NOT` conditions less appropriate
- Do not change:
  - retrieved memory identities
  - number of second-pass calls
  - base model
  - prompt family
- Evaluate on at least `2` domains if possible.

### Minimum acceptable result
- `repair` should reduce hurt and/or increase help relative to the original memory.
- `corrupt` should increase hurt and/or reduce help relative to the original memory.
- The direction should be consistent enough that a reviewer cannot dismiss it as noise.

### Current status
- A first full-retrieval `repair/corrupt` intervention has already been run and should now be treated only as a diagnostic anti-example.
- That noisy intervention produced negative results, but retrieval identity changed substantially, so it does not isolate applicability.
- A clean fixed-retrieval replay has now been implemented and run. Under fixed retrieval, the sign flips from negative to modestly positive on the completed datasets, which means the old negative result was heavily confounded by retrieval drift.
- The remaining gap is that `repair` is only modestly better than `corrupt`; this is enough to justify the disentanglement claim, but not yet enough for a best-paper-level causal mechanism claim.

### Failure meaning
If applicability edits do not move outcomes while retrieval is held fixed, the mechanism claim is much weaker. The paper can still claim a useful control stack, but not a strong conceptual account of failure.

In the current project state, that decision rule should be interpreted more precisely:

- if fixed-retrieval replay remains positive or neutral while the noisy intervention is negative, the paper should explicitly argue that retrieval/applicability entanglement is a central methodological pitfall;
- if future edit-spec revisions still fail to widen the `repair > corrupt` gap under fixed retrieval, the paper should scope the causal claim down and present the counterfactual section as partial evidence plus a methodological caution.

### Outputs
- one main counterfactual result table
- one case-study figure with concrete schema edits
- one paired compare file with help/hurt deltas

### Main-paper status
- Mandatory main-text figure or table if successful

## Workstream 3: Defeat the retrieval-only explanation
### Purpose
Prove that the method is not merely a more elaborate retrieval heuristic.

### Claim tested
Applicability-aware control beats retrieval-only alternatives under the same compute budget.

### Required baselines
- retrieval-score gating
- similarity reranking
- retrieval-only exposure without selective acceptance
- random compute-matched retry
- existing retry-only baseline

### Required design
- Same budget for all compared systems
- Same base model and prompt family
- Same retrieved candidate pool when possible

### Minimum acceptable result
- The full applicability-aware stack should outperform retrieval-only baselines on the main favorable datasets.
- At minimum, it must show lower hurt or better `Help - Hurt` under the same budget even when absolute accuracy is close.

### Failure meaning
If retrieval-only baselines match the system, then the paper is not about a new failure mechanism. It is about a particular retrieval-control recipe.

### Outputs
- one ablation table for main text
- one appendix table with full comparisons
- optional frontier plot

### Main-paper status
- Mandatory main-text comparison

## Workstream 4: Model-family robustness
### Purpose
Reduce the risk that the results are calibration-specific.

### Claim tested
The qualitative findings survive beyond a single model family or prompt family.

### Required design
- Repeat the locked protocol with at least one additional model family or prompt family.
- Reproduce the main arithmetic table, focusing on:
  - SVAMP gain
  - ASDiv gain
  - flat retry control
  - harmful exemplar behavior on MultiArith

### Minimum acceptable result
- Exact numbers need not match.
- The qualitative ordering should remain:
  - strong positive regime on favorable datasets
  - weak retry-only explanation
  - fragile or harmful wrong-bank regime on MultiArith or equivalent

### Failure meaning
If the pattern disappears completely under a second model family, the claim must be reduced to a model-specific empirical observation.

### Outputs
- one robustness summary table
- one appendix table with detailed per-dataset numbers

### Main-paper status
- Main text if successful
- Appendix if only partially successful

## Workstream 5: Component isolation
### Purpose
Identify which conceptual layer does the real work.

### Claim tested
The gains are not just due to one generic extra-control trick; routing, selective acceptance, bank selection, and governance contribute in distinct ways.

### Required variants
- baseline
- retry-only
- routing only
- selective acceptance only
- bank selection only
- routing + selective acceptance
- full stack
- full stack + governance

### Required design
- Exactly matched compute budget where possible
- Same evaluation slice and seeds
- Same memory banks

### Minimum acceptable result
- There should be a clean pattern showing that:
  - routing alone is not enough
  - selective acceptance matters materially
  - bank selection explains part of cross-dataset differences
  - governance matters beyond one-shot inference

### Failure meaning
If one trivial subcomponent explains almost all the gain, the paper should simplify its conceptual claim around that component instead of selling the full stack.

### Outputs
- one main ablation table
- one appendix table with all component variants

### Main-paper status
- Mandatory main-text table

## Optional Workstream 6: Governance case study
### Purpose
Make governance legible and reviewer-friendly.

### Required design
- Pick one hurt-heavy memory item or schema family.
- Show:
  - the original schema
  - the evidence of hurt
  - the edited schema
  - the before/after downstream effect

### Value
This is the cleanest way to stop governance from reading like iteration mining.

### Main-paper status
- Recommended short subsection or figure

## Optional Workstream 7: Portability appendix
### Purpose
Keep agent evidence useful without letting it hijack the paper.

### Required design
- Summarize only the cleanest portability findings.
- Keep exploratory or mixed results in appendix.

### Value
This supports ambition without contaminating the main claim.

## Killer figure specification
The paper needs one figure that alone can justify the title.

### Figure concept
`retrieval relevance × applicability score` map

### Axes
- x-axis: retrieval relevance or similarity score
- y-axis: applicability score or schema-derived applicability confidence

### Marking
- point color: `help`, `hurt`, `neutral`
- optional outline or symbol: bank type
- overlay: selective-acceptance decision boundary

### Desired visual story
- high retrieval relevance but low applicability should contain many hurt cases
- high applicability should separate safer/helpful regions
- the acceptance boundary should visibly reject many hurt-heavy regions

### Backup companion panel
Fixed-budget frontier:
- baseline
- retry-only
- retrieval-only
- routing-only
- routing + selective acceptance
- full stack
- full stack + governance

## Paper mapping
This section maps each workstream to the eventual paper.

### Main paper must include
- Workstream 2 if successful
- Workstream 3
- Workstream 5
- Workstream 1 or Workstream 4, ideally both
- killer figure

### Main paper may include
- Governance case study
- one compact transfer section

### Appendix should include
- threshold sweeps
- additional seeds
- extra benchmark diagnostics
- extended portability results
- artifact inventories

## Sequencing
This is the order that minimizes wasted effort.

### Phase 1: determine whether the big claim is even alive
1. Workstream 3: retrieval-only baselines
2. Workstream 5: component isolation
3. Workstream 2: counterfactual applicability intervention

If these fail, stop selling a conceptual paper.

### Phase 2: determine breadth
4. Workstream 1: cross-domain validation
5. Workstream 4: model-family robustness

If these fail badly, narrow the paper.

### Phase 3: package
6. Governance case study
7. Portability appendix
8. killer figure production

## Pass/fail thresholds for paper positioning
Use this table to decide the submission posture.

### Best-paper push remains alive if
- counterfactual applicability intervention works cleanly
- retrieval-only explanations are clearly beaten
- at least one non-arithmetic domain supports the same diagnosis
- the main qualitative pattern survives a second model family

### Strong regular NeurIPS paper if
- arithmetic results remain strong
- component isolation is clear
- but cross-domain or model-family evidence is mixed

### Scope down further if
- applicability counterfactuals are weak
- retrieval-only baselines match the method
- or second-model robustness collapses

## Final reminder
Do not rewrite the paper as if the best-paper claim is already earned.

Run the plan, then let the evidence decide whether the project is:

- a conceptual paper about applicability-controlled prompt memory, or
- a strong but narrower training-free control paper.
