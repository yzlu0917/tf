# Best-Paper Stop Hook

## Intent
This file defines the working stop condition for the paper effort in this repository.

The default rule is:

**Do not treat the paper as done until the evidence is strong enough for a serious best-paper push, or until the evidence clearly forces a narrower claim and that narrower claim has been explicitly accepted.**

## Operational rule
For all future paper-facing work, do not stop at:

- superficial prose polish;
- a merely "submittable" draft;
- a draft whose central claim is broader than the evidence;
- a pipeline that works on only the currently favorable slices without the required stress tests.

## Allowed stopping conditions
Work may stop only if one of the following is true:

1. The best-paper path is empirically alive.
This requires, at minimum:
- the counterfactual applicability experiment works cleanly;
- retrieval-only explanations are directly beaten;
- component isolation is clear;
- at least one non-arithmetic domain supports the same diagnosis;
- the qualitative pattern survives a second model or prompt family.

2. The best-paper path is empirically dead.
This requires explicit evidence that one or more of the key mechanism claims fail under the execution plan, after which the paper must be deliberately rescoped rather than cosmetically polished.

3. An external hard blocker appears.
Examples:
- missing compute;
- unavailable datasets;
- unavailable model access;
- the user explicitly changes the goal.

## Governing documents
This stop hook is subordinate only to direct user instructions and should be read together with:

- [PAPER_BESTPAPER_STRATEGY.md](/cephfs/luyanzhen/research/PAPER_BESTPAPER_STRATEGY.md)
- [EXPERIMENT_EXECUTION_PLAN.md](/cephfs/luyanzhen/research/EXPERIMENT_EXECUTION_PLAN.md)

## Practical interpretation
The next actions should prioritize:

1. retrieval-only baselines
2. component isolation
3. counterfactual applicability intervention
4. cross-domain validation
5. model-family robustness

If these are not done, the paper is not finished.
