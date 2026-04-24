# Cross-Domain Promotion Plan

## Goal
Pick the non-arithmetic evidence that can best support the current paper thesis without diluting the main story.

The relevant question is not "which benchmark exists," but:

- which benchmark matches the paper's control story;
- which benchmark most clearly defeats the retry-only explanation;
- which benchmark is simple enough to fit into the main paper without turning the narrative into an agent-benchmark survey.

## Current candidates
Using [artifacts/cross_domain_summary.md](/cephfs/luyanzhen/research/artifacts/cross_domain_summary.md) and [artifacts/agent_mainline_claims_summary_with_webshop_v3_v4b_v4h_seeds012345678.md](/cephfs/luyanzhen/research/artifacts/agent_mainline_claims_summary_with_webshop_v3_v4b_v4h_seeds012345678.md):

### Strongest clean MCQA candidates
1. `OpenBookQA`
- baseline `0.5050`
- retrieval `0.4817`
- gate p35 `0.5183`
- retry baseline stays flat at `0.5050`

Why it matters:
- retrieval hurts on average;
- compute-matched retry does nothing;
- applicability-aware gating recovers to net-positive.

This is the cleanest non-arithmetic analogue of the paper's core diagnosis.

2. `ARC-Easy`
- baseline `0.6633`
- retrieval `0.7017`
- gate p35 `0.7250`
- retry baseline stays flat at `0.6633`

Why it matters:
- strong positive gain under the same control frame;
- easy to explain;
- still non-arithmetic.

Risk:
- it looks less like "negative transfer rescued by applicability" and more like "memory helps and gating helps more."

3. `ARC-Challenge`
- rule-memory transfer is surprisingly positive even cross-domain;
- exemplar line is mixed but still gives a positive gated point.

Why it matters:
- stronger difficulty than ARC-Easy;
- can show that the framework is not limited to arithmetic.

Risk:
- positive transfer is so strong that it weakens the "misapplication is central" narrative unless framed carefully.

### Useful but secondary
4. `HellaSwag (instruction / exemplar)`
- instruction-style retrieval hurts;
- gating reduces harm but stays near or slightly below baseline;
- exemplar memory is a better fit and gives a small positive gated point.

Why it matters:
- conceptually relevant;
- shows memory type matters.

Risk:
- too many moving parts: instruction memory vs exemplar memory vs choice-token confidence.
- better as appendix or short support section.

5. `WebShop`
- best paired result currently comes from `old -> v4b`:
  - `delta_acc = +0.0167`
  - `help-hurt = 15`
  - lower calls per query

Why it matters:
- strongest agent-style applied story;
- useful for selling governance and budget control.

Risk:
- too far from the single-shot QA core;
- reviewers may treat it as a separate systems story rather than evidence for the central mechanism claim.

6. `ScienceWorld`
- tiny positive accuracy movement;
- mostly a cost-efficiency result.

This should stay appendix-only.

## Recommendation
### Main-paper promotion
Promote these two non-arithmetic tracks:

1. `OpenBookQA`
- best "retrieval hurts, retry flat, applicability-aware control recovers" story.

2. `ARC-Easy`
- best clean positive frontier under the same protocol.

This pairing is strong because it shows both sides:
- one benchmark where raw retrieval is harmful and control is necessary;
- one benchmark where memory is broadly useful but applicability-aware control still improves the frontier.

### Supporting evidence only
- `ARC-Challenge`: short paragraph or appendix table
- `HellaSwag exemplar`: appendix / robustness note
- `WebShop`: supporting transfer section, not main conceptual evidence
- `ScienceWorld`: appendix only

## Paper integration
### If the thesis remains broad
Use one compact cross-domain table with:
- baseline
- retrieval-only
- compute-matched retry
- gated policy
- short note on whether the benchmark is a "harm-recovery" or "frontier-improvement" case

### If the thesis is narrowed
Use `OpenBookQA` only in the main text and push the rest to appendix.

## Bottom line
If only one non-arithmetic benchmark is promoted, it should be `OpenBookQA`.

If two are promoted, they should be:
- `OpenBookQA`
- `ARC-Easy`
