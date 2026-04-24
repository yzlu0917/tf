# Static to Dynamic Experience Governance

## Goal

Describe a low-risk transition path from the current static memory-governed TAG setup to a TF-GRPO-style dynamic experience-governance regime without contaminating the current supplement mainline.

## Why Not Jump Directly to Online Dynamic Memory

Directly updating memory during evaluation creates four confounds at once:

- routing changes
- memory content changes
- acceptance changes
- possible data leakage across `dev` and `test`

For the current supplement, this would make it hard to attribute any gain to:

- extra decoding
- better retrieval
- better memory content
- stronger base model

So the recommended path is gradual:

1. static curated memory
2. refined static curated memory
3. offline learned frozen memory
4. curated offline learned memory
5. shadow dynamic updates
6. online dynamic memory

## Stage 0: Current Static Curated Memory

This is the current mainline.

Characteristics:

- memory is handwritten or manually curated
- prompts, rubric, and memory bank are frozen
- `Baseline / Retry / TAG` are compared under paired evaluation

What it answers well:

- does memory help at all
- is gain just extra decoding
- is routing useful

Current limitation:

- memory coverage and specificity are bottlenecks

## Stage 1: Refined Static Curated Memory

This is the safest next step after the current diagnosis.

Characteristics:

- still frozen at evaluation time
- old bank remains untouched
- new bank is versioned separately
- changes target observed failure modes only

What to add:

- more specific path-parameter rules
- more specific route-level error memories
- exemplar variants for frequent failure modes
- better applicability cues

What it answers:

- whether stronger governance of static experience improves utility before introducing learning

## Stage 2: Offline Learned Frozen Memory

This is the first real bridge toward dynamic governance.

Characteristics:

- use a train-only split to generate candidate experiences
- derive winner/loser signals from the frozen scorer
- extract experiences offline
- freeze the resulting memory before `dev/test` evaluation

This is the recommended first TF-GRPO-like bridge because:

- memory is learned from data
- evaluation is still stable and paired
- no online contamination occurs

Recommended flow:

1. build `bridge_train_memory.jsonl`
2. generate multiple candidate suites per sample
3. score candidates with the frozen rubric
4. extract one or a few generalized experiences per winner/loser contrast
5. deduplicate and freeze the bank
6. run `Baseline / Retry / TAG-static / TAG-dyn-frozen`

## Stage 3: Curated Offline Learned Memory

At this stage, the memory source is learned, but governance is still strong.

Characteristics:

- generated experiences are filtered, deduplicated, and rewritten if needed
- each memory gets schema-like applicability cues
- low-quality or overfit experiences are retired before evaluation

This stage usually gives the best tradeoff between:

- interpretability
- reproducibility
- improved specificity

Good governance operations here:

- add
- merge
- rewrite
- retire
- blacklist

## Stage 4: Shadow Dynamic Updates

This is the first online-like stage, but still not fully online.

Characteristics:

- evaluation uses a frozen bank
- help/hurt statistics are collected in parallel
- candidate new experiences are written to a shadow bank
- shadow updates are not fed back into the same evaluation run

Why this stage matters:

- it lets you test the update policy without destabilizing current metrics
- it surfaces whether the online learner is generating useful experiences at all

What it answers:

- if we were to update online, would the proposed updates look helpful or noisy

## Stage 5: Online Dynamic Memory

Only move here after the shadow stage is stable.

Characteristics:

- memory updates happen between batches or episodes
- retrieval sees the updated bank in subsequent runs
- governance must include strict versioning and rollback

Minimum controls required:

- train/dev/test separation
- update logs
- memory version ids
- retired-memory tracking
- per-update help/hurt accounting
- rollback when new memory causes harm

Without these controls, online dynamic memory is too hard to interpret.

## Recommended Transition for This Project

For the current supplement, the safest path is:

1. keep the current static mainline as the paper-aligned reference
2. add refined static memory as a separate versioned branch
3. build an offline learned frozen-memory bridge
4. optionally curate that bridge bank
5. only then consider shadow or online updates

## What Can Be Reused Across the Transition

These modules can mostly stay unchanged:

- prompt templates
- second-pass mechanism
- route / accept-rollback logic
- scorer
- paired comparison
- per-sample help/hurt accounting

The main thing that changes over time is:

- the memory source

## Practical Rule of Thumb

If a new stage changes both memory contents and evaluation-time dynamics at once, it is too large a jump.

The safer principle is:

- change one layer at a time
- keep everything else frozen
- verify paired utility before moving to the next layer
