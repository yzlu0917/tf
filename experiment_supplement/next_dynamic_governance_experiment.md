# Next Experiment Design: From Static Governance to Paper-Aligned Dynamic Governance

## 1. Why This Is the Correct Next Step

The completed static-governance experiment has already established the following on the frozen `test100` API test generation split:

- `Baseline`: `Acc = 0.78`, `Score = 94.0392`
- `Retry`: `Acc = 0.78`, `Score = 94.0517`, `Calls/Q = 1.26`
- `TAG-refined-static`: `Acc = 0.80`, `Score = 94.2058`, `Calls/Q = 1.26`

This means the current supplement has already answered the static-governance question:

- the gain is not well explained by "decode once more"
- more specific experience governance improves quality at near compute-matched cost

What is still missing relative to `papers/2510.08191.pdf` is **not** another round of static bank refinement. The missing component is:

- a **learned experience library**
- updated over **multiple epochs**
- using **group-relative comparison of rollouts**
- and then evaluated as a **frozen learned token prior / memory source**

That is the dynamic piece from the paper that should come next.

## 2. What The Paper Actually Adds Beyond Static Memory

After re-reading `2510.08191.pdf`, the core mechanism of Training-Free GRPO is:

1. keep the base model frozen
2. maintain an external experience library `E`
3. for each query, generate a group of rollouts `G`
4. compute rewards for the group
5. only when the group has both winners and losers, distill a **semantic group advantage**
6. update `E` using textual operations:
   - `add`
   - `delete`
   - `modify`
   - `keep`
7. repeat this over multiple epochs
8. evaluate with the learned experience library on held-out tasks

The paper also highlights three important ablations:

- directly generated experiences are not enough
- removing group comparison hurts
- removing ground truth can still work, but usually underperforms the full method

Therefore, the next experiment should test the **source and learning protocol of memory**, not merely memory retrieval or prompt wording.

## 3. The Gap Between The Current Supplement And The Paper

The current API supplement already has:

- frozen base model
- spec-derived reward / scoring
- routed second pass
- refined static memory
- compute-matched `Retry`

But it still does **not** have:

- multi-epoch learning of experiences from a training split
- group-relative rollout comparison during memory construction
- experience update operations (`add/delete/modify/keep`)
- a control for directly generated experiences
- a control for `group_size = 1`
- a control for no-ground-truth reward guidance

So the next experiment should be designed to fill exactly that gap.

## 4. Recommended Next Experiment

### Name

`TF-GRPO API Bridge: Offline Learned Frozen Memory`

### Core Question

On the same API test generation task, does a **paper-style learned experience library** outperform:

- `Baseline`
- compute-matched `Retry`
- the current `TAG-refined-static`
- directly generated experiences

### High-Level Principle

Do **not** jump directly to online memory updates during evaluation.

Instead:

- learn the experience library **offline**
- freeze it
- then evaluate on a held-out split

This is the cleanest bridge from static governance to paper-aligned dynamic governance.

## 5. Proposed Data Split

Current dataset status:

- total usable operations: `221`
- current static `dev`: `40`
- current static `test`: `100`
- remaining unused operations: `81`

Recommended reuse:

- `bridge_train_memory.jsonl`: the remaining `81` unused operations
- `bridge_dev_route.jsonl`: reuse current `dev.jsonl` (`40`) for route/retrieval sanity checks if needed
- `bridge_test_holdout.jsonl`: reuse current frozen `test.jsonl` (`100`) as the held-out evaluation split

Reason:

- this keeps the already-reported static `test100` result intact
- it gives a clean training source for learned experiences
- it preserves a realistic held-out evaluation

## 6. Methods To Compare

### Main Table

The next main table should compare:

1. `Baseline`
2. `Retry`
3. `TAG-static`
4. `TAG-dyn-frozen`

Where:

- `TAG-static` = the current best static refined memory branch
- `TAG-dyn-frozen` = the same TAG route/retrieval/accept framework, but replacing the static bank with a learned frozen bank

This preserves the current supplement structure while changing only the **memory source**.

### Required Ablation Table

Add one ablation table with:

1. `TAG-direct-generated`
2. `TAG-dyn-no-gt`
3. `TAG-dyn-g1`
4. `TAG-dyn-frozen`

Interpretation:

- `TAG-direct-generated`
  - same number of memory items as the learned bank
  - but generated directly from training samples without group comparison or iterative optimization
  - this is the API-task analogue of the paper's "directly generated experiences" control

- `TAG-dyn-no-gt`
  - experience learning without relying on silver-ground-truth reward beyond relative rollout comparison
  - this is the API-task analogue of the paper's "without ground truths" setting

- `TAG-dyn-g1`
  - same pipeline, but `group_size = 1`
  - this isolates the value of group-relative comparison

- `TAG-dyn-frozen`
  - full paper-aligned variant

## 7. Learning Protocol For The Dynamic Bank

### 7.1 Policy During Learning

During experience learning, use:

- the same base model as the current test branch (`Qwen3.5-35B-A3B`)
- the same structured output schema
- the same scorer

But do **not** use the full routed TAG test-time protocol during learning.

Instead, learn experiences from direct grouped rollouts:

- policy is `pi(y | q, E)`
- `E` starts empty
- no online test-time updates

This is closer to the actual paper mechanism.

### 7.2 Rollout Group

Recommended initial setting:

- `epochs = 3`
- `group_size = 4`
- `temperature = 0.7`
- `top_p = 0.95`

Reason:

- paper uses multi-epoch group learning
- API generation is heavier than math reasoning
- `group_size = 4` is a safer compute compromise than immediately copying `5`

### 7.3 Reward

Use the existing scorer as the reward source.

For each rollout, define:

- primary scalar reward = `score`

And optionally use lexicographic tie-breaking by:

1. `valid_json`
2. `fatal_hallucination_count`
3. `missing_required_categories`
4. `score`

This keeps the reward aligned with the current supplement and avoids inventing a new objective.

### 7.4 Semantic Group Advantage

Only generate an experience candidate when the group contains both better and worse rollouts.

For each eligible query:

1. summarize each rollout's strengths / weaknesses
2. compare the winner(s) and loser(s)
3. extract one concise transferable experience

The extracted experience should be short and action-oriented, for example:

- when a path parameter is required, keep the route template intact and express a negative case through parameter corruption or an empty path value rather than removing the segment
- for POST operations with documented `400/401/403`, keep the happy-path body valid before constructing invalid-field negatives

### 7.5 Experience Update Operations

At the end of each batch or epoch, ask the LLM to update the library through one of:

- `add`
- `delete`
- `modify`
- `keep`

The output of this update stage should be a frozen JSONL bank compatible with the current TAG retrieval code.

## 8. Experience Format

Convert learned experiences into the same schema already used by the supplement:

```json
{
  "memory_id": "dyn_rule_001",
  "type": "rule | error | exemplar",
  "content": "string",
  "applicability_cues": ["string"],
  "stats": {
    "used": 0,
    "help": 0,
    "hurt": 0,
    "neutral": 0
  }
}
```

For the first dynamic experiment, prioritize:

- `rule`
- `error`

and only add `exemplar` if it clearly improves retrieval quality without causing leakage.

## 9. Evaluation Protocol

### 9.1 What Stays Frozen

For the held-out comparison, keep fixed:

- model
- prompts
- schema
- scorer
- `tau`
- `top_k`
- `max_tokens`
- route / accept logic

This means the only changing factor in the bridge main comparison is the **memory source**.

### 9.2 Main Metrics

Keep the same test metrics:

- `Acc`
- `Score`
- `Calls/Q`
- `Help`
- `Hurt`
- `Help-Hurt`

And diagnostics:

- `route volume`
- `acceptance volume`
- `invalid JSON rate`
- `hallucination count`

## 10. Success Criteria

The next experiment should be considered successful if:

1. `TAG-dyn-frozen > TAG-static` on at least one of:
   - `Acc`
   - `Score`
   - `Help-Hurt`
2. `TAG-dyn-frozen > Retry` remains true at similar `Calls/Q`
3. `TAG-direct-generated` does **not** match the full learned bank
4. `TAG-dyn-g1` underperforms the full group version

If these hold, then the paper-aligned dynamic claim becomes much stronger:

- not only does experience help
- but **learned** experience helps more than static or directly generated experience
- and the gain depends on group-relative optimization

## 11. What Not To Do

Do not immediately do:

- online updates on the held-out `test100`
- updating the memory bank during evaluation
- mixing new train samples into current `test100`
- changing prompt or rubric together with memory learning

These changes would make the result much harder to interpret.

## 12. Concrete Implementation Plan

### New Artifacts

Recommended new paths:

- `data/processed/bridge_train_memory.jsonl`
- `memory_bank_bridge/direct_generated.jsonl`
- `memory_bank_bridge/tfgrpo_dyn_epoch3.jsonl`
- `runs/bridge_test100_35b_dynamic/*`
- `results/bridge_test100_35b_dynamic/*`

### New Scripts

Recommended new scripts:

- `scripts/build_bridge_train_split.py`
- `scripts/train_api_tfgrpo_memory.py`
- `scripts/convert_tfgrpo_experiences_to_tag_memory.py`

### Reused Scripts

Keep reusing:

- `scripts/run_api_test_generation.py`
- `scripts/score_test_case_generation.py`
- `scripts/paired_compare_runs.py`

## 13. Final Recommendation

The next experiment should **not** be another round of static refinement and should **not** jump directly to online dynamic updates.

The correct next step is:

**learn a paper-style experience library offline on a dedicated training split, freeze it, and evaluate it as a drop-in replacement for the current static bank inside the existing TAG framework.**

This is the cleanest and strongest bridge from the completed static supplement to the dynamic-governance story implied by `2510.08191.pdf`.
