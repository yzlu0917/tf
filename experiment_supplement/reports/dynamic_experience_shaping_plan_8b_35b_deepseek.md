# Dynamic Experience-Shaping Plan (`8B -> 35B -> DeepSeek`)

## 1. Goal

Design a **paper-aligned dynamic experience-shaping track** that is closer to the self-updating experience library `E` in `2510.08191`, while staying compatible with the current API test-generation task.

The key objective is **not** to keep adding more targeted banks by hand.  
The key objective is to let the same frozen model:

1. generate grouped rollouts
2. expose winner/loser semantic differences
3. update the external experience library `E`
4. reuse the updated `E` in later learning epochs
5. freeze `E_final`
6. evaluate `E_final` on untouched holdout/test data

This plan is staged as:

- Stage A: `8B`
- Stage B: `35B`
- Stage C: `DeepSeek`

---

## 2. What Counts as “Experience Shaping”

For this project, “experience shaping” means:

- the library is **not** a fixed static bank
- the library is **not** just a one-shot distilled frozen bank
- the library is updated across epochs through operations such as:
  - `add`
  - `modify`
  - `keep`
  - `delete`

This makes the method closer to the paper’s spirit than the current one-shot `dyn-frozen` bridge.

### Canonical Branch

The canonical shaping branch must satisfy all of the following:

- same model learns and uses the library
- no model-weight updates
- train pool and holdout are leakage-free
- the library changes during the learning phase
- the final evaluation uses a frozen `E_final`
- no manual bank merge inside the canonical branch

### Supplementary Branch

These remain useful, but should stay outside the canonical shaping branch:

- targeted train slices made after repeated failure inspection
- heuristic patches made after looking at specific unresolved failures
- manual bank combination
- all-route upper-bound replay as the main reported result

Those are fine as diagnostics, but not as the main shaping result.

---

## 3. Core Difference from the Current Dynamic Bridge

The current main dynamic bridge is mostly:

- learn once on train pool
- freeze the learned bank
- evaluate on holdout

The planned shaping branch should become:

1. initialize `E_0`
2. run epoch `t`
3. gather group-relative advantages
4. update `E_t -> E_{t+1}`
5. use `E_{t+1}` inside later training rollouts
6. after the final epoch, freeze `E_final`
7. evaluate `E_final` on untouched holdout/test

So the main additional ingredient is:

- **within-training self-updating of `E`**

not just better one-shot extraction.

---

## 4. Required Infrastructure

Before the staged experiments, add one canonical shaping runner.

### New Runner

Recommended new script:

- `scripts/train_api_self_updating_memory.py`

It can reuse pieces from:

- `scripts/train_api_tfgrpo_memory.py`
- `scripts/convert_tfgrpo_experiences_to_tag_memory.py`

### Required Outputs

For each shaping run, write:

- `summary.json`
- `rollouts_epoch{t}.jsonl`
- `advantages_epoch{t}.jsonl`
- `ops_epoch{t}.jsonl`
- `memory_epoch{t}.jsonl`
- `memory_final.jsonl`
- `replay_config.json`

### Library Update Rule

Each epoch should:

1. sample grouped rollouts
2. score all rollouts with the frozen evaluator
3. identify winner/loser pairs only when advantage is non-zero
4. distill candidate experience(s)
5. update the current library with:
   - `add` if novel and useful
   - `modify` if near-duplicate but more specific
   - `keep` if duplicate
   - `delete` if old rule is dominated or low-value

### Freeze Rule

For holdout/test evaluation, use:

- only `memory_final.jsonl`

This keeps evaluation clean even though the learning phase is self-updating.

---

## 5. Shared Evaluation Protocol

All three stages (`8B`, `35B`, `DeepSeek`) should use the same comparison pattern.

### Main Comparisons

On each holdout:

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-dyn-frozen` (one-shot bridge baseline)
- `TAG-shaping-final`

### Diagnostics

Primary:

- `Acc`
- `Score`
- `Calls/Q`
- `Help-Hurt`
- `route_volume`
- `acceptance_volume`

Secondary:

- `n_groups_with_advantage`
- `n_learned_experiences`
- epoch-wise library size
- epoch-wise op breakdown

### Interpretation Rule

For canonical shaping success, the most important conditions are:

- `TAG-shaping-final > Retry`
- `TAG-shaping-final > TAG-static`
- ideally `TAG-shaping-final > TAG-dyn-frozen`

If `Score` improves but `Acc` does not, treat that as early evidence, not final evidence.

---

## 6. Stage A: `8B` Shaping Pilot

### Why Start Here

`8B` is already the cleanest place where dynamic bridge utility has appeared:

- `bridge_holdout6_after_light18`
- `TAG-dyn-frozen` already moved `Acc`

So `8B` is the right place to test whether self-updating shaping improves over one-shot frozen learning.

### Data

Recommended canonical train pool:

- start from `bridge_train_light18`
- optionally extend to `light24` only if the first shaping run is too sparse

Recommended holdout:

- first: `bridge_holdout6_after_light18`
- then, if successful: a second untouched harder holdout

### Configuration

- model: local `Qwen3-8B`
- `group_size = 6`
- `epochs = 3`
- `top_k = 3`
- keep current scorer and prompt fixed
- library initialized as empty or with a very small seed library

### Main Question

Does `8B` self-updating shaping beat the existing one-shot `light18 e2` bank?

### Success Criteria

Any one of:

- `Delta Acc > 0` vs `TAG-dyn-frozen`
- `Help-Hurt > 0` vs `TAG-dyn-frozen`
- strictly larger accepted-repair count with similar `Calls/Q`

### Failure Interpretation

If shaping does not beat one-shot `dyn-frozen`, check:

- too few advantage events
- overgrowth of generic rules
- epoch-to-epoch library drift

Do **not** jump to `DeepSeek` shaping before this stage is understood.

---

## 7. Stage B: `35B` Shaping

### Why Second

`35B` is important because:

- it is stronger than `8B`
- it aligns better with the stronger-base question
- but earlier results showed that strong baselines can saturate small holdouts

So the shaping branch for `35B` must use a more diagnostic holdout than the small early bridge slices.

### Data

Recommended train pool:

- `bridge_train_light18` as the base
- if sparse, extend to a balanced `light24/light30`

Recommended holdout:

- not `holdout6_after_light18`
- use a harder, leakage-free holdout with more body-writing and non-trivial failures

### Configuration

- model: local `Qwen3.5-35B-A3B`
- `group_size = 4`
- `epochs = 2`
- same scorer and prompt family

### Main Question

Can a self-updating `35B` library recover utility that was missing under the earlier flat `35B` dynamic bridge?

### Success Criteria

Same logic as Stage A:

- beat `Retry`
- beat `TAG-static`
- ideally beat one-shot `TAG-dyn-frozen`

### Special Warning

If `35B` still saturates the routed subset:

- do not interpret flat shaping as “dynamic governance fails”
- interpret it as “the current holdout is still under-diagnostic for this base model”

---

## 8. Stage C: `DeepSeek` Shaping

### Why Third

`DeepSeek` is the strongest and most expensive branch.

We already know:

- canonical `DeepSeek self-learned -> DeepSeek use` is feasible
- canonical branches on small holdouts saturate easily
- supplementary targeted and combined banks can recover utility on a harder holdout

So the shaping branch for `DeepSeek` should come only after the shaping infrastructure has been stabilized on `8B` and `35B`.

### Canonical Rule

For the canonical `DeepSeek` shaping branch:

- do **not** manually combine banks
- do **not** keep retargeting slices after every single failure
- do **not** use all-route as the primary reported setting

Instead:

- fix one train pool
- fix one harder holdout
- let `DeepSeek` self-update `E`
- freeze `E_final`
- evaluate

### Data

Canonical train pool:

- a balanced body-writing heavy pool
- not a hand-curated single-failure bank

Canonical holdout:

- a leakage-free harder holdout like the current `holdout9` style

### Configuration

- model: `DeepSeek v3.1`
- `group_size = 4`
- `epochs = 2`
- one fixed learner slice for the whole canonical run

### Main Question

Can canonical `DeepSeek` shaping beat:

- `Retry`
- `TAG-static`
- canonical one-shot `TAG-dyn-frozen`

without resorting to manual bank merges?

### Supplementary Continuation

The current:

- `targeted14`
- `postlistener12`
- `combined bank`

should be retained as supplementary diagnostics only.

They are useful for explaining failure-family overlap, but should not be mixed into the canonical shaping claim.

---

## 9. Recommended Execution Order

### Phase 0: Infra

1. Implement `train_api_self_updating_memory.py`
2. Log epoch-wise memory states and edit operations
3. Verify clean freeze/replay path with `memory_final.jsonl`

### Phase 1: `8B`

1. canonical shaping on `light18`
2. compare against one-shot `dyn-frozen`
3. expand only if needed

### Phase 2: `35B`

1. run shaping on a harder holdout
2. check whether shaping can create headroom where one-shot bridge was flat

### Phase 3: `DeepSeek`

1. run one canonical shaping branch
2. compare against prior DeepSeek canonical baselines
3. keep targeted/combined branches as appendix diagnostics

---

## 10. What Counts as Success

This plan is successful if, by the end:

1. we have one clean `8B` shaping result that improves over one-shot `dyn-frozen`
2. we have one `35B` shaping result on a diagnostic holdout
3. we have one canonical `DeepSeek` shaping result that is clearly separated from the manual supplementary branch

The plan does **not** require:

- every model to show a positive win
- the supplementary targeted branches to disappear

It only requires:

- the canonical shaping branch to be clearly defined
- the evaluation to stay leakage-free
- the boundary between canonical and supplementary evidence to remain explicit

---

## 11. Positioning in the Paper

If this plan works, the final paper positioning should be:

- **Static supplement mainline**
  - already strong, already paper-usable
- **Canonical dynamic shaping extension**
  - preferably led by `8B` and then scaled to `35B` / `DeepSeek`
- **Supplementary targeted diagnostics**
  - targeted learner slices
  - heuristic tweaks
  - combined bank analyses

This preserves both:

- methodological cleanliness
- practical insight into why and when dynamic governance works
