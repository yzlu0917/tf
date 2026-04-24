# Consolidated Report for the API Test-Generation Supplement (English)

## 1. Purpose

This report consolidates the major completed experiments in `experiment_supplement/`, covering:

- the static experience-governance mainline
- the offline learned-frozen dynamic bridge
- the `DeepSeek` stronger-model branch
- key failures, method boundaries, and practical lessons

Throughout the report, results are grouped into three categories:

- **Mainline**: evidence that can directly support the current paper supplement
- **Canonical Dynamic**: results most aligned with the dynamic-governance logic of `2510.08191`
- **Supplementary Diagnostic**: useful for understanding failures and method boundaries, but not suitable as primary evidence

---

## 2. Task and Evaluation Setup

### 2.1 Task

The task is:

- generate structured API automation test cases from `OpenAPI` specifications

The data is built mainly from `TM Forum` OpenAPI specs and converted into:

- operation-level samples
- structured prompt inputs
- spec-derived silver supervision

The most important fixed slices are:

- `data/processed/dev_light20.jsonl`
- `data/processed/dev.jsonl`
- `data/processed/test.jsonl`
- `data/processed/bridge_holdout6_after_light18.jsonl`
- `data/processed/bridge_holdout9_hard_after_light18.jsonl`

### 2.2 Methods

The evaluated methods include:

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-refined-static`
- `TAG-dyn-frozen`

Where:

- `Retry` is a compute-matched second pass with no memory
- `TAG` injects memory into the routed second pass
- `dyn-frozen` uses memory learned offline and frozen before holdout/test evaluation

### 2.3 Metrics

- `Acc`
  - strict pass/fail at the sample level
- `Score`
  - continuous quality score
- `Calls/Q`
  - average extra inference cost
- `Help-Hurt`
  - paired net-help count
- `acceptance_volume`
  - number of second passes that are actually accepted

### 2.4 Evaluation Boundary

The evaluator is:

- frozen ahead of time
- spec-driven
- weakly supervised / silver supervised

So these experiments are best interpreted as evidence about:

- mechanism-level comparisons
- whether memory governance beats compute-only retry

They are not the same as execution-level end-to-end validation of real automation scripts.

---

## 3. Overall Findings

### 3.1 Strongest Overall Conclusion

The strongest conclusion still comes from the static-governance mainline:

- on the formal `test100` split, `TAG-refined-static` beats both `Baseline` and compute-matched `Retry`
- so the gain is not explained by “just decoding one more time”; it comes from more specific experience governance

### 3.2 Current Dynamic-Governance Conclusion

Dynamic governance has now produced two levels of positive evidence:

- on the local `8B` bridge, there is a leakage-free `Acc` gain
- on the `DeepSeek` stronger-model side branch, a supplementary combined bank also yields an `Acc` gain on a harder holdout

But these two should not be treated equally:

- the `8B light18` result is the cleaner dynamic-bridge evidence
- the `DeepSeek combined bank` result is informative, but involves more manual intervention and should remain supplementary

---

## 4. Static Experience-Governance Mainline

### 4.1 Early 8B Calibration

On `dev_light20`, the main `Qwen3-8B` result was:

| Method | Acc | Score | Calls/Q | Interpretation |
|---|---:|---:|---:|---|
| Baseline | 0.50 | 82.0083 | 1.00 | weak baseline but usable chain |
| Retry | 0.50 | 82.0083 | 1.20 | no benefit from compute-only retry |
| TAG | 0.50 | 82.0708 | 1.20 | weak score-only positive signal |

Interpretation:

- `Retry` did nothing
- `TAG` showed early utility
- but it was not yet strong enough to move `Acc`

### 4.2 Stronger 35B Base Model

`Qwen3.5-35B-A3B` initially looked poor at `max_tokens=900`, but that was later identified as a token-budget confound.

After the clean rerun:

- `35B baseline @ max_tokens=1400`
  - `Acc=0.70`
  - `Score=96.9750`

Yet with the original generic memory:

- `Retry` stayed flat
- `TAG-static` stayed flat

This shows:

- a stronger base significantly improves the baseline
- but does not automatically unlock memory utility

### 4.3 Refined Static Memory

Replacing the generic static bank with a more specific refined bank finally unlocked utility.

#### `dev_light20`

- `35B baseline`: `Acc=0.70`, `Score=96.9750`
- `35B TAG-refined-static`: `Acc=0.75`, `Score=97.3917`

paired:

- `Delta Acc = +0.05`
- `Help-Hurt = +1`

#### `dev40`

- `Baseline`: `Acc=0.70`, `Score=92.6125`
- `Retry`: `Acc=0.70`, `Score=92.6125`
- `TAG-refined-static`: `Acc=0.725`, `Score=92.8208`

paired:

- `Baseline -> TAG`: `Delta Acc = +0.025`
- `Help-Hurt = +1`

#### `test100`

This is the key formal static result:

| Method | Acc | Score | Calls/Q | Help-Hurt vs Baseline |
|---|---:|---:|---:|---:|
| Baseline | 0.78 | 94.0392 | 1.00 | 0 |
| Retry | 0.78 | 94.0517 | 1.26 | 0 |
| TAG-refined-static | 0.80 | 94.2058 | 1.26 | +2 |

This is still the most important supplement result for the paper.

### 4.4 Static Mainline Charts

```mermaid
xychart-beta
  title "Static Mainline on test100: Accuracy"
  x-axis ["Baseline", "Retry", "TAG-refined-static"]
  y-axis "Acc" 0 --> 1
  bar [0.78, 0.78, 0.80]
```

```mermaid
xychart-beta
  title "Static Mainline on test100: Score"
  x-axis ["Baseline", "Retry", "TAG-refined-static"]
  y-axis "Score" 90 --> 95
  bar [94.0392, 94.0517, 94.2058]
```

### 4.5 Static Mainline Conclusion

- `Retry` is nearly useless
- `TAG-refined-static` beats both `Baseline` and `Retry` at similar extra call cost
- this is sufficient as the main experimental support for the current paper supplement

---

## 5. Dynamic Bridge Mainline (Local Models)

### 5.1 Goal

The dynamic bridge asks:

- can the experience library be learned automatically from rollout winner/loser comparisons?
- does the learned frozen bank transfer to a leakage-free holdout?

### 5.2 Early Phase

The early stage was mostly about closing the loop:

- single-sample probe: first non-zero learned experience
- `holdout5`: can learn, can convert, can inject, but no transfer

So the early result was:

- the implementation works end to end
- but the first learned memory does not automatically transfer

### 5.3 `light12`: score-only gain and then regression

`light12 e1`:

- produced the first score-only transfer signal on `holdout6`
- `TAG-dyn-frozen` beat `Baseline/Retry/TAG-static` in score
- but not in `Acc`

`light12 e2`:

- expanded the bank
- but the earlier signal disappeared

Lesson:

- more memory is not automatically better
- retrieval breadth can dilute specificity

### 5.4 `light18`: first canonical acc-level dynamic win

The `light18 e2` learner was much stronger:

- `n_groups_with_advantage = 14`
- `n_learned_experiences = 4`

On the leakage-free `holdout6_after_light18`, it produced the cleanest dynamic win in the project:

| Method | Acc | Score | Calls/Q |
|---|---:|---:|---:|
| Baseline | 0.3333 | 63.8889 | 1.0000 |
| Retry | 0.3333 | 63.8889 | 1.1667 |
| TAG-static | 0.3333 | 63.8889 | 1.1667 |
| TAG-dyn-frozen | 0.5000 | 65.2778 | 1.1667 |

paired:

- `Baseline -> TAG-dyn-frozen`
  - `Delta Acc = +0.1667`
  - `Help-Hurt = +1`

This is the cleanest **canonical dynamic bridge win** so far.

### 5.5 35B Dynamic Bridge

The `35B light18 e1` learner was not empty:

- `n_groups_with_advantage = 10`
- `n_learned_experiences = 1`

But on its holdout:

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-dyn-frozen`

all stayed flat.

Interpretation:

- the stronger base saturated that holdout
- the holdout was no longer diagnostic enough for 35B

### 5.6 Dynamic Bridge Chart

```mermaid
xychart-beta
  title "Local Dynamic Bridge: Accuracy Progression"
  x-axis ["holdout5", "holdout6-light12-e1", "holdout6-light18", "holdout6-35B"]
  y-axis "Acc" 0 --> 1
  line [0.80, 0.3333, 0.3333, 0.50]
  line [0.80, 0.3333, 0.5000, 0.50]
```

Interpretation:

- first line: `Baseline`
- second line: `TAG-dyn-frozen`

### 5.7 Dynamic Mainline Conclusion

- offline learned frozen memory is viable
- `8B light18` already gives a clean canonical `Acc` gain
- this dynamic evidence is methodologically cleaner than the later `DeepSeek` supplementary branch

---

## 6. DeepSeek Branch

### 6.1 Static Strict Branch

After fixing `logprobs`, the strict `DeepSeek v3.1` static result on `dev_light20` was:

| Method | Acc | Score | Calls/Q |
|---|---:|---:|---:|
| Baseline | 0.80 | 96.8750 | 1.00 |
| Retry | 0.80 | 96.8750 | 1.20 |
| TAG-refined-static | 0.80 | 96.8750 | 1.20 |

Interpretation:

- this is a clean flat control
- the DeepSeek baseline is so strong on this slice that memory has no room to help

### 6.2 Canonical DeepSeek Self-Learned Branch

`DeepSeek e1`:

- `n_groups_with_advantage = 2`
- `n_learned_experiences = 2`

Then on `holdout6_after_light18`, the canonical `DeepSeek -> DeepSeek` self-learned branch was still flat:

- `Baseline`
- `Retry`
- `TAG-static`
- `TAG-dyn-frozen-self`

all stayed at:

- `Acc=0.8333`
- `Score=83.3333`

`DeepSeek e2` was even weaker:

- `n_groups_with_advantage = 1`
- `n_learned_experiences = 1`

So the canonical DeepSeek branch is operational, but its smaller holdouts were too saturated.

### 6.3 DeepSeek Harder Holdout

To de-saturate the stronger remote model, a new harder holdout was constructed:

- `bridge_holdout9_hard_after_light18.jsonl`

Its baseline finally stopped saturating:

- `Acc=0.3333`
- `Score=92.1482`

So the harder holdout construction succeeded.

### 6.4 DeepSeek Targeted Supplementary Dynamic Branch

On this harder holdout, several supplementary learner slices were explored:

- `postbody14`
- `postonly6`
- `bodymix9`
- `postlistener12`

Their learner yields can be summarized as:

| Learner Slice | groups_with_advantage | learned_experiences | Main Character |
|---|---:|---:|---|
| DeepSeek e1 | 2 | 2 | generic coverage rules |
| DeepSeek e2 | 1 | 1 | weaker |
| targeted14 | 4 | 4 | strongest targeted learner |
| postbody14 rerun1 | 3 | 2 | still schema/path-heavy |
| postbody14 patched | 1 | 1 | weaker |
| postonly6 rerun1 | 0 | 0 | too narrow, no learning |
| bodymix9 | 1 | 1 | non-zero again, but still path-heavy |
| postlistener12 | 4 | 2 | first true body-validation rule |

#### 6.4.1 `targeted14` route sweep

On the `targeted14` bank:

- `route5` stayed flat
- `all-route` produced clear score-level separation

The strongest result was:

| Method | Acc | Score | Acceptance |
|---|---:|---:|---:|
| Retry-all-route | 0.3333 | 92.7963 | 1 |
| TAG-static-all-route | 0.3333 | 92.7963 | 1 |
| TAG-dyn-targeted-all-route | 0.3333 | 94.3519 | 2 |

So:

- the targeted bank clearly had utility under forced routing
- but it still did not move `Acc`

#### 6.4.2 Value of `postlistener12`

`postlistener12` was an important learner-side milestone:

- it was the first DeepSeek self-learned bank with a genuine `POST/body/boundary` rule
- e.g.:
  - for body-writing operations, include `boundary-value` and `invalid-value` cases while preserving spec-consistent request structure

But when replayed alone on the hard holdout:

- `p20` was flat
- `all-route` was also flat

So:

- learning a more relevant rule does not automatically imply held-out accepted repair

#### 6.4.3 Combined bank: first DeepSeek supplementary acc gain

The next step was to combine:

- the `PATCH/not-found/path` strengths of `targeted14`
- the `POST/body/boundary` strengths of `postlistener12`

This produced the most important new result for the DeepSeek supplementary dynamic branch:

| Method | Acc | Score | Calls/Q | Acceptance |
|---|---:|---:|---:|---:|
| Baseline | 0.3333 | 92.1482 | 1.0000 | 0 |
| Retry-all-route | 0.3333 | 92.7963 | 2.0000 | 1 |
| TAG-static-all-route | 0.3333 | 92.7963 | 2.0000 | 1 |
| TAG-dyn-targeted-all-route | 0.3333 | 94.3519 | 2.0000 | 2 |
| TAG-dyn-combined-all-route | 0.4444 | 93.1204 | 2.0000 | 1 |

paired:

- `Baseline -> TAG-dyn-combined-all-route`
  - `Delta Acc = +0.1111`
  - `Help-Hurt = +1`
- `TAG-dyn-targeted-all-route -> TAG-dyn-combined-all-route`
  - `Delta Acc = +0.1111`
  - `Help-Hurt = +1`

The sample converted to `ok=true` is:

- `product_catalog_management:post:60264a928d`

#### 6.4.4 DeepSeek Charts

```mermaid
xychart-beta
  title "DeepSeek Hard Holdout: Accuracy"
  x-axis ["Baseline", "Retry-all", "TAG-static-all", "TAG-dyn-targeted-all", "TAG-dyn-combined-all"]
  y-axis "Acc" 0 --> 0.6
  bar [0.3333, 0.3333, 0.3333, 0.3333, 0.4444]
```

```mermaid
xychart-beta
  title "DeepSeek Hard Holdout: Score"
  x-axis ["Baseline", "Retry-all", "TAG-static-all", "TAG-dyn-targeted-all", "TAG-dyn-combined-all"]
  y-axis "Score" 91 --> 95
  bar [92.1482, 92.7963, 92.7963, 94.3519, 93.1204]
```

#### 6.4.5 DeepSeek Conclusion

The best current interpretation of the DeepSeek branch is:

- the canonical self-learned branch alone is still not strong enough
- a harder holdout is necessary
- the supplementary targeted/combined diagnostics show that stronger remote models are not devoid of dynamic utility
- but that utility depends strongly on overlap between memory coverage and unresolved failure families

Still, the combined-bank result should remain:

- **supplementary**
- **manually intervened**
- **not canonical mainline evidence**

---

## 7. Lessons Learned

### 7.1 Most Stable Lessons

1. **Compute-only retry is not the main source of gain**
- across the static mainline and most dynamic branches, `Retry` was flat or nearly flat

2. **Memory specificity is the first key lever**
- the 35B refined-static gain only appeared once the bank became concrete enough

3. **A stronger base does not automatically amplify memory utility**
- stronger baselines can saturate small slices and remove headroom

4. **Dynamic learner slice design is critical**
- too broad: it learns generic schema/path rules
- too narrow: semantic-group learning collapses to zero
- the right diversity is what produces usable winner/loser separation

5. **A learned rule that sounds more relevant is still not enough**
- the real test is whether it creates accepted held-out repairs, ideally with `Acc` gains

6. **Complementary failure-family coverage matters**
- one bank can be good on `PATCH`-style failures
- another can be better on `POST/body` failures
- the combination can outperform either one on held-out success rate

### 7.2 Which Results Should Be Treated as Main Evidence

Appropriate as main evidence:

- `test100_35b_refined_static`
- `8B light18` canonical dynamic bridge

Appropriate only as supplementary / appendix:

- DeepSeek strict `dev_light20` flat control
- DeepSeek harder-holdout targeted supplementary dynamic
- DeepSeek combined-bank result

### 7.3 Current Main Methodological Boundaries

1. the evaluator is still spec-driven weak supervision  
2. the later DeepSeek supplementary branch has high manual intervention  
3. the combined bank relies on manual composition  
4. `all-route` is not a canonical deployment setting  
5. the holdout is still small  

---

## 8. Recommended Next Steps

### 8.1 If the goal is paper writing

The safest structure is:

- main supplement result:
  - static governance mainline
- dynamic extension:
  - `8B light18` canonical dynamic bridge
- appendix / discussion:
  - DeepSeek stronger-model observations
  - targeted supplementary diagnostics
  - combined-bank result

### 8.2 If the goal is further experimentation

Recommended order:

1. freeze the results summarized in this report  
2. stop iterating blindly on DeepSeek supplementary banks  
3. if dynamic work continues, prioritize a more canonical self-updating `E` branch  
4. if stronger-model work continues, prioritize larger held-out evaluation rather than more manual bank engineering  

---

## 9. Key Artifact Index

### Static Mainline

- `results/test100_35b_refined_static/summary.md`
- `results/test100_35b_refined_static/main_table.csv`

### Local Dynamic Bridge

- `results/bridge_holdout6_after_light18_8b_dynamic/summary.md`
- `results/bridge_holdout6_after_light18_8b_dynamic/main_table.csv`

### DeepSeek Hard-Holdout Controls and Supplementary Dynamic Branches

- `results/bridge_holdout9_hard_after_targeted14_deepseek_route_sweep/summary.md`
- `results/bridge_holdout9_hard_after_postlistener12_deepseek_dynamic/summary.md`
- `results/bridge_holdout9_hard_after_combined_deepseek_dynamic/summary.md`

### Ledgers

- `history/progress.md`
- `history/results.md`
- `history/insights.md`
