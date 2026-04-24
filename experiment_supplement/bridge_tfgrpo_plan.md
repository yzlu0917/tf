# TF-GRPO Bridge Plan

This note defines a safe bridge from the current static TAG supplement to a later TF-GRPO-style frozen-memory experiment.

The bridge is **not** part of the current mainline supplement result. It must run in parallel paths and must not overwrite the current `Baseline / Retry / TAG` artifacts.

## Goal

Test a new question without contaminating the current supplement:

- Does replacing the current static TAG memory bank with TF-GRPO-style **offline generated frozen memory** improve over:
  - `Baseline`
  - `Retry`
  - `TAG-static`

## What Can Be Reused Directly

| Module | Current Path | Reuse Status | Why |
|---|---|---|---|
| OpenAPI sample format | `experiment_supplement/data/processed/*.jsonl` | Reuse with new bridge splits | The current task representation is already stable. |
| Main prompts | `experiment_supplement/prompts/*.txt` | Reuse unchanged | To keep the second-pass mechanism identical across static vs generated memory. |
| Runner | `experiment_supplement/scripts/run_api_test_generation.py` | Reuse unchanged | The route / retrieval / accept pipeline is already isolated. |
| Scorer | `experiment_supplement/scripts/score_test_case_generation.py` and `src/experiment_supplement/scoring.py` | Reuse unchanged | The bridge should keep the same judge as the current supplement. |
| Retrieval and TAG policy | `src/experiment_supplement/tag_policy.py` | Reuse unchanged | The bridge should differ only in memory source. |
| Paired comparison | `scripts/paired_compare_runs.py` | Reuse unchanged | Needed for `Help-Hurt` and paired `Acc` comparison. |
| First-pass cache path | `--first_pass_jsonl` in the runner | Reuse unchanged | Reduces repeated compute while preserving the same first pass. |

## What Must Be Added

| New Component | Why It Is Needed | Notes |
|---|---|---|
| Bridge split builder | Avoid leakage into the current supplement dev/test | Create `bridge_train_memory`, `bridge_dev_route`, `bridge_test_holdout`. |
| API-task winner/loser sampler | `train_tfgrpo.py` is math-task oriented today | Use API test-suite candidates and the frozen scorer as reward. |
| Experience extraction for API generation | Current TF-GRPO experiences are free-text math heuristics | Need generalized API-facing rules or error memories. |
| Experience-to-memory converter | Current `experiences.json` format is not TAG memory schema | Convert to `memory_id / type / content / applicability_cues / stats`. |
| Optional curator / schema cleanup | Generated experiences will be noisy | Keep this optional and offline; do not update memory during evaluation. |

## What Must Not Be Touched

| Protected Asset | Path Pattern | Reason |
|---|---|---|
| Main prompts | `experiment_supplement/prompts/*.txt` | Frozen for the current supplement claim. |
| Static memory bank | `experiment_supplement/memory_bank/*.jsonl` | Current static TAG baseline must remain reproducible. |
| Current dev results | `experiment_supplement/results/dev_light20/*` | Needed for the current mainline comparison. |
| Current dev runs | `experiment_supplement/runs/dev_light20/*` | Needed for reproducible route/accept analysis. |
| Tau sweep outputs | `experiment_supplement/results/dev_light20_tau_sweep/*` | Already establishes the current routing conclusion. |

## Concrete Output Layout

Use new namespaces only:

- `experiment_supplement/data/processed/bridge_*.jsonl`
- `experiment_supplement/memory_bank_bridge/*.jsonl`
- `experiment_supplement/runs/bridge_*/*`
- `experiment_supplement/results/bridge_*/*`

## Why `train_tfgrpo.py` Is Not Directly Plug-In

Today `scripts/train_tfgrpo.py` is built around math datasets and emits memories in the legacy format:

- dataset choices: `gsm8k`, `svamp`, `asdiv`, `multiarith`
- output memory shape: `{ "text": ..., "source": ... }`

This does **not** directly match the current API supplement memory format:

- `memory_id`
- `type`
- `content`
- `applicability_cues`
- `stats`

Therefore the bridge should treat TF-GRPO as a **method template**, not as a drop-in script invocation.

## Recommended Execution Order

1. Finish the current mainline supplement branch.
2. Create bridge train/dev/test splits that do not overlap the current frozen slices.
3. Generate TF-GRPO-style offline memories on `bridge_train_memory`.
4. Freeze and optionally curate those memories.
5. Reuse the current TAG runner with only `--memory_paths` changed.
6. Compare:
   - `Baseline`
   - `Retry`
   - `TAG-static`
   - `TAG-dyn-frozen`

## Non-Goal

Do **not** do online self-updating memory inside evaluation in the first bridge version.

That would mix:

- scorer error
- route error
- memory learning error
- base model capacity

and would make the current supplement much harder to interpret.
