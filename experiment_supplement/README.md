# Experiment Supplement Workspace

This folder is a self-contained workspace for the TAG-aligned supplement experiment on interface automated test-case generation.

All future scripts, configs, prompts, memories, raw runs, and result summaries for this supplement should stay under `experiment_supplement/` so the original repository remains untouched.

## Layout

```text
experiment_supplement/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── memory_bank/
├── prompts/
├── results/
├── runs/
├── scripts/
└── src/experiment_supplement/
```

## What Is Vendored Here

- `scripts/paired_compare_runs.py`
- `scripts/build_pairwise_main_table.py`
- `src/experiment_supplement/retrieval.py`
- `src/experiment_supplement/experience.py`
- `src/experiment_supplement/schema_applicability.py`
- `src/experiment_supplement/tags.py`
- `src/experiment_supplement/triggers.py`

These are copied from the main repository so follow-up work can continue only inside this folder.

## New Supplement-Specific Entry Points

- `scripts/prepare_openapi_dataset.py`: convert raw OpenAPI specs into unified JSONL samples.
- `scripts/validate_test_case_output.py`: validate one model output against the fixed JSON schema.
- `scripts/run_api_test_generation.py`: run `baseline`, `retry`, or `tag`.
- `scripts/score_test_case_generation.py`: score one run file into paired-analysis-ready JSON.

## Suggested Workflow

1. Create a virtual environment in this folder.
2. Fill `.env` from `.env.example`.
3. Download raw specs into `data/raw/`.
4. Convert and freeze `dev.jsonl` and `test.jsonl`.
5. Freeze prompts, schema, memory bank, and scoring rules.
6. Run `baseline`, `retry`, and `tag` into `runs/`.
7. Score each run into `results/`.
8. Use the vendored pairwise scripts to produce `Delta Acc / Delta Score / Calls/Q / Help-Hurt`.

## Initial Commands

```bash
cd /cephfs/luyanzhen/research/experiment_supplement
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
