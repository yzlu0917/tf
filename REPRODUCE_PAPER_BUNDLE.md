# Reproduce Paper Bundle (strict mainline)

This document describes the minimal commands to regenerate the paper-facing tables from existing experiment artifacts.

## 1) One-command bundle
From repo root:

```bash
scripts/build_paper_bundle.sh
```

This regenerates:
- `artifacts/paper_significance_summary.csv`
- `artifacts/paper_mechanism_summary.csv`
- `artifacts/paper_claims_summary.md`
- `artifacts/paper_tables_auto.tex`

## 2) Step-by-step commands

### 2.1 Aggregate all paired significance files
```bash
python scripts/summarize_significance.py \
  --in_glob "artifacts/signif_*.json" \
  --out_csv artifacts/paper_significance_summary.csv \
  --out_json artifacts/paper_significance_summary.json
```

### 2.2 Build mechanism consolidation table
```bash
python scripts/build_mechanism_summary.py \
  --main_table_csv artifacts/paper_main_strict_table.csv \
  --conf_table_csv artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv \
  --misapp_csv artifacts/misapplication_refinement_compare.csv \
  --best_iter_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --out_csv artifacts/paper_mechanism_summary.csv \
  --out_json artifacts/paper_mechanism_summary.json
```

### 2.3 Build auto claims summary
```bash
python scripts/build_paper_claims_summary.py \
  --main_csv artifacts/paper_main_strict_table.csv \
  --signif_csv artifacts/paper_significance_summary.csv \
  --closed_loop_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --out_json artifacts/paper_claims_summary.json \
  --out_md artifacts/paper_claims_summary.md
```

### 2.4 Export LaTeX tables
```bash
python scripts/export_paper_tables_latex.py \
  --main_csv artifacts/paper_main_strict_table.csv \
  --closed_loop_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --signif_csv artifacts/paper_significance_summary.csv \
  --mechanism_csv artifacts/paper_mechanism_summary.csv \
  --out_tex artifacts/paper_tables_auto.tex
```

## 3) Input source-of-truth files
- Strict main table: `artifacts/paper_main_strict_table.csv`
- Closed-loop best table: `artifacts/paper_closed_loop_best_iterations_table.csv`
- Help/hurt confidence diagnostics: `artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv`
- Misapplication summary: `artifacts/misapplication_refinement_compare.csv`
- Paired significance files: `artifacts/signif_*.json`

## 4) Checks
- `artifacts/paper_significance_summary.csv` should contain 26 rows with current runs.
- `artifacts/paper_mechanism_summary.csv` should contain 3 rows (`svamp`, `asdiv`, `multiarith`).
- `artifacts/paper_tables_auto.tex` should include 4 table blocks.

## 5) Agent bridge pilot (optional)

SVAMP mini run (small sanity):
```bash
python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset svamp --split test --eval_size 8 --seed 0 \
  --fit_size 12 --fit_seed 0 --gate_percentile 35 \
  --accept_margin 0.0 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json \
  --out_json artifacts/agent_svamp_pilot_eval8_seed0.json
```

Pilot aggregation:
```bash
python scripts/summarize_agent_pilot.py \
  --in_jsons artifacts/agent_svamp_pilot_eval8_seed0.json \
  --out_csv artifacts/agent_pilot_summary_eval8_seed0.csv
```

### 5.1 Agent evidence + retirement (optional)
```bash
python scripts/analyze_agent_memory_evidence.py \
  --agent_jsons artifacts/agent_svamp_pilot_eval30_seed0_v2.json artifacts/agent_svamp_pilot_eval30_seed1_v2.json artifacts/agent_svamp_pilot_eval30_seed2_v2.json \
  --target_bank exemplar \
  --out_csv artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.csv
```

```bash
python scripts/apply_agent_memory_retirement.py \
  --bank_name exemplar \
  --memory_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json \
  --evidence_csv artifacts/agent_svamp_pilot_eval30_seeds012_exemplar_evidence.csv \
  --out_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json \
  --report_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.report.json
```

### 5.2 Agent eval100 rule-only vs mixed compare (optional)
Aggregate existing eval100 runs:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly_eval100=artifacts/agent_bench_ruleonly_svamp_eval100/*.json \
    svamp_mixed_eval100=artifacts/agent_bench_mixed_svamp_eval100/*.json \
    asdiv_ruleonly_eval100=artifacts/agent_bench_ruleonly_asdiv_eval100/*.json \
    asdiv_mixed_eval100=artifacts/agent_bench_mixed_asdiv_eval100/*.json \
    multiarith_ruleonly_eval100=artifacts/agent_bench_ruleonly_multiarith_eval100/*.json \
    multiarith_mixed_eval100=artifacts/agent_bench_mixed_multiarith_eval100/*.json \
  --out_runs_csv artifacts/agent_bench_rule_vs_mixed_eval100_runs.csv \
  --out_summary_csv artifacts/agent_bench_rule_vs_mixed_eval100_summary.csv \
  --out_json artifacts/agent_bench_rule_vs_mixed_eval100_summary.json
```

Pairwise policy-vs-policy checks:

```bash
python scripts/paired_compare_runs.py \
  --a_jsons artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed0_m0.1.json artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed1_m0.1.json artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons artifacts/agent_bench_mixed_svamp_eval100/svamp_mixed_eval100_seed0_m0.1.json artifacts/agent_bench_mixed_svamp_eval100/svamp_mixed_eval100_seed1_m0.1.json artifacts/agent_bench_mixed_svamp_eval100/svamp_mixed_eval100_seed2_m0.1.json \
  --a_name ruleonly --b_name mixed \
  --out_json artifacts/agent_bench_rule_vs_mixed_eval100_svamp_pairwise.json
```

```bash
python scripts/paired_compare_runs.py \
  --a_jsons artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed0_m0.1.json artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed1_m0.1.json artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons artifacts/agent_bench_mixed_asdiv_eval100/asdiv_mixed_eval100_seed0_m0.1.json artifacts/agent_bench_mixed_asdiv_eval100/asdiv_mixed_eval100_seed1_m0.1.json artifacts/agent_bench_mixed_asdiv_eval100/asdiv_mixed_eval100_seed2_m0.1.json \
  --a_name ruleonly --b_name mixed \
  --out_json artifacts/agent_bench_rule_vs_mixed_eval100_asdiv_pairwise.json
```

```bash
python scripts/paired_compare_runs.py \
  --a_jsons artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed0_m0.1.json artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed1_m0.1.json artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons artifacts/agent_bench_mixed_multiarith_eval100/multiarith_mixed_eval100_seed0_m0.1.json artifacts/agent_bench_mixed_multiarith_eval100/multiarith_mixed_eval100_seed1_m0.1.json artifacts/agent_bench_mixed_multiarith_eval100/multiarith_mixed_eval100_seed2_m0.1.json \
  --a_name ruleonly --b_name mixed \
  --out_json artifacts/agent_bench_rule_vs_mixed_eval100_multiarith_pairwise.json
```

Build final compare table:

```bash
python scripts/compare_agent_rule_vs_mixed.py \
  --summary_csv artifacts/agent_bench_rule_vs_mixed_eval100_summary.csv \
  --pairwise_jsons \
    svamp=artifacts/agent_bench_rule_vs_mixed_eval100_svamp_pairwise.json \
    asdiv=artifacts/agent_bench_rule_vs_mixed_eval100_asdiv_pairwise.json \
    multiarith=artifacts/agent_bench_rule_vs_mixed_eval100_multiarith_pairwise.json \
  --out_csv artifacts/agent_bench_rule_vs_mixed_eval100_compare.csv \
  --out_json artifacts/agent_bench_rule_vs_mixed_eval100_compare.json
```

### 5.3 Mixed-v4 budget-matched compare (optional)
Aggregate `rule-only + mixed(old) + mixed-v4`:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly_eval100=artifacts/agent_bench_ruleonly_svamp_eval100/*.json \
    svamp_mixed_eval100=artifacts/agent_bench_mixed_svamp_eval100/*.json \
    svamp_mixedv4_eval100=artifacts/agent_bench_mixedv4_svamp_eval100/*.json \
    asdiv_ruleonly_eval100=artifacts/agent_bench_ruleonly_asdiv_eval100/*.json \
    asdiv_mixed_eval100=artifacts/agent_bench_mixed_asdiv_eval100/*.json \
    asdiv_mixedv4_eval100=artifacts/agent_bench_mixedv4_asdiv_eval100/*.json \
    multiarith_ruleonly_eval100=artifacts/agent_bench_ruleonly_multiarith_eval100/*.json \
    multiarith_mixed_eval100=artifacts/agent_bench_mixed_multiarith_eval100/*.json \
    multiarith_mixedv4_eval100=artifacts/agent_bench_mixedv4_multiarith_eval100/*.json \
  --out_runs_csv artifacts/agent_bench_rule_mixed_mixedv4_eval100_runs.csv \
  --out_summary_csv artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv \
  --out_json artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.json
```

Build budget-matched frontier table:

```bash
python scripts/build_agent_budget_matched_frontier.py \
  --summary_csv artifacts/agent_bench_rule_mixed_mixedv4_eval100_summary.csv \
  --budget_tolerance 0.005 \
  --out_points_csv artifacts/agent_bench_budget_frontier_eval100_points_tol005.csv \
  --out_frontier_csv artifacts/agent_bench_budget_frontier_eval100_frontier_tol005.csv \
  --out_budget_csv artifacts/agent_bench_budget_frontier_eval100_budgetmatch_tol005.csv \
  --out_json artifacts/agent_bench_budget_frontier_eval100_tol005.json
```

### 5.4 ALFWorld smoke (optional)
Install/download benchmark data:

```bash
python -m pip install alfworld==0.4.2
alfworld-download --data-dir /root/.cache/alfworld
```

Run smoke evaluator:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split valid_seen --eval_size 2 --seed 1 \
  --gate_threshold 0.0 --accept_margin 0.1 --max_steps 5 --max_new_tokens 32 \
  --retrieval_top_k 2 --schema_filter_mode off \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --out_json artifacts/agent_alfworld_smoke_valid_seen_eval2_seed1_nofilter.json
```

### 5.5 Mixed-v5 stop-rule check (optional)
SVAMP probe (`mixed-v5a`, expected over-routing):

```bash
python scripts/run_agent_margin_sweep.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset svamp --split test --eval_size 100 --seeds 0 1 2 --margins 0.1 \
  --reference_gate_jsons \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed2_m0.1.json \
  --max_steps 3 --max_new_tokens 80 --retrieval_top_k 3 \
  --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0.json \
  --tag svamp_mixedv5a_eval100 --out_dir artifacts/agent_bench_mixedv5a_svamp_eval100
```

Full `mixed-v5b` run (`SVAMP/ASDiv/MultiArith`, expected v4-equivalent):

```bash
python scripts/run_agent_margin_sweep.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset asdiv --split test --eval_size 100 --seeds 0 1 2 --margins 0.1 \
  --reference_gate_jsons \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed2_m0.1.json \
  --max_steps 3 --max_new_tokens 80 --retrieval_top_k 3 \
  --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_stuck_only --exemplar_score_scale 0.9 --bank_score_margin 0.0 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_asdiv_exemplars_fit50_seed0.json \
  --tag asdiv_mixedv5b_eval100 --out_dir artifacts/agent_bench_mixedv5b_asdiv_eval100
```

```bash
python scripts/run_agent_margin_sweep.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset multiarith --split test --eval_size 100 --seeds 0 1 2 --margins 0.1 \
  --reference_gate_jsons \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed2_m0.1.json \
  --max_steps 3 --max_new_tokens 80 --retrieval_top_k 3 \
  --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_stuck_only --exemplar_score_scale 0.9 --bank_score_margin 0.0 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_multiarith_exemplars_train_L2000_seed0.json \
  --tag multiarith_mixedv5b_eval100 --out_dir artifacts/agent_bench_mixedv5b_multiarith_eval100
```

Aggregate stop-rule table:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly_eval100=artifacts/agent_bench_ruleonly_svamp_eval100/*m0.1.json \
    svamp_mixedv4_eval100=artifacts/agent_bench_mixedv4_svamp_eval100/*m0.1.json \
    svamp_mixedv5a_eval100=artifacts/agent_bench_mixedv5a_svamp_eval100/*m0.1.json \
    svamp_mixedv5b_eval100=artifacts/agent_bench_mixedv5b_svamp_eval100/*m0.1.json \
    asdiv_ruleonly_eval100=artifacts/agent_bench_ruleonly_asdiv_eval100/*m0.1.json \
    asdiv_mixedv4_eval100=artifacts/agent_bench_mixedv4_asdiv_eval100/*m0.1.json \
    asdiv_mixedv5b_eval100=artifacts/agent_bench_mixedv5b_asdiv_eval100/*m0.1.json \
    multiarith_ruleonly_eval100=artifacts/agent_bench_ruleonly_multiarith_eval100/*m0.1.json \
    multiarith_mixedv4_eval100=artifacts/agent_bench_mixedv4_multiarith_eval100/*m0.1.json \
    multiarith_mixedv5b_eval100=artifacts/agent_bench_mixedv5b_multiarith_eval100/*m0.1.json \
  --out_runs_csv artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_runs.csv \
  --out_summary_csv artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_summary.csv \
  --out_json artifacts/agent_bench_rule_mixedv4_mixedv5_eval100_summary.json
```

### 5.5b mixed-v6b budgeted revisit (optional)
This is the budgeted mixed follow-up (`gate_threshold=-0.15`, `budget=1`, `cooldown=1`) used in `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6B_BUDGETED_EVAL100.md`.

Run seeds012 for each dataset (example for SVAMP; change dataset/exemplar path/output dir similarly for ASDiv/MultiArith):

```bash
python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset svamp --split test --eval_size 100 --seed 0 \
  --fit_size 80 --fit_seed 0 --gate_threshold -0.15 \
  --accept_margin 0.1 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose \
  --bank_selector_mode score_prior --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --route_budget_per_episode 1 --route_cooldown_steps 1 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json \
  --out_json artifacts/agent_bench_mixedv6b_svamp_eval100/svamp_mixedv6b_eval100_seed0_m0.1_thr015_budget1_cd1.json
```

Aggregate and compare with rule-only:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly=artifacts/agent_bench_ruleonly_svamp_eval100/*m0.1.json \
    svamp_mixedv6b=artifacts/agent_bench_mixedv6b_svamp_eval100/*.json \
    asdiv_ruleonly=artifacts/agent_bench_ruleonly_asdiv_eval100/*m0.1.json \
    asdiv_mixedv6b=artifacts/agent_bench_mixedv6b_asdiv_eval100/*.json \
    multiarith_ruleonly=artifacts/agent_bench_ruleonly_multiarith_eval100/*m0.1.json \
    multiarith_mixedv6b=artifacts/agent_bench_mixedv6b_multiarith_eval100/*.json \
  --out_runs_csv artifacts/agent_bench_rule_vs_mixedv6b_eval100_runs.csv \
  --out_summary_csv artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.csv \
  --out_json artifacts/agent_bench_rule_vs_mixedv6b_eval100_summary.json
```

### 5.5c mixed-v6c dataset-conditional schedule (optional)
This is the SVAMP-margin fix on top of v6b (`SVAMP m=0.15`, `ASDiv/MultiArith m=0.1`) used in `REPORT_2026_02_08_AGENT_BENCH_MIXEDV6C_DATASET_CONDITIONAL_EVAL100.md`.

Run SVAMP seeds012 at `m=0.15`:

```bash
python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset svamp --split test --eval_size 100 --seed 0 \
  --fit_size 80 --fit_seed 0 --gate_threshold -0.15 \
  --accept_margin 0.15 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose \
  --bank_selector_mode score_prior --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --route_budget_per_episode 1 --route_cooldown_steps 1 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_svamp_exemplars_train_L2000_seed0_agentretire_v1.json \
  --out_json artifacts/agent_bench_mixedv6c_svamp_eval100/svamp_mixedv6c_eval100_seed0_m0.15_thr015_budget1_cd1.json
```

Repeat for `--seed 1` and `--seed 2`.

For ASDiv/MultiArith in v6c, reuse v6b outputs (same config, same `m=0.1`):

```bash
mkdir -p artifacts/agent_bench_mixedv6c_asdiv_eval100 artifacts/agent_bench_mixedv6c_multiarith_eval100
cp artifacts/agent_bench_mixedv6b_asdiv_eval100/*.json artifacts/agent_bench_mixedv6c_asdiv_eval100/
cp artifacts/agent_bench_mixedv6b_multiarith_eval100/*.json artifacts/agent_bench_mixedv6c_multiarith_eval100/
for f in artifacts/agent_bench_mixedv6c_asdiv_eval100/*mixedv6b*.json artifacts/agent_bench_mixedv6c_multiarith_eval100/*mixedv6b*.json; do
  mv "$f" "${f/mixedv6b/mixedv6c}"
done
```

Aggregate, pairwise, and compare:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly=artifacts/agent_bench_ruleonly_svamp_eval100/*m0.1.json \
    svamp_mixedv6c=artifacts/agent_bench_mixedv6c_svamp_eval100/*.json \
    asdiv_ruleonly=artifacts/agent_bench_ruleonly_asdiv_eval100/*m0.1.json \
    asdiv_mixedv6c=artifacts/agent_bench_mixedv6c_asdiv_eval100/*.json \
    multiarith_ruleonly=artifacts/agent_bench_ruleonly_multiarith_eval100/*m0.1.json \
    multiarith_mixedv6c=artifacts/agent_bench_mixedv6c_multiarith_eval100/*.json \
  --out_runs_csv artifacts/agent_bench_rule_vs_mixedv6c_eval100_runs.csv \
  --out_summary_csv artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.csv \
  --out_json artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.json

python scripts/paired_compare_runs.py \
  --a_jsons \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_svamp_eval100/svamp_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons \
    artifacts/agent_bench_mixedv6c_svamp_eval100/svamp_mixedv6c_eval100_seed0_m0.15_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_svamp_eval100/svamp_mixedv6c_eval100_seed1_m0.15_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_svamp_eval100/svamp_mixedv6c_eval100_seed2_m0.15_thr015_budget1_cd1.json \
  --a_name ruleonly --b_name mixedv6c \
  --out_json artifacts/agent_bench_rule_vs_mixedv6c_eval100_svamp_pairwise.json

python scripts/paired_compare_runs.py \
  --a_jsons \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_asdiv_eval100/asdiv_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons \
    artifacts/agent_bench_mixedv6c_asdiv_eval100/asdiv_mixedv6c_eval100_seed0_m0.1_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_asdiv_eval100/asdiv_mixedv6c_eval100_seed1_m0.1_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_asdiv_eval100/asdiv_mixedv6c_eval100_seed2_m0.1_thr015_budget1_cd1.json \
  --a_name ruleonly --b_name mixedv6c \
  --out_json artifacts/agent_bench_rule_vs_mixedv6c_eval100_asdiv_pairwise.json

python scripts/paired_compare_runs.py \
  --a_jsons \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed0_m0.1.json \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed1_m0.1.json \
    artifacts/agent_bench_ruleonly_multiarith_eval100/multiarith_ruleonly_eval100_seed2_m0.1.json \
  --b_jsons \
    artifacts/agent_bench_mixedv6c_multiarith_eval100/multiarith_mixedv6c_eval100_seed0_m0.1_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_multiarith_eval100/multiarith_mixedv6c_eval100_seed1_m0.1_thr015_budget1_cd1.json \
    artifacts/agent_bench_mixedv6c_multiarith_eval100/multiarith_mixedv6c_eval100_seed2_m0.1_thr015_budget1_cd1.json \
  --a_name ruleonly --b_name mixedv6c \
  --out_json artifacts/agent_bench_rule_vs_mixedv6c_eval100_multiarith_pairwise.json

python scripts/compare_agent_rule_vs_mixed.py \
  --summary_csv artifacts/agent_bench_rule_vs_mixedv6c_eval100_summary.csv \
  --rule_tag ruleonly --mixed_tag mixedv6c \
  --dataset_margin_pairs svamp=0.1,0.15 \
  --pairwise_jsons \
    svamp=artifacts/agent_bench_rule_vs_mixedv6c_eval100_svamp_pairwise.json \
    asdiv=artifacts/agent_bench_rule_vs_mixedv6c_eval100_asdiv_pairwise.json \
    multiarith=artifacts/agent_bench_rule_vs_mixedv6c_eval100_multiarith_pairwise.json \
  --out_csv artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.csv \
  --out_json artifacts/agent_bench_rule_vs_mixedv6c_eval100_compare.json
```

### 5.5d GSM8K rule-only extension (optional)
This extends the same rule-only eval100 protocol to GSM8K (`REPORT_2026_02_08_AGENT_BENCH_RULEONLY_GSM8K_EVAL100.md`).

Run seed0 with fit-threshold, then reuse frozen threshold for seed1/2:

```bash
python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset gsm8k --split test --eval_size 100 --seed 0 \
  --fit_size 80 --fit_seed 0 --gate_percentile 35 \
  --accept_margin 0.1 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --out_json artifacts/agent_bench_ruleonly_gsm8k_eval100/gsm8k_ruleonly_eval100_seed0_m0.1.json
```

```bash
python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset gsm8k --split test --eval_size 100 --seed 1 \
  --gate_threshold -0.15268185264185855 \
  --accept_margin 0.1 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --out_json artifacts/agent_bench_ruleonly_gsm8k_eval100/gsm8k_ruleonly_eval100_seed1_m0.1.json
```

Repeat for `--seed 2` (same threshold, output `...seed2...`), then aggregate:

```bash
python scripts/summarize_agent_margin_sweeps.py \
  --groups \
    svamp_ruleonly_eval100=artifacts/agent_bench_ruleonly_svamp_eval100/*m0.1.json \
    asdiv_ruleonly_eval100=artifacts/agent_bench_ruleonly_asdiv_eval100/*m0.1.json \
    multiarith_ruleonly_eval100=artifacts/agent_bench_ruleonly_multiarith_eval100/*m0.1.json \
    gsm8k_ruleonly_eval100=artifacts/agent_bench_ruleonly_gsm8k_eval100/*m0.1.json \
  --out_runs_csv artifacts/agent_bench_ruleonly_eval100_plusgsm8k_runs.csv \
  --out_summary_csv artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.csv \
  --out_json artifacts/agent_bench_ruleonly_eval100_plusgsm8k_summary.json
```

Optional GSM8K mixed pilot (seed0):

```bash
python scripts/build_gsm8k_exemplar_library.py \
  --split train --seed 0 --limit 2000 \
  --out_json artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json

python scripts/eval_math_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --dataset gsm8k --split test --eval_size 100 --seed 0 \
  --gate_threshold -0.15268185264185855 \
  --accept_margin 0.1 --max_steps 3 --max_new_tokens 80 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_score_scale 0.8 --bank_score_margin 0.01 \
  --route_budget_per_episode 1 --route_cooldown_steps 1 \
  --rule_experiences_json artifacts/exp_lib_curated_schema_v1_diverse_refined5_trainp85_multiseed_relaxed.json \
  --exemplar_experiences_json artifacts/exp_lib_gsm8k_exemplars_train_L2000_seed0.json \
  --out_json artifacts/agent_bench_mixedv6d_gsm8k_eval100/gsm8k_mixedv6d_eval100_seed0_m0.1_thr015_budget1_cd1.json
```

### 5.6 ALFWorld rule+error multi-seed (optional)
Create ALFWorld banks and run `valid_seen` / `valid_unseen`:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split valid_seen --eval_size 10 --seed 0 \
  --fit_size 10 --fit_seed 0 --gate_percentile 35 \
  --accept_margin 0.0 --max_steps 15 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1.json
```

Then reuse frozen thresholds:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split valid_seen --eval_size 10 --seed 1 \
  --gate_threshold -0.05784576279776437 \
  --accept_margin 0.0 --max_steps 15 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1.json
```

Repeat the same command for `--seed 2` (output `...seed2...`) to complete `valid_seen` seeds012.

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  --split valid_unseen --eval_size 10 --seed 1 \
  --gate_threshold -0.08077689734372226 \
  --accept_margin 0.0 --max_steps 15 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1.json
```

Repeat the same command for `--seed 2` (output `...seed2...`) to complete `valid_unseen` seeds012.

Summarize all ALFWorld runs:

```bash
python scripts/summarize_alfworld_agent_runs.py \
  --in_glob 'artifacts/agent_alfworld_bench_*_ruleerr_v1.json' \
  --out_runs_csv artifacts/agent_alfworld_bench_ruleerr_v1_runs.csv \
  --out_summary_csv artifacts/agent_alfworld_bench_ruleerr_v1_summary.csv \
  --out_json artifacts/agent_alfworld_bench_ruleerr_v1_summary.json
```

### 5.7 ALFWorld stronger-base follow-up (optional)
Llama-3.1-8B valid_seen seed0 (fit + eval):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --fit_size 10 --fit_seed 0 --gate_percentile 10 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01_errorv2.json
```

Freeze threshold and run seeds1/2:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 1 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 2 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json
```

Aggregate seen seeds012 (deduped seed0):

```bash
python - <<'PY'
import csv, json
from pathlib import Path

files = [
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01_errorv2.json",
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json",
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json",
]
rows = []
for f in files:
  o = json.load(open(f))
  s = o["summary"]
  b = s.get("policy_bank_routes_total") or {}
  rows.append({
    "file": f, "split": o["split"], "seed": o["seed"], "eval_size": o["eval_size"],
    "gate_threshold": o["gate_threshold"], "accept_margin": o["accept_margin"],
    "baseline_success": s["baseline_success"], "policy_success": s["policy_success"], "delta_success": s["delta_success"],
    "help_minus_hurt": s["help_minus_hurt"], "baseline_calls_per_q": s["baseline_calls_per_q"],
    "policy_calls_per_q": s["policy_calls_per_q"], "delta_calls_per_q": s["delta_calls_per_q"],
    "policy_routed_steps_total": s["policy_routed_steps_total"], "policy_accepted_second_steps_total": s["policy_accepted_second_steps_total"],
    "bank_routes_rule": b.get("rule", 0), "bank_routes_exemplar": b.get("exemplar", 0), "bank_routes_error": b.get("error", 0),
  })
with open("artifacts/agent_alfworld_bench_llama31_8b_validseen_p10_m01_runs_dedup.csv", "w", newline="", encoding="utf-8") as f:
  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
  w.writeheader(); w.writerows(rows)
PY
```

### 5.9 ALFWorld exemplar/error seed0 probes (optional)
Build a fast exemplar bank from `traj_data.json`:

```bash
python scripts/build_alfworld_exemplar_from_traj.py \
  --split train --sample_size 2000 --seed 0 \
  --limit 1200 --max_plan_steps 8 \
  --out_json artifacts/exp_lib_alfworld_exemplar_traj_v1.json
```

Run exemplar probe (`valid_seen`, score-prior + loose):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_stuck_only --exemplar_score_scale 1.0 --bank_score_margin 0.05 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_llama31_8b_scoreprior_loose_margin005_m01.json
```

Run stuck-prioritized error probe (`valid_seen`):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --prefer_error_on_stuck \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_scoreprior_loose_m01_stuckerrv1.json
```

Build seed0 exploration compare table:

```bash
python - <<'PY'
import csv, json, os
spec = [
  ("loose_rule_m01","valid_seen","artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json"),
  ("loose_rule_m01","valid_unseen","artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json"),
  ("error_stuck_scoreprior_loose_m01","valid_seen","artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_scoreprior_loose_m01_stuckerrv1.json"),
  ("error_stuck_scoreprior_loose_m01","valid_unseen","artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_scoreprior_loose_m01_stuckerrv1.json"),
  ("exemplar_smoke_scoreprior_loose_m01","valid_seen","artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_smoke_llama31_8b_scoreprior_loose_m01.json"),
  ("exemplar_smoke_scoreprior_loose_m01","valid_unseen","artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_smoke_llama31_8b_scoreprior_loose_m01.json"),
  ("exemplar_trajv1_1200_scoreprior_loose_m01","valid_seen","artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_llama31_8b_scoreprior_loose_margin005_m01.json"),
]
rows = []
for mode, split, path in spec:
  if not os.path.exists(path):
    rows.append({"mode": mode, "split": split, "file": path, "exists": 0})
    continue
  o = json.load(open(path))
  s = o["summary"]
  b = s.get("policy_bank_routes_total") or {}
  rows.append({
    "mode": mode, "split": split, "file": path, "exists": 1,
    "baseline_success": s["baseline_success"], "policy_success": s["policy_success"], "delta_success": s["delta_success"],
    "delta_calls_per_q": s["delta_calls_per_q"], "policy_routed_steps_total": s["policy_routed_steps_total"],
    "policy_accepted_second_steps_total": s["policy_accepted_second_steps_total"],
    "bank_routes_rule": b.get("rule", 0), "bank_routes_exemplar": b.get("exemplar", 0), "bank_routes_error": b.get("error", 0),
  })
with open("artifacts/agent_alfworld_bench_llama31_8b_seed0_exploration_compare.csv", "w", newline="", encoding="utf-8") as f:
  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
  w.writeheader(); w.writerows(rows)
PY
```

#### 5.7a ALFWorld 8B routing sweep (optional)
Seed0 mode probes (`off/score_prior/loose/strict`) examples:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 0 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode strict --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_m01_strict.json
```

Roll out `loose` to seeds012:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 1 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_m01_loose.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 2 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_m01_loose.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 1 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1_llama31_8b_m01_loose.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 2 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed2_ruleerr_v1_llama31_8b_m01_loose.json
```

Summarize loose + compare to off:

```bash
python scripts/summarize_alfworld_agent_runs.py \
  --in_glob 'artifacts/agent_alfworld_bench_valid_*_eval10_seed*_ruleerr_v1_llama31_8b_m01_loose.json' \
  --out_runs_csv artifacts/agent_alfworld_bench_llama31_8b_loose_runs.csv \
  --out_summary_csv artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv \
  --out_json artifacts/agent_alfworld_bench_llama31_8b_loose_summary.json
```

```bash
python - <<'PY'
import csv

def read(path):
  out = {}
  with open(path, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
      out[r["split"]] = r
  return out

off = read("artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv")
loose = read("artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv")
rows = []
for split in sorted(set(off) | set(loose)):
  a = off.get(split, {})
  b = loose.get(split, {})
  rows.append({
    "split": split,
    "off_delta_success_mean": a.get("delta_success_mean", ""),
    "off_delta_calls_per_q_mean": a.get("delta_calls_per_q_mean", ""),
    "loose_delta_success_mean": b.get("delta_success_mean", ""),
    "loose_delta_calls_per_q_mean": b.get("delta_calls_per_q_mean", ""),
    "delta_calls_reduction_loose_vs_off": float(a.get("delta_calls_per_q_mean") or 0.0) - float(b.get("delta_calls_per_q_mean") or 0.0),
  })
with open("artifacts/agent_alfworld_bench_llama31_8b_off_vs_loose_compare.csv", "w", newline="", encoding="utf-8") as f:
  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
  w.writeheader(); w.writerows(rows)
PY
```

Llama-3.1-8B valid_unseen seed0 (fit + eval):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 0 \
  --fit_size 10 --fit_seed 0 --gate_percentile 10 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01.json
```

Freeze unseen threshold and run seeds1/2:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 1 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 2 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode off --bank_selector_mode legacy \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json
```

Summarize unseen seeds012:

```bash
python scripts/summarize_alfworld_agent_runs.py \
  --in_glob 'artifacts/agent_alfworld_bench_valid_unseen_eval10_seed*_ruleerr_v1_llama31_8b_p10_m01.json' \
  --out_runs_csv artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_runs.csv \
  --out_summary_csv artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_summary.csv \
  --out_json artifacts/agent_alfworld_bench_llama31_8b_validunseen_p10_m01_summary.json
```

Build seen+unseen dedup summary + compact table:

```bash
python - <<'PY'
import csv, json
from collections import defaultdict
from pathlib import Path

files = [
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01_errorv2.json",
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json",
  "artifacts/agent_alfworld_bench_valid_seen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json",
  "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_p10_m01.json",
  "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed1_ruleerr_v1_llama31_8b_p10_m01.json",
  "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed2_ruleerr_v1_llama31_8b_p10_m01.json",
]

def f(x, d=0.0):
  try:
    return float(x)
  except Exception:
    return float(d)

rows = []
for p in files:
  o = json.load(open(p))
  s = o.get("summary") or {}
  b = s.get("policy_bank_routes_total") or {}
  rows.append({
    "file": p, "split": o.get("split"), "seed": int(o.get("seed", 0)), "eval_size": int(o.get("eval_size", 0)),
    "gate_threshold": f(o.get("gate_threshold")), "accept_margin": f(o.get("accept_margin")),
    "baseline_success": f(s.get("baseline_success")), "policy_success": f(s.get("policy_success")), "delta_success": f(s.get("delta_success")),
    "help_minus_hurt": int(s.get("help_minus_hurt", 0)),
    "baseline_calls_per_q": f(s.get("baseline_calls_per_q")), "policy_calls_per_q": f(s.get("policy_calls_per_q")),
    "delta_calls_per_q": f(s.get("delta_calls_per_q")),
    "policy_routed_steps_total": int(s.get("policy_routed_steps_total", 0)),
    "policy_accepted_second_steps_total": int(s.get("policy_accepted_second_steps_total", 0)),
    "bank_routes_rule": int(b.get("rule", 0)), "bank_routes_exemplar": int(b.get("exemplar", 0)), "bank_routes_error": int(b.get("error", 0)),
  })

Path("artifacts").mkdir(parents=True, exist_ok=True)
with open("artifacts/agent_alfworld_bench_llama31_8b_runs_seenunseen_dedup.csv", "w", newline="", encoding="utf-8") as fcsv:
  w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()))
  w.writeheader(); w.writerows(rows)

by = defaultdict(list)
for r in rows:
  by[r["split"]].append(r)

def mean(vals):
  return sum(vals) / len(vals) if vals else 0.0

summary = []
for split in sorted(by):
  rs = by[split]
  summary.append({
    "split": split, "n_runs": len(rs), "eval_size_mean": mean([f(x["eval_size"]) for x in rs]),
    "baseline_success_mean": mean([f(x["baseline_success"]) for x in rs]),
    "policy_success_mean": mean([f(x["policy_success"]) for x in rs]),
    "delta_success_mean": mean([f(x["delta_success"]) for x in rs]),
    "help_minus_hurt_total": sum(int(x["help_minus_hurt"]) for x in rs),
    "baseline_calls_per_q_mean": mean([f(x["baseline_calls_per_q"]) for x in rs]),
    "policy_calls_per_q_mean": mean([f(x["policy_calls_per_q"]) for x in rs]),
    "delta_calls_per_q_mean": mean([f(x["delta_calls_per_q"]) for x in rs]),
    "policy_routed_steps_total_mean": mean([f(x["policy_routed_steps_total"]) for x in rs]),
    "policy_accepted_second_steps_total_mean": mean([f(x["policy_accepted_second_steps_total"]) for x in rs]),
    "bank_routes_rule_mean": mean([f(x["bank_routes_rule"]) for x in rs]),
    "bank_routes_exemplar_mean": mean([f(x["bank_routes_exemplar"]) for x in rs]),
    "bank_routes_error_mean": mean([f(x["bank_routes_error"]) for x in rs]),
    "gate_threshold_mean": mean([f(x["gate_threshold"]) for x in rs]),
  })

with open("artifacts/agent_alfworld_bench_llama31_8b_summary_seenunseen_dedup.csv", "w", newline="", encoding="utf-8") as fcsv:
  w = csv.DictWriter(fcsv, fieldnames=list(summary[0].keys()))
  w.writeheader(); w.writerows(summary)

main = [{
  "split": r["split"], "n_runs": r["n_runs"], "baseline_success_mean": r["baseline_success_mean"],
  "policy_success_mean": r["policy_success_mean"], "delta_success_mean": r["delta_success_mean"],
  "help_minus_hurt_total": r["help_minus_hurt_total"], "delta_calls_per_q_mean": r["delta_calls_per_q_mean"],
} for r in summary]
with open("artifacts/agent_alfworld_bench_llama31_8b_main_table.csv", "w", newline="", encoding="utf-8") as fcsv:
  w = csv.DictWriter(fcsv, fieldnames=list(main[0].keys()))
  w.writeheader(); w.writerows(main)
PY
```

### 5.10 ALFWorld budgeted-loose seeds012 (optional)
Run `legacy+loose` with route throttling:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode legacy \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json
```

Repeat for:
- seen seeds `1/2` with same seen threshold;
- unseen seeds `0/1/2` with unseen threshold `-0.09093921834772284`.

Summarize:

```bash
python scripts/summarize_alfworld_agent_runs.py \
  --in_glob 'artifacts/agent_alfworld_bench_valid_*_eval10_seed*_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json' \
  --out_runs_csv artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_runs.csv \
  --out_summary_csv artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv \
  --out_json artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.json
```

Compare with prior loose baseline:

```bash
python - <<'PY'
import csv

def read(path):
  out = {}
  with open(path, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
      out[r["split"]] = r
  return out

base = read("artifacts/agent_alfworld_bench_llama31_8b_loose_summary.csv")
new = read("artifacts/agent_alfworld_bench_llama31_8b_legacy_loose_budget8_cd2_m01_summary.csv")
rows = []
for split in sorted(set(base) | set(new)):
  b = base.get(split, {})
  n = new.get(split, {})
  rows.append({
    "split": split,
    "base_loose_delta_success_mean": b.get("delta_success_mean", ""),
    "base_loose_delta_calls_per_q_mean": b.get("delta_calls_per_q_mean", ""),
    "budgeted_delta_success_mean": n.get("delta_success_mean", ""),
    "budgeted_delta_calls_per_q_mean": n.get("delta_calls_per_q_mean", ""),
    "delta_calls_reduction_budgeted_vs_loose": float(b.get("delta_calls_per_q_mean") or 0.0) - float(n.get("delta_calls_per_q_mean") or 0.0),
  })
with open("artifacts/agent_alfworld_bench_llama31_8b_loose_vs_budget8cd2_compare.csv", "w", newline="", encoding="utf-8") as f:
  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
  w.writeheader(); w.writerows(rows)
PY
```

### 5.11 ALFWorld task-conditioned budgeted probes (seed0, optional)
Run the missing `valid_unseen` task-conditioned conservative config:

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 0 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_stuck_only --exemplar_task_type_conditioned --exemplar_candidate_top_k 12 \
  --rule_top_k 2 --exemplar_top_k 1 --error_top_k 2 \
  --bank_size_penalty_alpha 0.8 \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json
```

Run exemplar-permissive variant (seen + unseen):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_task_type_conditioned --exemplar_candidate_top_k 24 \
  --rule_top_k 2 --exemplar_top_k 1 --error_top_k 2 \
  --exemplar_score_scale 2.0 --bank_size_penalty_alpha 0.2 \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json
```

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_unseen --eval_size 10 --seed 0 \
  --gate_threshold -0.09093921834772284 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_task_type_conditioned --exemplar_candidate_top_k 24 \
  --rule_top_k 2 --exemplar_top_k 1 --error_top_k 2 \
  --exemplar_score_scale 2.0 --bank_size_penalty_alpha 0.2 \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json
```

Build seed0 compare table:

```bash
python - <<'PY'
import json, csv
from pathlib import Path

rows = []
configs = [
    ("loose_rule_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
    }),
    ("budgeted_loose_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
    }),
    ("taskcond_topk112_sizepen08_budget8_cd2_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_scale2_sizepen02_budget8_cd2_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
    }),
]
for mode, mp in configs:
    for split in ["valid_seen", "valid_unseen"]:
        p = Path(mp[split]); obj = json.loads(p.read_text(encoding="utf-8"))
        s = obj.get("summary", {}); b = s.get("policy_bank_routes_total", {})
        rows.append({
            "mode": mode, "split": split, "file": str(p), "exists": int(p.exists()),
            "baseline_success": float(s.get("baseline_success", 0.0)),
            "policy_success": float(s.get("policy_success", 0.0)),
            "delta_success": float(s.get("delta_success", 0.0)),
            "delta_calls_per_q": float(s.get("delta_calls_per_q", 0.0)),
            "policy_routed_steps_total": int(s.get("policy_routed_steps_total", 0)),
            "policy_accepted_second_steps_total": int(s.get("policy_accepted_second_steps_total", 0)),
            "bank_routes_rule": int(b.get("rule", 0)),
            "bank_routes_exemplar": int(b.get("exemplar", 0)),
            "bank_routes_error": int(b.get("error", 0)),
        })
with open("artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
```

### 5.12 ALFWorld task-conditioned plan-follow ablation (seed0, optional)
Run exopen + plan-follow (v1):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_task_type_conditioned --exemplar_candidate_top_k 24 \
  --rule_top_k 2 --exemplar_top_k 1 --error_top_k 2 \
  --exemplar_score_scale 2.0 --bank_size_penalty_alpha 0.2 \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --exemplar_plan_follow --exemplar_plan_follow_conf_margin 0.05 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json
```

Repeat for `valid_unseen` (threshold `-0.09093921834772284`) and output:
- `..._planfollow005.json`

Run tightened plan-follow (v2) with the same command set after pulling latest code and output:
- `..._planfollow005_v2.json`

Build compare table:

```bash
python - <<'PY'
import json, csv
from pathlib import Path

configs = [
    ("loose_rule_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
    }),
    ("budgeted_loose_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
    }),
    ("taskcond_topk112_sizepen08_budget8_cd2_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_topk112_sizepen08_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_scale2_sizepen02_budget8_cd2_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v1", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005.json",
    }),
    ("taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01_planfollow005_v2.json",
    }),
]

rows = []
for mode, mp in configs:
    for split in ("valid_seen", "valid_unseen"):
        p = Path(mp[split]); obj = json.loads(p.read_text(encoding="utf-8"))
        s = obj.get("summary", {}); b = s.get("policy_bank_routes_total", {})
        rows.append({
            "mode": mode, "split": split, "file": str(p), "exists": int(p.exists()),
            "baseline_success": float(s.get("baseline_success", 0.0)),
            "policy_success": float(s.get("policy_success", 0.0)),
            "delta_success": float(s.get("delta_success", 0.0)),
            "delta_calls_per_q": float(s.get("delta_calls_per_q", 0.0)),
            "policy_routed_steps_total": int(s.get("policy_routed_steps_total", 0)),
            "policy_accepted_second_steps_total": int(s.get("policy_accepted_second_steps_total", 0)),
            "bank_routes_rule": int(b.get("rule", 0)),
            "bank_routes_exemplar": int(b.get("exemplar", 0)),
            "bank_routes_error": int(b.get("error", 0)),
        })

with open("artifacts/agent_alfworld_bench_llama31_8b_seed0_taskcond_planfollow_compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
```

### 5.13 ALFWorld goal-entity rerank sweep (seed0, optional)
Run goal-conditioned exemplar rerank (`overlap_min=2/3`):

```bash
python scripts/eval_alfworld_agent_conf_gate.py \
  --model_path /cephfs/shared/hf_cache/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/5206a32e0bd3067aef1ce90f5528ade7d866253f \
  --split valid_seen --eval_size 10 --seed 0 \
  --gate_threshold -0.060962221839211204 \
  --accept_margin 0.1 --max_steps 20 --max_new_tokens 48 \
  --retrieval_top_k 3 --schema_filter_mode loose --bank_selector_mode score_prior \
  --exemplar_task_type_conditioned --exemplar_candidate_top_k 24 \
  --exemplar_goal_rerank --exemplar_goal_overlap_min 2 \
  --rule_top_k 2 --exemplar_top_k 1 --error_top_k 2 \
  --exemplar_score_scale 2.0 --bank_size_penalty_alpha 0.2 \
  --route_budget_per_episode 8 --route_cooldown_steps 2 \
  --rule_experiences_json artifacts/exp_lib_alfworld_rules_v1.json \
  --exemplar_experiences_json artifacts/exp_lib_alfworld_exemplar_traj_v1_top200.json \
  --error_experiences_json artifacts/exp_lib_alfworld_error_v1.json \
  --out_json artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m01.json
```

Repeat for:
- `valid_unseen` with threshold `-0.09093921834772284`;
- `overlap_min=3` outputs (`...goalrerank3...`);
- optional probes:
  - `goalrerank2 + m=0.0`
  - `goalrerank2 + prefer_error_on_stuck`
  - `goalrerank3 + m=0.0` (unseen).

Build compact sweep table:

```bash
python - <<'PY'
import json, csv
from pathlib import Path

modes = [
    ("loose_rule_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_m01_loose.json",
    }),
    ("budgeted_loose_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_v1_llama31_8b_legacy_loose_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_base_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_goalrerank1_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank1_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank1_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_goalrerank2_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank2_budget8_cd2_m01.json",
    }),
    ("taskcond_exopen_goalrerank3_m01", {
        "valid_seen": "artifacts/agent_alfworld_bench_valid_seen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_budget8_cd2_m01.json",
        "valid_unseen": "artifacts/agent_alfworld_bench_valid_unseen_eval10_seed0_ruleerr_exemplar_trajv1_top200_llama31_8b_scoreprior_loose_taskcond_exopen_scale2_sizepen02_goalrerank3_budget8_cd2_m01.json",
    }),
]

rows = []
for mode, m in modes:
    for split in ("valid_seen", "valid_unseen"):
        p = Path(m[split]); obj = json.loads(p.read_text(encoding="utf-8"))
        s = obj.get("summary", {}); b = s.get("policy_bank_routes_total", {})
        rows.append({
            "mode": mode, "split": split, "file": str(p), "exists": int(p.exists()),
            "baseline_success": float(s.get("baseline_success", 0.0)),
            "policy_success": float(s.get("policy_success", 0.0)),
            "delta_success": float(s.get("delta_success", 0.0)),
            "help_minus_hurt": int(s.get("help_minus_hurt", 0)),
            "delta_calls_per_q": float(s.get("delta_calls_per_q", 0.0)),
            "policy_routed_steps_total": int(s.get("policy_routed_steps_total", 0)),
            "policy_accepted_second_steps_total": int(s.get("policy_accepted_second_steps_total", 0)),
            "bank_routes_rule": int(b.get("rule", 0)),
            "bank_routes_exemplar": int(b.get("exemplar", 0)),
            "bank_routes_error": int(b.get("error", 0)),
        })

with open("artifacts/agent_alfworld_bench_llama31_8b_seed0_breakthrough_explore_compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
PY
```
