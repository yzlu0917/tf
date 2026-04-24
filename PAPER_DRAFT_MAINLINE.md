# Draft Mainline (NeurIPS-facing)

## Title candidate
**Training-Free Applicability Control for Prompt-Injected Rule Memory: Maximizing Help−Hurt Under Fixed Compute**

## One-sentence claim
In prompt-injected rule/exemplar memory, the dominant failure mode is **misapplication** (wrongly applying memory), and a training-free pipeline of **routing + acceptance + governance** improves the accuracy–cost frontier while reducing negative transfer.

## Core contributions (2 + 2)
1. **Mechanism:** retrieval match is weakly aligned with usefulness; help/hurt is better explained by applicability failures.
2. **Method:** training-free conf-gate + choose-by-confidence + bank routing (rule vs exemplar) under compute-matched control.
3. **Governance interface:** schema-first memory (`WHEN/NOT/DO`) with verifiable operations (delete/modify/merge).
4. **Closed-loop evidence:** train-side evidence → refine/retire ops → multi-seed test behavior (in-domain + OOD).

## Protocol lock (for all headline numbers)
- fixed model/checkpoint and prompt family;
- fixed gate budget (`p35`) unless explicitly swept;
- compute-matched retry baseline;
- disjoint fit→test protocol for choose-margin;
- multi-seed reporting (`0/1/2`) with mean/std.

## Main tables (paper source-of-truth)
- strict fit→test routing/acceptance table: `artifacts/paper_main_strict_table.csv`
- closed-loop best-iteration table: `artifacts/paper_closed_loop_best_iterations_table.csv`
- paired significance table: `artifacts/paper_significance_summary.csv`
- consolidated mechanism table: `artifacts/paper_mechanism_summary.csv`
- auto-exported LaTeX tables bundle: `artifacts/paper_tables_auto.tex`
- auto claims summary: `artifacts/paper_claims_summary.md`
- closed-loop iteration tables:
  - `artifacts/closed_loop_svamp_refine_iterations_table.csv`
  - `artifacts/closed_loop_asdiv_refine_iterations_table.csv`
  - `artifacts/closed_loop_multiarith_refine_iterations_table.csv`

## Main figures (current artifact mapping)
- Figure 1 (accuracy–cost–oracle-gap scaling):  
  `artifacts/svamp_negtransfer_scaling_rawbig_x20_eval200_gatep35_seeds012_oracle.png`
- Figure 2 (help/hurt + confidence diagnostics):  
  `artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv` (+ per-bank JSONs)
- Figure 3 (closed-loop refinement iterations):  
  `artifacts/closed_loop_svamp_refine_iterations_plot.png`  
  `artifacts/closed_loop_asdiv_refine_iterations_plot.png`  
  `artifacts/closed_loop_multiarith_refine_iterations_plot.png`

## Misapplication direct evidence
- schema-level analyzer: `scripts/analyze_schema_misapplication.py`
- comparison table: `artifacts/misapplication_refinement_compare.csv`
- help-vs-hurt NOT-violation plots:
  - `artifacts/misapplication_asdiv_notviolation_help_vs_hurt.png`
  - `artifacts/misapplication_multiarith_notviolation_help_vs_hurt.png`

## Risks to preempt in writing
1. **“Just more compute”** → explicit retry baseline in all headline tables.
2. **“Heuristic hardcode”** → config-driven schema/spec + reusable summarizers.
3. **“Single-dataset overfit”** → SVAMP + ASDiv + MultiArith multi-seed.
4. **“Gating novelty incremental”** → emphasize mechanism + help/hurt + governance loop.

## Significance snapshot (current)
- retry vs baseline: no significant gain (SVAMP/ASDiv exact tie; MultiArith CI crosses 0).
- strict best policies: SVAMP dual and ASDiv cascade(exemplar→rule) are strongly significant vs baseline.
- MultiArith: rule chooseconf is positive but not significant; exemplar chooseconf is significantly negative.
- closed-loop: refined5 significantly improves ASDiv vs curated/refined4 and MultiArith vs refined4.

## Immediate writing TODOs
1. Polish `artifacts/paper_tables_auto.tex` formatting for target venue style (width/ablation split).
2. Draft Related Work contrasts (TARG/Self-RAG/memory governance/security).
3. Add limitation section: row-level mismatch saturation under top-k and implications.

## Draft status
- short scaffold: `PAPER_DRAFT_MAINLINE.md`
- full narrative draft: `PAPER_NEURIPS_FULL_DRAFT_V2.md`
- bundle reproduction: `REPRODUCE_PAPER_BUNDLE.md`
- agent bridge pilot: `REPORT_2026_02_07_AGENT_PILOT.md`
