# Training-Free Applicability Control for Prompt-Injected Memory

## Abstract (draft)
Prompt-injected rule/exemplar memory can improve reasoning without parameter updates, but it often causes negative transfer when memory is misapplied. We study this setting under a strict training-free protocol and show that retrieval-style matching signals are insufficient to predict utility, while confidence-based applicability signals better separate help from hurt. We propose a training-free pipeline with (i) confidence-based routing, (ii) confidence-based acceptance rollback, and (iii) schema-based memory governance with evidence-driven refine/retire operations. On SVAMP, ASDiv, and MultiArith, the method improves the accuracy-cost frontier under compute-matched controls and yields statistically significant gains on key settings. We further provide direct schema-level misapplication evidence (NOT/W WHEN violations) and multi-seed closed-loop refinement results.

## 1. Problem Statement
Given baseline output \(y_b\) and optional second-pass memory-injected output \(y_m\), optimize a test-time policy that maximizes:
- utility objective: `Help - Hurt`;
- quality objective: accuracy;
- budget constraint: fixed expected calls/query.

This focuses on **applicability** (when memory should be used), not stronger retrieval alone.

## 2. Method (training-free)
- **Routing:** confidence gate decides whether to run second pass.
- **Acceptance:** choose second-pass answer only if `second_conf >= base_conf + margin`.
- **Memory governance:** schema-first memory (`WHEN/NOT/DO`) with refine ops (`add/modify/delete/merge`) from observed help/hurt evidence.
- **Bank routing:** rule vs exemplar memories are evaluated under the same objective.

## 3. Main Empirical Results (strict fit→test)
From `artifacts/paper_main_strict_table.csv`:
- SVAMP: baseline `74.0%`, best `dual 81.0%`, oracle `84.5%`.
- ASDiv: baseline `77.5%`, best `cascade(exemplar→rule) 85.2%`, oracle `87.0%`.
- MultiArith: baseline `87.8%`, best `rule choose 89.1%`, oracle `92.8%`.

Compute-matched retry does not explain gains:
- SVAMP retry `74.0%`, ASDiv retry `77.5%`, MultiArith retry `88.0%`.

## 4. Significance Summary (paired)
From `artifacts/paper_significance_summary.csv`:
- SVAMP dual vs baseline: `Δacc=+0.0700`, 95% CI `[+0.0433,+0.0983]`, `p=9.67e-07`.
- ASDiv cascade(ex→rule) vs baseline: `Δacc=+0.0767`, 95% CI `[+0.0550,+0.1000]`, `p=3.80e-11`.
- MultiArith rule choose vs baseline: `Δacc=+0.0130`, CI crosses zero, `p=0.143`.
- MultiArith exemplar choose vs baseline: `Δacc=-0.0278`, 95% CI negative, `p=0.0026`.

## 5. Mechanism Evidence
Confidence/help-hurt diagnostics (strict):
- SVAMP: rule bank strongly positive (`Help−Hurt=+34`).
- ASDiv: exemplar bank dominates (`+30` vs rule `+11`).
- MultiArith: exemplar bank strongly harmful (`-63`), rule also unstable (`-27`).

Schema misapplication evidence (closed-loop OOD):
- ASDiv refined5 improves over refined4/curated with reduced mismatch/WHEN-miss.
- MultiArith refined5 improves over refined4 with positive `Help−Hurt`.
- NOT-violation concentration in hurt cases remains a direct misapplication signature.

## 6. Closed-loop Governance
From `artifacts/paper_closed_loop_best_iterations_table.csv`:
- SVAMP best: refined4 (`80.3%`, `Help−Hurt=+38`).
- ASDiv best: refined5 (`78.5%`, `Help−Hurt=+6`).
- MultiArith best: refined5 (`90.4%`, `Help−Hurt=+14`).

## 7. Reproducibility Artifacts
- main strict table: `artifacts/paper_main_strict_table.csv`
- closed-loop best table: `artifacts/paper_closed_loop_best_iterations_table.csv`
- significance table: `artifacts/paper_significance_summary.csv`
- mechanism table: `artifacts/paper_mechanism_summary.csv`
- LaTeX bundle: `artifacts/paper_tables_auto.tex`

## 8. Current Gaps Before Submission
- add a full related-work contrast paragraph against TARG/Self-RAG/memory-security.
- polish figure aesthetics and move secondary ablations to appendix.
- expand robustness section on row-level mismatch saturation and top-k effects.
