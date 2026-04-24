#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python scripts/summarize_significance.py \
  --in_glob "artifacts/signif_*.json" \
  --out_csv artifacts/paper_significance_summary.csv \
  --out_json artifacts/paper_significance_summary.json

python scripts/build_mechanism_summary.py \
  --main_table_csv artifacts/paper_main_strict_table.csv \
  --conf_table_csv artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv \
  --misapp_csv artifacts/misapplication_refinement_compare.csv \
  --best_iter_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --out_csv artifacts/paper_mechanism_summary.csv \
  --out_json artifacts/paper_mechanism_summary.json

if [ -f artifacts/paper_verifier_baseline_table.csv ] || [ -f artifacts/paper_selfconsistency_baseline_table.csv ]; then
  python scripts/build_retrieval_only_controls_summary.py \
    --verifier_csv artifacts/paper_verifier_baseline_table.csv \
    --selfconsistency_csv artifacts/paper_selfconsistency_baseline_table.csv \
    --out_csv artifacts/paper_retrieval_only_controls_summary.csv \
    --out_md artifacts/paper_retrieval_only_controls_summary.md \
    --out_json artifacts/paper_retrieval_only_controls_summary.json
fi

if [ -f artifacts/paper_retrieval_only_controls_summary.csv ]; then
  python scripts/build_retrieval_only_main_table.py \
    --controls_csv artifacts/paper_retrieval_only_controls_summary.csv \
    --out_csv artifacts/paper_retrieval_only_main_table.csv \
    --out_md artifacts/paper_retrieval_only_main_table.md \
    --out_json artifacts/paper_retrieval_only_main_table.json
fi

if [ -f artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv ]; then
  python scripts/build_component_isolation_summary.py \
    --unified_csv artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv \
    --closed_loop_csv artifacts/paper_closed_loop_best_iterations_table.csv \
    --out_csv artifacts/paper_component_isolation_summary.csv \
    --out_md artifacts/paper_component_isolation_summary.md \
    --out_json artifacts/paper_component_isolation_summary.json
fi

if [ -f artifacts/paper_component_isolation_summary.csv ]; then
  python scripts/build_component_isolation_main_table.py \
    --components_csv artifacts/paper_component_isolation_summary.csv \
    --out_csv artifacts/paper_component_isolation_main_table.csv \
    --out_md artifacts/paper_component_isolation_main_table.md \
    --out_json artifacts/paper_component_isolation_main_table.json
fi

if [ -f artifacts/paper_retrieval_only_controls_summary.csv ] && [ -f artifacts/paper_component_isolation_summary.csv ]; then
  python scripts/build_tf_baseline_family_summary.py \
    --controls_csv artifacts/paper_retrieval_only_controls_summary.csv \
    --components_csv artifacts/paper_component_isolation_summary.csv \
    --out_csv artifacts/paper_tf_baseline_family_summary.csv \
    --out_md artifacts/paper_tf_baseline_family_summary.md \
    --out_json artifacts/paper_tf_baseline_family_summary.json
fi

if [ -f artifacts/svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json ] && [ -f artifacts/asdiv_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json ] && [ -f artifacts/multiarith_retrieval5_rawbig_x20_L200_seed0_eval180_dedup.json ]; then
  python scripts/build_tfgrpo_vanilla_baseline_summary.py
fi

if [ -f artifacts/cross_domain_summary.csv ]; then
  python scripts/build_cross_domain_promotion_summary.py \
    --cross_domain_csv artifacts/cross_domain_summary.csv \
    --out_csv artifacts/paper_cross_domain_promotion_summary.csv \
    --out_md artifacts/paper_cross_domain_promotion_summary.md \
    --out_json artifacts/paper_cross_domain_promotion_summary.json
fi

if [ -f artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.csv ] && [ -f artifacts/arc_easy_compute_matched_retry_eval200_p35_seeds012.csv ] && [ -f artifacts/arc_challenge_compute_matched_retry_eval200_seeds012.csv ]; then
  python scripts/build_cross_domain_main_table.py \
    --openbookqa_csv artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.csv \
    --arc_easy_csv artifacts/arc_easy_compute_matched_retry_eval200_p35_seeds012.csv \
    --arc_challenge_csv artifacts/arc_challenge_compute_matched_retry_eval200_seeds012.csv \
    --out_csv artifacts/paper_cross_domain_main_table.csv \
    --out_md artifacts/paper_cross_domain_main_table.md \
    --out_json artifacts/paper_cross_domain_main_table.json
fi

if [ -f artifacts/asdiv_counterfactual_applicability_summary.json ] && [ -f artifacts/multiarith_counterfactual_applicability_summary.json ]; then
  python scripts/build_counterfactual_overview.py \
    --summary_jsons \
      artifacts/asdiv_counterfactual_applicability_summary.json \
      artifacts/multiarith_counterfactual_applicability_summary.json \
    --out_csv artifacts/paper_counterfactual_overview.csv \
    --out_json artifacts/paper_counterfactual_overview.json \
    --out_md artifacts/paper_counterfactual_overview.md
fi

ASDIV_FIXED_COUNTERFACTUAL_JSON=""
if [ -f artifacts/asdiv_fixed_retrieval_counterfactual_v6e58_summary_seeds012.json ]; then
  ASDIV_FIXED_COUNTERFACTUAL_JSON="artifacts/asdiv_fixed_retrieval_counterfactual_v6e58_summary_seeds012.json"
elif [ -f artifacts/asdiv_fixed_retrieval_counterfactual_v4_summary_seeds012.json ]; then
  ASDIV_FIXED_COUNTERFACTUAL_JSON="artifacts/asdiv_fixed_retrieval_counterfactual_v4_summary_seeds012.json"
elif [ -f artifacts/asdiv_fixed_retrieval_counterfactual_summary.json ]; then
  ASDIV_FIXED_COUNTERFACTUAL_JSON="artifacts/asdiv_fixed_retrieval_counterfactual_summary.json"
fi

MULTIARITH_FIXED_COUNTERFACTUAL_JSON=""
if [ -f artifacts/multiarith_fixed_retrieval_counterfactual_summary.json ]; then
  MULTIARITH_FIXED_COUNTERFACTUAL_JSON="artifacts/multiarith_fixed_retrieval_counterfactual_summary.json"
fi

if [ -n "$ASDIV_FIXED_COUNTERFACTUAL_JSON" ] && [ -n "$MULTIARITH_FIXED_COUNTERFACTUAL_JSON" ]; then
  python scripts/build_counterfactual_overview.py \
    --summary_jsons \
      "$ASDIV_FIXED_COUNTERFACTUAL_JSON" \
      "$MULTIARITH_FIXED_COUNTERFACTUAL_JSON" \
    --out_csv artifacts/paper_fixed_counterfactual_overview.csv \
    --out_json artifacts/paper_fixed_counterfactual_overview.json \
    --out_md artifacts/paper_fixed_counterfactual_overview.md
fi

if [ -f artifacts/paper_counterfactual_overview.csv ] && [ -f artifacts/paper_fixed_counterfactual_overview.csv ]; then
  python scripts/build_counterfactual_main_table.py \
    --noisy_csv artifacts/paper_counterfactual_overview.csv \
    --fixed_csv artifacts/paper_fixed_counterfactual_overview.csv \
    --out_csv artifacts/paper_counterfactual_main_table.csv \
    --out_md artifacts/paper_counterfactual_main_table.md \
    --out_json artifacts/paper_counterfactual_main_table.json
fi

python scripts/build_paper_claims_summary.py \
  --main_csv artifacts/paper_main_strict_table.csv \
  --signif_csv artifacts/paper_significance_summary.csv \
  --closed_loop_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --controls_csv artifacts/paper_retrieval_only_controls_summary.csv \
  --components_csv artifacts/paper_component_isolation_summary.csv \
  --cross_domain_csv artifacts/paper_cross_domain_promotion_summary.csv \
  --retrieval_main_csv artifacts/paper_retrieval_only_main_table.csv \
  --component_main_csv artifacts/paper_component_isolation_main_table.csv \
  --tfgrpo_vanilla_csv artifacts/paper_tfgrpo_vanilla_main_table.csv \
  --external_aime24_csv artifacts/external_aime24_comparison.csv \
  --counterfactual_csv artifacts/paper_counterfactual_overview.csv \
  --fixed_counterfactual_csv artifacts/paper_fixed_counterfactual_overview.csv \
  --counterfactual_main_csv artifacts/paper_counterfactual_main_table.csv \
  --counterfactual_direct_pairwise_json artifacts/asdiv_fixed_retrieval_repair_v6e58_vs_corrupt_v6e58_seeds012_pairwise.json \
  --out_json artifacts/paper_claims_summary.json \
  --out_md artifacts/paper_claims_summary.md

python scripts/export_paper_tables_latex.py \
  --main_csv artifacts/paper_main_strict_table.csv \
  --closed_loop_csv artifacts/paper_closed_loop_best_iterations_table.csv \
  --signif_csv artifacts/paper_significance_summary.csv \
  --mechanism_csv artifacts/paper_mechanism_summary.csv \
  --retrieval_main_csv artifacts/paper_retrieval_only_main_table.csv \
  --component_main_csv artifacts/paper_component_isolation_main_table.csv \
  --tf_family_csv artifacts/paper_tf_baseline_family_summary.csv \
  --cross_domain_csv artifacts/paper_cross_domain_main_table.csv \
  --counterfactual_main_csv artifacts/paper_counterfactual_main_table.csv \
  --out_tex artifacts/paper_tables_auto.tex

echo "Paper bundle generated:"
echo "  - artifacts/paper_significance_summary.csv"
echo "  - artifacts/paper_mechanism_summary.csv"
echo "  - artifacts/paper_claims_summary.md"
echo "  - artifacts/paper_retrieval_only_controls_summary.md"
echo "  - artifacts/paper_retrieval_only_main_table.md"
echo "  - artifacts/paper_component_isolation_summary.md"
echo "  - artifacts/paper_component_isolation_main_table.md"
echo "  - artifacts/paper_tf_baseline_family_summary.md"
echo "  - artifacts/paper_tfgrpo_vanilla_main_table.md"
echo "  - artifacts/paper_cross_domain_promotion_summary.md"
echo "  - artifacts/paper_cross_domain_main_table.md"
echo "  - artifacts/paper_counterfactual_overview.md"
echo "  - artifacts/paper_fixed_counterfactual_overview.md"
echo "  - artifacts/paper_counterfactual_main_table.md"
echo "  - artifacts/paper_tables_auto.tex"
