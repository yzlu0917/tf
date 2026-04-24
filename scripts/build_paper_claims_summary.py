from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _best_policy_from_main(row: dict[str, str]) -> tuple[str, float | None]:
    cands = [
        ("rule_choose", _to_float(row.get("rule_choose_mean"))),
        ("exemplar_choose", _to_float(row.get("exemplar_choose_mean"))),
        ("cascade_rule_then_exemplar", _to_float(row.get("cascade_rule_then_exemplar_mean"))),
        ("cascade_exemplar_then_rule", _to_float(row.get("cascade_exemplar_then_rule_mean"))),
        ("dual", _to_float(row.get("dual_mean"))),
    ]
    return max(cands, key=lambda x: -1e9 if x[1] is None else x[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_csv", type=str, default="artifacts/paper_main_strict_table.csv")
    parser.add_argument("--signif_csv", type=str, default="artifacts/paper_significance_summary.csv")
    parser.add_argument("--closed_loop_csv", type=str, default="artifacts/paper_closed_loop_best_iterations_table.csv")
    parser.add_argument("--controls_csv", type=str, default="artifacts/paper_retrieval_only_controls_summary.csv")
    parser.add_argument("--components_csv", type=str, default="artifacts/paper_component_isolation_summary.csv")
    parser.add_argument("--cross_domain_csv", type=str, default="artifacts/paper_cross_domain_promotion_summary.csv")
    parser.add_argument("--retrieval_main_csv", type=str, default="artifacts/paper_retrieval_only_main_table.csv")
    parser.add_argument("--component_main_csv", type=str, default="artifacts/paper_component_isolation_main_table.csv")
    parser.add_argument("--tf_family_csv", type=str, default="artifacts/paper_tf_baseline_family_summary.csv")
    parser.add_argument("--tfgrpo_vanilla_csv", type=str, default="artifacts/paper_tfgrpo_vanilla_main_table.csv")
    parser.add_argument("--external_aime24_csv", type=str, default="artifacts/external_aime24_comparison.csv")
    parser.add_argument("--counterfactual_csv", type=str, default="artifacts/paper_counterfactual_overview.csv")
    parser.add_argument("--fixed_counterfactual_csv", type=str, default="artifacts/paper_fixed_counterfactual_overview.csv")
    parser.add_argument("--counterfactual_main_csv", type=str, default="artifacts/paper_counterfactual_main_table.csv")
    parser.add_argument("--counterfactual_direct_pairwise_json", type=str, default="")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    args = parser.parse_args()

    main_rows = _read_csv(Path(args.main_csv))
    signif_rows = _read_csv(Path(args.signif_csv))
    closed_rows = _read_csv(Path(args.closed_loop_csv))
    controls_path = Path(args.controls_csv)
    controls_rows = _read_csv(controls_path) if controls_path.exists() else []
    components_path = Path(args.components_csv)
    components_rows = _read_csv(components_path) if components_path.exists() else []
    cross_domain_path = Path(args.cross_domain_csv)
    cross_domain_rows = _read_csv(cross_domain_path) if cross_domain_path.exists() else []
    retrieval_main_path = Path(args.retrieval_main_csv)
    retrieval_main_rows = _read_csv(retrieval_main_path) if retrieval_main_path.exists() else []
    component_main_path = Path(args.component_main_csv)
    component_main_rows = _read_csv(component_main_path) if component_main_path.exists() else []
    tf_family_path = Path(args.tf_family_csv)
    tf_family_rows = _read_csv(tf_family_path) if tf_family_path.exists() else []
    tfgrpo_vanilla_path = Path(args.tfgrpo_vanilla_csv)
    tfgrpo_vanilla_rows = _read_csv(tfgrpo_vanilla_path) if tfgrpo_vanilla_path.exists() else []
    external_aime24_path = Path(args.external_aime24_csv)
    external_aime24_rows = _read_csv(external_aime24_path) if external_aime24_path.exists() else []
    counterfactual_path = Path(args.counterfactual_csv)
    counterfactual_rows = _read_csv(counterfactual_path) if counterfactual_path.exists() else []
    fixed_counterfactual_path = Path(args.fixed_counterfactual_csv)
    fixed_counterfactual_rows = _read_csv(fixed_counterfactual_path) if fixed_counterfactual_path.exists() else []
    counterfactual_main_path = Path(args.counterfactual_main_csv)
    counterfactual_main_rows = _read_csv(counterfactual_main_path) if counterfactual_main_path.exists() else []
    counterfactual_direct_pairwise = {}
    if args.counterfactual_direct_pairwise_json:
        counterfactual_direct_pairwise_path = Path(args.counterfactual_direct_pairwise_json)
        if counterfactual_direct_pairwise_path.exists():
            counterfactual_direct_pairwise = _read_json(counterfactual_direct_pairwise_path)

    signif_by_file = {str(r.get("file", "")).strip(): r for r in signif_rows}
    main_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in main_rows}
    closed_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in closed_rows}

    strict_claims: list[dict[str, Any]] = []
    for ds in ["svamp", "asdiv", "multiarith"]:
        row = main_by_ds.get(ds)
        if row is None:
            continue
        baseline = _to_float(row.get("baseline_mean"))
        retry = _to_float(row.get("retry_mean"))
        calls_single = _to_float(row.get("single_bank_calls_mean"))
        best_name, best_acc = _best_policy_from_main(row)
        strict_claims.append(
            {
                "dataset": ds,
                "baseline_acc": baseline,
                "retry_acc": retry,
                "best_policy": best_name,
                "best_policy_acc": best_acc,
                "best_policy_delta_vs_baseline": None if baseline is None or best_acc is None else (best_acc - baseline),
                "single_bank_calls_per_query": calls_single,
                "oracle_acc": _to_float(row.get("oracle_mean")),
            }
        )

    retry_checks = []
    for ds, file_name in [
        ("svamp", "signif_svamp_retry_vs_baseline.json"),
        ("asdiv", "signif_asdiv_retry_vs_baseline.json"),
        ("multiarith", "signif_multiarith_retry_vs_baseline.json"),
    ]:
        r = signif_by_file.get(file_name, {})
        retry_checks.append(
            {
                "dataset": ds,
                "delta_acc": _to_float(r.get("delta_acc_mean")),
                "ci95_lo": _to_float(r.get("delta_acc_ci95_lo")),
                "ci95_hi": _to_float(r.get("delta_acc_ci95_hi")),
                "mcnemar_p": _to_float(r.get("mcnemar_p_two_sided")),
            }
        )

    key_signif = []
    for file_name in [
        "signif_svamp_dual_choose_vs_baseline.json",
        "signif_asdiv_cascade_exemplar_then_rule_vs_baseline.json",
        "signif_multiarith_rule_choose_vs_baseline.json",
        "signif_multiarith_exemplar_choose_vs_baseline.json",
        "signif_asdiv_refined5_vs_curated.json",
        "signif_asdiv_refined5_vs_refined4.json",
        "signif_multiarith_refined5_vs_refined4.json",
    ]:
        r = signif_by_file.get(file_name)
        if r is None:
            continue
        key_signif.append(
            {
                "comparison_file": file_name,
                "delta_acc": _to_float(r.get("delta_acc_mean")),
                "ci95_lo": _to_float(r.get("delta_acc_ci95_lo")),
                "ci95_hi": _to_float(r.get("delta_acc_ci95_hi")),
                "help_minus_hurt_total": _to_float(r.get("help_minus_hurt_total")),
                "mcnemar_p": _to_float(r.get("mcnemar_p_two_sided")),
            }
        )

    closed_loop_claims = []
    for ds in ["svamp", "asdiv", "multiarith"]:
        r = closed_by_ds.get(ds)
        if r is None:
            continue
        closed_loop_claims.append(
            {
                "dataset": ds,
                "best_iteration": r.get("best_iteration"),
                "best_acc_mean": _to_float(r.get("best_acc_mean")),
                "best_help_minus_hurt": _to_float(r.get("best_help_minus_hurt")),
                "best_gap_close_mean": _to_float(r.get("best_gap_close_mean")),
                "best_mismatch_doc_rate": _to_float(r.get("best_mismatch_doc_rate")),
            }
        )

    controls_claims = []
    for row in controls_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        controls_claims.append(
            {
                "dataset": ds,
                "best_non_memory_control": row.get("best_non_memory_control"),
                "best_non_memory_acc": _to_float(row.get("best_non_memory_acc")),
                "best_non_memory_minus_baseline": _to_float(row.get("best_non_memory_minus_baseline")),
                "gated_minus_best_non_memory": _to_float(row.get("gated_minus_best_non_memory")),
            }
        )

    component_claims = []
    for row in components_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        component_claims.append(
            {
                "dataset": ds,
                "best_gate_method": row.get("best_gate_method"),
                "best_choose_method": row.get("best_choose_method"),
                "best_multibank_method": row.get("best_multibank_method"),
                "gate_minus_baseline": _to_float(row.get("gate_minus_baseline")),
                "choose_minus_gate": _to_float(row.get("choose_minus_gate")),
                "multibank_minus_choose": _to_float(row.get("multibank_minus_choose")),
                "governed_minus_multibank": _to_float(row.get("governed_minus_multibank")),
            }
        )

    cross_domain_claims = []
    for row in cross_domain_rows:
        ds = str(row.get("dataset", "")).strip()
        if not ds:
            continue
        cross_domain_claims.append(
            {
                "dataset": ds,
                "promotion_tier": row.get("promotion_tier"),
                "pattern": row.get("pattern"),
                "best_memory_control": row.get("best_memory_control"),
                "best_memory_minus_baseline": _to_float(row.get("best_memory_minus_baseline")),
                "gate_minus_retrieval": _to_float(row.get("gate_minus_retrieval")),
            }
        )

    counterfactual_claims = []
    for row in counterfactual_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        counterfactual_claims.append(
            {
                "dataset": ds,
                "original_acc": _to_float(row.get("original_acc")),
                "repair_acc": _to_float(row.get("repair_acc")),
                "corrupt_acc": _to_float(row.get("corrupt_acc")),
                "repair_delta_acc": _to_float(row.get("repair_delta_acc")),
                "repair_help_minus_hurt": _to_float(row.get("repair_help_minus_hurt")),
                "repair_identical_second_pass_rate": _to_float(row.get("repair_identical_second_pass_rate")),
                "corrupt_delta_acc": _to_float(row.get("corrupt_delta_acc")),
                "corrupt_help_minus_hurt": _to_float(row.get("corrupt_help_minus_hurt")),
                "corrupt_identical_second_pass_rate": _to_float(row.get("corrupt_identical_second_pass_rate")),
            }
        )

    fixed_counterfactual_claims = []
    for row in fixed_counterfactual_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        fixed_counterfactual_claims.append(
            {
                "dataset": ds,
                "original_acc": _to_float(row.get("original_acc")),
                "repair_acc": _to_float(row.get("repair_acc")),
                "corrupt_acc": _to_float(row.get("corrupt_acc")),
                "repair_delta_acc": _to_float(row.get("repair_delta_acc")),
                "repair_help_minus_hurt": _to_float(row.get("repair_help_minus_hurt")),
                "repair_identical_second_pass_rate": _to_float(row.get("repair_identical_second_pass_rate")),
                "corrupt_delta_acc": _to_float(row.get("corrupt_delta_acc")),
                "corrupt_help_minus_hurt": _to_float(row.get("corrupt_help_minus_hurt")),
                "corrupt_identical_second_pass_rate": _to_float(row.get("corrupt_identical_second_pass_rate")),
            }
        )

    out_obj = {
        "strict_claims": strict_claims,
        "retry_controls": retry_checks,
        "key_significance": key_signif,
        "closed_loop_claims": closed_loop_claims,
        "retrieval_only_controls": controls_claims,
        "retrieval_only_main_table": retrieval_main_rows,
        "component_isolation": component_claims,
        "component_isolation_main_table": component_main_rows,
        "training_free_baseline_family": tf_family_rows,
        "tfgrpo_vanilla_main_table": tfgrpo_vanilla_rows,
        "external_aime24_comparison": external_aime24_rows,
        "cross_domain_promotion": cross_domain_claims,
        "counterfactual_applicability": counterfactual_claims,
        "fixed_counterfactual_applicability": fixed_counterfactual_claims,
        "counterfactual_main_table": counterfactual_main_rows,
        "counterfactual_direct_pairwise": counterfactual_direct_pairwise,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = []
    md_lines.append("# Paper Claims Summary (auto-generated)")
    md_lines.append("")
    md_lines.append("## Strict main claims")
    for c in strict_claims:
        md_lines.append(
            f"- {c['dataset']}: baseline={_fmt(c['baseline_acc'])}, "
            f"best={c['best_policy']}({_fmt(c['best_policy_acc'])}), "
            f"delta={_fmt(c['best_policy_delta_vs_baseline'])}, "
            f"retry={_fmt(c['retry_acc'])}, calls(single)={_fmt(c['single_bank_calls_per_query'],3)}"
        )
    md_lines.append("")
    md_lines.append("## Compute-matched retry controls")
    for c in retry_checks:
        md_lines.append(
            f"- {c['dataset']}: delta={_fmt(c['delta_acc'])}, "
            f"CI=[{_fmt(c['ci95_lo'])},{_fmt(c['ci95_hi'])}], p={_fmt(c['mcnemar_p'],6)}"
        )
    md_lines.append("")
    md_lines.append("## Key significance comparisons")
    for c in key_signif:
        md_lines.append(
            f"- {c['comparison_file']}: delta={_fmt(c['delta_acc'])}, "
            f"CI=[{_fmt(c['ci95_lo'])},{_fmt(c['ci95_hi'])}], "
            f"help-hurt={_fmt(c['help_minus_hurt_total'],0)}, p={_fmt(c['mcnemar_p'],6)}"
        )
    md_lines.append("")
    md_lines.append("## Closed-loop best iterations")
    for c in closed_loop_claims:
        md_lines.append(
            f"- {c['dataset']}: best={c['best_iteration']}, acc={_fmt(c['best_acc_mean'])}, "
            f"help-hurt={_fmt(c['best_help_minus_hurt'],1)}, gap-close={_fmt(c['best_gap_close_mean'],3)}"
        )
    if controls_claims:
        md_lines.append("")
        md_lines.append("## Strongest Non-Memory Controls")
        for c in controls_claims:
            md_lines.append(
                f"- {c['dataset']}: best_non_memory={c['best_non_memory_control']}"
                f"({_fmt(c['best_non_memory_acc'])}), "
                f"delta_vs_base={_fmt(c['best_non_memory_minus_baseline'])}, "
                f"gated_minus_non_memory={_fmt(c['gated_minus_best_non_memory'])}"
            )
    if retrieval_main_rows:
        md_lines.append("")
        md_lines.append("## Retrieval-Only Main Table")
        for row in retrieval_main_rows:
            md_lines.append(
                f"- {row['dataset']}: best_non_memory={row.get('best_non_memory_control')}"
                f"({_fmt(_to_float(row.get('best_non_memory_acc')))}), "
                f"gated={_fmt(_to_float(row.get('gated_memory_best_acc')))}, "
                f"delta={_fmt(_to_float(row.get('gated_minus_best_non_memory')))}, "
                f"takeaway={row.get('takeaway')}"
            )
    if component_claims:
        md_lines.append("")
        md_lines.append("## Component Isolation")
        for c in component_claims:
            md_lines.append(
                f"- {c['dataset']}: gate={c['best_gate_method']}({ _fmt(c['gate_minus_baseline']) }), "
                f"choose={c['best_choose_method']}({ _fmt(c['choose_minus_gate']) } over gate), "
                f"multibank={c['best_multibank_method']}({ _fmt(c['multibank_minus_choose']) } over choose), "
                f"governed_minus_multibank={_fmt(c['governed_minus_multibank'])}"
            )
    if component_main_rows:
        md_lines.append("")
        md_lines.append("## Component Isolation Main Table")
        for row in component_main_rows:
            md_lines.append(
                f"- {row['dataset']}: gate={_fmt(_to_float(row.get('best_gate_acc')))}, "
                f"choose={_fmt(_to_float(row.get('best_choose_acc')))}, "
                f"multibank={_fmt(_to_float(row.get('best_multibank_acc')))}, "
                f"takeaway={row.get('takeaway')}"
            )
    if tf_family_rows:
        md_lines.append("")
        md_lines.append("## Training-Free Baseline Family")
        for row in tf_family_rows:
            md_lines.append(
                f"- {row['dataset']}: retry-base={_fmt(_to_float(row.get('retry_minus_baseline_strict')))}, "
                f"always-retrieve-base={_fmt(_to_float(row.get('always_retrieve_minus_baseline_strict')))}, "
                f"gate-base={_fmt(_to_float(row.get('gate_minus_baseline_component')))}, "
                f"choose-gate={_fmt(_to_float(row.get('choose_minus_gate_component')))}, "
                f"multibank-choose={_fmt(_to_float(row.get('multibank_minus_choose_component')))}, "
                f"governed-multibank={_fmt(_to_float(row.get('governed_minus_multibank_component')))}"
            )
    if tfgrpo_vanilla_rows:
        md_lines.append("")
        md_lines.append("## Vanilla TFGRPO Main Table")
        for row in tfgrpo_vanilla_rows:
            md_lines.append(
                f"- {row['dataset']}: baseline={_fmt(_to_float(row.get('baseline_mean')))}, "
                f"vanilla_tfgrpo={_fmt(_to_float(row.get('vanilla_tfgrpo_mean')))}, "
                f"best_tag={_fmt(_to_float(row.get('best_tag_mean')))}, "
                f"delta_tfgrpo_vs_base={_fmt(_to_float(row.get('delta_tfgrpo_minus_base')))}, "
                f"delta_tag_vs_tfgrpo={_fmt(_to_float(row.get('delta_tag_minus_tfgrpo')))}"
            )
    if external_aime24_rows:
        md_lines.append("")
        md_lines.append("## External Official AIME24 Comparison")
        for row in external_aime24_rows:
            md_lines.append(
                f"- {row.get('run')}: source={row.get('source')}, "
                f"n={row.get('eval_n')}, acc={_fmt(_to_float(row.get('accuracy')))}, "
                f"note={row.get('note')}"
            )
    if cross_domain_claims:
        md_lines.append("")
        md_lines.append("## Cross-Domain Promotion")
        for c in cross_domain_claims:
            md_lines.append(
                f"- {c['dataset']}: tier={c['promotion_tier']}, "
                f"pattern={c['pattern']}, best_memory={c['best_memory_control']}, "
                f"delta_vs_base={_fmt(c['best_memory_minus_baseline'])}, "
                f"gate_minus_retrieval={_fmt(c['gate_minus_retrieval'])}"
            )
    if counterfactual_claims:
        md_lines.append("")
        md_lines.append("## Counterfactual Applicability")
        for c in counterfactual_claims:
            md_lines.append(
                f"- {c['dataset']}: original={_fmt(c['original_acc'])}, "
                f"repair={_fmt(c['repair_acc'])}, corrupt={_fmt(c['corrupt_acc'])}, "
                f"repair_delta={_fmt(c['repair_delta_acc'])}, repair_help-hurt={_fmt(c['repair_help_minus_hurt'],0)}, "
                f"corrupt_delta={_fmt(c['corrupt_delta_acc'])}, corrupt_help-hurt={_fmt(c['corrupt_help_minus_hurt'],0)}, "
                f"repair_same_retrieval={_fmt(c['repair_identical_second_pass_rate'])}, "
                f"corrupt_same_retrieval={_fmt(c['corrupt_identical_second_pass_rate'])}"
            )
    if fixed_counterfactual_claims:
        md_lines.append("")
        md_lines.append("## Fixed Counterfactual Applicability")
        for c in fixed_counterfactual_claims:
            md_lines.append(
                f"- {c['dataset']}: original={_fmt(c['original_acc'])}, "
                f"repair={_fmt(c['repair_acc'])}, corrupt={_fmt(c['corrupt_acc'])}, "
                f"repair_delta={_fmt(c['repair_delta_acc'])}, repair_help-hurt={_fmt(c['repair_help_minus_hurt'],0)}, "
                f"corrupt_delta={_fmt(c['corrupt_delta_acc'])}, corrupt_help-hurt={_fmt(c['corrupt_help_minus_hurt'],0)}, "
                f"repair_same_retrieval={_fmt(c['repair_identical_second_pass_rate'])}, "
                f"corrupt_same_retrieval={_fmt(c['corrupt_identical_second_pass_rate'])}"
            )
    if counterfactual_direct_pairwise:
        md_lines.append("")
        md_lines.append("## Counterfactual Direct Pairwise Test")
        md_lines.append(
            f"- asdiv repair_vs_corrupt_v6e58_seeds012: delta={_fmt(_to_float(counterfactual_direct_pairwise.get('delta_acc_mean')))}, "
            f"CI=[{_fmt(_to_float(counterfactual_direct_pairwise.get('delta_acc_ci95_lo')))},"
            f"{_fmt(_to_float(counterfactual_direct_pairwise.get('delta_acc_ci95_hi')))}], "
            f"help-hurt={_fmt(_to_float(counterfactual_direct_pairwise.get('help_minus_hurt_total')),0)}, "
            f"discordant={_fmt(_to_float(counterfactual_direct_pairwise.get('discordant_total')),0)}, "
            f"p={_fmt(_to_float(counterfactual_direct_pairwise.get('mcnemar_p_two_sided')),6)}"
        )
    if counterfactual_main_rows:
        md_lines.append("")
        md_lines.append("## Counterfactual Main Table")
        for row in counterfactual_main_rows:
            md_lines.append(
                f"- {row['dataset']}: noisy_repair_delta={_fmt(_to_float(row.get('noisy_repair_delta_acc')))}, "
                f"fixed_repair_delta={_fmt(_to_float(row.get('fixed_repair_delta_acc')))}, "
                f"noisy_same_retrieval={_fmt(_to_float(row.get('noisy_repair_same_retrieval')))}, "
                f"fixed_same_retrieval={_fmt(_to_float(row.get('fixed_repair_same_retrieval')))}, "
                f"takeaway={row.get('takeaway')}"
            )
    md_lines.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
