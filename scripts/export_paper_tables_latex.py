from __future__ import annotations

import argparse
import csv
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


def _fmt(v: float | None, nd: int = 3) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "--"
    return f"{100.0 * v:.1f}\\%"


def _esc(s: Any) -> str:
    return str(s).replace("_", "\\_")


def _best_policy_name(row: dict[str, str]) -> tuple[str, float | None]:
    candidates = [
        ("rule", _to_float(row.get("rule_choose_mean"))),
        ("exemplar", _to_float(row.get("exemplar_choose_mean"))),
        ("cascade-r\\rightarrowe", _to_float(row.get("cascade_rule_then_exemplar_mean"))),
        ("cascade-e\\rightarrowr", _to_float(row.get("cascade_exemplar_then_rule_mean"))),
        ("dual", _to_float(row.get("dual_mean"))),
    ]
    best = max(candidates, key=lambda x: (-1e9 if x[1] is None else x[1]))
    return best


def _build_main_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Baseline & Retry & Rule & Exemplar & Best policy & Oracle \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        baseline = _fmt_pct(_to_float(row.get("baseline_mean")))
        retry = _fmt_pct(_to_float(row.get("retry_mean")))
        rule = _fmt_pct(_to_float(row.get("rule_choose_mean")))
        exemplar = _fmt_pct(_to_float(row.get("exemplar_choose_mean")))
        best_name, best_val = _best_policy_name(row)
        best = f"{best_name} ({_fmt_pct(best_val)})"
        oracle = _fmt_pct(_to_float(row.get("oracle_mean")))
        lines.append(f"{ds} & {baseline} & {retry} & {rule} & {exemplar} & {best} & {oracle} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Strict fit$\\rightarrow$test main results (multi-seed means).}")
    lines.append("\\label{tab:main-strict}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_closed_loop_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Best iter & Acc & Help$-$Hurt & Gap-close & Mismatch-doc \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        it = _esc(row.get("best_iteration", ""))
        acc = _fmt_pct(_to_float(row.get("best_acc_mean")))
        hm = _fmt(_to_float(row.get("best_help_minus_hurt")), 1)
        gap = _fmt(_to_float(row.get("best_gap_close_mean")), 3)
        mm = _fmt(_to_float(row.get("best_mismatch_doc_rate")), 3)
        lines.append(f"{ds} & {it} & {acc} & {hm} & {gap} & {mm} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Best closed-loop iteration by dataset.}")
    lines.append("\\label{tab:closed-loop-best}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_signif_table(rows: list[dict[str, str]]) -> str:
    wanted = [
        ("signif_svamp_retry_vs_baseline.json", "SVAMP retry vs baseline"),
        ("signif_asdiv_retry_vs_baseline.json", "ASDiv retry vs baseline"),
        ("signif_multiarith_retry_vs_baseline.json", "MultiArith retry vs baseline"),
        ("signif_svamp_dual_choose_vs_baseline.json", "SVAMP dual vs baseline"),
        ("signif_asdiv_cascade_exemplar_then_rule_vs_baseline.json", "ASDiv cascade(e$\\rightarrow$r) vs baseline"),
        ("signif_multiarith_rule_choose_vs_baseline.json", "MultiArith rule choose vs baseline"),
        ("signif_multiarith_exemplar_choose_vs_baseline.json", "MultiArith exemplar choose vs baseline"),
        ("signif_asdiv_refined5_vs_curated.json", "ASDiv refined5 vs curated"),
        ("signif_multiarith_refined5_vs_refined4.json", "MultiArith refined5 vs refined4"),
    ]
    by_file = {str(r.get("file", "")).strip(): r for r in rows}
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lcccc}")
    lines.append("\\toprule")
    lines.append("Comparison & $\\Delta$acc & 95\\% CI & Help$-$Hurt & p-value \\\\")
    lines.append("\\midrule")
    for file_name, label in wanted:
        r = by_file.get(file_name)
        if r is None:
            continue
        d = _to_float(r.get("delta_acc_mean"))
        lo = _to_float(r.get("delta_acc_ci95_lo"))
        hi = _to_float(r.get("delta_acc_ci95_hi"))
        hm = _to_float(r.get("help_minus_hurt_total"))
        p = _to_float(r.get("mcnemar_p_two_sided"))
        d_s = _fmt(d, 4)
        ci_s = f"[{_fmt(lo, 4)}, {_fmt(hi, 4)}]"
        hm_s = _fmt(hm, 0)
        p_s = "--" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")
        lines.append(f"{label} & {d_s} & {ci_s} & {hm_s} & {p_s} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Paired significance tests for key claims.}")
    lines.append("\\label{tab:significance}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_mechanism_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Pref. bank & Rule AUC & Ex. AUC & Rule H$-$H & Ex. H$-$H \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        pref_acc = _esc(row.get("strict_pref_bank_by_acc", "--"))
        rule_auc = _fmt(_to_float(row.get("rule_second_conf_auc")), 3)
        ex_auc = _fmt(_to_float(row.get("exemplar_second_conf_auc")), 3)
        rule_hm = _fmt(_to_float(row.get("rule_help_minus_hurt")), 1)
        ex_hm = _fmt(_to_float(row.get("exemplar_help_minus_hurt")), 1)
        lines.append(f"{ds} & {pref_acc} & {rule_auc} & {ex_auc} & {rule_hm} & {ex_hm} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Confidence separability and bank asymmetry. Second-pass confidence cleanly separates helpful from harmful rule-bank interventions, while exemplar separability can collapse on boundary datasets such as MultiArith.}")
    lines.append("\\label{tab:mechanism-summary}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_cross_domain_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lccccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Tier & Pattern & Baseline & Retrieval & Retry & Gate & $\\Delta$(Gate$-$Retrieval) \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        tier = _esc(row.get("tier", ""))
        pattern = _esc(row.get("pattern", ""))
        baseline = _fmt_pct(_to_float(row.get("baseline_mean")))
        retrieval = _fmt_pct(_to_float(row.get("retrieval_mean")))
        retry = _fmt_pct(_to_float(row.get("retry_mean")))
        gate = _fmt_pct(_to_float(row.get("gate_mean")))
        gate_minus_retrieval = _fmt(_to_float(row.get("gate_minus_retrieval")), 4)
        lines.append(
            f"{ds} & {tier} & {pattern} & {baseline} & {retrieval} & {retry} & {gate} & {gate_minus_retrieval} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Cross-domain QA transfer under compute-matched controls. OpenBookQA is the cleanest harm-recovery case; ARC-Easy is the cleanest frontier-improvement case.}")
    lines.append("\\label{tab:cross-domain-main}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_retrieval_controls_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Best non-memory & Baseline & Non-memory & Gated memory & $\\Delta$(Gated$-$Non-memory) \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        best = _esc(row.get("best_non_memory_control", ""))
        baseline = _fmt_pct(_to_float(row.get("baseline_acc")))
        non_memory = _fmt_pct(_to_float(row.get("best_non_memory_acc")))
        gated = _fmt_pct(_to_float(row.get("gated_memory_best_acc")))
        delta = _fmt(_to_float(row.get("gated_minus_best_non_memory")), 4)
        lines.append(f"{ds} & {best} & {baseline} & {non_memory} & {gated} & {delta} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Defeating retrieval-only and non-memory explanations under compute-matched controls. Positive $\\Delta$(Gated$-$Non-memory) means the memory-aware control stack remains above the strongest non-memory alternative.}")
    lines.append("\\label{tab:retrieval-only-main}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_component_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Gate-only & Choose & Multibank & $\\Delta$(Gate$-$Base) & $\\Delta$(Choose$-$Gate) & $\\Delta$(Multi$-$Choose) \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        gate = _fmt_pct(_to_float(row.get("best_gate_acc")))
        choose = _fmt_pct(_to_float(row.get("best_choose_acc")))
        multibank = _fmt_pct(_to_float(row.get("best_multibank_acc")))
        d_gate = _fmt(_to_float(row.get("gate_minus_baseline")), 4)
        d_choose = _fmt(_to_float(row.get("choose_minus_gate")), 4)
        d_multi = _fmt(_to_float(row.get("multibank_minus_choose")), 4)
        lines.append(f"{ds} & {gate} & {choose} & {multibank} & {d_gate} & {d_choose} & {d_multi} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Component isolation under the locked protocol. The most favorable datasets need more than routing alone; MultiArith stays non-monotonic and exposes stack fragility.}")
    lines.append("\\label{tab:component-main}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_tf_family_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Retry$-$Base & Always-ret.$-$Base & Gate$-$Base & Choose$-$Gate & Multi$-$Choose & Gov.$-$Multi \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        retry = _fmt(_to_float(row.get("retry_minus_baseline_strict")), 4)
        always = _fmt(_to_float(row.get("always_retrieve_minus_baseline_strict")), 4)
        gate = _fmt(_to_float(row.get("gate_minus_baseline_component")), 4)
        choose = _fmt(_to_float(row.get("choose_minus_gate_component")), 4)
        multi = _fmt(_to_float(row.get("multibank_minus_choose_component")), 4)
        gov = _fmt(_to_float(row.get("governed_minus_multibank_component")), 4)
        lines.append(f"{ds} & {retry} & {always} & {gate} & {choose} & {multi} & {gov} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Training-free baseline family summary. Strict retrieval-control deltas (retry, always-retrieve) and component-isolation deltas (gate, choose, multibank, governed) come from different locked slices and should be interpreted within-slice rather than as one shared absolute leaderboard.}")
    lines.append("\\label{tab:tf-family}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def _build_counterfactual_table(rows: list[dict[str, str]]) -> str:
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Dataset & Noisy repair & Noisy corrupt & Fixed repair & Fixed corrupt & Noisy same-ret & Fixed same-ret \\\\")
    lines.append("\\midrule")
    for row in rows:
        ds = _esc(row.get("dataset", ""))
        noisy_repair = _fmt(_to_float(row.get("noisy_repair_delta_acc")), 4)
        noisy_corrupt = _fmt(_to_float(row.get("noisy_corrupt_delta_acc")), 4)
        fixed_repair = _fmt(_to_float(row.get("fixed_repair_delta_acc")), 4)
        fixed_corrupt = _fmt(_to_float(row.get("fixed_corrupt_delta_acc")), 4)
        noisy_same = _fmt(_to_float(row.get("noisy_repair_same_retrieval")), 4)
        fixed_same = _fmt(_to_float(row.get("fixed_repair_same_retrieval")), 4)
        lines.append(
            f"{ds} & {noisy_repair} & {noisy_corrupt} & {fixed_repair} & {fixed_corrupt} & {noisy_same} & {fixed_same} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Counterfactual applicability under noisy versus fixed-retrieval replay. The key comparison is that the strongly negative noisy result disappears once retrieval identity is held fixed.}")
    lines.append("\\label{tab:counterfactual-main}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_csv", type=str, default="artifacts/paper_main_strict_table.csv")
    parser.add_argument("--closed_loop_csv", type=str, default="artifacts/paper_closed_loop_best_iterations_table.csv")
    parser.add_argument("--signif_csv", type=str, default="artifacts/paper_significance_summary.csv")
    parser.add_argument("--mechanism_csv", type=str, default="artifacts/paper_mechanism_summary.csv")
    parser.add_argument("--retrieval_main_csv", type=str, default="artifacts/paper_retrieval_only_main_table.csv")
    parser.add_argument("--component_main_csv", type=str, default="artifacts/paper_component_isolation_main_table.csv")
    parser.add_argument("--tf_family_csv", type=str, default="artifacts/paper_tf_baseline_family_summary.csv")
    parser.add_argument("--cross_domain_csv", type=str, default="artifacts/paper_cross_domain_main_table.csv")
    parser.add_argument("--counterfactual_main_csv", type=str, default="artifacts/paper_counterfactual_main_table.csv")
    parser.add_argument("--out_tex", type=str, required=True)
    args = parser.parse_args()

    main_rows = _read_csv(Path(args.main_csv))
    closed_rows = _read_csv(Path(args.closed_loop_csv))
    signif_rows = _read_csv(Path(args.signif_csv))
    mechanism_rows = _read_csv(Path(args.mechanism_csv))
    retrieval_rows = _read_csv(Path(args.retrieval_main_csv)) if Path(args.retrieval_main_csv).exists() else []
    component_rows = _read_csv(Path(args.component_main_csv)) if Path(args.component_main_csv).exists() else []
    tf_family_rows = _read_csv(Path(args.tf_family_csv)) if Path(args.tf_family_csv).exists() else []
    cross_domain_rows = _read_csv(Path(args.cross_domain_csv)) if Path(args.cross_domain_csv).exists() else []
    counterfactual_rows = _read_csv(Path(args.counterfactual_main_csv)) if Path(args.counterfactual_main_csv).exists() else []

    blocks = [
        "%% Auto-generated by scripts/export_paper_tables_latex.py",
        "\\usepackage{booktabs}",
        "",
        _build_main_table(main_rows),
        "",
        _build_closed_loop_table(closed_rows),
        "",
        _build_signif_table(signif_rows),
        "",
        _build_mechanism_table(mechanism_rows),
        "",
    ]
    if retrieval_rows:
        blocks.extend([_build_retrieval_controls_table(retrieval_rows), ""])
    if component_rows:
        blocks.extend([_build_component_table(component_rows), ""])
    if tf_family_rows:
        blocks.extend([_build_tf_family_table(tf_family_rows), ""])
    if cross_domain_rows:
        blocks.extend([_build_cross_domain_table(cross_domain_rows), ""])
    if counterfactual_rows:
        blocks.extend([_build_counterfactual_table(counterfactual_rows), ""])

    out_path = Path(args.out_tex)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
