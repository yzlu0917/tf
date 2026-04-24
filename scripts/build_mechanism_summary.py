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


def _norm_refine_iter(v: str) -> str:
    low = str(v).strip().lower()
    if low.startswith("refined5"):
        return "refined5"
    if low.startswith("refined4"):
        return "refined4"
    if low.startswith("refined3"):
        return "refined3"
    if low.startswith("refined2"):
        return "refined2"
    return low


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_table_csv", type=str, default="artifacts/paper_main_strict_table.csv")
    parser.add_argument("--conf_table_csv", type=str, default="artifacts/diagnostics_help_hurt_conf_v3/summary_table.csv")
    parser.add_argument("--misapp_csv", type=str, default="artifacts/misapplication_refinement_compare.csv")
    parser.add_argument("--best_iter_csv", type=str, default="artifacts/paper_closed_loop_best_iterations_table.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    main_rows = _read_csv(Path(args.main_table_csv))
    conf_rows = _read_csv(Path(args.conf_table_csv))
    mis_rows = _read_csv(Path(args.misapp_csv))
    best_rows = _read_csv(Path(args.best_iter_csv))

    conf_by_ds_bank: dict[str, dict[str, dict[str, str]]] = {}
    for row in conf_rows:
        name = str(row.get("name", "")).strip().lower()
        if "_" not in name:
            continue
        ds, bank = name.split("_", 1)
        conf_by_ds_bank.setdefault(ds, {})[bank] = row

    best_iter_by_ds: dict[str, str] = {}
    for row in best_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        best = str(row.get("best_iteration", "")).strip().lower()
        if ds:
            best_iter_by_ds[ds] = _norm_refine_iter(best)

    mis_by_ds_iter: dict[tuple[str, str], dict[str, str]] = {}
    for row in mis_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        it = _norm_refine_iter(str(row.get("iteration", "")))
        mis_by_ds_iter[(ds, it)] = row

    out_rows: list[dict[str, Any]] = []
    for row in main_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue

        rule_choose = _to_float(row.get("rule_choose_mean"))
        exemplar_choose = _to_float(row.get("exemplar_choose_mean"))
        strict_pref_bank = None
        if rule_choose is not None and exemplar_choose is not None:
            strict_pref_bank = "rule" if rule_choose >= exemplar_choose else "exemplar"

        rule_conf = (conf_by_ds_bank.get(ds) or {}).get("rule") or {}
        ex_conf = (conf_by_ds_bank.get(ds) or {}).get("exemplar") or {}
        rule_hm = _to_float(rule_conf.get("help_minus_hurt"))
        ex_hm = _to_float(ex_conf.get("help_minus_hurt"))
        hm_pref_bank = None
        if rule_hm is not None and ex_hm is not None:
            hm_pref_bank = "rule" if rule_hm >= ex_hm else "exemplar"

        best_iter = best_iter_by_ds.get(ds)
        mis = mis_by_ds_iter.get((ds, str(best_iter))) if best_iter else None

        hurt_not = _to_float((mis or {}).get("hurt_doc_not_violation_rate"))
        help_not = _to_float((mis or {}).get("help_doc_not_violation_rate"))
        hurt_help_not_gap = None
        if hurt_not is not None and help_not is not None:
            hurt_help_not_gap = float(hurt_not - help_not)

        out_rows.append(
            {
                "dataset": ds,
                "strict_pref_bank_by_acc": strict_pref_bank,
                "pref_bank_by_help_minus_hurt": hm_pref_bank,
                "rule_help_minus_hurt": rule_hm,
                "rule_second_conf_auc": _to_float(rule_conf.get("second_conf_auc_mean")),
                "rule_delta_conf_auc": _to_float(rule_conf.get("delta_conf_auc_mean")),
                "exemplar_help_minus_hurt": ex_hm,
                "exemplar_second_conf_auc": _to_float(ex_conf.get("second_conf_auc_mean")),
                "exemplar_delta_conf_auc": _to_float(ex_conf.get("delta_conf_auc_mean")),
                "best_refine_iteration": best_iter,
                "best_refine_acc_mean": _to_float((mis or {}).get("acc_mean")),
                "best_refine_help_minus_hurt_total": _to_float((mis or {}).get("help_minus_hurt_total")),
                "best_refine_mismatch_doc_rate": _to_float((mis or {}).get("mismatch_doc_rate")),
                "best_refine_not_violation_doc_rate": _to_float((mis or {}).get("not_violation_doc_rate")),
                "best_refine_when_miss_doc_rate": _to_float((mis or {}).get("when_miss_doc_rate")),
                "best_refine_hurt_not_minus_help_not": hurt_help_not_gap,
            }
        )

    out_rows.sort(key=lambda r: str(r.get("dataset")))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(out_rows[0].keys()) if out_rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(out_rows)} rows to {out_csv}")
    if args.out_json:
        print(f"wrote {Path(args.out_json)}")


if __name__ == "__main__":
    main()
