from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METHOD_ORDER = [
    "baseline",
    "retry",
    "rule_gate",
    "rule_choose",
    "exemplar_gate",
    "exemplar_choose",
    "cascade_rule_then_exemplar",
    "cascade_exemplar_then_rule",
    "dual",
]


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


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def _best_multibank(rows: dict[str, dict[str, str]]) -> tuple[str, float | None]:
    best_name = "--"
    best_acc = None
    for method in ["cascade_rule_then_exemplar", "cascade_exemplar_then_rule", "dual"]:
        row = rows.get(method)
        if row is None:
            continue
        acc = _to_float(row.get("accuracy_mean"))
        if acc is None:
            continue
        if best_acc is None or acc > best_acc:
            best_name = method
            best_acc = acc
    return best_name, best_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unified_csv",
        type=str,
        default="artifacts/clean_partition_chooseconf_protocol/v3p35_unified_table.csv",
    )
    parser.add_argument(
        "--closed_loop_csv",
        type=str,
        default="artifacts/paper_closed_loop_best_iterations_table.csv",
    )
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    unified_rows = _read_csv(Path(args.unified_csv))
    closed_rows = _read_csv(Path(args.closed_loop_csv))
    closed_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in closed_rows}

    by_ds: dict[str, dict[str, dict[str, str]]] = {}
    for row in unified_rows:
        ds = str(row.get("dataset", "")).strip().lower()
        method = str(row.get("method", "")).strip().lower()
        if not ds or not method:
            continue
        by_ds.setdefault(ds, {})[method] = row

    out_rows: list[dict[str, Any]] = []
    for ds in sorted(by_ds):
        rows = by_ds[ds]
        baseline = _to_float((rows.get("baseline") or {}).get("accuracy_mean"))
        retry = _to_float((rows.get("retry") or {}).get("accuracy_mean"))
        rule_gate = _to_float((rows.get("rule_gate") or {}).get("accuracy_mean"))
        rule_choose = _to_float((rows.get("rule_choose") or {}).get("accuracy_mean"))
        exemplar_gate = _to_float((rows.get("exemplar_gate") or {}).get("accuracy_mean"))
        exemplar_choose = _to_float((rows.get("exemplar_choose") or {}).get("accuracy_mean"))
        cascade_re = _to_float((rows.get("cascade_rule_then_exemplar") or {}).get("accuracy_mean"))
        cascade_er = _to_float((rows.get("cascade_exemplar_then_rule") or {}).get("accuracy_mean"))
        dual = _to_float((rows.get("dual") or {}).get("accuracy_mean"))
        governed = _to_float((closed_by_ds.get(ds) or {}).get("best_acc_mean"))
        best_multibank_method, best_multibank_acc = _best_multibank(rows)
        best_single_bank_acc = max(v for v in [rule_choose, exemplar_choose, rule_gate, exemplar_gate] if v is not None)

        row_out = {
            "dataset": ds,
            "baseline_acc": baseline,
            "retry_acc": retry,
            "rule_gate_acc": rule_gate,
            "rule_choose_acc": rule_choose,
            "exemplar_gate_acc": exemplar_gate,
            "exemplar_choose_acc": exemplar_choose,
            "cascade_rule_then_exemplar_acc": cascade_re,
            "cascade_exemplar_then_rule_acc": cascade_er,
            "dual_acc": dual,
            "governed_acc": governed,
            "retry_minus_baseline": _delta(retry, baseline),
            "rule_gate_minus_baseline": _delta(rule_gate, baseline),
            "rule_choose_minus_rule_gate": _delta(rule_choose, rule_gate),
            "exemplar_gate_minus_baseline": _delta(exemplar_gate, baseline),
            "exemplar_choose_minus_exemplar_gate": _delta(exemplar_choose, exemplar_gate),
            "best_multibank_method": best_multibank_method,
            "best_multibank_acc": best_multibank_acc,
            "best_multibank_minus_best_single_bank": _delta(best_multibank_acc, best_single_bank_acc),
            "governed_minus_best_multibank": _delta(governed, best_multibank_acc),
        }
        for method in METHOD_ORDER:
            row = rows.get(method) or {}
            row_out[f"{method}_calls_per_query"] = _to_float(row.get("calls_per_query"))
        out_rows.append(row_out)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# Locked Component Variant Ledger",
        "",
        "| dataset | base | retry | rule g/c | ex g/c | r→e | e→r | dual | governed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in out_rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['baseline_acc'])} | {_fmt(row['retry_acc'])} | "
            f"{_fmt(row['rule_gate_acc'])}/{_fmt(row['rule_choose_acc'])} | "
            f"{_fmt(row['exemplar_gate_acc'])}/{_fmt(row['exemplar_choose_acc'])} | "
            f"{_fmt(row['cascade_rule_then_exemplar_acc'])} | {_fmt(row['cascade_exemplar_then_rule_acc'])} | "
            f"{_fmt(row['dual_acc'])} | {_fmt(row['governed_acc'])} |"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "- `retry` is the compute-only control within the locked component slice.",
            "- `g/c` means `gate` then `choose` within a single bank, so the within-bank acceptance effect is visible directly.",
            "- `r→e`, `e→r`, and `dual` are the multibank policies; `governed` is the fit-selected closed-loop checkpoint and should be read as a slower bank-maintenance layer.",
            "",
            "Per-dataset notes:",
        ]
    )
    for row in out_rows:
        lines.append(
            f"- `{row['dataset']}`: retry-base={_fmt(row['retry_minus_baseline'])}, "
            f"rule choose-gate={_fmt(row['rule_choose_minus_rule_gate'])}, "
            f"exemplar choose-gate={_fmt(row['exemplar_choose_minus_exemplar_gate'])}, "
            f"best multibank={row['best_multibank_method']} ({_fmt(row['best_multibank_minus_best_single_bank'])} over best single-bank), "
            f"governed-best-multibank={_fmt(row['governed_minus_best_multibank'])}."
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")
    if args.out_json:
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
