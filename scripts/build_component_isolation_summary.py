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


def _best(rows: dict[str, dict[str, str]], methods: list[str]) -> tuple[str, float | None, float | None]:
    best_name = "--"
    best_acc = None
    best_calls = None
    for method in methods:
        row = rows.get(method)
        if row is None:
            continue
        acc = _to_float(row.get("accuracy_mean"))
        calls = _to_float(row.get("calls_per_query"))
        if acc is None:
            continue
        if best_acc is None or acc > best_acc:
            best_name, best_acc, best_calls = method, acc, calls
    return best_name, best_acc, best_calls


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
    for ds, rows in sorted(by_ds.items()):
        baseline = _to_float((rows.get("baseline") or {}).get("accuracy_mean"))
        retry = _to_float((rows.get("retry") or {}).get("accuracy_mean"))
        retry_calls = _to_float((rows.get("retry") or {}).get("calls_per_query"))

        best_gate_name, best_gate_acc, best_gate_calls = _best(rows, ["rule_gate", "exemplar_gate"])
        best_choose_name, best_choose_acc, best_choose_calls = _best(rows, ["rule_choose", "exemplar_choose"])
        best_multibank_name, best_multibank_acc, best_multibank_calls = _best(
            rows,
            ["cascade_rule_then_exemplar", "cascade_exemplar_then_rule", "dual"],
        )

        governed = closed_by_ds.get(ds) or {}
        governed_acc = _to_float(governed.get("best_acc_mean"))

        out_rows.append(
            {
                "dataset": ds,
                "baseline_acc": baseline,
                "retry_acc": retry,
                "retry_calls_per_query": retry_calls,
                "best_gate_method": best_gate_name,
                "best_gate_acc": best_gate_acc,
                "best_gate_calls_per_query": best_gate_calls,
                "best_choose_method": best_choose_name,
                "best_choose_acc": best_choose_acc,
                "best_choose_calls_per_query": best_choose_calls,
                "best_multibank_method": best_multibank_name,
                "best_multibank_acc": best_multibank_acc,
                "best_multibank_calls_per_query": best_multibank_calls,
                "best_governed_acc": governed_acc,
                "retry_minus_baseline": None if retry is None or baseline is None else (retry - baseline),
                "gate_minus_baseline": None if best_gate_acc is None or baseline is None else (best_gate_acc - baseline),
                "choose_minus_gate": None if best_choose_acc is None or best_gate_acc is None else (best_choose_acc - best_gate_acc),
                "multibank_minus_choose": None
                if best_multibank_acc is None or best_choose_acc is None
                else (best_multibank_acc - best_choose_acc),
                "governed_minus_multibank": None
                if governed_acc is None or best_multibank_acc is None
                else (governed_acc - best_multibank_acc),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    md_lines = [
        "# Component Isolation Summary",
        "",
        "| dataset | baseline | retry | best gate-only | best choose | best multibank | best governed | Δ(gate-base) | Δ(choose-gate) | Δ(multibank-choose) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in out_rows:
        md_lines.append(
            f"| {row['dataset']} | {_fmt(row['baseline_acc'])} | {_fmt(row['retry_acc'])} | "
            f"{_fmt(row['best_gate_acc'])} | {_fmt(row['best_choose_acc'])} | {_fmt(row['best_multibank_acc'])} | "
            f"{_fmt(row['best_governed_acc'])} | {_fmt(row['gate_minus_baseline'])} | "
            f"{_fmt(row['choose_minus_gate'])} | {_fmt(row['multibank_minus_choose'])} |"
        )
    md_lines.extend(
        [
            "",
            "Interpretation:",
            "- `best gate-only` picks the stronger of `rule_gate` and `exemplar_gate` and approximates routing without post-hoc choose-by-confidence.",
            "- `best choose` picks the stronger of `rule_choose` and `exemplar_choose` and isolates the effect of selective acceptance within single-bank policies.",
            "- `best multibank` picks the strongest cascade/dual policy and summarizes bank selection on top of single-bank controls.",
            "",
        ]
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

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
