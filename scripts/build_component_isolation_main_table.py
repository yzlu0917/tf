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


def _takeaway(choose_minus_gate: float | None, multibank_minus_choose: float | None) -> str:
    if choose_minus_gate is None or multibank_minus_choose is None:
        return "incomplete"
    if choose_minus_gate > 0 and multibank_minus_choose > 0:
        return "acceptance and bank selection both help"
    if choose_minus_gate > 0 and multibank_minus_choose <= 0:
        return "acceptance helps; multibank does not"
    if choose_minus_gate <= 0 and multibank_minus_choose > 0:
        return "routing dominates until multibank rescue"
    return "fragile or non-monotonic stack"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--components_csv", type=str, default="artifacts/paper_component_isolation_summary.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rows_in = _read_csv(Path(args.components_csv))
    rows: list[dict[str, Any]] = []
    for row in rows_in:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        gate = _to_float(row.get("gate_minus_baseline"))
        choose = _to_float(row.get("choose_minus_gate"))
        multibank = _to_float(row.get("multibank_minus_choose"))
        rows.append(
            {
                "dataset": ds,
                "baseline_acc": _to_float(row.get("baseline_acc")),
                "best_gate_method": row.get("best_gate_method"),
                "best_gate_acc": _to_float(row.get("best_gate_acc")),
                "best_choose_method": row.get("best_choose_method"),
                "best_choose_acc": _to_float(row.get("best_choose_acc")),
                "best_multibank_method": row.get("best_multibank_method"),
                "best_multibank_acc": _to_float(row.get("best_multibank_acc")),
                "gate_minus_baseline": gate,
                "choose_minus_gate": choose,
                "multibank_minus_choose": multibank,
                "takeaway": _takeaway(choose, multibank),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Component Isolation Main Table",
        "",
        "| dataset | gate-only | choose | multibank | Δ(gate-base) | Δ(choose-gate) | Δ(multibank-choose) | takeaway |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['best_gate_acc'])} | {_fmt(row['best_choose_acc'])} | "
            f"{_fmt(row['best_multibank_acc'])} | {_fmt(row['gate_minus_baseline'])} | "
            f"{_fmt(row['choose_minus_gate'])} | {_fmt(row['multibank_minus_choose'])} | {row['takeaway']} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `gate-only` isolates routing without post-hoc choose-by-confidence.",
            "- `choose` isolates selective acceptance within single-bank policies.",
            "- `multibank` adds bank selection on top of single-bank control.",
            "",
        ]
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")
    if args.out_json:
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
