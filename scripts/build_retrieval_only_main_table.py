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


def _takeaway(delta_vs_non_memory: float | None) -> str:
    if delta_vs_non_memory is None:
        return "incomplete"
    if delta_vs_non_memory > 0.015:
        return "clear memory-control gain"
    if delta_vs_non_memory > 0:
        return "modest memory-control gain"
    return "no gain over non-memory control"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls_csv", type=str, default="artifacts/paper_retrieval_only_controls_summary.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rows_in = _read_csv(Path(args.controls_csv))
    rows: list[dict[str, Any]] = []
    for row in rows_in:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue
        delta = _to_float(row.get("gated_minus_best_non_memory"))
        rows.append(
            {
                "dataset": ds,
                "baseline_acc": _to_float(row.get("baseline_acc")),
                "best_non_memory_control": row.get("best_non_memory_control"),
                "best_non_memory_acc": _to_float(row.get("best_non_memory_acc")),
                "gated_memory_best_acc": _to_float(row.get("gated_memory_best_acc")),
                "best_non_memory_minus_baseline": _to_float(row.get("best_non_memory_minus_baseline")),
                "gated_minus_best_non_memory": delta,
                "takeaway": _takeaway(delta),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Retrieval-Only Defeat Main Table",
        "",
        "| dataset | baseline | best non-memory control | best non-memory acc | gated memory | Δ(non-memory-base) | Δ(gated-best-non-memory) | takeaway |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['baseline_acc'])} | {row['best_non_memory_control']} | "
            f"{_fmt(row['best_non_memory_acc'])} | {_fmt(row['gated_memory_best_acc'])} | "
            f"{_fmt(row['best_non_memory_minus_baseline'])} | {_fmt(row['gated_minus_best_non_memory'])} | {row['takeaway']} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `best non-memory control` is the strongest available non-memory alternative under the same family of compute-matched controls.",
            "- Positive `Δ(gated-best-non-memory)` means the memory-aware control stack remains above the strongest retrieval-only or non-memory competitor.",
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
