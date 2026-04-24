from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_summary_row(path: Path) -> dict[str, Any]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# summary_json,"):
            return json.loads(line[len("# summary_json,") :])
    raise ValueError(f"missing # summary_json row in {path}")


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openbookqa_csv", type=str, default="artifacts/openbookqa_compute_matched_retry_eval200_p35_seeds012.csv")
    parser.add_argument("--arc_easy_csv", type=str, default="artifacts/arc_easy_compute_matched_retry_eval200_p35_seeds012.csv")
    parser.add_argument("--arc_challenge_csv", type=str, default="artifacts/arc_challenge_compute_matched_retry_eval200_seeds012.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    specs = [
        ("OpenBookQA", Path(args.openbookqa_csv), "main", "harm_recovery"),
        ("ARC-Easy", Path(args.arc_easy_csv), "main", "frontier_improvement"),
        ("ARC-Challenge", Path(args.arc_challenge_csv), "support", "mixed_transfer"),
    ]

    out_rows: list[dict[str, Any]] = []
    for dataset, path, tier, pattern in specs:
        s = _read_summary_row(path)
        baseline = float(s["baseline_acc_mean"])
        retrieval = float(s["retrieval_acc_mean"])
        retry = float(s["retry_acc_mean"])
        gate = float(s["gate_acc_mean"])
        out_rows.append(
            {
                "dataset": dataset,
                "tier": tier,
                "pattern": pattern,
                "baseline_mean": baseline,
                "retrieval_mean": retrieval,
                "retry_mean": retry,
                "gate_mean": gate,
                "retrieval_minus_baseline": retrieval - baseline,
                "retry_minus_baseline": retry - baseline,
                "gate_minus_baseline": gate - baseline,
                "gate_minus_retrieval": gate - retrieval,
                "gate_minus_retry": gate - retry,
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# Cross-Domain Main Table",
        "",
        "| dataset | tier | pattern | baseline | retrieval | retry | gate | Δ(retrieval-base) | Δ(retry-base) | Δ(gate-base) | Δ(gate-retrieval) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in out_rows:
        lines.append(
            f"| {row['dataset']} | {row['tier']} | {row['pattern']} | "
            f"{_fmt(row['baseline_mean'])} | {_fmt(row['retrieval_mean'])} | {_fmt(row['retry_mean'])} | {_fmt(row['gate_mean'])} | "
            f"{_fmt(row['retrieval_minus_baseline'])} | {_fmt(row['retry_minus_baseline'])} | {_fmt(row['gate_minus_baseline'])} | {_fmt(row['gate_minus_retrieval'])} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `OpenBookQA` is the cleanest harm-recovery case: retrieval is below baseline, retry is flat, gate recovers above baseline.",
            "- `ARC-Easy` is the cleanest frontier-improvement case: retrieval helps, retry is flat, gate improves further.",
            "- `ARC-Challenge` is supportive but less diagnostic because retrieval is already net positive.",
            "",
        ]
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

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
