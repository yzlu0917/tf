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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier_csv", type=str, default="artifacts/paper_verifier_baseline_table.csv")
    parser.add_argument("--selfconsistency_csv", type=str, default="artifacts/paper_selfconsistency_baseline_table.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    verifier_path = Path(args.verifier_csv)
    sc_path = Path(args.selfconsistency_csv)
    if verifier_path.exists():
        rows = _read_csv(verifier_path)
    elif sc_path.exists():
        rows = _read_csv(sc_path)
    else:
        raise SystemExit("need verifier_csv or selfconsistency_csv")

    out_rows: list[dict[str, Any]] = []
    for row in rows:
        ds = str(row.get("dataset", "")).strip().lower()
        if not ds:
            continue

        controls = [
            ("retry", _to_float(row.get("retry_acc")), _to_float(row.get("retry_calls_per_query"))),
            ("reflection_only", _to_float(row.get("reflect_acc")), _to_float(row.get("reflect_calls_per_query"))),
            (
                "self_consistency3",
                _to_float(row.get("self_consistency3_acc")),
                _to_float(row.get("self_consistency3_calls_per_query")),
            ),
            ("verifier", _to_float(row.get("verifier_acc")), _to_float(row.get("verifier_calls_per_query"))),
            ("always_retrieve", _to_float(row.get("always_retrieve_acc")), None),
        ]
        valid_controls = [c for c in controls if c[1] is not None]
        best_name, best_acc, best_calls = max(valid_controls, key=lambda x: x[1]) if valid_controls else ("--", None, None)

        baseline = _to_float(row.get("baseline_acc"))
        gated = _to_float(row.get("gated_memory_best_acc"))
        gated_calls = _to_float(row.get("gated_memory_best_calls_per_query"))

        out_rows.append(
            {
                "dataset": ds,
                "baseline_acc": baseline,
                "retry_acc": _to_float(row.get("retry_acc")),
                "reflection_only_acc": _to_float(row.get("reflect_acc")),
                "self_consistency3_acc": _to_float(row.get("self_consistency3_acc")),
                "verifier_acc": _to_float(row.get("verifier_acc")),
                "always_retrieve_acc": _to_float(row.get("always_retrieve_acc")),
                "best_non_memory_control": best_name,
                "best_non_memory_acc": best_acc,
                "best_non_memory_calls_per_query": best_calls,
                "gated_memory_best_acc": gated,
                "gated_memory_best_calls_per_query": gated_calls,
                "best_non_memory_minus_baseline": None if best_acc is None or baseline is None else (best_acc - baseline),
                "gated_minus_best_non_memory": None if gated is None or best_acc is None else (gated - best_acc),
            }
        )

    out_rows.sort(key=lambda r: str(r["dataset"]))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    md_lines = [
        "# Retrieval-Only / Non-Memory Control Summary",
        "",
        "| dataset | baseline | best non-memory control | best non-memory acc | gated-memory-best | Δ(non-memory-base) | Δ(gated-best-non-memory) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in out_rows:
        md_lines.append(
            f"| {row['dataset']} | {_fmt(row['baseline_acc'])} | {row['best_non_memory_control']} | "
            f"{_fmt(row['best_non_memory_acc'])} | {_fmt(row['gated_memory_best_acc'])} | "
            f"{_fmt(row['best_non_memory_minus_baseline'])} | {_fmt(row['gated_minus_best_non_memory'])} |"
        )
    md_lines.extend(
        [
            "",
            "Interpretation:",
            "- `best non-memory control` is the strongest available control among retry, reflection-only, self-consistency(3), verifier, and always-retrieve.",
            "- Positive `Δ(gated-best-non-memory)` means the gated memory policy remains above the strongest non-memory alternative.",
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
