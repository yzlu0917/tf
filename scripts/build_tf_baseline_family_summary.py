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
    parser.add_argument("--controls_csv", type=str, default="artifacts/paper_retrieval_only_controls_summary.csv")
    parser.add_argument("--components_csv", type=str, default="artifacts/paper_component_isolation_summary.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    controls_rows = _read_csv(Path(args.controls_csv))
    components_rows = _read_csv(Path(args.components_csv))

    controls_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in controls_rows}
    components_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in components_rows}

    out_rows: list[dict[str, Any]] = []
    for ds in sorted(set(controls_by_ds) | set(components_by_ds)):
        c = controls_by_ds.get(ds, {})
        k = components_by_ds.get(ds, {})
        out_rows.append(
            {
                "dataset": ds,
                "retry_minus_baseline_strict": _to_float(c.get("retry_acc")) - _to_float(c.get("baseline_acc"))
                if _to_float(c.get("retry_acc")) is not None and _to_float(c.get("baseline_acc")) is not None
                else None,
                "always_retrieve_minus_baseline_strict": _to_float(c.get("always_retrieve_acc")) - _to_float(c.get("baseline_acc"))
                if _to_float(c.get("always_retrieve_acc")) is not None and _to_float(c.get("baseline_acc")) is not None
                else None,
                "gate_minus_baseline_component": _to_float(k.get("gate_minus_baseline")),
                "choose_minus_gate_component": _to_float(k.get("choose_minus_gate")),
                "multibank_minus_choose_component": _to_float(k.get("multibank_minus_choose")),
                "governed_minus_multibank_component": _to_float(k.get("governed_minus_multibank")),
                "best_gate_method": k.get("best_gate_method"),
                "best_choose_method": k.get("best_choose_method"),
                "best_multibank_method": k.get("best_multibank_method"),
                "note": (
                    "Strict retrieval controls and component-isolation runs come from different locked slices; "
                    "interpret deltas within each slice, not as one shared absolute leaderboard."
                ),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# Training-Free Baseline Family Summary",
        "",
        "| dataset | retry-base (strict) | always-retrieve-base (strict) | gate-base (component) | choose-gate (component) | multibank-choose (component) | governed-multibank (component) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in out_rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['retry_minus_baseline_strict'])} | "
            f"{_fmt(row['always_retrieve_minus_baseline_strict'])} | "
            f"{_fmt(row['gate_minus_baseline_component'])} | "
            f"{_fmt(row['choose_minus_gate_component'])} | "
            f"{_fmt(row['multibank_minus_choose_component'])} | "
            f"{_fmt(row['governed_minus_multibank_component'])} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `strict` columns come from the claim-critical retrieval-control slice (`retry`, `always-retrieve`).",
            "- `component` columns come from the locked component-isolation slice (`gate-only`, `choose`, `multibank`, `governed`).",
            "- These slices should be read together as the currently available training-free baseline family, but not as one shared absolute leaderboard.",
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
