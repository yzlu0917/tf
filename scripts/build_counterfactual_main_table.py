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


def _takeaway(
    noisy_repair_delta: float | None,
    fixed_repair_delta: float | None,
    noisy_repair_same: float | None,
    fixed_repair_same: float | None,
) -> str:
    if noisy_repair_delta is None or fixed_repair_delta is None:
        return "incomplete"
    if noisy_repair_delta < 0 and fixed_repair_delta >= 0:
        return "sign flip after fixing retrieval"
    if noisy_repair_same is not None and fixed_repair_same is not None:
        if noisy_repair_same < 0.9 and fixed_repair_same >= 0.999:
            return "noisy result was retrieval-confounded"
    return "mixed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy_csv", type=str, default="artifacts/paper_counterfactual_overview.csv")
    parser.add_argument("--fixed_csv", type=str, default="artifacts/paper_fixed_counterfactual_overview.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    noisy_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in _read_csv(Path(args.noisy_csv))}
    fixed_by_ds = {str(r.get("dataset", "")).strip().lower(): r for r in _read_csv(Path(args.fixed_csv))}

    rows: list[dict[str, Any]] = []
    for ds in sorted(set(noisy_by_ds) | set(fixed_by_ds)):
        noisy = noisy_by_ds.get(ds, {})
        fixed = fixed_by_ds.get(ds, {})
        noisy_repair_delta = _to_float(noisy.get("repair_delta_acc"))
        fixed_repair_delta = _to_float(fixed.get("repair_delta_acc"))
        noisy_repair_same = _to_float(noisy.get("repair_identical_second_pass_rate"))
        fixed_repair_same = _to_float(fixed.get("repair_identical_second_pass_rate"))
        rows.append(
            {
                "dataset": ds,
                "original_acc": _to_float(fixed.get("original_acc") or noisy.get("original_acc")),
                "noisy_repair_delta_acc": noisy_repair_delta,
                "noisy_corrupt_delta_acc": _to_float(noisy.get("corrupt_delta_acc")),
                "noisy_repair_help_minus_hurt": _to_float(noisy.get("repair_help_minus_hurt")),
                "noisy_corrupt_help_minus_hurt": _to_float(noisy.get("corrupt_help_minus_hurt")),
                "noisy_repair_same_retrieval": noisy_repair_same,
                "noisy_corrupt_same_retrieval": _to_float(noisy.get("corrupt_identical_second_pass_rate")),
                "fixed_repair_delta_acc": fixed_repair_delta,
                "fixed_corrupt_delta_acc": _to_float(fixed.get("corrupt_delta_acc")),
                "fixed_repair_help_minus_hurt": _to_float(fixed.get("repair_help_minus_hurt")),
                "fixed_corrupt_help_minus_hurt": _to_float(fixed.get("corrupt_help_minus_hurt")),
                "fixed_repair_same_retrieval": fixed_repair_same,
                "fixed_corrupt_same_retrieval": _to_float(fixed.get("corrupt_identical_second_pass_rate")),
                "takeaway": _takeaway(noisy_repair_delta, fixed_repair_delta, noisy_repair_same, fixed_repair_same),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Counterfactual Main Table",
        "",
        "| dataset | original | noisy repair Δacc | noisy corrupt Δacc | noisy repair same-retrieval | fixed repair Δacc | fixed corrupt Δacc | fixed repair same-retrieval | takeaway |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {_fmt(row['original_acc'])} | {_fmt(row['noisy_repair_delta_acc'])} | "
            f"{_fmt(row['noisy_corrupt_delta_acc'])} | {_fmt(row['noisy_repair_same_retrieval'])} | "
            f"{_fmt(row['fixed_repair_delta_acc'])} | {_fmt(row['fixed_corrupt_delta_acc'])} | "
            f"{_fmt(row['fixed_repair_same_retrieval'])} | {row['takeaway']} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `noisy` reruns full retrieval and should now be treated as a diagnostic anti-example rather than causal evidence.",
            "- `fixed` holds retrieval identity constant; sign flips under fixed replay indicate that the noisy negative result was largely a retrieval-confounded artifact.",
            "- Residual `repair` vs `corrupt` gaps under fixed replay are the cleaner mechanism signal and should be interpreted against representational entanglement limits.",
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
