from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def _fmt(v: Any, nd: int = 4) -> str:
    fv = _to_float(v)
    if fv is None:
        return "--"
    return f"{fv:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path_str in args.summary_jsons:
        obj = _read_json(Path(path_str))
        rows.append(
            {
                "dataset": obj.get("dataset"),
                "original_acc": _to_float((obj.get("accuracy") or {}).get("original")),
                "repair_acc": _to_float((obj.get("accuracy") or {}).get("repair")),
                "corrupt_acc": _to_float((obj.get("accuracy") or {}).get("corrupt")),
                "repair_delta_acc": _to_float((obj.get("repair_vs_original") or {}).get("delta_acc")),
                "repair_help_minus_hurt": _to_float((obj.get("repair_vs_original") or {}).get("help_minus_hurt")),
                "repair_identical_second_pass_rate": _to_float(
                    (obj.get("repair_vs_original") or {}).get("second_pass_identical_injected_rate")
                ),
                "repair_top1_same_rate": _to_float((obj.get("repair_vs_original") or {}).get("second_pass_top1_same_rate")),
                "repair_mean_jaccard": _to_float((obj.get("repair_vs_original") or {}).get("second_pass_mean_jaccard")),
                "corrupt_delta_acc": _to_float((obj.get("corrupt_vs_original") or {}).get("delta_acc")),
                "corrupt_help_minus_hurt": _to_float((obj.get("corrupt_vs_original") or {}).get("help_minus_hurt")),
                "corrupt_identical_second_pass_rate": _to_float(
                    (obj.get("corrupt_vs_original") or {}).get("second_pass_identical_injected_rate")
                ),
                "corrupt_top1_same_rate": _to_float((obj.get("corrupt_vs_original") or {}).get("second_pass_top1_same_rate")),
                "corrupt_mean_jaccard": _to_float((obj.get("corrupt_vs_original") or {}).get("second_pass_mean_jaccard")),
                "source_json": path_str,
            }
        )

    rows.sort(key=lambda r: str(r.get("dataset") or ""))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = ["# Counterfactual Applicability Overview", ""]
    for row in rows:
        md_lines.append(
            f"- {row['dataset']}: original={_fmt(row['original_acc'])}, repair={_fmt(row['repair_acc'])}, "
            f"corrupt={_fmt(row['corrupt_acc'])}, repair_delta={_fmt(row['repair_delta_acc'])}, "
            f"repair_hm={_fmt(row['repair_help_minus_hurt'],0)}, corrupt_delta={_fmt(row['corrupt_delta_acc'])}, "
            f"corrupt_hm={_fmt(row['corrupt_help_minus_hurt'],0)}, "
            f"repair_same_retrieval={_fmt(row['repair_identical_second_pass_rate'])}, "
            f"corrupt_same_retrieval={_fmt(row['corrupt_identical_second_pass_rate'])}"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"wrote {out_csv}")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
