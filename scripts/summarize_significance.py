from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _row_from_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return {
        "file": path.name,
        "a_name": obj.get("a_name"),
        "b_name": obj.get("b_name"),
        "n_total": obj.get("n_total"),
        "delta_acc_mean": obj.get("delta_acc_mean"),
        "delta_acc_ci95_lo": obj.get("delta_acc_ci95_lo"),
        "delta_acc_ci95_hi": obj.get("delta_acc_ci95_hi"),
        "help_minus_hurt_total": obj.get("help_minus_hurt_total"),
        "help_minus_hurt_per_q": obj.get("help_minus_hurt_per_q"),
        "mcnemar_p_two_sided": obj.get("mcnemar_p_two_sided"),
        "bootstrap_p_delta_le_0": obj.get("bootstrap_p_delta_le_0"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_glob", type=str, default="artifacts/signif_*.json")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    paths = sorted(Path().glob(str(args.in_glob)))
    if not paths:
        raise SystemExit(f"no files matched: {args.in_glob}")

    rows = [_row_from_json(p) for p in paths]
    fieldnames = list(rows[0].keys())

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(rows)} rows to {out_csv}")
    if args.out_json:
        print(f"wrote {Path(args.out_json)}")


if __name__ == "__main__":
    main()
