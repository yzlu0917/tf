from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _to_float(v: object, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _load_rows(path: str) -> list[dict[str, Any]]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        rows = obj.get("rows")
        if isinstance(rows, list):
            return [dict(r) for r in rows if isinstance(r, dict)]
        return []
    if isinstance(obj, list):
        return [dict(r) for r in obj if isinstance(r, dict)]
    return []


def _row_help_hurt(
    row: dict[str, Any],
    *,
    signal_mode: str,
    help_field: str,
    hurt_field: str,
    delta_field: str | None,
    delta_pos_field: str | None,
    delta_neg_field: str | None,
    delta_epsilon: float,
) -> tuple[bool, bool]:
    mode = str(signal_mode).strip().lower()
    if mode == "flags":
        return bool(row.get(help_field)), bool(row.get(hurt_field))

    delta = 0.0
    if delta_field:
        delta = _to_float(row.get(delta_field), default=0.0)
    elif delta_pos_field and delta_neg_field:
        delta = _to_float(row.get(delta_pos_field), default=0.0) - _to_float(row.get(delta_neg_field), default=0.0)
    else:
        delta = _to_float(row.get("policy_score"), default=0.0) - _to_float(row.get("base_score"), default=0.0)

    eps = float(max(0.0, delta_epsilon))
    if delta > eps:
        return True, False
    if delta < -eps:
        return False, True
    return False, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--target_bank", type=str, default=None, help="Optional bank prefix filter: rule|exemplar|error")
    parser.add_argument(
        "--signal_mode",
        type=str,
        default="flags",
        choices=["flags", "delta"],
        help="How to define help/hurt: flags=(row fields), delta=(numeric metric delta).",
    )
    parser.add_argument("--help_field", type=str, default="help")
    parser.add_argument("--hurt_field", type=str, default="hurt")
    parser.add_argument(
        "--delta_field",
        type=str,
        default=None,
        help="Numeric delta field when --signal_mode=delta (e.g., delta_score).",
    )
    parser.add_argument(
        "--delta_pos_field",
        type=str,
        default=None,
        help="Numeric positive metric field for delta mode (e.g., policy_score).",
    )
    parser.add_argument(
        "--delta_neg_field",
        type=str,
        default=None,
        help="Numeric negative metric field for delta mode (e.g., base_score).",
    )
    parser.add_argument("--delta_epsilon", type=float, default=0.0)
    parser.add_argument(
        "--refs_field",
        type=str,
        default="policy_used_memory_refs",
        help="Primary row field containing memory refs/ids list.",
    )
    parser.add_argument(
        "--fallback_refs_field",
        type=str,
        default="policy_used_memory_ids",
        help="Fallback row field if --refs_field is empty.",
    )
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    target_bank = str(args.target_bank).strip().lower() if args.target_bank else None

    used = Counter()
    help_c = Counter()
    hurt_c = Counter()
    rows_total = 0
    rows_help = 0
    rows_hurt = 0

    for p_str in args.agent_jsons:
        rows = _load_rows(p_str)
        for row in rows:
            rows_total += 1
            refs = [str(x) for x in (row.get(str(args.refs_field)) or []) if str(x).strip()]
            if (not refs) and str(args.fallback_refs_field).strip():
                refs = [str(x) for x in (row.get(str(args.fallback_refs_field)) or []) if str(x).strip()]
            if target_bank:
                refs = [r for r in refs if r.startswith(f"{target_bank}#")]
            if not refs:
                continue
            is_help, is_hurt = _row_help_hurt(
                row,
                signal_mode=str(args.signal_mode),
                help_field=str(args.help_field),
                hurt_field=str(args.hurt_field),
                delta_field=(None if args.delta_field is None else str(args.delta_field)),
                delta_pos_field=(None if args.delta_pos_field is None else str(args.delta_pos_field)),
                delta_neg_field=(None if args.delta_neg_field is None else str(args.delta_neg_field)),
                delta_epsilon=float(args.delta_epsilon),
            )
            if is_help:
                rows_help += 1
            if is_hurt:
                rows_hurt += 1
            for ref in refs:
                used[ref] += 1
                if is_help:
                    help_c[ref] += 1
                if is_hurt:
                    hurt_c[ref] += 1

    out_rows: list[dict[str, Any]] = []
    for ref, n_used in used.most_common():
        n_help = int(help_c.get(ref, 0))
        n_hurt = int(hurt_c.get(ref, 0))
        out_rows.append(
            {
                "memory_ref": str(ref),
                "used": int(n_used),
                "help": n_help,
                "hurt": n_hurt,
                "help_minus_hurt": int(n_help - n_hurt),
                "hurt_minus_help": int(n_hurt - n_help),
                "hurt_rate_given_used": float(n_hurt / max(int(n_used), 1)),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "memory_ref",
                "used",
                "help",
                "hurt",
                "help_minus_hurt",
                "hurt_minus_help",
                "hurt_rate_given_used",
            ],
        )
        writer.writeheader()
        writer.writerows(out_rows)

    out_obj = {
        "target_bank": target_bank,
        "signal_mode": str(args.signal_mode),
        "help_field": str(args.help_field),
        "hurt_field": str(args.hurt_field),
        "delta_field": args.delta_field,
        "delta_pos_field": args.delta_pos_field,
        "delta_neg_field": args.delta_neg_field,
        "delta_epsilon": float(args.delta_epsilon),
        "refs_field": str(args.refs_field),
        "fallback_refs_field": str(args.fallback_refs_field),
        "rows_total": int(rows_total),
        "rows_help_with_refs": int(rows_help),
        "rows_hurt_with_refs": int(rows_hurt),
        "n_memory_refs": int(len(out_rows)),
        "rows": out_rows,
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "rows_total": out_obj["rows_total"],
                "n_memory_refs": out_obj["n_memory_refs"],
                "rows_help_with_refs": out_obj["rows_help_with_refs"],
                "rows_hurt_with_refs": out_obj["rows_hurt_with_refs"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
