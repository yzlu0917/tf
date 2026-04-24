from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    for key in rows[0].keys():
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {list(rows[0].keys())}")


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
    return False


def _to_int_list(v: Any) -> list[int]:
    if not isinstance(v, list):
        return []
    out: list[int] = []
    for item in v:
        try:
            out.append(int(item))
        except Exception:
            continue
    return out


def _identity_list(row: dict[str, Any]) -> list[str]:
    if isinstance(row.get("reference_injected_idxs"), list):
        return [str(x) for x in _to_int_list(row.get("reference_injected_idxs"))]
    if isinstance(row.get("fixed_exp_ids"), list):
        out = [str(x) for x in row.get("fixed_exp_ids") if str(x)]
        if out:
            return out
    if isinstance(row.get("injected_idxs"), list):
        return [str(x) for x in _to_int_list(row.get("injected_idxs"))]
    if isinstance(row.get("schema_filtered_injected_idxs"), list):
        return [str(x) for x in _to_int_list(row.get("schema_filtered_injected_idxs"))]
    if isinstance(row.get("edited_injected_idxs"), list):
        return [str(x) for x in _to_int_list(row.get("edited_injected_idxs"))]
    return []


def _load_rows(path: Path) -> tuple[str, list[dict[str, Any]], dict[int, dict[str, Any]]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])
    if not rows:
        raise ValueError(f"empty rows in {path}")
    idx_key = _infer_idx_key(rows)
    row_map = {}
    for row in rows:
        try:
            row_map[int(row[idx_key])] = row
        except Exception:
            continue
    return idx_key, rows, row_map


def _acc(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if _to_bool(row.get("ok"))) / len(rows)


def _pairwise(a_map: dict[int, dict[str, Any]], b_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
    shared = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not shared:
        raise ValueError("no shared ids between runs")

    help_n = 0
    hurt_n = 0
    same_n = 0
    second_pass_both = 0
    second_pass_same = 0
    top1_same = 0
    jaccard_sum = 0.0
    changed_examples: list[dict[str, Any]] = []

    for idx in shared:
        a = a_map[idx]
        b = b_map[idx]
        a_ok = _to_bool(a.get("ok"))
        b_ok = _to_bool(b.get("ok"))
        if (not a_ok) and b_ok:
            help_n += 1
        elif a_ok and (not b_ok):
            hurt_n += 1
        else:
            same_n += 1

        a_second = bool(a.get("did_second_pass"))
        b_second = bool(b.get("did_second_pass"))
        if a_second and b_second:
            second_pass_both += 1
            a_inj = _identity_list(a)
            b_inj = _identity_list(b)
            if a_inj == b_inj:
                second_pass_same += 1
            if a_inj and b_inj and a_inj[0] == b_inj[0]:
                top1_same += 1
            a_set = set(a_inj)
            b_set = set(b_inj)
            if a_set or b_set:
                jaccard_sum += len(a_set & b_set) / len(a_set | b_set)

        if a_ok != b_ok and len(changed_examples) < 15:
            changed_examples.append(
                {
                    "idx": idx,
                    "a_ok": a_ok,
                    "b_ok": b_ok,
                    "a_pred": a.get("pred"),
                    "b_pred": b.get("pred"),
                    "gt": a.get("gt", b.get("gt")),
                    "a_did_second_pass": a_second,
                    "b_did_second_pass": b_second,
                    "a_injected_idxs": _to_int_list(a.get("injected_idxs")),
                    "b_injected_idxs": _to_int_list(b.get("injected_idxs")),
                }
            )

    n = len(shared)
    return {
        "n": n,
        "help": help_n,
        "hurt": hurt_n,
        "help_minus_hurt": help_n - hurt_n,
        "delta_acc": (help_n - hurt_n) / n,
        "same": same_n,
        "second_pass_both": second_pass_both,
        "second_pass_identical_injected": second_pass_same,
        "second_pass_identical_injected_rate": (second_pass_same / second_pass_both) if second_pass_both else None,
        "second_pass_top1_same_rate": (top1_same / second_pass_both) if second_pass_both else None,
        "second_pass_mean_jaccard": (jaccard_sum / second_pass_both) if second_pass_both else None,
        "changed_examples": changed_examples,
    }


def _aggregate_condition(paths: list[Path]) -> tuple[float, int, list[dict[str, Any]], list[dict[int, dict[str, Any]]]]:
    all_rows: list[dict[str, Any]] = []
    maps: list[dict[int, dict[str, Any]]] = []
    per_seed: list[dict[str, Any]] = []
    missing_fixed_total = 0
    for seed_i, path in enumerate(paths):
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows = list(obj.get("rows") or [])
        if not rows:
            raise ValueError(f"empty rows in {path}")
        idx_key = _infer_idx_key(rows)
        row_map = {}
        for row in rows:
            try:
                row_map[int(row[idx_key])] = row
            except Exception:
                continue
        all_rows.extend(rows)
        maps.append(row_map)
        metrics = obj.get("metrics") or {}
        missing_fixed_total += int(metrics.get("missing_fixed_total") or 0)
        per_seed.append(
            {
                "seed_i": seed_i,
                "path": str(path),
                "accuracy": _acc(rows),
                "n": len(rows),
                "missing_fixed_total": int(metrics.get("missing_fixed_total") or 0),
            }
        )
    return _acc(all_rows), len(all_rows), per_seed, maps, missing_fixed_total


def _aggregate_pairwise(a_paths: list[Path], b_paths: list[Path]) -> dict[str, Any]:
    if len(a_paths) != len(b_paths):
        raise ValueError("paired path lists must have same length")
    merged: dict[str, Any] = {
        "n": 0,
        "help": 0,
        "hurt": 0,
        "same": 0,
        "second_pass_both": 0,
        "second_pass_identical_injected": 0,
        "second_pass_top1_same": 0,
        "jaccard_sum": 0.0,
        "per_seed": [],
        "changed_examples": [],
    }
    for seed_i, (a_path, b_path) in enumerate(zip(a_paths, b_paths, strict=True)):
        _, _, a_map = _load_rows(a_path)
        _, _, b_map = _load_rows(b_path)
        pair = _pairwise(a_map, b_map)
        merged["n"] += int(pair["n"])
        merged["help"] += int(pair["help"])
        merged["hurt"] += int(pair["hurt"])
        merged["same"] += int(pair["same"])
        merged["second_pass_both"] += int(pair["second_pass_both"])
        merged["second_pass_identical_injected"] += int(pair["second_pass_identical_injected"])
        merged["second_pass_top1_same"] += int(round(float(pair["second_pass_top1_same_rate"] or 0.0) * int(pair["second_pass_both"])))
        merged["jaccard_sum"] += float(pair["second_pass_mean_jaccard"] or 0.0) * int(pair["second_pass_both"])
        merged["per_seed"].append({"seed_i": seed_i, **pair, "a_path": str(a_path), "b_path": str(b_path)})
        if len(merged["changed_examples"]) < 15:
            remaining = 15 - len(merged["changed_examples"])
            merged["changed_examples"].extend(pair["changed_examples"][:remaining])

    n = int(merged["n"])
    second_pass_both = int(merged["second_pass_both"])
    return {
        "n": n,
        "help": int(merged["help"]),
        "hurt": int(merged["hurt"]),
        "help_minus_hurt": int(merged["help"] - merged["hurt"]),
        "delta_acc": ((float(merged["help"]) - float(merged["hurt"])) / n) if n else 0.0,
        "same": int(merged["same"]),
        "second_pass_both": second_pass_both,
        "second_pass_identical_injected": int(merged["second_pass_identical_injected"]),
        "second_pass_identical_injected_rate": (
            float(merged["second_pass_identical_injected"]) / second_pass_both if second_pass_both else None
        ),
        "second_pass_top1_same_rate": (float(merged["second_pass_top1_same"]) / second_pass_both if second_pass_both else None),
        "second_pass_mean_jaccard": (float(merged["jaccard_sum"]) / second_pass_both if second_pass_both else None),
        "per_seed": merged["per_seed"],
        "changed_examples": merged["changed_examples"],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--original_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--repair_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--corrupt_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    args = parser.parse_args()

    original_paths = [Path(p) for p in args.original_jsons]
    repair_paths = [Path(p) for p in args.repair_jsons]
    corrupt_paths = [Path(p) for p in args.corrupt_jsons]

    original_acc, original_n, original_per_seed, _, original_missing_fixed_total = _aggregate_condition(original_paths)
    repair_acc, repair_n, repair_per_seed, _, repair_missing_fixed_total = _aggregate_condition(repair_paths)
    corrupt_acc, corrupt_n, corrupt_per_seed, _, corrupt_missing_fixed_total = _aggregate_condition(corrupt_paths)

    acc_rows = [
        {"dataset": args.dataset, "condition": "original", "accuracy": original_acc, "n": original_n},
        {"dataset": args.dataset, "condition": "repair", "accuracy": repair_acc, "n": repair_n},
        {"dataset": args.dataset, "condition": "corrupt", "accuracy": corrupt_acc, "n": corrupt_n},
    ]
    _write_csv(Path(args.out_csv), acc_rows)

    repair_vs_original = _aggregate_pairwise(original_paths, repair_paths)
    corrupt_vs_original = _aggregate_pairwise(original_paths, corrupt_paths)

    out = {
        "dataset": args.dataset,
        "accuracy": {row["condition"]: row["accuracy"] for row in acc_rows},
        "condition_per_seed": {
            "original": original_per_seed,
            "repair": repair_per_seed,
            "corrupt": corrupt_per_seed,
        },
        "condition_missing_fixed_total": {
            "original": original_missing_fixed_total,
            "repair": repair_missing_fixed_total,
            "corrupt": corrupt_missing_fixed_total,
        },
        "repair_vs_original": repair_vs_original,
        "corrupt_vs_original": corrupt_vs_original,
        "files": {
            "original_jsons": args.original_jsons,
            "repair_jsons": args.repair_jsons,
            "corrupt_jsons": args.corrupt_jsons,
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Counterfactual Applicability Summary: {args.dataset}",
        "",
        "## Accuracy",
    ]
    for row in acc_rows:
        missing_fixed = 0
        if row["condition"] == "original":
            missing_fixed = original_missing_fixed_total
        elif row["condition"] == "repair":
            missing_fixed = repair_missing_fixed_total
        elif row["condition"] == "corrupt":
            missing_fixed = corrupt_missing_fixed_total
        suffix = f", missing_fixed_total={missing_fixed}" if missing_fixed else ""
        md_lines.append(f"- {row['condition']}: acc={_fmt(row['accuracy'])} over n={row['n']}{suffix}")
    md_lines += [
        "",
        "## Repair Vs Original",
        (
            f"- delta_acc={_fmt(repair_vs_original['delta_acc'])}, "
            f"help={repair_vs_original['help']}, hurt={repair_vs_original['hurt']}, "
            f"help_minus_hurt={repair_vs_original['help_minus_hurt']}, "
            f"identical_second_pass_rate={_fmt(repair_vs_original['second_pass_identical_injected_rate'])}, "
            f"top1_same_rate={_fmt(repair_vs_original['second_pass_top1_same_rate'])}, "
            f"mean_jaccard={_fmt(repair_vs_original['second_pass_mean_jaccard'])}"
        ),
        "",
        "## Corrupt Vs Original",
        (
            f"- delta_acc={_fmt(corrupt_vs_original['delta_acc'])}, "
            f"help={corrupt_vs_original['help']}, hurt={corrupt_vs_original['hurt']}, "
            f"help_minus_hurt={corrupt_vs_original['help_minus_hurt']}, "
            f"identical_second_pass_rate={_fmt(corrupt_vs_original['second_pass_identical_injected_rate'])}, "
            f"top1_same_rate={_fmt(corrupt_vs_original['second_pass_top1_same_rate'])}, "
            f"mean_jaccard={_fmt(corrupt_vs_original['second_pass_mean_jaccard'])}"
        ),
        "",
        "## Example Flips",
        "- repair_vs_original:",
    ]
    for row in repair_vs_original["changed_examples"][:5]:
        md_lines.append(
            f"  idx={row['idx']}: a_ok={row['a_ok']} -> b_ok={row['b_ok']}, "
            f"a_pred={row['a_pred']}, b_pred={row['b_pred']}, gt={row['gt']}"
        )
    md_lines.append("- corrupt_vs_original:")
    for row in corrupt_vs_original["changed_examples"][:5]:
        md_lines.append(
            f"  idx={row['idx']}: a_ok={row['a_ok']} -> b_ok={row['b_ok']}, "
            f"a_pred={row['a_pred']}, b_pred={row['b_pred']}, gt={row['gt']}"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "repair_delta_acc": repair_vs_original["delta_acc"],
                "repair_help_minus_hurt": repair_vs_original["help_minus_hurt"],
                "corrupt_delta_acc": corrupt_vs_original["delta_acc"],
                "corrupt_help_minus_hurt": corrupt_vs_original["help_minus_hurt"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
