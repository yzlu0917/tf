from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import canonicalize_experience_text, experience_triggers, load_experiences
from research_tfgrpo.experience_schema import infer_single_operator


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise SystemExit("rows is empty")
    keys = list(rows[0].keys())
    for key in keys:
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise SystemExit(f"failed to infer index key from row keys: {keys}")


def _memory_stats(memory_json: Path) -> dict[str, Any]:
    exps = load_experiences(str(memory_json))
    n_total = len(exps)
    n_rule = sum(1 for e in exps if e.kind == "rule")
    n_exemplar = sum(1 for e in exps if e.kind == "exemplar")

    canonical_texts: list[str] = []
    for e in exps:
        text = canonicalize_experience_text(e.text)
        if not text:
            text = e.text.strip().lower()
        canonical_texts.append(text)
    n_unique = len(set(canonical_texts))
    dup_exact_rate = (n_total - n_unique) / max(n_total, 1)

    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for e in exps:
        if e.kind != "rule":
            continue
        op = infer_single_operator(e.text)
        if not op:
            continue
        groups[tuple(sorted(experience_triggers(e)))].append(op)

    n_conflict_groups = 0
    n_conflict_items = 0
    for ops in groups.values():
        counts = Counter(ops)
        if len(counts) <= 1:
            continue
        n_conflict_groups += 1
        keep_op, _ = counts.most_common(1)[0]
        n_conflict_items += sum(c for op, c in counts.items() if op != keep_op)

    return {
        "n_memory": int(n_total),
        "n_rule": int(n_rule),
        "n_exemplar": int(n_exemplar),
        "n_unique_exact": int(n_unique),
        "dup_exact_rate": float(dup_exact_rate),
        "n_conflict_groups": int(n_conflict_groups),
        "n_conflict_items": int(n_conflict_items),
    }


def _report_stats(report_json: Path | None) -> dict[str, Any]:
    if report_json is None:
        return {
            "n_selected_toxic": 0,
            "selected_toxic_ids": [],
            "op_add": 0,
            "op_modify": 0,
            "op_delete": 0,
            "op_merge": 0,
            "report_help_minus_hurt": None,
            "report_inject_frac": None,
        }
    obj = _load_json(report_json)
    selected = obj.get("selected") if isinstance(obj.get("selected"), dict) else {}
    apply_stats = obj.get("apply_stats") if isinstance(obj.get("apply_stats"), dict) else {}
    global_summary = obj.get("global_summary") if isinstance(obj.get("global_summary"), dict) else {}
    toxic_ids = [str(x) for x in selected.get("toxic_ids", []) if str(x)]
    return {
        "n_selected_toxic": int(len(toxic_ids)),
        "selected_toxic_ids": toxic_ids,
        "op_add": int(apply_stats.get("add", 0) or 0),
        "op_modify": int(apply_stats.get("modify", 0) or 0),
        "op_delete": int(apply_stats.get("delete", 0) or 0),
        "op_merge": int(apply_stats.get("merge", 0) or 0),
        "report_help_minus_hurt": (
            float(global_summary["help_minus_hurt"]) if global_summary.get("help_minus_hurt") is not None else None
        ),
        "report_inject_frac": float(global_summary["inject_frac"]) if global_summary.get("inject_frac") is not None else None,
    }


def _eval_stats(baseline_jsons: list[Path], gate_jsons: list[Path]) -> dict[str, Any]:
    if len(baseline_jsons) != len(gate_jsons):
        raise SystemExit("baseline_jsons and gate_jsons must have the same length")

    per_seed: list[dict[str, Any]] = []
    help_total = 0
    hurt_total = 0
    n_total = 0

    for seed_i, (baseline_path, gate_path) in enumerate(zip(baseline_jsons, gate_jsons, strict=True)):
        b_obj = _load_json(baseline_path)
        g_obj = _load_json(gate_path)
        b_rows = list(b_obj.get("rows") or [])
        g_rows = list(g_obj.get("rows") or [])
        if not b_rows or not g_rows:
            raise SystemExit(f"empty rows in baseline/gate pair: {baseline_path}, {gate_path}")

        b_idx_key = _infer_idx_key(b_rows)
        g_idx_key = _infer_idx_key(g_rows)
        b_ok = {int(r[b_idx_key]): bool(r.get("ok")) for r in b_rows if r.get(b_idx_key) is not None}
        g_ok = {int(r[g_idx_key]): bool(r.get("ok")) for r in g_rows if r.get(g_idx_key) is not None}
        shared = sorted(set(g_ok.keys()) & set(b_ok.keys()))
        if not shared:
            raise SystemExit(f"no shared ids between baseline/gate rows: {baseline_path}, {gate_path}")

        base_vals = np.asarray([1.0 if b_ok[i] else 0.0 for i in shared], dtype=float)
        gate_vals = np.asarray([1.0 if g_ok[i] else 0.0 for i in shared], dtype=float)
        oracle_vals = np.asarray([1.0 if (b_ok[i] or g_ok[i]) else 0.0 for i in shared], dtype=float)
        base_acc = float(base_vals.mean())
        gate_acc = float(gate_vals.mean())
        oracle_acc = float(oracle_vals.mean())
        inject_frac = float((g_obj.get("metrics") or {}).get("inject_frac", 0.0))

        help_i = int(sum(1 for i in shared if (not b_ok[i]) and g_ok[i]))
        hurt_i = int(sum(1 for i in shared if b_ok[i] and (not g_ok[i])))
        help_total += help_i
        hurt_total += hurt_i
        n_total += int(len(shared))

        gap_close = None
        if oracle_acc > base_acc + 1e-12:
            gap_close = float((gate_acc - base_acc) / (oracle_acc - base_acc))

        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(shared)),
                "baseline_acc": float(base_acc),
                "gate_acc": float(gate_acc),
                "oracle_acc": float(oracle_acc),
                "inject_frac": float(inject_frac),
                "calls_per_query": float(1.0 + inject_frac),
                "help": int(help_i),
                "hurt": int(hurt_i),
                "help_minus_hurt": int(help_i - hurt_i),
                "gap_close": gap_close,
                "baseline_json": str(baseline_path),
                "gate_json": str(gate_path),
            }
        )

    gate_accs = np.asarray([r["gate_acc"] for r in per_seed], dtype=float)
    calls = np.asarray([r["calls_per_query"] for r in per_seed], dtype=float)
    oracle_accs = np.asarray([r["oracle_acc"] for r in per_seed], dtype=float)
    gap_close_vals = np.asarray([r["gap_close"] for r in per_seed if r["gap_close"] is not None], dtype=float)

    return {
        "n_total": int(n_total),
        "help_total": int(help_total),
        "hurt_total": int(hurt_total),
        "help_minus_hurt": int(help_total - hurt_total),
        "help_minus_hurt_per_q": float((help_total - hurt_total) / max(n_total, 1)),
        "acc_mean": float(gate_accs.mean()),
        "acc_std": float(gate_accs.std(ddof=0)),
        "calls_mean": float(calls.mean()),
        "calls_std": float(calls.std(ddof=0)),
        "oracle_acc_mean": float(oracle_accs.mean()),
        "oracle_acc_std": float(oracle_accs.std(ddof=0)),
        "gap_close_mean": float(gap_close_vals.mean()) if gap_close_vals.size > 0 else None,
        "gap_close_std": float(gap_close_vals.std(ddof=0)) if gap_close_vals.size > 0 else None,
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_json", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    config_path = Path(args.config_json)
    cfg = _load_json(config_path)
    baseline_jsons = [Path(p) for p in list(cfg.get("baseline_jsons") or [])]
    iterations = list(cfg.get("iterations") or [])
    if not baseline_jsons:
        raise SystemExit("config_json missing baseline_jsons")
    if not iterations:
        raise SystemExit("config_json missing iterations")

    out_rows: list[dict[str, Any]] = []
    out_details: list[dict[str, Any]] = []

    for item in iterations:
        label = str(item.get("label") or "")
        memory_json = Path(str(item.get("memory_json") or ""))
        gate_jsons = [Path(p) for p in list(item.get("gate_jsons") or [])]
        report_json = Path(item["report_json"]) if item.get("report_json") else None

        if not label:
            raise SystemExit("each iteration requires non-empty label")
        if not memory_json.exists():
            raise SystemExit(f"memory_json not found: {memory_json}")
        if len(gate_jsons) != len(baseline_jsons):
            raise SystemExit(f"iteration '{label}' gate_jsons length mismatch with baseline_jsons")

        memory_stats = _memory_stats(memory_json)
        report_stats = _report_stats(report_json)
        eval_stats = _eval_stats(baseline_jsons, gate_jsons)

        row = {
            "label": label,
            "memory_json": str(memory_json),
            "report_json": str(report_json) if report_json else "",
            "n_memory": memory_stats["n_memory"],
            "n_rule": memory_stats["n_rule"],
            "n_exemplar": memory_stats["n_exemplar"],
            "n_unique_exact": memory_stats["n_unique_exact"],
            "dup_exact_rate": memory_stats["dup_exact_rate"],
            "n_conflict_groups": memory_stats["n_conflict_groups"],
            "n_conflict_items": memory_stats["n_conflict_items"],
            "n_selected_toxic": report_stats["n_selected_toxic"],
            "selected_toxic_ids": ";".join(report_stats["selected_toxic_ids"]),
            "op_add": report_stats["op_add"],
            "op_modify": report_stats["op_modify"],
            "op_delete": report_stats["op_delete"],
            "op_merge": report_stats["op_merge"],
            "report_help_minus_hurt": report_stats["report_help_minus_hurt"],
            "report_inject_frac": report_stats["report_inject_frac"],
            "acc_mean": eval_stats["acc_mean"],
            "acc_std": eval_stats["acc_std"],
            "calls_mean": eval_stats["calls_mean"],
            "calls_std": eval_stats["calls_std"],
            "oracle_acc_mean": eval_stats["oracle_acc_mean"],
            "oracle_acc_std": eval_stats["oracle_acc_std"],
            "gap_close_mean": eval_stats["gap_close_mean"],
            "gap_close_std": eval_stats["gap_close_std"],
            "help_total": eval_stats["help_total"],
            "hurt_total": eval_stats["hurt_total"],
            "help_minus_hurt": eval_stats["help_minus_hurt"],
            "help_minus_hurt_per_q": eval_stats["help_minus_hurt_per_q"],
            "n_total_eval": eval_stats["n_total"],
        }
        out_rows.append(row)
        out_details.append(
            {
                "label": label,
                "memory": memory_stats,
                "report": report_stats,
                "eval": eval_stats,
                "memory_json": str(memory_json),
                "report_json": str(report_json) if report_json else None,
                "gate_jsons": [str(p) for p in gate_jsons],
            }
        )

    out_csv_path = Path(args.out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(out_rows[0].keys())
    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json = {
        "config_json": str(config_path),
        "name": cfg.get("name"),
        "n_iterations": len(out_rows),
        "rows": out_rows,
        "details": out_details,
    }
    out_json_path.write_text(json.dumps(out_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"n_iterations": len(out_rows), "out_csv": str(out_csv_path), "out_json": str(out_json_path)}))


if __name__ == "__main__":
    main()
