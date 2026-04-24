#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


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


def _to_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return int(default)
        return int(v)
    except Exception:
        return int(default)


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    for key in keys:
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {keys}")


def _load_map(paths: list[str]) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for p in paths:
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
        seed = _to_int(obj.get("seed"), default=0)
        rows = list(obj.get("rows") or [])
        if not rows:
            raise ValueError(f"empty rows in: {p}")
        idx_key = _infer_idx_key(rows)
        for r in rows:
            rid = r.get(idx_key)
            if rid is None:
                continue
            key = (seed, _to_int(rid))
            if key in out:
                raise ValueError(f"duplicated (seed,id) key={key}; check inputs")
            used_ids = list(r.get("policy_used_memory_ids") or [])
            used_refs = list(r.get("policy_used_memory_refs") or [])
            out[key] = {
                "seed": seed,
                "row_id": _to_int(rid),
                "goal_idx": _to_int(r.get("goal_idx"), default=_to_int(rid)),
                "ok": bool(_to_bool(r.get("ok"))),
                "score": float(_to_float(r.get("policy_score"))),
                "calls": float(_to_float(r.get("policy_llm_calls"))),
                "routed": float(_to_float(r.get("policy_routed_steps"))),
                "accepted": float(_to_float(r.get("policy_accepted_second_steps"))),
                "invalid": float(_to_float(r.get("policy_invalid_actions"))),
                "used_memory_ids_n": int(len(used_ids)),
                "used_memory_refs_n": int(len(used_refs)),
            }
    return out


def _mean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return float(sum(vals) / float(len(vals)))


def _bucket_summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    if not rows:
        return {
            "bucket": name,
            "n": 0,
            "delta_acc_mean": 0.0,
            "delta_score_mean": 0.0,
            "delta_calls_mean": 0.0,
            "delta_routed_mean": 0.0,
            "delta_accepted_mean": 0.0,
            "delta_invalid_mean": 0.0,
        }
    return {
        "bucket": name,
        "n": int(len(rows)),
        "delta_acc_mean": _mean([float(x["delta_acc"]) for x in rows]),
        "delta_score_mean": _mean([float(x["delta_score"]) for x in rows]),
        "delta_calls_mean": _mean([float(x["delta_calls"]) for x in rows]),
        "delta_routed_mean": _mean([float(x["delta_routed"]) for x in rows]),
        "delta_accepted_mean": _mean([float(x["delta_accepted"]) for x in rows]),
        "delta_invalid_mean": _mean([float(x["delta_invalid"]) for x in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Episode-level paired diff analysis for agent run JSONs. "
            "Outputs rowdiff CSV + compact JSON summary."
        )
    )
    parser.add_argument("--a_jsons", nargs="+", required=True)
    parser.add_argument("--b_jsons", nargs="+", required=True)
    parser.add_argument("--a_name", type=str, default="a")
    parser.add_argument("--b_name", type=str, default="b")
    parser.add_argument("--out_rowdiff_csv", type=str, required=True)
    parser.add_argument("--out_summary_json", type=str, required=True)
    args = parser.parse_args()

    a_map = _load_map(list(args.a_jsons))
    b_map = _load_map(list(args.b_jsons))
    shared = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not shared:
        raise ValueError("no shared (seed,id) examples across a/b inputs")

    rowdiff: list[dict[str, Any]] = []
    for key in shared:
        a = a_map[key]
        b = b_map[key]
        delta_acc = int(bool(b["ok"])) - int(bool(a["ok"]))
        status = "neutral"
        if delta_acc > 0:
            status = "help"
        elif delta_acc < 0:
            status = "hurt"
        rowdiff.append(
            {
                "seed": int(a["seed"]),
                "row_id": int(a["row_id"]),
                "goal_idx": int(a["goal_idx"]),
                "status": status,
                f"{args.a_name}_ok": int(bool(a["ok"])),
                f"{args.b_name}_ok": int(bool(b["ok"])),
                "delta_acc": int(delta_acc),
                f"{args.a_name}_score": float(a["score"]),
                f"{args.b_name}_score": float(b["score"]),
                "delta_score": float(float(b["score"]) - float(a["score"])),
                f"{args.a_name}_calls": float(a["calls"]),
                f"{args.b_name}_calls": float(b["calls"]),
                "delta_calls": float(float(b["calls"]) - float(a["calls"])),
                f"{args.a_name}_routed": float(a["routed"]),
                f"{args.b_name}_routed": float(b["routed"]),
                "delta_routed": float(float(b["routed"]) - float(a["routed"])),
                f"{args.a_name}_accepted": float(a["accepted"]),
                f"{args.b_name}_accepted": float(b["accepted"]),
                "delta_accepted": float(float(b["accepted"]) - float(a["accepted"])),
                f"{args.a_name}_invalid": float(a["invalid"]),
                f"{args.b_name}_invalid": float(b["invalid"]),
                "delta_invalid": float(float(b["invalid"]) - float(a["invalid"])),
                f"{args.a_name}_used_memory_ids_n": int(a["used_memory_ids_n"]),
                f"{args.b_name}_used_memory_ids_n": int(b["used_memory_ids_n"]),
                "delta_used_memory_ids_n": int(int(b["used_memory_ids_n"]) - int(a["used_memory_ids_n"])),
            }
        )

    out_csv = Path(args.out_rowdiff_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rowdiff[0].keys()))
        w.writeheader()
        w.writerows(rowdiff)

    help_rows = [x for x in rowdiff if x["status"] == "help"]
    hurt_rows = [x for x in rowdiff if x["status"] == "hurt"]
    neutral_rows = [x for x in rowdiff if x["status"] == "neutral"]
    route_up_rows = [x for x in rowdiff if float(x["delta_routed"]) > 0.0]
    accepted_up_rows = [x for x in rowdiff if float(x["delta_accepted"]) > 0.0]

    summary = {
        "a_name": str(args.a_name),
        "b_name": str(args.b_name),
        "n_total": int(len(rowdiff)),
        "help_total": int(len(help_rows)),
        "hurt_total": int(len(hurt_rows)),
        "help_minus_hurt_total": int(len(help_rows) - len(hurt_rows)),
        "overall": _bucket_summary(rowdiff, "overall"),
        "help": _bucket_summary(help_rows, "help"),
        "hurt": _bucket_summary(hurt_rows, "hurt"),
        "neutral": _bucket_summary(neutral_rows, "neutral"),
        "delta_routed_pos": _bucket_summary(route_up_rows, "delta_routed_pos"),
        "delta_accepted_pos": _bucket_summary(accepted_up_rows, "delta_accepted_pos"),
    }

    out_json = Path(args.out_summary_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_total": summary["n_total"],
                "help_total": summary["help_total"],
                "hurt_total": summary["hurt_total"],
                "help_minus_hurt_total": summary["help_minus_hurt_total"],
                "out_rowdiff_csv": str(out_csv),
                "out_summary_json": str(out_json),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
