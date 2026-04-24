#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _to_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return int(default)
        return int(v)
    except Exception:
        return int(default)


def _to_bool(v: Any, default: bool = False) -> bool:
    try:
        return bool(v)
    except Exception:
        return bool(default)


def _build_row(row: dict[str, Any], episode_idx: int) -> dict[str, Any]:
    goal_idx = _to_int(row.get("goal_idx"), default=episode_idx)
    base_score = _to_float(row.get("base_score"))
    base_ok = _to_bool(row.get("base_ok"))
    base_calls = _to_int(row.get("base_llm_calls"))
    return {
        "episode_idx": int(episode_idx),
        "goal_idx": int(goal_idx),
        "goal": str(row.get("goal") or ""),
        "base_score": float(base_score),
        "base_ok": bool(base_ok),
        "policy_score": float(base_score),
        "ok": bool(base_ok),
        "help": False,
        "hurt": False,
        "base_llm_calls": int(base_calls),
        "policy_llm_calls": int(base_calls),
        "policy_routed_steps": 0,
        "policy_accepted_second_steps": 0,
        "policy_invalid_actions": 0,
        "policy_bank_routes": {"rule": 0, "exemplar": 0, "error": 0},
        "policy_used_memory_refs": [],
        "policy_used_memory_ids": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract baseline-only run JSON from a paired agent policy run JSON (using row base_* fields)."
    )
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--label", type=str, default="derived_notrust")
    args = parser.parse_args()

    src = json.loads(Path(args.in_json).read_text(encoding="utf-8"))
    src_rows = list(src.get("rows") or [])
    if not src_rows:
        raise ValueError(f"input has no rows: {args.in_json}")

    out_rows: list[dict[str, Any]] = []
    base_ok_n = 0
    base_score_sum = 0.0
    base_calls_sum = 0
    for i, row in enumerate(src_rows):
        out_row = _build_row(dict(row), episode_idx=i)
        out_rows.append(out_row)
        base_ok_n += int(bool(out_row["ok"]))
        base_score_sum += float(out_row["policy_score"])
        base_calls_sum += int(out_row["policy_llm_calls"])

    n = max(1, len(out_rows))
    summary = {
        "baseline_acc": float(base_ok_n / n),
        "policy_acc": float(base_ok_n / n),
        "delta_acc": 0.0,
        "baseline_score_mean": float(base_score_sum / n),
        "policy_score_mean": float(base_score_sum / n),
        "delta_score_mean": 0.0,
        "help": 0,
        "hurt": 0,
        "help_minus_hurt": 0,
        "help_minus_hurt_per_q": 0.0,
        "baseline_calls_per_q": float(base_calls_sum / n),
        "policy_calls_per_q": float(base_calls_sum / n),
        "delta_calls_per_q": 0.0,
        "policy_routed_steps_total": 0,
        "policy_accepted_second_steps_total": 0,
        "policy_bank_routes_total": {"rule": 0, "exemplar": 0, "error": 0},
    }

    out: dict[str, Any] = dict(src)
    out["run_label"] = str(args.label)
    out["banks"] = []
    out["summary"] = summary
    out["rows"] = out_rows

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out_json": str(out_path),
                "n_rows": int(len(out_rows)),
                "policy_acc": float(summary["policy_acc"]),
                "policy_score_mean": float(summary["policy_score_mean"]),
                "policy_calls_per_q": float(summary["policy_calls_per_q"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
