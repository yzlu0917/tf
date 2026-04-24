#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_json(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _f(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _i(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default


def _run_n(run_obj: dict[str, Any]) -> int:
    rows = run_obj.get("rows")
    if isinstance(rows, list) and rows:
        return len(rows)
    return _i(run_obj.get("eval_size"), default=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build one-row main table from paired acc/score JSON and run JSON summaries."
    )
    parser.add_argument("--pairwise_acc_json", type=str, required=True)
    parser.add_argument("--pairwise_score_json", type=str, required=True)
    parser.add_argument("--old_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--new_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--a_name", type=str, default="")
    parser.add_argument("--b_name", type=str, default="")
    args = parser.parse_args()

    if len(args.old_jsons) != len(args.new_jsons):
        raise ValueError("--old_jsons and --new_jsons must have same length.")

    acc = _load_json(args.pairwise_acc_json)
    score = _load_json(args.pairwise_score_json)

    a_name = args.a_name.strip() or str(acc.get("a_name") or "old_policy")
    b_name = args.b_name.strip() or str(acc.get("b_name") or "new_policy")

    weighted_delta_calls_sum = 0.0
    weighted_policy_calls_sum = 0.0
    weighted_baseline_calls_sum = 0.0
    weighted_delta_score_sum = 0.0
    weighted_n = 0
    routed_delta_total = 0
    accepted_delta_total = 0

    for old_p, new_p in zip(args.old_jsons, args.new_jsons):
        old_obj = _load_json(old_p)
        new_obj = _load_json(new_p)

        old_summary = old_obj.get("summary", {}) or {}
        new_summary = new_obj.get("summary", {}) or {}
        n_old = _run_n(old_obj)
        n_new = _run_n(new_obj)
        n = min(n_old, n_new) if n_old and n_new else max(n_old, n_new)
        if n <= 0:
            continue

        weighted_delta_calls_sum += (
            _f(new_summary.get("delta_calls_per_q")) - _f(old_summary.get("delta_calls_per_q"))
        ) * n
        weighted_policy_calls_sum += (
            _f(new_summary.get("policy_calls_per_q")) - _f(old_summary.get("policy_calls_per_q"))
        ) * n
        weighted_baseline_calls_sum += (
            _f(new_summary.get("baseline_calls_per_q")) - _f(old_summary.get("baseline_calls_per_q"))
        ) * n
        weighted_delta_score_sum += (
            _f(new_summary.get("policy_score_mean")) - _f(old_summary.get("policy_score_mean"))
        ) * n
        weighted_n += n
        routed_delta_total += _i(new_summary.get("policy_routed_steps_total")) - _i(
            old_summary.get("policy_routed_steps_total")
        )
        accepted_delta_total += _i(new_summary.get("policy_accepted_second_steps_total")) - _i(
            old_summary.get("policy_accepted_second_steps_total")
        )

    delta_score_mean_fallback = weighted_delta_score_sum / weighted_n if weighted_n > 0 else 0.0
    score_delta_mean = score.get("delta_score_mean")
    score_ci_lo = score.get("delta_score_ci95_lo")
    score_ci_hi = score.get("delta_score_ci95_hi")
    if score_delta_mean is None:
        score_delta_mean = delta_score_mean_fallback
    if score_ci_lo is None:
        score_ci_lo = 0.0
    if score_ci_hi is None:
        score_ci_hi = 0.0

    row = {
        "a_name": a_name,
        "b_name": b_name,
        "n_total": _i(acc.get("n_total")),
        "delta_acc_mean": _f(acc.get("delta_acc_mean")),
        "delta_acc_ci95_lo": _f(acc.get("delta_acc_ci95_lo")),
        "delta_acc_ci95_hi": _f(acc.get("delta_acc_ci95_hi")),
        "help_minus_hurt_total": _i(acc.get("help_minus_hurt_total")),
        "mcnemar_p_two_sided": _f(acc.get("mcnemar_p_two_sided"), default=1.0),
        "delta_score_mean": _f(score_delta_mean),
        "delta_score_ci95_lo": _f(score_ci_lo),
        "delta_score_ci95_hi": _f(score_ci_hi),
        "new_minus_old_delta_calls_per_q_mean": (
            weighted_delta_calls_sum / weighted_n if weighted_n > 0 else 0.0
        ),
        "new_minus_old_policy_calls_per_q_mean": (
            weighted_policy_calls_sum / weighted_n if weighted_n > 0 else 0.0
        ),
        "new_minus_old_baseline_calls_per_q_mean": (
            weighted_baseline_calls_sum / weighted_n if weighted_n > 0 else 0.0
        ),
        "new_minus_old_policy_routed_steps_total": routed_delta_total,
        "new_minus_old_policy_accepted_second_steps_total": accepted_delta_total,
    }

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "a_name",
        "b_name",
        "n_total",
        "delta_acc_mean",
        "delta_acc_ci95_lo",
        "delta_acc_ci95_hi",
        "help_minus_hurt_total",
        "mcnemar_p_two_sided",
        "delta_score_mean",
        "delta_score_ci95_lo",
        "delta_score_ci95_hi",
        "new_minus_old_delta_calls_per_q_mean",
        "new_minus_old_policy_calls_per_q_mean",
        "new_minus_old_baseline_calls_per_q_mean",
        "new_minus_old_policy_routed_steps_total",
        "new_minus_old_policy_accepted_second_steps_total",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    print(str(out_path))


if __name__ == "__main__":
    main()
