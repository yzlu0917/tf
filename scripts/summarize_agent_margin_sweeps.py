from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path


def _f(x: object, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    n = float(len(vals))
    mean = sum(vals) / n
    var = sum((v - mean) * (v - mean) for v in vals) / n
    return float(mean), float(var ** 0.5)


def _parse_group_arg(x: str) -> tuple[str, str]:
    if "=" not in x:
        raise ValueError(f"invalid --groups item (expect name=glob): {x}")
    name, pattern = x.split("=", 1)
    name = name.strip()
    pattern = pattern.strip()
    if not name or not pattern:
        raise ValueError(f"invalid --groups item (empty name/pattern): {x}")
    return name, pattern


def _pick_best(rows: list[dict[str, object]], *, cost_weight: float) -> dict[str, object]:
    if not rows:
        return {}

    by_hm = sorted(
        rows,
        key=lambda r: (
            _f(r.get("help_minus_hurt_per_q_mean")),
            _f(r.get("delta_acc_mean")),
            -_f(r.get("delta_calls_per_q_mean")),
            -_f(r.get("accept_margin")),
        ),
        reverse=True,
    )[0]

    by_acc_minus_cost = sorted(
        rows,
        key=lambda r: (
            _f(r.get("delta_acc_mean")) - float(cost_weight) * _f(r.get("delta_calls_per_q_mean")),
            _f(r.get("help_minus_hurt_per_q_mean")),
            -_f(r.get("delta_calls_per_q_mean")),
            -_f(r.get("accept_margin")),
        ),
        reverse=True,
    )[0]

    return {
        "best_by_help_minus_hurt_per_q": by_hm,
        "best_by_delta_acc_minus_cost": by_acc_minus_cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        required=True,
        help="Group definitions in name=glob form, e.g. mixed=artifacts/foo/*.json",
    )
    parser.add_argument("--out_runs_csv", type=str, required=True)
    parser.add_argument("--out_summary_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--cost_weight", type=float, default=0.0)
    args = parser.parse_args()

    group_defs = [_parse_group_arg(x) for x in list(args.groups or [])]

    runs: list[dict[str, object]] = []
    for group_name, pattern in group_defs:
        files = sorted(glob.glob(pattern))
        for f in files:
            path = Path(f)
            obj = json.loads(path.read_text(encoding="utf-8"))
            summary = obj.get("summary") or {}
            bank = summary.get("policy_bank_routes_total") or {}
            runs.append(
                {
                    "group": group_name,
                    "file": str(path),
                    "dataset": str(obj.get("dataset") or ""),
                    "split": str(obj.get("split") or ""),
                    "seed": int(obj.get("seed") or 0),
                    "accept_margin": _f(obj.get("accept_margin")),
                    "gate_threshold": _f(obj.get("gate_threshold")),
                    "baseline_acc": _f(summary.get("baseline_acc")),
                    "policy_acc": _f(summary.get("policy_acc")),
                    "delta_acc": _f(summary.get("delta_acc")),
                    "help_minus_hurt": int(summary.get("help_minus_hurt") or 0),
                    "help_minus_hurt_per_q": _f(summary.get("help_minus_hurt_per_q")),
                    "baseline_calls_per_q": _f(summary.get("baseline_calls_per_q")),
                    "policy_calls_per_q": _f(summary.get("policy_calls_per_q")),
                    "delta_calls_per_q": _f(summary.get("delta_calls_per_q")),
                    "policy_routed_steps_total": int(summary.get("policy_routed_steps_total") or 0),
                    "policy_accepted_second_steps_total": int(summary.get("policy_accepted_second_steps_total") or 0),
                    "bank_routes_rule": int(bank.get("rule") or 0),
                    "bank_routes_exemplar": int(bank.get("exemplar") or 0),
                    "bank_routes_error": int(bank.get("error") or 0),
                }
            )

    if not runs:
        raise SystemExit("no runs matched --groups patterns")

    out_runs_csv = Path(args.out_runs_csv)
    out_runs_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_runs_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        writer.writeheader()
        writer.writerows(runs)

    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in runs:
        grouped[(str(row["group"]), _f(row["accept_margin"]))].append(row)

    summary_rows: list[dict[str, object]] = []
    for (group_name, margin), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        baseline_vals = [_f(r.get("baseline_acc")) for r in rows]
        policy_vals = [_f(r.get("policy_acc")) for r in rows]
        delta_acc_vals = [_f(r.get("delta_acc")) for r in rows]
        hm_vals = [_f(r.get("help_minus_hurt_per_q")) for r in rows]
        calls_vals = [_f(r.get("delta_calls_per_q")) for r in rows]
        routed_vals = [_f(r.get("policy_routed_steps_total")) for r in rows]
        accept_vals = [_f(r.get("policy_accepted_second_steps_total")) for r in rows]
        route_rule_vals = [_f(r.get("bank_routes_rule")) for r in rows]
        route_ex_vals = [_f(r.get("bank_routes_exemplar")) for r in rows]
        route_err_vals = [_f(r.get("bank_routes_error")) for r in rows]

        baseline_mean, baseline_std = _mean_std(baseline_vals)
        policy_mean, policy_std = _mean_std(policy_vals)
        delta_acc_mean, delta_acc_std = _mean_std(delta_acc_vals)
        hm_mean, hm_std = _mean_std(hm_vals)
        calls_mean, calls_std = _mean_std(calls_vals)
        routed_mean, routed_std = _mean_std(routed_vals)
        accept_mean, accept_std = _mean_std(accept_vals)
        rule_mean, _ = _mean_std(route_rule_vals)
        ex_mean, _ = _mean_std(route_ex_vals)
        err_mean, _ = _mean_std(route_err_vals)

        summary_rows.append(
            {
                "group": group_name,
                "accept_margin": margin,
                "n_runs": len(rows),
                "baseline_acc_mean": baseline_mean,
                "baseline_acc_std": baseline_std,
                "policy_acc_mean": policy_mean,
                "policy_acc_std": policy_std,
                "delta_acc_mean": delta_acc_mean,
                "delta_acc_std": delta_acc_std,
                "help_minus_hurt_total": int(sum(int(r.get("help_minus_hurt") or 0) for r in rows)),
                "help_minus_hurt_per_q_mean": hm_mean,
                "help_minus_hurt_per_q_std": hm_std,
                "delta_calls_per_q_mean": calls_mean,
                "delta_calls_per_q_std": calls_std,
                "policy_routed_steps_total_mean": routed_mean,
                "policy_routed_steps_total_std": routed_std,
                "policy_accepted_second_steps_total_mean": accept_mean,
                "policy_accepted_second_steps_total_std": accept_std,
                "bank_routes_rule_mean": rule_mean,
                "bank_routes_exemplar_mean": ex_mean,
                "bank_routes_error_mean": err_mean,
                "objective_delta_acc_minus_cost": delta_acc_mean - float(args.cost_weight) * calls_mean,
                "objective_hm_minus_cost": hm_mean - float(args.cost_weight) * calls_mean,
            }
        )

    out_summary_csv = Path(args.out_summary_csv)
    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    best_by_group: dict[str, dict[str, object]] = {}
    rows_by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in summary_rows:
        rows_by_group[str(r["group"])].append(r)
    for group_name, rows in sorted(rows_by_group.items()):
        best_by_group[group_name] = _pick_best(rows, cost_weight=float(args.cost_weight))

    payload = {
        "groups": [name for name, _ in group_defs],
        "n_runs": len(runs),
        "n_group_margin_rows": len(summary_rows),
        "cost_weight": float(args.cost_weight),
        "best_by_group": best_by_group,
        "summary_rows": summary_rows,
    }

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_runs": len(runs),
                "n_group_margin_rows": len(summary_rows),
                "out_runs_csv": str(out_runs_csv),
                "out_summary_csv": str(out_summary_csv),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
