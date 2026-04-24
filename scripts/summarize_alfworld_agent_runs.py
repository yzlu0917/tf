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


def _mean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return float(sum(vals) / float(len(vals)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_glob", type=str, required=True)
    parser.add_argument("--out_runs_csv", type=str, required=True)
    parser.add_argument("--out_summary_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(str(args.in_glob)))
    if not files:
        raise SystemExit(f"no files matched: {args.in_glob}")

    runs: list[dict[str, object]] = []
    for f in files:
        obj = json.loads(Path(f).read_text(encoding="utf-8"))
        s = obj.get("summary") or {}
        bank = s.get("policy_bank_routes_total") or {}
        runs.append(
            {
                "file": str(f),
                "split": str(obj.get("split") or ""),
                "seed": int(obj.get("seed") or 0),
                "eval_size": int(obj.get("eval_size") or 0),
                "gate_threshold": _f(obj.get("gate_threshold")),
                "accept_margin": _f(obj.get("accept_margin")),
                "baseline_success": _f(s.get("baseline_success")),
                "policy_success": _f(s.get("policy_success")),
                "delta_success": _f(s.get("delta_success")),
                "help_minus_hurt": int(s.get("help_minus_hurt") or 0),
                "baseline_calls_per_q": _f(s.get("baseline_calls_per_q")),
                "policy_calls_per_q": _f(s.get("policy_calls_per_q")),
                "delta_calls_per_q": _f(s.get("delta_calls_per_q")),
                "policy_routed_steps_total": int(s.get("policy_routed_steps_total") or 0),
                "policy_accepted_second_steps_total": int(s.get("policy_accepted_second_steps_total") or 0),
                "bank_routes_rule": int(bank.get("rule") or 0),
                "bank_routes_exemplar": int(bank.get("exemplar") or 0),
                "bank_routes_error": int(bank.get("error") or 0),
            }
        )

    out_runs_csv = Path(args.out_runs_csv)
    out_runs_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_runs_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)

    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in runs:
        by_split[str(r["split"])].append(r)

    summary_rows: list[dict[str, object]] = []
    for split, rows in sorted(by_split.items()):
        summary_rows.append(
            {
                "split": split,
                "n_runs": int(len(rows)),
                "eval_size_mean": _mean([_f(x.get("eval_size")) for x in rows]),
                "baseline_success_mean": _mean([_f(x.get("baseline_success")) for x in rows]),
                "policy_success_mean": _mean([_f(x.get("policy_success")) for x in rows]),
                "delta_success_mean": _mean([_f(x.get("delta_success")) for x in rows]),
                "help_minus_hurt_total": int(sum(int(x.get("help_minus_hurt") or 0) for x in rows)),
                "baseline_calls_per_q_mean": _mean([_f(x.get("baseline_calls_per_q")) for x in rows]),
                "policy_calls_per_q_mean": _mean([_f(x.get("policy_calls_per_q")) for x in rows]),
                "delta_calls_per_q_mean": _mean([_f(x.get("delta_calls_per_q")) for x in rows]),
                "policy_routed_steps_total_mean": _mean([_f(x.get("policy_routed_steps_total")) for x in rows]),
                "policy_accepted_second_steps_total_mean": _mean(
                    [_f(x.get("policy_accepted_second_steps_total")) for x in rows]
                ),
                "bank_routes_rule_mean": _mean([_f(x.get("bank_routes_rule")) for x in rows]),
                "bank_routes_exemplar_mean": _mean([_f(x.get("bank_routes_exemplar")) for x in rows]),
                "bank_routes_error_mean": _mean([_f(x.get("bank_routes_error")) for x in rows]),
                "gate_threshold_mean": _mean([_f(x.get("gate_threshold")) for x in rows]),
            }
        )

    out_summary_csv = Path(args.out_summary_csv)
    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    payload = {
        "in_glob": str(args.in_glob),
        "n_runs": len(runs),
        "n_splits": len(summary_rows),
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
                "n_splits": len(summary_rows),
                "out_runs_csv": str(out_runs_csv),
                "out_summary_csv": str(out_summary_csv),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
