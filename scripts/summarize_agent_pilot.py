from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for p_str in args.in_jsons:
        p = Path(p_str)
        obj = json.loads(p.read_text(encoding="utf-8"))
        s = obj.get("summary") or {}
        bank_routes = s.get("policy_bank_routes_total") or {}
        rows.append(
            {
                "file": str(p),
                "dataset": obj.get("dataset"),
                "eval_size": obj.get("eval_size"),
                "gate_threshold": obj.get("gate_threshold"),
                "accept_margin": obj.get("accept_margin"),
                "baseline_acc": s.get("baseline_acc"),
                "policy_acc": s.get("policy_acc"),
                "delta_acc": s.get("delta_acc"),
                "help_minus_hurt": s.get("help_minus_hurt"),
                "baseline_calls_per_q": s.get("baseline_calls_per_q"),
                "policy_calls_per_q": s.get("policy_calls_per_q"),
                "delta_calls_per_q": s.get("delta_calls_per_q"),
                "policy_routed_steps_total": s.get("policy_routed_steps_total"),
                "policy_accepted_second_steps_total": s.get("policy_accepted_second_steps_total"),
                "bank_routes_rule": bank_routes.get("rule", 0),
                "bank_routes_exemplar": bank_routes.get("exemplar", 0),
                "bank_routes_error": bank_routes.get("error", 0),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(rows)} rows to {out_csv}")


if __name__ == "__main__":
    main()
