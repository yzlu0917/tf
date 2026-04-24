from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import load_experiences, save_experiences
from research_tfgrpo.experience_ops import apply_revision_ops, ensure_experience_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--ops_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--out_report_json", type=str, default=None)
    args = parser.parse_args()

    experiences = ensure_experience_ids(load_experiences(args.experiences_json))
    ops_obj = json.loads(Path(args.ops_json).read_text(encoding="utf-8"))
    if isinstance(ops_obj, dict) and "ops" in ops_obj:
        ops = list(ops_obj.get("ops") or [])
    elif isinstance(ops_obj, list):
        ops = list(ops_obj)
    else:
        raise SystemExit("ops_json must be a list or an object with an 'ops' field")

    refined, stats = apply_revision_ops(
        experiences,
        ops,
        source={"stage": "counterfactual_applicability", "label": str(args.label)},
        default_kind="rule",
    )
    save_experiences(args.out_json, refined)

    report = {
        "label": str(args.label),
        "experiences_json": str(args.experiences_json),
        "ops_json": str(args.ops_json),
        "out_json": str(args.out_json),
        "n_input": len(experiences),
        "n_output": len(refined),
        "stats": stats,
    }
    if args.out_report_json:
        Path(args.out_report_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
