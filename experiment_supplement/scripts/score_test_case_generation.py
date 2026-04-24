#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.scoring import dump_json, evaluate_test_suite, load_json, load_jsonl, load_scoring_config


def _run_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score API test-case generation runs against frozen rubric and schema.")
    parser.add_argument("--samples_jsonl", type=str, required=True)
    parser.add_argument("--runs_jsonl", type=str, required=True)
    parser.add_argument("--schema_path", type=str, required=True)
    parser.add_argument("--scoring_config", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    schema_obj = load_json(args.schema_path)
    scoring_cfg = load_scoring_config(args.scoring_config)
    sample_rows = {str(row["sample_id"]): row for row in load_jsonl(args.samples_jsonl)}
    run_rows = _run_records(Path(args.runs_jsonl))

    rows: list[dict[str, Any]] = []
    total_score = 0.0
    total_ok = 0
    total_calls = 0.0
    invalid_json = 0
    total_hallucinations = 0
    routed_total = 0
    accepted_total = 0

    for run in run_rows:
        sample_id = str(run.get("sample_id") or "")
        sample = sample_rows.get(sample_id)
        if sample is None:
            continue
        parsed_output = run.get("parsed_output")
        evaluation = evaluate_test_suite(sample, parsed_output, schema_obj=schema_obj, scoring_config=scoring_cfg)
        row = {
            "example_id": sample_id,
            "sample_id": sample_id,
            "ok": bool(evaluation.get("ok")),
            "score": float(evaluation.get("total_score", 0.0)),
            "valid_json": bool(run.get("valid_json")),
            "call_count": float(run.get("call_count", 1.0)),
            "route_triggered": bool(run.get("route_triggered")),
            "accepted_second_pass": bool(run.get("accepted_second_pass")),
            "fatal_hallucination_count": int(evaluation.get("fatal_hallucination_count", 0)),
            "missing_required_categories": evaluation.get("missing_required_categories", []),
            "schema_errors": evaluation.get("schema_errors", []),
        }
        rows.append(row)
        total_score += float(row["score"])
        total_ok += int(bool(row["ok"]))
        total_calls += float(row["call_count"])
        invalid_json += int(not bool(run.get("valid_json")))
        total_hallucinations += int(row["fatal_hallucination_count"])
        routed_total += int(bool(row["route_triggered"]))
        accepted_total += int(bool(row["accepted_second_pass"]))

    n = len(rows)
    summary = {
        "n": n,
        "accuracy": (total_ok / n) if n else 0.0,
        "policy_score_mean": (total_score / n) if n else 0.0,
        "baseline_calls_per_q": 1.0,
        "policy_calls_per_q": (total_calls / n) if n else 0.0,
        "delta_calls_per_q": ((total_calls / n) - 1.0) if n else 0.0,
        "invalid_json_rate": (invalid_json / n) if n else 0.0,
        "hallucination_count": total_hallucinations,
        "policy_routed_steps_total": routed_total,
        "policy_accepted_second_steps_total": accepted_total,
    }
    out = {
        "rows": rows,
        "summary": summary,
        "schema_path": str(args.schema_path),
        "scoring_config": str(args.scoring_config),
        "samples_jsonl": str(args.samples_jsonl),
        "runs_jsonl": str(args.runs_jsonl),
    }
    dump_json(args.out_json, out)
    print(json.dumps({"n": n, "accuracy": summary["accuracy"], "score_mean": summary["policy_score_mean"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
