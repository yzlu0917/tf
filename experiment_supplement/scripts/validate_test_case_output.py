#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.scoring import load_json, parse_json_text, validate_test_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate one model output against the fixed test case schema.")
    parser.add_argument("--schema_path", type=str, required=True)
    parser.add_argument("--input_path", type=str, required=True)
    args = parser.parse_args()

    schema_obj = load_json(args.schema_path)
    raw_text = Path(args.input_path).read_text(encoding="utf-8")
    parsed, parse_error = parse_json_text(raw_text)
    valid = False
    schema_errors: list[str] = []
    if parse_error is None:
        valid, schema_errors = validate_test_suite(parsed, schema_obj)

    report = {
        "valid": bool(valid),
        "parse_error": parse_error,
        "schema_errors": schema_errors,
        "input_path": str(args.input_path),
        "schema_path": str(args.schema_path),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
