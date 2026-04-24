#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.openapi_utils import iter_operations, load_openapi_document, make_sample


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw OpenAPI/Swagger specs into unified JSONL samples.")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--glob", type=str, default="**/*.*")
    parser.add_argument("--dev_size", type=int, default=40)
    parser.add_argument("--test_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dev_out", type=str, required=True)
    parser.add_argument("--test_out", type=str, required=True)
    parser.add_argument("--manifest_out", type=str, default=None)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    paths = sorted(
        p
        for p in input_dir.glob(str(args.glob))
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}
    )
    if not paths:
        raise SystemExit(f"no spec files found under {input_dir}")

    rows: list[dict] = []
    manifest: list[dict] = []
    for path in paths:
        try:
            doc = load_openapi_document(path)
            operations = iter_operations(doc, source_name=str(path))
        except Exception as exc:
            manifest.append({"source_file": str(path), "status": "failed", "error": str(exc)})
            continue

        kept = 0
        for op in operations:
            sample = make_sample(op)
            api_spec = (sample.get("input") or {}).get("api_spec") or {}
            if not api_spec.get("responses"):
                continue
            summary = str(api_spec.get("summary") or api_spec.get("description") or "").strip()
            if not summary:
                continue
            rows.append(sample)
            kept += 1
        manifest.append({"source_file": str(path), "status": "ok", "operations": len(operations), "kept": kept})

    unique: dict[str, dict] = {}
    for row in rows:
        unique[str(row["sample_id"])] = row
    deduped = list(unique.values())
    rnd = random.Random(int(args.seed))
    rnd.shuffle(deduped)

    needed = int(args.dev_size) + int(args.test_size)
    selected = deduped[:needed]
    if len(selected) < needed:
        raise SystemExit(f"not enough usable operations: required {needed}, got {len(selected)}")

    dev_rows = selected[: int(args.dev_size)]
    test_rows = selected[int(args.dev_size) : int(args.dev_size) + int(args.test_size)]
    _write_jsonl(Path(args.dev_out), dev_rows)
    _write_jsonl(Path(args.test_out), test_rows)

    if args.manifest_out:
        out = {
            "input_dir": str(input_dir),
            "n_raw_files": len(paths),
            "n_usable_operations": len(deduped),
            "dev_size": len(dev_rows),
            "test_size": len(test_rows),
            "files": manifest,
        }
        Path(args.manifest_out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_raw_files": len(paths),
                "n_usable_operations": len(deduped),
                "dev_size": len(dev_rows),
                "test_size": len(test_rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
