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

from experiment_supplement.openapi_utils import iter_operations, load_openapi_document, make_sample


def _load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _write_jsonl(path: str | Path, rows: list[dict]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_source_file(path_like: str, *, repo_root: Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return repo_root / path


def _usable_samples_from_split_manifest(split_manifest_path: str | Path) -> tuple[list[dict], list[dict]]:
    repo_root = Path(__file__).resolve().parents[2]
    split_manifest = _load_json(split_manifest_path)
    files = split_manifest.get("files") or []
    rows: list[dict] = []
    file_summary: list[dict] = []
    for item in files:
        if not isinstance(item, dict):
            continue
        source_name = str(item.get("source_file") or "").strip()
        if not source_name:
            continue
        local_path = _resolve_source_file(source_name, repo_root=repo_root)
        doc = load_openapi_document(local_path)
        operations = iter_operations(doc, source_name=source_name)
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
        file_summary.append(
            {
                "source_file": source_name,
                "operations": len(operations),
                "kept": kept,
            }
        )
    deduped: dict[str, dict] = {}
    for row in rows:
        deduped[str(row.get("sample_id") or "")] = row
    return list(deduped.values()), file_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a held-out bridge_train_memory split from unused TM Forum operations.")
    parser.add_argument(
        "--split_manifest",
        type=str,
        default="experiment_supplement/data/processed/split_manifest.json",
        help="Processed split manifest used to reconstruct the original 221 operations with stable sample_ids.",
    )
    parser.add_argument(
        "--exclude_jsonl",
        type=str,
        nargs="+",
        default=[
            "experiment_supplement/data/processed/dev.jsonl",
            "experiment_supplement/data/processed/test.jsonl",
        ],
        help="Existing frozen splits whose sample_ids should be excluded from bridge_train_memory.",
    )
    parser.add_argument(
        "--out_jsonl",
        type=str,
        default="experiment_supplement/data/processed/bridge_train_memory.jsonl",
    )
    parser.add_argument(
        "--manifest_out",
        type=str,
        default="experiment_supplement/data/processed/bridge_train_memory_manifest.json",
    )
    args = parser.parse_args()

    all_rows, file_summary = _usable_samples_from_split_manifest(args.split_manifest)
    excluded_ids: set[str] = set()
    excluded_breakdown: dict[str, int] = {}
    for path in args.exclude_jsonl:
        rows = _load_jsonl(path)
        count = 0
        for row in rows:
            sample_id = str(row.get("sample_id") or "").strip()
            if sample_id:
                excluded_ids.add(sample_id)
                count += 1
        excluded_breakdown[str(path)] = count

    bridge_rows = [row for row in all_rows if str(row.get("sample_id") or "") not in excluded_ids]
    bridge_rows.sort(key=lambda row: str(row.get("sample_id") or ""))
    _write_jsonl(args.out_jsonl, bridge_rows)

    manifest = {
        "n_all_usable_operations": len(all_rows),
        "n_excluded_operations": len(excluded_ids),
        "n_bridge_train_operations": len(bridge_rows),
        "exclude_jsonl": [str(x) for x in args.exclude_jsonl],
        "excluded_breakdown": excluded_breakdown,
        "split_manifest": str(args.split_manifest),
        "out_jsonl": str(args.out_jsonl),
        "files": file_summary,
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
