#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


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


def _parse_method_quotas(text: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ValueError(f"Invalid quota spec: {piece}")
        method, count = piece.split("=", 1)
        quotas[method.strip().upper()] = int(count.strip())
    if not quotas:
        raise ValueError("No method quotas provided")
    return quotas


def _sample_meta(row: dict) -> dict:
    api_spec = (row.get("input") or {}).get("api_spec") or {}
    method = str(api_spec.get("method") or "").upper()
    path = str(api_spec.get("path") or "")
    spec_chars = len(json.dumps(api_spec, ensure_ascii=False))
    has_request_body = bool(api_spec.get("requestBody"))
    required_categories = (((row.get("gold_or_silver") or {}).get("test_suite") or {}).get("required_test_categories") or [])
    return {
        "sample_id": str(row.get("sample_id") or ""),
        "method": method,
        "path": path,
        "spec_chars": spec_chars,
        "has_request_body": has_request_body,
        "required_categories": required_categories,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a lighter, method-balanced bridge training slice from bridge_train_memory.")
    parser.add_argument(
        "--source_jsonl",
        type=str,
        default="experiment_supplement/data/processed/bridge_train_memory.jsonl",
    )
    parser.add_argument(
        "--exclude_jsonl",
        type=str,
        nargs="*",
        default=[],
        help="JSONL files whose sample_ids should be excluded from the new light slice.",
    )
    parser.add_argument(
        "--method_quotas",
        type=str,
        default="DELETE=6,GET=6,POST=6",
        help="Comma-separated method quotas, e.g. DELETE=6,GET=6,POST=6",
    )
    parser.add_argument(
        "--out_jsonl",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--manifest_out",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--allow_listener",
        action="store_true",
        help="Keep listener endpoints instead of filtering them out.",
    )
    args = parser.parse_args()

    quotas = _parse_method_quotas(args.method_quotas)
    excluded_ids: set[str] = set()
    for path in args.exclude_jsonl:
        for row in _load_jsonl(path):
            sample_id = str(row.get("sample_id") or "").strip()
            if sample_id:
                excluded_ids.add(sample_id)

    source_rows = _load_jsonl(args.source_jsonl)
    buckets: dict[str, list[tuple[tuple, dict, dict]]] = defaultdict(list)
    skipped = {
        "excluded": 0,
        "listener": 0,
        "unknown_method": 0,
    }
    for row in source_rows:
        meta = _sample_meta(row)
        sample_id = meta["sample_id"]
        method = meta["method"]
        path = meta["path"]
        if sample_id in excluded_ids:
            skipped["excluded"] += 1
            continue
        if not args.allow_listener and "/listener" in path:
            skipped["listener"] += 1
            continue
        if method not in quotas:
            skipped["unknown_method"] += 1
            continue
        sort_key = (
            1 if meta["has_request_body"] else 0,
            meta["spec_chars"],
            sample_id,
        )
        buckets[method].append((sort_key, row, meta))

    selected_rows: list[dict] = []
    selected_meta: list[dict] = []
    availability: dict[str, int] = {}
    for method, quota in quotas.items():
        items = sorted(buckets.get(method, []), key=lambda x: x[0])
        availability[method] = len(items)
        chosen = items[:quota]
        selected_rows.extend(row for _, row, _ in chosen)
        selected_meta.extend(meta for _, _, meta in chosen)

    selected_rows.sort(key=lambda row: str(row.get("sample_id") or ""))
    selected_meta.sort(key=lambda item: str(item.get("sample_id") or ""))
    _write_jsonl(args.out_jsonl, selected_rows)

    manifest = {
        "source": str(args.source_jsonl),
        "selection_policy": "light bridge subset with method quotas; exclude listener endpoints; prefer no request body and lower spec_chars",
        "method_quotas": quotas,
        "availability": availability,
        "n_selected": len(selected_rows),
        "exclude_jsonl": [str(x) for x in args.exclude_jsonl],
        "skipped": skipped,
        "rows": selected_meta,
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
