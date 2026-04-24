from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _tokenize(items: list[str]) -> set[str]:
    out: set[str] = set()
    for item in items:
        text = str(item).strip().lower().replace("-", " ").replace("/", " ")
        for tok in re.findall(r"[a-z0-9_]+", text):
            if len(tok) <= 2:
                continue
            out.add(tok)
    return out


def _family_key(entry: dict) -> str:
    tags = [str(x).strip().lower() for x in (entry.get("tags") or []) if str(x).strip()]
    if tags:
        return tags[0]
    schema = entry.get("schema") or {}
    when = [str(x).strip().lower() for x in (schema.get("when") or []) if str(x).strip()]
    if when:
        return when[0]
    return "misc"


def _entry_features(entry: dict) -> set[str]:
    schema = entry.get("schema") or {}
    feats = set()
    feats |= _tokenize(entry.get("tags") or [])
    feats |= _tokenize(schema.get("when") or [])
    feats |= _tokenize(schema.get("when_not") or [])
    text = str(entry.get("text") or schema.get("then") or "").strip()
    feats |= _tokenize([text])
    return feats


def _base_score(entry: dict) -> float:
    schema = entry.get("schema") or {}
    text = str(entry.get("text") or schema.get("then") or "").strip()
    words = max(1, len(text.split()))
    tags_n = len(entry.get("tags") or [])
    when_n = len(schema.get("when") or [])
    derived_n = len((entry.get("meta") or {}).get("derived_from") or [])
    brevity_bonus = 1.0 / math.sqrt(words)
    return 0.25 * tags_n + 0.20 * when_n + 0.15 * derived_n + 0.40 * brevity_bonus


def select_entries(
    entries: list[dict],
    *,
    min_gain: float,
    max_items: int,
    min_items: int,
) -> tuple[list[dict], list[dict]]:
    remaining = list(entries)
    selected: list[dict] = []
    covered: set[str] = set()
    used_families: set[str] = set()
    trace: list[dict] = []

    while remaining and len(selected) < max_items:
        best = None
        best_idx = -1
        best_gain = -1.0
        for idx, entry in enumerate(remaining):
            feats = _entry_features(entry)
            new_feats = feats - covered
            family = _family_key(entry)
            family_bonus = 0.35 if family not in used_families else 0.0
            gain = 0.55 * len(new_feats) + family_bonus + _base_score(entry)
            if gain > best_gain:
                best_gain = gain
                best = entry
                best_idx = idx

        if best is None:
            break
        if len(selected) >= min_items and best_gain < min_gain:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        covered |= _entry_features(chosen)
        used_families.add(_family_key(chosen))
        trace.append(
            {
                "index": len(selected),
                "id": ((chosen.get("meta") or {}).get("id") or f"E{len(selected)}"),
                "text": str(chosen.get("text") or "")[:160],
                "family": _family_key(chosen),
                "gain": round(best_gain, 4),
                "covered_features": len(covered),
            }
        )

    return selected, trace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--trace_json", type=str, default="")
    parser.add_argument("--min_gain", type=float, default=1.5)
    parser.add_argument("--max_items", type=int, default=32)
    parser.add_argument("--min_items", type=int, default=4)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    trace_path = Path(args.trace_json) if args.trace_json else out_path.with_suffix(".trace.json")

    raw = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("expected list input")

    seen: set[str] = set()
    entries: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        key = _norm_text(text)
        if key in seen:
            continue
        seen.add(key)
        entries.append(entry)

    selected, trace = select_entries(
        entries,
        min_gain=float(args.min_gain),
        max_items=int(args.max_items),
        min_items=int(args.min_items),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "in_json": str(in_path),
                "out_json": str(out_path),
                "trace_json": str(trace_path),
                "n_in": len(entries),
                "n_out": len(selected),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
