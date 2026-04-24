#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.experience import Experience, load_experiences


def _normalize_kind(kind: str) -> str:
    text = str(kind or "").strip().lower()
    if text in {"rule", "error", "exemplar"}:
        return text
    return "rule"


def _memory_id(exp: Experience, idx: int, *, prefix: str) -> str:
    meta = exp.meta if isinstance(exp.meta, dict) else {}
    raw = str(meta.get("memory_id") or meta.get("id") or "").strip()
    if raw:
        return raw
    slug = re.sub(r"[^a-z0-9]+", "_", str(exp.text or "").lower()).strip("_")[:24]
    base = slug or f"{idx:04d}"
    return f"{prefix}_{base}_{idx:04d}"


def _collect_cues(exp: Experience) -> list[str]:
    cues: list[str] = []

    def _push(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, list):
            for item in value:
                if item is None:
                    continue
                token = str(item).strip()
                if token and token not in cues:
                    cues.append(token)
        else:
            token = str(value).strip()
            if token and token not in cues:
                cues.append(token)

    schema = exp.schema if isinstance(exp.schema, dict) else {}
    _push(schema.get("when"))
    _push(schema.get("when_not"))
    _push(schema.get("if_triggers"))
    _push(schema.get("tags"))
    _push(exp.tags or [])
    _push(exp.triggers or [])
    meta = exp.meta if isinstance(exp.meta, dict) else {}
    _push(meta.get("applicability_cues"))
    return cues


def _collect_stats(exp: Experience) -> dict[str, int]:
    meta = exp.meta if isinstance(exp.meta, dict) else {}
    raw_stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else {}
    out = {"used": 0, "help": 0, "hurt": 0, "neutral": 0}
    for key in out:
        value = raw_stats.get(key, meta.get(key, 0))
        try:
            out[key] = int(value)
        except Exception:
            out[key] = 0
    return out


def _content(exp: Experience) -> str:
    schema = exp.schema if isinstance(exp.schema, dict) else {}
    then = str(schema.get("then") or "").strip()
    return then or str(exp.text or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert learned TF-GRPO-style experiences into TAG-compatible memory JSONL.")
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--out_jsonl", type=str, required=True)
    parser.add_argument("--id_prefix", type=str, default="dyn")
    args = parser.parse_args()

    experiences = load_experiences(args.experiences_json)
    out_rows: list[dict[str, Any]] = []
    for idx, exp in enumerate(experiences, start=1):
        content = _content(exp)
        if not content:
            continue
        out_rows.append(
            {
                "memory_id": _memory_id(exp, idx, prefix=str(args.id_prefix)),
                "type": _normalize_kind(exp.kind),
                "content": content,
                "applicability_cues": _collect_cues(exp),
                "stats": _collect_stats(exp),
            }
        )

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"n_experiences": len(experiences), "n_memory_rows": len(out_rows), "out_jsonl": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
