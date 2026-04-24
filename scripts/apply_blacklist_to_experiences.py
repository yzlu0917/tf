from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, load_experiences, save_experiences


def _load_blacklist(path: Path) -> tuple[set[str], dict[str, dict]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    meta_by_key: dict[str, dict] = {}
    if not isinstance(raw, list):
        raise SystemExit("--blacklist_json must be a JSON list")
    for item in raw:
        if isinstance(item, str):
            text = item
            meta = {}
        elif isinstance(item, dict) and "text" in item:
            text = str(item.get("text", ""))
            meta = dict(item)
        else:
            continue
        key = canonicalize_experience_text(text)
        if not key:
            continue
        keys.add(key)
        if meta:
            meta_by_key[key] = meta
    return keys, meta_by_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--blacklist_json", type=str, required=True, help="JSON list of texts (or objects with 'text').")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--mode", type=str, default="mark", choices=["mark", "drop"])
    parser.add_argument("--reason", type=str, default="blacklist")
    args = parser.parse_args()

    blacklist_keys, meta_by_key = _load_blacklist(Path(args.blacklist_json))
    exps = load_experiences(args.in_json)

    out: list[Experience] = []
    dropped = 0
    marked = 0
    for e in exps:
        key = canonicalize_experience_text(e.text)
        if key in blacklist_keys:
            if str(args.mode) == "drop":
                dropped += 1
                continue
            meta = dict(e.meta or {})
            meta["disabled"] = True
            meta["disabled_reason"] = str(args.reason)
            extra = meta_by_key.get(key)
            if extra:
                meta.setdefault("blacklist_info", extra)
            out.append(Experience(text=e.text, source=e.source, kind=e.kind, schema=e.schema, tags=e.tags, triggers=e.triggers, meta=meta))
            marked += 1
        else:
            out.append(e)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, out)
    print(json.dumps({"in": args.in_json, "out": str(out_path), "n": len(out), "marked": marked, "dropped": dropped}, ensure_ascii=False))


if __name__ == "__main__":
    main()
