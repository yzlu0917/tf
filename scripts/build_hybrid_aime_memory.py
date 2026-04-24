from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _to_text_list(obj) -> list[str]:
    if isinstance(obj, dict):
        return [str(v).strip() for v in obj.values() if str(v).strip()]
    if isinstance(obj, list):
        out: list[str] = []
        for item in obj:
            if isinstance(item, dict):
                text = str(item.get("text") or item.get("experience") or "").strip()
                if text:
                    out.append(text)
            else:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    raise ValueError(f"unsupported JSON type: {type(obj).__name__}")


def _norm(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official_experiences_json", type=str, required=True)
    parser.add_argument("--structured_candidates_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_youtu_json", type=str, default="")
    parser.add_argument("--trace_json", type=str, default="")
    parser.add_argument("--min_gain", type=float, default=6.5)
    parser.add_argument("--min_items", type=int, default=4)
    parser.add_argument("--max_items", type=int, default=16)
    args = parser.parse_args()

    official_path = Path(args.official_experiences_json)
    structured_path = Path(args.structured_candidates_json)
    out_path = Path(args.out_json)
    trace_path = Path(args.trace_json) if args.trace_json else out_path.with_suffix(".trace.json")
    out_youtu_path = Path(args.out_youtu_json) if args.out_youtu_json else None

    official_texts = _to_text_list(_load_json(official_path))
    structured = _load_json(structured_path)
    if not isinstance(structured, list):
        raise ValueError("structured_candidates_json must be a list")

    merged: list[dict] = []
    seen: set[str] = set()

    # Keep structured candidates first; they already have tags/when/schema.
    for entry in structured:
        if not isinstance(entry, dict):
            continue
        text = str(entry.get("text") or "").strip()
        if not text:
            continue
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        merged.append(entry)

    # Add official TFGRPO experiences as weaker generic seeds.
    next_id = len(merged) + 1
    for text in official_texts:
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        merged.append(
            {
                "text": text,
                "source": {"origin": "official_tfgrpo_memory"},
                "schema": {"then": text, "tags": ["official_tfgrpo_seed"]},
                "tags": ["official_tfgrpo_seed"],
                "meta": {"id": f"H{next_id}", "origin": "official_tfgrpo_seed"},
            }
        )
        next_id += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        merged_path = Path(td) / "merged.json"
        merged_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            "python",
            "scripts/select_memory_auto.py",
            "--in_json",
            str(merged_path),
            "--out_json",
            str(out_path),
            "--trace_json",
            str(trace_path),
            "--min_gain",
            str(args.min_gain),
            "--min_items",
            str(args.min_items),
            "--max_items",
            str(args.max_items),
        ]
        subprocess.run(cmd, check=True)

    if out_youtu_path is not None:
        subprocess.run(
            [
                "python",
                "scripts/build_youtu_experience_dict.py",
                "--in_json",
                str(out_path),
                "--out_json",
                str(out_youtu_path),
            ],
            check=True,
        )

    print(
        json.dumps(
            {
                "official_seed_count": len(official_texts),
                "merged_candidate_count": len(merged),
                "out_json": str(out_path),
                "out_youtu_json": str(out_youtu_path) if out_youtu_path else "",
                "trace_json": str(trace_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
