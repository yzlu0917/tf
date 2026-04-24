from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data = json.loads(Path(args.in_json).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("expected input JSON to be a list of experience objects")

    out: dict[str, str] = {}
    kept = 0
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        key = str(item.get("id") or item.get("exp_id") or f"E{i+1}")
        out[key] = text
        kept += 1
        if args.limit and kept >= int(args.limit):
            break

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "n": len(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
