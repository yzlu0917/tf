from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="G")
    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"expected list at {in_path}, got {type(data).__name__}")

    out: dict[str, str] = {}
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"item {i} is not a dict")
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        out[f"{args.prefix}{i}"] = text

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "n": len(out)}))


if __name__ == "__main__":
    main()
