from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    out = []
    if isinstance(data, dict):
        for key, text in data.items():
            t = str(text).strip()
            if not t:
                continue
            out.append(
                {
                    "text": t,
                    "source": {"official_experience_id": str(key)},
                    "kind": "rule",
                    "meta": {"origin": "official_youtu_tfgrpo_aime"},
                }
            )
    elif isinstance(data, list):
        for i, item in enumerate(data):
            t = str(item).strip()
            if not t:
                continue
            out.append(
                {
                    "text": t,
                    "source": {"official_experience_id": f"L{i}"},
                    "kind": "rule",
                    "meta": {"origin": "official_youtu_tfgrpo_aime"},
                }
            )
    else:
        raise ValueError("expected dict or list input")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "n": len(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
