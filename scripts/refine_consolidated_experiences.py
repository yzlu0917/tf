from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.modeling import load_model
from scripts.train_tfgrpo import refine_experience


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--in_json", type=str, required=True, help="Input list of dicts with a 'text' field (e.g. outputs of scripts/consolidate_experiences.py).")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--keep_failed", action="store_true", default=False)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"expected a JSON list: {in_path}")

    loaded = load_model(args.model_path)

    out_rows: list[dict] = []
    dropped = 0
    for row in data:
        if not isinstance(row, dict) or "text" not in row:
            raise SystemExit(f"expected a dict with 'text': got {type(row)} in {in_path}")
        raw = str(row["text"])
        refined = refine_experience(loaded, raw=raw, max_new_tokens=int(args.max_new_tokens))
        if refined:
            out_rows.append({**row, "text": refined})
        else:
            dropped += 1
            if args.keep_failed:
                out_rows.append({**row, "refine_failed": True})

    out_path.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"in": str(in_path), "out": str(out_path), "n_in": len(data), "n_out": len(out_rows), "dropped": dropped}))


if __name__ == "__main__":
    main()

