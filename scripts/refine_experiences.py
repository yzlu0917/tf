from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, load_experiences, save_experiences
from research_tfgrpo.modeling import load_model
from scripts.train_tfgrpo import refine_experience


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--keep_failed", action="store_true", default=False)
    args = parser.parse_args()

    loaded = load_model(args.model_path)
    raw = load_experiences(args.in_json)

    out: list[Experience] = []
    dropped = 0
    for e in raw:
        refined = refine_experience(loaded, raw=e.text, max_new_tokens=int(args.max_new_tokens))
        if refined:
            new_e = dataclasses.replace(e, text=refined)
            if isinstance(new_e.schema, dict) and "then" in new_e.schema:
                new_e = dataclasses.replace(new_e, schema={**new_e.schema, "then": refined})
            out.append(new_e)
        else:
            dropped += 1
            if args.keep_failed:
                out.append(dataclasses.replace(e, source={**e.source, "refine_failed": True}))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    save_experiences(args.out_json, out)

    summary = {"in": args.in_json, "out": args.out_json, "raw": len(raw), "kept": len(out), "dropped": dropped}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
