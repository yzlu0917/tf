from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, save_experiences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_jsonl", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--field", type=str, default="raw", choices=["raw", "refined"])
    parser.add_argument("--drop_empty", action="store_true", default=True)
    args = parser.parse_args()

    exps: list[Experience] = []
    for line in Path(args.in_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = str(row.get(args.field, "")).strip()
        if args.drop_empty and not text:
            continue
        src = {k: row.get(k) for k in ("gsm8k_idx", "epoch", "winner_reward", "loser_reward")}
        exps.append(Experience(text=text, source=src, kind="rule"))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    save_experiences(args.out_json, exps)
    print(f"saved {len(exps)} -> {args.out_json}")


if __name__ == "__main__":
    main()
