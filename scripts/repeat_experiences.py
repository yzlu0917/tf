from __future__ import annotations

import argparse
import dataclasses
import random
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, load_experiences, save_experiences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--times", type=int, default=10)
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = load_experiences(args.in_json)
    if not base:
        raise SystemExit(f"empty input: {args.in_json}")
    if args.times <= 0:
        raise SystemExit("--times must be >= 1")

    repeated: list[Experience] = []
    for t in range(int(args.times)):
        for e in base:
            src = dict(e.source) if isinstance(e.source, dict) else {}
            src["repeat_i"] = t
            repeated.append(dataclasses.replace(e, source=src))

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(repeated)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    save_experiences(args.out_json, repeated)
    print(f"saved n={len(repeated)} -> {args.out_json}")


if __name__ == "__main__":
    main()
