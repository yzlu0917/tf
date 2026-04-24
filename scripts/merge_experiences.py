from __future__ import annotations

import argparse
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import dedup_experiences, load_experiences, save_experiences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=str, nargs="+", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--dedup_threshold", type=float, default=None)
    args = parser.parse_args()

    merged = []
    for p in args.inputs:
        merged.extend(load_experiences(p))

    if args.dedup_threshold is not None and args.dedup_threshold > 0:
        merged = dedup_experiences(merged, similarity_threshold=args.dedup_threshold)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    save_experiences(args.out_json, merged)
    print(f"merged={len(merged)} -> {args.out_json}")


if __name__ == "__main__":
    main()

