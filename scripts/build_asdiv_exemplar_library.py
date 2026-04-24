from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split  # noqa: E402
from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences  # noqa: E402


hf_logging.set_verbosity_error()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument(
        "--fast_dedup",
        action="store_true",
        default=True,
        help="Use exact-text canonicalization dedup (fast, recommended for large libraries).",
    )
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))

    dataset = [s for s in load_asdiv_split(str(args.split)) if s.answer_int is not None and s.question]
    random.shuffle(dataset)
    dataset = dataset[: int(args.limit)]

    experiences: list[Experience] = []
    seen: set[str] = set()
    for s in dataset:
        q = str(s.question).replace("\n", " ").strip()
        if not q or s.answer_int is None:
            continue

        parts: list[str] = ["EXAMPLE: Problem: " + q]
        if s.solution_type:
            parts.append("Type: " + str(s.solution_type).replace("\n", " ").strip())
        if s.formula:
            parts.append("Formula: " + str(s.formula).replace("\n", " ").strip())
        parts.append(f"Answer: {int(s.answer_int)}")
        text = " | ".join(parts)

        if args.fast_dedup:
            key = canonicalize_experience_text(text)
            if key in seen:
                continue
            seen.add(key)

        experiences.append(
            Experience(
                text=text,
                source={
                    "dataset": "asdiv",
                    "split": str(args.split),
                    "idx": int(s.idx),
                    "solution_type": (str(s.solution_type) if s.solution_type else None),
                },
                kind="exemplar",
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(json.dumps({"split": str(args.split), "seed": int(args.seed), "raw": len(dataset), "kept": len(experiences)}, indent=2))


if __name__ == "__main__":
    main()

