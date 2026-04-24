from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences  # noqa: E402
from research_tfgrpo.gsm8k import Gsm8kSample, load_gsm8k_split  # noqa: E402


hf_logging.set_verbosity_error()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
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

    dataset: list[Gsm8kSample] = [s for s in load_gsm8k_split(str(args.split)) if s.answer_int is not None and s.question]
    random.shuffle(dataset)
    dataset = dataset[: int(args.limit)]

    experiences: list[Experience] = []
    seen: set[str] = set()
    for s in dataset:
        q = str(s.question).replace("\n", " ").strip()
        if not q or s.answer_int is None:
            continue

        text = f"EXAMPLE: Problem: {q} | Answer: {int(s.answer_int)}"
        if args.fast_dedup:
            key = canonicalize_experience_text(text)
            if key in seen:
                continue
            seen.add(key)

        experiences.append(
            Experience(
                text=text,
                source={"dataset": "gsm8k", "split": str(args.split), "idx": int(s.idx)},
                kind="exemplar",
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(
        json.dumps(
            {"split": str(args.split), "seed": int(args.seed), "raw": len(dataset), "kept": len(experiences)},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
