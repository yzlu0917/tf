from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences
from research_tfgrpo.openbookqa import load_openbookqa_split


hf_logging.set_verbosity_error()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_config", type=str, default="main")
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation", "test"])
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

    dataset = [
        s
        for s in load_openbookqa_split(str(args.split), config=str(args.dataset_config))
        if s.answer_key and s.question_stem and s.choices and any(c.label == s.answer_key for c in s.choices)
    ]
    random.shuffle(dataset)
    dataset = dataset[: int(args.limit)]

    experiences: list[Experience] = []
    seen: set[str] = set()
    for s in dataset:
        q = str(s.question_stem).strip()
        gt = str(s.answer_key).strip().upper() if s.answer_key else ""
        if not q or not gt:
            continue

        parts: list[str] = ["EXAMPLE: Question: " + q.replace("\n", " ").strip()]
        for c in s.choices:
            lab = str(c.label).strip().upper()
            txt = str(c.text).replace("\n", " ").strip()
            if not lab or not txt:
                continue
            parts.append(f"{lab}: {txt}")
        parts.append(f"Answer: {gt}")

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
                    "dataset": "openbookqa",
                    "config": str(args.dataset_config),
                    "split": str(args.split),
                    "idx": int(s.idx),
                    "qid": str(s.qid),
                },
                kind="exemplar",
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(
        json.dumps(
            {"config": str(args.dataset_config), "split": str(args.split), "raw": len(dataset), "kept": len(experiences)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

