from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences
from research_tfgrpo.hellaswag import load_hellaswag_split


hf_logging.set_verbosity_error()


def main() -> None:
    parser = argparse.ArgumentParser()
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

    labels = ["A", "B", "C", "D"]
    dataset = [
        s
        for s in load_hellaswag_split(str(args.split))
        if s.label is not None and s.ctx and isinstance(s.endings, list) and len(s.endings) >= 4
    ]
    random.shuffle(dataset)
    dataset = dataset[: int(args.limit)]

    experiences: list[Experience] = []
    seen: set[str] = set()
    for s in dataset:
        gt = labels[int(s.label)] if s.label is not None else None
        if gt is None:
            continue
        ctx = str(s.ctx).strip()
        endings = [str(x).strip() for x in list(s.endings)[:4]]
        if not ctx or len(endings) < 4:
            continue
        # Keep it single-line so it fits the existing "- {text}" formatting.
        # This is "demonstration memory" (in-context example), not an instruction/rule.
        text = (
            "EXAMPLE: Context: "
            + ctx.replace("\n", " ").strip()
            + " | A: "
            + endings[0].replace("\n", " ").strip()
            + " | B: "
            + endings[1].replace("\n", " ").strip()
            + " | C: "
            + endings[2].replace("\n", " ").strip()
            + " | D: "
            + endings[3].replace("\n", " ").strip()
            + " | Answer: "
            + gt
        )
        if args.fast_dedup:
            key = canonicalize_experience_text(text)
            if key in seen:
                continue
            seen.add(key)
        experiences.append(
            Experience(
                text=text,
                source={"dataset": "hellaswag", "split": str(args.split), "idx": int(s.idx)},
                kind="exemplar",
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(json.dumps({"split": str(args.split), "raw": len(dataset), "kept": len(experiences)}, indent=2))


if __name__ == "__main__":
    main()
