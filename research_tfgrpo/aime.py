from __future__ import annotations

import dataclasses
import re

from datasets import load_dataset


@dataclasses.dataclass(frozen=True)
class AimeSample:
    idx: int
    question: str
    answer_text: str
    answer_int: int | None


_INT_RE = re.compile(r"-?\d+")


def extract_last_int(text: str) -> int | None:
    matches = _INT_RE.findall(text)
    return int(matches[-1]) if matches else None


def load_aime24_split(split: str) -> list[AimeSample]:
    if split != "test":
        raise ValueError(f"AIME24 only exposes a single evaluation split here, got: {split}")
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    samples: list[AimeSample] = []
    for i, row in enumerate(ds):
        answer_text = str(row["answer"])
        samples.append(
            AimeSample(
                idx=i,
                question=str(row["problem"]),
                answer_text=answer_text,
                answer_int=extract_last_int(answer_text),
            )
        )
    return samples
