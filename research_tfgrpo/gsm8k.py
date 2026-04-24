from __future__ import annotations

import dataclasses
import re
from typing import Iterable

from datasets import load_dataset


@dataclasses.dataclass(frozen=True)
class Gsm8kSample:
    idx: int
    question: str
    answer_text: str
    answer_int: int | None


_GSM8K_ANSWER_RE = re.compile(r"####\s*(-?\d+)")


def parse_gsm8k_answer_int(answer_text: str) -> int | None:
    matches = _GSM8K_ANSWER_RE.findall(answer_text)
    return int(matches[-1]) if matches else None


def load_gsm8k_split(split: str) -> list[Gsm8kSample]:
    ds = load_dataset("gsm8k", "main", split=split)
    samples: list[Gsm8kSample] = []
    for i, row in enumerate(ds):
        samples.append(
            Gsm8kSample(
                idx=i,
                question=row["question"],
                answer_text=row["answer"],
                answer_int=parse_gsm8k_answer_int(row["answer"]),
            )
        )
    return samples


_INT_RE = re.compile(r"-?\d+")


def extract_last_int(text: str) -> int | None:
    matches = _INT_RE.findall(text)
    return int(matches[-1]) if matches else None
