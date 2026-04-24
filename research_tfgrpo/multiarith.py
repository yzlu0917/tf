from __future__ import annotations

import dataclasses
import re

from datasets import load_dataset


_ANSWER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclasses.dataclass(frozen=True)
class MultiArithSample:
    idx: int
    question: str
    answer_int: int | None


def _parse_answer_int(text: str) -> int | None:
    m = _ANSWER_RE.search(str(text))
    if not m:
        return None
    try:
        val = float(m.group(0))
    except Exception:
        return None
    if abs(val - round(val)) > 1e-9:
        return None
    return int(round(val))


def load_multiarith_split(split: str) -> list[MultiArithSample]:
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split: {split}")

    ds = load_dataset("ChilleD/MultiArith", split=split)
    out: list[MultiArithSample] = []
    for i, row in enumerate(ds):
        q = str(row.get("question", "")).strip()
        a = _parse_answer_int(str(row.get("final_ans", "")))
        out.append(MultiArithSample(idx=i, question=q, answer_int=a))
    return out

