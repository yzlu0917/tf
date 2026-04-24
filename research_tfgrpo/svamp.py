from __future__ import annotations

import dataclasses
import re

from datasets import load_dataset


_ANSWER_RE = re.compile(r"####\s*([-+]?\d+(?:\.\d+)?)")


@dataclasses.dataclass(frozen=True)
class SVAMPSample:
    idx: int
    question: str
    answer_int: int | None


def _parse_answer_int(text: str) -> int | None:
    m = _ANSWER_RE.search(str(text))
    if not m:
        return None
    try:
        val = float(m.group(1))
    except Exception:
        return None
    if abs(val - round(val)) > 1e-9:
        return None
    return int(round(val))


def load_svamp_split(split: str) -> list[SVAMPSample]:
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split: {split}")

    ds = load_dataset("Dahoas/svamp", split=split)
    out: list[SVAMPSample] = []
    for i, row in enumerate(ds):
        q = str(row.get("question", "")).strip()
        a = _parse_answer_int(str(row.get("answer", "")))
        out.append(SVAMPSample(idx=i, question=q, answer_int=a))
    return out

