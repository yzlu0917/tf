from __future__ import annotations

import dataclasses
import re

from datasets import load_dataset


_ANSWER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclasses.dataclass(frozen=True)
class ASDivSample:
    idx: int
    question: str
    answer_int: int | None
    solution_type: str | None = None
    formula: str | None = None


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


def load_asdiv_split(split: str) -> list[ASDivSample]:
    # EleutherAI/asdiv provides a single "validation" split. Keep a "test" alias for
    # consistency with other eval scripts.
    if split == "test":
        split = "validation"
    if split != "validation":
        raise ValueError(f"unknown split: {split!r} (supported: 'validation' or alias 'test')")

    ds = load_dataset("EleutherAI/asdiv", split=split)
    out: list[ASDivSample] = []
    for i, row in enumerate(ds):
        body = str(row.get("body", "")).strip()
        q = str(row.get("question", "")).strip()
        question = f"{body}\n{q}".strip() if body else q
        ans = _parse_answer_int(str(row.get("answer", "")))
        sol_type = str(row.get("solution_type", "")).strip() or None
        formula = str(row.get("formula", "")).strip() or None
        out.append(ASDivSample(idx=i, question=question, answer_int=ans, solution_type=sol_type, formula=formula))
    return out
