from __future__ import annotations

import dataclasses

from datasets import load_dataset


@dataclasses.dataclass(frozen=True)
class ARCChoice:
    label: str
    text: str


@dataclasses.dataclass(frozen=True)
class ARCSample:
    idx: int
    question: str
    choices: list[ARCChoice]
    answer_key: str | None


def load_arc_split(split: str, *, config: str = "ARC-Challenge") -> list[ARCSample]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {split!r}")

    ds = load_dataset("ai2_arc", config, split=split)
    out: list[ARCSample] = []
    for i, row in enumerate(ds):
        q = str(row.get("question", "")).strip()
        answer_key = str(row.get("answerKey", "")).strip() or None
        answer_key = answer_key.upper() if answer_key else None

        choices_raw = row.get("choices") or {}
        labels = list((choices_raw.get("label") or []))
        texts = list((choices_raw.get("text") or []))
        choices: list[ARCChoice] = []
        for lab, txt in zip(labels, texts):
            label = str(lab).strip().upper()
            text = str(txt).strip()
            if not label or not text:
                continue
            choices.append(ARCChoice(label=label, text=text))

        out.append(ARCSample(idx=i, question=q, choices=choices, answer_key=answer_key))
    return out

