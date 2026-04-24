from __future__ import annotations

import dataclasses

from datasets import load_dataset


@dataclasses.dataclass(frozen=True)
class OpenBookQAChoice:
    label: str
    text: str


@dataclasses.dataclass(frozen=True)
class OpenBookQASample:
    idx: int
    qid: str
    question_stem: str
    choices: list[OpenBookQAChoice]
    answer_key: str | None


def load_openbookqa_split(split: str, *, config: str = "main") -> list[OpenBookQASample]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {split!r}")

    ds = load_dataset("openbookqa", config, split=split)
    out: list[OpenBookQASample] = []
    for i, row in enumerate(ds):
        qid = str(row.get("id", "")).strip()
        question = str(row.get("question_stem", "")).strip()
        answer_key = str(row.get("answerKey", "")).strip() or None
        answer_key = answer_key.upper() if answer_key else None

        choices_raw = row.get("choices") or {}
        labels = list((choices_raw.get("label") or []))
        texts = list((choices_raw.get("text") or []))
        choices: list[OpenBookQAChoice] = []
        for lab, txt in zip(labels, texts):
            label = str(lab).strip().upper()
            text = str(txt).strip()
            if not label or not text:
                continue
            choices.append(OpenBookQAChoice(label=label, text=text))

        out.append(
            OpenBookQASample(
                idx=i,
                qid=qid,
                question_stem=question,
                choices=choices,
                answer_key=answer_key,
            )
        )
    return out

