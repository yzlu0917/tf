from __future__ import annotations

import dataclasses

from datasets import load_dataset


@dataclasses.dataclass(frozen=True)
class HellaSwagSample:
    idx: int
    ctx: str
    endings: list[str]
    label: int | None  # 0-3 for train/validation; None for test


def load_hellaswag_split(split: str) -> list[HellaSwagSample]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {split!r}")

    ds = load_dataset("hellaswag", split=split)
    out: list[HellaSwagSample] = []
    for _, row in enumerate(ds):
        idx = int(row.get("ind", 0))
        ctx = str(row.get("ctx", "")).strip()
        endings = [str(x).strip() for x in (row.get("endings") or [])]
        raw_label = str(row.get("label", "")).strip()
        label = int(raw_label) if raw_label.isdigit() else None
        out.append(HellaSwagSample(idx=idx, ctx=ctx, endings=endings, label=label))
    return out

