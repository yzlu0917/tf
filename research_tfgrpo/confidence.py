from __future__ import annotations

from dataclasses import dataclass

from .modeling import decode


@dataclass(frozen=True)
class FirstTokenConfidence:
    token_idx: int
    token_text: str
    logprob: float


@dataclass(frozen=True)
class ChoiceTokenConfidence:
    token_idx: int
    token_text: str
    choice: str
    logprob: float


def answer_span_start(gen_ids: list[int], *, end_think_token_id: int) -> int:
    try:
        return int(gen_ids.index(int(end_think_token_id)) + 1)
    except Exception:
        return 0


def first_nonempty_token_confidence(tokenizer, gen_ids: list[int], logprobs: list[float], *, start: int) -> FirstTokenConfidence | None:
    n = min(len(gen_ids), len(logprobs))
    for i in range(int(start), n):
        tok = decode(tokenizer, [gen_ids[i]], skip_special_tokens=True)
        if str(tok).strip():
            return FirstTokenConfidence(token_idx=i, token_text=str(tok), logprob=float(logprobs[i]))
    return None


def choice_token_confidence(
    tokenizer,
    gen_ids: list[int],
    logprobs: list[float],
    *,
    start: int,
    choice_labels: list[str],
) -> ChoiceTokenConfidence | None:
    labels = {str(x).strip().upper() for x in (choice_labels or []) if str(x).strip()}
    if not labels:
        return None

    n = min(len(gen_ids), len(logprobs))
    for i in range(int(start), n):
        tok = decode(tokenizer, [gen_ids[i]], skip_special_tokens=True)
        s = str(tok).strip()
        if not s:
            continue
        # Common cases: "A", "(A", "A)", "A.", etc.
        c = s[0].upper()
        if c in labels:
            return ChoiceTokenConfidence(token_idx=i, token_text=str(tok), choice=c, logprob=float(logprobs[i]))
    return None

