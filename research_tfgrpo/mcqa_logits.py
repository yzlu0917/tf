from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from research_tfgrpo.modeling import LoadedModel, apply_chat_template


@dataclass(frozen=True)
class MCQALogits:
    pred: str
    choice_logprobs: dict[str, float]
    choice_probs: dict[str, float]
    conf_maxprob: float
    conf_margin: float
    conf_entropy: float


def _single_token_id(tokenizer, text: str) -> int | None:
    ids = tokenizer.encode(str(text), add_special_tokens=False)
    if len(ids) != 1:
        return None
    return int(ids[0])


def choice_token_variants(tokenizer, label: str) -> list[int]:
    """Token variants for a choice label (e.g., A/B/C/D).

    We include:
      - 'A' and ' A'
      - 'a' and ' a'
    if they are single-token encodings for the current tokenizer.
    """
    lab = str(label).strip()
    if not lab:
        return []

    out: list[int] = []
    for s in (lab, " " + lab, lab.lower(), " " + lab.lower()):
        tid = _single_token_id(tokenizer, s)
        if tid is not None:
            out.append(tid)
    return sorted(set(out))


def score_choice_logprobs(
    loaded: LoadedModel,
    *,
    messages: list[dict[str, str]],
    choice_labels: list[str],
    enable_thinking: bool | None = None,
) -> MCQALogits:
    """Score MCQA choices by next-token distribution (no generation).

    Returns:
      - pred: argmax label
      - choice_logprobs: log P(label) where P(label) sums over token variants
      - choice_probs: softmax over labels (for confidence metrics)
    """
    if not choice_labels:
        raise ValueError("empty choice_labels")

    label_to_variants: dict[str, list[int]] = {}
    token_ids: list[int] = []
    for lab in choice_labels:
        key = str(lab).strip().upper()
        vars_ = choice_token_variants(loaded.tokenizer, key)
        if not vars_:
            raise ValueError(f"no single-token variants for label={key!r}")
        label_to_variants[key] = vars_
        token_ids.extend(vars_)
    token_ids = sorted(set(int(t) for t in token_ids))

    inputs = apply_chat_template(loaded.tokenizer, messages, enable_thinking=enable_thinking)
    input_ids = inputs["input_ids"].to("cuda")
    attention_mask = inputs["attention_mask"].to("cuda")

    with torch.no_grad():
        out = loaded.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[0, -1, :]  # next-token logits
    lp = torch.log_softmax(logits, dim=-1)

    # Aggregate per-label probability mass over token variants.
    choice_logprobs: dict[str, float] = {}
    for lab, vars_ in label_to_variants.items():
        v = torch.tensor([lp[int(t)].item() for t in vars_], dtype=torch.float64)
        choice_logprobs[lab] = float(torch.logsumexp(v, dim=0).item())

    # Convert to a normalized distribution over labels (not tokens).
    labs = list(choice_logprobs.keys())
    scores = np.array([choice_logprobs[l] for l in labs], dtype=np.float64)
    m = float(np.max(scores))
    ps = np.exp(scores - m)
    ps = ps / float(np.sum(ps))
    choice_probs = {l: float(p) for l, p in zip(labs, ps)}

    # Confidence metrics.
    top = sorted(((choice_logprobs[l], l) for l in labs), reverse=True)
    pred = top[0][1]
    top1 = float(top[0][0])
    top2 = float(top[1][0]) if len(top) > 1 else float("-inf")
    conf_margin = float(top1 - top2) if math.isfinite(top2) else float("inf")
    conf_maxprob = float(max(choice_probs.values()))
    conf_entropy = float(-sum(p * math.log(max(p, 1e-12)) for p in choice_probs.values()))

    return MCQALogits(
        pred=pred,
        choice_logprobs=choice_logprobs,
        choice_probs=choice_probs,
        conf_maxprob=conf_maxprob,
        conf_margin=conf_margin,
        conf_entropy=conf_entropy,
    )

