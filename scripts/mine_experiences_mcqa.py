from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from tqdm import tqdm
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.arc import load_arc_split
from research_tfgrpo.experience import Experience, dedup_experiences, save_experiences
from research_tfgrpo.hellaswag import load_hellaswag_split
from research_tfgrpo.memory_spec import ExperienceSpec, load_experience_spec, spec_prompt_block, validate_experience_text
from research_tfgrpo.modeling import decode, generate, load_model
from research_tfgrpo.openbookqa import load_openbookqa_split


hf_logging.set_verbosity_error()

END_THINK_TOKEN_ID = 151668  # Qwen3 </think>

_LETTER_RE = re.compile(r"\b([A-Z])\b", flags=re.IGNORECASE)
_PAREN_LETTER_RE = re.compile(r"\(([A-Z])\)", flags=re.IGNORECASE)
_INT_RE = re.compile(r"\b([1-9])\b")
def _extract_mcqa_letter(tokenizer, gen_ids: list[int], *, labels: list[str]) -> str | None:
    if not labels:
        return None
    labels_set = {str(x).strip().upper() for x in labels if str(x).strip()}
    order = [str(x).strip().upper() for x in labels if str(x).strip()]
    if not labels_set:
        return None

    if END_THINK_TOKEN_ID in gen_ids:
        ids = gen_ids[gen_ids.index(END_THINK_TOKEN_ID) + 1 :]
        text = decode(tokenizer, ids, skip_special_tokens=True)
    else:
        text = decode(tokenizer, gen_ids, skip_special_tokens=True)
    t = str(text).strip()

    for pat in (_PAREN_LETTER_RE, _LETTER_RE):
        matches = pat.findall(t)
        for m in reversed(matches):
            cand = str(m).strip().upper()
            if cand in labels_set:
                return cand

    ints = _INT_RE.findall(t)
    if ints:
        try:
            k = int(ints[-1]) - 1
        except Exception:
            k = -1
        if 0 <= k < len(order):
            return order[k]
    return None


def _clean_rule_line(text: str, *, spec: ExperienceSpec) -> str:
    t = str(text).strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    for ln in lines:
        if ln.startswith("- "):
            t = ln[2:].strip()
            break
    else:
        t = lines[0]
    t = re.sub(r"\s+", " ", t).strip()
    out = validate_experience_text(t, spec=spec, question=None)
    return out or ""


def _format_choices(labels: list[str], texts: list[str]) -> str:
    lines = ["Choices:"]
    for lab, txt in zip(labels, texts):
        lab_s = str(lab).strip().upper()
        txt_s = str(txt).strip()
        if not lab_s or not txt_s:
            continue
        lines.append(f"{lab_s}. {txt_s}")
    return "\n".join(lines).strip()


def _extract_experience(
    loaded,
    *,
    task_desc: str,
    question: str,
    pred: str,
    gt: str,
    labels: list[str],
    choice_texts: list[str],
    max_new_tokens: int,
    spec: ExperienceSpec,
) -> str:
    # Keep the prompt intentionally general (no dataset-specific heuristics), and enforce strict formatting so EQG can
    # stay simple and domain-agnostic.
    rules = spec_prompt_block(spec)
    prompt = (
        f"You are building a library of generalizable experiences for {task_desc}.\n"
        "Given a multiple-choice question, a wrong answer, and the correct answer, write ONE short guideline that would "
        "help avoid this kind of mistake in the future.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "Do NOT mention any specific entities or phrases from the question/options; be general.\n"
        "Do NOT mention answer keys or option letters (A/B/C/D).\n"
        "Do NOT mention the user, the prompt, constraints, or examples.\n"
        "Output exactly ONE line starting with '- ' followed by the guideline sentence.\n\n"
        f"Question:\n{question}\n\n"
        f"{_format_choices(labels, choice_texts)}\n\n"
        f"Model's wrong answer: {pred}\n"
        f"Correct answer: {gt}\n\n"
        "Guideline:"
    )
    messages = [{"role": "system", "content": "You write concise guidelines."}, {"role": "user", "content": prompt}]
    gen_ids = generate(loaded, messages=messages, max_new_tokens=max_new_tokens, do_sample=False, enable_thinking=False)
    return _clean_rule_line(decode(loaded.tokenizer, gen_ids, skip_special_tokens=True), spec=spec)


def _refine_experience(loaded, *, task_desc: str, raw: str, max_new_tokens: int, spec: ExperienceSpec) -> str:
    raw = str(raw).strip()
    if not raw:
        return ""
    rules = spec_prompt_block(spec)
    prompt = (
        f"Rewrite the following text into a clean, general guideline for {task_desc}.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "Do NOT mention any specific entities or phrases from the original text; use generic terms.\n"
        "Do NOT mention answer keys or option letters (A/B/C/D).\n"
        "Do NOT mention the user, the prompt, constraints, or examples.\n"
        "Output ONLY the cleaned sentence.\n\n"
        f"Text to rewrite:\n{raw}\n\n"
        "Cleaned guideline:"
    )
    messages = [{"role": "system", "content": "You rewrite text to follow strict formatting."}, {"role": "user", "content": prompt}]
    gen_ids = generate(loaded, messages=messages, max_new_tokens=max_new_tokens, do_sample=False, enable_thinking=False)
    return _clean_rule_line(decode(loaded.tokenizer, gen_ids, skip_special_tokens=True), spec=spec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=["arc", "openbookqa", "hellaswag"])
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=400)
    parser.add_argument("--max_errors", type=int, default=120)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--experience_max_new_tokens", type=int, default=96)
    parser.add_argument("--refine", action="store_true", default=False)
    parser.add_argument("--refine_max_new_tokens", type=int, default=96)
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")
    parser.add_argument("--dedup_threshold", type=float, default=0.92)
    parser.add_argument("--task_desc", type=str, default=None)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))

    loaded = load_model(str(args.model_path))
    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    dataset_name = str(args.dataset)
    split = str(args.split)
    cfg = str(args.dataset_config) if args.dataset_config else None

    if args.task_desc:
        task_desc = str(args.task_desc)
    else:
        task_desc = {
            "arc": "science multiple-choice question answering",
            "openbookqa": "science multiple-choice question answering",
            "hellaswag": "commonsense multiple-choice question answering",
        }[dataset_name]

    samples = []
    if dataset_name == "arc":
        config = cfg or "ARC-Challenge"
        for s in load_arc_split(split, config=config):
            if not s.answer_key or not s.choices:
                continue
            labels = [c.label for c in s.choices]
            if s.answer_key.upper() not in {str(x).strip().upper() for x in labels}:
                continue
            samples.append(
                {
                    "idx": int(s.idx),
                    "question": str(s.question).strip(),
                    "labels": [str(c.label).strip().upper() for c in s.choices],
                    "choices": [str(c.text).strip() for c in s.choices],
                    "gt": str(s.answer_key).strip().upper(),
                }
            )
    elif dataset_name == "openbookqa":
        config = cfg or "main"
        for s in load_openbookqa_split(split, config=config):
            if not s.answer_key or not s.choices:
                continue
            labels = [c.label for c in s.choices]
            if s.answer_key.upper() not in {str(x).strip().upper() for x in labels}:
                continue
            samples.append(
                {
                    "idx": int(s.idx),
                    "question": str(s.question_stem).strip(),
                    "labels": [str(c.label).strip().upper() for c in s.choices],
                    "choices": [str(c.text).strip() for c in s.choices],
                    "gt": str(s.answer_key).strip().upper(),
                }
            )
    else:
        for s in load_hellaswag_split(split):
            if s.label is None or not s.ctx or not isinstance(s.endings, list) or len(s.endings) < 4:
                continue
            labels = ["A", "B", "C", "D"]
            gt = labels[int(s.label)]
            samples.append(
                {
                    "idx": int(s.idx),
                    "question": str(s.ctx).strip(),
                    "labels": labels,
                    "choices": [str(x).strip() for x in list(s.endings)[:4]],
                    "gt": gt,
                }
            )

    random.shuffle(samples)
    samples = samples[: int(args.max_samples)]

    experiences: list[Experience] = []
    wrong = 0
    for row in tqdm(samples, desc=f"mine[{dataset_name}]", total=len(samples)):
        q = str(row["question"]).strip()
        labels = list(row["labels"])
        choices = list(row["choices"])
        gt = str(row["gt"]).strip().upper()
        if not q or not labels or not choices or not gt:
            continue

        q_text = q + "\n\n" + _format_choices(labels, choices)
        messages = [
            {"role": "system", "content": "Answer the multiple-choice question. Output only the final option letter."},
            {"role": "user", "content": q_text},
        ]
        gen_ids = generate(
            loaded,
            messages=messages,
            max_new_tokens=int(args.max_new_tokens),
            do_sample=False,
            enable_thinking=False,
        )
        pred = _extract_mcqa_letter(loaded.tokenizer, gen_ids, labels=labels)
        if not pred or pred == gt:
            continue

        wrong += 1
        exp = _extract_experience(
            loaded,
            task_desc=task_desc,
            question=q,
            pred=str(pred).upper(),
            gt=str(gt).upper(),
            labels=labels,
            choice_texts=choices,
            max_new_tokens=int(args.experience_max_new_tokens),
            spec=spec,
        )
        if exp and args.refine:
            exp = _refine_experience(
                loaded,
                task_desc=task_desc,
                raw=exp,
                max_new_tokens=int(args.refine_max_new_tokens),
                spec=spec,
            )
        if exp:
            experiences.append(
                Experience(
                    text=exp,
                    source={"dataset": dataset_name, "split": split, "idx": int(row["idx"]), "pred": pred, "gt": gt},
                    kind="rule",
                )
            )

        if wrong >= int(args.max_errors):
            break

    experiences = dedup_experiences(experiences, similarity_threshold=float(args.dedup_threshold))
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(json.dumps({"dataset": dataset_name, "split": split, "experiences": len(experiences), "wrong_seen": wrong}, indent=2))


if __name__ == "__main__":
    main()
