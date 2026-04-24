from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, dedup_experiences, save_experiences
from research_tfgrpo.memory_spec import ExperienceSpec, load_experience_spec, spec_prompt_block, validate_experience_text
from research_tfgrpo.modeling import decode, generate, load_model


hf_logging.set_verbosity_error()


def _extract_bullets(text: str, *, spec: ExperienceSpec) -> list[str]:
    t = str(text)
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    out: list[str] = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s.startswith("- "):
            continue
        s = s[2:].strip()
        s = re.sub(r"\s+", " ", s).strip()
        cleaned = validate_experience_text(s, spec=spec, question=None)
        if cleaned:
            out.append(cleaned)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--task", type=str, default="mcqa", choices=["mcqa", "general"])
    parser.add_argument("--num", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=4, help="Number of independent generations to aggregate.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--do_sample", action="store_true", default=False)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")
    parser.add_argument("--dedup_threshold", type=float, default=0.92)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    loaded = load_model(str(args.model_path))
    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    if str(args.task) == "mcqa":
        task_desc = (
            "answering multiple-choice questions by selecting the single best option from several choices "
            "based on the question and context"
        )
    else:
        task_desc = "solving reasoning problems"

    example_block = ""
    if str(args.task) == "mcqa":
        example_block = (
            "\nExamples:\n"
            "- Compare all choices and eliminate options that contradict the question or context.\n"
            "- Check for negation words (such as 'not' or 'except') before selecting an option.\n"
            "- Prefer the choice that best matches the main action or causal sequence described.\n"
        )

    rules = spec_prompt_block(spec)
    prompt = (
        f"Write {int(args.num)} generalizable experiences (guidelines) for {task_desc}.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "- Do NOT mention specific entities, datasets, or answer keys/option letters.\n"
        "- Output exactly one experience per line, each starting with '- '.\n"
        "- Do NOT include any extra text before/after the list.\n"
        + example_block
    )
    rounds = max(1, int(args.rounds))
    all_bullets: list[str] = []
    for r in range(rounds):
        seed = int(args.seed) + r
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        messages = [{"role": "system", "content": "You write concise guidelines."}, {"role": "user", "content": prompt}]
        gen_ids = generate(
            loaded,
            messages=messages,
            max_new_tokens=int(args.max_new_tokens),
            do_sample=bool(args.do_sample),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            enable_thinking=False,
        )
        text = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True)
        all_bullets.extend(_extract_bullets(text, spec=spec))

    experiences = [
        Experience(
            text=b,
            source={"task": str(args.task), "seed": int(args.seed) + int(i // max(1, int(args.num)))},
            kind="rule",
        )
        for i, b in enumerate(all_bullets)
    ]
    experiences = dedup_experiences(experiences, similarity_threshold=float(args.dedup_threshold))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(json.dumps({"task": str(args.task), "raw_lines": len(all_bullets), "kept": len(experiences)}, indent=2))


if __name__ == "__main__":
    main()
