from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split  # noqa: E402
from research_tfgrpo.experience import Experience, dedup_experiences, save_experiences  # noqa: E402
from research_tfgrpo.memory_spec import ExperienceSpec, load_experience_spec, spec_prompt_block, validate_experience_text  # noqa: E402
from research_tfgrpo.modeling import decode, generate, load_model  # noqa: E402
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config  # noqa: E402
from research_tfgrpo.triggers import extract_triggers  # noqa: E402


hf_logging.set_verbosity_error()

import re


_KW_PREFIX = re.compile(r"^\\[[A-Za-z]+(?:,\\s*[A-Za-z]+){1,3}\\]\\s+")


def _load_rows(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"missing rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("asdiv_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _infer_op_trigger(solution_type: str | None) -> str | None:
    st = str(solution_type or "").strip().lower()
    if not st:
        return None
    if "add" in st:
        return "add"
    if "sub" in st:
        return "sub"
    if "mul" in st:
        return "mul"
    if "div" in st:
        return "div"
    return None


def _extract_rule_line(text: str) -> str:
    t = str(text).strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    ln = lines[0]
    if ln.startswith("- "):
        ln = ln[2:].strip()
    ln = _KW_PREFIX.sub("", ln).strip()
    return ln


def _refine_rule(loaded, *, raw: str, spec: ExperienceSpec, question: str | None, max_new_tokens: int = 96) -> str:
    raw = raw.strip()
    if not raw:
        return ""

    rules = spec_prompt_block(spec)
    prompt = (
        "Rewrite the following rule into a clean, general guideline for solving math word problems.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "- Make it generalizable; avoid copying specific entities from the original.\n"
        "- Do NOT mention the user, prompts, constraints, examples, attempts, or scores.\n"
        "Output ONLY the cleaned sentence.\n\n"
        f"Rule to rewrite:\n{raw}\n\n"
        "Cleaned rule:"
    )
    messages = [
        {"role": "system", "content": "You rewrite text to follow strict formatting."},
        {"role": "user", "content": prompt},
    ]
    gen_ids = generate(loaded, messages=messages, max_new_tokens=max_new_tokens, do_sample=False, enable_thinking=False)
    line = _extract_rule_line(decode(loaded.tokenizer, gen_ids, skip_special_tokens=True))
    return validate_experience_text(line, spec=spec, question=question) or ""


def _refine_rule_remote(curator: RemoteChatLLM, *, raw: str, spec: ExperienceSpec, question: str | None, max_tokens: int = 96) -> str:
    raw = raw.strip()
    if not raw:
        return ""

    rules = spec_prompt_block(spec)
    prompt = (
        "Rewrite the following rule into a clean, general guideline for solving math word problems.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "- Make it generalizable; avoid copying specific entities from the original.\n"
        "- Do NOT mention the user, prompts, constraints, examples, attempts, or scores.\n"
        "Output ONLY the cleaned sentence.\n\n"
        f"Rule to rewrite:\n{raw}\n\n"
        "Cleaned rule:"
    )
    messages = [
        {"role": "system", "content": "You rewrite text to follow strict formatting."},
        {"role": "user", "content": prompt},
    ]
    text = curator.chat(messages=messages, max_tokens=int(max_tokens), temperature=0.0, top_p=1.0)
    line = _extract_rule_line(text)
    return validate_experience_text(line, spec=spec, question=question) or ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "test"])
    parser.add_argument("--baseline_json", type=str, required=True, help="Baseline eval artifact JSON (fit split).")
    parser.add_argument("--max_rules", type=int, default=0, help="If >0, mine at most this many rules from failures.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for generation determinism (not for dataset shuffling).")
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1", help="Name of spec in --experience_spec_config.")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")
    parser.add_argument(
        "--attach_triggers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, attach regex-inferred triggers to mined rules (legacy; default: off).",
    )
    parser.add_argument("--curator_profile", type=str, default=None, help="Optional remote curator profile name in config.yaml.")
    parser.add_argument("--curator_config", type=str, default="config.yaml")
    parser.add_argument("--curator_max_tokens", type=int, default=96)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    import random
    import numpy as np
    import torch

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    base_rows = _load_rows(Path(args.baseline_json))
    id_key = _detect_id_key(base_rows)
    failures = [r for r in base_rows if not bool(r.get("ok"))]
    if int(args.max_rules) and int(args.max_rules) > 0:
        failures = failures[: int(args.max_rules)]

    ds = {int(s.idx): s for s in load_asdiv_split(str(args.split))}
    missing = [int(r[id_key]) for r in failures if int(r[id_key]) not in ds]
    if missing:
        raise SystemExit(f"missing {len(missing)} asdiv idx in dataset split={args.split}: {missing[:5]}")

    loaded = load_model(args.model_path)
    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    curator = None
    if args.curator_profile:
        curator_cfg = load_remote_llm_config(args.curator_config, profile=str(args.curator_profile))
        curator = RemoteChatLLM(curator_cfg)

    experiences: list[Experience] = []
    for r in failures:
        idx = int(r[id_key])
        s = ds[idx]
        q = str(s.question).strip()
        if not q:
            continue

        prompt = (
            "You are curating a training-free experience library for solving math word problems.\n"
            "Given a problem and its gold solution metadata, write ONE concise, generalizable rule that helps solve similar problems.\n"
            "Constraints (follow strictly):\n"
            f"{spec_prompt_block(spec)}\n"
            "- Make it generalizable; avoid copying question-specific entities.\n"
            "Output exactly ONE line.\n\n"
            f"Problem:\n{q}\n\n"
            f"Gold solution type: {s.solution_type or '(unknown)'}\n"
            f"Gold formula: {s.formula or '(unknown)'}\n\n"
            "Rule:"
        )
        messages = [
            {"role": "system", "content": "You write concise rules with strict formatting."},
            {"role": "user", "content": prompt},
        ]
        gen_ids = generate(loaded, messages=messages, max_new_tokens=96, do_sample=False, enable_thinking=False)
        raw = _extract_rule_line(decode(loaded.tokenizer, gen_ids, skip_special_tokens=True))
        if curator is None:
            rule = _refine_rule(loaded, raw=raw, spec=spec, question=q, max_new_tokens=96)
        else:
            rule = _refine_rule_remote(curator, raw=raw, spec=spec, question=q, max_tokens=int(args.curator_max_tokens))
        if not rule:
            continue

        schema = {"then": rule}
        trig_list: list[str] = []
        if bool(args.attach_triggers):
            trigs = set(extract_triggers(q))
            op = _infer_op_trigger(s.solution_type)
            if op:
                trigs.add(op)
            trig_list = sorted(trigs)
            if trig_list:
                schema["if_triggers"] = list(trig_list)

        experiences.append(
            Experience(
                text=rule,
                source={"dataset": "asdiv", "split": str(args.split), "asdiv_idx": int(s.idx), "baseline_json": str(args.baseline_json)},
                kind="rule",
                schema=schema,
                triggers=(trig_list or None),
            )
        )

    experiences = dedup_experiences(experiences, similarity_threshold=0.92)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(json.dumps({"baseline_json": str(args.baseline_json), "failures": len(failures), "kept": len(experiences)}, indent=2))


if __name__ == "__main__":
    main()
