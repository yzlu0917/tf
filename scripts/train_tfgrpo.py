from __future__ import annotations

import argparse
import math
import random
import re
import sys
from pathlib import Path

import json

import numpy as np
import torch
from tqdm import tqdm
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.eqg import EQGConfig
from research_tfgrpo.experience import Experience, dedup_experiences, save_experiences
from research_tfgrpo.experience_ops import apply_revision_ops, ensure_experience_ids, format_experiences_with_ids
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.memory_spec import ExperienceSpec, extract_numbers, load_experience_spec, spec_prompt_block, validate_experience_text
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config
from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.gsm8k import extract_last_int, load_gsm8k_split
from research_tfgrpo.modeling import (
    DigitsOnlyAfterThinkProcessor,
    ForceCloseThinkProcessor,
    decode,
    digits_only_allowed_token_ids,
    generate,
    load_model,
)
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.soft_prior import TokenLogOddsPrior, save_logit_bias
from research_tfgrpo.svamp import load_svamp_split
from research_tfgrpo.triggers import extract_triggers


hf_logging.set_verbosity_error()

END_THINK_TOKEN_ID = 151668  # Qwen3 </think>
STOP_AFTER_TOKENS = 32
_KW_PREFIX = re.compile(r"^\[[A-Za-z]+(?:,\s*[A-Za-z]+){1,3}\]\s+")


def extract_answer_from_gen(tokenizer, gen_ids: list[int]) -> int | None:
    if END_THINK_TOKEN_ID in gen_ids:
        ids = gen_ids[gen_ids.index(END_THINK_TOKEN_ID) + 1 :]
        text = decode(tokenizer, ids, skip_special_tokens=True)
    else:
        text = decode(tokenizer, gen_ids, skip_special_tokens=True)
    return extract_last_int(text)


def build_solver_messages(question: str, experiences: list[Experience], *, max_exps: int = 32) -> list[dict[str, str]]:
    active = [e for e in experiences if not bool((e.meta or {}).get("disabled"))]
    exps = active[-max_exps:] if max_exps > 0 else []
    if exps:
        exp_block = "\n".join(f"- {e.text}" for e in exps)
        system = (
            "You solve math word problems. Use the following learned experiences as guidelines.\n"
            f"{exp_block}\n\n"
            "Think concisely inside <think>...</think> (1-2 sentences). ALWAYS include the closing tag </think>. "
            "Then output ONLY the final integer answer."
        )
    else:
        system = (
            "Solve the math word problem. Think concisely inside <think>...</think> (1-2 sentences). "
            "ALWAYS include the closing tag </think>. Then output ONLY the final integer answer."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def extract_experience_raw(
    loaded,
    *,
    question: str,
    winner_text: str,
    loser_text: str,
    winner_reward: float,
    loser_reward: float,
    existing: list[Experience],
    max_new_tokens: int,
    spec: ExperienceSpec,
) -> str:
    existing_block = "\n".join(f"- {e.text}" for e in existing[-8:]) if existing else "(none)"
    winner_text = winner_text[-1200:]
    loser_text = loser_text[-1200:]
    rules = spec_prompt_block(spec)
    prompt = (
        "You are training an LLM agent via Training-Free GRPO.\n"
        "Given a math question and two attempts (one higher-scoring, one lower-scoring), write ONE concise, "
        "generalizable experience that would improve the score next time.\n"
        "Constraints (follow strictly):\n"
        "- Do NOT copy question-specific numbers/entities; keep it reusable.\n"
        f"{rules}\n"
        "- Output exactly ONE line starting with '- ' followed by the experience.\n"
        "Example:\n"
        "- Add all item costs first, then apply the tax to the total.\n\n"
        f"Existing experiences (recent):\n{existing_block}\n\n"
        f"Question:\n{question}\n\n"
        f"Higher-scoring attempt (score={winner_reward:.4f}):\n{winner_text}\n\n"
        f"Lower-scoring attempt (score={loser_reward:.4f}):\n{loser_text}\n\n"
        "Experience:"
    )
    messages = [
        {"role": "system", "content": "You are a helpful research assistant."},
        {"role": "user", "content": prompt},
    ]
    gen_ids = generate(
        loaded,
        messages=messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        enable_thinking=False,
    )
    text = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    candidate = ""
    for ln in lines:
        if ln.startswith("- "):
            candidate = ln[2:].strip()
            break
    if not candidate:
        candidate = lines[0]
    candidate = _KW_PREFIX.sub("", candidate).strip()
    if not candidate:
        return ""
    if "<think>" in candidate or "</think>" in candidate:
        return ""
    if len(candidate) > 400:
        return ""
    return candidate


def refine_experience(loaded, *, raw: str, spec: ExperienceSpec, max_new_tokens: int = 96) -> str:
    raw = raw.strip()
    if not raw:
        return ""

    rules = spec_prompt_block(spec)
    prompt = (
        "Rewrite the following experience into a clean, general guideline for solving math word problems.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "- Make it generalizable; avoid copying specific entities from the original.\n"
        "- Do NOT mention the user, prompts, constraints, examples, attempts, or scores.\n"
        "Output ONLY the cleaned sentence.\n\n"
        f"Experience to rewrite:\n{raw}\n\n"
        "Cleaned experience:"
    )
    messages = [
        {"role": "system", "content": "You rewrite text to follow strict formatting."},
        {"role": "user", "content": prompt},
    ]
    gen_ids = generate(
        loaded,
        messages=messages,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        enable_thinking=False,
    )
    text = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True).strip()
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not line:
        return ""
    if line.startswith("- "):
        line = line[2:].strip()
    line = _KW_PREFIX.sub("", line).strip()
    if not line:
        return ""
    if len(line) > 400:
        return ""
    if line[-1] not in ".!?":
        line = line + "."
    return line


def refine_experience_remote(curator: RemoteChatLLM, *, raw: str, spec: ExperienceSpec, max_tokens: int = 96) -> str:
    raw = raw.strip()
    if not raw:
        return ""

    rules = spec_prompt_block(spec)
    prompt = (
        "Rewrite the following experience into a clean, general guideline for solving math word problems.\n"
        "Constraints (follow strictly):\n"
        f"{rules}\n"
        "- Make it generalizable; avoid copying specific entities from the original.\n"
        "- Do NOT mention the user, prompts, constraints, examples, attempts, or scores.\n"
        "Output ONLY the cleaned sentence.\n\n"
        f"Experience to rewrite:\n{raw}\n\n"
        "Cleaned experience:"
    )
    messages = [
        {"role": "system", "content": "You rewrite text to follow strict formatting."},
        {"role": "user", "content": prompt},
    ]
    text = curator.chat(messages=messages, max_tokens=int(max_tokens), temperature=0.0, top_p=1.0).strip()
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not line:
        return ""
    if line.startswith("- "):
        line = line[2:].strip()
    line = _KW_PREFIX.sub("", line).strip()
    if not line:
        return ""
    if len(line) > 400:
        return ""
    if line[-1] not in ".!?":
        line = line + "."
    return line


def _paper_rollouts_block(loaded, rollouts: list[dict], *, gt: int) -> str:
    lines: list[str] = []
    for i, r in enumerate(rollouts, start=1):
        out = decode(loaded.tokenizer, r["gen_ids"], skip_special_tokens=True).strip()
        out = out[-1200:]
        pred = r.get("pred")
        reward = r.get("reward")
        ok = bool(pred == gt)
        lines.append(
            "\n".join(
                [
                    f"Attempt {i}:",
                    f"- evaluation: {'correct' if ok else 'wrong'}",
                    f"- reward: {float(reward):.6f}" if reward is not None else "- reward: null",
                    f"- extracted_answer: {pred}",
                    f"- model_output: {out}",
                ]
            )
        )
    return "\n\n".join(lines).strip()


def _paper_group_ops_prompt(
    *,
    problem: str,
    trajectories: str,
    groundtruth: str,
    experiences: str,
    max_ops: int,
    spec: ExperienceSpec,
) -> str:
    rules = spec_prompt_block(spec)
    return (
        "You are updating an experience library E for solving reasoning tasks (training-free; no parameter updates).\n"
        "Given a problem, multiple attempts with their evaluations, and current experiences (with IDs), propose updates.\n\n"
        "Update options (return a JSON list of objects):\n"
        '- {"option":"add","experience":"...","when":[...],"when_not":[...],"tags":[...]}  # fields are optional\n'
        '- {"option":"modify","modified_from":"E17","experience":"...","when":[...],"when_not":[...],"tags":[...]}  # optional\n'
        '- {"option":"delete","delete_id":"E17"}\n\n'
        "Experience writing rules (strict):\n"
        f"1) At most {int(max_ops)} operations.\n"
        "2) Each experience must satisfy:\n"
        f"{rules}\n"
        "3) Focus on general decision points, not question-specific calculations.\n"
        "4) If you include `when` / `when_not`, use short, generalizable cues about problem structure (1-3 items).\n\n"
        "Return ONLY the JSON list (no Markdown, no extra text).\n\n"
        f"<problem>{problem}</problem>\n"
        f"<trajectories>{trajectories}</trajectories>\n"
        f"<groundtruth>{groundtruth}</groundtruth>\n"
        f"<experience>{experiences}</experience>\n"
    )


def _paper_optimize_ops_prompt(*, experiences: str, suggested_updates: str, max_ops: int, spec: ExperienceSpec) -> str:
    rules = spec_prompt_block(spec)
    return (
        "You are maintaining a concise, non-redundant experience library E for solving reasoning tasks.\n"
        "Given current experiences (with IDs) and suggested updates, propose a FINAL revision plan.\n\n"
        "Update options (return a JSON list of objects):\n"
        '- {"option":"modify","modified_from":"E17","experience":"...","when":[...],"when_not":[...],"tags":[...]}  # optional\n'
        '- {"option":"merge","merged_from":["E1","E2"],"experience":"...","when":[...],"when_not":[...],"tags":[...]}  # optional\n'
        '- {"option":"delete","delete_id":"E17"}\n'
        '- {"option":"add","experience":"...","when":[...],"when_not":[...],"tags":[...]}  # optional\n\n'
        "Rules (strict):\n"
        f"1) At most {int(max_ops)} operations.\n"
        "2) Each final experience must satisfy:\n"
        f"{rules}\n"
        "3) Avoid duplicates and near-duplicates; merge similar ones.\n"
        "4) If you include `when` / `when_not`, use short, generalizable cues about problem structure (1-3 items).\n"
        "Return ONLY the JSON list (no Markdown, no extra text).\n\n"
        f"<experience>{experiences}</experience>\n"
        f"<suggested_updates>{suggested_updates}</suggested_updates>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--curator_profile",
        type=str,
        default=None,
        help="Optional remote curator profile name in config.yaml (used for paper-style ops and rewriting).",
    )
    parser.add_argument("--curator_config", type=str, default="config.yaml", help="YAML config path for --curator_profile.")
    parser.add_argument("--curator_temperature", type=float, default=0.0)
    parser.add_argument("--curator_top_p", type=float, default=1.0)
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "svamp", "asdiv", "multiarith"])
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split (default: gsm8k/train, svamp/train, multiarith/train, asdiv/validation).",
    )
    parser.add_argument("--train_size", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--max_think_tokens",
        type=int,
        default=0,
        help="If >0, bias the model to emit </think> after this many tokens since <think>. Helps avoid runaway generations.",
    )
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument(
        "--digits_only_after_think",
        action="store_true",
        default=False,
        help="If set, restrict tokens after </think> to digits/whitespace to improve parseability.",
    )
    parser.add_argument("--experience_max_new_tokens", type=int, default=96)
    parser.add_argument(
        "--stop_after_tokens",
        type=int,
        default=STOP_AFTER_TOKENS,
        help="Stop generation after emitting </think> plus this many tokens (smaller is faster).",
    )
    parser.add_argument("--reward_mode", type=str, default="exact", choices=["exact", "inv_abs", "self_consistency"])
    parser.add_argument("--experience_dedup_threshold", type=float, default=0.92)
    parser.add_argument("--refine_experiences", action="store_true", default=False)
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1", help="Name of spec in --experience_spec_config.")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")
    parser.add_argument(
        "--attach_triggers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, attach regex-inferred triggers to new experiences (legacy; not schema-first).",
    )
    parser.add_argument(
        "--experience_update_mode",
        type=str,
        default="pairwise_v1",
        choices=["pairwise_v1", "paper_ops_v1"],
        help="How to evolve the experience library: simple winner/loser extraction vs paper-style JSON ops.",
    )
    parser.add_argument("--paper_max_ops", type=int, default=3, help="Max ops per update step in --experience_update_mode=paper_ops_v1.")
    parser.add_argument("--paper_max_words", type=int, default=32, help="Max words per experience in paper-style ops.")
    parser.add_argument(
        "--paper_apply_eqg",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, apply an optional EQG filter when applying paper-style ops (off by default to avoid hard-coded gates).",
    )
    parser.add_argument(
        "--paper_eqg_digits_mode",
        type=str,
        default="keep",
        choices=["drop", "keep", "mask"],
        help="EQG digits_mode for paper-style ops (only used when --paper_apply_eqg).",
    )
    parser.add_argument(
        "--paper_eqg_currency_mode",
        type=str,
        default="keep",
        choices=["drop", "keep", "strip"],
        help="EQG currency_mode for paper-style ops (only used when --paper_apply_eqg).",
    )
    parser.add_argument(
        "--paper_context_max_exps",
        type=int,
        default=64,
        help="Max experiences (active, most recent) to include in paper-style update prompts.",
    )
    parser.add_argument(
        "--paper_optimize",
        action="store_true",
        default=False,
        help="If set, run a second 'optimization step' prompt to merge/modify/delete based on suggested updates.",
    )
    parser.add_argument("--paper_update_max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--paper_refine_ops",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If set, rewrite op experiences into clean actionable rules (recommended for small models).",
    )
    parser.add_argument("--paper_refine_max_new_tokens", type=int, default=96)
    parser.add_argument(
        "--paper_fallback_pairwise",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If paper-style ops fail to produce a valid update, fall back to the pairwise extractor for this step.",
    )
    parser.add_argument("--extraction_log_jsonl", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="artifacts/tfgrpo_gsm8k")
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    loaded = load_model(args.model_path)
    curator: RemoteChatLLM | None = None
    if args.curator_profile:
        curator_cfg = load_remote_llm_config(args.curator_config, profile=str(args.curator_profile))
        curator = RemoteChatLLM(curator_cfg)

    digits_allowed: list[int] | None = None
    if args.digits_only_after_think:
        digits_allowed = digits_only_allowed_token_ids(loaded.tokenizer)

    dataset = str(args.dataset)
    split = str(args.split) if args.split else ("validation" if dataset == "asdiv" else "train")
    if dataset == "gsm8k":
        raw = load_gsm8k_split(split)
    elif dataset == "svamp":
        raw = load_svamp_split(split)
    elif dataset == "asdiv":
        raw = load_asdiv_split(split)
    else:
        raw = load_multiarith_split(split)

    train = [s for s in raw if getattr(s, "answer_int", None) is not None and getattr(s, "question", "").strip()]
    random.shuffle(train)
    train = train[: args.train_size]

    id_key = {
        "gsm8k": "gsm8k_idx",
        "svamp": "svamp_idx",
        "asdiv": "asdiv_idx",
        "multiarith": "multiarith_idx",
    }[dataset]

    prior = TokenLogOddsPrior.zeros(vocab_size=loaded.model.config.vocab_size)
    experiences: list[Experience] = []
    num_groups_with_mix = 0
    num_exp_attempted = 0
    num_exp_added = 0
    paper_ops_stats: dict[str, int] = {
        "group_calls": 0,
        "opt_calls": 0,
        "fallback_pairwise": 0,
        "add": 0,
        "modify": 0,
        "delete": 0,
        "merge": 0,
        "drop_invalid": 0,
        "unknown": 0,
        "miss": 0,
    }
    log_path = Path(args.extraction_log_jsonl) if args.extraction_log_jsonl else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_snapshot() -> None:
        save_experiences(out_dir / "experiences.json", experiences)
        bias = prior.to_logit_bias()
        save_logit_bias(out_dir / "logit_bias.npy", bias)

    def _compute_rewards(rollouts: list[dict], *, gt: int) -> None:
        if args.reward_mode == "exact":
            for r in rollouts:
                r["reward"] = 1.0 if r["pred"] == gt else 0.0
            return
        if args.reward_mode == "inv_abs":
            for r in rollouts:
                pred = r["pred"]
                if pred is None:
                    r["reward"] = 0.0
                else:
                    r["reward"] = 1.0 / (abs(int(pred) - int(gt)) + 1.0)
            return
        if args.reward_mode == "self_consistency":
            preds = [r["pred"] for r in rollouts if r["pred"] is not None]
            if not preds:
                for r in rollouts:
                    r["reward"] = 0.0
                return
            counts: dict[int, int] = {}
            for p in preds:
                counts[int(p)] = counts.get(int(p), 0) + 1
            majority = max(counts.items(), key=lambda x: x[1])[0]
            for r in rollouts:
                r["reward"] = 1.0 if r["pred"] == majority else 0.0
            return
        raise ValueError(f"unknown reward_mode: {args.reward_mode}")

    try:
        for epoch in range(args.epochs):
            for step, sample in enumerate(tqdm(train, desc=f"epoch {epoch+1}/{args.epochs}"), start=1):
                should_save = bool(args.save_every and args.save_every > 0 and step % args.save_every == 0)
                rollouts: list[dict] = []

                if args.experience_update_mode == "paper_ops_v1":
                    experiences = ensure_experience_ids(experiences)

                messages = build_solver_messages(sample.question, experiences)
                logits_processor = None
                if args.max_think_tokens and args.max_think_tokens > 0:
                    logits_processor = [
                        ForceCloseThinkProcessor(
                            think_token_id=151667,
                            end_think_token_id=END_THINK_TOKEN_ID,
                            max_think_tokens=int(args.max_think_tokens),
                            bias=float(args.force_close_think_bias),
                        )
                    ]
                if digits_allowed is not None:
                    if logits_processor is None:
                        logits_processor = []
                    logits_processor.append(
                        DigitsOnlyAfterThinkProcessor(
                            end_think_token_id=END_THINK_TOKEN_ID, allowed_token_ids=digits_allowed
                        )
                    )
                for _ in range(args.group_size):
                    gen_ids = generate(
                        loaded,
                        messages=messages,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        logits_processor=logits_processor,
                        stop_after_token_id=END_THINK_TOKEN_ID,
                        stop_after_token_count=max(int(args.stop_after_tokens), 0),
                    )
                    pred = extract_answer_from_gen(loaded.tokenizer, gen_ids)
                    rollouts.append({"gen_ids": gen_ids, "pred": pred, "reward": 0.0})

                _compute_rewards(rollouts, gt=sample.answer_int)

                mean_reward = sum(r["reward"] for r in rollouts) / len(rollouts)
                for r in rollouts:
                    adv = r["reward"] - mean_reward
                    prior.update_counts(r["gen_ids"], reward=adv)

                rewards = [float(r["reward"]) for r in rollouts]
                max_r = max(rewards)
                min_r = min(rewards)
                if not math.isfinite(max_r) or not math.isfinite(min_r) or abs(max_r - min_r) < 1e-12:
                    if should_save:
                        _save_snapshot()
                    continue

                winners = [r for r in rollouts if float(r["reward"]) == max_r]
                losers = [r for r in rollouts if float(r["reward"]) == min_r]
                if winners and losers:
                    num_groups_with_mix += 1
                    if args.experience_update_mode == "paper_ops_v1":
                        paper_did_update = False
                        ctx_exps = format_experiences_with_ids(experiences, max_exps=int(args.paper_context_max_exps))
                        traj_block = _paper_rollouts_block(loaded, rollouts, gt=int(sample.answer_int))
                        prompt = _paper_group_ops_prompt(
                            problem=str(sample.question),
                            trajectories=traj_block,
                            groundtruth=str(sample.answer_int),
                            experiences=ctx_exps,
                            max_ops=int(args.paper_max_ops),
                            spec=exp_spec,
                        )
                        messages_ops = [
                            {"role": "system", "content": "You output strict JSON only."},
                            {"role": "user", "content": prompt},
                        ]
                        paper_ops_stats["group_calls"] += 1
                        if curator is None:
                            gen_ids = generate(
                                loaded,
                                messages=messages_ops,
                                max_new_tokens=int(args.paper_update_max_new_tokens),
                                do_sample=False,
                                enable_thinking=False,
                            )
                            group_text = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True).strip()
                        else:
                            group_text = curator.chat(
                                messages=messages_ops,
                                max_tokens=int(args.paper_update_max_new_tokens),
                                temperature=float(args.curator_temperature),
                                top_p=float(args.curator_top_p),
                            ).strip()
                        parsed = extract_json_from_text(group_text)
                        group_ops = parsed if isinstance(parsed, list) else []
                        if not all(isinstance(x, dict) for x in group_ops):
                            group_ops = []

                        final_ops = group_ops
                        opt_text = ""
                        opt_ops: list[dict] = []
                        if args.paper_optimize and group_ops:
                            opt_prompt = _paper_optimize_ops_prompt(
                                experiences=ctx_exps,
                                suggested_updates=json.dumps(group_ops, ensure_ascii=False),
                                max_ops=int(args.paper_max_ops),
                                spec=exp_spec,
                            )
                            messages_opt = [
                                {"role": "system", "content": "You output strict JSON only."},
                                {"role": "user", "content": opt_prompt},
                            ]
                            paper_ops_stats["opt_calls"] += 1
                            if curator is None:
                                gen_ids_opt = generate(
                                    loaded,
                                    messages=messages_opt,
                                    max_new_tokens=int(args.paper_update_max_new_tokens),
                                    do_sample=False,
                                    enable_thinking=False,
                                )
                                opt_text = decode(loaded.tokenizer, gen_ids_opt, skip_special_tokens=True).strip()
                            else:
                                opt_text = curator.chat(
                                    messages=messages_opt,
                                    max_tokens=int(args.paper_update_max_new_tokens),
                                    temperature=float(args.curator_temperature),
                                    top_p=float(args.curator_top_p),
                                ).strip()
                            parsed_opt = extract_json_from_text(opt_text)
                            opt_ops = parsed_opt if isinstance(parsed_opt, list) else []
                            if not all(isinstance(x, dict) for x in opt_ops):
                                opt_ops = []
                            if opt_ops:
                                final_ops = opt_ops

                        if log_path is not None:
                            with log_path.open("a", encoding="utf-8") as f:
                                f.write(
                                    json.dumps(
                                        {
                                            id_key: int(sample.idx),
                                            "dataset": dataset,
                                            "split": split,
                                            "epoch": int(epoch),
                                            "mode": "paper_ops_v1",
                                            "winner_reward": float(max_r),
                                            "loser_reward": float(min_r),
                                            "group_ops_raw": group_text,
                                            "group_ops": group_ops,
                                            "opt_ops_raw": opt_text,
                                            "opt_ops": opt_ops,
                                            "applied_ops": final_ops,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )

                        if final_ops:
                            refined_ops: list[dict] = []
                            for op in final_ops:
                                if not isinstance(op, dict):
                                    continue
                                option = str(op.get("option") or "").strip().lower()
                                if option in {"add", "modify", "merge"} and args.paper_refine_ops:
                                    raw_txt = str(op.get("experience") or "").strip()
                                    if raw_txt:
                                        pre = raw_txt
                                        if not exp_spec.allow_currency:
                                            for sym in ("$", "¥", "€", "£"):
                                                pre = pre.replace(sym, "")
                                        if not exp_spec.allow_digits:
                                            pre = re.sub(r"\d+", "<NUM>", pre)
                                        elif exp_spec.disallow_question_number_overlap:
                                            q_nums = extract_numbers(
                                                str(sample.question),
                                                min_digits=int(exp_spec.question_number_overlap_min_digits),
                                            )
                                            for n in sorted(q_nums, key=len, reverse=True):
                                                pre = pre.replace(n, "<NUM>")
                                        if curator is None:
                                            cleaned = refine_experience(
                                                loaded,
                                                raw=pre,
                                                spec=exp_spec,
                                                max_new_tokens=int(args.paper_refine_max_new_tokens),
                                            ).strip()
                                        else:
                                            cleaned = refine_experience_remote(
                                                curator,
                                                raw=pre,
                                                spec=exp_spec,
                                                max_tokens=int(args.paper_refine_max_new_tokens),
                                            ).strip()
                                        if not cleaned:
                                            continue
                                        op = dict(op)
                                        op["experience"] = cleaned
                                refined_ops.append(dict(op))

                            source = {id_key: int(sample.idx), "dataset": dataset, "split": split, "epoch": epoch, "mode": "paper_ops_v1"}
                            eqg_cfg = (
                                EQGConfig(
                                    digits_mode=str(args.paper_eqg_digits_mode),
                                    currency_mode=str(args.paper_eqg_currency_mode),
                                    meta_mode="keep",
                                    min_chars=0,
                                    max_chars=1000,
                                    max_sentence_endings=0,
                                )
                                if args.paper_apply_eqg
                                else None
                            )
                            experiences, st = apply_revision_ops(
                                experiences,
                                refined_ops,
                                source=source,
                                max_words=int(args.paper_max_words),
                                eqg=eqg_cfg,
                                spec=exp_spec,
                                question=str(sample.question),
                            )
                            for k in ("add", "modify", "delete", "merge", "drop_invalid", "unknown", "miss"):
                                paper_ops_stats[k] = paper_ops_stats.get(k, 0) + int(st.get(k, 0))
                            paper_did_update = bool(int(st.get("add", 0)) + int(st.get("modify", 0)) + int(st.get("merge", 0)) > 0)

                        if not paper_did_update and args.paper_fallback_pairwise:
                            winner_text = decode(loaded.tokenizer, winners[0]["gen_ids"], skip_special_tokens=True)
                            loser_text = decode(loaded.tokenizer, losers[0]["gen_ids"], skip_special_tokens=True)
                            num_exp_attempted += 1
                            raw_exp = extract_experience_raw(
                                loaded,
                                question=sample.question,
                                winner_text=winner_text,
                                loser_text=loser_text,
                                winner_reward=max_r,
                                loser_reward=min_r,
                                existing=experiences,
                                max_new_tokens=args.experience_max_new_tokens,
                                spec=exp_spec,
                            )
                            if args.refine_experiences:
                                if curator is None:
                                    exp_text = refine_experience(
                                        loaded, raw=raw_exp, spec=exp_spec, max_new_tokens=int(args.experience_max_new_tokens)
                                    )
                                else:
                                    exp_text = refine_experience_remote(
                                        curator, raw=raw_exp, spec=exp_spec, max_tokens=int(args.experience_max_new_tokens)
                                    )
                            else:
                                exp_text = raw_exp
                            exp_text = validate_experience_text(str(exp_text).strip(), spec=exp_spec, question=str(sample.question))
                            if exp_text:
                                trigs = sorted(extract_triggers(sample.question)) if args.attach_triggers else []
                                schema = {"if_triggers": trigs, "then": exp_text} if trigs else {"then": exp_text}
                                experiences.append(
                                    Experience(
                                        text=exp_text,
                                        source={id_key: int(sample.idx), "dataset": dataset, "split": split, "epoch": epoch, "mode": "paper_fallback_pairwise"},
                                        kind="rule",
                                        schema=schema,
                                        triggers=trigs or None,
                                    )
                                )
                                experiences = ensure_experience_ids(experiences)
                                experiences = dedup_experiences(
                                    experiences, similarity_threshold=args.experience_dedup_threshold
                                )
                                num_exp_added += 1
                            paper_ops_stats["fallback_pairwise"] += 1
                    else:
                        winner_text = decode(loaded.tokenizer, winners[0]["gen_ids"], skip_special_tokens=True)
                        loser_text = decode(loaded.tokenizer, losers[0]["gen_ids"], skip_special_tokens=True)
                        num_exp_attempted += 1
                        raw_exp = extract_experience_raw(
                            loaded,
                            question=sample.question,
                            winner_text=winner_text,
                            loser_text=loser_text,
                            winner_reward=max_r,
                            loser_reward=min_r,
                            existing=experiences,
                            max_new_tokens=args.experience_max_new_tokens,
                            spec=exp_spec,
                        )
                        if args.refine_experiences:
                            if curator is None:
                                exp_text = refine_experience(
                                    loaded, raw=raw_exp, spec=exp_spec, max_new_tokens=int(args.experience_max_new_tokens)
                                )
                            else:
                                exp_text = refine_experience_remote(
                                    curator, raw=raw_exp, spec=exp_spec, max_tokens=int(args.experience_max_new_tokens)
                                )
                        else:
                            exp_text = raw_exp
                        refined_line = str(exp_text).strip()
                        exp_text = validate_experience_text(refined_line, spec=exp_spec, question=str(sample.question))
                        if log_path is not None:
                            with log_path.open("a", encoding="utf-8") as f:
                                f.write(
                                    json.dumps(
                                        {
                                            id_key: int(sample.idx),
                                            "dataset": dataset,
                                            "epoch": epoch,
                                            "winner_reward": float(max_r),
                                            "loser_reward": float(min_r),
                                            "raw": raw_exp,
                                            "refined": refined_line,
                                            "validated": exp_text,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                        if exp_text:
                            trigs = sorted(extract_triggers(sample.question)) if args.attach_triggers else []
                            schema = {"if_triggers": trigs, "then": exp_text} if trigs else {"then": exp_text}
                            experiences.append(
                                Experience(
                                    text=exp_text,
                                    source={id_key: int(sample.idx), "dataset": dataset, "split": split, "epoch": epoch},
                                    kind="rule",
                                    schema=schema,
                                    triggers=trigs or None,
                                )
                            )
                            experiences = dedup_experiences(
                                experiences, similarity_threshold=args.experience_dedup_threshold
                            )
                            num_exp_added += 1

                if should_save:
                    _save_snapshot()
    except KeyboardInterrupt:
        print("\nInterrupted: saving snapshot...")
        _save_snapshot()
    else:
        _save_snapshot()

    print(f"saved: {out_dir / 'experiences.json'}")
    print(f"saved: {out_dir / 'logit_bias.npy'}")
    print(
        f"stats: groups_with_winners_and_losers={num_groups_with_mix} exp_attempted={num_exp_attempted} "
        f"exp_added={num_exp_added} final_exps={len(experiences)}"
    )
    if args.experience_update_mode == "paper_ops_v1":
        print("paper_ops:", json.dumps(paper_ops_stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
