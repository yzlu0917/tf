from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.aime import extract_last_int, load_aime24_split
from research_tfgrpo.experience import (
    Experience,
    canonicalize_experience_text,
    experience_index_text,
    experience_tags,
    experience_triggers,
    format_schema_v1,
    load_experiences,
)
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.schema_applicability import allow_experience_for_query, prepare_query
from research_tfgrpo.tags import allow_doc_for_query, extract_tags
from research_tfgrpo.triggers import extract_triggers, filter_ranked_by_triggers, format_if_then

_ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_official_answer_text(text: str) -> str | None:
    m = _ANSWER_BLOCK_RE.search(text)
    if m:
        content = m.group(1).strip()
        m2 = _BOXED_RE.search(content)
        if m2:
            return m2.group(1).strip()
        return content
    m3 = _BOXED_RE.search(text)
    if m3:
        return m3.group(1).strip()
    return None


def score_with_math_verify(response: str, ground_truth: str, python_bin: str) -> float:
    py = Path(python_bin)
    if not py.exists():
        raise FileNotFoundError(f"math_verify python not found: {python_bin}")
    code = r"""
import sys
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
response = sys.stdin.read()
gt = sys.argv[1]
verify = math_metric(
    gold_extraction_target=(LatexExtractionConfig(),),
    pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
)
score, _ = verify([r"\boxed{" + str(gt) + "}"], [response])
print(float(score))
"""
    proc = subprocess.run(
        [str(py), "-c", code, str(ground_truth)],
        input=response,
        text=True,
        capture_output=True,
        check=True,
    )
    return float(proc.stdout.strip() or "0")


def build_solver_messages(
    question: str,
    experiences: list[Experience],
    *,
    max_exps: int = 32,
    experience_prompt_format: str = "plain",
    prompt_style: str = "official",
) -> list[dict[str, str]]:
    exps = experiences[-max_exps:] if max_exps > 0 else []
    if prompt_style == "official":
        system = (
            "Solve the following problem step by step. "
            "The last part of your final response must be in the following format:\n"
            "<answer>\n"
            "\\boxed{'The final answer goes here.'}\n"
            "</answer>"
        )
        if exps:
            exp_block = "\n".join(f"[{i}]. {e.text}" for i, e in enumerate(exps))
            user = (
                "Please solve the problem:\n"
                f"{question}\n\n"
                "When solving problems, you MUST first carefully read and understand the helpful instructions and experiences:\n"
                f"{exp_block}"
            )
        else:
            user = question
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if exps:
        if experience_prompt_format == "if_then_v2":
            exp_block = "\n".join(f"- {format_if_then(e.text, experience_triggers(e))}" for e in exps)
            preamble = (
                "You solve olympiad-style math problems. Use the following learned experiences as guidelines.\n"
                "Each experience may include an IF condition. Only apply an experience if its IF condition is satisfied "
                "by the problem; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "schema_v1":
            exp_block = "\n".join(f"- {format_schema_v1(e)}" for e in exps)
            preamble = (
                "You solve olympiad-style math problems. Use the following learned experiences as guidelines.\n"
                "Each experience may include WHEN/NOT conditions. Apply an experience only when its conditions match "
                "the problem; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "exemplar_v1":
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = (
                "You solve olympiad-style math problems. Use the following solved examples as reference.\n"
                "Do NOT copy their answers blindly; use them to learn patterns and apply them to the new problem.\n"
            )
        else:
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = "You solve olympiad-style math problems. Use the following learned experiences as guidelines.\n"
        system = (
            preamble
            + f"{exp_block}\n\n"
            + "Think concisely inside <think>...</think>. ALWAYS include the closing tag </think>. "
            + "Then output ONLY the final integer answer."
        )
    else:
        system = (
            "Solve the olympiad-style math problem. Think concisely inside <think>...</think>. "
            "ALWAYS include the closing tag </think>. Then output ONLY the final integer answer."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def _dedup_experiences(experiences: list[Experience]) -> list[Experience]:
    seen: set[str] = set()
    out: list[Experience] = []
    for exp in experiences:
        key = canonicalize_experience_text(exp.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(exp)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config.yaml")
    parser.add_argument("--profile", type=str, default="deepseek-v3.1")
    parser.add_argument("--split", type=str, default="test", choices=["test"])
    parser.add_argument("--eval_size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--prompt_style", type=str, default="official", choices=["official", "generic"])
    parser.add_argument(
        "--verify_mode",
        type=str,
        default="official_math_verify",
        choices=["official_math_verify", "last_int"],
    )
    parser.add_argument(
        "--math_verify_python",
        type=str,
        default="external_baselines/youtu-agent/.venv/bin/python",
    )
    parser.add_argument("--experiences_json", type=str, default=None)
    parser.add_argument("--max_exps", type=int, default=32)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_top_k", type=int, default=0)
    parser.add_argument(
        "--experience_prompt_format",
        type=str,
        default="plain",
        choices=["plain", "if_then_v2", "schema_v1", "exemplar_v1"],
    )
    parser.add_argument(
        "--schema_filter_mode",
        type=str,
        default="off",
        choices=["off", "loose", "strict"],
    )
    parser.add_argument("--disable_tag_filter", action="store_true")
    parser.add_argument("--disable_trigger_filter", action="store_true")
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--retrieval_dedup", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_aime24_split(args.split)
    rng.shuffle(rows)
    rows = rows[: args.eval_size]

    experiences: list[Experience] = []
    bm25 = None
    if args.experiences_json:
        experiences = load_experiences(args.experiences_json)
        retriever_doc_triggers = [experience_triggers(e) for e in experiences]
        if args.experience_limit is not None:
            experiences = experiences[: args.experience_limit]
            retriever_doc_triggers = retriever_doc_triggers[: args.experience_limit]
        if args.experience_shuffle_seed is not None:
            tmp_rng = random.Random(args.experience_shuffle_seed)
            tmp_rng.shuffle(experiences)
        if args.retrieval_dedup:
            deduped: list[Experience] = []
            deduped_triggers: list[set[str]] = []
            seen: set[str] = set()
            for exp, triggers in zip(experiences, retriever_doc_triggers):
                key = canonicalize_experience_text(exp.text)
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(exp)
                deduped_triggers.append(triggers)
            experiences = deduped
            retriever_doc_triggers = deduped_triggers
        bm25 = BM25Index.from_texts([experience_index_text(e) for e in experiences]) if experiences else None

    llm = RemoteChatLLM(load_remote_llm_config(args.config_path, args.profile))

    out_rows = []
    correct = 0
    for row in rows:
        q = row.question
        selected: list[Experience] = []
        injected_idxs: list[int] = []

        if experiences and args.retrieval_top_k > 0 and bm25 is not None:
            scores = bm25.score(q)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
                : max(args.retrieval_top_k * 4, args.retrieval_top_k)
            ]
            query_norm, query_tokens = prepare_query(q)
            query_tags = extract_tags(q)
            query_triggers = extract_triggers(q)
            filtered_ranked = filter_ranked_by_triggers(
                ranked,
                doc_triggers=retriever_doc_triggers,
                query_triggers=query_triggers,
                mode="loose",
                k=int(args.retrieval_top_k),
                backfill=False,
            )
            if args.disable_trigger_filter:
                use_ranked = ranked
            else:
                use_ranked = filtered_ranked if filtered_ranked else ranked

            for idx in use_ranked:
                exp = experiences[idx]
                if (
                    not args.disable_tag_filter
                    and query_tags
                    and not allow_doc_for_query(doc_tags=experience_tags(exp), query_tags=query_tags)
                ):
                    continue
                if args.schema_filter_mode != "off" and not allow_experience_for_query(
                    exp,
                    query_norm=query_norm,
                    query_tokens=query_tokens,
                    mode=args.schema_filter_mode,
                    min_token_len=args.schema_filter_min_token_len,
                ):
                    continue
                injected_idxs.append(int(idx))
                selected.append(exp)
                if len(selected) >= args.retrieval_top_k:
                    break

        messages = build_solver_messages(
            q,
            selected,
            max_exps=args.max_exps,
            experience_prompt_format=args.experience_prompt_format,
            prompt_style=args.prompt_style,
        )
        text = llm.chat(
            messages=messages,
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        official_answer = extract_official_answer_text(text)
        pred = extract_last_int(official_answer or text)
        gold = row.answer_int
        if args.verify_mode == "official_math_verify":
            try:
                score = score_with_math_verify(text, row.answer_text, args.math_verify_python)
            except Exception:
                score = 1.0 if pred == gold else 0.0
        else:
            score = 1.0 if pred == gold else 0.0
        is_correct = score > 0.0
        correct += int(is_correct)
        out_rows.append(
            {
                "aime_idx": row.idx,
                "question": q,
                "gold": gold,
                "pred": pred,
                "official_answer_text": official_answer,
                "score": score,
                "correct": is_correct,
                "response_text": text,
                "injected_idxs": injected_idxs,
                "num_injected": len(injected_idxs),
            }
        )

    result = {
        "benchmark": "aime24",
        "split": args.split,
        "eval_size": len(rows),
        "seed": args.seed,
        "config_path": args.config_path,
        "profile": args.profile,
        "experiences_json": args.experiences_json,
        "retrieval_top_k": args.retrieval_top_k,
        "experience_prompt_format": args.experience_prompt_format,
        "schema_filter_mode": args.schema_filter_mode,
        "accuracy": (correct / len(rows)) if rows else 0.0,
        "correct": correct,
        "rows": out_rows,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "accuracy": result["accuracy"], "correct": correct, "n": len(rows)}))


if __name__ == "__main__":
    main()
