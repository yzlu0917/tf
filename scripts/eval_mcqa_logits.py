from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.arc import load_arc_split
from research_tfgrpo.experience import (
    Experience,
    canonicalize_experience_text,
    experience_tags,
    experience_triggers,
    experience_index_text,
    format_schema_v1,
    load_experiences,
)
from research_tfgrpo.hellaswag import load_hellaswag_split
from research_tfgrpo.mcqa_logits import score_choice_logprobs
from research_tfgrpo.modeling import load_model
from research_tfgrpo.openbookqa import load_openbookqa_split
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.repro import build_run_meta
from research_tfgrpo.schema_applicability import allow_experience_for_query, prepare_query
from research_tfgrpo.tags import extract_tags
from research_tfgrpo.triggers import extract_triggers, filter_ranked_by_triggers, format_if_then


hf_logging.set_verbosity_error()


def _format_hellaswag(sample) -> tuple[int, str, list[str], str | None]:
    labels = ["A", "B", "C", "D"]
    lines = ["Context:", str(sample.ctx).strip(), "", "Choices:"]
    for lab, ending in zip(labels, list(sample.endings)[:4]):
        lines.append(f"{lab}. {ending}")
    question = "\n".join(lines).strip()
    gt = labels[int(sample.label)] if sample.label is not None else None
    return int(sample.idx), question, labels, gt


def _format_arc(sample) -> tuple[int, str, list[str], str | None]:
    lines = [str(sample.question).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    question = "\n".join(lines).strip()
    labels = [c.label for c in sample.choices]
    gt = str(sample.answer_key).strip().upper() if sample.answer_key else None
    return int(sample.idx), question, labels, gt


def _format_openbookqa(sample) -> tuple[int, str, list[str], str | None]:
    lines = [str(sample.question_stem).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    question = "\n".join(lines).strip()
    labels = [c.label for c in sample.choices]
    gt = str(sample.answer_key).strip().upper() if sample.answer_key else None
    return int(sample.idx), question, labels, gt


def build_solver_messages(
    question: str,
    experiences: list[Experience],
    *,
    max_exps: int = 32,
    experience_prompt_format: str = "plain",
    choice_labels: list[str] | None = None,
) -> list[dict[str, str]]:
    labels = [str(x).strip().upper() for x in (choice_labels or ["A", "B", "C", "D"]) if str(x).strip()]
    label_str = "/".join(labels)

    exps = experiences[-max_exps:] if max_exps > 0 else []
    if exps:
        if experience_prompt_format == "if_then_v2":
            exp_block = "\n".join(f"- {format_if_then(e.text, experience_triggers(e))}" for e in exps)
            preamble = (
                "You answer multiple-choice questions. Use the following learned experiences as guidelines.\n"
                "Each experience may include an IF condition. Only apply an experience if its IF condition is satisfied "
                "by the question; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "schema_v1":
            exp_block = "\n".join(f"- {format_schema_v1(e)}" for e in exps)
            preamble = (
                "You answer multiple-choice questions. Use the following learned experiences as guidelines.\n"
                "Each experience may include WHEN/NOT conditions. Apply an experience only when its conditions match "
                "the question; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "exemplar_v1":
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = (
                "You answer multiple-choice questions. Use the following solved examples as reference.\n"
                "Do NOT copy their answers blindly; use them to learn patterns and eliminate implausible choices.\n"
            )
        else:
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = "You answer multiple-choice questions. Use the following learned experiences as guidelines.\n"
        system = preamble + f"{exp_block}\n\n" + f"Output ONLY the final answer option letter ({label_str})."
    else:
        system = f"Answer the multiple-choice question. Output ONLY the final answer option letter ({label_str})."

    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=["hellaswag", "arc", "openbookqa"])
    parser.add_argument("--dataset_config", type=str, default="ARC-Challenge", help="Only used for --dataset=arc.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--experiences_json", type=str, default=None)
    parser.add_argument("--max_exps", type=int, default=5)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_top_k", type=int, default=0)
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--retrieval_tag_filter", action="store_true", default=False)
    parser.add_argument("--retrieval_trigger_filter", action="store_true", default=False)
    parser.add_argument("--retrieval_trigger_filter_mode", type=str, default="loose", choices=["loose", "strict"])
    parser.add_argument("--retrieval_trigger_backfill", action="store_true", default=False)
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
        help="Optional schema_v1 applicability filter (WHEN/NOT) applied after retrieval to reduce misapplication.",
    )
    parser.add_argument(
        "--schema_filter_min_token_len",
        type=int,
        default=4,
        help="Minimum token length used for schema cue matching (fallbacks to 3 for very short cues).",
    )
    parser.add_argument("--log_choice_logprobs", action="store_true", default=False)
    parser.add_argument(
        "--enable_thinking",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="Pass through to the tokenizer chat template. 'auto' uses the template default.",
    )
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    loaded = load_model(args.model_path)
    if args.enable_thinking == "auto":
        enable_thinking = None
    else:
        enable_thinking = args.enable_thinking == "true"

    # Load dataset and pick deterministic eval slice.
    if args.dataset == "hellaswag":
        dataset = [
            s
            for s in load_hellaswag_split(str(args.split))
            if s.label is not None and s.ctx and isinstance(s.endings, list) and len(s.endings) >= 4
        ]
        id_key = "idx"
    elif args.dataset == "arc":
        dataset = [
            s
            for s in load_arc_split(str(args.split), config=str(args.dataset_config))
            if s.answer_key and s.choices and any(c.label == s.answer_key for c in s.choices)
        ]
        id_key = "arc_idx"
    else:
        dataset = [
            s
            for s in load_openbookqa_split(str(args.split))
            if s.answer_key and s.choices and any(c.label == s.answer_key for c in s.choices)
        ]
        id_key = "idx"

    random.shuffle(dataset)
    dataset = dataset[: int(args.eval_size)]

    experiences: list[Experience] = load_experiences(args.experiences_json) if args.experiences_json else []
    if experiences:
        experiences = [e for e in experiences if not bool((e.meta or {}).get("disabled"))]
    if experiences and args.experience_shuffle_seed is not None:
        rng = random.Random(int(args.experience_shuffle_seed))
        rng.shuffle(experiences)
    if args.experience_limit is not None and int(args.experience_limit) > 0:
        experiences = experiences[: int(args.experience_limit)]

    retriever = None
    bm25_texts: list[str] = []
    bm25_to_exp_idx: list[int] = []
    doc_tags: list[set[str]] = []
    doc_triggers: list[set[str]] = []
    if experiences and int(args.retrieval_top_k) > 0:
        if args.retrieval_dedup:
            seen: set[str] = set()
            for i, e in enumerate(experiences):
                key = canonicalize_experience_text(e.text)
                if key in seen:
                    continue
                seen.add(key)
                bm25_to_exp_idx.append(i)
                bm25_texts.append(experience_index_text(e))
                doc_tags.append(experience_tags(e))
                if args.retrieval_trigger_filter:
                    doc_triggers.append(experience_triggers(e))
        else:
            bm25_to_exp_idx = list(range(len(experiences)))
            bm25_texts = [experience_index_text(e) for e in experiences]
            doc_tags = [experience_tags(e) for e in experiences]
            doc_triggers = [experience_triggers(e) for e in experiences] if args.retrieval_trigger_filter else []
        retriever = BM25Index.from_texts(bm25_texts)

    repo_root = Path(__file__).resolve().parents[1]
    run_meta = build_run_meta(
        files={
            "code_script": str(Path(__file__).resolve()),
            "code_modeling": str(repo_root / "research_tfgrpo" / "modeling.py"),
            "code_mcqa_logits": str(repo_root / "research_tfgrpo" / "mcqa_logits.py"),
            "code_retrieval": str(repo_root / "research_tfgrpo" / "retrieval.py"),
            **({"experiences_json": args.experiences_json} if args.experiences_json else {}),
        },
        extra={"args": vars(args)},
    )

    rows: list[dict] = []
    correct = 0
    for s in dataset:
        if args.dataset == "hellaswag":
            idx, question, labels, gt = _format_hellaswag(s)
        elif args.dataset == "arc":
            idx, question, labels, gt = _format_arc(s)
        else:
            idx, question, labels, gt = _format_openbookqa(s)

        injected_idxs: list[int] = []
        exps: list[Experience] = []
        if retriever is not None and int(args.retrieval_top_k) > 0:
            scores = retriever.score(question)
            ranked = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
            if args.retrieval_tag_filter:
                q_tags = extract_tags(question)
                ranked = [i for i in ranked if (not doc_tags[i]) or bool(doc_tags[i] & q_tags)]
            if args.retrieval_trigger_filter:
                q_triggers = extract_triggers(question)
                ranked = filter_ranked_by_triggers(
                    ranked,
                    doc_triggers=doc_triggers,
                    query_triggers=q_triggers,
                    mode=str(args.retrieval_trigger_filter_mode),
                    k=int(args.retrieval_top_k),
                    backfill=bool(args.retrieval_trigger_backfill),
                )
            ranked = ranked[: int(args.retrieval_top_k)]
            injected_idxs = [bm25_to_exp_idx[i] for i in ranked]
            exps = [experiences[i] for i in injected_idxs]
            if str(args.schema_filter_mode) != "off" and exps:
                q_norm, q_tokens = prepare_query(question)
                kept_idxs: list[int] = []
                kept_exps: list[Experience] = []
                for exp_i in injected_idxs:
                    exp = experiences[int(exp_i)]
                    if allow_experience_for_query(
                        exp,
                        query_norm=q_norm,
                        query_tokens=q_tokens,
                        mode=str(args.schema_filter_mode),
                        min_token_len=int(args.schema_filter_min_token_len),
                    ):
                        kept_idxs.append(int(exp_i))
                        kept_exps.append(exp)
                injected_idxs = kept_idxs
                exps = kept_exps

        messages = build_solver_messages(
            question,
            exps,
            max_exps=int(args.max_exps),
            experience_prompt_format=str(args.experience_prompt_format),
            choice_labels=labels,
        )

        scored = score_choice_logprobs(loaded, messages=messages, choice_labels=labels, enable_thinking=enable_thinking)
        pred = scored.pred
        ok = (pred is not None) and (gt is not None) and (str(pred).upper() == str(gt).upper())
        correct += int(ok)

        row = {
            id_key: int(idx),
            "pred": str(pred),
            "gt": str(gt) if gt is not None else None,
            "ok": bool(ok),
            "conf_margin": float(scored.conf_margin),
            "conf_maxprob": float(scored.conf_maxprob),
            "conf_entropy": float(scored.conf_entropy),
        }
        if args.log_choice_logprobs:
            for lab, lp in scored.choice_logprobs.items():
                row[f"choice_logprob_{lab}"] = float(lp)
        if injected_idxs:
            row["injected_idxs"] = list(injected_idxs)
        rows.append(row)

    metrics = {
        "dataset": str(args.dataset),
        "dataset_config": str(args.dataset_config) if args.dataset == "arc" else None,
        "split": str(args.split),
        "eval_size": int(len(rows)),
        "accuracy": float(correct / max(len(rows), 1)),
        "meta": run_meta,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
