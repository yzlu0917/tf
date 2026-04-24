from __future__ import annotations

import argparse
import gc
import json
import random
import re
from pathlib import Path

import sys

import numpy as np
import torch
from tqdm import tqdm
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import (
    Experience,
    canonicalize_experience_text,
    experience_index_text,
    experience_tags,
    experience_triggers,
    format_schema_v1,
    load_experiences,
)
from research_tfgrpo.confidence import answer_span_start, choice_token_confidence, first_nonempty_token_confidence
from research_tfgrpo.modeling import (
    ForceCloseThinkProcessor,
    decode,
    generate,
    generate_with_logprobs,
    load_model,
)
from research_tfgrpo.openbookqa import OpenBookQASample, load_openbookqa_split
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.retrieval_embed import EmbeddingIndex
from research_tfgrpo.retrieval_rerank import Qwen3RerankerIndex
from research_tfgrpo.tags import allow_doc_for_query, extract_tags
from research_tfgrpo.schema_applicability import allow_experience_for_query, prepare_query
from research_tfgrpo.triggers import extract_triggers, filter_ranked_by_triggers, format_if_then
from research_tfgrpo.repro import build_run_meta


hf_logging.set_verbosity_error()

END_THINK_TOKEN_ID = 151668  # Qwen3 </think>
STOP_AFTER_TOKENS = 32


def _format_question(sample: OpenBookQASample) -> str:
    lines = [str(sample.question_stem).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    return "\n".join(lines).strip()


_LETTER_RE = re.compile(r"\b([A-Z])\b", flags=re.IGNORECASE)
_PAREN_LETTER_RE = re.compile(r"\(([A-Z])\)", flags=re.IGNORECASE)
_INT_RE = re.compile(r"\b([1-9])\b")


def extract_answer_from_gen(tokenizer, gen_ids: list[int], *, choice_labels: list[str]) -> str | None:
    if not choice_labels:
        return None
    labels = {str(x).strip().upper() for x in choice_labels if str(x).strip()}
    order = [str(x).strip().upper() for x in choice_labels if str(x).strip()]
    if not labels:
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
            if cand in labels:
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


def build_solver_messages(
    question: str,
    experiences: list[Experience],
    *,
    max_exps: int = 32,
    experience_prompt_format: str = "plain",
    choice_labels: list[str] | None = None,
) -> list[dict[str, str]]:
    labels = choice_labels or ["A", "B", "C", "D"]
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
        system = (
            preamble
            + f"{exp_block}\n\n"
            + "Think concisely inside <think>...</think> (1-2 sentences). ALWAYS include the closing tag </think>. "
            + f"Then output ONLY the final answer option letter ({label_str})."
        )
    else:
        system = (
            "Answer the multiple-choice question. Think concisely inside <think>...</think> (1-2 sentences). "
            "ALWAYS include the closing tag </think>. "
            f"Then output ONLY the final answer option letter ({label_str})."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, default="main")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument(
        "--second_pass_mode",
        type=str,
        default="inject",
        choices=["inject", "baseline"],
        help=(
            "When the baseline-confidence gate triggers a second pass: "
            "'inject' (default) runs retrieval+experience injection; "
            "'baseline' retries the baseline prompt with no experiences (compute-matched control)."
        ),
    )
    parser.add_argument("--experiences_json", type=str, default=None)
    parser.add_argument("--max_exps", type=int, default=5)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument(
        "--experience_prompt_format",
        type=str,
        default="plain",
        choices=["plain", "if_then_v2", "schema_v1", "exemplar_v1"],
        help="How to render injected experiences in the prompt.",
    )
    parser.add_argument(
        "--retrieval_backend",
        type=str,
        default="bm25",
        choices=["bm25", "embed", "rerank", "bm25_rerank", "hybrid"],
    )
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--retrieval_min_score", type=float, default=None)
    parser.add_argument("--retrieval_tag_filter", action="store_true", default=False)
    parser.add_argument("--retrieval_trigger_filter", action="store_true", default=False)
    parser.add_argument("--retrieval_trigger_filter_mode", type=str, default="loose", choices=["loose", "strict"])
    parser.add_argument("--retrieval_trigger_backfill", action="store_true", default=False)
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
    parser.add_argument(
        "--blacklist_json",
        type=str,
        default=None,
        help=(
            "Optional JSON list of toxic experience texts. If any retrieved doc matches (after canonicalization), "
            "skip injection and fall back to the baseline prediction."
        ),
    )
    parser.add_argument("--embedding_model_path", type=str, default=None)
    parser.add_argument("--embedding_device", type=str, default="cuda")
    parser.add_argument("--embedding_query_prompt_name", type=str, default="query")
    parser.add_argument("--embedding_query_prompt", type=str, default=None)
    parser.add_argument("--reranker_model_path", type=str, default=None)
    parser.add_argument("--reranker_device", type=str, default="cuda")
    parser.add_argument("--reranker_batch_size", type=int, default=16)
    parser.add_argument("--reranker_max_length", type=int, default=2048)
    parser.add_argument("--reranker_instruction", type=str, default=None)
    parser.add_argument("--bm25_candidate_k", type=int, default=64)
    parser.add_argument("--bm25_candidate_min_score", type=float, default=1e-6)
    parser.add_argument(
        "--baseline_conf_json",
        type=str,
        required=True,
        help="Baseline run JSON that includes per-row confidence (e.g. output of scripts/eval_openbookqa.py --log_confidence).",
    )
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--conf_percentile", type=float, default=None)
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument(
        "--log_second_pass_confidence",
        action="store_true",
        default=False,
        help="If set, compute and record confidence metrics for injected (second-pass) generations.",
    )
    parser.add_argument(
        "--choose_by_confidence",
        action="store_true",
        default=False,
        help="If set, choose between baseline vs injected answer by comparing --conf_key.",
    )
    parser.add_argument(
        "--choose_margin",
        type=float,
        default=0.0,
        help="Only with --choose_by_confidence: require second_conf > baseline_conf + choose_margin to select second pass.",
    )
    parser.add_argument("--max_think_tokens", type=int, default=0)
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--gc_every", type=int, default=0)
    parser.add_argument("--no_tqdm", action="store_true", default=False)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()
    if args.choose_by_confidence and str(args.conf_key) not in {
        "answer_logprob_sum",
        "answer_logprob_mean",
        "answer_first_token_logprob",
        "answer_choice_token_logprob",
    }:
        raise SystemExit(
            "--choose_by_confidence only supports --conf_key in "
            "{answer_logprob_sum, answer_logprob_mean, answer_first_token_logprob, answer_choice_token_logprob}"
        )

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    # Load baseline confidences (already computed).
    base = json.loads(Path(args.baseline_conf_json).read_text(encoding="utf-8"))
    base_rows = list(base.get("rows", []))
    if not base_rows:
        raise SystemExit(f"missing rows in {args.baseline_conf_json}")
    if "idx" not in base_rows[0]:
        raise SystemExit("baseline_conf_json must contain rows with 'idx'")

    # Determine the eval slice by re-shuffling with the same seed.
    dataset = [
        s
        for s in load_openbookqa_split(str(args.split), config=str(args.dataset_config))
        if s.answer_key and s.choices and any(c.label == s.answer_key for c in s.choices)
    ]
    random.shuffle(dataset)
    dataset = dataset[: int(args.eval_size)]
    ids = [int(s.idx) for s in dataset]

    base_by_id = {int(r["idx"]): r for r in base_rows}
    missing = [i for i in ids if i not in base_by_id]
    if missing:
        raise SystemExit(f"baseline_conf_json does not cover the current eval slice: missing {len(missing)} ids (first={missing[0]})")
    base_rows = [base_by_id[i] for i in ids]

    # Some baseline rows may miss confidence. Treat those as "unknown".
    # For the gate decision, we conservatively inject on missing confidence when inject_when=lt (low confidence).
    conf_vals: list[float | None] = []
    missing_baseline_conf = 0
    for r in base_rows:
        raw = r.get(args.conf_key)
        if raw is None:
            conf_vals.append(None)
            missing_baseline_conf += 1
            continue
        try:
            v = float(raw)
        except Exception:
            conf_vals.append(None)
            missing_baseline_conf += 1
            continue
        if not np.isfinite(v):
            conf_vals.append(None)
            missing_baseline_conf += 1
            continue
        conf_vals.append(v)

    if args.conf_threshold is None:
        finite = np.array([v for v in conf_vals if v is not None], dtype=float)
        if finite.size == 0:
            raise SystemExit(f"no finite baseline confidence values in {args.baseline_conf_json} for key={args.conf_key!r}")
        thr = float(np.percentile(finite, float(args.conf_percentile)))
    else:
        thr = float(args.conf_threshold)

    out_path = Path(args.out_json)

    repo_root = Path(__file__).resolve().parents[1]
    run_meta = build_run_meta(
        files={
            "code_script": str(Path(__file__).resolve()),
            "code_modeling": str(repo_root / "research_tfgrpo" / "modeling.py"),
            "code_confidence": str(repo_root / "research_tfgrpo" / "confidence.py"),
            "code_retrieval": str(repo_root / "research_tfgrpo" / "retrieval.py"),
            "baseline_conf_json": str(args.baseline_conf_json),
            **({"experiences_json": str(args.experiences_json)} if args.experiences_json else {}),
            **({"blacklist_json": str(args.blacklist_json)} if args.blacklist_json else {}),
        },
        extra={"args": vars(args)},
    )

    def write_partial(*, rows: list[dict], total: int, correct: int, injected: int, blocked_by_blacklist: int) -> None:
        metrics = {
            "split": str(args.split),
            "eval_size": int(total),
            "accuracy": correct / max(total, 1),
            "injected": int(injected),
            "inject_frac": injected / max(total, 1),
            "blocked_by_blacklist": int(blocked_by_blacklist),
            "second_pass_mode": str(args.second_pass_mode),
            "meta": run_meta,
            "gate": {
                "baseline_conf_json": str(args.baseline_conf_json),
                "conf_key": str(args.conf_key),
                "inject_when": str(args.inject_when),
                "threshold": float(thr),
                "percentile": float(args.conf_percentile) if args.conf_percentile is not None else None,
                "blacklist_json": str(args.blacklist_json) if args.blacklist_json else None,
                "missing_baseline_conf": int(missing_baseline_conf),
                "choose_margin": float(args.choose_margin) if args.choose_by_confidence else None,
                "schema_filter_mode": str(args.schema_filter_mode),
                "schema_filter_min_token_len": int(args.schema_filter_min_token_len),
            },
        }
        out = {"metrics": metrics, "rows": rows}
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    loaded = load_model(args.model_path)

    logits_processor = None
    if args.max_think_tokens and int(args.max_think_tokens) > 0:
        logits_processor = [
            ForceCloseThinkProcessor(
                think_token_id=151667,
                end_think_token_id=END_THINK_TOKEN_ID,
                max_think_tokens=int(args.max_think_tokens),
                bias=float(args.force_close_think_bias),
            )
        ]

    experiences: list[Experience] = (
        load_experiences(args.experiences_json) if args.second_pass_mode == "inject" and args.experiences_json else []
    )
    if experiences:
        experiences = [e for e in experiences if not bool((e.meta or {}).get("disabled"))]
    if experiences and args.experience_shuffle_seed is not None:
        rng = random.Random(int(args.experience_shuffle_seed))
        rng.shuffle(experiences)
    if args.experience_limit is not None and int(args.experience_limit) > 0:
        experiences = experiences[: int(args.experience_limit)]

    blacklist: set[str] = set()
    if args.blacklist_json:
        raw = json.loads(Path(args.blacklist_json).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise SystemExit("--blacklist_json must be a JSON list")
        for item in raw:
            if isinstance(item, str):
                t = item
            elif isinstance(item, dict) and "text" in item:
                t = item.get("text", "")
            else:
                raise SystemExit("--blacklist_json items must be strings or objects with a 'text' field")
            key = canonicalize_experience_text(str(t))
            if key:
                blacklist.add(key)

    # Build retriever.
    retriever = None
    bm25_texts: list[str] = []
    bm25_to_exp_idx: list[int] = []
    retriever_doc_tags: list[set[str]] = []
    retriever_doc_triggers: list[set[str]] = []
    if args.second_pass_mode == "inject" and experiences and int(args.retrieval_top_k) > 0:
        if args.retrieval_dedup:
            seen: set[str] = set()
            for i, e in enumerate(experiences):
                key = canonicalize_experience_text(e.text)
                if key in seen:
                    continue
                seen.add(key)
                bm25_to_exp_idx.append(i)
                bm25_texts.append(experience_index_text(e))
                retriever_doc_tags.append(experience_tags(e))
                retriever_doc_triggers.append(experience_triggers(e))
        else:
            bm25_to_exp_idx = list(range(len(experiences)))
            bm25_texts = [experience_index_text(e) for e in experiences]
            retriever_doc_tags = [experience_tags(e) for e in experiences]
            retriever_doc_triggers = [experience_triggers(e) for e in experiences]

        if args.retrieval_backend == "bm25":
            retriever = BM25Index.from_texts(bm25_texts)
        elif args.retrieval_backend == "embed":
            if not args.embedding_model_path:
                raise SystemExit("--embedding_model_path is required when --retrieval_backend=embed")
            query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
            retriever = EmbeddingIndex.from_texts(
                str(args.embedding_model_path),
                bm25_texts,
                device=str(args.embedding_device),
                batch_size=32,
                query_prompt_name=query_prompt_name,
                query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
            )
        elif args.retrieval_backend == "rerank":
            if not args.reranker_model_path:
                raise SystemExit("--reranker_model_path is required when --retrieval_backend=rerank")
            retriever = Qwen3RerankerIndex.from_texts(
                str(args.reranker_model_path),
                bm25_texts,
                device=str(args.reranker_device),
                batch_size=int(args.reranker_batch_size),
                max_length=int(args.reranker_max_length),
                instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
            )
        elif args.retrieval_backend == "bm25_rerank":
            if not args.reranker_model_path:
                raise SystemExit("--reranker_model_path is required when --retrieval_backend=bm25_rerank")
            retriever = (
                BM25Index.from_texts(bm25_texts),
                Qwen3RerankerIndex.from_texts(
                    str(args.reranker_model_path),
                    bm25_texts,
                    device=str(args.reranker_device),
                    batch_size=int(args.reranker_batch_size),
                    max_length=int(args.reranker_max_length),
                    instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
                ),
            )
        elif args.retrieval_backend == "hybrid":
            if not args.embedding_model_path:
                raise SystemExit("--embedding_model_path is required when --retrieval_backend=hybrid")
            query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
            retriever = (
                BM25Index.from_texts(bm25_texts),
                EmbeddingIndex.from_texts(
                    str(args.embedding_model_path),
                    bm25_texts,
                    device=str(args.embedding_device),
                    batch_size=32,
                    query_prompt_name=query_prompt_name,
                    query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
                ),
            )
        else:
            raise SystemExit(f"unknown retrieval_backend: {args.retrieval_backend}")

    def retrieve_exps(question: str, *, choice_labels: list[str]) -> tuple[list[Experience], list[int]]:
        if args.second_pass_mode != "inject" or not experiences or retriever is None:
            return [], []
        q_tags = extract_tags(question) if args.retrieval_tag_filter else set()
        q_triggers = extract_triggers(question) if args.retrieval_trigger_filter else set()

        if args.retrieval_backend == "bm25_rerank":
            bm25, rerank = retriever
            bm25_scores = bm25.score(question)
            ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
            cand_k = min(int(args.bm25_candidate_k), len(ranked))
            candidates = ranked[:cand_k]
            if args.bm25_candidate_min_score is not None:
                candidates = [i for i in candidates if bm25_scores[i] >= float(args.bm25_candidate_min_score)]
            if args.retrieval_tag_filter:
                candidates = [i for i in candidates if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)]
            if args.retrieval_trigger_filter:
                candidates = filter_ranked_by_triggers(
                    candidates,
                    doc_triggers=retriever_doc_triggers,
                    query_triggers=q_triggers,
                    mode=str(args.retrieval_trigger_filter_mode),
                    backfill=bool(args.retrieval_trigger_backfill),
                )
            rerank_scores = rerank.score_subset(question, candidates)
            ranked2 = sorted(candidates, key=lambda i: rerank_scores[i], reverse=True)
            if args.retrieval_min_score is not None:
                ranked2 = [i for i in ranked2 if rerank_scores[i] >= float(args.retrieval_min_score)]
            topk = ranked2[: int(args.retrieval_top_k)]
        elif args.retrieval_backend == "hybrid":
            bm25, emb = retriever
            bm25_scores = bm25.score(question)
            emb_scores = emb.score(question)
            scores = [float(b) + float(e) for b, e in zip(bm25_scores, emb_scores)]
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            if args.retrieval_min_score is not None:
                ranked = [i for i in ranked if scores[i] >= float(args.retrieval_min_score)]
            if args.retrieval_tag_filter:
                ranked = [i for i in ranked if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)]
            if args.retrieval_trigger_filter:
                ranked = filter_ranked_by_triggers(
                    ranked,
                    doc_triggers=retriever_doc_triggers,
                    query_triggers=q_triggers,
                    mode=str(args.retrieval_trigger_filter_mode),
                    backfill=bool(args.retrieval_trigger_backfill),
                )
            topk = ranked[: int(args.retrieval_top_k)]
        else:
            scores = retriever.score(question)  # type: ignore[attr-defined]
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            if args.retrieval_min_score is not None:
                ranked = [i for i in ranked if scores[i] >= float(args.retrieval_min_score)]
            if args.retrieval_tag_filter:
                ranked = [i for i in ranked if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)]
            if args.retrieval_trigger_filter:
                ranked = filter_ranked_by_triggers(
                    ranked,
                    doc_triggers=retriever_doc_triggers,
                    query_triggers=q_triggers,
                    mode=str(args.retrieval_trigger_filter_mode),
                    backfill=bool(args.retrieval_trigger_backfill),
                )
            topk = ranked[: int(args.retrieval_top_k)]

        injected_idxs = [bm25_to_exp_idx[i] for i in topk]
        docs = [experiences[i] for i in injected_idxs]
        if str(args.schema_filter_mode) != "off" and docs:
            q_norm, q_tokens = prepare_query(question)
            kept_docs: list[Experience] = []
            kept_idxs: list[int] = []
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
                    kept_docs.append(exp)
            injected_idxs = kept_idxs
            docs = kept_docs
        return docs, injected_idxs

    def run_once(question: str, exps: list[Experience], *, choice_labels: list[str]) -> tuple[str | None, list[int], list[float]]:
        messages = build_solver_messages(
            question,
            exps,
            max_exps=int(args.max_exps),
            experience_prompt_format=str(args.experience_prompt_format),
            choice_labels=choice_labels,
        )
        if args.log_second_pass_confidence or args.choose_by_confidence:
            gen_ids, logprobs = generate_with_logprobs(
                loaded,
                messages=messages,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                logits_processor=logits_processor,
                stop_after_token_id=END_THINK_TOKEN_ID,
                stop_after_token_count=STOP_AFTER_TOKENS,
            )
        else:
            gen_ids = generate(
                loaded,
                messages=messages,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                logits_processor=logits_processor,
                stop_after_token_id=END_THINK_TOKEN_ID,
                stop_after_token_count=STOP_AFTER_TOKENS,
            )
            logprobs = []
        pred = extract_answer_from_gen(loaded.tokenizer, gen_ids, choice_labels=choice_labels)
        return pred, gen_ids, logprobs

    correct = 0
    total = 0
    injected = 0
    blocked_by_blacklist = 0
    rows_out: list[dict] = []
    start_at = 0

    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        prev_rows = list(prev.get("rows", []))
        if len(prev_rows) > len(dataset):
            raise SystemExit(f"--resume: existing rows ({len(prev_rows)}) exceed eval_size ({len(dataset)})")
        for i, r in enumerate(prev_rows):
            if int(dataset[i].idx) != int(r.get("idx")):
                raise SystemExit(f"--resume mismatch at i={i}: dataset idx={dataset[i].idx} vs out_json idx={r.get('idx')}")
        rows_out = prev_rows
        total = len(rows_out)
        correct = sum(1 for r in rows_out if r.get("ok"))
        injected = sum(1 for r in rows_out if r.get("injected"))
        blocked_by_blacklist = sum(1 for r in rows_out if r.get("blocked_by_blacklist"))
        start_at = total

    end_at = len(dataset)
    if args.max_steps and int(args.max_steps) > 0:
        end_at = min(end_at, start_at + int(args.max_steps))
    iterable = dataset[start_at:end_at]
    if not args.no_tqdm:
        iterable = tqdm(iterable, desc="eval", total=len(dataset), initial=start_at)

    for i, sample in enumerate(iterable):
        question = _format_question(sample)
        choice_labels = [c.label for c in sample.choices]
        base_row = base_rows[start_at + i]
        base_pred = str(base_row.get("pred")) if base_row.get("pred") is not None else None

        conf = conf_vals[start_at + i]
        if conf is None:
            do_inject = args.inject_when == "lt"
        else:
            do_inject = conf < thr if args.inject_when == "lt" else conf > thr

        final_pred = base_pred
        second_pred = None
        second_ans_lp_sum = None
        second_ans_lp_mean = None
        second_ans_len = None
        second_first_tok_lp = None
        second_choice_lp = None
        second_conf = None
        use_second = False
        second_injected_idxs: list[int] = []
        this_blocked = False

        if do_inject:
            injected += 1
            if args.second_pass_mode == "inject":
                docs, second_injected_idxs = retrieve_exps(question, choice_labels=choice_labels)
                # Apply blacklist: if any retrieved doc is toxic, skip injection and keep baseline.
                if blacklist and any(canonicalize_experience_text(d.text) in blacklist for d in docs):
                    blocked_by_blacklist += 1
                    this_blocked = True
                    docs = []
                    second_injected_idxs = []
                second_pred, gen_ids, logprobs = run_once(question, docs, choice_labels=choice_labels)
            else:
                second_pred, gen_ids, logprobs = run_once(question, [], choice_labels=choice_labels)

            if args.log_second_pass_confidence or args.choose_by_confidence:
                ans_start = answer_span_start(gen_ids, end_think_token_id=END_THINK_TOKEN_ID)
                ans_logprobs = logprobs[ans_start:] if logprobs else []
                second_ans_len = int(len(ans_logprobs))
                second_ans_lp_sum = float(sum(ans_logprobs)) if ans_logprobs else None
                second_ans_lp_mean = (float(sum(ans_logprobs)) / float(len(ans_logprobs))) if ans_logprobs else None
                first_tok_conf = (
                    first_nonempty_token_confidence(loaded.tokenizer, gen_ids, logprobs, start=ans_start) if logprobs else None
                )
                choice_conf = (
                    choice_token_confidence(
                        loaded.tokenizer,
                        gen_ids,
                        logprobs,
                        start=ans_start,
                        choice_labels=choice_labels,
                    )
                    if logprobs
                    else None
                )
                second_first_tok_lp = float(first_tok_conf.logprob) if first_tok_conf else None
                second_choice_lp = float(choice_conf.logprob) if choice_conf else None
                second_conf = {
                    "answer_logprob_sum": second_ans_lp_sum,
                    "answer_logprob_mean": second_ans_lp_mean,
                    "answer_len": second_ans_len,
                    "answer_first_token_logprob": second_first_tok_lp,
                    "answer_choice_token_logprob": second_choice_lp,
                }.get(str(args.conf_key))

            use_second = True
            if args.choose_by_confidence:
                if second_conf is None:
                    use_second = False
                else:
                    use_second = (
                        True
                        if conf is None
                        else float(second_conf) > (float(conf) + float(args.choose_margin))
                    )
            final_pred = second_pred if use_second else base_pred

        gt = str(sample.answer_key).upper() if sample.answer_key else None
        ok = (final_pred is not None) and (gt is not None) and (str(final_pred).upper() == gt)
        correct += int(ok)
        total += 1

        rows_out.append(
            {
                "idx": int(sample.idx),
                "pred": final_pred,
                "gt": gt,
                "ok": bool(ok),
                "injected": bool(do_inject),
                "blocked_by_blacklist": bool(this_blocked),
                **({"second_pred": second_pred} if do_inject else {}),
                **({"second_answer_logprob_sum": second_ans_lp_sum} if second_ans_lp_sum is not None else {}),
                **({"second_answer_logprob_mean": second_ans_lp_mean} if second_ans_lp_mean is not None else {}),
                **({"second_answer_len": second_ans_len} if second_ans_len is not None else {}),
                **({"second_answer_first_token_logprob": second_first_tok_lp} if second_first_tok_lp is not None else {}),
                **({"second_answer_choice_token_logprob": second_choice_lp} if second_choice_lp is not None else {}),
                **({"second_conf_key": str(args.conf_key)} if do_inject and (args.log_second_pass_confidence or args.choose_by_confidence) else {}),
                **({"second_conf": second_conf} if second_conf is not None else {}),
                **({"chosen": ("second_pass" if use_second else "baseline")} if args.choose_by_confidence and do_inject else {}),
                **({"second_injected_idxs": second_injected_idxs} if second_injected_idxs else {}),
            }
        )

        if args.save_every and int(args.save_every) > 0 and total % int(args.save_every) == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_partial(
                rows=rows_out,
                total=total,
                correct=correct,
                injected=injected,
                blocked_by_blacklist=blocked_by_blacklist,
            )
        if args.gc_every and int(args.gc_every) > 0 and total % int(args.gc_every) == 0:
            gc.collect()
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_partial(rows=rows_out, total=total, correct=correct, injected=injected, blocked_by_blacklist=blocked_by_blacklist)


if __name__ == "__main__":
    main()
