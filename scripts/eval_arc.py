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

from research_tfgrpo.arc import ARCSample, load_arc_split
from research_tfgrpo.confidence import (
    answer_span_start,
    choice_token_confidence,
    first_nonempty_token_confidence,
)
from research_tfgrpo.experience import (
    Experience,
    canonicalize_experience_text,
    experience_index_text,
    experience_tags,
    experience_triggers,
    format_schema_v1,
    load_experiences,
)
from research_tfgrpo.modeling import (
    ForceCloseThinkProcessor,
    decode,
    generate,
    generate_with_logprobs,
    load_model,
)
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.retrieval_embed import EmbeddingIndex
from research_tfgrpo.retrieval_rerank import Qwen3RerankerIndex
from research_tfgrpo.tags import allow_doc_for_query, extract_tags
from research_tfgrpo.schema_applicability import allow_experience_for_query, prepare_query
from research_tfgrpo.triggers import extract_triggers, filter_ranked_by_triggers, format_if_then


hf_logging.set_verbosity_error()

END_THINK_TOKEN_ID = 151668  # Qwen3 </think>
STOP_AFTER_TOKENS = 32


def _format_question(sample: ARCSample) -> str:
    lines = [str(sample.question).strip(), "", "Choices:"]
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

    # Prefer explicit single-letter answers.
    for pat in (_PAREN_LETTER_RE, _LETTER_RE):
        matches = pat.findall(t)
        for m in reversed(matches):
            cand = str(m).strip().upper()
            if cand in labels:
                return cand

    # Fallback: if model outputs "1/2/3/4", map by choice order.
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
    parser.add_argument("--dataset_config", type=str, default="ARC-Challenge")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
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
        help="How to render injected experiences in the prompt.",
    )
    parser.add_argument(
        "--retrieval_backend",
        type=str,
        default="bm25",
        choices=["bm25", "embed", "rerank", "bm25_rerank", "hybrid"],
    )
    parser.add_argument(
        "--embedding_model_path",
        type=str,
        default=None,
        help="Embedding model path for --retrieval_backend=embed (e.g. /cephfs/shared/hf_cache/hub/Qwen3-Embedding-0.6B).",
    )
    parser.add_argument("--embedding_device", type=str, default="cuda")
    parser.add_argument(
        "--embedding_query_prompt_name",
        type=str,
        default="query",
        help="SentenceTransformers prompt_name for query encoding (set to empty string to disable).",
    )
    parser.add_argument(
        "--embedding_query_prompt",
        type=str,
        default=None,
        help="Custom prompt prefix for query encoding (overrides --embedding_query_prompt_name).",
    )
    parser.add_argument(
        "--reranker_model_path",
        type=str,
        default=None,
        help="Reranker model path for --retrieval_backend=rerank (e.g. /cephfs/shared/hf_cache/hub/Qwen3-Reranker-0.6B).",
    )
    parser.add_argument("--reranker_device", type=str, default="cuda")
    parser.add_argument("--reranker_batch_size", type=int, default=16)
    parser.add_argument("--reranker_max_length", type=int, default=2048)
    parser.add_argument("--reranker_instruction", type=str, default=None)
    parser.add_argument(
        "--bm25_candidate_k",
        type=int,
        default=64,
        help="Candidate count for --retrieval_backend=bm25_rerank (BM25 prefilter, then rerank).",
    )
    parser.add_argument(
        "--bm25_candidate_min_score",
        type=float,
        default=1e-6,
        help="Minimum BM25 score to keep a candidate for --retrieval_backend=bm25_rerank (default: >0 overlap).",
    )
    parser.add_argument("--retrieval_min_score", type=float, default=None)
    parser.add_argument(
        "--retrieval_tag_filter",
        action="store_true",
        default=False,
        help="If set, only inject tagged experiences when their tags match the question (lightweight trigger gating).",
    )
    parser.add_argument(
        "--retrieval_trigger_filter",
        action="store_true",
        default=False,
        help="If set, apply a trigger-based applicability filter derived from experience/question text (v2).",
    )
    parser.add_argument(
        "--retrieval_trigger_filter_mode",
        type=str,
        default="loose",
        choices=["loose", "strict"],
        help="Trigger filter mode: loose allows generic docs; strict requires overlap for all docs.",
    )
    parser.add_argument(
        "--retrieval_trigger_backfill",
        action="store_true",
        default=False,
        help=(
            "If set, when --retrieval_trigger_filter is enabled, backfill filtered results with unfiltered ranked docs "
            "to reach --retrieval_top_k (in-domain-friendly, but may re-introduce misapplied experiences)."
        ),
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
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument(
        "--retrieval_mmr_lambda",
        type=float,
        default=None,
        help="If set (0-1), use MMR to select a diverse top-k (relevance vs redundancy tradeoff).",
    )
    parser.add_argument("--random_top_k", type=int, default=0)
    parser.add_argument("--max_think_tokens", type=int, default=0)
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--log_injected", action="store_true", default=False)
    parser.add_argument(
        "--log_confidence",
        action="store_true",
        default=False,
        help="If set, log token-level logprobs for the final answer span (after </think>) as a lightweight confidence signal.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="If set, resume from an existing --out_json (must match the same shuffled eval slice).",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=0,
        help="If >0, write partial results to --out_json every N examples (useful for long runs).",
    )
    parser.add_argument(
        "--gc_every",
        type=int,
        default=0,
        help="If >0, run gc.collect() and torch.cuda.empty_cache() every N examples (can reduce memory spikes).",
    )
    parser.add_argument(
        "--no_tqdm",
        action="store_true",
        default=False,
        help="Disable tqdm progress bar (useful when redirecting stdout to a log file).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help="If >0, run at most this many new examples (use with --resume for chunked, preemption-friendly runs).",
    )
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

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

    # Load dataset and pick a deterministic eval slice.
    dataset = [
        s
        for s in load_arc_split(str(args.split), config=str(args.dataset_config))
        if s.answer_key and s.choices and any(c.label == s.answer_key for c in s.choices)
    ]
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

    # Build retriever.
    retriever = None
    bm25_texts: list[str] = []
    bm25_to_exp_idx: list[int] = []
    retriever_doc_tags: list[set[str]] = []
    retriever_doc_triggers: list[set[str]] = []
    if experiences and (int(args.retrieval_top_k) > 0 or int(args.random_top_k) > 0):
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

    correct = 0
    total = 0
    rows: list[dict] = []
    start_at = 0
    out_path = Path(args.out_json) if args.out_json else None

    def write_partial(out_path: Path) -> None:
        metrics = {"split": str(args.split), "eval_size": total, "accuracy": correct / max(total, 1)}
        out = {"metrics": metrics, "rows": rows}
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out_path)

    if out_path and args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        prev_rows = list(prev.get("rows", []))
        if len(prev_rows) > len(dataset):
            raise SystemExit(f"--resume: existing rows ({len(prev_rows)}) exceed eval_size ({len(dataset)})")
        for i, r in enumerate(prev_rows):
            if int(dataset[i].idx) != int(r.get("arc_idx")):
                raise SystemExit(
                    f"--resume mismatch at i={i}: dataset arc_idx={dataset[i].idx} vs out_json arc_idx={r.get('arc_idx')}"
                )
        rows = prev_rows
        total = len(rows)
        correct = sum(1 for r in rows if r.get("ok"))
        start_at = total

    end_at = len(dataset)
    if args.max_steps and int(args.max_steps) > 0:
        end_at = min(end_at, start_at + int(args.max_steps))
    iterable = dataset[start_at:end_at]
    if not args.no_tqdm:
        iterable = tqdm(iterable, desc="eval", total=len(dataset), initial=start_at)

    # Precompute embedding retrieval scores for this chunk to avoid per-query encode overhead.
    embed_scores_chunk: list[list[float]] | None = None
    if (
        experiences
        and retriever is not None
        and int(args.retrieval_top_k) > 0
        and args.retrieval_backend in {"embed", "hybrid"}
        and len(dataset[start_at:end_at]) > 0
    ):
        chunk_questions = [_format_question(s) for s in dataset[start_at:end_at]]
        if args.retrieval_backend == "embed":
            embed_scores_chunk = retriever.score_many(chunk_questions)  # type: ignore[attr-defined]
        else:
            bm25, emb = retriever  # type: ignore[misc]
            embed_scores_chunk = emb.score_many(chunk_questions)

    for j, sample in enumerate(iterable):
        question = _format_question(sample)
        choice_labels = [c.label for c in sample.choices]
        injected_idxs: list[int] = []
        if experiences and args.random_top_k and int(args.random_top_k) > 0:
            exps = random.sample(experiences, k=min(int(args.random_top_k), len(experiences)))
        elif experiences and retriever is not None:
            if args.retrieval_backend == "bm25_rerank":
                bm25, rerank = retriever
                bm25_scores = bm25.score(question)
                if not bm25_scores:
                    exps = []
                else:
                    q_tags = extract_tags(question) if args.retrieval_tag_filter else set()
                    q_triggers = extract_triggers(question) if args.retrieval_trigger_filter else set()
                    ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                    cand_k = min(int(args.bm25_candidate_k), len(ranked_bm25))
                    candidates = ranked_bm25[:cand_k]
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
                            k=int(args.retrieval_top_k),
                            backfill=bool(args.retrieval_trigger_backfill),
                        )
                    if not candidates:
                        exps = []
                    else:
                        # BM25 prefilter, rerank on the candidate set.
                        scores = rerank.score_subset(question, candidates)
                        ranked = sorted(range(len(scores)), key=lambda ii: scores[ii], reverse=True)
                        best = [candidates[ii] for ii in ranked[: min(int(args.retrieval_top_k), len(ranked))]]
                        injected_idxs = [bm25_to_exp_idx[i] for i in best]
                        exps = [experiences[i] for i in injected_idxs]
            elif args.retrieval_backend == "hybrid":
                bm25, emb = retriever  # type: ignore[misc]
                bm25_scores = bm25.score(question)
                if embed_scores_chunk is not None:
                    emb_scores = embed_scores_chunk[j]
                else:
                    emb_scores = emb.score(question)
                if not bm25_scores or not emb_scores:
                    exps = []
                else:
                    q_tags = extract_tags(question) if args.retrieval_tag_filter else set()
                    q_triggers = extract_triggers(question) if args.retrieval_trigger_filter else set()
                    k0 = int(args.retrieval_top_k)
                    ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                    ranked_emb = sorted(range(len(emb_scores)), key=lambda i: emb_scores[i], reverse=True)
                    set_emb = set(ranked_emb[:k0])
                    intersection = [i for i in ranked_bm25[:k0] if i in set_emb]
                    if args.retrieval_tag_filter:
                        intersection = [i for i in intersection if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)]
                    if args.retrieval_trigger_filter:
                        intersection = filter_ranked_by_triggers(
                            intersection,
                            doc_triggers=retriever_doc_triggers,
                            query_triggers=q_triggers,
                            mode=str(args.retrieval_trigger_filter_mode),
                            k=int(k0),
                            backfill=bool(args.retrieval_trigger_backfill),
                        )
                    if not intersection:
                        exps = []
                    else:
                        injected_idxs = [bm25_to_exp_idx[i] for i in intersection[:k0]]
                        exps = [experiences[i] for i in injected_idxs]
            else:
                q_tags = extract_tags(question) if args.retrieval_tag_filter else set()
                q_triggers = extract_triggers(question) if args.retrieval_trigger_filter else set()
                if args.retrieval_backend == "embed" and embed_scores_chunk is not None:
                    scores = embed_scores_chunk[j]
                else:
                    scores = retriever.score(question)
                if args.retrieval_mmr_lambda is None:
                    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                else:
                    ranked = retriever.topk_mmr_from_scores(  # type: ignore[attr-defined]
                        scores,
                        k=min(int(args.retrieval_top_k), len(scores)),
                        lambda_mult=float(args.retrieval_mmr_lambda),
                    )
                if args.retrieval_tag_filter:
                    ranked = [i for i in ranked if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)]
                if args.retrieval_trigger_filter:
                    ranked = filter_ranked_by_triggers(
                        ranked,
                        doc_triggers=retriever_doc_triggers,
                        query_triggers=q_triggers,
                        mode=str(args.retrieval_trigger_filter_mode),
                        k=int(args.retrieval_top_k),
                        backfill=bool(args.retrieval_trigger_backfill),
                    )
                if not ranked:
                    exps = []
                elif args.retrieval_min_score is not None and scores[ranked[0]] < float(args.retrieval_min_score):
                    exps = []
                else:
                    injected_idxs = [bm25_to_exp_idx[i] for i in ranked[: min(int(args.retrieval_top_k), len(bm25_to_exp_idx))]]
                    exps = [experiences[i] for i in injected_idxs]
        else:
            exps = experiences

        schema_filtered_injected_idxs: list[int] = []
        if str(args.schema_filter_mode) != "off" and injected_idxs:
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
                else:
                    schema_filtered_injected_idxs.append(int(exp_i))
            injected_idxs = kept_idxs
            exps = kept_exps

        messages = build_solver_messages(
            question,
            exps,
            max_exps=int(args.max_exps),
            experience_prompt_format=str(args.experience_prompt_format),
            choice_labels=choice_labels,
        )
        if args.log_confidence:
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
        gt = str(sample.answer_key).upper() if sample.answer_key else None
        ok = (pred is not None) and (gt is not None) and (pred == gt)
        correct += int(ok)
        total += 1
        ans_start = answer_span_start(gen_ids, end_think_token_id=END_THINK_TOKEN_ID)
        ans_logprobs = logprobs[ans_start:] if logprobs else []
        ans_lp_sum = float(sum(ans_logprobs)) if ans_logprobs else None
        ans_lp_mean = (float(sum(ans_logprobs)) / float(len(ans_logprobs))) if ans_logprobs else None
        first_tok_conf = first_nonempty_token_confidence(loaded.tokenizer, gen_ids, logprobs, start=ans_start) if logprobs else None
        choice_conf = (
            choice_token_confidence(loaded.tokenizer, gen_ids, logprobs, start=ans_start, choice_labels=choice_labels)
            if logprobs
            else None
        )
        rows.append(
            {
                "arc_idx": int(sample.idx),
                "pred": pred,
                "gt": gt,
                "ok": bool(ok),
                **(
                    {
                        "answer_logprob_sum": ans_lp_sum,
                        "answer_logprob_mean": ans_lp_mean,
                        "answer_len": int(len(ans_logprobs)),
                        "answer_first_token_logprob": (float(first_tok_conf.logprob) if first_tok_conf else None),
                        "answer_choice_token_logprob": (float(choice_conf.logprob) if choice_conf else None),
                    }
                    if args.log_confidence
                    else {}
                ),
                **({"injected_idxs": injected_idxs} if args.log_injected else {}),
                **({"schema_filtered_injected_idxs": schema_filtered_injected_idxs} if schema_filtered_injected_idxs else {}),
            }
        )

        if out_path and args.save_every and int(args.save_every) > 0 and total % int(args.save_every) == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_partial(out_path)
        if args.gc_every and int(args.gc_every) > 0 and total % int(args.gc_every) == 0:
            gc.collect()
            torch.cuda.empty_cache()

    metrics = {"split": str(args.split), "eval_size": int(total), "accuracy": correct / max(total, 1)}
    print(json.dumps(metrics, indent=2))

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_partial(out_path)


if __name__ == "__main__":
    main()
