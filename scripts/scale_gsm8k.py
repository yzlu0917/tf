from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import sys

import numpy as np
import torch
from tqdm import tqdm
from transformers.utils import logging as hf_logging

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, load_experiences
from research_tfgrpo.gsm8k import extract_last_int, load_gsm8k_split
from research_tfgrpo.modeling import (
    DigitsOnlyAfterThinkProcessor,
    ForceCloseThinkProcessor,
    decode,
    digits_only_allowed_token_ids,
    generate,
    load_model,
)
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.retrieval_embed import EmbeddingIndex
from research_tfgrpo.retrieval_rerank import Qwen3RerankerIndex
from research_tfgrpo.tags import allow_doc_for_query, extract_tags


hf_logging.set_verbosity_error()

END_THINK_TOKEN_ID = 151668  # Qwen3 </think>
STOP_AFTER_TOKENS = 32


def extract_answer_from_gen(tokenizer, gen_ids: list[int]) -> int | None:
    if END_THINK_TOKEN_ID in gen_ids:
        ids = gen_ids[gen_ids.index(END_THINK_TOKEN_ID) + 1 :]
        text = decode(tokenizer, ids, skip_special_tokens=True)
    else:
        text = decode(tokenizer, gen_ids, skip_special_tokens=True)
    return extract_last_int(text)


def build_solver_messages(question: str, experiences: list[Experience], *, max_exps: int) -> list[dict[str, str]]:
    exps = experiences[-max_exps:] if max_exps > 0 else []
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


def _parse_int_list(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    out = []
    for p in parts:
        out.append(int(p))
    return out


@dataclass(frozen=True)
class Condition:
    name: str
    mode: str  # none|inject_all|random_k|retrieval_k
    use_filtered: bool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--eval_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument(
        "--library_shuffle_seed",
        type=int,
        default=None,
        help="If set, shuffle raw/filtered libraries once before taking prefixes for different |E|.",
    )
    parser.add_argument(
        "--max_think_tokens",
        type=int,
        default=0,
        help="If >0, bias the model to emit </think> after this many tokens since <think>.",
    )
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--digits_only_after_think", action="store_true", default=False)
    parser.add_argument("--raw_experiences_json", type=str, required=True)
    parser.add_argument("--filtered_experiences_json", type=str, default=None)
    parser.add_argument("--library_sizes", type=str, default="0,5,10,20,50,100")
    parser.add_argument("--max_exps", type=int, default=None, help="If set, cap injected experiences to this many.")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--retrieval_min_score", type=float, default=None)
    parser.add_argument(
        "--retrieval_tag_filter",
        action="store_true",
        default=False,
        help="If set, only inject tagged experiences when their tags match the question (lightweight trigger gating).",
    )
    parser.add_argument(
        "--retrieval_dedup",
        action="store_true",
        default=False,
        help="Deduplicate experiences by canonicalized text for BM25 + top-k selection (helps when the library contains duplicates).",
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
    parser.add_argument(
        "--retrieval_mmr_lambda",
        type=float,
        default=None,
        help="If set (0-1), use MMR to select a diverse top-k (relevance vs redundancy tradeoff).",
    )
    parser.add_argument("--log_prompt_tokens", action="store_true", default=False)
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Comma-separated subset of condition names to run (e.g. none,inject_all_raw,retrieval_k_raw).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="If set and --out_json exists, resume and only run missing (|E|, condition) pairs; errors if args mismatch.",
    )
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    library_sizes = _parse_int_list(args.library_sizes)

    loaded = load_model(args.model_path)

    digits_allowed: list[int] | None = None
    if args.digits_only_after_think:
        digits_allowed = digits_only_allowed_token_ids(loaded.tokenizer)
    dataset = [s for s in load_gsm8k_split(args.split) if s.answer_int is not None]
    random.shuffle(dataset)
    dataset = dataset[: args.eval_size]

    raw_exps = load_experiences(args.raw_experiences_json)
    filt_exps = load_experiences(args.filtered_experiences_json) if args.filtered_experiences_json else []
    if args.library_shuffle_seed is not None:
        rng = random.Random(int(args.library_shuffle_seed))
        rng.shuffle(raw_exps)
        if filt_exps:
            rng.shuffle(filt_exps)

    conditions: list[Condition] = [
        Condition(name="none", mode="none", use_filtered=False),
        Condition(name="inject_all_raw", mode="inject_all", use_filtered=False),
        Condition(name="random_k_raw", mode="random_k", use_filtered=False),
        Condition(name="retrieval_k_raw", mode="retrieval_k", use_filtered=False),
    ]
    if filt_exps:
        conditions.extend(
            [
                Condition(name="inject_all_filtered", mode="inject_all", use_filtered=True),
                Condition(name="random_k_filtered", mode="random_k", use_filtered=True),
                Condition(name="retrieval_k_filtered", mode="retrieval_k", use_filtered=True),
            ]
        )

    if args.conditions:
        available = sorted({c.name for c in conditions})
        wanted = {c.strip() for c in args.conditions.split(",") if c.strip()}
        conditions = [c for c in conditions if c.name in wanted]
        if not conditions:
            raise SystemExit(f"--conditions filtered out all conditions; available={available}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    done: set[tuple[int, str]] = set()
    baseline_cache_row: dict | None = None
    empty_cache_row: dict | None = None
    if args.resume and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing_args = existing.get("args")
        if isinstance(existing_args, dict):
            cur_args = dict(vars(args))
            existing_args = dict(existing_args)
            cur_args.pop("out_json", None)
            existing_args.pop("out_json", None)
            cur_args.pop("resume", None)
            existing_args.pop("resume", None)
            if existing_args != cur_args:
                raise SystemExit(
                    "--resume requires matching args (excluding --out_json); "
                    f"existing args differ from current args at: {out_path}"
                )
        existing_results = existing.get("results", [])
        if isinstance(existing_results, list):
            results = list(existing_results)
            for row in results:
                try:
                    done.add((int(row["library_size"]), str(row["condition"])))
                except Exception:
                    continue
            for row in results:
                if str(row.get("condition")) == "none":
                    baseline_cache_row = dict(row)
                    break
            for row in results:
                if int(row.get("library_size", -1)) == 0:
                    empty_cache_row = dict(row)
                    break

    for L in library_sizes:
        raw_L = raw_exps[: max(L, 0)]
        filt_L = filt_exps[: max(L, 0)] if filt_exps else []

        raw_retriever = None
        raw_retriever_to_exp_idx: list[int] = []
        raw_doc_tags: list[set[str]] = []
        if raw_L:
            if args.retrieval_dedup:
                texts: list[str] = []
                seen: set[str] = set()
                for i, e in enumerate(raw_L):
                    key = canonicalize_experience_text(e.text)
                    if key in seen:
                        continue
                    seen.add(key)
                    texts.append(e.text)
                    raw_retriever_to_exp_idx.append(i)
            else:
                texts = [e.text for e in raw_L]
                raw_retriever_to_exp_idx = list(range(len(raw_L)))
            raw_doc_tags = [extract_tags(t) for t in texts]
            if args.retrieval_backend == "bm25":
                raw_retriever = BM25Index.from_texts(texts)
            elif args.retrieval_backend == "embed":
                if not args.embedding_model_path:
                    raise SystemExit("--embedding_model_path is required when --retrieval_backend=embed")
                query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
                raw_retriever = EmbeddingIndex.from_texts(
                    args.embedding_model_path,
                    texts,
                    device=str(args.embedding_device),
                    batch_size=32,
                    query_prompt_name=query_prompt_name,
                    query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
                )
            elif args.retrieval_backend == "rerank":
                if not args.reranker_model_path:
                    raise SystemExit("--reranker_model_path is required when --retrieval_backend=rerank")
                raw_retriever = Qwen3RerankerIndex.from_texts(
                    args.reranker_model_path,
                    texts,
                    device=str(args.reranker_device),
                    batch_size=int(args.reranker_batch_size),
                    max_length=int(args.reranker_max_length),
                    instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
                )
            elif args.retrieval_backend == "bm25_rerank":
                if not args.reranker_model_path:
                    raise SystemExit("--reranker_model_path is required when --retrieval_backend=bm25_rerank")
                if args.retrieval_mmr_lambda is not None:
                    raise SystemExit("--retrieval_mmr_lambda is not supported for --retrieval_backend=bm25_rerank")
                raw_retriever = (
                    BM25Index.from_texts(texts),
                    Qwen3RerankerIndex.from_texts(
                        args.reranker_model_path,
                        texts,
                        device=str(args.reranker_device),
                        batch_size=int(args.reranker_batch_size),
                        max_length=int(args.reranker_max_length),
                        instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
                    ),
                )
            elif args.retrieval_backend == "hybrid":
                if not args.embedding_model_path:
                    raise SystemExit("--embedding_model_path is required when --retrieval_backend=hybrid")
                if args.retrieval_min_score is not None:
                    raise SystemExit("--retrieval_min_score is not supported for --retrieval_backend=hybrid")
                query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
                raw_retriever = (
                    BM25Index.from_texts(texts),
                    EmbeddingIndex.from_texts(
                        args.embedding_model_path,
                        texts,
                        device=str(args.embedding_device),
                        batch_size=32,
                        query_prompt_name=query_prompt_name,
                        query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
                    ),
                )
            else:
                raise SystemExit(f"unknown retrieval_backend: {args.retrieval_backend}")

        filt_retriever = None
        filt_retriever_to_exp_idx: list[int] = []
        filt_doc_tags: list[set[str]] = []
        if filt_L:
            if args.retrieval_dedup:
                texts = []
                seen = set()
                for i, e in enumerate(filt_L):
                    key = canonicalize_experience_text(e.text)
                    if key in seen:
                        continue
                    seen.add(key)
                    texts.append(e.text)
                    filt_retriever_to_exp_idx.append(i)
            else:
                texts = [e.text for e in filt_L]
                filt_retriever_to_exp_idx = list(range(len(filt_L)))
            filt_doc_tags = [extract_tags(t) for t in texts]
            if args.retrieval_backend == "bm25":
                filt_retriever = BM25Index.from_texts(texts)
            elif args.retrieval_backend == "embed":
                if not args.embedding_model_path:
                    raise SystemExit("--embedding_model_path is required when --retrieval_backend=embed")
                query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
                filt_retriever = EmbeddingIndex.from_texts(
                    args.embedding_model_path,
                    texts,
                    device=str(args.embedding_device),
                    batch_size=32,
                    query_prompt_name=query_prompt_name,
                    query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
                )
            elif args.retrieval_backend == "rerank":
                if not args.reranker_model_path:
                    raise SystemExit("--reranker_model_path is required when --retrieval_backend=rerank")
                filt_retriever = Qwen3RerankerIndex.from_texts(
                    args.reranker_model_path,
                    texts,
                    device=str(args.reranker_device),
                    batch_size=int(args.reranker_batch_size),
                    max_length=int(args.reranker_max_length),
                    instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
                )
            elif args.retrieval_backend == "bm25_rerank":
                if not args.reranker_model_path:
                    raise SystemExit("--reranker_model_path is required when --retrieval_backend=bm25_rerank")
                if args.retrieval_mmr_lambda is not None:
                    raise SystemExit("--retrieval_mmr_lambda is not supported for --retrieval_backend=bm25_rerank")
                filt_retriever = (
                    BM25Index.from_texts(texts),
                    Qwen3RerankerIndex.from_texts(
                        args.reranker_model_path,
                        texts,
                        device=str(args.reranker_device),
                        batch_size=int(args.reranker_batch_size),
                        max_length=int(args.reranker_max_length),
                        instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
                    ),
                )
            elif args.retrieval_backend == "hybrid":
                if not args.embedding_model_path:
                    raise SystemExit("--embedding_model_path is required when --retrieval_backend=hybrid")
                if args.retrieval_min_score is not None:
                    raise SystemExit("--retrieval_min_score is not supported for --retrieval_backend=hybrid")
                query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
                filt_retriever = (
                    BM25Index.from_texts(texts),
                    EmbeddingIndex.from_texts(
                        args.embedding_model_path,
                        texts,
                        device=str(args.embedding_device),
                        batch_size=32,
                        query_prompt_name=query_prompt_name,
                        query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
                    ),
                )
            else:
                raise SystemExit(f"unknown retrieval_backend: {args.retrieval_backend}")

        for cond in conditions:
            if (int(L), str(cond.name)) in done:
                continue

            correct = 0
            total = 0
            prompt_tokens_sum = 0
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
                    DigitsOnlyAfterThinkProcessor(end_think_token_id=END_THINK_TOKEN_ID, allowed_token_ids=digits_allowed)
                )

            # Optimization: baseline (no experiences) does not depend on |E|; compute once per run and reuse.
            if cond.mode == "none" and baseline_cache_row is not None:
                row = {**baseline_cache_row, "library_size": L, "condition": cond.name}
                results.append(row)
                print(json.dumps(row, ensure_ascii=False))
                out = {"args": vars(args), "results": results}
                out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                continue

            # Optimization: when the library slice is empty (|E|=0), all conditions are identical.
            # Compute once and reuse for the remaining conditions.
            if not raw_L and not filt_L and empty_cache_row is not None:
                row = {**empty_cache_row, "library_size": L, "condition": cond.name}
                results.append(row)
                print(json.dumps(row, ensure_ascii=False))
                out = {"args": vars(args), "results": results}
                out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                continue

            for sample in tqdm(dataset, desc=f"L={L} {cond.name}", leave=False):
                lib = filt_L if cond.use_filtered else raw_L
                retriever = filt_retriever if cond.use_filtered else raw_retriever
                retriever_to_exp_idx = filt_retriever_to_exp_idx if cond.use_filtered else raw_retriever_to_exp_idx
                doc_tags = filt_doc_tags if cond.use_filtered else raw_doc_tags

                if cond.mode == "none" or not lib:
                    injected = []
                    injected_limit = 0
                elif cond.mode == "inject_all":
                    injected = lib
                    injected_limit = len(lib)
                elif cond.mode == "random_k":
                    k = min(int(args.top_k), len(lib))
                    rng = random.Random((args.seed + 1) * 10_000_000 + L * 1000 + sample.idx)
                    injected = rng.sample(lib, k=k)
                    injected_limit = k
                elif cond.mode == "retrieval_k":
                    if retriever is None:
                        injected = []
                        injected_limit = 0
                    else:
                        if args.retrieval_backend == "bm25_rerank":
                            bm25, rerank = retriever
                            bm25_scores = bm25.score(sample.question)
                            if not bm25_scores:
                                injected = []
                                injected_limit = 0
                            else:
                                q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                                ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                                cand_k = min(int(args.bm25_candidate_k), len(ranked_bm25))
                                candidates = ranked_bm25[:cand_k]
                                if args.bm25_candidate_min_score is not None:
                                    candidates = [
                                        i for i in candidates if bm25_scores[i] >= float(args.bm25_candidate_min_score)
                                    ]
                                if args.retrieval_tag_filter:
                                    candidates = [
                                        i for i in candidates if allow_doc_for_query(doc_tags=doc_tags[i], query_tags=q_tags)
                                    ]
                                if not candidates:
                                    injected = []
                                    injected_limit = 0
                                else:
                                    rerank_scores = rerank.score_subset(sample.question, candidates)
                                    ranked_rerank = sorted(
                                        range(len(rerank_scores)), key=lambda j: rerank_scores[j], reverse=True
                                    )
                                    if not ranked_rerank:
                                        injected = []
                                        injected_limit = 0
                                    elif (
                                        args.retrieval_min_score is not None
                                        and rerank_scores[ranked_rerank[0]] < args.retrieval_min_score
                                    ):
                                        injected = []
                                        injected_limit = 0
                                    else:
                                        k = min(int(args.top_k), len(ranked_rerank))
                                        chosen = [candidates[j] for j in ranked_rerank[:k]]
                                        selected = [retriever_to_exp_idx[i] for i in chosen]
                                        injected = [lib[i] for i in selected]
                                        injected_limit = len(injected)
                        elif args.retrieval_backend == "hybrid":
                            if args.retrieval_mmr_lambda is not None:
                                raise SystemExit("--retrieval_mmr_lambda is not supported for --retrieval_backend=hybrid")
                            bm25, emb = retriever
                            bm25_scores = bm25.score(sample.question)
                            emb_scores = emb.score(sample.question)
                            if not bm25_scores or not emb_scores:
                                injected = []
                                injected_limit = 0
                            else:
                                q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                                k0 = min(int(args.top_k), len(bm25_scores), len(emb_scores))
                                ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                                ranked_emb = sorted(range(len(emb_scores)), key=lambda i: emb_scores[i], reverse=True)
                                set_emb = set(ranked_emb[:k0])
                                intersection = [i for i in ranked_bm25[:k0] if i in set_emb]
                                if args.retrieval_tag_filter:
                                    intersection = [
                                        i
                                        for i in intersection
                                        if allow_doc_for_query(doc_tags=doc_tags[i], query_tags=q_tags)
                                    ]
                                if not intersection:
                                    injected = []
                                    injected_limit = 0
                                else:
                                    selected = [retriever_to_exp_idx[i] for i in intersection[:k0]]
                                    injected = [lib[i] for i in selected]
                                    injected_limit = len(injected)
                        else:
                            q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                            scores = retriever.score(sample.question)
                            if args.retrieval_mmr_lambda is None:
                                ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                            else:
                                ranked = retriever.topk_mmr_from_scores(
                                    scores, k=min(int(args.top_k), len(scores)), lambda_mult=float(args.retrieval_mmr_lambda)
                                )
                            if args.retrieval_tag_filter:
                                ranked = [
                                    i for i in ranked if allow_doc_for_query(doc_tags=doc_tags[i], query_tags=q_tags)
                                ]
                            if not ranked:
                                injected = []
                                injected_limit = 0
                            elif args.retrieval_min_score is not None and scores[ranked[0]] < args.retrieval_min_score:
                                injected = []
                                injected_limit = 0
                            else:
                                k = min(int(args.top_k), len(ranked))
                                selected = [retriever_to_exp_idx[i] for i in ranked[:k]]
                                injected = [lib[i] for i in selected]
                                injected_limit = len(injected)
                else:
                    raise ValueError(f"unknown condition mode: {cond.mode}")

                max_exps = injected_limit if cond.mode == "inject_all" else int(args.top_k)
                if args.max_exps is not None:
                    max_exps = min(max_exps, int(args.max_exps))
                messages = build_solver_messages(sample.question, injected, max_exps=max_exps)
                if args.log_prompt_tokens:
                    prompt_ids = loaded.tokenizer.apply_chat_template(
                        messages, add_generation_prompt=True, return_tensors="pt"
                    )
                    prompt_tokens_sum += int(prompt_ids.shape[1])
                gen_ids = generate(
                    loaded,
                    messages=messages,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    logits_processor=logits_processor,
                    stop_after_token_id=END_THINK_TOKEN_ID,
                    stop_after_token_count=STOP_AFTER_TOKENS,
                )
                pred = extract_answer_from_gen(loaded.tokenizer, gen_ids)
                correct += int(pred == sample.answer_int)
                total += 1

            row = {
                "library_size": L,
                "condition": cond.name,
                "eval_size": total,
                "accuracy": correct / max(total, 1),
                "top_k": int(args.top_k),
                "max_exps": int(args.max_exps) if args.max_exps is not None else None,
                "n_injected": int(injected_limit),
            }
            if args.log_prompt_tokens:
                row["mean_prompt_tokens"] = float(prompt_tokens_sum) / max(total, 1)
            results.append(row)
            print(json.dumps(row, ensure_ascii=False))

            if not raw_L and not filt_L and empty_cache_row is None:
                empty_cache_row = {**row}
            if cond.mode == "none" and baseline_cache_row is None:
                baseline_cache_row = {**row}

            out = {"args": vars(args), "results": results}
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # final write already done incrementally


if __name__ == "__main__":
    main()
