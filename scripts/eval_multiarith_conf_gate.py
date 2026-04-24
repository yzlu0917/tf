from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter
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
from research_tfgrpo.confidence import answer_span_start, first_nonempty_token_confidence
from research_tfgrpo.modeling import (
    DigitsOnlyAfterThinkProcessor,
    ForceCloseThinkProcessor,
    digits_only_allowed_token_ids,
    decode,
    generate,
    generate_with_logprobs,
    load_model,
)
from research_tfgrpo.multiarith import load_multiarith_split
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


def extract_answer_from_gen(tokenizer, gen_ids: list[int]) -> int | None:
    if END_THINK_TOKEN_ID in gen_ids:
        ids = gen_ids[gen_ids.index(END_THINK_TOKEN_ID) + 1 :]
        text = decode(tokenizer, ids, skip_special_tokens=True)
    else:
        text = decode(tokenizer, gen_ids, skip_special_tokens=True)
    import re

    ints = re.findall(r"[-+]?\d+", text)
    if not ints:
        return None
    try:
        return int(ints[-1])
    except Exception:
        return None


def build_solver_messages(
    question: str,
    experiences: list[Experience],
    *,
    max_exps: int = 32,
    experience_prompt_format: str = "plain",
) -> list[dict[str, str]]:
    exps = experiences[-max_exps:] if max_exps > 0 else []
    if exps:
        if experience_prompt_format == "if_then_v2":
            exp_block = "\n".join(f"- {format_if_then(e.text, experience_triggers(e))}" for e in exps)
            preamble = (
                "You solve math word problems. Use the following learned experiences as guidelines.\n"
                "Each experience may include an IF condition. Only apply an experience if its IF condition is satisfied "
                "by the problem; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "schema_v1":
            exp_block = "\n".join(f"- {format_schema_v1(e)}" for e in exps)
            preamble = (
                "You solve math word problems. Use the following learned experiences as guidelines.\n"
                "Each experience may include WHEN/NOT conditions. Apply an experience only when its conditions match "
                "the problem; otherwise ignore it.\n"
            )
        elif experience_prompt_format == "exemplar_v1":
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = (
                "You solve math word problems. Use the following solved examples as reference.\n"
                "Do NOT copy their answers blindly; use them to learn patterns and apply them to the new problem.\n"
            )
        else:
            exp_block = "\n".join(f"- {e.text}" for e in exps)
            preamble = "You solve math word problems. Use the following learned experiences as guidelines.\n"
        system = (
            preamble
            + f"{exp_block}\n\n"
            + "Think concisely inside <think>...</think> (1-2 sentences). ALWAYS include the closing tag </think>. "
            + "Then output ONLY the final integer answer."
        )
    else:
        system = (
            "Solve the math word problem. Think concisely inside <think>...</think> (1-2 sentences). "
            "ALWAYS include the closing tag </think>. Then output ONLY the final integer answer."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def build_reflection_messages(question: str, baseline_pred: int | None) -> list[dict[str, str]]:
    system = (
        "You are revising a previous attempt on a math word problem. "
        "Recompute carefully from the problem statement, do not trust the previous answer blindly. "
        "Think concisely inside <think>...</think> (1-2 sentences). "
        "ALWAYS include the closing tag </think>. Then output ONLY the final integer answer."
    )
    prev = "None" if baseline_pred is None else str(int(baseline_pred))
    user = (
        f"Problem:\n{question}\n\n"
        f"Previous answer: {prev}\n"
        "The previous answer may be wrong. Re-solve from scratch and output the corrected final integer."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_verifier_messages(
    question: str,
    baseline_pred: int | None,
    revised_pred: int | None,
) -> list[dict[str, str]]:
    system = (
        "You are verifying two candidate answers to a math word problem. "
        "Return ONLY one token: YES or NO. "
        "Output YES if the revised answer is more likely correct than the baseline answer; otherwise output NO."
    )
    base = "None" if baseline_pred is None else str(int(baseline_pred))
    rev = "None" if revised_pred is None else str(int(revised_pred))
    user = (
        f"Problem:\n{question}\n\n"
        f"Baseline answer: {base}\n"
        f"Revised answer: {rev}\n\n"
        "Is the revised answer more likely correct than the baseline answer? Reply YES or NO only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_verifier_verdict(tokenizer, gen_ids: list[int]) -> tuple[bool | None, str]:
    text = decode(tokenizer, gen_ids, skip_special_tokens=True).strip()
    import re

    m = re.search(r"\b(YES|NO)\b", text.upper())
    if not m:
        return None, text
    return (m.group(1) == "YES"), text


def majority_vote(preds: list[int | None]) -> int | None:
    votes = [int(p) for p in preds if p is not None]
    if not votes:
        return None
    cnt = Counter(votes)
    best = max(cnt.values())
    tied = {k for k, v in cnt.items() if v == best}
    for p in preds:
        if p is not None and int(p) in tied:
            return int(p)
    return int(votes[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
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
    parser.add_argument(
        "--baseline_second_pass_prompt",
        type=str,
        default="same",
        choices=["same", "reflect", "self_consistency", "verifier"],
        help=(
            "Only used when --second_pass_mode=baseline. "
            "'same' retries the original baseline prompt; "
            "'reflect' retries with a non-memory reflection prompt that includes the previous answer; "
            "'self_consistency' runs sampled baseline retries and uses majority vote; "
            "'verifier' compares baseline-only retry vs baseline using a YES/NO verifier call."
        ),
    )
    parser.add_argument("--baseline_sc_samples", type=int, default=5)
    parser.add_argument("--baseline_sc_temperature", type=float, default=0.7)
    parser.add_argument("--baseline_sc_top_p", type=float, default=0.95)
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
    parser.add_argument(
        "--blacklist_json",
        type=str,
        default=None,
        help=(
            "Optional JSON list of toxic experience texts. If any retrieved doc matches (after canonicalization), "
            "skip injection and fall back to the baseline prediction."
        ),
    )
    parser.add_argument(
        "--embedding_model_path",
        type=str,
        default=None,
        help="Embedding model path for --retrieval_backend=embed (e.g. models/Qwen3-Embedding-0.6B).",
    )
    parser.add_argument("--embedding_device", type=str, default="cuda")
    parser.add_argument("--embedding_query_prompt_name", type=str, default="query")
    parser.add_argument("--embedding_query_prompt", type=str, default=None)
    parser.add_argument(
        "--reranker_model_path",
        type=str,
        default=None,
        help="Reranker model path for --retrieval_backend=rerank (e.g. models/Qwen3-Reranker-0.6B).",
    )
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
        help="Baseline run JSON that includes per-row confidence (e.g. output of scripts/eval_multiarith.py --log_confidence).",
    )
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--conf_percentile", type=float, default=None)
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--choose_by_confidence", action="store_true", default=False)
    parser.add_argument(
        "--choose_margin",
        type=float,
        default=0.0,
        help="Only with --choose_by_confidence: require second_conf >= base_conf + choose_margin to select second pass.",
    )
    parser.add_argument("--log_second_pass_confidence", action="store_true", default=False)
    parser.add_argument(
        "--max_think_tokens",
        type=int,
        default=0,
        help="If >0, bias the model to emit </think> after this many tokens since <think>.",
    )
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--digits_only_after_think", action="store_true", default=False)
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
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    if (args.conf_threshold is None) == (args.conf_percentile is None):
        raise SystemExit("exactly one of --conf_threshold or --conf_percentile must be set")
    if args.second_pass_mode == "inject" and not args.experiences_json:
        raise SystemExit("--experiences_json is required when --second_pass_mode=inject")
    if args.choose_by_confidence and not args.log_second_pass_confidence:
        raise SystemExit("--choose_by_confidence requires --log_second_pass_confidence")
    if args.choose_by_confidence and args.second_pass_mode != "inject":
        raise SystemExit("--choose_by_confidence is only supported for --second_pass_mode=inject")
    if args.choose_by_confidence and str(args.conf_key) not in {"answer_logprob_sum", "answer_logprob_mean", "answer_first_token_logprob"}:
        raise SystemExit(
            "--choose_by_confidence only supports --conf_key in {answer_logprob_sum, answer_logprob_mean, answer_first_token_logprob}"
        )
    if int(args.baseline_sc_samples) < 1:
        raise SystemExit("--baseline_sc_samples must be >= 1")
    if (
        args.second_pass_mode == "baseline"
        and str(args.baseline_second_pass_prompt) == "self_consistency"
        and args.log_second_pass_confidence
    ):
        raise SystemExit(
            "--log_second_pass_confidence is not supported with --baseline_second_pass_prompt=self_consistency"
        )

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    base = json.loads(Path(args.baseline_conf_json).read_text(encoding="utf-8"))
    base_rows = list(base.get("rows", []))
    if not base_rows:
        raise SystemExit(f"missing rows in {args.baseline_conf_json}")
    if "multiarith_idx" not in base_rows[0]:
        raise SystemExit("baseline_conf_json must contain rows with 'multiarith_idx'")

    dataset = [s for s in load_multiarith_split(args.split) if s.answer_int is not None]
    random.shuffle(dataset)
    dataset = dataset[: int(args.eval_size)]
    ids = [int(s.idx) for s in dataset]

    base_by_id = {int(r["multiarith_idx"]): r for r in base_rows}
    missing = [i for i in ids if i not in base_by_id]
    if missing:
        raise SystemExit(
            f"baseline_conf_json does not cover the current eval slice: missing {len(missing)} ids (first={missing[0]})"
        )
    base_rows = [base_by_id[i] for i in ids]

    conf_list: list[float] = []
    for r in base_rows:
        v = r.get(args.conf_key)
        if v is None:
            conf_list.append(float("nan"))
            continue
        try:
            fv = float(v)
        except Exception:
            conf_list.append(float("nan"))
            continue
        conf_list.append(fv if np.isfinite(fv) else float("nan"))
    conf_vals = np.array(conf_list, dtype=float)
    if args.conf_threshold is None:
        thr = float(np.nanpercentile(conf_vals, float(args.conf_percentile)))
    else:
        thr = float(args.conf_threshold)
    if not np.isfinite(thr):
        raise SystemExit(f"no finite baseline confidence values in {args.baseline_conf_json} for key={args.conf_key!r}")

    def gate_trigger(conf: float) -> bool:
        if not np.isfinite(conf):
            return args.inject_when == "lt"
        if args.inject_when == "lt":
            return conf < thr
        return conf > thr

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

    def write_partial(
        out_path: Path,
        *,
        rows: list[dict],
        total: int,
        correct: int,
        injected: int,
        second_pass_calls: int,
        blocked_by_blacklist: int,
    ) -> None:
        metrics = {
            "split": str(args.split),
            "eval_size": int(total),
            "accuracy": correct / max(total, 1),
            "injected": int(injected),
            "inject_frac": injected / max(total, 1),
            "second_pass_calls": int(second_pass_calls),
            "second_pass_calls_per_query": second_pass_calls / max(total, 1),
            "calls_per_query": 1.0 + (second_pass_calls / max(total, 1)),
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

    retriever = None
    bm25_to_exp_idx: list[int] = []
    retriever_doc_tags: list[set[str]] = []
    retriever_doc_triggers: list[set[str]] = []
    texts: list[str] = []
    if args.second_pass_mode == "inject" and experiences and int(args.retrieval_top_k) > 0:
        if args.retrieval_dedup:
            seen: set[str] = set()
            for i, e in enumerate(experiences):
                key = canonicalize_experience_text(e.text)
                if key in seen:
                    continue
                seen.add(key)
                texts.append(experience_index_text(e))
                bm25_to_exp_idx.append(i)
                retriever_doc_tags.append(experience_tags(e))
                if args.retrieval_trigger_filter:
                    retriever_doc_triggers.append(experience_triggers(e))
        else:
            texts = [experience_index_text(e) for e in experiences]
            bm25_to_exp_idx = list(range(len(experiences)))
            retriever_doc_tags = [experience_tags(e) for e in experiences]
            retriever_doc_triggers = [experience_triggers(e) for e in experiences] if args.retrieval_trigger_filter else []

        if args.retrieval_backend == "bm25":
            retriever = BM25Index.from_texts(texts)
        elif args.retrieval_backend == "embed":
            if not args.embedding_model_path:
                raise SystemExit("--embedding_model_path is required when --retrieval_backend=embed")
            query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
            retriever = EmbeddingIndex.from_texts(
                str(args.embedding_model_path),
                texts,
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
                texts,
                device=str(args.reranker_device),
                batch_size=int(args.reranker_batch_size),
                max_length=int(args.reranker_max_length),
                instruction=str(args.reranker_instruction) if args.reranker_instruction else None,
            )
        elif args.retrieval_backend == "bm25_rerank":
            if not args.reranker_model_path:
                raise SystemExit("--reranker_model_path is required when --retrieval_backend=bm25_rerank")
            retriever = (
                BM25Index.from_texts(texts),
                Qwen3RerankerIndex.from_texts(
                    str(args.reranker_model_path),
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
            bm25 = BM25Index.from_texts(texts)
            query_prompt_name = str(args.embedding_query_prompt_name) if args.embedding_query_prompt_name else None
            emb = EmbeddingIndex.from_texts(
                str(args.embedding_model_path),
                texts,
                device=str(args.embedding_device),
                batch_size=32,
                query_prompt_name=query_prompt_name,
                query_prompt=str(args.embedding_query_prompt) if args.embedding_query_prompt else None,
            )
            retriever = (bm25, emb)
        else:
            raise SystemExit(f"unknown retrieval_backend: {args.retrieval_backend}")

    digits_allowed = None
    if args.digits_only_after_think:
        digits_allowed = digits_only_allowed_token_ids(loaded.tokenizer)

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

    correct = 0
    total = 0
    injected = 0
    second_pass_calls = 0
    blocked_by_blacklist = 0
    rows: list[dict] = []
    out_path = Path(args.out_json)
    start_at = 0
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        prev_rows = list(prev.get("rows", []))
        if len(prev_rows) > len(dataset):
            raise SystemExit(f"--resume: existing rows ({len(prev_rows)}) exceed eval_size ({len(dataset)})")
        for i, r in enumerate(prev_rows):
            if dataset[i].idx != r.get("multiarith_idx"):
                raise SystemExit(
                    f"--resume mismatch at i={i}: dataset multiarith_idx={dataset[i].idx} vs out_json multiarith_idx={r.get('multiarith_idx')}"
                )
        rows = prev_rows
        total = len(rows)
        correct = sum(1 for r in rows if r.get("ok"))
        injected = sum(1 for r in rows if r.get("did_second_pass"))
        second_pass_calls = int(prev.get("metrics", {}).get("second_pass_calls", injected))
        blocked_by_blacklist = sum(1 for r in rows if r.get("blocked_by_blacklist"))
        start_at = total

    end_at = len(dataset)
    if args.max_steps and int(args.max_steps) > 0:
        end_at = min(end_at, start_at + int(args.max_steps))
    iterable = dataset[start_at:end_at]
    if not args.no_tqdm:
        iterable = tqdm(iterable, desc="eval", total=len(dataset), initial=start_at)

    embed_scores_chunk: list[list[float]] | None = None
    if (
        args.second_pass_mode == "inject"
        and experiences
        and retriever is not None
        and int(args.retrieval_top_k) > 0
        and args.retrieval_backend in {"embed", "hybrid"}
        and len(dataset[start_at:end_at]) > 0
    ):
        chunk_questions = [s.question for s in dataset[start_at:end_at]]
        if args.retrieval_backend == "embed":
            embed_scores_chunk = retriever.score_many(chunk_questions)  # type: ignore[attr-defined]
        else:
            bm25, emb = retriever  # type: ignore[misc]
            embed_scores_chunk = emb.score_many(chunk_questions)

    for j, (sample, base_row) in enumerate(zip(iterable, base_rows[start_at:end_at], strict=True)):
        if int(sample.idx) != int(base_row["multiarith_idx"]):
            raise SystemExit(
                f"baseline ordering mismatch at j={j}: dataset multiarith_idx={sample.idx} vs baseline multiarith_idx={base_row['multiarith_idx']}"
            )

        base_pred = base_row.get("pred")
        base_ok = bool(base_row.get("ok"))
        v = base_row.get(args.conf_key)
        if v is None:
            conf = float("nan")
        else:
            try:
                conf = float(v)
            except Exception:
                conf = float("nan")

        do_second_pass = gate_trigger(conf)
        blocked = False
        used_injected_idxs: list[int] = []
        schema_filtered_injected_idxs: list[int] = []
        second_pred = None
        second_ok = None
        second_conf = None
        second_logprobs: list[float] = []
        sc_preds: list[int | None] = []
        verifier_accept_second: bool | None = None
        verifier_parse_ok: bool | None = None
        verifier_raw_text: str | None = None

        if do_second_pass:
            if args.second_pass_mode == "baseline":
                exps: list[Experience] = []
            else:
                exps = []
                if experiences and retriever is not None and int(args.retrieval_top_k) > 0:
                    if args.retrieval_backend == "bm25_rerank":
                        bm25, rerank = retriever
                        bm25_scores = bm25.score(sample.question)
                        if bm25_scores:
                            q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                            q_triggers = extract_triggers(sample.question) if args.retrieval_trigger_filter else set()
                            ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                            cand_k = min(int(args.bm25_candidate_k), len(ranked_bm25))
                            candidates = ranked_bm25[:cand_k]
                            if args.bm25_candidate_min_score is not None:
                                candidates = [
                                    i for i in candidates if bm25_scores[i] >= float(args.bm25_candidate_min_score)
                                ]
                            if args.retrieval_tag_filter:
                                candidates = [
                                    i
                                    for i in candidates
                                    if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)
                                ]
                            if args.retrieval_trigger_filter:
                                candidates = filter_ranked_by_triggers(
                                    candidates,
                                    doc_triggers=retriever_doc_triggers,
                                    query_triggers=q_triggers,
                                    mode=str(args.retrieval_trigger_filter_mode),
                                    k=int(args.retrieval_top_k),
                                    backfill=bool(args.retrieval_trigger_backfill),
                                )
                            if candidates:
                                rerank_scores = rerank.score_subset(sample.question, candidates)
                                ranked_rerank = sorted(range(len(rerank_scores)), key=lambda j: rerank_scores[j], reverse=True)
                                if ranked_rerank and (
                                    args.retrieval_min_score is None
                                    or rerank_scores[ranked_rerank[0]] >= float(args.retrieval_min_score)
                                ):
                                    chosen = [candidates[j] for j in ranked_rerank[: int(args.retrieval_top_k)]]
                                    used_injected_idxs = [bm25_to_exp_idx[i] for i in chosen]
                                    exps = [experiences[i] for i in used_injected_idxs]
                    elif args.retrieval_backend == "hybrid":
                        bm25, emb = retriever
                        bm25_scores = bm25.score(sample.question)
                        emb_scores = embed_scores_chunk[j] if embed_scores_chunk is not None else emb.score(sample.question)
                        if bm25_scores and emb_scores:
                            q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                            q_triggers = extract_triggers(sample.question) if args.retrieval_trigger_filter else set()
                            k0 = min(int(args.retrieval_top_k), len(bm25_scores), len(emb_scores))
                            ranked_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
                            ranked_emb = sorted(range(len(emb_scores)), key=lambda i: emb_scores[i], reverse=True)
                            set_emb = set(ranked_emb[:k0])
                            intersection = [i for i in ranked_bm25[:k0] if i in set_emb]
                            if args.retrieval_tag_filter:
                                intersection = [
                                    i
                                    for i in intersection
                                    if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)
                                ]
                            if args.retrieval_trigger_filter:
                                intersection = filter_ranked_by_triggers(
                                    intersection,
                                    doc_triggers=retriever_doc_triggers,
                                    query_triggers=q_triggers,
                                    mode=str(args.retrieval_trigger_filter_mode),
                                    k=int(k0),
                                    backfill=bool(args.retrieval_trigger_backfill),
                                )
                            if intersection:
                                used_injected_idxs = [bm25_to_exp_idx[i] for i in intersection[:k0]]
                                exps = [experiences[i] for i in used_injected_idxs]
                    else:
                        q_tags = extract_tags(sample.question) if args.retrieval_tag_filter else set()
                        q_triggers = extract_triggers(sample.question) if args.retrieval_trigger_filter else set()
                        if args.retrieval_backend == "embed" and embed_scores_chunk is not None:
                            scores = embed_scores_chunk[j]
                        else:
                            scores = retriever.score(sample.question)
                        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                        if args.retrieval_tag_filter:
                            ranked = [
                                i for i in ranked if allow_doc_for_query(doc_tags=retriever_doc_tags[i], query_tags=q_tags)
                            ]
                        if args.retrieval_trigger_filter:
                            ranked = filter_ranked_by_triggers(
                                ranked,
                                doc_triggers=retriever_doc_triggers,
                                query_triggers=q_triggers,
                                mode=str(args.retrieval_trigger_filter_mode),
                                k=int(args.retrieval_top_k),
                                backfill=bool(args.retrieval_trigger_backfill),
                            )
                        if ranked and (args.retrieval_min_score is None or scores[ranked[0]] >= float(args.retrieval_min_score)):
                            used_injected_idxs = [
                                bm25_to_exp_idx[i]
                                for i in ranked[: min(int(args.retrieval_top_k), len(bm25_to_exp_idx))]
                            ]
                            exps = [experiences[i] for i in used_injected_idxs]

                if str(args.schema_filter_mode) != "off" and used_injected_idxs:
                    q_norm, q_tokens = prepare_query(sample.question)
                    kept: list[int] = []
                    for ii in used_injected_idxs:
                        exp = experiences[int(ii)]
                        if allow_experience_for_query(
                            exp,
                            query_norm=q_norm,
                            query_tokens=q_tokens,
                            mode=str(args.schema_filter_mode),
                            min_token_len=int(args.schema_filter_min_token_len),
                        ):
                            kept.append(int(ii))
                        else:
                            schema_filtered_injected_idxs.append(int(ii))
                    used_injected_idxs = kept
                    exps = [experiences[i] for i in used_injected_idxs]
                    if not exps:
                        do_second_pass = False

                if args.blacklist_json and used_injected_idxs:
                    for ii in used_injected_idxs:
                        key = canonicalize_experience_text(experiences[ii].text)
                        if key in blacklist:
                            blocked = True
                            blocked_by_blacklist += 1
                            do_second_pass = False
                            used_injected_idxs = []
                            exps = []
                            break

            if do_second_pass:
                injected += 1
                prompt_mode = str(args.baseline_second_pass_prompt)
                if args.second_pass_mode == "baseline" and prompt_mode == "self_consistency":
                    messages = build_solver_messages(sample.question, [], max_exps=0)
                    sc_n = max(1, int(args.baseline_sc_samples))
                    second_pass_calls += sc_n
                    for _ in range(sc_n):
                        gen_ids = generate(
                            loaded,
                            messages=messages,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=True,
                            temperature=float(args.baseline_sc_temperature),
                            top_p=float(args.baseline_sc_top_p),
                            logits_processor=logits_processor,
                            stop_after_token_id=END_THINK_TOKEN_ID,
                            stop_after_token_count=STOP_AFTER_TOKENS,
                        )
                        sc_preds.append(extract_answer_from_gen(loaded.tokenizer, gen_ids))
                    second_pred = majority_vote(sc_preds)
                    second_ok = second_pred == sample.answer_int
                    second_conf = None
                    second_logprobs = []
                else:
                    second_pass_calls += 1
                    if args.second_pass_mode == "baseline" and prompt_mode == "reflect":
                        messages = build_reflection_messages(sample.question, base_pred)
                    else:
                        messages = build_solver_messages(
                            sample.question,
                            exps,
                            max_exps=int(args.max_exps),
                            experience_prompt_format=str(args.experience_prompt_format),
                        )
                    if args.log_second_pass_confidence:
                        gen_ids, second_logprobs = generate_with_logprobs(
                            loaded,
                            messages=messages,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            logits_processor=logits_processor,
                            stop_after_token_id=END_THINK_TOKEN_ID,
                            stop_after_token_count=STOP_AFTER_TOKENS,
                        )
                    else:
                        gen_ids = generate(
                            loaded,
                            messages=messages,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            logits_processor=logits_processor,
                            stop_after_token_id=END_THINK_TOKEN_ID,
                            stop_after_token_count=STOP_AFTER_TOKENS,
                        )
                    second_pred = extract_answer_from_gen(loaded.tokenizer, gen_ids)
                    second_ok = second_pred == sample.answer_int
                    if args.log_second_pass_confidence and second_logprobs:
                        ans_start = answer_span_start(gen_ids, end_think_token_id=END_THINK_TOKEN_ID)
                        ans_logprobs = second_logprobs[ans_start:] if second_logprobs else []
                        ans_lp_sum = float(sum(ans_logprobs)) if ans_logprobs else None
                        ans_lp_mean = (float(sum(ans_logprobs)) / float(len(ans_logprobs))) if ans_logprobs else None
                        ans_len = int(len(ans_logprobs))
                        first_tok_conf = (
                            first_nonempty_token_confidence(loaded.tokenizer, gen_ids, second_logprobs, start=ans_start)
                            if second_logprobs
                            else None
                        )
                        second_conf = {
                            "answer_logprob_sum": ans_lp_sum,
                            "answer_logprob_mean": ans_lp_mean,
                            "answer_len": ans_len,
                            "answer_first_token_logprob": (float(first_tok_conf.logprob) if first_tok_conf else None),
                        }.get(str(args.conf_key))
                    if args.second_pass_mode == "baseline" and prompt_mode == "verifier":
                        second_pass_calls += 1
                        verdict_ids = generate(
                            loaded,
                            messages=build_verifier_messages(sample.question, base_pred, second_pred),
                            max_new_tokens=64,
                            do_sample=False,
                            stop_after_token_id=END_THINK_TOKEN_ID,
                            stop_after_token_count=8,
                            enable_thinking=False,
                        )
                        verdict, verifier_raw_text = parse_verifier_verdict(loaded.tokenizer, verdict_ids)
                        verifier_parse_ok = verdict is not None
                        verifier_accept_second = bool(verdict) if verdict is not None else False

        use_second = bool(do_second_pass)
        if args.second_pass_mode == "baseline" and str(args.baseline_second_pass_prompt) == "verifier" and do_second_pass:
            use_second = bool(verifier_accept_second)
        if args.choose_by_confidence and do_second_pass:
            if second_conf is None:
                use_second = False
            else:
                use_second = (
                    True
                    if not np.isfinite(conf)
                    else float(second_conf) >= (float(conf) + float(args.choose_margin))
                )

        final_pred = second_pred if use_second else base_pred
        final_ok = bool(second_ok) if use_second else base_ok

        correct += int(final_ok)
        total += 1

        rows.append(
            {
                "multiarith_idx": sample.idx,
                "pred": final_pred,
                "gt": sample.answer_int,
                "ok": final_ok,
                "base_pred": base_pred,
                "base_ok": base_ok,
                "base_conf": (float(conf) if np.isfinite(conf) else None),
                "did_second_pass": bool(do_second_pass),
                "second_pass_mode": str(args.second_pass_mode),
                "baseline_second_pass_prompt": str(args.baseline_second_pass_prompt),
                **(
                    {
                        "baseline_sc_samples": int(args.baseline_sc_samples),
                        "baseline_sc_temperature": float(args.baseline_sc_temperature),
                        "baseline_sc_top_p": float(args.baseline_sc_top_p),
                        "baseline_sc_votes": sc_preds,
                        "baseline_sc_valid_votes": int(sum(1 for p in sc_preds if p is not None)),
                    }
                    if (args.second_pass_mode == "baseline" and str(args.baseline_second_pass_prompt) == "self_consistency")
                    else {}
                ),
                **(
                    {
                        "baseline_verifier_accept_second": bool(verifier_accept_second),
                        "baseline_verifier_decision": ("YES" if verifier_accept_second else "NO"),
                        "baseline_verifier_parse_ok": bool(verifier_parse_ok),
                        "baseline_verifier_raw": verifier_raw_text,
                    }
                    if (args.second_pass_mode == "baseline" and str(args.baseline_second_pass_prompt) == "verifier")
                    else {}
                ),
                "second_pred": second_pred,
                "second_ok": second_ok,
                "second_conf": second_conf,
                "blocked_by_blacklist": bool(blocked),
                "schema_filtered_injected_idxs": schema_filtered_injected_idxs,
                **({"chosen": ("second_pass" if use_second else "baseline")} if args.choose_by_confidence else {}),
                **({"injected_idxs": used_injected_idxs} if used_injected_idxs else {}),
            }
        )

        if args.save_every and args.save_every > 0 and total % int(args.save_every) == 0:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_partial(
                out_path,
                rows=rows,
                total=total,
                correct=correct,
                injected=injected,
                second_pass_calls=second_pass_calls,
                blocked_by_blacklist=blocked_by_blacklist,
            )
        if args.gc_every and args.gc_every > 0 and total % int(args.gc_every) == 0:
            gc.collect()
            torch.cuda.empty_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_partial(
        out_path,
        rows=rows,
        total=total,
        correct=correct,
        injected=injected,
        second_pass_calls=second_pass_calls,
        blocked_by_blacklist=blocked_by_blacklist,
    )
    print(json.dumps(json.loads(out_path.read_text(encoding="utf-8"))["metrics"], indent=2))


if __name__ == "__main__":
    main()
