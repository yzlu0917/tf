from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers.utils import logging as hf_logging

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.experience import Experience, load_experiences
from research_tfgrpo.modeling import (
    DigitsOnlyAfterThinkProcessor,
    ForceCloseThinkProcessor,
    digits_only_allowed_token_ids,
    generate,
    load_model,
)
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.repro import build_run_meta
from research_tfgrpo.svamp import load_svamp_split
from scripts.eval_asdiv_conf_gate import END_THINK_TOKEN_ID, build_solver_messages, extract_answer_from_gen


hf_logging.set_verbosity_error()


def _load_dataset_map(dataset: str, split: str) -> tuple[str, dict[int, tuple[str, int | None]]]:
    if dataset == "svamp":
        samples = load_svamp_split(split)
        return "svamp_idx", {int(s.idx): (str(s.question), s.answer_int) for s in samples}
    if dataset == "asdiv":
        samples = load_asdiv_split(split)
        return "asdiv_idx", {int(s.idx): (str(s.question), s.answer_int) for s in samples}
    if dataset == "multiarith":
        samples = load_multiarith_split(split)
        return "multiarith_idx", {int(s.idx): (str(s.question), s.answer_int) for s in samples}
    raise ValueError(f"unsupported dataset: {dataset}")


def _to_int_list(v: object) -> list[int]:
    if not isinstance(v, list):
        return []
    out: list[int] = []
    for item in v:
        try:
            out.append(int(item))
        except Exception:
            continue
    return out


def _exp_id(exp: Experience, idx: int) -> str:
    return str((exp.meta or {}).get("id") or f"idx_{idx}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "asdiv", "multiarith"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--reference_json", type=str, required=True)
    parser.add_argument("--edited_experiences_json", type=str, required=True)
    parser.add_argument("--original_experiences_json", type=str, default=None)
    parser.add_argument("--fixed_injected_field", type=str, default="injected_idxs")
    parser.add_argument("--fallback_fixed_injected_field", type=str, default="schema_filtered_injected_idxs")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_exps", type=int, default=5)
    parser.add_argument(
        "--experience_prompt_format",
        type=str,
        default="schema_v1",
        choices=["plain", "if_then_v2", "schema_v1", "exemplar_v1"],
    )
    parser.add_argument("--max_think_tokens", type=int, default=0)
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--digits_only_after_think", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--gc_every", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--no_tqdm", action="store_true", default=False)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    idx_key, sample_map = _load_dataset_map(str(args.dataset), str(args.split))
    ref_obj = json.loads(Path(args.reference_json).read_text(encoding="utf-8"))
    ref_rows = list(ref_obj.get("rows") or [])
    if not ref_rows:
        raise SystemExit(f"empty rows in {args.reference_json}")

    original_exp_path = args.original_experiences_json
    if not original_exp_path:
        original_exp_path = (
            (((ref_obj.get("metrics") or {}).get("meta") or {}).get("files") or {}).get("experiences_json") or {}
        ).get("path")
    if not original_exp_path:
        raise SystemExit("--original_experiences_json is required when reference_json lacks meta.files.experiences_json.path")

    original_experiences = load_experiences(original_exp_path)
    edited_experiences = load_experiences(args.edited_experiences_json)

    edited_by_id: dict[str, tuple[int, Experience]] = {}
    for i, exp in enumerate(edited_experiences):
        edited_by_id[_exp_id(exp, i)] = (i, exp)

    loaded = load_model(args.model_path)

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

    repo_root = Path(__file__).resolve().parents[1]
    run_meta = build_run_meta(
        files={
            "code_script": str(Path(__file__).resolve()),
            "code_modeling": str(repo_root / "research_tfgrpo" / "modeling.py"),
            "reference_json": str(args.reference_json),
            "original_experiences_json": str(original_exp_path),
            "edited_experiences_json": str(args.edited_experiences_json),
        },
        extra={"args": vars(args)},
    )

    def write_partial(out_path: Path, *, rows: list[dict], total: int, correct: int, missing_fixed_total: int) -> None:
        metrics = {
            "dataset": str(args.dataset),
            "split": str(args.split),
            "eval_size": int(total),
            "accuracy": correct / max(total, 1),
            "injected": int(sum(1 for r in rows if r.get("did_second_pass"))),
            "inject_frac": sum(1 for r in rows if r.get("did_second_pass")) / max(total, 1),
            "second_pass_calls": int(sum(1 for r in rows if r.get("did_second_pass"))),
            "second_pass_calls_per_query": sum(1 for r in rows if r.get("did_second_pass")) / max(total, 1),
            "calls_per_query": 1.0 + (sum(1 for r in rows if r.get("did_second_pass")) / max(total, 1)),
            "fixed_retrieval": True,
            "missing_fixed_total": int(missing_fixed_total),
            "meta": run_meta,
        }
        out = {"metrics": metrics, "rows": rows}
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    rows: list[dict] = []
    total = 0
    correct = 0
    missing_fixed_total = 0
    out_path = Path(args.out_json)
    start_at = 0
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        rows = list(prev.get("rows") or [])
        total = len(rows)
        correct = sum(1 for r in rows if r.get("ok"))
        missing_fixed_total = int(prev.get("metrics", {}).get("missing_fixed_total", 0))
        start_at = total

    iterable = ref_rows[start_at:]
    if args.max_steps and int(args.max_steps) > 0:
        iterable = iterable[: int(args.max_steps)]
    if not args.no_tqdm:
        total_steps = len(ref_rows) if not (args.max_steps and int(args.max_steps) > 0) else start_at + len(iterable)
        iterable = tqdm(iterable, desc="fixed-replay", total=total_steps, initial=start_at)

    for j, ref_row in enumerate(iterable, start=start_at):
        idx = int(ref_row[idx_key])
        if idx not in sample_map:
            raise SystemExit(f"missing dataset sample for {idx_key}={idx}")
        question, gt = sample_map[idx]

        do_second_pass = bool(ref_row.get("did_second_pass"))
        ref_injected_idxs = _to_int_list(ref_row.get(args.fixed_injected_field))
        if not ref_injected_idxs:
            ref_injected_idxs = _to_int_list(ref_row.get(args.fallback_fixed_injected_field))

        fixed_exp_ids: list[str] = []
        edited_exp_positions: list[int] = []
        edited_prompt_exps: list[Experience] = []
        missing_fixed_ids: list[str] = []
        for orig_idx in ref_injected_idxs:
            if orig_idx < 0 or orig_idx >= len(original_experiences):
                missing_fixed_ids.append(f"orig_idx_{orig_idx}")
                continue
            exp = original_experiences[orig_idx]
            eid = _exp_id(exp, orig_idx)
            fixed_exp_ids.append(eid)
            mapped = edited_by_id.get(eid)
            if mapped is None:
                missing_fixed_ids.append(eid)
                continue
            pos, edited_exp = mapped
            edited_exp_positions.append(int(pos))
            edited_prompt_exps.append(edited_exp)

        if missing_fixed_ids:
            missing_fixed_total += len(missing_fixed_ids)

        second_pred = None
        second_ok = None
        if do_second_pass:
            messages = build_solver_messages(
                question,
                edited_prompt_exps,
                max_exps=int(args.max_exps),
                experience_prompt_format=str(args.experience_prompt_format),
            )
            gen_ids = generate(
                loaded,
                messages=messages,
                max_new_tokens=int(args.max_new_tokens),
                do_sample=False,
                logits_processor=logits_processor,
            )
            second_pred = extract_answer_from_gen(loaded.tokenizer, gen_ids)
            second_ok = bool(second_pred == gt) if gt is not None else None

        pred = second_pred if do_second_pass else ref_row.get("base_pred", ref_row.get("pred"))
        ok = bool(pred == gt) if gt is not None and pred is not None else bool(ref_row.get("base_ok", ref_row.get("ok")))

        row = {
            idx_key: idx,
            "pred": pred,
            "gt": gt,
            "ok": ok,
            "base_pred": ref_row.get("base_pred", ref_row.get("pred")),
            "base_ok": ref_row.get("base_ok", ref_row.get("ok")),
            "base_conf": ref_row.get("base_conf"),
            "did_second_pass": do_second_pass,
            "second_pred": second_pred,
            "second_ok": second_ok,
            "fixed_retrieval": True,
            "reference_injected_idxs": ref_injected_idxs,
            "fixed_exp_ids": fixed_exp_ids,
            "edited_injected_idxs": edited_exp_positions,
            "missing_fixed_ids": missing_fixed_ids,
        }
        rows.append(row)
        total += 1
        correct += int(bool(ok))

        if args.gc_every and int(args.gc_every) > 0 and (j + 1) % int(args.gc_every) == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if args.save_every and int(args.save_every) > 0 and len(rows) % int(args.save_every) == 0:
            write_partial(out_path, rows=rows, total=total, correct=correct, missing_fixed_total=missing_fixed_total)

    write_partial(out_path, rows=rows, total=total, correct=correct, missing_fixed_total=missing_fixed_total)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "n": total,
                "accuracy": correct / max(total, 1),
                "missing_fixed_total": missing_fixed_total,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
