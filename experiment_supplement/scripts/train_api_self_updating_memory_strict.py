#!/usr/bin/env python3
from __future__ import annotations

import atexit
import argparse
import dataclasses
import difflib
import json
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.experience import Experience, canonicalize_experience_text, save_experiences
from experiment_supplement.scoring import evaluate_test_suite, load_json, load_jsonl, load_scoring_config
from train_api_tfgrpo_memory import (
    _build_rollout_prompt,
    _current_memory_index,
    _distill_experience,
    _ensure_memory_id,
    _load_text,
    _merge_experience,
    _reward_key,
    _sample_rollout,
)
from train_api_self_updating_memory import (
    _append_jsonl,
    _candidate_summary,
    _memory_rows,
    _ops_breakdown,
    _write_heartbeat,
    _write_json,
    _write_jsonl,
)


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _experience_from_fields(
    *,
    content: str,
    kind: str,
    cues: list[str],
    source: dict[str, Any],
) -> Experience:
    cleaned_content = str(content).strip()
    cleaned_kind = str(kind or "rule").strip().lower() or "rule"
    cleaned_cues = [str(x).strip() for x in cues if str(x).strip()]
    return Experience(
        text=cleaned_content,
        source=source,
        kind=cleaned_kind,
        schema={"when": cleaned_cues, "then": cleaned_content, "tags": [cleaned_kind]},
        tags=[cleaned_kind],
        triggers=cleaned_cues[:4],
        meta={"applicability_cues": cleaned_cues},
    )


def _touch_experience(exp: Experience, *, epoch: int, support_count: int = 1) -> Experience:
    meta = dict(exp.meta or {})
    stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else {"used": 0, "help": 0, "hurt": 0, "neutral": 0}
    stats["used"] = int(stats.get("used", 0)) + int(max(1, support_count))
    meta["stats"] = stats
    meta["last_touched_epoch"] = int(epoch)
    meta["support_count"] = int(meta.get("support_count", 0)) + int(max(1, support_count))
    return dataclasses.replace(exp, meta=meta)


def _serialize_advantages_for_editor(epoch_advantages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(epoch_advantages, start=1):
        exp: Experience = item["experience"]
        rows.append(
            {
                "advantage_idx": idx,
                "sample_id": str(item.get("sample_id") or ""),
                "retrieved_memory_ids": list(item.get("retrieved_memory_ids") or []),
                "winner_score": float(item.get("winner_score", 0.0)),
                "loser_score": float(item.get("loser_score", 0.0)),
                "kind": str(exp.kind or "rule"),
                "content": str(exp.text or "").strip(),
                "applicability_cues": list((exp.meta or {}).get("applicability_cues") or []),
            }
        )
    return rows


def _dedupe_epoch_advantages(epoch_advantages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(epoch_advantages, start=1):
        exp: Experience = item["experience"]
        key = canonicalize_experience_text(exp.text)
        if not key:
            continue
        if key not in grouped:
            grouped[key] = {
                "experience": exp,
                "source_advantage_indices": [idx],
                "sample_ids": [str(item.get("sample_id") or "")],
            }
            continue
        prev = grouped[key]
        prev["experience"] = _merge_experience(prev["experience"], exp)
        prev["source_advantage_indices"].append(idx)
        sample_id = str(item.get("sample_id") or "")
        if sample_id and sample_id not in prev["sample_ids"]:
            prev["sample_ids"].append(sample_id)
    return list(grouped.values())


def _find_best_memory_match(library: list[Experience], exp: Experience) -> tuple[int, float]:
    best_idx = -1
    best_ratio = -1.0
    cand_text = canonicalize_experience_text(exp.text)
    for idx, lib_exp in enumerate(library):
        ratio = difflib.SequenceMatcher(a=canonicalize_experience_text(lib_exp.text), b=cand_text).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx
    return best_idx, best_ratio


def _propose_library_ops_with_model(
    *,
    library: list[Experience],
    epoch_advantages: list[dict[str, Any]],
    model_config: dict[str, Any],
    max_new_tokens: int,
) -> list[dict[str, Any]] | None:
    library_rows = _memory_rows(library, id_prefix="editor")
    advantage_rows = _serialize_advantages_for_editor(epoch_advantages)
    prompt = (
        "You are editing an experience library for API automated test-case generation.\n"
        "Use the current batch of semantic advantages to update the existing experience library.\n"
        "Return JSON only as an object with one field: operations.\n"
        "operations must be a list of objects.\n"
        "Allowed operations:\n"
        "- add: create a new memory from batch evidence\n"
        "- modify: refine an existing memory\n"
        "- delete: remove a low-quality, redundant, or over-generic memory\n"
        "- keep: explicitly retain an existing memory because the batch still supports it\n"
        "Rules:\n"
        "- Prefer modify over adding a near-duplicate memory.\n"
        "- Use delete only when the batch gives evidence that an old memory is low-quality, redundant, or dominated by a better one.\n"
        "- For add/modify, content must be one concise generalizable sentence.\n"
        "- For add/modify, applicability_cues must contain 2 to 8 short reusable cues.\n"
        "- For keep/modify/delete, memory_id must refer to an item in the current library.\n"
        "- source_advantage_indices must reference the provided batch advantages.\n"
        "- Keep the operation list compact and non-duplicative.\n\n"
        f"Current library JSON:\n{json.dumps(library_rows, ensure_ascii=False, indent=2)}\n\n"
        f"Current batch semantic advantages JSON:\n{json.dumps(advantage_rows, ensure_ascii=False, indent=2)}\n"
    )
    try:
        response = _sample_rollout(
            prompt=prompt,
            model_config=model_config,
            temperature=0.0,
            top_p=1.0,
            max_tokens=int(max_new_tokens),
        )
    except Exception:
        return None
    parsed = response.get("parsed_output")
    if isinstance(parsed, dict):
        operations = parsed.get("operations")
    elif isinstance(parsed, list):
        operations = parsed
    else:
        return None
    if not isinstance(operations, list):
        return None
    valid_ops: list[dict[str, Any]] = []
    for item in operations:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip().lower()
        if op not in {"add", "modify", "delete", "keep"}:
            continue
        row: dict[str, Any] = {"op": op}
        memory_id = str(item.get("memory_id") or "").strip()
        if memory_id:
            row["memory_id"] = memory_id
        indices = item.get("source_advantage_indices")
        if isinstance(indices, list):
            row["source_advantage_indices"] = [int(x) for x in indices if isinstance(x, int) or str(x).isdigit()]
        rationale = str(item.get("rationale") or "").strip()
        if rationale:
            row["rationale"] = rationale
        if op in {"add", "modify"}:
            kind = str(item.get("kind") or "rule").strip().lower() or "rule"
            content = str(item.get("content") or "").strip()
            cues = item.get("applicability_cues")
            if content:
                row["kind"] = kind
                row["content"] = content
            if isinstance(cues, list):
                row["applicability_cues"] = [str(x).strip() for x in cues if str(x).strip()]
        valid_ops.append(row)
    return valid_ops


def _propose_library_ops_heuristic(
    *,
    library: list[Experience],
    epoch_advantages: list[dict[str, Any]],
    similarity_keep: float,
    similarity_modify: float,
) -> list[dict[str, Any]]:
    groups = _dedupe_epoch_advantages(epoch_advantages)
    ops: list[dict[str, Any]] = []
    reserved_memory_ids: set[str] = set()
    for group in groups:
        exp: Experience = group["experience"]
        best_idx, best_ratio = _find_best_memory_match(library, exp)
        source_indices = list(group["source_advantage_indices"])
        if best_idx >= 0:
            memory_id = str((library[best_idx].meta or {}).get("memory_id") or "")
        else:
            memory_id = ""
        if memory_id and memory_id in reserved_memory_ids:
            best_idx = -1
            best_ratio = -1.0
            memory_id = ""
        if best_idx >= 0 and best_ratio >= float(similarity_keep):
            ops.append(
                {
                    "op": "keep",
                    "memory_id": memory_id,
                    "source_advantage_indices": source_indices,
                    "rationale": f"batch support matches existing memory at similarity {best_ratio:.4f}",
                }
            )
            reserved_memory_ids.add(memory_id)
            continue
        if best_idx >= 0 and best_ratio >= float(similarity_modify):
            ops.append(
                {
                    "op": "modify",
                    "memory_id": memory_id,
                    "kind": str(exp.kind or "rule"),
                    "content": str(exp.text or "").strip(),
                    "applicability_cues": list((exp.meta or {}).get("applicability_cues") or []),
                    "source_advantage_indices": source_indices,
                    "rationale": f"batch evidence refines existing memory at similarity {best_ratio:.4f}",
                }
            )
            reserved_memory_ids.add(memory_id)
            continue
        ops.append(
            {
                "op": "add",
                "kind": str(exp.kind or "rule"),
                "content": str(exp.text or "").strip(),
                "applicability_cues": list((exp.meta or {}).get("applicability_cues") or []),
                "source_advantage_indices": source_indices,
                "rationale": "new batch-level semantic advantage not covered by current library",
            }
        )
    return ops


def _propose_library_ops(
    *,
    library: list[Experience],
    epoch_advantages: list[dict[str, Any]],
    model_config: dict[str, Any],
    editor_mode: str,
    editor_max_new_tokens: int,
    similarity_keep: float,
    similarity_modify: float,
) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] | None = None
    if editor_mode in {"model", "model_then_heuristic"}:
        generated = _propose_library_ops_with_model(
            library=library,
            epoch_advantages=epoch_advantages,
            model_config=model_config,
            max_new_tokens=editor_max_new_tokens,
        )
    if generated is None:
        if editor_mode == "model":
            raise RuntimeError("library editor mode 'model' failed to produce JSON operations")
        generated = _propose_library_ops_heuristic(
            library=library,
            epoch_advantages=epoch_advantages,
            similarity_keep=similarity_keep,
            similarity_modify=similarity_modify,
        )
    return generated


def _resolve_source_experience(
    *,
    op: dict[str, Any],
    epoch_advantages: list[dict[str, Any]],
) -> Experience | None:
    indices = [int(x) for x in op.get("source_advantage_indices") or [] if isinstance(x, int)]
    seed_exp: Experience | None = None
    for idx in indices:
        if idx < 1 or idx > len(epoch_advantages):
            continue
        candidate: Experience = epoch_advantages[idx - 1]["experience"]
        seed_exp = candidate if seed_exp is None else _merge_experience(seed_exp, candidate)
    content = str(op.get("content") or "").strip()
    if seed_exp is None and not content:
        return None
    if seed_exp is None:
        return _experience_from_fields(
            content=content,
            kind=str(op.get("kind") or "rule"),
            cues=list(op.get("applicability_cues") or []),
            source={"source_advantage_indices": indices},
        )
    if content:
        explicit = _experience_from_fields(
            content=content,
            kind=str(op.get("kind") or seed_exp.kind or "rule"),
            cues=list(op.get("applicability_cues") or list((seed_exp.meta or {}).get("applicability_cues") or [])),
            source={"source_advantage_indices": indices},
        )
        return _merge_experience(seed_exp, explicit)
    return seed_exp


def _apply_library_ops_batch(
    *,
    library: list[Experience],
    proposed_ops: list[dict[str, Any]],
    epoch_advantages: list[dict[str, Any]],
    epoch: int,
    max_library_size: int,
    next_memory_id: int,
) -> tuple[list[Experience], list[dict[str, Any]], int]:
    updated = list(library)
    applied: list[dict[str, Any]] = []
    touched_memory_ids: set[str] = set()

    def find_idx(memory_id: str) -> int:
        for idx, exp in enumerate(updated):
            if str((exp.meta or {}).get("memory_id") or "") == memory_id:
                return idx
        return -1

    for raw_op in proposed_ops:
        op = str(raw_op.get("op") or "").strip().lower()
        if op not in {"add", "modify", "delete", "keep"}:
            continue
        memory_id = str(raw_op.get("memory_id") or "").strip()
        source_indices = [int(x) for x in raw_op.get("source_advantage_indices") or [] if isinstance(x, int)]
        rationale = str(raw_op.get("rationale") or "").strip()
        if memory_id and memory_id in touched_memory_ids:
            continue
        if op == "keep":
            idx = find_idx(memory_id)
            if idx < 0:
                continue
            updated[idx] = _touch_experience(updated[idx], epoch=epoch, support_count=len(source_indices) or 1)
            touched_memory_ids.add(memory_id)
            applied.append(
                {
                    "op": "keep",
                    "memory_id": memory_id,
                    "source_advantage_indices": source_indices,
                    "rationale": rationale,
                }
            )
            continue
        if op == "delete":
            idx = find_idx(memory_id)
            if idx < 0:
                continue
            removed = updated.pop(idx)
            touched_memory_ids.add(memory_id)
            applied.append(
                {
                    "op": "delete",
                    "memory_id": str((removed.meta or {}).get("memory_id") or memory_id),
                    "source_advantage_indices": source_indices,
                    "rationale": rationale or "batch editor delete",
                }
            )
            continue

        source_exp = _resolve_source_experience(op=raw_op, epoch_advantages=epoch_advantages)
        if source_exp is None:
            continue

        if op == "modify":
            idx = find_idx(memory_id)
            if idx < 0:
                continue
            merged = _merge_experience(updated[idx], source_exp)
            merged = _touch_experience(merged, epoch=epoch, support_count=len(source_indices) or 1)
            updated[idx] = merged
            touched_memory_ids.add(memory_id)
            applied.append(
                {
                    "op": "modify",
                    "memory_id": str((merged.meta or {}).get("memory_id") or memory_id),
                    "source_advantage_indices": source_indices,
                    "rationale": rationale,
                }
            )
            continue

        candidate = _ensure_memory_id(source_exp, next_id=next_memory_id)
        candidate = _touch_experience(candidate, epoch=epoch, support_count=len(source_indices) or 1)
        updated.append(candidate)
        applied.append(
            {
                "op": "add",
                "memory_id": str((candidate.meta or {}).get("memory_id") or ""),
                "source_advantage_indices": source_indices,
                "rationale": rationale,
            }
        )
        touched_memory_ids.add(str((candidate.meta or {}).get("memory_id") or ""))
        next_memory_id += 1

    while len(updated) > int(max_library_size):
        removed = updated.pop(0)
        applied.append(
            {
                "op": "delete",
                "memory_id": str((removed.meta or {}).get("memory_id") or ""),
                "source_advantage_indices": [],
                "rationale": "max_library_size",
            }
        )
    return updated, applied, next_memory_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a strict canonical self-updating API experience library with batch-level semantic-advantage aggregation."
    )
    parser.add_argument("--samples_jsonl", type=str, required=True)
    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--schema_path", type=str, required=True)
    parser.add_argument("--scoring_config", type=str, required=True)
    parser.add_argument("--prompt_path", type=str, default="experiment_supplement/prompts/baseline.txt")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--train_size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--extract_max_new_tokens", type=int, default=192)
    parser.add_argument("--editor_max_new_tokens", type=int, default=512)
    parser.add_argument("--memory_top_k", type=int, default=3)
    parser.add_argument("--max_library_size", type=int, default=64)
    parser.add_argument("--similarity_keep", type=float, default=0.92)
    parser.add_argument("--similarity_modify", type=float, default=0.78)
    parser.add_argument("--extractor_mode", choices=["heuristic", "model", "model_then_heuristic"], default="model_then_heuristic")
    parser.add_argument("--editor_mode", choices=["heuristic", "model", "model_then_heuristic"], default="model_then_heuristic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory_id_prefix", type=str, default="shape")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_config = load_json(args.model_config)
    schema_obj = load_json(args.schema_path)
    scoring_cfg = load_scoring_config(args.scoring_config)
    baseline_template = _load_text(args.prompt_path)
    schema_text = json.dumps(schema_obj, ensure_ascii=False, indent=2)
    samples = load_jsonl(args.samples_jsonl)

    rnd = random.Random(int(args.seed))
    samples = list(samples)
    rnd.shuffle(samples)
    if int(args.train_size) > 0:
        samples = samples[: int(args.train_size)]
    if not samples:
        raise SystemExit("no training samples selected")

    replay_config = {
        "samples_jsonl": str(args.samples_jsonl),
        "model_config": str(args.model_config),
        "schema_path": str(args.schema_path),
        "scoring_config": str(args.scoring_config),
        "prompt_path": str(args.prompt_path),
        "out_dir": str(out_dir),
        "train_size": len(samples),
        "epochs": int(args.epochs),
        "group_size": int(args.group_size),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "extract_max_new_tokens": int(args.extract_max_new_tokens),
        "editor_max_new_tokens": int(args.editor_max_new_tokens),
        "memory_top_k": int(args.memory_top_k),
        "max_library_size": int(args.max_library_size),
        "similarity_keep": float(args.similarity_keep),
        "similarity_modify": float(args.similarity_modify),
        "extractor_mode": str(args.extractor_mode),
        "editor_mode": str(args.editor_mode),
        "seed": int(args.seed),
        "memory_id_prefix": str(args.memory_id_prefix),
        "update_granularity": "batch",
    }
    _write_json(out_dir / "replay_config.json", replay_config)
    heartbeat_path = out_dir / "heartbeat.json"
    run_meta_path = out_dir / "run_meta.json"
    termination_path = out_dir / "termination.json"
    atexit_path = out_dir / "atexit.json"
    runtime_state = {"finalized": False}
    _write_json(
        run_meta_path,
        {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "argv": list(sys.argv),
            "start_time_unix_s": time.time(),
            "out_dir": str(out_dir),
        },
    )

    def _write_atexit_marker() -> None:
        if runtime_state["finalized"]:
            return
        _write_json(
            atexit_path,
            {
                "pid": os.getpid(),
                "time_unix_s": time.time(),
                "summary_exists": (out_dir / "summary.json").exists(),
                "failure_exists": (out_dir / "failure.json").exists(),
                "termination_exists": termination_path.exists(),
                "last_heartbeat": _safe_load_json(heartbeat_path),
            },
        )

    def _handle_signal(signum: int, _frame: Any) -> None:
        signal_name = signal.Signals(signum).name
        _write_json(
            termination_path,
            {
                "pid": os.getpid(),
                "signal_num": int(signum),
                "signal_name": signal_name,
                "time_unix_s": time.time(),
                "last_heartbeat": _safe_load_json(heartbeat_path),
            },
        )
        _write_heartbeat(
            heartbeat_path,
            stage="terminated_by_signal",
            signal_num=int(signum),
            signal_name=signal_name,
        )
        runtime_state["finalized"] = True
        raise SystemExit(128 + int(signum))

    atexit.register(_write_atexit_marker)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
        try:
            signal.signal(sig, _handle_signal)
        except Exception:
            continue

    _write_heartbeat(
        heartbeat_path,
        stage="initialized",
        train_size=len(samples),
        epochs=int(args.epochs),
        group_size=int(args.group_size),
        memory_size=0,
        editor_mode=str(args.editor_mode),
    )

    library: list[Experience] = []
    next_memory_id = 1
    all_ops: list[dict[str, Any]] = []
    epoch_summaries: list[dict[str, Any]] = []

    try:
        for epoch in range(1, int(args.epochs) + 1):
            epoch_samples = list(samples)
            rnd.shuffle(epoch_samples)
            rollouts_rows: list[dict[str, Any]] = []
            advantages_rows: list[dict[str, Any]] = []
            ops_rows: list[dict[str, Any]] = []
            epoch_advantages: list[dict[str, Any]] = []

            rollouts_partial = out_dir / f"rollouts_epoch{epoch}.partial.jsonl"
            advantages_partial = out_dir / f"advantages_epoch{epoch}.partial.jsonl"
            ops_partial = out_dir / f"ops_epoch{epoch}.partial.jsonl"
            experiences_partial = out_dir / f"experiences_epoch{epoch}.partial.json"
            memory_partial = out_dir / f"memory_epoch{epoch}.partial.jsonl"
            for partial in (rollouts_partial, advantages_partial, ops_partial, experiences_partial, memory_partial):
                if partial.exists():
                    partial.unlink()

            library_size_before = len(library)
            _write_heartbeat(
                heartbeat_path,
                stage="epoch_start",
                epoch=epoch,
                total_epochs=int(args.epochs),
                n_epoch_samples=len(epoch_samples),
                memory_size=len(library),
            )

            for sample_idx, sample in enumerate(epoch_samples, start=1):
                sample_id = str(sample.get("sample_id") or "")
                _write_heartbeat(
                    heartbeat_path,
                    stage="sample_start",
                    epoch=epoch,
                    total_epochs=int(args.epochs),
                    sample_idx=sample_idx,
                    n_epoch_samples=len(epoch_samples),
                    sample_id=sample_id,
                    memory_size_before=len(library),
                )
                memory_index = _current_memory_index(library)
                prompt, hits = _build_rollout_prompt(
                    sample=sample,
                    baseline_template=baseline_template,
                    schema_text=schema_text,
                    memory_index=memory_index,
                    top_k=int(args.memory_top_k),
                )
                candidates: list[dict[str, Any]] = []
                for rollout_idx in range(1, int(args.group_size) + 1):
                    _write_heartbeat(
                        heartbeat_path,
                        stage="rollout_start",
                        epoch=epoch,
                        total_epochs=int(args.epochs),
                        sample_idx=sample_idx,
                        n_epoch_samples=len(epoch_samples),
                        sample_id=sample_id,
                        rollout_idx=rollout_idx,
                        group_size=int(args.group_size),
                        memory_size_before=len(library),
                    )
                    sampled = _sample_rollout(
                        prompt=prompt,
                        model_config=model_config,
                        temperature=float(args.temperature),
                        top_p=float(args.top_p),
                        max_tokens=int(args.max_new_tokens),
                    )
                    parsed_output = sampled.get("parsed_output")
                    eval_result = evaluate_test_suite(
                        sample,
                        parsed_output,
                        schema_obj=schema_obj,
                        scoring_config=scoring_cfg,
                    )
                    reward_key = _reward_key(eval_result, valid_json=bool(sampled.get("valid_json")))
                    candidates.append(
                        {
                            "rollout_idx": rollout_idx,
                            "raw_output": sampled.get("raw_output"),
                            "parsed_output": parsed_output,
                            "valid_json": bool(sampled.get("valid_json")),
                            "parse_error": sampled.get("parse_error"),
                            "latency_ms": sampled.get("latency_ms"),
                            "eval": eval_result,
                            "reward_key": reward_key,
                            "score": float(eval_result.get("total_score", 0.0)),
                        }
                    )
                    _write_heartbeat(
                        heartbeat_path,
                        stage="rollout_done",
                        epoch=epoch,
                        total_epochs=int(args.epochs),
                        sample_idx=sample_idx,
                        n_epoch_samples=len(epoch_samples),
                        sample_id=sample_id,
                        rollout_idx=rollout_idx,
                        valid_json=bool(sampled.get("valid_json")),
                        score=float(eval_result.get("total_score", 0.0)),
                        memory_size_before=len(library),
                    )

                ranked = sorted(candidates, key=lambda row: row["reward_key"], reverse=True)
                winner = ranked[0]
                loser = ranked[-1]
                rollout_row: dict[str, Any] = {
                    "epoch": epoch,
                    "sample_id": sample_id,
                    "retrieved_memory_ids": [hit["memory_id"] for hit in hits],
                    "memory_size_before": len(library),
                    "group_size": len(candidates),
                    "candidates": [_candidate_summary(cand) for cand in ranked],
                    "winner_rollout_idx": int(winner["rollout_idx"]),
                    "loser_rollout_idx": int(loser["rollout_idx"]),
                    "winner_reward_key": list(winner["reward_key"]),
                    "loser_reward_key": list(loser["reward_key"]),
                    "winner_score": float(winner["score"]),
                    "loser_score": float(loser["score"]),
                    "group_advantage": winner["reward_key"] != loser["reward_key"],
                }
                rollouts_rows.append(rollout_row)
                _append_jsonl(rollouts_partial, rollout_row)

                if winner["reward_key"] == loser["reward_key"]:
                    _write_heartbeat(
                        heartbeat_path,
                        stage="sample_done",
                        epoch=epoch,
                        total_epochs=int(args.epochs),
                        sample_idx=sample_idx,
                        n_epoch_samples=len(epoch_samples),
                        sample_id=sample_id,
                        group_advantage=False,
                        memory_size_after=len(library),
                    )
                    continue

                _write_heartbeat(
                    heartbeat_path,
                    stage="distill_start",
                    epoch=epoch,
                    total_epochs=int(args.epochs),
                    sample_idx=sample_idx,
                    n_epoch_samples=len(epoch_samples),
                    sample_id=sample_id,
                    winner_score=float(winner["score"]),
                    loser_score=float(loser["score"]),
                    memory_size_before=len(library),
                )
                distilled = _distill_experience(
                    sample=sample,
                    model_config=model_config,
                    winner_rollout=winner,
                    loser_rollout=loser,
                    winner_eval=winner["eval"],
                    loser_eval=loser["eval"],
                    extractor_mode=str(args.extractor_mode),
                    extract_max_new_tokens=int(args.extract_max_new_tokens),
                )
                advantage_row = {
                    "epoch": epoch,
                    "sample_id": sample_id,
                    "retrieved_memory_ids": [hit["memory_id"] for hit in hits],
                    "winner_reward_key": list(winner["reward_key"]),
                    "loser_reward_key": list(loser["reward_key"]),
                    "winner_score": float(winner["score"]),
                    "loser_score": float(loser["score"]),
                    "winner_eval": {
                        "schema_valid": bool((winner.get("eval") or {}).get("schema_valid")),
                        "fatal_hallucination_count": int((winner.get("eval") or {}).get("fatal_hallucination_count", 0)),
                        "missing_required_categories": list((winner.get("eval") or {}).get("missing_required_categories") or []),
                    },
                    "loser_eval": {
                        "schema_valid": bool((loser.get("eval") or {}).get("schema_valid")),
                        "fatal_hallucination_count": int((loser.get("eval") or {}).get("fatal_hallucination_count", 0)),
                        "missing_required_categories": list((loser.get("eval") or {}).get("missing_required_categories") or []),
                    },
                    "distilled_experience": {
                        "kind": distilled.kind,
                        "text": distilled.text,
                        "cues": list((distilled.meta or {}).get("applicability_cues") or []),
                    },
                }
                advantages_rows.append(advantage_row)
                epoch_advantages.append(
                    {
                        "sample_id": sample_id,
                        "retrieved_memory_ids": [hit["memory_id"] for hit in hits],
                        "winner_score": float(winner["score"]),
                        "loser_score": float(loser["score"]),
                        "experience": distilled,
                    }
                )
                _append_jsonl(advantages_partial, advantage_row)
                _write_heartbeat(
                    heartbeat_path,
                    stage="sample_done",
                    epoch=epoch,
                    total_epochs=int(args.epochs),
                    sample_idx=sample_idx,
                    n_epoch_samples=len(epoch_samples),
                    sample_id=sample_id,
                    group_advantage=True,
                    pending_batch_advantages=len(epoch_advantages),
                    memory_size_after=len(library),
                )

            _write_heartbeat(
                heartbeat_path,
                stage="editor_start",
                epoch=epoch,
                total_epochs=int(args.epochs),
                n_epoch_advantages=len(epoch_advantages),
                memory_size_before=len(library),
            )
            proposed_ops = _propose_library_ops(
                library=library,
                epoch_advantages=epoch_advantages,
                model_config=model_config,
                editor_mode=str(args.editor_mode),
                editor_max_new_tokens=int(args.editor_max_new_tokens),
                similarity_keep=float(args.similarity_keep),
                similarity_modify=float(args.similarity_modify),
            )
            library, applied_ops, next_memory_id = _apply_library_ops_batch(
                library=library,
                proposed_ops=proposed_ops,
                epoch_advantages=epoch_advantages,
                epoch=epoch,
                max_library_size=int(args.max_library_size),
                next_memory_id=next_memory_id,
            )

            for op in applied_ops:
                row = {"epoch": epoch, **op}
                ops_rows.append(row)
                all_ops.append(row)
                _append_jsonl(ops_partial, row)

            save_experiences(experiences_partial, library)
            _write_jsonl(memory_partial, _memory_rows(library, id_prefix=str(args.memory_id_prefix)))

            _write_jsonl(out_dir / f"rollouts_epoch{epoch}.jsonl", rollouts_rows)
            _write_jsonl(out_dir / f"advantages_epoch{epoch}.jsonl", advantages_rows)
            _write_jsonl(out_dir / f"ops_epoch{epoch}.jsonl", ops_rows)
            save_experiences(out_dir / f"experiences_epoch{epoch}.json", library)
            _write_jsonl(out_dir / f"memory_epoch{epoch}.jsonl", _memory_rows(library, id_prefix=str(args.memory_id_prefix)))

            epoch_summary = {
                "epoch": epoch,
                "library_size_before": library_size_before,
                "library_size_after": len(library),
                "n_rollout_groups": len(rollouts_rows),
                "n_groups_with_advantage": len(advantages_rows),
                "n_learned_experiences": len(library),
                "ops_breakdown": _ops_breakdown(ops_rows),
            }
            epoch_summaries.append(epoch_summary)
            _write_heartbeat(
                heartbeat_path,
                stage="epoch_done",
                epoch=epoch,
                total_epochs=int(args.epochs),
                epoch_summary=epoch_summary,
            )

        save_experiences(out_dir / "experiences_final.json", library)
        _write_jsonl(out_dir / "memory_final.jsonl", _memory_rows(library, id_prefix=str(args.memory_id_prefix)))
        summary = {
            "samples_jsonl": str(args.samples_jsonl),
            "model_config": str(args.model_config),
            "n_selected_samples": len(samples),
            "epochs": int(args.epochs),
            "group_size": int(args.group_size),
            "n_rollout_groups": len(samples) * int(args.epochs),
            "n_groups_with_advantage": sum(item["n_groups_with_advantage"] for item in epoch_summaries),
            "n_learned_experiences": len(library),
            "ops_breakdown_total": _ops_breakdown(all_ops),
            "epoch_summaries": epoch_summaries,
            "editor_mode": str(args.editor_mode),
            "out_dir": str(out_dir),
            "memory_final_jsonl": str(out_dir / "memory_final.jsonl"),
        }
        _write_json(out_dir / "summary.json", summary)
        _write_heartbeat(
            heartbeat_path,
            stage="completed",
            memory_size=len(library),
            summary_path=str(out_dir / "summary.json"),
        )
        runtime_state["finalized"] = True
        print(json.dumps(summary, ensure_ascii=False))
    except Exception as exc:
        _write_json(
            out_dir / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        _write_heartbeat(
            heartbeat_path,
            stage="failed",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        runtime_state["finalized"] = True
        raise


if __name__ == "__main__":
    main()
