#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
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

from experiment_supplement.experience import Experience, save_experiences
from experiment_supplement.scoring import evaluate_test_suite, load_json, load_jsonl, load_scoring_config
from train_api_tfgrpo_memory import (
    _apply_library_update,
    _build_rollout_prompt,
    _current_memory_index,
    _distill_experience,
    _load_text,
    _reward_key,
    _sample_rollout,
)
from convert_tfgrpo_experiences_to_tag_memory import _collect_cues, _collect_stats, _content, _memory_id, _normalize_kind


def _write_json(path: str | Path, obj: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_heartbeat(path: str | Path, *, stage: str, **fields: Any) -> None:
    payload = {
        "stage": stage,
        "time_unix_s": round(time.time(), 3),
        **fields,
    }
    _write_json(path, payload)


def _memory_rows(experiences: list[Experience], *, id_prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, exp in enumerate(experiences, start=1):
        content = _content(exp)
        if not content:
            continue
        rows.append(
            {
                "memory_id": _memory_id(exp, idx, prefix=id_prefix),
                "type": _normalize_kind(exp.kind),
                "content": content,
                "applicability_cues": _collect_cues(exp),
                "stats": _collect_stats(exp),
            }
        )
    return rows


def _candidate_summary(candidate: dict[str, Any]) -> dict[str, Any]:
    eval_result = candidate.get("eval") or {}
    return {
        "rollout_idx": int(candidate.get("rollout_idx", 0)),
        "valid_json": bool(candidate.get("valid_json")),
        "latency_ms": candidate.get("latency_ms"),
        "reward_key": list(candidate.get("reward_key") or []),
        "score": float(candidate.get("score", 0.0)),
        "schema_valid": bool(eval_result.get("schema_valid")),
        "fatal_hallucination_count": int(eval_result.get("fatal_hallucination_count", 0)),
        "missing_required_categories": list(eval_result.get("missing_required_categories") or []),
    }


def _ops_breakdown(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {key: sum(1 for row in rows if str(row.get("op")) == key) for key in ("add", "modify", "keep", "delete")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a canonical self-updating API experience library with epoch-wise memory shaping artifacts."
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
    parser.add_argument("--memory_top_k", type=int, default=3)
    parser.add_argument("--max_library_size", type=int, default=64)
    parser.add_argument("--similarity_keep", type=float, default=0.92)
    parser.add_argument("--similarity_modify", type=float, default=0.78)
    parser.add_argument("--extractor_mode", choices=["heuristic", "model", "model_then_heuristic"], default="model_then_heuristic")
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
        "memory_top_k": int(args.memory_top_k),
        "max_library_size": int(args.max_library_size),
        "similarity_keep": float(args.similarity_keep),
        "similarity_modify": float(args.similarity_modify),
        "extractor_mode": str(args.extractor_mode),
        "seed": int(args.seed),
        "memory_id_prefix": str(args.memory_id_prefix),
    }
    _write_json(out_dir / "replay_config.json", replay_config)
    heartbeat_path = out_dir / "heartbeat.json"
    _write_heartbeat(
        heartbeat_path,
        stage="initialized",
        train_size=len(samples),
        epochs=int(args.epochs),
        group_size=int(args.group_size),
        memory_size=0,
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
            rollouts_partial = out_dir / f"rollouts_epoch{epoch}.partial.jsonl"
            advantages_partial = out_dir / f"advantages_epoch{epoch}.partial.jsonl"
            ops_partial = out_dir / f"ops_epoch{epoch}.partial.jsonl"
            experiences_partial = out_dir / f"experiences_epoch{epoch}.partial.json"
            memory_partial = out_dir / f"memory_epoch{epoch}.partial.jsonl"
            for partial in (
                rollouts_partial,
                advantages_partial,
                ops_partial,
                experiences_partial,
                memory_partial,
            ):
                if partial.exists():
                    partial.unlink()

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
                        group_size=int(args.group_size),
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

                if winner["reward_key"] == loser["reward_key"]:
                    rollout_row["memory_size_after"] = len(library)
                    rollouts_rows.append(rollout_row)
                    _append_jsonl(rollouts_partial, rollout_row)
                    _write_jsonl(memory_partial, _memory_rows(library, id_prefix=str(args.memory_id_prefix)))
                    save_experiences(experiences_partial, library)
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
                library, update_ops, next_memory_id = _apply_library_update(
                    library,
                    new_exp=distilled,
                    similarity_keep=float(args.similarity_keep),
                    similarity_modify=float(args.similarity_modify),
                    max_library_size=int(args.max_library_size),
                    next_memory_id=next_memory_id,
                )
                rollout_row["distilled_experience"] = {
                    "kind": distilled.kind,
                    "text": distilled.text,
                    "cues": list((distilled.meta or {}).get("applicability_cues") or []),
                }
                rollout_row["update_ops"] = update_ops
                rollout_row["memory_size_after"] = len(library)
                rollouts_rows.append(rollout_row)
                _append_jsonl(rollouts_partial, rollout_row)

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
                    "distilled_experience": rollout_row["distilled_experience"],
                    "update_ops": update_ops,
                }
                advantages_rows.append(advantage_row)
                _append_jsonl(advantages_partial, advantage_row)

                for op in update_ops:
                    op_row = {"epoch": epoch, "sample_id": sample_id, **op}
                    ops_rows.append(op_row)
                    all_ops.append(op_row)
                    _append_jsonl(ops_partial, op_row)

                save_experiences(experiences_partial, library)
                _write_jsonl(memory_partial, _memory_rows(library, id_prefix=str(args.memory_id_prefix)))
                _write_heartbeat(
                    heartbeat_path,
                    stage="sample_done",
                    epoch=epoch,
                    total_epochs=int(args.epochs),
                    sample_idx=sample_idx,
                    n_epoch_samples=len(epoch_samples),
                    sample_id=sample_id,
                    group_advantage=True,
                    update_ops=update_ops,
                    memory_size_after=len(library),
                )

            _write_jsonl(out_dir / f"rollouts_epoch{epoch}.jsonl", rollouts_rows)
            _write_jsonl(out_dir / f"advantages_epoch{epoch}.jsonl", advantages_rows)
            _write_jsonl(out_dir / f"ops_epoch{epoch}.jsonl", ops_rows)
            save_experiences(out_dir / f"experiences_epoch{epoch}.json", library)
            _write_jsonl(out_dir / f"memory_epoch{epoch}.jsonl", _memory_rows(library, id_prefix=str(args.memory_id_prefix)))

            epoch_summary = {
                "epoch": epoch,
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
                memory_size=len(library),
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
        raise


if __name__ == "__main__":
    main()
