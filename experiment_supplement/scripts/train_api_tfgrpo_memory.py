#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import difflib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import requests
import torch


def _bootstrap_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


_bootstrap_path()

from experiment_supplement.experience import Experience, canonicalize_experience_text, save_experiences
from experiment_supplement.modeling import decode, generate, load_model
from experiment_supplement.scoring import evaluate_test_suite, load_json, load_jsonl, load_scoring_config, parse_json_text
from experiment_supplement.tag_policy import MemoryRecord, build_memory_index, build_query_text, format_memory_block, retrieve_memories


def _load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _render_prompt(template: str, values: dict[str, Any]) -> str:
    return str(template).format(**values)


def _prompt_values(sample: dict[str, Any], *, schema_text: str) -> dict[str, Any]:
    input_obj = sample.get("input") or {}
    api_spec = input_obj.get("api_spec") or {}
    constraints = input_obj.get("constraints") or []
    required_categories = input_obj.get("required_test_categories") or []
    return {
        "sample_id": str(sample.get("sample_id") or ""),
        "schema_text": schema_text,
        "api_spec_json": json.dumps(api_spec, ensure_ascii=False, indent=2),
        "business_context": str(input_obj.get("business_context") or ""),
        "constraints_bullets": "\n".join(f"- {str(x)}" for x in constraints),
        "required_categories": ", ".join(str(x) for x in required_categories),
    }


def _build_rollout_prompt(
    *,
    sample: dict[str, Any],
    baseline_template: str,
    schema_text: str,
    memory_index,
    top_k: int,
) -> tuple[str, list[dict[str, Any]]]:
    prompt = _render_prompt(baseline_template, _prompt_values(sample, schema_text=schema_text))
    if memory_index is None or int(top_k) <= 0:
        return prompt, []
    hits = retrieve_memories(
        memory_index,
        query_text=build_query_text(sample),
        top_k=int(top_k),
        schema_filter_mode="loose",
        schema_filter_min_token_len=4,
    )
    if not hits:
        return prompt, []
    memory_block = format_memory_block(hits)
    prompt = (
        prompt
        + "\n\nCurrent learned governance memory:\n"
        + memory_block
        + "\n\nUse this memory only if it is relevant to the current operation."
    )
    return prompt, [
        {"memory_id": hit.memory_id, "rank": int(hit.score_rank), "type": hit.record.type}
        for hit in hits
    ]


_LOCAL_MODEL_CACHE: dict[str, Any] = {}


def _local_dtype(dtype_name: str | None) -> torch.dtype:
    name = str(dtype_name or "bfloat16").strip().lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported torch dtype: {dtype_name!r}")


def _get_local_model(model_config: dict[str, Any]):
    model_path = str(model_config.get("model_path") or "").strip()
    if not model_path:
        raise RuntimeError("local_hf config requires model_path")
    cache_key = f"{model_path}::{model_config.get('torch_dtype', 'bfloat16')}"
    loaded = _LOCAL_MODEL_CACHE.get(cache_key)
    if loaded is not None:
        return loaded
    loaded = load_model(model_path, torch_dtype=_local_dtype(model_config.get("torch_dtype")))
    _LOCAL_MODEL_CACHE[cache_key] = loaded
    return loaded


def _call_openai_compatible(
    *,
    prompt: str,
    model_config: dict[str, Any],
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    base_url = str(model_config.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    model_name = str(
        os.environ.get(str(model_config.get("model_env") or ""))
        or model_config.get("model")
        or os.environ.get("OPENAI_MODEL")
        or ""
    ).strip()
    api_key_env = str(model_config.get("api_key_env") or "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env, "")
    if not base_url or not model_name or not api_key:
        raise RuntimeError("openai_compatible provider requires base_url, model, and api_key")

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_tokens": int(max_tokens),
    }
    if bool(model_config.get("supports_response_format_json", False)):
        payload["response_format"] = {"type": "json_object"}

    started = time.perf_counter()
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=float(model_config.get("timeout_s", 180)),
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    response.raise_for_status()
    obj = response.json()
    choices = obj.get("choices") or []
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("chat completion response missing choices")
    choice = choices[0]
    message = choice.get("message") or {}
    raw_output = str(message.get("content") or "")
    parsed_output, parse_error = parse_json_text(raw_output)
    return {
        "raw_output": raw_output,
        "parsed_output": parsed_output,
        "valid_json": parse_error is None,
        "parse_error": parse_error,
        "latency_ms": round(latency_ms, 4),
    }


def _sample_rollout(
    *,
    prompt: str,
    model_config: dict[str, Any],
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    provider = str(model_config.get("provider") or "local_hf").strip().lower()
    if provider == "local_hf":
        loaded = _get_local_model(model_config)
        started = time.perf_counter()
        gen_ids = generate(
            loaded,
            messages=[{"role": "user", "content": prompt}],
            max_new_tokens=int(max_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            enable_thinking=bool(model_config.get("enable_thinking", False)),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        raw_output = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True)
        parsed_output, parse_error = parse_json_text(raw_output)
        return {
            "raw_output": raw_output,
            "parsed_output": parsed_output,
            "valid_json": parse_error is None,
            "parse_error": parse_error,
            "latency_ms": round(latency_ms, 4),
        }
    return _call_openai_compatible(
        prompt=prompt,
        model_config=model_config,
        temperature=float(temperature),
        top_p=float(top_p),
        max_tokens=int(max_tokens),
    )


def _reward_key(eval_result: dict[str, Any], *, valid_json: bool) -> tuple[int, int, int, float]:
    schema_ok = int(bool(eval_result.get("schema_valid")) and bool(valid_json))
    fatal = -int(eval_result.get("fatal_hallucination_count", 0))
    missing = -len(eval_result.get("missing_required_categories", []) or [])
    score = float(eval_result.get("total_score", 0.0))
    return (schema_ok, fatal, missing, score)


def _fatal_count(eval_result: dict[str, Any], token: str) -> int:
    rows = eval_result.get("fatal_hallucinations") or []
    return sum(1 for item in rows if token in str(item))


def _merge_unique(*groups: list[str]) -> list[str]:
    out: list[str] = []
    for group in groups:
        for item in group:
            token = str(item).strip()
            if token and token not in out:
                out.append(token)
    return out


def _count_required_params(api_spec: dict[str, Any]) -> tuple[int, int]:
    params = api_spec.get("parameters") or []
    required = 0
    path_required = 0
    for item in params:
        if not isinstance(item, dict):
            continue
        if item.get("required"):
            required += 1
            if str(item.get("in") or "") == "path":
                path_required += 1
    return required, path_required


def _base_cues(sample: dict[str, Any]) -> list[str]:
    input_obj = sample.get("input") or {}
    api_spec = input_obj.get("api_spec") or {}
    method = str(api_spec.get("method") or "").upper()
    path = str(api_spec.get("path") or "")
    cues: list[str] = [method, path]
    if "{" in path and "}" in path:
        cues.extend(["path parameter", "resource by id"])
    if api_spec.get("requestBody"):
        cues.append("request body")
    required_categories = input_obj.get("required_test_categories") or []
    cues.extend(str(x) for x in required_categories if str(x).strip())
    return _merge_unique(cues)


def _fixed_categories(winner_eval: dict[str, Any], loser_eval: dict[str, Any]) -> list[str]:
    winner_missing = {str(x).strip() for x in (winner_eval.get("missing_required_categories") or []) if str(x).strip()}
    loser_missing = {str(x).strip() for x in (loser_eval.get("missing_required_categories") or []) if str(x).strip()}
    return sorted(x for x in loser_missing if x not in winner_missing)


def _heuristic_experience(
    *,
    sample: dict[str, Any],
    winner_eval: dict[str, Any],
    loser_eval: dict[str, Any],
) -> tuple[str, str, list[str]]:
    input_obj = sample.get("input") or {}
    api_spec = input_obj.get("api_spec") or {}
    path = str(api_spec.get("path") or "")
    has_request_body = bool(api_spec.get("requestBody"))
    required_param_count, path_required_count = _count_required_params(api_spec)
    fixed_categories = _fixed_categories(winner_eval, loser_eval)
    path_like_resource = path_required_count > 0 or ("{" in path and "}" in path)
    path_fixed = _fatal_count(loser_eval, "path_mismatch") > _fatal_count(winner_eval, "path_mismatch")
    query_fixed = _fatal_count(loser_eval, "unsupported_query_param") > _fatal_count(winner_eval, "unsupported_query_param")
    status_fixed = _fatal_count(loser_eval, "status_mismatch") > _fatal_count(winner_eval, "status_mismatch")
    schema_fixed = bool(winner_eval.get("schema_valid")) and not bool(loser_eval.get("schema_valid"))
    category_fixed = len(loser_eval.get("missing_required_categories", []) or []) > len(
        winner_eval.get("missing_required_categories", []) or []
    )
    hallucination_fixed = int(loser_eval.get("fatal_hallucination_count", 0)) > int(
        winner_eval.get("fatal_hallucination_count", 0)
    )

    cues = _base_cues(sample)
    if path_fixed:
        return (
            "error",
            "When a path parameter is required, keep the documented path shape and place missing or invalid values in path_params instead of deleting the path segment.",
            _merge_unique(cues, ["required path parameter", "path segment"]),
        )
    if query_fixed:
        return (
            "error",
            "Use only query parameters documented in the spec; do not add unsupported filters or pagination fields.",
            _merge_unique(cues, ["query parameter", "spec consistency"]),
        )
    if status_fixed:
        return (
            "error",
            "Keep expected statuses aligned with documented responses and avoid inventing response codes not present in the spec.",
            _merge_unique(cues, ["documented responses", "status code"]),
        )
    if "required_param_missing" in fixed_categories and path_like_resource:
        return (
            "error",
            "When a path identifier is required, keep the documented path shape and express missing or empty identifier cases through path_params instead of deleting the path segment.",
            _merge_unique(cues, ["required path parameter", "path segment", "required_param_missing"]),
        )
    if "resource_not_found" in fixed_categories and path_like_resource:
        return (
            "rule",
            "For resource-by-id endpoints, include a not-found case that keeps the documented path shape and uses a non-existent identifier value.",
            _merge_unique(cues, ["resource_not_found", "path parameter", "negative id case"]),
        )
    if any(cat in fixed_categories for cat in ("invalid_value", "boundary_value")) and has_request_body:
        return (
            "rule",
            "For body-writing operations, include boundary-value and invalid-value cases on documented writable fields while keeping the request shape spec-consistent.",
            _merge_unique(cues, ["boundary_value", "invalid_value", "request body validation"]),
        )
    if "required_param_missing" in fixed_categories and (has_request_body or required_param_count > 0):
        return (
            "rule",
            "Add a required-parameter-missing case that omits a documented required input while leaving the endpoint and remaining documented fields intact.",
            _merge_unique(cues, ["required_param_missing", "required input", "negative validation"]),
        )
    if "pagination" in fixed_categories:
        return (
            "rule",
            "For collection endpoints, include explicit pagination cases and align assertions with the documented paginated/list response behavior.",
            _merge_unique(cues, ["pagination", "collection endpoint", "list response"]),
        )
    if any(cat in fixed_categories for cat in ("invalid_value", "boundary_value")) and required_param_count > 0:
        return (
            "rule",
            "For documented parameters, include invalid-value and boundary-value cases without inventing unsupported fields or routes.",
            _merge_unique(cues, ["boundary_value", "invalid_value", "documented parameters"]),
        )
    if schema_fixed:
        return (
            "rule",
            "Return one schema-valid JSON object whose test cases each contain request, oracles, coverage_tags, and evidence.",
            _merge_unique(cues, ["json schema", "structured output"]),
        )
    if category_fixed:
        return (
            "rule",
            "Cover the required spec-derived test categories before adding optional extra cases.",
            _merge_unique(cues, ["required categories", "coverage"]),
        )
    if hallucination_fixed:
        return (
            "error",
            "Do not invent undocumented paths, parameters, auth schemes, or status codes; every request field should map back to the spec.",
            _merge_unique(cues, ["hallucination control", "spec consistency"]),
        )
    return (
        "rule",
        "Prefer compact suites that preserve spec consistency while covering the required categories with explicit machine-readable oracles.",
        _merge_unique(cues, ["compact suite", "coverage", "explicit oracles"]),
    )


def _improvement_summary(winner_eval: dict[str, Any], loser_eval: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    if bool(winner_eval.get("schema_valid")) and not bool(loser_eval.get("schema_valid")):
        notes.append("winner became schema-valid")
    if int(winner_eval.get("fatal_hallucination_count", 0)) < int(loser_eval.get("fatal_hallucination_count", 0)):
        notes.append("winner reduced fatal hallucinations")
    if len(winner_eval.get("missing_required_categories", []) or []) < len(loser_eval.get("missing_required_categories", []) or []):
        notes.append("winner covered more required categories")
    if float(winner_eval.get("total_score", 0.0)) > float(loser_eval.get("total_score", 0.0)):
        notes.append("winner increased total score")
    return notes


def _extract_with_model(
    *,
    sample: dict[str, Any],
    model_config: dict[str, Any],
    winner_rollout: dict[str, Any],
    loser_rollout: dict[str, Any],
    winner_eval: dict[str, Any],
    loser_eval: dict[str, Any],
    max_new_tokens: int,
) -> tuple[str, str, list[str]] | None:
    api_spec = (sample.get("input") or {}).get("api_spec") or {}
    method = str(api_spec.get("method") or "").upper()
    path = str(api_spec.get("path") or "")
    prompt = (
        "You are updating an experience library for API automated test-case generation.\n"
        "Given one better attempt and one worse attempt, write one concise reusable experience.\n"
        "Output JSON only with fields: kind, content, applicability_cues.\n"
        "Rules:\n"
        "- kind must be one of rule, error, exemplar.\n"
        "- content must be a single generalizable sentence.\n"
        "- Do not copy sample-specific ids or long literal payloads.\n"
        "- applicability_cues should be a short list of 2 to 6 reusable cues.\n\n"
        f"Operation: {method} {path}\n"
        f"Required categories: {', '.join((sample.get('input') or {}).get('required_test_categories') or [])}\n"
        f"Key improvements in better attempt: {json.dumps(_improvement_summary(winner_eval, loser_eval), ensure_ascii=False)}\n"
        f"Better attempt score: {float(winner_eval.get('total_score', 0.0)):.4f}\n"
        f"Worse attempt score: {float(loser_eval.get('total_score', 0.0)):.4f}\n"
        f"Better attempt output: {winner_rollout['raw_output'][-1200:]}\n"
        f"Worse attempt output: {loser_rollout['raw_output'][-1200:]}\n"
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
    if not isinstance(parsed, dict):
        return None
    kind = str(parsed.get("kind") or "").strip().lower()
    content = str(parsed.get("content") or "").strip()
    cues = parsed.get("applicability_cues")
    if kind not in {"rule", "error", "exemplar"} or not content:
        return None
    cue_list = [str(x).strip() for x in cues] if isinstance(cues, list) else []
    return kind, content, [x for x in cue_list if x]


def _distill_experience(
    *,
    sample: dict[str, Any],
    model_config: dict[str, Any],
    winner_rollout: dict[str, Any],
    loser_rollout: dict[str, Any],
    winner_eval: dict[str, Any],
    loser_eval: dict[str, Any],
    extractor_mode: str,
    extract_max_new_tokens: int,
) -> Experience:
    generated: tuple[str, str, list[str]] | None = None
    if extractor_mode in {"model", "model_then_heuristic"}:
        generated = _extract_with_model(
            sample=sample,
            model_config=model_config,
            winner_rollout=winner_rollout,
            loser_rollout=loser_rollout,
            winner_eval=winner_eval,
            loser_eval=loser_eval,
            max_new_tokens=extract_max_new_tokens,
        )
    if generated is None:
        if extractor_mode == "model":
            raise RuntimeError("experience extractor mode 'model' failed to produce JSON output")
        generated = _heuristic_experience(sample=sample, winner_eval=winner_eval, loser_eval=loser_eval)

    kind, content, cues = generated
    return Experience(
        text=content,
        source={
            "sample_id": str(sample.get("sample_id") or ""),
            "winner_score": float(winner_eval.get("total_score", 0.0)),
            "loser_score": float(loser_eval.get("total_score", 0.0)),
        },
        kind=kind,
        schema={"when": cues, "then": content, "tags": [kind]},
        tags=[kind],
        triggers=cues[:4],
        meta={"applicability_cues": cues},
    )


def _current_memory_index(experiences: list[Experience]):
    if not experiences:
        return None
    records: list[MemoryRecord] = []
    for idx, exp in enumerate(experiences, start=1):
        meta = exp.meta if isinstance(exp.meta, dict) else {}
        content = str((exp.schema or {}).get("then") or exp.text or "").strip()
        if not content:
            continue
        cues = list((exp.schema or {}).get("when") or [])
        cues.extend(exp.triggers or [])
        memory_id = str(meta.get("memory_id") or f"dyn_exp_{idx:04d}")
        records.append(
            MemoryRecord(
                memory_id=memory_id,
                type=str(exp.kind or "rule"),
                content=content,
                applicability_cues=[str(x).strip() for x in cues if str(x).strip()],
                stats=meta.get("stats") if isinstance(meta.get("stats"), dict) else {},
                source_path="in_memory",
            )
        )
    return build_memory_index(records)


def _ensure_memory_id(exp: Experience, *, next_id: int) -> Experience:
    meta = dict(exp.meta or {})
    meta.setdefault("memory_id", f"dyn_exp_{next_id:04d}")
    meta.setdefault("stats", {"used": 0, "help": 0, "hurt": 0, "neutral": 0})
    return dataclasses.replace(exp, meta=meta)


def _merge_experience(existing: Experience, new: Experience) -> Experience:
    old_schema = existing.schema if isinstance(existing.schema, dict) else {}
    new_schema = new.schema if isinstance(new.schema, dict) else {}
    merged_when = _merge_unique(
        [str(x) for x in old_schema.get("when", [])],
        [str(x) for x in new_schema.get("when", [])],
        list(existing.triggers or []),
        list(new.triggers or []),
    )
    merged_tags = _merge_unique(list(existing.tags or []), list(new.tags or []), [str(existing.kind or "rule")], [str(new.kind or "rule")])
    meta = dict(existing.meta or {})
    stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else {"used": 0, "help": 0, "hurt": 0, "neutral": 0}
    meta["stats"] = {k: int(stats.get(k, 0)) for k in ("used", "help", "hurt", "neutral")}
    meta["modified_from"] = str(meta.get("memory_id") or "")
    meta["source_count"] = int(meta.get("source_count", 1)) + 1
    content = str(new.text or "").strip()
    if not content:
        content = str(existing.text or "").strip()
    return Experience(
        text=content,
        source=new.source,
        kind=str(new.kind or existing.kind or "rule"),
        schema={"when": merged_when, "then": content, "tags": merged_tags},
        tags=merged_tags,
        triggers=merged_when[:4],
        meta=meta,
    )


def _apply_library_update(
    library: list[Experience],
    *,
    new_exp: Experience,
    similarity_keep: float,
    similarity_modify: float,
    max_library_size: int,
    next_memory_id: int,
) -> tuple[list[Experience], list[dict[str, Any]], int]:
    ops: list[dict[str, Any]] = []
    candidate = _ensure_memory_id(new_exp, next_id=next_memory_id)
    best_idx = -1
    best_ratio = -1.0
    cand_text = canonicalize_experience_text(candidate.text)
    for idx, exp in enumerate(library):
        ratio = difflib.SequenceMatcher(a=canonicalize_experience_text(exp.text), b=cand_text).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx

    updated = list(library)
    if best_idx >= 0 and best_ratio >= float(similarity_keep):
        exp = updated[best_idx]
        meta = dict(exp.meta or {})
        stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else {"used": 0, "help": 0, "hurt": 0, "neutral": 0}
        stats["used"] = int(stats.get("used", 0)) + 1
        meta["stats"] = stats
        updated[best_idx] = dataclasses.replace(exp, meta=meta)
        ops.append({"op": "keep", "memory_id": meta.get("memory_id"), "similarity": round(best_ratio, 4)})
        return updated, ops, next_memory_id

    if best_idx >= 0 and best_ratio >= float(similarity_modify):
        merged = _merge_experience(updated[best_idx], candidate)
        updated[best_idx] = merged
        ops.append(
            {
                "op": "modify",
                "memory_id": (merged.meta or {}).get("memory_id"),
                "similarity": round(best_ratio, 4),
            }
        )
        return updated, ops, next_memory_id

    updated.append(candidate)
    ops.append({"op": "add", "memory_id": (candidate.meta or {}).get("memory_id")})
    next_memory_id += 1

    while len(updated) > int(max_library_size):
        removed = updated.pop(0)
        ops.append({"op": "delete", "memory_id": (removed.meta or {}).get("memory_id"), "reason": "max_library_size"})
    return updated, ops, next_memory_id


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn an offline TF-GRPO-style experience library for API test generation.")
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

    rollouts_log: list[dict[str, Any]] = []
    ops_log: list[dict[str, Any]] = []
    library: list[Experience] = []
    next_memory_id = 1

    for epoch in range(1, int(args.epochs) + 1):
        epoch_samples = list(samples)
        rnd.shuffle(epoch_samples)
        for sample in epoch_samples:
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

            ranked = sorted(candidates, key=lambda row: row["reward_key"], reverse=True)
            winner = ranked[0]
            loser = ranked[-1]
            log_row = {
                "epoch": epoch,
                "sample_id": str(sample.get("sample_id") or ""),
                "retrieved_memory_ids": [hit["memory_id"] for hit in hits],
                "winner_reward_key": winner["reward_key"],
                "loser_reward_key": loser["reward_key"],
                "winner_score": winner["score"],
                "loser_score": loser["score"],
                "group_size": len(candidates),
            }

            if winner["reward_key"] == loser["reward_key"]:
                log_row["group_advantage"] = False
                rollouts_log.append(log_row)
                continue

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
            log_row["group_advantage"] = True
            log_row["distilled_experience"] = {
                "kind": distilled.kind,
                "text": distilled.text,
                "cues": list((distilled.meta or {}).get("applicability_cues") or []),
            }
            log_row["update_ops"] = update_ops
            rollouts_log.append(log_row)
            for op in update_ops:
                ops_log.append(
                    {
                        "epoch": epoch,
                        "sample_id": str(sample.get("sample_id") or ""),
                        **op,
                    }
                )

    experiences_path = out_dir / "experiences.json"
    save_experiences(experiences_path, library)
    _write_jsonl(out_dir / "rollouts.jsonl", rollouts_log)
    _write_jsonl(out_dir / "ops_log.jsonl", ops_log)

    summary = {
        "samples_jsonl": str(args.samples_jsonl),
        "model_config": str(args.model_config),
        "n_selected_samples": len(samples),
        "epochs": int(args.epochs),
        "group_size": int(args.group_size),
        "n_rollout_groups": len(rollouts_log),
        "n_groups_with_advantage": sum(1 for row in rollouts_log if bool(row.get("group_advantage"))),
        "n_learned_experiences": len(library),
        "ops_breakdown": {
            key: sum(1 for row in ops_log if str(row.get("op")) == key)
            for key in ("add", "modify", "keep", "delete")
        },
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
