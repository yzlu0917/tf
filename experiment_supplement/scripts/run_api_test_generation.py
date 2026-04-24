#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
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

from experiment_supplement.scoring import evaluate_test_suite, load_json, load_jsonl, load_scoring_config, parse_json_text
from experiment_supplement.modeling import decode, generate_with_logprobs, load_model
from experiment_supplement.tag_policy import (
    accept_second_pass,
    build_memory_index,
    build_query_text,
    confidence_from_logprobs,
    format_memory_block,
    load_memory_records,
    retrieve_memories,
    should_route_to_second_pass,
)


def _load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _render_prompt(template: str, values: dict[str, Any]) -> str:
    return str(template).format(**values)


def _extract_message_text(choice: dict[str, Any]) -> str:
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return ""


def _extract_logprobs(choice: dict[str, Any]) -> list[float]:
    logprobs = choice.get("logprobs") or {}
    content = logprobs.get("content")
    if not isinstance(content, list):
        return []
    vals: list[float] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        value = item.get("logprob")
        try:
            vals.append(float(value))
        except Exception:
            continue
    return vals


def _call_chat_completion(
    *,
    prompt: str,
    model_config: dict[str, Any],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    base_url = str(model_config.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
    if not base_url:
        raise RuntimeError("missing base_url in model config or OPENAI_BASE_URL")

    model_name = str(os.environ.get(str(model_config.get("model_env") or "")) or model_config.get("model") or os.environ.get("OPENAI_MODEL") or "").strip()
    if not model_name:
        raise RuntimeError("missing model name in config/model env")

    api_key_env = str(model_config.get("api_key_env") or "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise RuntimeError(f"missing API key env {api_key_env}")

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if bool(model_config.get("supports_response_format_json", False)):
        payload["response_format"] = {"type": "json_object"}
    if bool(model_config.get("supports_logprobs", False)):
        payload["logprobs"] = True
        payload["top_logprobs"] = 1

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    extra_headers = model_config.get("extra_headers")
    if isinstance(extra_headers, dict):
        headers.update({str(k): str(v) for k, v in extra_headers.items()})

    url = f"{base_url}/chat/completions"
    started = time.perf_counter()
    response = requests.post(
        url,
        headers=headers,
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
    raw_output = _extract_message_text(choice)
    logprobs = _extract_logprobs(choice)
    parsed_output, parse_error = parse_json_text(raw_output)
    return {
        "raw_output": raw_output,
        "parsed_output": parsed_output,
        "parse_error": parse_error,
        "valid_json": parse_error is None,
        "logprobs": logprobs,
        "mean_logprob": confidence_from_logprobs(logprobs),
        "latency_ms": round(latency_ms, 4),
        "usage": obj.get("usage") or {},
        "model": obj.get("model") or model_name,
    }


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


def _call_local_hf(
    *,
    prompt: str,
    model_config: dict[str, Any],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    if float(temperature) != 0.0:
        raise RuntimeError("local_hf runner currently supports temperature=0 only")
    loaded = _get_local_model(model_config)
    started = time.perf_counter()
    gen_ids, logprobs = generate_with_logprobs(
        loaded,
        messages=[{"role": "user", "content": prompt}],
        max_new_tokens=int(max_tokens),
        do_sample=False,
        enable_thinking=bool(model_config.get("enable_thinking", False)),
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    raw_output = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True)
    parsed_output, parse_error = parse_json_text(raw_output)
    return {
        "raw_output": raw_output,
        "parsed_output": parsed_output,
        "parse_error": parse_error,
        "valid_json": parse_error is None,
        "logprobs": logprobs,
        "mean_logprob": confidence_from_logprobs(logprobs),
        "latency_ms": round(latency_ms, 4),
        "usage": {},
        "model": str(model_config.get("model_path") or ""),
    }


def _generate_once(
    *,
    prompt: str,
    model_config: dict[str, Any],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    provider = str(model_config.get("provider") or "openai_compatible").strip().lower()
    if provider == "local_hf":
        return _call_local_hf(
            prompt=prompt,
            model_config=model_config,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return _call_chat_completion(
        prompt=prompt,
        model_config=model_config,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _prompt_values(sample: dict[str, Any], *, schema_text: str, previous_output_json: str = "", memory_block: str = "") -> dict[str, Any]:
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
        "previous_output_json": previous_output_json,
        "memory_block": memory_block,
    }


def _load_first_pass_cache(path: str | Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
        sample_id = str(obj.get("sample_id") or "").strip()
        if not sample_id:
            continue
        nested = obj.get("first_pass") if isinstance(obj.get("first_pass"), dict) else {}
        rows[sample_id] = {
            "raw_output": nested.get("raw_output", obj.get("raw_output")),
            "parsed_output": nested.get("parsed_output", obj.get("parsed_output")),
            "valid_json": nested.get("valid_json", obj.get("valid_json")),
            "mean_logprob": nested.get("mean_logprob", obj.get("mean_logprob")),
            "latency_ms": nested.get("latency_ms", obj.get("latency_ms")),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified runner for Baseline / Retry / TAG on API test generation.")
    parser.add_argument("--samples_jsonl", type=str, required=True)
    parser.add_argument("--method", type=str, choices=["baseline", "retry", "tag"], required=True)
    parser.add_argument("--baseline_prompt", type=str, required=True)
    parser.add_argument("--retry_prompt", type=str, default=None)
    parser.add_argument("--tag_second_pass_prompt", type=str, default=None)
    parser.add_argument("--schema_path", type=str, required=True)
    parser.add_argument("--scoring_config", type=str, required=True)
    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--memory_paths", nargs="*", default=[])
    parser.add_argument("--out_jsonl", type=str, required=True)
    parser.add_argument("--tau", type=float, default=-0.7)
    parser.add_argument("--accept_margin", type=float, default=0.02)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--schema_filter_mode", type=str, choices=["off", "loose", "strict"], default="loose")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1800)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--first_pass_jsonl", type=str, default=None)
    args = parser.parse_args()

    schema_obj = load_json(args.schema_path)
    schema_text = json.dumps(schema_obj, ensure_ascii=False, indent=2)
    scoring_cfg = load_scoring_config(args.scoring_config)
    model_cfg = load_json(args.model_config)
    baseline_template = _load_text(args.baseline_prompt)
    retry_template = _load_text(args.retry_prompt) if args.retry_prompt else baseline_template
    tag_template = _load_text(args.tag_second_pass_prompt) if args.tag_second_pass_prompt else retry_template

    samples = load_jsonl(args.samples_jsonl)
    if int(args.limit) > 0:
        samples = samples[: int(args.limit)]

    first_pass_cache = _load_first_pass_cache(args.first_pass_jsonl) if args.first_pass_jsonl else {}

    memory_index = None
    if args.method == "tag":
        memory_index = build_memory_index(load_memory_records(list(args.memory_paths)))

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            sample_id = str(sample.get("sample_id") or "")
            if first_pass_cache:
                first_pass = first_pass_cache.get(sample_id)
                if first_pass is None:
                    raise RuntimeError(f"missing cached first pass for sample_id={sample_id}")
            else:
                base_prompt = _render_prompt(
                    baseline_template,
                    _prompt_values(sample, schema_text=schema_text),
                )
                first_pass = _generate_once(
                    prompt=base_prompt,
                    model_config=model_cfg,
                    temperature=float(args.temperature),
                    max_tokens=int(args.max_tokens),
                )
            first_eval = evaluate_test_suite(sample, first_pass.get("parsed_output"), schema_obj=schema_obj, scoring_config=scoring_cfg)
            route_triggered = False
            accepted_second_pass = False
            retrieval_hits = []
            second_pass: dict[str, Any] | None = None
            final_output = first_pass
            final_eval = first_eval

            if args.method in {"retry", "tag"}:
                route_triggered = should_route_to_second_pass(first_pass.get("mean_logprob"), threshold=float(args.tau))
                if route_triggered:
                    previous_json = json.dumps(first_pass.get("parsed_output"), ensure_ascii=False, indent=2) if first_pass.get("parsed_output") is not None else str(first_pass.get("raw_output") or "")
                    memory_block = ""
                    prompt_template = retry_template
                    if args.method == "tag":
                        retrieval_hits = retrieve_memories(
                            memory_index,
                            query_text=build_query_text(sample),
                            top_k=int(args.top_k),
                            schema_filter_mode=str(args.schema_filter_mode),
                        )
                        memory_block = format_memory_block(retrieval_hits, max_items=int(args.top_k))
                        prompt_template = tag_template

                    second_prompt = _render_prompt(
                        prompt_template,
                        _prompt_values(
                            sample,
                            schema_text=schema_text,
                            previous_output_json=previous_json,
                            memory_block=memory_block,
                        ),
                    )
                    second_pass = _generate_once(
                        prompt=second_prompt,
                        model_config=model_cfg,
                        temperature=float(args.temperature),
                        max_tokens=int(args.max_tokens),
                    )
                    second_eval = evaluate_test_suite(sample, second_pass.get("parsed_output"), schema_obj=schema_obj, scoring_config=scoring_cfg)
                    decision = accept_second_pass(
                        base_conf=first_pass.get("mean_logprob"),
                        second_conf=second_pass.get("mean_logprob"),
                        margin=float(args.accept_margin),
                        base_eval=first_eval,
                        second_eval=second_eval,
                    )
                    accepted_second_pass = bool(decision.get("accepted"))
                    if accepted_second_pass:
                        final_output = second_pass
                        final_eval = second_eval
                    if second_pass is not None:
                        second_pass["accept_decision"] = decision

            total_latency_ms = float(first_pass.get("latency_ms", 0.0)) + float((second_pass or {}).get("latency_ms", 0.0))
            record = {
                "sample_id": sample_id,
                "method": args.method,
                "prompt_version": {
                    "baseline": str(args.baseline_prompt),
                    "retry": str(args.retry_prompt or ""),
                    "tag_second_pass": str(args.tag_second_pass_prompt or ""),
                },
                "call_count": 2 if second_pass is not None else 1,
                "route_triggered": route_triggered,
                "accepted_second_pass": accepted_second_pass,
                "retrieved_memory_ids": [hit.memory_id for hit in retrieval_hits],
                "raw_output": final_output.get("raw_output"),
                "parsed_output": final_output.get("parsed_output"),
                "valid_json": bool(final_output.get("valid_json")),
                "mean_logprob": final_output.get("mean_logprob"),
                "latency_ms": round(total_latency_ms, 4),
                "first_pass": {
                    "raw_output": first_pass.get("raw_output"),
                    "parsed_output": first_pass.get("parsed_output"),
                    "valid_json": first_pass.get("valid_json"),
                    "mean_logprob": first_pass.get("mean_logprob"),
                    "latency_ms": first_pass.get("latency_ms"),
                    "evaluation": first_eval,
                },
                "second_pass": second_pass,
                "final_evaluation": final_eval,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
