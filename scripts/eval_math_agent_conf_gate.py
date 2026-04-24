from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from tqdm import tqdm

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.agent_memory import (
    AgentMemoryPolicyConfig,
    AgentStepState,
    BankIndex,
    accept_second_pass,
    build_bank_index,
    compress_state_for_query,
    confidence_from_logprobs,
    confidence_quantile,
    effective_accept_margin,
    format_agent_memory_block,
    retrieve_bank_experiences,
    select_bank_name,
    should_route_to_memory,
    trace_event,
)
from research_tfgrpo.asdiv import ASDivSample, load_asdiv_split
from research_tfgrpo.experience import Experience, experience_triggers, load_experiences
from research_tfgrpo.gsm8k import Gsm8kSample, load_gsm8k_split
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.modeling import decode, generate_with_logprobs, load_model
from research_tfgrpo.multiarith import MultiArithSample, load_multiarith_split
from research_tfgrpo.svamp import SVAMPSample, load_svamp_split
from research_tfgrpo.triggers import extract_triggers


_INT_RE = re.compile(r"[-+]?\d+")
_EXAMPLE_PROBLEM_RE = re.compile(
    r"EXAMPLE:\s*Problem:\s*(.*?)\s*(?:\|\s*Answer\s*:|$)",
    flags=re.IGNORECASE | re.DOTALL,
)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
T = TypeVar("T")
_MATH_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "for",
    "from",
    "with",
    "if",
    "then",
    "there",
    "are",
    "is",
    "was",
    "were",
    "be",
    "how",
    "many",
    "much",
    "what",
    "after",
    "before",
    "into",
    "each",
    "every",
}


def _parse_int(text: str) -> int | None:
    vals = _INT_RE.findall(str(text or ""))
    if not vals:
        return None
    try:
        return int(vals[-1])
    except Exception:
        return None


def _safe_eval_expr(expr: str) -> float | None:
    src = str(expr or "").strip()
    if not src:
        return None
    if len(src) > 200:
        return None

    try:
        node = ast.parse(src, mode="eval")
    except Exception:
        return None

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Constant,
    )
    for sub in ast.walk(node):
        if not isinstance(sub, allowed_nodes):
            return None
        if isinstance(sub, ast.Constant) and not isinstance(sub.value, (int, float)):
            return None

    try:
        out = eval(compile(node, "<calc>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None
    if not isinstance(out, (int, float)):
        return None
    if not np.isfinite(float(out)):
        return None
    return float(out)


def _format_calc_result(v: float | None) -> str:
    if v is None:
        return "ERROR: invalid calculator expression."
    if abs(v - round(v)) <= 1e-9:
        return f"result={int(round(v))}"
    return f"result={v:.6f}"


def _action_quality(step: dict[str, Any]) -> int:
    action = str(step.get("action") or "").strip().lower()
    if action == "answer":
        return 3 if isinstance(step.get("answer_int"), int) else 1
    if action == "calculator":
        expr = str(step.get("expr") or "")
        return 2 if _safe_eval_expr(expr) is not None else 1
    return 0


def _extract_exemplar_problem_text(text: str) -> str:
    raw = str(text or "")
    m = _EXAMPLE_PROBLEM_RE.search(raw)
    if m:
        out = str(m.group(1) or "").strip()
        if out:
            return out
    parts = raw.split("|", 1)
    if parts:
        return str(parts[0]).strip()
    return raw.strip()


def _keyword_tokens(text: str) -> set[str]:
    toks = [t.lower() for t in _TOKEN_RE.findall(str(text or ""))]
    out = {t for t in toks if len(t) >= 4 and t not in _MATH_STOPWORDS}
    return out


def _infer_math_task_type(text: str) -> str:
    q = str(text or "").lower()
    tr = extract_triggers(q)
    if "percent" in tr:
        return "percent"
    if ("distance" in tr) or ("time" in tr and "rate" in tr):
        return "rate_time_distance"
    if "geometry" in tr:
        return "geometry"
    if "fraction" in tr:
        return "fraction"
    if "age" in tr:
        return "age"
    has_mul = ("mul" in tr) or ("rate" in tr)
    has_div = "div" in tr
    has_add = "add" in tr
    has_sub = "sub" in tr
    if (has_mul or has_div) and (has_add or has_sub):
        return "mixed_ops"
    if has_mul and has_div:
        return "mul_div"
    if has_mul:
        return "multiplication"
    if has_div:
        return "division"
    if has_add and has_sub:
        return "add_sub"
    if has_add:
        return "addition"
    if has_sub:
        return "subtraction"
    return "generic"


def _score_exemplar_applicability(
    exp: Experience,
    *,
    question_text: str,
    question_task_type: str,
    question_triggers: set[str],
    question_keywords: set[str],
) -> tuple[bool, int, int, int, str]:
    ex_text = _extract_exemplar_problem_text(str(exp.text or ""))
    ex_task_type = _infer_math_task_type(ex_text)
    ex_triggers = experience_triggers(exp)
    ex_keywords = _keyword_tokens(ex_text)

    task_match = bool((not question_task_type) or (question_task_type == "generic") or (ex_task_type == question_task_type))
    trig_overlap = int(len(set(question_triggers) & set(ex_triggers)))
    kw_overlap = int(len(set(question_keywords) & set(ex_keywords)))
    # Weighted overlap score: prioritize arithmetic-pattern consistency.
    score = int(3 * trig_overlap + kw_overlap + (1 if task_match else 0))
    return task_match, trig_overlap, kw_overlap, score, ex_task_type


def _build_messages(
    *,
    question: str,
    history: list[dict[str, str]],
    memory_block: str = "",
) -> list[dict[str, str]]:
    mem_txt = ""
    if memory_block.strip():
        mem_txt = (
            "\nUse the following policy memories only when they fit the current state.\n"
            f"{memory_block}\n"
        )
    system = (
        "You are a tool-using math agent.\n"
        "Return ONE JSON object only.\n"
        "Allowed actions:\n"
        '1) {"action":"calculator","expr":"<arithmetic expression>"}\n'
        '2) {"action":"answer","answer":"<final integer>"}\n'
        "Rules:\n"
        "- Prefer calculator when arithmetic is uncertain.\n"
        "- Output integer answer only for action=answer.\n"
        "- Do not include extra text outside JSON."
        + mem_txt
    )
    history_lines: list[str] = []
    if history:
        history_lines.append("History:")
        for i, step in enumerate(history, start=1):
            action = str(step.get("action") or "")
            expr = str(step.get("expr") or "")
            obs = str(step.get("observation") or "")
            if expr:
                history_lines.append(f"{i}. action={action} expr={expr} observation={obs}")
            else:
                history_lines.append(f"{i}. action={action} observation={obs}")
    else:
        history_lines.append("History: none")
    user = f"Question: {question}\n" + "\n".join(history_lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_action(raw_text: str) -> dict[str, Any]:
    obj = extract_json_from_text(raw_text)
    if isinstance(obj, dict):
        action = str(obj.get("action", "")).strip().lower()
        expr = str(obj.get("expr", "")).strip() if obj.get("expr") is not None else ""
        answer_text = str(
            obj.get("answer", obj.get("final_answer", obj.get("result", "")))
        ).strip()
        answer_int = _parse_int(answer_text)
        if action in {"finish", "final"}:
            action = "answer"
        if action not in {"calculator", "answer"}:
            if answer_int is not None:
                action = "answer"
            elif expr:
                action = "calculator"
        return {
            "action": action or "invalid",
            "expr": expr,
            "answer_int": answer_int,
            "parsed_ok": action in {"calculator", "answer"},
        }

    # Fallback: if no JSON, still try to recover a final answer.
    ans = _parse_int(raw_text)
    if ans is not None:
        return {"action": "answer", "expr": "", "answer_int": ans, "parsed_ok": False}
    return {"action": "invalid", "expr": "", "answer_int": None, "parsed_ok": False}


def _sample_slice(items: list[T], *, size: int, seed: int) -> list[T]:
    if size <= 0 or size >= len(items):
        return list(items)
    rng = random.Random(int(seed))
    idxs = list(range(len(items)))
    rng.shuffle(idxs)
    return [items[i] for i in idxs[: int(size)]]


def _load_samples(dataset: str, split: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if dataset == "svamp":
        rows: list[SVAMPSample] = load_svamp_split(split)
        for r in rows:
            out.append({"idx": int(r.idx), "question": str(r.question), "answer_int": r.answer_int})
        return out
    if dataset == "asdiv":
        rows: list[ASDivSample] = load_asdiv_split(split)
        for r in rows:
            out.append({"idx": int(r.idx), "question": str(r.question), "answer_int": r.answer_int})
        return out
    if dataset == "multiarith":
        rows: list[MultiArithSample] = load_multiarith_split(split)
        for r in rows:
            out.append({"idx": int(r.idx), "question": str(r.question), "answer_int": r.answer_int})
        return out
    if dataset == "gsm8k":
        rows: list[Gsm8kSample] = load_gsm8k_split(split)
        for r in rows:
            out.append({"idx": int(r.idx), "question": str(r.question), "answer_int": r.answer_int})
        return out
    raise ValueError(f"unsupported dataset: {dataset}")


def _run_one_step(
    loaded,
    *,
    question: str,
    history: list[dict[str, str]],
    memory_block: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    messages = _build_messages(question=question, history=history, memory_block=memory_block)
    gen_ids, logprobs = generate_with_logprobs(
        loaded,
        messages=messages,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        enable_thinking=False,
    )
    text = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True)
    parsed = _parse_action(text)
    return {
        "raw_text": text,
        "action": parsed["action"],
        "expr": parsed["expr"],
        "answer_int": parsed["answer_int"],
        "parsed_ok": bool(parsed["parsed_ok"]),
        "conf": confidence_from_logprobs(logprobs),
        "logprobs_n": int(len(logprobs)),
    }


def _estimate_threshold(
    loaded,
    *,
    samples: list[dict[str, Any]],
    fit_size: int,
    fit_seed: int,
    gate_percentile: float,
    max_new_tokens: int,
) -> float:
    fit = _sample_slice(samples, size=int(fit_size), seed=int(fit_seed))
    confs: list[float] = []
    for row in tqdm(fit, desc="fit-threshold", leave=False):
        step = _run_one_step(
            loaded,
            question=str(row["question"]),
            history=[],
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        c = step.get("conf")
        if isinstance(c, (int, float)) and np.isfinite(float(c)):
            confs.append(float(c))
    q = max(0.0, min(1.0, float(gate_percentile) / 100.0))
    thr = confidence_quantile(confs, q)
    if thr is None:
        return float("inf")
    return float(thr)


def _run_episode(
    loaded,
    *,
    question: str,
    answer_int: int | None,
    policy_cfg: AgentMemoryPolicyConfig,
    banks: dict[str, BankIndex],
    max_steps: int,
    max_new_tokens: int,
    use_policy: bool,
    log_traces: bool,
    accept_quality_conf_slack: float = -1.0,
    allow_exemplar_step0: bool = False,
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    invalid_actions = 0
    tool_calls = 0
    llm_calls = 0
    routed = 0
    accepted_second = 0
    last_route_step = -10**9
    bank_routes: dict[str, int] = {"rule": 0, "exemplar": 0, "error": 0}
    used_memory_refs: list[str] = []
    used_memory_ids: list[str] = []
    final_answer: int | None = None
    traces: list[dict[str, Any]] = []
    question_task_type = _infer_math_task_type(str(question))
    question_triggers = extract_triggers(str(question))
    question_keywords = _keyword_tokens(str(question))

    for step_idx in range(int(max_steps)):
        base = _run_one_step(
            loaded,
            question=question,
            history=history,
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        llm_calls += 1
        chosen = dict(base)
        event = trace_event("base_step", step_idx=int(step_idx), base_conf=base.get("conf"), base_action=base.get("action"))

        if use_policy and banks and should_route_to_memory(base.get("conf"), threshold=float(policy_cfg.gate_threshold)):
            can_route = True
            if int(policy_cfg.route_budget_per_episode) >= 0 and int(routed) >= int(policy_cfg.route_budget_per_episode):
                event.update({"routing_skipped": "budget"})
                can_route = False
            if can_route and int(policy_cfg.route_cooldown_steps) > 0 and int(step_idx - last_route_step) <= int(
                policy_cfg.route_cooldown_steps
            ):
                event.update({"routing_skipped": "cooldown"})
                can_route = False
            if can_route:
                last_obs = str(history[-1]["observation"]) if history else ""
                same_obs_run = 1 if history else 0
                if history and len(history) >= 2:
                    j = len(history) - 2
                    while j >= 0 and str(history[j]["observation"]) == str(history[-1]["observation"]):
                        same_obs_run += 1
                        j -= 1
                obs_low = last_obs.lower()
                stuck_signal = (
                    int(invalid_actions) > 0
                    or same_obs_run >= 2
                    or ("error" in obs_low)
                    or ("invalid" in obs_low)
                    or ("empty" in obs_low)
                )
                state = AgentStepState(
                    question=str(question),
                    step_idx=int(step_idx),
                    last_action=(history[-1]["action"] if history else None),
                    last_observation=(history[-1]["observation"] if history else None),
                    tool_calls=int(tool_calls),
                    invalid_actions=int(invalid_actions),
                    consecutive_same_observation=int(same_obs_run),
                    stuck=bool(stuck_signal),
                )
                query_text = compress_state_for_query(state)
                bank_scores: dict[str, float] = {}
                if str(policy_cfg.bank_selector_mode).lower() != "legacy":
                    for name, bank_obj in banks.items():
                        scores = bank_obj.index.score(query_text)
                        bank_scores[str(name)] = float(max(scores)) if scores else 0.0
                bank_sizes = {str(name): int(len((bank_obj.experiences or []))) for name, bank_obj in banks.items()}
                bank_name = select_bank_name(
                    state,
                    list(banks.keys()),
                    mode=str(policy_cfg.bank_selector_mode),
                    bank_scores=bank_scores,
                    exemplar_stuck_only=bool(policy_cfg.exemplar_stuck_only),
                    exemplar_score_scale=float(policy_cfg.exemplar_score_scale),
                    min_bank_score=float(policy_cfg.min_bank_score),
                    bank_score_margin=float(policy_cfg.bank_score_margin),
                    prefer_error_on_stuck=bool(policy_cfg.prefer_error_on_stuck),
                    bank_sizes=bank_sizes,
                    bank_size_penalty_alpha=float(policy_cfg.bank_size_penalty_alpha),
                )
                if (
                    bool(allow_exemplar_step0)
                    and int(step_idx) <= 0
                    and str(bank_name) == "rule"
                    and ("exemplar" in banks)
                    and str(policy_cfg.bank_selector_mode).lower() == "score_prior"
                ):
                    ex_s = float(bank_scores.get("exemplar", 0.0))
                    ru_s = float(bank_scores.get("rule", 0.0))
                    if ex_s >= (ru_s + float(policy_cfg.bank_score_margin)):
                        bank_name = "exemplar"
                        event.update({"bank_step0_override": "exemplar"})
                bank = banks.get(str(bank_name)) if bank_name else None
                top_k_use = int(policy_cfg.retrieval_top_k)
                exps = retrieve_bank_experiences(
                    bank,
                    query_text=query_text,
                    question_text=str(question),
                    top_k=int(top_k_use),
                    schema_filter_mode=str(policy_cfg.schema_filter_mode),
                    schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                )
                if str(bank_name) == "exemplar" and (
                    bool(policy_cfg.exemplar_task_type_conditioned) or bool(policy_cfg.exemplar_goal_rerank)
                ):
                    candidate_k = int(policy_cfg.exemplar_candidate_top_k)
                    if candidate_k <= 0:
                        candidate_k = max(int(top_k_use), int(top_k_use) * 5)
                    cand = retrieve_bank_experiences(
                        bank,
                        query_text=query_text,
                        question_text=str(question),
                        top_k=int(candidate_k),
                        schema_filter_mode=str(policy_cfg.schema_filter_mode),
                        schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                    )
                    scored: list[tuple[Any, int, int, int, int]] = []
                    for i, item in enumerate(cand):
                        task_ok, trig_ov, kw_ov, score, ex_task_type = _score_exemplar_applicability(
                            item.experience,
                            question_text=str(question),
                            question_task_type=str(question_task_type),
                            question_triggers=set(question_triggers),
                            question_keywords=set(question_keywords),
                        )
                        if bool(policy_cfg.exemplar_task_type_conditioned) and (not bool(task_ok)):
                            continue
                        if question_triggers and int(trig_ov) <= 0 and int(kw_ov) <= 0:
                            continue
                        min_ov = max(0, int(policy_cfg.exemplar_goal_overlap_min))
                        if int(score) < int(min_ov):
                            continue
                        scored.append((item, int(score), int(trig_ov), int(kw_ov), int(i)))
                        event.update(
                            {
                                "question_task_type": str(question_task_type),
                                "question_triggers_n": int(len(question_triggers)),
                            }
                        )
                        if i < 8:
                            event.setdefault("exemplar_candidates_debug", []).append(
                                {
                                    "ref": str(item.ref),
                                    "score": int(score),
                                    "task_ok": bool(task_ok),
                                    "trig_overlap": int(trig_ov),
                                    "kw_overlap": int(kw_ov),
                                    "exp_task_type": str(ex_task_type),
                                }
                            )
                    if bool(policy_cfg.exemplar_goal_rerank):
                        scored.sort(key=lambda x: (-int(x[1]), -int(x[2]), -int(x[3]), int(x[4])))
                    exps = [x[0] for x in scored[: int(top_k_use)]]
                    event.update(
                        {
                            "exemplar_candidate_k": int(candidate_k),
                            "exemplar_after_filter_n": int(len(exps)),
                            "exemplar_goal_overlap_min": int(max(0, int(policy_cfg.exemplar_goal_overlap_min))),
                        }
                    )
                    if (not exps) and bool(policy_cfg.exemplar_fallback_to_rule) and ("rule" in banks):
                        bank_name = "rule"
                        bank = banks.get("rule")
                        exps = retrieve_bank_experiences(
                            bank,
                            query_text=query_text,
                            question_text=str(question),
                            top_k=int(top_k_use),
                            schema_filter_mode=str(policy_cfg.schema_filter_mode),
                            schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                        )
                        event.update({"bank_fallback": "rule_after_exemplar_filter"})
                mem_block = format_agent_memory_block(exps, max_items=int(top_k_use))
                if mem_block.strip():
                    routed += 1
                    last_route_step = int(step_idx)
                    if bank_name in bank_routes:
                        bank_routes[str(bank_name)] += 1
                    second = _run_one_step(
                        loaded,
                        question=question,
                        history=history,
                        memory_block=mem_block,
                        max_new_tokens=int(max_new_tokens),
                    )
                    llm_calls += 1
                    accept_margin_use = effective_accept_margin(
                        policy_cfg,
                        state=state,
                        base_conf=base.get("conf"),
                        has_error_signal=False,
                    )
                    accept_by_conf = accept_second_pass(
                        base_conf=base.get("conf"),
                        second_conf=second.get("conf"),
                        margin=float(accept_margin_use),
                    )
                    base_q = _action_quality(base)
                    second_q = _action_quality(second)
                    accept_by_quality = False
                    base_action_name = str(base.get("action") or "").strip().lower()
                    second_action_name = str(second.get("action") or "").strip().lower()
                    has_tool_evidence = bool(
                        tool_calls > 0 or any(str(h.get("action") or "").strip().lower() == "calculator" for h in history)
                    )
                    early_answer_override_blocked = bool(
                        int(step_idx) <= 0
                        and (not has_tool_evidence)
                        and base_action_name == "calculator"
                        and second_action_name == "answer"
                    )
                    if float(accept_quality_conf_slack) >= 0.0 and int(second_q) > int(base_q):
                        if early_answer_override_blocked:
                            accept_by_quality = False
                        else:
                            base_conf_v = base.get("conf")
                            second_conf_v = second.get("conf")
                            if isinstance(base_conf_v, (int, float)) and isinstance(second_conf_v, (int, float)):
                                if np.isfinite(float(base_conf_v)) and np.isfinite(float(second_conf_v)):
                                    accept_by_quality = float(second_conf_v) >= (
                                        float(base_conf_v) - float(accept_quality_conf_slack)
                                    )
                    if bool(accept_by_conf) or bool(accept_by_quality):
                        chosen = dict(second)
                        accepted_second += 1
                        for item in exps:
                            ref = str(item.ref)
                            used_memory_refs.append(ref)
                            if "#" not in ref:
                                used_memory_ids.append(ref)
                    event.update(
                        {
                            "routed": True,
                            "bank": bank_name,
                            "bank_scores": bank_scores if bank_scores else None,
                            "bank_sizes": bank_sizes if bank_sizes else None,
                            "stuck_signal": bool(stuck_signal),
                            "retrieved_n": int(len(exps)),
                            "retrieved_refs": [str(x.ref) for x in exps[:8]],
                            "second_conf": second.get("conf"),
                            "base_action_quality": int(base_q),
                            "second_action_quality": int(second_q),
                            "accept_by_conf": bool(accept_by_conf),
                            "accept_by_quality": bool(accept_by_quality),
                            "accept_margin_used": float(accept_margin_use),
                            "early_answer_override_blocked": bool(early_answer_override_blocked),
                            "accepted_second": bool(chosen is second or chosen.get("raw_text") == second.get("raw_text")),
                        }
                    )
                else:
                    event.update(
                        {
                            "routed": False,
                            "bank": bank_name,
                            "bank_scores": bank_scores if bank_scores else None,
                            "bank_sizes": bank_sizes if bank_sizes else None,
                            "stuck_signal": bool(stuck_signal),
                            "retrieved_n": 0,
                        }
                    )

        action = str(chosen.get("action") or "invalid").lower()
        expr = str(chosen.get("expr") or "")
        ans = chosen.get("answer_int")
        if not isinstance(ans, int):
            ans = None

        if action == "calculator":
            calc = _safe_eval_expr(expr)
            obs = _format_calc_result(calc)
            history.append({"action": "calculator", "expr": expr, "observation": obs})
            tool_calls += 1
            if calc is None:
                invalid_actions += 1
        elif action == "answer" and ans is not None:
            final_answer = int(ans)
            history.append({"action": "answer", "expr": "", "observation": f"answer={final_answer}"})
            if log_traces:
                traces.append(
                    {
                        "step_idx": int(step_idx),
                        "base": base,
                        "chosen": chosen,
                        "event": event,
                    }
                )
            break
        else:
            invalid_actions += 1
            history.append({"action": "invalid", "expr": expr, "observation": "ERROR: invalid action/answer."})

        if log_traces:
            traces.append({"step_idx": int(step_idx), "base": base, "chosen": chosen, "event": event})

    ok = bool(final_answer is not None and answer_int is not None and int(final_answer) == int(answer_int))
    return {
        "pred": final_answer,
        "ok": bool(ok),
        "llm_calls": int(llm_calls),
        "tool_calls": int(tool_calls),
        "routed_steps": int(routed),
        "accepted_second_steps": int(accepted_second),
        "bank_routes": bank_routes,
        "used_memory_refs": sorted(set(used_memory_refs)),
        "used_memory_ids": sorted(set(used_memory_ids)),
        "trace": traces if log_traces else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="svamp", choices=["svamp", "asdiv", "multiarith", "gsm8k"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--eval_size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit_size", type=int, default=24)
    parser.add_argument("--fit_seed", type=int, default=0)
    parser.add_argument("--gate_percentile", type=float, default=35.0)
    parser.add_argument("--gate_threshold", type=float, default=None)
    parser.add_argument("--accept_margin", type=float, default=0.0)
    parser.add_argument("--accept_margin_mode", type=str, default="fixed", choices=["fixed", "risk"])
    parser.add_argument("--accept_margin_risk_weight", type=float, default=0.0)
    parser.add_argument("--accept_margin_risk_conf_scale", type=float, default=0.02)
    parser.add_argument("--accept_margin_risk_no_progress_min_run", type=int, default=2)
    parser.add_argument("--accept_margin_risk_weight_no_progress", type=float, default=1.0)
    parser.add_argument("--accept_margin_risk_weight_error", type=float, default=1.0)
    parser.add_argument("--accept_margin_risk_weight_low_conf", type=float, default=1.0)
    parser.add_argument("--accept_margin_risk_weight_invalid", type=float, default=0.0)
    parser.add_argument("--accept_margin_risk_invalid_cap", type=int, default=4)
    parser.add_argument("--accept_margin_min", type=float, default=-1e9)
    parser.add_argument("--accept_margin_max", type=float, default=1e9)
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--retrieval_top_k", type=int, default=3)
    parser.add_argument("--schema_filter_mode", type=str, default="loose", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--bank_selector_mode", type=str, default="legacy", choices=["legacy", "score_prior"])
    parser.add_argument("--exemplar_stuck_only", action="store_true", default=False)
    parser.add_argument("--exemplar_task_type_conditioned", action="store_true", default=False)
    parser.add_argument("--exemplar_candidate_top_k", type=int, default=-1)
    parser.add_argument("--no_exemplar_fallback_to_rule", action="store_true", default=False)
    parser.add_argument("--exemplar_goal_rerank", action="store_true", default=False)
    parser.add_argument("--exemplar_goal_overlap_min", type=int, default=0)
    parser.add_argument("--allow_exemplar_step0", action="store_true", default=False)
    parser.add_argument("--exemplar_score_scale", type=float, default=1.0)
    parser.add_argument("--min_bank_score", type=float, default=0.0)
    parser.add_argument("--bank_score_margin", type=float, default=0.0)
    parser.add_argument("--prefer_error_on_stuck", action="store_true", default=False)
    parser.add_argument("--bank_size_penalty_alpha", type=float, default=0.0)
    parser.add_argument("--route_budget_per_episode", type=int, default=-1)
    parser.add_argument("--route_cooldown_steps", type=int, default=0)
    parser.add_argument("--rule_experiences_json", type=str, default=None)
    parser.add_argument("--exemplar_experiences_json", type=str, default=None)
    parser.add_argument("--error_experiences_json", type=str, default=None)
    parser.add_argument("--accept_quality_conf_slack", type=float, default=-1.0)
    parser.add_argument("--log_traces", action="store_true", default=False)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    loaded = load_model(str(args.model_path))
    samples_all = _load_samples(str(args.dataset), str(args.split))
    samples = _sample_slice(samples_all, size=int(args.eval_size), seed=int(args.seed))

    rule_exps: list[Experience] = load_experiences(args.rule_experiences_json) if args.rule_experiences_json else []
    exemplar_exps: list[Experience] = load_experiences(args.exemplar_experiences_json) if args.exemplar_experiences_json else []
    error_exps: list[Experience] = load_experiences(args.error_experiences_json) if args.error_experiences_json else []

    banks: dict[str, BankIndex] = {}
    rule_bank = build_bank_index("rule", [e for e in rule_exps if not bool((e.meta or {}).get("disabled"))])
    if rule_bank is not None:
        banks["rule"] = rule_bank
    exemplar_bank = build_bank_index("exemplar", [e for e in exemplar_exps if not bool((e.meta or {}).get("disabled"))])
    if exemplar_bank is not None:
        banks["exemplar"] = exemplar_bank
    error_bank = build_bank_index("error", [e for e in error_exps if not bool((e.meta or {}).get("disabled"))])
    if error_bank is not None:
        banks["error"] = error_bank

    if args.gate_threshold is not None:
        gate_threshold = float(args.gate_threshold)
    else:
        gate_threshold = _estimate_threshold(
            loaded,
            samples=samples_all,
            fit_size=int(args.fit_size),
            fit_seed=int(args.fit_seed),
            gate_percentile=float(args.gate_percentile),
            max_new_tokens=int(args.max_new_tokens),
        )

    policy_cfg = AgentMemoryPolicyConfig(
        gate_threshold=float(gate_threshold),
        accept_margin=float(args.accept_margin),
        accept_margin_mode=str(args.accept_margin_mode),
        accept_margin_risk_weight=float(args.accept_margin_risk_weight),
        accept_margin_risk_conf_scale=float(args.accept_margin_risk_conf_scale),
        accept_margin_risk_no_progress_min_run=int(args.accept_margin_risk_no_progress_min_run),
        accept_margin_risk_weight_no_progress=float(args.accept_margin_risk_weight_no_progress),
        accept_margin_risk_weight_error=float(args.accept_margin_risk_weight_error),
        accept_margin_risk_weight_low_conf=float(args.accept_margin_risk_weight_low_conf),
        accept_margin_risk_weight_invalid=float(args.accept_margin_risk_weight_invalid),
        accept_margin_risk_invalid_cap=int(args.accept_margin_risk_invalid_cap),
        accept_margin_min=float(args.accept_margin_min),
        accept_margin_max=float(args.accept_margin_max),
        retrieval_top_k=int(args.retrieval_top_k),
        schema_filter_mode=str(args.schema_filter_mode),
        schema_filter_min_token_len=int(args.schema_filter_min_token_len),
        bank_selector_mode=str(args.bank_selector_mode),
        exemplar_stuck_only=bool(args.exemplar_stuck_only),
        exemplar_task_type_conditioned=bool(args.exemplar_task_type_conditioned),
        exemplar_fallback_to_rule=not bool(args.no_exemplar_fallback_to_rule),
        exemplar_candidate_top_k=int(args.exemplar_candidate_top_k),
        exemplar_goal_rerank=bool(args.exemplar_goal_rerank),
        exemplar_goal_overlap_min=int(args.exemplar_goal_overlap_min),
        exemplar_score_scale=float(args.exemplar_score_scale),
        min_bank_score=float(args.min_bank_score),
        bank_score_margin=float(args.bank_score_margin),
        prefer_error_on_stuck=bool(args.prefer_error_on_stuck),
        bank_size_penalty_alpha=float(args.bank_size_penalty_alpha),
        route_budget_per_episode=int(args.route_budget_per_episode),
        route_cooldown_steps=int(args.route_cooldown_steps),
    )

    rows: list[dict[str, Any]] = []
    help_n = 0
    hurt_n = 0
    base_ok_n = 0
    policy_ok_n = 0
    base_calls = 0
    policy_calls = 0
    routed_steps_total = 0
    accepted_second_total = 0
    bank_route_totals = {"rule": 0, "exemplar": 0, "error": 0}

    for row in tqdm(samples, desc=f"agent-eval-{args.dataset}"):
        idx = int(row["idx"])
        q = str(row["question"])
        gt = row.get("answer_int")
        gt_int = int(gt) if isinstance(gt, int) else None

        base = _run_episode(
            loaded,
            question=q,
            answer_int=gt_int,
            policy_cfg=policy_cfg,
            banks={},
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=False,
            log_traces=bool(args.log_traces),
            accept_quality_conf_slack=float(args.accept_quality_conf_slack),
            allow_exemplar_step0=bool(args.allow_exemplar_step0),
        )
        pol = _run_episode(
            loaded,
            question=q,
            answer_int=gt_int,
            policy_cfg=policy_cfg,
            banks=banks,
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=True,
            log_traces=bool(args.log_traces),
            accept_quality_conf_slack=float(args.accept_quality_conf_slack),
            allow_exemplar_step0=bool(args.allow_exemplar_step0),
        )

        base_ok = bool(base["ok"])
        policy_ok = bool(pol["ok"])
        base_ok_n += int(base_ok)
        policy_ok_n += int(policy_ok)
        base_calls += int(base["llm_calls"])
        policy_calls += int(pol["llm_calls"])
        routed_steps_total += int(pol["routed_steps"])
        accepted_second_total += int(pol["accepted_second_steps"])
        for key in bank_route_totals.keys():
            bank_route_totals[key] += int((pol.get("bank_routes") or {}).get(key, 0))

        help_i = (not base_ok) and policy_ok
        hurt_i = base_ok and (not policy_ok)
        help_n += int(help_i)
        hurt_n += int(hurt_i)

        out_row: dict[str, Any] = {
            f"{args.dataset}_idx": int(idx),
            "gt": gt_int,
            "base_pred": base.get("pred"),
            "base_ok": base_ok,
            "policy_pred": pol.get("pred"),
            "ok": policy_ok,
            "help": bool(help_i),
            "hurt": bool(hurt_i),
            "base_llm_calls": int(base["llm_calls"]),
            "policy_llm_calls": int(pol["llm_calls"]),
            "policy_routed_steps": int(pol["routed_steps"]),
            "policy_accepted_second_steps": int(pol["accepted_second_steps"]),
            "policy_bank_routes": pol.get("bank_routes"),
            "policy_used_memory_refs": pol.get("used_memory_refs"),
            "policy_used_memory_ids": pol.get("used_memory_ids"),
        }
        if args.log_traces:
            out_row["base_trace"] = base.get("trace")
            out_row["policy_trace"] = pol.get("trace")
        rows.append(out_row)

    n = max(len(rows), 1)
    out = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "eval_size": int(len(rows)),
        "seed": int(args.seed),
        "fit_size": int(args.fit_size),
        "fit_seed": int(args.fit_seed),
        "gate_percentile": float(args.gate_percentile),
        "gate_threshold": float(gate_threshold),
        "accept_margin": float(args.accept_margin),
        "accept_margin_mode": str(args.accept_margin_mode),
        "accept_margin_risk_weight": float(args.accept_margin_risk_weight),
        "accept_margin_risk_conf_scale": float(args.accept_margin_risk_conf_scale),
        "accept_margin_risk_no_progress_min_run": int(args.accept_margin_risk_no_progress_min_run),
        "accept_margin_risk_weight_no_progress": float(args.accept_margin_risk_weight_no_progress),
        "accept_margin_risk_weight_error": float(args.accept_margin_risk_weight_error),
        "accept_margin_risk_weight_low_conf": float(args.accept_margin_risk_weight_low_conf),
        "accept_margin_risk_weight_invalid": float(args.accept_margin_risk_weight_invalid),
        "accept_margin_risk_invalid_cap": int(args.accept_margin_risk_invalid_cap),
        "accept_margin_min": float(args.accept_margin_min),
        "accept_margin_max": float(args.accept_margin_max),
        "retrieval_top_k": int(args.retrieval_top_k),
        "schema_filter_mode": str(args.schema_filter_mode),
        "bank_selector_mode": str(args.bank_selector_mode),
        "exemplar_stuck_only": bool(args.exemplar_stuck_only),
        "exemplar_task_type_conditioned": bool(args.exemplar_task_type_conditioned),
        "exemplar_candidate_top_k": int(args.exemplar_candidate_top_k),
        "exemplar_fallback_to_rule": bool(not args.no_exemplar_fallback_to_rule),
        "exemplar_goal_rerank": bool(args.exemplar_goal_rerank),
        "exemplar_goal_overlap_min": int(args.exemplar_goal_overlap_min),
        "allow_exemplar_step0": bool(args.allow_exemplar_step0),
        "exemplar_score_scale": float(args.exemplar_score_scale),
        "min_bank_score": float(args.min_bank_score),
        "bank_score_margin": float(args.bank_score_margin),
        "prefer_error_on_stuck": bool(args.prefer_error_on_stuck),
        "bank_size_penalty_alpha": float(args.bank_size_penalty_alpha),
        "route_budget_per_episode": int(args.route_budget_per_episode),
        "route_cooldown_steps": int(args.route_cooldown_steps),
        "accept_quality_conf_slack": float(args.accept_quality_conf_slack),
        "max_steps": int(args.max_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "banks": sorted(list(banks.keys())),
        "summary": {
            "baseline_acc": float(base_ok_n / n),
            "policy_acc": float(policy_ok_n / n),
            "delta_acc": float((policy_ok_n - base_ok_n) / n),
            "help": int(help_n),
            "hurt": int(hurt_n),
            "help_minus_hurt": int(help_n - hurt_n),
            "help_minus_hurt_per_q": float((help_n - hurt_n) / n),
            "baseline_calls_per_q": float(base_calls / n),
            "policy_calls_per_q": float(policy_calls / n),
            "delta_calls_per_q": float((policy_calls - base_calls) / n),
            "policy_routed_steps_total": int(routed_steps_total),
            "policy_accepted_second_steps_total": int(accepted_second_total),
            "policy_bank_routes_total": bank_route_totals,
        },
        "rows": rows,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
