from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scienceworld import ScienceWorldEnv
from tqdm import tqdm

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.agent_memory import (  # noqa: E402
    AgentMemoryPolicyConfig,
    AgentStepState,
    BankIndex,
    accept_second_pass,
    build_bank_index,
    confidence_from_logprobs,
    confidence_quantile,
    effective_accept_margin,
    effective_bank_top_k,
    effective_route_budget,
    format_agent_memory_block,
    retrieve_bank_experiences,
    select_bank_name,
    should_route_to_memory,
    trace_event,
)
from research_tfgrpo.experience import Experience, load_experiences  # noqa: E402
from research_tfgrpo.json_utils import extract_json_from_text  # noqa: E402
from research_tfgrpo.modeling import decode, generate_with_logprobs, load_model  # noqa: E402


def _make_env(*, max_steps: int):
    return ScienceWorldEnv(envStepLimit=int(max_steps))


def _split_variations(env: ScienceWorldEnv, *, split: str) -> list[int]:
    s = str(split).strip().lower()
    if s == "train":
        return list(env.get_variations_train())
    if s == "dev":
        return list(env.get_variations_dev())
    if s == "test":
        return list(env.get_variations_test())
    raise ValueError(f"unsupported split: {split}")


def _collect_episodes(*, split: str, simplification: str, max_steps: int) -> list[dict[str, Any]]:
    env = _make_env(max_steps=int(max_steps))
    out: list[dict[str, Any]] = []
    try:
        for task_name in list(env.get_task_names()):
            env.load(str(task_name), 0, str(simplification))
            vars_for_split = _split_variations(env, split=str(split))
            for variation_idx in vars_for_split:
                out.append({"task_name": str(task_name), "variation_idx": int(variation_idx)})
    finally:
        env.close()
    return out


def _sample_episodes(episodes: list[dict[str, Any]], *, size: int, seed: int) -> list[dict[str, Any]]:
    if int(size) <= 0 or int(size) >= len(episodes):
        return list(episodes)
    arr = list(episodes)
    rng = random.Random(int(seed))
    rng.shuffle(arr)
    return arr[: int(size)]


def _build_messages(
    *,
    task_name: str,
    task_goal: str,
    observation: str,
    valid_commands: list[str],
    history: list[dict[str, str]],
    memory_block: str = "",
) -> list[dict[str, str]]:
    mem_txt = ""
    if memory_block.strip():
        mem_txt = (
            "\nUse the following policy memories only when they match the current state.\n"
            f"{memory_block}\n"
        )
    valid_txt = "\n".join(f"- {c}" for c in valid_commands[:80])
    hist_lines: list[str] = []
    for i, h in enumerate(history[-6:], start=max(1, len(history) - 5)):
        hist_lines.append(f"{i}. action={h.get('action','')} obs={h.get('observation','')[:220]}")
    hist_txt = "\n".join(hist_lines) if hist_lines else "none"
    system = (
        "You are a ScienceWorld text agent.\n"
        "Return ONE JSON object only: {\"action\": \"<one command from valid commands>\"}\n"
        "Never invent new commands. Pick from valid commands exactly.\n"
        "Optimize for solving the task and increasing task score.\n"
        + mem_txt
    )
    user = (
        f"Task name:\n{task_name}\n\n"
        f"Task objective:\n{task_goal}\n\n"
        f"Observation:\n{observation}\n\n"
        f"Recent history:\n{hist_txt}\n\n"
        f"Valid commands:\n{valid_txt}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _run_one_step(
    loaded,
    *,
    task_name: str,
    task_goal: str,
    observation: str,
    valid_commands: list[str],
    history: list[dict[str, str]],
    memory_block: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    msgs = _build_messages(
        task_name=str(task_name),
        task_goal=str(task_goal),
        observation=str(observation),
        valid_commands=list(valid_commands),
        history=list(history),
        memory_block=str(memory_block),
    )
    gen_ids, logprobs = generate_with_logprobs(
        loaded,
        messages=msgs,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        enable_thinking=False,
    )
    raw = decode(loaded.tokenizer, gen_ids, skip_special_tokens=True)
    obj = extract_json_from_text(raw)
    cmd = ""
    if isinstance(obj, dict):
        cmd = str(obj.get("action") or "").strip()
    if not cmd:
        cmd = str(raw.splitlines()[0] if raw.strip() else "").strip()
    return {
        "raw_text": str(raw),
        "action_text": str(cmd),
        "conf": confidence_from_logprobs(logprobs),
        "logprobs_n": int(len(logprobs)),
    }


def _match_command(candidate: str, valid_commands: list[str]) -> tuple[str, bool]:
    cand = str(candidate or "").strip()
    if not valid_commands:
        return "look around", False
    if cand in valid_commands:
        return cand, True
    low_map = {str(x).lower(): str(x) for x in valid_commands}
    if cand.lower() in low_map:
        return low_map[cand.lower()], True
    for x in valid_commands:
        sx = str(x)
        if cand and cand.lower() in sx.lower():
            return sx, True
    for x in valid_commands:
        if str(x).lower().startswith("look around"):
            return str(x), False
    for x in valid_commands:
        if str(x).lower().startswith("wait"):
            return str(x), False
    return str(valid_commands[0]), False


def _bank_top_k(policy_cfg: AgentMemoryPolicyConfig, bank_name: str, *, bank_size: int = 0) -> int:
    return int(effective_bank_top_k(policy_cfg, str(bank_name), bank_size=int(bank_size)))


def _build_query_text(
    *,
    task_name: str,
    task_goal: str,
    step_idx: int,
    last_action: str | None,
    last_observation: str | None,
    invalid_actions: int,
    stuck: bool,
) -> str:
    return (
        "task_type: scienceworld\n"
        f"task_name: {str(task_name)}\n"
        f"goal: {str(task_goal)}\n"
        f"step: {int(step_idx)}\n"
        f"last_action: {str(last_action or 'none')}\n"
        f"last_observation: {str(last_observation or 'none')}\n"
        f"invalid_actions: {int(invalid_actions)}\n"
        f"stuck: {bool(stuck)}"
    )


def _run_episode(
    loaded,
    *,
    task_name: str,
    variation_idx: int,
    simplification: str,
    policy_cfg: AgentMemoryPolicyConfig,
    banks: dict[str, BankIndex],
    max_steps: int,
    max_new_tokens: int,
    use_policy: bool,
    score_success_threshold: float,
    log_traces: bool,
) -> dict[str, Any]:
    env = _make_env(max_steps=int(max_steps))
    env.load(str(task_name), int(variation_idx), str(simplification))
    obs, infos = env.reset()
    task_goal = str(env.get_task_description() or "")

    history: list[dict[str, str]] = []
    invalid_actions = 0
    llm_calls = 0
    routed = 0
    accepted_second = 0
    last_route_step = -10**9
    bank_routes = {"rule": 0, "exemplar": 0, "error": 0}
    used_memory_refs: list[str] = []
    used_memory_ids: list[str] = []
    done = False
    final_score = float((infos or {}).get("score", 0.0))
    traces: list[dict[str, Any]] = []

    for step_idx in range(int(max_steps)):
        valid_commands = list(env.get_valid_action_object_combinations() or [])
        if not valid_commands:
            valid_commands = ["look around", "wait"]
        base = _run_one_step(
            loaded,
            task_name=str(task_name),
            task_goal=str(task_goal),
            observation=str(obs),
            valid_commands=valid_commands,
            history=history,
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        llm_calls += 1
        chosen = dict(base)
        event = trace_event("base_step", step_idx=int(step_idx), base_conf=base.get("conf"))

        same_obs_run = 1 if history else 0
        if history and len(history) >= 2:
            j = len(history) - 2
            while j >= 0 and str(history[j]["observation"]) == str(history[-1]["observation"]):
                same_obs_run += 1
                j -= 1
        obs_low = str(history[-1]["observation"]).lower() if history else ""
        has_error_signal = (
            ("error" in obs_low)
            or ("invalid" in obs_low)
            or ("nothing happens" in obs_low)
            or ("cannot" in obs_low)
        )
        stuck_signal = (
            int(invalid_actions) > 0
            or same_obs_run >= 2
            or bool(has_error_signal)
        )
        current_score = float((infos or {}).get("score", 0.0))
        bad_score_risk = bool(float(current_score) <= float(policy_cfg.route_risk_bad_score_threshold))
        state = AgentStepState(
            question=str(task_goal),
            step_idx=int(step_idx),
            last_action=(history[-1]["action"] if history else None),
            last_observation=(history[-1]["observation"] if history else None),
            tool_calls=0,
            invalid_actions=int(invalid_actions),
            consecutive_same_observation=int(same_obs_run),
            stuck=bool(stuck_signal),
        )

        if use_policy and banks and should_route_to_memory(base.get("conf"), threshold=float(policy_cfg.gate_threshold)):
            can_route = True
            if bool(policy_cfg.route_only_on_risk):
                base_conf_cur = base.get("conf")
                risk_conf_gate = float(policy_cfg.gate_threshold) - max(0.0, float(policy_cfg.route_risk_conf_margin))
                low_conf_delta = 0.0
                if base_conf_cur is None:
                    low_conf_risk = True
                else:
                    low_conf_delta = max(0.0, float(risk_conf_gate) - float(base_conf_cur))
                    low_conf_risk = bool(float(base_conf_cur) <= float(risk_conf_gate))
                no_progress_min_run = max(1, int(policy_cfg.route_risk_no_progress_min_run))
                route_no_progress = bool(int(same_obs_run) >= int(no_progress_min_run))
                risk_mode = str(policy_cfg.route_risk_mode or "or").strip().lower()
                if risk_mode == "score":
                    conf_scale = max(1e-6, float(policy_cfg.route_risk_conf_scale))
                    # Keep unknown confidence conservative in score mode.
                    low_conf_strength = 1.0 if base_conf_cur is None else float(low_conf_delta / conf_scale)
                    no_progress_strength = max(0.0, float(int(same_obs_run) - (int(no_progress_min_run) - 1)))
                    error_strength = 1.0 if bool(has_error_signal) else 0.0
                    invalid_cap = max(1, int(policy_cfg.route_risk_invalid_cap))
                    invalid_strength = min(float(max(0, int(invalid_actions))), float(invalid_cap)) / float(invalid_cap)
                    bad_score_strength = 1.0 if bool(bad_score_risk) else 0.0
                    risk_score = (
                        float(policy_cfg.route_risk_weight_no_progress) * float(no_progress_strength)
                        + float(policy_cfg.route_risk_weight_error) * float(error_strength)
                        + float(policy_cfg.route_risk_weight_low_conf) * float(low_conf_strength)
                        + float(policy_cfg.route_risk_weight_invalid) * float(invalid_strength)
                        + float(policy_cfg.route_risk_weight_bad_score) * float(bad_score_strength)
                    )
                    risk_trigger = bool(float(risk_score) >= float(policy_cfg.route_risk_score_threshold))
                    event.update(
                        {
                            "route_risk_gate_enabled": True,
                            "route_risk_mode": str(risk_mode),
                            "route_risk_no_progress": bool(route_no_progress),
                            "route_risk_has_error": bool(has_error_signal),
                            "route_risk_low_conf": bool(low_conf_risk),
                            "route_risk_low_conf_delta": float(low_conf_delta),
                            "route_risk_low_conf_strength": float(low_conf_strength),
                            "route_risk_no_progress_strength": float(no_progress_strength),
                            "route_risk_error_strength": float(error_strength),
                            "route_risk_invalid_strength": float(invalid_strength),
                            "route_risk_current_score": float(current_score),
                            "route_risk_bad_score": bool(bad_score_risk),
                            "route_risk_bad_score_strength": float(bad_score_strength),
                            "route_risk_score": float(risk_score),
                            "route_risk_score_threshold": float(policy_cfg.route_risk_score_threshold),
                            "route_risk_trigger": bool(risk_trigger),
                        }
                    )
                else:
                    risk_trigger = bool(route_no_progress) or bool(has_error_signal) or bool(low_conf_risk)
                    event.update(
                        {
                            "route_risk_gate_enabled": True,
                            "route_risk_mode": str(risk_mode),
                            "route_risk_no_progress": bool(route_no_progress),
                            "route_risk_has_error": bool(has_error_signal),
                            "route_risk_low_conf": bool(low_conf_risk),
                            "route_risk_low_conf_delta": float(low_conf_delta),
                            "route_risk_current_score": float(current_score),
                            "route_risk_bad_score": bool(bad_score_risk),
                            "route_risk_trigger": bool(risk_trigger),
                        }
                    )
                if (not bool(risk_trigger)) and bool(policy_cfg.route_risk_force_min_budget):
                    min_budget = max(0, int(policy_cfg.route_budget_min_per_episode))
                    if int(min_budget) > 0 and int(routed) < int(min_budget):
                        risk_trigger = True
                        event.update(
                            {
                                "route_risk_trigger_overridden_min_budget": True,
                                "route_risk_min_budget": int(min_budget),
                                "route_risk_routed_so_far": int(routed),
                            }
                        )
                if not bool(risk_trigger):
                    can_route = False
                    event.update({"routing_skipped": "risk_gate"})
            step_budget = effective_route_budget(
                policy_cfg,
                state=state,
                base_conf=base.get("conf"),
                has_error_signal=bool(has_error_signal),
            )
            event.update({"effective_route_budget": int(step_budget)})
            if int(step_budget) >= 0 and int(routed) >= int(step_budget):
                event.update({"routing_skipped": "budget"})
                can_route = False
            if can_route and int(policy_cfg.route_cooldown_steps) > 0 and int(step_idx - last_route_step) <= int(
                policy_cfg.route_cooldown_steps
            ):
                event.update({"routing_skipped": "cooldown"})
                can_route = False
            if can_route:
                query_text = _build_query_text(
                    task_name=str(task_name),
                    task_goal=str(task_goal),
                    step_idx=int(step_idx),
                    last_action=state.last_action,
                    last_observation=state.last_observation,
                    invalid_actions=int(state.invalid_actions),
                    stuck=bool(state.stuck),
                )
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
                bank = banks.get(str(bank_name)) if bank_name else None
                top_k_use = _bank_top_k(
                    policy_cfg,
                    str(bank_name),
                    bank_size=int(bank_sizes.get(str(bank_name), 0)),
                )
                exps = retrieve_bank_experiences(
                    bank,
                    query_text=query_text,
                    question_text=str(task_goal),
                    top_k=int(top_k_use),
                    schema_filter_mode=str(policy_cfg.schema_filter_mode),
                    schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                )
                mem_block = format_agent_memory_block(exps, max_items=int(top_k_use))
                if mem_block.strip():
                    routed += 1
                    last_route_step = int(step_idx)
                    if bank_name in bank_routes:
                        bank_routes[str(bank_name)] += 1
                    second = _run_one_step(
                        loaded,
                        task_name=str(task_name),
                        task_goal=str(task_goal),
                        observation=str(obs),
                        valid_commands=valid_commands,
                        history=history,
                        memory_block=mem_block,
                        max_new_tokens=int(max_new_tokens),
                    )
                    llm_calls += 1
                    accept_margin_use = effective_accept_margin(
                        policy_cfg,
                        state=state,
                        base_conf=base.get("conf"),
                        has_error_signal=bool(has_error_signal),
                    )
                    if accept_second_pass(
                        base_conf=base.get("conf"),
                        second_conf=second.get("conf"),
                        margin=float(accept_margin_use),
                    ):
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
                            "retrieved_n": int(len(exps)),
                            "second_conf": second.get("conf"),
                            "accept_margin_used": float(accept_margin_use),
                            "accepted_second": bool(chosen is second),
                        }
                    )
                else:
                    event.update({"routed": False, "bank": bank_name, "retrieved_n": 0})

        action_raw = str(chosen.get("action_text") or "")
        action, exact = _match_command(action_raw, valid_commands)
        if not exact:
            invalid_actions += 1
        obs, reward, done, infos = env.step(action)
        final_score = float((infos or {}).get("score", final_score))
        history.append({"action": str(action), "observation": str(obs)[:600]})
        event.update(
            {
                "action_raw": str(action_raw),
                "final_action": str(action),
                "exact_match": bool(exact),
                "reward": float(reward),
                "score": float(final_score),
                "done": bool(done),
            }
        )
        if log_traces:
            traces.append(event)
        if done:
            break

    env.close()
    ok = bool(float(final_score) >= float(score_success_threshold))
    return {
        "score": float(final_score),
        "ok": bool(ok),
        "done": bool(done),
        "llm_calls": int(llm_calls),
        "routed_steps": int(routed),
        "accepted_second_steps": int(accepted_second),
        "invalid_actions": int(invalid_actions),
        "bank_routes": bank_routes,
        "used_memory_refs": sorted(set(used_memory_refs)),
        "used_memory_ids": sorted(set(used_memory_ids)),
        "trace": traces if log_traces else None,
    }


def _estimate_threshold(
    loaded,
    *,
    episodes: list[dict[str, Any]],
    fit_size: int,
    fit_seed: int,
    gate_percentile: float,
    max_steps: int,
    max_new_tokens: int,
    simplification: str,
) -> float:
    fit_eps = _sample_episodes(episodes, size=int(fit_size), seed=int(fit_seed))
    confs: list[float] = []
    for ep in tqdm(fit_eps, desc="fit-threshold", leave=False):
        env = _make_env(max_steps=int(max_steps))
        env.load(str(ep["task_name"]), int(ep["variation_idx"]), str(simplification))
        obs, _ = env.reset()
        task_goal = str(env.get_task_description() or "")
        valid = list(env.get_valid_action_object_combinations() or [])
        if not valid:
            valid = ["look around", "wait"]
        step = _run_one_step(
            loaded,
            task_name=str(ep["task_name"]),
            task_goal=str(task_goal),
            observation=str(obs),
            valid_commands=valid,
            history=[],
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        c = step.get("conf")
        if isinstance(c, (int, float)) and np.isfinite(float(c)):
            confs.append(float(c))
        env.close()
    q = max(0.0, min(1.0, float(gate_percentile) / 100.0))
    thr = confidence_quantile(confs, q)
    return float(thr) if thr is not None else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "dev", "test"])
    parser.add_argument("--simplification", type=str, default="easy")
    parser.add_argument("--eval_size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit_size", type=int, default=24)
    parser.add_argument("--fit_seed", type=int, default=0)
    parser.add_argument("--gate_percentile", type=float, default=35.0)
    parser.add_argument("--gate_threshold", type=float, default=None)
    parser.add_argument("--accept_margin", type=float, default=0.1)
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
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--score_success_threshold", type=float, default=100.0)
    parser.add_argument("--retrieval_top_k", type=int, default=3)
    parser.add_argument(
        "--retrieval_top_k_mode",
        type=str,
        default="fixed",
        choices=["fixed", "bank_size"],
        help="fixed: static top-k; bank_size: scale top-k upward with memory bank size.",
    )
    parser.add_argument("--retrieval_top_k_ref_size", type=int, default=128)
    parser.add_argument("--retrieval_top_k_size_alpha", type=float, default=0.5)
    parser.add_argument("--retrieval_top_k_max", type=int, default=-1)
    parser.add_argument("--retrieval_top_k_min", type=int, default=1)
    parser.add_argument("--schema_filter_mode", type=str, default="loose", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--bank_selector_mode", type=str, default="legacy", choices=["legacy", "score_prior"])
    parser.add_argument("--exemplar_stuck_only", action="store_true", default=False)
    parser.add_argument("--exemplar_score_scale", type=float, default=1.0)
    parser.add_argument("--min_bank_score", type=float, default=0.0)
    parser.add_argument("--bank_score_margin", type=float, default=0.0)
    parser.add_argument("--prefer_error_on_stuck", action="store_true", default=False)
    parser.add_argument("--bank_size_penalty_alpha", type=float, default=0.0)
    parser.add_argument("--route_budget_per_episode", type=int, default=-1)
    parser.add_argument("--route_cooldown_steps", type=int, default=0)
    parser.add_argument("--route_budget_mode", type=str, default="fixed", choices=["fixed", "adaptive"])
    parser.add_argument("--route_budget_min_per_episode", type=int, default=0)
    parser.add_argument("--route_budget_max_per_episode", type=int, default=-1)
    parser.add_argument("--route_budget_stuck_bonus", type=int, default=2)
    parser.add_argument("--route_budget_error_bonus", type=int, default=1)
    parser.add_argument("--route_budget_conf_margin", type=float, default=0.02)
    parser.add_argument("--route_budget_conf_bonus", type=int, default=1)
    parser.add_argument(
        "--route_only_on_risk",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If enabled, route to memory only on risky steps "
            "(no-progress/error, or base confidence below threshold minus risk margin)."
        ),
    )
    parser.add_argument(
        "--route_risk_conf_margin",
        type=float,
        default=0.0,
        help=(
            "Risk confidence margin for route-only mode; low-confidence risk holds when "
            "base_conf <= gate_threshold - route_risk_conf_margin."
        ),
    )
    parser.add_argument(
        "--route_risk_mode",
        type=str,
        default="or",
        choices=["or", "score"],
        help=(
            "Risk trigger mode when --route_only_on_risk is enabled. "
            "'or': no-progress/error/low-conf logical OR; "
            "'score': weighted risk score thresholding."
        ),
    )
    parser.add_argument("--route_risk_score_threshold", type=float, default=1.0)
    parser.add_argument(
        "--route_risk_conf_scale",
        type=float,
        default=0.02,
        help="Scale for converting low-confidence gap into risk score in score mode.",
    )
    parser.add_argument("--route_risk_no_progress_min_run", type=int, default=2)
    parser.add_argument("--route_risk_weight_no_progress", type=float, default=1.0)
    parser.add_argument("--route_risk_weight_error", type=float, default=1.0)
    parser.add_argument("--route_risk_weight_low_conf", type=float, default=1.0)
    parser.add_argument("--route_risk_weight_invalid", type=float, default=0.0)
    parser.add_argument("--route_risk_invalid_cap", type=int, default=4)
    parser.add_argument(
        "--route_risk_bad_score_threshold",
        type=float,
        default=-1e9,
        help=(
            "If current environment score is <= this threshold, bad-score risk signal is active. "
            "Keep very small (default) to disable."
        ),
    )
    parser.add_argument(
        "--route_risk_weight_bad_score",
        type=float,
        default=0.0,
        help="Weight of bad-score risk signal in risk-score mode.",
    )
    parser.add_argument(
        "--route_risk_force_min_budget",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If enabled, risk gating will not block routing when routed count is still below "
            "route_budget_min_per_episode."
        ),
    )
    parser.add_argument("--rule_experiences_json", type=str, default=None)
    parser.add_argument("--exemplar_experiences_json", type=str, default=None)
    parser.add_argument("--error_experiences_json", type=str, default=None)
    parser.add_argument("--log_traces", action="store_true", default=False)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    loaded = load_model(str(args.model_path))
    episodes_all = _collect_episodes(
        split=str(args.split),
        simplification=str(args.simplification),
        max_steps=int(args.max_steps),
    )
    episodes = _sample_episodes(episodes_all, size=int(args.eval_size), seed=int(args.seed))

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
            episodes=episodes_all,
            fit_size=int(args.fit_size),
            fit_seed=int(args.fit_seed),
            gate_percentile=float(args.gate_percentile),
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            simplification=str(args.simplification),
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
        retrieval_top_k_mode=str(args.retrieval_top_k_mode),
        retrieval_top_k_ref_size=int(args.retrieval_top_k_ref_size),
        retrieval_top_k_size_alpha=float(args.retrieval_top_k_size_alpha),
        retrieval_top_k_max=int(args.retrieval_top_k_max),
        retrieval_top_k_min=int(args.retrieval_top_k_min),
        schema_filter_mode=str(args.schema_filter_mode),
        schema_filter_min_token_len=int(args.schema_filter_min_token_len),
        bank_selector_mode=str(args.bank_selector_mode),
        exemplar_stuck_only=bool(args.exemplar_stuck_only),
        exemplar_score_scale=float(args.exemplar_score_scale),
        min_bank_score=float(args.min_bank_score),
        bank_score_margin=float(args.bank_score_margin),
        prefer_error_on_stuck=bool(args.prefer_error_on_stuck),
        bank_size_penalty_alpha=float(args.bank_size_penalty_alpha),
        route_budget_per_episode=int(args.route_budget_per_episode),
        route_cooldown_steps=int(args.route_cooldown_steps),
        route_budget_mode=str(args.route_budget_mode),
        route_budget_min_per_episode=int(args.route_budget_min_per_episode),
        route_budget_max_per_episode=int(args.route_budget_max_per_episode),
        route_budget_stuck_bonus=int(args.route_budget_stuck_bonus),
        route_budget_error_bonus=int(args.route_budget_error_bonus),
        route_budget_conf_margin=float(args.route_budget_conf_margin),
        route_budget_conf_bonus=int(args.route_budget_conf_bonus),
        route_only_on_risk=bool(args.route_only_on_risk),
        route_risk_conf_margin=float(args.route_risk_conf_margin),
        route_risk_mode=str(args.route_risk_mode),
        route_risk_score_threshold=float(args.route_risk_score_threshold),
        route_risk_conf_scale=float(args.route_risk_conf_scale),
        route_risk_no_progress_min_run=int(args.route_risk_no_progress_min_run),
        route_risk_weight_no_progress=float(args.route_risk_weight_no_progress),
        route_risk_weight_error=float(args.route_risk_weight_error),
        route_risk_weight_low_conf=float(args.route_risk_weight_low_conf),
        route_risk_weight_invalid=float(args.route_risk_weight_invalid),
        route_risk_invalid_cap=int(args.route_risk_invalid_cap),
        route_risk_bad_score_threshold=float(args.route_risk_bad_score_threshold),
        route_risk_weight_bad_score=float(args.route_risk_weight_bad_score),
        route_risk_force_min_budget=bool(args.route_risk_force_min_budget),
    )

    rows: list[dict[str, Any]] = []
    help_n = 0
    hurt_n = 0
    base_ok_n = 0
    policy_ok_n = 0
    base_score_sum = 0.0
    policy_score_sum = 0.0
    base_calls = 0
    policy_calls = 0
    routed_steps_total = 0
    accepted_second_total = 0
    bank_route_totals = {"rule": 0, "exemplar": 0, "error": 0}

    for epi, ep in enumerate(tqdm(episodes, desc="agent-eval-scienceworld")):
        base = _run_episode(
            loaded,
            task_name=str(ep["task_name"]),
            variation_idx=int(ep["variation_idx"]),
            simplification=str(args.simplification),
            policy_cfg=policy_cfg,
            banks={},
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=False,
            score_success_threshold=float(args.score_success_threshold),
            log_traces=bool(args.log_traces),
        )
        pol = _run_episode(
            loaded,
            task_name=str(ep["task_name"]),
            variation_idx=int(ep["variation_idx"]),
            simplification=str(args.simplification),
            policy_cfg=policy_cfg,
            banks=banks,
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=True,
            score_success_threshold=float(args.score_success_threshold),
            log_traces=bool(args.log_traces),
        )

        base_ok = bool(base["ok"])
        policy_ok = bool(pol["ok"])
        base_ok_n += int(base_ok)
        policy_ok_n += int(policy_ok)
        base_score_sum += float(base.get("score", 0.0))
        policy_score_sum += float(pol.get("score", 0.0))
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

        row: dict[str, Any] = {
            "episode_idx": int(epi),
            "task_name": str(ep["task_name"]),
            "variation_idx": int(ep["variation_idx"]),
            "base_score": float(base.get("score", 0.0)),
            "base_ok": bool(base_ok),
            "policy_score": float(pol.get("score", 0.0)),
            "ok": bool(policy_ok),
            "help": bool(help_i),
            "hurt": bool(hurt_i),
            "base_llm_calls": int(base["llm_calls"]),
            "policy_llm_calls": int(pol["llm_calls"]),
            "policy_routed_steps": int(pol["routed_steps"]),
            "policy_accepted_second_steps": int(pol["accepted_second_steps"]),
            "policy_invalid_actions": int(pol.get("invalid_actions", 0)),
            "policy_bank_routes": pol.get("bank_routes"),
            "policy_used_memory_refs": pol.get("used_memory_refs"),
            "policy_used_memory_ids": pol.get("used_memory_ids"),
        }
        if args.log_traces:
            row["base_trace"] = base.get("trace")
            row["policy_trace"] = pol.get("trace")
        rows.append(row)

    n = max(len(rows), 1)
    out = {
        "dataset": "scienceworld",
        "split": str(args.split),
        "simplification": str(args.simplification),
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
        "max_steps": int(args.max_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "score_success_threshold": float(args.score_success_threshold),
        "retrieval_top_k": int(args.retrieval_top_k),
        "retrieval_top_k_mode": str(args.retrieval_top_k_mode),
        "retrieval_top_k_ref_size": int(args.retrieval_top_k_ref_size),
        "retrieval_top_k_size_alpha": float(args.retrieval_top_k_size_alpha),
        "retrieval_top_k_max": int(args.retrieval_top_k_max),
        "retrieval_top_k_min": int(args.retrieval_top_k_min),
        "schema_filter_mode": str(args.schema_filter_mode),
        "schema_filter_min_token_len": int(args.schema_filter_min_token_len),
        "bank_selector_mode": str(args.bank_selector_mode),
        "exemplar_stuck_only": bool(args.exemplar_stuck_only),
        "exemplar_score_scale": float(args.exemplar_score_scale),
        "min_bank_score": float(args.min_bank_score),
        "bank_score_margin": float(args.bank_score_margin),
        "prefer_error_on_stuck": bool(args.prefer_error_on_stuck),
        "bank_size_penalty_alpha": float(args.bank_size_penalty_alpha),
        "route_budget_per_episode": int(args.route_budget_per_episode),
        "route_cooldown_steps": int(args.route_cooldown_steps),
        "route_budget_mode": str(args.route_budget_mode),
        "route_budget_min_per_episode": int(args.route_budget_min_per_episode),
        "route_budget_max_per_episode": int(args.route_budget_max_per_episode),
        "route_budget_stuck_bonus": int(args.route_budget_stuck_bonus),
        "route_budget_error_bonus": int(args.route_budget_error_bonus),
        "route_budget_conf_margin": float(args.route_budget_conf_margin),
        "route_budget_conf_bonus": int(args.route_budget_conf_bonus),
        "route_only_on_risk": bool(args.route_only_on_risk),
        "route_risk_conf_margin": float(args.route_risk_conf_margin),
        "route_risk_mode": str(args.route_risk_mode),
        "route_risk_score_threshold": float(args.route_risk_score_threshold),
        "route_risk_conf_scale": float(args.route_risk_conf_scale),
        "route_risk_no_progress_min_run": int(args.route_risk_no_progress_min_run),
        "route_risk_weight_no_progress": float(args.route_risk_weight_no_progress),
        "route_risk_weight_error": float(args.route_risk_weight_error),
        "route_risk_weight_low_conf": float(args.route_risk_weight_low_conf),
        "route_risk_weight_invalid": float(args.route_risk_weight_invalid),
        "route_risk_invalid_cap": int(args.route_risk_invalid_cap),
        "route_risk_bad_score_threshold": float(args.route_risk_bad_score_threshold),
        "route_risk_weight_bad_score": float(args.route_risk_weight_bad_score),
        "route_risk_force_min_budget": bool(args.route_risk_force_min_budget),
        "banks": sorted(list(banks.keys())),
        "summary": {
            "baseline_acc": float(base_ok_n / n),
            "policy_acc": float(policy_ok_n / n),
            "delta_acc": float((policy_ok_n - base_ok_n) / n),
            "baseline_score_mean": float(base_score_sum / n),
            "policy_score_mean": float(policy_score_sum / n),
            "delta_score_mean": float((policy_score_sum - base_score_sum) / n),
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
