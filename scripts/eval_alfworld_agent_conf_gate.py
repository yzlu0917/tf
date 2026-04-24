from __future__ import annotations

import argparse
import glob
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import textworld
import textworld.gym
import torch
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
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
    format_agent_memory_block,
    retrieve_bank_experiences,
    select_bank_name,
    should_route_to_memory,
    trace_event,
)
from research_tfgrpo.experience import Experience, format_schema_v1, load_experiences  # noqa: E402
from research_tfgrpo.json_utils import extract_json_from_text  # noqa: E402
from research_tfgrpo.modeling import decode, generate_with_logprobs, load_model  # noqa: E402


def _load_game_files(*, data_root: str, split: str) -> list[str]:
    pat = str(Path(data_root) / split / "**" / "game.tw-pddl")
    files = sorted(glob.glob(pat, recursive=True))
    out = [f for f in files if ("movable_recep" not in f and "Sliced" not in f)]
    if not out:
        raise RuntimeError(f"no ALFWorld TW files found under {pat}")
    return out


def _sample_games(files: list[str], *, size: int, seed: int) -> list[str]:
    if size <= 0 or size >= len(files):
        return list(files)
    rng = random.Random(int(seed))
    arr = list(files)
    rng.shuffle(arr)
    return arr[: int(size)]


def _make_env(game_file: str, *, max_steps: int):
    req = textworld.EnvInfos(won=True, admissible_commands=True, score=True, max_score=True)
    env_id = textworld.gym.register_game(
        game_file,
        req,
        max_episode_steps=int(max_steps),
        wrappers=[AlfredDemangler()],
    )
    return textworld.gym.make(env_id)


def _build_messages(
    *,
    task_goal: str,
    observation: str,
    admissible_commands: list[str],
    history: list[dict[str, str]],
    memory_block: str = "",
) -> list[dict[str, str]]:
    mem_txt = ""
    if memory_block.strip():
        mem_txt = (
            "\nUse the following policy memories only when they match the current state.\n"
            f"{memory_block}\n"
        )
    cmds = "\n".join(f"- {c}" for c in admissible_commands[:40])
    hist_lines: list[str] = []
    for i, h in enumerate(history[-6:], start=max(1, len(history) - 5)):
        hist_lines.append(f"{i}. action={h.get('action','')} obs={h.get('observation','')[:180]}")
    hist_txt = "\n".join(hist_lines) if hist_lines else "none"
    system = (
        "You are an ALFWorld text agent.\n"
        "Return ONE JSON object only: {\"action\": \"<one command from admissible list>\"}\n"
        "Never invent new commands. Pick from admissible commands exactly.\n"
        "Always optimize for completing the task objective.\n"
        "Avoid repeating low-information actions (inventory/help/look/examine) when observation does not change.\n"
        + mem_txt
    )
    user = (
        f"Task objective:\n{task_goal}\n\n"
        f"Observation:\n{observation}\n\n"
        f"Recent history:\n{hist_txt}\n\n"
        f"Admissible commands:\n{cmds}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _run_one_step(
    loaded,
    *,
    task_goal: str,
    observation: str,
    admissible_commands: list[str],
    history: list[dict[str, str]],
    memory_block: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    messages = _build_messages(
        task_goal=task_goal,
        observation=observation,
        admissible_commands=admissible_commands,
        history=history,
        memory_block=memory_block,
    )
    gen_ids, logprobs = generate_with_logprobs(
        loaded,
        messages=messages,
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
        "raw_text": raw,
        "action_text": cmd,
        "conf": confidence_from_logprobs(logprobs),
        "logprobs_n": int(len(logprobs)),
    }


def _match_command(candidate: str, admissible: list[str]) -> tuple[str, bool]:
    cand = str(candidate or "").strip()
    if not admissible:
        return "", False
    if cand in admissible:
        return cand, True
    low_map = {str(a).lower(): str(a) for a in admissible}
    if cand.lower() in low_map:
        return low_map[cand.lower()], True
    for a in admissible:
        if cand and cand.lower() in str(a).lower():
            return str(a), True
    for a in admissible:
        if "look" == str(a).strip().lower():
            return str(a), False
    return str(admissible[0]), False


_STOPWORDS = {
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
    "under",
    "with",
    "from",
    "for",
    "into",
    "your",
    "task",
    "is",
    "look",
    "put",
    "pick",
    "up",
}


def _extract_task_goal(observation: str) -> str:
    text = str(observation or "")
    marker = "Your task is to:"
    idx = text.find(marker)
    if idx >= 0:
        tail = text[idx + len(marker) :].strip()
        line = tail.splitlines()[0].strip() if tail else ""
        if line:
            return line
    return "complete the current ALFWorld objective"


def _goal_keywords(task_goal: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z0-9_]+", str(task_goal).lower())
    return {t for t in toks if len(t) >= 3 and t not in _STOPWORDS}


def _infer_task_type_from_goal(task_goal: str) -> str:
    g = str(task_goal or "").lower()
    if not g:
        return ""
    if any(k in g for k in ("light", "lamp", "desklamp", "floorlamp")):
        return "look_at_obj_in_light"
    if any(k in g for k in ("heat", "warm", "hot")):
        return "pick_heat_then_place_in_recep"
    if any(k in g for k in ("cool", "chill", "cold", "fridge", "refrigerator")):
        return "pick_cool_then_place_in_recep"
    if any(k in g for k in ("clean", "wash", "rinse")):
        return "pick_clean_then_place_in_recep"
    if (" with " in g) and any(k in g for k in ("put", "place")):
        return "pick_and_place_with_movable_recep"
    if any(k in g for k in (" both ", " two ")) or (g.count(" and ") >= 1 and any(k in g for k in ("put", "place"))):
        return "pick_two_obj_and_place"
    if any(k in g for k in ("put", "place")):
        return "pick_and_place_simple"
    return ""


def _exemplar_task_type_match(exp_task_type: str, inferred_task_type: str) -> bool:
    exp_t = str(exp_task_type or "").strip().lower()
    inf_t = str(inferred_task_type or "").strip().lower()
    if not inf_t:
        return True
    if not exp_t:
        return False
    return exp_t == inf_t


def _exemplar_goal_overlap_score(
    exp: Experience,
    goal_tokens: set[str],
    *,
    template_values: dict[str, str] | None = None,
) -> int:
    if not goal_tokens:
        return 0
    vals = dict(template_values or {})
    parts: list[str] = []
    text = str(exp.text or "")
    if vals:
        text = _instantiate_template_text(text, vals)
    parts.append(text)
    schema = exp.schema if isinstance(exp.schema, dict) else {}
    then_txt = str(schema.get("then") or "")
    if vals:
        then_txt = _instantiate_template_text(then_txt, vals)
    parts.append(then_txt)
    for key in ("when", "when_not", "tags"):
        raw = schema.get(key)
        if isinstance(raw, list):
            if vals:
                parts.extend([_instantiate_template_text(str(x), vals) for x in raw])
            else:
                parts.extend([str(x) for x in raw])
    parts.append(str((exp.meta or {}).get("task_type") or ""))
    toks = set(_norm_tokens(" ".join(parts)))
    return int(len(toks & goal_tokens))


def _clean_entity_text(x: str) -> str:
    s = str(x or "").strip().lower()
    s = re.sub(r"[^a-z0-9_ ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(a|an|the|some)\s+", "", s)
    return s.strip()


def _infer_goal_entities(task_goal: str, inferred_task_type: str) -> dict[str, str]:
    g = str(task_goal or "").strip().lower()
    obj = ""
    recep = ""

    m = re.search(
        r"(?:put|place)\s+(?:a|an|the|some)?\s*(?P<obj>.+?)\s+(?:in|on)\s+(?:a|an|the|some)?\s*(?P<recep>[a-z0-9_ ]+)",
        g,
    )
    if m:
        obj = _clean_entity_text(str(m.group("obj") or ""))
        recep = _clean_entity_text(str(m.group("recep") or ""))

    if (not obj) and str(inferred_task_type) == "look_at_obj_in_light":
        m2 = re.search(r"look at\s+(?:a|an|the|some)?\s*(?P<obj>.+?)(?:\s+in light|\s+under light|$)", g)
        if m2:
            obj = _clean_entity_text(str(m2.group("obj") or ""))
        if not recep:
            recep = "light source"

    if not obj:
        toks = [t for t in _norm_tokens(g) if t not in {"put", "place", "look", "light", "clean", "cool", "heat"}]
        if toks:
            obj = str(toks[0])
    if not recep and any(k in g for k in (" in ", " on ")):
        tail = g.split(" in ", 1)[-1] if " in " in g else g.split(" on ", 1)[-1]
        recep = _clean_entity_text(tail.split(".")[0])
    if not recep:
        recep = "target receptacle"

    return {"target_obj": obj or "target object", "target_recep": recep or "target receptacle"}


def _template_values(*, task_goal: str, inferred_task_type: str) -> dict[str, str]:
    ent = _infer_goal_entities(task_goal, inferred_task_type)
    g = str(task_goal or "").lower()
    tool = "tool"
    if "slice" in g:
        tool = "knife"
    return {
        "TARGET_OBJ": str(ent.get("target_obj") or "target object"),
        "TARGET_RECEP": str(ent.get("target_recep") or "target receptacle"),
        "TARGET_TOOL": str(tool),
        "TARGET_HEATER": "microwave",
        "TARGET_COOLER": "fridge",
        "TARGET_CLEANER": "sinkbasin",
        "TARGET_LIGHT": "light source",
    }


def _instantiate_template_text(text: str, values: dict[str, str]) -> str:
    out = str(text or "")
    for k, v in values.items():
        out = out.replace(f"<{k}>", str(v))
        out = out.replace("{" + str(k) + "}", str(v))
    return out


def _format_exemplar_memory_block_instantiated(
    exps: list[Any],
    *,
    max_items: int,
    task_goal: str,
    inferred_task_type: str,
) -> str:
    vals = _template_values(task_goal=str(task_goal), inferred_task_type=str(inferred_task_type))
    lines: list[str] = []
    for item in list(exps[: max(int(max_items), 0)]):
        exp = item.experience
        txt = _instantiate_template_text(format_schema_v1(exp), vals)
        if txt.strip():
            lines.append(f"- {txt.strip()}")
    return "\n".join(lines)


def _bank_top_k(policy_cfg: AgentMemoryPolicyConfig, bank_name: str, *, bank_size: int = 0) -> int:
    return int(effective_bank_top_k(policy_cfg, str(bank_name), bank_size=int(bank_size)))


def _count_trailing_same_action(history: list[dict[str, str]], action: str) -> int:
    if not history:
        return 0
    n = 0
    for h in reversed(history):
        if str(h.get("action") or "") == str(action):
            n += 1
        else:
            break
    return n


def _norm_tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower())
    return [t for t in toks if len(t) >= 2 and t not in _STOPWORDS]


def _parse_plan_steps(text: str) -> list[str]:
    raw = str(text or "").strip()
    if "->" not in raw:
        return []
    low = raw.lower()
    cut = raw
    for marker in ("commands:", "plan sketch:", "plan:"):
        i = low.find(marker)
        if i >= 0:
            cut = raw[i + len(marker) :]
            break
    steps: list[str] = []
    for part in cut.split("->"):
        s = str(part).strip(" \t\r\n-:;.,")
        if s:
            steps.append(s)
    return steps[:12]


def _extract_exemplar_plan_steps(
    exps: list[Any],
    *,
    task_goal: str = "",
    inferred_task_type: str = "",
    instantiate_templates: bool = False,
) -> list[str]:
    vals = (
        _template_values(task_goal=str(task_goal), inferred_task_type=str(inferred_task_type))
        if bool(instantiate_templates)
        else {}
    )
    for item in exps:
        exp = getattr(item, "experience", None)
        if exp is None:
            continue
        schema = getattr(exp, "schema", None) or {}
        for cand in (schema.get("then"), getattr(exp, "text", "")):
            txt = str(cand or "")
            if vals:
                txt = _instantiate_template_text(txt, vals)
            steps = _parse_plan_steps(txt)
            if len(steps) >= 2:
                return steps
    return []


def _plan_follow_suggest_action(
    *,
    plan_steps: list[str],
    last_action: str,
    admissible: list[str],
    history: list[dict[str, str]],
) -> str:
    if not plan_steps or not admissible:
        return ""

    target = str(plan_steps[0])
    last_toks = set(_norm_tokens(str(last_action or "")))
    if last_toks:
        best_i = -1
        best_ov = 0
        for i, step in enumerate(plan_steps):
            ov = len(set(_norm_tokens(step)) & last_toks)
            if ov > best_ov:
                best_ov = ov
                best_i = i
        if best_i >= 0:
            nxt = min(best_i + 1, len(plan_steps) - 1)
            target = str(plan_steps[nxt])

    target_toks = set(_norm_tokens(target))
    recent_actions = {str(h.get("action") or "") for h in history[-2:]}
    best_cmd = ""
    best_score = -1e9
    for cmd in admissible:
        c = str(cmd)
        lc = c.lower()
        toks = set(_norm_tokens(c))
        score = float(2.5 * len(toks & target_toks))
        verb = lc.split(" ", 1)[0].strip()
        if verb in {"go", "take", "open", "put", "clean", "heat", "cool", "slice", "toggle"}:
            score += 0.25
        if lc.startswith(("help", "inventory")):
            score -= 2.0
        if lc.startswith(("look", "examine")):
            score -= 0.5
        if c in recent_actions:
            score -= 0.5
        if score > best_score:
            best_score = score
            best_cmd = c
    if best_score < 1.0:
        return ""
    return best_cmd


def _choose_with_goal_guard(
    *,
    chosen_action: str,
    admissible: list[str],
    task_goal: str,
    history: list[dict[str, str]],
    current_observation: str,
) -> str:
    if not admissible:
        return str(chosen_action or "")
    chosen = str(chosen_action or "")
    goal_kw = _goal_keywords(task_goal)

    low_info_prefixes = ("inventory", "help", "look", "examine")
    same_obs = bool(history) and str(history[-1].get("observation") or "") == str(current_observation or "")[:500]
    repeat_n = _count_trailing_same_action(history, chosen)
    low_info = chosen.lower().startswith(low_info_prefixes)
    should_guard = same_obs and (low_info or repeat_n >= 1)
    if not should_guard:
        return chosen

    recent_actions = {str(h.get("action") or "") for h in history[-4:]}
    progress_verbs = {"go", "take", "open", "put", "clean", "heat", "cool", "slice", "toggle"}

    def _cmd_score(cmd: str) -> float:
        c = str(cmd or "")
        lc = c.lower()
        toks = set(re.findall(r"[a-zA-Z0-9_]+", lc))
        score = 0.0
        if goal_kw:
            score += float(2.0 * len(toks & goal_kw))
        verb = lc.split(" ", 1)[0].strip()
        if verb in progress_verbs:
            score += 0.4
        if lc.startswith(low_info_prefixes):
            score -= 2.0
        if c in recent_actions:
            score -= 1.25
        score -= float(0.5 * _count_trailing_same_action(history, c))
        return score

    chosen_score = _cmd_score(chosen)
    best = chosen
    best_score = chosen_score
    for cmd in admissible:
        c = str(cmd)
        score = _cmd_score(c)
        if score > best_score:
            best = c
            best_score = score

    if best_score > (chosen_score + 0.25):
        return str(best)
    return chosen


def _estimate_threshold(
    loaded,
    *,
    game_files: list[str],
    fit_size: int,
    fit_seed: int,
    gate_percentile: float,
    max_steps: int,
    max_new_tokens: int,
) -> float:
    fit_games = _sample_games(game_files, size=int(fit_size), seed=int(fit_seed))
    confs: list[float] = []
    for g in tqdm(fit_games, desc="fit-threshold", leave=False):
        env = _make_env(g, max_steps=int(max_steps))
        obs, infos = env.reset()
        cmds = list(infos.get("admissible_commands") or [])
        step = _run_one_step(
            loaded,
            task_goal=_extract_task_goal(str(obs)),
            observation=str(obs),
            admissible_commands=cmds,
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


def _run_episode(
    loaded,
    *,
    game_file: str,
    policy_cfg: AgentMemoryPolicyConfig,
    banks: dict[str, BankIndex],
    max_steps: int,
    max_new_tokens: int,
    use_policy: bool,
    log_traces: bool,
    exemplar_plan_follow: bool = False,
    exemplar_plan_follow_conf_margin: float = 0.0,
    exemplar_template_instantiate: bool = False,
) -> dict[str, Any]:
    env = _make_env(game_file, max_steps=int(max_steps))
    obs, infos = env.reset()
    task_goal = _extract_task_goal(str(obs))
    goal_kw = _goal_keywords(task_goal)
    inferred_task_type = _infer_task_type_from_goal(task_goal)

    history: list[dict[str, str]] = []
    invalid_actions = 0
    llm_calls = 0
    routed = 0
    accepted_second = 0
    last_route_step = -10**9
    bank_routes = {"rule": 0, "exemplar": 0, "error": 0}
    used_memory_refs: list[str] = []
    won = False
    done = False
    traces: list[dict[str, Any]] = []

    for step_idx in range(int(max_steps)):
        admissible = list(infos.get("admissible_commands") or [])
        base = _run_one_step(
            loaded,
            task_goal=task_goal,
            observation=str(obs),
            admissible_commands=admissible,
            history=history,
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        llm_calls += 1
        chosen = dict(base)
        event = trace_event("base_step", step_idx=int(step_idx), base_conf=base.get("conf"))
        routed_bank_name = ""
        routed_exps: list[Any] = []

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
            if not can_route:
                pass
            else:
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
                    or ("nothing happens" in obs_low)
                    or ("you can't" in obs_low)
                    or ("not possible" in obs_low)
                )
                query_text = (
                    "task_type: alfworld\n"
                    f"task_goal: {task_goal}\n"
                    f"step: {int(step_idx)}\n"
                    f"observation: {str(obs)[:500]}\n"
                    f"admissible: {', '.join(admissible[:12])}\n"
                    f"last_action: {history[-1]['action'] if history else 'none'}\n"
                )
                state = AgentStepState(
                    question=query_text,
                    step_idx=int(step_idx),
                    last_action=(history[-1]["action"] if history else None),
                    last_observation=(history[-1]["observation"] if history else None),
                    tool_calls=int(step_idx),
                    invalid_actions=int(invalid_actions),
                    consecutive_same_observation=int(same_obs_run),
                    stuck=bool(stuck_signal),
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
                    question_text=str(obs),
                    top_k=int(top_k_use),
                    schema_filter_mode=str(policy_cfg.schema_filter_mode),
                    schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                )
                if (
                    str(bank_name) == "exemplar"
                    and bool(policy_cfg.exemplar_task_type_conditioned)
                    and banks.get("exemplar") is not None
                ):
                    candidate_k = int(policy_cfg.exemplar_candidate_top_k)
                    if candidate_k <= 0:
                        candidate_k = max(int(top_k_use), int(top_k_use) * 4)
                    exps = retrieve_bank_experiences(
                        bank,
                        query_text=query_text,
                        question_text=str(obs),
                        top_k=int(candidate_k),
                        schema_filter_mode=str(policy_cfg.schema_filter_mode),
                        schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                    )
                    exps = [
                        e
                        for e in exps
                        if _exemplar_task_type_match(
                            str(((e.experience.meta or {}).get("task_type") or "")),
                            str(inferred_task_type),
                        )
                    ]
                    if bool(policy_cfg.exemplar_goal_rerank):
                        overlap_vals = (
                            _template_values(task_goal=str(task_goal), inferred_task_type=str(inferred_task_type))
                            if bool(exemplar_template_instantiate)
                            else None
                        )
                        scored: list[tuple[Any, int, int]] = []
                        for i, e in enumerate(exps):
                            ov = _exemplar_goal_overlap_score(
                                e.experience,
                                goal_kw,
                                template_values=overlap_vals,
                            )
                            scored.append((e, int(ov), int(i)))
                        min_ov = max(0, int(policy_cfg.exemplar_goal_overlap_min))
                        if goal_kw and min_ov > 0:
                            scored = [x for x in scored if int(x[1]) >= int(min_ov)]
                        scored.sort(key=lambda x: (-int(x[1]), int(x[2])))
                        exps = [x[0] for x in scored][: int(top_k_use)]
                        event.update(
                            {
                                "exemplar_goal_tokens_n": int(len(goal_kw)),
                                "exemplar_goal_overlap_best": int(scored[0][1]) if scored else -1,
                                "exemplar_goal_overlap_min": int(min_ov),
                                "exemplar_goal_rerank_after_filter_n": int(len(exps)),
                            }
                        )
                    else:
                        exps = exps[: int(top_k_use)]
                    if (not exps) and bool(policy_cfg.exemplar_fallback_to_rule) and ("rule" in banks):
                        bank_name = "rule"
                        bank = banks.get("rule")
                        top_k_use = _bank_top_k(
                            policy_cfg,
                            "rule",
                            bank_size=int(bank_sizes.get("rule", 0)),
                        )
                        exps = retrieve_bank_experiences(
                            bank,
                            query_text=query_text,
                            question_text=str(obs),
                            top_k=int(top_k_use),
                            schema_filter_mode=str(policy_cfg.schema_filter_mode),
                            schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                        )
                        event.update({"bank_fallback": "rule_after_exemplar_filter"})

                if bool(exemplar_template_instantiate) and str(bank_name) == "exemplar":
                    mem_block = _format_exemplar_memory_block_instantiated(
                        exps,
                        max_items=int(top_k_use),
                        task_goal=str(task_goal),
                        inferred_task_type=str(inferred_task_type),
                    )
                    event.update({"exemplar_template_instantiate": True})
                else:
                    mem_block = format_agent_memory_block(exps, max_items=int(top_k_use))
                if mem_block.strip():
                    routed_bank_name = str(bank_name or "")
                    routed_exps = list(exps)
                    routed += 1
                    last_route_step = int(step_idx)
                    if bank_name in bank_routes:
                        bank_routes[str(bank_name)] += 1
                    second = _run_one_step(
                        loaded,
                        task_goal=task_goal,
                        observation=str(obs),
                        admissible_commands=admissible,
                        history=history,
                        memory_block=mem_block,
                        max_new_tokens=int(max_new_tokens),
                    )
                    llm_calls += 1
                    accept_margin_use = effective_accept_margin(
                        policy_cfg,
                        state=state,
                        base_conf=base.get("conf"),
                        has_error_signal=bool(stuck_signal),
                    )
                    if accept_second_pass(
                        base_conf=base.get("conf"),
                        second_conf=second.get("conf"),
                        margin=float(accept_margin_use),
                    ):
                        chosen = dict(second)
                        accepted_second += 1
                        for item in exps:
                            used_memory_refs.append(str(item.ref))
                    event.update(
                        {
                            "routed": True,
                            "bank": bank_name,
                            "retrieved_n": int(len(exps)),
                            "inferred_task_type": str(inferred_task_type),
                            "accept_margin_used": float(accept_margin_use),
                            "accepted_second": bool(chosen is second or chosen.get("raw_text") == second.get("raw_text")),
                        }
                    )

        action_raw = str(chosen.get("action_text") or "")
        action, exact = _match_command(action_raw, admissible)
        if use_policy and bool(exemplar_plan_follow) and str(routed_bank_name) == "exemplar" and routed_exps:
            plan_steps = _extract_exemplar_plan_steps(
                routed_exps,
                task_goal=str(task_goal),
                inferred_task_type=str(inferred_task_type),
                instantiate_templates=bool(exemplar_template_instantiate),
            )
            suggested = _plan_follow_suggest_action(
                plan_steps=plan_steps,
                last_action=(history[-1]["action"] if history else ""),
                admissible=admissible,
                history=history,
            )
            chosen_conf = chosen.get("conf")
            low_conf = True
            if isinstance(chosen_conf, (int, float)):
                low_conf = float(chosen_conf) <= float(policy_cfg.gate_threshold) + float(exemplar_plan_follow_conf_margin)
            repeat_or_stuck = bool(invalid_actions > 0 or _count_trailing_same_action(history, action) >= 1)
            goal_kw = _goal_keywords(task_goal)
            suggested_kw = set(_norm_tokens(suggested))
            suggested_goal_overlap = len(suggested_kw & goal_kw) if goal_kw else 0
            chosen_kw = set(_norm_tokens(action))
            chosen_goal_overlap = len(chosen_kw & goal_kw) if goal_kw else 0
            recent_actions = {str(h.get("action") or "") for h in history[-3:]}
            suggested_recent_repeat = bool(suggested and (str(suggested) in recent_actions))
            better_goal_align = bool(suggested_goal_overlap > chosen_goal_overlap)
            if goal_kw:
                apply_follow = (
                    bool(suggested)
                    and (repeat_or_stuck or (not exact) or low_conf or better_goal_align)
                    and (suggested_goal_overlap >= 1)
                    and (not suggested_recent_repeat)
                    and (str(suggested) != str(action))
                )
            else:
                apply_follow = (
                    bool(suggested)
                    and (repeat_or_stuck or (not exact) or low_conf)
                    and (not suggested_recent_repeat)
                    and (str(suggested) != str(action))
                )
            event.update(
                {
                    "exemplar_plan_follow_enabled": True,
                    "exemplar_plan_follow_plan_steps_n": int(len(plan_steps)),
                    "exemplar_plan_follow_suggested": str(suggested),
                    "exemplar_plan_follow_low_conf": bool(low_conf),
                    "exemplar_plan_follow_repeat_or_stuck": bool(repeat_or_stuck),
                    "exemplar_plan_follow_chosen_goal_overlap": int(chosen_goal_overlap),
                    "exemplar_plan_follow_goal_overlap": int(suggested_goal_overlap),
                    "exemplar_plan_follow_better_goal_align": bool(better_goal_align),
                    "exemplar_plan_follow_recent_repeat": bool(suggested_recent_repeat),
                    "exemplar_plan_follow_applied": bool(apply_follow),
                }
            )
            if apply_follow:
                action = str(suggested)
                exact = True
        action = _choose_with_goal_guard(
            chosen_action=action,
            admissible=admissible,
            task_goal=task_goal,
            history=history,
            current_observation=str(obs),
        )
        event.update({"final_action": str(action), "exact_match": bool(exact)})
        if not exact:
            invalid_actions += 1
        obs, score, done, infos = env.step(action)
        won = bool(infos.get("won", False))
        history.append(
            {
                "action": str(action),
                "observation": str(obs)[:500],
                "score": str(score),
                "won": str(won),
            }
        )
        if log_traces:
            traces.append({"step_idx": int(step_idx), "base": base, "chosen": chosen, "event": event})
        if done:
            break

    env.close()
    return {
        "won": bool(won),
        "done": bool(done),
        "steps": int(len(history)),
        "invalid_actions": int(invalid_actions),
        "llm_calls": int(llm_calls),
        "routed_steps": int(routed),
        "accepted_second_steps": int(accepted_second),
        "bank_routes": bank_routes,
        "used_memory_refs": sorted(set(used_memory_refs)),
        "trace": traces if log_traces else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="/root/.cache/alfworld/json_2.1.1")
    parser.add_argument("--split", type=str, default="valid_seen", choices=["valid_seen", "valid_unseen", "train"])
    parser.add_argument("--eval_size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit_size", type=int, default=20)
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
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=48)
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
    parser.add_argument("--rule_top_k", type=int, default=-1)
    parser.add_argument("--exemplar_top_k", type=int, default=-1)
    parser.add_argument("--error_top_k", type=int, default=-1)
    parser.add_argument("--bank_selector_mode", type=str, default="legacy", choices=["legacy", "score_prior"])
    parser.add_argument("--exemplar_stuck_only", action="store_true", default=False)
    parser.add_argument("--exemplar_task_type_conditioned", action="store_true", default=False)
    parser.add_argument("--exemplar_candidate_top_k", type=int, default=-1)
    parser.add_argument("--no_exemplar_fallback_to_rule", action="store_true", default=False)
    parser.add_argument("--exemplar_goal_rerank", action="store_true", default=False)
    parser.add_argument("--exemplar_goal_overlap_min", type=int, default=0)
    parser.add_argument("--exemplar_plan_follow", action="store_true", default=False)
    parser.add_argument("--exemplar_plan_follow_conf_margin", type=float, default=0.0)
    parser.add_argument("--exemplar_template_instantiate", action="store_true", default=False)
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
    parser.add_argument("--log_traces", action="store_true", default=False)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    loaded = load_model(str(args.model_path))
    all_games = _load_game_files(data_root=str(args.data_root), split=str(args.split))
    games = _sample_games(all_games, size=int(args.eval_size), seed=int(args.seed))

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
            game_files=all_games,
            fit_size=int(args.fit_size),
            fit_seed=int(args.fit_seed),
            gate_percentile=float(args.gate_percentile),
            max_steps=int(args.max_steps),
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
        retrieval_top_k_mode=str(args.retrieval_top_k_mode),
        retrieval_top_k_ref_size=int(args.retrieval_top_k_ref_size),
        retrieval_top_k_size_alpha=float(args.retrieval_top_k_size_alpha),
        retrieval_top_k_max=int(args.retrieval_top_k_max),
        retrieval_top_k_min=int(args.retrieval_top_k_min),
        schema_filter_mode=str(args.schema_filter_mode),
        schema_filter_min_token_len=int(args.schema_filter_min_token_len),
        rule_top_k=int(args.rule_top_k),
        exemplar_top_k=int(args.exemplar_top_k),
        error_top_k=int(args.error_top_k),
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
    base_win = 0
    pol_win = 0
    base_calls = 0
    pol_calls = 0
    base_invalid_actions_total = 0
    pol_invalid_actions_total = 0
    routed_steps_total = 0
    accepted_second_total = 0
    bank_route_totals = {"rule": 0, "exemplar": 0, "error": 0}

    for game_file in tqdm(games, desc=f"alfworld-{args.split}"):
        base = _run_episode(
            loaded,
            game_file=game_file,
            policy_cfg=policy_cfg,
            banks={},
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=False,
            log_traces=bool(args.log_traces),
            exemplar_plan_follow=bool(args.exemplar_plan_follow),
            exemplar_plan_follow_conf_margin=float(args.exemplar_plan_follow_conf_margin),
            exemplar_template_instantiate=bool(args.exemplar_template_instantiate),
        )
        pol = _run_episode(
            loaded,
            game_file=game_file,
            policy_cfg=policy_cfg,
            banks=banks,
            max_steps=int(args.max_steps),
            max_new_tokens=int(args.max_new_tokens),
            use_policy=True,
            log_traces=bool(args.log_traces),
            exemplar_plan_follow=bool(args.exemplar_plan_follow),
            exemplar_plan_follow_conf_margin=float(args.exemplar_plan_follow_conf_margin),
            exemplar_template_instantiate=bool(args.exemplar_template_instantiate),
        )
        base_ok = bool(base["won"])
        pol_ok = bool(pol["won"])
        base_win += int(base_ok)
        pol_win += int(pol_ok)
        base_calls += int(base["llm_calls"])
        pol_calls += int(pol["llm_calls"])
        base_invalid_actions_total += int(base.get("invalid_actions", 0))
        pol_invalid_actions_total += int(pol.get("invalid_actions", 0))
        routed_steps_total += int(pol["routed_steps"])
        accepted_second_total += int(pol["accepted_second_steps"])
        for k in bank_route_totals.keys():
            bank_route_totals[k] += int((pol.get("bank_routes") or {}).get(k, 0))
        help_i = (not base_ok) and pol_ok
        hurt_i = base_ok and (not pol_ok)
        help_n += int(help_i)
        hurt_n += int(hurt_i)
        row = {
            "game_file": str(game_file),
            "base_won": bool(base_ok),
            "policy_won": bool(pol_ok),
            "help": bool(help_i),
            "hurt": bool(hurt_i),
            "base_steps": int(base["steps"]),
            "policy_steps": int(pol["steps"]),
            "base_llm_calls": int(base["llm_calls"]),
            "policy_llm_calls": int(pol["llm_calls"]),
            "base_invalid_actions": int(base.get("invalid_actions", 0)),
            "policy_invalid_actions": int(pol.get("invalid_actions", 0)),
            "policy_routed_steps": int(pol["routed_steps"]),
            "policy_accepted_second_steps": int(pol["accepted_second_steps"]),
            "policy_bank_routes": pol.get("bank_routes"),
            "policy_used_memory_refs": pol.get("used_memory_refs"),
        }
        if args.log_traces:
            row["policy_trace"] = pol.get("trace")
            row["base_trace"] = base.get("trace")
        rows.append(row)

    n = max(len(rows), 1)
    out = {
        "benchmark": "alfworld",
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
        "max_steps": int(args.max_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "retrieval_top_k": int(args.retrieval_top_k),
        "retrieval_top_k_mode": str(args.retrieval_top_k_mode),
        "retrieval_top_k_ref_size": int(args.retrieval_top_k_ref_size),
        "retrieval_top_k_size_alpha": float(args.retrieval_top_k_size_alpha),
        "retrieval_top_k_max": int(args.retrieval_top_k_max),
        "retrieval_top_k_min": int(args.retrieval_top_k_min),
        "rule_top_k": int(args.rule_top_k),
        "exemplar_top_k": int(args.exemplar_top_k),
        "error_top_k": int(args.error_top_k),
        "bank_selector_mode": str(args.bank_selector_mode),
        "exemplar_stuck_only": bool(args.exemplar_stuck_only),
        "exemplar_task_type_conditioned": bool(args.exemplar_task_type_conditioned),
        "exemplar_candidate_top_k": int(args.exemplar_candidate_top_k),
        "exemplar_fallback_to_rule": not bool(args.no_exemplar_fallback_to_rule),
        "exemplar_goal_rerank": bool(args.exemplar_goal_rerank),
        "exemplar_goal_overlap_min": int(args.exemplar_goal_overlap_min),
        "exemplar_plan_follow": bool(args.exemplar_plan_follow),
        "exemplar_plan_follow_conf_margin": float(args.exemplar_plan_follow_conf_margin),
        "exemplar_template_instantiate": bool(args.exemplar_template_instantiate),
        "prefer_error_on_stuck": bool(args.prefer_error_on_stuck),
        "bank_size_penalty_alpha": float(args.bank_size_penalty_alpha),
        "route_budget_per_episode": int(args.route_budget_per_episode),
        "route_cooldown_steps": int(args.route_cooldown_steps),
        "banks": sorted(list(banks.keys())),
        "summary": {
            "baseline_success": float(base_win / n),
            "policy_success": float(pol_win / n),
            "delta_success": float((pol_win - base_win) / n),
            "help": int(help_n),
            "hurt": int(hurt_n),
            "help_minus_hurt": int(help_n - hurt_n),
            "help_minus_hurt_per_q": float((help_n - hurt_n) / n),
            "baseline_calls_per_q": float(base_calls / n),
            "policy_calls_per_q": float(pol_calls / n),
            "delta_calls_per_q": float((pol_calls - base_calls) / n),
            "baseline_invalid_actions_per_q": float(base_invalid_actions_total / n),
            "policy_invalid_actions_per_q": float(pol_invalid_actions_total / n),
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
