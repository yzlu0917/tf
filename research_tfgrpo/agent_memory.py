from __future__ import annotations

import dataclasses
import math
from typing import Any

from .experience import Experience, experience_index_text, format_schema_v1
from .retrieval import BM25Index
from .schema_applicability import allow_experience_for_query, prepare_query


@dataclasses.dataclass(frozen=True)
class AgentStepState:
    question: str
    step_idx: int
    last_action: str | None
    last_observation: str | None
    tool_calls: int
    invalid_actions: int
    consecutive_same_observation: int = 0
    stuck: bool = False


@dataclasses.dataclass(frozen=True)
class AgentMemoryPolicyConfig:
    gate_threshold: float
    accept_margin: float = 0.0
    accept_margin_mode: str = "fixed"
    accept_margin_risk_weight: float = 0.0
    accept_margin_risk_conf_scale: float = 0.02
    accept_margin_risk_no_progress_min_run: int = 2
    accept_margin_risk_weight_no_progress: float = 1.0
    accept_margin_risk_weight_error: float = 1.0
    accept_margin_risk_weight_low_conf: float = 1.0
    accept_margin_risk_weight_invalid: float = 0.0
    accept_margin_risk_invalid_cap: int = 4
    accept_margin_min: float = -1e9
    accept_margin_max: float = 1e9
    accept_gain_mode: str = "fixed"
    accept_gain_risk_weight: float = 0.0
    accept_gain_min: float = 0.0
    accept_gain_max: float = 1e9
    retrieval_top_k: int = 3
    retrieval_top_k_mode: str = "fixed"
    retrieval_top_k_ref_size: int = 128
    retrieval_top_k_size_alpha: float = 0.5
    retrieval_top_k_max: int = -1
    retrieval_top_k_min: int = 1
    schema_filter_mode: str = "loose"
    schema_filter_min_token_len: int = 4
    rule_top_k: int = -1
    exemplar_top_k: int = -1
    error_top_k: int = -1
    bank_selector_mode: str = "legacy"
    prefer_rule_on_first_step: bool = True
    exemplar_stuck_only: bool = False
    exemplar_task_type_conditioned: bool = False
    exemplar_fallback_to_rule: bool = True
    exemplar_candidate_top_k: int = -1
    exemplar_goal_rerank: bool = False
    exemplar_goal_overlap_min: int = 0
    exemplar_action_tag_mode: str = "off"
    accept_require_retrieved_action_tag: bool = False
    accept_require_action_change: bool = False
    accept_require_state_change: bool = False
    accept_min_goal_token_overlap: int = 0
    accept_require_constraint_progress: bool = False
    accept_require_inspect_risk: bool = False
    accept_reject_option_constraint_conflict: bool = False
    accept_allow_click_item_hint_override: bool = False
    accept_click_item_hint_min_gain: int = 1
    accept_click_item_hint_goal_overlap_slack: int = 0
    accept_click_item_hint_risk_only: bool = False
    accept_click_item_hint_risk_conf_gain_margin: float = 0.0
    accept_allow_tie_explore_on_stuck: bool = False
    accept_require_click_item_bigram_non_decrease: bool = False
    accept_click_item_bigram_risk_only: bool = False
    accept_click_item_bigram_risk_conf_gain_margin: float = 0.0
    accept_search_quality_margin: float = 0.40
    accept_click_item_quality_margin: float = 0.20
    accept_min_skill_slot_score_gain: float = 0.0
    accept_min_same_skill_score_gain: float = 0.0
    accept_require_intrinsic_gain_non_decrease: bool = False
    accept_min_skill_slot_intrinsic_gain: float = 0.0
    accept_inspect_tie_explore_slot_target_max: int = 0
    accept_relax_gain_guards_on_risk: bool = False
    accept_require_slot_match_non_decrease: bool = False
    accept_slot_match_non_decrease_slack: int = 0
    accept_require_skill_contract: bool = False
    skill_contract_min_unmet: int = 1
    skill_contract_checkout_max_unmet: int = 1
    skill_contract_search_min_tokens: int = 2
    skill_contract_search_max_tokens: int = 14
    skill_contract_option_allow_constraint_gain: bool = False
    skill_contract_option_min_constraint_gain: int = 1
    skill_contract_option_allow_constraint_gain_risk_only: bool = False
    skill_contract_option_gain_risk_conf_margin: float = 0.0
    skill_contract_option_gain_risk_low_conf_only: bool = False
    skill_contract_option_gain_override_max_uses_per_episode: int = -1
    skill_contract_option_require_goal_overlap_non_decrease: bool = False
    skill_slot_mode: str = "off"
    skill_selector_mode: str = "heuristic"
    skill_selector_utility_scale: float = 0.0
    skill_selector_utility_hint_weight: float = 0.0
    skill_slot_require_direct_candidates: bool = False
    skill_slot_fallback_llm_when_unchanged: bool = False
    skill_slot_goal_bigram_weight: float = 0.0
    skill_slot_goal_anchor_weight: float = 0.0
    skill_slot_slot_match_weight: float = 0.0
    skill_slot_slot_gain_weight: float = 0.0
    skill_slot_retrieved_hint_weight: float = 0.0
    skill_slot_retrieved_hint_discount: float = 0.0
    skill_slot_retrieved_hint_discount_risk_only: bool = False
    skill_slot_retrieved_hint_discount_risk_conf_margin: float = 0.0
    skill_slot_retrieved_hint_min_step: int = 0
    skill_slot_retrieved_hint_goal_overlap_only: bool = False
    skill_slot_retrieved_hint_risk_only: bool = False
    skill_slot_prefer_unmet_constraints: bool = False
    skill_slot_multi_skill_topn: int = 1
    skill_slot_multi_skill_margin: float = 0.0
    skill_slot_generic_skill_penalty: float = 0.0
    skill_slot_avoid_generic_in_multiskill: bool = False
    skill_slot_add_open_search_candidates: bool = False
    skill_slot_generated_search_bonus: float = 0.0
    allow_open_search_action: bool = False
    memory_trust_alpha: float = 0.0
    memory_trust_min: float = -1e9
    memory_trust_block_neg: bool = False
    memory_trust_neg_threshold: float = -0.2
    memory_trust_neg_penalty: float = 0.0
    memory_trust_candidate_multiplier: int = 1
    exemplar_score_scale: float = 1.0
    min_bank_score: float = 0.0
    bank_score_margin: float = 0.0
    prefer_error_on_stuck: bool = False
    bank_size_penalty_alpha: float = 0.0
    route_budget_per_episode: int = -1
    route_cooldown_steps: int = 0
    route_budget_mode: str = "fixed"
    route_budget_min_per_episode: int = 0
    route_budget_max_per_episode: int = -1
    route_budget_stuck_bonus: int = 2
    route_budget_error_bonus: int = 1
    route_budget_conf_margin: float = 0.02
    route_budget_conf_bonus: int = 1
    route_only_on_risk: bool = False
    route_risk_conf_margin: float = 0.0
    route_explore_alt_bank_on_stuck: bool = False
    route_explore_alt_bank_target: str = "auto"
    route_explore_alt_bank_conf_margin: float = 0.0
    rule_query_mode: str = "question"
    rule_schema_filter_on_risk: bool = False
    rule_schema_filter_risk_conf_margin: float = 0.0
    route_risk_mode: str = "or"
    route_risk_score_threshold: float = 1.0
    route_risk_conf_scale: float = 0.02
    route_risk_no_progress_min_run: int = 2
    route_risk_weight_no_progress: float = 1.0
    route_risk_weight_error: float = 1.0
    route_risk_weight_low_conf: float = 1.0
    route_risk_weight_invalid: float = 0.0
    route_risk_invalid_cap: int = 4
    route_risk_bad_score_threshold: float = -1e9
    route_risk_weight_bad_score: float = 0.0
    route_risk_force_min_budget: bool = False


@dataclasses.dataclass(frozen=True)
class BankIndex:
    name: str
    experiences: list[Experience]
    refs: list[str]
    index: BM25Index


def build_bank_index(name: str, experiences: list[Experience]) -> BankIndex | None:
    exps = [e for e in experiences if str(e.text or "").strip()]
    if not exps:
        return None
    texts = [experience_index_text(e) for e in exps]
    bank_name = str(name)
    refs: list[str] = []
    for i, exp in enumerate(exps):
        exp_id = str((exp.meta or {}).get("id") or "").strip()
        refs.append(exp_id if exp_id else f"{bank_name}#{int(i)}")
    return BankIndex(name=bank_name, experiences=exps, refs=refs, index=BM25Index.from_texts(texts))


@dataclasses.dataclass(frozen=True)
class RetrievedExperience:
    ref: str
    exp_idx: int
    experience: Experience


def compress_state_for_query(state: AgentStepState) -> str:
    last_action = str(state.last_action or "none")
    last_obs = str(state.last_observation or "none")
    progress = "start" if state.step_idx <= 0 else ("stuck" if state.invalid_actions > 0 else "progress")
    return (
        "task_type: math_word_problem\n"
        "goal: produce final integer answer\n"
        f"step: {int(state.step_idx)}\n"
        f"last_action: {last_action}\n"
        f"last_observation: {last_obs}\n"
        f"tool_calls: {int(state.tool_calls)}\n"
        f"progress: {progress}\n"
        f"question: {state.question}"
    )


def select_bank_name(
    state: AgentStepState,
    available_banks: list[str],
    *,
    mode: str = "legacy",
    prefer_rule_on_first_step: bool = True,
    bank_scores: dict[str, float] | None = None,
    exemplar_stuck_only: bool = False,
    exemplar_score_scale: float = 1.0,
    min_bank_score: float = 0.0,
    bank_score_margin: float = 0.0,
    prefer_error_on_stuck: bool = False,
    bank_sizes: dict[str, int] | None = None,
    bank_size_penalty_alpha: float = 0.0,
) -> str | None:
    choices = {str(x).strip().lower() for x in available_banks if str(x).strip()}
    if not choices:
        return None
    selector_mode = str(mode or "legacy").strip().lower()

    obs = str(state.last_observation or "").lower()
    has_error_signal = (
        ("error" in obs)
        or ("invalid" in obs)
        or ("empty" in obs)
        or ("nothing happens" in obs)
        or ("you can't" in obs)
        or ("cannot" in obs)
        or ("not possible" in obs)
    )

    if selector_mode == "legacy":
        if has_error_signal:
            if "error" in choices:
                return "error"
            if "rule" in choices:
                return "rule"
        if state.step_idx <= 0:
            if "rule" in choices:
                return "rule"
        if state.tool_calls > 0:
            if "exemplar" in choices:
                return "exemplar"
        if "rule" in choices:
            return "rule"
        return next(iter(choices))

    if has_error_signal or (bool(prefer_error_on_stuck) and bool(state.stuck)):
        if "error" in choices:
            return "error"
        if "rule" in choices:
            return "rule"

    candidates = set(choices)
    if bool(exemplar_stuck_only) and ("exemplar" in candidates) and (not bool(state.stuck)):
        candidates.remove("exemplar")
    if not candidates:
        candidates = set(choices)

    if bool(prefer_rule_on_first_step) and state.step_idx <= 0 and "rule" in candidates:
        return "rule"

    scored: list[tuple[str, float]] = []
    for name in sorted(candidates):
        raw = float((bank_scores or {}).get(name, 0.0))
        adjusted = raw * float(exemplar_score_scale) if name == "exemplar" else raw
        alpha = max(0.0, float(bank_size_penalty_alpha))
        if alpha > 0.0:
            n_items = int((bank_sizes or {}).get(name, 0))
            denom = float(max(n_items, 1)) ** alpha
            adjusted = float(adjusted) / float(denom)
        scored.append((name, adjusted))
    if not scored:
        return "rule" if "rule" in choices else next(iter(choices))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_name, top_score = scored[0]
    if float(top_score) < float(min_bank_score):
        if "rule" in candidates:
            return "rule"
        return top_name

    if len(scored) >= 2 and "rule" in candidates:
        second_score = float(scored[1][1])
        if float(top_score) - second_score < float(bank_score_margin):
            return "rule"
    return top_name


def _base_bank_top_k(policy_cfg: AgentMemoryPolicyConfig, bank_name: str) -> int:
    default_k = max(1, int(policy_cfg.retrieval_top_k))
    n = str(bank_name or "").strip().lower()
    if n == "rule":
        k = int(policy_cfg.rule_top_k)
        return default_k if k <= 0 else int(k)
    if n == "exemplar":
        k = int(policy_cfg.exemplar_top_k)
        return default_k if k <= 0 else int(k)
    if n == "error":
        k = int(policy_cfg.error_top_k)
        return default_k if k <= 0 else int(k)
    return default_k


def effective_bank_top_k(
    policy_cfg: AgentMemoryPolicyConfig,
    bank_name: str,
    *,
    bank_size: int = 0,
) -> int:
    base_k = max(1, int(_base_bank_top_k(policy_cfg, str(bank_name))))
    mode = str(policy_cfg.retrieval_top_k_mode or "fixed").strip().lower()
    if mode != "bank_size":
        return int(base_k)

    ref_size = max(1, int(policy_cfg.retrieval_top_k_ref_size))
    alpha = max(0.0, float(policy_cfg.retrieval_top_k_size_alpha))
    n_items = max(1, int(bank_size))
    if alpha <= 0.0 or n_items <= ref_size:
        scaled_k = int(base_k)
    else:
        ratio = float(n_items) / float(ref_size)
        scaled_k = int(math.ceil(float(base_k) * (ratio**alpha)))
    scaled_k = max(int(base_k), int(scaled_k))

    min_k = max(1, int(policy_cfg.retrieval_top_k_min))
    max_k = int(policy_cfg.retrieval_top_k_max)
    out_k = max(int(min_k), int(scaled_k))
    if max_k > 0:
        out_k = min(int(out_k), int(max_k))
    return int(max(1, out_k))


def retrieve_bank_experiences(
    bank: BankIndex | None,
    *,
    query_text: str,
    question_text: str,
    rule_query_mode: str = "question",
    top_k: int,
    schema_filter_mode: str = "loose",
    schema_filter_min_token_len: int = 4,
) -> list[RetrievedExperience]:
    if bank is None or top_k <= 0:
        return []
    ranked = bank.index.topk(str(query_text), k=int(top_k))
    mode = str(schema_filter_mode or "off")
    selected: list[RetrievedExperience] = []
    if mode == "off":
        for idx in ranked:
            if 0 <= int(idx) < len(bank.experiences):
                i = int(idx)
                selected.append(RetrievedExperience(ref=str(bank.refs[i]), exp_idx=i, experience=bank.experiences[i]))
        return selected

    rule_mode = str(rule_query_mode or "question").strip().lower()
    if bank.name.lower() == "rule" and rule_mode == "state":
        applicability_query = str(query_text)
    else:
        applicability_query = str(question_text) if bank.name.lower() == "rule" else str(query_text)
    query_norm, query_tokens = prepare_query(applicability_query)
    for idx in ranked:
        if idx < 0 or idx >= len(bank.experiences):
            continue
        i = int(idx)
        exp = bank.experiences[i]
        if allow_experience_for_query(
            exp,
            query_norm=query_norm,
            query_tokens=query_tokens,
            mode=mode,
            min_token_len=int(schema_filter_min_token_len),
        ):
            selected.append(RetrievedExperience(ref=str(bank.refs[i]), exp_idx=i, experience=exp))
    return selected


def format_agent_memory_block(experiences: list[RetrievedExperience], *, max_items: int = 4) -> str:
    exps = list(experiences[: max(int(max_items), 0)])
    if not exps:
        return ""
    lines = [f"- {format_schema_v1(e.experience)}" for e in exps]
    return "\n".join(lines)


def should_route_to_memory(base_conf: float | None, *, threshold: float) -> bool:
    if base_conf is None:
        return True
    return float(base_conf) <= float(threshold)


def effective_route_budget(
    policy_cfg: AgentMemoryPolicyConfig,
    *,
    state: AgentStepState | None = None,
    base_conf: float | None = None,
    has_error_signal: bool = False,
) -> int:
    fixed_budget = int(policy_cfg.route_budget_per_episode)
    mode = str(policy_cfg.route_budget_mode or "fixed").strip().lower()
    if mode != "adaptive":
        return int(fixed_budget)

    min_budget = max(0, int(policy_cfg.route_budget_min_per_episode))
    cfg_max = int(policy_cfg.route_budget_max_per_episode)
    if cfg_max >= 0:
        max_budget = int(cfg_max)
    elif fixed_budget >= 0:
        max_budget = int(fixed_budget)
    else:
        max_budget = max(min_budget, 4)
    max_budget = max(min_budget, int(max_budget))

    budget = int(min_budget)
    if state is not None and bool(state.stuck):
        budget += max(0, int(policy_cfg.route_budget_stuck_bonus))
    if bool(has_error_signal):
        budget += max(0, int(policy_cfg.route_budget_error_bonus))

    conf_margin = max(0.0, float(policy_cfg.route_budget_conf_margin))
    conf_gate = float(policy_cfg.gate_threshold) - float(conf_margin)
    if base_conf is None or float(base_conf) <= conf_gate:
        budget += max(0, int(policy_cfg.route_budget_conf_bonus))

    budget = max(min_budget, int(budget))
    budget = min(max_budget, int(budget))
    return int(budget)


def accept_second_pass(*, base_conf: float | None, second_conf: float | None, margin: float) -> bool:
    if second_conf is None:
        return False
    if base_conf is None:
        return True
    return float(second_conf) >= float(base_conf) + float(margin)


def accept_risk_score(
    policy_cfg: AgentMemoryPolicyConfig,
    *,
    state: AgentStepState | None = None,
    base_conf: float | None = None,
    has_error_signal: bool = False,
) -> float:
    score = 0.0

    if state is not None:
        min_run = max(1, int(policy_cfg.accept_margin_risk_no_progress_min_run))
        run_len = int(state.consecutive_same_observation)
        if run_len >= min_run:
            score += float(policy_cfg.accept_margin_risk_weight_no_progress) * float(run_len - min_run + 1)
        invalid_cap = max(0, int(policy_cfg.accept_margin_risk_invalid_cap))
        invalid_n = max(0, int(state.invalid_actions))
        if invalid_cap > 0:
            invalid_n = min(invalid_n, invalid_cap)
        score += float(policy_cfg.accept_margin_risk_weight_invalid) * float(invalid_n)

    if bool(has_error_signal):
        score += float(policy_cfg.accept_margin_risk_weight_error)

    conf_scale = max(1e-8, float(policy_cfg.accept_margin_risk_conf_scale))
    if base_conf is None:
        low_conf = 1.0
    else:
        low_conf = max(0.0, (float(policy_cfg.gate_threshold) - float(base_conf)) / conf_scale)
    score += float(policy_cfg.accept_margin_risk_weight_low_conf) * float(low_conf)
    return float(score)


def effective_accept_margin(
    policy_cfg: AgentMemoryPolicyConfig,
    *,
    state: AgentStepState | None = None,
    base_conf: float | None = None,
    has_error_signal: bool = False,
) -> float:
    mode = str(policy_cfg.accept_margin_mode or "fixed").strip().lower()
    margin = float(policy_cfg.accept_margin)
    if mode != "risk":
        return float(margin)

    risk = accept_risk_score(
        policy_cfg,
        state=state,
        base_conf=base_conf,
        has_error_signal=has_error_signal,
    )
    margin = float(margin) - (float(policy_cfg.accept_margin_risk_weight) * float(risk))
    margin = max(float(policy_cfg.accept_margin_min), margin)
    margin = min(float(policy_cfg.accept_margin_max), margin)
    return float(margin)


def effective_accept_gain_threshold(
    policy_cfg: AgentMemoryPolicyConfig,
    *,
    base_threshold: float,
    state: AgentStepState | None = None,
    base_conf: float | None = None,
    has_error_signal: bool = False,
) -> float:
    thr = max(0.0, float(base_threshold))
    mode = str(policy_cfg.accept_gain_mode or "fixed").strip().lower()
    if mode != "risk":
        return float(thr)

    risk = accept_risk_score(
        policy_cfg,
        state=state,
        base_conf=base_conf,
        has_error_signal=has_error_signal,
    )
    thr = float(thr) - (float(policy_cfg.accept_gain_risk_weight) * float(risk))
    thr = max(float(policy_cfg.accept_gain_min), thr)
    thr = min(float(policy_cfg.accept_gain_max), thr)
    thr = max(0.0, float(thr))
    return float(thr)


def confidence_from_logprobs(logprobs: list[float]) -> float | None:
    vals = [float(x) for x in logprobs if isinstance(x, (int, float))]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def confidence_quantile(values: list[float], q: float) -> float | None:
    vals = [float(x) for x in values if isinstance(x, (int, float))]
    if not vals:
        return None
    vals.sort()
    q = max(0.0, min(1.0, float(q)))
    pos = int(round(q * (len(vals) - 1)))
    return float(vals[pos])


def trace_event(event: str, **kwargs: Any) -> dict[str, Any]:
    out = {"event": str(event)}
    out.update(kwargs)
    return out
