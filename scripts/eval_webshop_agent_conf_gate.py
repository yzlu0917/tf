from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.agent_memory import (  # noqa: E402
    AgentMemoryPolicyConfig,
    AgentStepState,
    BankIndex,
    accept_second_pass,
    build_bank_index,
    confidence_from_logprobs,
    confidence_quantile,
    effective_accept_gain_threshold,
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

_ACTION_TAG_SET = {"search", "click_item", "buy", "inspect", "navigate", "click_option", "click", "action"}
_SKILL_SET = {"search_refine", "open_item", "choose_option", "verify_constraints", "backtrack", "checkout", "action"}
_GENERIC_SKILLS = {"action"}
_GOAL_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "to",
    "of",
    "for",
    "with",
    "in",
    "on",
    "at",
    "by",
    "from",
    "is",
    "are",
    "be",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "as",
    "your",
    "you",
}
_CONSTRAINT_COLORS = {
    "black",
    "white",
    "blue",
    "red",
    "green",
    "yellow",
    "purple",
    "pink",
    "brown",
    "grey",
    "gray",
    "orange",
    "beige",
    "gold",
    "silver",
    "khaki",
    "ivory",
}
_CONSTRAINT_SIZE_WORDS = {
    "xs",
    "small",
    "medium",
    "large",
    "xl",
    "xxl",
    "xxxl",
    "twin",
    "full",
    "queen",
    "king",
}
_CONSTRAINT_MATERIALS = {
    "cotton",
    "wool",
    "leather",
    "linen",
    "silk",
    "polyester",
    "denim",
    "nylon",
    "mesh",
    "velvet",
    "suede",
    "fleece",
    "canvas",
    "wood",
    "metal",
    "steel",
    "plastic",
    "rubber",
    "ceramic",
    "glass",
}
_CONSTRAINT_QUANTITY_WORDS = {
    "pack",
    "pair",
    "set",
    "piece",
    "pieces",
    "count",
    "ct",
}
_OPTION_SIZE_HINTS = set(_CONSTRAINT_SIZE_WORDS) | {
    "wide",
    "narrow",
    "regular",
    "waist",
    "long",
    "length",
    "xwide",
    "x",
}
_ACTION_NOISE_TOKENS = {
    "click",
    "item",
    "buy",
    "now",
    "description",
    "features",
    "reviews",
    "back",
    "search",
    "prev",
    "next",
}
_LOW_INFO_GOAL_TOKENS = {
    "instruction",
    "need",
    "needs",
    "looking",
    "look",
    "interested",
    "want",
    "wants",
    "would",
    "like",
    "find",
    "buy",
    "get",
    "some",
    "item",
    "items",
    "price",
    "lower",
    "than",
    "dollar",
    "dollars",
    "product",
    "products",
}


@dataclasses.dataclass
class _WebEnvArgs:
    state_format: str
    num: int | None
    human_goals: int
    get_image: int
    num_prev_obs: int
    num_prev_actions: int
    step_limit: int
    click_item_name: int
    harsh_reward: int
    go_to_item: int
    go_to_search: int
    ban_buy: int
    extra_search_path: str


def _discover_webshop_root(explicit_root: str | None) -> Path:
    if explicit_root:
        p = Path(explicit_root).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--webshop_root not found: {p}")
        return p
    candidates = sorted(glob.glob("/tmp/webshop_repo_*"))
    if not candidates:
        raise RuntimeError("cannot find WebShop repo under /tmp/webshop_repo_*; pass --webshop_root")
    return Path(candidates[-1]).resolve()


def _load_webenv_cls(webshop_root: Path):
    base_dir = str(webshop_root / "baseline_models")
    root_dir = str(webshop_root)
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    from env import WebEnv  # type: ignore

    return WebEnv


def _make_env(
    WebEnv,
    *,
    split: str,
    num_products: int | None,
    max_steps: int,
    human_goals: int,
    server: Any | None = None,
    id_prefix: str = "",
) -> Any:
    args = _WebEnvArgs(
        state_format="text",
        num=(None if num_products is None else int(num_products)),
        human_goals=int(human_goals),
        get_image=0,
        num_prev_obs=0,
        num_prev_actions=0,
        step_limit=int(max_steps),
        click_item_name=1,
        harsh_reward=0,
        go_to_item=0,
        go_to_search=0,
        ban_buy=0,
        extra_search_path="",
    )
    sess_prefix = str(id_prefix).strip() or f"{split}_"
    env = WebEnv(args, split=str(split), server=server, id=sess_prefix)
    # WebShop baseline wrapper randomly subsamples large clickable sets by default.
    # Disable it so paired baseline/policy episodes are deterministic and comparable.
    if hasattr(env, "reduce_click"):
        try:
            env.reduce_click = 0
        except Exception:
            pass
    return env


def _sample_goal_indices(goal_idxs: list[int], *, size: int, seed: int) -> list[int]:
    if int(size) <= 0 or int(size) >= len(goal_idxs):
        return list(goal_idxs)
    arr = list(goal_idxs)
    rng = random.Random(int(seed))
    rng.shuffle(arr)
    return arr[: int(size)]


def _parse_goal_indices(goal_indices: str | None, *, valid_goal_idxs: list[int]) -> list[int]:
    raw = str(goal_indices or "").strip()
    if not raw:
        return []
    valid = {int(x) for x in valid_goal_idxs}
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        token = str(part).strip()
        if not token:
            continue
        try:
            idx = int(token)
        except Exception:
            continue
        if idx in valid and idx not in seen:
            out.append(int(idx))
            seen.add(int(idx))
    return out


def _build_messages(
    *,
    instruction: str,
    observation: str,
    valid_actions: list[str],
    history: list[dict[str, str]],
    memory_block: str = "",
) -> list[dict[str, str]]:
    mem_txt = ""
    if memory_block.strip():
        mem_txt = (
            "\nUse the following policy memories only when they match the current state.\n"
            f"{memory_block}\n"
        )
    valid_txt = "\n".join(f"- {a}" for a in valid_actions[:80])
    hist_lines: list[str] = []
    for i, h in enumerate(history[-6:], start=max(1, len(history) - 5)):
        hist_lines.append(f"{i}. action={h.get('action','')} obs={h.get('observation','')[:220]}")
    hist_txt = "\n".join(hist_lines) if hist_lines else "none"
    system = (
        "You are a WebShop text agent.\n"
        "Return ONE JSON object only: {\"action\": \"<one action from valid actions>\"}\n"
        "Never invent actions. Pick from valid actions exactly.\n"
        "Optimize for maximizing final task score.\n"
        + mem_txt
    )
    user = (
        f"Instruction:\n{instruction}\n\n"
        f"Observation:\n{observation}\n\n"
        f"Recent history:\n{hist_txt}\n\n"
        f"Valid actions:\n{valid_txt}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _run_one_step(
    loaded,
    *,
    instruction: str,
    observation: str,
    valid_actions: list[str],
    history: list[dict[str, str]],
    memory_block: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    msgs = _build_messages(
        instruction=str(instruction),
        observation=str(observation),
        valid_actions=list(valid_actions),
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
    action = ""
    if isinstance(obj, dict):
        action = str(obj.get("action") or "").strip()
    if not action:
        action = str(raw.splitlines()[0] if raw.strip() else "").strip()
    return {
        "raw_text": str(raw),
        "action_text": str(action),
        "conf": confidence_from_logprobs(logprobs),
        "logprobs_n": int(len(logprobs)),
    }


def _is_open_search_action(candidate: str) -> bool:
    cand = str(candidate or "").strip()
    low = cand.lower()
    if not low.startswith("search[") or not cand.endswith("]"):
        return False
    payload = cand[cand.find("[") + 1 : -1].strip()
    return len(_raw_token_list(payload)) >= 2


def _match_action(candidate: str, valid_actions: list[str], *, allow_open_search: bool = False) -> tuple[str, bool]:
    cand = str(candidate or "").strip()
    if not valid_actions:
        return "finish", False
    if cand in valid_actions:
        return cand, True
    low_map = {str(x).lower(): str(x) for x in valid_actions}
    if cand.lower() in low_map:
        return low_map[cand.lower()], True
    if bool(allow_open_search) and _is_open_search_action(cand):
        # WebShop accepts free-form search[...] actions beyond the provided suggestions.
        return cand, True
    for x in valid_actions:
        sx = str(x)
        if cand and cand.lower() in sx.lower():
            return sx, True
    for x in valid_actions:
        if str(x).lower().startswith("click[< prev]"):
            return str(x), False
    for x in valid_actions:
        if str(x).lower().startswith("search["):
            return str(x), False
    return str(valid_actions[0]), False


def _action_tag(action: str) -> str:
    low = str(action or "").lower().strip()
    if low.startswith("search["):
        return "search"
    if low.startswith("click[item - "):
        return "click_item"
    if low.startswith("click[buy now"):
        return "buy"
    if low.startswith("click[description]") or low.startswith("click[features]") or low.startswith("click[reviews]"):
        return "inspect"
    if low.startswith("click[< prev]") or low.startswith("click[next >") or low.startswith("click[back to search]"):
        return "navigate"
    if low.startswith("click["):
        return "click_option"
    return "action"


def _skill_from_tag(tag: str) -> str:
    t = str(tag or "").strip().lower()
    if t == "search":
        return "search_refine"
    if t == "click_item":
        return "open_item"
    if t == "click_option":
        return "choose_option"
    if t == "inspect":
        return "verify_constraints"
    if t == "navigate":
        return "backtrack"
    if t == "buy":
        return "checkout"
    return "action"


def _allow_inspect_tie_explore(
    *,
    base_action: str,
    second_action: str,
    score_gain: float,
    skill_slot_info: dict[str, Any] | None,
    max_slot_targets: int,
) -> bool:
    if int(max_slot_targets) <= 0:
        return False
    if str(base_action).strip().lower() == str(second_action).strip().lower():
        return False
    base_tag = _action_tag(str(base_action))
    second_tag = _action_tag(str(second_action))
    if base_tag != "inspect" or second_tag != "inspect":
        return False
    if _skill_from_tag(base_tag) != _skill_from_tag(second_tag):
        return False
    if abs(float(score_gain)) > 1e-9:
        return False
    slot_targets_n = int((skill_slot_info or {}).get("slot_targets_n") or 0)
    return slot_targets_n > 0 and slot_targets_n <= int(max_slot_targets)


def _allowed_action_tags_for_skill(skill: str) -> set[str]:
    s = str(skill or "").strip().lower()
    if s == "search_refine":
        return {"search"}
    if s == "open_item":
        return {"click_item", "click_option"}
    if s == "choose_option":
        return {"click_option"}
    if s == "verify_constraints":
        return {"inspect", "click_option"}
    if s == "backtrack":
        return {"navigate", "search"}
    if s == "checkout":
        return {"buy", "click_option"}
    return set(_ACTION_TAG_SET)


def _text_token_list(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in str(text).lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                tok = "".join(cur)
                if len(tok) >= 2 and tok not in _GOAL_STOPWORDS:
                    out.append(tok)
                cur = []
    if cur:
        tok = "".join(cur)
        if len(tok) >= 2 and tok not in _GOAL_STOPWORDS:
            out.append(tok)
    return out


def _raw_token_list(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in str(text).lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                tok = "".join(cur)
                if len(tok) >= 2:
                    out.append(tok)
                cur = []
    if cur:
        tok = "".join(cur)
        if len(tok) >= 2:
            out.append(tok)
    return out


def _augment_token_aliases(tokens: set[str]) -> set[str]:
    out = set(tokens)
    for t in list(tokens):
        s = str(t)
        m_w = re.fullmatch(r"(\d{1,3})(?:w|waist)", s)
        if m_w:
            n = str(m_w.group(1))
            out.update({n, f"{n}w", "waist"})
        m_l = re.fullmatch(r"(\d{1,3})(?:l|long|length)", s)
        if m_l:
            n = str(m_l.group(1))
            out.update({n, f"{n}l", "long"})
        m_w2 = re.fullmatch(r"(?:w|waist)(\d{1,3})", s)
        if m_w2:
            n = str(m_w2.group(1))
            out.update({n, f"{n}w", "waist"})
        m_l2 = re.fullmatch(r"(?:l|long|length)(\d{1,3})", s)
        if m_l2:
            n = str(m_l2.group(1))
            out.update({n, f"{n}l", "long"})
        m_dims = re.fullmatch(r"(\d{1,3})x(\d{1,3})", s)
        if m_dims:
            out.update({str(m_dims.group(1)), str(m_dims.group(2))})
    return out


def _text_tokens(text: str) -> set[str]:
    return _augment_token_aliases(set(_text_token_list(text)))


def _text_bigrams(text: str) -> set[tuple[str, str]]:
    toks = _raw_token_list(text)
    out: set[tuple[str, str]] = set()
    for i in range(len(toks) - 1):
        out.add((str(toks[i]), str(toks[i + 1])))
    return out


def _goal_action_overlap(goal_text: str, action_text: str) -> int:
    g = _text_tokens(goal_text)
    a = _text_tokens(action_text)
    if not g or not a:
        return 0
    return int(len(g & a))


def _goal_action_bigram_overlap(goal_text: str, action_text: str) -> int:
    g = _text_bigrams(goal_text)
    a = _text_bigrams(action_text)
    if not g or not a:
        return 0
    return int(len(g & a))


def _extract_goal_constraints(goal_text: str) -> set[str]:
    toks = _text_token_list(goal_text)
    out: set[str] = set()
    fallback: list[str] = []
    for t in toks:
        if t in _CONSTRAINT_COLORS or t in _CONSTRAINT_SIZE_WORDS:
            out.add(t)
            continue
        if any(ch.isdigit() for ch in t):
            out.add(t)
            continue
        if t.endswith("cm") or t.endswith("inch") or t.endswith("in"):
            out.add(t)
            continue
        if t in {"dollar", "dollars", "pack", "pair", "set"}:
            out.add(t)
            continue
        # Keep informative lexical constraints even when numeric/unit constraints exist.
        if len(t) >= 4 and t not in _LOW_INFO_GOAL_TOKENS:
            fallback.append(t)
    for t in fallback:
        out.add(t)
        if len(out) >= 14:
            break
    if not out:
        for t in toks:
            if t in _LOW_INFO_GOAL_TOKENS:
                continue
            out.add(t)
            if len(out) >= 8:
                break
    return out


def _extract_numbers_raw(text: str) -> set[str]:
    out: set[str] = set()
    for m in re.finditer(r"\d+(?:\.\d+)?", str(text).lower()):
        tok = str(m.group(0) or "").strip()
        if not tok:
            continue
        if "." in tok:
            tok = tok.rstrip("0").rstrip(".")
        if not tok:
            continue
        out.add(tok)
    return out


def _extract_goal_size_targets(goal_text: str) -> tuple[set[str], set[str]]:
    text = str(goal_text or "").lower()
    words: set[str] = set()
    nums: set[str] = set()

    for m in re.finditer(r"\bsize\b([^,;\]\[]*)", text):
        chunk = str(m.group(1) or "").strip()
        if not chunk:
            continue
        words.update({t for t in _text_tokens(chunk) if t in _OPTION_SIZE_HINTS})
        nums.update(_extract_numbers_raw(chunk))

    for m in re.finditer(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:waist|w)\b", text):
        nums.update(_extract_numbers_raw(str(m.group(1))))
        words.add("waist")

    for m in re.finditer(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:long|length|l)\b", text):
        nums.update(_extract_numbers_raw(str(m.group(1))))
        words.add("long")

    for hint in ("wide", "narrow", "regular"):
        if re.search(rf"\b{hint}\b", text):
            words.add(hint)

    return words, nums


def _option_constraint_conflict_reason(goal_text: str, action_text: str) -> str:
    if _action_tag(str(action_text)) != "click_option":
        return ""

    action_core = {t for t in _text_tokens(str(action_text)) if t not in _ACTION_NOISE_TOKENS}
    if not action_core:
        return ""

    goal_tokens = _text_tokens(str(goal_text))
    goal_colors = {t for t in goal_tokens if t in _CONSTRAINT_COLORS}
    action_colors = {t for t in action_core if t in _CONSTRAINT_COLORS}
    if goal_colors and action_colors and not (goal_colors & action_colors):
        return "option_conflict_color"

    goal_size_words, goal_size_nums = _extract_goal_size_targets(str(goal_text))
    action_size_words = {t for t in action_core if t in _OPTION_SIZE_HINTS}
    action_size_nums = _extract_numbers_raw(str(action_text))
    if goal_size_words and action_size_words and not (goal_size_words & action_size_words):
        return "option_conflict_size_word"

    looks_like_size_option = bool(action_size_words) or (len(action_core) <= 3 and bool(action_size_nums))
    if goal_size_nums and action_size_nums and looks_like_size_option and not (goal_size_nums & action_size_nums):
        return "option_conflict_size_num"
    return ""


def _extract_goal_anchor_tokens(goal_text: str, constraints: set[str], *, max_anchors: int = 12) -> set[str]:
    toks = _text_token_list(goal_text)
    anchors: list[str] = []
    seen: set[str] = set()
    for t in toks:
        if t in constraints and t not in seen:
            anchors.append(t)
            seen.add(t)
            if len(anchors) >= int(max_anchors):
                return set(anchors)
    for t in toks:
        if t in seen or t in _LOW_INFO_GOAL_TOKENS:
            continue
        if len(t) >= 5:
            anchors.append(t)
            seen.add(t)
            if len(anchors) >= int(max_anchors):
                break
    if not anchors:
        for t in toks:
            if t in seen or t in _LOW_INFO_GOAL_TOKENS:
                continue
            if len(t) >= 4:
                anchors.append(t)
                seen.add(t)
                if len(anchors) >= min(int(max_anchors), 8):
                    break
    return set(anchors)


def _extract_goal_slot_targets(goal_text: str, constraints: set[str]) -> dict[str, set[str]]:
    text = str(goal_text or "")
    goal_tokens = _text_tokens(text)
    size_words, size_nums = _extract_goal_size_targets(text)
    goal_numbers = _extract_numbers_raw(text)
    if goal_numbers:
        size_nums = set(size_nums) | set(goal_numbers)

    colors = set(goal_tokens & _CONSTRAINT_COLORS)
    materials = set(goal_tokens & _CONSTRAINT_MATERIALS)
    quantities = set(goal_tokens & _CONSTRAINT_QUANTITY_WORDS)
    for m in re.finditer(r"\b(\d{1,3})\s*(pack|pair|set|piece|pieces|count|ct)\b", text.lower()):
        quantities.add(str(m.group(1)))
        quantities.add(str(m.group(2)))

    blocked = set(colors) | set(materials) | set(size_words) | set(size_nums) | set(quantities)
    lexical: list[str] = []
    seen: set[str] = set()
    for tok in _text_token_list(text):
        if tok in seen or tok in _LOW_INFO_GOAL_TOKENS or tok in blocked:
            continue
        if tok in _GOAL_STOPWORDS:
            continue
        if len(tok) < 4:
            continue
        if tok not in constraints:
            continue
        lexical.append(tok)
        seen.add(tok)
        if len(lexical) >= 8:
            break
    return {
        "color": colors,
        "material": materials,
        "size_word": set(size_words),
        "size_num": set(size_nums),
        "quantity": quantities,
        "lexical": set(lexical),
    }


def _slot_match_score(slot_targets: dict[str, set[str]], action_text: str) -> int:
    if not slot_targets:
        return 0
    action_tokens = _text_tokens(str(action_text))
    action_nums = _extract_numbers_raw(str(action_text))

    color_hit = int(len(action_tokens & set(slot_targets.get("color", set()))))
    material_hit = int(len(action_tokens & set(slot_targets.get("material", set()))))
    size_word_hit = int(len(action_tokens & set(slot_targets.get("size_word", set()))))
    size_num_hit = int(len((action_tokens | action_nums) & set(slot_targets.get("size_num", set()))))
    quantity_hit = int(len((action_tokens | action_nums) & set(slot_targets.get("quantity", set()))))
    lexical_hit = int(len(action_tokens & set(slot_targets.get("lexical", set()))))

    return int(
        (3 * color_hit)
        + (2 * material_hit)
        + (2 * size_word_hit)
        + (2 * size_num_hit)
        + (1 * quantity_hit)
        + (1 * lexical_hit)
    )


def _ordered_subset(goal_text: str, allow: set[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in _text_token_list(goal_text):
        if t in allow and t not in seen:
            out.append(t)
            seen.add(t)
    return out


def _build_open_search_candidates(
    *,
    instruction: str,
    constraints: set[str],
    unmet_constraints: set[str],
    goal_anchor_tokens: set[str],
    base_action: str,
    max_terms: int = 10,
) -> list[str]:
    ordered_unmet = _ordered_subset(str(instruction), set(unmet_constraints))
    ordered_constraints = _ordered_subset(str(instruction), set(constraints))
    ordered_anchors = _ordered_subset(str(instruction), set(goal_anchor_tokens))
    base_search_terms = _raw_token_list(str(base_action))
    base_search_terms = [t for t in base_search_terms if t not in _GOAL_STOPWORDS and len(t) >= 3]

    def _make_query(primary: list[str], secondary: list[str], tertiary: list[str]) -> str:
        toks: list[str] = []
        seen: set[str] = set()
        for pool in (primary, secondary, tertiary, base_search_terms):
            for t in pool:
                if t in seen or t in _GOAL_STOPWORDS:
                    continue
                if len(t) < 3:
                    continue
                toks.append(t)
                seen.add(t)
                if len(toks) >= int(max_terms):
                    break
            if len(toks) >= int(max_terms):
                break
        if len(toks) < 2:
            return ""
        return "search[" + " ".join(toks) + "]"

    candidates: list[str] = []
    q1 = _make_query(ordered_unmet, ordered_constraints, ordered_anchors)
    if q1:
        candidates.append(q1)
    q2 = _make_query(ordered_anchors, ordered_unmet, ordered_constraints)
    if q2 and q2 not in candidates:
        candidates.append(q2)
    return candidates


def _constraint_match_count(constraints: set[str], action_text: str) -> int:
    if not constraints:
        return 0
    return int(len(constraints & _text_tokens(action_text)))


def _strip_instruction_or_goal_blocks(text: str) -> str:
    s = str(text or "")
    if not s:
        return s
    out = str(s)
    # WebShop observations often echo full instruction text. Exclude it from
    # context coverage checks so unmet constraints remain informative.
    for pat in (
        r"(?is)instruction:\s*(?:\[\s*sep\s*\]\s*)?.*?\[\s*sep\s*\]",
        r"(?is)goal:\s*(?:\[\s*sep\s*\]\s*)?.*?\[\s*sep\s*\]",
    ):
        out = re.sub(pat, " ", out)
    return out


def _constraint_context_tokens(observation: str, state: AgentStepState) -> set[str]:
    out = set(_text_tokens(_strip_instruction_or_goal_blocks(str(observation))))
    if state.last_observation:
        out.update(_text_tokens(_strip_instruction_or_goal_blocks(str(state.last_observation))))
    if state.last_action:
        out.update(_text_tokens(str(state.last_action)))
    return out


def _unmet_constraints(constraints: set[str], *, observation: str, state: AgentStepState) -> set[str]:
    if not constraints:
        return set()
    ctx = _constraint_context_tokens(str(observation), state)
    return {c for c in constraints if c not in ctx}


def _skill_contract_metrics(
    *,
    constraints: set[str],
    unmet_constraints: set[str],
    base_action: str,
    candidate_action: str,
) -> dict[str, int]:
    base_tokens = _text_tokens(str(base_action))
    cand_tokens = _text_tokens(str(candidate_action))
    base_all = int(len(base_tokens & constraints))
    cand_all = int(len(cand_tokens & constraints))
    base_unmet = int(len(base_tokens & unmet_constraints))
    cand_unmet = int(len(cand_tokens & unmet_constraints))
    new_unmet = int(len((cand_tokens & unmet_constraints) - (base_tokens & unmet_constraints)))
    return {
        "constraints_n": int(len(constraints)),
        "unmet_n": int(len(unmet_constraints)),
        "base_constraint_hit": int(base_all),
        "cand_constraint_hit": int(cand_all),
        "base_unmet_hit": int(base_unmet),
        "cand_unmet_hit": int(cand_unmet),
        "new_unmet_hit": int(new_unmet),
    }


def _action_quality_score(*, goal_text: str, constraints: set[str], action_text: str) -> float:
    tag = _action_tag(str(action_text))
    g_hit = float(_goal_action_overlap(str(goal_text), str(action_text)))
    c_hit = float(_constraint_match_count(constraints, str(action_text)))
    toks = _text_token_list(str(action_text))
    t_len = float(len(toks))
    score = (3.0 * c_hit) + g_hit
    if tag == "search":
        density = c_hit / max(t_len, 1.0)
        score += 3.0 * density
        score -= 0.20 * max(0.0, t_len - 10.0)
    elif tag == "click_item":
        score += 0.5 * c_hit
        score -= 0.05 * max(0.0, t_len - 24.0)
    return float(score)


def _experience_skill(item: Any) -> str | None:
    exp = getattr(item, "experience", None)
    if exp is None:
        return None
    meta = getattr(exp, "meta", None)
    if isinstance(meta, dict):
        s = str(meta.get("skill") or "").strip().lower()
        if s in _SKILL_SET:
            return s
    schema = getattr(exp, "schema", None)
    if isinstance(schema, dict):
        vals = schema.get("tags")
        if isinstance(vals, list):
            for x in vals:
                t = str(x or "").strip().lower()
                if t in _SKILL_SET:
                    return t
    tags = _experience_action_tags(item)
    for tag in sorted(tags):
        s = _skill_from_tag(tag)
        if s in _SKILL_SET:
            return s
    return None


def _is_generic_skill(skill: str) -> bool:
    return str(skill or "").strip().lower() in _GENERIC_SKILLS


def _rank_skills_from_experiences(
    exps: list[Any],
    *,
    base_action_matched: str,
    valid_actions: list[str],
    state: AgentStepState,
    instruction: str = "",
    observation: str = "",
    mode: str = "heuristic",
    utility_scale: float = 0.0,
    utility_hint_weight: float = 0.0,
    generic_skill_penalty: float = 0.0,
) -> list[tuple[str, float, float]]:
    base_tag = _action_tag(base_action_matched)
    base_skill = _skill_from_tag(base_tag)
    mode_low = str(mode or "heuristic").strip().lower()
    use_candidate_utility = mode_low == "candidate_utility" and float(utility_scale) != 0.0
    retrieved_scores: dict[str, float] = {}
    for i, item in enumerate(list(exps)):
        skill = _experience_skill(item)
        if not skill:
            continue
        weight = 1.0 / float(i + 1)
        retrieved_scores[skill] = float(retrieved_scores.get(skill, 0.0) + weight)

    goal_tokens: set[str] = set()
    goal_bigrams: set[tuple[str, str]] = set()
    goal_anchor_tokens: set[str] = set()
    obs_tokens: set[str] = set()
    constraints: set[str] = set()
    unmet_constraints: set[str] = set()
    base_action_tokens: set[str] = set()
    retrieved_hint_tokens: set[str] = set()
    if use_candidate_utility:
        goal_tokens = _text_tokens(str(instruction))
        goal_bigrams = _text_bigrams(str(instruction))
        obs_tokens = _text_tokens(str(observation))
        constraints = _extract_goal_constraints(str(instruction))
        goal_anchor_tokens = _extract_goal_anchor_tokens(str(instruction), constraints)
        unmet_constraints = _unmet_constraints(constraints, observation=str(observation), state=state)
        base_action_tokens = _text_tokens(str(base_action_matched))
        if float(utility_hint_weight) != 0.0:
            retrieved_hint_tokens = _collect_retrieved_hint_tokens(list(exps), max_tokens=24)

    scores: dict[str, float] = {}
    for skill in sorted(_SKILL_SET):
        score = float(retrieved_scores.get(skill, 0.0))
        direct = _candidate_actions_for_skill(str(skill), valid_actions)
        if direct:
            score += 1.0 + min(0.25, 0.05 * float(len(direct)))
        else:
            score -= 0.75

        if skill == base_skill:
            score += 0.75
        if int(state.step_idx) == 0 and skill == "search_refine":
            score += 0.75
        if bool(state.stuck) and skill in {"verify_constraints", "backtrack", "search_refine"}:
            score += 0.35
        if _is_generic_skill(str(skill)) and float(generic_skill_penalty) > 0.0:
            score -= float(generic_skill_penalty)

        if base_tag == "buy":
            if skill == "checkout":
                score += 0.70
            elif skill == "choose_option":
                score += 0.40
            elif skill == "open_item":
                score -= 0.50
        elif base_tag == "search" and skill == "search_refine":
            score += 0.40
        elif base_tag == "click_item" and skill in {"open_item", "verify_constraints"}:
            score += 0.30
        elif base_tag == "click_option" and skill == "choose_option":
            score += 0.40

        if use_candidate_utility and direct:
            best_tuple: tuple[float, int, int, int, int, int, int] | None = None
            for cand in direct:
                cur = _score_action_candidate(
                    str(cand),
                    goal_tokens=goal_tokens,
                    goal_bigrams=goal_bigrams,
                    goal_anchor_tokens=goal_anchor_tokens,
                    goal_bigram_weight=0.0,
                    goal_anchor_weight=0.0,
                    retrieved_hint_tokens=retrieved_hint_tokens,
                    retrieved_hint_weight=float(utility_hint_weight),
                    obs_tokens=obs_tokens,
                    constraints=constraints,
                    unmet_constraints=unmet_constraints,
                    base_action=str(base_action_matched),
                    base_action_tokens=base_action_tokens,
                    state=state,
                    selected_skill=str(skill),
                )
                if best_tuple is None or float(cur[0]) > float(best_tuple[0]):
                    best_tuple = cur
            if best_tuple is not None:
                score += float(utility_scale) * float(best_tuple[0])

        scores[skill] = float(score)

    ranked: list[tuple[str, float, float]] = []
    if scores:
        for skill, score in scores.items():
            ranked.append((str(skill), float(score), float(retrieved_scores.get(skill, 0.0))))
        ranked.sort(key=lambda x: (x[1], x[2], x[0]), reverse=True)
        return ranked
    return [(str(base_skill), 0.0, 0.0)]


def _select_skill_from_experiences(
    exps: list[Any],
    *,
    base_action_matched: str,
    valid_actions: list[str],
    state: AgentStepState,
    instruction: str = "",
    observation: str = "",
    mode: str = "heuristic",
    utility_scale: float = 0.0,
    utility_hint_weight: float = 0.0,
    generic_skill_penalty: float = 0.0,
) -> str:
    ranked = _rank_skills_from_experiences(
        exps,
        base_action_matched=str(base_action_matched),
        valid_actions=valid_actions,
        state=state,
        instruction=str(instruction),
        observation=str(observation),
        mode=str(mode),
        utility_scale=float(utility_scale),
        utility_hint_weight=float(utility_hint_weight),
        generic_skill_penalty=float(generic_skill_penalty),
    )
    if not ranked:
        return str(_skill_from_tag(_action_tag(str(base_action_matched))))
    return str(ranked[0][0])


def _candidate_actions_for_skill(skill: str, valid_actions: list[str]) -> list[str]:
    s = str(skill or "").strip().lower()
    vals = [str(x) for x in list(valid_actions)]
    if s == "search_refine":
        return [x for x in vals if _action_tag(x) == "search"]
    if s == "open_item":
        return [x for x in vals if _action_tag(x) == "click_item"]
    if s == "choose_option":
        return [x for x in vals if _action_tag(x) == "click_option"]
    if s == "verify_constraints":
        inspect = [x for x in vals if _action_tag(x) == "inspect"]
        if inspect:
            return inspect
        return [x for x in vals if _action_tag(x) == "click_option"]
    if s == "backtrack":
        nav = [x for x in vals if _action_tag(x) == "navigate"]
        if nav:
            return nav
        return [x for x in vals if _action_tag(x) == "search"]
    if s == "checkout":
        buy = [x for x in vals if _action_tag(x) == "buy"]
        if buy:
            return buy
        return [x for x in vals if _action_tag(x) == "click_option"]
    return vals


def _collect_retrieved_hint_tokens(
    retrieved_experiences: list[Any],
    *,
    max_tokens: int = 24,
) -> set[str]:
    hints: list[str] = []
    seen: set[str] = set()
    for item in list(retrieved_experiences):
        exp = getattr(item, "experience", None)
        if exp is None:
            continue
        meta = getattr(exp, "meta", None)
        if isinstance(meta, dict):
            slot_hints = meta.get("slot_hints")
            if isinstance(slot_hints, list):
                for x in slot_hints:
                    t = str(x or "").strip().lower()
                    if t and t not in seen:
                        hints.append(t)
                        seen.add(t)
                        if len(hints) >= int(max_tokens):
                            return {y for y in hints if len(y) >= 3 and y not in _GOAL_STOPWORDS}
        schema = getattr(exp, "schema", None)
        if isinstance(schema, dict):
            when_vals = schema.get("when")
            if isinstance(when_vals, list):
                for seg in when_vals:
                    for tok in _text_token_list(str(seg)):
                        if tok in seen:
                            continue
                        hints.append(tok)
                        seen.add(tok)
                        if len(hints) >= int(max_tokens):
                            return {y for y in hints if len(y) >= 3 and y not in _GOAL_STOPWORDS}
    return {y for y in hints if len(y) >= 3 and y not in _GOAL_STOPWORDS}


def _score_action_candidate(
    action: str,
    *,
    goal_tokens: set[str],
    goal_bigrams: set[tuple[str, str]],
    goal_anchor_tokens: set[str],
    goal_bigram_weight: float,
    goal_anchor_weight: float,
    retrieved_hint_tokens: set[str],
    retrieved_hint_weight: float,
    obs_tokens: set[str],
    constraints: set[str],
    unmet_constraints: set[str],
    base_action: str,
    base_action_tokens: set[str],
    state: AgentStepState,
    slot_targets: dict[str, set[str]] | None = None,
    base_slot_match_score: int = 0,
    slot_match_weight: float = 0.0,
    slot_gain_weight: float = 0.0,
    selected_skill: str = "",
) -> tuple[float, int, int, int, int, int, int]:
    action_tokens = _text_tokens(action)
    action_tag = _action_tag(str(action))
    skill_low = str(selected_skill or "").strip().lower()
    c_hit = int(len(action_tokens & constraints))
    u_hit = int(len(action_tokens & unmet_constraints))
    base_u_hit = int(len(base_action_tokens & unmet_constraints))
    new_u_hit = int(len((action_tokens & unmet_constraints) - (base_action_tokens & unmet_constraints)))
    g_hit = int(len(action_tokens & goal_tokens))
    o_hit = int(len(action_tokens & obs_tokens))
    goal_bigram_hit = 0
    if float(goal_bigram_weight) > 0.0 and goal_bigrams:
        action_bigrams = _text_bigrams(action)
        goal_bigram_hit = int(len(action_bigrams & goal_bigrams))
    goal_anchor_hit = 0
    if float(goal_anchor_weight) > 0.0 and goal_anchor_tokens:
        goal_anchor_hit = int(len(action_tokens & goal_anchor_tokens))
    retrieved_hint_hit = 0
    if float(retrieved_hint_weight) > 0.0 and retrieved_hint_tokens:
        retrieved_hint_hit = int(len(action_tokens & retrieved_hint_tokens))
    obs_bonus = int(o_hit)
    if action_tag in {"inspect", "navigate", "buy"}:
        # Generic UI actions (description/features/reviews/back/buy-now) often match
        # observation tokens trivially; avoid letting this dominate utility.
        obs_bonus = 0
    score = float((4 * c_hit) + (5 * u_hit) + (2 * new_u_hit) + (2 * g_hit) + obs_bonus)
    if float(goal_bigram_weight) > 0.0:
        score += float(goal_bigram_weight) * float(goal_bigram_hit)
    if float(goal_anchor_weight) > 0.0:
        score += float(goal_anchor_weight) * float(goal_anchor_hit)
    if float(retrieved_hint_weight) > 0.0:
        score += float(retrieved_hint_weight) * float(retrieved_hint_hit)
    slot_match = 0
    if slot_targets:
        slot_match = int(_slot_match_score(slot_targets, str(action)))
        if float(slot_match_weight) > 0.0:
            score += float(slot_match_weight) * float(slot_match)
        slot_gain = max(0, int(slot_match) - int(base_slot_match_score))
        if float(slot_gain_weight) > 0.0:
            score += float(slot_gain_weight) * float(slot_gain)
        if int(slot_match) < int(base_slot_match_score):
            score -= float(int(base_slot_match_score) - int(slot_match))
    if int(u_hit) < int(base_u_hit):
        score -= float(4 * (int(base_u_hit) - int(u_hit)))
    if str(action).strip().lower() == str(base_action).strip().lower():
        # For low-impact same-skill behaviors (inspection/backtrack), avoid forcing
        # unnecessary rewrites away from a viable base action.
        if skill_low in {"verify_constraints", "backtrack"}:
            pass
        else:
            score -= 2.0
    if str(action).strip().lower() == str(state.last_action or "").strip().lower() and int(state.consecutive_same_observation) >= 1:
        score -= 3.0
    if action_tag == "navigate":
        score -= 1.0
    if skill_low == "checkout" and len(unmet_constraints) > 0 and action_tag in {"buy", "click"}:
        # Keep checkout focused on near-finish states; otherwise it tends to
        # propose premature "buy now" clicks that are later rejected.
        if int(u_hit) <= 0:
            score -= float(2.0 + min(2.0, 0.5 * float(len(unmet_constraints))))
    return score, u_hit, c_hit, g_hit, goal_bigram_hit, goal_anchor_hit, retrieved_hint_hit


def _propose_skill_slot_action(
    *,
    skill: str,
    instruction: str,
    observation: str,
    valid_actions: list[str],
    state: AgentStepState,
    base_action: str,
    prefer_unmet_constraints: bool = False,
    require_direct_candidates: bool = False,
    goal_bigram_weight: float = 0.0,
    goal_anchor_weight: float = 0.0,
    slot_match_weight: float = 0.0,
    slot_gain_weight: float = 0.0,
    allow_open_search_action: bool = False,
    add_open_search_candidates: bool = False,
    generated_search_bonus: float = 0.0,
    retrieved_experiences: list[Any] | None = None,
    retrieved_hint_weight: float = 0.0,
    retrieved_hint_discount: float = 0.0,
    retrieved_hint_goal_overlap_only: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    candidates = _candidate_actions_for_skill(str(skill), valid_actions)
    used_fallback = False
    if not candidates:
        if bool(require_direct_candidates):
            return None, {"skill": str(skill), "reason": "no_direct_candidates"}
        fallback = [str(x) for x in list(valid_actions) if _action_tag(str(x)) in _ACTION_TAG_SET]
        if not fallback:
            return None, {"skill": str(skill), "reason": "no_candidates"}
        candidates = fallback
        used_fallback = True
    goal_tokens = _text_tokens(instruction)
    goal_bigrams = _text_bigrams(instruction)
    obs_tokens = _text_tokens(observation)
    constraints = _extract_goal_constraints(instruction)
    goal_anchor_tokens = _extract_goal_anchor_tokens(instruction, constraints)
    slot_targets = _extract_goal_slot_targets(instruction, constraints)
    base_slot_match_score = _slot_match_score(slot_targets, str(base_action))
    unmet_constraints = _unmet_constraints(constraints, observation=str(observation), state=state)
    if not bool(prefer_unmet_constraints):
        unmet_constraints = set()
    retrieved_hint_tokens: set[str] = set()
    if float(retrieved_hint_weight) > 0.0 and retrieved_experiences:
        retrieved_hint_tokens = _collect_retrieved_hint_tokens(
            list(retrieved_experiences),
            max_tokens=24,
        )
        if bool(retrieved_hint_goal_overlap_only):
            goal_hint_vocab = set(goal_tokens) | set(constraints) | set(goal_anchor_tokens)
            retrieved_hint_tokens = {t for t in retrieved_hint_tokens if t in goal_hint_vocab}
    generated_candidates = 0
    generated_set: set[str] = set()
    if (
        str(skill).strip().lower() == "search_refine"
        and bool(allow_open_search_action)
        and bool(add_open_search_candidates)
    ):
        open_search = _build_open_search_candidates(
            instruction=str(instruction),
            constraints=constraints,
            unmet_constraints=unmet_constraints,
            goal_anchor_tokens=goal_anchor_tokens,
            base_action=str(base_action),
        )
        for cand in open_search:
            c = str(cand)
            if c and c not in candidates:
                candidates.append(c)
                generated_candidates += 1
                generated_set.add(c)
    base_action_tokens = _text_tokens(str(base_action))
    base_tuple = _score_action_candidate(
        str(base_action),
        goal_tokens=goal_tokens,
        goal_bigrams=goal_bigrams,
        goal_anchor_tokens=goal_anchor_tokens,
        goal_bigram_weight=float(goal_bigram_weight),
        goal_anchor_weight=float(goal_anchor_weight),
        retrieved_hint_tokens=retrieved_hint_tokens,
        retrieved_hint_weight=float(retrieved_hint_weight),
        obs_tokens=obs_tokens,
        constraints=constraints,
        unmet_constraints=unmet_constraints,
        base_action=str(base_action),
        base_action_tokens=base_action_tokens,
        state=state,
        slot_targets=slot_targets,
        base_slot_match_score=int(base_slot_match_score),
        slot_match_weight=float(slot_match_weight),
        slot_gain_weight=float(slot_gain_weight),
        selected_skill=str(skill),
    )
    def _hint_discounted_rank_score(tup: tuple[float, int, int, int, int, int, int]) -> float:
        rank = float(tup[0])
        discount = max(0.0, min(1.0, float(retrieved_hint_discount)))
        if discount <= 0.0 or float(retrieved_hint_weight) <= 0.0:
            return rank
        hint_hit = float(tup[6]) if len(tup) > 6 else 0.0
        rank -= float(discount) * float(retrieved_hint_weight) * float(hint_hit)
        return float(rank)

    base_rank_score = _hint_discounted_rank_score(base_tuple)
    scored: list[tuple[float, tuple[float, int, int, int, int, int, int], str]] = []
    for a in candidates:
        cur = _score_action_candidate(
            str(a),
            goal_tokens=goal_tokens,
            goal_bigrams=goal_bigrams,
            goal_anchor_tokens=goal_anchor_tokens,
            goal_bigram_weight=float(goal_bigram_weight),
            goal_anchor_weight=float(goal_anchor_weight),
            retrieved_hint_tokens=retrieved_hint_tokens,
            retrieved_hint_weight=float(retrieved_hint_weight),
            obs_tokens=obs_tokens,
            constraints=constraints,
            unmet_constraints=unmet_constraints,
            base_action=str(base_action),
            base_action_tokens=base_action_tokens,
            state=state,
            slot_targets=slot_targets,
            base_slot_match_score=int(base_slot_match_score),
            slot_match_weight=float(slot_match_weight),
            slot_gain_weight=float(slot_gain_weight),
            selected_skill=str(skill),
        )
        if str(a) in generated_set and float(generated_search_bonus) != 0.0:
            cur = (
                float(cur[0]) + float(generated_search_bonus),
                int(cur[1]),
                int(cur[2]),
                int(cur[3]),
                int(cur[4]),
                int(cur[5]),
                int(cur[6]),
            )
        rank_score = _hint_discounted_rank_score(cur)
        scored.append((float(rank_score), cur, str(a)))
    if not scored:
        return None, {"skill": str(skill), "reason": "no_scored_candidates"}
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_rank_score, best_tuple, best_action = scored[0]
    top_candidates: list[dict[str, Any]] = []
    for rank_score, tup, act in scored[:3]:
        top_candidates.append(
            {
                "action": str(act),
                "rank_score": float(rank_score),
                "score": float(tup[0]) if len(tup) > 0 else 0.0,
                "u_hit": int(tup[1]) if len(tup) > 1 else 0,
                "c_hit": int(tup[2]) if len(tup) > 2 else 0,
                "g_hit": int(tup[3]) if len(tup) > 3 else 0,
                "goal_bigram_hit": int(tup[4]) if len(tup) > 4 else 0,
                "goal_anchor_hit": int(tup[5]) if len(tup) > 5 else 0,
                "retrieved_hint_hit": int(tup[6]) if len(tup) > 6 else 0,
                "slot_match_score": int(_slot_match_score(slot_targets, str(act))),
            }
        )

    switched_from_base = False
    if str(best_action).strip().lower() == str(base_action).strip().lower() and len(scored) > 1:
        for alt_rank_score, alt_tuple, alt_action in scored[1:]:
            # If top action only repeats base, allow near-tie alternatives that preserve unmet/constraint coverage.
            if (
                int(alt_tuple[1]) >= int(best_tuple[1])
                and int(alt_tuple[2]) >= int(best_tuple[2])
                and int(alt_tuple[0]) >= int(best_tuple[0]) - 1
            ):
                best_rank_score = float(alt_rank_score)
                best_tuple = alt_tuple
                best_action = str(alt_action)
                switched_from_base = True
                break
    return best_action, {
        "skill": str(skill),
        "n_candidates": int(len(candidates)),
        "used_fallback_candidates": bool(used_fallback),
        "generated_open_search_candidates": int(generated_candidates),
        "switched_from_base": bool(switched_from_base),
        "constraints_n": int(len(constraints)),
        "unmet_constraints_n": int(len(unmet_constraints)),
        "goal_anchor_tokens_n": int(len(goal_anchor_tokens)),
        "retrieved_hint_tokens_n": int(len(retrieved_hint_tokens)),
        "goal_bigram_weight": float(goal_bigram_weight),
        "goal_anchor_weight": float(goal_anchor_weight),
        "slot_match_weight": float(slot_match_weight),
        "slot_gain_weight": float(slot_gain_weight),
        "slot_targets_n": int(sum(len(v) for v in slot_targets.values())),
        "base_slot_match_score": int(base_slot_match_score),
        "best_slot_match_score": int(_slot_match_score(slot_targets, str(best_action))),
        "retrieved_hint_weight": float(retrieved_hint_weight),
        "retrieved_hint_discount": max(0.0, min(1.0, float(retrieved_hint_discount))),
        "base_rank_score": float(base_rank_score),
        "best_rank_score": float(best_rank_score),
        "retrieved_hint_goal_overlap_only": bool(retrieved_hint_goal_overlap_only),
        "generated_search_bonus": float(generated_search_bonus),
        "base_score_tuple": list(base_tuple) if base_tuple is not None else [0.0, 0, 0, 0, 0, 0, 0],
        "best_score_tuple": list(best_tuple) if best_tuple is not None else [0.0, 0, 0, 0, 0, 0, 0],
        "top_candidates": top_candidates,
    }


def _likely_no_state_change(action_text: str, state: AgentStepState) -> bool:
    action_low = str(action_text or "").strip().lower()
    last_action_low = str(state.last_action or "").strip().lower()
    if not action_low:
        return True
    if action_low == last_action_low and int(state.consecutive_same_observation) >= 1:
        return True
    if _action_tag(action_low) == "navigate" and int(state.consecutive_same_observation) >= 2:
        return True
    return False


def _check_skill_contract(
    *,
    selected_skill: str,
    instruction: str,
    observation: str,
    state: AgentStepState,
    base_action: str,
    second_action: str,
    step_idx: int,
    max_steps: int,
    min_unmet: int,
    checkout_max_unmet: int,
    search_min_tokens: int,
    search_max_tokens: int,
    option_allow_constraint_gain: bool,
    option_min_constraint_gain: int,
    option_allow_constraint_gain_risk_only: bool,
    option_gain_risk_conf_margin: float,
    option_gain_risk_low_conf_only: bool,
    base_conf: float | None,
    gate_threshold: float,
    option_gain_override_used_count: int,
    option_gain_override_max_uses_per_episode: int,
    option_require_goal_overlap_non_decrease: bool,
    has_error_signal: bool,
) -> tuple[bool, str, dict[str, int]]:
    constraints = _extract_goal_constraints(str(instruction))
    unmet = _unmet_constraints(constraints, observation=str(observation), state=state)
    metrics = _skill_contract_metrics(
        constraints=constraints,
        unmet_constraints=unmet,
        base_action=str(base_action),
        candidate_action=str(second_action),
    )
    metrics["option_gain_override_applied"] = 0
    second_tag = _action_tag(str(second_action))
    skill = str(selected_skill or "").strip().lower()
    remaining_steps = int(max_steps) - int(step_idx) - 1
    min_unmet_use = max(0, int(min_unmet))

    if int(metrics.get("unmet_n", 0)) >= int(min_unmet_use) and second_tag == "search":
        if int(metrics.get("cand_unmet_hit", 0)) < int(metrics.get("base_unmet_hit", 0)):
            return False, "skill_contract_unmet_regress", metrics
        if int(metrics.get("base_unmet_hit", 0)) > 0 and int(metrics.get("cand_unmet_hit", 0)) == 0:
            return False, "skill_contract_drop_unmet", metrics

    if skill == "search_refine" and second_tag == "search":
        q_len = int(len(_text_token_list(str(second_action))))
        if q_len < max(1, int(search_min_tokens)):
            return False, "skill_contract_search_too_short", metrics
        if int(search_max_tokens) > 0 and q_len > int(search_max_tokens):
            return False, "skill_contract_search_too_long", metrics

    if skill == "checkout" and second_tag == "buy":
        if int(metrics.get("unmet_n", 0)) > int(max(0, int(checkout_max_unmet))) and int(remaining_steps) > 0:
            return False, "skill_contract_checkout_unmet", metrics

    if skill == "choose_option" and second_tag == "click_option":
        # Avoid option churn: if we are already in buy step right after an option
        # selection, require the new option to add unmet coverage; otherwise this
        # frequently perturbs a valid pre-buy choice.
        base_tag = _action_tag(str(base_action))
        if int(metrics.get("cand_unmet_hit", 0)) < int(metrics.get("base_unmet_hit", 0)):
            return False, "skill_contract_option_unmet_regress", metrics
        last_tag = _action_tag(str(state.last_action or ""))
        if base_tag == "buy" and last_tag == "click_option" and int(metrics.get("new_unmet_hit", 0)) <= 0:
            if bool(option_require_goal_overlap_non_decrease):
                base_ov = int(_goal_action_overlap(str(instruction), str(base_action)))
                cand_ov = int(_goal_action_overlap(str(instruction), str(second_action)))
                metrics["base_goal_overlap"] = int(base_ov)
                metrics["cand_goal_overlap"] = int(cand_ov)
                if int(cand_ov) < int(base_ov):
                    return False, "skill_contract_option_goal_overlap_regress", metrics
            base_hit = int(metrics.get("base_constraint_hit", 0))
            cand_hit = int(metrics.get("cand_constraint_hit", 0))
            gain = int(cand_hit - base_hit)
            min_gain = max(0, int(option_min_constraint_gain))
            option_gain_risk = bool(state.stuck) or int(state.consecutive_same_observation) >= 1 or bool(has_error_signal)
            low_conf_risk = False
            conf_margin = max(0.0, float(option_gain_risk_conf_margin))
            if conf_margin > 0.0:
                base_conf_ok = isinstance(base_conf, (int, float)) and np.isfinite(float(base_conf))
                if not bool(base_conf_ok):
                    option_gain_risk = True
                    low_conf_risk = True
                else:
                    low_conf_risk = bool(float(base_conf) <= float(gate_threshold) - float(conf_margin))
                    if bool(low_conf_risk):
                        option_gain_risk = True
            if bool(option_gain_risk_low_conf_only) and conf_margin > 0.0:
                option_gain_risk = bool(low_conf_risk)
            allow_gain = bool(option_allow_constraint_gain) and int(gain) >= int(min_gain)
            if bool(option_allow_constraint_gain_risk_only):
                allow_gain = bool(allow_gain) and bool(option_gain_risk)
            max_uses = int(option_gain_override_max_uses_per_episode)
            if bool(allow_gain) and int(max_uses) >= 0 and int(option_gain_override_used_count) >= int(max_uses):
                return False, "skill_contract_option_gain_override_budget_exhausted", metrics
            if bool(allow_gain):
                metrics["option_gain_override_applied"] = 1
            if not bool(allow_gain):
                return False, "skill_contract_option_no_new_unmet_after_option", metrics

    if skill == "backtrack" and second_tag == "navigate":
        if not bool(state.stuck) and int(remaining_steps) > 2:
            return False, "skill_contract_backtrack_not_stuck", metrics

    return True, "", metrics


def _experience_action_tags(item: Any) -> set[str]:
    tags: set[str] = set()
    exp = getattr(item, "experience", None)
    if exp is None:
        return tags
    meta = getattr(exp, "meta", None)
    if isinstance(meta, dict):
        t = str(meta.get("action_tag") or "").strip().lower()
        if t:
            tags.add(t)
    schema = getattr(exp, "schema", None)
    if isinstance(schema, dict):
        vals = schema.get("tags")
        if isinstance(vals, list):
            for x in vals:
                t = str(x or "").strip().lower()
                if t in _ACTION_TAG_SET:
                    tags.add(t)
    return tags


def _retrieved_action_tags(exps: list[Any]) -> set[str]:
    out: set[str] = set()
    for item in list(exps):
        out.update(_experience_action_tags(item))
    return out


def _normalize_ref_id(ref: str) -> str:
    s = str(ref or "").strip()
    if not s:
        return s
    if "#" in s:
        return str(s.split("#", 1)[0]).strip()
    return s


def _load_memory_trust_map(path: str | None) -> dict[str, float]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        if "items" in obj and isinstance(obj.get("items"), list):
            for it in list(obj.get("items") or []):
                if not isinstance(it, dict):
                    continue
                ref = _normalize_ref_id(str(it.get("id") or it.get("ref") or ""))
                if not ref:
                    continue
                val = it.get("trust")
                if isinstance(val, (int, float)):
                    out[ref] = float(val)
            return out
        for k, v in obj.items():
            if isinstance(v, (int, float)):
                ref = _normalize_ref_id(str(k))
                if ref:
                    out[ref] = float(v)
            elif isinstance(v, dict):
                ref = _normalize_ref_id(str(k))
                trust = v.get("trust")
                if ref and isinstance(trust, (int, float)):
                    out[ref] = float(trust)
        return out
    if isinstance(obj, list):
        for it in obj:
            if not isinstance(it, dict):
                continue
            ref = _normalize_ref_id(str(it.get("id") or it.get("ref") or ""))
            val = it.get("trust")
            if ref and isinstance(val, (int, float)):
                out[ref] = float(val)
    return out


def _experience_trust(item: Any, trust_map: dict[str, float]) -> float:
    if not trust_map:
        return 0.0
    ref = _normalize_ref_id(str(getattr(item, "ref", "") or ""))
    if not ref:
        return 0.0
    return float(trust_map.get(ref, 0.0))


def _rerank_by_memory_trust(
    exps: list[Any],
    *,
    trust_map: dict[str, float],
    alpha: float,
    min_trust: float,
    block_neg: bool = False,
    neg_threshold: float = -0.2,
    neg_penalty: float = 0.0,
) -> list[Any]:
    items = list(exps)
    if not items:
        return items
    use_alpha = float(alpha)
    use_min = float(min_trust)
    use_block_neg = bool(block_neg)
    use_neg_threshold = float(neg_threshold)
    use_neg_penalty = max(0.0, float(neg_penalty))
    if (not trust_map) and (use_min <= -1e8) and (not use_block_neg) and (use_neg_penalty <= 0.0):
        return items

    eligible: list[tuple[int, Any, float]] = []
    for i, item in enumerate(items):
        trust = _experience_trust(item, trust_map)
        if trust < use_min:
            continue
        eligible.append((i, item, trust))
    if not eligible:
        return items

    scored: list[tuple[float, int, Any]] = []
    blocked: list[tuple[int, Any, float]] = []
    for i, item, trust in eligible:
        if use_block_neg and trust <= use_neg_threshold:
            blocked.append((i, item, trust))
            continue
        base_rank = 1.0 / float(i + 1)
        score = float(base_rank + (use_alpha * trust))
        if use_neg_penalty > 0.0 and trust <= use_neg_threshold:
            score -= use_neg_penalty
        scored.append((score, i, item))

    # Keep retrieval non-empty: if all eligible items were blocked, fall back
    # to the same eligible set (still trust-ranked) instead of returning nothing.
    if not scored:
        for i, item, trust in blocked:
            base_rank = 1.0 / float(i + 1)
            score = float(base_rank + (use_alpha * trust))
            if use_neg_penalty > 0.0 and trust <= use_neg_threshold:
                score -= use_neg_penalty
            scored.append((score, i, item))

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return [x[2] for x in scored]


def _rerank_by_actionability(
    exps: list[Any],
    *,
    instruction: str,
    observation: str,
    state: AgentStepState,
    base_action_matched: str,
    top_k: int,
) -> list[Any]:
    items = list(exps)
    if not items:
        return items

    goal_tokens = _text_tokens(str(instruction))
    constraints = _extract_goal_constraints(str(instruction))
    unmet_constraints = _unmet_constraints(constraints, observation=str(observation), state=state)
    base_tag = _action_tag(str(base_action_matched))

    scored: list[tuple[float, int, Any]] = []
    for i, item in enumerate(items):
        hint_tokens = _collect_retrieved_hint_tokens([item], max_tokens=24)
        goal_hit = int(len(goal_tokens & hint_tokens))
        constraint_hit = int(len(constraints & hint_tokens))
        unmet_hit = int(len(unmet_constraints & hint_tokens))

        tags = _experience_action_tags(item)
        tag_match = 1 if (base_tag and base_tag in tags) else 0

        skill_match = 0
        skill = _experience_skill(item)
        if skill:
            allow = _allowed_action_tags_for_skill(str(skill))
            if base_tag in allow:
                skill_match = 1

        # Generic step-level actionability score:
        # prioritize unmet/constraint coverage and executable tag/skill compatibility,
        # while keeping a weak rank prior from first-pass retrieval.
        score = (
            (1.0 / float(i + 1))
            + (0.15 * float(goal_hit))
            + (0.55 * float(constraint_hit))
            + (0.90 * float(unmet_hit))
            + (0.50 * float(tag_match))
            + (0.35 * float(skill_match))
        )
        if not hint_tokens:
            score -= 0.25
        if tags and base_tag and base_tag not in tags:
            score -= 0.15

        scored.append((float(score), int(i), item))

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    keep = max(1, int(top_k))
    return [x[2] for x in scored[:keep]]


def _filter_exemplar_by_action_tag(
    exps: list[Any],
    *,
    mode: str,
    valid_actions: list[str],
    base_action_raw: str,
) -> list[Any]:
    mode_low = str(mode or "off").strip().lower()
    if mode_low == "off":
        return list(exps)
    allowed: set[str] = set()
    if mode_low == "valid_actions":
        allowed = {_action_tag(x) for x in list(valid_actions)}
    elif mode_low == "base_action":
        base_matched, _ = _match_action(str(base_action_raw or ""), list(valid_actions))
        allowed = {_action_tag(base_matched)}
    else:
        return list(exps)
    if not allowed:
        return list(exps)

    out: list[Any] = []
    for item in exps:
        tags = _experience_action_tags(item)
        if not tags:
            continue
        if tags & allowed:
            out.append(item)
    return out


def _bank_top_k(policy_cfg: AgentMemoryPolicyConfig, bank_name: str, *, bank_size: int = 0) -> int:
    return int(effective_bank_top_k(policy_cfg, str(bank_name), bank_size=int(bank_size)))


def _build_query_text(
    *,
    instruction: str,
    step_idx: int,
    current_observation: str | None,
    last_action: str | None,
    last_observation: str | None,
    valid_actions: list[str] | None,
    invalid_actions: int,
    stuck: bool,
) -> str:
    cur_obs_tokens = _text_token_list(str(current_observation or ""))
    cur_obs = " ".join(cur_obs_tokens[:64]) if cur_obs_tokens else "none"
    last_obs_tokens = _text_token_list(str(last_observation or ""))
    last_obs = " ".join(last_obs_tokens[:40]) if last_obs_tokens else "none"
    action_tags = sorted({_action_tag(str(a)) for a in list(valid_actions or []) if str(a).strip()})
    action_tags_txt = ",".join(action_tags) if action_tags else "none"
    return (
        "task_type: webshop\n"
        f"goal: {str(instruction)}\n"
        f"step: {int(step_idx)}\n"
        f"current_observation: {cur_obs}\n"
        f"last_action: {str(last_action or 'none')}\n"
        f"last_observation: {last_obs}\n"
        f"available_action_tags: {action_tags_txt}\n"
        f"invalid_actions: {int(invalid_actions)}\n"
        f"stuck: {bool(stuck)}"
    )


def _run_episode(
    loaded,
    *,
    env,
    goal_idx: int,
    max_steps: int,
    max_new_tokens: int,
    policy_cfg: AgentMemoryPolicyConfig,
    banks: dict[str, BankIndex],
    use_policy: bool,
    score_success_threshold: float,
    log_traces: bool,
    memory_trust_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    obs, info = env.reset(int(goal_idx))
    instruction = str((info or {}).get("goal") or "")
    history: list[dict[str, str]] = []
    invalid_actions = 0
    llm_calls = 0
    routed = 0
    accepted_second = 0
    last_route_step = -10**9
    bank_routes = {"rule": 0, "exemplar": 0, "error": 0}
    used_memory_refs: list[str] = []
    used_memory_ids: list[str] = []
    option_gain_override_used = 0
    done = False
    final_score = float((info or {}).get("score", 0.0))
    traces: list[dict[str, Any]] = []

    for step_idx in range(int(max_steps)):
        valid_actions = list((info or {}).get("valid") or [])
        if not valid_actions:
            valid_actions = ["finish"]

        base = _run_one_step(
            loaded,
            instruction=str(instruction),
            observation=str(obs),
            valid_actions=valid_actions,
            history=history,
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        llm_calls += 1
        chosen = dict(base)
        event = trace_event("base_step", step_idx=int(step_idx), base_conf=base.get("conf"))
        if log_traces:
            event.update(
                {
                    "observation": str(obs)[:600],
                    "valid_actions": [str(x) for x in valid_actions[:40]],
                }
            )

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
            or ("cannot" in obs_low)
            or ("no results" in obs_low)
        )
        stuck_signal = (
            int(invalid_actions) > 0
            or same_obs_run >= 2
            or bool(has_error_signal)
        )
        state = AgentStepState(
            question=str(instruction),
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
                low_conf_risk = bool(base_conf_cur is None or float(base_conf_cur) <= float(risk_conf_gate))
                # For route-risk gating, use explicit no-progress/error signals instead of broad state.stuck.
                route_no_progress = bool(int(same_obs_run) >= 2)
                risk_trigger = bool(route_no_progress) or bool(has_error_signal) or bool(low_conf_risk)
                event.update(
                    {
                        "route_risk_gate_enabled": True,
                        "route_risk_no_progress": bool(route_no_progress),
                        "route_risk_has_error": bool(has_error_signal),
                        "route_risk_low_conf": bool(low_conf_risk),
                        "route_risk_trigger": bool(risk_trigger),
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
                can_route = False
                event.update({"routing_skipped": "budget"})
            if can_route and int(policy_cfg.route_cooldown_steps) > 0 and int(step_idx - last_route_step) <= int(
                policy_cfg.route_cooldown_steps
            ):
                can_route = False
                event.update({"routing_skipped": "cooldown"})
            if can_route:
                base_action_matched_pre, _ = _match_action(
                    str(base.get("action_text") or ""),
                    valid_actions,
                    allow_open_search=bool(policy_cfg.allow_open_search_action),
                )
                query_text = _build_query_text(
                    instruction=str(instruction),
                    step_idx=int(step_idx),
                    current_observation=str(obs),
                    last_action=state.last_action,
                    last_observation=state.last_observation,
                    valid_actions=valid_actions,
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
                    prefer_rule_on_first_step=bool(policy_cfg.prefer_rule_on_first_step),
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
                selected_bank = str(bank_name) if bank_name else ""
                ordered_banks: list[str] = []
                if selected_bank:
                    ordered_banks.append(selected_bank)
                # Fallback: if selected bank yields empty retrieval, try the next best bank.
                others = [str(x) for x in banks.keys() if str(x) != selected_bank]
                if str(policy_cfg.bank_selector_mode).lower() != "legacy":
                    others = sorted(others, key=lambda x: float(bank_scores.get(str(x), 0.0)), reverse=True)
                for name in others:
                    if name not in ordered_banks:
                        ordered_banks.append(name)
                explore_alt_enabled = bool(policy_cfg.route_explore_alt_bank_on_stuck)
                explore_alt_applied = False
                explore_alt_bank = ""
                if bool(explore_alt_enabled) and len(ordered_banks) > 1:
                    conf_margin = max(0.0, float(policy_cfg.route_explore_alt_bank_conf_margin))
                    low_conf_ok = True
                    if conf_margin > 0.0:
                        low_conf_ok = False
                        base_conf_now = base.get("conf")
                        try:
                            if base_conf_now is None or not np.isfinite(float(base_conf_now)):
                                low_conf_ok = True
                            else:
                                low_conf_gate = float(policy_cfg.gate_threshold) - float(conf_margin)
                                low_conf_ok = bool(float(base_conf_now) <= float(low_conf_gate))
                        except Exception:
                            low_conf_ok = True
                    explore_risk = bool(state.stuck) or bool(has_error_signal) or (
                        int(state.consecutive_same_observation) >= 2
                    )
                    if bool(explore_risk) and bool(low_conf_ok):
                        target = str(policy_cfg.route_explore_alt_bank_target or "auto").strip().lower()
                        if target in {"rule", "exemplar", "error"} and target in ordered_banks and target != ordered_banks[0]:
                            explore_alt_bank = str(target)
                        elif len(ordered_banks) > 1:
                            explore_alt_bank = str(ordered_banks[1])
                        if str(explore_alt_bank):
                            ordered_banks = [str(explore_alt_bank)] + [x for x in ordered_banks if str(x) != str(explore_alt_bank)]
                            explore_alt_applied = True
                event.update(
                    {
                        "route_explore_alt_enabled": bool(explore_alt_enabled),
                        "route_explore_alt_applied": bool(explore_alt_applied),
                        "route_explore_alt_bank": str(explore_alt_bank),
                        "route_explore_alt_target": str(policy_cfg.route_explore_alt_bank_target),
                    }
                )

                exps: list[Any] = []
                mem_block = ""
                top_k_use = _bank_top_k(
                    policy_cfg,
                    selected_bank,
                    bank_size=int(bank_sizes.get(str(selected_bank), 0)),
                )
                bank_fallback_from = ""
                bank_probe_stats: list[dict[str, Any]] = []
                for cand_bank_name in ordered_banks:
                    cand_bank = banks.get(str(cand_bank_name))
                    cand_top_k = _bank_top_k(
                        policy_cfg,
                        str(cand_bank_name),
                        bank_size=int(bank_sizes.get(str(cand_bank_name), 0)),
                    )
                    cand_retrieval_k = int(cand_top_k)
                    if str(cand_bank_name).lower() == "exemplar":
                        cand_retrieval_k = max(int(cand_top_k), max(6, 2 * int(cand_top_k)))
                    trust_candidate_mult = max(1, int(policy_cfg.memory_trust_candidate_multiplier))
                    if trust_candidate_mult > 1 and (memory_trust_map or {}):
                        cand_retrieval_k = max(cand_retrieval_k, trust_candidate_mult * int(cand_top_k))
                    schema_mode_use = str(policy_cfg.schema_filter_mode)
                    if str(cand_bank_name).lower() == "rule" and bool(policy_cfg.rule_schema_filter_on_risk):
                        conf_margin = max(0.0, float(policy_cfg.rule_schema_filter_risk_conf_margin))
                        low_conf_rule = True
                        base_conf_now = base.get("conf")
                        try:
                            if base_conf_now is None or not np.isfinite(float(base_conf_now)):
                                low_conf_rule = True
                            else:
                                low_conf_gate = float(policy_cfg.gate_threshold) - float(conf_margin)
                                low_conf_rule = bool(float(base_conf_now) <= float(low_conf_gate))
                        except Exception:
                            low_conf_rule = True
                        rule_risk = (
                            bool(state.stuck)
                            or bool(has_error_signal)
                            or (int(state.consecutive_same_observation) >= 2)
                            or bool(low_conf_rule)
                        )
                        if bool(rule_risk):
                            schema_mode_use = "off"
                    cand_exps = retrieve_bank_experiences(
                        cand_bank,
                        query_text=query_text,
                        question_text=str(instruction),
                        rule_query_mode=str(policy_cfg.rule_query_mode),
                        top_k=int(cand_retrieval_k),
                        schema_filter_mode=str(schema_mode_use),
                        schema_filter_min_token_len=int(policy_cfg.schema_filter_min_token_len),
                    )
                    n_retrieved = int(len(cand_exps))
                    n_after_tag = int(n_retrieved)
                    if str(cand_bank_name).lower() == "exemplar":
                        cand_exps = _filter_exemplar_by_action_tag(
                            cand_exps,
                            mode=str(policy_cfg.exemplar_action_tag_mode),
                            valid_actions=valid_actions,
                            base_action_raw=str(base.get("action_text") or ""),
                        )
                        n_after_tag = int(len(cand_exps))
                    cand_exps = _rerank_by_memory_trust(
                        cand_exps,
                        trust_map=(memory_trust_map or {}),
                        alpha=float(policy_cfg.memory_trust_alpha),
                        min_trust=float(policy_cfg.memory_trust_min),
                        block_neg=bool(policy_cfg.memory_trust_block_neg),
                        neg_threshold=float(policy_cfg.memory_trust_neg_threshold),
                        neg_penalty=float(policy_cfg.memory_trust_neg_penalty),
                    )
                    n_after_trust = int(len(cand_exps))
                    if str(cand_bank_name).lower() == "exemplar":
                        cand_exps = _rerank_by_actionability(
                            cand_exps,
                            instruction=str(instruction),
                            observation=str(obs),
                            state=state,
                            base_action_matched=str(base_action_matched_pre),
                            top_k=int(cand_top_k),
                        )
                    else:
                        cand_exps = list(cand_exps[: int(max(1, int(cand_top_k)))])
                    n_final = int(len(cand_exps))
                    bank_probe_stats.append(
                        {
                            "bank": str(cand_bank_name),
                            "retrieval_k": int(cand_retrieval_k),
                            "top_k": int(cand_top_k),
                            "retrieved_n": int(n_retrieved),
                            "after_tag_n": int(n_after_tag),
                            "after_trust_n": int(n_after_trust),
                            "final_n": int(n_final),
                            "schema_mode_used": str(schema_mode_use),
                        }
                    )
                    cand_mem_block = format_agent_memory_block(cand_exps, max_items=int(cand_top_k))
                    if cand_mem_block.strip():
                        bank_fallback_from = selected_bank if selected_bank and selected_bank != str(cand_bank_name) else ""
                        bank_name = str(cand_bank_name)
                        bank = cand_bank
                        top_k_use = int(cand_top_k)
                        exps = list(cand_exps)
                        mem_block = str(cand_mem_block)
                        break
                if mem_block.strip():
                    routed += 1
                    last_route_step = int(step_idx)
                    if bank_name in bank_routes:
                        bank_routes[str(bank_name)] += 1
                    base_action_matched, _ = _match_action(
                        str(base.get("action_text") or ""),
                        valid_actions,
                        allow_open_search=bool(policy_cfg.allow_open_search_action),
                    )
                    retrieved_tags = _retrieved_action_tags(exps)
                    reject_reasons: list[str] = []
                    skill_slot_mode = str(policy_cfg.skill_slot_mode or "off").strip().lower()
                    selected_skill = ""
                    skill_slot_action: str | None = None
                    skill_slot_info: dict[str, Any] = {}

                    if skill_slot_mode != "off":
                        hint_weight_use = float(policy_cfg.skill_slot_retrieved_hint_weight)
                        hint_discount_use = max(0.0, min(1.0, float(policy_cfg.skill_slot_retrieved_hint_discount)))
                        if int(step_idx) < int(policy_cfg.skill_slot_retrieved_hint_min_step):
                            hint_weight_use = 0.0
                        if bool(policy_cfg.skill_slot_retrieved_hint_risk_only) and not (
                            bool(state.stuck) or bool(has_error_signal)
                        ):
                            hint_weight_use = 0.0
                        if float(hint_weight_use) <= 0.0:
                            hint_discount_use = 0.0
                        elif bool(policy_cfg.skill_slot_retrieved_hint_discount_risk_only):
                            discount_risk = bool(state.stuck) or bool(has_error_signal) or (
                                int(state.consecutive_same_observation) >= 1
                            )
                            conf_margin = max(
                                0.0,
                                float(policy_cfg.skill_slot_retrieved_hint_discount_risk_conf_margin),
                            )
                            if conf_margin > 0.0:
                                base_conf_val = base.get("conf")
                                try:
                                    if base_conf_val is not None and np.isfinite(float(base_conf_val)):
                                        risk_conf_gate = float(policy_cfg.gate_threshold) - float(conf_margin)
                                        if float(base_conf_val) <= float(risk_conf_gate):
                                            discount_risk = True
                                except Exception:
                                    pass
                            if not bool(discount_risk):
                                hint_discount_use = 0.0
                        ranked_skills = _rank_skills_from_experiences(
                            exps,
                            base_action_matched=str(base_action_matched),
                            valid_actions=valid_actions,
                            state=state,
                            instruction=str(instruction),
                            observation=str(obs),
                            mode=str(policy_cfg.skill_selector_mode),
                            utility_scale=float(policy_cfg.skill_selector_utility_scale),
                            utility_hint_weight=float(policy_cfg.skill_selector_utility_hint_weight),
                            generic_skill_penalty=float(policy_cfg.skill_slot_generic_skill_penalty),
                        )
                        if ranked_skills:
                            selected_skill = str(ranked_skills[0][0])
                        multi_topn = max(1, int(policy_cfg.skill_slot_multi_skill_topn))
                        if multi_topn <= 1:
                            skill_slot_action, skill_slot_info = _propose_skill_slot_action(
                                skill=str(selected_skill),
                                instruction=str(instruction),
                                observation=str(obs),
                                valid_actions=valid_actions,
                                state=state,
                                base_action=str(base_action_matched),
                                prefer_unmet_constraints=bool(
                                    policy_cfg.skill_slot_prefer_unmet_constraints
                                    or policy_cfg.accept_require_skill_contract
                                ),
                                require_direct_candidates=bool(policy_cfg.skill_slot_require_direct_candidates),
                                goal_bigram_weight=float(policy_cfg.skill_slot_goal_bigram_weight),
                                goal_anchor_weight=float(policy_cfg.skill_slot_goal_anchor_weight),
                                slot_match_weight=float(policy_cfg.skill_slot_slot_match_weight),
                                slot_gain_weight=float(policy_cfg.skill_slot_slot_gain_weight),
                                allow_open_search_action=bool(policy_cfg.allow_open_search_action),
                                add_open_search_candidates=bool(policy_cfg.skill_slot_add_open_search_candidates),
                                generated_search_bonus=float(policy_cfg.skill_slot_generated_search_bonus),
                                retrieved_experiences=exps,
                                retrieved_hint_weight=float(hint_weight_use),
                                retrieved_hint_discount=float(hint_discount_use),
                                retrieved_hint_goal_overlap_only=bool(
                                    policy_cfg.skill_slot_retrieved_hint_goal_overlap_only
                                ),
                            )
                        else:
                            candidate_skill_infos: list[tuple[tuple[float, ...], float, float, int, str, str, dict[str, Any]]] = []
                            for rank_i, (cand_skill, skill_score, retrieved_score) in enumerate(
                                list(ranked_skills)[: int(multi_topn)]
                            ):
                                cand_action, cand_info = _propose_skill_slot_action(
                                    skill=str(cand_skill),
                                    instruction=str(instruction),
                                    observation=str(obs),
                                    valid_actions=valid_actions,
                                    state=state,
                                    base_action=str(base_action_matched),
                                    prefer_unmet_constraints=bool(
                                        policy_cfg.skill_slot_prefer_unmet_constraints
                                        or policy_cfg.accept_require_skill_contract
                                    ),
                                    require_direct_candidates=bool(policy_cfg.skill_slot_require_direct_candidates),
                                    goal_bigram_weight=float(policy_cfg.skill_slot_goal_bigram_weight),
                                    goal_anchor_weight=float(policy_cfg.skill_slot_goal_anchor_weight),
                                    slot_match_weight=float(policy_cfg.skill_slot_slot_match_weight),
                                    slot_gain_weight=float(policy_cfg.skill_slot_slot_gain_weight),
                                    allow_open_search_action=bool(policy_cfg.allow_open_search_action),
                                    add_open_search_candidates=bool(policy_cfg.skill_slot_add_open_search_candidates),
                                    generated_search_bonus=float(policy_cfg.skill_slot_generated_search_bonus),
                                    retrieved_experiences=exps,
                                    retrieved_hint_weight=float(hint_weight_use),
                                    retrieved_hint_discount=float(hint_discount_use),
                                    retrieved_hint_goal_overlap_only=bool(
                                        policy_cfg.skill_slot_retrieved_hint_goal_overlap_only
                                    ),
                                )
                                if not cand_action:
                                    continue
                                raw_tuple = list((cand_info or {}).get("best_score_tuple") or [])
                                while len(raw_tuple) < 7:
                                    raw_tuple.append(0.0)
                                cand_tuple = tuple(float(x) for x in raw_tuple[:7])
                                candidate_skill_infos.append(
                                    (
                                        cand_tuple,
                                        float(skill_score),
                                        float(retrieved_score),
                                        -int(rank_i),
                                        str(cand_skill),
                                        str(cand_action),
                                        dict(cand_info or {}),
                                    )
                                )
                            if candidate_skill_infos:
                                generic_filtered_n = 0
                                if bool(policy_cfg.skill_slot_avoid_generic_in_multiskill):
                                    non_generic = [
                                        x for x in candidate_skill_infos if not _is_generic_skill(str(x[4]))
                                    ]
                                    if non_generic:
                                        generic_filtered_n = int(len(candidate_skill_infos) - len(non_generic))
                                        candidate_skill_infos = non_generic
                                candidate_skill_infos.sort(
                                    key=lambda x: (
                                        x[0][0],
                                        x[0][1],
                                        x[0][2],
                                        x[0][3],
                                        x[1],
                                        x[2],
                                        x[3],
                                    ),
                                    reverse=True,
                                )
                                best = candidate_skill_infos[0]
                                top_skill = str(ranked_skills[0][0]) if ranked_skills else ""
                                top_skill_entry = None
                                for entry in candidate_skill_infos:
                                    if str(entry[4]) == str(top_skill):
                                        top_skill_entry = entry
                                        break
                                margin_use = max(0.0, float(policy_cfg.skill_slot_multi_skill_margin))
                                margin_blocked_switch = False
                                if (
                                    top_skill_entry is not None
                                    and str(best[4]) != str(top_skill)
                                    and float(margin_use) > 0.0
                                ):
                                    top_score = float(top_skill_entry[0][0]) if top_skill_entry and top_skill_entry[0] else 0.0
                                    best_score = float(best[0][0]) if best and best[0] else 0.0
                                    if best_score < top_score + float(margin_use):
                                        best = top_skill_entry
                                        margin_blocked_switch = True
                                selected_skill = str(best[4])
                                skill_slot_action = str(best[5])
                                skill_slot_info = dict(best[6] or {})
                                alternatives = []
                                for entry in candidate_skill_infos[: int(multi_topn)]:
                                    alternatives.append(
                                        {
                                            "skill": str(entry[4]),
                                            "action": str(entry[5]),
                                            "candidate_score_tuple": list(entry[0]),
                                            "skill_score": float(entry[1]),
                                            "retrieved_score": float(entry[2]),
                                        }
                                    )
                                skill_slot_info.update(
                                    {
                                        "multi_skill_topn": int(multi_topn),
                                        "multi_skill_candidates_n": int(len(candidate_skill_infos)),
                                        "multi_skill_generic_filtered_n": int(generic_filtered_n),
                                        "multi_skill_selected_rank": int((-int(best[3])) + 1),
                                        "multi_skill_margin": float(margin_use),
                                        "multi_skill_margin_blocked_switch": bool(margin_blocked_switch),
                                        "multi_skill_alternatives": alternatives,
                                    }
                                )
                            elif ranked_skills:
                                # fall back to top-1 selection if multi-skill proposals all fail
                                selected_skill = str(ranked_skills[0][0])
                                skill_slot_action, skill_slot_info = _propose_skill_slot_action(
                                    skill=str(selected_skill),
                                    instruction=str(instruction),
                                    observation=str(obs),
                                    valid_actions=valid_actions,
                                    state=state,
                                    base_action=str(base_action_matched),
                                    prefer_unmet_constraints=bool(
                                        policy_cfg.skill_slot_prefer_unmet_constraints
                                        or policy_cfg.accept_require_skill_contract
                                    ),
                                    require_direct_candidates=bool(policy_cfg.skill_slot_require_direct_candidates),
                                    goal_bigram_weight=float(policy_cfg.skill_slot_goal_bigram_weight),
                                    goal_anchor_weight=float(policy_cfg.skill_slot_goal_anchor_weight),
                                    slot_match_weight=float(policy_cfg.skill_slot_slot_match_weight),
                                    slot_gain_weight=float(policy_cfg.skill_slot_slot_gain_weight),
                                    allow_open_search_action=bool(policy_cfg.allow_open_search_action),
                                    add_open_search_candidates=bool(policy_cfg.skill_slot_add_open_search_candidates),
                                    generated_search_bonus=float(policy_cfg.skill_slot_generated_search_bonus),
                                    retrieved_experiences=exps,
                                    retrieved_hint_weight=float(hint_weight_use),
                                    retrieved_hint_discount=float(hint_discount_use),
                                    retrieved_hint_goal_overlap_only=bool(
                                        policy_cfg.skill_slot_retrieved_hint_goal_overlap_only
                                    ),
                                )

                    second_source = "llm_second_pass"
                    if skill_slot_mode == "replace_second" and skill_slot_action:
                        skill_slot_matched, _ = _match_action(
                            str(skill_slot_action),
                            valid_actions,
                            allow_open_search=bool(policy_cfg.allow_open_search_action),
                        )
                        fallback_on_unchanged = bool(policy_cfg.skill_slot_fallback_llm_when_unchanged) and (
                            str(skill_slot_matched).strip().lower() == str(base_action_matched).strip().lower()
                        )
                        if fallback_on_unchanged:
                            second_source = "llm_second_pass_fallback_same_action"
                            second = _run_one_step(
                                loaded,
                                instruction=str(instruction),
                                observation=str(obs),
                                valid_actions=valid_actions,
                                history=history,
                                memory_block=mem_block,
                                max_new_tokens=int(max_new_tokens),
                            )
                            llm_calls += 1
                        else:
                            second_source = "skill_slot"
                            second = {
                                "raw_text": "",
                                "action_text": str(skill_slot_action),
                                # deterministic proposal: use base conf so old acceptance margin still applies.
                                "conf": base.get("conf"),
                                "logprobs_n": 0,
                            }
                    else:
                        second = _run_one_step(
                            loaded,
                            instruction=str(instruction),
                            observation=str(obs),
                            valid_actions=valid_actions,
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
                    if second_source == "skill_slot":
                        accepted = True
                    else:
                        accepted = accept_second_pass(
                            base_conf=base.get("conf"),
                            second_conf=second.get("conf"),
                            margin=float(accept_margin_use),
                        )
                    second_action_matched, _ = _match_action(
                        str(second.get("action_text") or ""),
                        valid_actions,
                        allow_open_search=bool(policy_cfg.allow_open_search_action),
                    )
                    skill_contract_metrics: dict[str, int] = {}
                    hint_override_used = False
                    hint_override_detail: dict[str, int] = {}
                    tie_explore_used = False
                    inspect_tie_explore_used = False
                    inspect_tie_explore_detail: dict[str, float | int] = {}
                    slot_guard_detail: dict[str, int] = {}
                    skill_slot_score_gain_detail: dict[str, float] = {}
                    skill_slot_score_gain_value = 0.0
                    skill_slot_intrinsic_gain_value = 0.0
                    allow_inspect_tie_explore = False
                    risk_relax_gain_guards = False
                    risk_relax_gain_guard_detail: dict[str, int] = {}
                    gain_guard_bypass_used = False
                    if str(second_source) == "skill_slot":
                        if bool(policy_cfg.accept_relax_gain_guards_on_risk):
                            risk_relax_gain_guards = bool(state.stuck) or bool(has_error_signal) or (
                                int(state.consecutive_same_observation) >= 2
                            )
                            risk_relax_gain_guard_detail = {
                                "enabled": 1,
                                "state_stuck": int(bool(state.stuck)),
                                "has_error_signal": int(bool(has_error_signal)),
                                "same_obs_run": int(state.consecutive_same_observation),
                                "active": int(bool(risk_relax_gain_guards)),
                            }
                        else:
                            risk_relax_gain_guard_detail = {"enabled": 0, "active": 0}
                        best_tuple = list((skill_slot_info or {}).get("best_score_tuple") or [])
                        base_tuple = list((skill_slot_info or {}).get("base_score_tuple") or [])
                        best_score = float(best_tuple[0]) if best_tuple else 0.0
                        base_score = float(base_tuple[0]) if base_tuple else 0.0
                        gain = float(best_score - base_score)
                        best_hint_hit = int(best_tuple[6]) if len(best_tuple) > 6 else 0
                        base_hint_hit = int(base_tuple[6]) if len(base_tuple) > 6 else 0
                        hint_weight = float((skill_slot_info or {}).get("retrieved_hint_weight") or 0.0)
                        best_intrinsic_score = float(best_score - (hint_weight * float(best_hint_hit)))
                        base_intrinsic_score = float(base_score - (hint_weight * float(base_hint_hit)))
                        intrinsic_gain = float(best_intrinsic_score - base_intrinsic_score)
                        skill_slot_score_gain_value = float(gain)
                        skill_slot_intrinsic_gain_value = float(intrinsic_gain)
                        base_min_gain = max(0.0, float(policy_cfg.accept_min_skill_slot_score_gain))
                        min_gain = effective_accept_gain_threshold(
                            policy_cfg,
                            base_threshold=float(base_min_gain),
                            state=state,
                            base_conf=base.get("conf"),
                            has_error_signal=bool(has_error_signal),
                        )
                        base_min_intrinsic_gain = max(0.0, float(policy_cfg.accept_min_skill_slot_intrinsic_gain))
                        min_intrinsic_gain = effective_accept_gain_threshold(
                            policy_cfg,
                            base_threshold=float(base_min_intrinsic_gain),
                            state=state,
                            base_conf=base.get("conf"),
                            has_error_signal=bool(has_error_signal),
                        )
                        skill_slot_score_gain_detail = {
                            "best_score": float(best_score),
                            "base_score": float(base_score),
                            "score_gain": float(gain),
                            "retrieved_hint_weight": float(hint_weight),
                            "best_retrieved_hint_hit": int(best_hint_hit),
                            "base_retrieved_hint_hit": int(base_hint_hit),
                            "best_intrinsic_score": float(best_intrinsic_score),
                            "base_intrinsic_score": float(base_intrinsic_score),
                            "intrinsic_gain": float(intrinsic_gain),
                            "min_required_gain_base": float(base_min_gain),
                            "min_required_gain_effective": float(min_gain),
                            "min_required_intrinsic_gain_base": float(base_min_intrinsic_gain),
                            "min_required_intrinsic_gain_effective": float(min_intrinsic_gain),
                        }
                        skill_slot_info.update(
                            {
                                "best_score": float(best_score),
                                "base_score": float(base_score),
                                "score_gain": float(gain),
                                "best_intrinsic_score": float(best_intrinsic_score),
                                "base_intrinsic_score": float(base_intrinsic_score),
                                "intrinsic_gain": float(intrinsic_gain),
                            }
                        )
                        allow_inspect_tie_explore = _allow_inspect_tie_explore(
                            base_action=str(base_action_matched),
                            second_action=str(second_action_matched),
                            score_gain=float(gain),
                            skill_slot_info=skill_slot_info,
                            max_slot_targets=int(policy_cfg.accept_inspect_tie_explore_slot_target_max),
                        )
                        inspect_tie_explore_used = bool(allow_inspect_tie_explore)
                        inspect_tie_explore_detail = {
                            "enabled_slot_target_max": int(policy_cfg.accept_inspect_tie_explore_slot_target_max),
                            "slot_targets_n": int((skill_slot_info or {}).get("slot_targets_n") or 0),
                            "score_gain": float(gain),
                            "allowed": bool(allow_inspect_tie_explore),
                        }
                        if (
                            bool(accepted)
                            and float(min_gain) > 0.0
                            and str(second_action_matched).strip().lower()
                            != str(base_action_matched).strip().lower()
                            and float(gain) < float(min_gain)
                            and (not bool(allow_inspect_tie_explore))
                        ):
                            if bool(risk_relax_gain_guards):
                                gain_guard_bypass_used = True
                            else:
                                accepted = False
                                reject_reasons.append("skill_slot_score_gain_guard")
                        if (
                            bool(accepted)
                            and bool(policy_cfg.accept_require_intrinsic_gain_non_decrease)
                            and str(second_action_matched).strip().lower()
                            != str(base_action_matched).strip().lower()
                            and float(skill_slot_intrinsic_gain_value) < float(min_intrinsic_gain)
                            and (not bool(allow_inspect_tie_explore))
                        ):
                            if bool(risk_relax_gain_guards):
                                gain_guard_bypass_used = True
                            else:
                                accepted = False
                                reject_reasons.append("skill_slot_intrinsic_gain_guard")
                    if bool(accepted) and str(second_source) == "skill_slot":
                        base_skill = _skill_from_tag(_action_tag(str(base_action_matched)))
                        second_skill = _skill_from_tag(_action_tag(str(second_action_matched)))
                        same_skill_switch = (
                            str(second_action_matched).strip().lower()
                            != str(base_action_matched).strip().lower()
                            and str(base_skill) == str(second_skill)
                        )
                        base_min_same_skill_gain = max(0.0, float(policy_cfg.accept_min_same_skill_score_gain))
                        min_same_skill_gain = effective_accept_gain_threshold(
                            policy_cfg,
                            base_threshold=float(base_min_same_skill_gain),
                            state=state,
                            base_conf=base.get("conf"),
                            has_error_signal=bool(has_error_signal),
                        )
                        skill_slot_score_gain_detail.update(
                            {
                                "same_skill_min_required_gain_base": float(base_min_same_skill_gain),
                                "same_skill_min_required_gain_effective": float(min_same_skill_gain),
                            }
                        )
                        if bool(same_skill_switch) and float(min_same_skill_gain) > 0.0:
                            if (
                                float(skill_slot_score_gain_value) < float(min_same_skill_gain)
                                and (not bool(allow_inspect_tie_explore))
                            ):
                                if bool(risk_relax_gain_guards):
                                    gain_guard_bypass_used = True
                                else:
                                    accepted = False
                                    reject_reasons.append("same_skill_score_gain_guard")
                    if bool(accepted) and bool(policy_cfg.accept_require_retrieved_action_tag):
                        second_tag = _action_tag(second_action_matched)
                        if str(second_source) == "skill_slot":
                            allow = _allowed_action_tags_for_skill(str(selected_skill))
                            used_fallback = bool((skill_slot_info or {}).get("used_fallback_candidates"))
                            if (not used_fallback) and allow and second_tag not in allow:
                                accepted = False
                                reject_reasons.append("skill_action_tag_mismatch")
                        elif str(bank_name).lower() == "exemplar" and retrieved_tags:
                            if second_tag not in retrieved_tags:
                                accepted = False
                                reject_reasons.append("retrieved_action_tag_mismatch")
                    if bool(accepted) and bool(policy_cfg.accept_require_action_change):
                        if str(second_action_matched).strip().lower() == str(base_action_matched).strip().lower():
                            accepted = False
                            reject_reasons.append("no_action_change")
                    if bool(accepted):
                        base_tag = _action_tag(str(base_action_matched))
                        second_tag = _action_tag(str(second_action_matched))
                        if base_tag == "buy" and second_tag != "buy":
                            remaining_steps = int(max_steps) - int(step_idx) - 1
                            constraints = _extract_goal_constraints(str(instruction))
                            base_cm = _constraint_match_count(constraints, str(base_action_matched)) if constraints else 0
                            second_cm = _constraint_match_count(constraints, str(second_action_matched)) if constraints else 0
                            if remaining_steps <= 0:
                                accepted = False
                                reject_reasons.append("buy_downgrade_guard_last_step")
                            elif int(second_cm) <= int(base_cm):
                                accepted = False
                                reject_reasons.append("buy_downgrade_guard_no_progress")
                    min_goal_overlap = int(policy_cfg.accept_min_goal_token_overlap)
                    if bool(accepted) and min_goal_overlap > 0:
                        base_ov = _goal_action_overlap(str(instruction), str(base_action_matched))
                        second_ov = _goal_action_overlap(str(instruction), str(second_action_matched))
                        if second_ov < min_goal_overlap or second_ov < base_ov:
                            accepted = False
                            reject_reasons.append("goal_overlap_guard")
                    if bool(accepted) and bool(policy_cfg.accept_require_state_change):
                        if _likely_no_state_change(second_action_matched, state):
                            accepted = False
                            reject_reasons.append("state_change_guard")
                    if bool(accepted) and bool(policy_cfg.accept_require_constraint_progress):
                        constraints = _extract_goal_constraints(str(instruction))
                        if constraints:
                            base_cm = _constraint_match_count(constraints, str(base_action_matched))
                            second_cm = _constraint_match_count(constraints, str(second_action_matched))
                            base_ov = _goal_action_overlap(str(instruction), str(base_action_matched))
                            second_ov = _goal_action_overlap(str(instruction), str(second_action_matched))
                            second_tag = _action_tag(str(second_action_matched))
                            if second_tag in {"search", "click_item", "click_option", "buy"}:
                                if int(second_cm) < max(int(base_cm), 1):
                                    allow_hint_override = False
                                    if (
                                        bool(policy_cfg.accept_allow_click_item_hint_override)
                                        and str(second_source) == "skill_slot"
                                        and str(second_tag) == "click_item"
                                    ):
                                        allow_risk_gate = True
                                        if bool(policy_cfg.accept_click_item_hint_risk_only):
                                            allow_risk_gate = False
                                            if bool(state.stuck) or bool(has_error_signal):
                                                allow_risk_gate = True
                                            conf_gain_margin = max(
                                                0.0,
                                                float(policy_cfg.accept_click_item_hint_risk_conf_gain_margin),
                                            )
                                            if conf_gain_margin > 0.0:
                                                base_conf_cur = base.get("conf")
                                                second_conf_cur = second.get("conf")
                                                if base_conf_cur is None or second_conf_cur is None:
                                                    allow_risk_gate = True
                                                elif float(second_conf_cur) < float(base_conf_cur) + float(conf_gain_margin):
                                                    allow_risk_gate = True
                                        if not bool(allow_risk_gate):
                                            hint_override_detail = {"risk_gate_blocked": 1}
                                            allow_hint_override = False
                                        else:
                                            hint_tokens = _collect_retrieved_hint_tokens(exps, max_tokens=24)
                                            if hint_tokens:
                                                base_hint = int(len(_text_tokens(str(base_action_matched)) & hint_tokens))
                                                second_hint = int(len(_text_tokens(str(second_action_matched)) & hint_tokens))
                                                hint_gain = int(second_hint - base_hint)
                                                hint_override_detail = {
                                                    "base_hint_hit": int(base_hint),
                                                    "second_hint_hit": int(second_hint),
                                                    "hint_gain": int(hint_gain),
                                                }
                                                if (
                                                    int(hint_gain) >= int(policy_cfg.accept_click_item_hint_min_gain)
                                                    and int(second_ov) + int(policy_cfg.accept_click_item_hint_goal_overlap_slack) >= int(base_ov)
                                                ):
                                                    allow_hint_override = True
                                    if bool(allow_hint_override):
                                        hint_override_used = True
                                    else:
                                        accepted = False
                                        reject_reasons.append("constraint_progress_guard")
                                elif (
                                    str(second_action_matched).strip().lower()
                                    != str(base_action_matched).strip().lower()
                                    and int(second_cm) == int(base_cm)
                                    and int(second_ov) <= int(base_ov)
                                ):
                                    allow_tie_explore = (
                                        bool(policy_cfg.accept_allow_tie_explore_on_stuck)
                                        and (
                                            bool(state.stuck)
                                            or int(state.consecutive_same_observation) >= 1
                                            or bool(has_error_signal)
                                        )
                                    )
                                    if bool(allow_tie_explore):
                                        tie_explore_used = True
                                    else:
                                        accepted = False
                                        reject_reasons.append("constraint_progress_tie_no_goal_gain")
                    if bool(accepted) and bool(policy_cfg.accept_require_inspect_risk):
                        second_tag = _action_tag(str(second_action_matched))
                        if (
                            str(second_action_matched).strip().lower()
                            != str(base_action_matched).strip().lower()
                            and second_tag == "inspect"
                        ):
                            base_ov = _goal_action_overlap(str(instruction), str(base_action_matched))
                            second_ov = _goal_action_overlap(str(instruction), str(second_action_matched))
                            has_risk = bool(state.stuck) or bool(has_error_signal) or int(state.consecutive_same_observation) >= 1
                            if (not has_risk) and int(second_ov) <= int(base_ov):
                                accepted = False
                                reject_reasons.append("inspect_non_risk_switch")
                    if bool(accepted) and bool(policy_cfg.accept_reject_option_constraint_conflict):
                        conflict_reason = _option_constraint_conflict_reason(
                            str(instruction),
                            str(second_action_matched),
                        )
                        if conflict_reason:
                            accepted = False
                            reject_reasons.append(str(conflict_reason))
                    if bool(accepted):
                        base_tag = _action_tag(str(base_action_matched))
                        second_tag = _action_tag(str(second_action_matched))
                        if (
                            bool(policy_cfg.accept_require_click_item_bigram_non_decrease)
                            and
                            str(second_action_matched).strip().lower() != str(base_action_matched).strip().lower()
                            and base_tag == second_tag
                            and second_tag == "click_item"
                        ):
                            apply_bigram_guard = True
                            if bool(policy_cfg.accept_click_item_bigram_risk_only):
                                constraints = _extract_goal_constraints(str(instruction))
                                base_cm = _constraint_match_count(constraints, str(base_action_matched)) if constraints else 0
                                second_cm = _constraint_match_count(constraints, str(second_action_matched)) if constraints else 0
                                risk_trigger = False
                                if bool(state.stuck) or bool(has_error_signal):
                                    risk_trigger = True
                                if int(second_cm) <= int(base_cm):
                                    risk_trigger = True
                                conf_gain_margin = max(
                                    0.0,
                                    float(policy_cfg.accept_click_item_bigram_risk_conf_gain_margin),
                                )
                                if conf_gain_margin > 0.0:
                                    base_conf_cur = base.get("conf")
                                    second_conf_cur = second.get("conf")
                                    if base_conf_cur is None or second_conf_cur is None:
                                        risk_trigger = True
                                    elif float(second_conf_cur) < float(base_conf_cur) + float(conf_gain_margin):
                                        risk_trigger = True
                                apply_bigram_guard = bool(risk_trigger)

                            if bool(apply_bigram_guard):
                                base_bg = _goal_action_bigram_overlap(str(instruction), str(base_action_matched))
                                second_bg = _goal_action_bigram_overlap(str(instruction), str(second_action_matched))
                                if int(second_bg) < int(base_bg):
                                    accepted = False
                                    reject_reasons.append("click_item_bigram_guard")
                    if bool(accepted):
                        base_tag = _action_tag(str(base_action_matched))
                        second_tag = _action_tag(str(second_action_matched))
                        if (
                            str(second_action_matched).strip().lower() != str(base_action_matched).strip().lower()
                            and base_tag == second_tag
                            and second_tag in {"search", "click_item"}
                        ):
                            constraints = _extract_goal_constraints(str(instruction))
                            base_q = _action_quality_score(
                                goal_text=str(instruction),
                                constraints=constraints,
                                action_text=str(base_action_matched),
                            )
                            second_q = _action_quality_score(
                                goal_text=str(instruction),
                                constraints=constraints,
                                action_text=str(second_action_matched),
                            )
                            margin = (
                                float(policy_cfg.accept_search_quality_margin)
                                if second_tag == "search"
                                else float(policy_cfg.accept_click_item_quality_margin)
                            )
                            if float(second_q) < float(base_q) + float(margin):
                                accepted = False
                                reject_reasons.append("monotonic_quality_guard")
                    if bool(accepted) and bool(policy_cfg.accept_require_slot_match_non_decrease):
                        base_tag = _action_tag(str(base_action_matched))
                        second_tag = _action_tag(str(second_action_matched))
                        if (
                            str(second_action_matched).strip().lower()
                            != str(base_action_matched).strip().lower()
                            and second_tag in {"search", "click_item", "click_option", "buy"}
                            and base_tag == second_tag
                        ):
                            constraints = _extract_goal_constraints(str(instruction))
                            slot_targets = _extract_goal_slot_targets(str(instruction), constraints)
                            base_slot = int(_slot_match_score(slot_targets, str(base_action_matched)))
                            second_slot = int(_slot_match_score(slot_targets, str(second_action_matched)))
                            slack = max(0, int(policy_cfg.accept_slot_match_non_decrease_slack))
                            slot_guard_detail = {
                                "base_slot_match_score": int(base_slot),
                                "second_slot_match_score": int(second_slot),
                                "slot_guard_slack": int(slack),
                            }
                            if int(second_slot) + int(slack) < int(base_slot):
                                accepted = False
                                reject_reasons.append("slot_match_guard")
                    if (
                        bool(accepted)
                        and bool(policy_cfg.accept_require_skill_contract)
                        and str(second_source) == "skill_slot"
                        and (bool(state.stuck) or int(step_idx) >= 2)
                    ):
                        contract_ok, contract_reason, skill_contract_metrics = _check_skill_contract(
                            selected_skill=str(selected_skill),
                            instruction=str(instruction),
                            observation=str(obs),
                            state=state,
                            base_action=str(base_action_matched),
                            second_action=str(second_action_matched),
                            step_idx=int(step_idx),
                            max_steps=int(max_steps),
                            min_unmet=int(policy_cfg.skill_contract_min_unmet),
                            checkout_max_unmet=int(policy_cfg.skill_contract_checkout_max_unmet),
                            search_min_tokens=int(policy_cfg.skill_contract_search_min_tokens),
                            search_max_tokens=int(policy_cfg.skill_contract_search_max_tokens),
                            option_allow_constraint_gain=bool(
                                policy_cfg.skill_contract_option_allow_constraint_gain
                            ),
                            option_min_constraint_gain=int(policy_cfg.skill_contract_option_min_constraint_gain),
                            option_allow_constraint_gain_risk_only=bool(
                                policy_cfg.skill_contract_option_allow_constraint_gain_risk_only
                            ),
                            option_gain_risk_conf_margin=float(
                                policy_cfg.skill_contract_option_gain_risk_conf_margin
                            ),
                            option_gain_risk_low_conf_only=bool(
                                policy_cfg.skill_contract_option_gain_risk_low_conf_only
                            ),
                            base_conf=base.get("conf"),
                            gate_threshold=float(policy_cfg.gate_threshold),
                            option_gain_override_used_count=int(option_gain_override_used),
                            option_gain_override_max_uses_per_episode=int(
                                policy_cfg.skill_contract_option_gain_override_max_uses_per_episode
                            ),
                            option_require_goal_overlap_non_decrease=bool(
                                policy_cfg.skill_contract_option_require_goal_overlap_non_decrease
                            ),
                            has_error_signal=bool(has_error_signal),
                        )
                        if not bool(contract_ok):
                            accepted = False
                            reject_reasons.append(str(contract_reason))
                        elif int((skill_contract_metrics or {}).get("option_gain_override_applied", 0)) > 0:
                            option_gain_override_used += 1
                    if accepted:
                        chosen = dict(second)
                        accepted_second += 1
                        for item in exps:
                            ref = str(item.ref)
                            used_memory_refs.append(ref)
                            if "#" not in ref:
                                used_memory_ids.append(ref)
                    retrieved_trust_vals = [float(_experience_trust(x, memory_trust_map or {})) for x in exps]
                    retrieved_trust_neg_n = int(
                        sum(1 for t in retrieved_trust_vals if float(t) <= float(policy_cfg.memory_trust_neg_threshold))
                    )
                    event.update(
                        {
                            "routed": True,
                            "bank": bank_name,
                            "retrieved_n": int(len(exps)),
                            "retrieved_memory_refs": [str(item.ref) for item in exps],
                            "retrieved_memory_ids": sorted(
                                {str(item.ref) for item in exps if "#" not in str(item.ref)}
                            ),
                            "retrieved_action_tags": sorted(list(retrieved_tags)),
                            "second_conf": second.get("conf"),
                            "accept_margin_used": float(accept_margin_use),
                            "accepted_second": bool(accepted),
                            "second_source": str(second_source),
                            "skill_slot_mode": str(skill_slot_mode),
                            "selected_skill": str(selected_skill),
                            "skill_slot_action": (str(skill_slot_action) if skill_slot_action else ""),
                            "skill_slot_info": skill_slot_info,
                            "base_action_raw": str(base.get("action_text") or ""),
                            "second_action_raw": str(second.get("action_text") or ""),
                            "base_action_matched": str(base_action_matched),
                            "second_action_matched": str(second_action_matched),
                            "skill_contract_metrics": skill_contract_metrics,
                            "skill_slot_score_gain_detail": skill_slot_score_gain_detail,
                            "risk_relax_gain_guard_detail": risk_relax_gain_guard_detail,
                            "gain_guard_bypass_used": bool(gain_guard_bypass_used),
                            "slot_guard_detail": slot_guard_detail,
                            "hint_override_used": bool(hint_override_used),
                            "hint_override_detail": hint_override_detail,
                            "tie_explore_used": bool(tie_explore_used),
                            "inspect_tie_explore_used": bool(inspect_tie_explore_used),
                            "inspect_tie_explore_detail": inspect_tie_explore_detail,
                            "accept_reject_reasons": list(reject_reasons),
                            "bank_fallback_from": str(bank_fallback_from),
                            "bank_probe_stats": list(bank_probe_stats),
                            "retrieved_trust_mean": (
                                float(np.mean(retrieved_trust_vals)) if retrieved_trust_vals else 0.0
                            ),
                            "retrieved_trust_min": (
                                float(min(retrieved_trust_vals)) if retrieved_trust_vals else 0.0
                            ),
                            "retrieved_trust_max": (
                                float(max(retrieved_trust_vals)) if retrieved_trust_vals else 0.0
                            ),
                            "retrieved_trust_neg_n": int(retrieved_trust_neg_n),
                        }
                    )
                else:
                    event.update(
                        {
                            "routed": False,
                            "bank": bank_name,
                            "retrieved_n": 0,
                            "bank_fallback_from": str(selected_bank if selected_bank and selected_bank != str(bank_name) else ""),
                            "bank_probe_stats": list(bank_probe_stats),
                        }
                    )

        action_raw = str(chosen.get("action_text") or "")
        action, exact = _match_action(
            action_raw,
            valid_actions,
            allow_open_search=bool(policy_cfg.allow_open_search_action),
        )
        if not exact:
            invalid_actions += 1
        obs, reward, done, info = env.step(action)
        final_score = float((info or {}).get("score", final_score))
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

    ok = bool(float(final_score) >= float(score_success_threshold))
    return {
        "instruction": str(instruction),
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
    env,
    split: str,
    goal_idxs_all: list[int],
    fit_size: int,
    fit_seed: int,
    gate_percentile: float,
    max_new_tokens: int,
) -> float:
    fit_goal_idxs = _sample_goal_indices(goal_idxs_all, size=int(fit_size), seed=int(fit_seed))
    confs: list[float] = []
    for idx in tqdm(fit_goal_idxs, desc="fit-threshold", leave=False):
        obs, info = env.reset(int(idx))
        instruction = str((info or {}).get("goal") or "")
        valid_actions = list((info or {}).get("valid") or [])
        if not valid_actions:
            valid_actions = ["finish"]
        step = _run_one_step(
            loaded,
            instruction=str(instruction),
            observation=str(obs),
            valid_actions=valid_actions,
            history=[],
            memory_block="",
            max_new_tokens=int(max_new_tokens),
        )
        c = step.get("conf")
        if isinstance(c, (int, float)) and np.isfinite(float(c)):
            confs.append(float(c))
    q = max(0.0, min(1.0, float(gate_percentile) / 100.0))
    thr = confidence_quantile(confs, q)
    return float(thr) if thr is not None else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--webshop_root", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "eval", "test"])
    parser.add_argument(
        "--num_products",
        type=int,
        default=1000,
        help="number of products for WebShop subset; set <=0 to use all products/split-defined goals",
    )
    parser.add_argument("--human_goals", type=int, default=1)
    parser.add_argument(
        "--goal_indices",
        type=str,
        default="",
        help="Optional comma-separated explicit goal indices to evaluate (overrides eval_size sampling).",
    )
    parser.add_argument("--eval_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fit_size", type=int, default=10)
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
    parser.add_argument("--accept_gain_mode", type=str, default="fixed", choices=["fixed", "risk"])
    parser.add_argument("--accept_gain_risk_weight", type=float, default=0.0)
    parser.add_argument("--accept_gain_min", type=float, default=0.0)
    parser.add_argument("--accept_gain_max", type=float, default=1e9)
    parser.add_argument("--max_steps", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("--score_success_threshold", type=float, default=10.0)
    parser.add_argument("--retrieval_top_k", type=int, default=3)
    parser.add_argument(
        "--retrieval_top_k_mode",
        type=str,
        default="fixed",
        choices=["fixed", "bank_size"],
        help="fixed: static top-k; bank_size: scale top-k upward with memory bank size.",
    )
    parser.add_argument(
        "--retrieval_top_k_ref_size",
        type=int,
        default=128,
        help="Reference bank size for bank_size top-k scaling.",
    )
    parser.add_argument(
        "--retrieval_top_k_size_alpha",
        type=float,
        default=0.5,
        help="Scaling exponent for bank_size top-k mode.",
    )
    parser.add_argument(
        "--retrieval_top_k_max",
        type=int,
        default=-1,
        help="Optional hard cap for effective top-k (>0 enables cap).",
    )
    parser.add_argument(
        "--retrieval_top_k_min",
        type=int,
        default=1,
        help="Minimum effective top-k after scaling.",
    )
    parser.add_argument("--rule_top_k", type=int, default=-1)
    parser.add_argument("--exemplar_top_k", type=int, default=-1)
    parser.add_argument("--error_top_k", type=int, default=-1)
    parser.add_argument("--schema_filter_mode", type=str, default="loose", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--bank_selector_mode", type=str, default="legacy", choices=["legacy", "score_prior"])
    parser.add_argument(
        "--prefer_rule_on_first_step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether bank routing should force rule bank at the first routed step.",
    )
    parser.add_argument("--exemplar_stuck_only", action="store_true", default=False)
    parser.add_argument(
        "--exemplar_action_tag_mode",
        type=str,
        default="off",
        choices=["off", "base_action", "valid_actions"],
    )
    parser.add_argument("--accept_require_retrieved_action_tag", action="store_true", default=False)
    parser.add_argument("--accept_require_action_change", action="store_true", default=False)
    parser.add_argument("--accept_require_state_change", action="store_true", default=False)
    parser.add_argument("--accept_min_goal_token_overlap", type=int, default=0)
    parser.add_argument("--accept_require_constraint_progress", action="store_true", default=False)
    parser.add_argument(
        "--accept_require_inspect_risk",
        action="store_true",
        default=False,
        help="Require stuck/error risk for changed inspect actions (description/features/reviews).",
    )
    parser.add_argument(
        "--accept_reject_option_constraint_conflict",
        action="store_true",
        default=False,
        help="Reject click_option replacements that conflict with goal color/size constraints.",
    )
    parser.add_argument(
        "--accept_allow_click_item_hint_override",
        action="store_true",
        default=False,
        help=(
            "Allow skill-slot click_item replacement to bypass constraint-progress reject "
            "when retrieved hint overlap gains enough and goal overlap does not drop."
        ),
    )
    parser.add_argument(
        "--accept_click_item_hint_min_gain",
        type=int,
        default=1,
        help="Minimum retrieved-hint overlap gain required for click_item override.",
    )
    parser.add_argument(
        "--accept_click_item_hint_goal_overlap_slack",
        type=int,
        default=0,
        help=(
            "Allow click_item hint override when second goal-overlap is within this slack "
            "of base overlap (second_overlap + slack >= base_overlap)."
        ),
    )
    parser.add_argument(
        "--accept_click_item_hint_risk_only",
        action="store_true",
        default=False,
        help=(
            "Apply click-item hint override only on high-risk replacements "
            "(stuck/error state, or low confidence gain)."
        ),
    )
    parser.add_argument(
        "--accept_click_item_hint_risk_conf_gain_margin",
        type=float,
        default=0.0,
        help=(
            "Optional risk trigger for hint override: if second-pass confidence gain is below this margin, "
            "treat replacement as high-risk."
        ),
    )
    parser.add_argument(
        "--accept_allow_tie_explore_on_stuck",
        action="store_true",
        default=False,
        help=(
            "When constraint progress ties and goal overlap does not improve, allow changed second action "
            "if the agent is in a stuck/error state."
        ),
    )
    parser.add_argument("--accept_require_click_item_bigram_non_decrease", action="store_true", default=False)
    parser.add_argument(
        "--accept_click_item_bigram_risk_only",
        action="store_true",
        default=False,
        help=(
            "Apply click-item bigram non-decrease guard only on high-risk replacements "
            "(stuck/error state, or no constraint-hit improvement)."
        ),
    )
    parser.add_argument(
        "--accept_click_item_bigram_risk_conf_gain_margin",
        type=float,
        default=0.0,
        help=(
            "Optional risk trigger: if second-pass confidence gain is below this margin, "
            "treat click-item replacement as high-risk for bigram guard."
        ),
    )
    parser.add_argument(
        "--accept_search_quality_margin",
        type=float,
        default=0.40,
        help="Required quality gain margin for search action replacements.",
    )
    parser.add_argument(
        "--accept_click_item_quality_margin",
        type=float,
        default=0.20,
        help="Required quality gain margin for click_item action replacements.",
    )
    parser.add_argument(
        "--accept_min_skill_slot_score_gain",
        type=float,
        default=0.0,
        help=(
            "Minimum candidate-utility score gain (best - base) required to accept "
            "a skill-slot replacement; applies when second_source=skill_slot."
        ),
    )
    parser.add_argument(
        "--accept_min_same_skill_score_gain",
        type=float,
        default=0.0,
        help=(
            "Minimum score gain required when skill-slot replacement changes action "
            "but stays in the same inferred skill family."
        ),
    )
    parser.add_argument(
        "--accept_require_intrinsic_gain_non_decrease",
        action="store_true",
        default=False,
        help=(
            "When enabled, require non-negative intrinsic gain for skill-slot replacements, "
            "where intrinsic score removes retrieved-hint bonus from candidate utility."
        ),
    )
    parser.add_argument(
        "--accept_min_skill_slot_intrinsic_gain",
        type=float,
        default=0.0,
        help=(
            "Minimum intrinsic gain required for skill-slot replacements "
            "(intrinsic_gain = gain after removing retrieved-hint bonus)."
        ),
    )
    parser.add_argument(
        "--accept_inspect_tie_explore_slot_target_max",
        type=int,
        default=0,
        help=(
            "Allow zero-gain inspect->inspect same-skill replacements to bypass score-gain guards "
            "when goal slot-target count is <= this value (0 disables)."
        ),
    )
    parser.add_argument(
        "--accept_relax_gain_guards_on_risk",
        action="store_true",
        default=False,
        help=(
            "Allow risk-state exceptions for skill-slot gain guards "
            "(stuck/error/repeated-observation steps only)."
        ),
    )
    parser.add_argument(
        "--accept_require_slot_match_non_decrease",
        action="store_true",
        default=False,
        help=(
            "Require non-decreasing goal slot-match score for same-tag action replacements "
            "(search/click_item/click_option/buy)."
        ),
    )
    parser.add_argument(
        "--accept_slot_match_non_decrease_slack",
        type=int,
        default=0,
        help="Allowed drop in slot-match score before slot guard rejects a replacement.",
    )
    parser.add_argument("--accept_require_skill_contract", action="store_true", default=False)
    parser.add_argument("--skill_contract_min_unmet", type=int, default=1)
    parser.add_argument("--skill_contract_checkout_max_unmet", type=int, default=1)
    parser.add_argument("--skill_contract_search_min_tokens", type=int, default=2)
    parser.add_argument("--skill_contract_search_max_tokens", type=int, default=14)
    parser.add_argument(
        "--skill_contract_option_allow_constraint_gain",
        action="store_true",
        default=False,
        help=(
            "In buy-after-option choose_option steps, allow replacement when unmet-hit gain is zero "
            "if candidate constraint-hit gain reaches --skill_contract_option_min_constraint_gain."
        ),
    )
    parser.add_argument(
        "--skill_contract_option_min_constraint_gain",
        type=int,
        default=1,
        help="Minimum constraint-hit gain used by --skill_contract_option_allow_constraint_gain.",
    )
    parser.add_argument(
        "--skill_contract_option_allow_constraint_gain_risk_only",
        action="store_true",
        default=False,
        help=(
            "Apply option constraint-gain override only in risk states "
            "(stuck, repeated observation, or tool-error signal)."
        ),
    )
    parser.add_argument(
        "--skill_contract_option_gain_risk_conf_margin",
        type=float,
        default=0.0,
        help=(
            "Optional low-confidence risk trigger for option constraint-gain override: "
            "risk holds when base_conf <= gate_threshold - this margin."
        ),
    )
    parser.add_argument(
        "--skill_contract_option_gain_risk_low_conf_only",
        action="store_true",
        default=False,
        help=(
            "When risk-only and conf-margin are enabled, use low-confidence signal as the only "
            "risk trigger for option constraint-gain override (ignore stuck/error risk)."
        ),
    )
    parser.add_argument(
        "--skill_contract_option_gain_override_max_uses_per_episode",
        type=int,
        default=-1,
        help=(
            "Optional per-episode budget for choose_option constraint-gain overrides "
            "(-1 means no budget limit)."
        ),
    )
    parser.add_argument(
        "--skill_contract_option_require_goal_overlap_non_decrease",
        action="store_true",
        default=False,
        help=(
            "For buy-after-option choose_option overrides, require candidate goal-action overlap "
            "to be non-decreasing before allowing constraint-gain override."
        ),
    )
    parser.add_argument("--memory_trust_json", type=str, default=None)
    parser.add_argument("--memory_trust_alpha", type=float, default=0.0)
    parser.add_argument("--memory_trust_min", type=float, default=-1e9)
    parser.add_argument(
        "--memory_trust_block_neg",
        action="store_true",
        default=False,
        help="When enabled, block trust-negative memories during rerank if alternatives exist.",
    )
    parser.add_argument(
        "--memory_trust_neg_threshold",
        type=float,
        default=-0.2,
        help="Trust score threshold used for negative-memory blocking/penalty.",
    )
    parser.add_argument(
        "--memory_trust_neg_penalty",
        type=float,
        default=0.0,
        help="Subtract this penalty from retrieval rank score for trust-negative memories.",
    )
    parser.add_argument(
        "--memory_trust_candidate_multiplier",
        type=int,
        default=1,
        help=(
            "Retrieve this multiple of bank top-k before trust rerank "
            "(>=1; useful with trust-blocking to expose alternatives)."
        ),
    )
    parser.add_argument(
        "--skill_slot_mode",
        type=str,
        default="off",
        choices=["off", "replace_second"],
        help="off: current two-pass LLM; replace_second: use retrieved skill+slot policy to propose second action.",
    )
    parser.add_argument(
        "--skill_selector_mode",
        type=str,
        default="heuristic",
        choices=["heuristic", "candidate_utility"],
        help=(
            "heuristic: retrieval-prior + state heuristics; "
            "candidate_utility: add current-step executable-candidate utility into skill selection."
        ),
    )
    parser.add_argument(
        "--skill_selector_utility_scale",
        type=float,
        default=0.0,
        help="Additive scale for candidate-utility bonus in skill selection (0 disables utility bonus).",
    )
    parser.add_argument(
        "--skill_selector_utility_hint_weight",
        type=float,
        default=0.0,
        help="Hint-overlap weight used by candidate-utility skill selector scoring.",
    )
    parser.add_argument(
        "--skill_slot_require_direct_candidates",
        action="store_true",
        default=False,
        help=(
            "Only allow skill-slot proposals when the selected skill has direct executable candidates in valid_actions; "
            "otherwise skip slot action and use LLM second-pass."
        ),
    )
    parser.add_argument(
        "--skill_slot_fallback_llm_when_unchanged",
        action="store_true",
        default=False,
        help=(
            "When replace_second is enabled, call LLM second-pass if skill-slot proposal does not change "
            "the matched action (prevents no-op routed steps)."
        ),
    )
    parser.add_argument(
        "--skill_slot_goal_bigram_weight",
        type=float,
        default=0.0,
        help="Extra weight for goal-action bigram overlap in skill-slot candidate scoring.",
    )
    parser.add_argument(
        "--skill_slot_goal_anchor_weight",
        type=float,
        default=0.0,
        help="Extra weight for anchor-token overlap in skill-slot candidate scoring.",
    )
    parser.add_argument(
        "--skill_slot_slot_match_weight",
        type=float,
        default=0.0,
        help="Extra weight for goal slot-target match score in skill-slot candidate scoring.",
    )
    parser.add_argument(
        "--skill_slot_slot_gain_weight",
        type=float,
        default=0.0,
        help="Extra weight for positive slot-match gain over base action in skill-slot candidate scoring.",
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_weight",
        type=float,
        default=0.0,
        help="Extra weight for overlap between candidate action and retrieved memory slot hints.",
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_discount",
        type=float,
        default=0.0,
        help=(
            "Discount factor [0,1] applied to retrieved-hint bonus when ranking skill-slot candidates "
            "(0 keeps current ranking; 1 uses fully hint-discounted ranking)."
        ),
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_discount_risk_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply retrieved-hint ranking discount only on risky steps "
            "(stuck/error/repeated-observation, or low confidence by risk-conf margin)."
        ),
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_discount_risk_conf_margin",
        type=float,
        default=0.0,
        help=(
            "Optional low-confidence risk trigger for hint-discount risk-only mode: "
            "risk holds when base_conf <= gate_threshold - this margin."
        ),
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_min_step",
        type=int,
        default=0,
        help="Apply retrieved-hint weight only from this step index onward.",
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_goal_overlap_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only keep retrieved hint tokens that overlap goal/constraint anchor vocabulary before scoring.",
    )
    parser.add_argument(
        "--skill_slot_retrieved_hint_risk_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply retrieved-hint score bonus only on stuck/error steps.",
    )
    parser.add_argument(
        "--skill_slot_prefer_unmet_constraints",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Prefer candidates that hit currently unmet goal constraints during skill-slot ranking, "
            "independent of skill-contract acceptance."
        ),
    )
    parser.add_argument(
        "--skill_slot_multi_skill_topn",
        type=int,
        default=1,
        help=(
            "When >1, evaluate top-N ranked skills and choose the best executable slot action "
            "by candidate utility before acceptance guards."
        ),
    )
    parser.add_argument(
        "--skill_slot_multi_skill_margin",
        type=float,
        default=0.0,
        help=(
            "When multi-skill is enabled, only switch away from top-1 skill if the best alternate "
            "candidate score exceeds top-1 candidate score by at least this margin."
        ),
    )
    parser.add_argument(
        "--skill_slot_generic_skill_penalty",
        type=float,
        default=0.0,
        help=(
            "Penalty applied to generic fallback skills (e.g., action) during skill ranking. "
            "Use >0 to prefer specific skills when both are viable."
        ),
    )
    parser.add_argument(
        "--skill_slot_avoid_generic_in_multiskill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When multi-skill is enabled, drop generic fallback skills if at least one specific-skill "
            "candidate is available."
        ),
    )
    parser.add_argument(
        "--skill_slot_add_open_search_candidates",
        action="store_true",
        default=False,
        help="Allow skill-slot search_refine to synthesize extra free-form search[...] candidates from goal constraints.",
    )
    parser.add_argument(
        "--skill_slot_generated_search_bonus",
        type=float,
        default=0.0,
        help="Optional additive score bonus for synthesized open-search candidates in skill-slot ranking.",
    )
    parser.add_argument(
        "--allow_open_search_action",
        action="store_true",
        default=False,
        help="Permit free-form search[...] actions even if not explicitly listed in valid_actions.",
    )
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
            "(stuck/error, or base confidence below threshold minus risk margin)."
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
        "--route_explore_alt_bank_on_stuck",
        action="store_true",
        default=False,
        help=(
            "If enabled, on stuck/error/low-confidence routing steps, try an alternative bank first "
            "instead of always probing the selector's top bank."
        ),
    )
    parser.add_argument(
        "--route_explore_alt_bank_target",
        type=str,
        default="auto",
        choices=["auto", "rule", "exemplar", "error"],
        help=(
            "Preferred alternative bank when route_explore_alt_bank_on_stuck is enabled. "
            "'auto' means use the next candidate in ordered bank list."
        ),
    )
    parser.add_argument(
        "--route_explore_alt_bank_conf_margin",
        type=float,
        default=0.0,
        help=(
            "Optional low-confidence margin for alternative-bank exploration: apply only when "
            "base_conf <= gate_threshold - route_explore_alt_bank_conf_margin."
        ),
    )
    parser.add_argument(
        "--rule_query_mode",
        type=str,
        default="question",
        choices=["question", "state"],
        help=(
            "Applicability query source for rule-bank filtering/retrieval. "
            "'question' uses the task instruction text; 'state' uses current step query/context."
        ),
    )
    parser.add_argument(
        "--rule_schema_filter_on_risk",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If enabled, override rule-bank schema filter mode to 'off' on risky steps "
            "(stuck/error/repeated observation or low confidence by risk-conf margin)."
        ),
    )
    parser.add_argument(
        "--rule_schema_filter_risk_conf_margin",
        type=float,
        default=0.0,
        help=(
            "Low-confidence margin for rule_schema_filter_on_risk; risk holds when "
            "base_conf <= gate_threshold - this margin."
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

    num_products_use: int | None = None if int(args.num_products) <= 0 else int(args.num_products)

    webshop_root = _discover_webshop_root(args.webshop_root)
    WebEnv = _load_webenv_cls(webshop_root)
    env_probe = _make_env(
        WebEnv,
        split=str(args.split),
        num_products=num_products_use,
        max_steps=int(args.max_steps),
        human_goals=int(args.human_goals),
        id_prefix=f"{str(args.split)}_probe_",
    )
    goal_idxs_all = [int(x) for x in list(env_probe.goal_idxs)]
    goal_idxs = _parse_goal_indices(str(args.goal_indices), valid_goal_idxs=goal_idxs_all)
    if not goal_idxs:
        goal_idxs = _sample_goal_indices(goal_idxs_all, size=int(args.eval_size), seed=int(args.seed))

    shared_server = getattr(getattr(env_probe, "env", None), "server", None)
    if shared_server is None:
        env_probe.close()
        raise RuntimeError("failed to access shared WebShop server from probe env")
    env_fit = _make_env(
        WebEnv,
        split=str(args.split),
        num_products=num_products_use,
        max_steps=int(args.max_steps),
        human_goals=int(args.human_goals),
        server=shared_server,
        id_prefix=f"{str(args.split)}_fit_",
    )
    env_base = _make_env(
        WebEnv,
        split=str(args.split),
        num_products=num_products_use,
        max_steps=int(args.max_steps),
        human_goals=int(args.human_goals),
        server=shared_server,
        id_prefix=f"{str(args.split)}_base_",
    )
    env_policy = _make_env(
        WebEnv,
        split=str(args.split),
        num_products=num_products_use,
        max_steps=int(args.max_steps),
        human_goals=int(args.human_goals),
        server=shared_server,
        id_prefix=f"{str(args.split)}_policy_",
    )

    loaded = load_model(str(args.model_path))
    rule_exps: list[Experience] = load_experiences(args.rule_experiences_json) if args.rule_experiences_json else []
    exemplar_exps: list[Experience] = load_experiences(args.exemplar_experiences_json) if args.exemplar_experiences_json else []
    error_exps: list[Experience] = load_experiences(args.error_experiences_json) if args.error_experiences_json else []
    memory_trust_map = _load_memory_trust_map(args.memory_trust_json)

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
            env=env_fit,
            split=str(args.split),
            goal_idxs_all=goal_idxs_all,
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
        accept_gain_mode=str(args.accept_gain_mode),
        accept_gain_risk_weight=float(args.accept_gain_risk_weight),
        accept_gain_min=float(args.accept_gain_min),
        accept_gain_max=float(args.accept_gain_max),
        retrieval_top_k=int(args.retrieval_top_k),
        retrieval_top_k_mode=str(args.retrieval_top_k_mode),
        retrieval_top_k_ref_size=int(args.retrieval_top_k_ref_size),
        retrieval_top_k_size_alpha=float(args.retrieval_top_k_size_alpha),
        retrieval_top_k_max=int(args.retrieval_top_k_max),
        retrieval_top_k_min=int(args.retrieval_top_k_min),
        rule_top_k=int(args.rule_top_k),
        exemplar_top_k=int(args.exemplar_top_k),
        error_top_k=int(args.error_top_k),
        schema_filter_mode=str(args.schema_filter_mode),
        schema_filter_min_token_len=int(args.schema_filter_min_token_len),
        bank_selector_mode=str(args.bank_selector_mode),
        prefer_rule_on_first_step=bool(args.prefer_rule_on_first_step),
        exemplar_stuck_only=bool(args.exemplar_stuck_only),
        exemplar_action_tag_mode=str(args.exemplar_action_tag_mode),
        accept_require_retrieved_action_tag=bool(args.accept_require_retrieved_action_tag),
        accept_require_action_change=bool(args.accept_require_action_change),
        accept_require_state_change=bool(args.accept_require_state_change),
        accept_min_goal_token_overlap=int(args.accept_min_goal_token_overlap),
        accept_require_constraint_progress=bool(args.accept_require_constraint_progress),
        accept_require_inspect_risk=bool(args.accept_require_inspect_risk),
        accept_reject_option_constraint_conflict=bool(args.accept_reject_option_constraint_conflict),
        accept_allow_click_item_hint_override=bool(args.accept_allow_click_item_hint_override),
        accept_click_item_hint_min_gain=int(args.accept_click_item_hint_min_gain),
        accept_click_item_hint_goal_overlap_slack=int(args.accept_click_item_hint_goal_overlap_slack),
        accept_click_item_hint_risk_only=bool(args.accept_click_item_hint_risk_only),
        accept_click_item_hint_risk_conf_gain_margin=float(args.accept_click_item_hint_risk_conf_gain_margin),
        accept_allow_tie_explore_on_stuck=bool(args.accept_allow_tie_explore_on_stuck),
        accept_require_click_item_bigram_non_decrease=bool(args.accept_require_click_item_bigram_non_decrease),
        accept_click_item_bigram_risk_only=bool(args.accept_click_item_bigram_risk_only),
        accept_click_item_bigram_risk_conf_gain_margin=float(args.accept_click_item_bigram_risk_conf_gain_margin),
        accept_search_quality_margin=float(args.accept_search_quality_margin),
        accept_click_item_quality_margin=float(args.accept_click_item_quality_margin),
        accept_min_skill_slot_score_gain=float(args.accept_min_skill_slot_score_gain),
        accept_min_same_skill_score_gain=float(args.accept_min_same_skill_score_gain),
        accept_require_intrinsic_gain_non_decrease=bool(args.accept_require_intrinsic_gain_non_decrease),
        accept_min_skill_slot_intrinsic_gain=float(args.accept_min_skill_slot_intrinsic_gain),
        accept_inspect_tie_explore_slot_target_max=int(args.accept_inspect_tie_explore_slot_target_max),
        accept_relax_gain_guards_on_risk=bool(args.accept_relax_gain_guards_on_risk),
        accept_require_slot_match_non_decrease=bool(args.accept_require_slot_match_non_decrease),
        accept_slot_match_non_decrease_slack=int(args.accept_slot_match_non_decrease_slack),
        accept_require_skill_contract=bool(args.accept_require_skill_contract),
        skill_contract_min_unmet=int(args.skill_contract_min_unmet),
        skill_contract_checkout_max_unmet=int(args.skill_contract_checkout_max_unmet),
        skill_contract_search_min_tokens=int(args.skill_contract_search_min_tokens),
        skill_contract_search_max_tokens=int(args.skill_contract_search_max_tokens),
        skill_contract_option_allow_constraint_gain=bool(args.skill_contract_option_allow_constraint_gain),
        skill_contract_option_min_constraint_gain=int(args.skill_contract_option_min_constraint_gain),
        skill_contract_option_allow_constraint_gain_risk_only=bool(
            args.skill_contract_option_allow_constraint_gain_risk_only
        ),
        skill_contract_option_gain_risk_conf_margin=float(
            args.skill_contract_option_gain_risk_conf_margin
        ),
        skill_contract_option_gain_risk_low_conf_only=bool(
            args.skill_contract_option_gain_risk_low_conf_only
        ),
        skill_contract_option_gain_override_max_uses_per_episode=int(
            args.skill_contract_option_gain_override_max_uses_per_episode
        ),
        skill_contract_option_require_goal_overlap_non_decrease=bool(
            args.skill_contract_option_require_goal_overlap_non_decrease
        ),
        memory_trust_alpha=float(args.memory_trust_alpha),
        memory_trust_min=float(args.memory_trust_min),
        memory_trust_block_neg=bool(args.memory_trust_block_neg),
        memory_trust_neg_threshold=float(args.memory_trust_neg_threshold),
        memory_trust_neg_penalty=float(args.memory_trust_neg_penalty),
        memory_trust_candidate_multiplier=max(1, int(args.memory_trust_candidate_multiplier)),
        skill_slot_mode=str(args.skill_slot_mode),
        skill_selector_mode=str(args.skill_selector_mode),
        skill_selector_utility_scale=float(args.skill_selector_utility_scale),
        skill_selector_utility_hint_weight=float(args.skill_selector_utility_hint_weight),
        skill_slot_require_direct_candidates=bool(args.skill_slot_require_direct_candidates),
        skill_slot_fallback_llm_when_unchanged=bool(args.skill_slot_fallback_llm_when_unchanged),
        skill_slot_goal_bigram_weight=float(args.skill_slot_goal_bigram_weight),
        skill_slot_goal_anchor_weight=float(args.skill_slot_goal_anchor_weight),
        skill_slot_slot_match_weight=float(args.skill_slot_slot_match_weight),
        skill_slot_slot_gain_weight=float(args.skill_slot_slot_gain_weight),
        skill_slot_retrieved_hint_weight=float(args.skill_slot_retrieved_hint_weight),
        skill_slot_retrieved_hint_discount=float(args.skill_slot_retrieved_hint_discount),
        skill_slot_retrieved_hint_discount_risk_only=bool(args.skill_slot_retrieved_hint_discount_risk_only),
        skill_slot_retrieved_hint_discount_risk_conf_margin=float(
            args.skill_slot_retrieved_hint_discount_risk_conf_margin
        ),
        skill_slot_retrieved_hint_min_step=int(args.skill_slot_retrieved_hint_min_step),
        skill_slot_retrieved_hint_goal_overlap_only=bool(args.skill_slot_retrieved_hint_goal_overlap_only),
        skill_slot_retrieved_hint_risk_only=bool(args.skill_slot_retrieved_hint_risk_only),
        skill_slot_prefer_unmet_constraints=bool(args.skill_slot_prefer_unmet_constraints),
        skill_slot_multi_skill_topn=max(1, int(args.skill_slot_multi_skill_topn)),
        skill_slot_multi_skill_margin=float(args.skill_slot_multi_skill_margin),
        skill_slot_generic_skill_penalty=float(args.skill_slot_generic_skill_penalty),
        skill_slot_avoid_generic_in_multiskill=bool(args.skill_slot_avoid_generic_in_multiskill),
        skill_slot_add_open_search_candidates=bool(args.skill_slot_add_open_search_candidates),
        skill_slot_generated_search_bonus=float(args.skill_slot_generated_search_bonus),
        allow_open_search_action=bool(args.allow_open_search_action),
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
        route_explore_alt_bank_on_stuck=bool(args.route_explore_alt_bank_on_stuck),
        route_explore_alt_bank_target=str(args.route_explore_alt_bank_target),
        route_explore_alt_bank_conf_margin=float(args.route_explore_alt_bank_conf_margin),
        rule_query_mode=str(args.rule_query_mode),
        rule_schema_filter_on_risk=bool(args.rule_schema_filter_on_risk),
        rule_schema_filter_risk_conf_margin=float(args.rule_schema_filter_risk_conf_margin),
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

    try:
        for epi, goal_idx in enumerate(tqdm(goal_idxs, desc="agent-eval-webshop")):
            base = _run_episode(
                loaded,
                env=env_base,
                goal_idx=int(goal_idx),
                max_steps=int(args.max_steps),
                max_new_tokens=int(args.max_new_tokens),
                policy_cfg=policy_cfg,
                banks={},
                use_policy=False,
                score_success_threshold=float(args.score_success_threshold),
                log_traces=bool(args.log_traces),
                memory_trust_map=None,
            )
            pol = _run_episode(
                loaded,
                env=env_policy,
                goal_idx=int(goal_idx),
                max_steps=int(args.max_steps),
                max_new_tokens=int(args.max_new_tokens),
                policy_cfg=policy_cfg,
                banks=banks,
                use_policy=True,
                score_success_threshold=float(args.score_success_threshold),
                log_traces=bool(args.log_traces),
                memory_trust_map=memory_trust_map,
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
                "goal_idx": int(goal_idx),
                "goal": str(pol.get("instruction") or base.get("instruction") or ""),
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
    finally:
        try:
            env_probe.close()
        except Exception:
            pass
        try:
            env_fit.close()
        except Exception:
            pass
        try:
            env_base.close()
        except Exception:
            pass
        try:
            env_policy.close()
        except Exception:
            pass

    n = max(len(rows), 1)
    out = {
        "dataset": "webshop",
        "split": str(args.split),
        "webshop_root": str(webshop_root),
        "num_products": (None if num_products_use is None else int(num_products_use)),
        "human_goals": int(args.human_goals),
        "eval_size": int(len(rows)),
        "seed": int(args.seed),
        "goal_indices": [int(x) for x in goal_idxs],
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
        "accept_gain_mode": str(args.accept_gain_mode),
        "accept_gain_risk_weight": float(args.accept_gain_risk_weight),
        "accept_gain_min": float(args.accept_gain_min),
        "accept_gain_max": float(args.accept_gain_max),
        "max_steps": int(args.max_steps),
        "max_new_tokens": int(args.max_new_tokens),
        "score_success_threshold": float(args.score_success_threshold),
        "retrieval_top_k": int(args.retrieval_top_k),
        "retrieval_top_k_mode": str(args.retrieval_top_k_mode),
        "retrieval_top_k_ref_size": int(args.retrieval_top_k_ref_size),
        "retrieval_top_k_size_alpha": float(args.retrieval_top_k_size_alpha),
        "retrieval_top_k_max": int(args.retrieval_top_k_max),
        "retrieval_top_k_min": int(args.retrieval_top_k_min),
        "rule_top_k": int(args.rule_top_k),
        "exemplar_top_k": int(args.exemplar_top_k),
        "error_top_k": int(args.error_top_k),
        "schema_filter_mode": str(args.schema_filter_mode),
        "schema_filter_min_token_len": int(args.schema_filter_min_token_len),
        "bank_selector_mode": str(args.bank_selector_mode),
        "prefer_rule_on_first_step": bool(args.prefer_rule_on_first_step),
        "exemplar_stuck_only": bool(args.exemplar_stuck_only),
        "exemplar_action_tag_mode": str(args.exemplar_action_tag_mode),
        "accept_require_retrieved_action_tag": bool(args.accept_require_retrieved_action_tag),
        "accept_require_action_change": bool(args.accept_require_action_change),
        "accept_require_state_change": bool(args.accept_require_state_change),
        "accept_min_goal_token_overlap": int(args.accept_min_goal_token_overlap),
        "accept_require_constraint_progress": bool(args.accept_require_constraint_progress),
        "accept_require_inspect_risk": bool(args.accept_require_inspect_risk),
        "accept_reject_option_constraint_conflict": bool(args.accept_reject_option_constraint_conflict),
        "accept_allow_click_item_hint_override": bool(args.accept_allow_click_item_hint_override),
        "accept_click_item_hint_min_gain": int(args.accept_click_item_hint_min_gain),
        "accept_click_item_hint_goal_overlap_slack": int(args.accept_click_item_hint_goal_overlap_slack),
        "accept_click_item_hint_risk_only": bool(args.accept_click_item_hint_risk_only),
        "accept_click_item_hint_risk_conf_gain_margin": float(args.accept_click_item_hint_risk_conf_gain_margin),
        "accept_allow_tie_explore_on_stuck": bool(args.accept_allow_tie_explore_on_stuck),
        "accept_require_click_item_bigram_non_decrease": bool(args.accept_require_click_item_bigram_non_decrease),
        "accept_click_item_bigram_risk_only": bool(args.accept_click_item_bigram_risk_only),
        "accept_click_item_bigram_risk_conf_gain_margin": float(args.accept_click_item_bigram_risk_conf_gain_margin),
        "accept_search_quality_margin": float(args.accept_search_quality_margin),
        "accept_click_item_quality_margin": float(args.accept_click_item_quality_margin),
        "accept_min_skill_slot_score_gain": float(args.accept_min_skill_slot_score_gain),
        "accept_min_same_skill_score_gain": float(args.accept_min_same_skill_score_gain),
        "accept_require_intrinsic_gain_non_decrease": bool(args.accept_require_intrinsic_gain_non_decrease),
        "accept_min_skill_slot_intrinsic_gain": float(args.accept_min_skill_slot_intrinsic_gain),
        "accept_inspect_tie_explore_slot_target_max": int(args.accept_inspect_tie_explore_slot_target_max),
        "accept_relax_gain_guards_on_risk": bool(args.accept_relax_gain_guards_on_risk),
        "accept_require_slot_match_non_decrease": bool(args.accept_require_slot_match_non_decrease),
        "accept_slot_match_non_decrease_slack": int(args.accept_slot_match_non_decrease_slack),
        "accept_require_skill_contract": bool(args.accept_require_skill_contract),
        "skill_contract_min_unmet": int(args.skill_contract_min_unmet),
        "skill_contract_checkout_max_unmet": int(args.skill_contract_checkout_max_unmet),
        "skill_contract_search_min_tokens": int(args.skill_contract_search_min_tokens),
        "skill_contract_search_max_tokens": int(args.skill_contract_search_max_tokens),
        "skill_contract_option_allow_constraint_gain": bool(args.skill_contract_option_allow_constraint_gain),
        "skill_contract_option_min_constraint_gain": int(args.skill_contract_option_min_constraint_gain),
        "skill_contract_option_allow_constraint_gain_risk_only": bool(
            args.skill_contract_option_allow_constraint_gain_risk_only
        ),
        "skill_contract_option_gain_risk_conf_margin": float(
            args.skill_contract_option_gain_risk_conf_margin
        ),
        "skill_contract_option_gain_risk_low_conf_only": bool(
            args.skill_contract_option_gain_risk_low_conf_only
        ),
        "skill_contract_option_gain_override_max_uses_per_episode": int(
            args.skill_contract_option_gain_override_max_uses_per_episode
        ),
        "skill_contract_option_require_goal_overlap_non_decrease": bool(
            args.skill_contract_option_require_goal_overlap_non_decrease
        ),
        "memory_trust_json": (str(args.memory_trust_json) if args.memory_trust_json else None),
        "memory_trust_alpha": float(args.memory_trust_alpha),
        "memory_trust_min": float(args.memory_trust_min),
        "memory_trust_block_neg": bool(args.memory_trust_block_neg),
        "memory_trust_neg_threshold": float(args.memory_trust_neg_threshold),
        "memory_trust_neg_penalty": float(args.memory_trust_neg_penalty),
        "memory_trust_candidate_multiplier": max(1, int(args.memory_trust_candidate_multiplier)),
        "skill_slot_mode": str(args.skill_slot_mode),
        "skill_selector_mode": str(args.skill_selector_mode),
        "skill_selector_utility_scale": float(args.skill_selector_utility_scale),
        "skill_selector_utility_hint_weight": float(args.skill_selector_utility_hint_weight),
        "skill_slot_require_direct_candidates": bool(args.skill_slot_require_direct_candidates),
        "skill_slot_fallback_llm_when_unchanged": bool(args.skill_slot_fallback_llm_when_unchanged),
        "skill_slot_goal_bigram_weight": float(args.skill_slot_goal_bigram_weight),
        "skill_slot_goal_anchor_weight": float(args.skill_slot_goal_anchor_weight),
        "skill_slot_slot_match_weight": float(args.skill_slot_slot_match_weight),
        "skill_slot_slot_gain_weight": float(args.skill_slot_slot_gain_weight),
        "skill_slot_retrieved_hint_weight": float(args.skill_slot_retrieved_hint_weight),
        "skill_slot_retrieved_hint_discount": float(args.skill_slot_retrieved_hint_discount),
        "skill_slot_retrieved_hint_discount_risk_only": bool(args.skill_slot_retrieved_hint_discount_risk_only),
        "skill_slot_retrieved_hint_discount_risk_conf_margin": float(
            args.skill_slot_retrieved_hint_discount_risk_conf_margin
        ),
        "skill_slot_retrieved_hint_min_step": int(args.skill_slot_retrieved_hint_min_step),
        "skill_slot_retrieved_hint_goal_overlap_only": bool(args.skill_slot_retrieved_hint_goal_overlap_only),
        "skill_slot_retrieved_hint_risk_only": bool(args.skill_slot_retrieved_hint_risk_only),
        "skill_slot_prefer_unmet_constraints": bool(args.skill_slot_prefer_unmet_constraints),
        "skill_slot_multi_skill_topn": max(1, int(args.skill_slot_multi_skill_topn)),
        "skill_slot_multi_skill_margin": float(args.skill_slot_multi_skill_margin),
        "skill_slot_generic_skill_penalty": float(args.skill_slot_generic_skill_penalty),
        "skill_slot_avoid_generic_in_multiskill": bool(args.skill_slot_avoid_generic_in_multiskill),
        "skill_slot_add_open_search_candidates": bool(args.skill_slot_add_open_search_candidates),
        "skill_slot_generated_search_bonus": float(args.skill_slot_generated_search_bonus),
        "allow_open_search_action": bool(args.allow_open_search_action),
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
        "route_explore_alt_bank_on_stuck": bool(args.route_explore_alt_bank_on_stuck),
        "route_explore_alt_bank_target": str(args.route_explore_alt_bank_target),
        "route_explore_alt_bank_conf_margin": float(args.route_explore_alt_bank_conf_margin),
        "rule_query_mode": str(args.rule_query_mode),
        "rule_schema_filter_on_risk": bool(args.rule_schema_filter_on_risk),
        "rule_schema_filter_risk_conf_margin": float(args.rule_schema_filter_risk_conf_margin),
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
