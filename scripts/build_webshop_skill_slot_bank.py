from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences  # noqa: E402


_LOW_INFO_ACTION_PREFIXES = ("click[< prev]", "click[next >", "click[back to search]", "finish")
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
    "for",
    "from",
    "with",
    "you",
    "your",
    "item",
    "items",
    "product",
    "products",
    "instruction",
    "goal",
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
    "price",
    "lower",
    "than",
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


def _token_list(text: str) -> list[str]:
    out: list[str] = []
    for t in re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower()):
        if len(t) < 2 or t in _STOPWORDS:
            continue
        if len(t) <= 2 and set(t) == {"0"}:
            continue
        out.append(t)
    return out


def _token_key(text: str, *, max_tokens: int = 16) -> str:
    toks = _token_list(text)
    return " ".join(toks[: int(max_tokens)])


def _extract_constraints(goal: str, *, max_tokens: int = 10) -> list[str]:
    toks = _token_list(goal)
    out: list[str] = []
    seen: set[str] = set()
    for t in toks:
        keep = False
        if t in _CONSTRAINT_COLORS or t in _CONSTRAINT_SIZE_WORDS:
            keep = True
        elif any(ch.isdigit() for ch in t):
            keep = True
        elif t.endswith("cm") or t.endswith("inch") or t.endswith("in"):
            keep = True
        elif t in {"dollar", "dollars", "pack", "pair", "set"}:
            keep = True
        if keep and t not in seen:
            out.append(t)
            seen.add(t)
            if len(out) >= int(max_tokens):
                return out
    if out:
        return out
    for t in toks:
        if t in seen:
            continue
        out.append(t)
        seen.add(t)
        if len(out) >= int(max_tokens):
            break
    return out


def _extract_action_slot_hints(
    action: str,
    *,
    goal_constraints: set[str],
    max_tokens: int = 6,
) -> list[str]:
    raw = str(action or "").strip().lower()
    if not raw:
        return []
    # Prefer actionable argument span (inside action brackets) over full action string.
    m = re.search(r"\[(.*)\]", raw)
    arg = str(m.group(1)) if m else raw
    toks = _token_list(arg)
    out: list[str] = []
    seen: set[str] = set()
    for t in toks:
        keep = False
        if t in goal_constraints:
            keep = True
        elif t in _CONSTRAINT_COLORS or t in _CONSTRAINT_SIZE_WORDS:
            keep = True
        elif any(ch.isdigit() for ch in t):
            keep = True
        elif len(t) >= 4:
            keep = True
        if keep and t not in seen:
            out.append(t)
            seen.add(t)
            if len(out) >= int(max_tokens):
                break
    return out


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


def _keep_action(action: str) -> bool:
    low = str(action or "").lower().strip()
    if not low:
        return False
    for p in _LOW_INFO_ACTION_PREFIXES:
        if low.startswith(p):
            return False
    return True


def _goal_action_overlap(goal: str, action: str) -> int:
    g = set(_token_list(goal))
    a = set(_token_list(action))
    if not g or not a:
        return 0
    return int(len(g & a))


def _skill_then_text(skill: str) -> str:
    s = str(skill or "").strip().lower()
    if s == "search_refine":
        return "select SEARCH_REFINE and fill query slots from goal constraints before searching."
    if s == "open_item":
        return "select OPEN_ITEM and click the item whose title best matches goal constraints."
    if s == "choose_option":
        return "select CHOOSE_OPTION and choose option values that match explicit constraints."
    if s == "verify_constraints":
        return "select VERIFY_CONSTRAINTS and inspect item details to validate missing constraints."
    if s == "backtrack":
        return "select BACKTRACK only when current page has no feasible progress toward the goal."
    if s == "checkout":
        return "select CHECKOUT only after constraint-matching item/options are selected."
    return "choose the valid next action that best satisfies goal constraints."


def _build_experience(
    *,
    goal: str,
    obs_key: str,
    action_tag: str,
    skill: str,
    slots: list[str],
    split: str,
    exp_idx: int,
    add_skill_when_not: bool = False,
) -> Experience:
    slot_txt = ", ".join(str(x) for x in slots[:8]) if slots else "none"
    when_not: list[str] = []
    if bool(add_skill_when_not):
        if str(skill) == "search_refine":
            when_not.append("search query omits key goal constraints")
        elif str(skill) == "open_item":
            when_not.append("candidate item has no overlap with goal constraints")
        elif str(skill) == "choose_option":
            when_not.append("option value conflicts with explicit color/size/number constraints")
        elif str(skill) == "verify_constraints":
            when_not.append("required constraints are already verified")
        elif str(skill) == "checkout":
            when_not.append("required constraints remain unmet")
        elif str(skill) == "backtrack":
            when_not.append("current page still has feasible progress")
    text = (
        f"SKILL_POLICY: Goal: {goal} | Context: {obs_key} | "
        f"Skill: {skill} | SlotHints: {slot_txt}"
    )
    schema = {
        "when": [f"goal: {goal}", f"context tokens: {obs_key}"],
        "when_not": when_not,
        "then": _skill_then_text(skill),
        "tags": ["webshop", "skill_policy", str(skill), str(action_tag)],
        "actions": [],
    }
    return Experience(
        text=text,
        source={"dataset": "webshop", "split": str(split)},
        kind="exemplar",
        schema=schema,
        meta={
            "id": f"webshop_skill_slot_v1_{int(exp_idx)}",
            "skill": str(skill),
            "action_tag": str(action_tag),
            "slot_hints": list(slots[:8]),
        },
    )


def _iter_input_files(*, in_glob: str | None, in_jsons: list[str]) -> list[str]:
    files: list[str] = []
    if in_glob:
        files.extend(sorted(glob.glob(str(in_glob))))
    files.extend([str(x) for x in in_jsons if str(x).strip()])
    uniq = sorted(set(files))
    if not uniq:
        raise RuntimeError("no input files: set --in_glob or --in_jsons")
    return uniq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_glob", type=str, default=None)
    parser.add_argument("--in_jsons", type=str, nargs="*", default=[])
    parser.add_argument("--trace_field", type=str, default="base_trace", choices=["base_trace", "policy_trace"])
    parser.add_argument("--success_field", type=str, default="base_ok", choices=["base_ok", "ok"])
    parser.add_argument("--min_score", type=float, default=0.0)
    parser.add_argument(
        "--allow_partial_rows",
        action="store_true",
        default=False,
        help="if set, include rows with score>=min_score even when success_field is false",
    )
    parser.add_argument("--max_obs_tokens", type=int, default=18)
    parser.add_argument("--max_slot_tokens", type=int, default=10)
    parser.add_argument(
        "--slot_include_action_tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to append action-argument tokens into slot hints for better step-level executability.",
    )
    parser.add_argument("--max_action_slot_tokens", type=int, default=6)
    parser.add_argument("--include_action_tags", type=str, nargs="*", default=[])
    parser.add_argument("--exclude_action_tags", type=str, nargs="*", default=[])
    parser.add_argument(
        "--goal_overlap_tags",
        type=str,
        nargs="*",
        default=["click_item"],
        help="Only apply min_goal_action_overlap filter on these action tags.",
    )
    parser.add_argument(
        "--require_success_for_tags",
        type=str,
        nargs="*",
        default=[],
        help="For these action tags, only keep steps from rows where success_field is true.",
    )
    parser.add_argument(
        "--add_skill_when_not",
        action="store_true",
        default=False,
        help="Add generic skill-level WHEN_NOT constraints into schema.",
    )
    parser.add_argument("--min_goal_action_overlap", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    files = _iter_input_files(in_glob=args.in_glob, in_jsons=list(args.in_jsons))
    include_tags = {str(x).strip().lower() for x in list(args.include_action_tags) if str(x).strip()}
    exclude_tags = {str(x).strip().lower() for x in list(args.exclude_action_tags) if str(x).strip()}
    goal_overlap_tags = {str(x).strip().lower() for x in list(args.goal_overlap_tags) if str(x).strip()}
    require_success_tags = {str(x).strip().lower() for x in list(args.require_success_for_tags) if str(x).strip()}

    experiences: list[Experience] = []
    seen: set[str] = set()
    used_rows = 0
    skipped_rows = 0
    skipped_steps = 0

    for fp in files:
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        split = str(obj.get("split") or "")
        rows = list(obj.get("rows") or [])
        for row in rows:
            ok = bool(row.get(str(args.success_field)))
            score_field = "base_score" if str(args.success_field) == "base_ok" else "policy_score"
            score = float(row.get(score_field) or 0.0)
            if bool(args.allow_partial_rows):
                if score < float(args.min_score):
                    skipped_rows += 1
                    continue
            else:
                if (not ok) or score < float(args.min_score):
                    skipped_rows += 1
                    continue
            used_rows += 1
            goal = str(row.get("goal") or "").strip()
            traces = list(row.get(str(args.trace_field)) or [])
            for ev in traces:
                action = str(ev.get("final_action") or "").strip()
                if not _keep_action(action):
                    skipped_steps += 1
                    continue
                tag = _action_tag(action)
                if include_tags and tag not in include_tags:
                    skipped_steps += 1
                    continue
                if exclude_tags and tag in exclude_tags:
                    skipped_steps += 1
                    continue
                if require_success_tags and (tag in require_success_tags) and (not ok):
                    skipped_steps += 1
                    continue
                if not bool(ev.get("exact_match")):
                    skipped_steps += 1
                    continue
                if int(args.min_goal_action_overlap) > 0 and (not goal_overlap_tags or tag in goal_overlap_tags):
                    if _goal_action_overlap(goal, action) < int(args.min_goal_action_overlap):
                        skipped_steps += 1
                        continue
                obs = str(ev.get("observation") or "").strip()
                if not obs:
                    skipped_steps += 1
                    continue
                obs_key = _token_key(obs, max_tokens=int(args.max_obs_tokens))
                if not obs_key:
                    skipped_steps += 1
                    continue

                skill = _skill_from_tag(tag)
                slots = _extract_constraints(goal, max_tokens=int(args.max_slot_tokens))
                if bool(args.slot_include_action_tokens):
                    goal_constraints = set(slots)
                    action_slots = _extract_action_slot_hints(
                        action,
                        goal_constraints=goal_constraints,
                        max_tokens=int(args.max_action_slot_tokens),
                    )
                    if action_slots:
                        merged: list[str] = []
                        seen_slots: set[str] = set()
                        for x in list(slots) + list(action_slots):
                            k = str(x).strip().lower()
                            if not k or k in seen_slots:
                                continue
                            merged.append(k)
                            seen_slots.add(k)
                        slots = merged[: int(args.max_slot_tokens)]
                exp = _build_experience(
                    goal=(goal if goal else "complete the shopping goal"),
                    obs_key=obs_key,
                    action_tag=tag,
                    skill=skill,
                    slots=slots,
                    split=split,
                    exp_idx=len(experiences),
                    add_skill_when_not=bool(args.add_skill_when_not),
                )
                key = canonicalize_experience_text(exp.text)
                if key in seen:
                    continue
                seen.add(key)
                experiences.append(exp)
                if len(experiences) >= int(args.limit):
                    break
            if len(experiences) >= int(args.limit):
                break
        if len(experiences) >= int(args.limit):
            break

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(
        json.dumps(
            {
                "n_input_files": int(len(files)),
                "used_rows": int(used_rows),
                "skipped_rows": int(skipped_rows),
                "skipped_steps": int(skipped_steps),
                "kept_experiences": int(len(experiences)),
                "out_json": str(out_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
