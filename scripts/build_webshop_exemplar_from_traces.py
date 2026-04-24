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
}


def _token_key(text: str, *, max_tokens: int = 18) -> str:
    toks = re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower())
    out: list[str] = []
    for t in toks:
        if len(t) < 3 or t in _STOPWORDS:
            continue
        out.append(t)
        if len(out) >= int(max_tokens):
            break
    return " ".join(out)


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


def _keep_action(action: str) -> bool:
    low = str(action or "").lower().strip()
    if not low:
        return False
    for p in _LOW_INFO_ACTION_PREFIXES:
        if low.startswith(p):
            return False
    return True


def _coarse_then(action: str) -> str:
    tag = _action_tag(action)
    if tag == "search":
        return "if search actions are available, issue one search using current goal keywords"
    if tag == "click_item":
        return "on product list pages, click the item that best matches goal constraints"
    if tag == "buy":
        return "click buy now only after selecting a matching product and required options"
    if tag == "inspect":
        return "inspect description/features/reviews only when needed to verify constraints before buy"
    if tag == "click_option":
        return "select options only when they match explicit goal constraints"
    if tag == "navigate":
        return "navigate to continue search only when current page cannot satisfy the goal"
    return "choose the next admissible action that best matches the current goal"


def _goal_action_overlap(goal: str, action: str) -> int:
    g = {t for t in re.findall(r"[a-zA-Z0-9_]+", str(goal or "").lower()) if len(t) >= 3 and t not in _STOPWORDS}
    a = {t for t in re.findall(r"[a-zA-Z0-9_]+", str(action or "").lower()) if len(t) >= 3 and t not in _STOPWORDS}
    if not g or not a:
        return 0
    return int(len(g.intersection(a)))


def _build_experience(
    *,
    goal: str,
    obs_key: str,
    action: str,
    split: str,
    exp_idx: int,
    action_mode: str,
) -> Experience:
    tag = _action_tag(action)
    then_txt = f"choose exact admissible action: {action}" if str(action_mode) == "exact" else _coarse_then(action)
    text = f"EXAMPLE: Goal: {goal} | Context: {obs_key} | Guidance: {then_txt}"
    schema = {
        "when": [f"goal: {goal}", f"context tokens: {obs_key}"],
        # Keep NOT cues empty for exemplar snippets; generic natural-language NOT
        # can spuriously trigger lexical blockers in applicability filters.
        "when_not": [],
        "then": then_txt,
        "tags": ["webshop", "exemplar", "next_action", tag],
        "actions": ([action] if str(action_mode) == "exact" else []),
    }
    return Experience(
        text=text,
        source={"dataset": "webshop", "split": str(split)},
        kind="exemplar",
        schema=schema,
        meta={"id": f"webshop_exemplar_trace_v1_{int(exp_idx)}", "action_tag": tag, "action_mode": str(action_mode)},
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
    parser.add_argument("--max_obs_tokens", type=int, default=18)
    parser.add_argument("--action_mode", type=str, default="exact", choices=["exact", "coarse"])
    parser.add_argument("--include_action_tags", type=str, nargs="*", default=[])
    parser.add_argument("--exclude_action_tags", type=str, nargs="*", default=[])
    parser.add_argument("--min_goal_action_overlap", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    files = _iter_input_files(in_glob=args.in_glob, in_jsons=list(args.in_jsons))
    include_tags = {str(x).strip().lower() for x in list(args.include_action_tags) if str(x).strip()}
    exclude_tags = {str(x).strip().lower() for x in list(args.exclude_action_tags) if str(x).strip()}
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
            score = float(row.get("base_score") if str(args.success_field) == "base_ok" else row.get("policy_score") or 0.0)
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
                if not bool(ev.get("exact_match")):
                    skipped_steps += 1
                    continue
                if int(args.min_goal_action_overlap) > 0 and tag == "click_item":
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
                exp = _build_experience(
                    goal=goal if goal else "complete the shopping goal",
                    obs_key=obs_key,
                    action=action,
                    split=split,
                    exp_idx=len(experiences),
                    action_mode=str(args.action_mode),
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
