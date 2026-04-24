from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import canonicalize_experience_text, load_experiences
from research_tfgrpo.experience_schema import infer_rule_actions, infer_single_operator
from research_tfgrpo.experience import experience_triggers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_report_json", type=str, required=True)
    parser.add_argument(
        "--export_blacklist_json",
        type=str,
        default=None,
        help="Optional: write a JSON list of conflicting experiences to this path (items have a 'text' field).",
    )
    parser.add_argument(
        "--group_by",
        type=str,
        default="triggers_exact",
        choices=["triggers_exact"],
        help="Conflict grouping strategy. Start conservative (exact trigger set).",
    )
    args = parser.parse_args()

    exps = load_experiences(args.in_json)

    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for e in exps:
        if e.kind != "rule":
            continue
        triggers = tuple(sorted(experience_triggers(e)))
        actions = tuple(sorted(infer_rule_actions(e.text)))
        op = infer_single_operator(e.text)
        groups[triggers].append(
            {
                "text": e.text,
                "key": canonicalize_experience_text(e.text),
                "triggers": list(triggers),
                "actions": list(actions),
                "op": op,
            }
        )

    conflicts: list[dict] = []
    blacklist_items: list[dict] = []

    for trig_key, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        # Only consider conflicts when we can infer a single operator for at least 2 items.
        ops = [it["op"] for it in items if it.get("op")]
        if len(set(ops)) <= 1:
            continue

        counts = Counter(ops)
        keep_op, _ = counts.most_common(1)[0]
        to_blacklist = [it for it in items if it.get("op") and it.get("op") != keep_op]
        if not to_blacklist:
            continue

        conflicts.append(
            {
                "triggers": list(trig_key),
                "n_rules": len(items),
                "ops": dict(counts),
                "keep_op": keep_op,
                "blacklist_n": len(to_blacklist),
                "examples": [it["text"][:200] for it in items[:5]],
            }
        )
        for it in to_blacklist:
            blacklist_items.append(
                {
                    "text": it["text"],
                    "reason": "conflict",
                    "triggers": it["triggers"],
                    "op": it["op"],
                    "actions": it["actions"],
                }
            )

    report = {
        "in": str(args.in_json),
        "n_rules": sum(1 for e in exps if e.kind == "rule"),
        "n_conflict_groups": len(conflicts),
        "n_blacklist_items": len(blacklist_items),
        "conflicts": conflicts,
    }

    out_path = Path(args.out_report_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.export_blacklist_json:
        bl_path = Path(args.export_blacklist_json)
        bl_path.parent.mkdir(parents=True, exist_ok=True)
        bl_path.write_text(json.dumps(blacklist_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: report[k] for k in ("n_rules", "n_conflict_groups", "n_blacklist_items")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
