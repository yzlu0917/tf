from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, dedup_experiences, load_experiences, save_experiences
from research_tfgrpo.experience_ops import apply_revision_ops, ensure_experience_ids, format_experiences_with_ids
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.memory_spec import load_experience_spec, spec_prompt_block
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config


def _load_rollouts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _group_by_problem(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        problem = str(row.get("problem") or "").strip()
        if not problem:
            continue
        by_problem[problem].append(row)
    return list(by_problem.values())


def _trajectory_snippet(row: dict[str, Any], *, max_chars: int = 900) -> str:
    trajs = row.get("trajectories")
    if isinstance(trajs, list) and trajs:
        traj = trajs[0]
        if isinstance(traj, dict):
            steps = traj.get("trajectory")
            if isinstance(steps, list) and steps:
                parts: list[str] = []
                for s in steps[:10]:
                    if not isinstance(s, dict):
                        continue
                    role = str(s.get("role") or "").strip()
                    content = str(s.get("content") or "").strip().replace("\n", " ")
                    if not content:
                        continue
                    parts.append(f"{role}: {content[:180]}")
                text = "\n".join(parts).strip()
                if text:
                    return text[:max_chars]
    response = str(row.get("response") or "").strip().replace("\n", " ")
    return response[:max_chars]


def _case_block(row: dict[str, Any], *, idx: int) -> str:
    reward = float(row.get("reward", 0) or 0)
    verdict = "correct" if reward > 0 else "wrong"
    return (
        f"Case {idx} ({verdict})\n"
        f"- response: {str(row.get('response') or '').strip()[:240]}\n"
        f"- rollout snippet:\n{_trajectory_snippet(row)}\n"
    )


def _build_prompt(
    *,
    experiences_block: str,
    problem: str,
    correct_block: str,
    wrong_block: str,
    max_ops: int,
    max_words: int,
    rules_block: str,
) -> str:
    return (
        "You are improving a training-free AIME memory library.\n\n"
        "You are given the current memory plus rollout evidence for the SAME problem. "
        "Some rollouts are correct and some are wrong.\n\n"
        "Your job is to update the memory so that:\n"
        "- correct strategies are captured as reusable advice\n"
        "- wrong strategies are either blocked by narrower applicability, rewritten, merged, or deleted\n"
        "- the final memory remains short, general, and benchmark-native\n\n"
        "Allowed operations:\n"
        '- add: {\"option\":\"add\",\"experience\":\"...\",\"when\":[...],\"when_not\":[...],\"tags\":[...]}\n'
        '- modify: {\"option\":\"modify\",\"modified_from\":\"E4\",\"experience\":\"...\",\"when\":[...],\"when_not\":[...],\"tags\":[...]}\n'
        '- delete: {\"option\":\"delete\",\"delete_id\":\"E4\"}\n'
        '- merge: {\"option\":\"merge\",\"merged_from\":[\"E4\",\"E9\"],\"experience\":\"...\",\"when\":[...],\"when_not\":[...],\"tags\":[...]}\n\n'
        f"Return at most {int(max_ops)} operations.\n"
        "Use both the correct and the wrong evidence.\n"
        "Correct cases can justify adding or preserving advice.\n"
        "Wrong cases can justify narrowing applicability, merging, or deleting advice.\n\n"
        "Experience text constraints:\n"
        f"{rules_block}\n"
        '- Do NOT put applicability into the experience text itself. Put applicability into "when"/"when_not".\n'
        "- Keep experiences strategic and reusable, not problem-specific.\n\n"
        f"<current_memory>\n{experiences_block}\n</current_memory>\n\n"
        f"<problem>\n{problem}\n</problem>\n\n"
        f"<correct_rollouts>\n{correct_block or '(none)'}\n</correct_rollouts>\n\n"
        f"<wrong_rollouts>\n{wrong_block or '(none)'}\n</wrong_rollouts>\n\n"
        "Return ONLY the JSON list."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout_jsonl", type=str, required=True)
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_report_json", type=str, default="")
    parser.add_argument("--curator_profile", type=str, required=True)
    parser.add_argument("--curator_config", type=str, default="config.yaml")
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")
    parser.add_argument("--max_ops_per_problem", type=int, default=2)
    parser.add_argument("--max_problems", type=int, default=30)
    parser.add_argument("--max_words", type=int, default=32)
    parser.add_argument("--curator_temperature", type=float, default=0.0)
    parser.add_argument("--curator_top_p", type=float, default=1.0)
    parser.add_argument("--curator_max_tokens", type=int, default=1800)
    args = parser.parse_args()

    rollouts = _load_rollouts(Path(args.rollout_jsonl))
    groups = _group_by_problem(rollouts)
    experiences = ensure_experience_ids(load_experiences(Path(args.experiences_json)))
    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))
    curator = RemoteChatLLM(load_remote_llm_config(args.curator_config, profile=str(args.curator_profile)))
    rules_block = spec_prompt_block(spec.with_overrides(max_words=int(args.max_words)))

    report: list[dict[str, Any]] = []
    processed = 0
    for group in groups:
        if processed >= int(args.max_problems):
            break
        correct = [g for g in group if float(g.get("reward", 0) or 0) > 0]
        wrong = [g for g in group if float(g.get("reward", 0) or 0) <= 0]
        if not correct and not wrong:
            continue
        if not correct and len(wrong) < 2:
            # too weak to revise from only one failed attempt
            continue

        problem = str(group[0].get("problem") or "").strip()
        experiences_block = format_experiences_with_ids(experiences, include_disabled=False)
        correct_block = "\n\n".join(_case_block(r, idx=i + 1) for i, r in enumerate(correct[:2]))
        wrong_block = "\n\n".join(_case_block(r, idx=i + 1) for i, r in enumerate(wrong[:2]))
        prompt = _build_prompt(
            experiences_block=experiences_block,
            problem=problem,
            correct_block=correct_block,
            wrong_block=wrong_block,
            max_ops=int(args.max_ops_per_problem),
            max_words=int(args.max_words),
            rules_block=rules_block,
        )
        messages = [
            {"role": "system", "content": "You output strict JSON only."},
            {"role": "user", "content": prompt},
        ]
        try:
            text = curator.chat(
                messages=messages,
                max_tokens=int(args.curator_max_tokens),
                temperature=float(args.curator_temperature),
                top_p=float(args.curator_top_p),
            )
            ops = extract_json_from_text(text)
            if not isinstance(ops, list):
                ops = []
        except Exception as e:
            report.append({"problem": problem[:200], "error": str(e)[:300], "ops": []})
            continue

        experiences, stats = apply_revision_ops(
            experiences,
            ops,
            source={"origin": "grow_aime_memory_from_rollouts", "problem": problem[:200]},
            default_kind="rule",
            max_words=int(args.max_words),
            spec=spec,
            question=problem,
        )
        experiences = ensure_experience_ids(dedup_experiences(experiences, similarity_threshold=0.92))
        report.append(
            {
                "problem": problem[:200],
                "n_correct": len(correct),
                "n_wrong": len(wrong),
                "ops": ops,
                "apply_stats": stats,
            }
        )
        processed += 1

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)

    if args.out_report_json:
        report_path = Path(args.out_report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "out_json": str(out_path),
                "n_experiences": len(experiences),
                "problems_processed": processed,
                "out_report_json": str(args.out_report_json or ""),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
