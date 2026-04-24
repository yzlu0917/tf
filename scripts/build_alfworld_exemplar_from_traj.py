from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences  # noqa: E402


def _load_traj_files(*, data_root: str, split: str) -> list[str]:
    pat = str(Path(data_root) / split / "**" / "traj_data.json")
    files = sorted(glob.glob(pat, recursive=True))
    if not files:
        raise RuntimeError(f"no traj_data.json found under {pat}")
    return files


def _sample(items: list[str], *, size: int, seed: int) -> list[str]:
    if size <= 0 or size >= len(items):
        return list(items)
    rng = random.Random(int(seed))
    arr = list(items)
    rng.shuffle(arr)
    return arr[: int(size)]


def _task_desc(obj: dict) -> str:
    anns = ((obj.get("turk_annotations") or {}).get("anns") or [])
    if anns:
        d = str((anns[0] or {}).get("task_desc") or "").strip()
        if d:
            return d
    t = str(obj.get("task_type") or "").strip().replace("_", " ")
    return t if t else "complete the ALFWorld task"


def _normalize_action(discrete_action: dict) -> tuple[str, list[str]]:
    act = str(discrete_action.get("action") or "").strip()
    args = [str(x).strip().lower() for x in (discrete_action.get("args") or []) if str(x).strip()]
    return act, args


def _render_step(act: str, args: list[str]) -> str:
    a = str(act)
    if a == "GotoLocation":
        return f"go to {args[0]}" if args else "go to target location"
    if a == "PickupObject":
        return f"take {args[0]}" if args else "take target object"
    if a == "PutObject":
        if len(args) >= 2:
            return f"put {args[0]} in/on {args[1]}"
        if args:
            return f"put target object in/on {args[0]}"
        return "put target object"
    if a == "CoolObject":
        return f"cool {args[0]}" if args else "cool target object"
    if a == "HeatObject":
        return f"heat {args[0]}" if args else "heat target object"
    if a == "CleanObject":
        return f"clean {args[0]}" if args else "clean target object"
    if a == "SliceObject":
        return f"slice {args[0]}" if args else "slice target object"
    if a == "ToggleObject":
        return f"toggle/use {args[0]}" if args else "toggle/use target object"
    return (a.lower() + (" " + " ".join(args) if args else "")).strip()


def _build_experience(*, task_desc: str, task_type: str, steps: list[str], exp_idx: int) -> Experience:
    plan = " -> ".join(steps[:6])
    text = f"EXAMPLE: Task: {task_desc} | Plan sketch: {plan}"
    schema = {
        "when": [f"task mentions: {task_desc}", f"task_type: {task_type}"],
        "when_not": ["admissible commands do not support next step"],
        "then": f"follow plan sketch using admissible commands: {plan}",
        "tags": ["alfworld", "exemplar", str(task_type)],
    }
    return Experience(
        text=text,
        source={"dataset": "alfworld", "split": "train"},
        kind="exemplar",
        schema=schema,
        meta={"id": f"alfworld_exemplar_traj_v1_{int(exp_idx)}", "task_type": str(task_type)},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/root/.cache/alfworld/json_2.1.1")
    parser.add_argument("--split", type=str, default="train", choices=["train", "valid_seen", "valid_unseen"])
    parser.add_argument("--sample_size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--max_plan_steps", type=int, default=8)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    files = _load_traj_files(data_root=str(args.data_root), split=str(args.split))
    sampled = _sample(files, size=int(args.sample_size), seed=int(args.seed))

    experiences: list[Experience] = []
    seen: set[str] = set()
    skipped_empty = 0

    for fp in sampled:
        try:
            obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        except Exception:
            continue
        task_desc = _task_desc(obj)
        task_type = str(obj.get("task_type") or "unknown").strip()
        high = ((obj.get("plan") or {}).get("high_pddl") or [])
        steps: list[str] = []
        for hp in high:
            d = hp.get("discrete_action") or {}
            act, act_args = _normalize_action(d)
            if not act or act == "NoOp":
                continue
            s = _render_step(act, act_args)
            if s:
                steps.append(s)
            if len(steps) >= int(args.max_plan_steps):
                break
        if not steps:
            skipped_empty += 1
            continue
        exp = _build_experience(
            task_desc=str(task_desc),
            task_type=str(task_type),
            steps=steps,
            exp_idx=int(len(experiences)),
        )
        key = canonicalize_experience_text(exp.text)
        if key in seen:
            continue
        seen.add(key)
        experiences.append(exp)
        if len(experiences) >= int(args.limit):
            break

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(
        json.dumps(
            {
                "split": str(args.split),
                "seed": int(args.seed),
                "sampled_files": int(len(sampled)),
                "kept_experiences": int(len(experiences)),
                "skipped_empty": int(skipped_empty),
                "out_json": str(out_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
