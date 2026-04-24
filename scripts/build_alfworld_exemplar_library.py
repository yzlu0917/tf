from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

import textworld
import textworld.gym
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, canonicalize_experience_text, save_experiences  # noqa: E402


_LOW_INFO_ACTION_PREFIXES = ("look", "inventory", "help", "examine")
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
}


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
    req = textworld.EnvInfos(
        won=True,
        admissible_commands=True,
        policy_commands=True,
        score=True,
        max_score=True,
    )
    env_id = textworld.gym.register_game(
        game_file,
        req,
        max_episode_steps=int(max_steps),
        wrappers=[AlfredDemangler()],
    )
    return textworld.gym.make(env_id)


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


def _obs_key(observation: str, *, max_tokens: int = 16) -> str:
    toks = re.findall(r"[a-zA-Z0-9_]+", str(observation or "").lower())
    kept: list[str] = []
    for t in toks:
        if len(t) < 3 or t in _STOPWORDS:
            continue
        kept.append(t)
        if len(kept) >= int(max_tokens):
            break
    return " ".join(kept)


def _build_experience(
    *,
    goal: str,
    observation: str,
    action: str,
    split: str,
    game_file: str,
    step_idx: int,
    exp_idx: int,
) -> Experience:
    obs_k = _obs_key(observation)
    action = str(action).strip()
    text = f"EXAMPLE: Goal: {goal} | Context: {obs_k} | Best next action: {action}"
    schema = {
        "when": [f"goal: {goal}", f"context tokens: {obs_k}"],
        "when_not": ["action not in admissible commands"],
        "then": f"choose exact admissible action: {action}",
        "tags": ["alfworld", "exemplar", "next_action"],
        "actions": [action],
    }
    return Experience(
        text=text,
        source={"dataset": "alfworld", "split": str(split), "game_file": str(game_file), "step_idx": int(step_idx)},
        kind="exemplar",
        schema=schema,
        meta={"id": f"alfworld_exemplar_v1_{int(exp_idx)}"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/root/.cache/alfworld/json_2.1.1")
    parser.add_argument("--split", type=str, default="train", choices=["train", "valid_seen", "valid_unseen"])
    parser.add_argument("--sample_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--limit", type=int, default=1200)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    all_games = _load_game_files(data_root=str(args.data_root), split=str(args.split))
    games = _sample_games(all_games, size=int(args.sample_size), seed=int(args.seed))

    experiences: list[Experience] = []
    seen: set[str] = set()
    used_games = 0
    skipped_low_info = 0
    skipped_unmatched = 0

    for game_file in tqdm(games, desc=f"build-exemplar-{args.split}"):
        if len(experiences) >= int(args.limit):
            break
        env = _make_env(game_file, max_steps=int(args.max_steps))
        obs, infos = env.reset()
        goal = _extract_task_goal(str(obs))
        used_games += 1
        for step_idx in range(int(args.max_steps)):
            policy_cmds = list(infos.get("policy_commands") or [])
            admissible = list(infos.get("admissible_commands") or [])
            if not policy_cmds:
                break
            action = str(policy_cmds[0]).strip()
            if not action:
                break
            if action.lower().startswith(_LOW_INFO_ACTION_PREFIXES):
                skipped_low_info += 1
            elif action not in admissible:
                skipped_unmatched += 1
            else:
                exp = _build_experience(
                    goal=goal,
                    observation=str(obs),
                    action=action,
                    split=str(args.split),
                    game_file=str(game_file),
                    step_idx=int(step_idx),
                    exp_idx=int(len(experiences)),
                )
                key = canonicalize_experience_text(exp.text)
                if key not in seen:
                    seen.add(key)
                    experiences.append(exp)
                    if len(experiences) >= int(args.limit):
                        break
            obs, _, done, infos = env.step(action)
            if done:
                break
        env.close()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, experiences)
    print(
        json.dumps(
            {
                "split": str(args.split),
                "seed": int(args.seed),
                "sample_games": int(len(games)),
                "used_games": int(used_games),
                "kept_experiences": int(len(experiences)),
                "skipped_low_info": int(skipped_low_info),
                "skipped_unmatched": int(skipped_unmatched),
                "out_json": str(out_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
