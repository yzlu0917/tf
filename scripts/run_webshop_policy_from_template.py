from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _cli_arg_names(eval_script: Path) -> set[str]:
    proc = subprocess.run(
        [sys.executable, str(eval_script), "--help"],
        check=True,
        text=True,
        capture_output=True,
    )
    text = proc.stdout
    return set(re.findall(r"--([a-zA-Z0-9_]+)", text))


def _as_cli_parts(key: str, value: Any) -> list[str]:
    flag = f"--{key}"
    if isinstance(value, bool):
        return [flag] if value else []
    if isinstance(value, list):
        if key == "goal_indices":
            if not value:
                return []
            joined = ",".join(str(int(x)) for x in value)
            return [f"{flag}={joined}"]
        return []
    if value is None:
        return []
    # Use --key=value form so negative numeric values are never misparsed as flags.
    return [f"{flag}={value}"]


def _parse_scalar(text: str) -> Any:
    s = str(text).strip()
    lo = s.lower()
    if lo == "true":
        return True
    if lo == "false":
        return False
    if lo == "null":
        return None
    if re.fullmatch(r"[+-]?[0-9]+", s):
        try:
            return int(s)
        except Exception:
            pass
    if re.fullmatch(r"[+-]?([0-9]*\.[0-9]+|[0-9]+\.[0-9]*)([eE][+-]?[0-9]+)?", s) or re.fullmatch(
        r"[+-]?[0-9]+([eE][+-]?[0-9]+)",
        s,
    ):
        try:
            return float(s)
        except Exception:
            pass
    return s


def _parse_overrides(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"invalid --set '{raw}', expected key=value")
        key, val = raw.split("=", 1)
        k = key.strip()
        if not k:
            raise ValueError(f"invalid --set '{raw}', empty key")
        out[k] = _parse_scalar(val)
    return out


def _build_command(
    *,
    template: dict[str, Any],
    overrides: dict[str, Any],
    eval_script: Path,
    model_path: str,
    out_json: Path,
    seed: int,
    rule_json: str | None,
    exemplar_json: str | None,
    error_json: str | None,
    goal_indices: list[int] | None,
) -> list[str]:
    cli_names = _cli_arg_names(eval_script)
    # These keys are artifacts/log payload, not input args.
    skip_keys = {"rows", "summary", "banks", "dataset", "seed", "goal_indices"}
    merged = dict(template)
    merged.update(overrides)
    cmd: list[str] = [sys.executable, str(eval_script), "--model_path", model_path, "--seed", str(int(seed))]
    for k, v in merged.items():
        if k in skip_keys:
            continue
        if k not in cli_names:
            continue
        cmd.extend(_as_cli_parts(k, v))

    # Force eval100 fixed protocol by template; only override banks/model/seed/out/goal_indices.
    if rule_json:
        cmd.append(f"--rule_experiences_json={rule_json}")
    if exemplar_json:
        cmd.append(f"--exemplar_experiences_json={exemplar_json}")
    if error_json:
        cmd.append(f"--error_experiences_json={error_json}")
    if goal_indices is not None:
        cmd.append(f"--goal_indices={','.join(str(int(x)) for x in goal_indices)}")
    cmd.append(f"--out_json={out_json}")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_script", type=str, default="scripts/eval_webshop_agent_conf_gate.py")
    parser.add_argument("--template_json", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="6,7,8")
    parser.add_argument("--rule_json", type=str, default=None)
    parser.add_argument("--exemplar_json", type=str, default=None)
    parser.add_argument("--error_json", type=str, default=None)
    parser.add_argument(
        "--goal_indices_json",
        type=str,
        default=None,
        help="Optional JSON map seed->goal_indices list to enforce same-goals across policies.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Optional template override(s) as key=value. Repeatable.",
    )
    parser.add_argument("--out_json_template", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true", default=False)
    args = parser.parse_args()

    eval_script = Path(args.eval_script)
    template_path = Path(args.template_json)
    template = _read_json(template_path)
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]

    goal_map: dict[str, list[int]] = {}
    if args.goal_indices_json:
        goal_map = _read_json(Path(args.goal_indices_json))
    overrides = _parse_overrides(list(args.set or []))

    for seed in seeds:
        out_json = Path(str(args.out_json_template).replace("{seed}", str(seed)))
        out_json.parent.mkdir(parents=True, exist_ok=True)
        goal_indices = goal_map.get(str(seed)) if goal_map else None
        cmd = _build_command(
            template=template,
            overrides=overrides,
            eval_script=eval_script,
            model_path=args.model_path,
            out_json=out_json,
            seed=seed,
            rule_json=args.rule_json,
            exemplar_json=args.exemplar_json,
            error_json=args.error_json,
            goal_indices=goal_indices,
        )
        print("RUN", " ".join(cmd))
        if args.dry_run:
            continue
        subprocess.run(cmd, check=True)
        print(f"DONE seed={seed} -> {out_json}")


if __name__ == "__main__":
    main()
