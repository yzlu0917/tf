from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, save_experiences  # noqa: E402


def _mk(
    *,
    exp_id: str,
    task_type: str,
    when: list[str],
    then: str,
) -> Experience:
    text = f"EXAMPLE-TEMPLATE: task_type={task_type} | plan: {then}"
    schema = {
        "when": list(when),
        "when_not": ["admissible commands do not support next step"],
        "then": str(then),
        "tags": ["alfworld", "exemplar_template", str(task_type)],
    }
    return Experience(
        text=text,
        source={"dataset": "alfworld", "split": "train_templates"},
        kind="exemplar",
        schema=schema,
        meta={"id": str(exp_id), "task_type": str(task_type), "template": True},
    )


def build_templates() -> list[Experience]:
    out: list[Experience] = []
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_pickplace",
            task_type="pick_and_place_simple",
            when=["task_type: pick_and_place_simple", "goal has put/place + receptacle"],
            then="search <TARGET_OBJ> in likely containers -> take <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_cleanplace",
            task_type="pick_clean_then_place_in_recep",
            when=["task_type: pick_clean_then_place_in_recep", "goal mentions clean/wash/rinse"],
            then="search <TARGET_OBJ> -> take <TARGET_OBJ> -> go to <TARGET_CLEANER> -> clean <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_heatplace",
            task_type="pick_heat_then_place_in_recep",
            when=["task_type: pick_heat_then_place_in_recep", "goal mentions heat/warm/hot"],
            then="search <TARGET_OBJ> -> take <TARGET_OBJ> -> go to <TARGET_HEATER> -> heat <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_coolplace",
            task_type="pick_cool_then_place_in_recep",
            when=["task_type: pick_cool_then_place_in_recep", "goal mentions cool/chill/cold"],
            then="search <TARGET_OBJ> -> take <TARGET_OBJ> -> go to <TARGET_COOLER> -> cool <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_sliceplace",
            task_type="pick_and_place_with_movable_recep",
            when=["task_type: pick_and_place_with_movable_recep", "goal mentions slice/cut"],
            then="search <TARGET_TOOL> -> take <TARGET_TOOL> -> search <TARGET_OBJ> -> slice <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_twoobj",
            task_type="pick_two_obj_and_place",
            when=["task_type: pick_two_obj_and_place", "goal needs two objects"],
            then="search first <TARGET_OBJ> -> take <TARGET_OBJ> -> go to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP> -> repeat for second instance",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_light",
            task_type="look_at_obj_in_light",
            when=["task_type: look_at_obj_in_light", "goal asks to examine object in light"],
            then="search <TARGET_OBJ> -> take <TARGET_OBJ> -> go to <TARGET_LIGHT> -> toggle/use <TARGET_LIGHT> -> look/examine <TARGET_OBJ>",
        )
    )
    out.append(
        _mk(
            exp_id="alfworld_exemplar_template_v1_openfirst",
            task_type="pick_and_place_simple",
            when=["goal requires take/put from receptacle", "target receptacle closed"],
            then="open container first -> take <TARGET_OBJ> -> navigate to <TARGET_RECEP> -> put <TARGET_OBJ> in/on <TARGET_RECEP>",
        )
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_json", type=str, required=True)
    args = p.parse_args()

    exps = build_templates()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, exps)
    print(json.dumps({"kept_experiences": len(exps), "out_json": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
