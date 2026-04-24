from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, experience_tags, experience_triggers, load_experiences, save_experiences
from research_tfgrpo.experience_schema import infer_rule_actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument(
        "--schema",
        type=str,
        default="if_then_v2",
        choices=["none", "if_then_v2"],
        help="Attach a lightweight structured schema to each experience.",
    )
    parser.add_argument(
        "--keep_existing",
        action="store_true",
        default=True,
        help="Keep existing kind/tags/triggers/schema fields if present; otherwise infer/compute.",
    )
    args = parser.parse_args()

    raw = load_experiences(args.in_json)
    out: list[Experience] = []
    for e in raw:
        kind = e.kind
        tags = list(e.tags) if (args.keep_existing and e.tags) else sorted(experience_tags(e))
        triggers = list(e.triggers) if (args.keep_existing and e.triggers) else sorted(experience_triggers(e))

        schema = e.schema if (args.keep_existing and isinstance(e.schema, dict)) else None
        if str(args.schema) == "if_then_v2":
            if kind == "rule":
                schema = dict(schema or {})
                schema.setdefault("format", "if_then_v2")
                schema["then"] = str(schema.get("then") or e.text)
                if triggers:
                    schema["if_triggers"] = list(triggers)
                if tags:
                    schema["tags"] = list(tags)
                actions = sorted(infer_rule_actions(e.text))
                if actions:
                    schema["actions"] = actions
            else:
                # Exemplars are already structured as "EXAMPLE: ..." single-line entries; keep as-is.
                schema = dict(schema or {})
                schema.setdefault("format", "exemplar_v1")

        out.append(
            Experience(
                text=e.text,
                source=e.source,
                kind=kind,
                tags=tags or None,
                triggers=triggers or None,
                schema=schema,
                meta=e.meta,
            )
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, out)
    print(json.dumps({"in": args.in_json, "out": str(out_path), "n": len(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
