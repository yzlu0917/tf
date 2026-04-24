from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, dedup_experiences, load_experiences, save_experiences
from research_tfgrpo.experience_ops import clean_experience_text, ensure_experience_ids, format_experiences_with_ids
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.memory_spec import ExperienceSpec, load_experience_spec, spec_prompt_block
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config


def _chunk(items: list[Any], *, size: int) -> list[list[Any]]:
    if size <= 0:
        return [items]
    return [items[i : i + size] for i in range(0, len(items), size)]


def _as_str_list(x: Any, *, max_items: int | None = None) -> list[str]:
    if not isinstance(x, list):
        return []
    out: list[str] = []
    for item in x:
        s = str(item).strip()
        if not s:
            continue
        out.append(s)
        if max_items is not None and len(out) >= int(max_items):
            break
    return out


def _parse_curated_items(obj: Any) -> list[dict[str, Any]]:
    if not isinstance(obj, list):
        return []
    out: list[dict[str, Any]] = []
    for it in obj:
        if not isinstance(it, dict):
            continue
        exp = str(it.get("experience") or it.get("then") or it.get("text") or "").strip()
        if not exp:
            continue
        row: dict[str, Any] = {"experience": exp}
        for k in ("when", "when_not", "tags"):
            if k in it:
                row[k] = _as_str_list(it.get(k), max_items=None)
        if "kind" in it:
            row["kind"] = str(it.get("kind") or "").strip()
        if "derived_from" in it:
            row["derived_from"] = _as_str_list(it.get("derived_from"), max_items=None)
        out.append(row)
    return out


def _curate_chunk(
    curator: RemoteChatLLM,
    *,
    domain: str,
    chunk_text: str,
    coverage_hints: list[str] | None,
    min_out: int | None,
    max_out: int,
    max_words: int,
    spec: ExperienceSpec,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> list[dict[str, Any]]:
    coverage = [str(x).strip() for x in (coverage_hints or []) if str(x).strip()]
    out_range = f"up to {int(max_out)}"
    if min_out is not None and int(min_out) > 0:
        out_range = f"between {int(min_out)} and {int(max_out)}"

    spec_for_prompt = spec.with_overrides(max_words=int(max_words))
    rules = spec_prompt_block(spec_for_prompt)
    parts: list[str] = [
        f"You are curating a noisy experience library for {domain}.\n"
        "The input contains duplicates, fragments, and occasionally toxic/non-instructional text.\n\n"
        "Task: produce a compact set of high-quality, generalizable experiences in a structured schema.\n"
        f"Output a JSON list (no Markdown) of {out_range} objects. Each object MUST have:\n"
        '- "experience": guideline text satisfying:\n'
        f"{rules}\n"
        "Optional fields:\n"
        '- "when": 1-3 short applicability cues (strings)\n'
        '- "when_not": 0-2 short non-applicability cues (strings)\n'
        '- "tags": 0-5 short tags (strings)\n'
        '- "derived_from": list of raw experience IDs that inspired this item\n\n'
        "Guidelines:\n"
        "- Prefer merging near-duplicates into a more general rule.\n"
        "- Prefer diverse coverage; avoid producing many near-identical 'verify calculations' items.\n"
        "- Avoid copying question-specific numbers/entities; keep it reusable.\n"
        "- If an input item is junk (e.g., only digits/currency/meta), simply ignore it.\n\n"
    ]
    if coverage:
        parts.append("Coverage hints (aim to include across the set): " + ", ".join(coverage) + "\n\n")
    parts.append("Return ONLY the JSON list.\n\n")
    parts.append(f"<raw_experiences>\n{chunk_text}\n</raw_experiences>\n")
    prompt = "".join(parts)

    messages = [
        {"role": "system", "content": "You output strict JSON only."},
        {"role": "user", "content": prompt},
    ]
    text = curator.chat(messages=messages, max_tokens=int(max_tokens), temperature=float(temperature), top_p=float(top_p))
    obj = extract_json_from_text(text)
    items = _parse_curated_items(obj)
    return items


def _items_to_experiences(
    items: list[dict[str, Any]],
    *,
    source: dict,
    default_kind: str,
    max_words: int,
    spec: ExperienceSpec,
) -> list[Experience]:
    out: list[Experience] = []
    for it in items:
        raw = str(it.get("experience") or "").strip()
        cleaned = clean_experience_text(raw, max_words=int(max_words), eqg=None, spec=spec)
        if cleaned is None:
            continue
        when = _as_str_list(it.get("when"), max_items=3)
        when_not = _as_str_list(it.get("when_not"), max_items=2)
        tags = _as_str_list(it.get("tags"), max_items=8)
        kind = str(it.get("kind") or "").strip() or str(default_kind)
        schema: dict[str, Any] = {"then": cleaned}
        if when:
            schema["when"] = list(when)
        if when_not:
            schema["when_not"] = list(when_not)
        if tags:
            schema["tags"] = list(tags)

        meta: dict[str, Any] = {}
        derived = _as_str_list(it.get("derived_from"), max_items=None)
        if derived:
            meta["derived_from"] = list(derived)

        out.append(
            Experience(
                text=cleaned,
                source=dict(source),
                kind=kind,
                schema=schema,
                tags=(tags or None),
                meta=meta,
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--work_dir", type=str, default=None, help="Directory for intermediate artifacts (default: out_json parent).")

    parser.add_argument("--domain", type=str, default="reasoning tasks", help="Short domain string passed to the curator prompt.")
    parser.add_argument(
        "--coverage_hint",
        type=str,
        action="append",
        default=None,
        help="Optional coverage hints (repeatable) to encourage diversity in curated experiences.",
    )
    parser.add_argument("--default_kind", type=str, default="rule", choices=["rule", "exemplar", "unknown"])
    parser.add_argument("--max_words", type=int, default=32)
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")

    parser.add_argument("--stage1_chunk_size", type=int, default=80)
    parser.add_argument("--stage1_max_out", type=int, default=10)
    parser.add_argument("--stage1_max_tokens", type=int, default=1200)

    parser.add_argument(
        "--stage2",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a second reduction pass over stage1 outputs (enabled by default).",
    )
    parser.add_argument("--stage2_min_out", type=int, default=50, help="Only used when --stage2: request at least this many outputs.")
    parser.add_argument("--stage2_max_out", type=int, default=80)
    parser.add_argument("--stage2_max_tokens", type=int, default=1600)

    parser.add_argument("--curator_profile", type=str, required=True)
    parser.add_argument("--curator_config", type=str, default="config.yaml")
    parser.add_argument("--curator_temperature", type=float, default=0.0)
    parser.add_argument("--curator_top_p", type=float, default=1.0)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    work_dir = Path(args.work_dir) if args.work_dir else out_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    curator_cfg = load_remote_llm_config(args.curator_config, profile=str(args.curator_profile))
    curator = RemoteChatLLM(curator_cfg)
    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    raw = load_experiences(in_path)
    raw = [e for e in raw if str(e.text or "").strip() and not bool((e.meta or {}).get("disabled"))]
    raw = ensure_experience_ids(raw)

    chunks = _chunk(raw, size=int(args.stage1_chunk_size))
    stage1_items: list[dict[str, Any]] = []
    for i, ch in enumerate(chunks, start=1):
        chunk_text = format_experiences_with_ids(ch, include_disabled=False)
        items: list[dict[str, Any]] = []
        try:
            items = _curate_chunk(
                curator,
                domain=str(args.domain),
                chunk_text=chunk_text,
                coverage_hints=list(args.coverage_hint or []),
                min_out=None,
                max_out=int(args.stage1_max_out),
                max_words=int(args.max_words),
                spec=spec,
                temperature=float(args.curator_temperature),
                top_p=float(args.curator_top_p),
                max_tokens=int(args.stage1_max_tokens),
            )
        except Exception as e:
            print(json.dumps({"stage": 1, "chunk": i, "error": str(e)[:200]}, ensure_ascii=False), flush=True)
        stage1_items.extend(items)
        print(json.dumps({"stage": 1, "chunk": i, "n_raw": len(ch), "n_out": len(items)}, ensure_ascii=False), flush=True)

    stage1_exps = _items_to_experiences(
        stage1_items,
        source={"stage": "curate_stage1", "curator_profile": str(args.curator_profile)},
        default_kind=str(args.default_kind),
        max_words=int(args.max_words),
        spec=spec,
    )
    stage1_exps = dedup_experiences(stage1_exps, similarity_threshold=0.92)
    stage1_path = work_dir / (out_path.stem + ".stage1.json")
    save_experiences(stage1_path, ensure_experience_ids(stage1_exps))
    print(json.dumps({"stage": 1, "out_json": str(stage1_path), "n": len(stage1_exps)}, ensure_ascii=False), flush=True)

    final_exps = list(stage1_exps)
    if bool(args.stage2) and stage1_exps:
        stage1_block = format_experiences_with_ids(ensure_experience_ids(stage1_exps), include_disabled=False)
        try:
            stage2_items = _curate_chunk(
                curator,
                domain=str(args.domain),
                chunk_text=stage1_block,
                coverage_hints=list(args.coverage_hint or []),
                min_out=int(args.stage2_min_out) if int(args.stage2_min_out) > 0 else None,
                max_out=int(args.stage2_max_out),
                max_words=int(args.max_words),
                spec=spec,
                temperature=float(args.curator_temperature),
                top_p=float(args.curator_top_p),
                max_tokens=int(args.stage2_max_tokens),
            )
            stage2_exps = _items_to_experiences(
                stage2_items,
                source={"stage": "curate_stage2", "curator_profile": str(args.curator_profile)},
                default_kind=str(args.default_kind),
                max_words=int(args.max_words),
                spec=spec,
            )
            stage2_exps = dedup_experiences(stage2_exps, similarity_threshold=0.92)

            if stage2_exps:
                final_exps = stage2_exps
                stage2_path = work_dir / (out_path.stem + ".stage2.json")
                save_experiences(stage2_path, ensure_experience_ids(stage2_exps))
                print(json.dumps({"stage": 2, "out_json": str(stage2_path), "n": len(stage2_exps)}, ensure_ascii=False), flush=True)
            else:
                print(json.dumps({"stage": 2, "warning": "empty_output_fallback_to_stage1"}, ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({"stage": 2, "warning": "stage2_failed_fallback_to_stage1", "error": str(e)[:200]}, ensure_ascii=False), flush=True)

    final_exps = ensure_experience_ids(final_exps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, final_exps)

    summary = {
        "in_json": str(in_path),
        "out_json": str(out_path),
        "work_dir": str(work_dir),
        "n_raw": int(len(raw)),
        "n_stage1": int(len(stage1_exps)),
        "n_final": int(len(final_exps)),
        "curator_profile": str(args.curator_profile),
        "max_words": int(args.max_words),
        "chunk_size": int(args.stage1_chunk_size),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
