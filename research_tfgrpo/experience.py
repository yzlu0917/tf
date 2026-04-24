from __future__ import annotations

import dataclasses
import difflib
import json
import re
from dataclasses import field
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Experience:
    text: str
    source: dict
    # Optional metadata for schema-aware routing / governance.
    kind: str = "rule"  # rule|exemplar|unknown
    # "schema" can store structured representations, e.g. {"if_triggers":[...], "then":"..."}.
    schema: dict | None = None
    # Precomputed lightweight match signals (optional; can be derived from text).
    tags: list[str] | None = None
    triggers: list[str] | None = None
    # Arbitrary extra fields (kept when loading/saving).
    meta: dict = field(default_factory=dict)


_WS_RE = re.compile(r"\s+")


def canonicalize_experience_text(text: str) -> str:
    t = text.strip()
    if t.startswith("- "):
        t = t[2:].strip()
    t = _WS_RE.sub(" ", t)
    return t.lower()


def experience_index_text(exp: Experience) -> str:
    """Text used for retrieval/routing (can be richer than the injected surface form)."""

    parts: list[str] = []
    base = str(exp.text or "").strip()
    if base:
        parts.append(base)

    schema = exp.schema if isinstance(exp.schema, dict) else None
    if schema:
        then = str(schema.get("then") or "").strip()
        if then and then != base:
            parts.append(then)
        for key in ("when", "when_not", "tags", "if_triggers", "actions"):
            raw = schema.get(key)
            if not isinstance(raw, list) or not raw:
                continue
            vals = [str(x).strip() for x in raw if str(x).strip()]
            if vals:
                parts.append(f"{key}: " + " ".join(vals))

    if exp.tags and not (schema and isinstance(schema.get("tags"), list)):
        parts.append("tags: " + " ".join(str(x).strip() for x in exp.tags if str(x).strip()))
    if exp.triggers and not (schema and isinstance(schema.get("if_triggers"), list)):
        parts.append("if_triggers: " + " ".join(str(x).strip() for x in exp.triggers if str(x).strip()))

    return "\n".join(parts).strip()


def format_schema_v1(exp: Experience, *, max_when: int = 3, max_when_not: int = 2) -> str:
    """Render a schema-aware experience for prompt injection (human-readable, model-readable)."""

    schema = exp.schema if isinstance(exp.schema, dict) else {}
    then = str(schema.get("then") or exp.text or "").strip()
    if not then:
        then = str(exp.text or "").strip()
    when = schema.get("when")
    when_not = schema.get("when_not")

    when_items = [str(x).strip() for x in when] if isinstance(when, list) else []
    when_items = [x for x in when_items if x]
    when_not_items = [str(x).strip() for x in when_not] if isinstance(when_not, list) else []
    when_not_items = [x for x in when_not_items if x]

    parts: list[str] = []
    if when_items:
        parts.append("WHEN " + "; ".join(when_items[: int(max_when)]))
    if when_not_items:
        parts.append("NOT " + "; ".join(when_not_items[: int(max_when_not)]))
    parts.append("DO " + then)
    return " | ".join(parts).strip()


def save_experiences(path: str | Path, experiences: list[Experience]) -> None:
    data: list[dict] = []
    for e in experiences:
        row = {"text": e.text, "source": e.source}
        if e.kind and e.kind != "rule":
            row["kind"] = e.kind
        if e.schema:
            row["schema"] = e.schema
        if e.tags:
            row["tags"] = list(e.tags)
        if e.triggers:
            row["triggers"] = list(e.triggers)
        if e.meta:
            row["meta"] = e.meta
        data.append(row)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_experiences(path: str | Path) -> list[Experience]:
    p = Path(path)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out: list[Experience] = []
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON list: {p}")
    for item in data:
        # Back-compat: allow plain strings.
        if isinstance(item, str):
            out.append(Experience(text=item, source={}, kind=_infer_kind(item)))
            continue
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        source = item.get("source", {}) if isinstance(item.get("source", {}), dict) else {}
        kind = str(item.get("kind", "")).strip() or _infer_kind(text)
        schema = item.get("schema")
        tags = item.get("tags")
        triggers = item.get("triggers")
        meta = item.get("meta", {})
        if meta is None or not isinstance(meta, dict):
            meta = {}
        out.append(
            Experience(
                text=text,
                source=source,
                kind=kind,
                schema=schema if isinstance(schema, dict) else None,
                tags=[str(x) for x in tags] if isinstance(tags, list) else None,
                triggers=[str(x) for x in triggers] if isinstance(triggers, list) else None,
                meta=meta,
            )
        )
    return out


def _infer_kind(text: str) -> str:
    t = str(text).lstrip()
    if t.upper().startswith("EXAMPLE:"):
        return "exemplar"
    return "rule"


def experience_triggers(exp: Experience) -> set[str]:
    if exp.triggers:
        return {str(x).strip() for x in exp.triggers if str(x).strip()}
    if isinstance(exp.schema, dict):
        raw = exp.schema.get("if_triggers")
        if isinstance(raw, list):
            return {str(x).strip() for x in raw if str(x).strip()}
    # Fallback: derive from text.
    from .triggers import extract_triggers

    return extract_triggers(exp.text)


def experience_tags(exp: Experience) -> set[str]:
    if exp.tags:
        return {str(x).strip() for x in exp.tags if str(x).strip()}
    if isinstance(exp.schema, dict):
        raw = exp.schema.get("tags")
        if isinstance(raw, list):
            return {str(x).strip() for x in raw if str(x).strip()}
    from .tags import extract_tags

    return extract_tags(exp.text)


def dedup_experiences(experiences: list[Experience], *, similarity_threshold: float = 0.92) -> list[Experience]:
    kept: list[Experience] = []
    for exp in experiences:
        exp_text = exp.text.strip()
        if not exp_text:
            continue
        duplicate = False
        for prev in kept:
            ratio = difflib.SequenceMatcher(a=prev.text, b=exp_text).ratio()
            if ratio >= similarity_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(dataclasses.replace(exp, text=exp_text))
    return kept
