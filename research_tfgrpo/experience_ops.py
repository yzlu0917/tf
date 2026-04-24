from __future__ import annotations

import dataclasses
import re
from typing import Any

from .eqg import EQGConfig, apply_eqg
from .experience import Experience, canonicalize_experience_text


_ID_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def experience_id(exp: Experience) -> str | None:
    raw = (exp.meta or {}).get("id")
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def ensure_experience_ids(experiences: list[Experience], *, prefix: str = "E") -> list[Experience]:
    seen: set[str] = set()
    max_n = 0
    for e in experiences:
        eid = experience_id(e)
        if not eid:
            continue
        m = _ID_RE.match(eid)
        if not m:
            continue
        if m.group(1).upper() != str(prefix).upper():
            continue
        try:
            max_n = max(max_n, int(m.group(2)))
        except Exception:
            continue

    out: list[Experience] = []
    for e in experiences:
        eid = experience_id(e)
        if eid and eid not in seen:
            seen.add(eid)
            out.append(e)
            continue
        # Assign a new ID for missing or duplicated entries.
        max_n += 1
        new_id = f"{prefix}{max_n}"
        seen.add(new_id)
        meta = dict(e.meta or {})
        meta["id"] = new_id
        out.append(dataclasses.replace(e, meta=meta))
    return out


def format_experiences_with_ids(
    experiences: list[Experience],
    *,
    max_exps: int | None = None,
    include_disabled: bool = False,
) -> str:
    exps = list(experiences)
    if not include_disabled:
        exps = [e for e in exps if not bool((e.meta or {}).get("disabled"))]
    if max_exps is not None and int(max_exps) > 0:
        exps = exps[-int(max_exps) :]
    lines: list[str] = []
    for e in exps:
        eid = experience_id(e) or "E?"
        schema = e.schema if isinstance(e.schema, dict) else {}
        when = schema.get("when")
        when_not = schema.get("when_not")
        tags = schema.get("tags")
        parts = [f"DO: {e.text}"]
        if isinstance(when, list) and when:
            parts.append("WHEN: " + "; ".join(str(x).strip() for x in when if str(x).strip()))
        if isinstance(when_not, list) and when_not:
            parts.append("NOT: " + "; ".join(str(x).strip() for x in when_not if str(x).strip()))
        if isinstance(tags, list) and tags:
            parts.append("TAGS: " + ", ".join(str(x).strip() for x in tags if str(x).strip()))
        lines.append(f"- {eid}: " + " | ".join(parts))
    return "\n".join(lines).strip() if lines else "(none)"


def clean_experience_text(
    text: str,
    *,
    max_words: int = 32,
    eqg: EQGConfig | None = None,
    spec: "ExperienceSpec | None" = None,
    question: str | None = None,
) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return None

    if spec is not None:
        # Spec-based validation is the default path for "no hardcode" memory: it is configurable and
        # avoids English-specific heuristics like requiring a verb start.
        from .memory_spec import ExperienceSpec, validate_experience_text

        spec_obj: ExperienceSpec = spec
        if max_words is not None and int(max_words) > 0 and (spec_obj.max_words is None or int(spec_obj.max_words) != int(max_words)):
            spec_obj = spec_obj.with_overrides(max_words=int(max_words))

        cand = raw
        if eqg is not None:
            cand = apply_eqg(cand, eqg)
            if cand is None:
                return None
        return validate_experience_text(cand, spec=spec_obj, question=question)

    if eqg is None:
        t = raw
        if t.startswith("- "):
            t = t[2:].strip()
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            return None
        if t[-1] not in ".!?":
            t = t + "."
    else:
        t = apply_eqg(raw, eqg)
        if t is None:
            return None
    words = [w for w in t.replace("\n", " ").split(" ") if w.strip()]
    if max_words is not None and int(max_words) > 0 and len(words) > int(max_words):
        return None
    return t


def apply_revision_ops(
    experiences: list[Experience],
    ops: list[dict[str, Any]],
    *,
    source: dict,
    default_kind: str = "rule",
    max_words: int = 32,
    eqg: EQGConfig | None = None,
    spec: "ExperienceSpec | None" = None,
    question: str | None = None,
) -> tuple[list[Experience], dict[str, int]]:
    """Apply a list of {add,modify,delete,merge} operations to an experience list.

    Deletions are implemented as `meta.disabled=True` (kept for audit but excluded from injection/retrieval).
    """

    exps = ensure_experience_ids(list(experiences))
    id_to_idx: dict[str, int] = {}
    for i, e in enumerate(exps):
        eid = experience_id(e)
        if eid:
            id_to_idx[eid] = i

    stats = {"add": 0, "modify": 0, "delete": 0, "merge": 0, "drop_invalid": 0, "unknown": 0, "miss": 0}

    def _normalize_id(raw: Any) -> str | None:
        if raw is None:
            return None
        s = str(raw).strip()
        if not s:
            return None
        return s

    def _disable(e: Experience) -> Experience:
        meta = dict(e.meta or {})
        meta["disabled"] = True
        return dataclasses.replace(e, meta=meta)

    def _parse_str_list(raw: Any) -> list[str]:
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        for x in raw:
            s = str(x).strip()
            if s:
                out.append(s)
        return out

    def _extract_applicability(op: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
        when = op.get("when")
        when_not = op.get("when_not")
        tags = op.get("tags")

        app = op.get("applicability")
        if isinstance(app, dict):
            when = app.get("when", when)
            when_not = app.get("when_not", when_not)
            tags = app.get("tags", tags)

        return _parse_str_list(when), _parse_str_list(when_not), _parse_str_list(tags)

    def _add_new(text: str, *, op: dict[str, Any] | None = None) -> Experience | None:
        cleaned = clean_experience_text(text, max_words=max_words, eqg=eqg, spec=spec, question=question)
        if cleaned is None:
            stats["drop_invalid"] += 1
            return None

        when, when_not, tags = _extract_applicability(op or {})

        schema = {"then": cleaned}
        if when:
            schema["when"] = when
        if when_not:
            schema["when_not"] = when_not
        if tags:
            schema["tags"] = tags
        return Experience(
            text=cleaned,
            source=dict(source),
            kind=str(default_kind or "rule"),
            schema=schema,
            tags=(tags or None),
            meta={},
        )

    for op in ops:
        if not isinstance(op, dict):
            stats["unknown"] += 1
            continue
        option = str(op.get("option") or "").strip().lower()
        if option == "add":
            exp_text = str(op.get("experience") or "").strip()
            new = _add_new(exp_text, op=op)
            if new is None:
                continue
            exps.append(new)
            exps = ensure_experience_ids(exps)
            id_to_idx = {experience_id(e): i for i, e in enumerate(exps) if experience_id(e)}
            stats["add"] += 1
            continue

        if option == "modify":
            target = _normalize_id(op.get("modified_from") or op.get("id") or op.get("target_id"))
            if not target or target not in id_to_idx:
                stats["miss"] += 1
                continue
            exp_text = str(op.get("experience") or "").strip()
            cleaned = clean_experience_text(exp_text, max_words=max_words, eqg=eqg, spec=spec, question=question)
            if cleaned is None:
                stats["drop_invalid"] += 1
                continue
            i = int(id_to_idx[target])
            old = exps[i]
            schema = dict(old.schema or {})
            if schema.get("then") is not None:
                schema["then"] = cleaned
            else:
                schema = {"then": cleaned}

            op_when, op_when_not, op_tags = _extract_applicability(op)
            when = op_when or _parse_str_list(schema.get("when")) or _parse_str_list((old.schema or {}).get("when"))
            when_not = op_when_not or _parse_str_list(schema.get("when_not")) or _parse_str_list((old.schema or {}).get("when_not"))
            tags = op_tags or list(old.tags or _parse_str_list(schema.get("tags")) or _parse_str_list((old.schema or {}).get("tags")))

            if when:
                schema["when"] = list(when)
            if when_not:
                schema["when_not"] = list(when_not)
            if tags:
                schema["tags"] = list(tags)

            exps[i] = dataclasses.replace(old, text=cleaned, schema=schema, tags=(list(tags) or None))
            stats["modify"] += 1
            continue

        if option == "delete":
            target = _normalize_id(op.get("delete_id") or op.get("id") or op.get("target_id"))
            if not target or target not in id_to_idx:
                stats["miss"] += 1
                continue
            i = int(id_to_idx[target])
            exps[i] = _disable(exps[i])
            stats["delete"] += 1
            continue

        if option == "merge":
            merged_from = op.get("merged_from")
            if not isinstance(merged_from, list) or len(merged_from) < 2:
                stats["unknown"] += 1
                continue
            ids = [_normalize_id(x) for x in merged_from]
            ids = [x for x in ids if x and x in id_to_idx]
            if len(ids) < 2:
                stats["miss"] += 1
                continue
            exp_text = str(op.get("experience") or "").strip()
            new = _add_new(exp_text, op=op)
            if new is None:
                continue
            exps.append(new)
            for tid in ids:
                exps[int(id_to_idx[tid])] = _disable(exps[int(id_to_idx[tid])])
            exps = ensure_experience_ids(exps)
            id_to_idx = {experience_id(e): i for i, e in enumerate(exps) if experience_id(e)}
            stats["merge"] += 1
            continue

        stats["unknown"] += 1

    # Light dedup across active experiences only (keep disabled for audit).
    active: list[Experience] = [e for e in exps if not bool((e.meta or {}).get("disabled"))]
    disabled: list[Experience] = [e for e in exps if bool((e.meta or {}).get("disabled"))]
    deduped: list[Experience] = []
    seen: set[str] = set()
    for e in active:
        key = canonicalize_experience_text(e.text)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(e)
    return ensure_experience_ids(deduped + disabled), stats
