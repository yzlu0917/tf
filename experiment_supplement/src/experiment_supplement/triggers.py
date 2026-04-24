from __future__ import annotations

import re


_TRIGGER_PATTERNS: dict[str, re.Pattern[str]] = {
    # Reuse coarse domain triggers and add arithmetic-operation triggers.
    "money": re.compile(
        r"\b(cost|costs|price|prices|pay|paid|payment|fee|fees|rent|tax|taxes|interest|profit|loss|dollar|dollars|cent|cents)\b|[$¥€£]",
        flags=re.IGNORECASE,
    ),
    "percent": re.compile(
        r"(?:%|\bpercent(?:age)?\b|\bdiscount\b|\brate\b|\bincrease\b|\bdecrease\b)",
        flags=re.IGNORECASE,
    ),
    "time": re.compile(
        r"\b(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b",
        flags=re.IGNORECASE,
    ),
    "distance": re.compile(
        r"\b(mile|miles|kilometer|kilometers|km|meter|meters|distance|speed)\b",
        flags=re.IGNORECASE,
    ),
    "fraction": re.compile(r"\b(fraction|half|third|quarter|ratio|portion)\b", flags=re.IGNORECASE),
    "geometry": re.compile(
        r"\b(area|perimeter|volume|length|width|height|radius|diameter)\b",
        flags=re.IGNORECASE,
    ),
    "age": re.compile(r"\b(age|older|younger)\b", flags=re.IGNORECASE),
    "add": re.compile(r"\b(add|added|plus|sum|total|altogether|combined|in all)\b", flags=re.IGNORECASE),
    "sub": re.compile(
        r"\b(subtract|subtracted|minus|left|remaining|remain|difference|fewer|less|decrease|deleted|lost|gave away|spent)\b",
        flags=re.IGNORECASE,
    ),
    "mul": re.compile(r"\b(multiply|multiplied|times)\b", flags=re.IGNORECASE),
    "div": re.compile(r"\b(divide|divided|split|shared|equally)\b", flags=re.IGNORECASE),
    "rate": re.compile(r"\b(each|every|per)\b", flags=re.IGNORECASE),
}


def extract_triggers(text: str) -> set[str]:
    t = str(text)
    out: set[str] = set()
    for name, pat in _TRIGGER_PATTERNS.items():
        if pat.search(t):
            out.add(name)
    return out


def allow_doc_for_query(*, doc_triggers: set[str], query_triggers: set[str], mode: str = "loose") -> bool:
    """Trigger-based lightweight applicability check.

    mode:
      - loose: allow generic docs; allow triggered docs only if query has overlapping triggers.
      - strict: require overlap for all docs (generic docs are rejected).
    """

    if mode not in {"loose", "strict"}:
        raise ValueError(f"unknown mode: {mode}")

    if mode == "strict":
        return bool(doc_triggers & query_triggers)

    # loose mode
    if not doc_triggers:
        return True
    if not query_triggers:
        return False
    return bool(doc_triggers & query_triggers)


def filter_ranked_by_triggers(
    ranked: list[int],
    *,
    doc_triggers: list[set[str]],
    query_triggers: set[str],
    mode: str = "loose",
    k: int | None = None,
    backfill: bool = False,
) -> list[int]:
    """Filter a ranked list of doc indices by trigger overlap.

    If `backfill=True` and `k` is provided, this will append unfiltered docs (in original order)
    until at least `k` items are returned. This is a best-effort, compute-free way to make
    trigger filtering less aggressive in-domain.
    """

    filtered = [
        i
        for i in ranked
        if allow_doc_for_query(doc_triggers=doc_triggers[i], query_triggers=query_triggers, mode=mode)
    ]
    if not backfill or k is None or int(k) <= 0 or len(filtered) >= int(k):
        return filtered

    seen = set(filtered)
    for i in ranked:
        if i in seen:
            continue
        filtered.append(i)
        seen.add(i)
        if len(filtered) >= int(k):
            break
    return filtered


def format_if_then(text: str, triggers: set[str]) -> str:
    t = str(text).strip()
    if not triggers:
        return t
    cond = ", ".join(sorted(triggers))
    return f"IF ({cond}) THEN: {t}"


def trigger_names() -> list[str]:
    """Return known trigger names (stable ordering)."""
    return sorted(_TRIGGER_PATTERNS.keys())
