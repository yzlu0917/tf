from __future__ import annotations

import re


_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    # Keep tags coarse and fairly specific: they act as lightweight "triggers" to avoid
    # injecting highly specific experiences into mismatched questions.
    "money": re.compile(
        r"\b(cost|costs|price|prices|pay|paid|payment|fee|fees|rent|tax|taxes|interest|profit|loss|dollar|dollars)\b",
        flags=re.IGNORECASE,
    ),
    "percent": re.compile(r"(?:%|\bpercent(?:age)?\b|\bdiscount\b|\brate\b|\bincrease\b|\bdecrease\b)", flags=re.IGNORECASE),
    "time": re.compile(r"\b(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b", flags=re.IGNORECASE),
    "distance": re.compile(
        r"\b(mile|miles|kilometer|kilometers|km|meter|meters|distance|speed)\b", flags=re.IGNORECASE
    ),
    "fraction": re.compile(r"\b(fraction|half|third|quarter|ratio|portion)\b", flags=re.IGNORECASE),
    "geometry": re.compile(r"\b(area|perimeter|volume)\b", flags=re.IGNORECASE),
    "age": re.compile(r"\b(age|older|younger)\b", flags=re.IGNORECASE),
}


def extract_tags(text: str) -> set[str]:
    t = str(text)
    tags: set[str] = set()
    for name, pat in _TAG_PATTERNS.items():
        if pat.search(t):
            tags.add(name)
    return tags


def allow_doc_for_query(*, doc_tags: set[str], query_tags: set[str]) -> bool:
    # Generic experiences (no tags) are always allowed.
    if not doc_tags:
        return True
    # If the query has no tags, avoid injecting highly-specific experiences by default.
    if not query_tags:
        return False
    return bool(doc_tags & query_tags)

