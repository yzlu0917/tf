from __future__ import annotations

import re


_ACTION_PATTERNS: dict[str, re.Pattern[str]] = {
    # Keep this small and high-precision: it is used for conflict detection and lightweight routing.
    "add": re.compile(r"\b(add|added|plus|sum|total|altogether|combined|in all)\b", flags=re.IGNORECASE),
    "sub": re.compile(
        r"\b(subtract|subtracted|minus|difference|left|remaining|remain|fewer|less|lost|gave away|spent)\b",
        flags=re.IGNORECASE,
    ),
    "mul": re.compile(r"\b(multiply|multiplied|times|product)\b", flags=re.IGNORECASE),
    "div": re.compile(r"\b(divide|divided|quotient)\b", flags=re.IGNORECASE),
    "percent": re.compile(r"(?:%|\bpercent(?:age)?\b|\bdiscount\b|\brate\b|\bincrease\b|\bdecrease\b)", flags=re.IGNORECASE),
    "fraction": re.compile(r"\b(fraction|half|third|quarter|ratio|portion)\b", flags=re.IGNORECASE),
    "geometry": re.compile(r"\b(area|perimeter|volume|radius|diameter)\b", flags=re.IGNORECASE),
    "time": re.compile(r"\b(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b", flags=re.IGNORECASE),
}


def infer_rule_actions(text: str) -> set[str]:
    """Infer a coarse action set from a rule (free-form text).

    This is intentionally conservative: returning an empty set is OK.
    """
    t = str(text)
    out: set[str] = set()
    for name, pat in _ACTION_PATTERNS.items():
        if pat.search(t):
            out.add(name)
    return out


def infer_single_operator(text: str) -> str | None:
    """Infer the single dominant arithmetic operator (add/sub/mul/div), else None."""
    ops = [op for op in ("add", "sub", "mul", "div") if _ACTION_PATTERNS[op].search(str(text))]
    if len(ops) == 1:
        return ops[0]
    return None
