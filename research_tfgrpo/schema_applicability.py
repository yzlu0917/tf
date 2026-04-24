from __future__ import annotations

import re

from .experience import Experience


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase alnum token normalization (stable, lightweight, language-agnostic-ish)."""

    toks = _TOKEN_RE.findall(str(text or "").lower())
    return " ".join(toks).strip()


def prepare_query(query: str) -> tuple[str, set[str]]:
    norm = normalize_text(query)
    return norm, set(norm.split())


def _cue_keywords(cue: str, *, min_token_len: int) -> set[str]:
    toks = [t for t in _TOKEN_RE.findall(str(cue or "").lower()) if t]
    return {t for t in toks if len(t) >= int(min_token_len)}


def cue_matches(
    cue: str,
    *,
    query_norm: str,
    query_tokens: set[str],
    min_token_len: int = 4,
) -> bool:
    """Best-effort match between a schema cue and a query.

    This intentionally avoids any hard-coded trigger vocabulary. Matching is by:
      1) normalized phrase containment (high precision when cues are short), OR
      2) keyword token overlap (fallback).
    """

    cue_norm = normalize_text(cue)
    if cue_norm and cue_norm in query_norm:
        return True

    kws = _cue_keywords(cue, min_token_len=int(min_token_len))
    if not kws and int(min_token_len) > 3:
        # Fallback for short cues like "tax", "rate", "area".
        kws = _cue_keywords(cue, min_token_len=3)
    return bool(kws & query_tokens)


def allow_experience_for_query(
    exp: Experience,
    *,
    query_norm: str,
    query_tokens: set[str],
    mode: str = "off",
    min_token_len: int = 4,
) -> bool:
    """Schema-based applicability check for schema_v1 experiences.

    - Reject if any NOT cue matches.
    - If WHEN is empty/missing: allow (treat as generic).
    - Otherwise:
        loose  -> allow if ANY WHEN cue matches
        strict -> allow if ALL WHEN cues match
    """

    if mode == "off":
        return True
    if mode not in {"loose", "strict"}:
        raise ValueError(f"unknown schema applicability mode: {mode!r}")

    schema = exp.schema if isinstance(exp.schema, dict) else None
    if not schema:
        return True

    when = schema.get("when")
    when_not = schema.get("when_not")
    when_list = [str(x).strip() for x in when] if isinstance(when, list) else []
    when_list = [x for x in when_list if x]
    not_list = [str(x).strip() for x in when_not] if isinstance(when_not, list) else []
    not_list = [x for x in not_list if x]

    # If this experience doesn't carry schema_v1 applicability fields, treat it as generic.
    if not when_list and not not_list:
        return True

    for cue in not_list:
        if cue_matches(cue, query_norm=query_norm, query_tokens=query_tokens, min_token_len=int(min_token_len)):
            return False

    if not when_list:
        return True

    if mode == "strict":
        return all(
            cue_matches(cue, query_norm=query_norm, query_tokens=query_tokens, min_token_len=int(min_token_len))
            for cue in when_list
        )
    return any(
        cue_matches(cue, query_norm=query_norm, query_tokens=query_tokens, min_token_len=int(min_token_len))
        for cue in when_list
    )


def schema_applicability_status(
    exp: Experience,
    *,
    query_norm: str,
    query_tokens: set[str],
    min_token_len: int = 4,
) -> tuple[bool, bool]:
    """Return (blocked_by_not, matches_when).

    - blocked_by_not: True if any when_not cue matches the query.
    - matches_when: True if WHEN is empty/missing OR any WHEN cue matches the query.

    This is designed for "prefer matches, but backfill" routing:
      1) always drop blocked_by_not
      2) prefer matches_when docs; if none exist, fall back to the remaining docs.
    """

    schema = exp.schema if isinstance(exp.schema, dict) else None
    if not schema:
        return False, True

    when = schema.get("when")
    when_not = schema.get("when_not")
    when_list = [str(x).strip() for x in when] if isinstance(when, list) else []
    when_list = [x for x in when_list if x]
    not_list = [str(x).strip() for x in when_not] if isinstance(when_not, list) else []
    not_list = [x for x in not_list if x]

    # If this experience doesn't carry schema_v1 applicability fields, treat it as generic.
    if not when_list and not not_list:
        return False, True

    blocked = any(
        cue_matches(cue, query_norm=query_norm, query_tokens=query_tokens, min_token_len=int(min_token_len))
        for cue in not_list
    )
    if blocked:
        return True, False

    if not when_list:
        return False, True

    matches = any(
        cue_matches(cue, query_norm=query_norm, query_tokens=query_tokens, min_token_len=int(min_token_len))
        for cue in when_list
    )
    return False, matches
