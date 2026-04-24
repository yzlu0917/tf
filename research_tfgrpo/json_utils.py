from __future__ import annotations

import ast
import json
import re
from typing import Any


_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", flags=re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def extract_json_from_text(text: str) -> Any | None:
    """Best-effort JSON (or Python-literal) extraction from an LLM response."""

    raw = str(text or "").strip()
    if not raw:
        return None

    m = _CODE_BLOCK_RE.search(raw)
    if m:
        obj = _loads_json_or_python(m.group(1))
        if obj is not None:
            return obj

    for opener, closer in (("[", "]"), ("{", "}")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start == -1 or end == -1 or end <= start:
            continue
        obj = _loads_json_or_python(raw[start : end + 1])
        if obj is not None:
            return obj

    return _loads_json_or_python(raw)


def _loads_json_or_python(s: str) -> Any | None:
    cand = str(s or "").strip()
    if not cand:
        return None

    cand = _TRAILING_COMMA_RE.sub(r"\1", cand)
    try:
        return json.loads(cand)
    except Exception:
        pass

    # Fallback: tolerate Python-style literals.
    py = cand
    py = re.sub(r"\btrue\b", "True", py, flags=re.IGNORECASE)
    py = re.sub(r"\bfalse\b", "False", py, flags=re.IGNORECASE)
    py = re.sub(r"\bnull\b", "None", py, flags=re.IGNORECASE)
    try:
        return ast.literal_eval(py)
    except Exception:
        return None

