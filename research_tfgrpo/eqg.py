from __future__ import annotations

import dataclasses
import re


_HAS_ALPHA = re.compile(r"[A-Za-z]")
_HAS_DIGIT = re.compile(r"\d")
_DIGITS_RE = re.compile(r"\d+")
_KW_PREFIX = re.compile(r"^\[[a-z]+(?:,\s*[a-z]+){1,3}\]\s+", flags=re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?]")
_META_PATTERNS = [
    re.compile(r"\bthe user\b", flags=re.IGNORECASE),
    re.compile(r"\buser wants\b", flags=re.IGNORECASE),
    re.compile(r"\bllm\b", flags=re.IGNORECASE),
    re.compile(r"\bagent\b", flags=re.IGNORECASE),
    re.compile(r"\bno mention\b", flags=re.IGNORECASE),
    re.compile(r"\blowercase english\b", flags=re.IGNORECASE),
    re.compile(r"\bcomma[- ]separated\b", flags=re.IGNORECASE),
    re.compile(r"\bkeywords?\b", flags=re.IGNORECASE),
    re.compile(r"\bconstraints?\b", flags=re.IGNORECASE),
    re.compile(r"\boutput format\b", flags=re.IGNORECASE),
    re.compile(r"\bexample\b", flags=re.IGNORECASE),
    re.compile(r"\btraining[- ]free\b", flags=re.IGNORECASE),
    re.compile(r"\bgrpo\b", flags=re.IGNORECASE),
    re.compile(r"\bhigher[- ]scoring\b", flags=re.IGNORECASE),
    re.compile(r"\blower[- ]scoring\b", flags=re.IGNORECASE),
    re.compile(r"\btwo attempts?\b", flags=re.IGNORECASE),
    re.compile(r"\battempts?\b", flags=re.IGNORECASE),
    re.compile(r"\bmath problem\b", flags=re.IGNORECASE),
    re.compile(r"\bi need to\b", flags=re.IGNORECASE),
    re.compile(r"\bi should\b", flags=re.IGNORECASE),
    re.compile(r"\blet's\b", flags=re.IGNORECASE),
    re.compile(r"\bas an ai\b", flags=re.IGNORECASE),
]


@dataclasses.dataclass(frozen=True)
class EQGConfig:
    min_chars: int = 20
    max_chars: int = 220
    ascii_only: bool = False
    digits_mode: str = "drop"  # drop|keep|mask
    currency_mode: str = "drop"  # drop|keep|strip
    require_keywords: bool = False
    meta_mode: str = "drop"  # drop|keep
    max_sentence_endings: int = 1
    ensure_period: bool = True


def apply_eqg(text: str, cfg: EQGConfig) -> str | None:
    text = (text or "").strip()
    if not text:
        return None

    if cfg.ascii_only:
        try:
            text.encode("ascii")
        except UnicodeEncodeError:
            return None

    if not _HAS_ALPHA.search(text):
        return None

    if cfg.require_keywords and not _KW_PREFIX.match(text):
        return None

    if cfg.meta_mode == "drop" and any(p.search(text) for p in _META_PATTERNS):
        return None

    if cfg.currency_mode == "strip":
        for sym in ("$", "¥", "€", "£"):
            text = text.replace(sym, "")

    if len(text) < int(cfg.min_chars) or len(text) > int(cfg.max_chars):
        return None

    if cfg.max_sentence_endings is not None and int(cfg.max_sentence_endings) > 0:
        if len(_SENTENCE_END.findall(text)) > int(cfg.max_sentence_endings):
            return None

    if cfg.currency_mode == "drop" and any(sym in text for sym in ("$", "¥", "€", "£")):
        return None

    if cfg.digits_mode == "drop" and _HAS_DIGIT.search(text):
        return None
    if cfg.digits_mode == "mask" and _HAS_DIGIT.search(text):
        text = _DIGITS_RE.sub("<NUM>", text)

    if cfg.ensure_period and text and text[-1] not in ".!?":
        text = text + "."

    return text

