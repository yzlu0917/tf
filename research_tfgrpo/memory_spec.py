from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


_WS_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CURRENCY_RE = re.compile(r"[$€£¥₹₩₽¢]")
_SENT_END_RE = re.compile(r"[.!?]")


@dataclass(frozen=True)
class ExperienceSpec:
    """Configurable constraints for experience/memory text.

    This is designed to avoid hardcoding English-specific heuristics (e.g., "must start with a verb")
    while still providing basic, auditable quality guards.
    """

    name: str = "default"

    # Prompting hints (best-effort; not strictly validated).
    language: str | None = None
    actionable: bool = True
    require_verb_start: bool = False
    ban_meta_talk: bool = True

    # Validation guards.
    one_sentence: bool = True
    ensure_period: bool = True
    max_words: int | None = 32
    max_chars: int | None = 280
    allow_digits: bool = True
    allow_currency: bool = False

    # Prevent copying question-specific numbers into memory (more general than "ban all digits").
    disallow_question_number_overlap: bool = False
    question_number_overlap_min_digits: int = 2
    allowed_numbers: list[str] = field(default_factory=list)

    # Optional configurable phrase blacklist (case-insensitive substring match).
    banned_phrases: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, name: str, obj: dict[str, Any]) -> "ExperienceSpec":
        d = dict(obj or {})
        return cls(
            name=str(name),
            language=(str(d["language"]).strip() if d.get("language") else None),
            actionable=bool(d.get("actionable", True)),
            require_verb_start=bool(d.get("require_verb_start", False)),
            ban_meta_talk=bool(d.get("ban_meta_talk", True)),
            one_sentence=bool(d.get("one_sentence", True)),
            ensure_period=bool(d.get("ensure_period", True)),
            max_words=(None if d.get("max_words") in (None, "", 0) else int(d.get("max_words"))),
            max_chars=(None if d.get("max_chars") in (None, "", 0) else int(d.get("max_chars"))),
            allow_digits=bool(d.get("allow_digits", True)),
            allow_currency=bool(d.get("allow_currency", False)),
            disallow_question_number_overlap=bool(d.get("disallow_question_number_overlap", False)),
            question_number_overlap_min_digits=int(d.get("question_number_overlap_min_digits", 2)),
            allowed_numbers=[str(x).strip() for x in (d.get("allowed_numbers") or []) if str(x).strip()],
            banned_phrases=[str(x).strip() for x in (d.get("banned_phrases") or []) if str(x).strip()],
        )

    def with_overrides(self, **kwargs: Any) -> "ExperienceSpec":
        return dataclasses.replace(self, **kwargs)


def load_experience_specs(path: str | Path) -> dict[str, ExperienceSpec]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping at {p}")
    specs: dict[str, ExperienceSpec] = {}
    for name, obj in data.items():
        if not isinstance(obj, dict):
            continue
        specs[str(name)] = ExperienceSpec.from_dict(str(name), obj)
    if not specs:
        raise ValueError(f"no specs found in {p}")
    return specs


def load_experience_spec(path: str | Path, name: str) -> ExperienceSpec:
    specs = load_experience_specs(path)
    if name not in specs:
        raise KeyError(f"missing spec={name!r} in {path}")
    return specs[name]


def clean_text(text: str) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("- "):
        raw = raw[2:].strip()
    raw = _WS_RE.sub(" ", raw).strip()
    return raw or None


def extract_numbers(text: str, *, min_digits: int = 1) -> set[str]:
    out: set[str] = set()
    for m in _NUMBER_RE.findall(str(text or "")):
        digits = re.sub(r"\D", "", m)
        if len(digits) >= int(min_digits):
            out.add(m)
    return out


def validate_experience_text(
    text: str,
    *,
    spec: ExperienceSpec,
    question: str | None = None,
) -> str | None:
    t = clean_text(text)
    if t is None:
        return None

    if spec.max_chars is not None and int(spec.max_chars) > 0 and len(t) > int(spec.max_chars):
        return None

    if spec.max_words is not None and int(spec.max_words) > 0:
        words = [w for w in t.replace("\n", " ").split(" ") if w.strip()]
        if len(words) > int(spec.max_words):
            return None

    if spec.one_sentence:
        # Light guard: reject multi-line and multi-sentence outputs.
        if "\n" in t:
            return None
        # Count sentence enders; allow a single trailing cluster like "!!".
        n_enders = len(_SENT_END_RE.findall(t))
        if n_enders > 1:
            return None

    if not spec.allow_currency and _CURRENCY_RE.search(t):
        return None
    if not spec.allow_digits and _NUMBER_RE.search(t):
        return None

    if spec.banned_phrases:
        low = t.lower()
        for phrase in spec.banned_phrases:
            if phrase.lower() in low:
                return None

    if spec.disallow_question_number_overlap and question:
        allow = {str(x).strip() for x in (spec.allowed_numbers or []) if str(x).strip()}
        q_nums = extract_numbers(question, min_digits=int(spec.question_number_overlap_min_digits)) - allow
        e_nums = extract_numbers(t, min_digits=int(spec.question_number_overlap_min_digits)) - allow
        if q_nums and e_nums and (q_nums & e_nums):
            return None

    if spec.ensure_period and t and t[-1] not in ".!?":
        t = t + "."
    return t


def spec_prompt_block(spec: ExperienceSpec) -> str:
    """Render a compact constraint block for prompt templates."""

    lines: list[str] = []
    if spec.language:
        lines.append(f"- Language: {spec.language}.")
    if spec.one_sentence:
        lines.append("- Exactly one sentence.")
    if spec.max_words is not None and int(spec.max_words) > 0:
        lines.append(f"- <= {int(spec.max_words)} words.")
    if spec.actionable:
        if spec.require_verb_start:
            lines.append("- Actionable (start with a verb).")
        else:
            lines.append("- Actionable guideline (imperative style preferred).")
    if not spec.allow_digits:
        lines.append("- No digits.")
    if not spec.allow_currency:
        lines.append("- No currency symbols.")
    if spec.ban_meta_talk:
        lines.append("- No meta talk about prompts/users/constraints/attempts/scores.")
    if spec.disallow_question_number_overlap:
        lines.append("- Do NOT copy question-specific numbers into the experience.")
    if spec.banned_phrases:
        lines.append("- Avoid these phrases: " + ", ".join(spec.banned_phrases[:12]))
    return "\n".join(lines).strip()

