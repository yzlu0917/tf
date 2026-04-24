from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import dedup_experiences, load_experiences, save_experiences


_HAS_ALPHA = re.compile(r"[A-Za-z]")
_HAS_DIGIT = re.compile(r"\d")
_DIGITS_RE = re.compile(r"\d+")
_KW_PREFIX = re.compile(r"^\[[a-z]+(?:,\s*[a-z]+){1,3}\]\s+", flags=re.IGNORECASE)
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
    re.compile(r"\bscore\b", flags=re.IGNORECASE),
    re.compile(r"\bscoring\b", flags=re.IGNORECASE),
    re.compile(r"\btwo attempts?\b", flags=re.IGNORECASE),
    re.compile(r"\battempts?\b", flags=re.IGNORECASE),
    re.compile(r"\bmath problem\b", flags=re.IGNORECASE),
    re.compile(r"\bi need to\b", flags=re.IGNORECASE),
    re.compile(r"\bi should\b", flags=re.IGNORECASE),
    re.compile(r"\blet's\b", flags=re.IGNORECASE),
    re.compile(r"\bas an ai\b", flags=re.IGNORECASE),
]
_SENTENCE_END = re.compile(r"[.!?]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--min_chars", type=int, default=20)
    parser.add_argument("--max_chars", type=int, default=220)
    parser.add_argument("--ascii_only", action="store_true", default=False)
    parser.add_argument("--digits_mode", type=str, default="drop", choices=["drop", "keep", "mask"])
    parser.add_argument("--currency_mode", type=str, default="drop", choices=["drop", "keep", "strip"])
    parser.add_argument("--require_keywords", action="store_true", default=False)
    parser.add_argument(
        "--require_regex",
        action="append",
        default=[],
        help="If provided (repeatable), keep an experience only if it matches at least one of these regex patterns.",
    )
    parser.add_argument(
        "--drop_regex",
        action="append",
        default=[],
        help="If provided (repeatable), drop an experience if it matches any of these regex patterns.",
    )
    parser.add_argument("--meta_mode", type=str, default="drop", choices=["drop", "keep"])
    parser.add_argument("--max_sentence_endings", type=int, default=1)
    parser.add_argument("--dedup_threshold", type=float, default=0.92)
    parser.add_argument("--ensure_period", action="store_true", default=True)
    args = parser.parse_args()

    drop_digits = args.digits_mode == "drop"
    mask_digits = args.digits_mode == "mask"
    drop_currency = args.currency_mode == "drop"
    strip_currency = args.currency_mode == "strip"

    require_pats = [re.compile(p, flags=re.IGNORECASE) for p in (args.require_regex or []) if str(p).strip()]
    drop_pats = [re.compile(p, flags=re.IGNORECASE) for p in (args.drop_regex or []) if str(p).strip()]

    raw = load_experiences(args.in_json)
    kept = []
    dropped = 0
    for exp in raw:
        text = exp.text.strip()
        if not text:
            dropped += 1
            continue
        if args.ascii_only:
            try:
                text.encode("ascii")
            except UnicodeEncodeError:
                dropped += 1
                continue
        if not _HAS_ALPHA.search(text):
            dropped += 1
            continue
        if args.require_keywords and not _KW_PREFIX.match(text):
            dropped += 1
            continue
        if args.meta_mode == "drop" and any(p.search(text) for p in _META_PATTERNS):
            dropped += 1
            continue
        if drop_pats and any(p.search(text) for p in drop_pats):
            dropped += 1
            continue
        if require_pats and not any(p.search(text) for p in require_pats):
            dropped += 1
            continue
        if strip_currency:
            for s in ("$", "¥", "€", "£"):
                text = text.replace(s, "")
        if len(text) < args.min_chars or len(text) > args.max_chars:
            dropped += 1
            continue
        if args.max_sentence_endings is not None and args.max_sentence_endings > 0:
            if len(_SENTENCE_END.findall(text)) > int(args.max_sentence_endings):
                dropped += 1
                continue
        if drop_currency and any(s in text for s in ("$", "¥", "€", "£")):
            dropped += 1
            continue
        if drop_digits and _HAS_DIGIT.search(text):
            dropped += 1
            continue
        if mask_digits and _HAS_DIGIT.search(text):
            text = _DIGITS_RE.sub("<NUM>", text)
        if args.ensure_period and text[-1] not in ".!?":
            text = text + "."
        new_exp = dataclasses.replace(exp, text=text)
        if isinstance(new_exp.schema, dict):
            # Keep schema consistent if it stores the "then" surface form.
            if "then" in new_exp.schema:
                new_exp = dataclasses.replace(new_exp, schema={**new_exp.schema, "then": text})
        kept.append(new_exp)

    kept_before_dedup = len(kept)
    if args.dedup_threshold is not None and args.dedup_threshold > 0:
        kept = dedup_experiences(kept, similarity_threshold=args.dedup_threshold)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    save_experiences(args.out_json, kept)

    summary = {
        "in": args.in_json,
        "out": args.out_json,
        "raw": len(raw),
        "dropped": dropped,
        "kept_before_dedup": kept_before_dedup,
        "digits_mode": args.digits_mode,
        "currency_mode": args.currency_mode,
        "require_keywords": args.require_keywords,
        "require_regex": list(args.require_regex or []),
        "drop_regex": list(args.drop_regex or []),
        "dedup_threshold": args.dedup_threshold,
        "kept": len(kept),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
