from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import load_experiences


_HAS_ALPHA = re.compile(r"[A-Za-z]")
_HAS_DIGIT = re.compile(r"\d")
_HAS_CURRENCY = re.compile(r"[$¥€£]")
_META_PATTERNS = [
    re.compile(r"\bthe user\b", flags=re.IGNORECASE),
    re.compile(r"\buser wants\b", flags=re.IGNORECASE),
    re.compile(r"\bllm\b", flags=re.IGNORECASE),
    re.compile(r"\bagent\b", flags=re.IGNORECASE),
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


def is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    args = parser.parse_args()

    exps = load_experiences(args.in_json)
    texts = [e.text.strip() for e in exps]
    n = len(texts)
    if n == 0:
        print(json.dumps({"n": 0}, indent=2))
        return

    def frac(pred) -> float:
        return sum(1 for t in texts if pred(t)) / n

    lengths = [len(t) for t in texts]
    summary = {
        "n": n,
        "len_min": min(lengths),
        "len_p50": sorted(lengths)[n // 2],
        "len_mean": sum(lengths) / n,
        "len_max": max(lengths),
        "frac_has_alpha": frac(lambda t: bool(_HAS_ALPHA.search(t))),
        "frac_has_digit": frac(lambda t: bool(_HAS_DIGIT.search(t))),
        "frac_has_currency": frac(lambda t: bool(_HAS_CURRENCY.search(t))),
        "frac_ascii_only": frac(is_ascii),
        "frac_meta_like": frac(lambda t: any(p.search(t) for p in _META_PATTERNS)),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

