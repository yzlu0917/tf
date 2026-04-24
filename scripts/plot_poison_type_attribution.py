from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import canonicalize_experience_text, load_experiences
from research_tfgrpo.gsm8k import load_gsm8k_split
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.svamp import load_svamp_split
from research_tfgrpo.tags import extract_tags


_HAS_DIGIT = re.compile(r"\d")
_HAS_NON_ASCII = re.compile(r"[^\x00-\x7F]")
_HAS_CURRENCY = re.compile(r"[$¥€£]")
_META_PATTERNS = [
    re.compile(r"\bthe user\b", flags=re.IGNORECASE),
    re.compile(r"\buser wants\b", flags=re.IGNORECASE),
    re.compile(r"\bconstraints?\b", flags=re.IGNORECASE),
    re.compile(r"\boutput format\b", flags=re.IGNORECASE),
    re.compile(r"\bexample\b", flags=re.IGNORECASE),
    re.compile(r"\btraining[- ]free\b", flags=re.IGNORECASE),
    re.compile(r"\bgrpo\b", flags=re.IGNORECASE),
    re.compile(r"\bas an ai\b", flags=re.IGNORECASE),
]


@dataclass(frozen=True)
class RunPair:
    name: str
    ids: list[int]
    baseline_ok: np.ndarray
    retrieval_ok: np.ndarray


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"missing rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def load_run_pair(*, baseline_path: Path, retrieval_path: Path) -> RunPair:
    base_rows = _load_rows(baseline_path)
    ret_rows = _load_rows(retrieval_path)
    if not base_rows or not ret_rows:
        raise ValueError("empty baseline or retrieval rows")

    id_key = _detect_id_key(base_rows)
    if _detect_id_key(ret_rows) != id_key:
        raise ValueError(f"id key mismatch between {baseline_path} and {retrieval_path}")

    base_by = _align_by_id(base_rows, id_key)
    ret_by = _align_by_id(ret_rows, id_key)
    ids = sorted(set(base_by) & set(ret_by))
    if not ids:
        raise ValueError(f"no overlapping ids between {baseline_path} and {retrieval_path}")

    baseline_ok = np.array([bool(base_by[i]["ok"]) for i in ids], dtype=bool)
    retrieval_ok = np.array([bool(ret_by[i]["ok"]) for i in ids], dtype=bool)
    return RunPair(name=str(baseline_path.stem), ids=ids, baseline_ok=baseline_ok, retrieval_ok=retrieval_ok)


def _load_questions(dataset: str, split: str) -> dict[int, str]:
    if dataset == "svamp":
        return {s.idx: s.question for s in load_svamp_split(split)}
    if dataset == "gsm8k":
        return {s.idx: s.question for s in load_gsm8k_split(split)}
    raise ValueError(f"unknown dataset: {dataset}")


def _build_texts(
    experiences_json: Path,
    *,
    experience_limit: int | None,
    experience_shuffle_seed: int | None,
    retrieval_dedup: bool,
) -> list[str]:
    exps = load_experiences(str(experiences_json))
    if experience_shuffle_seed is not None:
        import random

        rng = random.Random(int(experience_shuffle_seed))
        rng.shuffle(exps)
    if experience_limit is not None and int(experience_limit) > 0:
        exps = exps[: int(experience_limit)]
    if not retrieval_dedup:
        return [e.text for e in exps]

    texts: list[str] = []
    seen: set[str] = set()
    for e in exps:
        key = canonicalize_experience_text(e.text)
        if key in seen:
            continue
        seen.add(key)
        texts.append(e.text)
    return texts


def _doc_features(text: str) -> dict[str, bool]:
    t = str(text)
    tags = extract_tags(t)
    return {
        "meta": any(p.search(t) for p in _META_PATTERNS),
        "non_ascii": bool(_HAS_NON_ASCII.search(t)),
        "digits": bool(_HAS_DIGIT.search(t)),
        "currency": bool(_HAS_CURRENCY.search(t)),
        "tagged": bool(tags),
        "long": len(t) > 220,
        "short": len(t) < 40,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "gsm8k"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument("--retrieval_min_score", type=float, default=None)
    parser.add_argument("--baselines", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_png", type=str, required=True)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines]
    retrieval_paths = [Path(p) for p in args.retrievals]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baselines and --retrievals must have the same length")

    questions = _load_questions(str(args.dataset), str(args.split))
    texts = _build_texts(
        Path(args.experiences_json),
        experience_limit=args.experience_limit,
        experience_shuffle_seed=args.experience_shuffle_seed,
        retrieval_dedup=bool(args.retrieval_dedup),
    )
    if not texts:
        raise SystemExit("empty experience texts (check --experiences_json / --experience_limit)")
    bm25 = BM25Index.from_texts(texts)

    # Precompute per-doc features once.
    doc_feat = [_doc_features(t) for t in texts]
    feat_names = sorted(doc_feat[0].keys())

    runs = [load_run_pair(baseline_path=b, retrieval_path=r) for b, r in zip(baseline_paths, retrieval_paths)]

    # Accumulate counts of doc occurrences in help vs hurt cases.
    help_counts = {k: 0 for k in feat_names}
    hurt_counts = {k: 0 for k in feat_names}
    help_total_docs = 0
    hurt_total_docs = 0

    for run in runs:
        ids = run.ids
        for j, idx in enumerate(ids):
            q = questions.get(int(idx))
            if q is None:
                continue
            # Recompute retrieval top-k deterministically from query.
            scores = bm25.score(q)
            if not scores:
                continue
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            if args.retrieval_min_score is not None and scores[ranked[0]] < float(args.retrieval_min_score):
                continue
            topk = ranked[: min(int(args.retrieval_top_k), len(ranked))]

            is_help = (not bool(run.baseline_ok[j])) and bool(run.retrieval_ok[j])
            is_hurt = bool(run.baseline_ok[j]) and (not bool(run.retrieval_ok[j]))
            if not (is_help or is_hurt):
                continue

            for di in topk:
                feats = doc_feat[int(di)]
                if is_help:
                    help_total_docs += 1
                    for k in feat_names:
                        help_counts[k] += int(bool(feats[k]))
                else:
                    hurt_total_docs += 1
                    for k in feat_names:
                        hurt_counts[k] += int(bool(feats[k]))

    if help_total_docs == 0 or hurt_total_docs == 0:
        raise SystemExit(f"insufficient help/hurt docs: help_total_docs={help_total_docs}, hurt_total_docs={hurt_total_docs}")

    rows_out: list[dict] = []
    for k in feat_names:
        ph = help_counts[k] / max(help_total_docs, 1)
        pu = hurt_counts[k] / max(hurt_total_docs, 1)
        rows_out.append(
            {
                "feature": k,
                "p_feature_given_help": ph,
                "p_feature_given_hurt": pu,
                "ratio_hurt_over_help": (pu + 1e-9) / (ph + 1e-9),
                "help_count": help_counts[k],
                "hurt_count": hurt_counts[k],
                "help_total_docs": help_total_docs,
                "hurt_total_docs": hurt_total_docs,
            }
        )

    # Sort by hurt-over-help ratio.
    rows_out.sort(key=lambda r: float(r["ratio_hurt_over_help"]), reverse=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "feature",
        "p_feature_given_help",
        "p_feature_given_hurt",
        "ratio_hurt_over_help",
        "help_count",
        "hurt_count",
        "help_total_docs",
        "hurt_total_docs",
    ]
    lines = [",".join(cols)]
    for r in rows_out:
        lines.append(",".join(str(r[c]) for c in cols))
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Plot paired bars: P(feature|help) vs P(feature|hurt).
    feats = [r["feature"] for r in rows_out]
    p_help = np.array([float(r["p_feature_given_help"]) for r in rows_out], dtype=float)
    p_hurt = np.array([float(r["p_feature_given_hurt"]) for r in rows_out], dtype=float)

    x = np.arange(len(feats))
    width = 0.38
    fig, ax = plt.subplots(1, 1, figsize=(9.0, 4.2), dpi=150)
    if args.title:
        ax.set_title(str(args.title))
    ax.bar(x - width / 2, p_help, width, label="P(feature | help)", color="#1f77b4")
    ax.bar(x + width / 2, p_hurt, width, label="P(feature | hurt)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(feats, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Fraction of retrieved docs")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    main()

