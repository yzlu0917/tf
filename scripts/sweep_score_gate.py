from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import canonicalize_experience_text, load_experiences
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.retrieval_embed import EmbeddingIndex
from research_tfgrpo.gsm8k import load_gsm8k_split
from research_tfgrpo.svamp import load_svamp_split


@dataclass(frozen=True)
class Pair:
    name: str
    ids: list[int]
    base_ok: np.ndarray
    ret_ok: np.ndarray
    questions: list[str]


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


def _align_pair(baseline_path: Path, retrieval_path: Path) -> Pair:
    base_rows = _load_rows(baseline_path)
    ret_rows = _load_rows(retrieval_path)
    id_key = _detect_id_key(base_rows)
    if _detect_id_key(ret_rows) != id_key:
        raise ValueError(f"id key mismatch between {baseline_path} and {retrieval_path}")

    base_by_id = {int(r[id_key]): r for r in base_rows}
    ret_by_id = {int(r[id_key]): r for r in ret_rows}
    ids = sorted(set(base_by_id) & set(ret_by_id))
    if not ids:
        raise ValueError(f"no overlapping ids between {baseline_path} and {retrieval_path}")
    base_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    ret_ok = np.array([bool(ret_by_id[i]["ok"]) for i in ids], dtype=bool)
    return Pair(
        name=baseline_path.stem,
        ids=ids,
        base_ok=base_ok,
        ret_ok=ret_ok,
        questions=[],  # filled by caller
    )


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
        rng = random.Random(int(experience_shuffle_seed))
        rng.shuffle(exps)
    if experience_limit is not None and experience_limit > 0:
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


def _curve_from_scores(scores: np.ndarray, base_ok: np.ndarray, ret_ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inject on the top-k queries by score; return (injection_rate, accuracy)."""
    n = int(scores.shape[0])
    order = np.argsort(scores)[::-1]  # high scores first
    acc = np.zeros(n + 1, dtype=float)
    inj_rate = np.zeros(n + 1, dtype=float)
    inj = np.zeros(n, dtype=bool)
    for k in range(0, n + 1):
        if k > 0:
            inj[order[k - 1]] = True
        inj_rate[k] = k / n
        acc[k] = (inj * ret_ok + (~inj) * base_ok).mean()
    return inj_rate, acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "gsm8k"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--embedding_model_path", type=str, default=None)
    parser.add_argument("--embedding_device", type=str, default="cpu")
    parser.add_argument("--baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--retrieval_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--out_png", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baseline_jsons]
    retrieval_paths = [Path(p) for p in args.retrieval_jsons]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baseline_jsons and --retrieval_jsons must have the same length")

    questions = _load_questions(str(args.dataset), str(args.split))
    texts = _build_texts(
        Path(args.experiences_json),
        experience_limit=args.experience_limit,
        experience_shuffle_seed=args.experience_shuffle_seed,
        retrieval_dedup=bool(args.retrieval_dedup),
    )
    bm25 = BM25Index.from_texts(texts)
    emb = None
    if args.embedding_model_path:
        emb = EmbeddingIndex.from_texts(
            str(args.embedding_model_path),
            texts,
            device=str(args.embedding_device),
            batch_size=32,
            query_prompt_name="query",
        )

    pairs: list[Pair] = []
    for b, r in zip(baseline_paths, retrieval_paths):
        p = _align_pair(b, r)
        qs = []
        for idx in p.ids:
            q = questions.get(int(idx))
            if q is None:
                raise ValueError(f"missing question for idx={idx} in {args.dataset}/{args.split}")
            qs.append(str(q))
        pairs.append(Pair(name=p.name, ids=p.ids, base_ok=p.base_ok, ret_ok=p.ret_ok, questions=qs))

    curves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"bm25": []}
    if emb is not None:
        curves["embed"] = []

    for p in pairs:
        bm_scores = np.array([max(bm25.score(q)) for q in p.questions], dtype=float)
        curves["bm25"].append(_curve_from_scores(bm_scores, p.base_ok, p.ret_ok))
        if emb is not None:
            emb_scores = np.array([max(emb.score(q)) for q in p.questions], dtype=float)
            curves["embed"].append(_curve_from_scores(emb_scores, p.base_ok, p.ret_ok))

    # Aggregate: curves share the same injection_rate grid (k/n) because all eval_size match per run.
    n = int(pairs[0].base_ok.shape[0])
    inj_grid = np.linspace(0.0, 1.0, n + 1)
    for p in pairs[1:]:
        if int(p.base_ok.shape[0]) != n:
            raise SystemExit("all runs must have the same eval_size for aggregation")

    rows = []
    for method, items in curves.items():
        acc_mat = np.stack([acc for _, acc in items], axis=0)
        acc_mean = acc_mat.mean(axis=0)
        acc_std = acc_mat.std(axis=0)
        for x, m, s in zip(inj_grid, acc_mean, acc_std):
            rows.append(
                {
                    "method": method,
                    "inject_rate": float(x),
                    "accuracy_mean": float(m),
                    "accuracy_std": float(s),
                    "n_runs": int(len(items)),
                }
            )

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = ["method", "inject_rate", "accuracy_mean", "accuracy_std", "n_runs"]
        lines = [",".join(cols)]
        for r in rows:
            lines.append(",".join(str(r[c]) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_png:
        fig, ax = plt.subplots(1, 1, figsize=(7, 4), dpi=150)
        if args.title:
            ax.set_title(str(args.title))
        for method, items in curves.items():
            acc_mat = np.stack([acc for _, acc in items], axis=0)
            mean = acc_mat.mean(axis=0)
            std = acc_mat.std(axis=0)
            ax.plot(inj_grid, mean, label=method, linewidth=2)
            ax.fill_between(inj_grid, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("Injected fraction (top-k by score)")
        ax.set_ylabel("Accuracy (mean±std)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_png)


if __name__ == "__main__":
    main()

