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
from research_tfgrpo.arc import load_arc_split
from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.gsm8k import load_gsm8k_split
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.svamp import load_svamp_split
from research_tfgrpo.tags import allow_doc_for_query, extract_tags
from research_tfgrpo.triggers import extract_triggers, filter_ranked_by_triggers
from research_tfgrpo.multiarith import load_multiarith_split


@dataclass(frozen=True)
class RunPair:
    name: str
    ids: list[int]
    baseline_ok: np.ndarray  # bool
    retrieval_ok: np.ndarray  # bool
    baseline_conf: np.ndarray | None  # float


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
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def load_run_pair(*, baseline_path: Path, retrieval_path: Path, conf_key: str | None) -> RunPair:
    base_rows = _load_rows(baseline_path)
    ret_rows = _load_rows(retrieval_path)
    if not base_rows or not ret_rows:
        raise ValueError("empty baseline or retrieval rows")

    id_key = _detect_id_key(base_rows)
    if _detect_id_key(ret_rows) != id_key:
        raise ValueError(f"id key mismatch between {baseline_path} and {retrieval_path}")

    base_by_id = _align_by_id(base_rows, id_key)
    ret_by_id = _align_by_id(ret_rows, id_key)
    ids = sorted(set(base_by_id) & set(ret_by_id))
    if not ids:
        raise ValueError(f"no overlapping ids between {baseline_path} and {retrieval_path}")

    baseline_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    retrieval_ok = np.array([bool(ret_by_id[i]["ok"]) for i in ids], dtype=bool)
    baseline_conf = None
    if conf_key:
        missing = [i for i in ids if conf_key not in base_by_id[i]]
        if missing:
            raise ValueError(f"missing conf_key={conf_key!r} for {len(missing)} rows in {baseline_path}")
        vals: list[float] = []
        for i in ids:
            v = base_by_id[i].get(conf_key)
            if v is None:
                vals.append(float("nan"))
                continue
            try:
                fv = float(v)
            except Exception:
                vals.append(float("nan"))
                continue
            vals.append(fv if np.isfinite(fv) else float("nan"))
        baseline_conf = np.array(vals, dtype=float)
    return RunPair(
        name=str(baseline_path.stem),
        ids=ids,
        baseline_ok=baseline_ok,
        retrieval_ok=retrieval_ok,
        baseline_conf=baseline_conf,
    )


def _format_arc_question(sample) -> str:
    lines = [str(sample.question).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    return "\n".join(lines).strip()


def _load_questions(dataset: str, split: str, *, dataset_config: str) -> dict[int, str]:
    if dataset == "svamp":
        return {s.idx: s.question for s in load_svamp_split(split)}
    if dataset == "gsm8k":
        return {s.idx: s.question for s in load_gsm8k_split(split)}
    if dataset == "asdiv":
        return {s.idx: s.question for s in load_asdiv_split(split)}
    if dataset == "multiarith":
        return {s.idx: s.question for s in load_multiarith_split(split)}
    if dataset == "arc":
        return {s.idx: _format_arc_question(s) for s in load_arc_split(split, config=dataset_config)}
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


def _compute_retrieved_sets(
    *,
    ids: list[int],
    questions: dict[int, str],
    bm25: BM25Index,
    texts: list[str],
    retrieval_top_k: int,
    retrieval_min_score: float | None,
    retrieval_tag_filter: bool,
    retrieval_mmr_lambda: float | None,
    retrieval_trigger_filter: bool,
    retrieval_trigger_filter_mode: str,
    retrieval_trigger_backfill: bool,
) -> dict[int, set[int]]:
    doc_tags = [extract_tags(t) for t in texts]
    doc_triggers = [extract_triggers(t) for t in texts]
    out: dict[int, set[int]] = {}
    for idx in ids:
        q = questions.get(int(idx))
        if q is None:
            raise ValueError(f"missing question for idx={idx}")
        q_tags = extract_tags(q) if retrieval_tag_filter else set()
        q_triggers = extract_triggers(q) if retrieval_trigger_filter else set()
        scores = bm25.score(q)
        if not scores:
            out[int(idx)] = set()
            continue
        if retrieval_mmr_lambda is None:
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        else:
            ranked = bm25.topk_mmr_from_scores(
                scores, k=min(int(retrieval_top_k), len(scores)), lambda_mult=float(retrieval_mmr_lambda)
            )
        if retrieval_tag_filter:
            ranked = [i for i in ranked if allow_doc_for_query(doc_tags=doc_tags[i], query_tags=q_tags)]
        if retrieval_trigger_filter:
            ranked = filter_ranked_by_triggers(
                ranked,
                doc_triggers=doc_triggers,
                query_triggers=q_triggers,
                mode=str(retrieval_trigger_filter_mode),
                k=int(retrieval_top_k),
                backfill=bool(retrieval_trigger_backfill),
            )
        if not ranked:
            out[int(idx)] = set()
            continue
        if retrieval_min_score is not None and float(scores[ranked[0]]) < float(retrieval_min_score):
            out[int(idx)] = set()
            continue
        k = min(int(retrieval_top_k), len(ranked))
        out[int(idx)] = set(int(i) for i in ranked[:k])
    return out


def _toxicity_scores(*, help_count: np.ndarray, hurt_count: np.ndarray, mode: str) -> np.ndarray:
    if mode == "hurt_minus_help":
        return hurt_count.astype(float) - help_count.astype(float)
    if mode == "hurt":
        return hurt_count.astype(float)
    if mode == "hurt_over_help":
        return (hurt_count.astype(float) + 1.0) / (help_count.astype(float) + 1.0)
    raise ValueError(f"unknown toxicity mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "gsm8k", "asdiv", "multiarith", "arc"])
    parser.add_argument("--dataset_config", type=str, default="ARC-Challenge")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help=(
            "Deprecated: single split used for BOTH blacklist training and evaluation. "
            "Use --train_split/--test_split for a contamination-free protocol."
        ),
    )
    parser.add_argument(
        "--train_split",
        type=str,
        default=None,
        choices=["train", "validation", "test"],
        help="Split used to compute toxicity scores / learn the blacklist (dev split). Overrides --split when set.",
    )
    parser.add_argument(
        "--test_split",
        type=str,
        default=None,
        choices=["train", "validation", "test"],
        help="Split used to report final accuracy (held-out split). Overrides --split when set.",
    )
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--experience_shuffle_seed", type=int, default=None)
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument("--retrieval_min_score", type=float, default=None)
    parser.add_argument("--retrieval_tag_filter", action="store_true", default=False)
    parser.add_argument("--retrieval_trigger_filter", action="store_true", default=False)
    parser.add_argument(
        "--retrieval_trigger_filter_mode",
        type=str,
        default="loose",
        choices=["loose", "strict"],
        help="Trigger filter mode (matches eval_* scripts).",
    )
    parser.add_argument(
        "--retrieval_trigger_backfill",
        action="store_true",
        default=False,
        help="If set, backfill trigger-filtered docs with unfiltered ones to reach top-k (in-domain-friendly).",
    )
    parser.add_argument("--retrieval_mmr_lambda", type=float, default=None)
    parser.add_argument(
        "--toxicity_mode",
        type=str,
        default="hurt_minus_help",
        choices=["hurt_minus_help", "hurt", "hurt_over_help"],
    )
    parser.add_argument("--train_baselines", type=str, nargs="+", required=True)
    parser.add_argument("--train_retrievals", type=str, nargs="+", required=True)
    parser.add_argument(
        "--test_baselines",
        type=str,
        nargs="*",
        default=[],
        help="Optional: held-out baseline runs for evaluation/plotting (leave empty to export blacklist only).",
    )
    parser.add_argument(
        "--test_retrievals",
        type=str,
        nargs="*",
        default=[],
        help="Optional: held-out retrieval runs for evaluation/plotting (leave empty to export blacklist only).",
    )
    parser.add_argument(
        "--blacklist_sizes",
        type=int,
        nargs="*",
        default=list(range(0, 11)),
        help="Blacklist sizes N to sweep; N=0 means inject always (equivalent to retrieval-only).",
    )
    parser.add_argument(
        "--select_blacklist_on",
        type=str,
        default="train",
        choices=["train", "test", "none"],
        help=(
            "How to select a single blacklist size for exporting/summary. "
            "'train' selects by mean accuracy on train runs (recommended, contamination-free). "
            "'test' selects by mean accuracy on test runs (diagnostic only). "
            "'none' disables selection."
        ),
    )
    parser.add_argument(
        "--export_blacklist_json",
        type=str,
        default=None,
        help=(
            "If set, write a JSON list of the top-N toxic experiences (texts) to this path. "
            "N is chosen by --export_blacklist_size if set, otherwise by --select_blacklist_on."
        ),
    )
    parser.add_argument(
        "--export_blacklist_size",
        type=int,
        default=None,
        help="If set, export exactly this many docs (top-N by toxicity) to --export_blacklist_json.",
    )
    parser.add_argument(
        "--conf_key",
        type=str,
        default=None,
        help="If set, combine blacklist gate with a baseline-confidence gate (inject only when conf condition holds).",
    )
    parser.add_argument(
        "--conf_percentile",
        type=float,
        default=None,
        help="If set, compute per-run threshold as this percentile of baseline_conf (like eval_*_conf_gate.py).",
    )
    parser.add_argument("--conf_threshold", type=float, default=None, help="If set, use this fixed confidence threshold.")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--out_png", type=str, default=None)
    args = parser.parse_args()

    train_split = str(args.train_split) if args.train_split else str(args.split)
    test_split = str(args.test_split) if args.test_split else str(args.split)

    train_b = [Path(p) for p in args.train_baselines]
    train_r = [Path(p) for p in args.train_retrievals]
    test_b = [Path(p) for p in args.test_baselines]
    test_r = [Path(p) for p in args.test_retrievals]
    if len(train_b) != len(train_r):
        raise SystemExit("--train_baselines and --train_retrievals must have the same length")
    if len(test_b) != len(test_r):
        raise SystemExit("--test_baselines and --test_retrievals must have the same length")
    if (args.conf_percentile is None) == (args.conf_threshold is None) and args.conf_key:
        raise SystemExit("when --conf_key is set, exactly one of --conf_percentile or --conf_threshold must be set")
    if (args.conf_percentile is not None or args.conf_threshold is not None) and not args.conf_key:
        raise SystemExit("--conf_percentile/--conf_threshold requires --conf_key")

    train_questions = _load_questions(str(args.dataset), train_split, dataset_config=str(args.dataset_config))
    test_questions = _load_questions(str(args.dataset), test_split, dataset_config=str(args.dataset_config))
    texts = _build_texts(
        Path(args.experiences_json),
        experience_limit=args.experience_limit,
        experience_shuffle_seed=args.experience_shuffle_seed,
        retrieval_dedup=bool(args.retrieval_dedup),
    )
    if not texts:
        raise SystemExit("empty experience texts (check --experiences_json / --experience_limit)")
    bm25 = BM25Index.from_texts(texts)

    conf_key = str(args.conf_key) if args.conf_key else None
    train_runs = [load_run_pair(baseline_path=b, retrieval_path=r, conf_key=conf_key) for b, r in zip(train_b, train_r)]
    test_runs = [load_run_pair(baseline_path=b, retrieval_path=r, conf_key=conf_key) for b, r in zip(test_b, test_r)]

    train_ids: set[int] = set()
    for run in train_runs:
        train_ids.update(int(i) for i in run.ids)
    test_ids: set[int] = set()
    for run in test_runs:
        test_ids.update(int(i) for i in run.ids)

    retrieved_sets_train = _compute_retrieved_sets(
        ids=sorted(train_ids),
        questions=train_questions,
        bm25=bm25,
        texts=texts,
        retrieval_top_k=int(args.retrieval_top_k),
        retrieval_min_score=float(args.retrieval_min_score) if args.retrieval_min_score is not None else None,
        retrieval_tag_filter=bool(args.retrieval_tag_filter),
        retrieval_mmr_lambda=float(args.retrieval_mmr_lambda) if args.retrieval_mmr_lambda is not None else None,
        retrieval_trigger_filter=bool(args.retrieval_trigger_filter),
        retrieval_trigger_filter_mode=str(args.retrieval_trigger_filter_mode),
        retrieval_trigger_backfill=bool(args.retrieval_trigger_backfill),
    )
    retrieved_sets_test = _compute_retrieved_sets(
        ids=sorted(test_ids),
        questions=test_questions,
        bm25=bm25,
        texts=texts,
        retrieval_top_k=int(args.retrieval_top_k),
        retrieval_min_score=float(args.retrieval_min_score) if args.retrieval_min_score is not None else None,
        retrieval_tag_filter=bool(args.retrieval_tag_filter),
        retrieval_mmr_lambda=float(args.retrieval_mmr_lambda) if args.retrieval_mmr_lambda is not None else None,
        retrieval_trigger_filter=bool(args.retrieval_trigger_filter),
        retrieval_trigger_filter_mode=str(args.retrieval_trigger_filter_mode),
        retrieval_trigger_backfill=bool(args.retrieval_trigger_backfill),
    )

    n_docs = len(texts)
    help_count = np.zeros(n_docs, dtype=int)
    hurt_count = np.zeros(n_docs, dtype=int)
    appear_count = np.zeros(n_docs, dtype=int)

    for run in train_runs:
        for idx, base_ok, ret_ok in zip(run.ids, run.baseline_ok.tolist(), run.retrieval_ok.tolist()):
            docs = retrieved_sets_train.get(int(idx), set())
            for d in docs:
                appear_count[int(d)] += 1
            if (not base_ok) and ret_ok:
                for d in docs:
                    help_count[int(d)] += 1
            elif base_ok and (not ret_ok):
                for d in docs:
                    hurt_count[int(d)] += 1

    tox = _toxicity_scores(help_count=help_count, hurt_count=hurt_count, mode=str(args.toxicity_mode))
    order = sorted(
        range(n_docs),
        key=lambda i: (float(tox[i]), int(hurt_count[i]), -int(help_count[i]), int(appear_count[i]), -int(i)),
        reverse=True,
    )

    baseline_accs = np.array([float(run.baseline_ok.mean()) for run in test_runs], dtype=float)
    retrieval_accs = np.array([float(run.retrieval_ok.mean()) for run in test_runs], dtype=float)
    oracle_accs = np.array([float(np.maximum(run.baseline_ok, run.retrieval_ok).mean()) for run in test_runs], dtype=float)

    sizes = [int(n) for n in args.blacklist_sizes]
    sizes = sorted(set(sizes))
    if any(n < 0 for n in sizes):
        raise SystemExit("--blacklist_sizes must be >=0")

    def _simulate(*, runs: list[RunPair], retrieved_sets: dict[int, set[int]], blacklist: set[int]) -> tuple[list[float], list[float], list[int], list[int], list[int], list[int]]:
        run_accs: list[float] = []
        run_fracs: list[float] = []
        run_help_tp: list[int] = []
        run_hurt_fp: list[int] = []
        run_help_total: list[int] = []
        run_hurt_total: list[int] = []

        for run in runs:
            inject = np.array([not (retrieved_sets.get(int(idx), set()) & blacklist) for idx in run.ids], dtype=bool)
            if run.baseline_conf is not None:
                finite = run.baseline_conf[np.isfinite(run.baseline_conf)]
                if finite.size == 0:
                    raise SystemExit(f"no finite baseline confidence values in {run.name} for conf_key={conf_key!r}")
                if args.conf_threshold is not None:
                    thr_val = float(args.conf_threshold)
                else:
                    assert args.conf_percentile is not None
                    thr_val = float(np.percentile(finite, float(args.conf_percentile)))
                missing_conf = ~np.isfinite(run.baseline_conf)
                if args.inject_when == "lt":
                    inject = inject & ((run.baseline_conf < float(thr_val)) | missing_conf)
                else:
                    inject = inject & ((run.baseline_conf > float(thr_val)) & (~missing_conf))

            ok = np.where(inject, run.retrieval_ok, run.baseline_ok)
            run_accs.append(float(ok.mean()))
            run_fracs.append(float(inject.mean()))

            help_mask = (~run.baseline_ok) & run.retrieval_ok
            hurt_mask = run.baseline_ok & (~run.retrieval_ok)
            run_help_total.append(int(help_mask.sum()))
            run_hurt_total.append(int(hurt_mask.sum()))
            run_help_tp.append(int((inject & help_mask).sum()))
            run_hurt_fp.append(int((inject & hurt_mask).sum()))

        return run_accs, run_fracs, run_help_tp, run_hurt_fp, run_help_total, run_hurt_total

    rows_out: list[dict] = []
    xs: list[float] = []
    ys: list[float] = []
    yerrs: list[float] = []
    train_rows_out: list[dict] = []

    for n in sizes:
        blacklist = set(int(i) for i in order[: int(n)])

        if test_runs:
            test_run_accs, test_run_fracs, test_help_tp, test_hurt_fp, test_help_total, test_hurt_total = _simulate(
                runs=test_runs, retrieved_sets=retrieved_sets_test, blacklist=blacklist
            )
        else:
            test_run_accs, test_run_fracs, test_help_tp, test_hurt_fp, test_help_total, test_hurt_total = [], [], [], [], [], []
        train_run_accs, train_run_fracs, train_help_tp, train_hurt_fp, train_help_total, train_hurt_total = _simulate(
            runs=train_runs, retrieved_sets=retrieved_sets_train, blacklist=blacklist
        )

        if test_runs:
            mean_acc = float(np.mean(test_run_accs))
            std_acc = float(np.std(test_run_accs))
            mean_frac = float(np.mean(test_run_fracs))
            std_frac = float(np.std(test_run_fracs))
            xs.append(mean_frac)
            ys.append(mean_acc)
            yerrs.append(std_acc)

            rows_out.append(
                {
                    "blacklist_size": int(n),
                    "mean_acc": mean_acc,
                    "std_acc": std_acc,
                    "mean_inject_frac": mean_frac,
                    "std_inject_frac": std_frac,
                    "toxicity_mode": str(args.toxicity_mode),
                    "retrieval_top_k": int(args.retrieval_top_k),
                    "retrieval_dedup": bool(args.retrieval_dedup),
                    "retrieval_min_score": float(args.retrieval_min_score) if args.retrieval_min_score is not None else None,
                    "retrieval_tag_filter": bool(args.retrieval_tag_filter),
                    "retrieval_mmr_lambda": float(args.retrieval_mmr_lambda) if args.retrieval_mmr_lambda is not None else None,
                    "conf_key": conf_key,
                    "conf_percentile": float(args.conf_percentile) if args.conf_percentile is not None else None,
                    "conf_threshold": float(args.conf_threshold) if args.conf_threshold is not None else None,
                    "inject_when": str(args.inject_when) if conf_key else None,
                    "mean_help_total": float(np.mean(test_help_total)),
                    "mean_hurt_total": float(np.mean(test_hurt_total)),
                    "mean_help_captured": float(np.mean(test_help_tp)),
                    "mean_hurt_injected": float(np.mean(test_hurt_fp)),
                    "train_split": train_split,
                    "test_split": test_split,
                    **{f"acc_{run.name}": acc for run, acc in zip(test_runs, test_run_accs)},
                    **{f"inject_frac_{run.name}": frac for run, frac in zip(test_runs, test_run_fracs)},
                }
            )
        train_rows_out.append(
            {
                "blacklist_size": int(n),
                "mean_acc": float(np.mean(train_run_accs)),
                "std_acc": float(np.std(train_run_accs)),
                "mean_inject_frac": float(np.mean(train_run_fracs)),
                "std_inject_frac": float(np.std(train_run_fracs)),
                "mean_help_total": float(np.mean(train_help_total)),
                "mean_hurt_total": float(np.mean(train_hurt_total)),
                "mean_help_captured": float(np.mean(train_help_tp)),
                "mean_hurt_injected": float(np.mean(train_hurt_fp)),
            }
        )

    best_test = max(rows_out, key=lambda r: float(r["mean_acc"])) if rows_out else None
    best_train = max(train_rows_out, key=lambda r: float(r["mean_acc"])) if train_rows_out else None

    selected = None
    if args.select_blacklist_on == "train":
        selected = best_train
    elif args.select_blacklist_on == "test":
        selected = best_test

    top_docs = []
    for i in order[: min(10, len(order))]:
        t = str(texts[i]).replace("\n", " ").strip()
        if len(t) > 180:
            t = t[:177] + "..."
        top_docs.append(
            {
                "doc_idx": int(i),
                "toxicity": float(tox[i]),
                "hurt": int(hurt_count[i]),
                "help": int(help_count[i]),
                "appear": int(appear_count[i]),
                "text": t,
            }
        )

    export_info = None
    if args.export_blacklist_json:
        if args.export_blacklist_size is not None:
            export_n = int(args.export_blacklist_size)
        else:
            export_n = int(selected["blacklist_size"]) if selected is not None else 0
        export_n = max(export_n, 0)
        export_items: list[dict] = []
        for i in order[:export_n]:
            export_items.append(
                {
                    "text": str(texts[i]),
                    "doc_idx": int(i),
                    "toxicity": float(tox[i]),
                    "hurt": int(hurt_count[i]),
                    "help": int(help_count[i]),
                    "appear": int(appear_count[i]),
                }
            )
        out_path = Path(args.export_blacklist_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(export_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        export_info = {"path": str(out_path), "n": int(export_n)}
    print(
        json.dumps(
            {
                "best_train": best_train,
                "best_test": best_test,
                "selected": selected,
                "baseline_mean": float(baseline_accs.mean()) if baseline_accs.size else None,
                "retrieval_mean": float(retrieval_accs.mean()) if retrieval_accs.size else None,
                "oracle_mean": float(oracle_accs.mean()) if oracle_accs.size else None,
                "splits": {"train": train_split, "test": test_split},
                "top_toxic_docs": top_docs,
                "export_blacklist": export_info,
            },
            ensure_ascii=False,
        )
    )

    if args.out_csv:
        if not rows_out:
            raise SystemExit("--out_csv requires non-empty --test_baselines/--test_retrievals")
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols: list[str] = [
            "blacklist_size",
            "mean_acc",
            "std_acc",
            "mean_inject_frac",
            "std_inject_frac",
            "mean_help_total",
            "mean_hurt_total",
            "mean_help_captured",
            "mean_hurt_injected",
            "toxicity_mode",
            "retrieval_top_k",
            "retrieval_dedup",
            "retrieval_min_score",
            "retrieval_tag_filter",
            "retrieval_mmr_lambda",
            "conf_key",
            "conf_percentile",
            "conf_threshold",
            "inject_when",
        ]
        cols += [f"acc_{run.name}" for run in test_runs]
        cols += [f"inject_frac_{run.name}" for run in test_runs]
        lines = [",".join(cols)]
        for row in rows_out:
            lines.append(",".join(str(row.get(c, "")) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_png:
        if not rows_out:
            raise SystemExit("--out_png requires non-empty --test_baselines/--test_retrievals")
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5), dpi=150)
        if args.title:
            ax.set_title(str(args.title))
        ax.errorbar(xs, ys, yerr=yerrs, marker="o", linestyle="-", capsize=3, label="blacklist gate")
        for x, row in zip(xs, rows_out):
            ax.annotate(f"N{row['blacklist_size']}", (x, row["mean_acc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")

        ax.axhline(float(baseline_accs.mean()), color="#2ca02c", linestyle="--", linewidth=1, label="baseline mean")
        ax.axhline(float(retrieval_accs.mean()), color="#d62728", linestyle="--", linewidth=1, label="retrieval mean")
        ax.axhline(float(oracle_accs.mean()), color="#7f7f7f", linestyle="--", linewidth=1, label="oracle mean")

        ax.set_xlabel("Mean inject fraction")
        ax.set_ylabel("Accuracy (mean±std over test runs)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower left", fontsize=8)
        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)


if __name__ == "__main__":
    main()
