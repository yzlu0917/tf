from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RunAUC:
    name: str
    n: int
    help: int
    hurt: int
    auc_help_vs_hurt: float | None
    conf_help_mean: float | None
    conf_hurt_mean: float | None


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_rows(path: Path) -> list[dict]:
    data = _load_json(path)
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


def _auc_rank(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """AUC via Mann–Whitney rank statistic, with average ranks for ties.

    labels: bool array, True=positive.
    scores: float array (higher score = more positive).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if scores.size == 0 or labels.size == 0 or scores.size != labels.size:
        return None
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.shape[0], dtype=float)
    i = 0
    n = int(scores.shape[0])
    while i < n:
        j = i + 1
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = (float(i + 1) + float(j)) / 2.0  # ranks are 1..n
        ranks[order[i:j]] = avg_rank
        i = j

    sum_ranks_pos = float(ranks[labels].sum())
    u = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / float(n_pos * n_neg))


def analyze_one(*, baseline_path: Path, retrieval_path: Path, conf_key: str, inject_when: str) -> RunAUC:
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
        raise ValueError("no overlapping ids between baseline and retrieval")

    conf_missing = [i for i in ids if conf_key not in base_by_id[i]]
    if conf_missing:
        raise ValueError(f"missing conf_key={conf_key!r} for {len(conf_missing)} rows in {baseline_path}")

    base_ok = np.array([bool(base_by_id[i].get("ok")) for i in ids], dtype=bool)
    ret_ok = np.array([bool(ret_by_id[i].get("ok")) for i in ids], dtype=bool)
    conf = np.array([float(base_by_id[i][conf_key]) for i in ids], dtype=float)

    help_mask = (~base_ok) & ret_ok
    hurt_mask = base_ok & (~ret_ok)
    diff_mask = help_mask | hurt_mask

    help_n = int(help_mask.sum())
    hurt_n = int(hurt_mask.sum())

    auc = None
    conf_help_mean = None
    conf_hurt_mean = None
    if int(diff_mask.sum()) >= 2 and help_n > 0 and hurt_n > 0:
        labels = help_mask[diff_mask]
        s = conf[diff_mask]
        scores = -s if inject_when == "lt" else s
        auc = _auc_rank(scores, labels)
        conf_help_mean = float(np.mean(conf[help_mask])) if help_n else None
        conf_hurt_mean = float(np.mean(conf[hurt_mask])) if hurt_n else None

    return RunAUC(
        name=str(baseline_path.stem),
        n=int(len(ids)),
        help=help_n,
        hurt=hurt_n,
        auc_help_vs_hurt=auc,
        conf_help_mean=conf_help_mean,
        conf_hurt_mean=conf_hurt_mean,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines_conf", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--out_csv", type=str, default=None)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines_conf]
    retrieval_paths = [Path(p) for p in args.retrievals]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baselines_conf and --retrievals must have the same length")

    runs: list[RunAUC] = []
    for b, r in zip(baseline_paths, retrieval_paths):
        runs.append(analyze_one(baseline_path=b, retrieval_path=r, conf_key=str(args.conf_key), inject_when=str(args.inject_when)))

    for r in runs:
        print(json.dumps(r.__dict__, ensure_ascii=False))

    aucs = [r.auc_help_vs_hurt for r in runs if r.auc_help_vs_hurt is not None]
    if aucs:
        print(json.dumps({"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs, ddof=0)), "n_runs": len(aucs)}))

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "name",
            "n",
            "help",
            "hurt",
            "auc_help_vs_hurt",
            "conf_help_mean",
            "conf_hurt_mean",
        ]
        lines = [",".join(cols)]
        for r in runs:
            row = {c: getattr(r, c) for c in cols}
            lines.append(",".join("" if row[c] is None else str(row[c]) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

