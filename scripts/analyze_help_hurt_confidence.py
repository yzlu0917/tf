from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _load_rows(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = obj.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"missing/empty rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict[str, Any]]) -> str:
    sample = rows[0]
    for key in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "openbookqa_idx", "idx"):
        if key in sample:
            return str(key)
    raise SystemExit(f"could not detect id key from keys={sorted(sample.keys())}")


def _align(rows: list[dict[str, Any]], id_key: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        out[int(row[id_key])] = dict(row)
    return out


def _as_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return float(v)


def _auc_rank(scores: np.ndarray, labels: np.ndarray) -> float | None:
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
        avg_rank = (float(i + 1) + float(j)) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j

    sum_ranks_pos = float(ranks[labels].sum())
    u = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / float(n_pos * n_neg))


def _extract_did_second(row: dict[str, Any]) -> bool:
    if "did_second_pass" in row:
        return bool(row.get("did_second_pass"))
    if "injected" in row:
        return bool(row.get("injected"))
    if row.get("second_pred") is not None or row.get("second_pass_pred") is not None:
        return True
    return False


def _extract_second_ok(row: dict[str, Any]) -> bool | None:
    for key in ("second_ok", "second_pass_ok"):
        if key in row:
            v = row.get(key)
            return None if v is None else bool(v)

    pred = row.get("second_pred")
    if pred is None:
        pred = row.get("second_pass_pred")
    gt = row.get("gt")
    if pred is None or gt is None:
        return None
    return str(pred).strip().upper() == str(gt).strip().upper()


def _extract_second_conf(row: dict[str, Any], *, conf_key: str) -> float | None:
    for key in ("second_conf", "second_pass_conf"):
        v = row.get(key)
        if v is not None:
            return _as_float(v)

    mapping = {
        "answer_logprob_sum": ("second_answer_logprob_sum", "second_pass_logprob_sum"),
        "answer_logprob_mean": ("second_answer_logprob_mean", "second_pass_logprob_mean"),
        "answer_len": ("second_answer_len", "second_pass_answer_len"),
        "answer_first_token_logprob": ("second_answer_first_token_logprob", "second_pass_first_token_logprob"),
        "answer_choice_token_logprob": ("second_answer_choice_token_logprob",),
    }
    for key in mapping.get(str(conf_key), ()):
        v = row.get(key)
        if v is not None:
            return _as_float(v)
    return None


def _bin_rows(
    *,
    scores: np.ndarray,
    help_mask: np.ndarray,
    hurt_mask: np.ndarray,
    n_bins: int,
) -> list[dict[str, Any]]:
    if scores.size == 0:
        return []
    quantiles = np.linspace(0.0, 1.0, int(max(1, n_bins)) + 1)
    edges = np.quantile(scores, quantiles)
    edges = np.asarray(edges, dtype=float)
    out: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == len(edges) - 2:
            mask = (scores >= lo) & (scores <= hi)
        else:
            mask = (scores >= lo) & (scores < hi)
        n = int(mask.sum())
        if n == 0:
            out.append(
                {
                    "bin_id": int(i),
                    "lo": lo,
                    "hi": hi,
                    "n": 0,
                    "help": 0,
                    "hurt": 0,
                    "help_rate": None,
                    "hurt_rate": None,
                    "help_minus_hurt_rate": None,
                }
            )
            continue
        h = int((help_mask & mask).sum())
        u = int((hurt_mask & mask).sum())
        out.append(
            {
                "bin_id": int(i),
                "lo": lo,
                "hi": hi,
                "n": int(n),
                "help": int(h),
                "hurt": int(u),
                "help_rate": float(h / n),
                "hurt_rate": float(u / n),
                "help_minus_hurt_rate": float((h - u) / n),
            }
        )
    return out


@dataclass(frozen=True)
class RunResult:
    seed_i: int
    n: int
    injected: int
    inject_frac: float
    both_correct: int
    both_wrong: int
    help: int
    hurt: int
    base_conf_auc_help_vs_hurt: float | None
    second_conf_auc_help_vs_hurt: float | None
    delta_conf_auc_help_vs_hurt: float | None
    base_conf_help_mean: float | None
    base_conf_hurt_mean: float | None
    second_conf_help_mean: float | None
    second_conf_hurt_mean: float | None
    delta_conf_help_mean: float | None
    delta_conf_hurt_mean: float | None
    base_conf_bins: list[dict[str, Any]]
    delta_conf_bins: list[dict[str, Any]]


def _analyze_one(
    *,
    seed_i: int,
    baseline_path: Path,
    gate_path: Path,
    conf_key: str,
    inject_when: str,
    n_bins: int,
) -> RunResult:
    base_rows = _load_rows(baseline_path)
    gate_rows = _load_rows(gate_path)
    id_key = _detect_id_key(base_rows)
    if _detect_id_key(gate_rows) != id_key:
        raise SystemExit(f"id_key mismatch: baseline={id_key}, gate={_detect_id_key(gate_rows)}")

    base_by = _align(base_rows, id_key=id_key)
    gate_by = _align(gate_rows, id_key=id_key)
    ids = sorted(set(base_by) & set(gate_by))
    if not ids:
        raise SystemExit("no overlapping ids")

    base_ok = np.array([bool(base_by[i].get("ok", False)) for i in ids], dtype=bool)
    base_conf = np.array(
        [
            _as_float(gate_by[i].get("base_conf"))
            if _as_float(gate_by[i].get("base_conf")) is not None
            else (
                _as_float(gate_by[i].get("baseline_conf"))
                if _as_float(gate_by[i].get("baseline_conf")) is not None
                else _as_float(base_by[i].get(str(conf_key)))
            )
            for i in ids
        ],
        dtype=float,
    )
    did_second = np.array([_extract_did_second(gate_by[i]) for i in ids], dtype=bool)

    second_ok_vals: list[bool | None] = [_extract_second_ok(gate_by[i]) for i in ids]
    second_ok = np.array([False if v is None else bool(v) for v in second_ok_vals], dtype=bool)
    second_ok_known = np.array([v is not None for v in second_ok_vals], dtype=bool)

    second_conf_vals = [_extract_second_conf(gate_by[i], conf_key=str(conf_key)) for i in ids]
    second_conf = np.array([np.nan if v is None else float(v) for v in second_conf_vals], dtype=float)
    delta_conf = second_conf - base_conf

    help_mask = did_second & second_ok_known & (~base_ok) & second_ok
    hurt_mask = did_second & second_ok_known & base_ok & (~second_ok)
    both_correct = did_second & second_ok_known & base_ok & second_ok
    both_wrong = did_second & second_ok_known & (~base_ok) & (~second_ok)

    diff_mask = help_mask | hurt_mask
    base_auc = None
    second_auc = None
    delta_auc = None
    if int(diff_mask.sum()) >= 2 and int(help_mask.sum()) > 0 and int(hurt_mask.sum()) > 0:
        labels = help_mask[diff_mask]
        base_scores = base_conf[diff_mask]
        second_scores = second_conf[diff_mask]
        delta_scores = delta_conf[diff_mask]
        if str(inject_when) == "lt":
            base_scores = -base_scores
        base_auc = _auc_rank(base_scores, labels)
        finite_second = np.isfinite(second_scores)
        if int(finite_second.sum()) >= 2:
            second_auc = _auc_rank(second_scores[finite_second], labels[finite_second])
        finite_delta = np.isfinite(delta_scores)
        if int(finite_delta.sum()) >= 2:
            delta_auc = _auc_rank(delta_scores[finite_delta], labels[finite_delta])

    base_conf_bins = _bin_rows(scores=base_conf[did_second], help_mask=help_mask[did_second], hurt_mask=hurt_mask[did_second], n_bins=int(n_bins))
    delta_finite_mask = did_second & np.isfinite(delta_conf)
    delta_conf_bins = _bin_rows(
        scores=delta_conf[delta_finite_mask],
        help_mask=help_mask[delta_finite_mask],
        hurt_mask=hurt_mask[delta_finite_mask],
        n_bins=int(n_bins),
    )

    return RunResult(
        seed_i=int(seed_i),
        n=int(len(ids)),
        injected=int(did_second.sum()),
        inject_frac=float(float(did_second.mean()) if len(did_second) else 0.0),
        both_correct=int(both_correct.sum()),
        both_wrong=int(both_wrong.sum()),
        help=int(help_mask.sum()),
        hurt=int(hurt_mask.sum()),
        base_conf_auc_help_vs_hurt=base_auc,
        second_conf_auc_help_vs_hurt=second_auc,
        delta_conf_auc_help_vs_hurt=delta_auc,
        base_conf_help_mean=(None if int(help_mask.sum()) == 0 else float(np.mean(base_conf[help_mask]))),
        base_conf_hurt_mean=(None if int(hurt_mask.sum()) == 0 else float(np.mean(base_conf[hurt_mask]))),
        second_conf_help_mean=(None if int(help_mask.sum()) == 0 else float(np.nanmean(second_conf[help_mask]))),
        second_conf_hurt_mean=(None if int(hurt_mask.sum()) == 0 else float(np.nanmean(second_conf[hurt_mask]))),
        delta_conf_help_mean=(None if int(help_mask.sum()) == 0 else float(np.nanmean(delta_conf[help_mask]))),
        delta_conf_hurt_mean=(None if int(hurt_mask.sum()) == 0 else float(np.nanmean(delta_conf[hurt_mask]))),
        base_conf_bins=base_conf_bins,
        delta_conf_bins=delta_conf_bins,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_conf_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--gate_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--n_bins", type=int, default=5)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baseline_conf_jsons]
    gate_paths = [Path(p) for p in args.gate_jsons]
    if len(baseline_paths) != len(gate_paths):
        raise SystemExit("--baseline_conf_jsons and --gate_jsons must have same length")

    runs: list[RunResult] = []
    for i, (b, g) in enumerate(zip(baseline_paths, gate_paths, strict=True)):
        runs.append(
            _analyze_one(
                seed_i=int(i),
                baseline_path=b,
                gate_path=g,
                conf_key=str(args.conf_key),
                inject_when=str(args.inject_when),
                n_bins=int(args.n_bins),
            )
        )

    base_aucs = [r.base_conf_auc_help_vs_hurt for r in runs if r.base_conf_auc_help_vs_hurt is not None]
    second_aucs = [r.second_conf_auc_help_vs_hurt for r in runs if r.second_conf_auc_help_vs_hurt is not None]
    delta_aucs = [r.delta_conf_auc_help_vs_hurt for r in runs if r.delta_conf_auc_help_vs_hurt is not None]

    out = {
        "n_seeds": int(len(runs)),
        "conf_key": str(args.conf_key),
        "inject_when": str(args.inject_when),
        "n_bins": int(args.n_bins),
        "per_seed": [r.__dict__ for r in runs],
        "summary": {
            "n_total": int(sum(r.n for r in runs)),
            "injected_total": int(sum(r.injected for r in runs)),
            "help_total": int(sum(r.help for r in runs)),
            "hurt_total": int(sum(r.hurt for r in runs)),
            "both_correct_total": int(sum(r.both_correct for r in runs)),
            "both_wrong_total": int(sum(r.both_wrong for r in runs)),
            "base_conf_auc_mean": (None if not base_aucs else float(np.mean(base_aucs))),
            "second_conf_auc_mean": (None if not second_aucs else float(np.mean(second_aucs))),
            "delta_conf_auc_mean": (None if not delta_aucs else float(np.mean(delta_aucs))),
        },
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
