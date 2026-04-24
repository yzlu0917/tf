from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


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
    for k in ("svamp_idx", "asdiv_idx", "multiarith_idx", "gsm8k_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _extract_conf_ok(rows: list[dict], conf_key: str) -> tuple[np.ndarray, np.ndarray]:
    conf: list[float] = []
    ok: list[int] = []
    for r in rows:
        if conf_key not in r:
            continue
        v = r.get(conf_key)
        try:
            fv = float(v)
        except Exception:
            continue
        if not np.isfinite(fv):
            continue
        conf.append(float(fv))
        ok.append(1 if bool(r.get("ok")) else 0)
    if not conf:
        raise ValueError(f"no finite {conf_key} rows found")
    return np.asarray(conf, dtype=float), np.asarray(ok, dtype=float)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass(frozen=True)
class PlattParams:
    a: float
    b: float
    x_mean: float
    x_std: float


def fit_platt_scaling(x: np.ndarray, y: np.ndarray, *, iters: int = 4000, lr: float = 0.03, l2: float = 1e-4) -> PlattParams:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = float(np.mean(x))
    xs = float(np.std(x))
    if not np.isfinite(xs) or xs < 1e-8:
        xs = 1.0
    xn = (x - xm) / xs

    # Initialize with prior.
    prior = float(np.clip(np.mean(y), 1e-4, 1 - 1e-4))
    a = 1.0
    b = float(np.log(prior / (1 - prior)))

    ma = va = 0.0
    mb = vb = 0.0
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    for t in range(1, iters + 1):
        z = a * xn + b
        p = _sigmoid(z)
        # Gradients of BCE + L2.
        diff = (p - y)
        ga = float(np.mean(diff * xn) + 2.0 * l2 * a)
        gb = float(np.mean(diff) + 2.0 * l2 * b)

        ma = beta1 * ma + (1.0 - beta1) * ga
        va = beta2 * va + (1.0 - beta2) * (ga * ga)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        ma_hat = ma / (1.0 - beta1**t)
        va_hat = va / (1.0 - beta2**t)
        mb_hat = mb / (1.0 - beta1**t)
        vb_hat = vb / (1.0 - beta2**t)

        a -= lr * ma_hat / (np.sqrt(va_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    return PlattParams(a=float(a), b=float(b), x_mean=xm, x_std=xs)


def apply_platt(x: np.ndarray, p: PlattParams) -> np.ndarray:
    xn = (x - p.x_mean) / max(p.x_std, 1e-8)
    return _sigmoid(p.a * xn + p.b)


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _nll(y: np.ndarray, p: np.ndarray) -> float:
    pe = np.clip(p, 1e-8, 1 - 1e-8)
    return float(-np.mean(y * np.log(pe) + (1 - y) * np.log(1 - pe)))


def _ece(y: np.ndarray, p: np.ndarray, *, n_bins: int = 10) -> tuple[float, list[dict]]:
    pe = np.clip(p, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = int(y.size)
    ece = 0.0
    rows: list[dict] = []
    for i in range(n_bins):
        lo = float(bins[i])
        hi = float(bins[i + 1])
        if i == n_bins - 1:
            m = (pe >= lo) & (pe <= hi)
        else:
            m = (pe >= lo) & (pe < hi)
        c = int(np.sum(m))
        if c == 0:
            rows.append(
                {
                    "bin_idx": i,
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "count": 0,
                    "prob_mean": np.nan,
                    "acc_mean": np.nan,
                    "gap_abs": np.nan,
                }
            )
            continue
        pm = float(np.mean(pe[m]))
        am = float(np.mean(y[m]))
        gap = abs(am - pm)
        ece += (c / n) * gap
        rows.append(
            {
                "bin_idx": i,
                "bin_lo": lo,
                "bin_hi": hi,
                "count": c,
                "prob_mean": pm,
                "acc_mean": am,
                "gap_abs": gap,
            }
        )
    return float(ece), rows


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    i = 0
    n = int(x.size)
    while i < n:
        j = i + 1
        while j < n and x[order[j]] == x[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2:
        return None
    rx = _ranks(x)
    ry = _ranks(y)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _auc_rank(scores: np.ndarray, labels: np.ndarray) -> float | None:
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = _ranks(scores)
    sum_pos = float(r[labels].sum())
    u = sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / (n_pos * n_neg))


def _quantile_monotonicity(conf: np.ndarray, ok: np.ndarray, *, n_bins: int = 10) -> tuple[list[dict], int]:
    qs = np.linspace(0.0, 100.0, n_bins + 1)
    edges = np.nanpercentile(conf, qs).astype(float)
    rows: list[dict] = []
    accs: list[float] = []
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == n_bins - 1:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf >= lo) & (conf < hi)
        c = int(np.sum(m))
        if c == 0:
            rows.append(
                {
                    "q_bin": i,
                    "q_lo": float(qs[i]),
                    "q_hi": float(qs[i + 1]),
                    "count": 0,
                    "conf_mean": np.nan,
                    "acc_mean": np.nan,
                }
            )
            accs.append(np.nan)
            continue
        cm = float(np.mean(conf[m]))
        am = float(np.mean(ok[m]))
        rows.append(
            {
                "q_bin": i,
                "q_lo": float(qs[i]),
                "q_hi": float(qs[i + 1]),
                "count": c,
                "conf_mean": cm,
                "acc_mean": am,
            }
        )
        accs.append(am)

    violations = 0
    prev = None
    for a in accs:
        if not np.isfinite(a):
            continue
        if prev is not None and a < prev - 1e-9:
            violations += 1
        prev = a
    return rows, int(violations)


def _save_bins_csv(path: Path, raw_bins: list[dict], platt_bins: list[dict], q_bins: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "curve", "bin_idx", "bin_lo", "bin_hi", "count", "x_mean", "acc_mean", "gap_abs"])
        for r in raw_bins:
            w.writerow(
                [
                    "reliability",
                    "raw",
                    r["bin_idx"],
                    r["bin_lo"],
                    r["bin_hi"],
                    r["count"],
                    r["prob_mean"],
                    r["acc_mean"],
                    r["gap_abs"],
                ]
            )
        for r in platt_bins:
            w.writerow(
                [
                    "reliability",
                    "platt",
                    r["bin_idx"],
                    r["bin_lo"],
                    r["bin_hi"],
                    r["count"],
                    r["prob_mean"],
                    r["acc_mean"],
                    r["gap_abs"],
                ]
            )
        for r in q_bins:
            w.writerow(
                [
                    "quantile_acc",
                    "conf",
                    r["q_bin"],
                    r["q_lo"],
                    r["q_hi"],
                    r["count"],
                    r["conf_mean"],
                    r["acc_mean"],
                    np.nan,
                ]
            )


def _plot(path: Path, *, dataset: str, raw_bins: list[dict], platt_bins: list[dict], q_bins: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=160)

    # Reliability.
    for name, rows, color in [("Raw exp(conf)", raw_bins, "#1f77b4"), ("Platt-calibrated", platt_bins, "#d62728")]:
        xs, ys = [], []
        for r in rows:
            if r["count"] <= 0 or not np.isfinite(r["prob_mean"]) or not np.isfinite(r["acc_mean"]):
                continue
            xs.append(r["prob_mean"])
            ys.append(r["acc_mean"])
        ax0.plot(xs, ys, marker="o", label=name, color=color)
    ax0.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.set_xlabel("Predicted probability")
    ax0.set_ylabel("Empirical accuracy")
    ax0.set_title(f"{dataset}: reliability")
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower right", fontsize=8)

    # Quantile monotonicity.
    xs, ys = [], []
    for r in q_bins:
        if r["count"] <= 0 or not np.isfinite(r["acc_mean"]):
            continue
        xs.append((r["q_lo"] + r["q_hi"]) / 2.0)
        ys.append(r["acc_mean"])
    ax1.plot(xs, ys, marker="o", color="#2ca02c")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Confidence quantile (low->high)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"{dataset}: monotonicity")
    ax1.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--fit_json", type=str, required=True, help="Fit split JSON (e.g., seed0 baseline conf).")
    parser.add_argument("--eval_jsons", type=str, nargs="+", required=True, help="Frozen eval JSONs (e.g., seed1/2 baseline conf).")
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--out_summary_csv", type=str, required=True)
    parser.add_argument("--out_bins_csv", type=str, required=True)
    parser.add_argument("--out_plot_png", type=str, required=True)
    args = parser.parse_args()

    fit_rows = _load_rows(Path(args.fit_json))
    fit_x, fit_y = _extract_conf_ok(fit_rows, str(args.conf_key))

    eval_rows: list[dict] = []
    for p in args.eval_jsons:
        rows = _load_rows(Path(p))
        # Ensure same id-key type; no forced overlap needed for this diagnostic.
        _ = _detect_id_key(rows)
        eval_rows.extend(rows)
    eval_x, eval_y = _extract_conf_ok(eval_rows, str(args.conf_key))

    raw_prob = np.clip(np.exp(eval_x), 1e-8, 1 - 1e-8)
    platt = fit_platt_scaling(fit_x, fit_y)
    platt_prob = np.clip(apply_platt(eval_x, platt), 1e-8, 1 - 1e-8)

    raw_ece, raw_bins = _ece(eval_y, raw_prob, n_bins=int(args.n_bins))
    platt_ece, platt_bins = _ece(eval_y, platt_prob, n_bins=int(args.n_bins))
    raw_brier = _brier(eval_y, raw_prob)
    platt_brier = _brier(eval_y, platt_prob)
    raw_nll = _nll(eval_y, raw_prob)
    platt_nll = _nll(eval_y, platt_prob)

    q_bins, q_viol = _quantile_monotonicity(eval_x, eval_y, n_bins=int(args.n_bins))
    sp = _spearman(eval_x, eval_y)
    auc = _auc_rank(eval_x, eval_y.astype(bool))

    summary = {
        "dataset": str(args.dataset),
        "fit_json": str(args.fit_json),
        "eval_jsons": "|".join(str(x) for x in args.eval_jsons),
        "conf_key": str(args.conf_key),
        "fit_n": int(fit_y.size),
        "eval_n": int(eval_y.size),
        "fit_acc": float(np.mean(fit_y)),
        "eval_acc": float(np.mean(eval_y)),
        "raw_ece": float(raw_ece),
        "platt_ece": float(platt_ece),
        "ece_improve": float(raw_ece - platt_ece),
        "raw_brier": float(raw_brier),
        "platt_brier": float(platt_brier),
        "brier_improve": float(raw_brier - platt_brier),
        "raw_nll": float(raw_nll),
        "platt_nll": float(platt_nll),
        "nll_improve": float(raw_nll - platt_nll),
        "spearman_conf_ok": (float(sp) if sp is not None else np.nan),
        "auc_conf_ok": (float(auc) if auc is not None else np.nan),
        "quantile_monotonic_violations": int(q_viol),
        "platt_a": float(platt.a),
        "platt_b": float(platt.b),
        "platt_x_mean": float(platt.x_mean),
        "platt_x_std": float(platt.x_std),
    }

    out_summary = Path(args.out_summary_csv)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        cols = list(summary.keys())
        w.writerow(cols)
        w.writerow([summary[c] for c in cols])

    _save_bins_csv(Path(args.out_bins_csv), raw_bins, platt_bins, q_bins)
    _plot(Path(args.out_plot_png), dataset=str(args.dataset), raw_bins=raw_bins, platt_bins=platt_bins, q_bins=q_bins)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
