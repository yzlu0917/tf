from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class AlignedRun:
    name: str
    ids: list[int]
    baseline_ok: np.ndarray  # bool
    retrieval_ok: np.ndarray  # bool
    baseline_conf: np.ndarray  # float


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"missing rows in {path}")
    return list(rows)


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        idx = int(r[id_key])
        out[idx] = dict(r)
    return out


def load_aligned_run(*, baseline_path: Path, retrieval_path: Path, conf_key: str) -> AlignedRun:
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

    baseline_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    retrieval_ok = np.array([bool(ret_by_id[i]["ok"]) for i in ids], dtype=bool)

    # Confidence can be missing/None for a small subset of rows.
    # Keep those entries as NaN so percentile/binning can ignore them safely.
    conf_vals: list[float] = []
    for i in ids:
        v = base_by_id[i].get(conf_key)
        if v is None:
            conf_vals.append(float("nan"))
            continue
        try:
            fv = float(v)
        except Exception:
            conf_vals.append(float("nan"))
            continue
        conf_vals.append(fv if np.isfinite(fv) else float("nan"))
    baseline_conf = np.array(conf_vals, dtype=float)
    return AlignedRun(
        name=str(baseline_path.stem),
        ids=ids,
        baseline_ok=baseline_ok,
        retrieval_ok=retrieval_ok,
        baseline_conf=baseline_conf,
    )


def _binned_mean_std(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(x)), float(np.std(x, ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines_conf", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument(
        "--bin_percentiles",
        type=int,
        nargs="*",
        default=list(range(0, 101, 10)),
        help="Percentile edges (0-100) used to bin baseline_conf pooled over runs.",
    )
    parser.add_argument("--mark_percentile", type=int, default=None, help="Optional vertical marker (e.g., 40).")
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_png", type=str, required=True)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines_conf]
    retrieval_paths = [Path(p) for p in args.retrievals]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baselines_conf and --retrievals must have the same length")

    runs: list[AlignedRun] = []
    pooled_conf: list[float] = []
    for b, r in zip(baseline_paths, retrieval_paths):
        run = load_aligned_run(baseline_path=b, retrieval_path=r, conf_key=str(args.conf_key))
        runs.append(run)
        pooled_conf.extend(run.baseline_conf.tolist())

    pooled_arr = np.asarray(pooled_conf, dtype=float)
    finite_pooled = pooled_arr[np.isfinite(pooled_arr)]
    if finite_pooled.size == 0:
        raise SystemExit("no confidence values found")

    ps = [int(p) for p in args.bin_percentiles]
    for p in ps:
        if p < 0 or p > 100:
            raise SystemExit(f"invalid percentile: {p} (must be 0-100)")
    ps = sorted(set(ps))
    if len(ps) < 2:
        raise SystemExit("--bin_percentiles must contain at least two edges")
    edges = np.nanpercentile(finite_pooled, ps).astype(float)

    nbins = len(ps) - 1
    x_mid = np.array([(ps[i] + ps[i + 1]) / 2 for i in range(nbins)], dtype=float)

    # Per-run, per-bin stats (NaN for empty bins).
    base_acc = np.full((len(runs), nbins), np.nan, dtype=float)
    ret_acc = np.full((len(runs), nbins), np.nan, dtype=float)
    delta_acc = np.full((len(runs), nbins), np.nan, dtype=float)
    help_rate = np.full((len(runs), nbins), np.nan, dtype=float)
    hurt_rate = np.full((len(runs), nbins), np.nan, dtype=float)
    n_bin = np.zeros((len(runs), nbins), dtype=int)

    for ri, run in enumerate(runs):
        help_mask = (~run.baseline_ok) & run.retrieval_ok
        hurt_mask = run.baseline_ok & (~run.retrieval_ok)

        for bi in range(nbins):
            lo = float(edges[bi])
            hi = float(edges[bi + 1])
            if bi == nbins - 1:
                mask = (run.baseline_conf >= lo) & (run.baseline_conf <= hi)
            else:
                mask = (run.baseline_conf >= lo) & (run.baseline_conf < hi)
            n = int(mask.sum())
            n_bin[ri, bi] = n
            if n == 0:
                continue
            b = float(run.baseline_ok[mask].mean())
            r = float(run.retrieval_ok[mask].mean())
            base_acc[ri, bi] = b
            ret_acc[ri, bi] = r
            delta_acc[ri, bi] = r - b
            help_rate[ri, bi] = float(help_mask[mask].mean())
            hurt_rate[ri, bi] = float(hurt_mask[mask].mean())

    base_mean = np.array([_binned_mean_std(base_acc[:, i])[0] for i in range(nbins)], dtype=float)
    base_std = np.array([_binned_mean_std(base_acc[:, i])[1] for i in range(nbins)], dtype=float)
    ret_mean = np.array([_binned_mean_std(ret_acc[:, i])[0] for i in range(nbins)], dtype=float)
    ret_std = np.array([_binned_mean_std(ret_acc[:, i])[1] for i in range(nbins)], dtype=float)
    delta_mean = np.array([_binned_mean_std(delta_acc[:, i])[0] for i in range(nbins)], dtype=float)
    delta_std = np.array([_binned_mean_std(delta_acc[:, i])[1] for i in range(nbins)], dtype=float)
    help_mean = np.array([_binned_mean_std(help_rate[:, i])[0] for i in range(nbins)], dtype=float)
    help_std = np.array([_binned_mean_std(help_rate[:, i])[1] for i in range(nbins)], dtype=float)
    hurt_mean = np.array([_binned_mean_std(hurt_rate[:, i])[0] for i in range(nbins)], dtype=float)
    hurt_std = np.array([_binned_mean_std(hurt_rate[:, i])[1] for i in range(nbins)], dtype=float)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "bin_lo_p",
        "bin_hi_p",
        "conf_lo",
        "conf_hi",
        "n_mean",
        "n_std",
        "baseline_acc_mean",
        "baseline_acc_std",
        "retrieval_acc_mean",
        "retrieval_acc_std",
        "delta_acc_mean",
        "delta_acc_std",
        "help_rate_mean",
        "help_rate_std",
        "hurt_rate_mean",
        "hurt_rate_std",
    ]
    lines = [",".join(cols)]
    for bi in range(nbins):
        nmean = float(np.mean(n_bin[:, bi]))
        nstd = float(np.std(n_bin[:, bi], ddof=0))
        row = {
            "bin_lo_p": ps[bi],
            "bin_hi_p": ps[bi + 1],
            "conf_lo": float(edges[bi]),
            "conf_hi": float(edges[bi + 1]),
            "n_mean": nmean,
            "n_std": nstd,
            "baseline_acc_mean": base_mean[bi],
            "baseline_acc_std": base_std[bi],
            "retrieval_acc_mean": ret_mean[bi],
            "retrieval_acc_std": ret_std[bi],
            "delta_acc_mean": delta_mean[bi],
            "delta_acc_std": delta_std[bi],
            "help_rate_mean": help_mean[bi],
            "help_rate_std": help_std[bi],
            "hurt_rate_mean": hurt_mean[bi],
            "hurt_rate_std": hurt_std[bi],
        }
        lines.append(",".join(str(row[c]) for c in cols))
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(3, 1, figsize=(7, 8), dpi=150, sharex=True)
    if args.title:
        fig.suptitle(str(args.title))

    ax0, ax1, ax2 = axes

    ax0.errorbar(x_mid, base_mean, yerr=base_std, marker="o", linestyle="-", capsize=3, label="baseline")
    ax0.errorbar(x_mid, ret_mean, yerr=ret_std, marker="o", linestyle="-", capsize=3, label="retrieval")
    ax0.set_ylabel("Accuracy")
    ax0.set_ylim(0.0, 1.0)
    ax0.grid(True, alpha=0.25)
    ax0.legend(loc="lower right", fontsize=9)

    ax1.axhline(0.0, color="#7f7f7f", linewidth=1)
    ax1.errorbar(x_mid, delta_mean, yerr=delta_std, marker="o", linestyle="-", capsize=3, color="#1f77b4")
    ax1.set_ylabel("Δ acc (ret - base)")
    ax1.grid(True, alpha=0.25)

    ax2.errorbar(x_mid, help_mean, yerr=help_std, marker="o", linestyle="-", capsize=3, label="help rate")
    ax2.errorbar(x_mid, hurt_mean, yerr=hurt_std, marker="o", linestyle="-", capsize=3, label="hurt rate")
    ax2.set_ylabel("Rate")
    ax2.set_xlabel(f"Baseline confidence percentile bins ({args.conf_key})")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)

    if args.mark_percentile is not None:
        mp = int(args.mark_percentile)
        for ax in axes:
            ax.axvline(mp, color="#d62728", linestyle="--", linewidth=1, alpha=0.8)

    ax2.set_xlim(min(ps), max(ps))
    fig.tight_layout(rect=(0, 0, 1, 0.96) if args.title else None)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    main()
