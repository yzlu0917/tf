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

    conf_missing = [i for i in ids if conf_key not in base_by_id[i]]
    if conf_missing:
        raise ValueError(f"missing conf_key={conf_key!r} for {len(conf_missing)} rows in {baseline_path}")

    baseline_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    retrieval_ok = np.array([bool(ret_by_id[i]["ok"]) for i in ids], dtype=bool)

    # Confidence can be missing / None for a small number of rows (e.g. unparsable answer span).
    # Represent missing values as NaN and treat them as "low confidence" for inject_when=lt.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines_conf", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument(
        "--inject_when",
        type=str,
        default="lt",
        choices=["lt", "gt"],
        help="Inject when baseline_conf is less-than or greater-than threshold.",
    )
    parser.add_argument(
        "--percentiles",
        type=int,
        nargs="*",
        default=list(range(0, 101, 5)),
        help="Percentiles (0-100) to sweep; thresholds are computed from pooled baseline_conf values.",
    )
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--out_png", type=str, default=None)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines_conf]
    retrieval_paths = [Path(p) for p in args.retrievals]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baselines_conf and --retrievals must have the same length")

    runs: list[AlignedRun] = []
    pooled: list[float] = []
    for b, r in zip(baseline_paths, retrieval_paths):
        run = load_aligned_run(baseline_path=b, retrieval_path=r, conf_key=str(args.conf_key))
        runs.append(run)
        pooled.extend(run.baseline_conf.tolist())
    pooled_arr = np.asarray(pooled, dtype=float)
    if pooled_arr.size == 0:
        raise SystemExit("no confidence values found")

    percentiles = [int(p) for p in args.percentiles]
    for p in percentiles:
        if p < 0 or p > 100:
            raise SystemExit(f"invalid percentile: {p} (must be 0-100)")
    percentiles = sorted(set(percentiles))
    thresholds = np.nanpercentile(pooled_arr, percentiles).astype(float)

    rows_out: list[dict] = []
    xs = []
    ys = []
    yerrs = []

    baseline_accs = np.array([float(run.baseline_ok.mean()) for run in runs], dtype=float)
    retrieval_accs = np.array([float(run.retrieval_ok.mean()) for run in runs], dtype=float)
    oracle_accs = np.array([float(np.maximum(run.baseline_ok, run.retrieval_ok).mean()) for run in runs], dtype=float)

    for p, thr in zip(percentiles, thresholds):
        run_accs: list[float] = []
        run_fracs: list[float] = []
        run_help_tp: list[int] = []
        run_hurt_fp: list[int] = []
        run_help_total: list[int] = []
        run_hurt_total: list[int] = []

        for run in runs:
            if args.inject_when == "lt":
                inject = (run.baseline_conf < float(thr)) | np.isnan(run.baseline_conf)
            else:
                inject = (run.baseline_conf > float(thr)) & (~np.isnan(run.baseline_conf))
            ok = np.where(inject, run.retrieval_ok, run.baseline_ok)
            run_accs.append(float(ok.mean()))
            run_fracs.append(float(inject.mean()))

            help_mask = (~run.baseline_ok) & run.retrieval_ok
            hurt_mask = run.baseline_ok & (~run.retrieval_ok)
            run_help_total.append(int(help_mask.sum()))
            run_hurt_total.append(int(hurt_mask.sum()))
            run_help_tp.append(int((inject & help_mask).sum()))
            run_hurt_fp.append(int((inject & hurt_mask).sum()))

        mean_acc = float(np.mean(run_accs))
        std_acc = float(np.std(run_accs))
        mean_frac = float(np.mean(run_fracs))
        xs.append(mean_frac)
        ys.append(mean_acc)
        yerrs.append(std_acc)

        rows_out.append(
            {
                "percentile": int(p),
                "threshold": float(thr),
                "mean_acc": mean_acc,
                "std_acc": std_acc,
                "mean_inject_frac": mean_frac,
                "mean_help_total": float(np.mean(run_help_total)),
                "mean_hurt_total": float(np.mean(run_hurt_total)),
                "mean_help_captured": float(np.mean(run_help_tp)),
                "mean_hurt_injected": float(np.mean(run_hurt_fp)),
                **{f"acc_{run.name}": acc for run, acc in zip(runs, run_accs)},
                **{f"inject_frac_{run.name}": frac for run, frac in zip(runs, run_fracs)},
            }
        )

    # Print a short best-by-mean summary.
    best = max(rows_out, key=lambda r: float(r["mean_acc"]))
    print(json.dumps({"best": best, "baseline_mean": float(baseline_accs.mean()), "retrieval_mean": float(retrieval_accs.mean())}))

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        # Deterministic column order for easy diffing.
        cols: list[str] = [
            "percentile",
            "threshold",
            "mean_acc",
            "std_acc",
            "mean_inject_frac",
            "mean_help_total",
            "mean_hurt_total",
            "mean_help_captured",
            "mean_hurt_injected",
        ]
        cols += [f"acc_{run.name}" for run in runs]
        cols += [f"inject_frac_{run.name}" for run in runs]

        lines = [",".join(cols)]
        for row in rows_out:
            lines.append(",".join(str(row.get(c, "")) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_png:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=150)
        if args.title:
            ax.set_title(str(args.title))

        ax.errorbar(xs, ys, yerr=yerrs, marker="o", linestyle="-", capsize=3)
        for x, row in zip(xs, rows_out):
            ax.annotate(f"p{row['percentile']}", (x, row["mean_acc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")

        ax.axhline(float(baseline_accs.mean()), color="#2ca02c", linestyle="--", linewidth=1, label="baseline mean")
        ax.axhline(float(retrieval_accs.mean()), color="#d62728", linestyle="--", linewidth=1, label="retrieval mean")
        ax.axhline(float(oracle_accs.mean()), color="#7f7f7f", linestyle="--", linewidth=1, label="oracle mean")

        ax.set_xlabel("Mean inject fraction")
        ax.set_ylabel("Accuracy (mean±std over runs)")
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
