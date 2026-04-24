from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class CurvePoint:
    x: float  # mean_inject_frac
    y: float  # mean_acc
    yerr: float  # std_acc
    label: str  # e.g. p35 / N1


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _parse_float(x: str | None) -> float:
    if x is None:
        raise ValueError("missing value")
    s = str(x).strip()
    if s == "":
        raise ValueError("empty value")
    return float(s)


def _parse_int(x: str | None) -> int:
    if x is None:
        raise ValueError("missing value")
    s = str(x).strip()
    if s == "":
        raise ValueError("empty value")
    return int(float(s))


def _best(points: list[CurvePoint]) -> CurvePoint:
    if not points:
        raise ValueError("empty points")
    return max(points, key=lambda p: p.y)


def _curve_from_conf_sweep(rows: list[dict[str, str]]) -> list[CurvePoint]:
    out: list[CurvePoint] = []
    for r in rows:
        p = _parse_int(r.get("percentile"))
        out.append(
            CurvePoint(
                x=_parse_float(r.get("mean_inject_frac")),
                y=_parse_float(r.get("mean_acc")),
                yerr=_parse_float(r.get("std_acc", "0") or "0"),
                label=f"p{p}",
            )
        )
    out.sort(key=lambda p: p.x)
    return out


def _curve_from_blacklist_sweep(rows: list[dict[str, str]]) -> list[CurvePoint]:
    out: list[CurvePoint] = []
    for r in rows:
        n = _parse_int(r.get("blacklist_size"))
        out.append(
            CurvePoint(
                x=_parse_float(r.get("mean_inject_frac")),
                y=_parse_float(r.get("mean_acc")),
                yerr=_parse_float(r.get("std_acc", "0") or "0"),
                label=f"N{n}",
            )
        )
    out.sort(key=lambda p: p.x)
    return out


def _estimate_oracle_mean(baseline_paths: list[Path], retrieval_paths: list[Path]) -> tuple[float, float]:
    if len(baseline_paths) != len(retrieval_paths):
        raise ValueError("baseline_paths and retrieval_paths length mismatch")
    accs: list[float] = []
    for b, r in zip(baseline_paths, retrieval_paths):
        base = json.loads(b.read_text(encoding="utf-8"))
        ret = json.loads(r.read_text(encoding="utf-8"))
        base_rows = list(base.get("rows", []))
        ret_rows = list(ret.get("rows", []))
        if not base_rows or not ret_rows:
            raise ValueError(f"empty rows in {b} or {r}")
        id_key = (
            "svamp_idx"
            if "svamp_idx" in base_rows[0]
            else ("gsm8k_idx" if "gsm8k_idx" in base_rows[0] else ("arc_idx" if "arc_idx" in base_rows[0] else "idx"))
        )
        base_by = {int(row[id_key]): bool(row["ok"]) for row in base_rows}
        ret_by = {int(row[id_key]): bool(row["ok"]) for row in ret_rows}
        ids = sorted(set(base_by) & set(ret_by))
        if not ids:
            raise ValueError(f"no overlapping ids between {b} and {r}")
        ok = [(base_by[i] or ret_by[i]) for i in ids]
        accs.append(float(np.mean(ok)))
    arr = np.asarray(accs, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf_sweep_csv", type=str, required=True)
    parser.add_argument("--blacklist_sweep_csv", type=str, required=True)
    parser.add_argument("--conf_blacklist_sweep_csv", type=str, required=True)
    parser.add_argument("--baseline_jsons", type=str, nargs="*", default=None)
    parser.add_argument("--retrieval_jsons", type=str, nargs="*", default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_png", type=str, required=True)
    args = parser.parse_args()

    conf_rows = _load_csv_rows(Path(args.conf_sweep_csv))
    bl_rows = _load_csv_rows(Path(args.blacklist_sweep_csv))
    cbl_rows = _load_csv_rows(Path(args.conf_blacklist_sweep_csv))
    conf_curve = _curve_from_conf_sweep(conf_rows)
    bl_curve = _curve_from_blacklist_sweep(bl_rows)
    cbl_curve = _curve_from_blacklist_sweep(cbl_rows)

    # Baseline mean is the p0 point (inject_frac ~= 0) in the confidence sweep.
    baseline_pt = min(conf_curve, key=lambda p: p.x)
    # Retrieval mean is the N0 point (inject_frac ~= 1) in the pure-blacklist sweep.
    retrieval_pt = next((p for p in bl_curve if p.label == "N0"), max(bl_curve, key=lambda p: p.x))

    oracle_mean = None
    oracle_std = None
    if args.baseline_jsons and args.retrieval_jsons:
        baseline_paths = [Path(p) for p in args.baseline_jsons]
        retrieval_paths = [Path(p) for p in args.retrieval_jsons]
        oracle_mean, oracle_std = _estimate_oracle_mean(baseline_paths, retrieval_paths)

    best_conf = _best(conf_curve)
    best_bl = _best(bl_curve)
    best_cbl = _best(cbl_curve)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text(
        "\n".join(
            [
                "curve,label,mean_inject_frac,mean_acc,std_acc",
                *[
                    f"conf_sweep,{p.label},{p.x},{p.y},{p.yerr}"
                    for p in conf_curve
                ],
                *[
                    f"blacklist_sweep,{p.label},{p.x},{p.y},{p.yerr}"
                    for p in bl_curve
                ],
                *[
                    f"conf_plus_blacklist_sweep,{p.label},{p.x},{p.y},{p.yerr}"
                    for p in cbl_curve
                ],
                f"summary,baseline,{baseline_pt.x},{baseline_pt.y},{baseline_pt.yerr}",
                f"summary,retrieval,{retrieval_pt.x},{retrieval_pt.y},{retrieval_pt.yerr}",
                *(
                    [f"summary,oracle_mean,{0.0},{oracle_mean},{oracle_std}"] if oracle_mean is not None else []
                ),
                f"best_conf_sweep,{best_conf.label},{best_conf.x},{best_conf.y},{best_conf.yerr}",
                f"best_blacklist_sweep,{best_bl.label},{best_bl.x},{best_bl.y},{best_bl.yerr}",
                f"best_conf_plus_blacklist_sweep,{best_cbl.label},{best_cbl.x},{best_cbl.y},{best_cbl.yerr}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.6), dpi=150)
    if args.title:
        ax.set_title(str(args.title))

    def plot_curve(points: list[CurvePoint], *, name: str, color: str) -> None:
        xs = np.array([p.x for p in points], dtype=float)
        ys = np.array([p.y for p in points], dtype=float)
        yerr = np.array([p.yerr for p in points], dtype=float)
        ax.errorbar(xs, ys, yerr=yerr, marker="o", linestyle="-", capsize=3, color=color, label=name)

    plot_curve(conf_curve, name="conf gate (sweep percentiles)", color="#1f77b4")
    plot_curve(bl_curve, name="toxic blacklist (sweep N)", color="#ff7f0e")
    plot_curve(cbl_curve, name="conf gate p35 + blacklist (sweep N)", color="#2ca02c")

    ax.axhline(baseline_pt.y, color="#2ca02c", linestyle="--", linewidth=1, alpha=0.6, label="baseline mean")
    ax.axhline(retrieval_pt.y, color="#d62728", linestyle="--", linewidth=1, alpha=0.6, label="retrieval mean")
    if oracle_mean is not None:
        ax.axhline(float(oracle_mean), color="#7f7f7f", linestyle="--", linewidth=1, alpha=0.6, label="oracle mean")

    # Highlight best operating points on each curve.
    ax.scatter([best_conf.x], [best_conf.y], marker="*", s=160, color="#1f77b4", edgecolor="k", linewidths=0.6, zorder=5)
    ax.scatter([best_bl.x], [best_bl.y], marker="*", s=160, color="#ff7f0e", edgecolor="k", linewidths=0.6, zorder=5)
    ax.scatter([best_cbl.x], [best_cbl.y], marker="*", s=160, color="#2ca02c", edgecolor="k", linewidths=0.6, zorder=5)

    ax.set_xlabel("Mean inject fraction")
    ax.set_ylabel("Accuracy (mean±std)")
    ax.set_xlim(-0.02, 1.02)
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
