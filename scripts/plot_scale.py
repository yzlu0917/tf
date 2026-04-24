from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Point:
    library_size: int
    condition: str
    accuracy: float
    mean_prompt_tokens: float | None


def _load_points(path: Path) -> list[Point]:
    data = json.loads(path.read_text(encoding="utf-8"))
    points: list[Point] = []
    for row in data.get("results", []):
        points.append(
            Point(
                library_size=int(row["library_size"]),
                condition=str(row["condition"]),
                accuracy=float(row["accuracy"]),
                mean_prompt_tokens=float(row["mean_prompt_tokens"]) if "mean_prompt_tokens" in row else None,
            )
        )
    return points


def _condition_sort_key(name: str) -> tuple[int, str]:
    priority = {
        "none": 0,
        "inject_all_raw": 10,
        "random_k_raw": 11,
        "retrieval_k_raw": 12,
        "inject_all_filtered": 20,
        "random_k_filtered": 21,
        "retrieval_k_filtered": 22,
    }
    return (priority.get(name, 999), name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=str, nargs="+", required=True, help="One or more scale JSONs (e.g. outputs of scripts/scale_gsm8k.py).")
    parser.add_argument("--out_png", type=str, required=True)
    parser.add_argument("--out_csv", type=str, default=None, help="Optional aggregated CSV output.")
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    inputs = [Path(p) for p in args.inputs]
    for p in inputs:
        if not p.exists():
            raise SystemExit(f"missing input: {p}")

    all_points: list[tuple[str, Point]] = []
    for p in inputs:
        tag = p.stem
        for pt in _load_points(p):
            all_points.append((tag, pt))

    library_sizes = sorted({pt.library_size for _, pt in all_points})
    conditions = sorted({pt.condition for _, pt in all_points}, key=_condition_sort_key)
    has_tokens = any(pt.mean_prompt_tokens is not None for _, pt in all_points)

    # Aggregate across files (e.g. seeds).
    acc: dict[tuple[int, str], list[float]] = {}
    toks: dict[tuple[int, str], list[float]] = {}
    for _, pt in all_points:
        key = (pt.library_size, pt.condition)
        acc.setdefault(key, []).append(float(pt.accuracy))
        if pt.mean_prompt_tokens is not None:
            toks.setdefault(key, []).append(float(pt.mean_prompt_tokens))

    rows = []
    for L in library_sizes:
        for cond in conditions:
            a = acc.get((L, cond), [])
            t = toks.get((L, cond), [])
            if not a:
                continue
            rows.append(
                {
                    "library_size": L,
                    "condition": cond,
                    "accuracy_mean": float(np.mean(a)),
                    "accuracy_std": float(np.std(a, ddof=0)) if len(a) > 1 else 0.0,
                    "n": len(a),
                    "mean_prompt_tokens_mean": float(np.mean(t)) if t else None,
                    "mean_prompt_tokens_std": float(np.std(t, ddof=0)) if len(t) > 1 else (0.0 if t else None),
                }
            )

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "library_size",
            "condition",
            "accuracy_mean",
            "accuracy_std",
            "n",
            "mean_prompt_tokens_mean",
            "mean_prompt_tokens_std",
        ]
        lines = [",".join(cols)]
        for r in rows:
            lines.append(",".join("" if r[c] is None else str(r[c]) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if has_tokens:
        fig, (ax_acc, ax_tok) = plt.subplots(1, 2, figsize=(14, 5), dpi=120)
    else:
        fig, ax_acc = plt.subplots(1, 1, figsize=(7, 5), dpi=120)
        ax_tok = None
    if args.title:
        fig.suptitle(str(args.title))

    for cond in conditions:
        xs = []
        ys = []
        yerr = []
        toks_x = []
        toks_y = []
        toks_err = []
        for L in library_sizes:
            key = (L, cond)
            a = acc.get(key, [])
            if a:
                xs.append(L)
                ys.append(float(np.mean(a)))
                yerr.append(float(np.std(a, ddof=0)) if len(a) > 1 else 0.0)
            t = toks.get(key, [])
            if t:
                toks_x.append(L)
                toks_y.append(float(np.mean(t)))
                toks_err.append(float(np.std(t, ddof=0)) if len(t) > 1 else 0.0)
        if xs:
            ax_acc.errorbar(xs, ys, yerr=yerr, marker="o", linewidth=2, capsize=3, label=cond)
        if ax_tok is not None and toks_x:
            ax_tok.errorbar(toks_x, toks_y, yerr=toks_err, marker="o", linewidth=2, capsize=3, label=cond)

    ax_acc.set_xlabel("|E| (library size)")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, alpha=0.25)
    ax_acc.legend(loc="best", fontsize=9)

    if ax_tok is not None:
        ax_tok.set_xlabel("|E| (library size)")
        ax_tok.set_ylabel("Mean prompt tokens")
        ax_tok.set_yscale("log")
        ax_tok.grid(True, which="both", alpha=0.25)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)


if __name__ == "__main__":
    main()
