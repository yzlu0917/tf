from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Run:
    name: str
    n: int
    baseline_acc: float
    gate_acc: float
    delta_acc: float
    injected: int
    inject_frac: float
    help: int
    hurt: int
    net: int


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


def _injected_flag(row: dict) -> bool:
    if "injected" in row:
        return bool(row.get("injected"))
    if "injected_idxs" in row:
        return bool(row.get("injected_idxs"))
    return False


def analyze_one(*, baseline_path: Path, gate_path: Path) -> Run:
    base_rows = _load_rows(baseline_path)
    gate_rows = _load_rows(gate_path)
    if not base_rows or not gate_rows:
        raise ValueError("empty baseline or gate rows")

    id_key = _detect_id_key(base_rows)
    if _detect_id_key(gate_rows) != id_key:
        raise ValueError(f"id key mismatch between {baseline_path} and {gate_path}")

    base_by_id = _align_by_id(base_rows, id_key)
    gate_by_id = _align_by_id(gate_rows, id_key)
    ids = sorted(set(base_by_id) & set(gate_by_id))
    if not ids:
        raise ValueError("no overlapping ids between baseline and gate")

    base_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    gate_ok = np.array([bool(gate_by_id[i]["ok"]) for i in ids], dtype=bool)
    inj = np.array([_injected_flag(gate_by_id[i]) for i in ids], dtype=bool)

    help_ = int((~base_ok & gate_ok).sum())
    hurt = int((base_ok & ~gate_ok).sum())
    injected = int(inj.sum())
    n = int(len(ids))
    baseline_acc = float(base_ok.mean())
    gate_acc = float(gate_ok.mean())
    return Run(
        name=gate_path.stem,
        n=n,
        baseline_acc=baseline_acc,
        gate_acc=gate_acc,
        delta_acc=gate_acc - baseline_acc,
        injected=injected,
        inject_frac=injected / max(n, 1),
        help=help_,
        hurt=hurt,
        net=help_ - hurt,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", type=str, nargs="+", required=True)
    parser.add_argument("--gates", type=str, nargs="+", required=True)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--out_png", type=str, default=None)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines]
    gate_paths = [Path(p) for p in args.gates]
    if len(baseline_paths) != len(gate_paths):
        raise SystemExit("--baselines and --gates must have the same length")

    runs: list[Run] = []
    for b, g in zip(baseline_paths, gate_paths):
        runs.append(analyze_one(baseline_path=b, gate_path=g))

    for r in runs:
        print(json.dumps(r.__dict__, ensure_ascii=False))

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "name",
            "n",
            "baseline_acc",
            "gate_acc",
            "delta_acc",
            "injected",
            "inject_frac",
            "help",
            "hurt",
            "net",
        ]
        lines = [",".join(cols)]
        for r in runs:
            row = {c: getattr(r, c) for c in cols}
            lines.append(",".join(str(row[c]) for c in cols))

        # Add mean/std lines for convenience.
        def _mean_std(xs: list[float]) -> tuple[float, float]:
            a = np.array(xs, dtype=float)
            return float(np.mean(a)), float(np.std(a, ddof=0))

        base_mean, base_std = _mean_std([r.baseline_acc for r in runs])
        gate_mean, gate_std = _mean_std([r.gate_acc for r in runs])
        delta_mean, delta_std = _mean_std([r.delta_acc for r in runs])
        inj_mean, inj_std = _mean_std([r.inject_frac for r in runs])
        help_mean, help_std = _mean_std([float(r.help) for r in runs])
        hurt_mean, hurt_std = _mean_std([float(r.hurt) for r in runs])
        net_mean, net_std = _mean_std([float(r.net) for r in runs])

        lines.append(",".join(["mean", str(runs[0].n), str(base_mean), str(gate_mean), str(delta_mean), "", str(inj_mean), str(help_mean), str(hurt_mean), str(net_mean)]))
        lines.append(",".join(["std", "0", str(base_std), str(gate_std), str(delta_std), "", str(inj_std), str(help_std), str(hurt_std), str(net_std)]))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_png:
        base_acc = np.array([r.baseline_acc for r in runs], dtype=float)
        gate_acc = np.array([r.gate_acc for r in runs], dtype=float)
        help_ = np.array([r.help for r in runs], dtype=float)
        hurt = np.array([r.hurt for r in runs], dtype=float)
        inj_frac = np.array([r.inject_frac for r in runs], dtype=float)

        fig, (ax_acc, ax_decomp) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
        if args.title:
            fig.suptitle(str(args.title))

        labels = ["baseline", "gate"]
        means = [float(base_acc.mean()), float(gate_acc.mean())]
        stds = [float(base_acc.std(ddof=0)), float(gate_acc.std(ddof=0))]
        ax_acc.bar(range(len(labels)), means, yerr=stds, capsize=4)
        ax_acc.set_xticks(range(len(labels)))
        ax_acc.set_xticklabels(labels, rotation=15, ha="right")
        ax_acc.set_ylim(0.0, 1.0)
        ax_acc.set_ylabel("Accuracy (mean±std)")
        ax_acc.grid(True, axis="y", alpha=0.25)

        labels2 = ["help", "hurt"]
        means2 = [float(help_.mean()), float(hurt.mean())]
        stds2 = [float(help_.std(ddof=0)), float(hurt.std(ddof=0))]
        ax_decomp.bar(range(len(labels2)), means2, yerr=stds2, capsize=4, color=["#1f77b4", "#d62728"])
        ax_decomp.set_xticks(range(len(labels2)))
        ax_decomp.set_xticklabels(labels2)
        ax_decomp.set_ylabel("Count (mean±std)")
        ax_decomp.grid(True, axis="y", alpha=0.25)
        ax_decomp.set_title(f"mean inject_frac={float(inj_frac.mean()):.3f}")

        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_png)


if __name__ == "__main__":
    main()
