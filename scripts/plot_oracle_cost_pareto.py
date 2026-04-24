from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SeedPoint:
    seed_name: str
    baseline_acc: float
    retrieval_acc: float
    oracle_acc: float
    gate_acc: float
    gate_inject_frac: float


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
    for k in ("gsm8k_idx", "svamp_idx", "arc_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def _oracle_acc(baseline_path: Path, retrieval_path: Path) -> float:
    base_rows = _load_rows(baseline_path)
    ret_rows = _load_rows(retrieval_path)
    id_key = _detect_id_key(base_rows)
    if _detect_id_key(ret_rows) != id_key:
        raise ValueError(f"id key mismatch between {baseline_path} and {retrieval_path}")
    base_by_id = _align_by_id(base_rows, id_key)
    ret_by_id = _align_by_id(ret_rows, id_key)
    ids = sorted(set(base_by_id) & set(ret_by_id))
    if not ids:
        raise ValueError("no overlapping ids between baseline and retrieval")
    ok = [bool(base_by_id[i].get("ok")) or bool(ret_by_id[i].get("ok")) for i in ids]
    return float(np.mean(ok))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--gates", type=str, nargs="+", required=True)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_png", type=str, required=True)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines]
    retrieval_paths = [Path(p) for p in args.retrievals]
    gate_paths = [Path(p) for p in args.gates]
    if len(baseline_paths) != len(retrieval_paths) or len(baseline_paths) != len(gate_paths):
        raise SystemExit("--baselines, --retrievals, --gates must have the same length")

    points: list[SeedPoint] = []
    for b, r, g in zip(baseline_paths, retrieval_paths, gate_paths):
        base = _load_json(b)
        ret = _load_json(r)
        gate = _load_json(g)
        points.append(
            SeedPoint(
                seed_name=g.stem,
                baseline_acc=float(base.get("metrics", {}).get("accuracy", 0.0)),
                retrieval_acc=float(ret.get("metrics", {}).get("accuracy", 0.0)),
                oracle_acc=_oracle_acc(b, r),
                gate_acc=float(gate.get("metrics", {}).get("accuracy", 0.0)),
                gate_inject_frac=float(gate.get("metrics", {}).get("inject_frac", 0.0)),
            )
        )

    # Costs are in “calls per query”: baseline=1, retrieval=1, oracle=2, gate=1+inject_frac.
    baseline_cost = np.ones(len(points), dtype=float)
    retrieval_cost = np.ones(len(points), dtype=float)
    oracle_cost = np.full(len(points), 2.0, dtype=float)
    gate_cost = np.array([1.0 + p.gate_inject_frac for p in points], dtype=float)

    baseline_acc = np.array([p.baseline_acc for p in points], dtype=float)
    retrieval_acc = np.array([p.retrieval_acc for p in points], dtype=float)
    oracle_acc = np.array([p.oracle_acc for p in points], dtype=float)
    gate_acc = np.array([p.gate_acc for p in points], dtype=float)

    def mean_std(x: np.ndarray) -> tuple[float, float]:
        return float(np.mean(x)), float(np.std(x, ddof=0))

    rows = [
        {
            "seed": p.seed_name,
            "baseline_acc": p.baseline_acc,
            "retrieval_acc": p.retrieval_acc,
            "oracle_acc": p.oracle_acc,
            "gate_acc": p.gate_acc,
            "gate_inject_frac": p.gate_inject_frac,
            "baseline_cost": 1.0,
            "retrieval_cost": 1.0,
            "oracle_cost": 2.0,
            "gate_cost": 1.0 + p.gate_inject_frac,
        }
        for p in points
    ]

    # Aggregate summary.
    summary = {
        "baseline_acc_mean": mean_std(baseline_acc)[0],
        "baseline_acc_std": mean_std(baseline_acc)[1],
        "retrieval_acc_mean": mean_std(retrieval_acc)[0],
        "retrieval_acc_std": mean_std(retrieval_acc)[1],
        "oracle_acc_mean": mean_std(oracle_acc)[0],
        "oracle_acc_std": mean_std(oracle_acc)[1],
        "gate_acc_mean": mean_std(gate_acc)[0],
        "gate_acc_std": mean_std(gate_acc)[1],
        "gate_cost_mean": mean_std(gate_cost)[0],
        "gate_cost_std": mean_std(gate_cost)[1],
        "gate_inject_frac_mean": mean_std(gate_cost - 1.0)[0],
        "gate_inject_frac_std": mean_std(gate_cost - 1.0)[1],
    }

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "seed",
        "baseline_cost",
        "baseline_acc",
        "retrieval_cost",
        "retrieval_acc",
        "gate_cost",
        "gate_acc",
        "oracle_cost",
        "oracle_acc",
        "gate_inject_frac",
    ]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(r[c]) for c in cols))
    lines.append("# summary_json," + json.dumps(summary, ensure_ascii=False))
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(1, 1, figsize=(7, 4), dpi=150)
    if args.title:
        ax.set_title(str(args.title))

    def plot_point(name: str, x: np.ndarray, y: np.ndarray, *, color: str) -> None:
        x_mean, x_std = mean_std(x)
        y_mean, y_std = mean_std(y)
        ax.errorbar([x_mean], [y_mean], xerr=[x_std], yerr=[y_std], fmt="o", capsize=4, color=color, label=name)

    plot_point("baseline", baseline_cost, baseline_acc, color="#2ca02c")
    plot_point("retrieval", retrieval_cost, retrieval_acc, color="#9467bd")
    plot_point("conf-gate", gate_cost, gate_acc, color="#1f77b4")
    plot_point("oracle", oracle_cost, oracle_acc, color="#7f7f7f")

    ax.set_xlabel("Cost (calls per query)")
    ax.set_ylabel("Accuracy (mean±std)")
    ax.set_xlim(0.9, 2.05)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)


if __name__ == "__main__":
    main()
