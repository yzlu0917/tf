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
    retrieval_acc: float
    oracle_acc: float
    both_correct: int
    both_wrong: int
    help: int
    hurt: int
    gate_acc: float | None
    gate_injected: int | None
    gate_implied_acc: float | None
    gate_tp: int | None
    gate_fn: int | None
    gate_fp: int | None
    gate_tn: int | None


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "idx"):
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


def _injected_flag(row: dict) -> bool:
    if "injected_idxs" in row:
        v = row.get("injected_idxs")
        return bool(v)
    if "injected" in row:
        return bool(row.get("injected"))
    return False


def analyze_one(*, baseline_path: Path, retrieval_path: Path, gate_path: Path | None) -> Run:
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

    base_ok = np.array([bool(base_by_id[i]["ok"]) for i in ids], dtype=bool)
    ret_ok = np.array([bool(ret_by_id[i]["ok"]) for i in ids], dtype=bool)

    both_correct = int((base_ok & ret_ok).sum())
    both_wrong = int((~base_ok & ~ret_ok).sum())
    help_ = int((~base_ok & ret_ok).sum())
    hurt = int((base_ok & ~ret_ok).sum())

    gate_acc = None
    gate_injected = None
    gate_implied_acc = None
    gate_tp = gate_fn = gate_fp = gate_tn = None
    if gate_path is not None:
        gate_rows = _load_rows(gate_path)
        if not gate_rows:
            raise ValueError(f"empty gate rows: {gate_path}")
        if _detect_id_key(gate_rows) != id_key:
            raise ValueError(f"id key mismatch between gate {gate_path} and baseline/retrieval")
        gate_by_id = _align_by_id(gate_rows, id_key)
        gate_ok = np.array([bool(gate_by_id[i]["ok"]) for i in ids], dtype=bool)
        inj = np.array([_injected_flag(gate_by_id[i]) for i in ids], dtype=bool)
        gate_acc = float(gate_ok.mean())
        gate_injected = int(inj.sum())

        # Sanity check: if the gate is only deciding inject-vs-skip, its accuracy should match
        # selecting baseline vs retrieval outputs according to `inj` (deterministic decoding).
        implied_ok = np.where(inj, ret_ok, base_ok)
        gate_implied_acc = float(implied_ok.mean())

        should_inject = (~base_ok) & ret_ok
        should_skip = base_ok & (~ret_ok)
        gate_tp = int((inj & should_inject).sum())
        gate_fn = int(((~inj) & should_inject).sum())
        gate_fp = int((inj & should_skip).sum())
        gate_tn = int(((~inj) & should_skip).sum())

    return Run(
        name=baseline_path.stem,
        n=int(len(ids)),
        baseline_acc=float(base_ok.mean()),
        retrieval_acc=float(ret_ok.mean()),
        oracle_acc=float(np.maximum(base_ok, ret_ok).mean()),
        both_correct=both_correct,
        both_wrong=both_wrong,
        help=help_,
        hurt=hurt,
        gate_acc=gate_acc,
        gate_injected=gate_injected,
        gate_implied_acc=gate_implied_acc,
        gate_tp=gate_tp,
        gate_fn=gate_fn,
        gate_fp=gate_fp,
        gate_tn=gate_tn,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--gates", type=str, nargs="*", default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, default=None)
    parser.add_argument("--out_png", type=str, default=None)
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines]
    retrieval_paths = [Path(p) for p in args.retrievals]
    if len(baseline_paths) != len(retrieval_paths):
        raise SystemExit("--baselines and --retrievals must have the same length")
    gate_paths: list[Path | None] = []
    if args.gates:
        if len(args.gates) != len(baseline_paths):
            raise SystemExit("--gates must have the same length as --baselines when provided")
        gate_paths = [Path(p) for p in args.gates]
    else:
        gate_paths = [None for _ in baseline_paths]

    runs: list[Run] = []
    for b, r, g in zip(baseline_paths, retrieval_paths, gate_paths):
        runs.append(analyze_one(baseline_path=b, retrieval_path=r, gate_path=g))

    # Print summary.
    for run in runs:
        print(
            json.dumps(
                {
                    "name": run.name,
                    "n": run.n,
                    "baseline_acc": run.baseline_acc,
                    "retrieval_acc": run.retrieval_acc,
                    "oracle_acc": run.oracle_acc,
                    "both_correct": run.both_correct,
                    "both_wrong": run.both_wrong,
                    "help": run.help,
                    "hurt": run.hurt,
                    "gate_acc": run.gate_acc,
                    "gate_injected": run.gate_injected,
                    "gate_implied_acc": run.gate_implied_acc,
                    "gate_tp": run.gate_tp,
                    "gate_fn": run.gate_fn,
                    "gate_fp": run.gate_fp,
                    "gate_tn": run.gate_tn,
                },
                ensure_ascii=False,
            )
        )

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "name",
            "n",
            "baseline_acc",
            "retrieval_acc",
            "oracle_acc",
            "both_correct",
            "both_wrong",
            "help",
            "hurt",
            "gate_acc",
            "gate_injected",
            "gate_implied_acc",
            "gate_tp",
            "gate_fn",
            "gate_fp",
            "gate_tn",
        ]
        lines = [",".join(cols)]
        for run in runs:
            row = {
                "name": run.name,
                "n": run.n,
                "baseline_acc": run.baseline_acc,
                "retrieval_acc": run.retrieval_acc,
                "oracle_acc": run.oracle_acc,
                "both_correct": run.both_correct,
                "both_wrong": run.both_wrong,
                "help": run.help,
                "hurt": run.hurt,
                "gate_acc": run.gate_acc,
                "gate_injected": run.gate_injected,
                "gate_implied_acc": run.gate_implied_acc,
                "gate_tp": run.gate_tp,
                "gate_fn": run.gate_fn,
                "gate_fp": run.gate_fp,
                "gate_tn": run.gate_tn,
            }
            lines.append(",".join("" if row[c] is None else str(row[c]) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if args.out_png:
        labels = ["baseline", "retrieval", "oracle"]
        acc_mat = np.array([[r.baseline_acc, r.retrieval_acc, r.oracle_acc] for r in runs], dtype=float)

        if any(r.gate_acc is not None for r in runs):
            labels.append("gate")
            gate_acc = np.array([float(r.gate_acc) if r.gate_acc is not None else np.nan for r in runs], dtype=float)
            acc_mat = np.concatenate([acc_mat, gate_acc[:, None]], axis=1)

        means = np.nanmean(acc_mat, axis=0)
        stds = np.nanstd(acc_mat, axis=0)

        fig, (ax_acc, ax_decomp) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
        if args.title:
            fig.suptitle(str(args.title))

        ax_acc.bar(range(len(labels)), means, yerr=stds, capsize=4)
        ax_acc.set_xticks(range(len(labels)))
        ax_acc.set_xticklabels(labels, rotation=20, ha="right")
        ax_acc.set_ylim(0.0, 1.0)
        ax_acc.set_ylabel("Accuracy (mean±std over runs)")
        ax_acc.grid(True, axis="y", alpha=0.25)

        # Stacked decomposition per run (counts).
        decomp_labels = ["both_correct", "both_wrong", "help", "hurt"]
        colors = ["#2ca02c", "#7f7f7f", "#1f77b4", "#d62728"]
        xs = np.arange(len(runs))
        bottom = np.zeros(len(runs), dtype=float)
        decomp = np.array([[r.both_correct, r.both_wrong, r.help, r.hurt] for r in runs], dtype=float)
        for i, (lab, col) in enumerate(zip(decomp_labels, colors)):
            vals = decomp[:, i]
            ax_decomp.bar(xs, vals, bottom=bottom, label=lab, color=col)
            bottom += vals
        ax_decomp.set_xticks(xs)
        ax_decomp.set_xticklabels([r.name for r in runs], rotation=20, ha="right", fontsize=8)
        ax_decomp.set_ylabel("# queries")
        ax_decomp.set_title("Per-run decomposition")
        ax_decomp.grid(True, axis="y", alpha=0.25)
        ax_decomp.legend(fontsize=8, loc="upper right")

        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_png)


if __name__ == "__main__":
    main()

