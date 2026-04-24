from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SweepSummary:
    dataset: str
    signal: str
    best_percentile: int
    best_threshold: float
    best_mean_acc: float
    best_std_acc: float
    best_inject_frac: float
    baseline_mean_acc: float
    retrieval_mean_acc: float
    best_delta_vs_baseline: float
    best_delta_vs_retrieval: float
    best_help_captured: float
    best_hurt_injected: float


def _parse_dataset_signal(path: Path) -> tuple[str, str]:
    m = re.match(r"paper_conf_signal_(.+?)_(.+?)_sweep\.csv$", path.name)
    if not m:
        raise ValueError(f"unexpected sweep filename format: {path.name}")
    return m.group(1), m.group(2)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    if not rows:
        raise ValueError(f"empty sweep csv: {path}")
    return rows


def _to_float(row: dict[str, str], key: str) -> float:
    v = row.get(key)
    if v is None or v == "":
        raise ValueError(f"missing key {key!r} in row")
    return float(v)


def _to_int(row: dict[str, str], key: str) -> int:
    v = row.get(key)
    if v is None or v == "":
        raise ValueError(f"missing key {key!r} in row")
    return int(float(v))


def summarize_file(path: Path) -> SweepSummary:
    dataset, signal = _parse_dataset_signal(path)
    rows = _read_rows(path)

    # Baseline/retrieval correspond to no-inject and always-inject endpoints.
    baseline_row = min(rows, key=lambda r: _to_int(r, "percentile"))
    retrieval_row = max(rows, key=lambda r: _to_int(r, "percentile"))
    best_row = max(rows, key=lambda r: _to_float(r, "mean_acc"))

    baseline = _to_float(baseline_row, "mean_acc")
    retrieval = _to_float(retrieval_row, "mean_acc")
    best_acc = _to_float(best_row, "mean_acc")

    return SweepSummary(
        dataset=dataset,
        signal=signal,
        best_percentile=_to_int(best_row, "percentile"),
        best_threshold=_to_float(best_row, "threshold"),
        best_mean_acc=best_acc,
        best_std_acc=_to_float(best_row, "std_acc"),
        best_inject_frac=_to_float(best_row, "mean_inject_frac"),
        baseline_mean_acc=baseline,
        retrieval_mean_acc=retrieval,
        best_delta_vs_baseline=best_acc - baseline,
        best_delta_vs_retrieval=best_acc - retrieval,
        best_help_captured=_to_float(best_row, "mean_help_captured"),
        best_hurt_injected=_to_float(best_row, "mean_hurt_injected"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in_csvs",
        nargs="+",
        required=True,
        help="Input sweep csv files (e.g., artifacts/paper_conf_signal_*_sweep.csv).",
    )
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    summaries = [summarize_file(Path(p)) for p in args.in_csvs]
    summaries.sort(key=lambda s: (s.dataset, s.signal))

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "signal",
                "best_percentile",
                "best_threshold",
                "best_mean_acc",
                "best_std_acc",
                "best_inject_frac",
                "baseline_mean_acc",
                "retrieval_mean_acc",
                "best_delta_vs_baseline",
                "best_delta_vs_retrieval",
                "best_help_captured",
                "best_hurt_injected",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.dataset,
                    s.signal,
                    s.best_percentile,
                    s.best_threshold,
                    s.best_mean_acc,
                    s.best_std_acc,
                    s.best_inject_frac,
                    s.baseline_mean_acc,
                    s.retrieval_mean_acc,
                    s.best_delta_vs_baseline,
                    s.best_delta_vs_retrieval,
                    s.best_help_captured,
                    s.best_hurt_injected,
                ]
            )

    for s in summaries:
        print(
            f"{s.dataset:>10s} | {s.signal:>8s} | best p{s.best_percentile:>3d} | "
            f"acc {s.best_mean_acc:.4f} | inject {s.best_inject_frac:.4f} | "
            f"base {s.baseline_mean_acc:.4f} | retr {s.retrieval_mean_acc:.4f}"
        )


if __name__ == "__main__":
    main()
