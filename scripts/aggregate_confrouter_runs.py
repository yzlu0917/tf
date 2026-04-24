from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Row:
    dataset: str
    split: str
    n_seeds: int
    baseline_mean: float
    baseline_std: float
    policy_mean: float
    policy_std: float
    oracle_mean: float
    oracle_std: float
    calls_per_query_mean: float
    inject_frac_mean: float
    oracle_gap_close_rate: float | None
    help_capture_rate_total: float | None
    net_help_minus_hurt_per_query: float | None
    policy_json: str | None
    eval_json: str


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _f(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def _maybe(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if v != v:  # NaN
        return None
    return v


def _collect_one(path: Path) -> Row:
    obj = _load(path)
    summary = obj.get("summary") or {}
    return Row(
        dataset=str(obj.get("dataset") or ""),
        split=str(obj.get("split") or ""),
        n_seeds=int(obj.get("n_seeds") or len(obj.get("per_seed") or []) or 0),
        baseline_mean=_f(summary.get("baseline_mean")),
        baseline_std=_f(summary.get("baseline_std")),
        policy_mean=_f(summary.get("policy_mean")),
        policy_std=_f(summary.get("policy_std")),
        oracle_mean=_f(summary.get("oracle_mean")),
        oracle_std=_f(summary.get("oracle_std")),
        calls_per_query_mean=_f(summary.get("calls_per_query_mean", 1.0)),
        inject_frac_mean=_f(summary.get("inject_frac_mean", 0.0)),
        oracle_gap_close_rate=_maybe(summary.get("oracle_gap_close_rate")),
        help_capture_rate_total=_maybe(summary.get("help_capture_rate_total")),
        net_help_minus_hurt_per_query=_maybe(summary.get("net_help_minus_hurt_per_query")),
        policy_json=(str(obj.get("policy_json")) if obj.get("policy_json") else None),
        eval_json=str(path),
    )


def _fmt_pm(mean: float, std: float) -> str:
    return f"{mean:.3f}±{std:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--title", type=str, default="ConfRouter clean protocol summary")
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_csv", type=str, default=None)
    args = parser.parse_args()

    rows = [_collect_one(Path(p)) for p in args.eval_jsons]
    rows = sorted(rows, key=lambda r: (r.dataset, r.split))

    lines: list[str] = []
    lines.append(f"# {args.title}".strip())
    lines.append("")
    lines.append("| dataset | split | baseline | policy | oracle | calls/q | inj_frac | gap_close | help_capture | net_help−hurt |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        gap = "" if r.oracle_gap_close_rate is None else f"{r.oracle_gap_close_rate:.3f}"
        hcap = "" if r.help_capture_rate_total is None else f"{r.help_capture_rate_total:.3f}"
        net = "" if r.net_help_minus_hurt_per_query is None else f"{r.net_help_minus_hurt_per_query:.4f}"
        lines.append(
            "| "
            + " | ".join(
                [
                    r.dataset,
                    r.split,
                    _fmt_pm(r.baseline_mean, r.baseline_std),
                    _fmt_pm(r.policy_mean, r.policy_std),
                    _fmt_pm(r.oracle_mean, r.oracle_std),
                    f"{r.calls_per_query_mean:.3f}",
                    f"{r.inject_frac_mean:.3f}",
                    gap,
                    hcap,
                    net,
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Artifacts")
    for r in rows:
        lines.append(f"- `{r.eval_json}`")
        if r.policy_json:
            lines.append(f"- `{r.policy_json}`")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "dataset",
            "split",
            "n_seeds",
            "baseline_mean",
            "baseline_std",
            "policy_mean",
            "policy_std",
            "oracle_mean",
            "oracle_std",
            "calls_per_query_mean",
            "inject_frac_mean",
            "oracle_gap_close_rate",
            "help_capture_rate_total",
            "net_help_minus_hurt_per_query",
            "policy_json",
            "eval_json",
        ]
        csv_lines = [",".join(cols)]
        for r in rows:
            row = {
                "dataset": r.dataset,
                "split": r.split,
                "n_seeds": r.n_seeds,
                "baseline_mean": r.baseline_mean,
                "baseline_std": r.baseline_std,
                "policy_mean": r.policy_mean,
                "policy_std": r.policy_std,
                "oracle_mean": r.oracle_mean,
                "oracle_std": r.oracle_std,
                "calls_per_query_mean": r.calls_per_query_mean,
                "inject_frac_mean": r.inject_frac_mean,
                "oracle_gap_close_rate": ("" if r.oracle_gap_close_rate is None else r.oracle_gap_close_rate),
                "help_capture_rate_total": ("" if r.help_capture_rate_total is None else r.help_capture_rate_total),
                "net_help_minus_hurt_per_query": ("" if r.net_help_minus_hurt_per_query is None else r.net_help_minus_hurt_per_query),
                "policy_json": ("" if not r.policy_json else r.policy_json),
                "eval_json": r.eval_json,
            }
            csv_lines.append(",".join(str(row[c]) for c in cols))
        out_csv.write_text("\n".join(csv_lines).rstrip() + "\n", encoding="utf-8")

    print(json.dumps({"rows": len(rows), "out_md": str(out_md), "out_csv": str(args.out_csv) if args.out_csv else None}, indent=2))


if __name__ == "__main__":
    main()

