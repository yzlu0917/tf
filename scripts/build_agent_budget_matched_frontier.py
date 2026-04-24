from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _f(x: object, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _split_group(group: str) -> tuple[str, str]:
    g = str(group).strip()
    if not g:
        return "", ""
    parts = g.split("_", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def _is_dominated(a: dict[str, object], b: dict[str, object]) -> bool:
    """True if point a is dominated by point b (cost lower/equal, gain higher/equal)."""
    a_calls = _f(a.get("delta_calls_per_q_mean"))
    b_calls = _f(b.get("delta_calls_per_q_mean"))
    a_acc = _f(a.get("delta_acc_mean"))
    b_acc = _f(b.get("delta_acc_mean"))
    return (b_calls <= a_calls and b_acc >= a_acc) and (b_calls < a_calls or b_acc > a_acc)


def _pareto(points: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for i, a in enumerate(points):
        dom = False
        for j, b in enumerate(points):
            if i == j:
                continue
            if _is_dominated(a, b):
                dom = True
                break
        if not dom:
            out.append(a)
    out.sort(key=lambda x: (_f(x.get("delta_calls_per_q_mean")), -_f(x.get("delta_acc_mean"))))
    return out


def _best_under_budget(
    candidates: list[dict[str, object]],
    *,
    max_calls: float,
    tolerance: float,
) -> dict[str, object] | None:
    cap = float(max_calls) + float(tolerance)
    fits = [c for c in candidates if _f(c.get("delta_calls_per_q_mean")) <= cap]
    if not fits:
        return None
    fits.sort(
        key=lambda x: (
            _f(x.get("delta_acc_mean")),
            _f(x.get("help_minus_hurt_per_q_mean")),
            -_f(x.get("delta_calls_per_q_mean")),
            -_f(x.get("accept_margin")),
        ),
        reverse=True,
    )
    return fits[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", type=str, required=True)
    parser.add_argument("--rule_tag", type=str, default="ruleonly")
    parser.add_argument("--mixed_tag", type=str, default="mixed")
    parser.add_argument("--budget_tolerance", type=float, default=0.0)
    parser.add_argument("--out_points_csv", type=str, required=True)
    parser.add_argument("--out_frontier_csv", type=str, required=True)
    parser.add_argument("--out_budget_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rows = list(csv.DictReader(Path(args.summary_csv).open("r", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"empty summary csv: {args.summary_csv}")

    points: list[dict[str, object]] = []
    by_dataset_setting: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        dataset, setting = _split_group(str(r.get("group") or ""))
        p = dict(r)
        p["dataset"] = dataset
        p["setting"] = setting
        points.append(p)
        by_dataset_setting.setdefault((dataset, setting), []).append(p)

    frontiers: list[dict[str, object]] = []
    for (dataset, setting), ps in sorted(by_dataset_setting.items()):
        for p in _pareto(ps):
            row = dict(p)
            row["pareto"] = True
            frontiers.append(row)

    budget_rows: list[dict[str, object]] = []
    datasets = sorted({str(p.get("dataset") or "") for p in points if str(p.get("dataset") or "")})
    for ds in datasets:
        rule_ps = [p for p in points if str(p.get("dataset")) == ds and str(p.get("setting")).find(args.rule_tag) >= 0]
        mixed_ps = [p for p in points if str(p.get("dataset")) == ds and str(p.get("setting")).find(args.mixed_tag) >= 0]
        if not rule_ps or not mixed_ps:
            continue
        for rp in sorted(rule_ps, key=lambda x: _f(x.get("accept_margin"))):
            best_m = _best_under_budget(
                mixed_ps,
                max_calls=_f(rp.get("delta_calls_per_q_mean")),
                tolerance=float(args.budget_tolerance),
            )
            budget_rows.append(
                {
                    "dataset": ds,
                    "rule_group": str(rp.get("group") or ""),
                    "rule_margin": _f(rp.get("accept_margin")),
                    "rule_delta_acc_mean": _f(rp.get("delta_acc_mean")),
                    "rule_help_minus_hurt_per_q_mean": _f(rp.get("help_minus_hurt_per_q_mean")),
                    "rule_delta_calls_per_q_mean": _f(rp.get("delta_calls_per_q_mean")),
                    "matched_mixed_group": str(best_m.get("group") or "") if best_m else "",
                    "matched_mixed_margin": _f(best_m.get("accept_margin")) if best_m else 0.0,
                    "matched_mixed_delta_acc_mean": _f(best_m.get("delta_acc_mean")) if best_m else 0.0,
                    "matched_mixed_help_minus_hurt_per_q_mean": (
                        _f(best_m.get("help_minus_hurt_per_q_mean")) if best_m else 0.0
                    ),
                    "matched_mixed_delta_calls_per_q_mean": _f(best_m.get("delta_calls_per_q_mean")) if best_m else 0.0,
                    "mixed_minus_rule_delta_acc": (_f(best_m.get("delta_acc_mean")) - _f(rp.get("delta_acc_mean")))
                    if best_m
                    else 0.0,
                    "mixed_minus_rule_help_minus_hurt_per_q": (
                        _f(best_m.get("help_minus_hurt_per_q_mean")) - _f(rp.get("help_minus_hurt_per_q_mean"))
                    )
                    if best_m
                    else 0.0,
                    "matched_found": bool(best_m is not None),
                }
            )

    out_points = Path(args.out_points_csv)
    out_points.parent.mkdir(parents=True, exist_ok=True)
    with out_points.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0].keys()))
        writer.writeheader()
        writer.writerows(points)

    out_frontier = Path(args.out_frontier_csv)
    out_frontier.parent.mkdir(parents=True, exist_ok=True)
    with out_frontier.open("w", encoding="utf-8", newline="") as f:
        if frontiers:
            writer = csv.DictWriter(f, fieldnames=list(frontiers[0].keys()))
            writer.writeheader()
            writer.writerows(frontiers)
        else:
            f.write("")

    out_budget = Path(args.out_budget_csv)
    out_budget.parent.mkdir(parents=True, exist_ok=True)
    with out_budget.open("w", encoding="utf-8", newline="") as f:
        if budget_rows:
            writer = csv.DictWriter(f, fieldnames=list(budget_rows[0].keys()))
            writer.writeheader()
            writer.writerows(budget_rows)
        else:
            f.write("")

    payload = {
        "summary_csv": str(args.summary_csv),
        "n_points": len(points),
        "n_frontier_points": len(frontiers),
        "n_budget_rows": len(budget_rows),
        "budget_tolerance": float(args.budget_tolerance),
        "datasets": datasets,
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_points": len(points),
                "n_frontier_points": len(frontiers),
                "n_budget_rows": len(budget_rows),
                "out_points_csv": str(out_points),
                "out_frontier_csv": str(out_frontier),
                "out_budget_csv": str(out_budget),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
