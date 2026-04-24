from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _resolve_auto_path(value: str, candidates: list[str], label: str) -> Path:
    if value != "auto":
        p = Path(value)
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")
        return p
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError(f"{label} auto resolution failed; checked: {candidates}")


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _to_int(v: Any) -> int | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


def _find_row(rows: list[dict[str, str]], key: str, value: str) -> dict[str, str]:
    for r in rows:
        if str(r.get(key, "")).strip() == value:
            return r
    raise ValueError(f"row not found: {key}={value}")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            out = {}
            for k in fieldnames:
                v = r.get(k)
                out[k] = "" if v is None else v
            w.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build cross-benchmark mainline claims summary for agent governance."
    )
    parser.add_argument(
        "--webshop_source_csv",
        type=str,
        default="artifacts/agent_webshop_hg0_eval100_seeds012345678_notrust_vs_v4autoretirev2_source_table.csv",
    )
    parser.add_argument("--webshop_policy", type=str, default="v4_autoretirev2")
    parser.add_argument(
        "--webshop_policies",
        type=str,
        default="",
        help="Comma-separated policy list in webshop_source_csv; if set, overrides --webshop_policy.",
    )
    parser.add_argument(
        "--webshop_comparison_prefix",
        type=str,
        default="notrust",
        help="Comparison prefix shown as '<prefix>-><policy>' for WebShop rows.",
    )
    parser.add_argument(
        "--science_summary_csv",
        type=str,
        default="auto",
    )
    parser.add_argument(
        "--science_pairwise_snapshot_csv",
        type=str,
        default="auto",
    )
    parser.add_argument(
        "--science_pairwise_acc_json",
        type=str,
        default="auto",
    )
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    args = parser.parse_args()

    science_summary_csv = _resolve_auto_path(
        args.science_summary_csv,
        [
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_summary.csv",
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_summary.csv",
        ],
        "science_summary_csv",
    )
    science_pairwise_snapshot_csv = _resolve_auto_path(
        args.science_pairwise_snapshot_csv,
        [
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_vs_adaptive_pairwise_snapshot.csv",
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_vs_adaptive_pairwise_snapshot.csv",
        ],
        "science_pairwise_snapshot_csv",
    )
    science_pairwise_acc_json = _resolve_auto_path(
        args.science_pairwise_acc_json,
        [
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012345_scoreprior_to_adaptive_pairwise_acc.json",
            "artifacts/agent_scienceworld_qwen3_8b_eval100_seeds012_scoreprior_to_adaptive_pairwise_acc.json",
        ],
        "science_pairwise_acc_json",
    )

    webshop_rows = _read_csv(Path(args.webshop_source_csv))
    webshop_policies = [x.strip() for x in str(args.webshop_policies or "").split(",") if x.strip()]
    if not webshop_policies:
        webshop_policies = [str(args.webshop_policy).strip()]
    if not webshop_policies:
        raise ValueError("no webshop policy specified")

    science_summary_rows = _read_csv(science_summary_csv)
    science_pairwise_rows = _read_csv(science_pairwise_snapshot_csv)
    if not science_pairwise_rows:
        raise ValueError(f"empty pairwise snapshot: {science_pairwise_snapshot_csv}")
    science_pairwise = science_pairwise_rows[0]
    science_acc = json.loads(science_pairwise_acc_json.read_text(encoding="utf-8"))

    pairwise_claims: list[dict[str, Any]] = []
    for pol in webshop_policies:
        webshop = _find_row(webshop_rows, "policy", pol)
        pairwise_claims.append(
            {
                "benchmark": "webshop_hg0_test",
                "comparison": f"{args.webshop_comparison_prefix}->{pol}",
                "n_total": _to_int(webshop.get("n_total")),
                "delta_acc_mean": _to_float(webshop.get("delta_acc_vs_ref")),
                "delta_acc_ci95_lo": _to_float(webshop.get("delta_acc_ci95_lo")),
                "delta_acc_ci95_hi": _to_float(webshop.get("delta_acc_ci95_hi")),
                "help_total": _to_int(webshop.get("help_total")),
                "hurt_total": _to_int(webshop.get("hurt_total")),
                "help_minus_hurt_total": _to_int(webshop.get("help_minus_hurt_total")),
                "mcnemar_p_two_sided": _to_float(webshop.get("mcnemar_p_two_sided")),
                "delta_score_mean": _to_float(webshop.get("delta_score_vs_ref")),
                "delta_score_ci95_lo": _to_float(webshop.get("delta_score_ci95_lo")),
                "delta_score_ci95_hi": _to_float(webshop.get("delta_score_ci95_hi")),
                "delta_calls_per_q_mean": _to_float(webshop.get("delta_calls_per_q_vs_ref")),
                "delta_calls_ci95_lo": _to_float(webshop.get("delta_calls_ci95_lo")),
                "delta_calls_ci95_hi": _to_float(webshop.get("delta_calls_ci95_hi")),
            }
        )

    pairwise_claims.append(
        {
            "benchmark": "scienceworld_test",
            "comparison": "scoreprior_m0->adaptiveb14",
            "n_total": _to_int(science_acc.get("n_total")),
            "delta_acc_mean": _to_float(science_acc.get("delta_acc_mean")),
            "delta_acc_ci95_lo": _to_float(science_acc.get("delta_acc_ci95_lo")),
            "delta_acc_ci95_hi": _to_float(science_acc.get("delta_acc_ci95_hi")),
            "help_total": _to_int(science_acc.get("help_total")),
            "hurt_total": _to_int(science_acc.get("hurt_total")),
            "help_minus_hurt_total": _to_int(science_acc.get("help_minus_hurt_total")),
            "mcnemar_p_two_sided": _to_float(science_acc.get("mcnemar_p_two_sided")),
            "delta_score_mean": _to_float(science_pairwise.get("delta_score_mean")),
            "delta_score_ci95_lo": _to_float(science_pairwise.get("delta_score_ci95_lo")),
            "delta_score_ci95_hi": _to_float(science_pairwise.get("delta_score_ci95_hi")),
            "delta_calls_per_q_mean": _to_float(science_pairwise.get("delta_calls_per_q_mean")),
            "delta_calls_ci95_lo": None,
            "delta_calls_ci95_hi": None,
        }
    )

    science_ops: list[dict[str, Any]] = []
    for g in ("scoreprior_m0", "adaptiveb14"):
        row = _find_row(science_summary_rows, "group", g)
        score_delta_mean = _to_float(row.get("delta_score_mean"))
        if score_delta_mean is None:
            score_delta_mean = _to_float(row.get("score_delta_mean"))
        score_delta_std = _to_float(row.get("delta_score_std"))
        if score_delta_std is None:
            score_delta_std = _to_float(row.get("score_delta_std"))
        acc_delta_mean = _to_float(row.get("delta_acc_mean"))
        if acc_delta_mean is None:
            acc_delta_mean = _to_float(row.get("acc_delta_mean"))
        science_ops.append(
            {
                "group": g,
                "n_seeds": _to_int(row.get("n_seeds")),
                "delta_acc_mean": acc_delta_mean,
                "delta_score_mean": score_delta_mean,
                "delta_score_std": score_delta_std,
                "delta_calls_per_q_mean": _to_float(row.get("delta_calls_per_q_mean")),
                "delta_calls_per_q_std": _to_float(row.get("delta_calls_per_q_std")),
            }
        )

    out_obj = {
        "pairwise_claims": pairwise_claims,
        "scienceworld_operating_points": science_ops,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _write_csv(Path(args.out_csv), pairwise_claims)

    lines: list[str] = []
    lines.append("# Agent Mainline Claims (auto-generated)")
    lines.append("")
    lines.append("## Cross-benchmark paired claims")
    for r in pairwise_claims:
        lines.append(
            f"- {r['benchmark']} ({r['comparison']}): "
            f"n={r['n_total']}, "
            f"delta_acc={_fmt(r['delta_acc_mean'])} "
            f"CI[{_fmt(r['delta_acc_ci95_lo'])},{_fmt(r['delta_acc_ci95_hi'])}], "
            f"help-hurt={r['help_minus_hurt_total']} "
            f"({r['help_total']}/{r['hurt_total']}), "
            f"delta_score={_fmt(r['delta_score_mean'])} "
            f"CI[{_fmt(r['delta_score_ci95_lo'])},{_fmt(r['delta_score_ci95_hi'])}], "
            f"delta_calls/q={_fmt(r['delta_calls_per_q_mean'])}"
        )
    lines.append("")
    lines.append("## ScienceWorld operating points (absolute vs baseline)")
    for r in science_ops:
        lines.append(
            f"- {r['group']}: delta_acc={_fmt(r['delta_acc_mean'])}, "
            f"delta_score={_fmt(r['delta_score_mean'])}, "
            f"delta_calls/q={_fmt(r['delta_calls_per_q_mean'])}"
        )
    lines.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"science_summary_csv={science_summary_csv}")
    print(f"science_pairwise_snapshot_csv={science_pairwise_snapshot_csv}")
    print(f"science_pairwise_acc_json={science_pairwise_acc_json}")
    print(f"wrote {Path(args.out_csv)}")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
