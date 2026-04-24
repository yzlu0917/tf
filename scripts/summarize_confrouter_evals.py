from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(x: float | None, *, nd: int = 4) -> str:
    if x is None:
        return ""
    try:
        return f"{float(x):.{int(nd)}f}"
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("eval_jsons", type=str, nargs="+")
    args = parser.parse_args()

    rows: list[dict] = []
    for p in [Path(x) for x in args.eval_jsons]:
        obj = json.loads(p.read_text(encoding="utf-8"))
        summary = obj.get("summary", {}) if isinstance(obj, dict) else {}
        base = summary.get("baseline_mean")
        pol = summary.get("policy_mean")
        ora = summary.get("oracle_mean")
        try:
            delta = float(pol) - float(base)
        except Exception:
            delta = None
        try:
            oracle_gap = float(ora) - float(base)
        except Exception:
            oracle_gap = None

        rows.append(
            {
                "dataset": obj.get("dataset"),
                "split": obj.get("split"),
                "baseline_mean": base,
                "policy_mean": pol,
                "delta": delta,
                "oracle_mean": ora,
                "oracle_gap": oracle_gap,
                "oracle_gap_close_rate": summary.get("oracle_gap_close_rate"),
                "calls_per_query_mean": summary.get("calls_per_query_mean"),
                "inject_frac_mean": summary.get("inject_frac_mean"),
                "net_help_minus_hurt_total": summary.get("net_help_minus_hurt_total"),
                "help_injected_total": summary.get("help_injected_total"),
                "hurt_injected_total": summary.get("hurt_injected_total"),
                "policy_json": obj.get("policy_json"),
                "path": str(p),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "dataset",
        "split",
        "baseline_mean",
        "policy_mean",
        "delta",
        "oracle_mean",
        "oracle_gap",
        "oracle_gap_close_rate",
        "calls_per_query_mean",
        "inject_frac_mean",
        "net_help_minus_hurt_total",
        "help_injected_total",
        "hurt_injected_total",
        "policy_json",
        "path",
    ]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in cols))
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_cols = [
        "dataset",
        "split",
        "baseline",
        "policy",
        "Δ",
        "oracle",
        "gap-close",
        "calls/q",
        "inj_frac",
        "net(h−h)",
        "eval_json",
    ]
    md_lines = ["| " + " | ".join(md_cols) + " |", "| " + " | ".join(["---"] * len(md_cols)) + " |"]
    for r in rows:
        net = r.get("net_help_minus_hurt_total")
        net_s = "" if net is None else str(net)
        md_lines.append(
            "| "
            + " | ".join(
                [
                    str(r.get("dataset") or ""),
                    str(r.get("split") or ""),
                    _fmt(r.get("baseline_mean")),
                    _fmt(r.get("policy_mean")),
                    _fmt(r.get("delta")),
                    _fmt(r.get("oracle_mean")),
                    _fmt(r.get("oracle_gap_close_rate")),
                    _fmt(r.get("calls_per_query_mean")),
                    _fmt(r.get("inject_frac_mean")),
                    net_s,
                    str(r.get("path") or ""),
                ]
            )
            + " |"
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
