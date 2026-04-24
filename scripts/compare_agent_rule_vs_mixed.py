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


def _extract_dataset(group: str, *, tag: str) -> str | None:
    g = str(group).strip()
    marker = f"_{tag}_"
    if marker in g:
        return g.split(marker, 1)[0].strip() or None
    suffix = f"_{tag}"
    if g.endswith(suffix):
        ds = g[: -len(suffix)].strip()
        return ds or None
    return None


def _parse_kv_arg(x: str, *, name: str) -> tuple[str, str]:
    if "=" not in x:
        raise ValueError(f"invalid --{name} item (expect key=value): {x}")
    key, val = x.split("=", 1)
    key = key.strip()
    val = val.strip()
    if not key or not val:
        raise ValueError(f"invalid --{name} item (empty key/value): {x}")
    return key, val


def _load_pairwise_map(items: list[str]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for x in items:
        dataset, path_str = _parse_kv_arg(x, name="pairwise_jsons")
        path = Path(path_str)
        obj = json.loads(path.read_text(encoding="utf-8"))
        out[str(dataset)] = {
            "delta_acc_mean": _f(obj.get("delta_acc_mean")),
            "help_minus_hurt_total": int(obj.get("help_minus_hurt_total") or 0),
            "mcnemar_p_two_sided": _f(obj.get("mcnemar_p_two_sided"), default=1.0),
            "delta_acc_ci95_lo": _f(obj.get("delta_acc_ci95_lo")),
            "delta_acc_ci95_hi": _f(obj.get("delta_acc_ci95_hi")),
            "n_total": int(obj.get("n_total") or 0),
            "json": str(path),
        }
    return out


def _parse_margin_pairs(items: list[str]) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for x in items:
        dataset, pair_str = _parse_kv_arg(x, name="dataset_margin_pairs")
        sep = "," if "," in pair_str else (":" if ":" in pair_str else "")
        if not sep:
            raise ValueError(
                f"invalid --dataset_margin_pairs item (expect dataset=rule_margin,mixed_margin): {x}"
            )
        r_str, m_str = pair_str.split(sep, 1)
        out[str(dataset)] = (_f(r_str), _f(m_str))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_csv", type=str, required=True)
    parser.add_argument("--rule_tag", type=str, default="ruleonly")
    parser.add_argument("--mixed_tag", type=str, default="mixed")
    parser.add_argument(
        "--pairwise_jsons",
        type=str,
        nargs="*",
        default=[],
        help="Optional dataset=path mappings from scripts/paired_compare_runs.py outputs.",
    )
    parser.add_argument(
        "--dataset_margin_pairs",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Optional dataset-specific margin mapping: dataset=rule_margin,mixed_margin "
            "(or dataset=rule_margin:mixed_margin)."
        ),
    )
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    pairwise_map = _load_pairwise_map(list(args.pairwise_jsons or []))
    margin_pairs = _parse_margin_pairs(list(args.dataset_margin_pairs or []))

    rows = list(csv.DictReader(Path(args.summary_csv).open("r", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"empty summary csv: {args.summary_csv}")

    rule_map: dict[tuple[str, float], dict[str, str]] = {}
    mixed_map: dict[tuple[str, float], dict[str, str]] = {}

    for row in rows:
        group = str(row.get("group") or "").strip()
        margin = _f(row.get("accept_margin"))

        ds_rule = _extract_dataset(group, tag=str(args.rule_tag))
        if ds_rule is not None:
            rule_map[(ds_rule, margin)] = row

        ds_mixed = _extract_dataset(group, tag=str(args.mixed_tag))
        if ds_mixed is not None:
            mixed_map[(ds_mixed, margin)] = row

    out_rows: list[dict[str, object]] = []
    key_specs: list[tuple[str, float, float]] = []
    datasets_with_explicit = set()
    for dataset, (rule_margin, mixed_margin) in sorted(margin_pairs.items(), key=lambda x: x[0]):
        if (dataset, rule_margin) not in rule_map:
            raise SystemExit(
                f"missing rule row for dataset={dataset}, rule_margin={rule_margin}; "
                "check --dataset_margin_pairs and --summary_csv"
            )
        if (dataset, mixed_margin) not in mixed_map:
            raise SystemExit(
                f"missing mixed row for dataset={dataset}, mixed_margin={mixed_margin}; "
                "check --dataset_margin_pairs and --summary_csv"
            )
        key_specs.append((dataset, float(rule_margin), float(mixed_margin)))
        datasets_with_explicit.add(str(dataset))

    implicit_keys = sorted(set(rule_map.keys()) & set(mixed_map.keys()), key=lambda x: (x[0], x[1]))
    for dataset, margin in implicit_keys:
        if str(dataset) in datasets_with_explicit:
            continue
        key_specs.append((dataset, float(margin), float(margin)))

    if not key_specs:
        raise SystemExit(
            "no paired rule/mixed rows found; check --rule_tag/--mixed_tag and --summary_csv groups"
        )

    for dataset, rule_margin, mixed_margin in key_specs:
        r = rule_map[(dataset, rule_margin)]
        m = mixed_map[(dataset, mixed_margin)]
        rule_calls = _f(r.get("delta_calls_per_q_mean"))
        mixed_calls = _f(m.get("delta_calls_per_q_mean"))
        delta_calls = mixed_calls - rule_calls
        rule_delta_acc = _f(r.get("delta_acc_mean"))
        mixed_delta_acc = _f(m.get("delta_acc_mean"))
        rule_hm = int(_f(r.get("help_minus_hurt_total")))
        mixed_hm = int(_f(m.get("help_minus_hurt_total")))
        mr_rule = _f(m.get("bank_routes_rule_mean"))
        mr_ex = _f(m.get("bank_routes_exemplar_mean"))
        mr_err = _f(m.get("bank_routes_error_mean"))
        mr_tot = mr_rule + mr_ex + mr_err
        ex_share = mr_ex / mr_tot if mr_tot > 0 else 0.0

        pair = pairwise_map.get(str(dataset)) or {}

        out_rows.append(
            {
                "dataset": str(dataset),
                "accept_margin": float(mixed_margin),
                "ruleonly_accept_margin": float(rule_margin),
                "mixed_accept_margin": float(mixed_margin),
                "ruleonly_delta_acc_mean": rule_delta_acc,
                "mixed_delta_acc_mean": mixed_delta_acc,
                "mixed_minus_ruleonly_delta_acc": mixed_delta_acc - rule_delta_acc,
                "ruleonly_help_minus_hurt_total": rule_hm,
                "mixed_help_minus_hurt_total": mixed_hm,
                "mixed_minus_ruleonly_help_minus_hurt_total": int(mixed_hm - rule_hm),
                "ruleonly_delta_calls_per_q_mean": rule_calls,
                "mixed_delta_calls_per_q_mean": mixed_calls,
                "mixed_minus_ruleonly_delta_calls_per_q": delta_calls,
                "mixed_over_ruleonly_calls_ratio": (mixed_calls / rule_calls) if rule_calls > 0 else 0.0,
                "ruleonly_routed_steps_mean": _f(r.get("policy_routed_steps_total_mean")),
                "mixed_routed_steps_mean": _f(m.get("policy_routed_steps_total_mean")),
                "mixed_exemplar_route_share": ex_share,
                "pairwise_policy_delta_acc_mean": _f(pair.get("delta_acc_mean")),
                "pairwise_policy_help_minus_hurt_total": int(pair.get("help_minus_hurt_total") or 0),
                "pairwise_policy_mcnemar_p_two_sided": _f(pair.get("mcnemar_p_two_sided"), default=1.0),
                "pairwise_policy_delta_acc_ci95_lo": _f(pair.get("delta_acc_ci95_lo")),
                "pairwise_policy_delta_acc_ci95_hi": _f(pair.get("delta_acc_ci95_hi")),
                "pairwise_n_total": int(pair.get("n_total") or 0),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    payload: dict[str, object] = {
        "summary_csv": str(args.summary_csv),
        "rule_tag": str(args.rule_tag),
        "mixed_tag": str(args.mixed_tag),
        "dataset_margin_pairs": {k: [v[0], v[1]] for k, v in margin_pairs.items()},
        "n_rows": len(out_rows),
        "rows": out_rows,
    }
    if pairwise_map:
        payload["pairwise_jsons"] = {k: v.get("json") for k, v in pairwise_map.items()}

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_rows": len(out_rows),
                "out_csv": str(out_csv),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
