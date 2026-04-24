from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _mean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return float(sum(vals) / float(len(vals)))


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    n = float(len(vals))
    m = sum(vals) / n
    v = sum((x - m) * (x - m) for x in vals) / n
    return float(m), float(v**0.5)


def _parse_group_item(x: str) -> tuple[str, str]:
    if "=" not in x:
        raise ValueError(f"invalid group item (expect name=glob): {x}")
    name, pat = x.split("=", 1)
    name = name.strip()
    pat = pat.strip()
    if not name or not pat:
        raise ValueError(f"invalid group item (empty name/pattern): {x}")
    return name, pat


def _bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
    return False


@dataclass(frozen=True)
class SeedRun:
    group: str
    seed: int
    path: Path


def _load_rows_by_id(path: Path, *, id_field: str) -> dict[int, dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        if id_field not in r:
            continue
        idx = int(r[id_field])
        out[idx] = dict(r)
    return out


def _seed_of(path: Path) -> int:
    obj = json.loads(path.read_text(encoding="utf-8"))
    return int(obj.get("seed") or 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        required=True,
        help="name=glob pairs, e.g. scoreprior=artifacts/foo_seed*.json",
    )
    parser.add_argument("--baseline_group", type=str, default=None, help="group name used to read baseline columns")
    parser.add_argument("--id_field", type=str, default="episode_idx")
    parser.add_argument("--score_eps", type=float, default=1e-9)
    parser.add_argument("--out_runs_csv", type=str, required=True)
    parser.add_argument("--out_summary_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    group_defs = [_parse_group_item(x) for x in list(args.groups or [])]
    if not group_defs:
        raise SystemExit("no groups")
    group_names = [g for g, _ in group_defs]
    baseline_group = str(args.baseline_group or group_names[0])
    if baseline_group not in set(group_names):
        raise SystemExit(f"--baseline_group={baseline_group} not found in groups: {group_names}")

    per_group_seed: dict[str, dict[int, Path]] = {}
    for name, pat in group_defs:
        files = sorted(glob.glob(pat))
        if not files:
            raise SystemExit(f"no files for group={name} pattern={pat}")
        seed_map: dict[int, Path] = {}
        for fp in files:
            p = Path(fp)
            seed = _seed_of(p)
            if seed in seed_map:
                raise SystemExit(f"duplicate seed={seed} for group={name}: {seed_map[seed]} and {p}")
            seed_map[seed] = p
        per_group_seed[name] = seed_map

    common_seeds: set[int] | None = None
    for name in group_names:
        seeds = set(per_group_seed[name].keys())
        common_seeds = set(seeds) if common_seeds is None else (common_seeds & seeds)
    if not common_seeds:
        raise SystemExit("no common seeds across all groups")
    seeds_sorted = sorted(int(s) for s in common_seeds)

    runs_rows: list[dict[str, Any]] = []
    by_group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for seed in seeds_sorted:
        per_group_rows: dict[str, dict[int, dict[str, Any]]] = {}
        for group in group_names:
            per_group_rows[group] = _load_rows_by_id(per_group_seed[group][seed], id_field=str(args.id_field))

        ids: set[int] | None = None
        for group in group_names:
            s = set(per_group_rows[group].keys())
            ids = set(s) if ids is None else (ids & s)
        if not ids:
            raise SystemExit(f"seed={seed}: no overlapping ids across groups")
        ids_sorted = sorted(int(i) for i in ids)

        base_rows = per_group_rows[baseline_group]
        base_score = [_f(base_rows[i].get("base_score")) for i in ids_sorted]
        base_ok = [_bool(base_rows[i].get("base_ok")) for i in ids_sorted]
        base_calls = [_f(base_rows[i].get("base_llm_calls")) for i in ids_sorted]

        policy_score_by_group: dict[str, list[float]] = {}
        policy_ok_by_group: dict[str, list[bool]] = {}
        policy_calls_by_group: dict[str, list[float]] = {}
        for group in group_names:
            rows = per_group_rows[group]
            policy_score_by_group[group] = [_f(rows[i].get("policy_score")) for i in ids_sorted]
            policy_ok_by_group[group] = [_bool(rows[i].get("ok")) for i in ids_sorted]
            policy_calls_by_group[group] = [_f(rows[i].get("policy_llm_calls")) for i in ids_sorted]

        oracle_score: list[float] = []
        oracle_ok: list[bool] = []
        for j in range(len(ids_sorted)):
            best_s = float(base_score[j])
            best_ok = bool(base_ok[j])
            for g in group_names:
                s = float(policy_score_by_group[g][j])
                if s > best_s:
                    best_s = s
                ok = bool(policy_ok_by_group[g][j])
                best_ok = bool(best_ok or ok)
            oracle_score.append(float(best_s))
            oracle_ok.append(bool(best_ok))

        b_score_mean = _mean(base_score)
        o_score_mean = _mean(oracle_score)
        score_oracle_gap = float(o_score_mean - b_score_mean)

        b_acc = _mean([1.0 if x else 0.0 for x in base_ok])
        o_acc = _mean([1.0 if x else 0.0 for x in oracle_ok])
        acc_oracle_gap = float(o_acc - b_acc)

        score_potential_help = int(sum(1 for bs, os in zip(base_score, oracle_score, strict=True) if os > bs + float(args.score_eps)))
        acc_potential_help = int(sum(1 for bo, oo in zip(base_ok, oracle_ok, strict=True) if (not bo) and oo))

        for group in group_names:
            p_score = policy_score_by_group[group]
            p_ok = policy_ok_by_group[group]
            p_calls = policy_calls_by_group[group]

            p_score_mean = _mean(p_score)
            p_acc = _mean([1.0 if x else 0.0 for x in p_ok])
            d_score = float(p_score_mean - b_score_mean)
            d_acc = float(p_acc - b_acc)
            d_calls = _mean([pc - bc for pc, bc in zip(p_calls, base_calls, strict=True)])

            score_help = int(sum(1 for bs, ps in zip(base_score, p_score, strict=True) if ps > bs + float(args.score_eps)))
            score_hurt = int(sum(1 for bs, ps in zip(base_score, p_score, strict=True) if ps < bs - float(args.score_eps)))
            acc_help = int(sum(1 for bo, po in zip(base_ok, p_ok, strict=True) if (not bo) and po))
            acc_hurt = int(sum(1 for bo, po in zip(base_ok, p_ok, strict=True) if bo and (not po)))

            row = {
                "group": group,
                "seed": int(seed),
                "n": int(len(ids_sorted)),
                "baseline_group": baseline_group,
                "score_base_mean": b_score_mean,
                "score_policy_mean": p_score_mean,
                "score_oracle_mean": o_score_mean,
                "score_delta_mean": d_score,
                "score_oracle_gap_mean": score_oracle_gap,
                "score_gap_close_rate": (d_score / score_oracle_gap) if score_oracle_gap > 0.0 else 0.0,
                "score_help_count": int(score_help),
                "score_hurt_count": int(score_hurt),
                "score_potential_help_count": int(score_potential_help),
                "score_help_capture_rate": (float(score_help) / float(score_potential_help)) if score_potential_help > 0 else 0.0,
                "acc_base_mean": b_acc,
                "acc_policy_mean": p_acc,
                "acc_oracle_mean": o_acc,
                "acc_delta_mean": d_acc,
                "acc_oracle_gap_mean": acc_oracle_gap,
                "acc_gap_close_rate": (d_acc / acc_oracle_gap) if acc_oracle_gap > 0.0 else 0.0,
                "acc_help_count": int(acc_help),
                "acc_hurt_count": int(acc_hurt),
                "acc_potential_help_count": int(acc_potential_help),
                "acc_help_capture_rate": (float(acc_help) / float(acc_potential_help)) if acc_potential_help > 0 else 0.0,
                "delta_calls_per_q": float(d_calls),
                "source_json": str(per_group_seed[group][seed]),
            }
            runs_rows.append(row)
            by_group_rows[group].append(row)

    out_runs = Path(args.out_runs_csv)
    out_runs.parent.mkdir(parents=True, exist_ok=True)
    with out_runs.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs_rows[0].keys()))
        w.writeheader()
        w.writerows(runs_rows)

    summary_rows: list[dict[str, Any]] = []
    for group in sorted(by_group_rows.keys()):
        rows = by_group_rows[group]

        score_base_vals = [_f(r.get("score_base_mean")) for r in rows]
        score_policy_vals = [_f(r.get("score_policy_mean")) for r in rows]
        score_oracle_vals = [_f(r.get("score_oracle_mean")) for r in rows]
        score_delta_vals = [_f(r.get("score_delta_mean")) for r in rows]
        score_gap_close_vals = [_f(r.get("score_gap_close_rate")) for r in rows]

        acc_base_vals = [_f(r.get("acc_base_mean")) for r in rows]
        acc_policy_vals = [_f(r.get("acc_policy_mean")) for r in rows]
        acc_oracle_vals = [_f(r.get("acc_oracle_mean")) for r in rows]
        acc_delta_vals = [_f(r.get("acc_delta_mean")) for r in rows]
        acc_gap_close_vals = [_f(r.get("acc_gap_close_rate")) for r in rows]

        calls_vals = [_f(r.get("delta_calls_per_q")) for r in rows]

        score_delta_mean, score_delta_std = _mean_std(score_delta_vals)
        score_gap_close_mean, score_gap_close_std = _mean_std(score_gap_close_vals)
        acc_delta_mean, acc_delta_std = _mean_std(acc_delta_vals)
        acc_gap_close_mean, acc_gap_close_std = _mean_std(acc_gap_close_vals)
        calls_mean, calls_std = _mean_std(calls_vals)

        summary_rows.append(
            {
                "group": group,
                "n_seeds": int(len(rows)),
                "n_total": int(sum(int(r.get("n") or 0) for r in rows)),
                "baseline_group": baseline_group,
                "score_base_mean": _mean(score_base_vals),
                "score_policy_mean": _mean(score_policy_vals),
                "score_oracle_mean": _mean(score_oracle_vals),
                "score_delta_mean": score_delta_mean,
                "score_delta_std": score_delta_std,
                "score_oracle_gap_mean": _mean([_f(r.get("score_oracle_gap_mean")) for r in rows]),
                "score_gap_close_mean": score_gap_close_mean,
                "score_gap_close_std": score_gap_close_std,
                "score_help_total": int(sum(int(r.get("score_help_count") or 0) for r in rows)),
                "score_hurt_total": int(sum(int(r.get("score_hurt_count") or 0) for r in rows)),
                "score_potential_help_total": int(sum(int(r.get("score_potential_help_count") or 0) for r in rows)),
                "score_help_capture_rate_global": (
                    float(sum(int(r.get("score_help_count") or 0) for r in rows))
                    / float(max(sum(int(r.get("score_potential_help_count") or 0) for r in rows), 1))
                ),
                "acc_base_mean": _mean(acc_base_vals),
                "acc_policy_mean": _mean(acc_policy_vals),
                "acc_oracle_mean": _mean(acc_oracle_vals),
                "acc_delta_mean": acc_delta_mean,
                "acc_delta_std": acc_delta_std,
                "acc_oracle_gap_mean": _mean([_f(r.get("acc_oracle_gap_mean")) for r in rows]),
                "acc_gap_close_mean": acc_gap_close_mean,
                "acc_gap_close_std": acc_gap_close_std,
                "acc_help_total": int(sum(int(r.get("acc_help_count") or 0) for r in rows)),
                "acc_hurt_total": int(sum(int(r.get("acc_hurt_count") or 0) for r in rows)),
                "acc_potential_help_total": int(sum(int(r.get("acc_potential_help_count") or 0) for r in rows)),
                "acc_help_capture_rate_global": (
                    float(sum(int(r.get("acc_help_count") or 0) for r in rows))
                    / float(max(sum(int(r.get("acc_potential_help_count") or 0) for r in rows), 1))
                ),
                "delta_calls_per_q_mean": calls_mean,
                "delta_calls_per_q_std": calls_std,
                "objective_score_gapclose_minus_cost": float(score_gap_close_mean - calls_mean),
                "objective_acc_gapclose_minus_cost": float(acc_gap_close_mean - calls_mean),
            }
        )

    out_summary = Path(args.out_summary_csv)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    payload = {
        "groups": group_names,
        "baseline_group": baseline_group,
        "seeds": seeds_sorted,
        "runs_rows": runs_rows,
        "summary_rows": summary_rows,
        "best_by_score_gap_close": (
            sorted(summary_rows, key=lambda r: (_f(r.get("score_gap_close_mean")), -_f(r.get("delta_calls_per_q_mean"))), reverse=True)[0]
            if summary_rows
            else None
        ),
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_groups": len(group_names),
                "n_common_seeds": len(seeds_sorted),
                "n_runs_rows": len(runs_rows),
                "out_runs_csv": str(out_runs),
                "out_summary_csv": str(out_summary),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

