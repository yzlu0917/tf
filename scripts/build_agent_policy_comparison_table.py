#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


def _to_bool(v: Any) -> bool:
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


def _to_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return int(default)
        return int(v)
    except Exception:
        return int(default)


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    for key in keys:
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {keys}")


def _bootstrap_mean_ci(diffs: np.ndarray, *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    if diffs.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(int(seed))
    n = int(diffs.shape[0])
    idx = rng.integers(0, n, size=(int(n_bootstrap), n), endpoint=False)
    means = diffs[idx].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _parse_policy(spec: str) -> tuple[str, list[str]]:
    if "=" not in spec:
        raise ValueError(f"invalid --policy spec (expected label=path1,path2,...): {spec}")
    label, paths_s = spec.split("=", 1)
    label = label.strip()
    paths = [x.strip() for x in paths_s.split(",") if x.strip()]
    if not label:
        raise ValueError(f"empty policy label in --policy spec: {spec}")
    if not paths:
        raise ValueError(f"empty paths in --policy spec: {spec}")
    return label, paths


def _load_policy_rows(paths: list[str]) -> dict[tuple[int, int], dict[str, float | int | bool]]:
    out: dict[tuple[int, int], dict[str, float | int | bool]] = {}
    for p in paths:
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
        seed = _to_int(obj.get("seed"), default=0)
        rows = list(obj.get("rows") or [])
        if not rows:
            raise ValueError(f"empty rows in: {p}")
        idx_key = _infer_idx_key(rows)
        for r in rows:
            rid = r.get(idx_key)
            if rid is None:
                continue
            key = (seed, _to_int(rid))
            if key in out:
                raise ValueError(f"duplicated key (seed,id)={key} in policy files; check inputs: {p}")
            out[key] = {
                "ok": bool(_to_bool(r.get("ok"))),
                "score": float(_to_float(r.get("policy_score"))),
                "calls": float(_to_float(r.get("policy_llm_calls"))),
                "routed": float(_to_float(r.get("policy_routed_steps"))),
                "accepted": float(_to_float(r.get("policy_accepted_second_steps"))),
                "invalid": float(_to_float(r.get("policy_invalid_actions"))),
            }
    return out


def _summary_for_keys(
    rows_map: dict[tuple[int, int], dict[str, float | int | bool]], keys: list[tuple[int, int]]
) -> dict[str, float]:
    if not keys:
        return {
            "n_total": 0.0,
            "acc_mean": 0.0,
            "score_mean": 0.0,
            "calls_per_q_mean": 0.0,
            "routed_steps_per_q_mean": 0.0,
            "accepted_second_per_q_mean": 0.0,
            "invalid_actions_per_q_mean": 0.0,
        }
    acc = np.asarray([1.0 if bool(rows_map[k]["ok"]) else 0.0 for k in keys], dtype=np.float64)
    score = np.asarray([float(rows_map[k]["score"]) for k in keys], dtype=np.float64)
    calls = np.asarray([float(rows_map[k]["calls"]) for k in keys], dtype=np.float64)
    routed = np.asarray([float(rows_map[k]["routed"]) for k in keys], dtype=np.float64)
    accepted = np.asarray([float(rows_map[k]["accepted"]) for k in keys], dtype=np.float64)
    invalid = np.asarray([float(rows_map[k]["invalid"]) for k in keys], dtype=np.float64)
    return {
        "n_total": float(len(keys)),
        "acc_mean": float(acc.mean()),
        "score_mean": float(score.mean()),
        "calls_per_q_mean": float(calls.mean()),
        "routed_steps_per_q_mean": float(routed.mean()),
        "accepted_second_per_q_mean": float(accepted.mean()),
        "invalid_actions_per_q_mean": float(invalid.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a unified policy comparison table (absolute metrics + paired deltas vs reference). "
            "Each --policy expects label=path1,path2,... where paths are run JSONs with rows[]."
        )
    )
    parser.add_argument("--policy", action="append", required=True)
    parser.add_argument("--reference", type=str, default=None)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    parsed: list[tuple[str, list[str]]] = [_parse_policy(x) for x in list(args.policy)]
    labels = [x[0] for x in parsed]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate policy labels: {labels}")
    ref_label = str(args.reference).strip() if args.reference else labels[0]
    if ref_label not in set(labels):
        raise ValueError(f"--reference '{ref_label}' not in policy labels: {labels}")

    policy_rows: dict[str, dict[tuple[int, int], dict[str, float | int | bool]]] = {}
    for label, paths in parsed:
        policy_rows[label] = _load_policy_rows(paths)

    ref_map = policy_rows[ref_label]
    rows_out: list[dict[str, Any]] = []
    details: dict[str, Any] = {"reference_policy": ref_label, "policies": {}}

    for label, _ in parsed:
        cur_map = policy_rows[label]
        shared = sorted(set(ref_map.keys()) & set(cur_map.keys()))
        if not shared:
            raise ValueError(f"no shared (seed,id) examples for pair reference={ref_label} vs policy={label}")

        cur_summary = _summary_for_keys(cur_map, shared)
        row: dict[str, Any] = {
            "policy": label,
            "reference_policy": ref_label,
            "n_total": int(cur_summary["n_total"]),
            "acc_mean": float(cur_summary["acc_mean"]),
            "score_mean": float(cur_summary["score_mean"]),
            "calls_per_q_mean": float(cur_summary["calls_per_q_mean"]),
            "routed_steps_per_q_mean": float(cur_summary["routed_steps_per_q_mean"]),
            "accepted_second_per_q_mean": float(cur_summary["accepted_second_per_q_mean"]),
            "invalid_actions_per_q_mean": float(cur_summary["invalid_actions_per_q_mean"]),
            "delta_acc_vs_ref": 0.0,
            "delta_acc_ci95_lo": 0.0,
            "delta_acc_ci95_hi": 0.0,
            "help_total": 0,
            "hurt_total": 0,
            "help_minus_hurt_total": 0,
            "mcnemar_p_two_sided": 1.0,
            "delta_score_vs_ref": 0.0,
            "delta_score_ci95_lo": 0.0,
            "delta_score_ci95_hi": 0.0,
            "delta_calls_per_q_vs_ref": 0.0,
            "delta_calls_ci95_lo": 0.0,
            "delta_calls_ci95_hi": 0.0,
        }

        if label != ref_label:
            ref_ok = np.asarray([1.0 if bool(ref_map[k]["ok"]) else 0.0 for k in shared], dtype=np.float64)
            cur_ok = np.asarray([1.0 if bool(cur_map[k]["ok"]) else 0.0 for k in shared], dtype=np.float64)
            ref_ok_b = ref_ok > 0.5
            cur_ok_b = cur_ok > 0.5
            help_total = int((~ref_ok_b & cur_ok_b).sum())
            hurt_total = int((ref_ok_b & ~cur_ok_b).sum())
            discord = help_total + hurt_total
            p_mcnemar = (
                float(binomtest(help_total, n=discord, p=0.5, alternative="two-sided").pvalue)
                if discord > 0
                else 1.0
            )
            delta_acc = float((cur_ok - ref_ok).mean())
            acc_ci_lo, acc_ci_hi = _bootstrap_mean_ci(
                cur_ok - ref_ok,
                n_bootstrap=int(args.n_bootstrap),
                seed=int(args.bootstrap_seed),
            )

            ref_score = np.asarray([float(ref_map[k]["score"]) for k in shared], dtype=np.float64)
            cur_score = np.asarray([float(cur_map[k]["score"]) for k in shared], dtype=np.float64)
            delta_score_arr = cur_score - ref_score
            delta_score = float(delta_score_arr.mean())
            score_ci_lo, score_ci_hi = _bootstrap_mean_ci(
                delta_score_arr,
                n_bootstrap=int(args.n_bootstrap),
                seed=int(args.bootstrap_seed) + 1,
            )

            ref_calls = np.asarray([float(ref_map[k]["calls"]) for k in shared], dtype=np.float64)
            cur_calls = np.asarray([float(cur_map[k]["calls"]) for k in shared], dtype=np.float64)
            delta_calls_arr = cur_calls - ref_calls
            delta_calls = float(delta_calls_arr.mean())
            calls_ci_lo, calls_ci_hi = _bootstrap_mean_ci(
                delta_calls_arr,
                n_bootstrap=int(args.n_bootstrap),
                seed=int(args.bootstrap_seed) + 2,
            )

            row.update(
                {
                    "delta_acc_vs_ref": float(delta_acc),
                    "delta_acc_ci95_lo": float(acc_ci_lo),
                    "delta_acc_ci95_hi": float(acc_ci_hi),
                    "help_total": int(help_total),
                    "hurt_total": int(hurt_total),
                    "help_minus_hurt_total": int(help_total - hurt_total),
                    "mcnemar_p_two_sided": float(p_mcnemar),
                    "delta_score_vs_ref": float(delta_score),
                    "delta_score_ci95_lo": float(score_ci_lo),
                    "delta_score_ci95_hi": float(score_ci_hi),
                    "delta_calls_per_q_vs_ref": float(delta_calls),
                    "delta_calls_ci95_lo": float(calls_ci_lo),
                    "delta_calls_ci95_hi": float(calls_ci_hi),
                }
            )

        rows_out.append(row)
        details["policies"][label] = {
            "n_total": int(row["n_total"]),
            "shared_with_reference": int(len(shared)),
            "policy_paths": parsed[labels.index(label)][1],
        }

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "policy",
        "reference_policy",
        "n_total",
        "acc_mean",
        "score_mean",
        "calls_per_q_mean",
        "routed_steps_per_q_mean",
        "accepted_second_per_q_mean",
        "invalid_actions_per_q_mean",
        "delta_acc_vs_ref",
        "delta_acc_ci95_lo",
        "delta_acc_ci95_hi",
        "help_total",
        "hurt_total",
        "help_minus_hurt_total",
        "mcnemar_p_two_sided",
        "delta_score_vs_ref",
        "delta_score_ci95_lo",
        "delta_score_ci95_hi",
        "delta_calls_per_q_vs_ref",
        "delta_calls_ci95_lo",
        "delta_calls_ci95_hi",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    payload = {
        "reference_policy": ref_label,
        "rows": rows_out,
        "details": details,
        "n_bootstrap": int(args.n_bootstrap),
        "bootstrap_seed": int(args.bootstrap_seed),
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "reference_policy": ref_label,
                "n_policies": len(rows_out),
                "out_csv": str(out_csv),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
