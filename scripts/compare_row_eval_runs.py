from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    for key in rows[0].keys():
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "example_id", "question_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {list(rows[0].keys())}")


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


def _load_ok_map(path: Path) -> dict[int, bool]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])
    if not rows:
        raise ValueError(f"empty rows in {path}")
    idx_key = _infer_idx_key(rows)
    out: dict[int, bool] = {}
    for row in rows:
        out[int(row[idx_key])] = _to_bool(row.get("ok"))
    return out


def _bootstrap_ci(a_ok: np.ndarray, b_ok: np.ndarray, *, n_bootstrap: int, seed: int) -> dict[str, float]:
    n = int(a_ok.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n), endpoint=False)
    a_s = a_ok[idx]
    b_s = b_ok[idx]
    delta = b_s.mean(axis=1) - a_s.mean(axis=1)
    hm = ((~a_s) & b_s).mean(axis=1) - (a_s & (~b_s)).mean(axis=1)
    return {
        "delta_acc_mean_boot": float(delta.mean()),
        "delta_acc_ci95_lo": float(np.quantile(delta, 0.025)),
        "delta_acc_ci95_hi": float(np.quantile(delta, 0.975)),
        "help_minus_hurt_per_q_ci95_lo": float(np.quantile(hm, 0.025)),
        "help_minus_hurt_per_q_ci95_hi": float(np.quantile(hm, 0.975)),
        "bootstrap_p_delta_le_0": float((delta <= 0.0).mean()),
        "bootstrap_p_hm_le_0": float((hm <= 0.0).mean()),
    }


def _binom_two_sided_p(successes: int, trials: int) -> float:
    if trials <= 0:
        return 1.0
    observed = math.comb(trials, successes) * (0.5**trials)
    total = 0.0
    for k in range(trials + 1):
        prob = math.comb(trials, k) * (0.5**trials)
        if prob <= observed + 1e-15:
            total += prob
    return float(min(max(total, 0.0), 1.0))


def _pairwise(a_map: dict[int, bool], b_map: dict[int, bool]) -> dict[str, Any]:
    shared = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not shared:
        raise ValueError("no shared ids between runs")
    a_ok = np.asarray([a_map[i] for i in shared], dtype=bool)
    b_ok = np.asarray([b_map[i] for i in shared], dtype=bool)
    help_total = int((~a_ok & b_ok).sum())
    hurt_total = int((a_ok & ~b_ok).sum())
    discord_total = help_total + hurt_total
    p_mcnemar = _binom_two_sided_p(help_total, discord_total)
    return {
        "n": int(a_ok.shape[0]),
        "a_ok": a_ok,
        "b_ok": b_ok,
        "a_acc": float(a_ok.mean()),
        "b_acc": float(b_ok.mean()),
        "delta_acc": float(b_ok.mean() - a_ok.mean()),
        "help": help_total,
        "hurt": hurt_total,
        "help_minus_hurt": int(help_total - hurt_total),
        "discordant": int(discord_total),
        "mcnemar_p_two_sided": float(p_mcnemar),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--b_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--a_name", type=str, default="a")
    parser.add_argument("--b_name", type=str, default="b")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    if len(args.a_jsons) != len(args.b_jsons):
        raise SystemExit("paired path lists must have the same length")

    all_a: list[np.ndarray] = []
    all_b: list[np.ndarray] = []
    per_seed: list[dict[str, Any]] = []
    help_total = 0
    hurt_total = 0
    discord_total = 0

    for seed_i, (a_path_str, b_path_str) in enumerate(zip(args.a_jsons, args.b_jsons, strict=True)):
        a_path = Path(a_path_str)
        b_path = Path(b_path_str)
        pair = _pairwise(_load_ok_map(a_path), _load_ok_map(b_path))
        all_a.append(pair.pop("a_ok"))
        all_b.append(pair.pop("b_ok"))
        help_total += int(pair["help"])
        hurt_total += int(pair["hurt"])
        discord_total += int(pair["discordant"])
        per_seed.append(
            {
                "seed_i": seed_i,
                "a_json": str(a_path),
                "b_json": str(b_path),
                **pair,
            }
        )

    a_ok = np.concatenate(all_a, axis=0)
    b_ok = np.concatenate(all_b, axis=0)
    pooled_p = _binom_two_sided_p(help_total, discord_total)

    out = {
        "a_name": str(args.a_name),
        "b_name": str(args.b_name),
        "n_pairs": int(len(per_seed)),
        "n_total": int(a_ok.shape[0]),
        f"{args.a_name}_acc_mean": float(a_ok.mean()),
        f"{args.b_name}_acc_mean": float(b_ok.mean()),
        "delta_acc_mean": float(b_ok.mean() - a_ok.mean()),
        "help_total": int(help_total),
        "hurt_total": int(hurt_total),
        "help_minus_hurt_total": int(help_total - hurt_total),
        "help_minus_hurt_per_q": float((help_total - hurt_total) / max(int(a_ok.shape[0]), 1)),
        "discordant_total": int(discord_total),
        "mcnemar_p_two_sided": float(pooled_p),
        **_bootstrap_ci(a_ok, b_ok, n_bootstrap=int(args.n_bootstrap), seed=int(args.bootstrap_seed)),
        "per_seed": per_seed,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_total": out["n_total"], "delta_acc_mean": out["delta_acc_mean"], "mcnemar_p_two_sided": out["mcnemar_p_two_sided"]}))


if __name__ == "__main__":
    main()
