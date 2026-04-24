from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    for key in keys:
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {keys}")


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


def _norm_id(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _bootstrap_ci(
    *,
    a_ok: np.ndarray,
    b_ok: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = int(a_ok.shape[0])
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

    a_paths = [Path(p) for p in args.a_jsons]
    b_paths = [Path(p) for p in args.b_jsons]
    if len(a_paths) != len(b_paths):
        raise SystemExit("--a_jsons and --b_jsons must have the same length")

    per_seed: list[dict[str, Any]] = []
    all_a: list[bool] = []
    all_b: list[bool] = []

    for seed_i, (a_path, b_path) in enumerate(zip(a_paths, b_paths, strict=True)):
        a_obj = json.loads(a_path.read_text(encoding="utf-8"))
        b_obj = json.loads(b_path.read_text(encoding="utf-8"))
        a_rows = list(a_obj.get("rows") or [])
        b_rows = list(b_obj.get("rows") or [])
        if not a_rows or not b_rows:
            raise SystemExit(f"empty rows in pair: {a_path} , {b_path}")
        a_idx_key = _infer_idx_key(a_rows)
        b_idx_key = _infer_idx_key(b_rows)
        a_map = {
            key: _to_bool(r.get("ok"))
            for r in a_rows
            if (key := _norm_id(r.get(a_idx_key))) is not None
        }
        b_map = {
            key: _to_bool(r.get("ok"))
            for r in b_rows
            if (key := _norm_id(r.get(b_idx_key))) is not None
        }
        shared = sorted(set(a_map.keys()) & set(b_map.keys()))
        if not shared:
            raise SystemExit(f"no shared ids for pair: {a_path} , {b_path}")

        a_ok = np.asarray([a_map[i] for i in shared], dtype=bool)
        b_ok = np.asarray([b_map[i] for i in shared], dtype=bool)

        help_i = int((~a_ok & b_ok).sum())
        hurt_i = int((a_ok & ~b_ok).sum())
        discord = help_i + hurt_i
        p_mcnemar = float(binomtest(help_i, n=discord, p=0.5, alternative="two-sided").pvalue) if discord > 0 else 1.0

        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(shared)),
                f"{args.a_name}_acc": float(a_ok.mean()),
                f"{args.b_name}_acc": float(b_ok.mean()),
                "delta_acc": float(b_ok.mean() - a_ok.mean()),
                "help": int(help_i),
                "hurt": int(hurt_i),
                "help_minus_hurt": int(help_i - hurt_i),
                "help_minus_hurt_per_q": float((help_i - hurt_i) / len(shared)),
                "discordant": int(discord),
                "mcnemar_p_two_sided": float(p_mcnemar),
                "a_json": str(a_path),
                "b_json": str(b_path),
            }
        )

        all_a.extend([bool(x) for x in a_ok.tolist()])
        all_b.extend([bool(x) for x in b_ok.tolist()])

    a_all = np.asarray(all_a, dtype=bool)
    b_all = np.asarray(all_b, dtype=bool)
    help_total = int((~a_all & b_all).sum())
    hurt_total = int((a_all & ~b_all).sum())
    discord_total = help_total + hurt_total
    p_mcnemar_total = (
        float(binomtest(help_total, n=discord_total, p=0.5, alternative="two-sided").pvalue) if discord_total > 0 else 1.0
    )

    rng = np.random.default_rng(int(args.bootstrap_seed))
    boot = _bootstrap_ci(a_ok=a_all, b_ok=b_all, n_bootstrap=int(args.n_bootstrap), rng=rng)

    out = {
        "a_name": str(args.a_name),
        "b_name": str(args.b_name),
        "n_pairs": int(len(a_paths)),
        "n_total": int(a_all.shape[0]),
        f"{args.a_name}_acc_mean": float(a_all.mean()),
        f"{args.b_name}_acc_mean": float(b_all.mean()),
        "delta_acc_mean": float(b_all.mean() - a_all.mean()),
        "help_total": int(help_total),
        "hurt_total": int(hurt_total),
        "help_minus_hurt_total": int(help_total - hurt_total),
        "help_minus_hurt_per_q": float((help_total - hurt_total) / max(int(a_all.shape[0]), 1)),
        "discordant_total": int(discord_total),
        "mcnemar_p_two_sided": float(p_mcnemar_total),
        **boot,
        "per_seed": per_seed,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_total": out["n_total"],
                "delta_acc_mean": out["delta_acc_mean"],
                "help_minus_hurt_total": out["help_minus_hurt_total"],
                "mcnemar_p_two_sided": out["mcnemar_p_two_sided"],
                "delta_acc_ci95": [out["delta_acc_ci95_lo"], out["delta_acc_ci95_hi"]],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
