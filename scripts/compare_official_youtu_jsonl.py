from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest


def _load(path: Path) -> dict[int, bool]:
    rows: dict[int, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        idx = int(obj["runid"])
        ok = float(obj.get("reward", 0.0)) > 0.0
        rows[idx] = ok
    if not rows:
        raise ValueError(f"empty jsonl: {path}")
    return rows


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a_jsonl", type=str, required=True)
    parser.add_argument("--b_jsonl", type=str, required=True)
    parser.add_argument("--a_name", type=str, default="a")
    parser.add_argument("--b_name", type=str, default="b")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    a_map = _load(Path(args.a_jsonl))
    b_map = _load(Path(args.b_jsonl))
    shared = sorted(set(a_map.keys()) & set(b_map.keys()))
    if not shared:
        raise SystemExit("no shared run ids")

    a_ok = np.asarray([a_map[i] for i in shared], dtype=bool)
    b_ok = np.asarray([b_map[i] for i in shared], dtype=bool)

    help_total = int((~a_ok & b_ok).sum())
    hurt_total = int((a_ok & ~b_ok).sum())
    discord_total = help_total + hurt_total
    p_mcnemar = float(binomtest(help_total, n=discord_total, p=0.5, alternative="two-sided").pvalue) if discord_total else 1.0

    out = {
        "a_name": str(args.a_name),
        "b_name": str(args.b_name),
        "n_pairs": 1,
        "n_total": int(a_ok.shape[0]),
        f"{args.a_name}_acc_mean": float(a_ok.mean()),
        f"{args.b_name}_acc_mean": float(b_ok.mean()),
        "delta_acc_mean": float(b_ok.mean() - a_ok.mean()),
        "help_total": int(help_total),
        "hurt_total": int(hurt_total),
        "help_minus_hurt_total": int(help_total - hurt_total),
        "help_minus_hurt_per_q": float((help_total - hurt_total) / max(int(a_ok.shape[0]), 1)),
        "discordant_total": int(discord_total),
        "mcnemar_p_two_sided": float(p_mcnemar),
        **_bootstrap_ci(a_ok, b_ok, n_bootstrap=int(args.n_bootstrap), seed=int(args.bootstrap_seed)),
        "per_seed": [
            {
                "seed_i": 0,
                "n": int(a_ok.shape[0]),
                f"{args.a_name}_acc": float(a_ok.mean()),
                f"{args.b_name}_acc": float(b_ok.mean()),
                "delta_acc": float(b_ok.mean() - a_ok.mean()),
                "help": int(help_total),
                "hurt": int(hurt_total),
                "help_minus_hurt": int(help_total - hurt_total),
                "help_minus_hurt_per_q": float((help_total - hurt_total) / max(int(a_ok.shape[0]), 1)),
                "discordant": int(discord_total),
                "mcnemar_p_two_sided": float(p_mcnemar),
                "a_jsonl": str(args.a_jsonl),
                "b_jsonl": str(args.b_jsonl),
            }
        ],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_total": out["n_total"], "delta_acc_mean": out["delta_acc_mean"], "mcnemar_p_two_sided": out["mcnemar_p_two_sided"]}))


if __name__ == "__main__":
    main()
