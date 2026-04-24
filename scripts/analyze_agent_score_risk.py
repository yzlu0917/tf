from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        if np.isfinite(f):
            return f
    except Exception:
        pass
    return float(default)


def _bootstrap_ci(values: np.ndarray, *, n_bootstrap: int, seed: int) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, int(values.size), size=(int(n_bootstrap), int(values.size)), endpoint=False)
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _tail_mean(values: np.ndarray, *, alpha: float) -> float:
    if values.size == 0:
        return 0.0
    q = float(np.quantile(values, max(0.0, min(1.0, float(alpha)))))
    tail = values[values <= q]
    if tail.size == 0:
        return float(values.min())
    return float(tail.mean())


def _load_score_map(path: Path, *, id_field: str, score_field: str) -> dict[int, float]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])
    out: dict[int, float] = {}
    for r in rows:
        if id_field not in r:
            continue
        idx = int(r[id_field])
        out[idx] = _to_float(r.get(score_field), default=0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--b_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--a_name", type=str, default="a")
    parser.add_argument("--b_name", type=str, default="b")
    parser.add_argument("--id_field", type=str, default="episode_idx")
    parser.add_argument("--score_field", type=str, default="policy_score")
    parser.add_argument("--catastrophe_threshold", type=float, default=-100.0)
    parser.add_argument("--tail_alpha", type=float, default=0.2)
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    a_paths = [Path(p) for p in args.a_jsons]
    b_paths = [Path(p) for p in args.b_jsons]
    if len(a_paths) != len(b_paths):
        raise SystemExit("--a_jsons and --b_jsons must have the same length")

    a_all: list[float] = []
    b_all: list[float] = []
    per_seed: list[dict[str, Any]] = []

    for seed_i, (a_path, b_path) in enumerate(zip(a_paths, b_paths, strict=True)):
        a_map = _load_score_map(a_path, id_field=str(args.id_field), score_field=str(args.score_field))
        b_map = _load_score_map(b_path, id_field=str(args.id_field), score_field=str(args.score_field))
        shared = sorted(set(a_map.keys()) & set(b_map.keys()))
        if not shared:
            raise SystemExit(f"no shared ids for pair: {a_path} , {b_path}")

        a_vals = np.asarray([a_map[i] for i in shared], dtype=float)
        b_vals = np.asarray([b_map[i] for i in shared], dtype=float)
        d_vals = b_vals - a_vals
        thr = float(args.catastrophe_threshold)

        a_cat = a_vals <= thr
        b_cat = b_vals <= thr
        rescued = int((a_cat & (~b_cat)).sum())
        newly_cat = int(((~a_cat) & b_cat).sum())

        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(shared)),
                f"{args.a_name}_score_mean": float(a_vals.mean()),
                f"{args.b_name}_score_mean": float(b_vals.mean()),
                "delta_score_mean": float(d_vals.mean()),
                f"{args.a_name}_catastrophe_rate": float(a_cat.mean()),
                f"{args.b_name}_catastrophe_rate": float(b_cat.mean()),
                "catastrophe_rate_delta": float(b_cat.mean() - a_cat.mean()),
                "catastrophe_rescued": int(rescued),
                "catastrophe_new": int(newly_cat),
                f"{args.a_name}_tail_mean_alpha": _tail_mean(a_vals, alpha=float(args.tail_alpha)),
                f"{args.b_name}_tail_mean_alpha": _tail_mean(b_vals, alpha=float(args.tail_alpha)),
                "delta_tail_mean_alpha": float(_tail_mean(d_vals, alpha=float(args.tail_alpha))),
                "improved_count": int((d_vals > 1e-12).sum()),
                "worsened_count": int((d_vals < -1e-12).sum()),
                "same_count": int((np.abs(d_vals) <= 1e-12).sum()),
                "a_json": str(a_path),
                "b_json": str(b_path),
            }
        )

        a_all.extend([float(x) for x in a_vals.tolist()])
        b_all.extend([float(x) for x in b_vals.tolist()])

    a_arr = np.asarray(a_all, dtype=float)
    b_arr = np.asarray(b_all, dtype=float)
    d_arr = b_arr - a_arr
    thr = float(args.catastrophe_threshold)
    a_cat = a_arr <= thr
    b_cat = b_arr <= thr

    ci_lo, ci_hi = _bootstrap_ci(d_arr, n_bootstrap=int(args.n_bootstrap), seed=int(args.bootstrap_seed))

    out = {
        "a_name": str(args.a_name),
        "b_name": str(args.b_name),
        "n_pairs": int(len(a_paths)),
        "n_total": int(a_arr.size),
        f"{args.a_name}_score_mean": float(a_arr.mean()) if a_arr.size else 0.0,
        f"{args.b_name}_score_mean": float(b_arr.mean()) if b_arr.size else 0.0,
        "delta_score_mean": float(d_arr.mean()) if d_arr.size else 0.0,
        "delta_score_ci95_lo": float(ci_lo),
        "delta_score_ci95_hi": float(ci_hi),
        "catastrophe_threshold": float(thr),
        f"{args.a_name}_catastrophe_rate": float(a_cat.mean()) if a_cat.size else 0.0,
        f"{args.b_name}_catastrophe_rate": float(b_cat.mean()) if b_cat.size else 0.0,
        "catastrophe_rate_delta": float(b_cat.mean() - a_cat.mean()) if a_cat.size else 0.0,
        "catastrophe_rescued_total": int((a_cat & (~b_cat)).sum()),
        "catastrophe_new_total": int(((~a_cat) & b_cat).sum()),
        "tail_alpha": float(args.tail_alpha),
        f"{args.a_name}_tail_mean_alpha": _tail_mean(a_arr, alpha=float(args.tail_alpha)),
        f"{args.b_name}_tail_mean_alpha": _tail_mean(b_arr, alpha=float(args.tail_alpha)),
        "delta_tail_mean_alpha": _tail_mean(d_arr, alpha=float(args.tail_alpha)),
        "improved_count": int((d_arr > 1e-12).sum()) if d_arr.size else 0,
        "worsened_count": int((d_arr < -1e-12).sum()) if d_arr.size else 0,
        "same_count": int((np.abs(d_arr) <= 1e-12).sum()) if d_arr.size else 0,
        "per_seed": per_seed,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_total": out["n_total"],
                "delta_score_mean": out["delta_score_mean"],
                "delta_score_ci95": [out["delta_score_ci95_lo"], out["delta_score_ci95_hi"]],
                "catastrophe_rate_delta": out["catastrophe_rate_delta"],
                "catastrophe_rescued_total": out["catastrophe_rescued_total"],
                "catastrophe_new_total": out["catastrophe_new_total"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

