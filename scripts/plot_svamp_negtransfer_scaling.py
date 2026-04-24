from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SeedRun:
    seed: int
    ordered_ids: list[int]
    baseline_ok: dict[int, bool]
    baseline_conf: dict[int, float]


def _parse_int_list(spec: str) -> list[int]:
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    return [int(p) for p in parts]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    if "svamp_idx" in sample:
        return "svamp_idx"
    if "arc_idx" in sample:
        return "arc_idx"
    if "gsm8k_idx" in sample:
        return "gsm8k_idx"
    if "idx" in sample:
        return "idx"
    raise ValueError(f"could not detect id key; row keys={sorted(sample.keys())}")


def _load_baseline_conf_run(path: Path, *, seed: int, conf_key: str) -> SeedRun:
    data = _load_json(path)
    rows = list(data.get("rows", []))
    if not rows:
        raise ValueError(f"missing/empty rows in {path}")
    id_key = _detect_id_key(rows)

    baseline_ok: dict[int, bool] = {}
    baseline_conf: dict[int, float] = {}
    ordered_ids: list[int] = []
    missing_conf = 0
    for r in rows:
        idx = int(r[id_key])
        ordered_ids.append(idx)
        baseline_ok[idx] = bool(r.get("ok"))
        if conf_key in r and r.get(conf_key) is not None:
            try:
                baseline_conf[idx] = float(r[conf_key])
            except Exception:
                missing_conf += 1
        else:
            missing_conf += 1
    if missing_conf:
        print(json.dumps({"warn": "missing_conf", "path": str(path), "conf_key": conf_key, "missing": missing_conf}))
    return SeedRun(seed=int(seed), ordered_ids=ordered_ids, baseline_ok=baseline_ok, baseline_conf=baseline_conf)


def _load_ok_map(path: Path) -> dict[int, bool]:
    data = _load_json(path)
    rows = list(data.get("rows", []))
    if not rows:
        raise ValueError(f"missing/empty rows in {path}")
    id_key = _detect_id_key(rows)
    return {int(r[id_key]): bool(r.get("ok")) for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_conf_template", type=str, required=True, help="e.g. artifacts/svamp_baseline_eval200_seed{seed}_conf.json")
    parser.add_argument(
        "--retrieval_template",
        type=str,
        required=True,
        help="e.g. artifacts/svamp_retrieval5_rawbig_x20_L{L}_seed{seed}_eval50_dedup.json",
    )
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--library_sizes", type=str, default="25,50,100,200,400")
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--percentile", type=float, default=35.0)
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument(
        "--subset_n",
        type=int,
        default=0,
        help="If >0, compute metrics on only the first N examples (per seed) in the baseline JSON row order.",
    )
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_png", type=str, required=True)
    args = parser.parse_args()

    seeds = _parse_int_list(args.seeds)
    sizes = _parse_int_list(args.library_sizes)
    if not seeds:
        raise SystemExit("empty --seeds")
    if not sizes:
        raise SystemExit("empty --library_sizes")

    runs: list[SeedRun] = []
    for seed in seeds:
        path = Path(str(args.baseline_conf_template).format(seed=seed))
        if not path.exists():
            raise SystemExit(f"missing baseline conf json: {path}")
        runs.append(_load_baseline_conf_run(path, seed=seed, conf_key=str(args.conf_key)))

    # For each library size and seed, compute baseline/retrieval/gated accuracies on the aligned id set.
    per_point: dict[tuple[int, int], dict[str, float]] = {}
    for L in sizes:
        for run in runs:
            ret_path = Path(str(args.retrieval_template).format(L=L, seed=run.seed))
            if not ret_path.exists():
                raise SystemExit(f"missing retrieval json: {ret_path}")
            retrieval_ok = _load_ok_map(ret_path)

            subset_ids = set(run.ordered_ids[: int(args.subset_n)]) if int(args.subset_n) > 0 else None
            ids = set(run.baseline_ok) & set(retrieval_ok) & set(run.baseline_conf)
            if subset_ids is not None:
                ids &= subset_ids
            ids = sorted(ids)
            if not ids:
                raise SystemExit(f"no overlapping ids for L={L}, seed={run.seed}")

            base_ok = np.array([run.baseline_ok[i] for i in ids], dtype=bool)
            ret_ok = np.array([retrieval_ok[i] for i in ids], dtype=bool)
            conf = np.array([run.baseline_conf[i] for i in ids], dtype=float)

            thr = float(np.percentile(conf, float(args.percentile)))
            inject = conf < thr if args.inject_when == "lt" else conf > thr
            gate_ok = np.where(inject, ret_ok, base_ok)
            oracle_ok = base_ok | ret_ok

            help_mask = (~base_ok) & ret_ok
            hurt_mask = base_ok & (~ret_ok)
            baseline_acc = float(base_ok.mean())
            retrieval_acc = float(ret_ok.mean())
            gate_acc = float(gate_ok.mean())
            oracle_acc = float(oracle_ok.mean())
            oracle_gap = float(oracle_acc - baseline_acc)
            retrieval_gap_close = float((retrieval_acc - baseline_acc) / oracle_gap) if oracle_gap > 0.0 else 0.0
            gate_gap_close = float((gate_acc - baseline_acc) / oracle_gap) if oracle_gap > 0.0 else 0.0
            calls_baseline = 1.0
            calls_retrieval_two_pass = 2.0
            calls_gate_two_pass = float(1.0 + inject.mean())
            stats = {
                "n": float(len(ids)),
                "baseline_acc": baseline_acc,
                "retrieval_acc": retrieval_acc,
                "gate_acc": gate_acc,
                "oracle_acc": oracle_acc,
                "inject_frac": float(inject.mean()),
                "help_total": float(help_mask.sum()),
                "hurt_total": float(hurt_mask.sum()),
                "help_captured": float((inject & help_mask).sum()),
                "hurt_injected": float((inject & hurt_mask).sum()),
                "help_minus_hurt": float((inject & help_mask).sum() - (inject & hurt_mask).sum()),
                "retrieval_oracle_gap_close": retrieval_gap_close,
                "gate_oracle_gap_close": gate_gap_close,
                "calls_baseline": calls_baseline,
                "calls_retrieval_two_pass": calls_retrieval_two_pass,
                "calls_gate_two_pass": calls_gate_two_pass,
            }
            per_point[(L, run.seed)] = stats

    # Aggregate across seeds per L.
    rows_out: list[dict[str, float]] = []
    for L in sizes:
        pts = [per_point[(L, s)] for s in seeds]
        rows_out.append(
            {
                "library_size": float(L),
                "n": float(np.mean([p["n"] for p in pts])),
                "baseline_acc_mean": float(np.mean([p["baseline_acc"] for p in pts])),
                "baseline_acc_std": float(np.std([p["baseline_acc"] for p in pts], ddof=0)),
                "retrieval_acc_mean": float(np.mean([p["retrieval_acc"] for p in pts])),
                "retrieval_acc_std": float(np.std([p["retrieval_acc"] for p in pts], ddof=0)),
                "gate_acc_mean": float(np.mean([p["gate_acc"] for p in pts])),
                "gate_acc_std": float(np.std([p["gate_acc"] for p in pts], ddof=0)),
                "oracle_acc_mean": float(np.mean([p["oracle_acc"] for p in pts])),
                "oracle_acc_std": float(np.std([p["oracle_acc"] for p in pts], ddof=0)),
                "inject_frac_mean": float(np.mean([p["inject_frac"] for p in pts])),
                "inject_frac_std": float(np.std([p["inject_frac"] for p in pts], ddof=0)),
                "help_total_mean": float(np.mean([p["help_total"] for p in pts])),
                "hurt_total_mean": float(np.mean([p["hurt_total"] for p in pts])),
                "help_captured_mean": float(np.mean([p["help_captured"] for p in pts])),
                "hurt_injected_mean": float(np.mean([p["hurt_injected"] for p in pts])),
                "help_minus_hurt_mean": float(np.mean([p["help_minus_hurt"] for p in pts])),
                "help_minus_hurt_std": float(np.std([p["help_minus_hurt"] for p in pts], ddof=0)),
                "retrieval_oracle_gap_close_mean": float(np.mean([p["retrieval_oracle_gap_close"] for p in pts])),
                "retrieval_oracle_gap_close_std": float(np.std([p["retrieval_oracle_gap_close"] for p in pts], ddof=0)),
                "gate_oracle_gap_close_mean": float(np.mean([p["gate_oracle_gap_close"] for p in pts])),
                "gate_oracle_gap_close_std": float(np.std([p["gate_oracle_gap_close"] for p in pts], ddof=0)),
                "calls_baseline_mean": float(np.mean([p["calls_baseline"] for p in pts])),
                "calls_baseline_std": float(np.std([p["calls_baseline"] for p in pts], ddof=0)),
                "calls_retrieval_two_pass_mean": float(np.mean([p["calls_retrieval_two_pass"] for p in pts])),
                "calls_retrieval_two_pass_std": float(np.std([p["calls_retrieval_two_pass"] for p in pts], ddof=0)),
                "calls_gate_two_pass_mean": float(np.mean([p["calls_gate_two_pass"] for p in pts])),
                "calls_gate_two_pass_std": float(np.std([p["calls_gate_two_pass"] for p in pts], ddof=0)),
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows_out[0].keys()) if rows_out else []
    lines = [",".join(cols)]
    for r in rows_out:
        lines.append(",".join(str(r.get(c, "")) for c in cols))
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    xs = np.array([r["library_size"] for r in rows_out], dtype=float)
    base_mean = np.array([r["baseline_acc_mean"] for r in rows_out], dtype=float)
    ret_mean = np.array([r["retrieval_acc_mean"] for r in rows_out], dtype=float)
    gate_mean = np.array([r["gate_acc_mean"] for r in rows_out], dtype=float)
    ret_err = np.array([r["retrieval_acc_std"] for r in rows_out], dtype=float)
    gate_err = np.array([r["gate_acc_std"] for r in rows_out], dtype=float)
    inj_mean = np.array([r["inject_frac_mean"] for r in rows_out], dtype=float)
    inj_err = np.array([r["inject_frac_std"] for r in rows_out], dtype=float)

    fig, (ax_acc, ax_cost) = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    if args.title:
        fig.suptitle(str(args.title))

    ax_acc.axhline(float(np.mean(base_mean)), color="#2ca02c", linestyle="--", linewidth=1, label="baseline (mean)")
    ax_acc.errorbar(xs, ret_mean, yerr=ret_err, marker="o", linewidth=2, capsize=3, label="retrieval (always inject)")
    ax_acc.errorbar(
        xs,
        gate_mean,
        yerr=gate_err,
        marker="o",
        linewidth=2,
        capsize=3,
        label=f"conf gate p{int(float(args.percentile))}",
    )
    ax_acc.set_xlabel("|E| (experience_limit)")
    ax_acc.set_ylabel("Accuracy (mean±std over seeds)")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, alpha=0.25)
    ax_acc.legend(loc="best", fontsize=9)

    ax_cost.errorbar(xs, inj_mean, yerr=inj_err, marker="o", linewidth=2, capsize=3, color="#9467bd")
    ax_cost.set_xlabel("|E| (experience_limit)")
    ax_cost.set_ylabel("Mean inject fraction (mean±std)")
    ax_cost.set_ylim(-0.02, 1.02)
    ax_cost.grid(True, alpha=0.25)

    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


if __name__ == "__main__":
    main()
