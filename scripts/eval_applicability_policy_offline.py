from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.applicability_policy import ApplicabilityPolicy, PreparedBank
from scripts.train_applicability_policy import _detect_id_key, _load_rows, load_query_map


@dataclass(frozen=True)
class SplitMetrics:
    n: int
    baseline_acc: float
    policy_acc: float
    oracle_acc: float
    inject_frac: float
    help_total: int
    hurt_total: int
    help_injected: int
    hurt_injected: int


def _bootstrap_ci(accs: list[int], *, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not accs:
        return 0.0, 0.0
    rng = np.random.default_rng(int(seed))
    arr = np.asarray(accs, dtype=float)
    n = len(arr)
    means = np.empty(int(n_boot), dtype=float)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        means[i] = float(arr[idx].mean())
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return lo, hi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["gsm8k", "svamp", "asdiv", "multiarith", "arc", "openbookqa", "hellaswag"])
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--policy_json", type=str, required=True)
    parser.add_argument("--baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        nargs="+",
        default=[],
        metavar=("BANK", "JSON..."),
        help="Repeatable: BANK path1 path2 ... (must align with --baseline_jsons count).",
    )
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    policy = ApplicabilityPolicy.from_json(json.loads(Path(args.policy_json).read_text(encoding="utf-8")))
    if not policy.banks:
        raise SystemExit("policy has no banks")

    baseline_paths = [Path(p) for p in args.baseline_jsons]
    n = len(baseline_paths)
    candidates: dict[str, list[Path]] = {}
    for group in args.candidate:
        if not group:
            continue
        name = str(group[0])
        paths = [Path(p) for p in group[1:]]
        candidates[name] = paths

    # If --candidate isn't provided, assume we can infer paths from the policy banks by name (not possible),
    # so require explicit candidate mappings.
    if not candidates:
        raise SystemExit("at least one --candidate BANK JSON... is required")
    for name in policy.banks.keys():
        if name not in candidates:
            raise SystemExit(f"missing --candidate for bank {name!r}")
        if len(candidates[name]) != n:
            raise SystemExit(f"--candidate {name}: expected {n} JSONs (to match --baseline_jsons), got {len(candidates[name])}")

    query_by_id = load_query_map(dataset=str(args.dataset), split=str(args.split), dataset_config=args.dataset_config)
    prepared = {name: PreparedBank.from_config(cfg) for name, cfg in policy.banks.items()}

    per_seed: list[dict[str, Any]] = []
    all_base_ok: list[int] = []
    all_policy_ok: list[int] = []
    all_oracle_ok: list[int] = []

    for seed_i, base_path in enumerate(baseline_paths):
        base_rows = _load_rows(base_path)
        id_key = _detect_id_key(base_rows)
        if args.conf_key not in base_rows[0]:
            raise SystemExit(f"missing conf_key={args.conf_key!r} in {base_path}")
        base_by_id = {int(r[id_key]): r for r in base_rows}

        cand_by_bank: dict[str, dict[int, dict]] = {}
        for bank_name in policy.banks.keys():
            cand_rows = _load_rows(candidates[bank_name][seed_i])
            if _detect_id_key(cand_rows) != id_key:
                raise SystemExit(f"id_key mismatch between {base_path} and {candidates[bank_name][seed_i]}")
            cand_by_bank[bank_name] = {int(r[id_key]): r for r in cand_rows}

        ids = sorted(set(base_by_id) & set.intersection(*(set(d) for d in cand_by_bank.values())))
        if not ids:
            raise SystemExit(f"no overlapping ids for seed_i={seed_i}")

        injected = 0
        action_counts: Counter[str] = Counter()
        help_total = 0
        hurt_total = 0
        help_injected = 0
        hurt_injected = 0

        base_ok_list: list[int] = []
        policy_ok_list: list[int] = []
        oracle_ok_list: list[int] = []

        for i in ids:
            q = query_by_id.get(int(i))
            if not q:
                continue
            b = base_by_id[i]
            base_ok = bool(b.get("ok"))
            base_conf = b.get(str(args.conf_key))
            try:
                base_conf_f = float(base_conf) if base_conf is not None else float("nan")
            except Exception:
                base_conf_f = float("nan")

            # Determine oracle.
            cand_oks = {name: bool(cand_by_bank[name][i].get("ok")) for name in policy.banks.keys()}
            oracle_ok = bool(base_ok or any(cand_oks.values()))

            # Policy decision.
            action, _dbg = policy.decide(query=q, baseline_conf=base_conf_f, prepared=prepared)
            action_counts[str(action)] += 1
            if action == "baseline":
                ok = base_ok
            else:
                ok = bool(cand_oks.get(action, False))
                injected += 1
                if (not base_ok) and ok:
                    help_injected += 1
                if base_ok and (not ok):
                    hurt_injected += 1

            # Totals (regardless of whether the policy injected): how often a given oracle-improver exists.
            # Define help/hurt relative to baseline for the *best available bank* (upper bound signal).
            best_cand_ok = any(cand_oks.values())
            if (not base_ok) and best_cand_ok:
                help_total += 1
            if base_ok and (not best_cand_ok):
                # baseline correct and no candidate correct => candidates are all wrong; this isn't "hurt potential".
                pass
            if base_ok and any(not v for v in cand_oks.values()) and not all(cand_oks.values()):
                # At least one candidate could hurt if injected; count as "hurt potential" for awareness.
                # (Not used in core metrics.)
                hurt_total += 1

            base_ok_list.append(int(base_ok))
            policy_ok_list.append(int(ok))
            oracle_ok_list.append(int(oracle_ok))

        if not base_ok_list:
            raise SystemExit(f"no usable ids after filtering missing questions for seed_i={seed_i}")

        seed_metrics = SplitMetrics(
            n=len(base_ok_list),
            baseline_acc=float(np.mean(base_ok_list)),
            policy_acc=float(np.mean(policy_ok_list)),
            oracle_acc=float(np.mean(oracle_ok_list)),
            inject_frac=float(injected / max(len(base_ok_list), 1)),
            help_total=int(help_total),
            hurt_total=int(hurt_total),
            help_injected=int(help_injected),
            hurt_injected=int(hurt_injected),
        )
        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": seed_metrics.n,
                "baseline_acc": seed_metrics.baseline_acc,
                "policy_acc": seed_metrics.policy_acc,
                "oracle_acc": seed_metrics.oracle_acc,
                "inject_frac": seed_metrics.inject_frac,
                "calls_per_query": float(1.0 + seed_metrics.inject_frac),
                "action_counts": dict(sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            }
        )

        all_base_ok.extend(base_ok_list)
        all_policy_ok.extend(policy_ok_list)
        all_oracle_ok.extend(oracle_ok_list)

    # Aggregate across seeds.
    base_mean = float(np.mean([x["baseline_acc"] for x in per_seed]))
    pol_mean = float(np.mean([x["policy_acc"] for x in per_seed]))
    ora_mean = float(np.mean([x["oracle_acc"] for x in per_seed]))
    base_std = float(np.std([x["baseline_acc"] for x in per_seed], ddof=0))
    pol_std = float(np.std([x["policy_acc"] for x in per_seed], ddof=0))
    ora_std = float(np.std([x["oracle_acc"] for x in per_seed], ddof=0))
    inj_mean = float(np.mean([x["inject_frac"] for x in per_seed]))
    inj_std = float(np.std([x["inject_frac"] for x in per_seed], ddof=0))

    base_ci = _bootstrap_ci(all_base_ok, n_boot=int(args.n_boot), seed=int(args.seed))
    pol_ci = _bootstrap_ci(all_policy_ok, n_boot=int(args.n_boot), seed=int(args.seed) + 1)
    ora_ci = _bootstrap_ci(all_oracle_ok, n_boot=int(args.n_boot), seed=int(args.seed) + 2)

    gap_close = None
    if ora_mean > base_mean + 1e-12:
        gap_close = float((pol_mean - base_mean) / (ora_mean - base_mean))

    out = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "policy_json": str(args.policy_json),
        "conf_key": str(args.conf_key),
        "n_seeds": int(len(per_seed)),
        "per_seed": per_seed,
        "summary": {
            "baseline_mean": base_mean,
            "baseline_std": base_std,
            "baseline_ci95": {"lo": base_ci[0], "hi": base_ci[1]},
            "policy_mean": pol_mean,
            "policy_std": pol_std,
            "policy_ci95": {"lo": pol_ci[0], "hi": pol_ci[1]},
            "oracle_mean": ora_mean,
            "oracle_std": ora_std,
            "oracle_ci95": {"lo": ora_ci[0], "hi": ora_ci[1]},
            "inject_frac_mean": inj_mean,
            "inject_frac_std": inj_std,
            "calls_per_query_mean": float(1.0 + inj_mean),
            "oracle_gap_close_rate": gap_close,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
