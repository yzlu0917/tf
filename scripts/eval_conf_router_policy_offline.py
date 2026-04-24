from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.conf_router_policy import ConfRouterPolicy
from research_tfgrpo.applicability_policy import PreparedBank
from scripts.train_applicability_policy import _detect_id_key, _load_rows, load_query_map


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
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    policy = ConfRouterPolicy.load(args.policy_json)
    if not policy.banks:
        raise SystemExit("policy has no banks")
    choose_key = str(policy.choose_conf_key) if policy.choose_conf_key else str(policy.conf_key)

    baseline_paths = [Path(p) for p in args.baseline_jsons]
    n = len(baseline_paths)
    candidates: dict[str, list[Path]] = {}
    for group in args.candidate:
        if not group:
            continue
        name = str(group[0])
        paths = [Path(p) for p in group[1:]]
        candidates[name] = paths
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
    all_helpable: int = 0
    all_help_injected: int = 0
    all_hurt_injected: int = 0
    all_injected: int = 0
    all_accepted: int = 0

    for seed_i, base_path in enumerate(baseline_paths):
        base_rows = _load_rows(base_path)
        id_key = _detect_id_key(base_rows)
        if policy.conf_key not in base_rows[0]:
            raise SystemExit(f"missing conf_key={policy.conf_key!r} in {base_path}")
        if policy.choose_by_confidence and choose_key not in base_rows[0]:
            raise SystemExit(f"missing choose_conf_key={choose_key!r} in {base_path}")
        base_by_id = {int(r[id_key]): r for r in base_rows}

        cand_by_bank: dict[str, dict[int, dict]] = {}
        for bank_name in policy.banks.keys():
            cand_rows = _load_rows(candidates[bank_name][seed_i])
            if _detect_id_key(cand_rows) != id_key:
                raise SystemExit(f"id_key mismatch between {base_path} and {candidates[bank_name][seed_i]}")
            if policy.choose_by_confidence and choose_key not in cand_rows[0]:
                raise SystemExit(f"missing choose_conf_key={choose_key!r} in {candidates[bank_name][seed_i]}")
            cand_by_bank[bank_name] = {int(r[id_key]): r for r in cand_rows}

        ids = sorted(set(base_by_id) & set.intersection(*(set(d) for d in cand_by_bank.values())))
        if not ids:
            raise SystemExit(f"no overlapping ids for seed_i={seed_i}")

        injected = 0
        accepted = 0
        action_counts: Counter[str] = Counter()
        base_ok_list: list[int] = []
        policy_ok_list: list[int] = []
        oracle_ok_list: list[int] = []
        helpable = 0
        help_injected = 0
        hurt_injected = 0

        for i in ids:
            q = query_by_id.get(int(i))
            if not q:
                continue
            b = base_by_id[i]
            base_ok = bool(b.get("ok"))
            v = b.get(str(policy.conf_key))
            try:
                conf = float(v) if v is not None else float("nan")
            except Exception:
                conf = float("nan")

            cand_oks = {name: bool(cand_by_bank[name][i].get("ok")) for name in policy.banks.keys()}
            oracle_ok = bool(base_ok or any(cand_oks.values()))
            helpable += int((not base_ok) and any(cand_oks.values()))

            action, _dbg = policy.decide(query=q, baseline_conf=conf, prepared=prepared)
            action_counts[str(action)] += 1
            if action == "baseline":
                ok = base_ok
            else:
                injected_ok = bool(cand_oks.get(action, False))
                injected += 1
                if policy.choose_by_confidence:
                    b2 = base_by_id[i]
                    c2 = cand_by_bank[str(action)][i]
                    try:
                        base_choose = float(b2.get(choose_key))
                    except Exception:
                        base_choose = float("nan")
                    try:
                        cand_choose = float(c2.get(choose_key))
                    except Exception:
                        cand_choose = float("nan")
                    accept = policy.accept_injected(baseline_conf=base_choose, injected_conf=cand_choose)
                else:
                    accept = True

                if accept:
                    accepted += 1
                    ok = injected_ok
                    help_injected += int((not base_ok) and injected_ok)
                    hurt_injected += int(base_ok and (not injected_ok))
                else:
                    ok = base_ok

            base_ok_list.append(int(base_ok))
            policy_ok_list.append(int(ok))
            oracle_ok_list.append(int(oracle_ok))

        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(base_ok_list)),
                "baseline_acc": float(np.mean(base_ok_list)),
                "policy_acc": float(np.mean(policy_ok_list)),
                "oracle_acc": float(np.mean(oracle_ok_list)),
                "inject_frac": float(injected / max(len(base_ok_list), 1)),
                "accept_frac": float(accepted / max(len(base_ok_list), 1)),
                "calls_per_query": float(1.0 + injected / max(len(base_ok_list), 1)),
                "helpable": int(helpable),
                "help_injected": int(help_injected),
                "hurt_injected": int(hurt_injected),
                "net_help_minus_hurt": int(help_injected - hurt_injected),
                "help_capture_rate": (float(help_injected) / float(helpable) if helpable else None),
                "action_counts": dict(sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            }
        )
        all_base_ok.extend(base_ok_list)
        all_policy_ok.extend(policy_ok_list)
        all_oracle_ok.extend(oracle_ok_list)
        all_helpable += int(helpable)
        all_help_injected += int(help_injected)
        all_hurt_injected += int(hurt_injected)
        all_injected += int(injected)
        all_accepted += int(accepted)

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

    net_help_minus_hurt = int(all_help_injected - all_hurt_injected)
    n_total = int(len(all_base_ok))

    out = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "policy_json": str(args.policy_json),
        "conf_key": str(policy.conf_key),
        "inject_when": str(policy.inject_when),
        "choose_by_confidence": bool(policy.choose_by_confidence),
        "choose_conf_key": (None if not policy.choose_by_confidence else str(choose_key)),
        "choose_margin": (None if not policy.choose_by_confidence else float(policy.choose_margin)),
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
            "accept_frac_mean": float(np.mean([x.get("accept_frac", 0.0) for x in per_seed])),
            "calls_per_query_mean": float(1.0 + inj_mean),
            "oracle_gap_close_rate": gap_close,
            "helpable_total": int(all_helpable),
            "help_injected_total": int(all_help_injected),
            "hurt_injected_total": int(all_hurt_injected),
            "net_help_minus_hurt_total": int(net_help_minus_hurt),
            "net_help_minus_hurt_per_query": (float(net_help_minus_hurt) / float(n_total) if n_total else 0.0),
            "help_capture_rate_total": (float(all_help_injected) / float(all_helpable) if all_helpable else None),
            "injected_total": int(all_injected),
            "accepted_total": int(all_accepted),
            "accepted_given_injected_rate_total": (float(all_accepted) / float(all_injected) if all_injected else None),
            "help_given_injected_rate_total": (float(all_help_injected) / float(all_injected) if all_injected else None),
            "hurt_given_injected_rate_total": (float(all_hurt_injected) / float(all_injected) if all_injected else None),
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
