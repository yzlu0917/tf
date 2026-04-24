from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.applicability_policy import BankConfig, PreparedBank, compute_bank_features
from research_tfgrpo.conf_router_policy import ConfRouterPolicy
from scripts.train_applicability_policy import _detect_id_key, _load_rows, load_query_map


def _percentile_grid(lo: int, hi: int, step: int) -> list[int]:
    lo = max(0, int(lo))
    hi = min(100, int(hi))
    step = max(1, int(step))
    out = list(range(lo, hi + 1, step))
    if 0 not in out:
        out = [0] + out
    if 100 not in out:
        out = out + [100]
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["gsm8k", "svamp", "asdiv", "multiarith", "arc", "openbookqa", "hellaswag"])
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, default=None)
    parser.add_argument("--banks_config_json", type=str, required=True, help="JSON with {'banks':[BankConfig,...]}.")
    parser.add_argument("--baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument(
        "--choose_by_confidence",
        action="store_true",
        default=False,
        help="If set, after selecting a bank and paying the second pass, only accept the injected answer if it is more confident than baseline by --choose_margin.",
    )
    parser.add_argument(
        "--choose_conf_key",
        type=str,
        default=None,
        help="Confidence key used for post-hoc choose (default: --conf_key). Both baseline and candidate JSONs must contain this key.",
    )
    parser.add_argument("--choose_margin", type=float, default=0.0)
    parser.add_argument("--conf_p_step", type=int, default=5)
    parser.add_argument("--score_p_step", type=int, default=10)
    parser.add_argument("--target_inject_frac", type=float, default=None)
    parser.add_argument("--cost_lambda", type=float, default=0.0)
    parser.add_argument(
        "--objective",
        type=str,
        default="accuracy_minus_cost",
        choices=["accuracy", "accuracy_minus_cost", "help_minus_hurt", "help_minus_hurt_minus_cost"],
        help=(
            "Training-free policy selection objective. "
            "help/hurt are defined relative to baseline correctness on the same eval slice."
        ),
    )
    parser.add_argument(
        "--candidate",
        action="append",
        nargs="+",
        default=[],
        metavar=("BANK", "JSON..."),
        help="Repeatable: BANK path1 path2 ... (must align with --baseline_jsons count).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_policy_json", type=str, required=True)
    parser.add_argument("--out_grid_csv", type=str, default=None, help="Optional: write the full grid search table to CSV.")
    args = parser.parse_args()

    cfg_obj = json.loads(Path(args.banks_config_json).read_text(encoding="utf-8"))
    bank_cfgs: dict[str, BankConfig] = {}
    for row in cfg_obj.get("banks", []):
        if not isinstance(row, dict):
            continue
        cfg = BankConfig(**row)
        bank_cfgs[str(cfg.name)] = cfg
    if not bank_cfgs:
        raise SystemExit("no banks found in --banks_config_json")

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
    for name, paths in candidates.items():
        if name not in bank_cfgs:
            raise SystemExit(f"--candidate bank {name!r} missing from --banks_config_json")
        if len(paths) != n:
            raise SystemExit(f"--candidate {name}: expected {n} JSONs (to match --baseline_jsons), got {len(paths)}")

    query_by_id = load_query_map(dataset=str(args.dataset), split=str(args.split), dataset_config=args.dataset_config)
    prepared = {name: PreparedBank.from_config(bank_cfgs[name]) for name in candidates}

    # Collect training table.
    base_conf_vals: list[float] = []
    base_choose_conf_vals: list[float] = []
    base_ok: list[bool] = []
    cand_ok: dict[str, list[bool]] = {name: [] for name in candidates}
    cand_choose_conf: dict[str, list[float]] = {name: [] for name in candidates}
    bank_top_score: dict[str, list[float]] = {name: [] for name in candidates}
    bank_has_doc: dict[str, list[bool]] = {name: [] for name in candidates}
    bank_blacklisted: dict[str, list[bool]] = {name: [] for name in candidates}

    choose_key = str(args.choose_conf_key) if args.choose_conf_key else str(args.conf_key)

    for seed_i, base_path in enumerate(baseline_paths):
        base_rows = _load_rows(base_path)
        id_key = _detect_id_key(base_rows)
        if args.conf_key not in base_rows[0]:
            raise SystemExit(f"missing conf_key={args.conf_key!r} in {base_path}")
        if args.choose_by_confidence and choose_key not in base_rows[0]:
            raise SystemExit(f"missing choose_conf_key={choose_key!r} in {base_path}")
        base_by_id = {int(r[id_key]): r for r in base_rows}

        cand_by_bank: dict[str, dict[int, dict]] = {}
        for bank_name, paths in candidates.items():
            cand_rows = _load_rows(paths[seed_i])
            if _detect_id_key(cand_rows) != id_key:
                raise SystemExit(f"id_key mismatch between {base_path} and {paths[seed_i]}")
            if args.choose_by_confidence and choose_key not in cand_rows[0]:
                raise SystemExit(f"missing choose_conf_key={choose_key!r} in {paths[seed_i]}")
            cand_by_bank[bank_name] = {int(r[id_key]): r for r in cand_rows}

        ids = sorted(set(base_by_id) & set.intersection(*(set(d) for d in cand_by_bank.values())))
        for i in ids:
            q = query_by_id.get(int(i))
            if not q:
                continue
            b = base_by_id[i]
            base_ok.append(bool(b.get("ok")))
            v = b.get(str(args.conf_key))
            try:
                base_conf_vals.append(float(v))
            except Exception:
                base_conf_vals.append(float("nan"))

            vc = b.get(choose_key)
            try:
                base_choose_conf_vals.append(float(vc))
            except Exception:
                base_choose_conf_vals.append(float("nan"))

            for bank_name in candidates:
                c = cand_by_bank[bank_name][i]
                cand_ok[bank_name].append(bool(c.get("ok")))
                v2 = c.get(choose_key)
                try:
                    cand_choose_conf[bank_name].append(float(v2))
                except Exception:
                    cand_choose_conf[bank_name].append(float("nan"))
                feats = compute_bank_features(prepared[bank_name], query=q)
                bank_top_score[bank_name].append(float(feats.get("retrieval_top_score", 0.0)))
                bank_has_doc[bank_name].append(bool(feats.get("retrieval_any", 0.0) > 0.0))
                bank_blacklisted[bank_name].append(bool(feats.get("doc_blacklisted", 0.0) > 0.0))

    n_rows = len(base_ok)
    if n_rows == 0:
        raise SystemExit("no aligned rows found")

    base_conf_arr = np.asarray(base_conf_vals, dtype=float)
    finite_conf = base_conf_arr[np.isfinite(base_conf_arr)]
    if finite_conf.size == 0:
        raise SystemExit("no finite baseline confidence values")

    conf_ps = _percentile_grid(0, 100, int(args.conf_p_step))
    conf_thresholds = {p: float(np.percentile(finite_conf, float(p))) for p in conf_ps}

    # For each bank, build score threshold grid from its observed top_score distribution.
    score_ps = _percentile_grid(0, 100, int(args.score_p_step))
    score_thresholds_by_bank: dict[str, list[float | None]] = {}
    for bank_name in candidates:
        scores = np.asarray(bank_top_score[bank_name], dtype=float)
        finite = scores[np.isfinite(scores)]
        if finite.size == 0:
            score_thresholds_by_bank[bank_name] = [None]
            continue
        thresh = [None] + [float(np.percentile(finite, float(p))) for p in score_ps]
        score_thresholds_by_bank[bank_name] = sorted({None, *thresh}, key=lambda x: (-1e9 if x is None else float(x)))

    best = None
    best_obj = -1e9
    best_dist = 1e9

    grid_rows: list[dict] = []

    base_ok_arr = np.asarray(base_ok, dtype=bool)
    for conf_p, conf_thr in conf_thresholds.items():
        # Precompute wants_inject mask for this conf threshold.
        if str(args.inject_when) == "lt":
            wants = np.isnan(base_conf_arr) | (base_conf_arr < float(conf_thr))
        else:
            wants = (~np.isnan(base_conf_arr)) & (base_conf_arr > float(conf_thr))

        # Enumerate bank-specific score thresholds.
        banks = list(candidates.keys())
        grids = [score_thresholds_by_bank[b] for b in banks]
        for tau_vals in itertools.product(*grids):
            tau_by_bank = {b: tau for b, tau in zip(banks, tau_vals)}
            injected = 0
            accepted = 0
            correct = 0
            help_injected = 0
            hurt_injected = 0
            for i in range(n_rows):
                if not wants[i]:
                    correct += int(base_ok_arr[i])
                    continue
                # choose best eligible bank
                best_bank = None
                best_score = -1e9
                for b in banks:
                    if bank_blacklisted[b][i]:
                        continue
                    if not bank_has_doc[b][i]:
                        continue
                    tau = tau_by_bank[b]
                    s = float(bank_top_score[b][i])
                    if tau is not None and s < float(tau):
                        continue
                    if best_bank is None or s > best_score:
                        best_bank = b
                        best_score = s
                if best_bank is None:
                    correct += int(base_ok_arr[i])
                    continue
                injected += 1
                base_ok_i = bool(base_ok_arr[i])
                chosen_ok_i = bool(cand_ok[best_bank][i])

                if args.choose_by_confidence:
                    base_c = float(base_choose_conf_vals[i]) if np.isfinite(float(base_choose_conf_vals[i])) else float("nan")
                    cand_c = float(cand_choose_conf[best_bank][i]) if np.isfinite(float(cand_choose_conf[best_bank][i])) else float("nan")
                    accept = (not np.isnan(cand_c)) and (np.isnan(base_c) or (cand_c >= base_c + float(args.choose_margin)))
                else:
                    accept = True

                if accept:
                    accepted += 1
                    correct += int(chosen_ok_i)
                    help_injected += int((not base_ok_i) and chosen_ok_i)
                    hurt_injected += int(base_ok_i and (not chosen_ok_i))
                else:
                    correct += int(base_ok_i)

            acc = correct / max(n_rows, 1)
            inj_frac = injected / max(n_rows, 1)
            acc_frac = accepted / max(n_rows, 1)
            if str(args.objective) == "accuracy":
                obj = float(acc)
            elif str(args.objective) == "help_minus_hurt":
                obj = float(help_injected - hurt_injected) / max(n_rows, 1)
            elif str(args.objective) == "help_minus_hurt_minus_cost":
                obj = float(help_injected - hurt_injected) / max(n_rows, 1) - float(args.cost_lambda) * float(inj_frac)
            else:
                obj = float(acc) - float(args.cost_lambda) * float(inj_frac)

            grid_rows.append(
                {
                    "conf_percentile": int(conf_p),
                    "conf_threshold": float(conf_thr),
                    "acc": float(acc),
                    "inject_frac": float(inj_frac),
                    "accepted_inject_frac": float(acc_frac),
                    "accepted_injected": int(accepted),
                    "help_injected": int(help_injected),
                    "hurt_injected": int(hurt_injected),
                    "objective": str(args.objective),
                    "obj_value": float(obj),
                    "choose_by_confidence": bool(args.choose_by_confidence),
                    "choose_conf_key": (None if not args.choose_by_confidence else str(choose_key)),
                    "choose_margin": (None if not args.choose_by_confidence else float(args.choose_margin)),
                    **{f"tau_{b}": ("" if tau_by_bank[b] is None else float(tau_by_bank[b])) for b in banks},
                }
            )
            if args.target_inject_frac is not None:
                dist = abs(float(inj_frac) - float(args.target_inject_frac))
                if dist < best_dist - 1e-12 or (abs(dist - best_dist) < 1e-12 and obj > best_obj):
                    best_dist = dist
                    best_obj = obj
                    best = (conf_p, conf_thr, tau_by_bank, acc, inj_frac, help_injected, hurt_injected)
            else:
                if obj > best_obj:
                    best_obj = obj
                    best = (conf_p, conf_thr, tau_by_bank, acc, inj_frac, help_injected, hurt_injected)

    if best is None:
        raise SystemExit("failed to find any policy setting")
    conf_p, conf_thr, tau_by_bank, acc, inj_frac, help_injected, hurt_injected = best

    policy = ConfRouterPolicy(
        version=1,
        conf_key=str(args.conf_key),
        inject_when=str(args.inject_when),
        conf_threshold=float(conf_thr),
        tau_score_by_bank={k: (None if v is None else float(v)) for k, v in tau_by_bank.items()},
        banks={k: bank_cfgs[k] for k in candidates},
        choose_by_confidence=bool(args.choose_by_confidence),
        choose_conf_key=(str(choose_key) if args.choose_by_confidence else None),
        choose_margin=float(args.choose_margin) if args.choose_by_confidence else 0.0,
    )
    out_path = Path(args.out_policy_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(policy.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_grid_csv:
        out_csv = Path(args.out_grid_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        banks = list(candidates.keys())
        cols = [
            "conf_percentile",
            "conf_threshold",
            "acc",
            "inject_frac",
            "accepted_inject_frac",
            "accepted_injected",
            "help_injected",
            "hurt_injected",
            "objective",
            "obj_value",
            "choose_by_confidence",
            "choose_conf_key",
            "choose_margin",
        ] + [f"tau_{b}" for b in banks]
        lines = [",".join(cols)]
        for r in grid_rows:
            lines.append(",".join(str(r.get(c, "")) for c in cols))
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "split": str(args.split),
                "n": int(n_rows),
                "conf_key": str(args.conf_key),
                "inject_when": str(args.inject_when),
                "conf_percentile": int(conf_p),
                "conf_threshold": float(conf_thr),
                "tau_score_by_bank": {k: (None if v is None else float(v)) for k, v in tau_by_bank.items()},
                "acc": float(acc),
                "inject_frac": float(inj_frac),
                "help_injected": int(help_injected),
                "hurt_injected": int(hurt_injected),
                "choose_by_confidence": bool(args.choose_by_confidence),
                "choose_conf_key": (None if not args.choose_by_confidence else str(choose_key)),
                "choose_margin": (None if not args.choose_by_confidence else float(args.choose_margin)),
                "cost_lambda": float(args.cost_lambda),
                "objective": str(args.objective),
                "target_inject_frac": float(args.target_inject_frac) if args.target_inject_frac is not None else None,
                "out_grid_csv": str(args.out_grid_csv) if args.out_grid_csv else None,
                "out_policy_json": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
