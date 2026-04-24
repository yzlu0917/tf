from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.applicability_policy import (
    ApplicabilityPolicy,
    BankConfig,
    PreparedBank,
    compute_bank_features,
    compute_shared_features,
    fit_logistic_models,
)
from research_tfgrpo.arc import load_arc_split
from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.gsm8k import load_gsm8k_split
from research_tfgrpo.hellaswag import load_hellaswag_split
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.openbookqa import load_openbookqa_split
from research_tfgrpo.svamp import load_svamp_split


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"missing rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "openbookqa_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _format_arc_question(sample) -> str:
    lines = [str(sample.question).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    return "\n".join(lines).strip()


def _format_openbookqa_question(sample) -> str:
    lines = [str(sample.question_stem).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    return "\n".join(lines).strip()


def _format_hellaswag_question(sample) -> str:
    labels = ["A", "B", "C", "D"]
    lines = ["Context:", str(sample.ctx).strip(), "", "Choices:"]
    for lab, ending in zip(labels, list(sample.endings)[:4]):
        lines.append(f"{lab}. {ending}")
    return "\n".join(lines).strip()


def load_query_map(*, dataset: str, split: str, dataset_config: str | None = None) -> dict[int, str]:
    ds = str(dataset)
    if ds == "gsm8k":
        return {int(s.idx): str(s.question) for s in load_gsm8k_split(split)}
    if ds == "svamp":
        return {int(s.idx): str(s.question) for s in load_svamp_split(split)}
    if ds == "asdiv":
        return {int(s.idx): str(s.question) for s in load_asdiv_split(split)}
    if ds == "multiarith":
        return {int(s.idx): str(s.question) for s in load_multiarith_split(split)}
    if ds == "arc":
        cfg = str(dataset_config) if dataset_config else "ARC-Challenge"
        return {int(s.idx): _format_arc_question(s) for s in load_arc_split(split, config=cfg)}
    if ds == "openbookqa":
        cfg = str(dataset_config) if dataset_config else "main"
        return {int(s.idx): _format_openbookqa_question(s) for s in load_openbookqa_split(split, config=cfg)}
    if ds == "hellaswag":
        return {int(s.idx): _format_hellaswag_question(s) for s in load_hellaswag_split(split)}
    raise ValueError(f"unknown dataset: {dataset}")


def _pick_tau(
    *,
    scores: list[float],
    base_ok: list[bool],
    chosen_ok: list[bool],
    target_inject_frac: float | None,
    cost_lambda: float,
) -> float:
    if not scores:
        return 0.0
    arr = np.asarray(scores, dtype=float)
    # Candidate thresholds: include extremes, plus a percentile grid.
    taus = sorted(set([float(np.nanmin(arr)) - 1e-6, 0.0, float(np.nanmax(arr)) + 1e-6] + [float(np.nanpercentile(arr, p)) for p in range(0, 101, 2)]))

    best_tau = float(taus[0])
    best_obj = -1e9
    best_dist = 1e9
    for tau in taus:
        inject = arr > float(tau)
        inj_frac = float(inject.mean())
        acc = float(np.mean([chosen_ok[i] if inject[i] else base_ok[i] for i in range(len(base_ok))]))
        obj = acc - float(cost_lambda) * inj_frac
        if target_inject_frac is not None:
            dist = abs(inj_frac - float(target_inject_frac))
            if dist < best_dist - 1e-12 or (abs(dist - best_dist) < 1e-12 and obj > best_obj):
                best_dist = dist
                best_obj = obj
                best_tau = float(tau)
        else:
            if obj > best_obj:
                best_obj = obj
                best_tau = float(tau)
    return float(best_tau)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["gsm8k", "svamp", "asdiv", "multiarith", "arc", "openbookqa", "hellaswag"])
    parser.add_argument("--split", type=str, required=True, help="Split used for feature extraction (must match the JSONs).")
    parser.add_argument("--dataset_config", type=str, default=None, help="Only used for --dataset=arc/openbookqa.")
    parser.add_argument("--baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument(
        "--candidate",
        action="append",
        nargs="+",
        default=[],
        metavar=("BANK", "JSON..."),
        help="Repeatable: BANK path1 path2 ... (must align with --baseline_jsons count).",
    )
    parser.add_argument("--banks_config_json", type=str, required=True, help="JSON with {'banks':[BankConfig,...]}.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target_inject_frac", type=float, default=None, help="If set, choose tau to match this inject fraction.")
    parser.add_argument("--cost_lambda", type=float, default=0.0, help="Objective is acc - lambda*inject_frac when selecting tau.")
    parser.add_argument("--out_policy_json", type=str, required=True)
    args = parser.parse_args()

    # Load bank configs.
    cfg_obj = json.loads(Path(args.banks_config_json).read_text(encoding="utf-8"))
    bank_cfgs: dict[str, BankConfig] = {}
    for row in cfg_obj.get("banks", []):
        if not isinstance(row, dict):
            continue
        cfg = BankConfig(**row)
        bank_cfgs[str(cfg.name)] = cfg
    if not bank_cfgs:
        raise SystemExit("no banks found in --banks_config_json")

    # Parse candidate paths.
    baseline_paths = [Path(p) for p in args.baseline_jsons]
    candidates: dict[str, list[Path]] = {}
    for group in args.candidate:
        if not group:
            continue
        name = str(group[0])
        paths = [Path(p) for p in group[1:]]
        candidates[name] = paths
    if not candidates:
        raise SystemExit("at least one --candidate BANK JSON... is required")

    n = len(baseline_paths)
    for name, paths in candidates.items():
        if len(paths) != n:
            raise SystemExit(f"--candidate {name}: expected {n} JSONs (to match --baseline_jsons), got {len(paths)}")
        if name not in bank_cfgs:
            raise SystemExit(f"--candidate bank {name!r} missing from --banks_config_json")

    query_by_id = load_query_map(dataset=str(args.dataset), split=str(args.split), dataset_config=args.dataset_config)
    if not query_by_id:
        raise SystemExit("empty dataset query map (check --dataset/--split)")

    # Prepare banks (BM25 indexes etc).
    prepared: dict[str, PreparedBank] = {name: PreparedBank.from_config(bank_cfgs[name]) for name in candidates}

    # Load baseline and candidates; build training rows.
    feature_rows_by_bank: dict[str, list[dict[str, float]]] = {name: [] for name in candidates}
    help_labels_by_bank: dict[str, list[int]] = {name: [] for name in candidates}
    hurt_labels_by_bank: dict[str, list[int]] = {name: [] for name in candidates}
    cand_ok_by_bank: dict[str, list[bool]] = {name: [] for name in candidates}
    base_ok_all: list[bool] = []

    for base_path_idx, base_path in enumerate(baseline_paths):
        base_rows = _load_rows(base_path)
        id_key = _detect_id_key(base_rows)
        if args.conf_key not in base_rows[0]:
            raise SystemExit(f"missing conf_key={args.conf_key!r} in {base_path}")
        base_by_id = {int(r[id_key]): r for r in base_rows}

        cand_by_bank: dict[str, dict[int, dict]] = {}
        for bank_name, paths in candidates.items():
            cand_rows = _load_rows(paths[base_path_idx])
            if _detect_id_key(cand_rows) != id_key:
                raise SystemExit(f"id_key mismatch between {base_path} and {paths[base_path_idx]}")
            cand_by_bank[bank_name] = {int(r[id_key]): r for r in cand_rows}

        # Iterate over intersection ids.
        ids = sorted(set(base_by_id) & set.intersection(*(set(d) for d in cand_by_bank.values())))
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

            shared = compute_shared_features(query=q, baseline_conf=base_conf_f)

            # For tau selection we use the max bank score and the chosen bank outcome; the model is learned per-bank
            # and the router picks argmax(net_score).
            bank_scores: dict[str, float] = {}
            bank_oks: dict[str, bool] = {}
            for bank_name in candidates:
                c = cand_by_bank[bank_name][i]
                cand_ok = bool(c.get("ok"))
                bank_oks[bank_name] = cand_ok
                cand_ok_by_bank[bank_name].append(cand_ok)
                feats = {**shared, **compute_bank_features(prepared[bank_name], query=q)}
                feature_rows_by_bank[bank_name].append(feats)
                help_labels_by_bank[bank_name].append(int((not base_ok) and cand_ok))
                hurt_labels_by_bank[bank_name].append(int(base_ok and (not cand_ok)))

            # Placeholder; filled after fitting models. Keep per-example baseline/candidate outcomes and features
            # for tau selection in a second pass.
            base_ok_all.append(base_ok)

    # Fit models per bank.
    models = {}
    for bank_name in candidates:
        models[bank_name] = fit_logistic_models(
            feature_rows=feature_rows_by_bank[bank_name],
            help_labels=help_labels_by_bank[bank_name],
            hurt_labels=hurt_labels_by_bank[bank_name],
            seed=int(args.seed),
        )

    # Recompute router scores now that we have models, and pick tau on the training set.
    # We need to traverse feature rows in the same order they were accumulated above. Since we appended per-id, per-bank
    # in lockstep, we can reuse those lists directly.
    n_rows = len(base_ok_all)
    if n_rows == 0:
        raise SystemExit("no aligned training rows found (check JSONs vs dataset split)")

    max_scores: list[float] = []
    chosen_ok: list[bool] = []
    # Each bank has its own feature_rows list of length n_rows in the same order.
    for i in range(n_rows):
        best_name = None
        best_score = -1e9
        best_ok = False
        for bank_name in candidates:
            s = float(models[bank_name].net_score(feature_rows_by_bank[bank_name][i]))
            ok = bool(cand_ok_by_bank[bank_name][i])
            if best_name is None or s > best_score:
                best_name = bank_name
                best_score = s
                best_ok = ok
        max_scores.append(float(best_score))
        chosen_ok.append(bool(best_ok))

    tau = _pick_tau(
        scores=max_scores,
        base_ok=base_ok_all,
        chosen_ok=chosen_ok,
        target_inject_frac=args.target_inject_frac,
        cost_lambda=float(args.cost_lambda),
    )

    out_policy = ApplicabilityPolicy(
        version=1,
        tau=float(tau),
        banks={name: bank_cfgs[name] for name in candidates},
        models=models,
    )
    out_path = Path(args.out_policy_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_policy.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Print a brief training-set summary for sanity.
    inj = np.asarray(max_scores, dtype=float) > float(tau)
    acc = float(np.mean([chosen_ok[i] if inj[i] else base_ok_all[i] for i in range(n_rows)]))
    print(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "split": str(args.split),
                "n": int(n_rows),
                "banks": list(candidates.keys()),
                "tau": float(tau),
                "inject_frac": float(inj.mean()),
                "acc": float(acc),
                "conf_key": str(args.conf_key),
                "target_inject_frac": float(args.target_inject_frac) if args.target_inject_frac is not None else None,
                "cost_lambda": float(args.cost_lambda),
                "out_policy_json": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
