from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.applicability_policy import BankConfig, PreparedBank, compute_bank_features  # noqa: E402
from scripts.train_applicability_policy import _detect_id_key, _load_rows, load_query_map  # noqa: E402


@dataclass(frozen=True)
class GateRow:
    injected: bool
    second_ok: bool | None
    second_conf: float | None


def _load_banks_config(path: Path) -> dict[str, BankConfig]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    banks = obj.get("banks")
    if not isinstance(banks, list) or not banks:
        raise SystemExit(f"no banks found in {path}")
    out: dict[str, BankConfig] = {}
    for row in banks:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        cfg = BankConfig(**row)
        out[str(cfg.name)] = cfg
    if not out:
        raise SystemExit(f"no valid banks found in {path}")
    return out


def _parse_gate_row(dataset: str, row: dict[str, Any]) -> GateRow:
    ds = str(dataset)
    if ds == "svamp":
        injected = bool(row.get("injected", False))
        second_ok = None
        second_conf = None
        if injected:
            if "second_pass_ok" in row:
                second_ok = bool(row.get("second_pass_ok"))
            else:
                # Fallback: some logs only store the final chosen ok (second pass when choose-by-confidence is off).
                second_ok = bool(row.get("ok"))
            v = row.get("second_pass_conf")
            try:
                second_conf = (None if v is None else float(v))
            except Exception:
                second_conf = None
        return GateRow(injected=injected, second_ok=second_ok, second_conf=second_conf)

    if ds in {"asdiv", "multiarith"}:
        injected = bool(row.get("did_second_pass", False))
        second_ok = None if not injected else bool(row.get("second_ok"))
        v = row.get("second_conf")
        try:
            second_conf = (None if v is None else float(v))
        except Exception:
            second_conf = None
        return GateRow(injected=injected, second_ok=second_ok, second_conf=second_conf)

    raise SystemExit(f"unsupported dataset: {dataset}")


def _top_scores_by_id(*, prepared: PreparedBank, query_by_id: dict[int, str], ids: list[int]) -> dict[int, float]:
    out: dict[int, float] = {}
    for i in ids:
        q = query_by_id.get(int(i))
        if not q:
            out[int(i)] = 0.0
            continue
        feats = compute_bank_features(prepared, query=str(q))
        out[int(i)] = float(feats.get("retrieval_top_score", 0.0))
    return out


def _percentile_grid(values: list[float], *, step: int) -> list[float]:
    if not values:
        return [0.0]
    arr = np.asarray(values, dtype=float)
    ps = list(range(0, 101, max(1, int(step))))
    out = [float(np.nanpercentile(arr, p)) for p in ps]
    out.extend([float(np.nanmin(arr)) - 1e-6, 0.0, float(np.nanmax(arr)) + 1e-6])
    out = sorted(set(float(x) for x in out if np.isfinite(float(x))))
    return out


def _eval_margin(
    *,
    ids: list[int],
    injected_by_id: dict[int, bool],
    base_ok_by_id: dict[int, bool],
    rule_ok_by_id: dict[int, bool | None],
    ex_ok_by_id: dict[int, bool | None],
    rule_score_by_id: dict[int, float],
    ex_score_by_id: dict[int, float],
    margin: float,
) -> dict[str, Any]:
    correct = 0
    injected = 0
    help_injected = 0
    hurt_injected = 0
    helpable = 0
    oracle_correct = 0
    choose_rule = 0
    choose_ex = 0

    base_correct = sum(int(bool(base_ok_by_id.get(int(i), False))) for i in ids)

    for i in ids:
        base_ok = bool(base_ok_by_id.get(int(i), False))
        inj = bool(injected_by_id.get(int(i), False))
        if not inj:
            correct += int(base_ok)
            oracle_correct += int(base_ok)
            continue

        injected += 1
        r_ok = rule_ok_by_id.get(int(i))
        e_ok = ex_ok_by_id.get(int(i))
        helpable += int((not base_ok) and (bool(r_ok) or bool(e_ok)))
        oracle_correct += int(base_ok or bool(r_ok) or bool(e_ok))

        rs = float(rule_score_by_id.get(int(i), 0.0))
        es = float(ex_score_by_id.get(int(i), 0.0))
        if rs >= es + float(margin):
            choose_rule += 1
            chosen_ok = r_ok
        else:
            choose_ex += 1
            chosen_ok = e_ok
        if chosen_ok is None:
            chosen_ok = base_ok
        chosen_ok = bool(chosen_ok)

        correct += int(chosen_ok)
        help_injected += int((not base_ok) and chosen_ok)
        hurt_injected += int(base_ok and (not chosen_ok))

    n = max(len(ids), 1)
    base_acc = base_correct / n
    acc = correct / n
    oracle_acc = oracle_correct / n
    inj_frac = injected / n
    net_help_minus_hurt = (help_injected - hurt_injected) / n
    help_capture = (help_injected / helpable) if helpable else None
    gap_close = None
    if oracle_acc > base_acc + 1e-12:
        gap_close = (acc - base_acc) / (oracle_acc - base_acc)

    return {
        "margin": float(margin),
        "baseline_acc": float(base_acc),
        "acc": float(acc),
        "oracle_acc": float(oracle_acc),
        "inject_frac": float(inj_frac),
        "calls_per_query": float(1.0 + inj_frac),
        "help_injected": int(help_injected),
        "hurt_injected": int(hurt_injected),
        "helpable": int(helpable),
        "help_capture_rate": help_capture,
        "net_help_minus_hurt_per_query": float(net_help_minus_hurt),
        "oracle_gap_close_rate": gap_close,
        "choose_rule": int(choose_rule),
        "choose_exemplar": int(choose_ex),
    }


def _mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    arr = np.asarray(xs, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "asdiv", "multiarith"])
    parser.add_argument("--fit_split", type=str, required=True)
    parser.add_argument("--eval_split", type=str, required=True)
    parser.add_argument("--banks_config_json", type=str, required=True)
    parser.add_argument("--rule_bank", type=str, required=True)
    parser.add_argument("--exemplar_bank", type=str, required=True)
    parser.add_argument("--fit_baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--fit_rule_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--fit_exemplar_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--eval_baseline_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--eval_rule_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--eval_exemplar_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--margin_p_step", type=int, default=5)
    parser.add_argument("--objective", type=str, default="help_minus_hurt", choices=["accuracy", "help_minus_hurt"])
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    fit_base_paths = [Path(p) for p in args.fit_baseline_jsons]
    fit_rule_paths = [Path(p) for p in args.fit_rule_jsons]
    fit_ex_paths = [Path(p) for p in args.fit_exemplar_jsons]
    eval_base_paths = [Path(p) for p in args.eval_baseline_jsons]
    eval_rule_paths = [Path(p) for p in args.eval_rule_jsons]
    eval_ex_paths = [Path(p) for p in args.eval_exemplar_jsons]
    n = len(fit_base_paths)
    if not (len(fit_rule_paths) == len(fit_ex_paths) == len(eval_base_paths) == len(eval_rule_paths) == len(eval_ex_paths) == n):
        raise SystemExit("all *_jsons lists must have the same length (number of seeds)")

    banks = _load_banks_config(Path(args.banks_config_json))
    if args.rule_bank not in banks or args.exemplar_bank not in banks:
        raise SystemExit("--rule_bank / --exemplar_bank must exist in --banks_config_json")

    query_fit = load_query_map(dataset=str(args.dataset), split=str(args.fit_split))
    query_eval = load_query_map(dataset=str(args.dataset), split=str(args.eval_split))
    prepared_rule = PreparedBank.from_config(banks[str(args.rule_bank)])
    prepared_ex = PreparedBank.from_config(banks[str(args.exemplar_bank)])

    # -------- Fit: build per-seed tables --------
    fit_tables: list[dict[str, Any]] = []
    all_diffs: list[float] = []
    for seed_i in range(n):
        base_rows = _load_rows(fit_base_paths[seed_i])
        rule_rows = _load_rows(fit_rule_paths[seed_i])
        ex_rows = _load_rows(fit_ex_paths[seed_i])
        id_key = _detect_id_key(base_rows)
        base_ok_by_id = {int(r[id_key]): bool(r.get("ok")) for r in base_rows}
        ids = sorted(base_ok_by_id.keys())

        rule_by_id = {int(r[id_key]): _parse_gate_row(str(args.dataset), r) for r in rule_rows}
        ex_by_id = {int(r[id_key]): _parse_gate_row(str(args.dataset), r) for r in ex_rows}

        injected_by_id = {i: bool(rule_by_id.get(i, GateRow(False, None, None)).injected) for i in ids}
        rule_ok_by_id = {i: (rule_by_id[i].second_ok if i in rule_by_id and rule_by_id[i].injected else None) for i in ids}
        ex_ok_by_id = {i: (ex_by_id[i].second_ok if i in ex_by_id and ex_by_id[i].injected else None) for i in ids}

        rule_score_by_id = _top_scores_by_id(prepared=prepared_rule, query_by_id=query_fit, ids=ids)
        ex_score_by_id = _top_scores_by_id(prepared=prepared_ex, query_by_id=query_fit, ids=ids)

        diffs = [float(rule_score_by_id[i] - ex_score_by_id[i]) for i in ids if injected_by_id.get(i, False)]
        all_diffs.extend(diffs)

        fit_tables.append(
            {
                "ids": ids,
                "injected_by_id": injected_by_id,
                "base_ok_by_id": base_ok_by_id,
                "rule_ok_by_id": rule_ok_by_id,
                "ex_ok_by_id": ex_ok_by_id,
                "rule_score_by_id": rule_score_by_id,
                "ex_score_by_id": ex_score_by_id,
            }
        )

    margins = _percentile_grid(all_diffs, step=int(args.margin_p_step))

    grid: list[dict[str, Any]] = []
    best_margin = float(margins[0])
    best_obj = -1e9
    for m in margins:
        per_seed = []
        for t in fit_tables:
            r = _eval_margin(
                ids=t["ids"],
                injected_by_id=t["injected_by_id"],
                base_ok_by_id=t["base_ok_by_id"],
                rule_ok_by_id=t["rule_ok_by_id"],
                ex_ok_by_id=t["ex_ok_by_id"],
                rule_score_by_id=t["rule_score_by_id"],
                ex_score_by_id=t["ex_score_by_id"],
                margin=float(m),
            )
            per_seed.append(r)
        acc_mean, _ = _mean_std([float(r["acc"]) for r in per_seed])
        net_mean, _ = _mean_std([float(r["net_help_minus_hurt_per_query"]) for r in per_seed])
        obj = float(acc_mean) if str(args.objective) == "accuracy" else float(net_mean)
        grid.append({"margin": float(m), "acc_mean": float(acc_mean), "net_help_minus_hurt_mean": float(net_mean), "obj": float(obj)})
        if obj > best_obj:
            best_obj = obj
            best_margin = float(m)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "version": 1,
        "dataset": str(args.dataset),
        "banks_config_json": str(args.banks_config_json),
        "rule_bank": str(args.rule_bank),
        "exemplar_bank": str(args.exemplar_bank),
        "objective": str(args.objective),
        "margin": float(best_margin),
        "margin_grid_step_percentile": int(args.margin_p_step),
        "n_seeds": int(n),
    }
    policy_path = out_dir / "bank_router_policy.json"
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    grid_path = out_dir / "bank_router_fit_grid.csv"
    grid_lines = ["margin,acc_mean,net_help_minus_hurt_mean,obj"]
    for r in grid:
        grid_lines.append(f"{r['margin']},{r['acc_mean']},{r['net_help_minus_hurt_mean']},{r['obj']}")
    grid_path.write_text("\n".join(grid_lines) + "\n", encoding="utf-8")

    # -------- Eval: apply best margin --------
    per_seed_eval: list[dict[str, Any]] = []
    for seed_i in range(n):
        base_rows = _load_rows(eval_base_paths[seed_i])
        rule_rows = _load_rows(eval_rule_paths[seed_i])
        ex_rows = _load_rows(eval_ex_paths[seed_i])
        id_key = _detect_id_key(base_rows)
        base_ok_by_id = {int(r[id_key]): bool(r.get("ok")) for r in base_rows}
        ids = sorted(base_ok_by_id.keys())

        rule_by_id = {int(r[id_key]): _parse_gate_row(str(args.dataset), r) for r in rule_rows}
        ex_by_id = {int(r[id_key]): _parse_gate_row(str(args.dataset), r) for r in ex_rows}
        injected_by_id = {i: bool(rule_by_id.get(i, GateRow(False, None, None)).injected) for i in ids}
        rule_ok_by_id = {i: (rule_by_id[i].second_ok if i in rule_by_id and rule_by_id[i].injected else None) for i in ids}
        ex_ok_by_id = {i: (ex_by_id[i].second_ok if i in ex_by_id and ex_by_id[i].injected else None) for i in ids}

        rule_score_by_id = _top_scores_by_id(prepared=prepared_rule, query_by_id=query_eval, ids=ids)
        ex_score_by_id = _top_scores_by_id(prepared=prepared_ex, query_by_id=query_eval, ids=ids)

        r = _eval_margin(
            ids=ids,
            injected_by_id=injected_by_id,
            base_ok_by_id=base_ok_by_id,
            rule_ok_by_id=rule_ok_by_id,
            ex_ok_by_id=ex_ok_by_id,
            rule_score_by_id=rule_score_by_id,
            ex_score_by_id=ex_score_by_id,
            margin=float(best_margin),
        )
        base_acc = float(np.mean([int(base_ok_by_id[i]) for i in ids])) if ids else 0.0
        per_seed_eval.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(ids)),
                "baseline_acc": float(base_acc),
                "policy_acc": float(r["acc"]),
                "oracle_acc": float(r["oracle_acc"]),
                "inject_frac": float(r["inject_frac"]),
                "calls_per_query": float(r["calls_per_query"]),
                "help_injected": int(r["help_injected"]),
                "hurt_injected": int(r["hurt_injected"]),
                "net_help_minus_hurt": float(r["net_help_minus_hurt_per_query"]) * float(len(ids)),
                "help_capture_rate": r["help_capture_rate"],
                "oracle_gap_close_rate": r["oracle_gap_close_rate"],
                "choose_rule": int(r["choose_rule"]),
                "choose_exemplar": int(r["choose_exemplar"]),
            }
        )

    base_mean, base_std = _mean_std([float(x["baseline_acc"]) for x in per_seed_eval])
    pol_mean, pol_std = _mean_std([float(x["policy_acc"]) for x in per_seed_eval])
    ora_mean, ora_std = _mean_std([float(x["oracle_acc"]) for x in per_seed_eval])
    inj_mean, _ = _mean_std([float(x["inject_frac"]) for x in per_seed_eval])
    net_mean, _ = _mean_std([float(x["net_help_minus_hurt"]) / max(int(x["n"]), 1) for x in per_seed_eval])
    help_caps = [x.get("help_capture_rate") for x in per_seed_eval if x.get("help_capture_rate") is not None]
    help_cap_mean = (float(np.mean([float(v) for v in help_caps])) if help_caps else None)
    gap_caps = [x.get("oracle_gap_close_rate") for x in per_seed_eval if x.get("oracle_gap_close_rate") is not None]
    gap_mean = (float(np.mean([float(v) for v in gap_caps])) if gap_caps else None)

    eval_out = {
        "dataset": str(args.dataset),
        "fit_split": str(args.fit_split),
        "eval_split": str(args.eval_split),
        "policy_json": str(policy_path),
        "n_seeds": int(n),
        "per_seed": per_seed_eval,
        "summary": {
            "baseline_mean": float(base_mean),
            "baseline_std": float(base_std),
            "policy_mean": float(pol_mean),
            "policy_std": float(pol_std),
            "oracle_mean": float(ora_mean),
            "oracle_std": float(ora_std),
            "inject_frac_mean": float(inj_mean),
            "calls_per_query_mean": float(1.0 + float(inj_mean)),
            "net_help_minus_hurt_per_query_mean": float(net_mean),
            "help_capture_rate_mean": help_cap_mean,
            "oracle_gap_close_rate_mean": gap_mean,
        },
    }
    eval_path = out_dir / "bank_router_eval.json"
    eval_path.write_text(json.dumps(eval_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"policy_json": str(policy_path), "eval_json": str(eval_path), "fit_grid_csv": str(grid_path)}, indent=2))


if __name__ == "__main__":
    main()
