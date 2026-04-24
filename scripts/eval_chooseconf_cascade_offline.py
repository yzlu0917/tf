from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BankSecond:
    did_second: bool
    pred: object | None
    ok: bool | None
    conf: float | None


def _as_float(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"missing/empty rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "openbookqa_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def _extract_did_second(row: dict) -> bool:
    if "did_second_pass" in row:
        return bool(row.get("did_second_pass"))
    if "injected" in row:
        return bool(row.get("injected"))
    if row.get("second_pred") is not None or row.get("second_pass_pred") is not None:
        return True
    return False


def _extract_second_pred(row: dict) -> object | None:
    for k in ("second_pred", "second_pass_pred"):
        if k in row:
            v = row.get(k)
            return None if v is None else v
    return None


def _extract_second_conf(row: dict, *, conf_key: str) -> float | None:
    # Preferred canonical field.
    v = row.get("second_conf")
    if v is not None:
        return _as_float(v)

    # SVAMP conf-gate logs.
    v = row.get("second_pass_conf")
    if v is not None:
        return _as_float(v)

    # Fall back to per-field second-pass confidence slots.
    ck = str(conf_key)
    mapping = {
        "answer_logprob_sum": ("second_answer_logprob_sum", "second_pass_logprob_sum"),
        "answer_logprob_mean": ("second_answer_logprob_mean", "second_pass_logprob_mean"),
        "answer_len": ("second_answer_len", "second_pass_answer_len"),
        "answer_first_token_logprob": ("second_answer_first_token_logprob", "second_pass_first_token_logprob"),
        "answer_choice_token_logprob": ("second_answer_choice_token_logprob",),
    }
    for k in mapping.get(ck, ()):
        v = row.get(k)
        if v is not None:
            return _as_float(v)
    return None


def _extract_second_ok(row: dict) -> bool | None:
    for k in ("second_ok", "second_pass_ok"):
        if k in row:
            v = row.get(k)
            return None if v is None else bool(v)

    pred = row.get("second_pred")
    if pred is None:
        pred = row.get("second_pass_pred")
    gt = row.get("gt")
    if pred is None or gt is None:
        return None
    return str(pred).strip().upper() == str(gt).strip().upper()


def _bank_second(row: dict, *, conf_key: str) -> BankSecond:
    did_second = _extract_did_second(row)
    pred = _extract_second_pred(row)
    chosen = row.get("chosen")
    if pred is None and bool(did_second) and "pred" in row and ("chosen" not in row or chosen in (None, "second_pass")):
        pred = row.get("pred")

    ok = _extract_second_ok(row)
    if ok is None and bool(did_second) and "ok" in row and ("chosen" not in row or chosen in (None, "second_pass")):
        # Some gate outputs only store final "ok" on injected rows when choose-by-confidence is off.
        ok = bool(row.get("ok"))
    if ok is None and pred is not None and row.get("gt") is not None:
        ok = str(pred).strip().upper() == str(row.get("gt")).strip().upper()

    conf = _extract_second_conf(row, conf_key=str(conf_key))
    return BankSecond(did_second=bool(did_second), pred=pred, ok=(None if ok is None else bool(ok)), conf=conf)


def _accept(*, base_conf: float | None, second_conf: float | None, margin: float, strict: str) -> bool:
    inj = float(second_conf) if second_conf is not None and np.isfinite(float(second_conf)) else float("nan")
    if np.isnan(inj):
        return False
    base = float(base_conf) if base_conf is not None and np.isfinite(float(base_conf)) else float("nan")
    if np.isnan(base):
        return True
    if str(strict) == "gt":
        return inj > base + float(margin)
    return inj >= base + float(margin)


def _mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    arr = np.asarray(xs, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_conf_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--rule_gate_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--exemplar_gate_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--rule_margin", type=float, default=0.0)
    parser.add_argument("--exemplar_margin", type=float, default=0.0)
    parser.add_argument(
        "--mode",
        type=str,
        default="cascade",
        choices=["cascade", "dual"],
        help=(
            "Policy mode. 'cascade' runs the second bank only when the first bank is rejected; "
            "'dual' (higher cost) runs both banks and selects the accepted one with higher confidence."
        ),
    )
    parser.add_argument(
        "--order",
        type=str,
        default="rule_then_exemplar",
        choices=["rule_then_exemplar", "exemplar_then_rule"],
        help="Cascade order. Default: rule->exemplar (only run exemplar when rule is rejected).",
    )
    parser.add_argument("--strict", type=str, default="ge", choices=["ge", "gt"])
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument(
        "--out_rows_jsons",
        type=str,
        nargs="*",
        default=None,
        help="Optional per-seed row-level policy outputs (must match number of seed inputs).",
    )
    args = parser.parse_args()

    base_paths = [Path(p) for p in args.baseline_conf_jsons]
    rule_paths = [Path(p) for p in args.rule_gate_jsons]
    ex_paths = [Path(p) for p in args.exemplar_gate_jsons]
    if not (len(base_paths) == len(rule_paths) == len(ex_paths)):
        raise SystemExit("--baseline_conf_jsons/--rule_gate_jsons/--exemplar_gate_jsons must have the same length")
    row_out_paths = [Path(p) for p in list(args.out_rows_jsons or [])]
    if row_out_paths and len(row_out_paths) != len(base_paths):
        raise SystemExit("--out_rows_jsons must be omitted or have the same length as input seed lists")

    per_seed: list[dict[str, Any]] = []
    all_base_ok: list[int] = []
    all_policy_ok: list[int] = []
    all_oracle_ok: list[int] = []
    all_helpable = 0
    all_help_injected = 0
    all_hurt_injected = 0
    all_injected = 0
    all_executed_second = 0
    all_accepted_first = 0
    all_accepted_second = 0
    mismatch_injected = 0

    for seed_i, (bp, rp, ep) in enumerate(zip(base_paths, rule_paths, ex_paths, strict=True)):
        base_rows = _load_rows(bp)
        rule_rows = _load_rows(rp)
        ex_rows = _load_rows(ep)
        id_key = _detect_id_key(base_rows)
        if _detect_id_key(rule_rows) != id_key or _detect_id_key(ex_rows) != id_key:
            raise SystemExit(f"id_key mismatch for seed_i={seed_i}: base={id_key} rule={_detect_id_key(rule_rows)} ex={_detect_id_key(ex_rows)}")

        base_by = _align_by_id(base_rows, id_key)
        rule_by = _align_by_id(rule_rows, id_key)
        ex_by = _align_by_id(ex_rows, id_key)
        ids = sorted(set(base_by) & set(rule_by) & set(ex_by))
        if not ids:
            raise SystemExit(f"no overlapping ids for seed_i={seed_i}")

        injected = 0
        executed_second = 0
        accepted_first = 0
        accepted_second = 0
        correct = 0
        oracle_correct = 0
        helpable = 0
        help_injected = 0
        hurt_injected = 0
        policy_rows: list[dict[str, Any]] = []
        for i in ids:
            b = base_by[int(i)]
            rrow = rule_by[int(i)]
            erow = ex_by[int(i)]

            base_ok = bool(b.get("ok", False))
            base_conf = _as_float(b.get(str(args.conf_key)))

            rule_second = _bank_second(rrow, conf_key=str(args.conf_key))
            ex_second = _bank_second(erow, conf_key=str(args.conf_key))

            if str(args.order) == "exemplar_then_rule":
                first_name = "exemplar"
                second_name = "rule"
                first_second = ex_second
                second_second = rule_second
                first_margin = float(args.exemplar_margin)
                second_margin = float(args.rule_margin)
            else:
                first_name = "rule"
                second_name = "exemplar"
                first_second = rule_second
                second_second = ex_second
                first_margin = float(args.rule_margin)
                second_margin = float(args.exemplar_margin)

            inj = bool(first_second.did_second)
            if inj != bool(second_second.did_second):
                mismatch_injected += 1
            if not inj:
                correct += int(base_ok)
                oracle_correct += int(base_ok)
                all_base_ok.append(int(base_ok))
                all_policy_ok.append(int(base_ok))
                all_oracle_ok.append(int(base_ok))
                policy_rows.append(
                    {
                        id_key: int(i),
                        "ok": bool(base_ok),
                        "chosen": "baseline",
                        "injected": False,
                        "did_second_pass": False,
                    }
                )
                continue

            injected += 1
            all_injected += 1

            first_ok = bool(first_second.ok) if first_second.ok is not None else False
            second_ok = bool(second_second.ok) if second_second.ok is not None else False
            oracle_ok = bool(base_ok or first_ok or second_ok)
            oracle_correct += int(oracle_ok)
            helpable += int((not base_ok) and (first_ok or second_ok))

            chosen = "baseline"
            ok = base_ok
            use_first = _accept(base_conf=base_conf, second_conf=first_second.conf, margin=first_margin, strict=str(args.strict))
            if use_first and first_second.ok is None:
                use_first = False

            if str(args.mode) == "dual":
                # In dual mode, the second bank is always executed when the gate fires.
                executed_second += 1

                use_second = _accept(base_conf=base_conf, second_conf=second_second.conf, margin=second_margin, strict=str(args.strict))
                if use_second and second_second.ok is None:
                    use_second = False

                if use_first and use_second:
                    c1 = float(first_second.conf) if first_second.conf is not None else float("-inf")
                    c2 = float(second_second.conf) if second_second.conf is not None else float("-inf")
                    if c2 > c1:
                        accepted_second += 1
                        chosen = str(second_name)
                        ok = bool(second_second.ok)
                    else:
                        accepted_first += 1
                        chosen = str(first_name)
                        ok = bool(first_second.ok)
                elif use_first:
                    accepted_first += 1
                    chosen = str(first_name)
                    ok = bool(first_second.ok)
                elif use_second:
                    accepted_second += 1
                    chosen = str(second_name)
                    ok = bool(second_second.ok)
                else:
                    chosen = "baseline"
                    ok = base_ok
            else:
                # cascade
                if use_first:
                    accepted_first += 1
                    chosen = str(first_name)
                    ok = bool(first_second.ok)
                else:
                    executed_second += 1
                    use_second = _accept(
                        base_conf=base_conf, second_conf=second_second.conf, margin=second_margin, strict=str(args.strict)
                    )
                    if use_second and second_second.ok is None:
                        use_second = False
                    if use_second:
                        accepted_second += 1
                        chosen = str(second_name)
                        ok = bool(second_second.ok)
                    else:
                        chosen = "baseline"
                        ok = base_ok

            correct += int(ok)
            if chosen != "baseline":
                help_injected += int((not base_ok) and ok)
                hurt_injected += int(base_ok and (not ok))

            all_base_ok.append(int(base_ok))
            all_policy_ok.append(int(ok))
            all_oracle_ok.append(int(oracle_ok))
            policy_rows.append(
                {
                    id_key: int(i),
                    "ok": bool(ok),
                    "chosen": str(chosen),
                    "injected": True,
                    "did_second_pass": True,
                }
            )

        n = max(len(ids), 1)
        base_acc = float(np.mean([int(base_by[int(i)].get("ok", False)) for i in ids]))
        policy_acc = float(correct / n)
        oracle_acc = float(oracle_correct / n)
        inj_frac = float(injected / n)
        second_frac = float(executed_second / n)
        calls_per_query = float(1.0 + inj_frac + second_frac)

        gap_close = None
        if oracle_acc > base_acc + 1e-12:
            gap_close = float((policy_acc - base_acc) / (oracle_acc - base_acc))

        per_seed.append(
            {
                "seed_i": int(seed_i),
                "n": int(len(ids)),
                "baseline_acc": float(base_acc),
                "policy_acc": float(policy_acc),
                "oracle_acc": float(oracle_acc),
                "inject_frac": float(inj_frac),
                "executed_second_bank_frac": float(second_frac),
                "calls_per_query": float(calls_per_query),
                "helpable": int(helpable),
                "help_injected": int(help_injected),
                "hurt_injected": int(hurt_injected),
                "net_help_minus_hurt": int(help_injected - hurt_injected),
                "help_capture_rate": (float(help_injected) / float(helpable) if helpable else None),
                "oracle_gap_close_rate": gap_close,
                "accepted_first_bank": int(accepted_first),
                "accepted_second_bank": int(accepted_second),
                "executed_second_bank": int(executed_second),
                "order": str(args.order),
            }
        )

        if row_out_paths:
            row_out = {
                "version": 1,
                "seed_i": int(seed_i),
                "id_key": str(id_key),
                "conf_key": str(args.conf_key),
                "rule_margin": float(args.rule_margin),
                "exemplar_margin": float(args.exemplar_margin),
                "mode": str(args.mode),
                "order": str(args.order),
                "strict": str(args.strict),
                "rows": policy_rows,
                "summary": {
                    "n": int(len(ids)),
                    "baseline_acc": float(base_acc),
                    "policy_acc": float(policy_acc),
                    "oracle_acc": float(oracle_acc),
                    "inject_frac": float(inj_frac),
                    "executed_second_bank_frac": float(second_frac),
                    "calls_per_query": float(calls_per_query),
                },
            }
            row_out_path = row_out_paths[seed_i]
            row_out_path.parent.mkdir(parents=True, exist_ok=True)
            row_out_path.write_text(json.dumps(row_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        all_helpable += int(helpable)
        all_help_injected += int(help_injected)
        all_hurt_injected += int(hurt_injected)
        all_executed_second += int(executed_second)
        all_accepted_first += int(accepted_first)
        all_accepted_second += int(accepted_second)

    base_mean, base_std = _mean_std([float(x["baseline_acc"]) for x in per_seed])
    pol_mean, pol_std = _mean_std([float(x["policy_acc"]) for x in per_seed])
    ora_mean, ora_std = _mean_std([float(x["oracle_acc"]) for x in per_seed])
    inj_mean, inj_std = _mean_std([float(x["inject_frac"]) for x in per_seed])
    second_mean, second_std = _mean_std([float(x["executed_second_bank_frac"]) for x in per_seed])

    gap_vals = [x.get("oracle_gap_close_rate") for x in per_seed if x.get("oracle_gap_close_rate") is not None]
    gap_mean = (float(np.mean([float(v) for v in gap_vals])) if gap_vals else None)

    help_caps = [x.get("help_capture_rate") for x in per_seed if x.get("help_capture_rate") is not None]
    help_cap_mean = (float(np.mean([float(v) for v in help_caps])) if help_caps else None)

    net_vals = [float(x["net_help_minus_hurt"]) / max(int(x["n"]), 1) for x in per_seed]
    net_mean, _ = _mean_std(net_vals)

    out = {
        "version": 1,
        "conf_key": str(args.conf_key),
        "rule_margin": float(args.rule_margin),
        "exemplar_margin": float(args.exemplar_margin),
        "mode": str(args.mode),
        "order": str(args.order),
        "strict": str(args.strict),
        "n_seeds": int(len(per_seed)),
        "per_seed": per_seed,
        "summary": {
            "baseline_mean": float(base_mean),
            "baseline_std": float(base_std),
            "policy_mean": float(pol_mean),
            "policy_std": float(pol_std),
            "oracle_mean": float(ora_mean),
            "oracle_std": float(ora_std),
            "inject_frac_mean": float(inj_mean),
            "inject_frac_std": float(inj_std),
            "executed_second_bank_frac_mean": float(second_mean),
            "executed_second_bank_frac_std": float(second_std),
            "calls_per_query_mean": float(1.0 + float(inj_mean) + float(second_mean)),
            "oracle_gap_close_rate_mean": gap_mean,
            "help_capture_rate_mean": help_cap_mean,
            "net_help_minus_hurt_per_query_mean": float(net_mean),
            "helpable_total": int(all_helpable),
            "help_injected_total": int(all_help_injected),
            "hurt_injected_total": int(all_hurt_injected),
            "injected_total": int(all_injected),
            "executed_second_bank_total": int(all_executed_second),
            "accepted_first_bank_total": int(all_accepted_first),
            "accepted_second_bank_total": int(all_accepted_second),
            "mismatch_injected_total": int(mismatch_injected),
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
