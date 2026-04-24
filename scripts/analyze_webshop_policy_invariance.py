#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path
from statistics import mean, median
from typing import Any


def _to_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return int(default)
        return int(v)
    except Exception:
        return int(default)


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _parse_run_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"invalid --run spec (expected label=path): {spec}")
    label, path_s = spec.split("=", 1)
    label = label.strip()
    path = Path(path_s.strip())
    if not label:
        raise ValueError(f"empty label in --run spec: {spec}")
    if not path.exists():
        raise ValueError(f"run json not found: {path}")
    return label, path


def _row_key(row: dict[str, Any], *, key_mode: str) -> str:
    mode = str(key_mode).strip().lower()
    epi = _to_int(row.get("episode_idx"), default=-1)
    goal = _to_int(row.get("goal_idx"), default=-1)
    if mode == "episode":
        return f"epi:{epi}"
    if mode == "goal":
        return f"goal:{goal}"
    return f"epi:{epi}|goal:{goal}"


def _safe_mean(vals: list[float]) -> float:
    return float(mean(vals)) if vals else 0.0


def _safe_median(vals: list[float]) -> float:
    return float(median(vals)) if vals else 0.0


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(float(x) for x in vals)
    idx = int(round((len(xs) - 1) * float(q)))
    idx = max(0, min(len(xs) - 1, idx))
    return float(xs[idx])


def _norm_entropy(counter: Counter[str]) -> float:
    total = sum(int(v) for v in counter.values())
    if total <= 0:
        return 0.0
    probs = [float(v) / float(total) for v in counter.values() if int(v) > 0]
    if len(probs) <= 1:
        return 0.0
    h = -sum(float(p) * math.log2(float(p)) for p in probs)
    hmax = math.log2(float(len(probs)))
    if hmax <= 0.0:
        return 0.0
    return float(h / hmax)


def _mode_frac(counter: Counter[str]) -> float:
    total = sum(int(v) for v in counter.values())
    if total <= 0:
        return 0.0
    return float(max(counter.values()) / float(total))


def _metric_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    # Round score to reduce trivial float serialization jitter.
    return (
        bool(row.get("ok")),
        round(_to_float(row.get("policy_score")), 8),
        _to_int(row.get("policy_llm_calls")),
        _to_int(row.get("policy_routed_steps")),
        _to_int(row.get("policy_accepted_second_steps")),
        _to_int(row.get("policy_invalid_actions")),
    )


def _trace_signature(trace: list[dict[str, Any]] | None) -> tuple[Any, ...] | None:
    if not isinstance(trace, list) or not trace:
        return None
    out: list[tuple[Any, ...]] = []
    for ev in trace:
        if not isinstance(ev, dict):
            continue
        out.append(
            (
                _to_int(ev.get("step_idx"), default=-1),
                str(ev.get("final_action") or ""),
                bool(ev.get("routed")),
                str(ev.get("bank") or ""),
                str(ev.get("selected_skill") or ""),
                str(ev.get("skill_slot_action") or ""),
                bool(ev.get("accepted_second")),
                str(ev.get("second_source") or ""),
            )
        )
    return tuple(out)


def _first_divergence_step(sig_a: tuple[Any, ...], sig_b: tuple[Any, ...]) -> int | None:
    if sig_a == sig_b:
        return None
    for a, b in zip_longest(sig_a, sig_b, fillvalue=None):
        if a != b:
            if isinstance(a, tuple) and a:
                return _to_int(a[0], default=-1)
            if isinstance(b, tuple) and b:
                return _to_int(b[0], default=-1)
            return -1
    return -1


def _summarize_run(path: Path, *, key_mode: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])

    keys_to_rows: dict[str, dict[str, Any]] = {}
    total_steps = 0
    routed_events = 0
    routed_eps = 0
    accepted_events = 0
    rejected_events = 0
    fallback_events = 0

    bank_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    slot_action_counts: Counter[str] = Counter()
    trace_sig_counts: Counter[str] = Counter()

    retrieved_n_vals: list[float] = []
    candidate_n_vals: list[float] = []
    score_gain_vals: list[float] = []
    intrinsic_gain_vals: list[float] = []

    row_payload: dict[str, dict[str, Any]] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        key = _row_key(row, key_mode=key_mode)
        keys_to_rows[key] = row
        trace = row.get("policy_trace")

        routed_this_ep = 0
        trace_sig = _trace_signature(trace if isinstance(trace, list) else None)
        if trace_sig is not None:
            trace_sig_counts[json.dumps(trace_sig, ensure_ascii=False)] += 1
            total_steps += int(len(trace_sig))

        if isinstance(trace, list):
            for ev in trace:
                if not isinstance(ev, dict):
                    continue
                if not bool(ev.get("routed")):
                    continue
                routed_events += 1
                routed_this_ep += 1
                if bool(ev.get("accepted_second")):
                    accepted_events += 1
                rej = list(ev.get("accept_reject_reasons") or [])
                if rej:
                    rejected_events += 1
                if str(ev.get("bank_fallback_from") or "").strip():
                    fallback_events += 1
                bank = str(ev.get("bank") or "").strip().lower()
                if bank:
                    bank_counts[bank] += 1
                skill = str(ev.get("selected_skill") or "").strip().lower()
                if skill:
                    skill_counts[skill] += 1
                slot_action = str(ev.get("skill_slot_action") or "").strip().lower()
                if slot_action:
                    slot_action_counts[slot_action] += 1
                retrieved_n_vals.append(float(_to_int(ev.get("retrieved_n"), default=0)))

                ssi = ev.get("skill_slot_info") or {}
                if isinstance(ssi, dict):
                    candidate_n_vals.append(float(_to_int(ssi.get("n_candidates"), default=0)))
                    score_gain_vals.append(float(_to_float(ssi.get("score_gain"), default=0.0)))
                    intrinsic_gain_vals.append(float(_to_float(ssi.get("intrinsic_gain"), default=0.0)))
        else:
            # Fallback for non-trace artifacts: use row-level aggregate counters.
            row_routed = max(0, _to_int(row.get("policy_routed_steps"), default=0))
            row_accepted = max(0, _to_int(row.get("policy_accepted_second_steps"), default=0))
            routed_events += int(row_routed)
            accepted_events += int(min(row_accepted, row_routed))
            routed_this_ep = int(row_routed)
            bank_routes = row.get("policy_bank_routes") or {}
            if isinstance(bank_routes, dict):
                for bk, val in bank_routes.items():
                    bname = str(bk or "").strip().lower()
                    if not bname:
                        continue
                    bank_counts[bname] += max(0, _to_int(val, default=0))

        if routed_this_ep > 0:
            routed_eps += 1

        row_payload[key] = {
            "metric_sig": _metric_signature(row),
            "trace_sig": trace_sig,
        }

    bank_rule = int(bank_counts.get("rule", 0))
    bank_exemplar = int(bank_counts.get("exemplar", 0))
    bank_error = int(bank_counts.get("error", 0))
    bank_other = int(sum(v for k, v in bank_counts.items() if k not in {"rule", "exemplar", "error"}))

    out = {
        "n_episodes": int(len(rows)),
        "n_with_trace": int(sum(1 for r in rows if isinstance((r or {}).get("policy_trace"), list))),
        "total_trace_steps": int(total_steps),
        "routed_events": int(routed_events),
        "routed_episodes": int(routed_eps),
        "routed_episode_rate": float((routed_eps / len(rows)) if rows else 0.0),
        "accepted_events": int(accepted_events),
        "accept_rate_given_routed": float((accepted_events / routed_events) if routed_events else 0.0),
        "rejected_events": int(rejected_events),
        "reject_rate_given_routed": float((rejected_events / routed_events) if routed_events else 0.0),
        "fallback_events": int(fallback_events),
        "fallback_rate_given_routed": float((fallback_events / routed_events) if routed_events else 0.0),
        "bank_rule": int(bank_rule),
        "bank_exemplar": int(bank_exemplar),
        "bank_error": int(bank_error),
        "bank_other": int(bank_other),
        "unique_selected_skills": int(len(skill_counts)),
        "selected_skill_entropy_norm": float(_norm_entropy(skill_counts)),
        "selected_skill_mode_frac": float(_mode_frac(skill_counts)),
        "top_selected_skill": (skill_counts.most_common(1)[0][0] if skill_counts else ""),
        "unique_slot_actions": int(len(slot_action_counts)),
        "slot_action_entropy_norm": float(_norm_entropy(slot_action_counts)),
        "slot_action_mode_frac": float(_mode_frac(slot_action_counts)),
        "top_slot_action": (slot_action_counts.most_common(1)[0][0] if slot_action_counts else ""),
        "retrieved_n_mean": float(_safe_mean(retrieved_n_vals)),
        "n_candidates_mean": float(_safe_mean(candidate_n_vals)),
        "n_candidates_median": float(_safe_median(candidate_n_vals)),
        "n_candidates_p90": float(_quantile(candidate_n_vals, 0.9)),
        "score_gain_mean": float(_safe_mean(score_gain_vals)),
        "intrinsic_gain_mean": float(_safe_mean(intrinsic_gain_vals)),
        "trace_signature_unique": int(len(trace_sig_counts)),
        "trace_signature_mode_frac": float(_mode_frac(trace_sig_counts)),
    }
    return out, row_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze WebShop policy invariance/actionability from run JSONs "
            "(episode metrics + optional policy traces)."
        )
    )
    parser.add_argument("--run", action="append", required=True, help="label=path/to/run.json")
    parser.add_argument(
        "--key_mode",
        type=str,
        default="episode_goal",
        choices=["episode", "goal", "episode_goal"],
        help="Row matching key mode for pairwise invariance.",
    )
    parser.add_argument("--out_summary_csv", type=str, required=True)
    parser.add_argument("--out_pairwise_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    parsed = [_parse_run_spec(x) for x in list(args.run)]
    labels = [x[0] for x in parsed]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate labels in --run: {labels}")

    summary_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"runs": {}, "pairwise": []}
    rows_payload_by_label: dict[str, dict[str, dict[str, Any]]] = {}

    for label, path in parsed:
        summ, rows_payload = _summarize_run(path, key_mode=str(args.key_mode))
        row = {"label": str(label), "path": str(path), **summ}
        summary_rows.append(row)
        payload["runs"][str(label)] = row
        rows_payload_by_label[str(label)] = rows_payload

    pairwise_rows: list[dict[str, Any]] = []
    for a, b in combinations(labels, 2):
        ra = rows_payload_by_label[str(a)]
        rb = rows_payload_by_label[str(b)]
        keys = sorted(set(ra.keys()) & set(rb.keys()))
        if not keys:
            continue
        metric_match = 0
        trace_common = 0
        trace_match = 0
        first_div_steps: list[float] = []

        for k in keys:
            sa = ra[k]
            sb = rb[k]
            if sa.get("metric_sig") == sb.get("metric_sig"):
                metric_match += 1
            ta = sa.get("trace_sig")
            tb = sb.get("trace_sig")
            if ta is not None and tb is not None:
                trace_common += 1
                if ta == tb:
                    trace_match += 1
                else:
                    div = _first_divergence_step(ta, tb)
                    if div is not None:
                        first_div_steps.append(float(div))

        row = {
            "a": str(a),
            "b": str(b),
            "n_common": int(len(keys)),
            "metric_match_n": int(metric_match),
            "metric_match_rate": float(metric_match / len(keys)),
            "trace_common_n": int(trace_common),
            "trace_match_n": int(trace_match),
            "trace_match_rate": float((trace_match / trace_common) if trace_common else 0.0),
            "trace_divergent_n": int(max(0, trace_common - trace_match)),
            "first_div_step_mean": float(_safe_mean(first_div_steps)),
            "first_div_step_median": float(_safe_median(first_div_steps)),
        }
        pairwise_rows.append(row)
        payload["pairwise"].append(row)

    out_summary_csv = Path(args.out_summary_csv)
    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_fields = [
        "label",
        "path",
        "n_episodes",
        "n_with_trace",
        "total_trace_steps",
        "routed_events",
        "routed_episodes",
        "routed_episode_rate",
        "accepted_events",
        "accept_rate_given_routed",
        "rejected_events",
        "reject_rate_given_routed",
        "fallback_events",
        "fallback_rate_given_routed",
        "bank_rule",
        "bank_exemplar",
        "bank_error",
        "bank_other",
        "unique_selected_skills",
        "selected_skill_entropy_norm",
        "selected_skill_mode_frac",
        "top_selected_skill",
        "unique_slot_actions",
        "slot_action_entropy_norm",
        "slot_action_mode_frac",
        "top_slot_action",
        "retrieved_n_mean",
        "n_candidates_mean",
        "n_candidates_median",
        "n_candidates_p90",
        "score_gain_mean",
        "intrinsic_gain_mean",
        "trace_signature_unique",
        "trace_signature_mode_frac",
    ]
    with out_summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    out_pairwise_csv = Path(args.out_pairwise_csv)
    out_pairwise_csv.parent.mkdir(parents=True, exist_ok=True)
    pair_fields = [
        "a",
        "b",
        "n_common",
        "metric_match_n",
        "metric_match_rate",
        "trace_common_n",
        "trace_match_n",
        "trace_match_rate",
        "trace_divergent_n",
        "first_div_step_mean",
        "first_div_step_median",
    ]
    with out_pairwise_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pair_fields)
        w.writeheader()
        for r in pairwise_rows:
            w.writerow(r)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "n_runs": len(summary_rows),
                "n_pairs": len(pairwise_rows),
                "out_summary_csv": str(out_summary_csv),
                "out_pairwise_csv": str(out_pairwise_csv),
                "out_json": str(args.out_json) if args.out_json else None,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
