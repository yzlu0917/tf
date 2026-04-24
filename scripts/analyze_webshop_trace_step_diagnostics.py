#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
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


def _safe_mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _event_reason_list(ev: dict[str, Any]) -> list[str]:
    raw = ev.get("accept_reject_reasons")
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, list):
        out: list[str] = []
        for x in raw:
            s = str(x).strip()
            if s:
                out.append(s)
        return out
    return []


def _event_refs(ev: dict[str, Any]) -> list[str]:
    refs = ev.get("retrieved_memory_refs")
    if isinstance(refs, list):
        out: list[str] = []
        for x in refs:
            s = str(x).strip()
            if s:
                out.append(s)
        return out
    return []


def _event_best_score(ev: dict[str, Any]) -> float:
    ssi = ev.get("skill_slot_info")
    if not isinstance(ssi, dict):
        return 0.0
    bst = ssi.get("best_score_tuple")
    if isinstance(bst, list) and bst:
        return _to_float(bst[0], default=0.0)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze WebShop trace run at routed-step granularity. "
            "Outputs event diagnostics and per-memory event credit tables."
        )
    )
    parser.add_argument("--run_json", type=str, required=True)
    parser.add_argument("--out_event_csv", type=str, required=True)
    parser.add_argument("--out_memory_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    run_path = Path(args.run_json)
    obj = json.loads(run_path.read_text(encoding="utf-8"))
    rows = list(obj.get("rows") or [])

    event_rows: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    reason_accept_counter: Counter[str] = Counter()
    reason_reject_counter: Counter[str] = Counter()

    acc_conf_gain: list[float] = []
    rej_conf_gain: list[float] = []
    acc_best_score: list[float] = []
    rej_best_score: list[float] = []
    acc_help_events = 0
    acc_hurt_events = 0
    rej_help_events = 0
    rej_hurt_events = 0

    mem_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "event_count": 0,
            "accepted_event_count": 0,
            "rejected_event_count": 0,
            "help_episode_event_count": 0,
            "hurt_episode_event_count": 0,
            "conf_gain_values": [],
            "best_score_values": [],
            "reason_counter": Counter(),
        }
    )

    for row in rows:
        if not isinstance(row, dict):
            continue
        episode_idx = _to_int(row.get("episode_idx"), default=-1)
        goal_idx = _to_int(row.get("goal_idx"), default=-1)
        help_ep = bool(row.get("help"))
        hurt_ep = bool(row.get("hurt"))

        trace = row.get("policy_trace")
        if not isinstance(trace, list):
            continue
        for ev in trace:
            if not isinstance(ev, dict):
                continue
            if not bool(ev.get("routed")):
                continue

            accepted = bool(ev.get("accepted_second"))
            base_conf = ev.get("base_conf")
            second_conf = ev.get("second_conf")
            conf_gain = (
                _to_float(second_conf, default=0.0) - _to_float(base_conf, default=0.0)
                if (base_conf is not None and second_conf is not None)
                else 0.0
            )
            best_score = _event_best_score(ev)

            ssi = ev.get("skill_slot_info") if isinstance(ev.get("skill_slot_info"), dict) else {}
            reasons = _event_reason_list(ev)
            refs = _event_refs(ev)
            reason_str = "|".join(reasons)

            event_rows.append(
                {
                    "episode_idx": episode_idx,
                    "goal_idx": goal_idx,
                    "step_idx": _to_int(ev.get("step_idx"), default=-1),
                    "accepted_second": int(accepted),
                    "help_episode": int(help_ep),
                    "hurt_episode": int(hurt_ep),
                    "base_conf": _to_float(base_conf, default=0.0),
                    "second_conf": _to_float(second_conf, default=0.0),
                    "conf_gain": float(conf_gain),
                    "bank": str(ev.get("bank") or ""),
                    "retrieved_n": _to_int(ev.get("retrieved_n"), default=0),
                    "selected_skill": str(ev.get("selected_skill") or ""),
                    "skill_slot_action": str(ev.get("skill_slot_action") or ""),
                    "n_candidates": _to_int(ssi.get("n_candidates"), default=0),
                    "switched_from_base": int(bool(ssi.get("switched_from_base"))),
                    "constraints_n": _to_int(ssi.get("constraints_n"), default=0),
                    "unmet_constraints_n": _to_int(ssi.get("unmet_constraints_n"), default=0),
                    "best_score": float(best_score),
                    "accept_reject_reasons": reason_str,
                    "retrieved_memory_refs_n": len(refs),
                }
            )

            if accepted:
                acc_conf_gain.append(float(conf_gain))
                acc_best_score.append(float(best_score))
                if help_ep:
                    acc_help_events += 1
                if hurt_ep:
                    acc_hurt_events += 1
            else:
                rej_conf_gain.append(float(conf_gain))
                rej_best_score.append(float(best_score))
                if help_ep:
                    rej_help_events += 1
                if hurt_ep:
                    rej_hurt_events += 1

            if reasons:
                for r in reasons:
                    reason_counter[r] += 1
                    if accepted:
                        reason_accept_counter[r] += 1
                    else:
                        reason_reject_counter[r] += 1

            for ref in refs:
                st = mem_stats[ref]
                st["event_count"] += 1
                st["accepted_event_count"] += int(accepted)
                st["rejected_event_count"] += int(not accepted)
                st["help_episode_event_count"] += int(help_ep)
                st["hurt_episode_event_count"] += int(hurt_ep)
                st["conf_gain_values"].append(float(conf_gain))
                st["best_score_values"].append(float(best_score))
                for r in reasons:
                    st["reason_counter"][r] += 1

    out_event_path = Path(args.out_event_csv)
    out_event_path.parent.mkdir(parents=True, exist_ok=True)
    with out_event_path.open("w", encoding="utf-8", newline="") as f:
        if event_rows:
            writer = csv.DictWriter(f, fieldnames=list(event_rows[0].keys()))
            writer.writeheader()
            writer.writerows(event_rows)
        else:
            f.write(
                "episode_idx,goal_idx,step_idx,accepted_second,help_episode,hurt_episode,"
                "base_conf,second_conf,conf_gain,bank,retrieved_n,selected_skill,skill_slot_action,"
                "n_candidates,switched_from_base,constraints_n,unmet_constraints_n,best_score,"
                "accept_reject_reasons,retrieved_memory_refs_n\n"
            )

    mem_rows: list[dict[str, Any]] = []
    for ref, st in mem_stats.items():
        rc: Counter[str] = st["reason_counter"]
        top_reason = rc.most_common(1)[0][0] if rc else ""
        top_reason_count = rc.most_common(1)[0][1] if rc else 0
        mem_rows.append(
            {
                "memory_ref": ref,
                "event_count": int(st["event_count"]),
                "accepted_event_count": int(st["accepted_event_count"]),
                "rejected_event_count": int(st["rejected_event_count"]),
                "accept_rate_given_event": float(
                    st["accepted_event_count"] / max(1, st["event_count"])
                ),
                "help_episode_event_count": int(st["help_episode_event_count"]),
                "hurt_episode_event_count": int(st["hurt_episode_event_count"]),
                "help_minus_hurt_event_count": int(
                    st["help_episode_event_count"] - st["hurt_episode_event_count"]
                ),
                "mean_conf_gain": float(_safe_mean(st["conf_gain_values"])),
                "mean_best_score": float(_safe_mean(st["best_score_values"])),
                "top_reject_reason": str(top_reason),
                "top_reject_reason_count": int(top_reason_count),
            }
        )
    mem_rows.sort(
        key=lambda r: (
            -_to_int(r.get("event_count"), default=0),
            -_to_int(r.get("hurt_episode_event_count"), default=0),
        )
    )

    out_mem_path = Path(args.out_memory_csv)
    out_mem_path.parent.mkdir(parents=True, exist_ok=True)
    with out_mem_path.open("w", encoding="utf-8", newline="") as f:
        if mem_rows:
            writer = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys()))
            writer.writeheader()
            writer.writerows(mem_rows)
        else:
            f.write(
                "memory_ref,event_count,accepted_event_count,rejected_event_count,accept_rate_given_event,"
                "help_episode_event_count,hurt_episode_event_count,help_minus_hurt_event_count,"
                "mean_conf_gain,mean_best_score,top_reject_reason,top_reject_reason_count\n"
            )

    routed_events = len(event_rows)
    accepted_events = int(sum(_to_int(r["accepted_second"]) for r in event_rows))
    rejected_events = int(routed_events - accepted_events)
    out_obj = {
        "run_json": str(run_path),
        "n_rows": int(len(rows)),
        "routed_events": int(routed_events),
        "accepted_events": int(accepted_events),
        "rejected_events": int(rejected_events),
        "accept_rate_given_routed": float(accepted_events / max(1, routed_events)),
        "accepted_conf_gain_mean": float(_safe_mean(acc_conf_gain)),
        "rejected_conf_gain_mean": float(_safe_mean(rej_conf_gain)),
        "accepted_best_score_mean": float(_safe_mean(acc_best_score)),
        "rejected_best_score_mean": float(_safe_mean(rej_best_score)),
        "accepted_events_in_help_episodes": int(acc_help_events),
        "accepted_events_in_hurt_episodes": int(acc_hurt_events),
        "rejected_events_in_help_episodes": int(rej_help_events),
        "rejected_events_in_hurt_episodes": int(rej_hurt_events),
        "reason_counts": {k: int(v) for k, v in reason_counter.items()},
        "reason_counts_accepted": {k: int(v) for k, v in reason_accept_counter.items()},
        "reason_counts_rejected": {k: int(v) for k, v in reason_reject_counter.items()},
        "n_unique_memory_refs": int(len(mem_rows)),
        "event_csv": str(out_event_path),
        "memory_csv": str(out_mem_path),
    }

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, ensure_ascii=False))


if __name__ == "__main__":
    main()
