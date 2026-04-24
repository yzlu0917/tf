from __future__ import annotations

import argparse
import json
from collections import defaultdict
import math
from pathlib import Path
import re


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _safe_float(x: object, default: float = 0.0) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    return float(default)


def _to_bool(x: object) -> bool:
    if isinstance(x, bool):
        return bool(x)
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        low = x.strip().lower()
        if low in {"1", "true", "yes"}:
            return True
        if low in {"0", "false", "no"}:
            return False
    return False


def _clip(v: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(v)))


def _tokens_from_obj(v: object) -> set[str]:
    out: set[str] = set()
    if v is None:
        return out
    if isinstance(v, str):
        for m in _TOKEN_RE.finditer(v.lower()):
            tok = str(m.group(0)).strip()
            if len(tok) >= 2:
                out.add(tok)
        return out
    if isinstance(v, (list, tuple)):
        for x in v:
            out.update(_tokens_from_obj(x))
        return out
    if isinstance(v, dict):
        for x in v.values():
            out.update(_tokens_from_obj(x))
        return out
    return _tokens_from_obj(str(v))


def _jaccard(a: set[str], b: set[str]) -> float:
    if (not a) or (not b):
        return 0.0
    inter = len(a & b)
    if inter <= 0:
        return 0.0
    uni = len(a | b)
    if uni <= 0:
        return 0.0
    return float(inter / uni)


def _load_bank_meta(bank_json: str | None) -> dict[str, dict[str, object]]:
    if not bank_json:
        return {}
    p = Path(str(bank_json))
    if not p.exists():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    rows = obj if isinstance(obj, list) else list(obj.get("experiences") or [])
    out: dict[str, dict[str, object]] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        exp_id = str(meta.get("id") or "").strip()
        if not exp_id:
            continue
        skill = str(meta.get("skill") or "").strip().lower()
        action_tag = str(meta.get("action_tag") or "").strip().lower()
        slot_raw = meta.get("slot_hints")
        slot_hints: list[str] = []
        if isinstance(slot_raw, list):
            for x in slot_raw:
                tok = str(x).strip().lower()
                if tok:
                    slot_hints.append(tok)
        schema = r.get("schema") if isinstance(r.get("schema"), dict) else {}
        token_set = set(slot_hints)
        token_set.update(_tokens_from_obj(skill))
        token_set.update(_tokens_from_obj(action_tag))
        token_set.update(_tokens_from_obj(schema.get("when")))
        token_set.update(_tokens_from_obj(schema.get("when_not")))
        token_set.update(_tokens_from_obj(schema.get("then")))
        token_set.update(_tokens_from_obj(schema.get("tags")))
        token_set.update(_tokens_from_obj(r.get("text")))
        out[exp_id] = {
            "skill": skill,
            "action_tag": action_tag,
            "slot_hints": sorted(set(slot_hints)),
            "token_set": sorted(token_set),
        }
    return out


def _credit_share(n_ids: int, mode: str) -> float:
    if n_ids <= 0:
        return 0.0
    if str(mode) == "sqrt_ids":
        return 1.0 / math.sqrt(float(n_ids))
    return 1.0


def _step_memory_ids(event: dict[str, object]) -> list[str]:
    ids: list[str] = []
    raw_ids = event.get("retrieved_memory_ids")
    if isinstance(raw_ids, list):
        for x in raw_ids:
            ref = str(x).strip()
            if ref and "#" not in ref:
                ids.append(ref)
    if ids:
        return sorted(set(ids))
    raw_refs = event.get("retrieved_memory_refs")
    if isinstance(raw_refs, list):
        for x in raw_refs:
            ref = str(x).strip()
            if ref and "#" not in ref:
                ids.append(ref)
    return sorted(set(ids))


def _text_tokens(text: object) -> set[str]:
    s = str(text or "").lower()
    out: set[str] = set()
    for m in _TOKEN_RE.finditer(s):
        tok = str(m.group(0)).strip()
        if len(tok) >= 2:
            out.add(tok)
    return out


def _goal_action_overlap(goal: object, action: object) -> int:
    gt = _text_tokens(goal)
    if not gt:
        return 0
    at = _text_tokens(action)
    if not at:
        return 0
    return int(len(gt & at))


def _action_tag(action: object) -> str:
    low = str(action or "").strip().lower()
    if low.startswith("search["):
        return "search"
    if low.startswith("click[item - "):
        return "click_item"
    if low.startswith("click[buy now"):
        return "buy"
    if low.startswith("click[description]") or low.startswith("click[features]") or low.startswith("click[reviews]"):
        return "inspect"
    if low.startswith("click[< prev]") or low.startswith("click[next >") or low.startswith("click[back to search]"):
        return "navigate"
    if low.startswith("click["):
        return "click_option"
    return "action"


def _step_id_weighted_shares(
    *,
    step_ids: list[str],
    id_meta: dict[str, dict[str, object]],
    selected_skill: str,
    second_action: str,
    local_progress: float,
    mode: str,
    skill_w: float,
    tag_w: float,
    slot_w: float,
    bias_w: float,
    neg_incompat_boost: float,
) -> dict[str, float]:
    ids = [str(x).strip() for x in step_ids if str(x).strip()]
    if not ids:
        return {}
    if str(mode) == "uniform":
        u = 1.0 / float(len(ids))
        return {ref: u for ref in ids}

    sel_skill = str(selected_skill or "").strip().lower()
    second_tag = _action_tag(second_action)
    action_toks = _text_tokens(second_action)
    raw_scores: dict[str, float] = {}
    for ref in ids:
        meta = id_meta.get(str(ref)) or {}
        sk = str(meta.get("skill") or "").strip().lower()
        tg = str(meta.get("action_tag") or "").strip().lower()
        slot_hints = meta.get("slot_hints")
        hint_toks: set[str] = set()
        if isinstance(slot_hints, list):
            for x in slot_hints:
                tok = str(x).strip().lower()
                if tok:
                    hint_toks.add(tok)
        skill_match = 1.0 if (sel_skill and sk and sel_skill == sk) else 0.0
        tag_match = 1.0 if (second_tag and tg and second_tag == tg) else 0.0
        slot_overlap = 0.0
        if hint_toks:
            slot_overlap = float(len(action_toks & hint_toks)) / float(max(len(hint_toks), 1))
        compat = float(bias_w + skill_w * skill_match + tag_w * tag_match + slot_w * slot_overlap)
        raw_scores[ref] = max(0.05, float(compat))

    if float(local_progress) < 0.0:
        mx = max(raw_scores.values()) if raw_scores else 1.0
        adjusted: dict[str, float] = {}
        for ref, val in raw_scores.items():
            # For negative steps, focus blame on less-compatible ids.
            adjusted[ref] = max(0.05, 1.0 + float(neg_incompat_boost) * max(0.0, float(mx - val)))
        raw_scores = adjusted

    s = float(sum(raw_scores.values()))
    if s <= 0.0:
        u = 1.0 / float(len(ids))
        return {ref: u for ref in ids}
    return {ref: float(v) / s for ref, v in raw_scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--acc_weight", type=float, default=1.0)
    parser.add_argument("--score_weight", type=float, default=0.25)
    parser.add_argument("--calls_weight", type=float, default=0.05)
    parser.add_argument("--prior_count", type=float, default=1.0)
    parser.add_argument(
        "--score_scale",
        type=float,
        default=10.0,
        help="Scale for score delta normalization: score_term=tanh(delta/scale).",
    )
    parser.add_argument(
        "--calls_scale",
        type=float,
        default=2.0,
        help="Scale for calls delta normalization: calls_term=tanh((base_calls-policy_calls)/scale).",
    )
    parser.add_argument(
        "--episode_credit_mode",
        type=str,
        default="sqrt_ids",
        choices=["uniform", "sqrt_ids"],
        help="How episode credit is distributed to all used ids in the episode.",
    )
    parser.add_argument(
        "--usage_power",
        type=float,
        default=0.5,
        help="Final trust shrinkage by usage: trust /= (count+1)^usage_power.",
    )
    parser.add_argument("--trust_clip", type=float, default=3.0)
    parser.add_argument(
        "--min_count",
        type=float,
        default=1.0,
        help="Emit ids with count>=min_count (before prior).",
    )
    parser.add_argument("--bank_json", type=str, default=None, help="Optional bank json for unseen-id trust backfill.")
    parser.add_argument(
        "--backfill_mode",
        type=str,
        default="skill_tag",
        choices=["off", "global", "skill_tag", "lexical_knn"],
        help="How to assign trust for unseen ids from bank_json.",
    )
    parser.add_argument(
        "--backfill_shrink",
        type=float,
        default=0.5,
        help="Shrink factor for backfilled trust to avoid over-confident extrapolation.",
    )
    parser.add_argument(
        "--lexical_knn_k",
        type=int,
        default=8,
        help="Number of observed neighbors used for lexical_knn backfill.",
    )
    parser.add_argument(
        "--lexical_knn_min_jaccard",
        type=float,
        default=0.05,
        help="Minimum token Jaccard for lexical_knn candidate neighbors.",
    )
    parser.add_argument(
        "--lexical_knn_same_skill_only",
        action="store_true",
        default=False,
        help="Restrict lexical_knn neighbors to same meta.skill.",
    )
    parser.add_argument(
        "--lexical_knn_same_action_tag_only",
        action="store_true",
        default=False,
        help="Restrict lexical_knn neighbors to same meta.action_tag.",
    )
    parser.add_argument(
        "--lexical_knn_fallback",
        type=str,
        default="skill_tag",
        choices=["none", "skill_tag", "global"],
        help="Fallback backfill strategy when lexical_knn finds no neighbors.",
    )
    parser.add_argument(
        "--step_credit_mode",
        type=str,
        default="off",
        choices=["off", "accepted_routed", "routed_signed"],
        help="If enabled, distribute episode credit via step traces instead of episode-level used IDs.",
    )
    parser.add_argument(
        "--step_score_scale",
        type=float,
        default=2.0,
        help="Scale for step score gain normalization: tanh(step_score_gain/scale).",
    )
    parser.add_argument(
        "--step_progress_weight",
        type=float,
        default=1.0,
        help="Weight for converting step progress to step credit weight.",
    )
    parser.add_argument(
        "--step_done_bonus",
        type=float,
        default=0.5,
        help="Extra progress added when the routed/accepted step ends a successful episode.",
    )
    parser.add_argument(
        "--step_invalid_penalty",
        type=float,
        default=0.25,
        help="Progress penalty when routed/accepted action is not an exact valid action match.",
    )
    parser.add_argument(
        "--step_local_weight",
        type=float,
        default=0.05,
        help="Local step progress signal added on top of episode signal allocation.",
    )
    parser.add_argument(
        "--step_accept_bonus",
        type=float,
        default=0.5,
        help="Local progress bonus for accepted routed steps.",
    )
    parser.add_argument(
        "--step_reject_penalty",
        type=float,
        default=0.25,
        help="Local progress penalty for routed-but-rejected steps.",
    )
    parser.add_argument(
        "--step_overlap_weight",
        type=float,
        default=0.5,
        help="Weight on goal-action overlap improvement in local step progress.",
    )
    parser.add_argument(
        "--step_reject_episode_scale",
        type=float,
        default=0.0,
        help="Episode-level signal scale for routed-but-rejected steps (0 ignores episode signal).",
    )
    parser.add_argument(
        "--step_id_weight_mode",
        type=str,
        default="uniform",
        choices=["uniform", "compat"],
        help="How to distribute each step signal across retrieved ids.",
    )
    parser.add_argument("--step_id_skill_weight", type=float, default=1.0)
    parser.add_argument("--step_id_tag_weight", type=float, default=1.0)
    parser.add_argument("--step_id_slot_weight", type=float, default=0.5)
    parser.add_argument("--step_id_bias_weight", type=float, default=0.25)
    parser.add_argument(
        "--step_id_negative_incompat_boost",
        type=float,
        default=1.0,
        help="For negative steps, increase weight on less-compatible ids.",
    )
    parser.add_argument(
        "--step_min_weight",
        type=float,
        default=0.05,
        help="Minimum per-step allocation weight when step_credit_mode is enabled.",
    )
    args = parser.parse_args()

    id_meta = _load_bank_meta(args.bank_json)

    count = defaultdict(float)
    signal = defaultdict(float)
    signal_acc = defaultdict(float)
    signal_score = defaultdict(float)
    signal_calls = defaultdict(float)
    signal_step = defaultdict(float)
    seen_runs = 0
    rows_total = 0
    rows_with_ids = 0
    rows_help = 0
    rows_hurt = 0
    rows_with_step_traces = 0
    step_credit_events_total = 0

    for p_str in args.in_jsons:
        p = Path(p_str)
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows = list(obj.get("rows") or [])
        seen_runs += 1
        for row in rows:
            rows_total += 1
            episode_ids = [str(x) for x in list(row.get("policy_used_memory_ids") or []) if str(x).strip()]
            if episode_ids:
                rows_with_ids += 1
            episode_ids = sorted(set(episode_ids))
            base_ok = _to_bool(row.get("base_ok"))
            pol_ok = _to_bool(row.get("ok"))
            score_delta = _safe_float(row.get("policy_score")) - _safe_float(row.get("base_score"))
            call_delta = _safe_float(row.get("base_llm_calls")) - _safe_float(row.get("policy_llm_calls"))

            acc_term = 0.0
            if (not base_ok) and pol_ok:
                acc_term += float(args.acc_weight)
                rows_help += 1
            elif base_ok and (not pol_ok):
                acc_term -= float(args.acc_weight)
                rows_hurt += 1
            score_term = float(args.score_weight) * math.tanh(float(score_delta) / max(float(args.score_scale), 1e-9))
            calls_term = float(args.calls_weight) * math.tanh(float(call_delta) / max(float(args.calls_scale), 1e-9))
            cur_signal = float(acc_term + score_term + calls_term)

            used_step_credit = False
            if str(args.step_credit_mode) != "off":
                trace = row.get("policy_trace")
                if isinstance(trace, list):
                    prev_score = _safe_float(row.get("base_score"))
                    goal_text = str(row.get("goal") or "")
                    step_events: list[tuple[list[str], float, float, float, str, str]] = []
                    for event in trace:
                        if not isinstance(event, dict):
                            continue
                        event_score = _safe_float(event.get("score"), default=prev_score)
                        if not _to_bool(event.get("routed")):
                            prev_score = event_score
                            continue
                        accepted = _to_bool(event.get("accepted_second"))
                        if str(args.step_credit_mode) == "accepted_routed" and (not accepted):
                            prev_score = event_score
                            continue
                        step_ids = _step_memory_ids(event)
                        if not step_ids:
                            prev_score = event_score
                            continue
                        step_gain = float(event_score - prev_score)
                        step_progress = float(
                            math.tanh(float(step_gain) / max(float(args.step_score_scale), 1e-9))
                        )
                        local_progress = float(step_progress)
                        if accepted:
                            local_progress += float(args.step_accept_bonus)
                        else:
                            local_progress -= float(args.step_reject_penalty)

                        base_action = str(event.get("base_action_matched") or event.get("base_action_raw") or "")
                        second_action = str(
                            event.get("second_action_matched")
                            or event.get("second_action_raw")
                            or event.get("final_action")
                            or ""
                        )
                        selected_skill = str(event.get("selected_skill") or "")
                        ov_delta = int(_goal_action_overlap(goal_text, second_action) - _goal_action_overlap(goal_text, base_action))
                        local_progress += float(args.step_overlap_weight) * float(math.tanh(float(ov_delta) / 2.0))

                        if _to_bool(event.get("done")) and pol_ok:
                            local_progress += float(args.step_done_bonus)
                        if not _to_bool(event.get("exact_match")):
                            local_progress -= float(args.step_invalid_penalty)
                        step_weight = max(
                            float(args.step_min_weight),
                            1.0 + float(args.step_progress_weight) * float(local_progress),
                        )
                        step_episode_scale = 1.0
                        if not accepted:
                            step_episode_scale = max(0.0, float(args.step_reject_episode_scale))
                        step_events.append(
                            (
                                step_ids,
                                float(step_weight),
                                float(local_progress),
                                float(step_episode_scale),
                                selected_skill,
                                second_action,
                            )
                        )
                        prev_score = event_score
                    if step_events:
                        rows_with_step_traces += 1
                        step_credit_events_total += int(len(step_events))
                        used_step_credit = True
                        total_w = sum(float(w) * float(ep_scale) for _, w, _, ep_scale, _, _ in step_events)
                        if total_w <= 0.0:
                            total_w = float(len(step_events))
                        for step_ids, step_weight, step_progress, step_ep_scale, selected_skill, second_action in step_events:
                            alloc = float(step_weight) * float(step_ep_scale)
                            step_episode_signal = float(cur_signal) * float(alloc) / max(float(total_w), 1e-9)
                            step_acc_signal = float(acc_term) * float(alloc) / max(float(total_w), 1e-9)
                            step_score_signal = float(score_term) * float(alloc) / max(float(total_w), 1e-9)
                            step_calls_signal = float(calls_term) * float(alloc) / max(float(total_w), 1e-9)
                            step_local_signal = float(args.step_local_weight) * float(step_progress)
                            id_shares = _step_id_weighted_shares(
                                step_ids=[str(x) for x in step_ids],
                                id_meta=id_meta,
                                selected_skill=selected_skill,
                                second_action=second_action,
                                local_progress=float(step_progress),
                                mode=str(args.step_id_weight_mode),
                                skill_w=float(args.step_id_skill_weight),
                                tag_w=float(args.step_id_tag_weight),
                                slot_w=float(args.step_id_slot_weight),
                                bias_w=float(args.step_id_bias_weight),
                                neg_incompat_boost=float(args.step_id_negative_incompat_boost),
                            )
                            credit_scale = _credit_share(len(step_ids), str(args.episode_credit_mode))
                            for ref, share in id_shares.items():
                                mass = float(credit_scale) * float(share)
                                count[ref] += float(mass)
                                signal[ref] += float((step_episode_signal + step_local_signal) * mass)
                                signal_acc[ref] += float(step_acc_signal * mass)
                                signal_score[ref] += float((step_score_signal + step_local_signal) * mass)
                                signal_calls[ref] += float(step_calls_signal * mass)
                                signal_step[ref] += float(step_local_signal * mass)

            if used_step_credit:
                continue

            if not episode_ids:
                continue
            credit_share = _credit_share(len(episode_ids), str(args.episode_credit_mode))
            for ref in episode_ids:
                count[ref] += float(credit_share)
                signal[ref] += float(cur_signal * credit_share)
                signal_acc[ref] += float(acc_term * credit_share)
                signal_score[ref] += float(score_term * credit_share)
                signal_calls[ref] += float(calls_term * credit_share)

    items: list[dict[str, object]] = []
    trust_map: dict[str, float] = {}
    prior = max(0.0, float(args.prior_count))
    usage_power = max(0.0, float(args.usage_power))
    trust_clip = max(0.0, float(args.trust_clip))
    backfill_mode = str(args.backfill_mode)
    backfill_shrink = float(args.backfill_shrink)

    observed_trust: dict[str, float] = {}
    observed_items: list[dict[str, object]] = []
    for ref in sorted(count.keys()):
        c = float(count[ref])
        if c < float(args.min_count):
            continue
        s = float(signal[ref])
        base_trust = float(s / max(c + prior, 1e-9))
        denom = float((c + 1.0) ** usage_power) if usage_power > 0.0 else 1.0
        trust = float(base_trust / max(denom, 1e-9))
        trust = _clip(trust, -trust_clip, trust_clip)
        observed_trust[ref] = float(trust)
        observed_items.append(
            {
                "id": ref,
                "count": c,
                "signal": s,
                "signal_acc": float(signal_acc[ref]),
                "signal_score": float(signal_score[ref]),
                "signal_calls": float(signal_calls[ref]),
                "signal_step": float(signal_step[ref]),
                "base_trust": base_trust,
                "trust": trust,
                "trust_source": "observed",
            }
        )

    group_skill_tag_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    group_skill_vals: dict[str, list[float]] = defaultdict(list)
    group_tag_vals: dict[str, list[float]] = defaultdict(list)
    for ref, t in observed_trust.items():
        meta = id_meta.get(str(ref)) or {}
        sk = str(meta.get("skill") or "").strip().lower()
        tg = str(meta.get("action_tag") or "").strip().lower()
        if sk or tg:
            group_skill_tag_vals[(sk, tg)].append(float(t))
        if sk:
            group_skill_vals[sk].append(float(t))
        if tg:
            group_tag_vals[tg].append(float(t))
    global_mean = float(sum(observed_trust.values()) / max(len(observed_trust), 1)) if observed_trust else 0.0

    def _predict_skill_tag(sk: str, tg: str) -> float | None:
        pred_local = None
        vals = group_skill_tag_vals.get((sk, tg)) or []
        if vals:
            pred_local = float(sum(vals) / len(vals))
        if pred_local is None and sk and group_skill_vals.get(sk):
            vals = group_skill_vals.get(sk) or []
            pred_local = float(sum(vals) / len(vals))
        if pred_local is None and tg and group_tag_vals.get(tg):
            vals = group_tag_vals.get(tg) or []
            pred_local = float(sum(vals) / len(vals))
        return pred_local

    observed_meta_rows: list[tuple[str, float, str, str, set[str]]] = []
    for ref, t in observed_trust.items():
        meta = id_meta.get(str(ref)) or {}
        sk = str(meta.get("skill") or "").strip().lower()
        tg = str(meta.get("action_tag") or "").strip().lower()
        toks = {str(x).strip().lower() for x in list(meta.get("token_set") or []) if str(x).strip()}
        observed_meta_rows.append((str(ref), float(t), sk, tg, toks))

    backfilled_items: list[dict[str, object]] = []
    if id_meta and backfill_mode != "off":
        for ref, meta in sorted(id_meta.items()):
            if ref in observed_trust:
                continue
            sk = str(meta.get("skill") or "").strip().lower()
            tg = str(meta.get("action_tag") or "").strip().lower()
            token_set = {str(x).strip().lower() for x in list(meta.get("token_set") or []) if str(x).strip()}
            pred = None
            if backfill_mode == "skill_tag":
                pred = _predict_skill_tag(sk, tg)
            elif backfill_mode == "lexical_knn":
                k = max(1, int(args.lexical_knn_k))
                min_j = max(0.0, float(args.lexical_knn_min_jaccard))
                neigh: list[tuple[float, float]] = []
                for _oref, ot, osk, otg, otoks in observed_meta_rows:
                    if bool(args.lexical_knn_same_skill_only) and sk and osk and (sk != osk):
                        continue
                    if bool(args.lexical_knn_same_action_tag_only) and tg and otg and (tg != otg):
                        continue
                    sim = _jaccard(token_set, otoks)
                    if sim < min_j:
                        continue
                    neigh.append((float(sim), float(ot)))
                neigh.sort(key=lambda x: x[0], reverse=True)
                if neigh:
                    top = neigh[:k]
                    wsum = float(sum(w for w, _ in top))
                    if wsum > 0.0:
                        pred = float(sum(w * t for w, t in top) / wsum)
                    else:
                        pred = float(sum(t for _, t in top) / len(top))
                if pred is None:
                    fb = str(args.lexical_knn_fallback)
                    if fb == "skill_tag":
                        pred = _predict_skill_tag(sk, tg)
                    elif fb == "global":
                        pred = float(global_mean)
            if pred is None and backfill_mode in {"global", "skill_tag"}:
                pred = float(global_mean)
            if pred is None:
                continue
            trust = _clip(float(backfill_shrink) * float(pred), -trust_clip, trust_clip)
            backfilled_items.append(
                {
                    "id": ref,
                    "count": 0.0,
                    "signal": 0.0,
                    "signal_acc": 0.0,
                    "signal_score": 0.0,
                    "signal_calls": 0.0,
                    "signal_step": 0.0,
                    "base_trust": float(pred),
                    "trust": float(trust),
                    "trust_source": f"backfill_{backfill_mode}",
                    "skill": sk,
                    "action_tag": tg,
                }
            )

    items = observed_items + backfilled_items
    for it in items:
        ref = str(it.get("id") or "")
        if not ref:
            continue
        trust_map[ref] = float(it.get("trust") or 0.0)

    items.sort(key=lambda x: float(x["trust"]), reverse=True)
    out = {
        "n_runs": int(seen_runs),
        "n_ids": int(len(items)),
        "n_ids_observed": int(len(observed_items)),
        "n_ids_backfilled": int(len(backfilled_items)),
        "rows_total": int(rows_total),
        "rows_with_ids": int(rows_with_ids),
        "rows_help": int(rows_help),
        "rows_hurt": int(rows_hurt),
        "rows_with_step_traces": int(rows_with_step_traces),
        "step_credit_events_total": int(step_credit_events_total),
        "acc_weight": float(args.acc_weight),
        "score_weight": float(args.score_weight),
        "calls_weight": float(args.calls_weight),
        "prior_count": float(args.prior_count),
        "score_scale": float(args.score_scale),
        "calls_scale": float(args.calls_scale),
        "episode_credit_mode": str(args.episode_credit_mode),
        "step_credit_mode": str(args.step_credit_mode),
        "step_score_scale": float(args.step_score_scale),
        "step_progress_weight": float(args.step_progress_weight),
        "step_done_bonus": float(args.step_done_bonus),
        "step_invalid_penalty": float(args.step_invalid_penalty),
        "step_local_weight": float(args.step_local_weight),
        "step_accept_bonus": float(args.step_accept_bonus),
        "step_reject_penalty": float(args.step_reject_penalty),
        "step_overlap_weight": float(args.step_overlap_weight),
        "step_reject_episode_scale": float(args.step_reject_episode_scale),
        "step_id_weight_mode": str(args.step_id_weight_mode),
        "step_id_skill_weight": float(args.step_id_skill_weight),
        "step_id_tag_weight": float(args.step_id_tag_weight),
        "step_id_slot_weight": float(args.step_id_slot_weight),
        "step_id_bias_weight": float(args.step_id_bias_weight),
        "step_id_negative_incompat_boost": float(args.step_id_negative_incompat_boost),
        "step_min_weight": float(args.step_min_weight),
        "usage_power": float(args.usage_power),
        "trust_clip": float(args.trust_clip),
        "min_count": float(args.min_count),
        "bank_json": (str(args.bank_json) if args.bank_json else None),
        "backfill_mode": backfill_mode,
        "backfill_shrink": float(backfill_shrink),
        "lexical_knn_k": int(args.lexical_knn_k),
        "lexical_knn_min_jaccard": float(args.lexical_knn_min_jaccard),
        "lexical_knn_same_skill_only": bool(args.lexical_knn_same_skill_only),
        "lexical_knn_same_action_tag_only": bool(args.lexical_knn_same_action_tag_only),
        "lexical_knn_fallback": str(args.lexical_knn_fallback),
        "items": items,
        "trust_map": trust_map,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "n_runs": out["n_runs"],
                "n_ids": out["n_ids"],
                "top_trust": items[:5],
                "bottom_trust": items[-5:],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
