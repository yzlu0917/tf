from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.mcqa_logits import score_choice_logprobs
from research_tfgrpo.modeling import load_model
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.svamp import load_svamp_split


@dataclass(frozen=True)
class PairRow:
    idx: int
    question: str
    gt: Any
    base_pred: Any
    base_ok: bool
    did_second: bool
    second_pred: Any | None
    second_ok: bool | None
    base_unified_score: float | None
    second_unified_score: float | None


def _as_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for key in ("svamp_idx", "asdiv_idx", "multiarith_idx", "gsm8k_idx", "arc_idx", "openbookqa_idx", "idx"):
        if key in sample:
            return key
    raise ValueError(f"could not detect id key; row keys={sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in rows:
        out[int(row[id_key])] = dict(row)
    return out


def _extract_did_second(row: dict) -> bool:
    if "did_second_pass" in row:
        return bool(row.get("did_second_pass"))
    if "injected" in row:
        return bool(row.get("injected"))
    if row.get("second_pred") is not None or row.get("second_pass_pred") is not None:
        return True
    return False


def _extract_second_pred(row: dict) -> Any | None:
    for key in ("second_pred", "second_pass_pred"):
        if key in row and row.get(key) is not None:
            return row.get(key)
    return None


def _extract_second_ok(row: dict) -> bool | None:
    for key in ("second_ok", "second_pass_ok"):
        if key in row:
            v = row.get(key)
            return None if v is None else bool(v)
    pred = _extract_second_pred(row)
    gt = row.get("gt")
    if pred is None or gt is None:
        return None
    return str(pred).strip() == str(gt).strip()


def _load_questions(dataset: str, split: str) -> dict[int, str]:
    ds = str(dataset).lower()
    if ds == "svamp":
        samples = load_svamp_split(split)
    elif ds == "asdiv":
        samples = load_asdiv_split(split)
    elif ds == "multiarith":
        samples = load_multiarith_split(split)
    else:
        raise SystemExit(f"unsupported dataset: {dataset!r} (supported: svamp/asdiv/multiarith)")
    return {int(s.idx): str(s.question) for s in samples}


def _judge_messages(question: str, candidate: Any) -> list[dict[str, str]]:
    cand = str(candidate).strip()
    return [
        {
            "role": "system",
            "content": (
                "You verify candidate answers for math word problems.\n"
                "Return ONLY one letter:\n"
                "A = candidate is likely correct\n"
                "B = candidate is likely incorrect"
            ),
        },
        {
            "role": "user",
            "content": (
                "Math problem:\n"
                f"{question}\n\n"
                "Candidate final answer:\n"
                f"{cand}\n\n"
                "Is this candidate likely correct?\n"
                "Reply with A or B only."
            ),
        },
    ]


def _score_candidate(loaded, *, question: str, candidate: Any) -> float:
    out = score_choice_logprobs(
        loaded,
        messages=_judge_messages(question, candidate),
        choice_labels=["A", "B"],
        enable_thinking=False,
    )
    # log-odds: positive means more likely "A (correct)" than "B (incorrect)".
    return float(out.choice_logprobs["A"] - out.choice_logprobs["B"])


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def _accept(base_score: float | None, second_score: float | None, *, margin: float, strict: str) -> bool:
    if second_score is None:
        return False
    if base_score is None:
        return True
    if str(strict) == "gt":
        return float(second_score) > float(base_score) + float(margin)
    return float(second_score) >= float(base_score) + float(margin)


def _evaluate_margin(rows: list[PairRow], *, margin: float, strict: str) -> dict[str, float]:
    total = len(rows)
    if total <= 0:
        return {
            "margin": float(margin),
            "accuracy": 0.0,
            "help": 0.0,
            "hurt": 0.0,
            "help_minus_hurt": 0.0,
            "accept_rate_injected": 0.0,
        }

    correct = 0
    help_n = 0
    hurt_n = 0
    injected_total = 0
    accepted_injected = 0

    for row in rows:
        use_second = False
        if row.did_second:
            injected_total += 1
            use_second = _accept(row.base_unified_score, row.second_unified_score, margin=float(margin), strict=str(strict))
            accepted_injected += int(use_second)
        final_ok = bool(row.second_ok) if use_second and row.second_ok is not None else bool(row.base_ok)
        correct += int(final_ok)
        if row.did_second and row.second_ok is not None:
            if (not row.base_ok) and final_ok:
                help_n += 1
            elif row.base_ok and (not final_ok):
                hurt_n += 1

    return {
        "margin": float(margin),
        "accuracy": float(correct / max(total, 1)),
        "help": float(help_n),
        "hurt": float(hurt_n),
        "help_minus_hurt": float(help_n - hurt_n),
        "accept_rate_injected": float(accepted_injected / max(injected_total, 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "asdiv", "multiarith"])
    parser.add_argument("--split", type=str, required=True, help="Dataset split for question lookup.")
    parser.add_argument("--baseline_json", type=str, required=True)
    parser.add_argument("--gate_json", type=str, required=True)
    parser.add_argument("--margins", type=float, nargs="+", default=[-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])
    parser.add_argument("--strict", type=str, default="ge", choices=["ge", "gt"])
    parser.add_argument("--apply_margin", type=float, default=None)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--no_tqdm", action="store_true", default=False)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    baseline_obj = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    gate_obj = json.loads(Path(args.gate_json).read_text(encoding="utf-8"))
    baseline_rows = list(baseline_obj.get("rows") or [])
    gate_rows = list(gate_obj.get("rows") or [])
    if not baseline_rows or not gate_rows:
        raise SystemExit("baseline_json / gate_json must both contain non-empty rows")

    id_key = _detect_id_key(baseline_rows)
    gate_id_key = _detect_id_key(gate_rows)
    if gate_id_key != id_key:
        raise SystemExit(f"id_key mismatch: baseline={id_key} gate={gate_id_key}")

    base_by = _align_by_id(baseline_rows, id_key=id_key)
    gate_by = _align_by_id(gate_rows, id_key=id_key)
    ids = sorted(set(base_by) & set(gate_by))
    if not ids:
        raise SystemExit("no overlapping ids between baseline/gate rows")
    if int(args.max_rows) > 0:
        ids = ids[: int(args.max_rows)]

    q_by_idx = _load_questions(dataset=str(args.dataset), split=str(args.split))

    loaded = load_model(str(args.model_path))

    pair_rows: list[PairRow] = []
    score_calls = 0
    iterable = ids if args.no_tqdm else tqdm(ids, desc="unified-score")
    for idx in iterable:
        base_row = base_by[int(idx)]
        gate_row = gate_by[int(idx)]
        question = q_by_idx.get(int(idx))
        if question is None:
            raise SystemExit(f"question not found for idx={idx} in dataset={args.dataset} split={args.split}")

        base_pred = base_row.get("pred")
        base_ok = bool(base_row.get("ok", False))
        did_second = _extract_did_second(gate_row)
        second_pred = _extract_second_pred(gate_row)
        second_ok = _extract_second_ok(gate_row)
        gt = base_row.get("gt", gate_row.get("gt"))

        base_score = None
        second_score = None
        if did_second and second_pred is not None and base_pred is not None:
            base_score = _as_float(_score_candidate(loaded, question=question, candidate=base_pred))
            second_score = _as_float(_score_candidate(loaded, question=question, candidate=second_pred))
            score_calls += 2

        pair_rows.append(
            PairRow(
                idx=int(idx),
                question=question,
                gt=gt,
                base_pred=base_pred,
                base_ok=bool(base_ok),
                did_second=bool(did_second),
                second_pred=second_pred,
                second_ok=second_ok,
                base_unified_score=base_score,
                second_unified_score=second_score,
            )
        )

    sweep = [_evaluate_margin(pair_rows, margin=float(m), strict=str(args.strict)) for m in args.margins]
    best = max(sweep, key=lambda r: (float(r["accuracy"]), float(r["help_minus_hurt"])))
    chosen_margin = float(args.apply_margin) if args.apply_margin is not None else float(best["margin"])

    # Apply chosen margin.
    applied = _evaluate_margin(pair_rows, margin=float(chosen_margin), strict=str(args.strict))

    # Build row-level output with final decision.
    out_rows: list[dict[str, Any]] = []
    for row in pair_rows:
        use_second = False
        if row.did_second:
            use_second = _accept(row.base_unified_score, row.second_unified_score, margin=float(chosen_margin), strict=str(args.strict))
        final_ok = bool(row.second_ok) if use_second and row.second_ok is not None else bool(row.base_ok)
        out_rows.append(
            {
                "idx": int(row.idx),
                id_key: int(row.idx),
                "gt": row.gt,
                "base_pred": row.base_pred,
                "base_ok": bool(row.base_ok),
                "did_second_pass": bool(row.did_second),
                "second_pred": row.second_pred,
                "second_ok": row.second_ok,
                "base_unified_score": row.base_unified_score,
                "second_unified_score": row.second_unified_score,
                "chosen": ("second_pass" if use_second else "baseline"),
                "ok": bool(final_ok),
            }
        )

    base_acc = float(np.mean([float(bool(r.base_ok)) for r in pair_rows])) if pair_rows else 0.0
    injected = int(sum(1 for r in pair_rows if r.did_second))
    injected_frac = float(injected / max(len(pair_rows), 1))
    valid_pairs = [r for r in pair_rows if r.did_second and r.base_unified_score is not None and r.second_unified_score is not None]
    score_deltas = [float(r.second_unified_score - r.base_unified_score) for r in valid_pairs]
    delta_mean, delta_std = _mean_std(score_deltas)

    out = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "baseline_json": str(args.baseline_json),
        "gate_json": str(args.gate_json),
        "strict": str(args.strict),
        "score_model_path": str(args.model_path),
        "rows_total": int(len(pair_rows)),
        "injected_total": int(injected),
        "injected_frac": float(injected_frac),
        "score_calls": int(score_calls),
        "base_accuracy": float(base_acc),
        "score_delta_mean": float(delta_mean),
        "score_delta_std": float(delta_std),
        "margins": [float(m) for m in args.margins],
        "sweep": sweep,
        "best_margin": float(best["margin"]),
        "best_row": best,
        "applied_margin": float(chosen_margin),
        "applied_summary": applied,
        "rows": out_rows,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"base_accuracy": base_acc, "best": best, "applied": applied, "out_json": str(out_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
