from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.experience import load_experiences
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.schema_applicability import (
    allow_experience_for_query,
    prepare_query,
    schema_applicability_status,
)
from research_tfgrpo.svamp import load_svamp_split


def _infer_idx_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise ValueError("rows is empty")
    keys = list(rows[0].keys())
    for key in keys:
        low = str(key).lower()
        if low.endswith("_idx") or low in {"idx", "id", "question_id", "example_id"}:
            return str(key)
    raise ValueError(f"failed to infer index key from row keys: {keys}")


def _to_bool_or_none(v: Any) -> bool | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return None


def _to_int_list(v: Any) -> list[int]:
    if not isinstance(v, list):
        return []
    out: list[int] = []
    for item in v:
        try:
            out.append(int(item))
        except Exception:
            continue
    return out


def _load_questions(dataset: str, split: str) -> dict[int, str]:
    if dataset == "asdiv":
        return {int(s.idx): str(s.question) for s in load_asdiv_split(split)}
    if dataset == "multiarith":
        return {int(s.idx): str(s.question) for s in load_multiarith_split(split)}
    if dataset == "svamp":
        return {int(s.idx): str(s.question) for s in load_svamp_split(split)}
    raise ValueError(f"unsupported dataset: {dataset}")


def _case(base_ok: bool | None, second_ok: bool | None) -> str:
    if base_ok is None or second_ok is None:
        return "unknown"
    if (not base_ok) and second_ok:
        return "help"
    if base_ok and (not second_ok):
        return "hurt"
    if base_ok and second_ok:
        return "both_correct"
    return "both_wrong"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["asdiv", "multiarith", "svamp"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--gate_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--schema_mode", type=str, default="loose", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_min_token_len", type=int, default=4)
    parser.add_argument("--injected_field", type=str, default="injected_idxs")
    parser.add_argument("--fallback_injected_field", type=str, default="schema_filtered_injected_idxs")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    exps = load_experiences(args.experiences_json)
    q_by_idx = _load_questions(args.dataset, args.split)

    per_file: list[dict[str, Any]] = []

    n_rows_total = 0
    n_second_pass_rows = 0
    n_rows_with_injected_list = 0
    n_rows_with_any_injected_doc = 0
    n_rows_without_injected_list = 0
    n_rows_with_any_mismatch = 0
    n_rows_with_any_not_violation = 0
    n_rows_with_any_when_miss = 0
    n_injected_docs_total = 0
    n_mismatch_docs_total = 0
    n_not_violation_docs_total = 0
    n_when_miss_docs_total = 0

    case_row_counts: Counter[str] = Counter()
    case_mismatch_row_counts: Counter[str] = Counter()
    case_not_violation_row_counts: Counter[str] = Counter()
    case_when_miss_row_counts: Counter[str] = Counter()
    case_doc_counts: Counter[str] = Counter()
    case_mismatch_doc_counts: Counter[str] = Counter()
    case_not_violation_doc_counts: Counter[str] = Counter()
    case_when_miss_doc_counts: Counter[str] = Counter()

    mismatch_hurt_counter: Counter[str] = Counter()
    mismatch_help_counter: Counter[str] = Counter()
    mismatch_all_counter: Counter[str] = Counter()
    mismatch_id_to_text: dict[str, str] = {}

    for gate_path_str in args.gate_jsons:
        gate_path = Path(gate_path_str)
        obj = json.loads(gate_path.read_text(encoding="utf-8"))
        rows = list(obj.get("rows") or [])
        if not rows:
            continue
        idx_key = _infer_idx_key(rows)

        file_second_pass_rows = 0
        file_rows_with_any_mismatch = 0
        file_rows_with_any_not_violation = 0
        file_rows_with_any_when_miss = 0
        file_injected_docs = 0
        file_mismatch_docs = 0
        file_not_violation_docs = 0
        file_when_miss_docs = 0
        file_case_rows: Counter[str] = Counter()

        for row in rows:
            n_rows_total += 1
            did_second_pass = bool(row.get("did_second_pass", row.get("injected", False)))
            if not did_second_pass:
                continue
            n_second_pass_rows += 1
            file_second_pass_rows += 1

            idx_raw = row.get(idx_key)
            try:
                idx = int(idx_raw)
            except Exception:
                continue
            question = q_by_idx.get(idx)
            if not question:
                continue
            query_norm, query_tokens = prepare_query(question)

            injected_idxs = _to_int_list(row.get(args.injected_field))
            if not injected_idxs:
                injected_idxs = _to_int_list(row.get(args.fallback_injected_field))
            if injected_idxs:
                n_rows_with_injected_list += 1
            else:
                n_rows_without_injected_list += 1

            if injected_idxs:
                n_rows_with_any_injected_doc += 1

            base_ok = _to_bool_or_none(row.get("base_ok"))
            second_ok = _to_bool_or_none(row.get("second_ok"))
            if second_ok is None:
                second_ok = _to_bool_or_none(row.get("ok"))
            case = _case(base_ok, second_ok)
            case_row_counts[case] += 1
            file_case_rows[case] += 1

            row_has_mismatch = False
            row_has_not_violation = False
            row_has_when_miss = False

            for exp_idx in injected_idxs:
                if exp_idx < 0 or exp_idx >= len(exps):
                    continue
                exp = exps[exp_idx]
                n_injected_docs_total += 1
                file_injected_docs += 1
                case_doc_counts[case] += 1

                allowed = allow_experience_for_query(
                    exp,
                    query_norm=query_norm,
                    query_tokens=query_tokens,
                    mode=str(args.schema_mode),
                    min_token_len=int(args.schema_min_token_len),
                )
                blocked_by_not, matches_when = schema_applicability_status(
                    exp,
                    query_norm=query_norm,
                    query_tokens=query_tokens,
                    min_token_len=int(args.schema_min_token_len),
                )
                if blocked_by_not:
                    n_not_violation_docs_total += 1
                    file_not_violation_docs += 1
                    case_not_violation_doc_counts[case] += 1
                    row_has_not_violation = True
                elif not matches_when:
                    n_when_miss_docs_total += 1
                    file_when_miss_docs += 1
                    case_when_miss_doc_counts[case] += 1
                    row_has_when_miss = True

                if allowed:
                    continue

                row_has_mismatch = True
                n_mismatch_docs_total += 1
                file_mismatch_docs += 1
                case_mismatch_doc_counts[case] += 1
                exp_id = str((exp.meta or {}).get("id") or f"idx_{exp_idx}")
                mismatch_all_counter[exp_id] += 1
                mismatch_id_to_text[exp_id] = exp.text
                if case == "hurt":
                    mismatch_hurt_counter[exp_id] += 1
                elif case == "help":
                    mismatch_help_counter[exp_id] += 1

            if row_has_mismatch:
                n_rows_with_any_mismatch += 1
                file_rows_with_any_mismatch += 1
                case_mismatch_row_counts[case] += 1
            if row_has_not_violation:
                n_rows_with_any_not_violation += 1
                file_rows_with_any_not_violation += 1
                case_not_violation_row_counts[case] += 1
            if row_has_when_miss:
                n_rows_with_any_when_miss += 1
                file_rows_with_any_when_miss += 1
                case_when_miss_row_counts[case] += 1

        per_file.append(
            {
                "gate_json": str(gate_path),
                "n_rows": int(len(rows)),
                "n_second_pass_rows": int(file_second_pass_rows),
                "n_injected_docs": int(file_injected_docs),
                "n_mismatch_docs": int(file_mismatch_docs),
                "mismatch_doc_rate": float(file_mismatch_docs / max(file_injected_docs, 1)),
                "n_rows_with_any_mismatch": int(file_rows_with_any_mismatch),
                "row_mismatch_rate": float(file_rows_with_any_mismatch / max(file_second_pass_rows, 1)),
                "n_not_violation_docs": int(file_not_violation_docs),
                "n_when_miss_docs": int(file_when_miss_docs),
                "not_violation_doc_rate": float(file_not_violation_docs / max(file_injected_docs, 1)),
                "when_miss_doc_rate": float(file_when_miss_docs / max(file_injected_docs, 1)),
                "n_rows_with_any_not_violation": int(file_rows_with_any_not_violation),
                "n_rows_with_any_when_miss": int(file_rows_with_any_when_miss),
                "row_not_violation_rate": float(file_rows_with_any_not_violation / max(file_second_pass_rows, 1)),
                "row_when_miss_rate": float(file_rows_with_any_when_miss / max(file_second_pass_rows, 1)),
                "case_rows": {k: int(v) for k, v in file_case_rows.items()},
            }
        )

    def _top(counter: Counter[str], k: int = 10) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for exp_id, count in counter.most_common(k):
            out.append(
                {
                    "exp_id": exp_id,
                    "count": int(count),
                    "text": mismatch_id_to_text.get(exp_id, "")[:240],
                }
            )
        return out

    case_row_mismatch_rate: dict[str, float] = {}
    case_doc_mismatch_rate: dict[str, float] = {}
    case_row_not_violation_rate: dict[str, float] = {}
    case_row_when_miss_rate: dict[str, float] = {}
    case_doc_not_violation_rate: dict[str, float] = {}
    case_doc_when_miss_rate: dict[str, float] = {}
    for key in ["help", "hurt", "both_correct", "both_wrong", "unknown"]:
        case_row_mismatch_rate[key] = float(case_mismatch_row_counts[key] / max(case_row_counts[key], 1))
        case_doc_mismatch_rate[key] = float(case_mismatch_doc_counts[key] / max(case_doc_counts[key], 1))
        case_row_not_violation_rate[key] = float(case_not_violation_row_counts[key] / max(case_row_counts[key], 1))
        case_row_when_miss_rate[key] = float(case_when_miss_row_counts[key] / max(case_row_counts[key], 1))
        case_doc_not_violation_rate[key] = float(case_not_violation_doc_counts[key] / max(case_doc_counts[key], 1))
        case_doc_when_miss_rate[key] = float(case_when_miss_doc_counts[key] / max(case_doc_counts[key], 1))

    out = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "experiences_json": str(args.experiences_json),
        "n_experiences": int(len(exps)),
        "schema_mode": str(args.schema_mode),
        "schema_min_token_len": int(args.schema_min_token_len),
        "injected_field": str(args.injected_field),
        "fallback_injected_field": str(args.fallback_injected_field),
        "n_rows_total": int(n_rows_total),
        "n_second_pass_rows": int(n_second_pass_rows),
        "n_rows_with_injected_list": int(n_rows_with_injected_list),
        "n_rows_without_injected_list": int(n_rows_without_injected_list),
        "n_rows_with_any_injected_doc": int(n_rows_with_any_injected_doc),
        "n_rows_with_any_mismatch": int(n_rows_with_any_mismatch),
        "row_mismatch_rate": float(n_rows_with_any_mismatch / max(n_second_pass_rows, 1)),
        "n_rows_with_any_not_violation": int(n_rows_with_any_not_violation),
        "n_rows_with_any_when_miss": int(n_rows_with_any_when_miss),
        "row_not_violation_rate": float(n_rows_with_any_not_violation / max(n_second_pass_rows, 1)),
        "row_when_miss_rate": float(n_rows_with_any_when_miss / max(n_second_pass_rows, 1)),
        "n_injected_docs_total": int(n_injected_docs_total),
        "n_mismatch_docs_total": int(n_mismatch_docs_total),
        "mismatch_doc_rate": float(n_mismatch_docs_total / max(n_injected_docs_total, 1)),
        "n_not_violation_docs_total": int(n_not_violation_docs_total),
        "n_when_miss_docs_total": int(n_when_miss_docs_total),
        "not_violation_doc_rate": float(n_not_violation_docs_total / max(n_injected_docs_total, 1)),
        "when_miss_doc_rate": float(n_when_miss_docs_total / max(n_injected_docs_total, 1)),
        "case_row_counts": {k: int(v) for k, v in case_row_counts.items()},
        "case_mismatch_row_counts": {k: int(v) for k, v in case_mismatch_row_counts.items()},
        "case_not_violation_row_counts": {k: int(v) for k, v in case_not_violation_row_counts.items()},
        "case_when_miss_row_counts": {k: int(v) for k, v in case_when_miss_row_counts.items()},
        "case_row_mismatch_rate": case_row_mismatch_rate,
        "case_row_not_violation_rate": case_row_not_violation_rate,
        "case_row_when_miss_rate": case_row_when_miss_rate,
        "case_doc_counts": {k: int(v) for k, v in case_doc_counts.items()},
        "case_mismatch_doc_counts": {k: int(v) for k, v in case_mismatch_doc_counts.items()},
        "case_doc_mismatch_rate": case_doc_mismatch_rate,
        "case_not_violation_doc_counts": {k: int(v) for k, v in case_not_violation_doc_counts.items()},
        "case_when_miss_doc_counts": {k: int(v) for k, v in case_when_miss_doc_counts.items()},
        "case_doc_not_violation_rate": case_doc_not_violation_rate,
        "case_doc_when_miss_rate": case_doc_when_miss_rate,
        "top_mismatch_all": _top(mismatch_all_counter, k=12),
        "top_mismatch_hurt": _top(mismatch_hurt_counter, k=12),
        "top_mismatch_help": _top(mismatch_help_counter, k=12),
        "per_file": per_file,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "n_second_pass_rows": out["n_second_pass_rows"],
                "n_injected_docs_total": out["n_injected_docs_total"],
                "n_mismatch_docs_total": out["n_mismatch_docs_total"],
                "mismatch_doc_rate": out["mismatch_doc_rate"],
                "not_violation_doc_rate": out["not_violation_doc_rate"],
                "when_miss_doc_rate": out["when_miss_doc_rate"],
                "hurt_row_mismatch_rate": out["case_row_mismatch_rate"].get("hurt"),
                "help_row_mismatch_rate": out["case_row_mismatch_rate"].get("help"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
