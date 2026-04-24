from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.asdiv import load_asdiv_split
from research_tfgrpo.experience import Experience, load_experiences
from research_tfgrpo.multiarith import load_multiarith_split
from research_tfgrpo.schema_applicability import normalize_text
from research_tfgrpo.svamp import load_svamp_split


def _load_rows(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise SystemExit(f"missing rows in {path}")
    return [dict(r) for r in rows if isinstance(r, dict)]


def _detect_id_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise SystemExit("empty rows")
    sample = rows[0]
    for key in ("svamp_idx", "asdiv_idx", "multiarith_idx", "idx"):
        if key in sample:
            return key
    raise SystemExit(f"could not detect id key from keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict[str, Any]], id_key: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            idx = int(row[id_key])
        except Exception:
            continue
        out[idx] = row
    return out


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
    if dataset == "svamp":
        return {int(s.idx): str(s.question) for s in load_svamp_split(split)}
    if dataset == "asdiv":
        return {int(s.idx): str(s.question) for s in load_asdiv_split(split)}
    if dataset == "multiarith":
        return {int(s.idx): str(s.question) for s in load_multiarith_split(split)}
    raise SystemExit(f"unsupported dataset: {dataset}")


def _schema_fields(exp: Experience) -> dict[str, Any]:
    schema = exp.schema if isinstance(exp.schema, dict) else {}
    return {
        "then": str(schema.get("then") or exp.text or "").strip(),
        "when": [str(x).strip() for x in list(schema.get("when") or []) if str(x).strip()],
        "when_not": [str(x).strip() for x in list(schema.get("when_not") or []) if str(x).strip()],
        "tags": [str(x).strip() for x in list(schema.get("tags") or exp.tags or []) if str(x).strip()],
    }


def _top_tokens(texts: list[str], *, k: int = 10) -> list[str]:
    ctr: Counter[str] = Counter()
    for text in texts:
        for tok in normalize_text(text).split():
            if len(tok) < 4:
                continue
            if tok.isdigit():
                continue
            ctr[tok] += 1
    return [tok for tok, _ in ctr.most_common(k)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["svamp", "asdiv", "multiarith"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--baseline_conf_json", type=str, action="append", required=True)
    parser.add_argument("--gate_json", type=str, action="append", required=True)
    parser.add_argument("--injected_field", type=str, default="schema_filtered_injected_idxs")
    parser.add_argument("--fallback_injected_field", type=str, default="injected_idxs")
    parser.add_argument("--min_expos", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--max_case_questions", type=int, default=3)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_csv", type=str, default=None)
    args = parser.parse_args()

    base_paths = [Path(p) for p in args.baseline_conf_json]
    gate_paths = [Path(p) for p in args.gate_json]
    if len(base_paths) != len(gate_paths):
        raise SystemExit("--baseline_conf_json and --gate_json must have the same count")

    exps = load_experiences(args.experiences_json)
    questions = _load_questions(args.dataset, args.split)

    stats: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "exposures": 0,
            "help": 0,
            "hurt": 0,
            "help_questions": [],
            "hurt_questions": [],
            "all_questions": [],
        }
    )

    for base_path, gate_path in zip(base_paths, gate_paths):
        base_rows = _load_rows(base_path)
        gate_rows = _load_rows(gate_path)
        id_key = _detect_id_key(gate_rows)
        base_by_idx = _align_by_id(base_rows, id_key)
        gate_by_idx = _align_by_id(gate_rows, id_key)

        for idx, gate_row in gate_by_idx.items():
            base_row = base_by_idx.get(idx)
            if base_row is None:
                continue
            injected = _to_int_list(gate_row.get(args.injected_field))
            if not injected:
                injected = _to_int_list(gate_row.get(args.fallback_injected_field))
            if not injected:
                continue

            q = questions.get(idx, "")
            base_ok = bool(base_row.get("ok"))
            final_ok = bool(gate_row.get("ok"))
            is_help = (not base_ok) and final_ok
            is_hurt = base_ok and (not final_ok)

            for exp_idx in injected:
                if exp_idx < 0 or exp_idx >= len(exps):
                    continue
                st = stats[exp_idx]
                st["exposures"] += 1
                if q:
                    st["all_questions"].append(q)
                if is_help:
                    st["help"] += 1
                    if q:
                        st["help_questions"].append(q)
                if is_hurt:
                    st["hurt"] += 1
                    if q:
                        st["hurt_questions"].append(q)

    candidates: list[dict[str, Any]] = []
    for exp_idx, st in stats.items():
        expos = int(st["exposures"])
        if expos < int(args.min_expos):
            continue
        exp = exps[exp_idx]
        schema = _schema_fields(exp)
        help_n = int(st["help"])
        hurt_n = int(st["hurt"])
        item = {
            "exp_idx": int(exp_idx),
            "exp_id": str((exp.meta or {}).get("id") or f"idx_{exp_idx}"),
            "text": exp.text,
            "schema_then": schema["then"],
            "schema_when": schema["when"],
            "schema_when_not": schema["when_not"],
            "schema_tags": schema["tags"],
            "exposures": expos,
            "help": help_n,
            "hurt": hurt_n,
            "help_minus_hurt": help_n - hurt_n,
            "hurt_minus_help": hurt_n - help_n,
            "help_rate": float(help_n / max(expos, 1)),
            "hurt_rate": float(hurt_n / max(expos, 1)),
            "sample_help_questions": list(st["help_questions"][: int(args.max_case_questions)]),
            "sample_hurt_questions": list(st["hurt_questions"][: int(args.max_case_questions)]),
            "top_help_question_tokens": _top_tokens(st["help_questions"]),
            "top_hurt_question_tokens": _top_tokens(st["hurt_questions"]),
            "suggested_counterfactual": (
                "repair_applicability" if hurt_n > help_n else "corrupt_applicability_probe"
            ),
        }
        candidates.append(item)

    candidates.sort(key=lambda x: (-int(x["hurt_minus_help"]), -int(x["exposures"]), str(x["exp_id"])))

    out = {
        "dataset": args.dataset,
        "split": args.split,
        "experiences_json": args.experiences_json,
        "gate_jsons": [str(p) for p in gate_paths],
        "baseline_conf_jsons": [str(p) for p in base_paths],
        "top_hurt_dominant_candidates": candidates[: int(args.top_k)],
        "top_help_dominant_candidates": sorted(
            candidates,
            key=lambda x: (-int(x["help_minus_hurt"]), -int(x["exposures"]), str(x["exp_id"])),
        )[: int(args.top_k)],
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = out["top_hurt_dominant_candidates"]
        fieldnames = [
            "exp_idx",
            "exp_id",
            "exposures",
            "help",
            "hurt",
            "help_minus_hurt",
            "hurt_minus_help",
            "help_rate",
            "hurt_rate",
            "schema_then",
            "schema_when",
            "schema_when_not",
            "top_hurt_question_tokens",
            "top_help_question_tokens",
            "suggested_counterfactual",
        ]
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                flat = dict(row)
                flat["schema_when"] = " | ".join(list(row["schema_when"]))
                flat["schema_when_not"] = " | ".join(list(row["schema_when_not"]))
                flat["top_hurt_question_tokens"] = " ".join(list(row["top_hurt_question_tokens"]))
                flat["top_help_question_tokens"] = " ".join(list(row["top_help_question_tokens"]))
                writer.writerow({k: flat.get(k) for k in fieldnames})

    print(json.dumps({"dataset": args.dataset, "n_candidates": len(candidates), "top_exp_id": (candidates[0]["exp_id"] if candidates else None)}))


if __name__ == "__main__":
    main()
