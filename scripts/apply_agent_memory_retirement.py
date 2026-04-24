from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, load_experiences, save_experiences


def _parse_bank_ref(ref: str) -> tuple[str, int] | None:
    s = str(ref).strip()
    if "#" not in s:
        return None
    bank, idx_str = s.split("#", 1)
    bank = str(bank).strip().lower()
    try:
        idx = int(idx_str)
    except Exception:
        return None
    return bank, idx


def _resolve_retire_index(ref: str, *, bank_name: str, exps: list[Experience], id_to_idx: dict[str, int]) -> int | None:
    s = str(ref).strip()
    if not s:
        return None
    parsed = _parse_bank_ref(s)
    if parsed is not None:
        bank, idx = parsed
        if bank != bank_name:
            return None
        if 0 <= idx < len(exps):
            return int(idx)
        return None
    idx = id_to_idx.get(s)
    if idx is None:
        return None
    if 0 <= int(idx) < len(exps):
        return int(idx)
    return None


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _to_tokens(v: object) -> list[str]:
    out: list[str] = []
    if v is None:
        return out
    if isinstance(v, str):
        out.extend(_TOKEN_RE.findall(v.lower()))
        return out
    if isinstance(v, (list, tuple)):
        for x in v:
            out.extend(_to_tokens(x))
        return out
    if isinstance(v, dict):
        for x in v.values():
            out.extend(_to_tokens(x))
        return out
    return _to_tokens(str(v))


def _exp_token_set(exp: Experience) -> set[str]:
    toks: list[str] = []
    toks.extend(_to_tokens(exp.text))
    toks.extend(_to_tokens(exp.tags))
    toks.extend(_to_tokens(exp.triggers))
    schema = dict(exp.schema or {})
    for k in ("when", "when_not", "then", "tags"):
        toks.extend(_to_tokens(schema.get(k)))
    meta = dict(exp.meta or {})
    for k in ("skill", "action_tag", "slot_hints"):
        toks.extend(_to_tokens(meta.get(k)))
    return {t for t in toks if t}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter <= 0:
        return 0.0
    union = len(a | b)
    if union <= 0:
        return 0.0
    return float(inter / union)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank_name", type=str, required=True, choices=["rule", "exemplar", "error"])
    parser.add_argument("--memory_json", type=str, required=True)
    parser.add_argument("--evidence_csv", type=str, required=True)
    parser.add_argument("--min_used", type=int, default=1)
    parser.add_argument("--min_hurt", type=int, default=1)
    parser.add_argument("--min_hurt_minus_help", type=int, default=1)
    parser.add_argument(
        "--expand_neighbor_topk",
        type=int,
        default=0,
        help="Optional lexical-neighbor retirement expansion per directly-retired item (0 disables).",
    )
    parser.add_argument(
        "--expand_min_jaccard",
        type=float,
        default=0.35,
        help="Minimum lexical Jaccard to consider a neighbor during expansion.",
    )
    parser.add_argument(
        "--expand_require_same_meta_skill",
        action="store_true",
        help="Require expanded neighbors to share meta.skill with the direct-retired experience.",
    )
    parser.add_argument(
        "--expand_skip_helpful",
        action="store_true",
        help="Skip expanded neighbors that have help>0 in evidence CSV.",
    )
    parser.add_argument(
        "--expand_max_total",
        type=int,
        default=0,
        help="Optional cap on total expanded retirements across all seeds (0 means uncapped).",
    )
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--report_json", type=str, required=True)
    args = parser.parse_args()

    bank_name = str(args.bank_name).strip().lower()
    exps = load_experiences(args.memory_json)
    id_to_idx: dict[str, int] = {}
    for i, exp in enumerate(exps):
        meta = dict(exp.meta or {})
        exp_id = str(meta.get("id") or "").strip()
        if exp_id:
            id_to_idx[exp_id] = int(i)

    retire_idxs: set[int] = set()
    evidence_rows: list[dict[str, str]] = []
    with Path(args.evidence_csv).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            evidence_rows.append(row)

    stats_by_ref: dict[str, dict[str, int]] = {}
    for row in evidence_rows:
        ref = str(row.get("memory_ref") or "").strip()
        used = int(float(row.get("used") or 0))
        help_n = int(float(row.get("help") or 0))
        hurt = int(float(row.get("hurt") or 0))
        hmh = int(float(row.get("hurt_minus_help") or 0))
        stats_by_ref[ref] = {
            "used": int(used),
            "help": int(help_n),
            "hurt": int(hurt),
            "hurt_minus_help": int(hmh),
        }
        idx = _resolve_retire_index(ref, bank_name=bank_name, exps=exps, id_to_idx=id_to_idx)
        if idx is None:
            continue
        if used < int(args.min_used):
            continue
        if hurt < int(args.min_hurt):
            continue
        if hmh < int(args.min_hurt_minus_help):
            continue
        retire_idxs.add(int(idx))

    direct_retire_idxs = set(retire_idxs)
    expanded_retire_idxs: set[int] = set()
    expand_topk = max(0, int(args.expand_neighbor_topk))
    if expand_topk > 0 and direct_retire_idxs:
        token_sets = [_exp_token_set(exp) for exp in exps]
        max_total = max(0, int(args.expand_max_total))
        expanded_count = 0
        for src_idx in sorted(direct_retire_idxs):
            src_exp = exps[src_idx]
            src_meta = dict(src_exp.meta or {})
            src_skill = str(src_meta.get("skill") or "").strip().lower()
            src_tokens = token_sets[src_idx]
            candidates: list[tuple[float, int]] = []
            for cand_idx, cand_exp in enumerate(exps):
                if cand_idx == src_idx:
                    continue
                if cand_idx in retire_idxs:
                    continue
                cand_meta = dict(cand_exp.meta or {})
                if bool(cand_meta.get("disabled")):
                    continue
                if bool(args.expand_require_same_meta_skill):
                    cand_skill = str(cand_meta.get("skill") or "").strip().lower()
                    if src_skill and cand_skill and (cand_skill != src_skill):
                        continue
                cand_ref = f"{bank_name}#{cand_idx}"
                if bool(args.expand_skip_helpful):
                    st = stats_by_ref.get(cand_ref)
                    if st is not None and int(st.get("help", 0)) > 0:
                        continue
                sim = _jaccard(src_tokens, token_sets[cand_idx])
                if sim < float(args.expand_min_jaccard):
                    continue
                candidates.append((float(sim), int(cand_idx)))
            candidates.sort(key=lambda x: (-x[0], x[1]))
            for _, cand_idx in candidates[:expand_topk]:
                if cand_idx in retire_idxs:
                    continue
                retire_idxs.add(int(cand_idx))
                expanded_retire_idxs.add(int(cand_idx))
                expanded_count += 1
                if max_total > 0 and expanded_count >= max_total:
                    break
            if max_total > 0 and expanded_count >= max_total:
                break

    retired_refs: list[str] = []
    retired_refs_direct: list[str] = []
    retired_refs_expanded: list[str] = []
    for idx in sorted(retire_idxs):
        exp = exps[idx]
        meta = dict(exp.meta or {})
        meta["disabled"] = True
        meta["retired_by"] = "agent_evidence"
        meta["retired_reason"] = "hurt_dominates_help"
        meta["retired_bank_ref"] = f"{bank_name}#{idx}"
        if idx in expanded_retire_idxs:
            meta["retired_mode"] = "expanded_neighbor"
        else:
            meta["retired_mode"] = "direct_evidence"
        exps[idx] = exp.__class__(
            text=exp.text,
            source=exp.source,
            kind=exp.kind,
            schema=exp.schema,
            tags=exp.tags,
            triggers=exp.triggers,
            meta=meta,
        )
        retired_refs.append(f"{bank_name}#{idx}")
        if idx in expanded_retire_idxs:
            retired_refs_expanded.append(f"{bank_name}#{idx}")
        else:
            retired_refs_direct.append(f"{bank_name}#{idx}")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_json, exps)

    report = {
        "bank_name": bank_name,
        "memory_json": str(args.memory_json),
        "evidence_csv": str(args.evidence_csv),
        "min_used": int(args.min_used),
        "min_hurt": int(args.min_hurt),
        "min_hurt_minus_help": int(args.min_hurt_minus_help),
        "expand_neighbor_topk": int(args.expand_neighbor_topk),
        "expand_min_jaccard": float(args.expand_min_jaccard),
        "expand_require_same_meta_skill": bool(args.expand_require_same_meta_skill),
        "expand_skip_helpful": bool(args.expand_skip_helpful),
        "expand_max_total": int(args.expand_max_total),
        "n_experiences": int(len(exps)),
        "n_retired": int(len(retired_refs)),
        "n_retired_direct": int(len(retired_refs_direct)),
        "n_retired_expanded": int(len(retired_refs_expanded)),
        "retired_refs": retired_refs,
        "retired_refs_direct": retired_refs_direct,
        "retired_refs_expanded": retired_refs_expanded,
    }
    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
