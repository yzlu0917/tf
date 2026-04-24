from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.experience import Experience, load_experiences, save_experiences
from research_tfgrpo.experience_ops import (
    apply_revision_ops,
    ensure_experience_ids,
    experience_id,
)
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.memory_spec import ExperienceSpec, load_experience_spec, spec_prompt_block
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config


@dataclass
class ExpStats:
    expos: int = 0
    help: int = 0
    hurt: int = 0
    help_cases: list[dict[str, Any]] | None = None
    hurt_cases: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.help_cases is None:
            self.help_cases = []
        if self.hurt_cases is None:
            self.hurt_cases = []


def _load_rows(path: Path) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise SystemExit(f"missing rows in {path}")
    out: list[dict[str, Any]] = []
    for r in rows:
        if isinstance(r, dict):
            out.append(dict(r))
    return out


def _detect_id_key(rows: list[dict[str, Any]]) -> str:
    if not rows:
        raise SystemExit("empty rows")
    sample = rows[0]
    for k in ("svamp_idx", "gsm8k_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "hellaswag_idx", "idx"):
        if k in sample:
            return k
    raise SystemExit(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict[str, Any]], id_key: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        try:
            idx = int(r[id_key])
        except Exception:
            continue
        out[idx] = dict(r)
    return out


def _format_arc_question(sample) -> str:
    lines = [str(sample.question).strip(), "", "Choices:"]
    for c in sample.choices:
        lines.append(f"{c.label}. {c.text}")
    return "\n".join(lines).strip()


def _load_questions(dataset: str, split: str, *, dataset_config: str) -> dict[int, str]:
    if dataset == "svamp":
        from research_tfgrpo.svamp import load_svamp_split

        return {s.idx: s.question for s in load_svamp_split(split)}
    if dataset == "gsm8k":
        from research_tfgrpo.gsm8k import load_gsm8k_split

        return {s.idx: s.question for s in load_gsm8k_split(split)}
    if dataset == "asdiv":
        from research_tfgrpo.asdiv import load_asdiv_split

        return {s.idx: s.question for s in load_asdiv_split(split)}
    if dataset == "multiarith":
        from research_tfgrpo.multiarith import load_multiarith_split

        return {s.idx: s.question for s in load_multiarith_split(split)}
    if dataset == "arc":
        from research_tfgrpo.arc import load_arc_split

        return {s.idx: _format_arc_question(s) for s in load_arc_split(split, config=dataset_config)}
    if dataset == "hellaswag":
        from research_tfgrpo.hellaswag import load_hellaswag_split

        return {s.idx: str(s.question).strip() for s in load_hellaswag_split(split)}
    raise SystemExit(f"unsupported dataset: {dataset}")


def _truncate(s: str, *, max_chars: int) -> str:
    t = str(s or "").strip().replace("\n", " ")
    if len(t) <= max_chars:
        return t
    return t[: max(0, int(max_chars) - 3)] + "..."


def _schema_fields(exp: Experience) -> tuple[list[str], list[str], list[str], str]:
    schema = exp.schema if isinstance(exp.schema, dict) else {}
    then = str(schema.get("then") or exp.text or "").strip()

    def _as_list(x: Any) -> list[str]:
        if not isinstance(x, list):
            return []
        out: list[str] = []
        for it in x:
            s = str(it).strip()
            if s:
                out.append(s)
        return out

    when = _as_list(schema.get("when"))
    when_not = _as_list(schema.get("when_not"))
    tags = _as_list(schema.get("tags"))
    return when, when_not, tags, then


def _format_exp_line(eid: str, exp: Experience, st: ExpStats) -> str:
    when, when_not, tags, then = _schema_fields(exp)
    parts: list[str] = [f"DO {then}"]
    if when:
        parts.append("WHEN " + "; ".join(when[:3]))
    if when_not:
        parts.append("NOT " + "; ".join(when_not[:2]))
    if tags:
        parts.append("TAGS " + ", ".join(tags[:6]))
    return f"- {eid} (expos={st.expos}, help={st.help}, hurt={st.hurt}, hm={st.help-st.hurt}): " + " | ".join(parts)


def _build_prompt(
    *,
    domain: str,
    global_summary: dict[str, Any],
    toxic_block: str,
    helpful_block: str,
    cases_block: str,
    max_ops: int,
    max_words: int,
    spec: ExperienceSpec,
) -> str:
    rules = spec_prompt_block(spec.with_overrides(max_words=int(max_words)))
    return (
        f"You are refining a structured experience library for {domain}.\n\n"
        "The experiences are used in a training-free pipeline: a baseline-confidence gate triggers a second pass where top-k "
        "retrieved experiences are injected into the system prompt.\n"
        "Goal: maximize HELP - HURT (helpful fixes minus harmful regressions) while keeping rules generalizable.\n\n"
        "Important: Attribution is approximate. Each injected answer used a SET of multiple experiences; we count an experience as\n"
        "HURT if it appears in an injected set on an example where baseline was correct but injected became wrong; HELP if baseline was wrong but injected became correct.\n\n"
        f"Global summary (JSON):\n{json.dumps(global_summary, ensure_ascii=False)}\n\n"
        "Candidate TOXIC experiences (with current schema and stats):\n"
        f"{toxic_block}\n\n"
        "Candidate HELPFUL experiences (to preserve/avoid over-pruning):\n"
        f"{helpful_block}\n\n"
        "Representative evidence cases:\n"
        f"{cases_block}\n\n"
        "Task: output a JSON list (NO Markdown) of at most "
        f"{int(max_ops)} revision operations. Each op must be one of:\n"
        '- add: {"option":"add","experience":...,"when":[...],"when_not":[...],"tags":[...]}\n'
        '- modify: {"option":"modify","modified_from":"E31","experience":...,"when":[...],"when_not":[...],"tags":[...]}\n'
        '- delete: {"option":"delete","delete_id":"E31"}\n'
        '- merge: {"option":"merge","merged_from":["E14","E73"],"experience":...,"when":[...],"when_not":[...],"tags":[...]}\n\n'
        "Constraints:\n"
        '- "experience" must satisfy:\n'
        f"{rules}\n"
        '- IMPORTANT: do NOT put applicability conditions inside "experience" (avoid phrases like "only when", "if", "when", "unless").\n'
        '- Put applicability ONLY in "when"/"when_not". Keep "experience" as the DO/action.\n'
        '- "when": 1-3 short applicability cues. "when_not": 0-2 short non-applicability cues. "tags": 0-5 short tags.\n'
        "- Prefer tightening WHEN/NOT to reduce misapplication rather than deleting, unless the rule is wrong or too specific.\n"
        "- If an experience has repeated HURT and near-zero HELP, prefer DELETE rather than rewriting into a longer sentence.\n"
        "- Avoid editing experiences outside the TOXIC candidate list unless you are merging near-duplicates.\n"
        "- Prefer merging near-duplicates.\n\n"
        "Return ONLY the JSON list.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="svamp", choices=["svamp", "gsm8k", "asdiv", "multiarith", "arc", "hellaswag"])
    parser.add_argument("--dataset_config", type=str, default="ARC-Challenge")
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation", "test"])
    parser.add_argument("--domain", type=str, default="math word problems")

    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument(
        "--baseline_conf_json",
        type=str,
        action="append",
        required=True,
        help="Repeatable. Must be paired with --conf_gate_json in the same order.",
    )
    parser.add_argument(
        "--conf_gate_json",
        type=str,
        action="append",
        required=True,
        help="Repeatable. Must be paired with --baseline_conf_json in the same order.",
    )
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_report_json", type=str, default=None)

    parser.add_argument("--min_expos", type=int, default=10)
    parser.add_argument("--min_hurt", type=int, default=1)
    parser.add_argument("--min_hurt_minus_help", type=int, default=1)
    parser.add_argument("--top_toxic", type=int, default=8)
    parser.add_argument("--top_helpful", type=int, default=6)
    parser.add_argument("--max_cases_per_exp", type=int, default=3)
    parser.add_argument("--max_question_chars", type=int, default=220)

    parser.add_argument("--max_ops", type=int, default=12)
    parser.add_argument("--max_words", type=int, default=32)
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")

    parser.add_argument(
        "--restrict_ops_to_selected",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If set, only allow modify/delete/merge targeting the selected toxic IDs (safer; avoids accidental edits).",
    )
    parser.add_argument(
        "--allow_add",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, allow 'add' ops from the curator (default: off to reduce risk of untested new rules).",
    )

    parser.add_argument("--curator_profile", type=str, required=True)
    parser.add_argument("--curator_config", type=str, default="config.yaml")
    parser.add_argument("--curator_temperature", type=float, default=0.0)
    parser.add_argument("--curator_top_p", type=float, default=1.0)
    parser.add_argument("--curator_max_tokens", type=int, default=2000)
    args = parser.parse_args()

    exp_path = Path(args.experiences_json)
    base_paths = [Path(p) for p in (args.baseline_conf_json or [])]
    gate_paths = [Path(p) for p in (args.conf_gate_json or [])]
    if len(base_paths) != len(gate_paths):
        raise SystemExit("--baseline_conf_json and --conf_gate_json must have the same count")
    if not base_paths:
        raise SystemExit("at least one --baseline_conf_json/--conf_gate_json pair is required")

    spec = load_experience_spec(str(args.experience_spec_config), str(args.experience_spec))

    experiences = ensure_experience_ids(load_experiences(exp_path))
    idx2id: list[str] = []
    id2exp: dict[str, Experience] = {}
    for e in experiences:
        eid = experience_id(e) or "E?"
        idx2id.append(eid)
        if eid not in id2exp:
            id2exp[eid] = e

    questions = _load_questions(str(args.dataset), str(args.split), dataset_config=str(args.dataset_config))

    # Accumulate stats across multiple evidence runs.
    total_examples = 0
    injected_examples = 0
    help_examples = 0
    hurt_examples = 0
    baseline_ok_total = 0
    gate_ok_total = 0
    stats: dict[str, ExpStats] = {}
    run_summaries: list[dict[str, Any]] = []

    # Detect id key once (must match across all runs).
    first_base_rows = _load_rows(base_paths[0])
    if not first_base_rows:
        raise SystemExit(f"empty baseline rows: {base_paths[0]}")
    id_key = _detect_id_key(first_base_rows)

    for base_path, gate_path in zip(base_paths, gate_paths, strict=True):
        base_rows = _load_rows(base_path)
        gate_rows = _load_rows(gate_path)
        if not base_rows or not gate_rows:
            raise SystemExit(f"empty baseline or conf-gate rows: {base_path} {gate_path}")
        if _detect_id_key(base_rows) != id_key or _detect_id_key(gate_rows) != id_key:
            raise SystemExit(f"id key mismatch across runs (expected {id_key}) for {base_path} {gate_path}")

        base_by_id = _align_by_id(base_rows, id_key)
        gate_by_id = _align_by_id(gate_rows, id_key)
        ids = sorted(set(base_by_id) & set(gate_by_id))
        if not ids:
            raise SystemExit(f"no overlapping ids between {base_path} and {gate_path}")

        run_injected = 0
        run_help = 0
        run_hurt = 0
        run_base_ok = 0
        run_gate_ok = 0

        for idx in ids:
            base = base_by_id[idx]
            gate = gate_by_id[idx]
            base_ok_i = bool(base.get("ok"))
            gate_ok_i = bool(gate.get("ok"))

            total_examples += 1
            baseline_ok_total += int(base_ok_i)
            gate_ok_total += int(gate_ok_i)
            run_base_ok += int(base_ok_i)
            run_gate_ok += int(gate_ok_i)

            injected_idxs = gate.get("injected_idxs")
            if not gate.get("injected") or not isinstance(injected_idxs, list) or not injected_idxs:
                continue

            injected_examples += 1
            run_injected += 1
            is_help = (not base_ok_i) and gate_ok_i
            is_hurt = base_ok_i and (not gate_ok_i)
            help_examples += int(is_help)
            hurt_examples += int(is_hurt)
            run_help += int(is_help)
            run_hurt += int(is_hurt)

            q = questions.get(int(idx), "")
            injected_ids: list[str] = []
            for di in injected_idxs:
                try:
                    injected_ids.append(idx2id[int(di)])
                except Exception:
                    continue

            case = {
                "run": {"baseline_conf_json": str(base_path), "conf_gate_json": str(gate_path)},
                id_key: int(idx),
                "q": _truncate(q, max_chars=int(args.max_question_chars)),
                "gt": base.get("gt", gate.get("gt")),
                "baseline_pred": base.get("pred"),
                "baseline_ok": base_ok_i,
                "injected_pred": gate.get("pred"),
                "injected_ok": gate_ok_i,
                "injected_set": injected_ids,
            }

            for eid in injected_ids:
                st = stats.get(eid)
                if st is None:
                    st = ExpStats()
                    stats[eid] = st
                st.expos += 1
                st.help += int(is_help)
                st.hurt += int(is_hurt)
                if is_help and len(st.help_cases or []) < int(args.max_cases_per_exp):
                    (st.help_cases or []).append(case)
                if is_hurt and len(st.hurt_cases or []) < int(args.max_cases_per_exp):
                    (st.hurt_cases or []).append(case)

        run_summaries.append(
            {
                "baseline_conf_json": str(base_path),
                "conf_gate_json": str(gate_path),
                "n_examples": int(len(ids)),
                "baseline_acc": float(run_base_ok / max(len(ids), 1)),
                "gate_acc": float(run_gate_ok / max(len(ids), 1)),
                "injected_examples": int(run_injected),
                "inject_frac": float(run_injected / max(len(ids), 1)),
                "help_examples": int(run_help),
                "hurt_examples": int(run_hurt),
                "help_minus_hurt": int(run_help - run_hurt),
            }
        )

    global_summary = {
        "dataset": str(args.dataset),
        "split": str(args.split),
        "domain": str(args.domain),
        "n_examples": int(total_examples),
        "baseline_acc": float(baseline_ok_total / max(total_examples, 1)),
        "gate_acc": float(gate_ok_total / max(total_examples, 1)),
        "delta_acc": float((gate_ok_total - baseline_ok_total) / max(total_examples, 1)),
        "injected_examples": int(injected_examples),
        "inject_frac": float(injected_examples / max(total_examples, 1)),
        "help_examples": int(help_examples),
        "hurt_examples": int(hurt_examples),
        "help_minus_hurt": int(help_examples - hurt_examples),
        "runs": run_summaries,
        "experiences_json": str(exp_path),
    }

    def _sorted_toxic() -> list[str]:
        cands: list[tuple[int, int, int, str]] = []
        for eid, st in stats.items():
            hm = int(st.hurt) - int(st.help)
            if st.expos < int(args.min_expos):
                continue
            if st.hurt < int(args.min_hurt):
                continue
            if hm < int(args.min_hurt_minus_help):
                continue
            cands.append((hm, int(st.hurt), int(st.expos), eid))
        cands.sort(reverse=True)
        return [eid for _, _, _, eid in cands[: int(args.top_toxic)]]

    def _sorted_helpful() -> list[str]:
        cands: list[tuple[int, int, int, str]] = []
        for eid, st in stats.items():
            hm = int(st.help) - int(st.hurt)
            if st.expos < int(args.min_expos):
                continue
            if hm <= 0:
                continue
            cands.append((hm, int(st.help), int(st.expos), eid))
        cands.sort(reverse=True)
        return [eid for _, _, _, eid in cands[: int(args.top_helpful)]]

    toxic_ids = _sorted_toxic()
    helpful_ids = _sorted_helpful()

    if not toxic_ids:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_experiences(out_path, experiences)

        report = {
            "warning": "no_toxic_candidates",
            "message": (
                "no toxic candidates found under the current thresholds; "
                "try lowering --min_expos/--min_hurt_minus_help or using a higher injection rate run"
            ),
            "in_experiences_json": str(exp_path),
            "out_experiences_json": str(out_path),
            "global_summary": global_summary,
            "thresholds": {
                "min_expos": int(args.min_expos),
                "min_hurt": int(args.min_hurt),
                "min_hurt_minus_help": int(args.min_hurt_minus_help),
            },
            "selected": {"toxic_ids": [], "helpful_ids": helpful_ids},
            "apply_stats": {"add": 0, "modify": 0, "delete": 0, "merge": 0, "drop_invalid": 0, "unknown": 0, "miss": 0},
            "ops": [],
        }
        if args.out_report_json:
            rep_path = Path(args.out_report_json)
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return

    toxic_lines: list[str] = []
    for eid in toxic_ids:
        exp = id2exp.get(eid)
        st = stats.get(eid, ExpStats())
        if exp is None:
            continue
        toxic_lines.append(_format_exp_line(eid, exp, st))
    toxic_block = "\n".join(toxic_lines).strip()

    helpful_lines: list[str] = []
    for eid in helpful_ids:
        exp = id2exp.get(eid)
        st = stats.get(eid, ExpStats())
        if exp is None:
            continue
        helpful_lines.append(_format_exp_line(eid, exp, st))
    helpful_block = "\n".join(helpful_lines).strip() if helpful_lines else "(none)"

    case_lines: list[str] = []
    for eid in toxic_ids:
        st = stats.get(eid)
        if st is None:
            continue
        case_lines.append(f"## {eid} hurt_cases={len(st.hurt_cases or [])} help_cases={len(st.help_cases or [])}")
        for c in (st.hurt_cases or [])[: int(args.max_cases_per_exp)]:
            case_lines.append(json.dumps({"hurt_case": c}, ensure_ascii=False))
        for c in (st.help_cases or [])[: int(args.max_cases_per_exp)]:
            case_lines.append(json.dumps({"help_case": c}, ensure_ascii=False))
    cases_block = "\n".join(case_lines).strip() if case_lines else "(none)"

    prompt = _build_prompt(
        domain=str(args.domain),
        global_summary=global_summary,
        toxic_block=toxic_block,
        helpful_block=helpful_block,
        cases_block=cases_block,
        max_ops=int(args.max_ops),
        max_words=int(args.max_words),
        spec=spec,
    )

    curator_cfg = load_remote_llm_config(args.curator_config, profile=str(args.curator_profile))
    curator = RemoteChatLLM(curator_cfg)
    messages = [
        {"role": "system", "content": "You output strict JSON only."},
        {"role": "user", "content": prompt},
    ]
    resp = curator.chat(
        messages=messages,
        max_tokens=int(args.curator_max_tokens),
        temperature=float(args.curator_temperature),
        top_p=float(args.curator_top_p),
    )
    parsed = extract_json_from_text(resp)
    ops = parsed if isinstance(parsed, list) else []
    ops = [o for o in ops if isinstance(o, dict)]
    if not ops:
        debug = {
            "error": "curator_produced_no_valid_ops",
            "selected": {"toxic_ids": toxic_ids, "helpful_ids": helpful_ids},
            "global_summary": global_summary,
            "resp_preview": resp[:800],
        }
        if args.out_report_json:
            rep_path = Path(args.out_report_json)
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(debug, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("curator produced no valid ops (see --out_report_json for resp_preview)")

    if bool(args.restrict_ops_to_selected):
        allowed = set(toxic_ids)
        filtered: list[dict[str, Any]] = []
        dropped = 0
        for op in ops:
            opt = str(op.get("option") or "").strip().lower()
            if opt == "add":
                if bool(args.allow_add):
                    filtered.append(op)
                else:
                    dropped += 1
                continue
            if opt == "modify":
                tid = str(op.get("modified_from") or op.get("id") or op.get("target_id") or "").strip()
                if tid and tid in allowed:
                    filtered.append(op)
                else:
                    dropped += 1
                continue
            if opt == "delete":
                tid = str(op.get("delete_id") or op.get("id") or op.get("target_id") or "").strip()
                if tid and tid in allowed:
                    filtered.append(op)
                else:
                    dropped += 1
                continue
            if opt == "merge":
                merged_from = op.get("merged_from")
                if isinstance(merged_from, list) and merged_from and all(str(x).strip() in allowed for x in merged_from):
                    filtered.append(op)
                else:
                    dropped += 1
                continue
            # Unknown option: drop.
            dropped += 1
        if not filtered:
            raise SystemExit(f"all ops were filtered out by --restrict_ops_to_selected (dropped={dropped})")
        ops = filtered

    refined, apply_stats = apply_revision_ops(
        experiences,
        ops,  # type: ignore[arg-type]
        source={
            "mode": "evidence_refine_v1",
            "dataset": str(args.dataset),
            "split": str(args.split),
            "evidence_runs": [
                {"baseline_conf_json": str(b), "conf_gate_json": str(g)}
                for b, g in zip(base_paths, gate_paths, strict=True)
            ],
        },
        max_words=int(args.max_words),
        eqg=None,
        spec=spec,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_experiences(out_path, refined)

    report = {
        "in_experiences_json": str(exp_path),
        "out_experiences_json": str(out_path),
        "global_summary": global_summary,
        "thresholds": {
            "min_expos": int(args.min_expos),
            "min_hurt": int(args.min_hurt),
            "min_hurt_minus_help": int(args.min_hurt_minus_help),
        },
        "selected": {"toxic_ids": toxic_ids, "helpful_ids": helpful_ids},
        "apply_stats": apply_stats,
        "ops": ops,
        "curator_profile": str(args.curator_profile),
    }
    if args.out_report_json:
        rep_path = Path(args.out_report_json)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({**report, "prompt_chars": len(prompt), "resp_chars": len(resp)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
