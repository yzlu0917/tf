from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from research_tfgrpo.aime import extract_last_int, load_aime24_split
from research_tfgrpo.experience import (
    Experience,
    canonicalize_experience_text,
    experience_index_text,
    experience_tags,
    load_experiences,
)
from research_tfgrpo.json_utils import extract_json_from_text
from research_tfgrpo.remote_llm import RemoteChatLLM, load_remote_llm_config
from research_tfgrpo.retrieval import BM25Index
from research_tfgrpo.schema_applicability import allow_experience_for_query, prepare_query
from research_tfgrpo.tags import allow_doc_for_query, extract_tags

_INT_RE = re.compile(r"[-+]?\d+")


def _parse_int(text: str) -> int | None:
    vals = _INT_RE.findall(str(text or ""))
    if not vals:
        return None
    try:
        return int(vals[-1])
    except Exception:
        return None


def _safe_eval_expr(expr: str) -> float | None:
    src = str(expr or "").strip()
    if not src or len(src) > 200:
        return None
    try:
        node = ast.parse(src, mode="eval")
    except Exception:
        return None
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Constant,
    )
    for sub in ast.walk(node):
        if not isinstance(sub, allowed_nodes):
            return None
        if isinstance(sub, ast.Constant) and not isinstance(sub.value, (int, float)):
            return None
    try:
        out = eval(compile(node, "<calc>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None
    if not isinstance(out, (int, float)):
        return None
    if not np.isfinite(float(out)):
        return None
    return float(out)


def _format_calc_result(v: float | None) -> str:
    if v is None:
        return "ERROR: invalid calculator expression."
    if abs(v - round(v)) <= 1e-9:
        return f"result={int(round(v))}"
    return f"result={v:.6f}"


def _build_messages(*, question: str, history: list[dict[str, str]], memory_block: str = "") -> list[dict[str, str]]:
    mem_txt = ""
    if memory_block.strip():
        mem_txt = (
            "\nHelpful experiences are available below. Use them only if they fit the problem.\n"
            f"{memory_block}\n"
        )
    system = (
        "You are a tool-using olympiad math agent.\n"
        "Return exactly ONE JSON object and nothing else.\n"
        "Allowed actions:\n"
        '1) {"action":"calculator","expr":"<arithmetic expression>"}\n'
        '2) {"action":"answer","answer":"<final integer>"}\n'
        "Rules:\n"
        "- Prefer calculator when arithmetic is uncertain.\n"
        "- Use calculator only for arithmetic expressions, not symbolic algebra.\n"
        "- For action=answer, output a single integer answer.\n"
        + mem_txt
    )
    history_lines = ["History: none"] if not history else ["History:"]
    for i, step in enumerate(history, start=1):
        action = str(step.get("action") or "")
        expr = str(step.get("expr") or "")
        obs = str(step.get("observation") or "")
        if expr:
            history_lines.append(f"{i}. action={action} expr={expr} observation={obs}")
        else:
            history_lines.append(f"{i}. action={action} observation={obs}")
    user = f"Question: {question}\n" + "\n".join(history_lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_action(raw_text: str) -> dict[str, Any]:
    obj = extract_json_from_text(raw_text)
    if isinstance(obj, dict):
        action = str(obj.get("action", "")).strip().lower()
        expr = str(obj.get("expr", "")).strip() if obj.get("expr") is not None else ""
        answer_text = str(obj.get("answer", obj.get("final_answer", obj.get("result", ""))) or "").strip()
        answer_int = _parse_int(answer_text)
        if action in {"finish", "final"}:
            action = "answer"
        if action not in {"calculator", "answer"}:
            if answer_int is not None:
                action = "answer"
            elif expr:
                action = "calculator"
        return {
            "action": action or "invalid",
            "expr": expr,
            "answer_int": answer_int,
            "parsed_ok": action in {"calculator", "answer"},
        }
    ans = _parse_int(raw_text)
    if ans is not None:
        return {"action": "answer", "expr": "", "answer_int": ans, "parsed_ok": False}
    return {"action": "invalid", "expr": "", "answer_int": None, "parsed_ok": False}


def _dedup_experiences(experiences: list[Experience]) -> list[Experience]:
    seen: set[str] = set()
    out: list[Experience] = []
    for exp in experiences:
        key = canonicalize_experience_text(exp.text)
        if key in seen:
            continue
        seen.add(key)
        out.append(exp)
    return out


def _format_memory_block(exps: list[Experience]) -> str:
    return "\n".join(f"- [{i}] {e.text}" for i, e in enumerate(exps))


def _run_episode(
    llm: RemoteChatLLM,
    *,
    question: str,
    memory_block: str,
    max_steps: int,
    max_tokens: int,
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    final_answer: int | None = None
    raw_steps: list[dict[str, Any]] = []
    for step_idx in range(int(max_steps)):
        messages = _build_messages(question=question, history=history, memory_block=memory_block)
        text = llm.chat(messages=messages, max_tokens=int(max_tokens), temperature=0.0, top_p=1.0)
        parsed = _parse_action(text)
        action = str(parsed.get("action") or "invalid")
        expr = str(parsed.get("expr") or "")
        ans = parsed.get("answer_int")
        raw_steps.append(
            {
                "step_idx": int(step_idx),
                "raw_text": text,
                "action": action,
                "expr": expr,
                "answer_int": ans,
                "parsed_ok": bool(parsed.get("parsed_ok")),
            }
        )
        if action == "calculator":
            calc = _safe_eval_expr(expr)
            obs = _format_calc_result(calc)
            history.append({"action": "calculator", "expr": expr, "observation": obs})
            continue
        if action == "answer" and isinstance(ans, int):
            final_answer = int(ans)
            history.append({"action": "answer", "expr": "", "observation": f"answer={final_answer}"})
            break
        history.append({"action": "invalid", "expr": expr, "observation": "ERROR: invalid action/answer."})
    return {"pred": final_answer, "history": history, "steps": raw_steps}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config.yaml")
    parser.add_argument("--profile", type=str, default="deepseek-v3.1")
    parser.add_argument("--split", type=str, default="test", choices=["test"])
    parser.add_argument("--eval_size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=6)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--experiences_json", type=str, default=None)
    parser.add_argument("--experience_limit", type=int, default=None)
    parser.add_argument("--retrieval_top_k", type=int, default=0)
    parser.add_argument("--schema_filter_mode", type=str, default="off", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--retrieval_dedup", action="store_true")
    parser.add_argument("--disable_tag_filter", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_aime24_split(args.split)
    rng.shuffle(rows)
    rows = rows[: args.eval_size]

    experiences: list[Experience] = []
    bm25 = None
    if args.experiences_json:
        experiences = load_experiences(args.experiences_json)
        if args.experience_limit is not None:
            experiences = experiences[: args.experience_limit]
        if args.retrieval_dedup:
            experiences = _dedup_experiences(experiences)
        if experiences:
            bm25 = BM25Index.from_texts([experience_index_text(e) for e in experiences])

    llm = RemoteChatLLM(load_remote_llm_config(args.config_path, args.profile))

    out_rows = []
    correct = 0
    for row in rows:
        selected: list[Experience] = []
        injected_idxs: list[int] = []
        if experiences and args.retrieval_top_k > 0 and bm25 is not None:
            scores = bm25.score(row.question)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: max(args.retrieval_top_k * 4, args.retrieval_top_k)]
            query_norm, query_tokens = prepare_query(row.question)
            query_tags = extract_tags(row.question)
            for idx in ranked:
                exp = experiences[idx]
                if (
                    not args.disable_tag_filter
                    and query_tags
                    and not allow_doc_for_query(doc_tags=experience_tags(exp), query_tags=query_tags)
                ):
                    continue
                if args.schema_filter_mode != "off" and not allow_experience_for_query(
                    exp,
                    query_norm=query_norm,
                    query_tokens=query_tokens,
                    mode=args.schema_filter_mode,
                    min_token_len=args.schema_filter_min_token_len,
                ):
                    continue
                injected_idxs.append(int(idx))
                selected.append(exp)
                if len(selected) >= args.retrieval_top_k:
                    break

        ep = _run_episode(
            llm,
            question=row.question,
            memory_block=_format_memory_block(selected),
            max_steps=args.max_steps,
            max_tokens=args.max_new_tokens,
        )
        pred = ep["pred"]
        ok = bool(pred is not None and int(pred) == int(row.answer_int))
        correct += int(ok)
        out_rows.append(
            {
                "aime_idx": row.idx,
                "question": row.question,
                "gold": row.answer_int,
                "pred": pred,
                "correct": ok,
                "injected_idxs": injected_idxs,
                "num_injected": len(injected_idxs),
                "history": ep["history"],
                "steps": ep["steps"],
            }
        )

    result = {
        "benchmark": "aime24",
        "eval_size": len(rows),
        "seed": args.seed,
        "profile": args.profile,
        "experiences_json": args.experiences_json,
        "retrieval_top_k": args.retrieval_top_k,
        "schema_filter_mode": args.schema_filter_mode,
        "max_steps": args.max_steps,
        "accuracy": (correct / len(rows)) if rows else 0.0,
        "correct": correct,
        "rows": out_rows,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "accuracy": result["accuracy"], "correct": correct, "n": len(rows)}))


if __name__ == "__main__":
    main()
