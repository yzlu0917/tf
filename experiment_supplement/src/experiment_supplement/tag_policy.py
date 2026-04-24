from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

from .experience import Experience, experience_index_text, format_schema_v1
from .retrieval import BM25Index
from .schema_applicability import allow_experience_for_query, prepare_query


@dataclasses.dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    type: str
    content: str
    applicability_cues: list[str]
    stats: dict[str, Any]
    source_path: str


@dataclasses.dataclass(frozen=True)
class MemoryIndex:
    records: list[MemoryRecord]
    experiences: list[Experience]
    refs: list[str]
    index: BM25Index


@dataclasses.dataclass(frozen=True)
class RetrievalHit:
    memory_id: str
    score_rank: int
    record: MemoryRecord
    experience: Experience


def load_memory_records(paths: list[str | Path]) -> list[MemoryRecord]:
    rows: list[MemoryRecord] = []
    for path_like in paths:
        path = Path(path_like)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        raw_items: list[Any]
        if path.suffix.lower() == ".json":
            loaded = json.loads(text)
            raw_items = loaded if isinstance(loaded, list) else [loaded]
        else:
            raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            memory_id = str(item.get("memory_id") or "").strip()
            kind = str(item.get("type") or "rule").strip() or "rule"
            content = str(item.get("content") or "").strip()
            cues = item.get("applicability_cues")
            stats = item.get("stats") if isinstance(item.get("stats"), dict) else {}
            if not memory_id or not content:
                continue
            rows.append(
                MemoryRecord(
                    memory_id=memory_id,
                    type=kind,
                    content=content,
                    applicability_cues=[str(x).strip() for x in cues] if isinstance(cues, list) else [],
                    stats=stats,
                    source_path=str(path),
                )
            )
    return rows


def build_memory_index(records: list[MemoryRecord]) -> MemoryIndex | None:
    exps: list[Experience] = []
    refs: list[str] = []
    for record in records:
        exps.append(
            Experience(
                text=record.content,
                source={"path": record.source_path, "type": record.type},
                kind=record.type,
                schema={"when": list(record.applicability_cues), "then": record.content, "tags": [record.type]},
                meta={"id": record.memory_id, "stats": record.stats},
            )
        )
        refs.append(record.memory_id)
    if not exps:
        return None
    texts = [experience_index_text(exp) for exp in exps]
    return MemoryIndex(records=list(records), experiences=exps, refs=refs, index=BM25Index.from_texts(texts))


def build_query_text(sample: dict[str, Any]) -> str:
    input_obj = sample.get("input") or {}
    api_spec = input_obj.get("api_spec") or {}
    parts = [
        str(api_spec.get("method") or ""),
        str(api_spec.get("path") or ""),
        str(api_spec.get("summary") or ""),
        str(api_spec.get("description") or ""),
        " ".join(str(x) for x in (api_spec.get("tags") or []) if str(x).strip()),
        " ".join(str(x) for x in (input_obj.get("constraints") or []) if str(x).strip()),
        " ".join(str(x) for x in (input_obj.get("required_test_categories") or []) if str(x).strip()),
    ]
    security = api_spec.get("security") or []
    if isinstance(security, list):
        parts.append(json.dumps(security, ensure_ascii=False))
    return "\n".join(x for x in parts if x).strip()


def retrieve_memories(
    memory_index: MemoryIndex | None,
    *,
    query_text: str,
    top_k: int,
    schema_filter_mode: str = "loose",
    schema_filter_min_token_len: int = 4,
) -> list[RetrievalHit]:
    if memory_index is None or int(top_k) <= 0:
        return []
    ranked = memory_index.index.topk(str(query_text), k=int(top_k) * 3)
    query_norm, query_tokens = prepare_query(query_text)
    hits: list[RetrievalHit] = []
    for rank, idx in enumerate(ranked):
        if idx < 0 or idx >= len(memory_index.experiences):
            continue
        exp = memory_index.experiences[idx]
        if not allow_experience_for_query(
            exp,
            query_norm=query_norm,
            query_tokens=query_tokens,
            mode=str(schema_filter_mode or "off"),
            min_token_len=int(schema_filter_min_token_len),
        ):
            continue
        hits.append(
            RetrievalHit(
                memory_id=memory_index.refs[idx],
                score_rank=rank,
                record=memory_index.records[idx],
                experience=exp,
            )
        )
        if len(hits) >= int(top_k):
            break
    return hits


def format_memory_block(hits: list[RetrievalHit], *, max_items: int = 5) -> str:
    lines: list[str] = []
    for hit in hits[: max(int(max_items), 0)]:
        lines.append(f"- [{hit.memory_id}] {format_schema_v1(hit.experience)}")
    return "\n".join(lines)


def confidence_from_logprobs(logprobs: list[float]) -> float | None:
    vals = [float(x) for x in logprobs if isinstance(x, (int, float))]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def confidence_quantile(values: list[float], q: float) -> float | None:
    vals = [float(x) for x in values if isinstance(x, (int, float))]
    if not vals:
        return None
    vals.sort()
    clipped = max(0.0, min(1.0, float(q)))
    pos = int(round(clipped * (len(vals) - 1)))
    return float(vals[pos])


def should_route_to_second_pass(base_conf: float | None, *, threshold: float) -> bool:
    if base_conf is None:
        return True
    return float(base_conf) < float(threshold)


def _covered_required(eval_result: dict[str, Any]) -> set[str]:
    required = {str(x) for x in eval_result.get("required_categories", []) if str(x).strip()}
    missing = {str(x) for x in eval_result.get("missing_required_categories", []) if str(x).strip()}
    return required - missing


def accept_second_pass(
    *,
    base_conf: float | None,
    second_conf: float | None,
    margin: float,
    base_eval: dict[str, Any],
    second_eval: dict[str, Any],
) -> dict[str, Any]:
    reasons: list[str] = []

    if not bool(second_eval.get("schema_valid")):
        reasons.append("schema_invalid")
    if second_conf is None:
        reasons.append("second_conf_missing")
    elif base_conf is not None and float(second_conf) < float(base_conf) + float(margin):
        reasons.append("confidence_margin_not_met")

    base_fatal = int(base_eval.get("fatal_hallucination_count", 0))
    second_fatal = int(second_eval.get("fatal_hallucination_count", 0))
    if second_fatal > base_fatal:
        reasons.append("new_fatal_hallucination")

    base_covered = _covered_required(base_eval)
    second_covered = _covered_required(second_eval)
    if len(second_covered) < len(base_covered):
        reasons.append("lost_required_category")

    improved = False
    if bool(second_eval.get("schema_valid")) and not bool(base_eval.get("schema_valid")):
        improved = True
    if int(second_eval.get("fatal_hallucination_count", 0)) < int(base_eval.get("fatal_hallucination_count", 0)):
        improved = True
    if len(_covered_required(second_eval)) > len(_covered_required(base_eval)):
        improved = True
    if float(second_eval.get("total_score", 0.0)) > float(base_eval.get("total_score", 0.0)) + 1e-9:
        improved = True
    if not improved:
        reasons.append("no_quality_improvement")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
    }
