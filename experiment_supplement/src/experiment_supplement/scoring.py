from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator


DEFAULT_WEIGHTS = {
    "structure_correctness": 20.0,
    "test_coverage": 35.0,
    "spec_consistency": 25.0,
    "assertion_quality": 10.0,
    "non_hallucination": 10.0,
}

DEFAULT_ACC_CRITERIA = {
    "require_valid_schema": True,
    "require_all_required_categories": True,
    "require_no_fatal_hallucination": True,
    "require_strict_request_match": True,
    "require_strict_status_match": True,
}

CATEGORY_ALIASES = {
    "happy": "happy_path",
    "happy_path": "happy_path",
    "success_path": "happy_path",
    "required_param_missing": "required_param_missing",
    "required_parameter_missing": "required_param_missing",
    "missing_required_param": "required_param_missing",
    "missing_required_parameter": "required_param_missing",
    "boundary": "boundary_value",
    "boundary_value": "boundary_value",
    "boundary_values": "boundary_value",
    "invalid": "invalid_value",
    "invalid_input": "invalid_value",
    "invalid_value": "invalid_value",
    "auth": "auth",
    "authorization": "auth",
    "authentication": "auth",
    "pagination": "pagination",
    "page": "pagination",
    "resource_not_found": "resource_not_found",
    "not_found": "resource_not_found",
    "404": "resource_not_found",
}

COMMON_HEADERS = {"authorization", "content-type", "accept", "x-request-id"}


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def dump_json(path: str | Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def strip_json_fences(text: str) -> str:
    s = str(text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s)
    return s.strip()


def parse_json_text(text: str) -> tuple[Any, str | None]:
    cleaned = strip_json_fences(text)
    if not cleaned:
        return None, "empty_output"
    try:
        return json.loads(cleaned), None
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        snippet = cleaned[start : end + 1]
        try:
            return json.loads(snippet), None
        except Exception as exc:
            return None, f"json_parse_error:{exc}"
    return None, "json_parse_error:no_object_found"


def load_scoring_config(path: str | Path | None) -> dict[str, Any]:
    cfg = {
        "weights": dict(DEFAULT_WEIGHTS),
        "acc_criteria": dict(DEFAULT_ACC_CRITERIA),
    }
    if not path:
        return cfg
    obj = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        return cfg
    weights = obj.get("weights")
    if isinstance(weights, dict):
        for key, value in weights.items():
            try:
                cfg["weights"][str(key)] = float(value)
            except Exception:
                continue
    criteria = obj.get("acc_criteria")
    if isinstance(criteria, dict):
        for key, value in criteria.items():
            cfg["acc_criteria"][str(key)] = bool(value)
    return cfg


def validate_test_suite(suite: Any, schema_obj: dict[str, Any]) -> tuple[bool, list[str]]:
    validator = Draft202012Validator(schema_obj)
    errors = sorted(validator.iter_errors(suite), key=lambda e: list(e.path))
    if not errors:
        return True, []
    msgs = []
    for err in errors[:20]:
        path = ".".join(str(x) for x in err.path) or "<root>"
        msgs.append(f"{path}: {err.message}")
    return False, msgs


def _normalize_category(name: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")
    return CATEGORY_ALIASES.get(key, key)


def _required_categories(sample: dict[str, Any]) -> set[str]:
    input_categories = (sample.get("input") or {}).get("required_test_categories")
    silver_categories = ((sample.get("gold_or_silver") or {}).get("test_suite") or {}).get("required_test_categories")
    raw = input_categories if isinstance(input_categories, list) else silver_categories
    if not isinstance(raw, list):
        return set()
    return {_normalize_category(str(x)) for x in raw if str(x).strip()}


def _present_categories(suite: dict[str, Any]) -> set[str]:
    cases = suite.get("test_cases")
    if not isinstance(cases, list):
        return set()
    out: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            continue
        out.add(_normalize_category(str(case.get("case_type") or "")))
    return {x for x in out if x}


def _sample_signature(sample: dict[str, Any]) -> tuple[str, str]:
    api_spec = (sample.get("input") or {}).get("api_spec") or {}
    return (
        str(api_spec.get("method") or "").upper(),
        str(api_spec.get("path") or ""),
    )


def _split_path_segments(path: str) -> list[str]:
    text = str(path or "").strip()
    if not text:
        return []
    return [segment for segment in text.strip("/").split("/") if segment]


def _path_matches(case_path: str, sample_path: str) -> bool:
    case_text = str(case_path or "").strip()
    sample_text = str(sample_path or "").strip()
    if case_text == sample_text:
        return True

    case_segments = _split_path_segments(case_text)
    sample_segments = _split_path_segments(sample_text)
    if len(case_segments) != len(sample_segments):
        return False

    for case_seg, sample_seg in zip(case_segments, sample_segments):
        is_template = sample_seg.startswith("{") and sample_seg.endswith("}") and len(sample_seg) > 2
        if is_template:
            if not case_seg:
                return False
            continue
        if case_seg != sample_seg:
            return False
    return True


def _silver_info(sample: dict[str, Any]) -> dict[str, Any]:
    out = ((sample.get("gold_or_silver") or {}).get("test_suite") or {})
    return out if isinstance(out, dict) else {}


def _status_tokens(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        token = str(item).strip().upper()
        if token:
            out.append(token)
    return out


def _status_allowed(code: str, allowed: set[str]) -> bool:
    token = str(code).strip().upper()
    if not token:
        return False
    if token in allowed or "DEFAULT" in allowed:
        return True
    if len(token) == 3 and token.isdigit():
        if f"{token[0]}XX" in allowed:
            return True
    return False


def _unknown_param_names(case: dict[str, Any], sample: dict[str, Any]) -> list[str]:
    silver = _silver_info(sample)
    request = case.get("request") or {}
    if not isinstance(request, dict):
        return []

    def _collect(name: str) -> set[str]:
        raw = request.get(name) or {}
        if not isinstance(raw, dict):
            return set()
        return {str(k) for k in raw.keys() if str(k).strip()}

    allowed_query = {str(x) for x in silver.get("allowed_query_params", []) if str(x).strip()}
    allowed_path = {str(x) for x in silver.get("allowed_path_params", []) if str(x).strip()}
    allowed_headers = {str(x).lower() for x in silver.get("allowed_header_params", []) if str(x).strip()}

    issues: list[str] = []
    for name in sorted(_collect("query_params")):
        if name not in allowed_query:
            issues.append(f"unsupported_query_param:{name}")
    for name in sorted(_collect("path_params")):
        if name not in allowed_path:
            issues.append(f"unsupported_path_param:{name}")
    for name in sorted(_collect("headers")):
        if name.lower() not in allowed_headers and name.lower() not in COMMON_HEADERS:
            issues.append(f"unsupported_header:{name}")
    return issues


def evaluate_test_suite(
    sample: dict[str, Any],
    suite: Any,
    *,
    schema_obj: dict[str, Any],
    scoring_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = scoring_config or {"weights": dict(DEFAULT_WEIGHTS), "acc_criteria": dict(DEFAULT_ACC_CRITERIA)}
    weights = cfg.get("weights") or DEFAULT_WEIGHTS
    criteria = cfg.get("acc_criteria") or DEFAULT_ACC_CRITERIA

    if not isinstance(suite, dict):
        return {
            "schema_valid": False,
            "schema_errors": ["top-level JSON is not an object"],
            "required_categories": sorted(_required_categories(sample)),
            "present_categories": [],
            "missing_required_categories": sorted(_required_categories(sample)),
            "fatal_hallucinations": ["invalid_top_level_json_object"],
            "fatal_hallucination_count": 1,
            "total_score": 0.0,
            "ok": False,
        }

    schema_valid, schema_errors = validate_test_suite(suite, schema_obj)
    required_categories = _required_categories(sample)
    present_categories = _present_categories(suite)
    missing_required = sorted(required_categories - present_categories)

    cases = suite.get("test_cases")
    case_list = cases if isinstance(cases, list) else []
    n_cases = max(len(case_list), 1)

    sample_method, sample_path = _sample_signature(sample)
    silver = _silver_info(sample)
    allowed_statuses = {str(x).strip().upper() for x in silver.get("allowed_status_codes", []) if str(x).strip()}

    method_path_ok = 0
    status_ok = 0
    assert_oracle_nonempty = 0
    evidence_nonempty = 0
    fatal_hallucinations: list[str] = []

    for idx, case in enumerate(case_list):
        if not isinstance(case, dict):
            fatal_hallucinations.append(f"case_{idx}:not_object")
            continue
        request = case.get("request") or {}
        if not isinstance(request, dict):
            fatal_hallucinations.append(f"case_{idx}:missing_request")
            continue

        case_method = str(request.get("method") or "").upper()
        case_path = str(request.get("path") or "")
        if case_method == sample_method and _path_matches(case_path, sample_path):
            method_path_ok += 1
        else:
            if case_method != sample_method:
                fatal_hallucinations.append(f"case_{idx}:method_mismatch:{case_method}->{sample_method}")
            if not _path_matches(case_path, sample_path):
                fatal_hallucinations.append(f"case_{idx}:path_mismatch:{case_path}->{sample_path}")

        oracles = case.get("oracles") or {}
        if isinstance(oracles, dict):
            response_assertions = oracles.get("response_assertions")
            evidence = case.get("evidence")
            if isinstance(response_assertions, list) and any(str(x).strip() for x in response_assertions):
                assert_oracle_nonempty += 1
            if isinstance(evidence, list) and any(str(x).strip() for x in evidence):
                evidence_nonempty += 1
            expected_status = _status_tokens(oracles.get("expected_status_codes"))
            if expected_status and all(_status_allowed(code, allowed_statuses) for code in expected_status):
                status_ok += 1
            elif expected_status:
                for token in expected_status:
                    if not _status_allowed(token, allowed_statuses):
                        fatal_hallucinations.append(f"case_{idx}:unsupported_status:{token}")

        for issue in _unknown_param_names(case, sample):
            fatal_hallucinations.append(f"case_{idx}:{issue}")

    structure_score = float(weights["structure_correctness"]) if schema_valid else 0.0
    if required_categories:
        coverage_ratio = 1.0 - (len(missing_required) / len(required_categories))
    else:
        coverage_ratio = 1.0
    coverage_score = float(weights["test_coverage"]) * max(0.0, coverage_ratio)

    method_path_ratio = method_path_ok / n_cases
    status_ratio = status_ok / n_cases
    alignment_score = float(weights["spec_consistency"]) * ((0.6 * method_path_ratio) + (0.4 * status_ratio))

    assertion_ratio = ((assert_oracle_nonempty / n_cases) + (evidence_nonempty / n_cases)) / 2.0
    assertion_score = float(weights["assertion_quality"]) * assertion_ratio

    hallucination_count = len(fatal_hallucinations)
    if hallucination_count <= 0:
        non_hallucination_score = float(weights["non_hallucination"])
    else:
        penalty = float(weights["non_hallucination"]) * min(1.0, hallucination_count / 3.0)
        non_hallucination_score = max(0.0, float(weights["non_hallucination"]) - penalty)

    strict_request_match = (method_path_ok == len(case_list)) if case_list else False
    strict_status_match = (status_ok == len(case_list)) if case_list else False

    ok = True
    if criteria.get("require_valid_schema", True) and not schema_valid:
        ok = False
    if criteria.get("require_all_required_categories", True) and missing_required:
        ok = False
    if criteria.get("require_no_fatal_hallucination", True) and hallucination_count > 0:
        ok = False
    if criteria.get("require_strict_request_match", True) and not strict_request_match:
        ok = False
    if criteria.get("require_strict_status_match", True) and not strict_status_match:
        ok = False

    total_score = round(
        structure_score + coverage_score + alignment_score + assertion_score + non_hallucination_score,
        4,
    )

    return {
        "schema_valid": bool(schema_valid),
        "schema_errors": schema_errors,
        "required_categories": sorted(required_categories),
        "present_categories": sorted(present_categories),
        "missing_required_categories": missing_required,
        "fatal_hallucinations": fatal_hallucinations,
        "fatal_hallucination_count": hallucination_count,
        "structure_score": round(structure_score, 4),
        "coverage_score": round(coverage_score, 4),
        "alignment_score": round(alignment_score, 4),
        "assertion_score": round(assertion_score, 4),
        "non_hallucination_score": round(non_hallucination_score, 4),
        "strict_request_match": strict_request_match,
        "strict_status_match": strict_status_match,
        "total_score": total_score,
        "ok": bool(ok),
    }
