from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml


HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")
PAGINATION_NAMES = {"page", "pagesize", "page_size", "limit", "offset", "cursor", "next", "before", "after"}
CONSTRAINT_FIELDS = {
    "enum",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
}


def load_openapi_document(path: str | Path) -> dict[str, Any]:
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    if src.suffix.lower() == ".json":
        obj = json.loads(text)
    else:
        obj = yaml.safe_load(text)
    if not isinstance(obj, dict):
        raise ValueError(f"expected top-level object in {src}")
    return obj


def _normalize_label(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return out or "spec"


def _json_pointer(root: dict[str, Any], ref: str) -> Any:
    if not str(ref).startswith("#/"):
        raise ValueError(f"only local refs are supported, got {ref!r}")
    cur: Any = root
    for part in str(ref)[2:].split("/"):
        token = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, dict) or token not in cur:
            raise KeyError(f"unresolved ref token {token!r} in {ref!r}")
        cur = cur[token]
    return cur


def resolve_local_refs(obj: Any, root: dict[str, Any], *, max_depth: int = 4) -> Any:
    if max_depth < 0:
        return obj
    if isinstance(obj, dict):
        if "$ref" in obj:
            target = copy.deepcopy(_json_pointer(root, str(obj["$ref"])))
            merged = {}
            if isinstance(target, dict):
                merged.update(resolve_local_refs(target, root, max_depth=max_depth - 1))
            for key, value in obj.items():
                if key == "$ref":
                    continue
                merged[key] = resolve_local_refs(value, root, max_depth=max_depth - 1)
            return merged
        return {str(k): resolve_local_refs(v, root, max_depth=max_depth - 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_local_refs(v, root, max_depth=max_depth - 1) for v in obj]
    return obj


def _merge_parameters(common: list[dict[str, Any]], specific: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in list(common) + list(specific):
        name = str(row.get("name") or "").strip()
        place = str(row.get("in") or "").strip()
        if not name or not place:
            continue
        merged[(name, place)] = row
    return list(merged.values())


def _extract_request_body(op: dict[str, Any], root: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(op.get("requestBody"), dict):
        return resolve_local_refs(op["requestBody"], root)

    body_params = []
    for param in op.get("parameters", []) or []:
        if not isinstance(param, dict):
            continue
        if str(param.get("in") or "").strip() in {"body", "formData"}:
            body_params.append(resolve_local_refs(param, root))
    if not body_params:
        return None
    return {
        "required": any(bool(x.get("required")) for x in body_params),
        "legacy_parameters": body_params,
    }


def _security_names(security: Any) -> list[str]:
    names: list[str] = []
    if isinstance(security, list):
        for item in security:
            if not isinstance(item, dict):
                continue
            for key in item.keys():
                k = str(key).strip()
                if k and k not in names:
                    names.append(k)
    return names


def _parameter_names(parameters: list[dict[str, Any]], place: str) -> list[str]:
    out: list[str] = []
    for param in parameters:
        if str(param.get("in") or "").strip() != str(place):
            continue
        name = str(param.get("name") or "").strip()
        if name and name not in out:
            out.append(name)
    return out


def _operation_description(op: dict[str, Any]) -> str:
    summary = str(op.get("summary") or "").strip()
    description = str(op.get("description") or "").strip()
    return summary if summary and not description else " ".join(x for x in [summary, description] if x)


def _has_constraint_schema(node: Any) -> bool:
    if isinstance(node, dict):
        if any(key in node for key in CONSTRAINT_FIELDS):
            return True
        return any(_has_constraint_schema(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_constraint_schema(v) for v in node)
    return False


def infer_required_test_categories(operation: dict[str, Any]) -> list[str]:
    required: list[str] = ["happy_path"]

    parameters = operation.get("parameters") or []
    request_body = operation.get("requestBody")
    description = _operation_description(operation).lower()

    if any(bool(p.get("required")) for p in parameters) or bool((request_body or {}).get("required")):
        required.append("required_param_missing")

    if _has_constraint_schema(parameters) or _has_constraint_schema(request_body):
        required.append("boundary_value")

    method = str(operation.get("method") or "").lower()
    if method in {"post", "put", "patch"} and request_body:
        required.append("invalid_value")

    security = operation.get("security") or []
    if _security_names(security):
        required.append("auth")

    lower_params = {x.lower() for x in _parameter_names(parameters, "query")}
    if PAGINATION_NAMES & lower_params or "pagination" in description or "page " in description:
        required.append("pagination")

    path = str(operation.get("path") or "")
    if "{" in path and "}" in path:
        required.append("resource_not_found")

    deduped: list[str] = []
    for item in required:
        if item not in deduped:
            deduped.append(item)
    return deduped


def infer_business_context(operation: dict[str, Any]) -> str:
    summary = str(operation.get("summary") or "").strip()
    description = str(operation.get("description") or "").strip()
    method = str(operation.get("method") or "").upper()
    path = str(operation.get("path") or "")
    base = summary or description or f"{method} {path}"
    text = " ".join(x for x in [base, description] if x).strip()
    return f"Generate interface automation test cases for the {method} {path} operation. {text}".strip()


def infer_constraints(operation: dict[str, Any]) -> list[str]:
    constraints: list[str] = []
    method = str(operation.get("method") or "").upper()
    path = str(operation.get("path") or "")
    constraints.append(f"Operation under test: {method} {path}.")

    parameters = operation.get("parameters") or []
    required_params = [str(p.get("name")) for p in parameters if bool(p.get("required")) and str(p.get("name") or "").strip()]
    if required_params:
        constraints.append("Required parameters: " + ", ".join(required_params) + ".")

    if operation.get("requestBody"):
        constraints.append("Request body is defined by the spec; do not invent undocumented body fields.")

    responses = sorted(str(k) for k in (operation.get("responses") or {}).keys())
    if responses:
        constraints.append("Documented responses: " + ", ".join(responses) + ".")

    security_names = _security_names(operation.get("security") or [])
    if security_names:
        constraints.append("Security schemes present: " + ", ".join(security_names) + ".")

    constraints.append("Do not invent parameters, paths, methods, auth schemes, or status codes not supported by the spec.")
    constraints.append("Each test case must include machine-readable request fields and explicit oracles.")
    return constraints


def build_silver_label(operation: dict[str, Any]) -> dict[str, Any]:
    parameters = operation.get("parameters") or []
    responses = operation.get("responses") or {}
    security_names = _security_names(operation.get("security") or [])
    return {
        "required_test_categories": infer_required_test_categories(operation),
        "allowed_status_codes": sorted(str(k) for k in responses.keys()),
        "allowed_query_params": sorted(_parameter_names(parameters, "query")),
        "allowed_path_params": sorted(_parameter_names(parameters, "path")),
        "allowed_header_params": sorted(_parameter_names(parameters, "header")),
        "security_required": bool(security_names),
        "security_schemes": security_names,
        "spec_signature": {
            "method": str(operation.get("method") or "").upper(),
            "path": str(operation.get("path") or ""),
            "response_codes": sorted(str(k) for k in responses.keys()),
        },
    }


def _fingerprint(parts: list[str]) -> str:
    payload = "||".join(parts).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:10]


def iter_operations(doc: dict[str, Any], *, source_name: str) -> list[dict[str, Any]]:
    title = str(((doc.get("info") or {}).get("title")) or Path(source_name).stem).strip()
    spec_id = _normalize_label(title)
    root_security = doc.get("security") or []
    out: list[dict[str, Any]] = []
    paths = doc.get("paths") or {}
    if not isinstance(paths, dict):
        return out

    for raw_path, raw_item in paths.items():
        if not isinstance(raw_item, dict):
            continue
        path_item = resolve_local_refs(raw_item, doc)
        common_params = [resolve_local_refs(p, doc) for p in path_item.get("parameters", []) or [] if isinstance(p, dict)]
        for method in HTTP_METHODS:
            raw_op = path_item.get(method)
            if not isinstance(raw_op, dict):
                continue
            op = resolve_local_refs(raw_op, doc)
            params = [resolve_local_refs(p, doc) for p in op.get("parameters", []) or [] if isinstance(p, dict)]
            merged_params = _merge_parameters(common_params, params)
            request_body = _extract_request_body({**op, "parameters": merged_params}, doc)
            responses = resolve_local_refs(op.get("responses") or {}, doc)
            security = op.get("security") if op.get("security") is not None else root_security
            sample_id = f"{spec_id}:{method}:{_fingerprint([source_name, method, str(raw_path)])}"
            out.append(
                {
                    "sample_id": sample_id,
                    "source_file": str(source_name),
                    "spec_id": spec_id,
                    "title": title,
                    "method": method.upper(),
                    "path": str(raw_path),
                    "summary": str(op.get("summary") or "").strip(),
                    "description": str(op.get("description") or "").strip(),
                    "operation_id": str(op.get("operationId") or "").strip(),
                    "parameters": merged_params,
                    "requestBody": request_body,
                    "responses": responses,
                    "security": security,
                    "tags": [str(x) for x in op.get("tags", []) if str(x).strip()],
                }
            )
    return out


def make_sample(operation: dict[str, Any]) -> dict[str, Any]:
    required_categories = infer_required_test_categories(operation)
    input_payload = {
        "api_spec": {
            "spec_id": operation.get("spec_id"),
            "title": operation.get("title"),
            "operation_id": operation.get("operation_id"),
            "method": operation.get("method"),
            "path": operation.get("path"),
            "summary": operation.get("summary"),
            "description": operation.get("description"),
            "parameters": operation.get("parameters"),
            "requestBody": operation.get("requestBody"),
            "responses": operation.get("responses"),
            "security": operation.get("security"),
            "tags": operation.get("tags"),
        },
        "business_context": infer_business_context(operation),
        "constraints": infer_constraints(operation),
        "required_test_categories": required_categories,
    }
    return {
        "sample_id": operation["sample_id"],
        "input": input_payload,
        "gold_or_silver": {
            "label_type": "silver",
            "test_suite": build_silver_label(operation),
        },
    }
