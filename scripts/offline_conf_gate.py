from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"missing rows in {path}")
    return list(rows)


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_conf_json", type=str, required=True)
    parser.add_argument("--retrieval_json", type=str, required=True)
    parser.add_argument("--conf_key", type=str, default="conf_margin")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--percentile", type=float, required=True)
    parser.add_argument("--out_gate_json", type=str, required=True)
    parser.add_argument("--out_retry_json", type=str, required=True)
    args = parser.parse_args()

    base_path = Path(args.baseline_conf_json)
    ret_path = Path(args.retrieval_json)
    base_rows = _load_rows(base_path)
    ret_rows = _load_rows(ret_path)
    id_key = _detect_id_key(base_rows)
    if _detect_id_key(ret_rows) != id_key:
        raise SystemExit(f"id_key mismatch: {id_key} vs {_detect_id_key(ret_rows)}")

    base_by = _align_by_id(base_rows, id_key)
    ret_by = _align_by_id(ret_rows, id_key)
    ids = sorted(set(base_by) & set(ret_by))
    if not ids:
        raise SystemExit("no overlapping ids between baseline and retrieval")

    conf_vals: list[float] = []
    for i in ids:
        v = base_by[i].get(str(args.conf_key))
        try:
            fv = float(v)
        except Exception:
            fv = float("nan")
        conf_vals.append(fv if np.isfinite(fv) else float("nan"))
    arr = np.asarray(conf_vals, dtype=float)
    thr = float(np.nanpercentile(arr, float(args.percentile)))

    injected = 0
    gate_correct = 0
    retry_correct = 0
    gate_rows: list[dict] = []
    retry_rows: list[dict] = []
    for i, conf in zip(ids, conf_vals):
        base = base_by[i]
        ret = ret_by[i]

        base_pred = base.get("pred")
        base_gt = base.get("gt")
        base_ok = bool(base.get("ok"))
        ret_pred = ret.get("pred")
        ret_gt = ret.get("gt")
        ret_ok = bool(ret.get("ok"))
        if base_gt != ret_gt:
            # Prefer baseline's gt if present; but note mismatch.
            base_gt = base_gt if base_gt is not None else ret_gt

        if np.isnan(conf):
            do_inject = args.inject_when == "lt"
        else:
            do_inject = (conf < thr) if args.inject_when == "lt" else (conf > thr)

        if do_inject:
            injected += 1
            gate_pred = ret_pred
            gate_ok = ret_ok
        else:
            gate_pred = base_pred
            gate_ok = base_ok

        retry_pred = base_pred
        retry_ok = base_ok

        gate_correct += int(gate_ok)
        retry_correct += int(retry_ok)

        gate_rows.append({id_key: int(i), "pred": gate_pred, "gt": base_gt, "ok": bool(gate_ok), "injected": bool(do_inject)})
        retry_rows.append({id_key: int(i), "pred": retry_pred, "gt": base_gt, "ok": bool(retry_ok), "injected": bool(do_inject)})

    n = len(ids)
    inject_frac = injected / max(n, 1)
    gate_metrics = {
        "split": base_path.stem,
        "eval_size": int(n),
        "accuracy": gate_correct / max(n, 1),
        "injected": int(injected),
        "inject_frac": float(inject_frac),
        "gate": {
            "baseline_conf_json": str(base_path),
            "retrieval_json": str(ret_path),
            "conf_key": str(args.conf_key),
            "inject_when": str(args.inject_when),
            "percentile": float(args.percentile),
            "threshold": float(thr),
            "mode": "offline",
        },
    }
    retry_metrics = {
        "split": base_path.stem,
        "eval_size": int(n),
        "accuracy": retry_correct / max(n, 1),
        "injected": int(injected),
        "inject_frac": float(inject_frac),
        "gate": {
            "baseline_conf_json": str(base_path),
            "conf_key": str(args.conf_key),
            "inject_when": str(args.inject_when),
            "percentile": float(args.percentile),
            "threshold": float(thr),
            "mode": "offline_retry_baseline",
        },
    }

    out_gate = Path(args.out_gate_json)
    out_retry = Path(args.out_retry_json)
    out_gate.parent.mkdir(parents=True, exist_ok=True)
    out_retry.parent.mkdir(parents=True, exist_ok=True)
    out_gate.write_text(json.dumps({"metrics": gate_metrics, "rows": gate_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_retry.write_text(json.dumps({"metrics": retry_metrics, "rows": retry_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gate": gate_metrics, "retry": retry_metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

