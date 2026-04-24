from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RowView:
    idx: int
    did_second_pass: bool
    base_ok: bool
    base_conf: float | None
    second_ok: bool | None
    second_conf: float | None


def _as_float(x) -> float | None:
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
    for k in ("gsm8k_idx", "svamp_idx", "asdiv_idx", "multiarith_idx", "arc_idx", "openbookqa_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def _extract_second_conf(row: dict, *, conf_key: str) -> float | None:
    # Preferred canonical field: "second_conf".
    v = row.get("second_conf")
    if v is not None:
        return _as_float(v)

    # Other conf-gate scripts use "second_pass_conf".
    v = row.get("second_pass_conf")
    if v is not None:
        return _as_float(v)

    # Fall back to per-field second-pass confidence slots when available.
    ck = str(conf_key)
    mapping = {
        "answer_logprob_sum": ("second_answer_logprob_sum", "second_pass_logprob_sum"),
        "answer_logprob_mean": ("second_answer_logprob_mean", "second_pass_logprob_mean"),
        "answer_len": ("second_answer_len", "second_pass_answer_len"),
        "answer_first_token_logprob": ("second_answer_first_token_logprob", "second_pass_first_token_logprob"),
        "answer_choice_token_logprob": ("second_answer_choice_token_logprob",),
    }
    for k in mapping.get(ck, ()):
        v = row.get(k)
        if v is not None:
            return _as_float(v)
    return None


def _extract_second_ok(row: dict) -> bool | None:
    for k in ("second_ok", "second_pass_ok"):
        if k in row:
            v = row.get(k)
            return None if v is None else bool(v)

    # If we have both second_pred and gt, compute it.
    pred = row.get("second_pred")
    if pred is None:
        pred = row.get("second_pass_pred")
    gt = row.get("gt")
    if pred is None or gt is None:
        return None
    return str(pred).strip().upper() == str(gt).strip().upper()

    # NOTE: Some conf-gate outputs (e.g. SVAMP) may only store final "ok" on injected rows
    # when choose-by-confidence is off; handle this case as a last resort in the caller
    # by passing the raw row and injected flag.


def _extract_did_second_pass(row: dict) -> bool:
    if "did_second_pass" in row:
        return bool(row.get("did_second_pass"))
    if "injected" in row:
        return bool(row.get("injected"))
    if row.get("second_pred") is not None or row.get("second_pass_pred") is not None:
        return True
    return False


def _extract_second_pred(row: dict) -> object | None:
    for k in ("second_pred", "second_pass_pred"):
        if k in row:
            v = row.get(k)
            return None if v is None else v
    return None


def _parse_rows(rows: list[dict]) -> list[RowView]:
    out: list[RowView] = []
    for r in rows:
        if "did_second_pass" not in r or "base_ok" not in r:
            raise ValueError(
                "run_json rows must contain at least keys {'did_second_pass','base_ok',...}. "
                "This tool currently supports ASDiv/MultiArith-style conf-gate outputs."
            )
        idx = int(r.get("idx") or r.get("asdiv_idx") or r.get("multiarith_idx") or 0)
        did_second = bool(r.get("did_second_pass"))
        base_ok = bool(r.get("base_ok"))
        base_conf = _as_float(r.get("base_conf"))
        second_ok_raw = r.get("second_ok")
        second_ok = None if second_ok_raw is None else bool(second_ok_raw)
        second_conf = _as_float(r.get("second_conf"))
        out.append(
            RowView(
                idx=idx,
                did_second_pass=did_second,
                base_ok=base_ok,
                base_conf=base_conf,
                second_ok=second_ok,
                second_conf=second_conf,
            )
        )
    return out


def _choose_second(row: RowView, *, margin: float, strict: str) -> bool:
    if not row.did_second_pass:
        return False
    if row.second_conf is None:
        return False
    if row.base_conf is None:
        return True
    if str(strict) == "gt":
        return float(row.second_conf) > float(row.base_conf) + float(margin)
    return float(row.second_conf) >= float(row.base_conf) + float(margin)


def _load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"missing/empty rows in {path}")
    return list(rows)


def _infer_conf_key(*, run_obj: dict | None, baseline_obj: dict | None) -> str:
    # Priority: run_json.metrics.gate.conf_key, baseline metrics (rare), else default.
    for obj in (run_obj, baseline_obj):
        if not isinstance(obj, dict):
            continue
        gate = (obj.get("metrics") or {}).get("gate") if isinstance(obj.get("metrics"), dict) else None
        if isinstance(gate, dict) and gate.get("conf_key"):
            return str(gate.get("conf_key"))
    return "answer_logprob_mean"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_json", type=str, default=None)
    parser.add_argument(
        "--baseline_conf_json",
        type=str,
        default=None,
        help="Optional alternative mode: provide baseline_conf_json + gate_json to sweep choose margin without re-running inference.",
    )
    parser.add_argument("--gate_json", type=str, default=None)
    parser.add_argument(
        "--margins",
        type=float,
        nargs="*",
        default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2],
        help="Margins to sweep; choose second when second_conf >= base_conf + margin.",
    )
    parser.add_argument(
        "--strict",
        type=str,
        default="ge",
        choices=["ge", "gt"],
        help="Comparison mode for choose-by-confidence (>= or >). Use 'gt' to match some MCQA conf-gate scripts.",
    )
    parser.add_argument(
        "--conf_key",
        type=str,
        default=None,
        help="Confidence key used for base_conf/second_conf. If omitted, inferred from gate metrics when possible.",
    )
    parser.add_argument(
        "--out_run_json",
        type=str,
        default=None,
        help=("Optional. If set, write a new run JSON with predictions recomputed under a post-hoc choose-by-confidence margin."),
    )
    parser.add_argument(
        "--apply_margin",
        type=float,
        default=None,
        help="Only with --out_run_json. If set, apply this margin; otherwise apply the best margin from the sweep.",
    )
    args = parser.parse_args()

    if args.run_json:
        run_path = Path(args.run_json)
        run_obj = json.loads(run_path.read_text(encoding="utf-8"))
        rows = run_obj.get("rows")
        if not isinstance(rows, list) or not rows:
            raise SystemExit(f"missing/empty rows in {run_path}")
        conf_key = str(args.conf_key) if args.conf_key else _infer_conf_key(run_obj=run_obj, baseline_obj=None)
        parsed = _parse_rows(list(rows))
        src = {"run_json": str(run_path), "mode": "single_json", "conf_key": conf_key}
        base_obj = None
        gate_obj = None
        base_rows = None
        gate_rows = None
        id_key = "idx"
        base_by = None
        gate_by = None
        ids = None
    else:
        if not args.baseline_conf_json or not args.gate_json:
            raise SystemExit("either --run_json or both --baseline_conf_json and --gate_json must be provided")
        base_path = Path(args.baseline_conf_json)
        gate_path = Path(args.gate_json)
        base_obj = json.loads(base_path.read_text(encoding="utf-8"))
        gate_obj = json.loads(gate_path.read_text(encoding="utf-8"))
        base_rows = _load_rows(base_path)
        gate_rows = _load_rows(gate_path)
        id_key = _detect_id_key(base_rows)
        if _detect_id_key(gate_rows) != id_key:
            raise SystemExit(f"id_key mismatch: baseline={id_key} gate={_detect_id_key(gate_rows)}")
        base_by = _align_by_id(base_rows, id_key)
        gate_by = _align_by_id(gate_rows, id_key)
        ids = sorted(set(base_by) & set(gate_by))
        if not ids:
            raise SystemExit("no overlapping ids between baseline and gate rows")

        conf_key = str(args.conf_key) if args.conf_key else _infer_conf_key(run_obj=gate_obj, baseline_obj=base_obj)
        parsed = []
        for i in ids:
            b = base_by[i]
            g = gate_by[i]
            base_ok = bool(b.get("ok", False))
            base_conf = _as_float(b.get(conf_key))
            did_second = _extract_did_second_pass(g)
            second_ok = _extract_second_ok(g)
            second_conf = _extract_second_conf(g, conf_key=conf_key)
            parsed.append(
                RowView(
                    idx=int(i),
                    did_second_pass=bool(did_second),
                    base_ok=bool(base_ok),
                    base_conf=base_conf,
                    second_ok=second_ok,
                    second_conf=second_conf,
                )
            )
        src = {"baseline_conf_json": str(base_path), "gate_json": str(gate_path), "mode": "baseline_plus_gate", "conf_key": conf_key}

    n = len(parsed)
    base_acc = float(np.mean([r.base_ok for r in parsed]))
    did_second = int(sum(1 for r in parsed if r.did_second_pass))
    second_ok_vals = [bool(r.second_ok) for r in parsed if r.did_second_pass and r.second_ok is not None]
    second_acc = float(np.mean(second_ok_vals)) if second_ok_vals else float("nan")

    results: list[dict] = []
    for m in args.margins:
        m = float(m)
        chosen = np.array([_choose_second(r, margin=m, strict=str(args.strict)) for r in parsed], dtype=bool)
        ok = np.array(
            [
                (bool(r.second_ok) if chosen_i else bool(r.base_ok))
                for r, chosen_i in zip(parsed, chosen, strict=True)
            ],
            dtype=bool,
        )
        results.append(
            {
                "margin": m,
                "accuracy": float(ok.mean()),
                "chosen_second": int(chosen.sum()),
                "chosen_second_frac": float(chosen.mean()),
                "did_second_pass": int(did_second),
                "did_second_pass_frac": float(did_second / max(n, 1)),
            }
        )

    best = max(results, key=lambda r: float(r["accuracy"]))
    out = {
        **src,
        "n": int(n),
        "base_acc": float(base_acc),
        "second_acc_on_second_pass_rows": float(second_acc),
        "did_second_pass": int(did_second),
        "second_conf_missing_on_second_pass_rows": int(
            sum(1 for r in parsed if r.did_second_pass and r.second_conf is None)
        ),
        "margins": results,
        "best": best,
    }
    print(json.dumps(out, indent=2))

    if args.out_run_json:
        out_path = Path(args.out_run_json)
        margin = float(args.apply_margin) if args.apply_margin is not None else float(best["margin"])

        # Apply post-hoc choose-by-confidence to produce a self-contained run JSON.
        updated_rows: list[dict] = []
        if args.run_json:
            # Mode: rewrite an existing conf-gate run JSON (ASDiv/MultiArith-style rows).
            for r in rows:
                if not isinstance(r, dict):
                    continue
                rr = dict(r)
                did_second = bool(rr.get("did_second_pass"))
                base_ok = bool(rr.get("base_ok"))
                base_conf = _as_float(rr.get("base_conf"))
                second_ok_raw = rr.get("second_ok")
                second_ok = None if second_ok_raw is None else bool(second_ok_raw)
                second_conf = _as_float(rr.get("second_conf"))
                view = RowView(
                    idx=int(rr.get("idx") or rr.get("asdiv_idx") or rr.get("multiarith_idx") or 0),
                    did_second_pass=did_second,
                    base_ok=base_ok,
                    base_conf=base_conf,
                    second_ok=second_ok,
                    second_conf=second_conf,
                )
                use_second = _choose_second(view, margin=margin, strict=str(args.strict))
                rr["chosen"] = "second_pass" if use_second else "baseline"
                base_pred = rr.get("base_pred")
                second_pred = rr.get("second_pred")
                rr["pred"] = second_pred if use_second else base_pred
                rr["ok"] = (bool(second_ok) if use_second else bool(base_ok))
                updated_rows.append(rr)

            new_acc = float(np.mean([bool(r.get("ok")) for r in updated_rows])) if updated_rows else 0.0
            metrics = dict(run_obj.get("metrics") or {})
            metrics["accuracy"] = float(new_acc)
            gate = metrics.get("gate")
            if isinstance(gate, dict):
                gate = dict(gate)
                gate["choose_margin"] = float(margin)
                metrics["gate"] = gate

            meta = metrics.get("meta")
            if isinstance(meta, dict):
                meta = dict(meta)
                meta["posthoc_choose_margin"] = float(margin)
                meta["posthoc_src_run_json"] = str(run_path)
                meta["posthoc_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                metrics["meta"] = meta

            out_obj = dict(run_obj)
            out_obj["metrics"] = metrics
            out_obj["rows"] = updated_rows
        else:
            # Mode: baseline_conf_json + gate_json (SVAMP-style rows; gate rows may not contain baseline preds).
            if base_rows is None or gate_rows is None or base_by is None or gate_by is None or ids is None:
                raise SystemExit("internal error: baseline_plus_gate mode expected alignment tables")

            # Build self-contained rows with {base_*, second_*, chosen, pred, ok}.
            for i in ids:
                b = base_by[int(i)]
                g = gate_by[int(i)]
                base_pred = b.get("pred")
                gt = b.get("gt")
                base_ok = bool(b.get("ok", False))
                base_conf = _as_float(b.get(conf_key))

                did_second = _extract_did_second_pass(g)
                second_pred = _extract_second_pred(g)
                if second_pred is None and bool(did_second) and "pred" in g and ("chosen" not in g or g.get("chosen") in (None, "second_pass")):
                    # Fallback: some gate outputs only store the final pred on injected rows.
                    second_pred = g.get("pred")

                second_ok = _extract_second_ok(g)
                if second_ok is None and bool(did_second) and "ok" in g and ("chosen" not in g or g.get("chosen") in (None, "second_pass")):
                    # Fallback: on injected rows without an explicit second_ok, treat row.ok as second_ok
                    # (only valid when choose-by-confidence wasn't applied during gating).
                    second_ok = bool(g.get("ok"))
                if second_ok is None and second_pred is not None and gt is not None:
                    second_ok = str(second_pred).strip().upper() == str(gt).strip().upper()

                second_conf = _extract_second_conf(g, conf_key=conf_key)

                view = RowView(
                    idx=int(i),
                    did_second_pass=bool(did_second),
                    base_ok=bool(base_ok),
                    base_conf=base_conf,
                    second_ok=(None if second_ok is None else bool(second_ok)),
                    second_conf=second_conf,
                )
                use_second = _choose_second(view, margin=margin, strict=str(args.strict))
                if use_second and second_pred is None:
                    use_second = False
                if use_second and second_ok is None:
                    use_second = False

                chosen = "second_pass" if use_second else "baseline"
                pred = second_pred if use_second else base_pred
                ok = (bool(second_ok) if use_second else bool(base_ok))

                updated_rows.append(
                    {
                        str(id_key): int(i),
                        "gt": gt,
                        "base_pred": base_pred,
                        "base_ok": bool(base_ok),
                        "base_conf": base_conf,
                        "did_second_pass": bool(did_second),
                        "second_pred": second_pred,
                        "second_ok": (None if second_ok is None else bool(second_ok)),
                        "second_conf": second_conf,
                        "chosen": chosen,
                        "pred": pred,
                        "ok": bool(ok),
                    }
                )

            new_acc = float(np.mean([bool(r.get("ok")) for r in updated_rows])) if updated_rows else 0.0
            injected = int(sum(1 for r in updated_rows if bool(r.get("did_second_pass"))))
            n_rows = int(len(updated_rows))
            metrics = dict((gate_obj or {}).get("metrics") or {})
            metrics["accuracy"] = float(new_acc)
            metrics.setdefault("eval_size", n_rows)
            metrics["injected"] = injected
            metrics["inject_frac"] = float(injected / max(n_rows, 1))
            gate = metrics.get("gate")
            if not isinstance(gate, dict):
                gate = {}
            gate = dict(gate)
            gate["choose_margin"] = float(margin)
            gate["choose_strict"] = str(args.strict)
            gate["posthoc_mode"] = "baseline_plus_gate"
            gate.setdefault("baseline_conf_json", str(src.get("baseline_conf_json", "")))
            gate.setdefault("gate_json", str(src.get("gate_json", "")))
            gate.setdefault("conf_key", str(conf_key))
            metrics["gate"] = gate

            meta = metrics.get("meta")
            if not isinstance(meta, dict):
                meta = {}
            meta = dict(meta)
            meta["posthoc_choose_margin"] = float(margin)
            meta["posthoc_src_baseline_conf_json"] = str(src.get("baseline_conf_json", ""))
            meta["posthoc_src_gate_json"] = str(src.get("gate_json", ""))
            meta["posthoc_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            metrics["meta"] = meta

            out_obj = {"metrics": metrics, "rows": updated_rows}

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
