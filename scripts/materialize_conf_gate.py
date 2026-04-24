from __future__ import annotations

import argparse
import json
from pathlib import Path


def _detect_id_key(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("empty rows")
    sample = rows[0]
    for k in ("gsm8k_idx", "svamp_idx", "idx"):
        if k in sample:
            return k
    raise ValueError(f"could not detect id key from row keys: {sorted(sample.keys())}")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _align_by_id(rows: list[dict], id_key: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in rows:
        out[int(r[id_key])] = dict(r)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines_conf", type=str, nargs="+", required=True)
    parser.add_argument("--retrievals", type=str, nargs="+", required=True)
    parser.add_argument("--out_jsons", type=str, nargs="+", required=True)
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    args = parser.parse_args()

    baseline_paths = [Path(p) for p in args.baselines_conf]
    retrieval_paths = [Path(p) for p in args.retrievals]
    out_paths = [Path(p) for p in args.out_jsons]
    if len(baseline_paths) != len(retrieval_paths) or len(baseline_paths) != len(out_paths):
        raise SystemExit("--baselines_conf, --retrievals, --out_jsons must have the same length")

    for base_path, ret_path, out_path in zip(baseline_paths, retrieval_paths, out_paths):
        base = _load_json(base_path)
        ret = _load_json(ret_path)
        base_rows = list(base.get("rows", []))
        ret_rows = list(ret.get("rows", []))
        if not base_rows or not ret_rows:
            raise SystemExit(f"empty rows in {base_path} or {ret_path}")

        id_key = _detect_id_key(base_rows)
        if _detect_id_key(ret_rows) != id_key:
            raise SystemExit(f"id_key mismatch between {base_path} and {ret_path}")

        base_by_id = _align_by_id(base_rows, id_key)
        ret_by_id = _align_by_id(ret_rows, id_key)
        ids = sorted(set(base_by_id) & set(ret_by_id))
        if not ids:
            raise SystemExit(f"no overlapping ids between {base_path} and {ret_path}")

        out_rows: list[dict] = []
        correct = 0
        for i in ids:
            b = base_by_id[i]
            r = ret_by_id[i]
            if args.conf_key not in b:
                raise SystemExit(f"missing conf_key={args.conf_key!r} for id={i} in {base_path}")
            conf = float(b[args.conf_key])
            inject = conf < float(args.threshold) if args.inject_when == "lt" else conf > float(args.threshold)
            chosen = r if inject else b
            ok = bool(chosen.get("ok", False))
            correct += int(ok)
            out_rows.append(
                {
                    id_key: int(i),
                    "pred": chosen.get("pred"),
                    "gt": chosen.get("gt"),
                    "ok": ok,
                    "injected": bool(inject),
                    args.conf_key: conf,
                }
            )

        metrics = {
            "split": str(base.get("metrics", {}).get("split", "")),
            "eval_size": int(len(ids)),
            "accuracy": correct / max(len(ids), 1),
            "gate": {
                "type": "baseline_conf_threshold",
                "conf_key": str(args.conf_key),
                "inject_when": str(args.inject_when),
                "threshold": float(args.threshold),
                "baseline": str(base_path),
                "retrieval": str(ret_path),
            },
        }
        out = {"metrics": metrics, "rows": out_rows}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"out_json": str(out_path), "n": len(ids), "acc": metrics["accuracy"]}))


if __name__ == "__main__":
    main()

