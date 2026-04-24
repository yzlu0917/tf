from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    in_path = Path(args.in_json)
    obj = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise SystemExit(f"expected dict JSON: {in_path}")
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise SystemExit(f"missing rows list in: {in_path}")
    metrics = obj.get("metrics")
    if not isinstance(metrics, dict):
        raise SystemExit(f"missing metrics dict in: {in_path}")

    start = max(0, int(args.start))
    limit = max(0, int(args.limit))
    end = min(len(rows), start + limit)
    if start >= len(rows) and len(rows) > 0:
        raise SystemExit(f"--start {start} out of range for rows={len(rows)}")
    sliced = list(rows[start:end])

    ok_vals = [1 for r in sliced if bool((r or {}).get("ok"))]
    acc = (sum(ok_vals) / max(len(sliced), 1)) if sliced else 0.0

    out_metrics = dict(metrics)
    out_metrics["eval_size"] = int(len(sliced))
    out_metrics["accuracy"] = float(acc)
    out_metrics["parent_json"] = str(in_path)
    out_metrics["row_slice"] = {"start": int(start), "end": int(end)}

    out_obj = {"metrics": out_metrics, "rows": sliced}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

