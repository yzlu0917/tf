from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _jsonl_pass1(path: Path) -> tuple[int, int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [r for r in rows if r.get("trajectories")]
    correct = int(sum(float(r.get("reward", 0) or 0) > 0 for r in done))
    return len(done), correct


def _json_result(path: Path) -> tuple[int, int]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    n = int(obj.get("eval_size") or len(obj.get("rows") or []))
    correct = int(obj.get("correct") or 0)
    return n, correct


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official_nomem_jsonl", type=str, required=True)
    parser.add_argument("--official_tfgrpo_jsonl", type=str, required=True)
    parser.add_argument("--official_ourmemory_jsonl", type=str, required=True)
    parser.add_argument("--official_fresh_tfgrpo_jsonl", type=str, default="")
    parser.add_argument("--grown_memory_jsonl", type=str, default="")
    parser.add_argument("--auto7_jsonl", type=str, default="")
    parser.add_argument("--hybrid_jsonl", type=str, default="")
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    rows = []
    candidates = [
        ("official_nomem", "official_youtu_tfgrpo", "Official agentic math path, no memory", args.official_nomem_jsonl),
        ("official_tfgrpo", "official_youtu_tfgrpo", "Official agentic math path, official TFGRPO memory", args.official_tfgrpo_jsonl),
        ("official_our_curated", "official_youtu_tfgrpo_plus_our_memory", "Official agentic math path, our curated AIME memory", args.official_ourmemory_jsonl),
    ]
    if args.official_fresh_tfgrpo_jsonl:
        candidates.append(
            (
                "official_tfgrpo_fresh_aime24",
                "official_youtu_tfgrpo_retrained",
                "Official agentic math path, freshly retrained official TFGRPO memory on AIME24",
                args.official_fresh_tfgrpo_jsonl,
            )
        )
    if args.grown_memory_jsonl:
        candidates.append(
            (
                "grown_memory",
                "official_youtu_solver_plus_grown_memory",
                "Official agentic math path, grown AIME memory from mixed correct/wrong rollouts",
                args.grown_memory_jsonl,
            )
        )
    if args.auto7_jsonl:
        candidates.append(
            (
                "auto7_memory",
                "official_youtu_solver_plus_auto_selected_memory",
                "Official agentic math path, auto-selected 7-rule memory",
                args.auto7_jsonl,
            )
        )
    if args.hybrid_jsonl:
        candidates.append(
            (
                "hybrid_auto8_memory",
                "official_youtu_solver_plus_hybrid_memory",
                "Official agentic math path, hybrid memory with official seed plus our structured rules",
                args.hybrid_jsonl,
            )
        )

    for run, src, note, path_str in candidates:
        p = Path(path_str)
        n, correct = _jsonl_pass1(p)
        acc = (correct / n) if n > 0 else 0.0
        rows.append(
            {
                "run": run,
                "source": src,
                "eval_n": str(n),
                "correct": str(correct),
                "accuracy": f"{acc:.4f}",
                "note": note,
            }
        )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "source", "eval_n", "correct", "accuracy", "note"])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(json.dumps({"out_csv": str(out_path), "rows": len(rows)}))


if __name__ == "__main__":
    main()
