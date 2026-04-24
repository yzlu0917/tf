from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_jsonl", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--max_examples", type=int, default=16)
    args = parser.parse_args()

    rows = []
    for line in Path(args.in_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if float(row.get("reward", 0.0)) <= 0:
            continue
        problem = str(row.get("problem") or "").strip()
        groundtruth = str(row.get("groundtruth") or "").strip()
        response = str(row.get("response") or "").strip()
        if not problem or not groundtruth or not response:
            continue
        rows.append(
            {
                "text": f"EXAMPLE: Problem: {problem}\nWorked solution:\n{response}\nFinal answer: {groundtruth}",
                "source": {
                    "origin": "aime24_external_rollout",
                    "problem": problem[:200],
                },
                "kind": "exemplar",
                "meta": {"origin": "aime24_external_correct_rollout"},
            }
        )
        if len(rows) >= int(args.max_examples):
            break

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out_json": str(out_path), "n": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
