from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def _parse_int_list(spec: str) -> list[int]:
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    return [int(p) for p in parts]


@dataclass(frozen=True)
class ExistingMetrics:
    eval_size: int
    accuracy: float | None


def _read_existing_metrics(path: Path) -> ExistingMetrics | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return None
    try:
        n = int(metrics.get("eval_size"))
    except Exception:
        return None
    acc = metrics.get("accuracy")
    try:
        acc_val = float(acc) if acc is not None else None
    except Exception:
        acc_val = None
    return ExistingMetrics(eval_size=n, accuracy=acc_val)


def _run_one(cmd: list[str], *, out_json: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as f:
        f.write("[cmd] " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise SystemExit(f"command failed (code={proc.returncode}): {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--experiences_json", type=str, required=True)
    parser.add_argument("--dataset_config", type=str, default="ARC-Challenge")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])
    parser.add_argument("--eval_size", type=int, default=200)
    parser.add_argument(
        "--stop_after_eval_size",
        type=int,
        default=0,
        help=(
            "If >0, only run each (L,seed) until the output JSON contains at least this many examples, "
            "even if --eval_size is larger. Useful for preemption-friendly chunking via --resume."
        ),
    )
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--library_sizes", type=str, default="25,50,100,200,400")
    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument("--retrieval_dedup", action="store_true", default=False)
    parser.add_argument("--save_every", type=int, default=20)
    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=1,
        help="Maximum number of eval jobs to run concurrently (default: 1).",
    )
    parser.add_argument("--tqdm", action="store_true", default=False, help="Enable tqdm progress bars (default: off).")
    parser.add_argument("--cuda_visible_devices", type=str, default="0")
    parser.add_argument(
        "--out_template",
        type=str,
        default="artifacts/arc_challenge_retrieval5_rawbig_x20_L{L}_seed{seed}_eval{eval_size}_dedup.json",
        help="Output JSON template with {L}, {seed}, {eval_size}.",
    )
    parser.add_argument(
        "--log_template",
        type=str,
        default="artifacts/arc_challenge_retrieval5_rawbig_x20_L{L}_seed{seed}_eval{eval_size}_dedup.runlog",
        help="Runlog template with {L}, {seed}, {eval_size}.",
    )
    parser.add_argument("--dry_run", action="store_true", default=False)
    args = parser.parse_args()

    seeds = _parse_int_list(args.seeds)
    sizes = _parse_int_list(args.library_sizes)
    if not seeds:
        raise SystemExit("empty --seeds")
    if not sizes:
        raise SystemExit("empty --library_sizes")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)

    stop_after = int(args.stop_after_eval_size)
    target_eval_size = min(int(args.eval_size), stop_after) if stop_after > 0 else int(args.eval_size)
    if target_eval_size <= 0:
        raise SystemExit(f"invalid target eval size: {target_eval_size}")

    max_concurrent = int(args.max_concurrent)
    if max_concurrent <= 0:
        raise SystemExit(f"--max_concurrent must be >=1, got {max_concurrent}")

    jobs: list[tuple[list[str], Path, Path]] = []
    for L in sizes:
        for seed in seeds:
            out_json = Path(str(args.out_template).format(L=L, seed=seed, eval_size=int(args.eval_size)))
            log_path = Path(str(args.log_template).format(L=L, seed=seed, eval_size=int(args.eval_size)))

            existing = _read_existing_metrics(out_json)
            if existing is not None and int(existing.eval_size) >= int(target_eval_size):
                print(
                    json.dumps(
                        {
                            "skip": str(out_json),
                            "eval_size": existing.eval_size,
                            "accuracy": existing.accuracy,
                            "target_eval_size": target_eval_size,
                        }
                    )
                )
                continue

            current_n = int(existing.eval_size) if existing is not None else 0
            if stop_after > 0:
                max_steps = int(target_eval_size) - int(current_n)
                if max_steps <= 0:
                    print(json.dumps({"skip": str(out_json), "eval_size": current_n, "target_eval_size": target_eval_size}))
                    continue
            else:
                max_steps = 0

            cmd = [
                sys.executable,
                "scripts/eval_arc.py",
                "--model_path",
                str(args.model_path),
                "--dataset_config",
                str(args.dataset_config),
                "--split",
                str(args.split),
                "--eval_size",
                str(int(args.eval_size)),
                "--seed",
                str(int(seed)),
                "--experiences_json",
                str(args.experiences_json),
                "--experience_limit",
                str(int(L)),
                "--retrieval_top_k",
                str(int(args.retrieval_top_k)),
                "--out_json",
                str(out_json),
                "--resume",
                "--save_every",
                str(int(args.save_every)),
            ]
            if max_steps and int(max_steps) > 0:
                cmd.extend(["--max_steps", str(int(max_steps))])
            if args.retrieval_dedup:
                cmd.append("--retrieval_dedup")
            if not args.tqdm:
                cmd.append("--no_tqdm")

            print(
                json.dumps(
                    {"run": str(out_json), "seed": seed, "L": L, "target_eval_size": target_eval_size, "max_steps": max_steps}
                )
            )
            if args.dry_run:
                print(" ".join(cmd))
                continue
            jobs.append((cmd, out_json, log_path))

    if args.dry_run:
        return
    if max_concurrent == 1:
        for cmd, out_json, log_path in jobs:
            _run_one(cmd, out_json=out_json, log_path=log_path)
        return

    running: list[tuple[subprocess.Popen, Path, Path, object]] = []
    i = 0
    while i < len(jobs) or running:
        while i < len(jobs) and len(running) < max_concurrent:
            cmd, out_json, log_path = jobs[i]
            i += 1
            log_path.parent.mkdir(parents=True, exist_ok=True)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            f = log_path.open("w", encoding="utf-8")
            f.write("[cmd] " + " ".join(cmd) + "\n")
            f.flush()
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            running.append((proc, out_json, log_path, f))

        still: list[tuple[subprocess.Popen, Path, Path, object]] = []
        for proc, out_json, log_path, f in running:
            rc = proc.poll()
            if rc is None:
                still.append((proc, out_json, log_path, f))
                continue
            try:
                f.flush()
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
            if rc != 0:
                raise SystemExit(f"command failed (code={rc}): {out_json} (see {log_path})")
        running = still
        time.sleep(0.2)


if __name__ == "__main__":
    main()

