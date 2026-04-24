from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _fmt_margin(m: float) -> str:
    s = f"{float(m):.4f}"
    s = s.rstrip("0").rstrip(".")
    return s if s else "0"


def _load_gate_threshold(path: str) -> float:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    v = obj.get("gate_threshold")
    if v is None:
        raise ValueError(f"gate_threshold missing in {path}")
    return float(v)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="svamp", choices=["svamp", "asdiv", "multiarith", "gsm8k"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--eval_size", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    parser.add_argument("--reference_gate_jsons", type=str, nargs="*", default=None)
    parser.add_argument("--fit_size", type=int, default=24)
    parser.add_argument("--fit_seed", type=int, default=0)
    parser.add_argument("--gate_percentile", type=float, default=35.0)
    parser.add_argument("--max_steps", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--retrieval_top_k", type=int, default=3)
    parser.add_argument("--schema_filter_mode", type=str, default="loose", choices=["off", "loose", "strict"])
    parser.add_argument("--schema_filter_min_token_len", type=int, default=4)
    parser.add_argument("--bank_selector_mode", type=str, default="legacy", choices=["legacy", "score_prior"])
    parser.add_argument("--exemplar_stuck_only", action="store_true", default=False)
    parser.add_argument("--exemplar_score_scale", type=float, default=1.0)
    parser.add_argument("--min_bank_score", type=float, default=0.0)
    parser.add_argument("--bank_score_margin", type=float, default=0.0)
    parser.add_argument("--rule_experiences_json", type=str, default=None)
    parser.add_argument("--exemplar_experiences_json", type=str, default=None)
    parser.add_argument("--error_experiences_json", type=str, default=None)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    seeds = [int(s) for s in list(args.seeds or [])]
    margins = [float(m) for m in list(args.margins or [])]
    if not seeds:
        raise SystemExit("empty --seeds")
    if not margins:
        raise SystemExit("empty --margins")

    gate_by_seed: dict[int, float] = {}
    refs = list(args.reference_gate_jsons or [])
    if refs:
        if len(refs) != len(seeds):
            raise SystemExit("--reference_gate_jsons must match --seeds length")
        for s, p in zip(seeds, refs, strict=True):
            gate_by_seed[int(s)] = _load_gate_threshold(str(p))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for margin in margins:
            out_json = out_dir / f"{args.tag}_seed{seed}_m{_fmt_margin(margin)}.json"
            cmd = [
                "python",
                "scripts/eval_math_agent_conf_gate.py",
                "--model_path",
                str(args.model_path),
                "--dataset",
                str(args.dataset),
                "--split",
                str(args.split),
                "--eval_size",
                str(int(args.eval_size)),
                "--seed",
                str(int(seed)),
                "--fit_size",
                str(int(args.fit_size)),
                "--fit_seed",
                str(int(args.fit_seed)),
                "--gate_percentile",
                str(float(args.gate_percentile)),
                "--accept_margin",
                str(float(margin)),
                "--max_steps",
                str(int(args.max_steps)),
                "--max_new_tokens",
                str(int(args.max_new_tokens)),
                "--retrieval_top_k",
                str(int(args.retrieval_top_k)),
                "--schema_filter_mode",
                str(args.schema_filter_mode),
                "--schema_filter_min_token_len",
                str(int(args.schema_filter_min_token_len)),
                "--bank_selector_mode",
                str(args.bank_selector_mode),
                "--exemplar_score_scale",
                str(float(args.exemplar_score_scale)),
                "--min_bank_score",
                str(float(args.min_bank_score)),
                "--bank_score_margin",
                str(float(args.bank_score_margin)),
                "--out_json",
                str(out_json),
            ]
            if args.exemplar_stuck_only:
                cmd += ["--exemplar_stuck_only"]
            if args.rule_experiences_json:
                cmd += ["--rule_experiences_json", str(args.rule_experiences_json)]
            if args.exemplar_experiences_json:
                cmd += ["--exemplar_experiences_json", str(args.exemplar_experiences_json)]
            if args.error_experiences_json:
                cmd += ["--error_experiences_json", str(args.error_experiences_json)]
            if int(seed) in gate_by_seed:
                cmd += ["--gate_threshold", str(float(gate_by_seed[int(seed)]))]

            print("RUN", " ".join(cmd))
            subprocess.run(cmd, check=True)

            try:
                obj = json.loads(out_json.read_text(encoding="utf-8"))
                summary = obj.get("summary") or {}
                print(
                    json.dumps(
                        {
                            "seed": int(seed),
                            "margin": float(margin),
                            "delta_acc": summary.get("delta_acc"),
                            "delta_calls_per_q": summary.get("delta_calls_per_q"),
                            "help_minus_hurt": summary.get("help_minus_hurt"),
                        },
                        ensure_ascii=False,
                    )
                )
            except Exception:
                pass


if __name__ == "__main__":
    main()
