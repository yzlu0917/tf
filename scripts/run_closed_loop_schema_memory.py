from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunResult:
    path: Path
    accuracy: float | None
    inject_frac: float | None

    @property
    def calls_per_query(self) -> float | None:
        if self.inject_frac is None:
            return None
        return 1.0 + float(self.inject_frac)


_DATASET_SCRIPTS: dict[str, tuple[str, str]] = {
    "svamp": ("scripts/eval_svamp.py", "scripts/eval_svamp_conf_gate.py"),
    "gsm8k": ("scripts/eval_gsm8k.py", "scripts/eval_gsm8k_conf_gate.py"),
    "asdiv": ("scripts/eval_asdiv.py", "scripts/eval_asdiv_conf_gate.py"),
    "multiarith": ("scripts/eval_multiarith.py", "scripts/eval_multiarith_conf_gate.py"),
}

_DATASET_DOMAIN: dict[str, str] = {
    "svamp": "math word problems",
    "gsm8k": "math word problems",
    "asdiv": "math word problems",
    "multiarith": "math word problems",
}


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")
    if proc.stdout.strip():
        print(proc.stdout.rstrip(), flush=True)


def _read_run(path: Path) -> RunResult:
    obj = json.loads(path.read_text(encoding="utf-8"))
    metrics = obj.get("metrics") if isinstance(obj, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    acc = metrics.get("accuracy")
    inj = metrics.get("inject_frac")
    try:
        acc_f = float(acc) if acc is not None else None
    except Exception:
        acc_f = None
    try:
        inj_f = float(inj) if inj is not None else None
    except Exception:
        inj_f = None
    return RunResult(path=path, accuracy=acc_f, inject_frac=inj_f)


def _baseline_eval(
    *,
    dataset: str,
    model_path: str,
    split: str,
    eval_size: int,
    seed: int,
    max_new_tokens: int,
    max_think_tokens: int,
    force_close_think_bias: float,
    digits_only_after_think: bool,
    out_json: Path,
) -> RunResult:
    eval_script, _ = _DATASET_SCRIPTS[dataset]
    cmd = [
        sys.executable,
        eval_script,
        "--model_path",
        str(model_path),
        "--split",
        str(split),
        "--eval_size",
        str(int(eval_size)),
        "--seed",
        str(int(seed)),
        "--max_new_tokens",
        str(int(max_new_tokens)),
        "--log_confidence",
        "--out_json",
        str(out_json),
    ]
    if int(max_think_tokens) > 0:
        cmd += ["--max_think_tokens", str(int(max_think_tokens)), "--force_close_think_bias", str(float(force_close_think_bias))]
    if digits_only_after_think:
        cmd.append("--digits_only_after_think")
    _run(cmd)
    return _read_run(out_json)


def _conf_gate_eval(
    *,
    dataset: str,
    model_path: str,
    split: str,
    eval_size: int,
    seed: int,
    max_new_tokens: int,
    max_think_tokens: int,
    force_close_think_bias: float,
    digits_only_after_think: bool,
    baseline_conf_json: Path,
    conf_key: str,
    conf_percentile: float,
    inject_when: str,
    experiences_json: Path,
    retrieval_top_k: int,
    max_exps: int,
    experience_prompt_format: str,
    retrieval_dedup: bool,
    schema_filter_mode: str,
    out_json: Path,
) -> RunResult:
    _, gate_script = _DATASET_SCRIPTS[dataset]
    cmd = [
        sys.executable,
        gate_script,
        "--model_path",
        str(model_path),
        "--split",
        str(split),
        "--eval_size",
        str(int(eval_size)),
        "--seed",
        str(int(seed)),
        "--max_new_tokens",
        str(int(max_new_tokens)),
        "--baseline_conf_json",
        str(baseline_conf_json),
        "--conf_key",
        str(conf_key),
        "--conf_percentile",
        str(float(conf_percentile)),
        "--inject_when",
        str(inject_when),
        "--experiences_json",
        str(experiences_json),
        "--retrieval_top_k",
        str(int(retrieval_top_k)),
        "--max_exps",
        str(int(max_exps)),
        "--experience_prompt_format",
        str(experience_prompt_format),
        "--schema_filter_mode",
        str(schema_filter_mode),
        "--out_json",
        str(out_json),
    ]
    if retrieval_dedup:
        cmd.append("--retrieval_dedup")
    if int(max_think_tokens) > 0:
        cmd += ["--max_think_tokens", str(int(max_think_tokens)), "--force_close_think_bias", str(float(force_close_think_bias))]
    if digits_only_after_think:
        cmd.append("--digits_only_after_think")
    _run(cmd)
    return _read_run(out_json)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="svamp", choices=sorted(_DATASET_SCRIPTS.keys()))
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--train_eval_size", type=int, default=100)
    parser.add_argument("--eval_eval_size", type=int, default=200)
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated seeds.")

    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_think_tokens", type=int, default=0)
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument("--digits_only_after_think", action="store_true", default=False)

    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--conf_percentile_train", type=float, default=85.0)
    parser.add_argument("--conf_percentile_eval", type=float, default=35.0)

    parser.add_argument("--retrieval_top_k", type=int, default=5)
    parser.add_argument("--max_exps", type=int, default=5)
    parser.add_argument("--experience_prompt_format", type=str, default="schema_v1", choices=["plain", "if_then_v2", "schema_v1"])
    parser.add_argument("--retrieval_dedup", action="store_true", default=True)
    parser.add_argument("--schema_filter_mode", type=str, default="off", choices=["off", "loose", "strict"])

    parser.add_argument("--raw_experiences_json", type=str, default="artifacts/exp_lib_raw_big_x20.json")
    parser.add_argument("--curated_experiences_json", type=str, default=None)
    parser.add_argument("--refined_experiences_json", type=str, default=None)
    parser.add_argument("--skip_curate", action="store_true", default=False)
    parser.add_argument("--skip_refine", action="store_true", default=False)

    parser.add_argument("--curator_profile", type=str, default=None, help="Required unless --skip_curate and --skip_refine.")
    parser.add_argument("--curator_config", type=str, default="config.yaml")
    parser.add_argument("--experience_spec", type=str, default="rule_general_v1")
    parser.add_argument("--experience_spec_config", type=str, default="configs/experience_specs.yaml")

    parser.add_argument("--refine_report_json", type=str, default=None)
    parser.add_argument("--refine_min_expos", type=int, default=10)
    parser.add_argument("--refine_min_hurt", type=int, default=1)
    parser.add_argument("--refine_min_hurt_minus_help", type=int, default=1)
    parser.add_argument("--refine_top_toxic", type=int, default=8)
    parser.add_argument("--refine_top_helpful", type=int, default=6)
    parser.add_argument("--refine_max_ops", type=int, default=12)
    parser.add_argument("--refine_max_words", type=int, default=32)
    parser.add_argument("--refine_restrict_ops_to_selected", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refine_allow_add", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = str(args.dataset)
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds is empty")

    domain = _DATASET_DOMAIN.get(dataset, "reasoning tasks")

    raw_json = Path(args.raw_experiences_json)
    curated_json = Path(args.curated_experiences_json) if args.curated_experiences_json else out_dir / "curated_schema.json"
    refined_json = Path(args.refined_experiences_json) if args.refined_experiences_json else out_dir / "refined_schema.json"
    refine_report_json = (
        Path(args.refine_report_json) if args.refine_report_json else out_dir / f"{dataset}_refine_report.json"
    )

    if (not args.skip_curate or not args.skip_refine) and not args.curator_profile:
        raise SystemExit("--curator_profile is required unless both --skip_curate and --skip_refine are set")

    if not args.skip_curate:
        _run(
            [
                sys.executable,
                "scripts/curate_experiences_remote.py",
                "--in_json",
                str(raw_json),
                "--out_json",
                str(curated_json),
                "--domain",
                str(domain),
                "--curator_profile",
                str(args.curator_profile),
                "--curator_config",
                str(args.curator_config),
                "--experience_spec",
                str(args.experience_spec),
                "--experience_spec_config",
                str(args.experience_spec_config),
            ]
        )

    # Evidence on train split (baseline + conf gate) -> refine schema memory.
    base_train: list[Path] = []
    gate_train: list[Path] = []
    for seed in seeds:
        base_path = out_dir / f"{dataset}_baseline_{args.train_split}_eval{int(args.train_eval_size)}_seed{seed}_conf.json"
        gate_path = out_dir / f"{dataset}_gate_{args.train_split}_eval{int(args.train_eval_size)}_seed{seed}_p{int(args.conf_percentile_train)}.json"
        _baseline_eval(
            dataset=dataset,
            model_path=str(args.model_path),
            split=str(args.train_split),
            eval_size=int(args.train_eval_size),
            seed=int(seed),
            max_new_tokens=int(args.max_new_tokens),
            max_think_tokens=int(args.max_think_tokens),
            force_close_think_bias=float(args.force_close_think_bias),
            digits_only_after_think=bool(args.digits_only_after_think),
            out_json=base_path,
        )
        _conf_gate_eval(
            dataset=dataset,
            model_path=str(args.model_path),
            split=str(args.train_split),
            eval_size=int(args.train_eval_size),
            seed=int(seed),
            max_new_tokens=int(args.max_new_tokens),
            max_think_tokens=int(args.max_think_tokens),
            force_close_think_bias=float(args.force_close_think_bias),
            digits_only_after_think=bool(args.digits_only_after_think),
            baseline_conf_json=base_path,
            conf_key=str(args.conf_key),
            conf_percentile=float(args.conf_percentile_train),
            inject_when=str(args.inject_when),
            experiences_json=curated_json,
            retrieval_top_k=int(args.retrieval_top_k),
            max_exps=int(args.max_exps),
            experience_prompt_format=str(args.experience_prompt_format),
            retrieval_dedup=bool(args.retrieval_dedup),
            schema_filter_mode=str(args.schema_filter_mode),
            out_json=gate_path,
        )
        base_train.append(base_path)
        gate_train.append(gate_path)

    if not args.skip_refine:
        cmd = [
            sys.executable,
            "scripts/refine_schema_memory_remote.py",
            "--dataset",
            str(dataset),
            "--split",
            str(args.train_split),
            "--domain",
            str(domain),
            "--experiences_json",
            str(curated_json),
            "--out_json",
            str(refined_json),
            "--out_report_json",
            str(refine_report_json),
            "--min_expos",
            str(int(args.refine_min_expos)),
            "--min_hurt",
            str(int(args.refine_min_hurt)),
            "--min_hurt_minus_help",
            str(int(args.refine_min_hurt_minus_help)),
            "--top_toxic",
            str(int(args.refine_top_toxic)),
            "--top_helpful",
            str(int(args.refine_top_helpful)),
            "--max_ops",
            str(int(args.refine_max_ops)),
            "--max_words",
            str(int(args.refine_max_words)),
            ("--restrict_ops_to_selected" if bool(args.refine_restrict_ops_to_selected) else "--no-restrict_ops_to_selected"),
            ("--allow_add" if bool(args.refine_allow_add) else "--no-allow_add"),
            "--curator_profile",
            str(args.curator_profile),
            "--curator_config",
            str(args.curator_config),
            "--experience_spec",
            str(args.experience_spec),
            "--experience_spec_config",
            str(args.experience_spec_config),
        ]
        for b, g in zip(base_train, gate_train, strict=True):
            cmd += ["--baseline_conf_json", str(b), "--conf_gate_json", str(g)]
        _run(cmd)

    # Evaluate on eval split: baseline + gated injection with curated vs refined.
    summary: dict = {"dataset": dataset, "train_split": str(args.train_split), "eval_split": str(args.eval_split), "seeds": seeds, "runs": []}
    summary["memory"] = {
        "raw_experiences_json": str(raw_json),
        "curated_experiences_json": str(curated_json),
        "refined_experiences_json": (str(refined_json) if refined_json.exists() else None),
        "refine_report_json": (str(refine_report_json) if refine_report_json.exists() else None),
        "experience_spec": str(args.experience_spec),
        "experience_spec_config": str(args.experience_spec_config),
    }
    summary["refine"] = {
        "min_expos": int(args.refine_min_expos),
        "min_hurt": int(args.refine_min_hurt),
        "min_hurt_minus_help": int(args.refine_min_hurt_minus_help),
        "top_toxic": int(args.refine_top_toxic),
        "top_helpful": int(args.refine_top_helpful),
        "max_ops": int(args.refine_max_ops),
        "max_words": int(args.refine_max_words),
        "restrict_ops_to_selected": bool(args.refine_restrict_ops_to_selected),
        "allow_add": bool(args.refine_allow_add),
    }
    for seed in seeds:
        base_eval_path = out_dir / f"{dataset}_baseline_{args.eval_split}_eval{int(args.eval_eval_size)}_seed{seed}_conf.json"
        base_eval = _baseline_eval(
            dataset=dataset,
            model_path=str(args.model_path),
            split=str(args.eval_split),
            eval_size=int(args.eval_eval_size),
            seed=int(seed),
            max_new_tokens=int(args.max_new_tokens),
            max_think_tokens=int(args.max_think_tokens),
            force_close_think_bias=float(args.force_close_think_bias),
            digits_only_after_think=bool(args.digits_only_after_think),
            out_json=base_eval_path,
        )

        curated_gate_path = out_dir / f"{dataset}_gate_{args.eval_split}_eval{int(args.eval_eval_size)}_seed{seed}_curated_p{int(args.conf_percentile_eval)}.json"
        curated_gate = _conf_gate_eval(
            dataset=dataset,
            model_path=str(args.model_path),
            split=str(args.eval_split),
            eval_size=int(args.eval_eval_size),
            seed=int(seed),
            max_new_tokens=int(args.max_new_tokens),
            max_think_tokens=int(args.max_think_tokens),
            force_close_think_bias=float(args.force_close_think_bias),
            digits_only_after_think=bool(args.digits_only_after_think),
            baseline_conf_json=base_eval_path,
            conf_key=str(args.conf_key),
            conf_percentile=float(args.conf_percentile_eval),
            inject_when=str(args.inject_when),
            experiences_json=curated_json,
            retrieval_top_k=int(args.retrieval_top_k),
            max_exps=int(args.max_exps),
            experience_prompt_format=str(args.experience_prompt_format),
            retrieval_dedup=bool(args.retrieval_dedup),
            schema_filter_mode=str(args.schema_filter_mode),
            out_json=curated_gate_path,
        )

        refined_gate = None
        if refined_json.exists():
            refined_gate_path = out_dir / f"{dataset}_gate_{args.eval_split}_eval{int(args.eval_eval_size)}_seed{seed}_refined_p{int(args.conf_percentile_eval)}.json"
            refined_gate = _conf_gate_eval(
                dataset=dataset,
                model_path=str(args.model_path),
                split=str(args.eval_split),
                eval_size=int(args.eval_eval_size),
                seed=int(seed),
                max_new_tokens=int(args.max_new_tokens),
                max_think_tokens=int(args.max_think_tokens),
                force_close_think_bias=float(args.force_close_think_bias),
                digits_only_after_think=bool(args.digits_only_after_think),
                baseline_conf_json=base_eval_path,
                conf_key=str(args.conf_key),
                conf_percentile=float(args.conf_percentile_eval),
                inject_when=str(args.inject_when),
                experiences_json=refined_json,
                retrieval_top_k=int(args.retrieval_top_k),
                max_exps=int(args.max_exps),
                experience_prompt_format=str(args.experience_prompt_format),
                retrieval_dedup=bool(args.retrieval_dedup),
                schema_filter_mode=str(args.schema_filter_mode),
                out_json=refined_gate_path,
            )

        summary["runs"].append(
            {
                "seed": int(seed),
                "baseline": {"path": str(base_eval.path), "accuracy": base_eval.accuracy},
                "curated_gate": {
                    "path": str(curated_gate.path),
                    "accuracy": curated_gate.accuracy,
                    "inject_frac": curated_gate.inject_frac,
                    "calls_per_query": curated_gate.calls_per_query,
                },
                "refined_gate": (
                    None
                    if refined_gate is None
                    else {
                        "path": str(refined_gate.path),
                        "accuracy": refined_gate.accuracy,
                        "inject_frac": refined_gate.inject_frac,
                        "calls_per_query": refined_gate.calls_per_query,
                    }
                ),
            }
        )

    out_summary = out_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "summary_json": str(out_summary)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
