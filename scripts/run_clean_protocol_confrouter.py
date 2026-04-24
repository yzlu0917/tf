from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], *, skip_if_exists: Path | None = None) -> None:
    if skip_if_exists is not None and skip_if_exists.exists():
        print(f"[skip] exists: {skip_if_exists}", flush=True)
        return
    print("[run]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")
    if proc.stdout.strip():
        print(proc.stdout.rstrip(), flush=True)


def _eval_script_for_dataset(dataset: str, *, use_mcqa_logits: bool) -> str:
    ds = str(dataset)
    if bool(use_mcqa_logits) and ds in {"hellaswag", "arc", "openbookqa"}:
        return "scripts/eval_mcqa_logits.py"
    if ds == "svamp":
        return "scripts/eval_svamp.py"
    if ds == "asdiv":
        return "scripts/eval_asdiv.py"
    if ds == "multiarith":
        return "scripts/eval_multiarith.py"
    if ds == "gsm8k":
        return "scripts/eval_gsm8k.py"
    if ds == "arc":
        return "scripts/eval_arc.py"
    if ds == "openbookqa":
        return "scripts/eval_openbookqa.py"
    if ds == "hellaswag":
        return "scripts/eval_hellaswag.py"
    raise ValueError(f"unknown dataset: {dataset}")


def _load_banks_config(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    banks = obj.get("banks")
    if not isinstance(banks, list) or not banks:
        raise SystemExit(f"no banks found in {path}")
    out: list[dict] = []
    for row in banks:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        out.append(dict(row))
    if not out:
        raise SystemExit(f"no valid banks found in {path}")
    return out


def _prompt_format_for_bank(bank: dict, *, rule_format: str, exemplar_format: str) -> str:
    kind = str(bank.get("kind", "rule"))
    if kind == "exemplar":
        return str(exemplar_format)
    return str(rule_format)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["gsm8k", "svamp", "asdiv", "multiarith", "arc", "openbookqa", "hellaswag"])
    parser.add_argument("--dataset_config", type=str, default=None, help="Only used for arc/openbookqa.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--banks_config_json", type=str, required=True)
    parser.add_argument(
        "--use_mcqa_logits",
        action="store_true",
        default=False,
        help="If set and dataset is a MCQA task (hellaswag/arc/openbookqa), use scripts/eval_mcqa_logits.py (no generation) for much faster, more stable evaluation.",
    )

    parser.add_argument("--fit_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--fit_eval_size", type=int, default=100)
    parser.add_argument("--eval_eval_size", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--partition_single_split",
        action="store_true",
        default=False,
        help="If set (or when fit_split==eval_split), run once on that split with eval_size=fit+eval and slice rows into disjoint fit/eval subsets.",
    )

    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--inject_when", type=str, default="lt", choices=["lt", "gt"])
    parser.add_argument("--objective", type=str, default="help_minus_hurt", choices=["accuracy", "accuracy_minus_cost", "help_minus_hurt", "help_minus_hurt_minus_cost"])
    parser.add_argument("--cost_lambda", type=float, default=0.0)
    parser.add_argument("--conf_p_step", type=int, default=5)
    parser.add_argument("--score_p_step", type=int, default=10)
    parser.add_argument("--target_inject_frac", type=float, default=None)

    parser.add_argument("--choose_by_confidence", action="store_true", default=False)
    parser.add_argument("--choose_conf_key", type=str, default=None)
    parser.add_argument("--choose_margin", type=float, default=0.0)
    parser.add_argument(
        "--candidate_log_confidence",
        action="store_true",
        default=False,
        help="If set, also log confidence for candidate (bank) runs. Required for --choose_by_confidence; otherwise optional.",
    )

    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_think_tokens", type=int, default=0)
    parser.add_argument("--force_close_think_bias", type=float, default=8.0)
    parser.add_argument(
        "--digits_only_after_think",
        action="store_true",
        default=False,
        help="If set (math datasets only), restrict tokens after </think> to digits/sign/eos to reduce formatting noise.",
    )

    parser.add_argument("--rule_prompt_format", type=str, default="if_then_v2", choices=["plain", "if_then_v2", "schema_v1"])
    parser.add_argument("--exemplar_prompt_format", type=str, default="exemplar_v1", choices=["plain", "if_then_v2", "exemplar_v1"])

    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="clean")
    parser.add_argument("--skip_existing", action="store_true", default=False)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    banks_cfg_path = Path(args.banks_config_json)
    banks = _load_banks_config(banks_cfg_path)
    bank_names = [str(b["name"]) for b in banks]
    if len(set(bank_names)) != len(bank_names):
        raise SystemExit("duplicate bank names in --banks_config_json")

    eval_script = _eval_script_for_dataset(str(args.dataset), use_mcqa_logits=bool(args.use_mcqa_logits))
    eval_is_mcqa_logits = bool(args.use_mcqa_logits) and str(args.dataset) in {"hellaswag", "arc", "openbookqa"}
    do_partition = bool(args.partition_single_split) or str(args.fit_split) == str(args.eval_split)

    def slice_artifact(*, in_json: Path, start: int, limit: int, out_json: Path) -> None:
        cmd = [
            sys.executable,
            "scripts/slice_eval_artifact.py",
            "--in_json",
            str(in_json),
            "--start",
            str(int(start)),
            "--limit",
            str(int(limit)),
            "--out_json",
            str(out_json),
        ]
        _run(cmd, skip_if_exists=(out_json if args.skip_existing else None))

    def run_eval(*, split: str, eval_size: int, seed: int, out_json: Path, bank: dict | None) -> None:
        if eval_is_mcqa_logits:
            cmd = [
                sys.executable,
                eval_script,
                "--model_path",
                str(args.model_path),
                "--dataset",
                str(args.dataset),
                "--split",
                str(split),
                "--eval_size",
                str(int(eval_size)),
                "--seed",
                str(int(seed)),
            ]
            if str(args.dataset) == "arc":
                cfg = str(args.dataset_config) if args.dataset_config else "ARC-Challenge"
                cmd.extend(["--dataset_config", cfg])
        else:
            cmd = [sys.executable, eval_script, "--model_path", str(args.model_path), "--split", str(split), "--eval_size", str(int(eval_size)), "--seed", str(int(seed))]
            if str(args.dataset) in {"arc", "openbookqa"}:
                cfg = str(args.dataset_config) if args.dataset_config else ("ARC-Challenge" if str(args.dataset) == "arc" else "main")
                cmd.extend(["--dataset_config", cfg])
            cmd.extend(["--max_new_tokens", str(int(args.max_new_tokens))])
            if int(args.max_think_tokens) and int(args.max_think_tokens) > 0:
                cmd.extend(["--max_think_tokens", str(int(args.max_think_tokens))])
                cmd.extend(["--force_close_think_bias", str(float(args.force_close_think_bias))])
            if bool(args.digits_only_after_think) and str(args.dataset) in {"gsm8k", "svamp", "asdiv", "multiarith"}:
                cmd.append("--digits_only_after_think")
            cmd.append("--no_tqdm")
            if bank is None:
                cmd.append("--log_confidence")
            elif args.choose_by_confidence or args.candidate_log_confidence:
                cmd.append("--log_confidence")

        if bank is not None:
            cmd.extend(["--experiences_json", str(bank["experiences_json"])])
            if bank.get("experience_limit") is not None:
                cmd.extend(["--experience_limit", str(int(bank["experience_limit"]))])
            if bank.get("experience_shuffle_seed") is not None:
                cmd.extend(["--experience_shuffle_seed", str(int(bank["experience_shuffle_seed"]))])

            cmd.extend(["--retrieval_top_k", str(int(bank.get("retrieval_top_k", 0)))])
            if bool(bank.get("retrieval_dedup", False)):
                cmd.append("--retrieval_dedup")
            if bool(bank.get("retrieval_tag_filter", False)):
                cmd.append("--retrieval_tag_filter")
            if bool(bank.get("retrieval_trigger_filter", False)):
                cmd.append("--retrieval_trigger_filter")
                cmd.extend(["--retrieval_trigger_filter_mode", str(bank.get("retrieval_trigger_filter_mode", "loose"))])
                if bool(bank.get("retrieval_trigger_backfill", False)):
                    cmd.append("--retrieval_trigger_backfill")
            if bank.get("retrieval_min_score") is not None:
                cmd.extend(["--retrieval_min_score", str(float(bank["retrieval_min_score"]))])
            if bool(bank.get("retrieval_schema_filter", False)):
                cmd.extend(["--schema_filter_mode", str(bank.get("retrieval_schema_filter_mode", "loose"))])
                cmd.extend(["--schema_filter_min_token_len", str(int(bank.get("retrieval_schema_filter_min_token_len", 4)))])

            pf = _prompt_format_for_bank(bank, rule_format=str(args.rule_prompt_format), exemplar_format=str(args.exemplar_prompt_format))
            cmd.extend(["--experience_prompt_format", pf])

        cmd.extend(["--out_json", str(out_json)])
        _run(cmd, skip_if_exists=(out_json if args.skip_existing else None))

    fit_baselines: list[Path] = []
    fit_candidates: dict[str, list[Path]] = {name: [] for name in bank_names}
    eval_baselines: list[Path] = []
    eval_candidates: dict[str, list[Path]] = {name: [] for name in bank_names}

    if do_partition:
        combined_size = int(args.fit_eval_size) + int(args.eval_eval_size)
        if combined_size <= 0:
            raise SystemExit("fit_eval_size + eval_eval_size must be > 0 when partitioning a single split")

        for seed in args.seeds:
            split = str(args.fit_split)
            p_comb = out_dir / f"{args.prefix}_{args.dataset}_{split}_baseline_eval{combined_size}_seed{seed}_conf.combined.json"
            run_eval(split=split, eval_size=combined_size, seed=int(seed), out_json=p_comb, bank=None)

            p_fit = out_dir / f"{args.prefix}_{args.dataset}_{split}_baseline_eval{args.fit_eval_size}_seed{seed}_conf.fit.json"
            p_eval = out_dir / f"{args.prefix}_{args.dataset}_{split}_baseline_eval{args.eval_eval_size}_seed{seed}_conf.holdout.json"
            slice_artifact(in_json=p_comb, start=0, limit=int(args.fit_eval_size), out_json=p_fit)
            slice_artifact(in_json=p_comb, start=int(args.fit_eval_size), limit=int(args.eval_eval_size), out_json=p_eval)
            fit_baselines.append(p_fit)
            eval_baselines.append(p_eval)

            for bank in banks:
                name = str(bank["name"])
                p2_comb = out_dir / f"{args.prefix}_{args.dataset}_{split}_{name}_eval{combined_size}_seed{seed}.combined.json"
                run_eval(split=split, eval_size=combined_size, seed=int(seed), out_json=p2_comb, bank=bank)
                p2_fit = out_dir / f"{args.prefix}_{args.dataset}_{split}_{name}_eval{args.fit_eval_size}_seed{seed}.fit.json"
                p2_eval = out_dir / f"{args.prefix}_{args.dataset}_{split}_{name}_eval{args.eval_eval_size}_seed{seed}.holdout.json"
                slice_artifact(in_json=p2_comb, start=0, limit=int(args.fit_eval_size), out_json=p2_fit)
                slice_artifact(in_json=p2_comb, start=int(args.fit_eval_size), limit=int(args.eval_eval_size), out_json=p2_eval)
                fit_candidates[name].append(p2_fit)
                eval_candidates[name].append(p2_eval)
    else:
        # 1) Generate baseline + candidate runs (fit split).
        for seed in args.seeds:
            p = out_dir / f"{args.prefix}_{args.dataset}_{args.fit_split}_baseline_eval{args.fit_eval_size}_seed{seed}_conf.json"
            run_eval(split=str(args.fit_split), eval_size=int(args.fit_eval_size), seed=int(seed), out_json=p, bank=None)
            fit_baselines.append(p)

            for bank in banks:
                name = str(bank["name"])
                p2 = out_dir / f"{args.prefix}_{args.dataset}_{args.fit_split}_{name}_eval{args.fit_eval_size}_seed{seed}.json"
                run_eval(split=str(args.fit_split), eval_size=int(args.fit_eval_size), seed=int(seed), out_json=p2, bank=bank)
                fit_candidates[name].append(p2)

    # 2) Fit training-free conf router policy on fit split.
    policy_json = out_dir / f"{args.prefix}_fit_confrouter_{args.dataset}_{args.fit_split}_{args.objective}.json"
    grid_csv = out_dir / f"{args.prefix}_fit_confrouter_{args.dataset}_{args.fit_split}_{args.objective}_grid.csv"
    cmd_fit = [
        sys.executable,
        "scripts/fit_conf_router_policy.py",
        "--dataset",
        str(args.dataset),
        "--split",
        str(args.fit_split),
        "--banks_config_json",
        str(banks_cfg_path),
        "--baseline_jsons",
        *[str(p) for p in fit_baselines],
        "--conf_key",
        str(args.conf_key),
        "--inject_when",
        str(args.inject_when),
        "--conf_p_step",
        str(int(args.conf_p_step)),
        "--score_p_step",
        str(int(args.score_p_step)),
        "--cost_lambda",
        str(float(args.cost_lambda)),
        "--objective",
        str(args.objective),
        "--out_policy_json",
        str(policy_json),
        "--out_grid_csv",
        str(grid_csv),
    ]
    if str(args.dataset) in {"arc", "openbookqa"}:
        if args.dataset_config:
            cmd_fit.extend(["--dataset_config", str(args.dataset_config)])
    if args.target_inject_frac is not None:
        cmd_fit.extend(["--target_inject_frac", str(float(args.target_inject_frac))])
    if args.choose_by_confidence:
        cmd_fit.append("--choose_by_confidence")
        if args.choose_conf_key:
            cmd_fit.extend(["--choose_conf_key", str(args.choose_conf_key)])
        cmd_fit.extend(["--choose_margin", str(float(args.choose_margin))])
    for name in bank_names:
        cmd_fit.extend(["--candidate", name, *[str(p) for p in fit_candidates[name]]])
    _run(cmd_fit, skip_if_exists=(policy_json if args.skip_existing else None))

    # 3) Generate baseline + candidate runs (eval split) if not already prepared by partitioning.
    if not do_partition:
        eval_baselines = []
        eval_candidates = {name: [] for name in bank_names}
        for seed in args.seeds:
            p = out_dir / f"{args.prefix}_{args.dataset}_{args.eval_split}_baseline_eval{args.eval_eval_size}_seed{seed}_conf.json"
            run_eval(split=str(args.eval_split), eval_size=int(args.eval_eval_size), seed=int(seed), out_json=p, bank=None)
            eval_baselines.append(p)
            for bank in banks:
                name = str(bank["name"])
                p2 = out_dir / f"{args.prefix}_{args.dataset}_{args.eval_split}_{name}_eval{args.eval_eval_size}_seed{seed}.json"
                run_eval(split=str(args.eval_split), eval_size=int(args.eval_eval_size), seed=int(seed), out_json=p2, bank=bank)
                eval_candidates[name].append(p2)

    # 4) Offline evaluate fitted policy on eval split.
    eval_json = out_dir / f"{args.prefix}_eval_confrouter_{args.dataset}_{args.eval_split}_{args.objective}.json"
    cmd_eval = [
        sys.executable,
        "scripts/eval_conf_router_policy_offline.py",
        "--dataset",
        str(args.dataset),
        "--split",
        str(args.eval_split),
        "--policy_json",
        str(policy_json),
        "--baseline_jsons",
        *[str(p) for p in eval_baselines],
        "--out_json",
        str(eval_json),
    ]
    if str(args.dataset) in {"arc", "openbookqa"}:
        if args.dataset_config:
            cmd_eval.extend(["--dataset_config", str(args.dataset_config)])
    for name in bank_names:
        cmd_eval.extend(["--candidate", name, *[str(p) for p in eval_candidates[name]]])
    _run(cmd_eval, skip_if_exists=(eval_json if args.skip_existing else None))

    print(json.dumps({"policy_json": str(policy_json), "eval_json": str(eval_json), "grid_csv": str(grid_csv)}, indent=2))


if __name__ == "__main__":
    main()
