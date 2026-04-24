from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _slice_artifact(*, in_path: Path, start: int, limit: int, out_path: Path) -> None:
    obj = _load_json(in_path)
    rows = obj.get("rows")
    metrics = obj.get("metrics")
    if not isinstance(rows, list) or not isinstance(metrics, dict):
        raise SystemExit(f"invalid artifact format: {in_path}")

    begin = max(0, int(start))
    end = min(len(rows), begin + max(0, int(limit)))
    sliced = list(rows[begin:end])
    acc = float(np.mean([bool((r or {}).get("ok")) for r in sliced])) if sliced else 0.0

    out_metrics = dict(metrics)
    out_metrics["eval_size"] = int(len(sliced))
    out_metrics["accuracy"] = float(acc)
    out_metrics["parent_json"] = str(in_path)
    out_metrics["row_slice"] = {"start": int(begin), "end": int(end)}
    _write_json(out_path, {"metrics": out_metrics, "rows": sliced})


def _run_json_cmd(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")
    txt = (proc.stdout or "").strip()
    if not txt:
        raise SystemExit(f"empty stdout: {' '.join(cmd)}")
    return json.loads(txt)


def _mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    arr = np.asarray(xs, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def _extract_accuracy(path: Path) -> float:
    obj = _load_json(path)
    return float((obj.get("metrics") or {}).get("accuracy", 0.0))


def _extract_inject_frac(path: Path) -> float:
    obj = _load_json(path)
    return float((obj.get("metrics") or {}).get("inject_frac", 0.0))


def _sweep_fit_margin(
    *,
    baseline_fit: Path,
    gate_fit: Path,
    margins: list[float],
    strict: str,
    conf_key: str,
    sweep_json: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "scripts/sweep_choose_margin_offline.py",
        "--baseline_conf_json",
        str(baseline_fit),
        "--gate_json",
        str(gate_fit),
        "--strict",
        str(strict),
        "--conf_key",
        str(conf_key),
        "--margins",
    ] + [str(float(m)) for m in margins]
    out = _run_json_cmd(cmd)
    _write_json(sweep_json, out)
    return out


def _apply_margin_eval(
    *,
    baseline_eval: Path,
    gate_eval: Path,
    margin: float,
    strict: str,
    conf_key: str,
    out_json: Path,
) -> None:
    cmd = [
        sys.executable,
        "scripts/sweep_choose_margin_offline.py",
        "--baseline_conf_json",
        str(baseline_eval),
        "--gate_json",
        str(gate_eval),
        "--strict",
        str(strict),
        "--conf_key",
        str(conf_key),
        "--margins",
        str(float(margin)),
        "--out_run_json",
        str(out_json),
        "--apply_margin",
        str(float(margin)),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")


def _pick_best_margin(sweep_runs: list[dict[str, Any]], margins: list[float]) -> tuple[float, dict[str, float]]:
    score_by_margin: dict[float, list[float]] = defaultdict(list)
    for run in sweep_runs:
        for row in list(run.get("margins") or []):
            margin = float(row.get("margin", 0.0))
            score_by_margin[margin].append(float(row.get("accuracy", 0.0)))
    stats: dict[str, float] = {}
    best_margin = float(margins[0])
    best_score = float("-inf")
    for m in sorted({float(x) for x in margins}):
        vals = score_by_margin.get(float(m), [])
        mean_score = float(np.mean(vals)) if vals else float("-inf")
        stats[f"{m:.6f}"] = mean_score
        if mean_score > best_score + 1e-12:
            best_score = mean_score
            best_margin = float(m)
    return best_margin, stats


def _run_cascade_or_dual(
    *,
    baseline_eval_jsons: list[Path],
    rule_eval_jsons: list[Path],
    exemplar_eval_jsons: list[Path],
    rule_margin: float,
    exemplar_margin: float,
    strict: str,
    conf_key: str,
    mode: str,
    order: str,
    out_json: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "scripts/eval_chooseconf_cascade_offline.py",
        "--baseline_conf_jsons",
    ] + [str(p) for p in baseline_eval_jsons]
    cmd += ["--rule_gate_jsons"] + [str(p) for p in rule_eval_jsons]
    cmd += ["--exemplar_gate_jsons"] + [str(p) for p in exemplar_eval_jsons]
    cmd += [
        "--conf_key",
        str(conf_key),
        "--rule_margin",
        str(float(rule_margin)),
        "--exemplar_margin",
        str(float(exemplar_margin)),
        "--mode",
        str(mode),
        "--order",
        str(order),
        "--strict",
        str(strict),
        "--out_json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")
    return _load_json(out_json)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--baseline_conf_jsons", type=str, nargs="+", default=None, help="Partition mode: combined baseline artifacts to slice.")
    parser.add_argument("--rule_gate_jsons", type=str, nargs="+", default=None, help="Partition mode: combined rule-gate artifacts to slice.")
    parser.add_argument("--exemplar_gate_jsons", type=str, nargs="+", default=None, help="Partition mode: combined exemplar-gate artifacts to slice.")
    parser.add_argument("--retry_jsons", type=str, nargs="*", default=None, help="Partition mode: optional combined retry artifacts to slice into eval.")
    parser.add_argument("--fit_size", type=int, default=None)
    parser.add_argument("--eval_size", type=int, default=None)

    parser.add_argument("--baseline_fit_jsons", type=str, nargs="+", default=None, help="Explicit mode: fit baseline artifacts (one per seed).")
    parser.add_argument("--baseline_eval_jsons", type=str, nargs="+", default=None, help="Explicit mode: eval baseline artifacts (one per seed).")
    parser.add_argument("--rule_fit_jsons", type=str, nargs="+", default=None, help="Explicit mode: fit rule-gate artifacts (one per seed).")
    parser.add_argument("--rule_eval_jsons", type=str, nargs="+", default=None, help="Explicit mode: eval rule-gate artifacts (one per seed).")
    parser.add_argument("--exemplar_fit_jsons", type=str, nargs="+", default=None, help="Explicit mode: fit exemplar-gate artifacts (one per seed).")
    parser.add_argument("--exemplar_eval_jsons", type=str, nargs="+", default=None, help="Explicit mode: eval exemplar-gate artifacts (one per seed).")
    parser.add_argument("--retry_eval_jsons", type=str, nargs="*", default=None, help="Explicit mode: optional eval retry artifacts (one per seed).")

    parser.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--strict", type=str, default="ge", choices=["ge", "gt"])
    parser.add_argument("--conf_key", type=str, default="answer_logprob_mean")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default="partition_chooseconf")
    parser.add_argument("--skip_existing", action="store_true", default=False)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    explicit_mode = all(
        x is not None
        for x in (
            args.baseline_fit_jsons,
            args.baseline_eval_jsons,
            args.rule_fit_jsons,
            args.rule_eval_jsons,
            args.exemplar_fit_jsons,
            args.exemplar_eval_jsons,
        )
    )
    partition_mode = all(x is not None for x in (args.baseline_conf_jsons, args.rule_gate_jsons, args.exemplar_gate_jsons))
    if explicit_mode and partition_mode:
        raise SystemExit("choose one mode: explicit fit/eval inputs OR partition inputs, not both")
    if not explicit_mode and not partition_mode:
        raise SystemExit(
            "missing inputs: provide either "
            "(--baseline_fit_jsons/--baseline_eval_jsons/--rule_fit_jsons/--rule_eval_jsons/--exemplar_fit_jsons/--exemplar_eval_jsons) "
            "or (--baseline_conf_jsons/--rule_gate_jsons/--exemplar_gate_jsons with --fit_size/--eval_size)"
        )

    baseline_fit: list[Path]
    baseline_eval: list[Path]
    retry_eval: list[Path]
    rule_fit: list[Path]
    rule_eval: list[Path]
    exemplar_fit: list[Path]
    exemplar_eval: list[Path]
    n_fit: int
    n_eval: int
    protocol_mode = "explicit_fit_eval" if explicit_mode else "partition_single_source"

    if explicit_mode:
        baseline_fit = [Path(p) for p in args.baseline_fit_jsons]
        baseline_eval = [Path(p) for p in args.baseline_eval_jsons]
        rule_fit = [Path(p) for p in args.rule_fit_jsons]
        rule_eval = [Path(p) for p in args.rule_eval_jsons]
        exemplar_fit = [Path(p) for p in args.exemplar_fit_jsons]
        exemplar_eval = [Path(p) for p in args.exemplar_eval_jsons]
        retry_eval = [Path(p) for p in (args.retry_eval_jsons or [])]

        n_fit = len(baseline_fit)
        n_eval = len(baseline_eval)
        if not (len(rule_fit) == n_fit and len(exemplar_fit) == n_fit):
            raise SystemExit("explicit mode: fit lists must have same length")
        if not (len(rule_eval) == n_eval and len(exemplar_eval) == n_eval):
            raise SystemExit("explicit mode: eval lists must have same length")
        if retry_eval and len(retry_eval) != n_eval:
            raise SystemExit("explicit mode: --retry_eval_jsons must be omitted or match eval seed count")
    else:
        if args.fit_size is None or args.eval_size is None:
            raise SystemExit("partition mode requires --fit_size and --eval_size")

        baseline_paths = [Path(p) for p in args.baseline_conf_jsons]
        rule_paths = [Path(p) for p in args.rule_gate_jsons]
        exemplar_paths = [Path(p) for p in args.exemplar_gate_jsons]
        retry_paths = [Path(p) for p in (args.retry_jsons or [])]
        n = len(baseline_paths)
        if not (len(rule_paths) == n and len(exemplar_paths) == n):
            raise SystemExit("partition mode: baseline/rule/exemplar lists must have same length")
        if retry_paths and len(retry_paths) != n:
            raise SystemExit("partition mode: --retry_jsons must be omitted or match seed count")

        baseline_fit = []
        baseline_eval = []
        retry_eval = []
        rule_fit = []
        rule_eval = []
        exemplar_fit = []
        exemplar_eval = []

        for i, (b, r, e) in enumerate(zip(baseline_paths, rule_paths, exemplar_paths, strict=True)):
            p_base_fit = out_dir / f"{args.prefix}_{args.dataset}_baseline_seed{i}.fit.json"
            p_base_eval = out_dir / f"{args.prefix}_{args.dataset}_baseline_seed{i}.eval.json"
            p_rule_fit = out_dir / f"{args.prefix}_{args.dataset}_rule_seed{i}.fit.json"
            p_rule_eval = out_dir / f"{args.prefix}_{args.dataset}_rule_seed{i}.eval.json"
            p_ex_fit = out_dir / f"{args.prefix}_{args.dataset}_exemplar_seed{i}.fit.json"
            p_ex_eval = out_dir / f"{args.prefix}_{args.dataset}_exemplar_seed{i}.eval.json"

            if not (args.skip_existing and p_base_fit.exists() and p_base_eval.exists()):
                _slice_artifact(in_path=b, start=0, limit=int(args.fit_size), out_path=p_base_fit)
                _slice_artifact(in_path=b, start=int(args.fit_size), limit=int(args.eval_size), out_path=p_base_eval)
            if not (args.skip_existing and p_rule_fit.exists() and p_rule_eval.exists()):
                _slice_artifact(in_path=r, start=0, limit=int(args.fit_size), out_path=p_rule_fit)
                _slice_artifact(in_path=r, start=int(args.fit_size), limit=int(args.eval_size), out_path=p_rule_eval)
            if not (args.skip_existing and p_ex_fit.exists() and p_ex_eval.exists()):
                _slice_artifact(in_path=e, start=0, limit=int(args.fit_size), out_path=p_ex_fit)
                _slice_artifact(in_path=e, start=int(args.fit_size), limit=int(args.eval_size), out_path=p_ex_eval)

            baseline_fit.append(p_base_fit)
            baseline_eval.append(p_base_eval)
            rule_fit.append(p_rule_fit)
            rule_eval.append(p_rule_eval)
            exemplar_fit.append(p_ex_fit)
            exemplar_eval.append(p_ex_eval)

            if retry_paths:
                p_retry_eval = out_dir / f"{args.prefix}_{args.dataset}_retry_seed{i}.eval.json"
                if not (args.skip_existing and p_retry_eval.exists()):
                    _slice_artifact(in_path=retry_paths[i], start=int(args.fit_size), limit=int(args.eval_size), out_path=p_retry_eval)
                retry_eval.append(p_retry_eval)
        n_fit = int(n)
        n_eval = int(n)

    rule_sweeps: list[dict[str, Any]] = []
    exemplar_sweeps: list[dict[str, Any]] = []
    for i in range(n_fit):
        rule_sweep_json = out_dir / f"{args.prefix}_{args.dataset}_rule_seed{i}.fit_sweep.json"
        ex_sweep_json = out_dir / f"{args.prefix}_{args.dataset}_exemplar_seed{i}.fit_sweep.json"
        if args.skip_existing and rule_sweep_json.exists():
            rule_sweep = _load_json(rule_sweep_json)
        else:
            rule_sweep = _sweep_fit_margin(
                baseline_fit=baseline_fit[i],
                gate_fit=rule_fit[i],
                margins=list(args.margins),
                strict=str(args.strict),
                conf_key=str(args.conf_key),
                sweep_json=rule_sweep_json,
            )
        if args.skip_existing and ex_sweep_json.exists():
            ex_sweep = _load_json(ex_sweep_json)
        else:
            ex_sweep = _sweep_fit_margin(
                baseline_fit=baseline_fit[i],
                gate_fit=exemplar_fit[i],
                margins=list(args.margins),
                strict=str(args.strict),
                conf_key=str(args.conf_key),
                sweep_json=ex_sweep_json,
            )
        rule_sweeps.append(rule_sweep)
        exemplar_sweeps.append(ex_sweep)

    rule_margin, rule_fit_scores = _pick_best_margin(rule_sweeps, margins=list(args.margins))
    exemplar_margin, exemplar_fit_scores = _pick_best_margin(exemplar_sweeps, margins=list(args.margins))

    rule_choose_eval: list[Path] = []
    exemplar_choose_eval: list[Path] = []
    for i in range(n_eval):
        p_rule_choose = out_dir / f"{args.prefix}_{args.dataset}_rule_seed{i}.eval_chooseconf_m{rule_margin}.json"
        p_ex_choose = out_dir / f"{args.prefix}_{args.dataset}_exemplar_seed{i}.eval_chooseconf_m{exemplar_margin}.json"
        if not (args.skip_existing and p_rule_choose.exists()):
            _apply_margin_eval(
                baseline_eval=baseline_eval[i],
                gate_eval=rule_eval[i],
                margin=float(rule_margin),
                strict=str(args.strict),
                conf_key=str(args.conf_key),
                out_json=p_rule_choose,
            )
        if not (args.skip_existing and p_ex_choose.exists()):
            _apply_margin_eval(
                baseline_eval=baseline_eval[i],
                gate_eval=exemplar_eval[i],
                margin=float(exemplar_margin),
                strict=str(args.strict),
                conf_key=str(args.conf_key),
                out_json=p_ex_choose,
            )
        rule_choose_eval.append(p_rule_choose)
        exemplar_choose_eval.append(p_ex_choose)

    cascade_rule_first_json = out_dir / f"{args.prefix}_{args.dataset}_cascade_rule_then_exemplar.eval.json"
    cascade_ex_first_json = out_dir / f"{args.prefix}_{args.dataset}_cascade_exemplar_then_rule.eval.json"
    dual_json = out_dir / f"{args.prefix}_{args.dataset}_dual.eval.json"
    cascade_rule_first = _run_cascade_or_dual(
        baseline_eval_jsons=baseline_eval,
        rule_eval_jsons=rule_eval,
        exemplar_eval_jsons=exemplar_eval,
        rule_margin=float(rule_margin),
        exemplar_margin=float(exemplar_margin),
        strict=str(args.strict),
        conf_key=str(args.conf_key),
        mode="cascade",
        order="rule_then_exemplar",
        out_json=cascade_rule_first_json,
    )
    cascade_ex_first = _run_cascade_or_dual(
        baseline_eval_jsons=baseline_eval,
        rule_eval_jsons=rule_eval,
        exemplar_eval_jsons=exemplar_eval,
        rule_margin=float(rule_margin),
        exemplar_margin=float(exemplar_margin),
        strict=str(args.strict),
        conf_key=str(args.conf_key),
        mode="cascade",
        order="exemplar_then_rule",
        out_json=cascade_ex_first_json,
    )
    dual = _run_cascade_or_dual(
        baseline_eval_jsons=baseline_eval,
        rule_eval_jsons=rule_eval,
        exemplar_eval_jsons=exemplar_eval,
        rule_margin=float(rule_margin),
        exemplar_margin=float(exemplar_margin),
        strict=str(args.strict),
        conf_key=str(args.conf_key),
        mode="dual",
        order="rule_then_exemplar",
        out_json=dual_json,
    )

    baseline_accs = [_extract_accuracy(p) for p in baseline_eval]
    retry_accs = [_extract_accuracy(p) for p in retry_eval] if retry_eval else []
    rule_gate_accs = [_extract_accuracy(p) for p in rule_eval]
    exemplar_gate_accs = [_extract_accuracy(p) for p in exemplar_eval]
    rule_choose_accs = [_extract_accuracy(p) for p in rule_choose_eval]
    exemplar_choose_accs = [_extract_accuracy(p) for p in exemplar_choose_eval]
    inject_fracs = [_extract_inject_frac(p) for p in rule_eval]

    baseline_mean, baseline_std = _mean_std(baseline_accs)
    retry_mean, retry_std = _mean_std(retry_accs) if retry_accs else (None, None)
    rule_gate_mean, rule_gate_std = _mean_std(rule_gate_accs)
    exemplar_gate_mean, exemplar_gate_std = _mean_std(exemplar_gate_accs)
    rule_choose_mean, rule_choose_std = _mean_std(rule_choose_accs)
    exemplar_choose_mean, exemplar_choose_std = _mean_std(exemplar_choose_accs)
    inject_mean, inject_std = _mean_std(inject_fracs)

    out = {
        "dataset": str(args.dataset),
        "protocol_mode": str(protocol_mode),
        "fit_size": (None if args.fit_size is None else int(args.fit_size)),
        "eval_size": (None if args.eval_size is None else int(args.eval_size)),
        "n_fit_seeds": int(n_fit),
        "n_eval_seeds": int(n_eval),
        "strict": str(args.strict),
        "conf_key": str(args.conf_key),
        "margins_grid": [float(m) for m in args.margins],
        "selected_margins": {
            "rule": float(rule_margin),
            "exemplar": float(exemplar_margin),
            "rule_fit_mean_by_margin": rule_fit_scores,
            "exemplar_fit_mean_by_margin": exemplar_fit_scores,
        },
        "artifacts": {
            "baseline_fit": [str(p) for p in baseline_fit],
            "baseline_eval": [str(p) for p in baseline_eval],
            "retry_eval": [str(p) for p in retry_eval],
            "rule_fit": [str(p) for p in rule_fit],
            "rule_eval": [str(p) for p in rule_eval],
            "rule_eval_chooseconf": [str(p) for p in rule_choose_eval],
            "exemplar_fit": [str(p) for p in exemplar_fit],
            "exemplar_eval": [str(p) for p in exemplar_eval],
            "exemplar_eval_chooseconf": [str(p) for p in exemplar_choose_eval],
            "cascade_rule_then_exemplar_eval": str(cascade_rule_first_json),
            "cascade_exemplar_then_rule_eval": str(cascade_ex_first_json),
            "dual_eval": str(dual_json),
        },
        "summary": {
            "calls_per_query_single_bank_mean": float(1.0 + inject_mean),
            "calls_per_query_single_bank_std": float(inject_std),
            "baseline_mean": float(baseline_mean),
            "baseline_std": float(baseline_std),
            "retry_mean": (None if retry_mean is None else float(retry_mean)),
            "retry_std": (None if retry_std is None else float(retry_std)),
            "rule_gate_mean": float(rule_gate_mean),
            "rule_gate_std": float(rule_gate_std),
            "rule_choose_mean": float(rule_choose_mean),
            "rule_choose_std": float(rule_choose_std),
            "exemplar_gate_mean": float(exemplar_gate_mean),
            "exemplar_gate_std": float(exemplar_gate_std),
            "exemplar_choose_mean": float(exemplar_choose_mean),
            "exemplar_choose_std": float(exemplar_choose_std),
            "cascade_rule_then_exemplar": cascade_rule_first.get("summary") or {},
            "cascade_exemplar_then_rule": cascade_ex_first.get("summary") or {},
            "dual": dual.get("summary") or {},
        },
    }
    summary_json = out_dir / f"{args.prefix}_{args.dataset}_summary.json"
    _write_json(summary_json, out)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(f"\nsummary_json: {summary_json}")


if __name__ == "__main__":
    main()
