from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n\n{proc.stdout}")
    if proc.stdout.strip():
        print(proc.stdout.rstrip())


def _load_list(path: Path) -> list:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise SystemExit(f"expected a JSON list: {path}")
    return list(obj)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True, help="Final governed experience library JSON.")
    parser.add_argument("--work_dir", type=str, default=None, help="Directory for intermediate artifacts (default: out_json parent).")

    parser.add_argument("--schema", type=str, default="if_then_v2", choices=["none", "if_then_v2"])
    parser.add_argument("--skip_schema", action="store_true", default=False)

    parser.add_argument("--skip_filter", action="store_true", default=False)
    parser.add_argument("--filter_min_chars", type=int, default=20)
    parser.add_argument("--filter_max_chars", type=int, default=220)
    parser.add_argument("--filter_ascii_only", action="store_true", default=False)
    parser.add_argument("--filter_digits_mode", type=str, default="mask", choices=["drop", "keep", "mask"])
    parser.add_argument("--filter_currency_mode", type=str, default="strip", choices=["drop", "keep", "strip"])
    parser.add_argument("--filter_dedup_threshold", type=float, default=0.92)
    parser.add_argument("--filter_ensure_period", action="store_true", default=True)

    parser.add_argument("--skip_conflict_detect", action="store_true", default=False)
    parser.add_argument("--conflict_group_by", type=str, default="triggers_exact", choices=["triggers_exact"])

    parser.add_argument("--extra_blacklist_json", type=str, default=None, help="Optional additional blacklist JSON list to merge.")
    parser.add_argument("--blacklist_mode", type=str, default="mark", choices=["mark", "drop"])
    parser.add_argument("--skip_blacklist_apply", action="store_true", default=False)

    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    work_dir = Path(args.work_dir) if args.work_dir else out_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    stem = out_path.stem
    step_in = in_path

    # 1) Schema enrichment.
    if not args.skip_schema and str(args.schema) != "none":
        step_schema = work_dir / f"{stem}.schema.json"
        _run(
            [
                sys.executable,
                "scripts/upgrade_experience_schema.py",
                "--in_json",
                str(step_in),
                "--out_json",
                str(step_schema),
                "--schema",
                str(args.schema),
            ]
        )
        step_in = step_schema

    # 2) Quality filtering.
    if not args.skip_filter:
        step_filtered = work_dir / f"{stem}.filtered.json"
        cmd = [
            sys.executable,
            "scripts/filter_experiences.py",
            "--in_json",
            str(step_in),
            "--out_json",
            str(step_filtered),
            "--min_chars",
            str(int(args.filter_min_chars)),
            "--max_chars",
            str(int(args.filter_max_chars)),
            "--digits_mode",
            str(args.filter_digits_mode),
            "--currency_mode",
            str(args.filter_currency_mode),
            "--dedup_threshold",
            str(float(args.filter_dedup_threshold)),
        ]
        if args.filter_ascii_only:
            cmd.append("--ascii_only")
        if args.filter_ensure_period:
            cmd.append("--ensure_period")
        _run(cmd)
        step_in = step_filtered

    # 3) Conflict detection -> blacklist export.
    conflict_report = None
    conflict_blacklist = None
    if not args.skip_conflict_detect:
        conflict_report = work_dir / f"{stem}.conflicts.report.json"
        conflict_blacklist = work_dir / f"{stem}.conflicts.blacklist.json"
        _run(
            [
                sys.executable,
                "scripts/detect_experience_conflicts.py",
                "--in_json",
                str(step_in),
                "--out_report_json",
                str(conflict_report),
                "--export_blacklist_json",
                str(conflict_blacklist),
                "--group_by",
                str(args.conflict_group_by),
            ]
        )

    # 4) Merge blacklists and apply (mark disabled / drop).
    merged_blacklist = None
    if not args.skip_blacklist_apply:
        blacklist_items: list = []
        if conflict_blacklist and conflict_blacklist.exists():
            blacklist_items.extend(_load_list(conflict_blacklist))
        if args.extra_blacklist_json:
            blacklist_items.extend(_load_list(Path(args.extra_blacklist_json)))

        if blacklist_items:
            merged_blacklist = work_dir / f"{stem}.blacklist_merged.json"
            merged_blacklist.write_text(json.dumps(blacklist_items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _run(
                [
                    sys.executable,
                    "scripts/apply_blacklist_to_experiences.py",
                    "--in_json",
                    str(step_in),
                    "--blacklist_json",
                    str(merged_blacklist),
                    "--out_json",
                    str(out_path),
                    "--mode",
                    str(args.blacklist_mode),
                    "--reason",
                    "governance",
                ]
            )
        else:
            out_path.write_text(step_in.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        out_path.write_text(step_in.read_text(encoding="utf-8"), encoding="utf-8")

    summary = {
        "in_json": str(in_path),
        "out_json": str(out_path),
        "work_dir": str(work_dir),
        "schema": None if args.skip_schema else str(args.schema),
        "filtered": bool(not args.skip_filter),
        "conflicts_report_json": (str(conflict_report) if conflict_report else None),
        "conflicts_blacklist_json": (str(conflict_blacklist) if conflict_blacklist else None),
        "merged_blacklist_json": (str(merged_blacklist) if merged_blacklist else None),
        "blacklist_mode": None if args.skip_blacklist_apply else str(args.blacklist_mode),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
