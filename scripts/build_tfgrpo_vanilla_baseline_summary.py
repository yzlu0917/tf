#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


DATASETS = {
    "svamp": {
        "runs": [
            ART / "svamp_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json",
            ART / "svamp_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json",
            ART / "svamp_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json",
        ],
        "protocol_note": "rawbig_x20, L=200, top-k=5, eval=200",
    },
    "asdiv": {
        "runs": [
            ART / "asdiv_retrieval5_rawbig_x20_L200_seed0_eval200_dedup.json",
            ART / "asdiv_retrieval5_rawbig_x20_L200_seed1_eval200_dedup.json",
            ART / "asdiv_retrieval5_rawbig_x20_L200_seed2_eval200_dedup.json",
        ],
        "protocol_note": "rawbig_x20, L=200, top-k=5, eval=200",
    },
    "multiarith": {
        "runs": [
            ART / "multiarith_retrieval5_rawbig_x20_L200_seed0_eval180_dedup.json",
            ART / "multiarith_retrieval5_rawbig_x20_L200_seed1_eval180_dedup.json",
            ART / "multiarith_retrieval5_rawbig_x20_L200_seed2_eval180_dedup.json",
        ],
        "protocol_note": "rawbig_x20, L=200, top-k=5, eval=180",
    },
}


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def load_main_table() -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with (ART / "paper_main_strict_table.csv").open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows[row["dataset"]] = {k: float(v) for k, v in row.items() if k != "dataset"}
    return rows


def best_tag_mean(row: dict[str, float]) -> float:
    candidates = [
        row["rule_choose_mean"],
        row["exemplar_choose_mean"],
        row["cascade_rule_then_exemplar_mean"],
        row["cascade_exemplar_then_rule_mean"],
        row["dual_mean"],
    ]
    return max(candidates)


def main() -> None:
    strict = load_main_table()
    out_rows: list[dict[str, str | float]] = []

    for dataset, cfg in DATASETS.items():
        accs = [float(load_json(p)["metrics"]["accuracy"]) for p in cfg["runs"]]
        row = strict[dataset]
        base = float(row["baseline_mean"])
        tag = best_tag_mean(row)
        vanilla = mean(accs)
        out_rows.append(
            {
                "dataset": dataset,
                "baseline_mean": base,
                "vanilla_tfgrpo_mean": vanilla,
                "best_tag_mean": tag,
                "delta_tfgrpo_minus_base": vanilla - base,
                "delta_tag_minus_tfgrpo": tag - vanilla,
                "protocol_note": str(cfg["protocol_note"]),
            }
        )

    csv_path = ART / "paper_tfgrpo_vanilla_main_table.csv"
    md_path = ART / "paper_tfgrpo_vanilla_main_table.md"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "baseline_mean",
                "vanilla_tfgrpo_mean",
                "best_tag_mean",
                "delta_tfgrpo_minus_base",
                "delta_tag_minus_tfgrpo",
                "protocol_note",
            ],
        )
        writer.writeheader()
        writer.writerows(out_rows)

    lines = [
        "# TFGRPO Vanilla Main Table",
        "",
        "| dataset | baseline | vanilla TFGRPO | best TAG | Δ(TFGRPO-base) | Δ(TAG-TFGRPO) | note |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in out_rows:
        lines.append(
            f"| {row['dataset']} | {row['baseline_mean']:.4f} | {row['vanilla_tfgrpo_mean']:.4f} | "
            f"{row['best_tag_mean']:.4f} | {row['delta_tfgrpo_minus_base']:+.4f} | "
            f"{row['delta_tag_minus_tfgrpo']:+.4f} | {row['protocol_note']} |"
        )
    lines.extend(
        [
            "",
            "Reading guide:",
            "- `vanilla TFGRPO` here means raw experience-library retrieval with top-k injection and no gating, choose-by-confidence, bank selection, or governance.",
            "- `best TAG` is the best locked arithmetic policy reported in `paper_main_strict_table.csv` for the same dataset.",
            "- This table is intended as a first published-style substrate comparison, not yet a fully re-fit external baseline suite.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
