from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _fmt(v: float | None, nd: int = 4) -> str:
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


def _classify(dataset: str) -> tuple[str, str]:
    ds = dataset.strip().lower()
    if ds == "openbookqa":
        return ("main", "harm_recovery")
    if ds == "arc-easy":
        return ("main", "frontier_improvement")
    if ds in {"arc-challenge", "hellaswag", "hellaswag (exemplar, mt256_max512)"}:
        return ("support", "mixed_transfer")
    if ds in {"webshop", "scienceworld"}:
        return ("appendix", "agent_transfer")
    return ("support", "other")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross_domain_csv", type=str, default="artifacts/cross_domain_summary.csv")
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rows = _read_csv(Path(args.cross_domain_csv))
    keep = []
    for row in rows:
        ds = str(row.get("dataset", "")).strip()
        if ds in {"OpenBookQA", "ARC-Easy", "ARC-Challenge", "HellaSwag", "HellaSwag (exemplar, mt256_max512)"}:
            tier, pattern = _classify(ds)
            baseline = _to_float(row.get("baseline_mean"))
            retrieval = _to_float(row.get("retrieval_mean"))
            gate = _to_float(row.get("gate_p35_mean"))
            exemplar = _to_float(row.get("exemplar_mean"))
            best_memory = max([x for x in [retrieval, gate, exemplar] if x is not None], default=None)
            best_memory_name = (
                "gate_p35"
                if best_memory is not None and gate == best_memory
                else "retrieval"
                if best_memory is not None and retrieval == best_memory
                else "exemplar"
                if best_memory is not None and exemplar == best_memory
                else "--"
            )
            keep.append(
                {
                    "dataset": ds,
                    "promotion_tier": tier,
                    "pattern": pattern,
                    "baseline_mean": baseline,
                    "retrieval_mean": retrieval,
                    "gate_p35_mean": gate,
                    "exemplar_mean": exemplar,
                    "retrieval_minus_baseline": None if retrieval is None or baseline is None else retrieval - baseline,
                    "gate_minus_baseline": None if gate is None or baseline is None else gate - baseline,
                    "gate_minus_retrieval": None if gate is None or retrieval is None else gate - retrieval,
                    "best_memory_control": best_memory_name,
                    "best_memory_control_mean": best_memory,
                    "best_memory_minus_baseline": None if best_memory is None or baseline is None else best_memory - baseline,
                    "notes": str(row.get("notes", "")).strip(),
                }
            )

    tier_rank = {"main": 0, "support": 1, "appendix": 2}
    keep.sort(key=lambda r: (tier_rank.get(str(r["promotion_tier"]), 9), str(r["dataset"])))

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
        writer.writeheader()
        writer.writerows(keep)

    lines = [
        "# Cross-Domain Promotion Summary",
        "",
        "| dataset | tier | pattern | baseline | retrieval | gate_p35 | exemplar | best memory control | Δ(best-base) | Δ(gate-retrieval) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in keep:
        lines.append(
            f"| {row['dataset']} | {row['promotion_tier']} | {row['pattern']} | "
            f"{_fmt(row['baseline_mean'])} | {_fmt(row['retrieval_mean'])} | {_fmt(row['gate_p35_mean'])} | "
            f"{_fmt(row['exemplar_mean'])} | {row['best_memory_control']} | "
            f"{_fmt(row['best_memory_minus_baseline'])} | {_fmt(row['gate_minus_retrieval'])} |"
        )
    lines.extend(
        [
            "",
            "Recommended main-paper promotion:",
            "- `OpenBookQA`: clean harm-recovery case where retrieval hurts, retry stays flat, and gating recovers above baseline.",
            "- `ARC-Easy`: clean positive frontier case where memory helps and gating improves the frontier further.",
            "",
            "Supporting-only candidates:",
            "- `ARC-Challenge`: good transfer evidence but less aligned with the negative-transfer story.",
            "- `HellaSwag`: useful as memory-type support, not as the central cross-domain claim.",
            "",
        ]
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(keep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_csv}")
    print(f"wrote {out_md}")
    if args.out_json:
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
