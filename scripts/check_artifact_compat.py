from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactMeta:
    path: Path
    versions: dict[str, str]
    file_sha: dict[str, str]


def _load_meta(path: Path) -> ArtifactMeta:
    obj = json.loads(path.read_text(encoding="utf-8"))
    metrics = obj.get("metrics") if isinstance(obj, dict) else None
    meta = (metrics or {}).get("meta") if isinstance(metrics, dict) else None
    versions = (meta or {}).get("versions") if isinstance(meta, dict) else None
    files = (meta or {}).get("files") if isinstance(meta, dict) else None

    versions_out: dict[str, str] = {}
    if isinstance(versions, dict):
        versions_out = {str(k): str(v) for k, v in versions.items() if v is not None}

    file_sha: dict[str, str] = {}
    if isinstance(files, dict):
        for k, info in files.items():
            if not isinstance(info, dict):
                continue
            sha = info.get("sha256")
            if isinstance(sha, str) and sha:
                file_sha[str(k)] = sha

    return ArtifactMeta(path=path, versions=versions_out, file_sha=file_sha)


def _diff_map(items: list[ArtifactMeta], *, getter) -> dict[str, dict[str, str]]:
    all_keys: set[str] = set()
    for it in items:
        all_keys |= set(getter(it).keys())

    diffs: dict[str, dict[str, str]] = {}
    for k in sorted(all_keys):
        vals: dict[str, str] = {}
        for it in items:
            v = getter(it).get(k)
            if v is not None:
                vals[str(it.path)] = str(v)
            else:
                vals[str(it.path)] = ""
        uniq = {v for v in vals.values()}
        if len(uniq) > 1:
            diffs[k] = vals
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsons", type=str, nargs="+", required=True)
    parser.add_argument(
        "--keys_prefix",
        type=str,
        default="code_",
        help="Only compare file fingerprints whose key starts with this prefix (default: code_).",
    )
    args = parser.parse_args()

    paths = [Path(p) for p in args.jsons]
    items = [_load_meta(p) for p in paths]

    missing_meta = [str(it.path) for it in items if not it.versions and not it.file_sha]
    if missing_meta:
        print("[warn] missing metrics.meta in:")
        for p in missing_meta:
            print("  -", p)

    file_diffs = _diff_map(
        items,
        getter=lambda it: {k: v for k, v in it.file_sha.items() if k.startswith(str(args.keys_prefix))},
    )
    ver_diffs = _diff_map(items, getter=lambda it: it.versions)

    if not file_diffs and not ver_diffs:
        print("[ok] all provided artifacts match on versions + code fingerprints (or are all missing meta).")
        return

    if ver_diffs:
        print("[diff] versions:")
        for k, mp in ver_diffs.items():
            print("  -", k)
            for p, v in mp.items():
                print("     ", p, "=", v)

    if file_diffs:
        print("[diff] file sha256 (filtered):")
        for k, mp in file_diffs.items():
            print("  -", k)
            for p, v in mp.items():
                print("     ", p, "=", v)


if __name__ == "__main__":
    main()

