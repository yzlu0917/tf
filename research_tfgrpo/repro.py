from __future__ import annotations

import datetime as _dt
import hashlib
import platform
import sys
from pathlib import Path
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        import importlib.metadata as md  # py>=3.8

        return str(md.version(name))
    except Exception:
        return None


def environment_versions() -> dict[str, str]:
    out: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("torch", "transformers", "datasets", "numpy"):
        v = _package_version(pkg)
        if v:
            out[pkg] = v
    return out


def utc_timestamp() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: str | Path, *, max_bytes: int | None = None) -> str | None:
    p = Path(path)
    if not p.exists() or p.is_dir():
        return None

    h = hashlib.sha256()
    read_bytes = 0
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            if max_bytes is not None:
                remain = int(max_bytes) - int(read_bytes)
                if remain <= 0:
                    break
                chunk = chunk[:remain]
            h.update(chunk)
            read_bytes += len(chunk)
            if max_bytes is not None and read_bytes >= int(max_bytes):
                break
    return h.hexdigest()


def file_fingerprint(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists() or p.is_dir():
        return None
    st = p.stat()
    return {
        "path": str(p),
        "bytes": int(st.st_size),
        "mtime": float(st.st_mtime),
        "sha256": file_sha256(p),
    }


def build_run_meta(*, files: dict[str, str | Path] | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": utc_timestamp(),
        "argv": list(sys.argv),
        "versions": environment_versions(),
    }
    if files:
        meta["files"] = {k: file_fingerprint(v) for k, v in files.items()}
    if extra:
        meta.update(dict(extra))
    return meta

