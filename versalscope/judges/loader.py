"""Materialize exact frozen judge snapshots on demand from the deduplicated blob store."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

from versalscope.paths import cache_dir

_JUDGES_DIR = Path(__file__).resolve().parent
_MANIFEST_CACHE: dict[str, dict[str, str]] | None = None


def load_manifest() -> dict[str, dict[str, str]]:
    """Return mapping `pkg_id -> {relative_filename: blob_filename}`."""
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        manifest_path = _JUDGES_DIR / "manifest.json"
        _MANIFEST_CACHE = json.loads(manifest_path.read_text(encoding="utf-8"))
    return _MANIFEST_CACHE


def list_packages() -> list[str]:
    """Return sorted list of available judge package IDs."""
    return sorted(load_manifest().keys())


def materialize_judge(pkg_id: str, cache_root: Path | None = None) -> Path:
    """Materialize a frozen judge package into a local importable directory.

    Idempotent and safe for concurrent workers (writes into a process-private
    staging directory and renames atomically into place).
    """
    manifest = load_manifest()
    if pkg_id not in manifest:
        raise KeyError(f"Unknown VersalScope judge package: {pkg_id!r}")
    files = manifest[pkg_id]
    blobs_dir = _JUDGES_DIR / "blobs"
    fingerprint = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    base = (Path(cache_root).resolve() if cache_root else cache_dir()) / "judges"
    target = base / f"{pkg_id}-{fingerprint}"
    marker = target / ".materialized"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == fingerprint:
        return target

    base.mkdir(parents=True, exist_ok=True)
    staging = base / f".staging-{pkg_id}-{os.getpid()}-{fingerprint}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        for filename, blob_name in files.items():
            src = blobs_dir / blob_name
            if not src.is_file():
                raise FileNotFoundError(f"Missing judge blob {blob_name} for {pkg_id}/{filename}")
            dst = staging / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        (staging / ".materialized").write_text(fingerprint + "\n", encoding="utf-8")
        try:
            staging.replace(target)
        except OSError:
            # Another worker may have materialized the identical immutable directory.
            if not marker.is_file():
                raise
            shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
