"""Portable root, cache, suite, and external asset path resolution for VersalScope."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the VersalScope repository root directory."""
    override = os.environ.get("VERSALSCOPE_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


def workspace_root() -> Path:
    """Return the workspace boundary directory (defaults to repository root)."""
    override = os.environ.get("VERSALSCOPE_WORKSPACE")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root()


def cache_dir() -> Path:
    """Return a writable cache directory for generated USD overlays and judges."""
    explicit = os.environ.get("VERSALSCOPE_CACHE_DIR")
    if explicit:
        path = Path(explicit).expanduser().resolve()
    elif os.environ.get("XDG_CACHE_HOME"):
        path = Path(os.environ["XDG_CACHE_HOME"]).expanduser().resolve() / "versalscope"
    else:
        path = repo_root() / ".cache" / "versalscope"
    path.mkdir(parents=True, exist_ok=True)
    return path


def assets_dir() -> Path:
    """Return the RoboDojo/VersalScope Assets directory."""
    for key in ("VERSALSCOPE_ASSETS_DIR", "ROBODOJO_ASSETS_DIR"):
        value = os.environ.get(key)
        if value:
            return Path(value).expanduser().resolve()
    return (repo_root() / "Assets").resolve()


def suites_dir() -> Path:
    """Return the bundled benchmark suites directory."""
    override = os.environ.get("VERSALSCOPE_SUITES_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (repo_root() / "suites").resolve()


def franka_robotiq_usd() -> Path:
    """Return the Dual Franka + Robotiq 2F-85 base USD path."""
    for key in ("VERSALSCOPE_FRANKA_ROBOTIQ_USD", "ROBODOJO_FRANKA_ROBOTIQ_USD"):
        value = os.environ.get(key)
        if value:
            return Path(value).expanduser().resolve()
    candidates = [
        repo_root() / "robot_assets" / "franka_robotiq" / "franka_robotiq_2f_85_flattened.usd",
        assets_dir() / "Robots" / "franka_robotiq" / "franka_robotiq_2f_85_flattened.usd",
        repo_root() / "external" / "robots" / "franka_robotiq_2f_85_flattened.usd",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def tianji_asset_dir() -> Path:
    """Return the Dual Tianji Marvin prepared asset directory."""
    for key in ("VERSALSCOPE_TIANJI_ASSET_DIR", "ROBODOJO_TIANJI_ASSET_DIR"):
        value = os.environ.get(key)
        if value:
            return Path(value).expanduser().resolve()
    candidates = [
        repo_root() / "robot_assets" / "tianji_marvin_ready",
        repo_root() / "external" / "tianji_marvin_ready",
        assets_dir() / "Robots" / "tianji_marvin_ready",
    ]
    for candidate in candidates:
        if (candidate / "configuration.json").is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def resolve_suite_file(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a suite-relative or absolute fixture path cleanly."""
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir).resolve())
    suite_env = os.environ.get("VERSALSCOPE_SUITE_DIR")
    if suite_env:
        roots.append(Path(suite_env).expanduser().resolve())
    roots.append(suites_dir() / "versalscope")
    roots.append(repo_root())
    for root in roots:
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    return ((base_dir or repo_root()) / path).resolve()
