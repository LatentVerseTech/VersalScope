"""VersalScope: Multi-embodiment bimanual manipulation benchmark suite."""

from versalscope.paths import (
    assets_dir,
    cache_dir,
    franka_robotiq_usd,
    repo_root,
    suites_dir,
    tianji_asset_dir,
    workspace_root,
)
from versalscope.policy import HoldCurrentPolicy, VersalScopePolicy, ZeroPolicy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "VersalScopePolicy",
    "HoldCurrentPolicy",
    "ZeroPolicy",
    "repo_root",
    "workspace_root",
    "cache_dir",
    "assets_dir",
    "suites_dir",
    "franka_robotiq_usd",
    "tianji_asset_dir",
]
