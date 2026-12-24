"""Portable Tianji Marvin robot description loader for VersalScope."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from versalscope.paths import cache_dir, tianji_asset_dir

ANCHOR = [0.0, -0.45, 1.25]
HEAD_POSITION = [0.0, -0.25, 1.55]
HEAD_PITCH = 18.0

POLICY_FRAME_ID = "marvin_wrist_right_down_forward_v2"
POLICY_GRIPPER_FROM_CANONICAL = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
)


def asset_root() -> Path:
    """Return the configured Tianji Marvin asset directory."""
    return tianji_asset_dir()


def _relocate_path(recorded: str, root: Path, fallback_rel: Path) -> str:
    """Relocate archived absolute paths inside `configuration.json` to `asset_root()`."""
    candidate = Path(recorded)
    if candidate.is_file():
        return str(candidate)
    if not candidate.is_absolute():
        rel = (root / candidate).resolve()
        if rel.is_file():
            return str(rel)
    remapped = (root / fallback_rel).resolve()
    if remapped.is_file():
        return str(remapped)
    return str(remapped)


def description() -> dict:
    """Load `configuration.json` from `asset_root()` with portable path relocation."""
    root = asset_root()
    cfg_path = root / "configuration.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Tianji Marvin configuration.json not found at {cfg_path}. "
            "Set VERSALSCOPE_TIANJI_ASSET_DIR or follow docs/ASSETS.md."
        )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    for side, arm in (data.get("arms") or {}).items():
        if "urdf" in arm:
            arm["urdf"] = _relocate_path(arm["urdf"], root, Path(f"{side}.urdf"))
        visuals = arm.get("visuals") or {}
        for key, path_str in list(visuals.items()):
            fname = Path(path_str).name
            visuals[key] = _relocate_path(
                path_str, root, Path("visuals") / side / fname
            )
    return data


def origin(node) -> np.ndarray:
    value = np.eye(4)
    if node is not None:
        value[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        value[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    return value


def policy_native_from_canonical(arms=None) -> np.ndarray:
    """Native Link7 <- policy canonical tool frame for left/right Tianji arms."""
    arms = description()["arms"] if arms is None else arms
    result = []
    for side, suffix in (("left", "L"), ("right", "R")):
        robot = ET.parse(arms[side]["urdf"]).getroot()
        tool = np.eye(4)
        for name in (f"JointTCP_{suffix}", "marvin_mount", "marvin_flange_joint"):
            tool = tool @ origin(robot.find(f"./joint[@name='{name}']/origin"))
        tool[:3, :3] = tool[:3, :3] @ POLICY_GRIPPER_FROM_CANONICAL
        result.append(tool)
    return np.asarray(result)


def xyz_wxyz(transform) -> list[float]:
    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return [*transform[:3, 3].tolist(), float(quat[3]), *quat[:3].tolist()]


def station_usd_path() -> Path:
    """Return the Tianji tabletop station fixture USD path."""
    override = os.environ.get("VERSALSCOPE_TIANJI_STATION_USD")
    if override:
        return Path(override).expanduser().resolve()
    return (asset_root() / "station.usda").resolve()


def curobo_yml_path(side: str) -> str:
    """Resolve `asset_root_path` and `urdf_path` inside `{side}_curobo.yml` into cache."""
    root = asset_root()
    src = root / f"{side}_curobo.yml"
    if not src.is_file():
        raise FileNotFoundError(
            f"Tianji cuRobo config not found at {src}. "
            "Set VERSALSCOPE_TIANJI_ASSET_DIR or follow docs/ASSETS.md."
        )
    data = yaml.safe_load(src.read_text(encoding="utf-8"))
    kin = data["robot_cfg"]["kinematics"]
    urdf = (root / f"{side}.urdf").resolve()
    # If the URDF references relative `meshes/...`, set asset_root_path to `root`;
    # if an older local asset pack uses absolute mesh paths, preserve `/` root.
    urdf_text = urdf.read_text(encoding="utf-8") if urdf.is_file() else ""
    if 'filename="/' in urdf_text:
        kin["asset_root_path"] = "/"
    else:
        kin["asset_root_path"] = str(root)
    kin["urdf_path"] = str(urdf)
    rendered = yaml.safe_dump(data, sort_keys=False)
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]
    out_dir = cache_dir() / "tianji_curobo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{side}_{digest}_curobo.yml"
    if not out.is_file():
        tmp = out.with_suffix(f".{os.getpid()}.pending")
        tmp.write_text(rendered, encoding="utf-8")
        tmp.replace(out)
    return str(out)
