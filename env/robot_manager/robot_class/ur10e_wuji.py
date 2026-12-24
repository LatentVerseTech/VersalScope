"""RoboDojo robot descriptor for a composed UR10e + WUJI Hand 2 arm."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from env.global_configs import ROOT_DIR


ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def _asset_root() -> Path:
    return Path(
        os.environ.get(
            "ROBODOJO_UR10E_WUJI_ASSET_DIR",
            str(Path(ROOT_DIR) / "external" / "generated" / "ur10e_wuji"),
        )
    ).expanduser().resolve()


def _urdf_path(side: str) -> Path:
    override = os.environ.get(f"ROBODOJO_UR10E_WUJI_{side.upper()}_URDF")
    return Path(override).expanduser().resolve() if override else _asset_root() / f"{side}.urdf"


def _joint_names(urdf_path: Path, side: str) -> tuple[list[str], list[str]]:
    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"Missing composed URDF: {urdf_path}. Run versalscope/build_ur10e_wuji_urdf.py first."
        )
    root = ET.parse(urdf_path).getroot()
    revolute = [
        j.get("name")
        for j in root.findall("joint")
        if j.get("type") in {"revolute", "continuous", "prismatic"} and j.get("name")
    ]
    hand_prefix = "l_" if side == "left" else "r_"
    hand = [j for j in revolute if j.startswith(hand_prefix)]
    missing = [j for j in ARM_JOINTS if j not in revolute]
    if missing:
        raise ValueError(f"UR10e+WUJI URDF is missing arm joints: {missing}")
    if len(hand) != 20:
        raise ValueError(f"Expected 20 WUJI Hand 2 joints, found {len(hand)} in {urdf_path}")
    return ARM_JOINTS, hand


class UR10eWUJI:
    """Descriptor consumed by :class:`RobotManager`.

    The arm and hand are deliberately one articulation.  ``ee_type=hand``
    makes RoboDojo pass the full 20-joint WUJI target instead of applying its
    two-finger gripper mimic logic.
    """

    def __init__(self, cfg: dict):
        self.robot_type = cfg.get("robot_type", "arm")
        self.robot_name = cfg.get("robot_name", "ur10e_wuji")
        self.side = cfg.get("side", "left")
        if self.side not in {"left", "right"}:
            raise ValueError("ur10e_wuji side must be left or right")
        self.is_coupled = cfg.get("coupled", False)
        self.default_root_pos = cfg.get("default_root_pos")
        self.default_root_rot = cfg.get("default_root_rot")
        if self.default_root_pos is None or self.default_root_rot is None:
            raise ValueError("ur10e_wuji requires default_root_pos and default_root_rot")
        self.grasp_perfect_direction = cfg.get("grasp_perfect_direction")
        self.SceneCfg = None

        self.robot_file = str(_asset_root())
        self.urdf_path = str(_urdf_path(self.side))
        self.srdf_path = ""
        side_curobo_override = os.environ.get(
            f"ROBODOJO_UR10E_WUJI_{self.side.upper()}_CUROBO_YML"
        )
        generic_curobo_override = os.environ.get("ROBODOJO_UR10E_CUROBO_YML")
        default_curobo = _asset_root() / f"{self.side}_curobo.yml"
        self.curobo_yml_path = str(
            Path(side_curobo_override or generic_curobo_override or default_curobo)
            .expanduser()
            .resolve()
        )
        if not Path(self.curobo_yml_path).is_file():
            raise FileNotFoundError(
                "Missing side-specific cuRobo config for UR10e+WUJI: "
                f"{self.curobo_yml_path}. Run "
                "versalscope/build_ur10e_wuji_urdf.py first."
            )
        self.arm_joints_name, self.gripper_joints_name = _joint_names(Path(self.urdf_path), self.side)
        self.ee_joint_name = "wrist_3_joint"
        self.ee_link_name = f"{self.side[0]}_wrist"
        self.gripper_move = {"base": self.gripper_joints_name[0], "sign": 1.0, "mimic": [None, 1.0, 0.0]}
        self.gripper_bias = 0.0
        # Hand joints are commanded directly in radians.  The legacy scalar
        # ``gripper_scale`` is retained for generic reward/observation code,
        # with zero as the released/open reference.  Folding's open gate uses
        # the explicit full-vector reference below rather than averaging
        # anatomically unrelated finger angles.
        self.gripper_scale = [-1.6, 0.0]
        self.open_gripper_pose = np.zeros(len(self.gripper_joints_name), dtype=np.float32)
        self.open_gripper_tolerance = 0.18
        self.base_link = "base_link"
        self.delta_matrix = np.eye(3)
        self.inv_delta_matrix = np.eye(3)
        self.global_trans_matrix = np.eye(3)
        self.ee_type = "hand"
        self.rotate_lim = [0, 0]
        self.entity_origin_pose = list(self.default_root_pos) + list(self.default_root_rot)
        # Each camera is a child of the palm body, not a virtual viewpoint hung
        # from the UR flange.  It is installed on the palm-facing underside at
        # the wrist root, shifted 55 mm toward the body side so the housing does
        # not occupy the central grasp/contact patch.  Left/right local Y is
        # mirrored; +/-25 mm therefore moves both optical origins below the
        # palm, while local -Z moves them toward the fingers.
        # A caller may override this list through the robot YAML.
        camera_orientation, camera_position = (
            (
                [0.9926655063, -0.0331687272, 0.1161893100, 0.0038823264],
                [0.055, -0.025, -0.035],
            )
            if self.side == "left"
            else (
                [0.0038921470, 0.1161889815, -0.0332526293, 0.9926626992],
                [0.055, 0.025, -0.035],
            )
        )
        self.camera = cfg.get("camera") or [
            {
                "link": f"{self.side[0]}_wrist",
                "name": "cam_wrist",
                "type": "d435",
                # A small visible housing is placed behind the optical origin;
                # unlike the old pinhole-only stream, the main view now shows
                # where the palm sensor is physically installed.
                "mesh": "wuji_wrist",
                "pos": camera_position,
                # Fallback local pose for the documented reset.  The eval
                # client re-aims this once at the replayed garment placement,
                # then it remains a rigid child of the palm during motion.
                "ori": camera_orientation,
            }
        ]
        self.mesh_dir = self.robot_file
