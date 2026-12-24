"""RoboDojo descriptor for a composed Franka Panda + WUJI Hand 2 arm."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from env.global_configs import ROOT_DIR


ARM_JOINTS = [f"panda_joint{index}" for index in range(1, 8)]


def _asset_root() -> Path:
    return Path(
        os.environ.get(
            "ROBODOJO_FRANKA_WUJI_ASSET_DIR",
            str(Path(ROOT_DIR) / "external" / "generated" / "franka_wuji_beta2"),
        )
    ).expanduser().resolve()


def _urdf_path(side: str) -> Path:
    override = os.environ.get(f"ROBODOJO_FRANKA_WUJI_{side.upper()}_URDF")
    return Path(override).expanduser().resolve() if override else _asset_root() / f"{side}.urdf"


def _joint_names(urdf_path: Path, side: str) -> tuple[list[str], list[str]]:
    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"Missing composed URDF: {urdf_path}. Run "
            "versalscope/build_franka_wuji_urdf.py first."
        )
    root = ET.parse(urdf_path).getroot()
    movable = [
        joint.get("name")
        for joint in root.findall("joint")
        if joint.get("type") in {"revolute", "continuous", "prismatic"}
        and joint.get("name")
    ]
    hand_prefix = f"{side[0]}_"
    hand = [name for name in movable if name.startswith(hand_prefix)]
    missing = [name for name in ARM_JOINTS if name not in movable]
    if missing:
        raise ValueError(f"Franka+WUJI URDF is missing arm joints: {missing}")
    if len(hand) != 20:
        raise ValueError(f"Expected 20 WUJI joints, found {len(hand)} in {urdf_path}")
    return ARM_JOINTS, hand


class FrankaWUJI:
    """One 7-DoF Panda and one handed WUJI as a single articulation."""

    def __init__(self, cfg: dict):
        self.robot_type = cfg.get("robot_type", "arm")
        self.robot_name = cfg.get("robot_name", "franka_wuji")
        self.side = cfg.get("side", "left")
        if self.side not in {"left", "right"}:
            raise ValueError("franka_wuji side must be left or right")
        self.is_coupled = cfg.get("coupled", False)
        self.default_root_pos = cfg.get("default_root_pos")
        self.default_root_rot = cfg.get("default_root_rot")
        if self.default_root_pos is None or self.default_root_rot is None:
            raise ValueError("franka_wuji requires default_root_pos and default_root_rot")
        self.grasp_perfect_direction = cfg.get("grasp_perfect_direction")
        self.SceneCfg = None

        self.robot_file = str(_asset_root())
        self.urdf_path = str(_urdf_path(self.side))
        self.srdf_path = ""
        curobo_override = os.environ.get(
            f"ROBODOJO_FRANKA_WUJI_{self.side.upper()}_CUROBO_YML"
        )
        self.curobo_yml_path = str(
            Path(curobo_override or _asset_root() / f"{self.side}_curobo.yml")
            .expanduser()
            .resolve()
        )
        if not Path(self.curobo_yml_path).is_file():
            raise FileNotFoundError(
                f"Missing Franka+WUJI cuRobo config: {self.curobo_yml_path}. "
                "Run versalscope/build_franka_wuji_urdf.py first."
            )
        self.curobo_phase_yml_paths = {}
        self.curobo_phase_hand_positions = {}
        for phase in ("open", "human_scoop", "human_clamp"):
            phase_path = _asset_root() / f"{self.side}_curobo_{phase}.yml"
            if not phase_path.is_file():
                raise FileNotFoundError(
                    f"Missing phase-specific Franka+WUJI config: {phase_path}. "
                    "Run versalscope/fit_franka_wuji_collision_spheres.py first."
                )
            with phase_path.open() as stream:
                phase_config = yaml.safe_load(stream)
            lock_joints = phase_config["robot_cfg"]["kinematics"]["lock_joints"]
            self.curobo_phase_yml_paths[phase] = str(phase_path.resolve())
            self.curobo_phase_hand_positions[phase] = np.asarray(
                [lock_joints[name] for name in _joint_names(_urdf_path(self.side), self.side)[1]],
                dtype=np.float64,
            )
        self.arm_joints_name, self.gripper_joints_name = _joint_names(
            Path(self.urdf_path), self.side
        )
        self.ee_joint_name = "panda_joint7"
        self.ee_link_name = f"{self.side[0]}_wrist"
        self.gripper_move = {
            "base": self.gripper_joints_name[0],
            "sign": 1.0,
            "mimic": [None, 1.0, 0.0],
        }
        self.gripper_bias = 0.0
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

        # One physical camera per wrist, rigidly mounted on the *underside* of
        # the palm.  Local Y is the palm-normal axis at the folding home pose:
        # -Y is below the left palm and +Y is below the mirrored right palm.
        # Keep the optical centre 25 mm behind the finger bank along local +Z;
        # moving it toward the fingers along -Z puts it among the finger roots
        # and produces a fully occluded RGB stream.  The camera remains a child
        # of l_wrist/r_wrist and is calibrated only once after reset.
        camera_orientation, camera_position, camera_target = (
            (
                [0.9926655063, -0.0331687272, 0.1161893100, 0.0038823264],
                [0.0, -0.025, 0.025],
                [0.005, -0.080, -0.320],
            )
            if self.side == "left"
            else (
                [0.0038921470, 0.1161889815, -0.0332526293, 0.9926626992],
                [0.0, 0.025, 0.025],
                [0.005, 0.080, -0.320],
            )
        )
        self.wrist_camera_eye_offset_local = np.asarray(
            camera_position, dtype=np.float64
        )
        self.wrist_camera_target_local = np.asarray(camera_target, dtype=np.float64)
        self.camera = cfg.get("camera") or [
            {
                "link": f"{self.side[0]}_wrist",
                "name": "cam_wrist",
                # Close-range 96-degree RGB optics cover the own-side cuff,
                # fingertips, and table contact patch without a global view.
                "type": "wuji_wrist_rgb",
                "mesh": "wuji_wrist",
                "pos": camera_position,
                "ori": camera_orientation,
            }
        ]
        self.mesh_dir = self.robot_file

    def classify_hand_phase(self, hand_joint_position) -> str:
        """Return the closest collision-audited canonical hand shape."""
        hand = np.asarray(hand_joint_position, dtype=np.float64).reshape(-1)
        if hand.shape != (20,) or not np.isfinite(hand).all():
            raise ValueError("WUJI hand target must be a finite 20-vector")
        return min(
            self.curobo_phase_hand_positions,
            key=lambda phase: float(
                np.linalg.norm(hand - self.curobo_phase_hand_positions[phase])
            ),
        )
