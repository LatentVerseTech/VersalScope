"""Official Flexiv Rizon4 + handed WUJI Hand 2 Beta 2 descriptor."""
from __future__ import annotations

import os
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import transforms3d as t3d
import yaml

from env.global_configs import ROOT_DIR

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]


def asset_root() -> Path:
    return Path(os.environ.get("ROBODOJO_RIZON4_WUJI_ASSET_DIR",
        str(Path(ROOT_DIR) / "external/generated/rizon4_wuji_beta2"))).expanduser().resolve()


def home_data() -> dict:
    """Allow an audited per-run reset posture without rewriting vendor assets."""
    path = Path(os.environ.get("ROBODOJO_RIZON_HOME_JSON", str(asset_root() / "home.json")))
    return json.loads(path.expanduser().read_text())


class Rizon4WUJI:
    def __init__(self, cfg: dict):
        self.side = cfg.get("side", "left")
        if self.side not in {"left", "right"}:
            raise ValueError("Rizon4+WUJI side must be left or right")
        self.robot_type = cfg.get("robot_type", "arm")
        self.robot_name = cfg.get("robot_name", f"rizon4_wuji_{self.side}")
        self.is_coupled = cfg.get("coupled", False)
        self.default_root_pos = cfg["default_root_pos"]
        self.default_root_rot = cfg["default_root_rot"]
        self.entity_origin_pose = list(self.default_root_pos) + list(self.default_root_rot)
        home_roots = home_data()["roots"]
        if not np.allclose(self.entity_origin_pose, home_roots[self.side], atol=1e-6):
            raise ValueError("Rizon base pose changed; rerun solve_rizon4_wuji_home.py")
        self.grasp_perfect_direction = cfg.get("grasp_perfect_direction")
        self.SceneCfg = None
        self.robot_file = str(asset_root())
        self.mesh_dir = self.robot_file
        self.urdf_path = str(asset_root() / f"{self.side}.urdf")
        self.srdf_path = ""
        root = ET.parse(self.urdf_path).getroot()
        movable = [j.get("name") for j in root.findall("joint") if j.get("type") in {"revolute", "prismatic", "continuous"}]
        self.arm_joints_name = ARM_JOINTS.copy()
        self.gripper_joints_name = [name for name in movable if name.startswith(self.side[0] + "_")]
        if set(movable) != set(self.arm_joints_name + self.gripper_joints_name) or len(self.gripper_joints_name) != 20:
            raise ValueError("Rizon4+WUJI must have seven official arm joints and twenty hand joints")
        self.curobo_yml_path = str(asset_root() / f"{self.side}_curobo.yml")
        self.curobo_phase_yml_paths = {}
        self.curobo_phase_hand_positions = {}
        for phase in ("open", "human_scoop", "human_clamp"):
            path = asset_root() / f"{self.side}_curobo_{phase}.yml"
            kin = yaml.safe_load(path.read_text())["robot_cfg"]["kinematics"]
            self.curobo_phase_yml_paths[phase] = str(path)
            self.curobo_phase_hand_positions[phase] = np.asarray(
                [kin["lock_joints"][j] for j in self.gripper_joints_name], dtype=np.float64)
        self.ee_joint_name = "joint7"
        self.max_ik_joint_step = 0.25
        self.use_local_wrist_ik = True
        self.ee_link_name = f"{self.side[0]}_wrist"
        self.wuji_mount_parent_link = "link7"
        self.base_link = "base_link"
        self.gripper_move = {"base": self.gripper_joints_name[0], "sign": 1.0, "mimic": [None, 1.0, 0.0]}
        self.gripper_bias = 0.0
        self.gripper_scale = [-1.6, 0.0]
        self.open_gripper_pose = np.zeros(20, dtype=np.float32)
        self.open_gripper_tolerance = 0.18
        self.delta_matrix = np.eye(3)
        self.inv_delta_matrix = np.eye(3)
        self.global_trans_matrix = np.eye(3)
        self.ee_type = "hand"
        self.rotate_lim = [0, 0]

        # The wrist link mesh includes the rigid palm. Mount the optical
        # centre flush on its INNER face, not on a wrist boom or hand back.
        # Palm-facing normals are local -Y (left) and +Y (right).
        sign = -1 if self.side == "left" else 1
        # Ray intersections at (x,z)=(-7,-40) mm on the actual Beta2 palm
        # meshes, NOT the whole wrist mesh's Y bounding-box extremum.
        # The latter includes raised edges and left the camera floating 15 mm
        # above the central palm. Keep the optical plane 1 mm above the skin.
        palm_surface_y = -0.004533519896759222 if self.side == "left" else 0.004560476171623584
        eye = np.asarray([-0.007, palm_surface_y + sign * 0.001, -0.040])
        # Mounted INSIDE the palm and looking ALONG it toward the fingers.
        # Pitch 10 degrees away from the palm surface to reduce foreground
        # palm occlusion while retaining the finger-facing view.
        tilt = np.deg2rad(10.0)
        target = eye + 0.15 * np.asarray([0.0, sign * np.sin(tilt), -np.cos(tilt)])
        forward = (target - eye) / np.linalg.norm(target - eye)
        up = np.asarray([0.0, sign, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        camera_rotation = np.column_stack((right, np.cross(right, forward), -forward))
        # Roll the physical camera 180 degrees around its optical axis.
        # Reverse image right/up together; preserve the viewing ray and pitch.
        camera_rotation = camera_rotation @ np.diag([-1.0, -1.0, 1.0])
        self.wrist_camera_eye_offset_local = eye
        self.wrist_camera_target_local = target
        self.wrist_camera_rotation_local = camera_rotation
        self.camera = cfg.get("camera") or [{
            "link": self.ee_link_name, "name": "cam_wrist", "type": "wuji_wrist_rgb",
            "mesh": "wuji_palm", "pos": eye.tolist(),
            "ori": t3d.quaternions.mat2quat(camera_rotation).tolist(),
        }]

    def classify_hand_phase(self, hand_joint_position) -> str:
        hand = np.asarray(hand_joint_position, dtype=np.float64).reshape(-1)
        if hand.shape != (20,) or not np.isfinite(hand).all():
            raise ValueError("WUJI hand target must be a finite 20-vector")
        return min(self.curobo_phase_hand_positions,
                   key=lambda phase: float(np.linalg.norm(hand - self.curobo_phase_hand_positions[phase])))
