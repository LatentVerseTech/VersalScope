"""Rizon4+WUJI Isaac articulation; limits from official URDF, simulation PD."""
from __future__ import annotations

import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import converters

from env.global_configs import ROOT_DIR
from env.robot_manager.robot_class.rizon4_wuji import ARM_JOINTS, asset_root, home_data


def get_robot_config(side: str) -> ArticulationCfg:
    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    root = asset_root()
    urdf = root / f"{side}.urdf"
    reset_data = home_data()
    home = reset_data["arm_joint_positions"][side]
    limits = {j.get("name"): j.find("limit").attrib for j in ET.parse(urdf).getroot().findall("joint")
              if j.get("name") in ARM_JOINTS}
    hand_expr = rf"{side[0]}_(thumb|index_finger|middle_finger|ring_finger|pinky)_.*"
    stiffness = {j: 1000.0 if i < 4 else 600.0 for i, j in enumerate(ARM_JOINTS)}
    damping = {j: 25.0 if i < 4 else 15.0 for i, j in enumerate(ARM_JOINTS)}
    hand_k = float(os.environ.get("ROBODOJO_WUJI_HAND_STIFFNESS", "8.0"))
    hand_d = float(os.environ.get("ROBODOJO_WUJI_HAND_DAMPING", "0.25"))
    self_collision = os.environ.get("ROBODOJO_WUJI_SELF_COLLISION", "1") != "0"
    usd_root = Path(os.environ.get("ROBODOJO_RIZON4_WUJI_USD_DIR",
        str(Path(ROOT_DIR) / "external/generated/usd_rizon4_wuji_beta2")))
    initial_joints = {**dict(zip(ARM_JOINTS, home, strict=True)), hand_expr: 0.0}
    reset_hand = reset_data.get("hand_joint_positions", {}).get(side)
    if reset_hand is not None:
        import numpy as np
        hand_nodes = [j for j in ET.parse(urdf).getroot().findall("joint")
                      if j.get("name", "").startswith(side[0] + "_")
                      and j.get("type") in {"revolute", "prismatic", "continuous"}]
        values = np.asarray(reset_hand, dtype=float)
        if values.shape != (20,) or not np.isfinite(values).all():
            raise ValueError("Per-run reset hand must contain 20 finite angles")
        for node, value in zip(hand_nodes, values, strict=True):
            limit = node.find("limit")
            if not float(limit.get("lower")) <= value <= float(limit.get("upper")):
                raise ValueError(f"Reset hand exceeds {node.get('name')} limits")
        initial_joints.pop(hand_expr)
        initial_joints.update({node.get("name"): float(value) for node, value in zip(hand_nodes, values, strict=True)})
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf), usd_dir=str(usd_root / side), usd_file_name="rizon4_wuji.usd",
            force_usd_conversion=os.environ.get("ROBODOJO_RIZON4_WUJI_FORCE_URDF", "0") == "1",
            fix_base=True, root_link_name="base_link", merge_fixed_joints=False,
            convert_mimic_joints_to_normal_joints=False, self_collision=self_collision,
            # Same gravity-compensated benchmark convention as existing arms.
            # Official public inertias are blurred; these gains are simulation choices.
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=self_collision, solver_position_iteration_count=8,
                solver_velocity_iteration_count=0, fix_root_link=True),
            activate_contact_sensors=os.environ.get("ROBODOJO_WUJI_REPORT_CONTACTS", "0") == "1",
            joint_drive=converters.UrdfConverterCfg.JointDriveCfg(
                drive_type="force", target_type="position",
                gains=converters.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness={**stiffness, hand_expr: hand_k}, damping={**damping, hand_expr: hand_d})),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial_joints),
        actuators={
            "rizon_arm": ImplicitActuatorCfg(
                joint_names_expr=ARM_JOINTS,
                effort_limit_sim={j: float(limits[j]["effort"]) for j in ARM_JOINTS},
                velocity_limit_sim={j: float(limits[j]["velocity"]) for j in ARM_JOINTS},
                stiffness=stiffness, damping=damping),
            "wuji_hand": ImplicitActuatorCfg(joint_names_expr=[hand_expr], effort_limit_sim=2.0,
                                            stiffness=hand_k, damping=hand_d),
        },
        soft_joint_pos_limit_factor=1.0,
    )
