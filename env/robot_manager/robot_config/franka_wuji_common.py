"""Isaac Lab articulation config for Franka Panda + WUJI Hand 2."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import converters

from env.global_configs import ROOT_DIR


ARM_RESET = {
    "left": [
        1.117855365477,
        0.555815186679,
        0.756540114732,
        -1.917548447948,
        -0.496496910999,
        2.277796279600,
        -2.580322260715,
    ],
    "right": [
        2.023737288113,
        0.555815186679,
        -0.756540114732,
        -1.917548447948,
        0.496496910999,
        2.277796279600,
        2.580322260715,
    ],
}


def _asset_root() -> Path:
    return Path(
        os.environ.get(
            "ROBODOJO_FRANKA_WUJI_ASSET_DIR",
            str(Path(ROOT_DIR) / "external" / "generated" / "franka_wuji_beta2"),
        )
    ).expanduser().resolve()


def _urdf(side: str) -> str:
    override = os.environ.get(f"ROBODOJO_FRANKA_WUJI_{side.upper()}_URDF")
    return str(Path(override).expanduser().resolve()) if override else str(_asset_root() / f"{side}.urdf")


def _usd_dir(side: str) -> str:
    root = Path(
        os.environ.get(
            "ROBODOJO_FRANKA_WUJI_USD_DIR",
            str(Path(ROOT_DIR) / "external" / "generated" / "usd_franka_wuji_beta2"),
        )
    ).expanduser()
    return str(root / f"franka_wuji_{side}")


def get_robot_config(side: str) -> ArticulationCfg:
    if side not in {"left", "right"}:
        raise ValueError("side must be left or right")
    prefix = f"{side[0]}_"
    hand_expr = rf"{prefix}(thumb|index_finger|middle_finger|ring_finger|pinky)_.*"
    reset = {f"panda_joint{idx + 1}": value for idx, value in enumerate(ARM_RESET[side])}
    force_conversion = os.environ.get("ROBODOJO_FRANKA_WUJI_FORCE_URDF", "0") == "1"
    # Keep the production default strict.  The opt-out exists only so the
    # no-cloth audit can perform a controlled A/B diagnosis of joint-drive
    # tracking versus PhysX self-contact without maintaining a second asset.
    self_collision = os.environ.get("ROBODOJO_WUJI_SELF_COLLISION", "1") != "0"
    report_contacts = os.environ.get("ROBODOJO_WUJI_REPORT_CONTACTS", "0") == "1"
    hand_stiffness = float(os.environ.get("ROBODOJO_WUJI_HAND_STIFFNESS", "8.0"))
    hand_damping = float(os.environ.get("ROBODOJO_WUJI_HAND_DAMPING", "0.25"))
    shoulder_stiffness = float(
        os.environ.get("ROBODOJO_FRANKA_SHOULDER_STIFFNESS", "1000.0")
    )
    shoulder_damping = float(
        # The 87 N m arm limit cannot track a 25 Hz joint stream with the
        # generic Franka damping of 200: the drive becomes effort-saturated
        # and joint 7 lagged by 0.237 rad in the no-cloth gate.  These values
        # are the previously measured stable WUJI teacher settings (v27).
        os.environ.get("ROBODOJO_FRANKA_SHOULDER_DAMPING", "20.0")
    )
    shoulder_effort = float(
        os.environ.get("ROBODOJO_FRANKA_SHOULDER_EFFORT", "87.0")
    )
    forearm_stiffness = float(
        os.environ.get("ROBODOJO_FRANKA_FOREARM_STIFFNESS", "400.0")
    )
    forearm_damping = float(
        os.environ.get("ROBODOJO_FRANKA_FOREARM_DAMPING", "8.0")
    )
    forearm_effort = float(
        os.environ.get("ROBODOJO_FRANKA_FOREARM_EFFORT", "12.0")
    )
    spawn_cfg = sim_utils.UrdfFileCfg(
        asset_path=_urdf(side),
        usd_dir=_usd_dir(side),
        usd_file_name="franka_wuji.usd",
        force_usd_conversion=force_conversion,
        fix_base=True,
        root_link_name="base_link",
        merge_fixed_joints=False,
        convert_mimic_joints_to_normal_joints=False,
        # Keep real inter-finger and fingertip-palm contacts live.  The ten
        # known CAD assembly-overlap pairs are filtered explicitly on the USD
        # stage by RobotManager.apply_wuji_self_collision_filters(); globally
        # disabling self-collision allowed fingers to pass through each other.
        self_collision=self_collision,
        # Match RoboDojo's released Franka asset.  A Panda forearm actuator is
        # limited to 12 N m; letting gravity act on the added 20-DoF hand makes
        # the wrist sag and can send the mirrored right arm through a joint
        # limit during a long control interpolation.  The benchmark controls
        # arm dynamics explicitly, so the official fixed-base/zero-gravity
        # policy is the correct one here as well.
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=self_collision,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            fix_root_link=True,
        ),
        activate_contact_sensors=report_contacts,
        joint_drive=converters.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=converters.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness={
                    "panda_joint[1-4]": shoulder_stiffness,
                    "panda_joint[5-7]": forearm_stiffness,
                    hand_expr: hand_stiffness,
                },
                damping={
                    "panda_joint[1-4]": shoulder_damping,
                    "panda_joint[5-7]": forearm_damping,
                    hand_expr: hand_damping,
                },
            ),
        ),
    )
    return ArticulationCfg(
        spawn=spawn_cfg,
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={**reset, hand_expr: 0.0}),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                effort_limit_sim=shoulder_effort,
                stiffness=shoulder_stiffness,
                damping=shoulder_damping,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                effort_limit_sim=forearm_effort,
                stiffness=forearm_stiffness,
                damping=forearm_damping,
            ),
            "wuji_hand": ImplicitActuatorCfg(
                joint_names_expr=[hand_expr],
                effort_limit_sim=2.0,
                stiffness=hand_stiffness,
                damping=hand_damping,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )
