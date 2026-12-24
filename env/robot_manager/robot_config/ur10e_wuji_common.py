"""Isaac Lab articulation config for a composed UR10e + WUJI Hand 2 URDF."""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import converters

from env.global_configs import ROOT_DIR


ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def _urdf(side: str) -> str:
    override = os.environ.get(f"ROBODOJO_UR10E_WUJI_{side.upper()}_URDF")
    if override:
        return str(Path(override).expanduser().resolve())
    return str(
        Path(
            os.environ.get(
                "ROBODOJO_UR10E_WUJI_ASSET_DIR",
                Path(ROOT_DIR) / "external" / "generated" / "ur10e_wuji",
            )
        ).expanduser()
        / f"{side}.urdf"
    )


def _flat_usd(side: str) -> str:
    """Return the materialized one-layer asset when it has been prepared."""
    # Keep the URDF and USD roots independent.  Callers may override
    # ROBODOJO_UR10E_WUJI_ASSET_DIR with a directory containing only source
    # URDFs; treating it as a USD directory would silently select a missing
    # flat asset and re-enable the fragile instanceable conversion.
    usd_root = os.environ.get("ROBODOJO_UR10E_WUJI_USD_DIR")
    if usd_root:
        return str(
            Path(usd_root).expanduser()
            / f"ur10e_wuji_{side}"
            / "ur10e_wuji_flat.usd"
        )
    return str(
        Path(ROOT_DIR)
        / "external"
        / "generated"
        / "usd_flange_v3"
        / f"ur10e_wuji_{side}"
        / "ur10e_wuji_flat.usd"
    )


def _usd_dir(side: str) -> str:
    """Versioned converter cache for the corrected physical flange mount."""
    usd_root = os.environ.get("ROBODOJO_UR10E_WUJI_USD_DIR")
    if usd_root:
        return str(Path(usd_root).expanduser() / f"ur10e_wuji_{side}")
    return str(
        Path(ROOT_DIR)
        / "external"
        / "generated"
        / "usd_flange_v3"
        / f"ur10e_wuji_{side}"
    )


def get_robot_config(side: str) -> ArticulationCfg:
    prefix = "l_" if side == "left" else "r_"
    hand_expr = rf"{prefix}(thumb|index_finger|middle_finger|ring_finger|pinky)_.*"
    # Mirrored reset for two UR bases mounted horizontally on a central torso
    # column.  The shoulder centers are x=+/-0.341, y=-0.760, z=1.050 m;
    # upper arms extend laterally/forward to x=+/-0.790 m like human shoulders,
    # then the forearms reach inward to the original calibrated palm poses.
    # Every arm-link origin remains at or above z=0.835 m.
    arm_reset = {
        "left": {
            "shoulder_pan_joint": 1.627355958970,
            "shoulder_lift_joint": -0.822738220144,
            "elbow_joint": 1.818616832988,
            "wrist_1_joint": 2.145714041336,
            "wrist_2_joint": 1.514236694380,
            "wrist_3_joint": 0.000000000757,
        },
        "right": {
            "shoulder_pan_joint": -1.627355960629,
            "shoulder_lift_joint": -2.318854435581,
            "elbow_joint": -1.818616832365,
            "wrist_1_joint": 0.995878613766,
            "wrist_2_joint": -1.514236693839,
            "wrist_3_joint": 0.000000000084,
        },
    }[side]
    # The one-layer file is generated from the same URDF/PhysX stage by
    # versalscope/flatten_generated_usd.py.  It is preferred because
    # Isaac Sim 5.x can otherwise lose the sibling visual prototypes when an
    # instanceable URDF is referenced from an articulation (physics still
    # works, but RGB shows only the table).  Keep a URDF-conversion fallback
    # so a fresh checkout can still prepare the asset in the usual way.
    flat_path = Path(_flat_usd(side))
    if flat_path.is_file() and os.environ.get("ROBODOJO_UR10E_WUJI_FORCE_URDF", "0") != "1":
        # Keep the flattened stage's global fixed joint, and explicitly apply
        # the same fixed-base policy used by RoboDojo's native arm assets.
        # This avoids a transient gravity/depenetration impulse moving the
        # composed arm away from its calibrated camera frustum at reset.
        spawn_cfg = sim_utils.UsdFileCfg(
            usd_path=str(flat_path),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
        )
    else:
        force_conversion = os.environ.get("ROBODOJO_UR10E_WUJI_FORCE_URDF", "0") == "1"
        spawn_cfg = sim_utils.UrdfFileCfg(
            asset_path=_urdf(side),
            usd_dir=_usd_dir(side),
            usd_file_name="ur10e_wuji.usd",
            force_usd_conversion=force_conversion,
            fix_base=True,
            root_link_name="base_link",
            merge_fixed_joints=False,
            convert_mimic_joints_to_normal_joints=False,
            self_collision=True,
            joint_drive=converters.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=converters.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness={"shoulder_.*": 1320.0, "elbow_joint": 600.0, "wrist_.*": 216.0, hand_expr: 8.0},
                    damping={"shoulder_.*": 72.66, "elbow_joint": 34.64, "wrist_.*": 29.39, hand_expr: 0.25},
                ),
            ),
        )
    return ArticulationCfg(
        spawn=spawn_cfg,
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={**arm_reset, hand_expr: 0.0}
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["shoulder_.*", "elbow_joint", "wrist_.*"],
                effort_limit_sim=330.0,
                stiffness={"shoulder_.*": 1320.0, "elbow_joint": 600.0, "wrist_.*": 216.0},
                damping={"shoulder_.*": 72.66, "elbow_joint": 34.64, "wrist_.*": 29.39},
            ),
            "wuji_hand": ImplicitActuatorCfg(
                joint_names_expr=[hand_expr],
                effort_limit_sim=2.0,
                stiffness=8.0,
                damping=0.25,
            ),
        },
    )
