"""DROID asset with its authored Robotiq drive and passive mimic followers.

This asset already couples ALL finger joints through PhysX mimic constraints.
USD angular gains are authored per degree; IsaacLab reports gains per radian.
The source USD's stiffness 100 therefore means about 5729.6 Nm/rad, not 100.
Run-local asset overlays can select corrected gains without changing other runs.
"""
import math
import os
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
from env.robot_manager.robot_class.franka_robotiq import asset_path


def get_robot_config():
    # Mimic followers already inherit the motor's motion through their gear
    # constraint. A separate tight velocity bound competes with that constraint.
    # Keep this repair run-local so old/new physics cannot share score rows.
    passive_velocity_limit = (None if os.environ.get(
        'ROBODOJO_FRANKA_MIMIC_VELOCITY_FROM_ASSET') == '1' else 10.)
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset_path()), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=64,
                solver_velocity_iteration_count=4, fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={
            'panda_joint1': 0., 'panda_joint2': -math.pi / 5, 'panda_joint3': 0.,
            'panda_joint4': -4 * math.pi / 5, 'panda_joint5': 0.,
            'panda_joint6': 3 * math.pi / 5, 'panda_joint7': 0.,
            'finger_joint': 0., 'right_outer.*': 0., 'left_inner.*': 0., 'right_inner.*': 0.}),
        soft_joint_pos_limit_factor=1.,
        actuators={
            'shoulder': ImplicitActuatorCfg(joint_names_expr=['panda_joint[1-4]'],
                effort_limit_sim=87., velocity_limit_sim=2.175, stiffness=400., damping=80.),
            'forearm': ImplicitActuatorCfg(joint_names_expr=['panda_joint[5-7]'],
                effort_limit_sim=12., velocity_limit_sim=2.61, stiffness=400., damping=80.),
            'gripper': ImplicitActuatorCfg(joint_names_expr=['finger_joint'],
                effort_limit_sim=16.5, velocity_limit_sim=5., stiffness=None, damping=None),
            'gripper_passive': ImplicitActuatorCfg(
                joint_names_expr=['.*_inner_finger_joint', '.*_inner_finger_knuckle_joint', 'right_outer_knuckle_joint'],
                effort_limit_sim=1., velocity_limit_sim=passive_velocity_limit, stiffness=0., damping=0.)})
