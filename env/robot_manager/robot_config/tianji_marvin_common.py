"""Tianji simulation drives; CAD limits and generated table-ready home."""
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from versalscope.tianji_description import asset_root, description


@sim_utils.clone
def spawn_tianji(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Import the spherical wrist's internal assembly exclusion before PhysX.

    J6 and J7 have the same origin. The Link5 bearing and Link7 housing CAD
    overlap even at home, but the intervening Link6 prevents the importer's
    normal adjacent-body exclusion. Only this mechanical pair is excluded;
    finger, object, table and other arm contacts retain their native settings.
    """
    from pxr import UsdPhysics
    # Load the converted, independent prismatic joints directly. Re-running
    # the importer in every worker both races on its cache and needlessly
    # activates the version-sensitive URDF extension.
    prim=sim_utils.spawn_from_usd(prim_path,cfg,translation,orientation,**kwargs)
    suffix='L' if '/left/' in cfg.usd_path else 'R'
    bearing=prim.GetChild('Link5_'+suffix)
    housing=prim.GetChild('Link7_'+suffix)
    UsdPhysics.FilteredPairsAPI.Apply(bearing).CreateFilteredPairsRel().AddTarget(housing.GetPath())
    return prim


def get_robot_config(side):
    data = description()["arms"][side]
    names = data["arm_joints"]
    limits = {j.get("name"): j.find("limit").attrib
              for j in ET.parse(data["urdf"]).getroot().findall("joint")
              if j.get("name") in names}
    stiffness = {j: 400. if i < 4 else 120. for i, j in enumerate(names)}
    damping = {j: 30. if i < 4 else 10. for i, j in enumerate(names)}
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            func=spawn_tianji,
            usd_path=str(asset_root() / "usd" / side / "tianji_marvin.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True, max_depenetration_velocity=5.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=16,
                solver_velocity_iteration_count=4, fix_root_link=True)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={
            **dict(zip(names, data["home"])),
            "marvin_gripper_joint": .05, "marvin_right_finger_joint": .05}),
        soft_joint_pos_limit_factor=1.,
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=names,
                effort_limit_sim={j: float(limits[j]["effort"]) for j in names},
                velocity_limit_sim={j: float(limits[j]["velocity"]) for j in names},
                stiffness=stiffness, damping=damping),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["marvin_gripper_joint", "marvin_right_finger_joint"],
                effort_limit_sim=30., velocity_limit_sim=.1, stiffness=2000., damping=20.)})
