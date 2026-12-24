"""DROID's Panda + 2F-85 asset, native RoboDojo EEF interface.

EEF is the measured Robotiq base_link (world XYZ, WXYZ), not Panda's hand
or the finger contact point. The native planner solves this same frame.
"""
from pathlib import Path
import os
import numpy as np
import yaml

from env.global_configs import ROOT_DIR, ROBOTS_PATH


def wrist_camera_mount(cfg):
    """Use the same authored wrist-camera frame as the accepted preview."""
    if 'wrist_camera_pose' in cfg:
        return cfg['wrist_camera_pose']
    if cfg.get('wrist_camera_prim'):
        from pxr import Usd, UsdGeom
        from scipy.spatial.transform import Rotation
        from versalscope.paths import franka_robotiq_usd; default = franka_robotiq_usd()
        stage = Usd.Stage.Open(os.environ.get('ROBODOJO_FRANKA_ROBOTIQ_USD', str(default)))
        path = '/panda/Gripper/Robotiq_2F_85/base_link/' + cfg['wrist_camera_prim']
        matrix = np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation()).T
        return matrix[:3, 3].tolist() + Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()
    return [.011, -.031, -.074, -.420, .570, .576, -.409]


def asset_path(initial_arm_joints=None, instance=None):
    from versalscope.paths import franka_robotiq_usd; default = franka_robotiq_usd()
    path = Path(os.environ.get('ROBODOJO_FRANKA_ROBOTIQ_USD', str(default))).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Franka + Robotiq 2F-85 USD required: {path}')
    from .franka_robotiq_asset import prepare_asset
    return prepare_asset(path, initial_arm_joints=initial_arm_joints, instance=instance)


def planner_config():
    """Reuse native Panda IK; derive the fixed tool frame from the actual USD.

    Arm collision spheres are the original Panda spheres. This is an EEF IK
    adapter, NOT full gripper/payload/inter-arm collision-free motion planning.
    No physics, masses, mimic constraints or assets are rewritten.
    """
    from pxr import Usd, UsdPhysics
    import transforms3d as t3d
    stage = Usd.Stage.Open(str(asset_path()))
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse()
              if p.GetName() == 'panda_hand_joint' and p.IsA(UsdPhysics.FixedJoint)]
    if len(joints) != 1:
        raise ValueError('Expected unique fixed Panda-to-Robotiq joint')
    joint = joints[0]
    if ([p.name for p in joint.GetBody0Rel().GetTargets()] != ['panda_link8'] or
            [p.name for p in joint.GetBody1Rel().GetTargets()] != ['base_link']):
        raise ValueError('Unexpected DROID flange binding')
    def transform(position, quat):
        q = [quat.GetReal(), *quat.GetImaginary()]
        matrix = np.eye(4)
        matrix[:3, :3] = t3d.quaternions.quat2mat(q)
        matrix[:3, 3] = position
        return matrix
    tool = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()) @ np.linalg.inv(
        transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()))
    source = Path(ROBOTS_PATH) / 'franka'
    data = yaml.safe_load((source / 'curobo.yml').read_text())
    k = data['robot_cfg']['kinematics']
    links = [f'panda_link{i}' for i in range(8)]
    k.update(asset_root_path=str(source), urdf_path=str(source / 'panda.urdf'),
             tool_frames=['base_link'], collision_link_names=links, mesh_link_names=links,
             grasp_contact_link_names=[], extra_collision_spheres={},
             extra_links={'base_link': dict(parent_link_name='panda_link8', link_name='base_link',
                 joint_name='robotiq_tool_frame', joint_type='FIXED', fixed_transform=[
                     *tool[:3, 3].tolist(), *t3d.quaternions.mat2quat(tool[:3, :3]).tolist()])})
    k['collision_spheres'] = {n: k['collision_spheres'][n] for n in links}
    k['self_collision_buffer'] = {n: v for n, v in k['self_collision_buffer'].items() if n in links}
    k['self_collision_ignore'] = {n: [v for v in vs if v in links]
                                  for n, vs in k['self_collision_ignore'].items() if n in links}
    # The Robotiq tool branch ends at panda_link8/base_link. Native Panda
    # fingers are not in that kinematic tree, so they must not remain in its
    # cspace or lock_joints (cuRobo otherwise tries to lock absent joints).
    cspace = k['cspace']
    old_names = cspace['joint_names']
    keep = [i for i, name in enumerate(old_names) if name in {f'panda_joint{j}' for j in range(1, 8)}]
    for name, value in list(cspace.items()):
        if isinstance(value, list) and len(value) == len(old_names):
            cspace[name] = [value[i] for i in keep]
    k['lock_joints'] = {}
    data['planner'] = {'frame_bias': [0., 0., 0.]}
    from versalscope.paths import cache_dir
    directory = cache_dir() / 'franka_robotiq'
    directory.mkdir(parents=True, exist_ok=True)
    # Per-process file prevents another asset override replacing a live config.
    path = directory / f'planner-{os.getpid()}.yml'
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(path)


class FrankaRobotiq:
    def asset_for_initial_joints(self, values, instance):
        return asset_path(dict(zip(self.arm_joints_name, values)), instance)

    def __init__(self, cfg):
        self.robot_type = 'arm'
        self.robot_name = cfg['robot_name']
        self.is_coupled = False
        self.reset_joint_state_before_settle = True
        self.default_root_pos = list(cfg['default_root_pos'])
        self.default_root_rot = list(cfg['default_root_rot'])
        self.entity_origin_pose = self.default_root_pos + self.default_root_rot
        self.grasp_perfect_direction = cfg.get('grasp_perfect_direction')
        self.SceneCfg = None
        self.static_camera_list = None
        self.robot_file = str(Path(ROBOTS_PATH) / 'franka')
        self.mesh_dir = self.robot_file
        self.urdf_path = str(Path(self.robot_file) / 'panda.urdf')
        self.srdf_path = ''
        self.curobo_yml_path = planner_config()
        self.arm_joints_name = [f'panda_joint{i}' for i in range(1, 8)]
        self.ee_joint_name = 'panda_hand_joint'
        self.ee_link_name = 'base_link'
        self.base_link = 'panda_link0'
        self.ee_type = 'gripper'
        self.single_drive_gripper = True
        self.gripper_joints_name = ['finger_joint']
        self.save_gripper_joints_name = self.gripper_joints_name
        self.gripper_move = {'base': 'finger_joint', 'sign': -1., 'mimic': [None, 1., 0.]}
        self.gripper_scale = [0., np.pi / 4]  # authored USD: 0 open, 45 degrees closed
        self.gripper_bias = 0.
        self.delta_matrix = np.eye(3)
        self.inv_delta_matrix = np.eye(3)
        self.global_trans_matrix = np.eye(3)
        self.rotate_lim = [0., 0.]
        self.grasp_camera_reference_axis = [1., 0., 0.]
        self.contact_body_names = ['left_inner_finger', 'right_inner_finger']
        mount = wrist_camera_mount(cfg)
        if len(mount) != 7 or not np.isfinite(mount).all() or np.linalg.norm(mount[3:]) < 1e-8:
            raise ValueError('wrist_camera_pose must be finite XYZ + nonzero WXYZ in Robotiq base_link')
        self.camera = [dict(name='cam_wrist', link='Gripper/Robotiq_2F_85/base_link',
            pos=list(mount[:3]), ori=(np.asarray(mount[3:]) / np.linalg.norm(mount[3:])).tolist(),
            type=cfg.get('wrist_camera_type', 'd435'), mesh='pinhole')]
