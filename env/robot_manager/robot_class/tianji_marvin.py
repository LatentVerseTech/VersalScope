"""Local M6S-Lite arms and Marvin parallel grippers, native EEF/joint control."""
import numpy as np
from versalscope.tianji_description import asset_root, curobo_yml_path, description


class TianjiMarvin:
    def __init__(self, cfg):
        self.side = cfg["robot_name"].rsplit("_", 1)[-1]
        data = description()["arms"][self.side]
        self.robot_name = cfg["robot_name"]
        self.robot_type = "arm"
        self.is_coupled = False
        self.reset_joint_state_before_settle = True
        self.default_root_pos = data["base_pose"][:3]
        self.default_root_rot = data["base_pose"][3:]
        self.entity_origin_pose = list(data["base_pose"])
        self.grasp_perfect_direction = cfg.get("grasp_perfect_direction")
        self.SceneCfg = None
        self.static_camera_list = None
        self.robot_file = self.mesh_dir = str(asset_root())
        self.urdf_path = data["urdf"]
        self.srdf_path = ""
        self.curobo_yml_path = curobo_yml_path(self.side)
        self.arm_joints_name = data["arm_joints"]
        self.ee_joint_name = self.arm_joints_name[-1]
        self.ee_link_name = data["ee_link"]
        self.base_link = data["base_link"]
        self.ee_type = "gripper"
        # Native two-finger mapping: one aperture command drives both source
        # prismatic joints. The imported rotY mimic did not move its follower.
        self.single_drive_gripper = False
        self.gripper_joints_name = ["marvin_gripper_joint", "marvin_right_finger_joint"]
        self.save_gripper_joints_name = self.gripper_joints_name
        self.gripper_move = {"base": "marvin_gripper_joint", "sign": 1., "mimic": [None, 1., 0.]}
        self.gripper_scale = [0., .05]  # metres per finger: 0 closed, .05 open
        self.gripper_bias = 0.
        self.delta_matrix = self.inv_delta_matrix = self.global_trans_matrix = np.eye(3)
        self.rotate_lim = [0., 0.]
        self.grasp_camera_reference_axis = [0., -1., 0.]
        self.contact_body_names = data["contact_body_names"]
        mount = data["camera_pose"]
        self.camera = [dict(name="cam_wrist", link=self.ee_link_name,
            pos=mount[:3], ori=mount[3:], type="franka_wrist_rgb", mesh="pinhole")]
