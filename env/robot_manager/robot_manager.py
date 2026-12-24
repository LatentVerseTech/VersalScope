from collections.abc import Sequence
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
import os
from typing import List, Literal

from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import transforms3d as t3d

from env.environment.isaac.isaac_rl_env import IsaacRLEnv
from env.global_configs import ENV_REGEX_NAMESPACE
from env.planner_manager.curobo_planner import CuroboPlanner
from env.robot_manager.control_manager import ControlManager, MetaControl
from env.robot_manager.gripper import joint_targets
from utils.ensure_usd_path import ensure_usd_path
from utils.wuji_trajectory_safety import (
    BimanualFrankaWUJISafetyGate,
    FrankaWUJISphereModel,
)


class RobotManager:
    def __init__(
        self,
        num_envs: int,
        env_spacing: int,
        config: DictConfig,
        dt,
        device,
    ):
        self.sim: IsaacRLEnv = None
        self.control_manager = ControlManager(num_envs=num_envs, robot_manager=self)
        self.num_envs = num_envs
        self.env_spacing = env_spacing
        self.robots_cfg = config.get("robots", [])
        self.use_graph_planner = bool(config.get("use_graph_planner", False))
        self.device = device
        self.dt = dt
        self._seeds_per_env: list[int] | None = None

        self.robot_list = []
        self.robot_key = []
        self._articulation_env_bindings = {}
        self._joint_read_cache = None
        self._control_env_ids = {}
        self.target_arm_nums = 0
        self.use_scene_cfg = []
        self.planner = dict()
        self.ik_solver = dict()
        self.robot_origin_endpose = None
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        self.wuji_safety_gate = None
        self.last_wuji_safety_result = [None for _ in range(self.num_envs)]
        for idx, cfg in enumerate(self.robots_cfg):
            if not cfg.get("coupled", False):
                robot = self._get_robot(cfg, idx)
                self.robot_list.append(robot)
                self.use_scene_cfg.append(True)
                if robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(robot)
                robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if robot.type == "target" else 0
            else:
                left_robot, right_robot = self._get_robot(cfg, idx)
                self.robot_list.append(left_robot)
                self.use_scene_cfg.append(True)
                self.robot_list.append(right_robot)
                self.use_scene_cfg.append(False)
                if left_robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(left_robot)
                if right_robot.robot_name not in self.planner and cfg.get("need_planner", True):
                    self._setup_planner(right_robot)
                left_robot.type = cfg.get("type", "target")
                right_robot.type = cfg.get("type", "target")
                self.target_arm_nums += 1 if left_robot.type == "target" else 0
                self.target_arm_nums += 1 if right_robot.type == "target" else 0

        self._set_robot_obs_name()
        self._setup_wuji_safety_gate()

    def update_env_seeds(self, seeds: Sequence[int] | None):
        if seeds is None:
            self._seeds_per_env = None
            return
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != self.num_envs:
            raise ValueError(f"seed list length {len(seed_list)} does not match num_envs {self.num_envs}.")
        self._seeds_per_env = seed_list

    def get_robot_obs_name(self):
        obs_list = []
        for idx, robot in enumerate(self.robot_list):
            obs_list.append(self.process_name(robot.arm_name))
            obs_list.append(self.process_name(robot.gripper_name))
        return obs_list

    def set_robot_init_pose(self):
        for idx, robot in enumerate(self.robot_list):
            key = self.robot_key[idx]
            if os.environ.get('ROBODOJO_PHYSICS_DIAGNOSTICS') == '1':
                import json
                print('[ROBODOJO_PHYSICS_PROPERTIES] ' + json.dumps(dict(
                    robot=robot.robot_name, instance=idx, bodies=key.body_names,
                    joints=key.joint_names,
                    mass=key.data.default_mass.detach().cpu().tolist(),
                    inertia=key.data.default_inertia.detach().cpu().tolist(),
                    stiffness=key.data.joint_stiffness.detach().cpu().tolist(),
                    damping=key.data.joint_damping.detach().cpu().tolist(),
                    armature=key.data.joint_armature.detach().cpu().tolist(),
                    velocity_limits=key.data.joint_vel_limits.detach().cpu().tolist(),
                    effort_limits=key.data.joint_effort_limits.detach().cpu().tolist()
                )), flush=True)
            if robot.robot_type == "arm":
                target_joints = key.data.default_joint_pos.clone()
                target_vel = key.data.default_joint_vel.clone()
                # Composed/imported robots opt in to a physical reset at their
                # configured home before scene settling, so the home command
                # does not sweep through objects from the imported spawn pose.
                # Released native assets retain their target-only reset.
                if "wuji" in robot.robot_name or getattr(robot, "reset_joint_state_before_settle", False):
                    key.write_joint_state_to_sim(target_joints, target_vel)
                key.set_joint_position_target(target_joints)
                key.set_joint_velocity_target(target_vel)

    def set_robot_init_state(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = range(self.num_envs)

        state_dict = [{} for _ in range(len(env_idx_list))]
        for idx, robot in enumerate(self.robot_list):
            if robot.robot_type == "arm":
                joint_list = self.get_joint(robot=robot)
                if robot.ee_type == "gripper":
                    gripper_scale = robot.gripper_scale
                    val = gripper_scale[1] if robot.gripper_move["sign"] == 1 else gripper_scale[0]
                    mimic = robot.gripper_move["mimic"]
                    gripper_list = [joint_targets(robot, val) for _ in range(len(joint_list))]
                elif robot.ee_type == "hand":
                    gripper_list = self.get_end_effector_real_val(robot=robot)
                for env_idx in env_idx_list:
                    state_dict[env_idx][self.process_name(robot.arm_name)] = {
                        "position": joint_list[env_idx],
                        "velocity": [0.0] * len(joint_list[env_idx]),
                    }
                    state_dict[env_idx][self.process_name(robot.gripper_name)] = {
                        "position": gripper_list[env_idx],
                        "velocity": [0.0] * len(gripper_list[env_idx]),
                    }

        for env_idx in env_idx_list:
            self.control_manager.update_prev_control(env_idx, MetaControl(state_dict[env_idx]))

    def set_origin_endpose(self):
        for idx, robot in enumerate(self.robot_list):
            delta_endpose = self.get_delta_endpose(robot)
            for env_idx in range(self.num_envs):
                self.robot_origin_endpose[env_idx][robot.arm_name] = deepcopy(delta_endpose[env_idx])

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        link_name = robot.ee_link_name
        return self.get_link_pose(
            robot,
            link_name=link_name,
            env_idx_list=env_idx_list,
            is_relative=is_relative,
        )

    def articulation_index(self, robot_or_key, env_id):
        """Resolve an environment ID to this articulation's native tensor row.

        PhysX orders heterogeneous articulations independently of the env_N
        namespace. Both state reads and indexed writes must use this mapping;
        environment origins and scene objects remain indexed by env_id.
        """
        key = (robot_or_key if hasattr(robot_or_key, "root_physx_view") else
               self.robot_key[self.robot_list.index(robot_or_key)])
        view = key.root_physx_view
        bindings = self._articulation_env_bindings
        binding = bindings.get(id(key))
        if binding is None or binding[0] is not view:
            rows = {}
            for row, path in enumerate(view.prim_paths):
                parts = str(path).split("/")
                matches = [int(part[4:]) for part in parts
                           if part.startswith("env_") and part[4:].isdigit()]
                if len(matches) != 1 or matches[0] in rows:
                    raise ValueError("Ambiguous native robot environment: " + str(path))
                rows[matches[0]] = row
            if set(rows) != set(range(self.num_envs)):
                raise ValueError("Native robot bindings do not cover the configured environments")
            binding = view, rows
            bindings[id(key)] = binding
        return binding[1][int(env_id)]

    def articulation_indices(self, robot_or_key, env_ids=None):
        """Native rows in the same order as the requested environment IDs."""
        if env_ids is None:
            env_ids = range(self.num_envs)
        return [self.articulation_index(robot_or_key, env_id) for env_id in env_ids]

    @contextmanager
    def joint_read_scope(self):
        """Share measured robot reads in one synchronous scope, never across physics."""
        previous = self._joint_read_cache
        self._joint_read_cache = {} if previous is None else previous
        try:
            yield
        finally:
            self._joint_read_cache = previous

    def _joint_positions_cpu(self, key):
        cache = self._joint_read_cache
        if cache is None:
            return key.data.joint_pos.detach().cpu().numpy()
        identity = id(key)
        if identity not in cache:
            cache[identity] = key.data.joint_pos.detach().cpu().numpy().copy()
        return cache[identity]

    def get_link_pose(self, robot, link_name, env_idx_list=None, is_relative=False):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        key = self.robot_key[self.robot_list.index(robot)]
        entity_link = key.body_names

        if link_name not in entity_link:
            raise ValueError(f"Link name {link_name} not found in robot {robot.robot_name}")

        link_idx = entity_link.index(link_name)
        selected = [i for i in range(self.num_envs) if i in env_idx_list]
        results = dict.fromkeys(range(self.num_envs))
        if selected:
            cache = self._joint_read_cache
            rows = self.articulation_indices(key, selected)
            if cache is not None:
                # One small measured body buffer serves all links and frames.
                # Gathering each link on CUDA first launches tiny kernels and
                # synchronizes again for world/relative reads of the same pose.
                cache_key = ('body_link_pose_w', id(key))
                if cache_key not in cache:
                    cache[cache_key] = key.data.body_link_pose_w.detach().cpu().numpy().copy()
                poses = cache[cache_key][rows, link_idx].copy()
            else:
                poses = key.data.body_link_pose_w[rows, link_idx].detach().cpu().numpy()
            if is_relative:
                origins = None if cache is None else cache.get('env_origins')
                if origins is None:
                    origins = self.scene.env_origins.detach().cpu().numpy()
                    if cache is not None:
                        cache['env_origins'] = origins
                poses[:, :3] -= origins[selected]
            for index, env_idx in enumerate(selected):
                results[env_idx] = poses[index].copy()
        return results

    def get_joint(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        arm_indices = robot.arm_joint_indices
        joint_state = self._joint_positions_cpu(key)
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                row = self.articulation_index(key, env_idx)
                results[env_idx] = np.array(joint_state[row][arm_indices], copy=True)
            else:
                results[env_idx] = None
        return results

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))

        results = {}
        key = self.robot_key[self.robot_list.index(robot)]
        gripper_indices = robot.gripper_joint_indices
        joint_state = self._joint_positions_cpu(key)
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                row = self.articulation_index(key, env_idx)
                results[env_idx] = np.array(joint_state[row][gripper_indices], copy=True)
            else:
                results[env_idx] = None
        return results

    def get_delta_endpose(self, robot, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        delta_matrix = robot.delta_matrix
        real_endpose = self.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
        results = {}
        for env_idx in range(self.num_envs):
            if env_idx in env_idx_list:
                ee_pose = real_endpose[env_idx]
                endpose_arr = np.eye(4)
                endpose_arr[:3, :3] = t3d.quaternions.quat2mat(ee_pose[-4:]) @ delta_matrix
                endpose_arr[:3, 3] = ee_pose[:3]
                res = endpose_arr[:3, 3].tolist() + t3d.quaternions.mat2quat(endpose_arr[:3, :3]).tolist()
                results[env_idx] = res
            else:
                results[env_idx] = None
        return results

    def get_robot_by_arm_name(self, arm_name):
        for robot in self.robot_list:
            if robot.arm_name == arm_name:
                return robot
        raise ValueError(f"No robot found with arm name: {arm_name}")

    def get_robot_by_gripper_name(self, gripper_name):
        for robot in self.robot_list:
            if robot.gripper_name == gripper_name:
                return robot
        raise ValueError(f"No robot found with gripper name: {gripper_name}")

    def plan_endeffector_joint(
        self,
        env_idx: int,
        arm_tag: str,
        target_val=None,
        result=None,
        need_plan: bool = True,
        control_step_num=100,
    ):
        if not need_plan:
            robot = self.get_robot_by_arm_name(arm_tag)
            control_info_list = []
            for i in range(result["position"].shape[0]):
                control_info = dict()
                control_info[self.process_name(robot.gripper_name)] = {
                    "position": result["position"][i],
                    "velocity": [0.0] * result["position"][i].shape[0],
                }
                control_info_list.append(control_info)
            return control_info_list

        robot = self.get_robot_by_arm_name(arm_tag)
        if robot.ee_type == "gripper":
            scale = robot.gripper_scale
            target_arr = np.asarray(target_val, dtype=float).reshape(-1)
            if target_arr.size > 1 and target_arr.size == len(robot.gripper_joint_indices):
                real_val = target_arr.tolist()
            else:
                target_scalar = float(target_arr.reshape(-1)[0])
                val = (
                    target_scalar * (scale[1] - scale[0]) + scale[0]
                    if robot.gripper_move["sign"] == 1
                    else -target_scalar * (scale[1] - scale[0]) + scale[1]
                )
                real_val = joint_targets(robot, val)
        elif robot.ee_type == "hand":
            real_val = np.asarray(target_val, dtype=float).reshape(-1).tolist()

        control_info_list = []
        now_endeffector_joint = self.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]

        now_arr = np.asarray(now_endeffector_joint, dtype=float).reshape(-1)
        target_arr = np.asarray(real_val, dtype=float).reshape(-1)
        if now_arr.size == 1 and target_arr.size > 1:
            now_arr = np.full_like(target_arr, float(now_arr.item()))
        if now_arr.size != target_arr.size:
            raise ValueError(
                f"Endeffector joint size mismatch: now={now_arr.size}, target={target_arr.size} for {robot.robot_name}"
            )

        interp_n = int(control_step_num * 0.9)
        for step in range(control_step_num):
            if interp_n <= 1:
                pos = target_arr
            elif step < interp_n:
                alpha = step / float(interp_n - 1)
                pos = now_arr + (target_arr - now_arr) * alpha
            else:
                pos = target_arr
            control_info = dict()
            control_info[self.process_name(robot.gripper_name)] = {
                "position": pos.tolist(),
                "velocity": [0.0] * len(real_val),
            }
            control_info_list.append(control_info)

        return control_info_list

    def plan_ee(
        self,
        env_idx: int,
        arm_tag: str,
        result=None,
        need_plan: bool = False,
    ):
        if result is None or result["status"] != "Success":
            return None
        robot = self.get_robot_by_arm_name(arm_tag)
        control_info_list = []
        for i in range(result["position"].shape[0]):
            control_info = dict()
            control_info[self.process_name(robot.arm_name)] = {
                "position": result["position"][i],
                "velocity": result["velocity"][i],
            }
            control_info_list.append(control_info)
        return control_info_list

    def solve_ik(
        self,
        target_pose: List[float],
        env_idx: int,
        robot,
        trans: Literal["relative", "world"] = "world",
        hand_target=None,
        seed_joint_pos=None,
        return_seeds=1,
        control_dt=None,
        max_joint_step_rad=None,
    ):
        now_qpos = (self.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if seed_joint_pos is None else seed_joint_pos)
        trans_target_pose = deepcopy(target_pose)
        if trans == "relative":
            trans_target_pose = self._trans_from_endlink_to_gripper(target_pose, robot)
        if hasattr(robot, "local_wrist_ik"):
            return robot.local_wrist_ik.solve(now_qpos, trans_target_pose)
        planner = self.ik_solver[robot.robot_name]
        # Match the measured wrist and collision geometry, including the
        # simulator's normalized root rotation and this environment's origin.
        robot_pose = self.get_link_pose(robot, robot.base_link, [env_idx], is_relative=True)[env_idx]
        hand_phase = None
        if "wuji" in robot.robot_name:
            if hand_target is None:
                hand_target = self.get_end_effector_real_val(
                    robot, env_idx_list=[env_idx]
                )[env_idx]
            hand_phase = robot.classify_hand_phase(hand_target)
        joint_limits = None
        if max_joint_step_rad is not None and float(max_joint_step_rad) > 0.0:
            try:
                body = self.robot_key[self.robot_list.index(robot)]
                row = self.articulation_index(body, env_idx)
                joint_limits = body.data.soft_joint_pos_limits[row, robot.arm_joint_indices].detach().cpu().numpy()
            except Exception:
                joint_limits = None
        result = planner.solve_ik_to_joint(
            now_qpos,
            trans_target_pose,
            real_robot_pose=robot_pose,
            hand_phase=hand_phase,
            return_seeds=return_seeds,
            control_dt=control_dt,
            max_joint_step_rad=max_joint_step_rad,
            joint_limits=joint_limits,
        )
        result["hand_phase"] = hand_phase
        return result

    def _setup_wuji_safety_gate(self):
        wuji_robots = {
            robot.side: robot
            for robot in self.robot_list
            if "wuji" in robot.robot_name and hasattr(robot, "side")
        }
        if not wuji_robots:
            return
        if set(wuji_robots) != {"left", "right"}:
            raise ValueError(
                "The WUJI trajectory safety gate currently requires one left and one right "
                f"articulation, got {sorted(wuji_robots)}"
            )
        models = {
            side: FrankaWUJISphereModel(
                robot.urdf_path,
                robot.curobo_phase_yml_paths["open"],
                side,
                robot.entity_origin_pose,
                arm_joint_names=robot.arm_joints_name,
            )
            for side, robot in wuji_robots.items()
        }
        self.wuji_safety_gate = BimanualFrankaWUJISafetyGate(models)
        for side, robot in wuji_robots.items():
            if getattr(robot, "use_local_wrist_ik", False):
                from env.planner_manager.local_wrist_ik import LocalWristIK
                robot.local_wrist_ik = LocalWristIK(
                    models[side], robot.ee_link_name, robot.max_ik_joint_step
                )

    def validate_wuji_control_info(self, control_info: dict, env_idx: int):
        """Audit the exact joint interpolation represented by ``control_info``."""
        if self.wuji_safety_gate is None:
            return None
        wuji_robots = {
            robot.side: robot
            for robot in self.robot_list
            if "wuji" in robot.robot_name and hasattr(robot, "side")
        }
        start = {}
        target = {}
        for side in ("left", "right"):
            robot = wuji_robots[side]
            current_arm = np.asarray(
                self.get_joint(robot, env_idx_list=[env_idx])[env_idx], dtype=np.float64
            ).reshape(7)
            current_hand = np.asarray(
                self.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx],
                dtype=np.float64,
            ).reshape(20)
            arm_key = self.process_name(robot.arm_name)
            hand_key = self.process_name(robot.gripper_name)
            target_arm = np.asarray(
                control_info.get(arm_key, {}).get("position", current_arm), dtype=np.float64
            ).reshape(7)
            target_hand = np.asarray(
                control_info.get(hand_key, {}).get("position", current_hand), dtype=np.float64
            ).reshape(20)
            start[side] = np.concatenate((current_arm, current_hand))
            target[side] = np.concatenate((target_arm, target_hand))
        result = self.wuji_safety_gate.validate(start, target)
        self.last_wuji_safety_result[env_idx] = result.as_dict()
        return result

    def process_name(self, name):
        if name.endswith("_state"):
            return name
        else:
            return name + "_joint_state"

    def restore_name(self, processed_name):
        if processed_name.endswith("_joint_state"):
            name = processed_name[:-12]
            if name.startswith("ee"):
                return "arm" + name[2:]
            else:
                return name
        else:
            return processed_name

    def control_robot(
        self,
        meta_control_list=None,
    ):
        sim = self.sim.sim
        scene = self.scene
        num_envs = scene.num_envs
        plan_num, plan_lst = 0, []
        for env_idx in range(num_envs):
            if isinstance(meta_control_list[env_idx], MetaControl):
                plan_num += 1
                plan_lst.append(env_idx)
        if not plan_num:
            return
        # Resolve the complete bimanual command once per environment/physics
        # tick. get_action() reads BOTH grippers for their native closing cap;
        # resolving it inside the robot loop duplicated those GPU readbacks.
        actions = [meta_control_list[i].get_action(self, env_idx=i) for i in plan_lst]
        for robot in self.robot_list:
            if robot.robot_type == "arm":
                action_dim = len(robot.arm_joint_indices)
                gripper_dim = len(robot.gripper_joint_indices)
                arm = self.robot_key[self.robot_list.index(robot)]
                rows = tuple(self.articulation_indices(arm, plan_lst))
                index_key = (str(sim.device), rows)
                if index_key not in self._control_env_ids:
                    self._control_env_ids[index_key] = torch.tensor(
                        rows, dtype=torch.int32, device=sim.device)
                env_ids = self._control_env_ids[index_key]
                # These native commands are host arrays. Pack all target
                # channels before one upload instead of allocating/copying
                # a tiny CUDA tensor for every channel of every environment.
                packed = np.empty((plan_num, 2*action_dim+gripper_dim), dtype=np.float32)
                arm_key, grip_key = self.process_name(robot.arm_name), self.process_name(robot.gripper_name)
                position_dim = action_dim+gripper_dim
                for i, action in enumerate(actions):
                    packed[i, :action_dim] = action[arm_key]["position"]
                    packed[i, action_dim:position_dim] = action[grip_key]["position"]
                    packed[i, position_dim:] = action[arm_key]["velocity"]
                targets = torch.as_tensor(packed, device=sim.device)
                # One position write for arm + fingers. Joint order is explicit;
                # no assumption that imported articulation indices are adjacent.
                arm.set_joint_position_target(
                    targets[:, :position_dim], joint_ids=[*robot.arm_joint_indices,
                    *robot.gripper_joint_indices], env_ids=env_ids)
                arm.set_joint_velocity_target(targets[:, position_dim:],
                    joint_ids=robot.arm_joint_indices, env_ids=env_ids)
            else:
                pass

    def _trans_from_endlink_to_gripper(self, target_pose, robot):
        inv_delta_matrix = robot.inv_delta_matrix
        target_pose_arr = np.array(target_pose)
        gripper_pose_pos, gripper_pose_quat = (
            deepcopy(target_pose_arr[0:3]),
            deepcopy(target_pose_arr[-4:]),
        )
        gripper_pose_mat = t3d.quaternions.quat2mat(gripper_pose_quat)
        gripper_pose_mat = gripper_pose_mat @ inv_delta_matrix
        gripper_pose_quat = t3d.quaternions.mat2quat(gripper_pose_mat)
        return list(gripper_pose_pos) + list(gripper_pose_quat)

    def reset(self):
        self.control_manager.reset()
        if self.robot_key is None or len(self.robot_key) == 0:
            self._setup_robot_key()
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]
        self.set_robot_init_pose()

    def _load_camera_cfg(self, config: DictConfig):
        was_struct = OmegaConf.is_struct(config)
        OmegaConf.set_struct(config, False)

        def _get_robot_mount_name(i: int, idx: int):
            if not self.use_scene_cfg[i]:
                return f"robot{idx - 1}", idx
            return f"robot{idx}", idx + 1

        def _apply_camera_cfg(camera_cfg: dict, target_cfg: dict, robot_mount_name: str):
            target_cfg["mount_link"] = f"{robot_mount_name}/{camera_cfg['link']}"
            pos = camera_cfg.get("pos", None)
            if pos is not None:
                target_cfg["pos"] = pos
            ori = camera_cfg.get("ori", None)
            if ori is not None:
                target_cfg["ori"] = ori
            type = camera_cfg.get("type", None)
            if type is not None:
                target_cfg["type"] = type
            mesh = camera_cfg.get("mesh", None)
            if mesh is not None:
                target_cfg["mesh"] = mesh
            if camera_cfg.get("visual_mount") is not None:
                target_cfg["visual_mount"] = camera_cfg["visual_mount"]

        try:
            # wrist camera
            idx = 0
            for i, robot in enumerate(self.robot_list):
                if robot.type != "target":
                    continue
                robot_mount_name, idx = _get_robot_mount_name(i, idx)
                camera_cfg = getattr(robot, "camera", None)
                if camera_cfg is None:
                    continue

                for camera in camera_cfg:
                    name = camera.get("name", None)
                    if name.endswith("_wrist"):
                        if self.target_arm_nums == 1:
                            camera_name = name
                        elif self.target_arm_nums == 2:
                            camera_name = (
                                name.replace("cam_", "cam_left_", 1)
                                if i == 0
                                else name.replace("cam_", "cam_right_", 1)
                            )
                        else:
                            camera_name = f"{name}{i}"
                    elif not self.use_scene_cfg[i]:
                        continue
                    else:
                        camera_name = name

                    config[camera_name] = {
                        "camera": {},
                    }
                    _apply_camera_cfg(
                        camera,
                        config[camera_name]["camera"],
                        robot_mount_name,
                    )
        finally:
            OmegaConf.set_struct(config, was_struct)

    def _setup_robot_key(self):
        idx = 0
        for i in range(len(self.robot_list)):
            if not self.use_scene_cfg[i]:
                self.robot_key.append(self.scene[f"robot{idx - 1}"])
            else:
                self.robot_key.append(self.scene[f"robot{idx}"])
                idx += 1
        for idx, robot in enumerate(self.robot_list):
            # WUJI's URDF order is semantic (thumb, index, middle, ring,
            # pinky, four joints per digit), while PhysX stores the same DoFs
            # breadth-first (all MCP flexions, then abductions, and so on).
            # Preserve the descriptor order so proprioception, named poses,
            # cuRobo lock joints, and outgoing actions all use one contract.
            robot.gripper_joint_indices, gripper_names = self.robot_key[idx].find_joints(
                robot.gripper_joints_name, preserve_order=True
            )
            robot.gripper_joints_name = gripper_names

            if robot.robot_type == "arm":
                robot.arm_joint_indices, arm_names = self.robot_key[idx].find_joints(
                    robot.arm_joints_name, preserve_order=True
                )
                robot.arm_joints_name = arm_names
                robot.action_dim = len(robot.arm_joint_indices)

            robot.base_link_origin_pose = self.get_link_pose(
                robot,
                link_name=robot.base_link,
                env_idx_list=[0],
                is_relative=True,
            )[0]

    def initialize(self, sim: IsaacRLEnv):
        self.sim = sim
        self.scene = sim.scene

    def apply_robot_visual_materials(self):
        from env.robot_manager.visual_materials import apply_rizon_wuji_materials

        for robot_idx, robot in enumerate(self.robot_list):
            if robot.robot_name.startswith("tianji_marvin_"):
                from versalscope.tianji_visuals import apply_visuals
                for env_idx in range(self.num_envs):
                    apply_visuals(sim_utils.get_current_stage(),
                        f"/World/envs/env_{env_idx}/robot{robot_idx}", robot.side)
                continue
            if not robot.robot_name.startswith("rizon4_wuji_"):
                continue
            for env_idx in range(self.num_envs):
                root = f"/World/envs/env_{env_idx}/robot{robot_idx}"
                counts = apply_rizon_wuji_materials(sim_utils.get_current_stage(), root)
                print(f"[Rizon/WUJI appearance] {root}: {counts}")

    def apply_wuji_pad_physics_material(self):
        """Bind a realistic rubber material to WUJI distal finger pads.

        The composed WUJI URDF/USD assets contain collision geometry but no
        physics-material binding.  Leaving those colliders at the PhysX
        default lets a cloth cuff survive a vertical lift yet slide out as
        soon as the hand applies the tangential load required by a folding
        arc.  Bind only the distal phalanges and tips: the arm, palm, table,
        and garment retain their benchmark physics, and no adhesion or
        artificial attachment is introduced.
        """
        wuji_robots = [
            (idx, robot)
            for idx, robot in enumerate(self.robot_list)
            if "wuji" in robot.robot_name
        ]
        if not wuji_robots:
            return

        material_path = "/World/Materials/wuji_rubber_pad"
        material_cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.25,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="max",
            restitution_combine_mode="min",
        )
        material_cfg.func(material_path, material_cfg)

        beta2_pad_suffixes = tuple(
            f"{finger}_tip_sensor_frame"
            for finger in (
                "thumb",
                "index_finger",
                "middle_finger",
                "ring_finger",
                "pinky",
            )
        )
        beta1_fallback_suffixes = tuple(
            f"{finger}_distal"
            for finger in (
                "thumb",
                "index_finger",
                "middle_finger",
                "ring_finger",
                "pinky",
            )
        )
        # The collision children imported from the WUJI URDF are USD instance
        # proxies.  Isaac Lab's bind_physics_material() deliberately skips
        # those proxies, so calling it on the collision paths only produces a
        # warning and leaves PhysX at its default friction.  USD material
        # bindings are inheritable: author the physics-purpose binding on the
        # non-instanced distal link instead and make it stronger than any
        # binding inside the referenced collision asset.
        from pxr import UsdShade

        stage = sim_utils.get_current_stage()
        material = UsdShade.Material(stage.GetPrimAtPath(material_path))
        authored_paths = []
        selected_links = {}
        for env_idx in range(self.num_envs):
            for robot_idx, robot in wuji_robots:
                prefix = f"{robot.side[0]}_"
                robot_root = f"/World/envs/env_{env_idx}/robot{robot_idx}"
                has_beta2_pads = all(
                    stage.GetPrimAtPath(f"{robot_root}/{prefix}{suffix}").IsValid()
                    for suffix in beta2_pad_suffixes
                )
                pad_suffixes = (
                    beta2_pad_suffixes if has_beta2_pads else beta1_fallback_suffixes
                )
                selected_links[(env_idx, robot_idx)] = pad_suffixes
                for suffix in pad_suffixes:
                    pad_path = (
                        f"{robot_root}/{prefix}{suffix}"
                    )
                    pad_prim = stage.GetPrimAtPath(pad_path)
                    if not pad_prim.IsValid():
                        raise RuntimeError(f"WUJI pad link is missing: {pad_path}")
                    if pad_prim.IsInstanceProxy():
                        raise RuntimeError(
                            f"WUJI pad link unexpectedly became an instance proxy: {pad_path}"
                        )
                    binding_api = (
                        UsdShade.MaterialBindingAPI(pad_prim)
                        if pad_prim.HasAPI(UsdShade.MaterialBindingAPI)
                        else UsdShade.MaterialBindingAPI.Apply(pad_prim)
                    )
                    binding_api.Bind(
                        material,
                        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                        materialPurpose="physics",
                    )
                    relationship = pad_prim.GetRelationship("material:binding:physics")
                    targets = relationship.GetTargets() if relationship.IsValid() else []
                    if str(material.GetPath()) not in {str(path) for path in targets}:
                        raise RuntimeError(
                            f"WUJI pad material binding was not authored on {pad_path}: {targets}"
                        )
                    authored_paths.append(pad_path)

        expected_count = sum(len(suffixes) for suffixes in selected_links.values())
        if len(authored_paths) != expected_count:
            raise RuntimeError(
                f"WUJI pad material binding count mismatch: "
                f"expected={expected_count}, authored={len(authored_paths)}"
            )
        print(
            "[WUJI] rubber pad physics material bound by inheritance: "
            f"links={len(authored_paths)}, static_friction=1.25, "
            "dynamic_friction=1.0"
        )

    def apply_wuji_self_collision_filters(self):
        """Enable WUJI self-contact while filtering only known CAD overlaps.

        The official WUJI Hand 2 MJCF declares ten exclusions per hand: each
        finger's proximal and proximal-abduction bodies overlap the wrist at
        the assembly interface.  All inter-finger and fingertip-palm pairs
        remain live.  The composed Franka articulation adds one further rigid
        assembly pair: Panda link 7 and the WUJI mount are separated in the
        URDF tree by meshless Panda link 8, so the importer does not recognize
        them as adjacent even though their CAD shells meet.  Authoring these
        USD ``FilteredPairsAPI`` relationships reproduces the physical
        assembly without globally disabling articulation self-collision.
        Beta2 also adds a physical sensor pad as a fixed child of each distal
        link.  Its shell joins the middle phalanx across the intervening
        distal link; because that is a two-edge chain, the URDF importer does
        not apply its normal parent/child exclusion.  Filter those five
        same-digit rigid assembly seams as well.  This is the same explicit
        contract used by the 433-sphere cuRobo model.
        """
        wuji_robots = [
            (idx, robot)
            for idx, robot in enumerate(self.robot_list)
            if "wuji" in robot.robot_name
        ]
        if not wuji_robots:
            return

        from pxr import UsdPhysics

        stage = sim_utils.get_current_stage()
        filter_mode = os.environ.get("ROBODOJO_WUJI_FILTER_MODE", "official")
        valid_filter_modes = {
            "official",
            "all",
            "hand",
            "cross_digit",
            "wrist",
            "same_digit",
        }
        if filter_mode not in valid_filter_modes:
            raise ValueError(f"unknown ROBODOJO_WUJI_FILTER_MODE={filter_mode!r}")
        fingers = (
            "thumb",
            "index_finger",
            "middle_finger",
            "ring_finger",
            "pinky",
        )
        authored_pairs = []
        for env_idx in range(self.num_envs):
            for robot_idx, robot in wuji_robots:
                prefix = f"{robot.side[0]}_"
                robot_root = f"/World/envs/env_{env_idx}/robot{robot_idx}"
                wrist_path = f"{robot_root}/{prefix}wrist"
                wrist_prim = stage.GetPrimAtPath(wrist_path)
                if not wrist_prim.IsValid():
                    raise RuntimeError(f"WUJI wrist link is missing: {wrist_path}")
                for finger in fingers:
                    for suffix in ("proximal", "proximal_abd"):
                        link_path = f"{robot_root}/{prefix}{finger}_{suffix}"
                        link_prim = stage.GetPrimAtPath(link_path)
                        if not link_prim.IsValid():
                            raise RuntimeError(
                                f"WUJI self-collision exclusion link is missing: {link_path}"
                            )
                        api = (
                            UsdPhysics.FilteredPairsAPI(link_prim)
                            if link_prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                            else UsdPhysics.FilteredPairsAPI.Apply(link_prim)
                        )
                        relation = api.CreateFilteredPairsRel()
                        relation.AddTarget(wrist_prim.GetPath())
                        targets = {str(path) for path in relation.GetTargets()}
                        if str(wrist_prim.GetPath()) not in targets:
                            raise RuntimeError(
                                f"failed to author WUJI filtered pair: "
                                f"{link_path} <-> {wrist_path}"
                            )
                        authored_pairs.append((link_path, wrist_path))

                    middle_path = f"{robot_root}/{prefix}{finger}_middle"
                    sensor_path = f"{robot_root}/{prefix}{finger}_tip_sensor_frame"
                    middle_prim = stage.GetPrimAtPath(middle_path)
                    sensor_prim = stage.GetPrimAtPath(sensor_path)
                    if not middle_prim.IsValid() or not sensor_prim.IsValid():
                        raise RuntimeError(
                            "WUJI Beta2 pad assembly links are missing: "
                            f"{middle_path}, {sensor_path}"
                        )
                    middle_api = (
                        UsdPhysics.FilteredPairsAPI(middle_prim)
                        if middle_prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                        else UsdPhysics.FilteredPairsAPI.Apply(middle_prim)
                    )
                    middle_relation = middle_api.CreateFilteredPairsRel()
                    middle_relation.AddTarget(sensor_prim.GetPath())
                    if str(sensor_prim.GetPath()) not in {
                        str(path) for path in middle_relation.GetTargets()
                    }:
                        raise RuntimeError(
                            f"failed to author WUJI Beta2 pad assembly pair: "
                            f"{middle_path} <-> {sensor_path}"
                        )
                    authored_pairs.append((middle_path, sensor_path))

                mount_path = f"{robot_root}/{prefix}mount"
                mount_parent_link = getattr(robot, "wuji_mount_parent_link", "panda_link7")
                panda_link7_path = f"{robot_root}/{mount_parent_link}"
                mount_prim = stage.GetPrimAtPath(mount_path)
                panda_link7_prim = stage.GetPrimAtPath(panda_link7_path)
                if not mount_prim.IsValid() or not panda_link7_prim.IsValid():
                    raise RuntimeError(
                        "WUJI/arm assembly links are missing: "
                        f"{mount_path}, {panda_link7_path}"
                    )
                mount_api = (
                    UsdPhysics.FilteredPairsAPI(mount_prim)
                    if mount_prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                    else UsdPhysics.FilteredPairsAPI.Apply(mount_prim)
                )
                mount_relation = mount_api.CreateFilteredPairsRel()
                mount_relation.AddTarget(panda_link7_prim.GetPath())
                if str(panda_link7_prim.GetPath()) not in {
                    str(path) for path in mount_relation.GetTargets()
                }:
                    raise RuntimeError(
                        f"failed to author arm/WUJI assembly filtered pair: "
                        f"{mount_path} <-> {panda_link7_path}"
                    )
                authored_pairs.append((mount_path, panda_link7_path))

                if filter_mode != "official":
                    # Diagnostic only: retain self-collision on at the
                    # articulation level, but filter every intra-articulation
                    # rigid-body pair.  If this matches the global-off A/B
                    # result, runtime FilteredPairsAPI authoring is effective
                    # and the offending group can be narrowed systematically.
                    rigid_prims = [
                        child
                        for child in stage.GetPrimAtPath(robot_root).GetChildren()
                        if child.HasAPI(UsdPhysics.RigidBodyAPI)
                    ]
                    finger_tokens = (
                        "thumb",
                        "index_finger",
                        "middle_finger",
                        "ring_finger",
                        "pinky",
                    )

                    def _finger(name):
                        return next(
                            (finger for finger in finger_tokens if finger in name),
                            None,
                        )

                    diagnostic_pairs = 0
                    for first_index, first_prim in enumerate(rigid_prims):
                        for second_prim in rigid_prims[first_index + 1 :]:
                            first_name = first_prim.GetName()
                            second_name = second_prim.GetName()
                            first_is_hand = first_name.startswith(prefix)
                            second_is_hand = second_name.startswith(prefix)
                            first_finger = _finger(first_name)
                            second_finger = _finger(second_name)
                            select = filter_mode == "all"
                            if filter_mode == "hand":
                                select = first_is_hand and second_is_hand
                            elif filter_mode == "cross_digit":
                                select = (
                                    first_finger is not None
                                    and second_finger is not None
                                    and first_finger != second_finger
                                )
                            elif filter_mode == "wrist":
                                roots = {f"{prefix}wrist", f"{prefix}mount"}
                                select = (
                                    first_name in roots and second_is_hand
                                ) or (
                                    second_name in roots and first_is_hand
                                )
                            elif filter_mode == "same_digit":
                                select = (
                                    first_finger is not None
                                    and first_finger == second_finger
                                )
                            if not select:
                                continue
                            first_api = (
                                UsdPhysics.FilteredPairsAPI(first_prim)
                                if first_prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                                else UsdPhysics.FilteredPairsAPI.Apply(first_prim)
                            )
                            relation = first_api.CreateFilteredPairsRel()
                            relation.AddTarget(second_prim.GetPath())
                            diagnostic_pairs += 1
                    print(
                        f"[WUJI] diagnostic filter side={robot.side}, "
                        f"mode={filter_mode}, selected_pairs={diagnostic_pairs}"
                    )

        expected_count = self.num_envs * len(wuji_robots) * 16
        if len(authored_pairs) != expected_count:
            raise RuntimeError(
                "WUJI self-collision filter count mismatch: "
                f"expected={expected_count}, authored={len(authored_pairs)}"
            )
        print(
            "[WUJI] self-collision enabled with official assembly filters: "
            f"pairs={len(authored_pairs)}, mode={filter_mode}; "
            "inter-finger contacts remain live in official mode"
        )

    def close(self):
        self.control_manager.reset()
        self.robot_key.clear()
        self._articulation_env_bindings.clear()
        self.robot_origin_endpose = [dict() for _ in range(self.num_envs)]
        self.robot_init_joint = [dict() for _ in range(self.num_envs)]

    def _get_SceneCfg(self, num_envs, env_spacing, replicate_physics=False):
        scene_cfg = InteractiveSceneCfg(
            num_envs=num_envs,
            env_spacing=env_spacing,
            replicate_physics=replicate_physics,
        )

        # Humanoid-style support for the bimanual WUJI embodiment: one central
        # torso column stays outside the rear table edge.  A high forward boom
        # carries a compact shoulder block to y=-.52, where both Panda bases
        # mount laterally.  The support is visual-only: the fixed robot bases
        # deliberately overlap their mounting block, and treating this CAD
        # attachment as an external collider creates a permanent false contact.
        wuji_robots = [r for r in self.robot_list if "wuji" in r.robot_name]
        if wuji_robots:
            plinth_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.08, 0.11, 0.14),
                metallic=0.75,
                roughness=0.32,
            )
            supports = (
                ("torso_column", (0.32, 0.26, 1.00), (0.0, -0.76, 0.50)),
                ("shoulder_riser", (0.30, 0.24, 0.40), (0.0, -0.76, 1.10)),
                ("forward_boom", (0.22, 0.48, 0.18), (0.0, -0.64, 1.20)),
                ("shoulder_block", (0.34, 0.22, 0.20), (0.0, -0.52, 1.20)),
            )
            if all(r.robot_name.startswith("rizon4_") for r in wuji_robots):
                # Rizon's longer arm needs no Panda shoulder extension; the
                # rear mounts leave room to bring palm-up hands to the near edge.
                supports = (
                    ("torso_column", (0.32, 0.26, 1.00), (0.0, -0.76, 0.50)),
                    ("shoulder_riser", (0.30, 0.24, 0.40), (0.0, -0.76, 1.10)),
                    ("shoulder_block", (0.34, 0.22, 0.20), (0.0, -0.76, 1.20)),
                    ("camera_boom", (0.04, 0.44, 0.04), (0.0, -0.54, 1.30)),
                )
            for name, size, pos in supports:
                setattr(
                    scene_cfg,
                    f"wuji_{name}",
                    AssetBaseCfg(
                        prim_path=f"{ENV_REGEX_NAMESPACE}/wuji_{name}",
                        spawn=sim_utils.CuboidCfg(
                            size=size,
                            visual_material=plinth_material,
                            collision_props=sim_utils.CollisionPropertiesCfg(
                                collision_enabled=False,
                            ),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                    ),
                )

            # RoboDojo's released table is intentionally just a collision
            # slab.  In a third-person benchmark audit that reads as a
            # floating board, so add a restrained visual-only steel frame.
            # The top itself and all task physics remain the released Table
            # object; these pieces do not alter cloth or robot contacts.
            table_frame_material = sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.12, 0.14, 0.16),
                metallic=0.70,
                roughness=0.30,
            )
            table_frame = (
                ("leg_rear_left", (0.075, 0.075, 0.62), (-0.62, -0.52, 0.36)),
                ("leg_rear_right", (0.075, 0.075, 0.62), (0.62, -0.52, 0.36)),
                ("leg_front_left", (0.075, 0.075, 0.62), (-0.62, 0.42, 0.36)),
                ("leg_front_right", (0.075, 0.075, 0.62), (0.62, 0.42, 0.36)),
                ("apron_rear", (1.25, 0.055, 0.10), (0.0, -0.52, 0.665)),
                ("apron_front", (1.25, 0.055, 0.10), (0.0, 0.42, 0.665)),
                ("apron_left", (0.055, 0.94, 0.10), (-0.62, -0.05, 0.665)),
                ("apron_right", (0.055, 0.94, 0.10), (0.62, -0.05, 0.665)),
            )
            for name, size, pos in table_frame:
                setattr(
                    scene_cfg,
                    f"wuji_table_{name}",
                    AssetBaseCfg(
                        prim_path=f"{ENV_REGEX_NAMESPACE}/wuji_table_{name}",
                        spawn=sim_utils.CuboidCfg(
                            size=size,
                            visual_material=table_frame_material,
                            collision_props=sim_utils.CollisionPropertiesCfg(
                                collision_enabled=False,
                            ),
                        ),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                    ),
                )
        for idx, robot in enumerate(self.robot_list):
            if self.use_scene_cfg[idx]:
                setattr(scene_cfg, f"robot{idx}", robot.SceneCfg)
        ensure_usd_path(scene_cfg)
        return scene_cfg

    def _setup_planner(self, robot):
        if robot.robot_type == "arm":
            root_pose = deepcopy(robot.entity_origin_pose)
            planner_kwargs = dict(
                robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                active_joints_name=robot.arm_joints_name,
                all_joints=robot.arm_joints_name,
                dt=self.dt,
                yml_path=robot.curobo_yml_path,
                use_graph_planner=self.use_graph_planner,
                device=(self.device if str(self.device).startswith('cuda')
                        else f'cuda:{torch.cuda.current_device()}'),
                # Default table centre is .74 with .05 thickness: top .765.
                # Preserve released X5 behavior; correct the new embodiment.
                table_height=(0.765 if robot.robot_name == 'franka_robotiq' else 0.74) - root_pose[2],
            )
            if robot.robot_name == 'x5':
                planner_kwargs['native_usd_path'] = robot.SceneCfg.spawn.usd_path
            # cuRobo solves in the robot-base frame (the target is converted
            # from world into this frame before planning).  The previous
            # generic 3 x 3 m obstacle therefore over-constrained a side-
            # mounted UR10e and did not represent RoboDojo's 1.4 x 1.1 m
            # tabletop.  Supply the exact tabletop pose only for WUJI; the
            # released X5/Franka planner behavior remains unchanged.
            if "wuji" in robot.robot_name or robot.robot_name.startswith("tianji_marvin_"):
                root = np.asarray(root_pose, dtype=float).reshape(7)
                world_table_center = np.asarray([0.0, -0.05, 0.74], dtype=float)
                root_R = t3d.quaternions.quat2mat(root[3:])
                local_center = root_R.T @ (world_table_center - root[:3])
                local_quat = t3d.quaternions.mat2quat(root_R.T)
                planner_kwargs["table_dims"] = [1.4, 1.1, 0.05]
                planner_kwargs["table_pose"] = list(local_center) + list(local_quat)
                if hasattr(robot, "curobo_phase_yml_paths"):
                    planner_kwargs["ik_phase_yml_paths"] = robot.curobo_phase_yml_paths
            self.planner[robot.robot_name] = CuroboPlanner(**planner_kwargs)
            self.ik_solver[robot.robot_name] = self.planner[robot.robot_name]

    def _set_robot_obs_name(self):
        if self.target_arm_nums == 1:
            other_idx = 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = "arm"
                    robot.gripper_name = "ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        elif self.target_arm_nums == 2:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    if target_idx == 0:
                        robot.arm_name = "left_arm"
                        robot.gripper_name = "left_ee"
                        target_idx += 1
                    elif target_idx == 1:
                        robot.arm_name = "right_arm"
                        robot.gripper_name = "right_ee"
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1
        else:
            target_idx, other_idx = 0, 0
            for _, robot in enumerate(self.robot_list):
                if robot.type == "target":
                    robot.arm_name = f"arm{target_idx}"
                    robot.gripper_name = f"ee{target_idx}"
                    target_idx += 1
                else:
                    robot.arm_name = f"support_arm{other_idx}"
                    robot.gripper_name = f"support_ee{other_idx}"
                    other_idx += 1

    def _import_symbol(self, module_path: str, symbol_name: str):
        module = import_module(module_path, package=__package__)
        return getattr(module, symbol_name)

    def _attach_scene_cfg(self, robot_name: str, robots, idx: int, cfg: dict):
        """
        Attach IsaacLab SceneCfg to robot instances.

        For single robot:
            robots[0] is the robot itself.

        For dual robots:
            robots[0] is left_robot.
            The scene init pose uses left_robot.entity_origin_pose by default.
        """
        if not isinstance(robots, tuple):
            robots = (robots,)

        scene_cfg = self._get_robot_cfg(robot_name=robot_name)
        from env.camera_manager.installation import robot_spawn_cfg
        scene_cfg = scene_cfg.replace(spawn=robot_spawn_cfg(scene_cfg.spawn, robots[0], idx))

        # Default rule:
        # - single robot: use robot.entity_origin_pose
        # - dual robot: use left_robot.entity_origin_pose
        base_pose = robots[0].entity_origin_pose
        if cfg is not None and "enabled_self_collisions" in cfg:
            scene_cfg = scene_cfg.replace(
                spawn=scene_cfg.spawn.replace(
                    articulation_props=scene_cfg.spawn.articulation_props.replace(
                        enabled_self_collisions=cfg["enabled_self_collisions"]
                    )
                )
            )

        initial_joints = dict(scene_cfg.init_state.joint_pos)
        if cfg is not None and cfg.get('initial_arm_joint_positions') is not None:
            values = np.asarray(cfg['initial_arm_joint_positions'], dtype=float)
            names = robots[0].arm_joints_name
            if values.shape != (len(names),) or not np.isfinite(values).all():
                raise ValueError('initial_arm_joint_positions must match the finite arm joint vector')
            initial_joints.update(zip(names, values.tolist()))
            if hasattr(robots[0], 'asset_for_initial_joints'):
                source = robots[0].asset_for_initial_joints(values.tolist(), idx)
                scene_cfg = scene_cfg.replace(spawn=scene_cfg.spawn.replace(usd_path=str(source)))

        scene_cfg = scene_cfg.replace(
            prim_path=f"{ENV_REGEX_NAMESPACE}/robot{idx}",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=base_pose[:3],
                rot=base_pose[-4:],
                joint_pos=initial_joints,
            ),
        )

        for robot in robots:
            robot.SceneCfg = scene_cfg

        return robots[0] if len(robots) == 1 else robots

    def _get_robot(self, cfg: dict, idx: int):
        robot_name = cfg.get("robot_name", None)
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        if robot_name not in ROBOT_CLASS_REGISTRY:
            raise ValueError(f"No such robot: {robot_name}")

        robot_info = ROBOT_CLASS_REGISTRY[robot_name]
        module_name = robot_info["module"]
        class_names = robot_info["classes"]

        module_path = f".robot_class.{module_name}"

        robot_classes = [self._import_symbol(module_path, class_name) for class_name in class_names]

        robots = tuple(robot_class(cfg=cfg) for robot_class in robot_classes)

        return self._attach_scene_cfg(
            robot_name=robot_name,
            robots=robots,
            idx=idx,
            cfg=cfg,
        )

    def _get_robot_cfg(self, robot_name=None):
        if robot_name is None:
            raise ValueError("robot_name must be specified")

        if robot_name not in ROBOT_CONFIG_REGISTRY:
            raise ValueError(f"No such robot: {robot_name}")

        module_name = ROBOT_CONFIG_REGISTRY[robot_name]
        module = import_module(f".robot_config.{module_name}", package=__package__)

        return module.get_robot_config()


ROBOT_CLASS_REGISTRY = {
    "tianji_marvin_left": {"module": "tianji_marvin", "classes": ("TianjiMarvin",)},
    "tianji_marvin_right": {"module": "tianji_marvin", "classes": ("TianjiMarvin",)},
    "franka_robotiq": {"module": "franka_robotiq", "classes": ("FrankaRobotiq",)},
    "rizon4_wuji_left": {
        "module": "rizon4_wuji",
        "classes": ("Rizon4WUJI",),
    },
    "rizon4_wuji_right": {
        "module": "rizon4_wuji",
        "classes": ("Rizon4WUJI",),
    },
    "franka": {
        "module": "franka",
        "classes": ("Franka",),
    },
    "x5": {
        "module": "x5",
        "classes": ("X5",),
    },
    # The two side-specific names intentionally share the descriptor class
    # but use different URDF/config modules so the handed WUJI geometry and
    # joint names are never silently mirrored at runtime.
    "ur10e_wuji_left": {
        "module": "ur10e_wuji",
        "classes": ("UR10eWUJI",),
    },
    "ur10e_wuji_right": {
        "module": "ur10e_wuji",
        "classes": ("UR10eWUJI",),
    },
    "franka_wuji_left": {
        "module": "franka_wuji",
        "classes": ("FrankaWUJI",),
    },
    "franka_wuji_right": {
        "module": "franka_wuji",
        "classes": ("FrankaWUJI",),
    },
}


ROBOT_CONFIG_REGISTRY = {
    "tianji_marvin_left": "tianji_marvin_left",
    "tianji_marvin_right": "tianji_marvin_right",
    "franka_robotiq": "franka_robotiq",
    "rizon4_wuji_left": "rizon4_wuji_left",
    "rizon4_wuji_right": "rizon4_wuji_right",
    "franka": "franka",
    "x5": "x5",
    "ur10e_wuji_left": "ur10e_wuji_left",
    "ur10e_wuji_right": "ur10e_wuji_right",
    "franka_wuji_left": "franka_wuji_left",
    "franka_wuji_right": "franka_wuji_right",
}
