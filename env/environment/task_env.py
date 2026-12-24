import os
from typing import Any, List

import torch

from env.camera_manager.camera_manager import CameraManager
from env.environment.base_env import BaseEnv
from env.robot_manager.control_manager import ControlSeq
from env.robot_manager.robot_manager import RobotManager
from env.scene_manager.scene_manager import SceneManager


class TaskEnv(BaseEnv):
    def __init__(self, config, app, **kwargs):
        self.sim_config = config.sim
        self.scene_config = config.scene
        self.num_envs = self.sim_config.scene.num_envs
        self.env_spacing = self.sim_config.scene.env_spacing
        self.device = self.sim_config.get("device", "cpu")
        self.dt = self.sim_config.dt

        from env.camera_manager.installation import configure
        configure(config.camera, self.num_envs)

        # RobotManager must be created before BaseEnv.__init__ because it
        # provides the InteractiveSceneCfg used to launch the simulation.
        self.robot_config = config.robot
        self.robot_manager = RobotManager(
            num_envs=self.num_envs,
            env_spacing=self.env_spacing,
            config=self.robot_config,
            dt=self.dt,
            device=self.device,
        )
        self._interactiveSceneCfg = self.robot_manager._get_SceneCfg(
            num_envs=self.num_envs, env_spacing=self.env_spacing
        )
        super().__init__(self.sim_config, app=app, interactiveSceneCfg=self._interactiveSceneCfg, **kwargs)
        self.env_seed_list = self.env_seeds

        self.scene_manager = SceneManager(
            self.num_envs,
            self.device,
            self.sim_config.scene.env_spacing,
            use_fabric=self.use_fabric,
            seeds_per_env=self.env_seed_list,
            scene_config=self.scene_config,
            task_config=config.task_env,
        )

        self.robot_manager._load_camera_cfg(config.camera)
        self.capture_config = config.camera
        self.camera_config = config.camera
        self.camera_manager = CameraManager(
            self.num_envs,
            self.camera_config,
            self.device,
            seeds_per_env=self.env_seed_list,
        )
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        self.capture_manager = TiledCaptureManager(
            self.num_envs,
            self.capture_config,
            self.camera_manager,
            self.device,
        )

    def _setup_scene(self, sim):
        self.robot_manager.initialize(sim)
        super()._setup_scene(sim)

    def _reset_idx(self, sim, env_ids=None):
        super()._reset_idx(sim, env_ids)
        # Imported articulations opt in: scene reload advances physics before
        # RobotManager.reset(), so establish both state and servo targets now.
        for robot in self.robot_manager.robot_list:
            if not getattr(robot, 'reset_joint_state_before_settle', False):
                continue
            key = sim.scene[robot.SceneCfg.prim_path.rsplit('/', 1)[-1]]
            indices = torch.tensor(self.robot_manager.articulation_indices(key, env_ids),
                                   dtype=torch.int32, device=key.device)
            position = key.data.default_joint_pos[indices].clone()
            velocity = key.data.default_joint_vel[indices].clone()
            key.write_joint_state_to_sim(position, velocity, env_ids=indices)
            key.set_joint_position_target(position, env_ids=indices)
            key.set_joint_velocity_target(velocity, env_ids=indices)

    def _post_setup_scene(self, sim):
        self.scene_manager.initialize(sim)
        super()._post_setup_scene(sim)
        self.robot_manager.apply_wuji_self_collision_filters()
        self.robot_manager.apply_wuji_pad_physics_material()
        self.robot_manager.apply_robot_visual_materials()
        self.camera_manager.initialize(sim)
        self.capture_manager.initialize(sim)
        self.camera_manager.post_init()
        if os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH'):
            from versalscope.capability.contact_probe import prepare_reports
            prepare_reports()

    def update_seed(self, seed: Any | None = None):
        super().update_seed(seed)
        if hasattr(self, "scene_manager") and self.scene_manager is not None:
            self.scene_manager.update_env_seeds(self.env_seeds)
        if hasattr(self, "robot_manager") and self.robot_manager is not None:
            self.robot_manager.update_env_seeds(self.env_seeds)
        if hasattr(self, "camera_manager") and self.camera_manager is not None:
            self.camera_manager.update_env_seeds(self.env_seeds)

    def reset(self, seed: Any | None = None, options: dict[str, Any] | None = None):
        mounts = getattr(self, '_condition_camera_mounts', None)
        if mounts is not None:
            mounts.restore()
            self._condition_camera_mounts = None
        trace_reset = os.environ.get("ROBODOJO_WUJI_RESET_TRACE", "0") == "1"

        def trace(stage):
            if trace_reset:
                print(f"[WUJI_RESET_TRACE] {stage}", flush=True)

        trace("before_base_reset")
        super().reset(seed=seed, options=options)
        trace("after_base_reset")
        self.scene_manager.reload_scene()
        if os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH'):
            from versalscope.capability.physics_admission import check_current_stage
            check_current_stage()
        trace("after_scene_reload")
        self.robot_manager.reset()
        trace("after_robot_reset")
        # A physical checkpoint immediately replaces the reset dynamics. Its
        # loader refreshes contacts after restoring the saved world; settling
        # the disposable reset arrangement here only repeats unused physics.
        # Synthesis places the actual saved object poses in setup_scene() and
        # settles there. This earlier arrangement is discarded immediately.
        synthetic = getattr(self, 'eval_cfg', {}).get('execution_role') == 'synthetic_expert'
        settle_steps = 0 if (options or {}).get('restore_checkpoint') or synthetic else 300
        for settle_step in range(settle_steps):
            self.sim_step(render=False)
            if trace_reset and (settle_step + 1) % 50 == 0:
                trace(f"settle_step_{settle_step + 1}")
        # Re-anchor the composed WUJI articulations after the scene's initial
        # settling window.  This keeps the visual/ego-camera preview aligned
        # with the documented side-mounted home pose.
        if any("wuji" in r.robot_name for r in self.robot_manager.robot_list):
            self.robot_manager.set_robot_init_pose()
        trace("after_wuji_reanchor")
        self.camera_manager.reset()
        trace("after_camera_reset")
        self.capture_manager.reset()
        trace("after_capture_reset")

    def step(self, meta_control_list: List[ControlSeq]):
        self.robot_manager.control_robot(meta_control_list=meta_control_list)

    def close(self):
        # Stop PhysX before removing bodies used by live tensor views. Camera
        # destruction also pumps Kit events and must not advance a torn world.
        if self.sim is not None:
            # This is final teardown, not an interactive pause. Isaac Lab's
            # STOP callback otherwise renders forever waiting for PLAY, before
            # we can dispose of the scene and return the resident application.
            self.sim.sim._disable_app_control_on_stop_handle = True
            self.sim.sim.stop()
        self.capture_manager.destroy()
        self.camera_manager.destroy()
        self.robot_manager.close()
        self.scene_manager.close()
        super().close()
