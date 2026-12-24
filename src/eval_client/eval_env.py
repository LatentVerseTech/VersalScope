from copy import deepcopy
from datetime import datetime
import importlib
import inspect
import json
import os
from pathlib import Path

from client_server.ws.model_client import WsModelClient
import numpy as np
import torch
import transforms3d as t3d
import websockets

from env.global_configs import *
from env.global_configs import BENCHMARK
from env.robot_manager.gripper import joint_targets
from env.observation_manager.obs_manager import ObsManager
from env.seed_manager.seed_manager import SeedManager
from utils.cluttered_generator import UnStableError
from utils.pipeline_utils import get_robot_action_dim_info
from utils.save_file import VideoStreamWriter, format_video_saved_message, save_json
from utils.wuji_rgb_contract import CAMERA_TO_VIEW, view_video_path


def _patch_websockets_proxy_compat():
    # Isaac Sim may load an older bundled websockets package that does not
    # accept the proxy kwarg used by XPolicyLab's websocket client.
    connect = websockets.connect
    if getattr(connect, "_robodojo_proxy_compat", False):
        return

    try:
        if "proxy" in inspect.signature(connect).parameters:
            return
    except (TypeError, ValueError):
        pass

    def connect_without_proxy(*args, proxy=None, **kwargs):
        _ = proxy
        return connect(*args, **kwargs)

    connect_without_proxy._robodojo_proxy_compat = True
    websockets.connect = connect_without_proxy


def create_eval_env(config, app, resume_state=None, model_client_factory=None, **kwargs):
    task_name = config.eval_cfg.get("task_name", None)
    if task_name is None:
        raise ValueError("Task name must be specified in eval_cfg!")

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    task_name, task_class = task_registry.load_task_class(task_name)
    config.eval_cfg["task_name"] = task_name

    class EvalEnv(task_class):
        def __init__(self, config, app, resume_state=None, **kwargs):
            super().__init__(config, app, **kwargs)
            self.eval_cfg = config.eval_cfg
            step_limit_override = os.environ.get("ROBODOJO_STEP_LIMIT_OVERRIDE")
            if step_limit_override is not None:
                try:
                    parsed_step_limit = int(step_limit_override)
                except ValueError as exc:
                    raise ValueError(
                        "ROBODOJO_STEP_LIMIT_OVERRIDE must be a positive integer"
                    ) from exc
                if parsed_step_limit < 1:
                    raise ValueError(
                        "ROBODOJO_STEP_LIMIT_OVERRIDE must be a positive integer"
                    )
                self.step_lim = parsed_step_limit
            self.config_name = self.eval_cfg.get("config_name", None)
            self.task_name = self.eval_cfg.get("task_name", None)
            self.eval_batch = self.eval_cfg.get("eval_batch", False)
            self.eval_num = int(self.eval_cfg.get("eval_num", 50))
            self.policy_name = self.eval_cfg.get("policy_name", None)
            self.additional_info = self.eval_cfg.get("additional_info", "")
            self.eval_seed = self.eval_cfg.get("seed", 0)
            self.physx_monitor_enabled = bool(self.eval_cfg.get("physx_monitor_enabled", False))
            if self.physx_monitor_enabled:
                from src.eval_client.physx_warning_monitor import (
                    PhysXBrokenError,
                    PhysXFatalError,
                    get_monitor,
                )

                self._physx_get_monitor = get_monitor
                self._PhysXBrokenError = PhysXBrokenError
                self._PhysXFatalError = PhysXFatalError

            run_id = os.environ.get("ROBODOJO_RUN_ID")
            if not run_id:
                run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                os.environ["ROBODOJO_RUN_ID"] = run_id
            self.run_id = run_id
            self.eval_result_root = os.environ.get("ROBODOJO_EVAL_RESULT_ROOT", "eval_result")
            self.save_dir = os.path.join(
                self.eval_result_root,
                f"{BENCHMARK}",
                self.task_name,
                self.policy_name,
                self.config_name,
                str(self.eval_seed) + "_" + self.additional_info,
                run_id,
            )
            if self.eval_cfg.get('execution_role') == 'synthetic_expert':
                self.save_dir = str(self.eval_cfg.synthesis_output)

            # Simulator-only ground-truth audit.  This file is deliberately
            # owned by EvalEnv and is never added to an observation or sent to
            # the policy WebSocket.  It lets an external evaluator verify the
            # official task condition without granting the policy privileged
            # state.
            privileged_audit_override = os.environ.get("ROBODOJO_PRIVILEGED_AUDIT_PATH")
            self._privileged_audit_warned = False
            # Synthesis already records complete capability state and episode
            # actions. Its unused second target-only log reopened a PFS file
            # every tick, including every replayed prefix action.
            self._privileged_audit_enabled = (
                self.eval_cfg.get('execution_role') != 'synthetic_expert'
                or bool(privileged_audit_override)
            )

            if resume_state is not None:
                resumed_save_dir = resume_state.get("save_dir")
                if resumed_save_dir:
                    self.save_dir = resumed_save_dir
            self._privileged_audit_path = privileged_audit_override or os.path.join(
                self.save_dir, "privileged", "target_state.jsonl"
            )

            # Temp dir for in-progress streaming videos. Orphans left behind by
            # a hard kill (SIGKILL/crash) can't be cleaned via the in-memory
            # writer dict, so sweep them from disk on startup: any *.tmp.mp4
            # here belongs to an unfinished episode that will be re-run.
            self._stream_dir = os.path.join(self.save_dir, "_stream")
            self._sweep_stream_dir()

            self.obs_config = deepcopy(self.eval_cfg.get("observation", {}))
            self.obs_config["save_dir"] = self.save_dir
            self.description_cfg = self.eval_cfg.get("description", dict())
            self.obs_manager = ObsManager(
                obs_config=self.obs_config,
                num_envs=self.num_envs,
                dt=self.dt,
                task_name=self.task_name,
                description_cfg=self.description_cfg,
                seeds_per_env=self.env_seed_list,
            )

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            # Per-env streaming video writers: {env_idx: {camera_key: writer}}.
            # Replaces the old full-episode frame cache; only vision frames are
            # streamed to disk as they arrive instead of buffered in RAM.
            self.video_writers: dict[int, dict[str, VideoStreamWriter]] = {}
            self.episode_nums = self.num_envs
            self.unstable_nums = 0
            self.unstable_envs: set[int] = set()
            self.success_nums = 0
            self.fail_nums = 0
            self.total_score = 0

            self.abandoned_seeds: set[int] = set()
            self.current_env_seed_map: dict[int, int] = {}
            self.eval_result = {
                "success_rate": 0.0,
                "eval_time": 0,
                "score": 0.0,
                "details": {},
            }

            self.scene_manager.layout_manager.replay = True
            self.seed_manager = SeedManager(config.eval_cfg)

            completed_layout_ids: list[int] = []
            abandoned_layout_ids: list[int] = []
            if resume_state is not None:
                self.success_nums = int(resume_state.get("success_nums", 0))
                self.fail_nums = int(resume_state.get("fail_nums", 0))
                self.total_score = float(resume_state.get("total_score", 0.0))

                resumed_details = resume_state.get("details") or {}

                normalised_details = {}
                for k, v in resumed_details.items():
                    try:
                        normalised_details[int(k)] = v
                    except (TypeError, ValueError):
                        normalised_details[k] = v
                self.eval_result["details"] = normalised_details
                self.abandoned_seeds = set(int(s) for s in resume_state.get("abandoned_layout_ids", []))
                completed_layout_ids = [
                    int(v["layout_id"]) for v in normalised_details.values() if isinstance(v, dict) and "layout_id" in v
                ]
                abandoned_layout_ids = list(self.abandoned_seeds)
                eval_time = self.success_nums + self.fail_nums
                if eval_time > 0:
                    self.eval_result["success_rate"] = self.success_nums / eval_time
                    self.eval_result["score"] = self.total_score / eval_time * 100
                self.eval_result["eval_time"] = eval_time
                print(
                    f"[EvalEnv][resume] save_dir={self.save_dir} "
                    f"success={self.success_nums} fail={self.fail_nums} "
                    f"completed={len(completed_layout_ids)} "
                    f"abandoned={len(abandoned_layout_ids)}"
                )
            self.seed_manager.init_eval(
                completed_layout_ids=completed_layout_ids,
                abandoned_layout_ids=abandoned_layout_ids,
            )

            self.deploy_cfg = config.deploy_cfg
            self.port = self.deploy_cfg.get("port", None)
            if self.port is None and model_client_factory is None:
                raise ValueError("Port must be specified in deploy_cfg for the policy server!")
            self.host = self.deploy_cfg.get("host", "localhost")
            protocol = str(self.deploy_cfg.get("protocol", "ws"))
            if model_client_factory is not None:
                if self.eval_cfg.get('execution_role') != 'synthetic_expert':
                    raise ValueError('Local privileged control requires synthetic_expert role')
                self.model_client = model_client_factory(self)
            elif protocol == "ws":
                _patch_websockets_proxy_compat()
                policy_server_url = self.deploy_cfg.get("policy_server_url") or f"ws://{self.host}:{self.port}"
                evaluation_id = self.deploy_cfg.get("evaluation_id", self.run_id)
                trial_id = self.deploy_cfg.get("trial_id", f"{self.task_name}-{self.run_id}")
                action_case_id = self.deploy_cfg.get("action_case_id", f"{self.task_name}_case")
                self.model_client = WsModelClient(
                    url=policy_server_url,
                    evaluation_id=evaluation_id,
                    trial_id=trial_id,
                    action_case_id=action_case_id,
                    repeat_index=self.deploy_cfg.get("repeat_index"),
                    request_timeout_s=self.deploy_cfg.get("request_timeout_s", 120.0),
                    ws_ping_interval_s=self.deploy_cfg.get("ws_ping_interval_s", 20.0),
                    ws_ping_timeout_s=self.deploy_cfg.get("ws_ping_timeout_s", 20.0),
                )
            elif protocol == "legacy_tcp":
                # Keep the old transport isolated to policies whose inference
                # environment does not carry the WebSocket/msgpack stack.
                from client_server.tcp.model_client import ModelClient

                self.model_client = ModelClient(
                    host=self.host,
                    port=int(self.port),
                    timeout=float(self.deploy_cfg.get("request_timeout_s", 120.0)),
                )
            else:
                raise ValueError(f"Unsupported policy transport: {protocol!r}")
            self.robot_action_dim_info = get_robot_action_dim_info(env_cfg=self.eval_cfg)
            oracle_path = os.environ.get("ROBODOJO_ACTIVE_PLAN_ORACLE_PATH")
            if oracle_path is None:
                oracle_path = self.eval_cfg.get("active_plan_oracle_path")
            self._active_plan_oracle = None
            if oracle_path:
                from env.oracle_annotation import ActivePlanOracleRecorder

                if not os.path.isabs(str(oracle_path)):
                    oracle_path = os.path.join(self.save_dir, str(oracle_path))
                self._active_plan_oracle = ActivePlanOracleRecorder(self, oracle_path)

        def close(self):
            self._abort_video_writers()
            self.obs_manager.reset()
            super().close()

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            self.obs_manager.initialize(self)

        def reset(self, seed=None, options=None):
            self._arx_realistic = None
            if getattr(self, '_evaluation_drive', None) is not None:
                self._evaluation_drive.restore()
                self._evaluation_drive = None
            if getattr(self, "_capability", None) is not None:
                self._capability.scorer = None
            seed = list(seed)
            if len(seed) < self.num_envs:
                seed = seed + [None] * (self.num_envs - len(seed))

            real_indices = [i for i, s in enumerate(seed) if s is not None]
            safe_seed = seed[real_indices[0]] if real_indices else 0
            # Fill None positions with safe_seed so scene_manager can still load
            self.env_seeds = [s if s is not None else safe_seed for s in seed]

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            # Discard any writers left open by a previous (e.g. crashed or
            # unstable) batch before starting a fresh one.
            self._abort_video_writers()
            self.episode_nums = len(real_indices)
            self.unstable_envs = set()

            self.current_env_seed_map = {}
            # Optional frozen subtask scene, BEFORE native reset/settling. No
            # policy observation has been delivered and no dynamics are edited.
            case_path = os.environ.get("ROBODOJO_CAPABILITY_CASE_PATH")
            reset_card = json.loads(Path(case_path).read_text()) if case_path else {}
            self._capability_scene_settle_steps = reset_card.get('initialization', {}).get('scene_settle_steps', 0)
            if self._capability_scene_settle_steps:
                from versalscope.capability.scene_fixtures import validate as validate_fixture
                if not reset_card.get('initialization', {}).get('scene_fixture'):
                    raise ValueError('Additional initial settling is only for a declared dedicated scene')
                validate_fixture(reset_card)
            self._embodiment_layout_adaptation = {}
            for idx in range(self.num_envs):
                scene_layout = self.seed_manager.get_seed_scene_info(self.env_seeds[idx], env_idx=idx)
                proposals = self.seed_manager.synthesis_scenes
                scene_seed = proposals[idx].get('seed', self.eval_seed) if proposals else self.eval_seed
                if reset_card.get("initialization", {}).get("scene_fixture") is not None:
                    from versalscope.capability.scene_fixtures import apply_layout
                    scene_layout = apply_layout(scene_layout, reset_card, task=self.task_name,
                        seed=scene_seed, layout=self.env_seeds[idx])
                # Ordinary frozen ARX cases have no embodiment adapter in
                # their judge package and must retain their native layout.
                if reset_card.get('initialization', {}).get('embodiment') in (
                        'dual_franka_robotiq', 'dual_franka_robotiq_aligned',
                        'dual_tianji_marvin'):
                    from versalscope.capability.embodiment_layout import adapt_layout
                    scene_layout, adaptation = adapt_layout(scene_layout, reset_card, self,
                        env_idx=idx, seed=scene_seed, layout=self.env_seeds[idx])
                    if adaptation is not None:
                        self._embodiment_layout_adaptation[idx] = adaptation
                self.scene_manager.layout_manager.set_saved_layout(
                    idx, scene_layout
                )
                if seed[idx] is None:
                    self.success[idx] = False
                    self.end_flag[idx] = True
                else:
                    self.current_env_seed_map[idx] = seed[idx]

            super().reset(seed=self.env_seeds, options=options)
            self.obs_manager.reset()  # Reset observation manager for the next episode
            self.setup_scene(restore_checkpoint=bool((options or {}).get('restore_checkpoint')))
            self.robot_manager.set_origin_endpose()
            self.robot_manager.set_robot_init_state()
            self.reward_manager.init_state()
            if self._active_plan_oracle is not None:
                self._active_plan_oracle.reset(real_indices)

            # Optional one-shot geometry diagnostic.  It is deliberately
            # gated so ordinary benchmark runs stay quiet; enable it while
            # calibrating a newly composed arm/hand and its mounted cameras.
            if os.environ.get("ROBODOJO_WUJI_DEBUG_POSES", "0") == "1":
                try:
                    for ridx, (robot, key) in enumerate(
                        zip(self.robot_manager.robot_list, self.robot_manager.robot_key)
                    ):
                        names = list(key.body_names)
                        print(
                            f"[WUJI_DEBUG] robot{ridx} root="
                            f"{key.data.root_state_w[0].detach().cpu().tolist()}"
                        )
                        print(
                            f"[WUJI_DEBUG] robot{ridx} joints="
                            f"{key.data.joint_pos[0].detach().cpu().tolist()}"
                        )
                        print(
                            f"[WUJI_DEBUG] robot{ridx} default_joints="
                            f"{key.data.default_joint_pos[0].detach().cpu().tolist()}"
                        )
                        for link_name in (
                            "base_link",
                            "wrist_3_link",
                            "camera_mount",
                            "l_wrist",
                            "r_wrist",
                        ):
                            if link_name in names:
                                li = names.index(link_name)
                                pose = key.data.body_link_pose_w[0, li].detach().cpu().tolist()
                                print(f"[WUJI_DEBUG] robot{ridx} {link_name}={pose}")
                    for cam_id, cam_name in enumerate(self.camera_manager.camera_names[0]):
                        xform = self.camera_manager.cameras_xform[0][cam_id]
                        pos, quat = xform.get_world_pose()
                        print(
                            f"[WUJI_DEBUG] {cam_name} "
                            f"path={self.camera_manager.cameras_xform_path[0][cam_id]} "
                            f"world_pos={pos.detach().cpu().tolist()} "
                            f"world_quat={quat.detach().cpu().tolist()}"
                        )
                except Exception as exc:
                    print(f"[WUJI_DEBUG] pose dump failed: {exc}")

            self._write_privileged_target_audit("reset")

            self.model_client.call(func_name="reset")

        @staticmethod
        def _audit_json_value(value):
            """Convert simulator values to JSON without changing live state."""
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            return value

        def _write_privileged_target_audit(self, event):
            """Append target ground truth to a simulator-private JSONL file.

            This method must remain a one-way sink: its payload is never
            returned from ``get_obs*`` and never passed to ``model_client``.
            Audit failures are non-fatal so instrumentation cannot perturb an
            evaluation episode.
            """
            if not self._privileged_audit_enabled:
                return
            try:
                layout = self.scene_manager.layout_manager
                parser = self.reward_manager.func_parser
                records = []
                for env_idx in range(self.num_envs):
                    if env_idx not in self.current_env_seed_map:
                        continue
                    inst_name = layout.get_instance_name(env_idx=env_idx, label="target")
                    if inst_name is None:
                        continue
                    pos, quat = layout.get_instance_pose(env_idx=env_idx, inst_name=inst_name)
                    target_obj = layout.get_scene_object(env_idx=env_idx, inst_name=inst_name)
                    linear_velocity = None
                    angular_velocity = None
                    if target_obj is not None:
                        if hasattr(target_obj, "get_linear_velocity"):
                            try:
                                linear_velocity = target_obj.get_linear_velocity()
                            except Exception:
                                pass
                        if hasattr(target_obj, "get_angular_velocity"):
                            try:
                                angular_velocity = target_obj.get_angular_velocity()
                            except Exception:
                                pass
                    initial = parser.pre_state[env_idx].get(inst_name, {}).get("pose")
                    initial_pos = None if initial is None else initial[:3]
                    table_surface_z = layout.table_info[env_idx].get("height")
                    delta_z = None
                    if initial_pos is not None and pos is not None:
                        delta_z = float(pos[2] - initial_pos[2])

                    # This is the exact threshold registered by
                    # task/RoboDojo/tasks/general_pickup.py.  The official
                    # RewardManager still decides termination; this boolean is
                    # only a transparent audit rendering of the same test.
                    lift_threshold_m = 0.1 if self.task_name == "general_pickup" else None
                    official_condition = (
                        delta_z is not None
                        and lift_threshold_m is not None
                        and delta_z > lift_threshold_m
                    )
                    records.append(
                        {
                            "env_idx": int(env_idx),
                            "layout_id": int(self.env_seeds[env_idx]),
                            "target_label": "target",
                            "target_instance": inst_name,
                            "position_m": self._audit_json_value(pos),
                            "quaternion_wxyz": self._audit_json_value(quat),
                            "linear_velocity_mps": self._audit_json_value(linear_velocity),
                            "angular_velocity_radps": self._audit_json_value(angular_velocity),
                            "initial_position_m": self._audit_json_value(initial_pos),
                            "table_surface_z_m": self._audit_json_value(table_surface_z),
                            "delta_z_m": delta_z,
                            "lift_threshold_m": lift_threshold_m,
                            "official_condition": bool(official_condition),
                            "action_step": int(self.take_action_cnt[env_idx]),
                            "episode_end": bool(self.end_flag[env_idx]),
                            "episode_success": bool(
                                self.end_flag[env_idx] and self.success[env_idx]
                            ),
                        }
                    )

                payload = {
                    "schema": "robodojo.simulator_privileged_target_audit.v1",
                    "timestamp_utc": datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
                    "event": str(event),
                    "run_id": self.run_id,
                    "task_name": self.task_name,
                    "policy_name": self.policy_name,
                    "records": records,
                }
                audit_parent = os.path.dirname(self._privileged_audit_path) or "."
                os.makedirs(audit_parent, exist_ok=True)
                with open(self._privileged_audit_path, "a", encoding="utf-8") as fp:
                    fp.write(json.dumps(payload, separators=(",", ":"), default=str) + "\n")
            except Exception as exc:
                if not self._privileged_audit_warned:
                    print(f"[EvalEnv] privileged audit disabled after write failure: {exc}")
                    self._privileged_audit_warned = True

        def setup_scene(self, *, restore_checkpoint=False):
            if (self.eval_cfg.get('execution_role')=='synthetic_expert'
                    and (getattr(self.seed_manager,'synthesis_scene',None) is not None
                         or getattr(self.seed_manager,'synthesis_scenes',None) is not None)):
                from src.synthesis.variations import prepare_cached_objects
                prepare_cached_objects(self)
            self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)),
                                                 settle=not restore_checkpoint)
            if restore_checkpoint:
                # The complete saved world replaces these reset dynamics next.
                # Do not spend 300 stability + 200 render/warmup steps checking
                # a disposable arrangement. Restore refreshes actual contacts/RGB.
                return
            # Dedicated suspended/inserted starts may need passive settling
            # before the unchanged native stability window. No robot command,
            # state rewrite or policy step is used; subsequent handoff checks
            # still reject a dropped object or lost prerequisite.
            for _ in range(getattr(self, '_capability_scene_settle_steps', 0)):
                self.sim_step(render=False)
            self._align_layout_success()
            if self.eval_cfg.get('execution_role') == 'synthetic_expert':
                # Preserve the existing 300 + 200 passive physics ticks, but
                # do not reject a task because an unrelated actor rotated or
                # its root lies below a generic tabletop height. Capability
                # preparation still evaluates the task's actual prerequisites;
                # native faults and the task's outcome remain authoritative.
                # No all-object pose readback is needed during settling.
                for _ in range(500):
                    self.sim_step(render=False)
                for _ in range(10):
                    self.render()
            else:
                if os.environ.get("ROBODOJO_SKIP_LAYOUT_STABILITY", "0") == "1":
                    print("[EvalEnv] ROBODOJO_SKIP_LAYOUT_STABILITY=1: bypassing stability gate for visual smoke")
                    success, unstable_envs = True, []
                else:
                    success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(self)
                unstable_envs = [idx for idx in set(unstable_envs) if idx < self.num_envs]
                self.abandoned_seeds.update(int(self.env_seeds[idx]) for idx in unstable_envs)
                self.unstable_nums += len(unstable_envs)
                self.episode_nums -= len(unstable_envs)
                if not success or self.episode_nums <= 0:
                    raise UnStableError("All scene Unstable Error!")
                for _ in range(10):
                    self.render()
                for idx in range(200):
                    self.sim_step()
                    if idx % 5 == 0:
                        self.render()
                        self.obs_manager.get_obs()
            if any("wuji" in r.robot_name for r in self.robot_manager.robot_list):
                # The 200-step visual settling loop can perturb an imported
                # fixed-root articulation before its first policy action.
                # Reapply the measured home state at the end of that loop so
                # the first recorded frame is a deterministic layout frame.
                self.robot_manager.set_robot_init_pose()
                # The released replay layout includes a physical camera stand
                # for the X5 benchmark.  WUJI uses virtual RGB sensors on the
                # wrist/flange, so that stand is an unrelated foreground
                # object.  Mark its imageable subtree as ``guide``: RTX
                # cameras omit guide-purpose geometry while the USD pose and
                # collision metadata remain exactly the official layout.  Set
                # ROBODOJO_SHOW_CAMERA_STAND=1 to retain the fixture in RGB.
                if os.environ.get("ROBODOJO_SHOW_CAMERA_STAND", "0") != "1":
                    try:
                        from pxr import Usd, UsdGeom

                        hidden_count = 0
                        candidate_prims = []
                        for obj_dict in getattr(self.scene_manager, "_geometry_objects", []):
                            for obj_name, obj in obj_dict.items():
                                obj_path = str(getattr(obj, "usd_prim_path", ""))
                                obj_category = str(getattr(obj, "category_name", ""))
                                if not any(
                                    "camera_stand" in value.lower()
                                    for value in (str(obj_name), obj_path, obj_category)
                                ):
                                    continue
                                prim = getattr(obj, "prim", None)
                                if prim is not None and prim.IsValid():
                                    candidate_prims.append(prim)

                        # Layout-loaded references are occasionally registered
                        # under a generated object key (or expose their meshes
                        # through an instance proxy), so the object-level call
                        # above is not sufficient for every USD asset.  Sweep
                        # the environment stage and hide the complete
                        # camera_stand subtree as a final presentation guard.
                        stage = self.scene_manager.stage
                        stand_roots = []
                        for prim in stage.Traverse():
                            path = str(prim.GetPath())
                            if "/env_" not in path or "camera_stand" not in path.lower():
                                continue
                            # Use the highest matching component so referenced
                            # child meshes cannot remain visible.
                            parts = path.split("/")
                            match_idx = next(
                                (i for i, part in enumerate(parts) if "camera_stand" in part.lower()),
                                None,
                            )
                            if match_idx is not None:
                                root_path = "/".join(parts[: match_idx + 1])
                                if root_path and root_path not in stand_roots:
                                    stand_roots.append(root_path)
                        candidate_prims.extend(
                            stage.GetPrimAtPath(root_path)
                            for root_path in stand_roots
                            if stage.GetPrimAtPath(root_path).IsValid()
                        )
                        # Apply purpose to every imageable descendant, not
                        # only the reference root (instance proxies can ignore
                        # an authored visibility opinion on their parent).
                        seen = set()
                        for root_prim in candidate_prims:
                            for prim in Usd.PrimRange(root_prim):
                                path = str(prim.GetPath())
                                if path in seen:
                                    continue
                                seen.add(path)
                                imageable = UsdGeom.Imageable(prim)
                                if imageable:
                                    imageable.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
                                    # Some RTX configurations include guide
                                    # purpose by default.  An explicit
                                    # visibility opinion keeps the fixture out
                                    # of RGB in both viewport and headless
                                    # render products, without touching its
                                    # physics APIs.
                                    imageable.MakeInvisible()
                                    hidden_count += 1
                        if os.environ.get("ROBODOJO_WUJI_DEBUG_POSES", "0") == "1":
                            print(f"[WUJI_DEBUG] camera stand guide roots={stand_roots} imageables={hidden_count}")
                    except Exception as exc:
                        print(f"[EvalEnv] camera-stand visual hide skipped: {exc}")
                # Advance once so cloth/fixture transforms are committed, then
                # re-anchor the composed articulation as the *last* operation.
                # A final physics step after the write lets the low-level hand
                # drives perturb the wrist by several tenths of a radian,
                # which would invalidate the calibrated ego-camera extrinsics.
                self.sim_step(render=False)
                self.robot_manager.set_robot_init_pose()
                # CameraManager stores mounted cameras as local transforms.  In
                # Isaac Sim 5.x a camera xform parented below an imported
                # articulation can acquire an extra frame conversion when the
                # articulation is re-anchored.  Calibrate the two WUJI streams
                # once in world coordinates *after* the final robot anchor.
                # Each xform remains a child of l_wrist/r_wrist, so subsequent
                # arm and palm motion preserves a physical hand-mounted pose.
                self._calibrate_wuji_ego_cameras()
                # RTX render products are one frame behind a pose authored
                # after scene settling.  Without flushing that pipeline, the
                # first recorded wrist image uses the pre-calibration fallback
                # extrinsic while every later image uses the rigid mount.  A
                # short preview loop then appears to shake violently at every
                # wrap even though the wrist and local camera pose are stable.
                # Warm the sensors before VideoStreamWriter is created; these
                # frames are observed and discarded, never saved or sent to a
                # policy.
                warmup_frames = max(
                    2,
                    int(os.environ.get("ROBODOJO_WUJI_CAMERA_WARMUP_FRAMES", "3")),
                )
                for _ in range(warmup_frames):
                    self.render()
                    self.obs_manager.get_obs()
                mount_audit_dir = os.environ.get("ROBODOJO_WUJI_MOUNT_AUDIT_DIR")
                if mount_audit_dir:
                    from utils.wuji_camera_mount_audit import capture_palm_mounts
                    capture_palm_mounts(self, mount_audit_dir)
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()

        @staticmethod
        def _look_at_quaternion(eye, target):
            """Return a USD/Isaac scalar-first quaternion for an optical -Z camera.

            USD cameras look down local -Z with local +Y as image-up.  Building
            the basis explicitly avoids the Euler-order ambiguity that made the
            former side-specific wrist quaternions fragile.
            """
            eye = np.asarray(eye, dtype=np.float64)
            target = np.asarray(target, dtype=np.float64)
            forward = target - eye
            norm = np.linalg.norm(forward)
            if norm < 1e-8:
                return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            forward /= norm
            world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            right = np.cross(forward, world_up)
            right_norm = np.linalg.norm(right)
            if right_norm < 1e-8:
                world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
                right = np.cross(forward, world_up)
                right_norm = np.linalg.norm(right)
            right /= max(right_norm, 1e-8)
            image_up = np.cross(right, forward)
            image_up /= max(np.linalg.norm(image_up), 1e-8)
            # Columns map camera-local (+X,+Y,+Z) into world.  Local +Z is
            # opposite the viewing direction because a USD camera looks -Z.
            rotation = np.column_stack((right, image_up, -forward))
            return np.asarray(t3d.quaternions.mat2quat(rotation), dtype=np.float64)

        def _calibrate_wuji_ego_cameras(self):
            """Author the robot descriptor's mirrored, palm-side RGB mounts.

            Optical centers and orientations are embodiment constants on the
            WUJI robot instance. Rizon uses a complete palm-local rotation;
            older descriptors retain their legacy look-at initialization.
            This preserves the strict RGB-VLA boundary: no garment pose,
            reward, contact, depth, or segmentation enters camera calibration.
            """
            try:
                cam_names = self.camera_manager.camera_names
                cam_xforms = self.camera_manager.cameras_xform
                if not cam_names or not cam_xforms:
                    return
                for env_idx in range(self.num_envs):
                    for cam_id, cam_name in enumerate(cam_names[env_idx]):
                        if "left_wrist" not in str(cam_name) and "right_wrist" not in str(cam_name):
                            continue
                        side = "left" if "left_wrist" in str(cam_name) else "right"
                        robot = next(
                            (
                                r
                                for r in self.robot_manager.robot_list
                                if r.robot_name.endswith(f"wuji_{side}")
                            ),
                            None,
                        )
                        if robot is None:
                            continue
                        palm_link = f"{side[0]}_wrist"
                        palm_pose = self.robot_manager.get_link_pose(
                            robot,
                            link_name=palm_link,
                            env_idx_list=[env_idx],
                            is_relative=False,
                        )[env_idx]
                        palm_pose = np.asarray(palm_pose, dtype=np.float64).reshape(-1)
                        palm_world = palm_pose[:3]
                        palm_rotation = t3d.quaternions.quat2mat(palm_pose[3:7])
                        eye_offset_local = np.asarray(
                            robot.wrist_camera_eye_offset_local,
                            dtype=np.float64,
                        )
                        eye_world = palm_world + palm_rotation @ eye_offset_local
                        fingertip_target_local = np.asarray(
                            robot.wrist_camera_target_local,
                            dtype=np.float64,
                        )
                        fingertip_target_world = (
                            palm_world + palm_rotation @ fingertip_target_local
                        )
                        quat_world = self._look_at_quaternion(
                            eye_world, fingertip_target_world
                        )
                        camera_world_rotation = t3d.quaternions.quat2mat(quat_world)
                        # Author the rigid mount in the wrist's local frame.
                        # Writing an equivalent world quaternion every frame
                        # is numerically fragile for the mirrored right wrist,
                        # whose parent rotation sits close to 180 degrees: USD
                        # and Fabric can choose alternating decompositions and
                        # the rendered view tumbles even though q and -q encode
                        # the same pose.  This local transform is exact and is
                        # naturally carried by the articulation.
                        quat_local = np.asarray(
                            t3d.quaternions.mat2quat(
                                palm_rotation.T @ camera_world_rotation
                            ),
                            dtype=np.float64,
                        )
                        # Rizon palm cameras have a fully specified rigid
                        # orientation. World-up look-at calibration must not
                        # overwrite the descriptor's palm-local optical axes.
                        if hasattr(robot, "wrist_camera_rotation_local"):
                            quat_local = np.asarray(t3d.quaternions.mat2quat(
                                robot.wrist_camera_rotation_local
                            ), dtype=np.float64)
                        xform = cam_xforms[env_idx][cam_id]
                        xform.set_local_pose(eye_offset_local, quat_local)
                        # The Camera child keeps the pinhole template's
                        # identity optical transform.  Do not overwrite its
                        # world pose: doing so authors a second compensating
                        # transform below the moving wrist parent.
                        camera = self.camera_manager.cameras[env_idx][cam_id]
                        if os.environ.get("ROBODOJO_WUJI_DEBUG_POSES", "0") == "1":
                            pos_dbg, quat_dbg = xform.get_world_pose()
                            try:
                                cam_pos_dbg, cam_quat_dbg = camera.get_world_pose(camera_axes="usd")
                                cam_pos_dbg = cam_pos_dbg.detach().cpu().tolist()
                                cam_quat_dbg = cam_quat_dbg.detach().cpu().tolist()
                            except Exception:
                                cam_pos_dbg, cam_quat_dbg = None, None
                            print(
                                f"[WUJI_DEBUG] calibrated {cam_name} "
                                f"parent={palm_link} local_offset={eye_offset_local.tolist()} "
                                f"eye={eye_world.tolist()} "
                                f"fingertip_target_local={fingertip_target_local.tolist()} "
                                f"target={fingertip_target_world.tolist()} "
                                f"local_quat={quat_local.tolist()} "
                                f"world_pos={pos_dbg.detach().cpu().tolist()} "
                                f"world_quat={quat_dbg.detach().cpu().tolist()} "
                                f"sensor_world_pos={cam_pos_dbg} sensor_world_quat={cam_quat_dbg}"
                            )
            except Exception as exc:
                # A camera must never make a benchmark reset fail.  The static
                # config remains a usable fallback when an older Isaac build
                # lacks world-pose writes for child xforms.
                print(f"[EvalEnv] WUJI ego-camera calibration skipped: {exc}")

        def get_obs(self):
            return self.get_obs_batch(env_idx_list=[0])[0]

        def get_obs_batch(self, env_idx_list=None, last_frame=False):
            if os.environ.get("ROBODOJO_WUJI_SETTINGS_AUDIT"):
                from utils.wuji_runtime_settings import write_runtime_settings
                from omni.usd import get_context
                write_runtime_settings(get_context().get_stage())
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            # Flush the RTX pipeline for RGB/state closed-loop control. These
            # renders do not advance physics or create extra observations.
            for _ in range(max(1, int(self.obs_manager.obs_config.get("render_passes", 1)))):
                self.render()
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            with self.robot_manager.joint_read_scope():
                if self.physx_monitor_enabled:
                    self._check_endpose_finite(env_idx_list)
                data = self.obs_manager.get_obs(env_idx_list=env_idx_list)
            data_list = []
            for env_idx in env_idx_list:
                if not self.end_flag[env_idx] or last_frame:
                    self._stream_vision(env_idx, data[env_idx])
                env_data = deepcopy(data[env_idx])
                slots = getattr(self, '_synthesis_slots', None)
                capability = slots[env_idx]._capability if slots else getattr(self, '_capability', None)
                if capability is not None:
                    env_data = capability.observe(env_data)
                env_data["env_idx"] = env_idx
                data_list.append(env_data)
            return data_list

        def eval_one_episode(self):
            policy_name = self.deploy_cfg["policy_name"]
            try:
                eval_module = __import__(
                    f"XPolicyLab.policy.{policy_name}.deploy",
                    fromlist=["eval_one_episode"],
                )
            except ImportError as e:
                print(
                    "[TestEnv]",
                    f"Failed to import policy module: XPolicyLab.policy.{policy_name}.deploy. Error: {e}",
                    "ERROR",
                )
                raise e

            if not hasattr(eval_module, "eval_one_episode"):
                print(
                    "[TestEnv]",
                    f"Module '.{policy_name}.deploy' does not have 'eval_one_episode' function",
                    "ERROR",
                )
                raise AttributeError("Missing eval_one_episode in policy module")

            timing = getattr(self, '_arx_realistic', None)
            task_env, model_client = timing.wrap(self.model_client) if timing else (self, self.model_client)
            eval_module.eval_one_episode(TASK_ENV=task_env, model_client=model_client)

        def eval_one_episode_batch(self):
            policy_name = self.deploy_cfg["policy_name"]
            try:
                eval_module = __import__(
                    f"XPolicyLab.policy.{policy_name}.deploy",
                    fromlist=["eval_one_episode_batch"],
                )
            except ImportError as e:
                print(
                    "[TestEnv]",
                    f"Failed to import policy module: XPolicyLab.policy.{policy_name}.deploy. Error: {e}",
                    "ERROR",
                )
                raise e

            if not hasattr(eval_module, "eval_one_episode_batch"):
                print(
                    "[TestEnv]",
                    f"Module '.{policy_name}.deploy' does not have 'eval_one_episode_batch' function",
                    "ERROR",
                )
                raise AttributeError("Missing eval_one_episode_batch in policy module")

            eval_module.eval_one_episode_batch(TASK_ENV=self, model_client=self.model_client)

        def get_action_type(self, action):
            action_type = []
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                key_name = self.robot_manager.process_name(robot.arm_name)
                if key_name in action.keys() and "joint" not in action_type:
                    action_type.append("joint")
                key_name = f"{robot.arm_name.split('_')[0]}_ee_pose"
                if key_name in action.keys() and "ee" not in action_type:
                    action_type.append("ee")
            if len(action_type) == 0:
                raise ValueError(f"Cannot infer action type from action dict keys: {action.keys()}")
            if len(action_type) > 1:
                raise ValueError(f"Multiple action types found in action dict keys: {action.keys()}")
            return action_type[0]

        def take_action(self, action):
            self.validate_action_dict(action)
            self.take_action_batch([action], env_idx_list=[0])

        def hold_control(self):
            """One native control tick at the last applied motor reference.

            No IK, interpolation from measured q, or target-pose substitution.
            The ordinary physics, rewards, validity and budget paths still run.
            """
            self.take_action_batch([{}], env_idx_list=[0], _hold=True)

        def take_action_batch(self, actions_list, env_idx_list=None, *, _hold=False):
            from utils.wuji_control_receipt import prepare_receipt, finish_receipt

            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            control_info_list = []
            accepted_ids = []
            accepted_actions = {}
            manual_receipts = []
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            for idx, env_idx in enumerate(env_idx_list):
                action = actions_list[idx]
                if _hold:
                    action_type = 'hold'
                    action = {'held_motor_reference': deepcopy(
                        self.robot_manager.control_manager.prev_control[env_idx])}
                else:
                    self.validate_action_dict(action)
                    action_type = self.get_action_type(action)
                slots = getattr(self, '_synthesis_slots', None)
                limit = slots[env_idx].step_lim if slots else self.step_lim
                if self.take_action_cnt[env_idx] >= limit or self.end_flag[env_idx]:
                    continue

                capability = slots[env_idx]._capability if slots else getattr(self, '_capability', None)
                if capability is not None:
                    capability.record_requested_action(action)

                self.take_action_cnt[env_idx] += 1
                progress_interval = getattr(capability, 'progress_interval_steps', 1)
                if self.take_action_cnt[env_idx] % progress_interval == 0 or self.take_action_cnt[env_idx] == self.step_lim:
                    print(
                        f"env{env_idx} step: \033[92m{self.take_action_cnt[env_idx]} / {self.step_lim}\033[0m",
                        end="\r",
                    )
                control_info = dict()
                action_rejection = None
                if action_type == 'hold':
                    control_info = deepcopy(self.robot_manager.control_manager.prev_control[env_idx])
                    if not control_info:
                        raise RuntimeError('Cannot hold before a native motor command exists')
                elif action_type == "joint":
                    for robot in self.robot_manager.robot_list:
                        if robot.type != "target":
                            continue
                        key_name = self.robot_manager.process_name(robot.arm_name)
                        control_info[key_name] = {
                            "position": action[key_name],
                        }

                        key_name = self.robot_manager.process_name(robot.gripper_name)
                        if robot.ee_type == "gripper":
                            val = deepcopy(action[key_name][0])
                            val = np.clip(val, 0, 1)
                            if robot.gripper_move["sign"] == 1:
                                val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                            else:
                                val = (1 - val) * (
                                    robot.gripper_scale[1] - robot.gripper_scale[0]
                                ) + robot.gripper_scale[0]
                            vals = joint_targets(robot, val)
                            control_info[key_name] = {"position": vals}
                        elif robot.ee_type == "hand":
                            control_info[key_name] = {
                                "position": action[key_name],
                            }
                        else:
                            pass
                elif action_type == "ee":
                    continuous_ik = os.environ.get("ROBODOJO_CONTINUOUS_IK", "0").strip().lower() in (
                        "1", "true", "yes", "on",
                    )
                    max_ik_step = (
                        float(os.environ.get("ROBODOJO_CONTINUOUS_IK_MAX_STEP_RAD", "0.55"))
                        if continuous_ik
                        else None
                    )
                    for robot in self.robot_manager.robot_list:
                        if robot.type != "target":
                            continue
                        hand_key = self.robot_manager.process_name(robot.gripper_name)
                        hand_target = action[hand_key] if robot.ee_type == "hand" else None
                        name = robot.arm_name.split("_")[0]
                        key_name = f"{name}_ee_pose"
                        obs_name = self.robot_manager.process_name(robot.arm_name)
                        target_pose = action[key_name]
                        ik_result = self.robot_manager.solve_ik(
                            target_pose=target_pose,
                            env_idx=env_idx,
                            robot=robot,
                            hand_target=hand_target,
                            return_seeds=32 if continuous_ik else 1,
                            max_joint_step_rad=max_ik_step,
                        )
                        if ik_result["status"] == "Success":
                            timing = getattr(self, '_arx_realistic', None)
                            joint_value = (timing.ik_endpoint(robot, ik_result['joint_value'], env_idx)
                                           if timing else ik_result['joint_value'])
                            control_info[obs_name] = {
                                "position": joint_value,
                            }
                        elif "wuji" in robot.robot_name:
                            action_rejection = (
                                f"IK failed for {robot.robot_name} "
                                f"(hand_phase={ik_result.get('hand_phase')})"
                            )

                        key_name = self.robot_manager.process_name(robot.gripper_name)
                        if robot.ee_type == "gripper":
                            val = deepcopy(action[key_name][0])
                            val = np.clip(val, 0, 1)
                            if robot.gripper_move["sign"] == 1:
                                val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                            else:
                                val = (1 - val) * (
                                    robot.gripper_scale[1] - robot.gripper_scale[0]
                                ) + robot.gripper_scale[0]
                            vals = joint_targets(robot, val)
                            control_info[key_name] = {"position": vals}
                        elif robot.ee_type == "hand":
                            control_info[key_name] = {
                                "position": action[key_name],
                            }
                        else:
                            pass

                # WUJI commands are atomic because its 27-DoF hand/arm safety
                # gate validates the complete bimanual interpolation.  Keep
                # ordinary RoboDojo robots on the upstream per-arm IK path:
                # applying this hold substitution to X5 would change the
                # benchmark controller contract.
                if action_rejection is None:
                    safety_result = self.robot_manager.validate_wuji_control_info(
                        control_info, env_idx
                    )
                    if safety_result is not None and not safety_result.safe:
                        action_rejection = (
                            f"WUJI trajectory gate: {safety_result.reason}, "
                            f"clearance={safety_result.clearance_m:.6f} m, "
                            f"links={safety_result.first_link}/{safety_result.second_link}, "
                            f"alpha={safety_result.sample_alpha:.3f}"
                        )
                if action_rejection is not None:
                    print(f"\n[WUJI ACTION REJECTED] env{env_idx}: {action_rejection}")
                    control_info = {}
                    for robot in self.robot_manager.robot_list:
                        if robot.type != "target":
                            continue
                        arm_key = self.robot_manager.process_name(robot.arm_name)
                        hand_key = self.robot_manager.process_name(robot.gripper_name)
                        control_info[arm_key] = {
                            "position": self.robot_manager.get_joint(
                                robot, env_idx_list=[env_idx]
                            )[env_idx]
                        }
                        control_info[hand_key] = {
                            "position": self.robot_manager.get_end_effector_real_val(
                                robot, env_idx_list=[env_idx]
                            )[env_idx]
                        }
                if len(env_idx_list) == 1 and any(
                    "wuji" in robot.robot_name for robot in self.robot_manager.robot_list
                ):
                    manual_receipts.append(prepare_receipt(action, control_info, action_rejection))
                control_seq = ([deepcopy(control_info) for _ in range(max(1, int(self.obs_manager.collect_interval)))]
                               if _hold else self.process_control_info(control_info, env_idx))
                control_info_list.append(control_seq)
                accepted_ids.append(env_idx)
                accepted_actions[env_idx] = action

            env_idx_list = accepted_ids
            if len(control_info_list) > 0:
                self.robot_manager.control_manager.push(env_idx_list, control_info_list)
                while not self.have_empty(env_idx_list):
                    self.step(env_idx_list=env_idx_list)
                    if self.physx_monitor_enabled:
                        self._check_physx_broken_envs()
                # Read measured poses once at the control boundary, before
                # rewards/observation consume them. The solver and native fatal
                # warning monitor still run at every physical substep.
                if self.physx_monitor_enabled:
                    with self.robot_manager.joint_read_scope():
                        self._check_endpose_finite(env_idx_list)

            for prepared in manual_receipts:
                finish_receipt(prepared)
            self.reward_manager.step(env_idx_list=env_idx_list)
            if getattr(self, "interact", False):
                if hasattr(self, "query_support_arm_traj"):
                    for env_idx in env_idx_list:
                        self.query_support_arm_traj(env_idx=env_idx)
                if hasattr(self, "check_support_arm_stable"):
                    for env_idx in env_idx_list:
                        self.check_support_arm_stable(env_idx=env_idx)
            self.is_episode_end()
            if self._active_plan_oracle is not None:
                self._active_plan_oracle.capture(
                    event="action_complete",
                    env_idx_list=env_idx_list,
                    submitted_actions={
                        int(env_idx): accepted_actions[env_idx]
                        for env_idx in env_idx_list
                    },
                )
            if os.environ.get("ROBODOJO_WUJI_DEBUG_POSES", "0") == "1":
                try:
                    for cam_id, cam_name in enumerate(self.camera_manager.camera_names[0]):
                        if "wrist" not in str(cam_name):
                            continue
                        xform = self.camera_manager.cameras_xform[0][cam_id]
                        local_pos, local_quat = xform.get_local_pose()
                        world_pos, world_quat = xform.get_world_pose()
                        print(
                            f"\n[WUJI_DEBUG_STEP] step={self.take_action_cnt[0]} "
                            f"{cam_name} local_pos={local_pos.detach().cpu().tolist()} "
                            f"local_quat={local_quat.detach().cpu().tolist()} "
                            f"world_pos={world_pos.detach().cpu().tolist()} "
                            f"world_quat={world_quat.detach().cpu().tolist()}"
                        )
                except Exception as exc:
                    print(f"\n[WUJI_DEBUG_STEP] camera pose dump failed: {exc}")
            self._write_privileged_target_audit("action_complete")

        def mark_env_unstable(self, env_idx):
            """Flag an env as unstable so run_eval drops it from the eval set.

            Unstable envs produce no fail video and are not counted toward the
            eval total (they are accounted under ``unstable_nums`` instead).
            """
            self.unstable_envs.add(env_idx)

        def process_control_info(self, control_info, env_idx):
            """Expand one-step `control_info` into a per-step control sequence.

            This method returns a list with `interpolation_nums` control dicts
            (deep copies of the input), then overwrites arm/gripper positions
            frame by frame:

            - First 80% (floor) steps: linear interpolation from current state
                to target state.
            - Last 20% steps: hold the target state.

            Notes:
            - Arm joints are interpolated in joint space.
            - For grippers, interpolation is done on the primary scalar opening,
              then mapped to mimic joints.  Full WUJI hand vectors are
              interpolated joint-by-joint so finger contacts are not teleported.
            - Gripper scalar values are clamped to `robot.gripper_scale` to
              avoid out-of-range commands; WUJI hand vectors are passed in
              radians and are checked against the articulation joint count.

            Args:
                    control_info: One-step target control dict for a single env.
                    env_idx: Environment index used to read current robot states.

            Returns:
                    List[dict]: A control sequence of length `interpolation_nums`.
            """
            interpolation_nums = int(self.obs_manager.collect_interval)
            if interpolation_nums <= 0:
                return [deepcopy(control_info)]

            control_info_list = [deepcopy(control_info) for _ in range(interpolation_nums)]
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    if hasattr(self, "support_arm_action") and len(self.support_arm_action[env_idx]) > 0:
                        for i in range(interpolation_nums):
                            if len(self.support_arm_action[env_idx]) == 0:
                                break
                            control_info_list[i].update(self.support_arm_action[env_idx][0])
                            self.support_arm_action[env_idx].pop(0)

                key_name = self.robot_manager.process_name(robot.arm_name)
                if key_name in control_info.keys():
                    position = control_info[key_name]["position"]
                    current_position = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if current_position is not None:
                        interp_count = int(np.floor(interpolation_nums * 0.8))

                        current_arr = np.array(current_position)
                        target_arr = np.array(position)

                        for i in range(interp_count):
                            alpha = (i + 1) / (interp_count + 1)
                            interp_pos = (1 - alpha) * current_arr + alpha * target_arr
                            control_info_list[i][key_name]["position"] = interp_pos.tolist()

                        for i in range(interp_count, interpolation_nums):
                            control_info_list[i][key_name]["position"] = target_arr.tolist()

                key_name = self.robot_manager.process_name(robot.gripper_name)
                if key_name in control_info.keys() and robot.ee_type in {"gripper", "hand"}:
                    current_position = self.robot_manager.get_end_effector_real_val(
                        robot, env_idx_list=[env_idx]
                    )[env_idx]
                    if current_position is not None:
                        interp_count = int(np.floor(interpolation_nums * 0.8))
                        target_position = np.asarray(control_info[key_name]["position"], dtype=float).reshape(-1)
                        current_arr = np.asarray(current_position, dtype=float).reshape(-1)
                        if current_arr.size != target_position.size:
                            raise ValueError(
                                f"End-effector command size mismatch for {robot.robot_name}: "
                                f"current={current_arr.size}, target={target_position.size}"
                            )
                        if robot.ee_type == "gripper":
                            scale = robot.gripper_scale
                            current_scalar = float(current_arr[0])
                            target_scalar = float(target_position[0])
                            for i in range(interp_count):
                                alpha = (i + 1) / (interp_count + 1)
                                interp_scalar = np.clip(
                                    (1 - alpha) * current_scalar + alpha * target_scalar,
                                    scale[0],
                                    scale[1],
                                )
                                vals = joint_targets(robot, interp_scalar)
                                control_info_list[i][key_name]["position"] = vals
                            target_scalar = np.clip(target_scalar, scale[0], scale[1])
                            vals = joint_targets(robot, target_scalar)
                            for i in range(interp_count, interpolation_nums):
                                control_info_list[i][key_name]["position"] = vals
                        else:
                            for i in range(interp_count):
                                alpha = (i + 1) / (interp_count + 1)
                                interp_pos = ((1 - alpha) * current_arr + alpha * target_position).tolist()
                                control_info_list[i][key_name]["position"] = interp_pos
                            for i in range(interp_count, interpolation_nums):
                                control_info_list[i][key_name]["position"] = target_position.tolist()

            return control_info_list

        def validate_action_dict(self, action_dict: dict) -> None:
            """Validate that a policy action dict uses the expected per-arm keys
            and per-key dimensions for this robot.

            Args:
                action_dict: action mapping returned by the policy. Single-arm
                    robots use unprefixed keys (e.g. ``arm_joint_state``,
                    ``ee_pose``); bi-manual robots use ``left_``/``right_`` prefixes.

            Raises:
                ValueError: unexpected keys, forbidden prefixes, or wrong dimensions.
                TypeError: a value is not array-like.
            """
            arm_dims = deepcopy(self.robot_action_dim_info["arm_dim"])
            ee_dims = deepcopy(self.robot_action_dim_info["ee_dim"])

            if len(arm_dims) != len(ee_dims):
                raise ValueError(
                    f"robot_action_dim_info mismatch: len(arm_dim)={len(arm_dims)} != len(ee_dim)={len(ee_dims)}"
                )

            arm_count = len(arm_dims)

            if arm_count == 1:
                expected = {
                    "arm_joint_state": arm_dims[0],
                    "ee_joint_state": ee_dims[0],
                    "ee_pose": 7,
                    "tcp_pose": 7,
                    "delta_ee_pose": 7,
                }
                forbidden_prefixes = ("left_", "right_")

            elif arm_count == 2:
                expected = {
                    "left_arm_joint_state": arm_dims[0],
                    "left_ee_joint_state": ee_dims[0],
                    "left_ee_pose": 7,
                    "left_tcp_pose": 7,
                    "left_delta_ee_pose": 7,
                    "right_arm_joint_state": arm_dims[1],
                    "right_ee_joint_state": ee_dims[1],
                    "right_ee_pose": 7,
                    "right_tcp_pose": 7,
                    "right_delta_ee_pose": 7,
                }
                forbidden_prefixes = ()
            else:
                raise ValueError(f"Unsupported arm count: {arm_count}")

            if forbidden_prefixes:
                bad_prefixed_keys = [k for k in action_dict.keys() if k.startswith(forbidden_prefixes)]
                if bad_prefixed_keys:
                    raise ValueError(f"Single-arm robot should not contain prefixed keys, but got: {bad_prefixed_keys}")
            unexpected_keys = [k for k in action_dict if k not in expected]
            if unexpected_keys:
                raise ValueError(f"Unexpected state keys: {unexpected_keys}")

            for key, expected_dim in expected.items():
                if key not in action_dict.keys():
                    continue
                value = action_dict[key]

                if not isinstance(value, (np.ndarray, list, tuple)):
                    raise TypeError(f"action_dict['{key}'] must be array-like, got {type(value)}")

                arr = np.asarray(value)

                if arr.ndim != 1:
                    raise ValueError(f"action_dict['{key}'] must be 1D, got shape {arr.shape}")

                if arr.shape[0] != expected_dim:
                    raise ValueError(
                        f"action_dict['{key}'] dim mismatch: expected {expected_dim}, got shape {arr.shape}"
                    )

        def step(self, env_idx_list, decimation=1):
            with self.robot_manager.joint_read_scope():
                meta_control_list = self.robot_manager.control_manager.pop(env_idx_list)
                if decimation > 0:
                    timing = getattr(self, '_arx_realistic', None)
                    physical_control = timing.motor_controls(meta_control_list) if timing else meta_control_list
                    super().step(meta_control_list=physical_control)
            if decimation > 0:
                self.sim_step(render=False)
            for _ in range(1, decimation):
                with self.robot_manager.joint_read_scope():
                    physical_control = timing.motor_controls(meta_control_list) if timing else meta_control_list
                    super().step(meta_control_list=physical_control)
                self.sim_step(render=False)

        def _align_layout_success(self):
            for env_idx in range(self.num_envs):
                if self.end_flag[env_idx]:
                    continue
                if not self.scene_manager.layout_manager.layout_valid[env_idx]:
                    self.success[env_idx] = False
                    self.end_flag[env_idx] = True
                    self.episode_nums -= 1

        def resume_manifest_path(self) -> str:
            """Stable-but-run-id-tagged path for the resume manifest.

            Lives one directory above the timestamped save_dir so that
            independent eval invocations (each with their own ROBODOJO_RUN_ID)
            never overwrite each other's manifest while still being easy to
            locate by humans.
            """
            return os.path.join(
                self.eval_result_root,
                f"{BENCHMARK}",
                self.task_name,
                self.policy_name,
                self.config_name,
                str(self.eval_seed) + "_" + self.additional_info,
                f"_resume_{self.run_id}.json",
            )

        def persist_resume_manifest(self, restart_count: int = 0) -> str:
            """Atomically persist enough state to resume after process death.

            Writes ``_resume_<run_id>.json`` next to the timestamped save_dir.
            Always called at the end of run_eval() (best-effort) and again
            from main.py's PhysXFatalError handler (authoritative). Atomic
            via tmp + rename so a partial write cannot corrupt resume.
            """
            manifest_path = self.resume_manifest_path()
            os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
            completed_layout_ids = sorted(
                {
                    int(v["layout_id"])
                    for v in self.eval_result.get("details", {}).values()
                    if isinstance(v, dict) and "layout_id" in v
                }
            )
            payload = {
                "run_id": self.run_id,
                "save_dir": self.save_dir,
                "task_name": self.task_name,
                "policy_name": self.policy_name,
                "config_name": self.config_name,
                "eval_seed": self.eval_seed,
                "additional_info": self.additional_info,
                "success_nums": int(self.success_nums),
                "fail_nums": int(self.fail_nums),
                "unstable_nums": int(self.unstable_nums),
                "total_score": float(self.total_score),
                "completed_layout_ids": completed_layout_ids,
                "abandoned_layout_ids": sorted(int(s) for s in self.abandoned_seeds),
                "details": self.eval_result.get("details", {}),
                "restart_count": int(restart_count),
            }
            tmp_path = manifest_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2, default=str)
            os.replace(tmp_path, manifest_path)
            return manifest_path

        def _check_physx_broken_envs(self):
            if not self.physx_monitor_enabled:
                return
            # Fatal kernel-failure short-circuit: the GPU solver has died and
            # nothing inside this process can recover. Surface immediately
            # so main.py can persist progress and re-exec.
            monitor = self._physx_get_monitor()
            if monitor.is_fatal():
                raise self._PhysXFatalError(monitor.get_fatal_message())
            bad = monitor.get_broken_envs()
            new_bad = {i for i in bad if i < self.num_envs and not self.end_flag[i]}
            if new_bad:
                raise self._PhysXBrokenError(new_bad)

        def _check_endpose_finite(self, env_idx_list):
            """Numerical-corruption backstop before rewards and observations.

            Carb's PhysX warnings are captured by PhysXWarningMonitor via fd
            interception. Kit/Carb rebinds its logger fd across
            env.close()/recreate cycles, so the monitor occasionally misses
            warnings. When a miss happens, the next obs_manager.get_obs
            feeds a NaN-laden 3x3 into mat2quat, which throws LinAlgError.
            main.py's generic except then sees an empty broken-env set,
            falls through to seed_manager.eval_step(), and silently consumes
            the whole batch of seeds.

            This method recomputes the exact 3x3 that get_delta_endpose is
            about to hand to mat2quat and verifies np.isfinite on it. Any env
            that fails the check is treated as PhysX-broken and we raise
            PhysXBrokenError so main.py's existing recovery path (abandon
            seed -> refill from queue -> retry round) fires.
            """
            if not self.physx_monitor_enabled:
                return
            bad = set()
            for robot in self.robot_manager.robot_list:
                key = self.robot_manager.robot_key[self.robot_manager.robot_list.index(robot)]
                joints = self.robot_manager._joint_positions_cpu(key)
                limits = key.data.joint_pos_limits.detach().cpu().numpy()
                for env_idx in env_idx_list:
                    if env_idx >= self.num_envs or self.end_flag[env_idx]:
                        continue
                    row = self.robot_manager.articulation_index(key, env_idx)
                    q = joints[row]
                    lower, upper = limits[row, :, 0], limits[row, :, 1]
                    bounded = np.isfinite(lower) & np.isfinite(upper)
                    # Permit ordinary solver overshoot. This detects a broken
                    # articulation, not task quality or compliance with limits:
                    # the joint must escape by TEN entire physical ranges.
                    margin = 10. * np.maximum(upper - lower, 1.)
                    corrupt = (~np.isfinite(q) | (bounded &
                               ((q < lower - margin) | (q > upper + margin))))
                    if corrupt.any():
                        index = int(np.flatnonzero(corrupt)[0])
                        print(f"[ROBODOJO_PHYSICS_CORRUPTION] env={env_idx} "
                              f"robot={robot.robot_name} joint={key.joint_names[index]} "
                              f"position={q[index]} limits=({lower[index]}, {upper[index]})",
                              flush=True)
                        bad.add(env_idx)
                if bad:
                    self._physx_get_monitor().add_broken_envs(bad)
                    raise self._PhysXBrokenError(bad)
                poses = self.robot_manager.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
                for env_idx in env_idx_list:
                    if env_idx >= self.num_envs or self.end_flag[env_idx]:
                        continue
                    ee_pose = poses.get(env_idx)
                    if ee_pose is None:
                        continue
                    if not np.isfinite(ee_pose).all():
                        bad.add(env_idx)
                        continue
                    try:
                        rot_3x3 = t3d.quaternions.quat2mat(ee_pose[-4:]) @ robot.delta_matrix
                    except Exception:
                        bad.add(env_idx)
                        continue
                    if not np.isfinite(rot_3x3).all():
                        bad.add(env_idx)
            if bad:
                self._physx_get_monitor().add_broken_envs(bad)
                raise self._PhysXBrokenError(bad)

        def get_seeds_for_envs(self, env_idxs) -> set:
            return {self.current_env_seed_map[i] for i in env_idxs if i in self.current_env_seed_map}

        def run_eval(self):
            case_path = os.environ.get("ROBODOJO_CAPABILITY_CASE_PATH")
            if case_path:
                if getattr(self, "_capability", None) is None:
                    from versalscope.capability.runtime import Runtime
                    self._capability = Runtime(self, case_path)
            custom_trial = bool(case_path and self._capability.custom)
            # Native task initialization also loads demonstrations/opponent
            # trajectories. Replacing its verdict must not remove that setup.
            # Custom trials still bypass native scoring in end()/process_scores.
            self.run_reward()
            if not custom_trial and hasattr(self, "get_score"):
                self.get_score()
            if case_path:
                self._capability.begin()
            exist_envs = self.get_running_env_idx_list()
            drive_path = os.environ.get('ROBODOJO_CONTROLLER_PROFILE')
            if drive_path:
                from versalscope.controller_drive import FixedDrive, load
                self._evaluation_drive = FixedDrive(self, load(drive_path))
                self._evaluation_drive.apply(exist_envs)
            timing_path = os.environ.get('ROBODOJO_ARX_REALISM_PROFILE')
            self._arx_realistic = None
            if timing_path:
                from versalscope.arx_realistic import Runtime as ARXRuntime, load as load_timing
                self._arx_realistic = ARXRuntime(self, load_timing(timing_path))
            if getattr(self, "interact", False):
                if hasattr(self, "query_support_arm_traj"):
                    for env_idx in exist_envs:
                        self.query_support_arm_traj(env_idx=env_idx)
            if self.eval_batch:
                self.eval_one_episode_batch()
            else:
                self.eval_one_episode()
            success = 0
            process_scores = self.reward_manager.get_score() if hasattr(self, "get_score") and not custom_trial else None
            # Envs flagged unstable during the episode (e.g. make_kong's
            # support-arm discard failed to knock the target tile down) are not
            # valid eval samples: skip their videos and exclude them from the
            # eval total, accounting them under unstable_nums instead.
            unstable_in_batch = [e for e in exist_envs if e in self.unstable_envs]
            if unstable_in_batch:
                self.abandoned_seeds.update(int(self.env_seeds[e]) for e in unstable_in_batch)
                self.unstable_nums += len(unstable_in_batch)
                self.episode_nums -= len(unstable_in_batch)
            eval_envs = [e for e in exist_envs if e not in self.unstable_envs]
            for idx, env_idx in enumerate(eval_envs):
                index = idx + self.success_nums + self.fail_nums
                episode_score = 0.0
                tag = "fail"
                if self.success[env_idx]:
                    self.total_score += 1.0
                    episode_score = 1.0
                    success += 1
                    tag = "success"
                elif process_scores is not None:
                    episode_score = process_scores[env_idx] / 100.0
                    self.total_score += episode_score

                # seed_list was filtered by completed/abandoned ids on resume,
                # so seed_list.index(seed) no longer yields the original
                # layout id. Since init_eval populates seed_list as
                # range(N_layouts), seed == layout_id by construction; use
                # env_seeds[env_idx] directly.
                self.eval_result["details"][index] = {
                    "layout_id": int(self.env_seeds[env_idx]),
                    "success": bool(self.success[env_idx]),
                    "score": episode_score,
                }
                if getattr(self, '_evaluation_drive', None) is not None:
                    self.eval_result['details'][index]['controller_revision'] = self._evaluation_drive.profile['revision']
                if self._arx_realistic is not None:
                    self.eval_result['details'][index]['arx_realistic'] = self._arx_realistic.summary()
                if case_path:
                    self._capability.finish(self.success[env_idx], episode_score)
                    self.eval_result["details"][index]["score_scope"] = self._capability.card["score_scope"]
                    self.eval_result["details"][index]["case_id"] = self._capability.card["id"]
                video_path = os.path.join(self.save_dir, f"episode_{index:07d}.mp4")
                self.save_video(env_idx, video_path, tag)

            # Drop streams for envs not saved this batch (e.g. unstable ones).
            self._abort_video_writers()

            fail = self.episode_nums - success
            self.success_nums += success
            self.fail_nums += fail
            eval_time = self.success_nums + self.fail_nums
            if eval_time > 0:
                self.eval_result["success_rate"] = self.success_nums / eval_time
                self.eval_result["score"] = self.total_score / eval_time * 100
            self.eval_result["eval_time"] = eval_time
            save_json(self.eval_result, os.path.join(self.save_dir, "_result.json"))
            # Refresh the resume manifest at the end of every batch so that a
            # downstream SIGABRT (which beats the in-process PhysXFatalError
            # handler) still recovers everything up to the previous batch.
            try:
                self.persist_resume_manifest()
            except Exception as e:
                print(f"[EvalEnv] persist_resume_manifest after run_eval failed: {e}")

        def is_episode_end(self):
            slots = getattr(self, '_synthesis_slots', None)
            if slots:
                from env.scene_manager.objects.rigid import native_pose_snapshot
                with native_pose_snapshot(), self.robot_manager.joint_read_scope():
                    for slot in slots:
                        capability = slot._capability
                        if capability is not None and capability.custom:
                            capability.end()
                return all(self.end_flag)
            capability = getattr(self, "_capability", None)
            if capability is not None and capability.custom:
                return capability.end()
            pre_end_flag = deepcopy(self.end_flag)
            final_check = False
            for env_idx in range(self.num_envs):
                if self.take_action_cnt[env_idx] >= self.step_lim or (
                    not self.success[env_idx] and not self.end_flag[env_idx]
                ):
                    final_check = True
                    break
            reward_list = self.reward_manager.get_reward(final_check=final_check)
            for env_idx in range(self.num_envs):
                if self.end_flag[env_idx]:
                    continue
                if reward_list[env_idx] > 1 - 1e-3:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = True
                    continue
                if self.take_action_cnt[env_idx] >= self.step_lim or not self.success[env_idx]:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = False

            end_flag_changed_list = [
                env_idx for env_idx in range(self.num_envs) if self.end_flag[env_idx] != pre_end_flag[env_idx]
            ]
            if capability is not None:
                capability.record_official_step()
            if len(end_flag_changed_list) > 0:
                self.get_obs_batch(env_idx_list=end_flag_changed_list, last_frame=True)
            return all(self.end_flag)

        def get_running_env_idx_list(self):
            return [idx for idx in range(self.num_envs) if not self.end_flag[idx]]

        def _stream_vision(self, env_idx, frame):
            if self.eval_cfg.get('execution_role') == 'synthetic_expert':
                return  # The synthesis recorder owns aligned frames and videos.
            """Append this env's per-camera RGB frames to its ffmpeg streams.

            Only the vision ("color") data is recorded; writers are created
            lazily on the first frame (when the resolution is known) and write
            to temporary files until the episode outcome decides the name.
            """
            vision = frame.get("vision") if isinstance(frame, dict) else None
            if not vision:
                return
            writers = self.video_writers.setdefault(env_idx, {})
            fps = self.obs_manager.collect_freq
            for cam_key, cam_data in vision.items():
                color = cam_data.get("color") if isinstance(cam_data, dict) else None
                if color is None:
                    continue
                color = np.ascontiguousarray(color)
                if color.ndim != 3 or color.shape[2] not in (3, 4):
                    continue
                if cam_key not in writers:
                    height, width, channels = color.shape
                    tmp_path = os.path.join(self._stream_dir, f"env{env_idx}_{cam_key}.tmp.mp4")
                    writers[cam_key] = VideoStreamWriter(tmp_path, height, width, channels,
                                                         fps=fps, faststart=True)
                writers[cam_key].append(color)

        def _sweep_stream_dir(self):
            """Remove orphan temp videos left by a previous hard kill/crash."""
            stream_dir = getattr(self, "_stream_dir", None)
            if not stream_dir or not os.path.isdir(stream_dir):
                return
            for name in os.listdir(stream_dir):
                if name.endswith(".tmp.mp4"):
                    try:
                        os.remove(os.path.join(stream_dir, name))
                    except Exception:
                        pass

        def _abort_video_writers(self, env_idx_list=None):
            """Keep interrupted benchmark video evidence outside scored videos."""
            if env_idx_list is None:
                env_idx_list = list(self.video_writers.keys())
            for env_idx in list(env_idx_list):
                writers = self.video_writers.pop(env_idx, {})
                for cam_key, writer in writers.items():
                    if os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH') and writer.n_frames:
                        directory = Path(self.save_dir) / 'incomplete_videos'
                        directory.mkdir(parents=True, exist_ok=True)
                        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                        final = directory / f'env{env_idx}_{cam_key}_{stamp}.mp4'
                        try:
                            writer.close(announce=False)
                        except Exception as exc:
                            print(f'[EvalEnv] Incomplete video could not finalize: {exc}')
                        if Path(writer.out_path).exists():
                            Path(writer.out_path).rename(final)
                            print(f'[EvalEnv] Preserved unfinished video: {final}', flush=True)
                        continue
                    try:
                        writer.abort()
                    except Exception:
                        pass

        def save_video(self, env_idx, video_path, tag):
            writers = self.video_writers.pop(env_idx, {})
            is_wuji = any(
                "wuji" in str(robot.robot_name).lower()
                for robot in self.robot_manager.robot_list
            )
            for cam_key, writer in writers.items():
                tmp_path = writer.out_path
                if is_wuji and cam_key in CAMERA_TO_VIEW:
                    final_path = str(
                        view_video_path(Path(video_path), cam_key, str(tag))
                    )
                else:
                    final_path = video_path.replace(".mp4", f"_{cam_key}_{tag}.mp4")
                try:
                    writer.close(announce=False)
                except Exception as e:
                    print(f"[EvalEnv] Failed to finalize video for env {env_idx} cam {cam_key}: {e}")
                    writer.abort()
                    continue
                os.makedirs(os.path.dirname(final_path), exist_ok=True)
                os.replace(tmp_path, final_path)
                print(
                    format_video_saved_message(
                        final_path,
                        writer.n_frames,
                        writer.width,
                        writer.height,
                        writer.fps,
                    )
                )

        def have_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return len(self.get_control_empty(env_idx_list=env_idx_list)) != 0

        def get_control_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return self.robot_manager.control_manager.get_empty(env_idx_list=env_idx_list)

    return EvalEnv(config, app, resume_state=resume_state, **kwargs)
