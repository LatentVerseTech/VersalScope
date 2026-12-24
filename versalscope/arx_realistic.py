"""Optional ARX timing/sensing condition; never changes task goals or true state."""

from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np

from versalscope.paths import suites_dir

PHYSICAL_TIMING_REVISIONS = (
    "arx-physical-measured-time-v6",
    "arx-mechanics-measured-time-v7",
    "arx-mechanics-fixed06-rtc-v8",
)


def load(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec["revision"] not in (
        "arx-factory-timed-v2",
        "arx-factory-timed-v3",
        "arx-factory-timed-v4",
        "arx-factory-timed-v5",
        *PHYSICAL_TIMING_REVISIONS,
    ):
        raise ValueError("Unknown ARX timing profile")
    for key in (
        "inference_delay_s",
        "chunk_upload_delay_s",
        "observation_delay_s",
        "eef_bias_position_std_m",
        "eef_bias_rotation_std_deg",
        "eef_noise_position_std_m",
        "eef_noise_rotation_std_deg",
    ):
        value = float(spec[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        spec[key] = value
    if (
        spec["budget"] not in ("elapsed_control_ticks", "model_action_ticks")
        or type(spec["seed"]) is not int
        or spec["seed"] < 0
    ):
        raise ValueError("Expected a known control budget and a nonnegative integer seed")
    if spec["budget"] == "model_action_ticks" and spec["revision"] not in (
        "arx-factory-timed-v5",
        *PHYSICAL_TIMING_REVISIONS,
    ):
        raise ValueError("Separate action/wait budgets require revision v5")
    spec.setdefault("action_anchor_mode", "measured")
    if spec["action_anchor_mode"] not in ("measured", "commanded"):
        raise ValueError("Action anchor must be measured or commanded")
    spec.setdefault("gripper_state_source", "anchor")
    if spec["gripper_state_source"] not in ("anchor", "previous_command"):
        raise ValueError("Unknown gripper state source")
    for key in (
        "inference_jitter_std_s",
        "chunk_upload_jitter_std_s",
        "observation_jitter_std_s",
        "motor_jitter_std_deg",
        "motor_jitter_correlation_s",
        "gripper_noise_std",
        "servo_bias_std_deg",
        "servo_bias_limit_deg",
    ):
        value = float(spec.setdefault(key, 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(key + " must be finite and nonnegative")
        spec[key] = value
    if spec["motor_jitter_std_deg"] and not spec["motor_jitter_correlation_s"]:
        raise ValueError("Motor jitter requires a positive correlation time")
    spec.setdefault("observation_delay_scope", "packet")
    if spec["observation_delay_scope"] not in ("packet", "vision"):
        raise ValueError("Observation delay scope must be packet or vision")
    if spec["servo_bias_std_deg"] and not spec["servo_bias_limit_deg"]:
        raise ValueError("Servo bias requires a positive bound")
    spec.setdefault("latency_mode", "fixed")
    if spec["latency_mode"] not in ("fixed", "measured_rpc"):
        raise ValueError("Unknown latency mode")
    return spec


def factory_drive_profile(timing=None):
    source = suites_dir() / "versalscope" / "profiles" / "arx_pd_gravity_v3.json"
    profile = json.loads(source.read_text(encoding="utf-8"))
    if timing and timing["revision"] in PHYSICAL_TIMING_REVISIONS:
        profile.update(
            revision="factory-arx-physical-v3",
            robot_gravity_mode="enabled_with_robot_only_imperfect_compensation",
            gravity_compensation_fraction=float(timing["gravity_compensation_fraction"]),
        )
        if timing["revision"] in (
            "arx-mechanics-measured-time-v7",
            "arx-mechanics-fixed06-rtc-v8",
        ):
            profile.update(
                revision="factory-arx-mechanics-v4",
                mechanics=deepcopy(timing["mechanics"]),
                randomization=True,
            )
    return profile


def plain(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def rotation_quaternion(vector):
    theta = float(np.linalg.norm(vector))
    if theta < 1e-14:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.r_[math.cos(theta / 2), vector * (math.sin(theta / 2) / theta)]


def multiply_quaternion(a, b):
    w = a[0] * b[0] - np.dot(a[1:], b[1:])
    xyz = a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])
    q = np.r_[w, xyz]
    return q / np.linalg.norm(q)


def nearest_equivalent_joints(target, measured, limits):
    q, measured, limits = (np.asarray(x, dtype=float) for x in (target, measured, limits))
    turn = 2 * math.pi
    lower = np.ceil((limits[:, 0] - q) / turn)
    upper = np.floor((limits[:, 1] - q) / turn)
    shift = np.clip(np.round((measured - q) / turn), lower, upper)
    lifted = q + shift * turn
    if (
        np.any(lower > upper)
        or not np.isfinite(lifted).all()
        or np.any(lifted < limits[:, 0])
        or np.any(lifted > limits[:, 1])
    ):
        raise ValueError("Native ARX IK has no equivalent endpoint inside its joint limits")
    return lifted


class Runtime:
    def __init__(self, env, spec):
        if env.num_envs != 1 or env.eval_batch:
            raise ValueError("ARX timing uses one environment per simulator worker")
        drive = getattr(env, "_evaluation_drive", None)
        expected_drive = (
            "factory-arx-physical-v3"
            if spec["revision"] == "arx-physical-measured-time-v6"
            else "factory-arx-fixed-v2"
        )
        if spec["revision"] in (
            "arx-mechanics-measured-time-v7",
            "arx-mechanics-fixed06-rtc-v8",
        ):
            expected_drive = "factory-arx-mechanics-v4"
        if drive is None or drive.profile["revision"] != expected_drive:
            raise ValueError("ARX timing must use the matching ARX drive profile")
        self.env, self.spec = env, spec
        self.start = int(env.take_action_cnt[0])
        self.model_action_budget = int(env.step_lim) - self.start
        self.period = float(env.dt) * int(env.obs_manager.collect_interval)
        self.frames = deque()
        self.last_capture = None
        self.selected_tick = 0
        self.state_selected_tick = 0
        self.hold_ticks = self.action_ticks = self.chunks = 0
        self.wait_requested_s = 0.0
        self.pending_upload_wall_s = 0.0
        self.wall_start = time.perf_counter()
        self.wait_scheduled_ticks = 0
        self.biases = {}
        self.last_command = None
        self.last_command_tick = 0
        self.command_reference = None
        seed = np.random.SeedSequence(
            [
                spec["seed"],
                int(env.eval_seed),
                int(env.env_seeds[0]),
                *env.task_name.encode("utf-8"),
            ]
        )
        state_seed, timing_seed, motor_seed, arrival_seed, bias_seed = seed.spawn(5)
        self.rng = np.random.default_rng(state_seed)
        self.timing_rng = np.random.default_rng(timing_seed)
        self.motor_rng = np.random.default_rng(motor_seed)
        self.arrival_rng = np.random.default_rng(arrival_seed)
        self.motor_noise = {}
        self.motor_offsets = {}
        self.motor_limits = {}
        self.servo_biases = {}
        bias_rng = np.random.default_rng(bias_seed)
        if spec["motor_jitter_std_deg"] or spec["servo_bias_std_deg"]:
            manager = env.robot_manager
            for side in ("left", "right"):
                robot = manager.get_robot_by_arm_name(side + "_arm")
                body = manager.robot_key[manager.robot_list.index(robot)]
                row = manager.articulation_index(body, 0)
                self.motor_limits[side + "_arm_joint_state"] = (
                    body.data.joint_pos_limits[row, list(robot.arm_joint_indices)]
                    .detach()
                    .cpu()
                    .numpy()
                )
                self.servo_biases[side + "_arm_joint_state"] = np.clip(
                    bias_rng.normal(
                        0.0,
                        math.radians(spec["servo_bias_std_deg"]),
                        len(robot.arm_joint_indices),
                    ),
                    -math.radians(spec["servo_bias_limit_deg"]),
                    math.radians(spec["servo_bias_limit_deg"]),
                )
        self.wait_observer = None
        self.path = Path(env.save_dir) / f"arx_timing_layout_{int(env.env_seeds[0])}.jsonl"
        self.log(
            "profile",
            profile=spec,
            native_control_period_s=self.period,
            budget_ticks=int(env.step_lim) - self.start,
            servo_bias_rad=self.servo_biases,
            wall_clock_paced=False,
        )

    @property
    def tick(self):
        return int(self.env.take_action_cnt[0]) - self.start

    def log(self, event, **fields):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(
                        event=event,
                        tick=self.tick,
                        simulation_elapsed_s=self.tick * self.period,
                        **fields,
                    ),
                    default=plain,
                    allow_nan=False,
                )
                + "\n"
            )

    def measured_packet(self, obs):
        obs = dict(obs)
        obs["state"] = deepcopy(obs["state"])
        s = self.spec
        if not any(
            s[k]
            for k in (
                "eef_bias_position_std_m",
                "eef_bias_rotation_std_deg",
                "eef_noise_position_std_m",
                "eef_noise_rotation_std_deg",
                "gripper_noise_std",
            )
        ):
            return obs
        for key, pose in obs["state"].items():
            if key.endswith("ee_joint_state") and s["gripper_noise_std"]:
                opening = np.asarray(pose, dtype=float)
                obs["state"][key] = np.clip(
                    opening + self.rng.normal(0.0, s["gripper_noise_std"], opening.shape),
                    0.0,
                    1.0,
                )
                continue
            if not key.endswith("ee_pose"):
                continue
            if key not in self.biases:
                self.biases[key] = (
                    self.rng.normal(0, s["eef_bias_position_std_m"], 3),
                    self.rng.normal(0, math.radians(s["eef_bias_rotation_std_deg"]), 3),
                )
            translation, rotation = self.biases[key]
            pose = np.asarray(pose, dtype=float).copy()
            pose[:3] += translation + self.rng.normal(0, s["eef_noise_position_std_m"], 3)
            noise_q = rotation_quaternion(
                self.rng.normal(0, math.radians(s["eef_noise_rotation_std_deg"]), 3)
            )
            pose[3:] = multiply_quaternion(
                noise_q, multiply_quaternion(rotation_quaternion(rotation), pose[3:])
            )
            obs["state"][key] = pose
        return obs

    def capture(self, *, terminal=False, deliver=True):
        if self.last_capture != self.tick:
            raw = self.env.get_obs_batch([0], last_frame=terminal)[0]
            packet = self.measured_packet(raw)
            if self.last_command is None:
                self.last_command = deepcopy(packet["state"])
                self.record_command()
            delay = self.spec["observation_delay_s"]
            jitter = self.spec["observation_jitter_std_s"]
            if jitter:
                delay = max(
                    0.0,
                    delay
                    + float(
                        np.clip(self.arrival_rng.normal(0.0, jitter), -3 * jitter, 3 * jitter)
                    ),
                )
            if self.spec["observation_delay_scope"] == "vision":
                delay = math.floor(delay / self.period + 0.5) * self.period
            self.frames.append((self.tick, packet, self.tick + delay / self.period))
            self.last_capture = self.tick
        newest = max(
            (i for i, (_, _, arrival) in enumerate(self.frames) if arrival <= self.tick + 1e-9),
            default=0,
        )
        for _ in range(newest):
            self.frames.popleft()
        self.selected_tick, obs, _ = self.frames[0]
        self.state_selected_tick = (
            self.frames[-1][0]
            if self.spec["observation_delay_scope"] == "vision"
            else self.selected_tick
        )
        if not deliver:
            return None
        obs = deepcopy(obs)
        if self.spec["observation_delay_scope"] == "vision":
            obs["state"] = deepcopy(self.frames[-1][1]["state"])
        obs.update(
            action_anchor_mode=self.spec.get("action_anchor_mode", "measured"),
            last_command=deepcopy(self.last_command),
            last_command_tick=self.last_command_tick,
            gripper_state_source=self.spec.get("gripper_state_source", "anchor"),
        )
        return obs

    def record_command(self):
        manager = self.env.robot_manager
        reference = manager.control_manager.prev_control[0]
        positions = {k: np.asarray(v["position"]).tolist() for k, v in reference.items()}
        if positions == self.command_reference:
            return
        state = {}
        for side in ("left", "right"):
            robot = manager.get_robot_by_arm_name(side + "_arm")
            q = positions[side + "_arm_joint_state"]
            base = manager.get_link_pose(robot, robot.base_link, [0], is_relative=True)[0]
            pose = manager.ik_solver[robot.robot_name].forward_native_pose(q, base)
            g = positions[side + "_ee_joint_state"][0]
            lo, hi = robot.gripper_scale
            opening = (g - lo) / (hi - lo)
            if robot.gripper_move["sign"] != 1:
                opening = 1 - opening
            state.update(
                {
                    side + "_arm_joint_state": q,
                    side + "_ee_pose": pose,
                    side + "_ee_joint_state": [float(np.clip(opening, 0.0, 1.0))],
                }
            )
        self.last_command, self.last_command_tick = state, self.tick
        self.command_reference = positions

    def motor_controls(self, controls):
        sigma = math.radians(self.spec["motor_jitter_std_deg"])
        if not sigma and not self.spec["servo_bias_std_deg"]:
            return controls
        from env.robot_manager.control_manager import MetaControl

        result = list(controls)
        if not isinstance(result[0], MetaControl):
            return controls
        reference = deepcopy(result[0].control_info_dict)
        rho = (
            math.exp(-float(self.env.dt) / self.spec["motor_jitter_correlation_s"])
            if sigma
            else 0.0
        )
        scale = sigma * math.sqrt(1 - rho * rho)
        for key, limits in self.motor_limits.items():
            if key not in reference:
                continue
            nominal = np.asarray(reference[key]["position"], dtype=float)
            previous = self.motor_noise.get(key, np.zeros_like(nominal))
            offset = (
                np.clip(
                    rho * previous + self.motor_rng.normal(0.0, scale, nominal.shape),
                    -3 * sigma,
                    3 * sigma,
                )
                if sigma
                else np.zeros_like(nominal)
            )
            self.motor_noise[key] = offset
            offset = offset + self.servo_biases[key]
            target = np.clip(nominal + offset, limits[:, 0], limits[:, 1])
            self.motor_offsets[key] = target - nominal
            reference[key]["position"] = target
        result[0] = MetaControl(reference)
        return result

    def hold(self, duration_s, reason):
        self.wait_requested_s += duration_s
        target = int(math.floor(self.wait_requested_s / self.period + 0.5))
        count = target - self.wait_scheduled_ticks
        self.wait_scheduled_ticks = target
        begin = self.tick
        for _ in range(count):
            if self.env.is_episode_end():
                break
            if self.spec["budget"] == "model_action_ticks":
                self.env.step_lim += 1
                capability = getattr(self.env, "_capability", None)
                if capability is not None and capability.custom:
                    capability.scorer.limit += 1
            self.env.hold_control()
            self.hold_ticks += 1
            if self.command_reference is not None:
                self.record_command()
            self.capture(terminal=self.env.is_episode_end(), deliver=False)
            if self.wait_observer is not None and not self.env.is_episode_end():
                self.wait_observer()
        self.log("wait", reason=reason, requested_s=duration_s, executed_ticks=self.tick - begin)

    def execute_committed_prefix(self, actions, delay_s):
        begin = self.tick
        env = Environment(self)
        for action in actions:
            if self.env.is_episode_end():
                break
            env.take_action(action)
        elapsed = (self.tick - begin) * self.period
        if not self.env.is_episode_end():
            self.hold(max(0.0, delay_s - elapsed), "rtc_queue_exhausted_or_transport")

    def summary(self):
        return dict(
            revision=self.spec["revision"],
            action_anchor_mode=self.spec.get("action_anchor_mode", "measured"),
            budget=self.spec["budget"],
            model_action_budget=self.model_action_budget,
            elapsed_budget_ticks=int(self.env.step_lim) - self.start,
            model_action_ticks=self.action_ticks,
            holding_ticks=self.hold_ticks,
            elapsed_control_ticks=self.tick,
            simulation_elapsed_s=self.tick * self.period,
            chunks=self.chunks,
            latency_mode=self.spec["latency_mode"],
            wall_elapsed_s=time.perf_counter() - self.wall_start,
            wall_clock_paced=False,
            timing_log=str(self.path),
        )

    def ik_endpoint(self, robot, target, env_idx):
        manager = self.env.robot_manager
        body = manager.robot_key[manager.robot_list.index(robot)]
        row = manager.articulation_index(body, env_idx)
        columns = list(robot.arm_joint_indices)
        measured = manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
        limits = body.data.joint_pos_limits[row, columns].detach().cpu().numpy()
        return nearest_equivalent_joints(target, measured, limits)

    def wrap(self, client):
        return Environment(self), Client(self, client)


class Environment:
    def __init__(self, runtime):
        self.runtime = runtime

    def __getattr__(self, key):
        return getattr(self.runtime.env, key)

    def get_obs(self):
        return self.runtime.capture()

    def take_action(self, action):
        rt = self.runtime
        if rt.env.is_episode_end():
            return
        rt.env.take_action(action)
        rt.action_ticks += 1
        rt.record_command()
        rt.capture(terminal=rt.env.is_episode_end(), deliver=False)


class Client:
    def __init__(self, runtime, client):
        self.runtime, self.client = runtime, client
        self.committed_prefix = []

    def __getattr__(self, key):
        return getattr(self.client, key)

    def observe_wait(self):
        rt = self.runtime
        obs = rt.capture()
        obs.update(
            layout_id=int(rt.env.env_seeds[0]),
            policy_elapsed_s=rt.selected_tick * rt.period,
            policy_control_period_s=rt.period,
        )
        self.client.call(func_name="update_obs", obs=obs)

    def call(self, *args, **kwargs):
        rt = self.runtime
        function = kwargs.get("func_name")
        if function == "update_obs":
            obs = kwargs["obs"]
            self.committed_prefix = deepcopy(obs.get("rtc_action_prefix") or [])
            if "policy_elapsed_s" in obs:
                obs = dict(obs, policy_elapsed_s=rt.selected_tick * rt.period)
                kwargs = dict(kwargs, obs=obs)
        start = time.perf_counter()
        result = self.client.call(*args, **kwargs)
        rpc_wall_s = time.perf_counter() - start
        if function == "update_obs" and rt.spec["latency_mode"] == "measured_rpc":
            rt.pending_upload_wall_s += rpc_wall_s
        if function == "get_action":
            rt.chunks += 1
            inference_s = max(
                0.0,
                rt.spec["inference_delay_s"]
                + rt.timing_rng.normal(0.0, rt.spec.get("inference_jitter_std_s", 0.0)),
            )
            if rt.spec["latency_mode"] == "measured_rpc":
                inference_s = rpc_wall_s + rt.pending_upload_wall_s
                rt.pending_upload_wall_s = 0.0
            upload_s = max(
                0.0,
                rt.spec["chunk_upload_delay_s"]
                + rt.timing_rng.normal(0.0, rt.spec.get("chunk_upload_jitter_std_s", 0.0)),
            )
            if self.committed_prefix:
                prefix, self.committed_prefix = self.committed_prefix, []
                rt.execute_committed_prefix(prefix, inference_s + upload_s)
            else:
                rt.hold(inference_s, "inference")
                rt.hold(upload_s, "chunk_upload")
            if rt.env.is_episode_end():
                return []
        return result
