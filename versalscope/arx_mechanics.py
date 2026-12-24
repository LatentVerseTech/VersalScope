"""Mild, explicit assumptions about ordinary ARX drive imperfections.

These are not identified hardware parameters. Native rigid-body/contact
physics remains authoritative. No task/object state is read by this servo.
"""

from collections import deque
import math

import numpy as np


class JointServo:
    def __init__(self, initial_target, initial_velocity, dt, parameters):
        self.dt = float(dt)
        self.p = parameters
        self.delay_ticks = int(math.ceil(parameters["command_delay_s"] / dt))
        self.queue = deque(
            [
                (initial_target.clone(), initial_velocity.clone())
                for _ in range(self.delay_ticks + 1)
            ],
            maxlen=self.delay_ticks + 1,
        )
        self.transmitted_target = initial_target.clone()
        self.torque = None

    def step(self, q, dq, target, velocity, gravity, values, compensation):
        import torch

        self.queue.append((target.clone(), velocity.clone()))
        desired, desired_velocity = self.queue[0]
        half = math.radians(self.p["reversal_lost_motion_deg"]) / 2
        self.transmitted_target = torch.clamp(
            self.transmitted_target, desired - half, desired + half
        )
        resolution = math.radians(self.p["encoder_resolution_deg"])
        feedback = torch.round(q / resolution) * resolution if resolution else q
        limit = values["effort_limit_sim"]
        requested = (
            values["kp"] * (self.transmitted_target - feedback)
            + values["kd"] * (desired_velocity - dq)
            + compensation * gravity
        )
        requested = torch.clamp(requested, -limit, limit)
        if self.torque is None:
            self.torque = torch.clamp(compensation * gravity, -limit, limit)
        tau = self.p["torque_time_constant_s"]
        alpha = -math.expm1(-self.dt / tau) if tau else 1.0
        change = alpha * (requested - self.torque)
        rise = self.p["full_torque_rise_s"]
        if rise:
            maximum = limit * self.dt / rise
            change = torch.clamp(change, -maximum, maximum)
        self.torque = torch.clamp(self.torque + change, -limit, limit)
        return self.torque


class Mechanics:
    """Per-episode fixed parameters; common task/layout gives common hardware."""

    def __init__(self, env, spec):
        self.env, self.spec = env, spec
        self.saved_friction = []

    def rng(self, env_idx, side):
        seed = np.random.SeedSequence(
            [
                self.spec["seed"],
                int(self.env.eval_seed),
                int(self.env.env_seeds[env_idx]),
                0 if side == "left" else 1,
                *self.env.task_name.encode("utf-8"),
            ]
        )
        return np.random.default_rng(seed)

    def arm(self, body, rows, ids, values, env_idx, side):
        import torch

        p, rng = self.spec, self.rng(env_idx, side)
        gain = rng.uniform(*p["gain_scale_range"], len(ids))
        strength = rng.uniform(*p["motor_strength_range"], len(ids))
        tensor = lambda a: torch.as_tensor(
            a, device=body.device, dtype=values["kp"].dtype
        )[None]
        values["kp"] *= tensor(gain)
        values["kd"] *= tensor(np.sqrt(gain))
        values["effort_limit"] *= tensor(strength)
        values["effort_limit_sim"] *= tensor(strength)
        view = body.root_physx_view
        original = view.get_dof_friction_properties().clone()
        indices = rows.to(device=original.device, dtype=torch.int32)
        self.saved_friction.append((body, indices, original))
        updated = original.clone()
        variation = rng.uniform(*p["friction_scale_range"], len(ids))
        added = (
            np.stack(
                [
                    p["static_friction_nm"],
                    p["dynamic_friction_nm"],
                    p["viscous_friction_nms_per_rad"],
                ],
                axis=-1,
            )
            * variation[:, None]
        )
        increment = torch.as_tensor(added, dtype=updated.dtype, device=updated.device)
        for row in indices.tolist():
            updated[row, ids] += increment
        view.set_dof_friction_properties(updated, indices)
        servo = JointServo(
            body.data.joint_pos_target[rows][:, ids],
            body.data.joint_vel_target[rows][:, ids],
            self.env.sim.physics_dt,
            p,
        )
        receipt = dict(
            gain_scale=gain.tolist(),
            motor_strength_scale=strength.tolist(),
            added_joint_friction=added.tolist(),
            effective_joint_friction=updated[indices.long()][:, ids].cpu().tolist(),
            friction_columns=["static_Nm", "dynamic_Nm", "viscous_Nm_s_per_rad"],
            command_delay_ticks=servo.delay_ticks,
            servo_dt_s=servo.dt,
            command_delay_s=servo.delay_ticks * servo.dt,
            reversal_lost_motion_deg=p["reversal_lost_motion_deg"],
            encoder_resolution_deg=p["encoder_resolution_deg"],
            torque_time_constant_s=p["torque_time_constant_s"],
            full_torque_rise_s=p["full_torque_rise_s"],
        )
        return servo, receipt

    def gripper(self, values, env_idx, side):
        scale = float(
            self.rng(env_idx, side).uniform(*self.spec["gripper_strength_range"])
        )
        values["kp"] *= scale
        values["kd"] *= math.sqrt(scale)
        values["effort_limit"] *= scale
        values["effort_limit_sim"] *= scale
        for key in ("velocity_limit", "velocity_limit_sim"):
            values[key].clamp_(max=self.spec["gripper_finger_speed_m_s"])
        return dict(
            strength_scale=scale,
            finger_speed_limit_m_s=self.spec["gripper_finger_speed_m_s"],
            contact_friction="native_material",
            slip="native_contact_not_scripted",
        )

    def restore(self):
        for body, indices, friction in reversed(self.saved_friction):
            body.root_physx_view.set_dof_friction_properties(friction, indices)
        self.saved_friction.clear()
