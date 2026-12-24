"""Run-local arm drives, applied after preparation without changing targets.

Applied once after native task preparation. No state/pose edits, expert
feedback or added policy inputs. The optional v4 servo models motor dynamics.
"""

import json
from pathlib import Path

NATIVE_GRAVITY = "native-arm-gravity-v1"
REFERENCE_GRAVITY = "reference-arm-gravity-v2"
ARM_GRAVITY_REVISIONS = (NATIVE_GRAVITY, REFERENCE_GRAVITY)
PHYSICAL_REVISIONS = (
    "factory-arx-physical-v3",
    "factory-arx-mechanics-v4",
    *ARM_GRAVITY_REVISIONS,
)
GRAVITY_ROBOTS = {
    "dual_franka_robotiq": {"franka_robotiq"},
    "dual_tianji_marvin": {"tianji_marvin_left", "tianji_marvin_right"},
}


def load(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value["revision"] in ARM_GRAVITY_REVISIONS:
        if (
            set(value["robots"]) != GRAVITY_ROBOTS.get(value.get("env_cfg_type"))
            or value.get("damping_ratio") is not None
        ):
            raise ValueError(
                "Arm gravity profile must match the robot and use explicit damping gains"
            )
        if value["revision"] == NATIVE_GRAVITY and any(value["robots"].values()):
            raise ValueError(
                "Native gravity profiles retain the configured arm gains and limits"
            )
        if value["revision"] == REFERENCE_GRAVITY and any(
            not joints for joints in value["robots"].values()
        ):
            raise ValueError("Reference gravity profiles require named arm-joint gains")
    elif (
        value["revision"]
        not in ("factory-arx-fixed-v1", "factory-arx-fixed-v2", *PHYSICAL_REVISIONS)
        or set(value["robots"]) != {"x5"}
    ):
        raise ValueError("Expected the frozen ARX factory controller condition")
    if (
        value["revision"] in PHYSICAL_REVISIONS
        and not 0 <= value["gravity_compensation_fraction"] <= 1
    ):
        raise ValueError("Gravity compensation fraction must be between zero and one")
    return value


def native_gravity_profile(env_cfg_type):
    return dict(
        revision=NATIVE_GRAVITY,
        env_cfg_type=env_cfg_type,
        robots={name: {} for name in sorted(GRAVITY_ROBOTS[env_cfg_type])},
        damping_ratio=None,
        gravity_compensation_fraction=1.0,
        randomization=False,
        controller="backward_euler_PD_plus_gravity_with_total_motor_torque_limit",
    )


def reference_gravity_profile(env_cfg_type):
    """Research-backed gains; keep v1 profiles and robot defaults unchanged."""
    profile = native_gravity_profile(env_cfg_type)
    profile.update(
        revision=REFERENCE_GRAVITY,
        gain_units=dict(
            kp="Nm/rad", kd="Nm*s/rad", effort_limit="Nm", velocity_limit="rad/s"
        ),
    )
    if env_cfg_type == "dual_franka_robotiq":
        kp = [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]
        kd = [50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0]
        profile["robots"]["franka_robotiq"] = {
            f"panda_joint{i + 1}": dict(
                kp=k,
                kd=d,
                effort_limit=87.0 if i < 4 else 12.0,
                velocity_limit=2.175 if i < 4 else 2.61,
            )
            for i, (k, d) in enumerate(zip(kp, kd))
        }
        profile.update(
            source="https://github.com/frankarobotics/franka_ros/blob/develop/franka_example_controllers/config/franka_example_controllers.yaml",
            basis="joint_impedance_example_controller k_gains and d_gains; native Panda torque/velocity limits",
            scope="Gain reference only; not a replica of the complete Franka hardware controller.",
        )
    else:
        import xml.etree.ElementTree as ET
        from versalscope.tianji_description import description

        for side, arm in description()["arms"].items():
            joints = {
                j.get("name"): j.find("limit").attrib
                for j in ET.parse(arm["urdf"]).getroot().findall("joint")
                if j.get("name") in arm["arm_joints"]
            }
            values = {}
            for i, name in enumerate(arm["arm_joints"]):
                effort, speed = (
                    float(joints[name][key]) for key in ("effort", "velocity")
                )
                values[name] = dict(
                    kp=400.0 if i < 4 else 120.0,
                    kd=1.5 * (1.0 + 0.3) * effort / speed,
                    effort_limit=effort,
                    velocity_limit=speed,
                )
            profile["robots"]["tianji_marvin_" + side] = values
        profile.update(
            source="https://github.com/fuzzy-hh/tianji_armSDK/blob/main/README.md",
            basis="PD mode: KD=1.5*(1+user_D)*torque_limit/velocity_limit, consistently in radians",
            user_damping=0.3,
            scope="SDK-inspired simulation candidate using local M6S-Lite limits; not hardware identification.",
        )
    return profile


def implicit_pd_torque(q, dq, target, velocity, mass, gravity, values, dt, fraction):
    """Backward-Euler PD prediction avoids explicit-PD instability at high KD."""
    import torch

    kp, kd = values["kp"], values["kd"]
    ff = fraction * gravity
    pd = kp * (target - q - dt * dq) + kd * (velocity - dq)
    system = mass + torch.diag_embed(dt * kd + dt * dt * kp)
    acceleration = torch.linalg.solve(system, (pd + ff - gravity).unsqueeze(-1)).squeeze(
        -1
    )
    torque = pd - (dt * kd + dt * dt * kp) * acceleration + ff
    return torch.clamp(torque, -values["effort_limit_sim"], values["effort_limit_sim"])


class FixedDrive:
    def __init__(self, env, profile):
        self.env, self.profile = env, profile
        self.baselines = []
        self.receipts = {}
        self.torque_drives = []
        self.gravity_baselines = []
        self.servos = {}
        self.mechanics = None
        if profile["revision"] == "factory-arx-mechanics-v4":
            from versalscope.arx_mechanics import Mechanics

            self.mechanics = Mechanics(env, profile["mechanics"])

    @staticmethod
    def write(body, rows, actuator, values):
        from isaaclab.actuators import ImplicitActuator

        actuator.stiffness[rows] = values["kp"]
        actuator.damping[rows] = values["kd"]
        if isinstance(actuator, ImplicitActuator):
            body.write_joint_stiffness_to_sim(
                values["kp"], joint_ids=actuator.joint_indices, env_ids=rows
            )
            body.write_joint_damping_to_sim(
                values["kd"], joint_ids=actuator.joint_indices, env_ids=rows
            )
        for key in ("effort_limit", "velocity_limit"):
            getattr(actuator, key)[rows] = values[key]
            getattr(actuator, key + "_sim")[rows] = values[key + "_sim"]
            getattr(body, "write_joint_" + key + "_to_sim")(
                values[key + "_sim"], joint_ids=actuator.joint_indices, env_ids=rows
            )

    def restore(self):
        if getattr(self.env.sim, "_evaluation_drive", None) is self:
            self.env.sim._evaluation_drive = None
        if self.mechanics is not None:
            self.mechanics.restore()
        self.servos.clear()
        for body, indices, flags, effort in self.gravity_baselines:
            body.root_physx_view.set_disable_gravities(flags, indices)
            body.set_joint_effort_target(effort[indices.long()], env_ids=indices.long())
        self.gravity_baselines.clear()
        self.torque_drives.clear()
        for body, rows, actuator, values in self.baselines:
            self.write(body, rows, actuator, values)
        self.baselines.clear()

    def before_physics(self):
        """Robot-only servo: PD + imperfect gravity compensation, total torque clipped."""
        import torch

        for body, rows, ids, values in self.torque_drives:
            q = body.data.joint_pos[rows][:, ids]
            dq = body.data.joint_vel[rows][:, ids]
            target = body.data.joint_pos_target[rows][:, ids]
            velocity = body.data.joint_vel_target[rows][:, ids]
            gravity = body.root_physx_view.get_gravity_compensation_forces()[rows][
                :, ids
            ]
            servo = self.servos.get(id(values))
            if servo is not None:
                torque = servo.step(
                    q,
                    dq,
                    target,
                    velocity,
                    gravity,
                    values,
                    self.profile["gravity_compensation_fraction"],
                )
            elif self.profile["revision"] in ARM_GRAVITY_REVISIONS:
                offset = 0 if body.is_fixed_base else 6
                columns = torch.as_tensor(ids, device=body.device) + offset
                matrix = body.root_physx_view.get_generalized_mass_matrices()[rows]
                mass = matrix[:, columns][:, :, columns]
                mass = mass + torch.diag_embed(body.data.joint_armature[rows][:, ids])
                torque = implicit_pd_torque(
                    q,
                    dq,
                    target,
                    velocity,
                    mass,
                    gravity,
                    values,
                    self.env.sim.physics_dt,
                    self.profile["gravity_compensation_fraction"],
                )
            else:
                torque = (
                    values["kp"] * (target - q)
                    + values["kd"] * (velocity - dq)
                    + self.profile["gravity_compensation_fraction"] * gravity
                )
                torque = torch.clamp(
                    torque, -values["effort_limit_sim"], values["effort_limit_sim"]
                )
            body.set_joint_effort_target(torque, joint_ids=ids, env_ids=rows)

    def apply(self, env_indices):
        import torch

        rm = self.env.robot_manager
        for env_idx in env_indices:
            receipt = dict(
                revision=self.profile["revision"],
                application="once_after_preparation",
                damping_ratio=self.profile["damping_ratio"],
                drives={},
            )
            seen = set()
            for side in ("left", "right"):
                robot = rm.get_robot_by_arm_name(side + "_arm")
                if robot.robot_name not in self.profile["robots"]:
                    raise ValueError(
                        f"Controller profile does not support {robot.robot_name}"
                    )
                body = rm.robot_key[rm.robot_list.index(robot)]
                slot = rm.articulation_index(body, env_idx)
                if (id(body), slot) in seen:
                    continue
                seen.add((id(body), slot))
                rows = torch.tensor([slot], device=body.device, dtype=torch.long)
                native = self.profile["revision"] in ARM_GRAVITY_REVISIONS
                joints = (
                    {body.joint_names[int(i)]: {} for i in robot.arm_joint_indices}
                    if self.profile["revision"] == NATIVE_GRAVITY
                    else self.profile["robots"][robot.robot_name]
                )
                drive_begin = len(self.torque_drives)
                for name, actuator in body.actuators.items():
                    ids = (
                        list(range(body.num_joints))[actuator.joint_indices]
                        if isinstance(actuator.joint_indices, slice)
                        else list(map(int, actuator.joint_indices))
                    )
                    matched = [
                        i
                        for i, joint_id in enumerate(ids)
                        if body.joint_names[joint_id] in joints
                    ]
                    if not matched and not (
                        self.mechanics is not None and name == "gripper"
                    ):
                        continue
                    baseline = dict(
                        kp=actuator.stiffness[rows].clone(),
                        kd=actuator.damping[rows].clone(),
                        effort_limit=actuator.effort_limit[rows].clone(),
                        velocity_limit=actuator.velocity_limit[rows].clone(),
                        effort_limit_sim=body.data.joint_effort_limits[rows][
                            :, ids
                        ].clone(),
                        velocity_limit_sim=body.data.joint_vel_limits[rows][
                            :, ids
                        ].clone(),
                    )
                    self.baselines.append((body, rows, actuator, baseline))
                    values = {k: v.clone() for k, v in baseline.items()}
                    if not matched:
                        grip = self.mechanics.gripper(values, env_idx, side)
                        self.write(body, rows, actuator, values)
                        receipt["drives"][side + "/" + name] = dict(
                            joints=[body.joint_names[i] for i in ids],
                            mechanics=grip,
                            actual={k: v.cpu().tolist() for k, v in values.items()},
                            previous={k: v.cpu().tolist() for k, v in baseline.items()},
                        )
                        continue
                    for col in matched:
                        for key, value in joints[body.joint_names[ids[col]]].items():
                            values[key][:, col] = value
                            if key in ("effort_limit", "velocity_limit"):
                                values[key + "_sim"][:, col] = value
                    matrix = body.root_physx_view.get_generalized_mass_matrices()
                    columns = torch.as_tensor(ids, device=body.device)
                    offset = 0 if body.is_fixed_base else 6
                    inertia = matrix[rows].diagonal(dim1=-2, dim2=-1)[
                        :, columns + offset
                    ]
                    inertia = inertia + body.data.joint_armature[rows][:, ids]
                    if not native:
                        fitted = (
                            2
                            * self.profile["damping_ratio"]
                            * torch.sqrt(values["kp"] * inertia)
                        )
                        values["kd"][:, matched] = torch.maximum(
                            values["kd"][:, matched], fitted[:, matched]
                        )

                    joint_ids = [ids[col] for col in matched]
                    q = body.data.joint_pos[rows][:, joint_ids]
                    target = body.data.joint_pos_target[rows][:, joint_ids].clone()
                    desired = target.clone()
                    if self.profile["revision"] == "factory-arx-fixed-v1":
                        dv = (
                            body.data.joint_vel_target[rows][:, joint_ids]
                            - body.data.joint_vel[rows][:, joint_ids]
                        )
                        ff = body.data.joint_effort_target[rows][:, joint_ids]
                        limit = torch.minimum(
                            torch.minimum(
                                baseline["effort_limit"][:, matched],
                                baseline["effort_limit_sim"][:, matched],
                            ),
                            torch.minimum(
                                values["effort_limit"][:, matched],
                                values["effort_limit_sim"][:, matched],
                            ),
                        )
                        effort = torch.clamp(
                            baseline["kp"][:, matched] * (target - q)
                            + baseline["kd"][:, matched] * dv
                            + ff,
                            -limit,
                            limit,
                        )
                        desired = (
                            q
                            + (effort - ff - values["kd"][:, matched] * dv)
                            / values["kp"][:, matched]
                        )
                        limits = body.data.soft_joint_pos_limits[rows][:, joint_ids]
                        desired = torch.clamp(desired, limits[..., 0], limits[..., 1])
                    servo, mechanical_receipt = None, None
                    if self.mechanics is not None:
                        if len(matched) != len(ids):
                            raise ValueError(
                                "Mechanics requires a separate six-joint ARX arm actuator"
                            )
                        servo, mechanical_receipt = self.mechanics.arm(
                            body, rows, ids, values, env_idx, side
                        )
                    self.write(body, rows, actuator, values)
                    if self.profile["revision"] in PHYSICAL_REVISIONS:
                        physical = {k: v.clone() for k, v in values.items()}
                        physical["kp"][:, matched] = 0
                        physical["kd"][:, matched] = 0
                        self.write(body, rows, actuator, physical)
                        stored = {k: v[:, matched].clone() for k, v in values.items()}
                        self.torque_drives.append((body, rows, joint_ids, stored))
                        if servo is not None:
                            self.servos[id(stored)] = servo
                    key = side + "_arm_joint_state"
                    previous = rm.control_manager.prev_control[env_idx]
                    if self.profile["revision"] == "factory-arx-fixed-v1":
                        body.set_joint_position_target(
                            desired, joint_ids=joint_ids, env_ids=rows
                        )
                        if key in previous:
                            updated = list(previous[key]["position"])
                            for joint_id, value in zip(
                                joint_ids, desired[0].detach().cpu().tolist()
                            ):
                                updated[
                                    list(robot.arm_joint_indices).index(joint_id)
                                ] = value
                            previous[key]["position"] = updated
                    plain = lambda value: value.detach().cpu().tolist()
                    receipt["drives"][side + "/" + name] = dict(
                        joints=[body.joint_names[i] for i in ids],
                        actual={k: plain(v) for k, v in values.items()},
                        previous={k: plain(v) for k, v in baseline.items()},
                        reference_inertia=plain(inertia),
                        handoff_target_before=plain(target),
                        handoff_target_after=plain(desired),
                    )
                    if mechanical_receipt is not None:
                        receipt["drives"][side + "/" + name]["mechanics"] = (
                            mechanical_receipt
                        )
                if native:
                    pieces = self.torque_drives[drive_begin:]
                    if not pieces:
                        raise ValueError(
                            f"No native arm drives matched {robot.robot_name}"
                        )
                    ids = [i for _, _, part, _ in pieces for i in part]
                    values = {
                        k: torch.cat([p[3][k] for p in pieces], dim=-1)
                        for k in pieces[0][3]
                    }
                    self.torque_drives[drive_begin:] = [(body, rows, ids, values)]
                if self.profile["revision"] in PHYSICAL_REVISIONS:
                    view = body.root_physx_view
                    flags = view.get_disable_gravities().clone()
                    indices = torch.tensor(
                        [slot], dtype=torch.int32, device=flags.device
                    )
                    self.gravity_baselines.append(
                        (
                            body,
                            indices,
                            flags,
                            body.data.joint_effort_target.clone(),
                        )
                    )
                    enabled = flags.clone()
                    enabled[indices.long()] = 0
                    view.set_disable_gravities(enabled, indices)
                    receipt.update(
                        robot_gravity_enabled=True,
                        gravity_compensation_fraction=self.profile[
                            "gravity_compensation_fraction"
                        ],
                        arm_controller=(
                            self.profile["controller"]
                            if native
                            else "explicit_PD_plus_gravity_with_total_motor_torque_limit"
                        ),
                        mass_inertia_friction_collision="native_asset_values",
                    )
                    if self.mechanics is not None:
                        receipt["mass_inertia_friction_collision"] = (
                            "native_mass_inertia_materials_contacts; joint_friction_augmented_per_drive_receipt"
                        )
            if not receipt["drives"]:
                raise ValueError("No arm actuators matched the requested controller")
            self.receipts[env_idx] = receipt
            path = (
                Path(self.env.save_dir)
                / f"controller_drive_layout_{int(self.env.env_seeds[env_idx])}.json"
            )
            path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if self.torque_drives:
            self.env.sim._evaluation_drive = self
