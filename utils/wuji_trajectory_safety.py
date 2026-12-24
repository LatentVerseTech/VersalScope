"""Independent 27-DoF collision gate for bimanual Franka + WUJI actions.

cuRobo optimizes only the seven Panda joints and represents the twenty WUJI
joints as a locked hand pose.  This module closes the resulting safety gap:
after IK, it replays the *actual* simultaneous arm/hand interpolation using
URDF forward kinematics and the fitted collision spheres.  It rejects table,
self, cross-arm, joint-limit, and non-finite violations before Isaac receives
the command.

The gate deliberately has no Isaac dependency.  That makes the same check
usable in offline no-cloth trajectory audits and in the live EvalEnv action
path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import transforms3d as t3d
import yaml


ARM_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))


def _vector(text: str | None, default: str) -> np.ndarray:
    return np.fromstring(text if text is not None else default, sep=" ", dtype=np.float64)


def _pose_matrix(pose_xyz_wxyz) -> np.ndarray:
    pose = np.asarray(pose_xyz_wxyz, dtype=np.float64).reshape(7)
    result = np.eye(4, dtype=np.float64)
    result[:3, 3] = pose[:3]
    result[:3, :3] = t3d.quaternions.quat2mat(pose[3:])
    return result


@dataclass(frozen=True)
class _Joint:
    name: str
    parent: str
    child: str
    kind: str
    xyz: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass(frozen=True)
class TrajectorySafetyResult:
    safe: bool
    reason: str
    sample_index: int
    sample_alpha: float
    clearance_m: float
    first_link: str = ""
    second_link: str = ""

    def as_dict(self) -> dict:
        return {
            "safe": bool(self.safe),
            "reason": self.reason,
            "sample_index": int(self.sample_index),
            "sample_alpha": float(self.sample_alpha),
            "clearance_m": float(self.clearance_m),
            "first_link": self.first_link,
            "second_link": self.second_link,
        }


class FrankaWUJISphereModel:
    """URDF FK plus a phase-independent local collision-sphere model."""

    def __init__(
        self,
        urdf_path: Path | str,
        collision_yml_path: Path | str,
        side: str,
        root_pose_xyz_wxyz,
        arm_joint_names=None,
    ):
        if side not in {"left", "right"}:
            raise ValueError("side must be left or right")
        self.side = side
        self.prefix = side[0]
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        self.collision_yml_path = Path(collision_yml_path).expanduser().resolve()
        self.root_transform = _pose_matrix(root_pose_xyz_wxyz)

        root = ET.parse(self.urdf_path).getroot()
        self.by_child: dict[str, _Joint] = {}
        movable_names: list[str] = []
        self.limits: dict[str, tuple[float, float]] = {}
        for node in root.findall("joint"):
            origin = node.find("origin")
            axis = node.find("axis")
            limit = node.find("limit")
            kind = node.attrib["type"]
            lower = -math.inf
            upper = math.inf
            if kind in {"revolute", "prismatic"} and limit is not None:
                lower = float(limit.attrib.get("lower", "-inf"))
                upper = float(limit.attrib.get("upper", "inf"))
            joint = _Joint(
                name=node.attrib["name"],
                parent=node.find("parent").attrib["link"],
                child=node.find("child").attrib["link"],
                kind=kind,
                xyz=_vector(None if origin is None else origin.get("xyz"), "0 0 0"),
                rotation=t3d.euler.euler2mat(
                    *_vector(None if origin is None else origin.get("rpy"), "0 0 0"),
                    axes="sxyz",
                ),
                axis=_vector(None if axis is None else axis.get("xyz"), "0 0 0"),
                lower=lower,
                upper=upper,
            )
            self.by_child[joint.child] = joint
            if kind in {"revolute", "continuous", "prismatic"}:
                movable_names.append(joint.name)
                self.limits[joint.name] = (lower, upper)

        self.hand_joint_names = [
            name for name in movable_names if name.startswith(f"{self.prefix}_")
        ]
        if len(self.hand_joint_names) != 20:
            raise ValueError(
                f"Expected 20 {side} WUJI joints in {self.urdf_path}, "
                f"got {len(self.hand_joint_names)}"
            )
        arm_names = tuple(ARM_JOINTS if arm_joint_names is None else arm_joint_names)
        if len(arm_names) != 7 or len(set(arm_names)) != 7:
            raise ValueError("The WUJI gate requires seven distinct arm joints")
        missing_arm = sorted(set(arm_names) - set(movable_names))
        if missing_arm:
            raise ValueError(f"Missing arm joints in {self.urdf_path}: {missing_arm}")
        self.joint_names = [*arm_names, *self.hand_joint_names]

        with self.collision_yml_path.open() as stream:
            config = yaml.safe_load(stream)
        kin = config["robot_cfg"]["kinematics"]
        raw_spheres = kin["collision_spheres"]
        collision_links = list(kin["collision_link_names"])
        if set(collision_links) != set(raw_spheres):
            missing = sorted(set(collision_links) - set(raw_spheres))
            extra = sorted(set(raw_spheres) - set(collision_links))
            raise ValueError(f"Collision sphere/link mismatch: missing={missing}, extra={extra}")

        links: list[str] = []
        centers: list[list[float]] = []
        radii: list[float] = []
        effective_radii: list[float] = []
        buffers = kin.get("self_collision_buffer", {})
        for link in collision_links:
            if link != "base_link" and link not in self.by_child:
                raise ValueError(f"Collision link {link} is absent from {self.urdf_path}")
            for sphere in raw_spheres[link]:
                links.append(link)
                centers.append(sphere["center"])
                radius = float(sphere["radius"])
                radii.append(radius)
                effective_radii.append(max(0.0, radius + float(buffers.get(link, 0.0))))
        self.sphere_links = np.asarray(links, dtype=object)
        self.local_centers = np.asarray(centers, dtype=np.float64)
        self.radii = np.asarray(radii, dtype=np.float64)
        self.self_radii = np.asarray(effective_radii, dtype=np.float64)

        ignore: set[frozenset[str]] = set()
        for first, seconds in kin.get("self_collision_ignore", {}).items():
            for second in seconds:
                ignore.add(frozenset((first, second)))
        self.ignore_pairs = ignore
        self._chains = {link: self._chain_from_base(link) for link in set(links)}
        self._self_first, self._self_second = self._build_self_pairs()

    @staticmethod
    def _joint_transform(joint: _Joint, position: float) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = joint.rotation
        result[:3, 3] = joint.xyz
        if joint.kind in {"revolute", "continuous"}:
            axis_norm = float(np.linalg.norm(joint.axis))
            if axis_norm > 0.0:
                motion = np.eye(4, dtype=np.float64)
                motion[:3, :3] = t3d.axangles.axangle2mat(
                    joint.axis / axis_norm, position * axis_norm
                )
                result = result @ motion
        elif joint.kind == "prismatic":
            motion = np.eye(4, dtype=np.float64)
            motion[:3, 3] = joint.axis * position
            result = result @ motion
        return result

    def _chain_from_base(self, link: str) -> list[_Joint]:
        if link == "base_link":
            return []
        chain: list[_Joint] = []
        cursor = link
        while cursor != "base_link":
            if cursor not in self.by_child:
                raise ValueError(f"{link} is not descended from base_link")
            joint = self.by_child[cursor]
            chain.append(joint)
            cursor = joint.parent
        chain.reverse()
        return chain

    def _build_self_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        first: list[int] = []
        second: list[int] = []
        for i in range(len(self.sphere_links)):
            first_link = str(self.sphere_links[i])
            for j in range(i + 1, len(self.sphere_links)):
                second_link = str(self.sphere_links[j])
                if first_link == second_link:
                    continue
                if frozenset((first_link, second_link)) in self.ignore_pairs:
                    continue
                first.append(i)
                second.append(j)
        return np.asarray(first, dtype=np.int32), np.asarray(second, dtype=np.int32)

    def check_joint_limits(self, joint_position, tolerance: float = 1.0e-6) -> tuple[bool, str, float]:
        values = np.asarray(joint_position, dtype=np.float64).reshape(-1)
        if values.shape != (27,) or not np.isfinite(values).all():
            return False, "non_finite_or_wrong_dimension", -math.inf
        minimum_margin = math.inf
        minimum_name = ""
        for name, value in zip(self.joint_names, values, strict=True):
            lower, upper = self.limits[name]
            margin = min(value - lower, upper - value)
            if margin < minimum_margin:
                minimum_margin = margin
                minimum_name = name
        return minimum_margin >= -tolerance, minimum_name, float(minimum_margin)

    def world_spheres(self, joint_position) -> np.ndarray:
        values = np.asarray(joint_position, dtype=np.float64).reshape(27)
        q = dict(zip(self.joint_names, values, strict=True))
        link_transforms: dict[str, np.ndarray] = {}
        for link, chain in self._chains.items():
            transform = self.root_transform.copy()
            for joint in chain:
                transform = transform @ self._joint_transform(joint, q.get(joint.name, 0.0))
            link_transforms[link] = transform

        result = np.empty((len(self.local_centers), 3), dtype=np.float64)
        for link in set(self.sphere_links.tolist()):
            indices = np.flatnonzero(self.sphere_links == link)
            transform = link_transforms[str(link)]
            result[indices] = (
                self.local_centers[indices] @ transform[:3, :3].T
                + transform[:3, 3]
            )
        return result

    def minimum_self_clearance(self, centers: np.ndarray) -> tuple[float, str, str]:
        delta = centers[self._self_first] - centers[self._self_second]
        distances = np.linalg.norm(delta, axis=1)
        clearance = (
            distances
            - self.self_radii[self._self_first]
            - self.self_radii[self._self_second]
        )
        index = int(np.argmin(clearance))
        first = int(self._self_first[index])
        second = int(self._self_second[index])
        return (
            float(clearance[index]),
            str(self.sphere_links[first]),
            str(self.sphere_links[second]),
        )


class BimanualFrankaWUJISafetyGate:
    """Replay and reject unsafe simultaneous bimanual joint interpolation."""

    def __init__(
        self,
        models: dict[str, FrankaWUJISphereModel],
        *,
        # RoboDojo's tabletop is 50 mm thick, centred at z=.740 m.  The old
        # .715 centre put the collision gate's top at .740, 25 mm below the
        # actual z=.765 surface and admitted real hand/table penetrations.
        table_center=(0.0, -0.05, 0.740),
        table_dims=(1.4, 1.1, 0.05),
        clearance_tolerance_m: float = 5.0e-4,
    ):
        if set(models) != {"left", "right"}:
            raise ValueError(f"Expected left/right models, got {sorted(models)}")
        self.models = models
        self.table_center = np.asarray(table_center, dtype=np.float64).reshape(3)
        self.table_half = 0.5 * np.asarray(table_dims, dtype=np.float64).reshape(3)
        self.clearance_tolerance_m = float(clearance_tolerance_m)

    def _table_clearance(
        self, model: FrankaWUJISphereModel, centers: np.ndarray
    ) -> tuple[float, str]:
        # Signed distance from each centre to an axis-aligned box, then minus
        # its full scene-collision radius.  Negative means sphere/box overlap.
        q = np.abs(centers - self.table_center) - self.table_half
        signed_distance = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(
            np.max(q, axis=1), 0.0
        )
        clearance = signed_distance - model.radii
        index = int(np.argmin(clearance))
        return float(clearance[index]), str(model.sphere_links[index])

    @staticmethod
    def _cross_clearance(
        left_model: FrankaWUJISphereModel,
        left_centers: np.ndarray,
        right_model: FrankaWUJISphereModel,
        right_centers: np.ndarray,
    ) -> tuple[float, str, str]:
        # Chunking bounds peak temporary memory while preserving an exact
        # all-sphere comparison (433 x 433 in the current fitted model).
        best = math.inf
        best_left = ""
        best_right = ""
        chunk = 96
        for begin in range(0, len(left_centers), chunk):
            end = min(begin + chunk, len(left_centers))
            delta = left_centers[begin:end, None, :] - right_centers[None, :, :]
            distances = np.linalg.norm(delta, axis=2)
            clearance = (
                distances
                - left_model.radii[begin:end, None]
                - right_model.radii[None, :]
            )
            flat = int(np.argmin(clearance))
            local_i, right_i = np.unravel_index(flat, clearance.shape)
            value = float(clearance[local_i, right_i])
            if value < best:
                left_i = begin + int(local_i)
                best = value
                best_left = str(left_model.sphere_links[left_i])
                best_right = str(right_model.sphere_links[int(right_i)])
        return best, best_left, best_right

    @staticmethod
    def _sample_count(start: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> int:
        arm_delta = max(
            float(np.max(np.abs(target[side][:7] - start[side][:7])))
            for side in ("left", "right")
        )
        hand_delta = max(
            float(np.max(np.abs(target[side][7:] - start[side][7:])))
            for side in ("left", "right")
        )
        # At most 0.025 rad per audited arm sample and 0.02 rad per hand
        # sample, with a 17-sample floor even for a tiny action.
        intervals = max(16, math.ceil(arm_delta / 0.025), math.ceil(hand_delta / 0.02))
        return intervals + 1

    def validate(
        self,
        start: dict[str, np.ndarray],
        target: dict[str, np.ndarray],
    ) -> TrajectorySafetyResult:
        for side in ("left", "right"):
            for label, values in (("start", start[side]), ("target", target[side])):
                ok, joint, margin = self.models[side].check_joint_limits(values)
                if not ok:
                    return TrajectorySafetyResult(
                        False,
                        f"{side}_{label}_joint_limit",
                        0,
                        0.0,
                        margin,
                        joint,
                    )

        sample_count = self._sample_count(start, target)
        tolerance = self.clearance_tolerance_m
        best_clearance = math.inf
        best_reason = "clear"
        best_sample = 0
        best_alpha = 0.0
        best_first = ""
        best_second = ""
        for sample_index, alpha in enumerate(np.linspace(0.0, 1.0, sample_count)):
            centers: dict[str, np.ndarray] = {}
            for side in ("left", "right"):
                q = (1.0 - alpha) * start[side] + alpha * target[side]
                centers[side] = self.models[side].world_spheres(q)
                clearance, first, second = self.models[side].minimum_self_clearance(
                    centers[side]
                )
                if clearance < best_clearance:
                    best_clearance = clearance
                    best_reason = f"{side}_self_clearance"
                    best_sample = sample_index
                    best_alpha = float(alpha)
                    best_first = first
                    best_second = second
                if clearance < -tolerance:
                    return TrajectorySafetyResult(
                        False,
                        f"{side}_self_collision",
                        sample_index,
                        float(alpha),
                        clearance,
                        first,
                        second,
                    )
                clearance, link = self._table_clearance(self.models[side], centers[side])
                if clearance < best_clearance:
                    best_clearance = clearance
                    best_reason = f"{side}_table_clearance"
                    best_sample = sample_index
                    best_alpha = float(alpha)
                    best_first = link
                    best_second = "table"
                if clearance < -tolerance:
                    return TrajectorySafetyResult(
                        False,
                        f"{side}_table_collision",
                        sample_index,
                        float(alpha),
                        clearance,
                        link,
                        "table",
                    )

            clearance, first, second = self._cross_clearance(
                self.models["left"],
                centers["left"],
                self.models["right"],
                centers["right"],
            )
            if clearance < best_clearance:
                best_clearance = clearance
                best_reason = "cross_arm_clearance"
                best_sample = sample_index
                best_alpha = float(alpha)
                best_first = first
                best_second = second
            if clearance < -tolerance:
                return TrajectorySafetyResult(
                    False,
                    "cross_arm_collision",
                    sample_index,
                    float(alpha),
                    clearance,
                    first,
                    second,
                )

        return TrajectorySafetyResult(
            True,
            best_reason,
            best_sample,
            best_alpha,
            best_clearance,
            best_first,
            best_second,
        )
