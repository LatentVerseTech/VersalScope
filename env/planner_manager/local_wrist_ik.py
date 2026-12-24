"""Continuous small-step wrist IK; execution still requires the full collision gate."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class LocalWristIK:
    """Stay near measured arm joints instead of selecting another elbow branch.

    Only URDF geometry and robot state enter this solver. It does not plan
    collision avoidance: RobotManager validates the simultaneous 27-DoF
    interpolations, including the requested hand poses, before execution.
    """

    def __init__(self, model, wrist_link: str, max_joint_step: float = 0.25,
                 joint_limit_margin: float = 0.05):
        self.model = model
        self.joint_names = model.joint_names[:7]
        self.chain = model._chain_from_base(wrist_link)
        self.lower, self.upper = np.asarray([model.limits[j] for j in self.joint_names]).T
        self.max_joint_step = float(max_joint_step)
        self.joint_limit_margin = float(joint_limit_margin)
        if not np.isfinite(self.max_joint_step) or self.max_joint_step <= 0:
            raise ValueError("max_joint_step must be finite and positive")
        if (not np.isfinite(self.joint_limit_margin) or self.joint_limit_margin < 1e-6
                or np.any(2 * self.joint_limit_margin >= self.upper - self.lower)):
            raise ValueError("joint_limit_margin must leave a nonempty operating range")

    def forward(self, q):
        values = dict(zip(self.joint_names, q, strict=True))
        transform = self.model.root_transform.copy()
        for joint in self.chain:
            transform = transform @ self.model._joint_transform(joint, values.get(joint.name, 0.0))
        return transform

    def solve(self, current, target_xyz_wxyz):
        current = np.asarray(current, dtype=np.float64).reshape(-1)
        target = np.asarray(target_xyz_wxyz, dtype=np.float64).reshape(-1)
        fail = {"status": "Fail", "joint_names": self.joint_names}
        if current.shape != (7,) or target.shape != (7,) or not (
            np.isfinite(current).all() and np.isfinite(target).all()
        ) or np.linalg.norm(target[3:]) < 1e-8:
            return {**fail, "reason": "Invalid local IK input"}
        goal_rotation = Rotation.from_quat(np.r_[target[4:], target[3]]).as_matrix()
        # Recovery from a limit is a separate, explicitly checked operation.
        # A successful local solve must not hide an unsafe starting posture.
        current_margin = float(np.min(np.minimum(current - self.lower, self.upper - current)))
        if current_margin < self.joint_limit_margin:
            return {**fail, "reason": "Current arm state lacks operating joint-limit margin",
                    "minimum_joint_margin_rad": current_margin}
        lower = np.maximum(self.lower + self.joint_limit_margin, current - self.max_joint_step)
        upper = np.minimum(self.upper - self.joint_limit_margin, current + self.max_joint_step)
        if np.any(lower >= upper):
            return {**fail, "reason": "Current arm state is outside local IK bounds"}

        def residual(q):
            pose = self.forward(q)
            return np.r_[10.0 * (pose[:3, 3] - target[:3]),
                         Rotation.from_matrix(goal_rotation @ pose[:3, :3].T).as_rotvec(),
                         0.002 * (q - current)]

        result = least_squares(residual, np.clip(current, lower, upper),
                               bounds=(lower, upper), max_nfev=80,
                               ftol=1e-9, xtol=1e-9, gtol=1e-9)
        error = residual(result.x)
        position_error = float(np.linalg.norm(error[:3]) / 10.0)
        orientation_error = float(np.linalg.norm(error[3:6]))
        if position_error > 0.001 or orientation_error > 0.02:
            return {**fail, "reason": "Target requires a smaller EEF step or another arm posture",
                    "position_error_m": position_error, "orientation_error_rad": orientation_error}
        return {"status": "Success", "joint_names": self.joint_names,
                "joint_value": result.x, "position_error_m": position_error,
                "orientation_error_rad": orientation_error,
                "minimum_joint_margin_rad": float(np.min(np.minimum(
                    result.x - self.lower, self.upper - result.x)))}
