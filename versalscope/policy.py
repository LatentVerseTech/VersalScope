"""Model-agnostic policy interface for VersalScope evaluation.

Any policy (VLA, diffusion policy, motion planner, or remote agent) can be
evaluated on VersalScope by subclassing `VersalScopePolicy` and serving it
with `serve_policy(...)`, or by implementing the XPolicyLab WebSocket protocol
documented in `docs/POLICY_INTERFACE.md`.
"""

from __future__ import annotations

import abc
import asyncio
from typing import Any

import numpy as np


class VersalScopePolicy(abc.ABC):
    """Minimal synchronous policy interface used by VersalScope."""

    def reset(self) -> None:
        """Reset episode-local state (KV cache, history, action buffers)."""

    @abc.abstractmethod
    def update_obs(self, obs: dict[str, Any]) -> None:
        """Receive the latest decoded observation dictionary from the simulator.

        Key fields in `obs`:
          - `obs["instruction"]`: str — natural language subtask instruction.
          - `obs["vision"][cam_name]["color"]`: np.ndarray (H, W, 3) uint8 RGB.
          - `obs["vision"][cam_name]["intrinsic_matrix"]`: (3, 3) float array.
          - `obs["vision"][cam_name]["extrinsic_matrix"]`: (4, 4) float array.
          - `obs["state"]["left_ee_pose"]`, `obs["state"]["right_ee_pose"]`: (7,) [x,y,z,qw,qx,qy,qz].
          - `obs["state"]["left_ee_joint_state"]`, `obs["state"]["right_ee_joint_state"]`: (1,) opening in [0, 1].
          - `obs["state"]["left_arm_joint_state"]`, `obs["state"]["right_arm_joint_state"]`: joint angles.
        """

    @abc.abstractmethod
    def get_action(self) -> list[dict[str, np.ndarray]]:
        """Return an action chunk (typically 16 steps for VersalScope E16 protocol).

        Each element is a dict containing either EEF targets:
          `{"left_ee_pose": (7,), "left_ee_joint_state": (1,),
            "right_ee_pose": (7,), "right_ee_joint_state": (1,)}`
        or joint targets:
          `{"left_arm_joint_state": (D,), "left_ee_joint_state": (1,),
            "right_arm_joint_state": (D,), "right_ee_joint_state": (1,)}`
        """

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if obs_list:
            self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        count = len(env_idx_list) if env_idx_list is not None else 1
        return [self.get_action() for _ in range(count)]

    def prepare_case(self, case_meta: dict[str, Any] | None = None) -> None:
        """Optional hook called before an evaluation case starts."""

    def on_trial_end(self, result: dict[str, Any] | None = None) -> None:
        """Optional hook called after an episode terminates."""


class HoldCurrentPolicy(VersalScopePolicy):
    """Reference no-op policy that holds the robot's current measured EEF pose."""

    def __init__(self, chunk_size: int = 16, action_type: str = "ee"):
        self.chunk_size = int(chunk_size)
        self.action_type = action_type
        self._last_obs: dict[str, Any] | None = None

    def reset(self) -> None:
        self._last_obs = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._last_obs = obs

    def _state_or(self, key: str, fallback: list[float]) -> np.ndarray:
        if isinstance(self._last_obs, dict):
            state = self._last_obs.get("state") or {}
            if key in state:
                return np.asarray(state[key], dtype=np.float32).reshape(-1).copy()
        return np.asarray(fallback, dtype=np.float32)

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if self.action_type == "joint":
            step = {
                "left_arm_joint_state": self._state_or("left_arm_joint_state", [0.0] * 6),
                "left_ee_joint_state": self._state_or("left_ee_joint_state", [1.0]),
                "right_arm_joint_state": self._state_or("right_arm_joint_state", [0.0] * 6),
                "right_ee_joint_state": self._state_or("right_ee_joint_state", [1.0]),
            }
        else:
            identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            step = {
                "left_ee_pose": self._state_or("left_ee_pose", identity),
                "left_ee_joint_state": self._state_or("left_ee_joint_state", [1.0]),
                "right_ee_pose": self._state_or("right_ee_pose", identity),
                "right_ee_joint_state": self._state_or("right_ee_joint_state", [1.0]),
            }
        return [{k: v.copy() for k, v in step.items()} for _ in range(self.chunk_size)]


class ZeroPolicy(HoldCurrentPolicy):
    """Reference policy that emits zero/identity actions for wiring checks."""

    def get_action(self) -> list[dict[str, np.ndarray]]:
        identity = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        zero_ee = np.zeros(1, dtype=np.float32)
        step = {
            "left_ee_pose": identity,
            "left_ee_joint_state": zero_ee,
            "right_ee_pose": identity,
            "right_ee_joint_state": zero_ee,
        }
        return [{k: v.copy() for k, v in step.items()} for _ in range(self.chunk_size)]


def serve_policy(
    policy: VersalScopePolicy,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    ws_ping_interval_s: float = 20.0,
    ws_ping_timeout_s: float = 20.0,
) -> None:
    """Serve any `VersalScopePolicy` over the standard WebSocket protocol."""
    from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig

    config = PolicyServerConfig(
        host=host,
        port=int(port),
        ws_ping_interval_s=ws_ping_interval_s,
        ws_ping_timeout_s=ws_ping_timeout_s,
    )
    server = PolicyServer(policy, config)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
