import os

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_batch_size, get_action_dim


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        # Store the configuration
        self.model_cfg = model_cfg
        self.action_type = model_cfg["action_type"]
        self.env_cfg_type = model_cfg["env_cfg_type"]

        self.action_dim = get_action_dim(self.env_cfg_type) # get the total dim of the action

        # Get robot action dimension metadata
        # Example:
        # {
        #     "arm_dim": [7] or [7, 7],
        #     "ee_dim": [1] or [1, 1]
        # }
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        # The stock demo policy intentionally emits a zero/identity target,
        # which is useful as an API smoke test but drives a newly composed
        # WUJI arm away from its calibrated home pose.  A hold-current mode is
        # opt-in for rendering/asset validation and simply replays the latest
        # simulator state.
        self.hold_current = os.environ.get("ROBODOJO_DEMO_HOLD_CURRENT", "0") == "1"
        self._last_obs = None

        # The number of arm and EE entries must match, e.g. both are 2 for dual-arm robots
        assert len(self.robot_action_dim_info["arm_dim"]) == len(self.robot_action_dim_info["ee_dim"]), \
            "Arm and EE action dimensions must match"

        print(f"[Model] Model successfully initialized with action type: {self.action_type}")

    def update_obs(self, obs):
        # Update a single observation here if needed
        print("[Model] Received observation")
        self._last_obs = obs

    def update_obs_batch(self, obs_list):
        # Update a batch of observations here if needed
        print(f"[Model] Received observation batch of size: {len(obs_list)}")
        self._last_obs = obs_list[0] if obs_list else None

    def _state_value(self, key, fallback):
        """Return a copy of a simulator state field for hold-current mode."""
        if isinstance(self._last_obs, dict):
            state = self._last_obs.get("state", {})
            if key in state:
                return np.asarray(state[key], dtype=np.float32).reshape(-1).copy()
            action = self._last_obs.get("action", {})
            if key in action:
                return np.asarray(action[key], dtype=np.float32).reshape(-1).copy()
        return np.asarray(fallback, dtype=np.float32).reshape(-1).copy()

    def get_action(self):
        # Select action keys from the arm count and action type
        num_arms = len(self.robot_action_dim_info["arm_dim"])

        if num_arms == 1:  # single arm
            arm_keys = ["arm_joint_state"] if self.action_type == "joint" else ["ee_pose"]
            ee_keys = ["ee_joint_state"]

        elif num_arms == 2:  # dual arm
            arm_keys = ["left_arm_joint_state", "right_arm_joint_state"] if self.action_type == "joint" else ["left_ee_pose", "right_ee_pose"]
            ee_keys = ["left_ee_joint_state", "right_ee_joint_state"]

        else:
            raise NotImplementedError(f"Unsupported number of arms: {num_arms}")

        steps = 2  # current exampleonlygenerate 2 action, by
        action_list = []

        for _ in range(steps):
            action_dict = {}

            for i, (arm_key, ee_key) in enumerate(zip(arm_keys, ee_keys)):
                # Arm action
                # joint mode: dimensions are determined by arm_dim
                # ee mode: defaults to a 7-D pose [x, y, z, qw, qx, qy, qz]
                if self.action_type == "joint":
                    fallback = np.zeros(self.robot_action_dim_info["arm_dim"][i], dtype=np.float32)
                    action_dict[arm_key] = (
                        self._state_value(arm_key, fallback)
                        if self.hold_current
                        else fallback
                    )
                else:
                    fallback = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    action_dict[arm_key] = (
                        self._state_value(arm_key, fallback)
                        if self.hold_current
                        else fallback
                    )

                # Gripper / end-effector joint action
                fallback_ee = np.zeros(self.robot_action_dim_info["ee_dim"][i], dtype=np.float32)
                action_dict[ee_key] = (
                    self._state_value(ee_key, fallback_ee)
                    if self.hold_current
                    else fallback_ee
                )

            action_list.append(action_dict)

        print("[Model] Generated action")
        return action_list

    def get_action_batch(self, env_idx_list=None):
        # Batch size follows the running environment index list; fall back to the env_cfg default batch_size when omitted
        batch_size = len(env_idx_list) if env_idx_list is not None else self.batch_size
        action_batch = [self.get_action() for _ in range(batch_size)]

        print(f"[Model] Generated action batch of size: {batch_size}")
        return action_batch

    def reset(self):
        # Reset model state here if it has internal state, such as an RNN hidden state
        print("[Model] Model successfully reset")
        self._last_obs = None
