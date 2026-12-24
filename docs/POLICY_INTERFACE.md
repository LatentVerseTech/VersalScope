# Policy Interface & WebSocket Protocol

VersalScope decouples the Isaac Sim evaluation client from your model runtime via WebSocket RPC (`XPolicyLab/client_server/ws`). Your policy can run in a completely separate Conda environment, Docker container, or remote GPU host.

## Option A: Subclass `VersalScopePolicy` (Recommended)

Implement `reset()`, `update_obs(obs)`, and `get_action()`:

```python
import numpy as np
from versalscope import VersalScopePolicy
from versalscope.policy import serve_policy


class MyVLAPolicy(VersalScopePolicy):
    def __init__(self):
        self.obs = None

    def reset(self) -> None:
        self.obs = None

    def update_obs(self, obs: dict) -> None:
        self.obs = obs
        # RGB images are already decoded as uint8 (H, W, 3) in RGB channel order:
        # head_rgb = obs["vision"]["cam_head"]["color"]
        # left_rgb = obs["vision"]["cam_left_wrist"]["color"]
        # right_rgb = obs["vision"]["cam_right_wrist"]["color"]
        # instruction = obs.get("instruction", "")

    def get_action(self) -> list[dict[str, np.ndarray]]:
        # Return a chunk of actions (standard protocol: 16 steps at 25 Hz)
        state = self.obs["state"]
        step = {
            "left_ee_pose": np.asarray(state["left_ee_pose"], dtype=np.float32),
            "left_ee_joint_state": np.asarray(state["left_ee_joint_state"], dtype=np.float32),
            "right_ee_pose": np.asarray(state["right_ee_pose"], dtype=np.float32),
            "right_ee_joint_state": np.asarray(state["right_ee_joint_state"], dtype=np.float32),
        }
        return [step for _ in range(16)]


if __name__ == "__main__":
    serve_policy(MyVLAPolicy(), host="127.0.0.1", port=8765)
```

Then run VersalScope against it:
```bash
python -m versalscope eval \
  --policy-url ws://127.0.0.1:8765 \
  --output ./runs/my_vla
```

## Observation Schema

Each `update_obs(obs)` dictionary contains:

| Field | Shape / Type | Description |
|---|---|---|
| `obs["instruction"]` | `str` | Concise natural-language subtask instruction (UTF-8). |
| `obs["vision"][cam]["color"]` | `uint8 (H, W, 3)` | Decoded **RGB** image (`cam_head`, `cam_left_wrist`, `cam_right_wrist`). Do **not** swap BGR→RGB. |
| `obs["vision"][cam]["intrinsic_matrix"]` | `float (3, 3)` | Pinhole camera intrinsics matrix $K$. |
| `obs["vision"][cam]["extrinsic_matrix"]` | `float (4, 4)` | Camera-to-world (env-relative) extrinsic transform. |
| `obs["state"]["left_ee_pose"]` / `right_ee_pose` | `float (7,)` | Measured end-effector pose `[x, y, z, qw, qx, qy, qz]` in environment coordinates. |
| `obs["state"]["left_ee_joint_state"]` / `right_ee_joint_state` | `float (1,)` | Normalized gripper opening in `[0.0, 1.0]` (`0` closed, `1` open). |
| `obs["state"]["left_arm_joint_state"]` / `right_arm_joint_state` | `float (D,)` | Joint angles in radians (`D=6` for ARX X5, `D=7` for Franka and Tianji). |

## Action Chunk Schema

`get_action()` returns `list[dict]`, where each dict specifies one 25 Hz control step:

- **End-effector mode (`action_type: ee`, default for cross-embodiment evaluation)**:
  - `left_ee_pose`: `(7,)` `[x, y, z, qw, qx, qy, qz]`
  - `left_ee_joint_state`: `(1,)` normalized opening in `[0.0, 1.0]`
  - `right_ee_pose`: `(7,)` `[x, y, z, qw, qx, qy, qz]`
  - `right_ee_joint_state`: `(1,)` normalized opening in `[0.0, 1.0]`
- **Joint mode (`action_type: joint`)**:
  - `left_arm_joint_state`, `right_arm_joint_state`, `left_ee_joint_state`, `right_ee_joint_state`.

## Standard Evaluation Protocol

- **Control frequency**: 25 Hz.
- **Action chunk execution**: `E16` (up to 16 steps executed per policy call; shorter chunks are also supported).
- **Embodiment conventions**:
  - **ARX X5 (`arx`, `arx_x5_codex`)**: 6-DoF dual arms + parallel grippers (all 360 subtasks × 3 = 1,080 trials).
  - **Dual Franka Robotiq 2F-85 (`franka`, `dual_franka_robotiq`)**: 7-DoF Panda arms + Robotiq 2F-85 grippers with `franka-robotiq-drive-v2` overlay (120 shared subtasks × 3 = 360 trials).
  - **Dual Tianji Marvin (`tianji`, `dual_tianji_marvin`)**: 7-DoF M6S-Lite arms + Marvin parallel grippers with `tianji-tcp-marker-v1` collider overlay (120 shared subtasks × 3 = 360 trials).
