"""Robot-only acknowledgement of a manual command after the physics step loop.

Policy acceptance and actuator target application are separate events. Neither
acknowledgement asserts target convergence or successful cloth contact.
"""
import json
import os
from pathlib import Path

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def prepare_receipt(action, control_info, rejection, bridge=None):
    """Return an acknowledgement only for an exactly matching bridge action."""
    bridge = bridge or os.environ.get("ROBODOJO_CODEX_BRIDGE_DIR")
    if not bridge:
        return None
    bridge = Path(bridge)
    source = bridge / "latest_executed_action.json"
    if not source.exists():
        return None
    audit = json.loads(source.read_text())
    if "index" not in audit or set(action) != set(audit.get("action", {})):
        return None
    if any(not np.array_equal(np.asarray(value), np.asarray(audit["action"][key]))
           for key, value in action.items()):
        return None
    # Only robot joint targets cross this diagnostic boundary.
    targets = {key: np.asarray(value["position"], dtype=float).tolist()
               for key, value in control_info.items()
               if key in {f"{side}_{part}_joint_state"
                          for side in ("left", "right") for part in ("arm", "ee")}}
    payload = {"index": audit["index"], "stage": "physics_step_loop_completed",
               "backend_rejected": rejection is not None, "reason": rejection or "",
               "applied_joint_targets": targets,
               "notice": "Applied actuator targets; not proof of convergence or grasp."}
    return bridge / f"applied_{int(audit['index']):04d}.json", payload


def finish_receipt(prepared):
    if prepared is not None:
        atomic_json(*prepared)
