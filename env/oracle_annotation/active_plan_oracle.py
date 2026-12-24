"""Record simulator-grounded state and reward events for Active Plan labels.

The recorder is intentionally a one-way sink.  Its output is never added to an
observation and therefore cannot leak privileged simulator state to a policy.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "robodojo.active_plan_oracle.v1"
OBJECT_TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")


def json_safe(value: Any, *, _depth: int = 0) -> Any:
    """Convert tensors, arrays and callable predicate arguments without mutation."""

    if _depth > 10:
        return "<maximum depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item, _depth=_depth + 1) for item in value]
    if callable(value):
        return getattr(value, "__qualname__", getattr(value, "__name__", str(value)))
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
        cpu = getattr(value, "cpu", None)
        if callable(cpu):
            value = cpu()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return json_safe(tolist(), _depth=_depth + 1)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item(), _depth=_depth + 1)
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


class ActivePlanOracleRecorder:
    """Append one simulator-private JSON record per active environment and step."""

    def __init__(self, env: Any, output_path: str | Path, movement_threshold_m: float = 0.002):
        self.env = env
        self.output_path = Path(output_path).expanduser().resolve()
        self.movement_threshold_m = float(movement_threshold_m)
        self._predicate_events: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self._previous_state: dict[int, dict[str, Any]] = {}
        self._record_index: dict[int, int] = defaultdict(int)
        self._warned = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        reward_manager = getattr(env, "reward_manager", None)
        if reward_manager is not None and hasattr(reward_manager, "add_trace_observer"):
            reward_manager.add_trace_observer(self)

    def on_reward_predicate(
        self,
        *,
        env_idx: int,
        predicate: str,
        arguments: dict[str, Any],
        value: Any,
    ) -> None:
        numeric_value = json_safe(value)
        try:
            satisfied = bool(value is not None and float(value) >= 1.0)
        except (TypeError, ValueError):
            satisfied = False
        self._predicate_events[int(env_idx)].append(
            {
                "predicate": str(predicate),
                "arguments": json_safe(arguments),
                "value": numeric_value,
                "satisfied": satisfied,
            }
        )

    def reset(self, env_idx_list: Iterable[int]) -> None:
        env_indices = [int(value) for value in env_idx_list]
        for env_idx in env_indices:
            self._predicate_events.pop(env_idx, None)
            self._previous_state.pop(env_idx, None)
            self._record_index[env_idx] = 0
        self.capture(event="reset", env_idx_list=env_indices)

    def capture(
        self,
        *,
        event: str,
        env_idx_list: Iterable[int],
        submitted_actions: dict[int, Any] | None = None,
    ) -> None:
        for env_idx in (int(value) for value in env_idx_list):
            try:
                state = self._capture_state(env_idx)
                previous = self._previous_state.get(env_idx)
                predicates = self._predicate_events.pop(env_idx, [])
                record_index = self._record_index[env_idx]
                action = None if submitted_actions is None else submitted_actions.get(env_idx)
                transition = {
                    "see_record_index": None if previous is None else record_index - 1,
                    "do_action_command": json_safe(action),
                    "after_record_index": record_index,
                    "object_motion": self._object_motion(previous, state),
                    "evaluated_reward_predicates": predicates,
                    "satisfied_reward_predicates": [
                        item for item in predicates if item.get("satisfied")
                    ],
                }
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "run_id": str(getattr(self.env, "run_id", "")),
                    "task_name": str(getattr(self.env, "task_name", type(self.env).__name__)),
                    "policy_name": str(getattr(self.env, "policy_name", "")),
                    "event": str(event),
                    "env_idx": env_idx,
                    "layout_id": self._layout_id(env_idx),
                    "record_index": record_index,
                    "action_step": self._action_step(env_idx),
                    "state": state,
                    "transition_from_previous": transition,
                    "privacy_contract": (
                        "simulator-private supervision only; never returned by get_obs or sent to policy"
                    ),
                }
                self._append(payload)
                self._previous_state[env_idx] = state
                self._record_index[env_idx] += 1
            except Exception as exc:
                if not self._warned:
                    print(f"[ActivePlanOracleRecorder] disabled record after failure: {exc}")
                    self._warned = True

    def _capture_state(self, env_idx: int) -> dict[str, Any]:
        return {
            "objects": self._capture_objects(env_idx),
            "robots": self._capture_robots(env_idx),
            "reward_progress": self._capture_reward_progress(env_idx),
            "episode_end": bool(self.env.end_flag[env_idx]),
            "episode_success": bool(self.env.end_flag[env_idx] and self.env.success[env_idx]),
        }

    def _capture_objects(self, env_idx: int) -> list[dict[str, Any]]:
        layout = self.env.scene_manager.layout_manager
        objects = []
        for object_type in OBJECT_TYPES:
            records = layout.get_layout_records(env_idx, object_type)
            for source in records:
                inst_name = source.get("inst_name")
                if not inst_name:
                    continue
                try:
                    pose = layout.get_instance_pose(env_idx=env_idx, inst_name=inst_name)
                    position, quaternion = pose if pose is not None else (None, None)
                except Exception:
                    position, quaternion = None, None
                item = {
                    "label": source.get("label"),
                    "instance": inst_name,
                    "object_type": object_type,
                    "position_m": json_safe(position),
                    "quaternion_wxyz": json_safe(quaternion),
                }
                if object_type == "Articulation":
                    scene_object = layout.get_scene_object(env_idx=env_idx, inst_name=inst_name)
                    if scene_object is not None and hasattr(scene_object, "get_all_joints_info"):
                        item["joints"] = json_safe(scene_object.get_all_joints_info())
                objects.append(item)
        return objects

    def _capture_robots(self, env_idx: int) -> list[dict[str, Any]]:
        manager = self.env.robot_manager
        robots = []
        for robot in manager.robot_list:
            try:
                eef_pose = manager.get_real_endpose(
                    robot, env_idx_list=[env_idx], is_relative=True
                )[env_idx]
            except Exception:
                eef_pose = None
            try:
                arm_joints = manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
            except Exception:
                arm_joints = None
            item = {
                "robot": getattr(robot, "robot_name", ""),
                "arm": getattr(robot, "arm_name", ""),
                "role": getattr(robot, "type", ""),
                "eef_pose_relative_to_env": json_safe(eef_pose),
                "arm_joints": json_safe(arm_joints),
            }
            if hasattr(manager, "get_end_effector_real_val"):
                try:
                    end_effector_joints = manager.get_end_effector_real_val(
                        robot, env_idx_list=[env_idx]
                    )[env_idx]
                except Exception:
                    end_effector_joints = None
                item["end_effector_joints"] = json_safe(end_effector_joints)
            robots.append(item)
        return robots

    def _capture_reward_progress(self, env_idx: int) -> dict[str, Any]:
        manager = self.env.reward_manager
        return {
            "pending_check_groups": json_safe(manager.check_list[env_idx]),
            "pending_final_check_groups": json_safe(manager.final_check_list[env_idx]),
            "pending_trigger_checks": json_safe(manager.trigger_check_list[env_idx]),
            "query_progress": json_safe(manager.query_list[env_idx]),
            "score_mode": json_safe(manager.score_meta[env_idx]),
            "score_completed_count": int(manager.score_completed_count[env_idx]),
            "score_achieved": json_safe(manager.score_achieved[env_idx]),
            "current_score": float(manager.get_score()[env_idx]),
        }

    def _object_motion(
        self, previous: dict[str, Any] | None, current: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if previous is None:
            return []
        old_objects = {item["instance"]: item for item in previous.get("objects", [])}
        events = []
        for item in current.get("objects", []):
            old = old_objects.get(item["instance"])
            if old is None:
                continue
            before = old.get("position_m")
            after = item.get("position_m")
            if not isinstance(before, list) or not isinstance(after, list) or len(before) < 3 or len(after) < 3:
                continue
            delta = [float(after[index]) - float(before[index]) for index in range(3)]
            distance = math.sqrt(sum(value * value for value in delta))
            if distance >= self.movement_threshold_m:
                events.append(
                    {
                        "label": item.get("label"),
                        "instance": item["instance"],
                        "translation_m": delta,
                        "distance_m": distance,
                    }
                )
        return events

    def _layout_id(self, env_idx: int) -> int | None:
        mapping = getattr(self.env, "current_env_seed_map", {})
        value = mapping.get(env_idx)
        return None if value is None else int(value)

    def _action_step(self, env_idx: int) -> int:
        counts = getattr(self.env, "take_action_cnt", [])
        return int(counts[env_idx]) if env_idx < len(counts) else 0

    def _append(self, payload: dict[str, Any]) -> None:
        with self.output_path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                stream.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
