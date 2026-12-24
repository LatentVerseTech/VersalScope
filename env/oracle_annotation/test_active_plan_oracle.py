from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from env.oracle_annotation.active_plan_oracle import ActivePlanOracleRecorder, json_safe
from env.reward_manager.reward_manager import RewardManager


class _Parser:
    def predicate(self, args):
        return 1.0 if args["label"] == "cube" else 0.0


class _Observer:
    def __init__(self):
        self.events = []

    def on_reward_predicate(self, **event):
        self.events.append(event)


def test_reward_observer_is_read_only() -> None:
    manager = RewardManager(1)
    manager.func_parser = _Parser()
    observer = _Observer()
    manager.add_trace_observer(observer)
    descriptor = ("predicate", {"label": "cube"})
    assert manager.call_func_parser(descriptor, 0) == 1.0
    assert observer.events[0]["predicate"] == "predicate"
    assert observer.events[0]["arguments"]["env_idx"] == 0
    manager.remove_trace_observer(observer)
    assert manager.call_func_parser(descriptor, 0) == 1.0
    assert len(observer.events) == 1


class _Layout:
    def __init__(self):
        self.x = 0.0

    def get_layout_records(self, env_idx, object_type):
        if object_type == "Rigid":
            return [{"inst_name": "cube_0", "label": "cube"}]
        return []

    def get_instance_pose(self, env_idx, inst_name):
        return np.asarray([self.x, 0.0, 0.1]), np.asarray([1.0, 0.0, 0.0, 0.0])


class _RobotManager:
    def __init__(self):
        self.robot_list = [
            SimpleNamespace(robot_name="test_robot", arm_name="right_arm", type="target")
        ]

    def get_real_endpose(self, robot, env_idx_list, is_relative=True):
        return {0: np.asarray([0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0])}

    def get_joint(self, robot, env_idx_list):
        return {0: np.asarray([0.1, 0.2])}

    def get_end_effector_real_val(self, robot, env_idx_list):
        return {0: np.asarray([0.04])}


class _Reward:
    def __init__(self):
        self.check_list = [[[("is_A_in_B", {"label_A": "cube", "label_B": "box"})]]]
        self.final_check_list = [[]]
        self.trigger_check_list = [[]]
        self.query_list = [[]]
        self.score_meta = [{"mode": None, "gradient": []}]
        self.score_completed_count = [0]
        self.score_achieved = [[]]
        self.observer = None

    def add_trace_observer(self, observer):
        self.observer = observer

    def get_score(self):
        return [0.0]


def test_oracle_recorder_writes_state_transition_and_reward_events(tmp_path) -> None:
    layout = _Layout()
    reward = _Reward()
    env = SimpleNamespace(
        reward_manager=reward,
        scene_manager=SimpleNamespace(layout_manager=layout),
        robot_manager=_RobotManager(),
        end_flag=[False],
        success=[True],
        take_action_cnt=[0],
        current_env_seed_map={0: 42},
        run_id="run",
        task_name="place_cube",
        policy_name="policy",
    )
    path = tmp_path / "oracle.jsonl"
    recorder = ActivePlanOracleRecorder(env, path)
    recorder.reset([0])
    assert reward.observer is recorder

    reward.observer.on_reward_predicate(
        env_idx=0,
        predicate="is_A_in_B",
        arguments={"label_A": "cube", "label_B": "box"},
        value=1.0,
    )
    layout.x = 0.01
    env.take_action_cnt[0] = 1
    recorder.capture(
        event="action_complete",
        env_idx_list=[0],
        submitted_actions={0: {"right_arm": np.asarray([0.1, 0.2])}},
    )

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["event"] == "reset"
    transition = records[1]["transition_from_previous"]
    assert transition["see_record_index"] == 0
    assert transition["after_record_index"] == 1
    assert transition["satisfied_reward_predicates"][0]["predicate"] == "is_A_in_B"
    assert transition["object_motion"][0]["distance_m"] == 0.01
    assert records[1]["privacy_contract"].startswith("simulator-private")


def test_json_safe_names_callables() -> None:
    assert json_safe({"selector": test_json_safe_names_callables})["selector"].endswith(
        "test_json_safe_names_callables"
    )
