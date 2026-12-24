from collections.abc import Iterable, Mapping
from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any, Dict, List

from env.global_configs import ASSETS_PATH, BENCHMARK
from utils.load_file import *


def _selected_layout_ids(raw: str, available: List[int]) -> List[int]:
    """Resolve an explicit, ordered layout shard from an environment value.

    The simulator remains one environment per process while several processes
    can cover disjoint layouts and share a dynamically batched policy server.
    """
    requested: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"descending layout range is not allowed: {item}")
            requested.extend(range(start, end + 1))
        else:
            requested.append(int(item))
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError("ROBODOJO_LAYOUT_IDS did not contain any layout ids")
    unavailable = sorted(set(requested) - set(available))
    if unavailable:
        raise ValueError(
            f"ROBODOJO_LAYOUT_IDS contains unavailable layout ids {unavailable}; "
            f"available range is 0..{max(available) if available else -1}"
        )
    return requested


class SeedManager:
    def __init__(self, config: Mapping[str, Any]):
        self.config: Mapping[str, Any] = config
        self.num_envs: int = int(self.config["num_envs"])

        # config fields used for directory layout
        self.task_name: str = str(self.config["task_name"])
        self.config_name: str = str(self.config["config_name"])

        self.st_idx: int
        self.ed_idx: int
        self.type: str

        self._current_batch_seeds: List[int] | None = None
        self.synthesis_scenes = None
        proposals = self.config.get('synthesis_scenes')
        if proposals is not None:
            self.set_synthesis_scenes(proposals)

    def set_synthesis_scenes(self, proposals):
        """Bind each environment's source scene, in actual env_id order."""
        if self.config.get('execution_role') != 'synthetic_expert':
            raise ValueError('Scene proposals require the synthetic expert role')
        if len(proposals) != self.num_envs:
            raise ValueError('synthesis_scenes must bind every environment')
        self.synthesis_scenes = deepcopy(list(proposals))

    def init_eval(
        self,
        completed_layout_ids: Iterable[int] | None = None,
        abandoned_layout_ids: Iterable[int] | None = None,
    ):
        self.eval_seed = self.config.get("seed", 0)
        # Robot appearance/control and scene layouts are independent.  A new
        # embodiment can therefore reuse an official scene-only layout set
        # explicitly without copying or mutating those JSON files.
        layout_config_name = str(self.config.get("layout_config_name", self.config_name))
        layout_dir = Path(ASSETS_PATH, "Eval_Layout", BENCHMARK, layout_config_name, str(self.eval_seed))
        if self.config.get('synthesis_layout_root'):
            if self.config.get('execution_role') != 'synthetic_expert':
                raise ValueError('Training layouts require explicit synthetic expert role')
            layout_dir = Path(self.config['synthesis_layout_root'])
        pattern = re.compile(rf"{re.escape(self.task_name)}_\d+\.json")
        matching_files = sorted(
            [p for p in layout_dir.iterdir() if pattern.fullmatch(p.name)],
            key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
        )

        matching_files = [str(p) for p in matching_files]
        self.seed_info = {}
        for idx, file_path in enumerate(matching_files):
            self.seed_info[idx] = {"scene_layout": file_path}

        all_layout_ids = list(range(len(matching_files)))
        selected_raw = os.environ.get("ROBODOJO_LAYOUT_IDS", "").strip()
        if selected_raw:
            all_layout_ids = _selected_layout_ids(selected_raw, all_layout_ids)
            print(
                f"[SeedManager] explicit layout shard from "
                f"ROBODOJO_LAYOUT_IDS={selected_raw!r}: {all_layout_ids}"
            )
        excluded = set(int(s) for s in (completed_layout_ids or [])) | set(int(s) for s in (abandoned_layout_ids or []))
        if excluded:
            self.seed_list: List[int] = [s for s in all_layout_ids if s not in excluded]
            print(
                f"[SeedManager] init_eval resume filter: excluded={len(excluded)} "
                f"remaining={len(self.seed_list)}/{len(all_layout_ids)}"
            )
        else:
            self.seed_list = all_layout_ids
        self.st_idx = 0
        self.ed_idx = len(self.seed_list)

        self.type = "eval"
        self.idx = 0
        self._current_batch_seeds = None

    def get_seeds(self, max_count: int | None = None) -> List[int] | None:
        """Return a list of seeds for the next `reset()` call.

        Returns None when enough episodes have been successfully collected.
        """

        if self.idx >= self.ed_idx:
            return None
        if max_count is not None:
            batch_size = min(self.num_envs, max(0, int(max_count)))
            if batch_size == 0:
                return None
            batch = self.seed_list[self.idx : min(self.idx + batch_size, self.ed_idx)]
            self.idx += len(batch)
            self._current_batch_seeds = batch
            return batch
        if self.idx + self.num_envs > self.ed_idx:
            batch = self.seed_list[self.idx : self.ed_idx]
            result = deepcopy(batch)
            for _ in range(self.num_envs - len(result)):
                batch.append(self.seed_list[self.ed_idx - 1])  # pad with last seed if not enough remaining
        else:
            batch = self.seed_list[self.idx : self.idx + self.num_envs]
        self.idx += self.num_envs
        self._current_batch_seeds = batch
        return batch

    def get_seed_scene_info(self, seed: int, env_idx: int | None = None) -> Dict[str, Any]:
        if self.synthesis_scenes is not None:
            if env_idx is None:
                if self.num_envs != 1:
                    raise ValueError('Multi-environment scene proposals require an explicit env_idx')
                env_idx = 0
            proposal = self.synthesis_scenes[env_idx]
        else:
            proposal = getattr(self, 'synthesis_scene', None)
            if proposal is not None and self.num_envs != 1:
                raise ValueError('Use synthesis_scenes for multi-environment scene proposals')
        if proposal is not None:
            if self.config.get('execution_role')!='synthetic_expert' or proposal['layout_id']!=seed:
                raise ValueError('Scene proposal requires its exact synthetic attempt identity')
            return deepcopy(proposal['scene'])
        seed_info = self.seed_info.get(seed)
        if seed_info is None:
            raise ValueError(f"Seed {seed} not found in seed list.")
        file_path = seed_info.get("scene_layout")
        if file_path is None or not os.path.exists(file_path):
            raise ValueError(f"Scene layout file not found for seed {seed} at expected path {file_path}.")
        data = load_json(file_path)
        return data

    def eval_step(self):
        self._current_batch_seeds = None
