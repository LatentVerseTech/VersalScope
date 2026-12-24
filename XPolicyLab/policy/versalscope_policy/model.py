"""Generic policy server wrapper that loads any `VersalScopePolicy` subclass."""

from __future__ import annotations

import importlib

from versalscope.policy import HoldCurrentPolicy, ZeroPolicy


def _load_custom_class(spec: str):
    if ":" not in spec:
        raise ValueError("policy_class must use 'module.path:ClassName' format")
    module_name, cls_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, cls_name)


class Model:
    """Adapter instantiated by `XPolicyLab/setup_policy_server.py`."""

    def __init__(self, model_cfg: dict):
        self.model_cfg = model_cfg
        custom = model_cfg.get("policy_class")
        if custom:
            cls = _load_custom_class(custom)
            self._impl = cls(model_cfg)
        else:
            mode = model_cfg.get("mode", "hold")
            chunk_size = int(model_cfg.get("chunk_size", 16))
            action_type = model_cfg.get("action_type", "ee")
            self._impl = (
                ZeroPolicy(chunk_size=chunk_size, action_type=action_type)
                if mode == "zero"
                else HoldCurrentPolicy(chunk_size=chunk_size, action_type=action_type)
            )

    def reset(self):
        return self._impl.reset()

    def update_obs(self, obs):
        return self._impl.update_obs(obs)

    def get_action(self):
        return self._impl.get_action()

    def update_obs_batch(self, obs_list):
        return self._impl.update_obs_batch(obs_list)

    def get_action_batch(self, env_idx_list=None):
        return self._impl.get_action_batch(env_idx_list)

    def prepare_case(self, case_meta=None):
        return self._impl.prepare_case(case_meta)

    def on_trial_end(self, result=None):
        return self._impl.on_trial_end(result)
