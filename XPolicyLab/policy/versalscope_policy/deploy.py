"""Standard E16 synchronous chunk deployment loop for any VersalScope WebSocket policy."""

import os


def eval_one_episode(TASK_ENV, model_client):
    """Run one evaluation episode using standard reset -> update_obs -> get_action loop.

    Preserves native 25 Hz rendering and video frames on every control step via
    `TASK_ENV.get_obs()`, transferring observations over WebSocket at chunk
    boundaries (or every step when `VERSALSCOPE_STREAM_ALL_OBS=1` is set for
    history-consuming policies).
    """
    stream_all = os.environ.get("VERSALSCOPE_STREAM_ALL_OBS", "0") == "1"
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        if not actions:
            break
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            obs = TASK_ENV.get_obs()
            if stream_all:
                model_client.call(func_name="update_obs", obs=obs)


def eval_one_episode_batch(TASK_ENV, model_client):
    """Batched evaluation loop for policies with `eval_batch: true`."""
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs_list=obs_list)
        action_batches = model_client.call(
            func_name="get_action_batch", env_idx_list=env_idx_list
        )
        if not action_batches or not action_batches[0]:
            break
        num_steps = min(len(chunk) for chunk in action_batches)
        for step_idx in range(num_steps):
            step_actions = [chunk[step_idx] for chunk in action_batches]
            TASK_ENV.take_action_batch(step_actions, env_idx_list)
            if TASK_ENV.is_episode_end() or step_idx + 1 == num_steps:
                break
            env_idx_list = TASK_ENV.get_running_env_idx_list()
            obs_list = TASK_ENV.get_obs_batch(env_idx_list)
            model_client.call(func_name="update_obs_batch", obs_list=obs_list)
