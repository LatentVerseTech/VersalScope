"""DojoScope observation/embodiment conditions; uses the existing runner/judge.

Build only writes a new frozen plan. No simulation, evaluation or qualification
is started. Camera optics and housings are installed before assets are spawned;
each layout runs in a fresh process. Handoff only records the installation.
"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import math

VERSION = 4  # immutable installation; no live collision edits
NATIVE = 'arx_x5_codex'
FRANKA = 'dual_franka_robotiq'
FRANKA_ALIGNED = 'dual_franka_robotiq_aligned'
FRANKA_CONDITIONS = {'franka-2f85': FRANKA, 'franka-2f85-aligned': FRANKA_ALIGNED}
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
# Proposed installation perturbations, not empirically calibrated severities.
# Bounds are vector norms, not independent per-axis maxima.
LEVELS = {'mild': {'head': (.02, 5.), 'wrist': (.002, 2.)},
          'moderate': {'head': (.05, 10.), 'wrist': (.005, 5.)}}
CONDITIONS = ('baseline', 'head-mild', 'head-moderate', 'wrist-mild',
              'wrist-moderate', 'all-mild', 'all-moderate', *FRANKA_CONDITIONS)


def policy_supported(config, env_cfg):
    # Tip3 uses the explicit Robotiq fingertip bridge on these two installations.
    return env_cfg == NATIVE or (env_cfg in (FRANKA, FRANKA_ALIGNED) and
        config.get('policy_name', 'UAMQwen35Mix') in ('UAMQwen35Mix', 'UAMQwen35', 'BenchmarkReplayWitness', 'SyntheticStartHold'))


def validate(card):
    condition = card.get('evaluation_condition')
    if condition is None:
        return
    if (condition.get('version') != VERSION or condition.get('name') not in CONDITIONS
            or condition.get('env_cfg_type') not in (NATIVE, FRANKA, FRANKA_ALIGNED)
            or condition.get('application') != 'fixed_asset_installation'
            or not condition.get('source_case_id')):
        raise ValueError('Malformed observation/embodiment condition')
    name = condition['name']
    if condition['env_cfg_type'] != FRANKA_CONDITIONS.get(name, NATIVE):
        raise ValueError('Condition and embodiment disagree')
    for identity, cameras in condition['camera_deltas'].items():
        if len(identity.split(':')) != 2 or any(not v.isdigit() for v in identity.split(':')):
            raise ValueError('Explicit seed:layout identity required')
        expected = (set(CAMERAS) if name.startswith('all-') else {CAMERAS[0]}
                    if name.startswith('head-') else set(CAMERAS[1:]) if name.startswith('wrist-') else set())
        if set(cameras) != expected:
            raise ValueError('Camera set differs from condition')
        for camera, delta in cameras.items():
            if set(delta) != {'translation_m', 'rotation_vector_deg'}:
                raise ValueError('Unknown camera transform field')
            bounds = LEVELS[name.split('-')[-1]]['head' if camera == CAMERAS[0] else 'wrist']
            for key, bound in zip(('translation_m', 'rotation_vector_deg'), bounds):
                values = delta[key]
                if (not isinstance(values, list) or len(values) != 3 or
                        any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                        or sum(v*v for v in values) > bound*bound + 1e-12):
                    raise ValueError('Invalid or out-of-bounds frozen camera transform')
    if condition['env_cfg_type'] != NATIVE:
        init = card['initialization']
        if init.get('embodiment') != condition['env_cfg_type']:
            raise ValueError('Franka requires an explicitly bound initial-state contract')


def environment(card):
    validate(card)
    return card.get('evaluation_condition', {}).get('env_cfg_type', NATIVE)


def check_embodiment(env, card):
    if environment(card) in (FRANKA, FRANKA_ALIGNED):
        names = [robot.robot_name for robot in env.robot_manager.robot_list if robot.type == 'target']
        if names != ['franka_robotiq', 'franka_robotiq']:
            raise ValueError('Frozen Franka condition was instantiated with another robot')


def camera_deltas(name, identities, perturbation_seed):
    import numpy as np
    result = {}
    for seed, layout in sorted(identities):
        cameras = {}
        for index, camera in enumerate(CAMERAS):
            kind = 'head' if index == 0 else 'wrist'
            if not (name.startswith(kind+'-') or name.startswith('all-')):
                continue
            # Independent from model, caption, job order and global scene RNG.
            # Head-only and combined use the SAME head transform at each level.
            rng = np.random.default_rng(np.random.SeedSequence([perturbation_seed, seed, layout, index]))
            def direction():
                vector = rng.normal(size=3)
                return vector / np.linalg.norm(vector)
            distance, angle = LEVELS[name.split('-')[-1]][kind]
            cameras[camera] = dict(translation_m=(direction()*distance).tolist(),
                                  rotation_vector_deg=(direction()*angle).tolist())
        result[f'{seed}:{layout}'] = cameras
    return result


def apply_cameras(env, card):
    """Right-compose an SE(3) perturbation in nominal mount-local axes.

    Head mount is world-attached; wrist mount remains a child of its robot link.
    Bound static camera housings and their colliders follow the sensor. Task-object state,
    intrinsics, physics time and the scorer are unchanged.
    """
    condition = card.get('evaluation_condition')
    if condition is None:
        return
    validate(card)
    from env.camera_manager.installation import receipt
    if env.num_envs != 1:
        raise ValueError('DojoScope condition adapter requires one explicit episode')
    identity = f'{env.eval_seed}:{int(env.env_seeds[0])}'
    records = receipt(env, condition, identity)
    directory = env._capability.directory
    (directory / f'layout_{int(env.env_seeds[0])}_condition.json').write_text(json.dumps(
        dict(condition=condition, identity=identity, camera_mounts=records), indent=2, allow_nan=False))
