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

VERSION = 5  # adds optical settings; v4 installation plans remain readable
NATIVE = 'arx_x5_codex'
FRANKA = 'dual_franka_robotiq'
FRANKA_ALIGNED = 'dual_franka_robotiq_aligned'
FRANKA_CONDITIONS = {'franka-2f85': FRANKA, 'franka-2f85-aligned': FRANKA_ALIGNED}
TIANJI = 'dual_tianji_marvin'
EMBODIMENT_CONDITIONS = {**FRANKA_CONDITIONS, 'tianji-marvin': TIANJI}
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
# Proposed installation perturbations, not empirically calibrated severities.
# Bounds are vector norms, not independent per-axis maxima.
LEVELS = {'mild': {'head': (.02, 5.), 'wrist': (.002, 2.)},
          'moderate': {'head': (.05, 10.), 'wrist': (.005, 5.)}}
# Training-only installation envelopes; official condition defaults stay fixed.
TRAINING_LEVELS = {'installation': {'head': (.08, 12.), 'wrist': (.015, 10.)},
                   # Read compatibility for already frozen, discontinued jobs.
                   'wide': {'head': (.10, 20.), 'wrist': (.02, 15.)},
                   'strong': {'head': (.15, 25.), 'wrist': (.03, 20.)}}
TRAINING_CONDITIONS = tuple('all-'+level for level in TRAINING_LEVELS)
OPTICAL_LEVELS = {'mild': (0.9, 1.1), 'moderate': (0.8, 1.2)}
RESOLUTIONS = {'resolution-low': (320, 240), 'resolution-high': (960, 720)}
OPTICAL_CONDITIONS = ('intrinsics-mild', 'intrinsics-moderate',
                      *RESOLUTIONS, 'intrinsics-resolution-mild', 'intrinsics-resolution-moderate')
CONDITIONS = ('baseline', 'head-mild', 'head-moderate', 'wrist-mild',
              'wrist-moderate', 'all-mild', 'all-moderate', *OPTICAL_CONDITIONS, *EMBODIMENT_CONDITIONS)


def policy_supported(config, env_cfg):
    # Tip3 uses the explicit Robotiq fingertip bridge on these two installations.
    if env_cfg == TIANJI:
        return config.get('policy_name', 'UAMQwen35Mix') in (
            'UAMQwen35Mix', 'UAMQwen35LocalRobust', 'InspectRobotsAgent', 'VlaAstraMonitor', 'BenchmarkReplayWitness', 'SyntheticStartHold')
    return env_cfg == NATIVE or (env_cfg in (FRANKA, FRANKA_ALIGNED) and
        config.get('policy_name', 'UAMQwen35Mix') in ('UAMQwen35Mix', 'UAMQwen35', 'UAMQwen35LocalRobust', 'InspectRobotsAgent', 'VlaAstraMonitor', 'BenchmarkReplayWitness', 'SyntheticStartHold'))


def validate(card):
    condition = card.get('evaluation_condition')
    if condition is None:
        return
    if (condition.get('version') not in (4, VERSION) or condition.get('name') not in (*CONDITIONS, *TRAINING_CONDITIONS)
            or condition.get('env_cfg_type') not in (NATIVE, *EMBODIMENT_CONDITIONS.values())
            or condition.get('application') != 'fixed_asset_installation'
            or not condition.get('source_case_id')):
        raise ValueError('Malformed observation/embodiment condition')
    name = condition['name']
    if condition['env_cfg_type'] != EMBODIMENT_CONDITIONS.get(name, NATIVE):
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
            bounds = {**LEVELS, **TRAINING_LEVELS}[name.split('-')[-1]]['head' if camera == CAMERAS[0] else 'wrist']
            for key, bound in zip(('translation_m', 'rotation_vector_deg'), bounds):
                values = delta[key]
                if (not isinstance(values, list) or len(values) != 3 or
                        any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                        or sum(v*v for v in values) > bound*bound + 1e-12):
                    raise ValueError('Invalid or out-of-bounds frozen camera transform')
    optical = condition.get('camera_optics', {})
    optical_name = condition.get('optical_condition', name)
    if 'optical_condition' in condition and (not name.startswith('all-') or optical_name not in OPTICAL_CONDITIONS):
        raise ValueError('Combined installation requires a supported optical condition')
    if optical_name in OPTICAL_CONDITIONS:
        if condition['version'] != VERSION or set(optical) != set(condition['camera_deltas']):
            raise ValueError('Optical conditions need v5 settings for each seed/layout')
        for cameras in optical.values():
            if set(cameras) != set(CAMERAS):
                raise ValueError('Optical condition requires head and both wrists')
            for settings in cameras.values():
                if set(settings) != {'focal_scale', 'resolution'}:
                    raise ValueError('Unknown optical setting')
                focal = settings['focal_scale']
                bounds = OPTICAL_LEVELS[optical_name.split('-')[-1]] if optical_name.startswith('intrinsics-') else (1., 1.)
                if type(focal) not in (int, float) or not math.isfinite(focal) or not bounds[0] <= focal <= bounds[1]:
                    raise ValueError('Invalid focal scale')
                allowed = ([list(RESOLUTIONS[optical_name])] if optical_name in RESOLUTIONS else
                           [list(v) for v in RESOLUTIONS.values()] if optical_name.startswith('intrinsics-resolution-') else [None])
                if settings['resolution'] not in allowed:
                    raise ValueError('Resolution does not match condition')
            if len({str(v['resolution']) for v in cameras.values()}) != 1:
                raise ValueError('Three cameras must share the episode resolution')
    elif optical:
        raise ValueError('Non-optical condition cannot override intrinsics')
    if condition['env_cfg_type'] != NATIVE:
        init = card['initialization']
        if init.get('embodiment') != condition['env_cfg_type']:
            raise ValueError('Changed embodiment requires an explicitly bound initial-state contract')


def environment(card):
    validate(card)
    return card.get('evaluation_condition', {}).get('env_cfg_type', NATIVE)


def check_embodiment(env, card):
    expected = {FRANKA: ['franka_robotiq'] * 2, FRANKA_ALIGNED: ['franka_robotiq'] * 2,
                TIANJI: ['tianji_marvin_left', 'tianji_marvin_right']}
    if environment(card) in expected:
        names = [robot.robot_name for robot in env.robot_manager.robot_list if robot.type == 'target']
        if names != expected[environment(card)]:
            raise ValueError('Frozen embodiment condition was instantiated with another robot')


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
            distance, angle = {**LEVELS, **TRAINING_LEVELS}[name.split('-')[-1]][kind]
            cameras[camera] = dict(translation_m=(direction()*distance).tolist(),
                                  rotation_vector_deg=(direction()*angle).tolist())
        result[f'{seed}:{layout}'] = cameras
    return result


def camera_optics(name, identities, perturbation_seed):
    """Freeze physical focal scaling and render size, independent of model/order."""
    import numpy as np
    if name not in OPTICAL_CONDITIONS:
        return {}
    result = {}
    for seed, layout in sorted(identities):
        resolution = RESOLUTIONS.get(name)
        if name.startswith('intrinsics-resolution-'):
            rng = np.random.default_rng(np.random.SeedSequence([perturbation_seed, seed, layout, 100]))
            resolution = tuple(RESOLUTIONS.values())[int(rng.integers(2))]
        cameras = {}
        for index, camera in enumerate(CAMERAS):
            focal = 1.
            if name.startswith('intrinsics-'):
                rng = np.random.default_rng(np.random.SeedSequence([perturbation_seed, seed, layout, 101, index]))
                focal = float(rng.uniform(*OPTICAL_LEVELS[name.split('-')[-1]]))
            cameras[camera] = dict(focal_scale=focal, resolution=list(resolution) if resolution else None)
        result[f'{seed}:{layout}'] = cameras
    return result


def apply_cameras(env, card):
    """Right-compose an SE(3) perturbation in nominal mount-local axes.

    Head mount is world-attached; wrist mount remains a child of its robot link.
    Bound static camera housings and their colliders follow the sensor. Task-object state,
    physics time and the scorer are unchanged. v5 optical conditions separately
    change focal length and/or render size before camera creation.
    """
    condition = card.get('evaluation_condition')
    if condition is None:
        return
    validate(card)
    from env.camera_manager.installation import receipt
    env_id = int(getattr(env, 'env_index', 0))
    native_env = getattr(env, 'native_env', env)
    if env.num_envs != 1:
        raise ValueError('Camera condition receipt requires an explicit environment slot')
    identity = f'{env.eval_seed}:{int(env.env_seeds[0])}'
    records = receipt(native_env, condition, identity, env_id=env_id)
    directory = env._capability.directory
    value = dict(condition=condition, identity=identity, camera_mounts=records)
    adaptation = getattr(native_env, '_embodiment_layout_adaptation', {}).get(env_id)
    if adaptation is not None:
        value['initial_layout_adaptation'] = adaptation
    (directory / f'layout_{int(env.env_seeds[0])}_condition.json').write_text(json.dumps(
        value, indent=2, allow_nan=False))


def source_card(card, source, seed, layout):
    """Apply known source-definition repairs before every condition is built."""
    value = deepcopy(card)
    if value.get('instruction_pair_id') == 'choice-held-balls-cup-change-hand':
        from .reviewed_action_repairs import _repair_visual_card
        _repair_visual_card(value)
    if value['task'] == 'general_pickup' and value['initialization'].get('scene_fixture'):
        from .reviewed_start_repairs import repair_centered_fixture
        scene = json.loads((Path(source)/'scene_inputs'/str(seed)/value['task']/f'layout_{layout}.json').read_text())
        value = repair_centered_fixture(value, layout, scene)
    return value
