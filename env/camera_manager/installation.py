"""Frozen per-episode camera installations, authored before asset spawning.

Optics and their explicitly bound housings share an SE(3) offset. Never edit
collision transforms on a live articulation. Ordinary episodes are untouched.
"""
import json
import os
from copy import deepcopy
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_installations = []
_per_env_installations = False


def pose_array(value):
    """Convert native CPU/CUDA pose data for NumPy geometry and receipts."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def pose_matrix(position, orientation):
    position, orientation = pose_array(position), pose_array(orientation)
    rotation = (Rotation.from_euler('XYZ', orientation, degrees=True) if len(orientation) == 3
                else Rotation.from_quat(orientation[[1, 2, 3, 0]]))
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation.as_matrix(), position
    return matrix


def mounted_translation(delta, camera, fixture, radius):
    """Construct a translation inside the physical mount's free half-space.

    The housing may move around a fixed support, but not into it. Geometry is
    asset-local metadata, not an image/episode acceptance threshold. Project
    only an obstructed sample; preserve its sampled rotation and the original
    translation envelope without aiming at a task object or retrying physics.
    """
    space = camera.get('visual_mount', {}).get('translation_space')
    if not space:
        return delta
    nominal = pose_matrix(camera['pos'], camera['ori'])
    support = pose_matrix(fixture['default_pos'], fixture['default_ori'])
    support[:3, :3] = support[:3, :3] @ np.diag(fixture.get('scale', [1., 1., 1.]))
    relative = np.linalg.inv(nominal) @ support
    normal = np.linalg.solve(relative[:3, :3].T, space['support_normal'])
    length = np.linalg.norm(normal)
    offset = (space['support_offset'] + normal @ relative[:3, 3])/length
    optical_offset = (space.get('optical_support_offset', space['support_offset'])
                      + normal @ relative[:3, 3])/length
    normal /= length
    corners = np.asarray(list(product(*zip(*space['housing_bounds']))))
    corners = corners @ relative[:3, :3].T + relative[:3, 3]
    rotation = Rotation.from_rotvec(np.deg2rad(delta['rotation_vector_deg'])).as_matrix()
    # The optical centre also stays in front of the fixed bracket. Its
    # mounting recess can overlap the housing's box, but must not cover a lens.
    lower = max(optical_offset, offset - np.min((corners @ rotation.T) @ normal))
    translation = np.asarray(delta['translation_m'])
    distance = translation @ normal
    # Re-resolving a frozen plan must not move a boundary sample by floating
    # point roundoff on every collector/native handoff.
    roundoff = 8*np.finfo(float).eps*max(radius, abs(lower))
    if distance >= lower-roundoff:
        return delta
    if lower > radius:
        raise ValueError('Camera rotation does not fit its physical mounting envelope')
    tangent = translation - distance*normal
    limit = np.sqrt(max(0., radius*radius-lower*lower))
    size = np.linalg.norm(tangent)
    if size > limit:
        tangent *= limit/size
    return dict(delta, translation_m=(tangent + lower*normal).tolist())


def configure(camera_config, num_envs):
    """Bind frozen installations before robot assets or cameras are spawned.

    Explicit installation_slots are ordered by env_id and contain a full
    judge card plus its seed:layout identity. The legacy one-episode path
    continues to read ROBODOJO_CAPABILITY_CASE_PATH.
    """
    global _installations, _per_env_installations
    _installations = [None] * num_envs
    slots = camera_config.get('installation_slots')
    _per_env_installations = slots is not None
    if slots is not None:
        from omegaconf import OmegaConf
        from versalscope.capability.robustness import validate
        if OmegaConf.is_config(slots):
            slots = OmegaConf.to_container(slots, resolve=True)
        if len(slots) != num_envs:
            raise ValueError('Camera installation_slots must bind every environment')
        for env_id, slot in enumerate(slots):
            card, identity = slot['card'], slot['identity']
            validate(card)
            condition = card.get('evaluation_condition')
            if condition is not None:
                if identity not in condition['camera_deltas']:
                    raise ValueError('Camera installation identity is absent from its slot')
                _installations[env_id] = Installation(deepcopy(condition), identity)
        return
    path = os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH')
    if not path:
        return
    card = json.loads(Path(path).read_text())
    condition = card.get('evaluation_condition')
    if condition is None:
        return
    from versalscope.capability.robustness import validate
    validate(card)
    layouts = os.environ.get('ROBODOJO_LAYOUT_IDS', '').split(',')
    identities = [key for key in condition['camera_deltas'] if key.split(':')[1] in layouts]
    if num_envs != 1 or len(layouts) != 1 or len(identities) != 1:
        raise ValueError('Camera installation requires one seed/layout per process')
    _installations[0] = Installation(condition, identities[0])
    if 'cam_head' in _installations[0].deltas:
        _installations[0].optics('cam_head', camera_config.cam_head.camera)


def installation_for(env_id=0):
    if not _installations:
        return None
    return _installations[env_id]


def installation_signature(condition, identity):
    """Physical installation identity, independent of the task's caption/ID."""
    if condition is None:
        return None
    return dict(deltas=condition['camera_deltas'][identity],
                optics=condition.get('camera_optics', {}).get(identity, {}))


def rebind(env_id, condition, identity):
    """Retask an unchanged installation; never edit live housing geometry."""
    install = installation_for(env_id)
    previous = (None if install is None else
                installation_signature(install.condition, install.identity))
    if previous != installation_signature(condition, identity):
        raise ValueError('A different physical camera installation needs a new native slot')
    if install is not None:
        install.condition, install.identity = deepcopy(condition), identity


def camera_config_for_env(config, env_id):
    """Copy nominal descriptors and apply this slot's optical mount poses."""
    from omegaconf import OmegaConf
    result = OmegaConf.create({k: deepcopy(v) for k, v in config.items()
                              if k != 'installation_slots'})
    install = installation_for(env_id)
    if _per_env_installations and install is not None:
        for name in install.deltas:
            camera = result[name].camera
            if name not in install.records:
                install.optics(name, camera)
            else:
                pose = install.records[name]['applied_local_pose']
                camera['pos'], camera['ori'] = pose[:3], pose[3:]
    return result


def camera_parameters(name, template, env_id=0):
    """Copy template; change optics before Camera/render-product creation."""
    parameters = dict(template)
    install = installation_for(env_id)
    if install is None:
        return parameters
    settings = install.condition.get('camera_optics', {}).get(install.identity, {}).get(name)
    if settings is None:
        return parameters
    parameters['focal_length'] *= settings['focal_scale']
    if settings['resolution'] is not None:
        parameters['resolution'] = tuple(settings['resolution'])
    # All sizes retain the original 4:3 aspect ratio. Keep both apertures
    # unchanged so resolution-only changes sampling, not the field of view.
    return parameters


class Installation:
    def __init__(self, condition, identity):
        self.condition, self.identity = condition, identity
        self.deltas = condition['camera_deltas'][identity]
        self.records, self.nominal, self.bindings = {}, {}, {}
        self.assets = {}

    def optics(self, name, camera):
        nominal = pose_matrix(camera['pos'], camera['ori'])
        delta = self.deltas[name]
        offset = np.eye(4)
        offset[:3, :3] = Rotation.from_rotvec(np.deg2rad(delta['rotation_vector_deg'])).as_matrix()
        offset[:3, 3] = delta['translation_m']
        applied = nominal @ offset
        quat = Rotation.from_matrix(applied[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()
        camera['pos'], camera['ori'] = applied[:3, 3].tolist(), quat
        self.nominal[name] = nominal
        self.bindings[name] = dict(camera['visual_mount'])
        self.records[name] = dict(delta=delta, nominal_local_matrix=nominal.tolist(),
                                 applied_local_pose=[*camera['pos'], *quat])
        return applied @ np.linalg.inv(nominal)

    def overlay(self, source, name, frame_path, delta):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        source = str(Path(source).resolve())
        if name in self.assets:
            if self.assets[name][0] != source:
                raise ValueError('Installation asset changed within one episode')
            return self.assets[name][1]
        from versalscope.paths import cache_dir; directory = cache_dir() / 'camera_installations'
        directory.mkdir(parents=True, exist_ok=True)
        # A fresh process owns each file. Exclusive creation avoids PID reuse.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f'{os.getpid()}-{name}-',
                                         suffix='.usda', delete=False) as file:
            path = file.name
        original = Usd.Stage.Open(source)
        source_root = original.GetDefaultPrim()
        if not source_root:
            raise ValueError('Camera asset has no default prim: ' + source)
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim('/installation', 'Xform')
        root.GetReferences().AddReference(source, source_root.GetPath())
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
        if frame_path:
            # Match RobotManager/CameraManager's root-relative link path, not
            # a name search (the housing mesh itself can also be "camera").
            frame = stage.GetPrimAtPath(str(root.GetPath()) + '/' + frame_path)
            if not frame:
                raise ValueError('Missing camera mount link: ' + frame_path)
        else:
            frame = root
        def world(prim):
            return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        frame_world = world(frame)
        asset_delta = frame_world @ delta @ np.linalg.inv(frame_world)
        paths = []
        for relative in self.bindings[name]['prims']:
            prim = stage.GetPrimAtPath(str(frame.GetPath()) + '/' + relative)
            if not prim or any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in Usd.PrimRange(prim)):
                raise ValueError('Camera housing must exist and contain no rigid links: ' + relative)
            local = np.linalg.inv(world(prim.GetParent())) @ asset_delta @ world(prim)
            UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            paths.append(str(prim.GetPath()))
        stage.GetRootLayer().Export(path)
        self.records[name].update(source_asset=source, installed_asset=path, housing_prims=paths)
        self.assets[name] = source, path
        return path


def robot_asset(source, robot, index, env_id=0):
    install = installation_for(env_id)
    name = ('cam_left_wrist', 'cam_right_wrist')[index] if index in (0, 1) else None
    if install is None or name not in install.deltas:
        return source
    if robot.robot_name != 'x5':
        raise ValueError('Wrist installation currently requires the native X5 mounting contract')
    cameras = [c for c in robot.camera if c.get('name') == 'cam_wrist']
    if len(cameras) != 1:
        raise ValueError('Missing native wrist camera descriptor')
    camera = deepcopy(cameras[0]) if _per_env_installations else cameras[0]
    delta = install.optics(name, camera)
    return install.overlay(source, name, camera['link'], delta)


def _env_index(prim_path):
    for part in str(prim_path).split('/'):
        if part.startswith('env_') and part[4:].isdigit():
            return int(part[4:])
    raise ValueError('An explicit environment path is required: ' + str(prim_path))


def _spawn_installed_robot(prim_path, cfg, translation=None, orientation=None,
                           clone_in_fabric=False, replicate_physics=False, *, assets, source_spawn):
    """Spawn each physical housing from its own overlay before physics starts."""
    import isaaclab.sim as sim_utils
    if replicate_physics:
        raise ValueError('Per-environment camera housings require replicate_physics=False')
    root, leaf = prim_path.rsplit('/', 1)
    roots = sim_utils.find_matching_prim_paths(root)
    slots = {_env_index(path): path for path in roots}
    if set(slots) != set(range(len(assets))):
        raise ValueError('Robot spawn paths do not match the frozen camera installation slots')
    first = None
    for env_id in range(len(assets)):
        spawn = cfg.replace(usd_path=assets[env_id], func=source_spawn)
        prim = source_spawn(slots[env_id] + '/' + leaf, spawn,
            translation=translation, orientation=orientation,
            clone_in_fabric=clone_in_fabric, replicate_physics=False)
        if first is None:
            first = prim
    return first


def robot_spawn_cfg(spawn, robot, index):
    """Preserve native physics settings while selecting housing assets by slot."""
    if not hasattr(spawn, 'usd_path'):
        return spawn
    if not _per_env_installations:
        asset = robot_asset(spawn.usd_path, robot, index)
        return spawn.replace(usd_path=asset) if asset != spawn.usd_path else spawn
    assets = tuple(robot_asset(spawn.usd_path, robot, index, env_id)
                   for env_id in range(len(_installations)))
    if all(path == spawn.usd_path for path in assets):
        return spawn
    return spawn.replace(func=partial(_spawn_installed_robot, assets=assets,
                                      source_spawn=spawn.func))


@lru_cache(maxsize=None)
def fixture_in_reference_frame(source, position, orientation, scale, reference_position, reference_orientation):
    """Replace hardware without changing the task's named fixture frame.

    Re-express the replacement geometry in the source layout's frame. Its
    physical world placement and camera housing remain exactly the same.
    """
    from pxr import Gf, Usd, UsdGeom
    import tempfile
    old = pose_matrix(position, orientation)
    new = pose_matrix(reference_position, reference_orientation)
    stretch = np.diag([*scale, 1.])
    delta = np.linalg.inv(new @ stretch) @ old @ stretch
    if np.allclose(delta, np.eye(4), atol=1e-12, rtol=0.):
        return source
    from versalscope.paths import cache_dir; directory = cache_dir() / 'camera_installations'
    directory.mkdir(parents=True, exist_ok=True)
    original = Usd.Stage.Open(source)
    source_root = original.GetDefaultPrim()
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim('/fixture', 'Xform')
    root.GetReferences().AddReference(source, source_root.GetPath())
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    transforms = [(child, np.asarray(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T) for child in root.GetChildren() if child.IsA(UsdGeom.Xformable)]
    UsdGeom.Xformable(root).ClearXformOpOrder()
    for child, transform in transforms:
        UsdGeom.Xformable(child).MakeMatrixXform().Set(Gf.Matrix4d((delta @ transform).T.tolist()))
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f'{os.getpid()}-fixture-',
                                     suffix='.usda', delete=False) as file:
        path = file.name
    stage.GetRootLayer().Export(path)
    return path


def geometry_asset(source, prim_path, position, orientation, scale):
    if not any(_installations):
        return source
    install = installation_for(_env_index(prim_path))
    name = 'cam_head'
    if install is None or name not in install.deltas:
        return source
    if prim_path.split('/')[-2] != install.bindings[name]['scene_label']:
        return source
    nominal = install.nominal[name]
    applied = pose_matrix(install.records[name]['applied_local_pose'][:3],
                          install.records[name]['applied_local_pose'][3:])
    fixture = pose_matrix(position, orientation)
    if scale is not None:
        fixture[:3, :3] = fixture[:3, :3] @ np.diag(pose_array(scale))
    delta = np.linalg.inv(fixture) @ applied @ np.linalg.inv(nominal) @ fixture
    return install.overlay(source, name, None, delta)


def receipt(env, condition, identity, env_id=None):
    if env_id is None:
        if env.num_envs != 1:
            raise ValueError('Camera installation receipt requires an explicit env_id')
        env_id = 0
    install = installation_for(env_id)
    if (install is None or installation_signature(install.condition, install.identity)
            != installation_signature(condition, identity)):
        raise ValueError('Camera installation differs from frozen episode')
    if set(install.assets) != set(install.deltas):
        raise ValueError('A perturbed camera housing was not installed')
    records = {}
    manager = env.camera_manager
    for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        index = manager.camera_names[env_id].index(name)
        p, q = manager.cameras_xform[env_id][index].get_local_pose()
        record = dict(install.records.get(name, {}))
        actual = pose_matrix(p, q)
        if name in install.deltas:
            expected = record['applied_local_pose']
            if not np.allclose(actual, pose_matrix(expected[:3], expected[3:]), atol=1e-5):
                raise ValueError('Runtime optical pose differs from installation: ' + name)
        record['actual_local_matrix'] = actual.tolist()
        record['resolution'] = list(manager.cameras[env_id][index].get_resolution())
        record['intrinsic_matrix'] = manager.get_camera_intrinsics(index, env_id).tolist()
        record['optical_settings'] = condition.get('camera_optics', {}).get(identity, {}).get(name)
        records[name] = record
    return records
