"""Complete historical judge geometry from native assets and recorded poses.

No simulator, policy, default-pose substitution, or new scoring condition.
The frozen layout identifies each asset. Only geometry metadata is read from
that asset; every world transform comes from the original trajectory state.
"""
import json
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation
from transforms3d.quaternions import mat2quat

from .instruction_behavior import observation_requests

BACKFILL_VERSION = 4
CLOTH_BACKFILL_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]
# Execution sources can live in a frozen copy under outputs/. Installed
# environments and caches still belong to the workspace, not that copy.
WORKSPACE = __import__('versalscope.paths', fromlist=['workspace_root']).workspace_root()
MISSING_GEOMETRY = ('unrecorded named frame:', 'unrecorded named region:',
                    'unrecorded native bbox:', 'unrecorded support footprint:',
                    'named containment region is not interchangeable with object bbox')


@lru_cache(maxsize=32)
def cloth_material_metadata(asset, vertex_count):
    """Read static native topology only; never reconstruct missing cloth motion."""
    native = WORKSPACE/'envs/robodojo'
    packages = [p for p in (native/'lib').glob('python*/site-packages/isaacsim/extscache/omni.usd.libs-*')
                if (p/'pxr/Usd').is_dir()]
    if len(packages) != 1:
        raise ValueError('Native USD metadata reader unavailable')
    usd = packages[0]
    environment = dict(os.environ, PYTHONPATH=str(usd), PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(WORKSPACE/'tmp'),
        XDG_CACHE_HOME=str(WORKSPACE/'.cache'),
        LD_LIBRARY_PATH=os.pathsep.join((str(usd/'bin'), str((native/'bin/python').resolve().parents[1]/'lib'))))
    environment.pop('PYTHONHOME', None)
    program = '''
import json, sys
from pxr import Usd, UsdGeom
stage = Usd.Stage.Open(sys.argv[1])
meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
meshes = [m for m in meshes if len(m.GetPointsAttr().Get()) == int(sys.argv[2])]
if len(meshes) != 1: raise ValueError('Ambiguous native cloth topology')
mesh = meshes[0]
if any(n != 3 for n in mesh.GetFaceVertexCountsAttr().Get()): raise ValueError('Nontriangular cloth')
print(json.dumps(dict(points=[list(map(float,p)) for p in mesh.GetPointsAttr().Get()],
                     indices=list(mesh.GetFaceVertexIndicesAttr().Get()))))
'''
    try:
        result = subprocess.run([str(native/'bin/python'), '-B', '-s', '-c', program,
                                 str(asset), str(vertex_count)], env=environment,
                                capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('Native cloth metadata reader timed out') from exc
    if result.returncode:
        raise ValueError('Native cloth metadata reader: '+result.stderr[-1000:])
    value = json.loads(result.stdout)
    triangles = np.asarray(value['indices'], int).reshape(-1, 3)
    _, weld = np.unique(np.asarray(value['points']), axis=0, return_inverse=True)
    functional = json.loads(Path(asset).with_name('metadata.json').read_text())['passive']['functional']
    from .garment_interaction import material_landmarks
    tags = material_landmarks(vertex_count, triangles, functional, weld)
    return {tuple(face): tuple(tag for tag, mask in tags.items() if mask[index])
            for index, face in enumerate(triangles)}


class ClothGeometryCompletion:
    """Label already-recorded material IDs using their original native asset.

    Legacy v1 remains v1: open-hand motion was not recorded and is not
    fabricated by this static metadata completion.
    """
    def __init__(self, card, seed, layout, initial):
        module = Path(card['source_start_module'])
        source = module/'scene_inputs'/str(seed)/card['task']/f'layout_{layout}.json'
        scene = json.loads(source.read_text())
        self.faces, self.evidence = {}, []
        for category, objects in scene.get('Garment', {}).items():
            for obj in objects:
                label = obj.get('label')
                if label not in initial.get('garments', {}):
                    continue
                asset = ROOT/'Assets/Object/RoboDojo/Garment'/category/f"{obj['category_idx']:05d}"/'object.usdz'
                self.faces[label] = cloth_material_metadata(str(asset), initial['garments'][label]['vertex_count'])
                self.evidence.append(dict(label=label, layout_source=str(source), asset=str(asset),
                    scope='native_material_identity_only_no_missing_positions_or_contacts_synthesized'))
        if not self.faces:
            raise ValueError('Missing original native cloth asset identity')

    def __call__(self, state):
        from copy import deepcopy
        from .garment_interaction import observation, LEGACY_VERSION, VERSION
        changes = {}
        for label, faces in self.faces.items():
            value = observation(state, label)
            if (not value or value.get('version') not in (LEGACY_VERSION, VERSION)
                    or value.get('landmarks_recorded')):
                continue
            value = deepcopy(value)
            for sample in value['hands'].values():
                tags = {}
                for index, face in enumerate(sample['triangles']):
                    if tuple(face) not in faces:
                        raise ValueError('Recorded cloth face does not match original native asset')
                    for tag in faces[tuple(face)]:
                        tags.setdefault(tag, []).append(index)
                sample['landmark_faces'] = tags
            # v2 already saved open AND closed hands. Only the semantic IDs
            # were missing. v1 still cannot prove an absent open-hand motion.
            if value['version'] == VERSION:
                value['landmarks_recorded'] = True
            changes[label] = value
        return dict(state, instruction_cloth_material=dict(state.get('instruction_cloth_material', {}),
                                                           **changes)) if changes else state


def needs_geometry(result):
    return (result.get('score') is None
            and result.get('geometry_backfill_version') != BACKFILL_VERSION
            and any(marker in message for marker in MISSING_GEOMETRY
                    for message in result.get('missing', [])))


def needs_cloth_geometry(result):
    return (result.get('score') is None
            and result.get('cloth_material_backfill_version') != CLOTH_BACKFILL_VERSION
            and any('unrecorded open-hand or named-part cloth interaction:' in message
                    for message in result.get('missing', [])))


def actor_matrix(obj):
    # Same float32 matrix construction as LayoutManager.to_transformation_matrix.
    w, x, y, z = obj['quaternion']
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    matrix[:3, 3] = obj['position']
    return matrix


@lru_cache(maxsize=32)
def asset_physics_root(asset):
    """Read USD metadata in the installed native environment, not the scorer.

    Importing Isaac's USD bindings into UAM mixes Python/library environments.
    This small child process loads only pxr, opens the local asset, and returns
    its root-body identity. It never imports Isaac Sim or starts SimulationApp.
    """
    native = WORKSPACE / 'envs/robodojo'
    python = native / 'bin/python'
    packages = [p for p in (native / 'lib').glob(
        'python*/site-packages/isaacsim/extscache/omni.usd.libs-*')
        if (p / 'pxr/Usd').is_dir()]
    if len(packages) != 1 or not python.is_file():
        raise ValueError('Native USD reader environment is unavailable or ambiguous')
    usd = packages[0]
    environment = dict(os.environ, PYTHONPATH=str(usd), PYTHONNOUSERSITE='1',
        PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(WORKSPACE / 'tmp'),
        XDG_CACHE_HOME=str(WORKSPACE / '.cache'),
        LD_LIBRARY_PATH=os.pathsep.join((str(usd / 'bin'),
                                        str(python.resolve().parents[1] / 'lib'))))
    environment.pop('PYTHONHOME', None)
    program = '''
import json, sys
from pxr import Usd, UsdPhysics
stage = Usd.Stage.Open(sys.argv[1])
roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
result = None
if len(roots) == 1:
    root = roots[0]
    body, joints = None, []
    if root.HasAPI(UsdPhysics.RigidBodyAPI):
        body = root
        method = 'ArticulationRootAPI_on_rigid_body'
    else:
        # Fixed-base assets author the API on a containing Xform or fixed
        # joint. Its world-anchored body is the physical root. Repeated
        # fixed joints to the SAME body do not imply different root links.
        anchored = set()
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdPhysics.FixedJoint):
                continue
            joint = UsdPhysics.Joint(prim)
            if joint.GetJointEnabledAttr().Get() is False:
                continue
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if (not a and len(b) == 1) or (not b and len(a) == 1):
                anchored.add(str((b or a)[0]))
                joints.append(str(prim.GetPath()))
        if len(anchored) == 1:
            candidate = stage.GetPrimAtPath(next(iter(anchored)))
            if candidate and candidate.HasAPI(UsdPhysics.RigidBodyAPI):
                body = candidate
        method = 'unique_world_fixed_root_body'
    if body:
        result = dict(physics_root_link=str(body.GetPath()), name=body.GetName(),
                      articulation_root_prim=str(root.GetPath()),
                      root_identification=method, world_fixed_joints=joints)
print(json.dumps(result))
'''
    try:
        completed = subprocess.run([str(python), '-B', '-s', '-c', program, str(asset)],
                                   env=environment, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('Native USD metadata reader timed out') from exc
    if completed.returncode:
        raise ValueError('Native USD metadata reader failed: ' + completed.stderr.strip()[-2000:])
    return json.loads(completed.stdout)


def recorded_root_link(path, name):
    """Identify a link that is the recorded SingleArticulation physics root.

    Root transforms are exactly what get_instance_pose records while physics
    is active. A movable child link cannot be reconstructed from that pose.
    Inspect the authored USD only; this does not create a simulator stage.
    """
    asset = path.with_name('object.usdz')
    root = asset_physics_root(str(asset))
    if root is None or root['name'] != name:
        return None
    return dict(root, asset=str(asset),
                transform_source='recorded_SingleArticulation_physics_root_pose',
                asset_reader='isolated_native_usd_metadata_process',
                authored_root_local_transform_not_reapplied=True)


class GeometryCompletion:
    def __init__(self, directory, card, seed, layout, *, include_functional_choices=False, extra_boxes=(), extra_frames=()):
        runtime = Path(json.loads((directory/'implementation.json').read_text())['runtime_module'])
        module = runtime.parents[4]
        if include_functional_choices and card.get('source_start_module'):
            module = Path(card['source_start_module'])
        source = module/'scene_inputs'/str(seed)/card['task']/f'layout_{layout}.json'
        scene = json.loads(source.read_text())
        requests = observation_requests(card)
        requests['boxes'] = sorted(set(requests['boxes']) | set(extra_boxes))
        requests['frames'] = sorted({tuple(f) for f in requests['frames']} | set(extra_frames))
        wanted = set(requests['boxes']) | {v[0] for v in requests['frames']}
        definitions = {}
        for kind in ('Rigid', 'Dynamic', 'Geometry', 'Articulation'):
            for category, objects in scene.get(kind, {}).items():
                for obj in objects:
                    label = obj.get('label')
                    if label not in wanted:
                        continue
                    if label in definitions:
                        raise ValueError('Ambiguous frozen layout label: '+label)
                    asset_kind = 'Clutter' if obj.get('type') == 'cluttered' else kind
                    path = ROOT/'Assets/Object/RoboDojo'/asset_kind/category/f"{obj['category_idx']:05d}"/'metadata.json'
                    definitions[label] = (path, json.loads(path.read_text()))
        self.boxes, self.frames, sources = {}, {}, {}
        self.root_frames, root_links = set(), {}
        for label in requests['boxes']:
            if label not in definitions:
                continue
            path, metadata = definitions[label]
            values = metadata.get('geometry', {}).get('oriented_bbox', {}).get('vertices')
            if values is not None:
                vertices = np.asarray(values, dtype=float).reshape(-1, 3)
                if len(vertices) >= 4 and np.isfinite(vertices).all():
                    # Native get_instance_bbox_vertices returns authored local
                    # vertices directly; do not invent a world AABB or rescale.
                    self.boxes[label] = vertices.tolist()
                    sources[label] = str(path)
        local_frames = {}
        if include_functional_choices:
            # Offline semantic destination scoring compares a named opening
            # with its asset's other openings, not a distant nearest-point
            # proxy. Existing callers retain their original exact requests.
            frames = {tuple(v) for v in requests['frames']}
            for label, kind, role, tag in list(frames):
                if role == 'passive' and label in definitions:
                    metadata = definitions[label][1]
                    frames.update((label,kind,role,name) for name in
                                  metadata.get(role,{}).get(kind,{}))
            requests['frames'] = sorted(frames)
        for label, kind, role, tag in requests['frames']:
            if label not in definitions:
                continue
            path, metadata = definitions[label]
            item = metadata.get(role, {}).get(kind, {}).get(tag, {})
            # A named articulation link is usable only when the asset proves
            # that it is the physics root whose pose the trace recorded.
            # In particular, never substitute the root for a movable child.
            if item.get('base_link') is not None:
                if 'Articulation' not in path.parts or kind != 'functional':
                    continue
                root = recorded_root_link(path, item['base_link'])
                if root is None:
                    continue
                root_links[label] = root
                self.root_frames.add((label, f'{kind}/{role}/{tag}'))
            poses = item.get('frame' if kind == 'functional' else 'center', [])
            if kind == 'support' and len(poses) != len(item.get('radius', [])):
                continue
            if not poses:
                continue
            values = np.asarray(poses, dtype=float)
            if values.ndim != 2 or values.shape[1:] != (7,) or not np.isfinite(values).all():
                continue
            matrices = []
            for pose in values:
                matrix = np.eye(4)
                matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                matrix[:3, 3] = pose[:3]
                matrices.append(matrix)
            name = f'{kind}/{role}/{tag}'
            self.frames.setdefault(label, {})[name] = matrices
            local_frames.setdefault(label, {})[name] = values.tolist()
            sources[label] = str(path)
        # Keep the exact small geometry used alongside the corrected score.
        # Raw audits, states and trajectory files remain untouched.
        self.evidence = dict(version=BACKFILL_VERSION, frozen_layout=str(source),
                             asset_metadata=sources, local_bbox_vertices=self.boxes,
                             local_frames=local_frames,
                             recorded_articulation_root_links=root_links,
                             transforms='recorded_per_step_object_pose_with_verified_physics_root_links',
                             success_rule_unchanged=True)

    def __call__(self, state):
        result = dict(state)
        boxes = dict(state.get('instruction_native_bbox_vertices', {}))
        for label, vertices in self.boxes.items():
            if label not in state.get('native_rigid_bbox_vertices', {}):
                boxes.setdefault(label, vertices)
        if boxes:
            result['instruction_native_bbox_vertices'] = boxes
        frames = {label: dict(values) for label, values in
                  state.get('instruction_functional_frames', {}).items()}
        for label, definitions in self.frames.items():
            obj = state.get('objects', {}).get(label)
            if obj is None:
                continue
            actor = actor_matrix(obj)
            for name, matrices in definitions.items():
                if (name in state.get('behavior_functional_frames', {}).get(label, {})
                        or name in frames.get(label, {})):
                    continue
                poses = []
                frame_actor = actor
                if (label, name) in self.root_frames:
                    # Native get_link_pose/pose_to_matrix normalizes the
                    # recorded quaternion, unlike LayoutManager's float32
                    # root-local matrix construction above.
                    frame_actor = np.eye(4)
                    q = np.asarray(obj['quaternion'])
                    frame_actor[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                    frame_actor[:3, 3] = obj['position']
                for local in matrices:
                    world = frame_actor @ local
                    poses.append(world[:3, 3].tolist()+mat2quat(world[:3, :3]).tolist())
                frames.setdefault(label, {})[name] = poses
        if frames:
            result['instruction_functional_frames'] = frames
        return result
