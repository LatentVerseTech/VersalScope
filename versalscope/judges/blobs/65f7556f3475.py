"""Compose physical reset adaptations for replacement embodiments.

Move interfering scene props unused by the subtask and apply the native
bottle birth-volume repair. Assets and dynamics keep their source definitions.
"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


EMBODIMENTS = {'dual_franka_robotiq', 'dual_franka_robotiq_aligned', 'dual_tianji_marvin'}


def capture_failed_reset(env,env_idx,actor,step):
    """Save the existing native reset rejection, never a second verdict."""
    import os
    case=json.loads(Path(os.environ['ROBODOJO_CAPABILITY_CASE_PATH']).read_text())
    if case.get('initialization',{}).get('embodiment') not in EMBODIMENTS:
        return
    directory=Path(env.save_dir)/'capability'/f'reset_failure_{int(env.env_seeds[env_idx])}'
    if directory.exists():return
    try:
        from PIL import Image
        directory.mkdir(parents=True)
        for _ in range(3):env.render()
        obs=env.obs_manager.get_obs(env_idx_list=[env_idx])[env_idx]
        for camera,view in obs.get('vision',{}).items():
            rgb=view.get('color')
            if rgb is not None:Image.fromarray(np.asarray(rgb)[...,:3]).save(directory/(camera+'.jpg'))
        robots=[]
        for robot in env.robot_manager.robot_list:
            key=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
            row=env.robot_manager.articulation_index(key,env_idx)
            robots.append(dict(name=robot.arm_name,joints=dict(zip(key.joint_names,
                key.data.joint_pos[row].detach().cpu().tolist())),links=dict(zip(key.body_names,
                key.data.body_link_pose_w[row].detach().cpu().tolist()))))
        (directory/'state.json').write_text(json.dumps(dict(actor=actor,step=step,
            observation_state=obs.get('state',{}),robots=robots),default=lambda x:np.asarray(x).tolist()))
        print('[LayoutFailureCapture] '+str(directory),flush=True)
    except Exception as exc:
        print('[LayoutFailureCapture] '+str(exc),flush=True)


@lru_cache(maxsize=None)
def _vertices(path):
    metadata = json.loads(Path(path).read_text())
    return np.asarray(metadata['geometry']['aligned_bbox']['vertices'], dtype=float)


def _object_box(kind, category, obj):
    from env.global_configs import OBJECTS_PATH
    from transforms3d.quaternions import quat2mat
    folder = 'Clutter' if obj.get('type') == 'cluttered' else kind
    path = Path(OBJECTS_PATH) / folder / category / f"{obj['category_idx']:05d}" / 'metadata.json'
    vertices = _vertices(str(path)) * np.asarray(obj.get('scale', [1., 1., 1.]))
    vertices = vertices @ quat2mat(obj['default_ori']).T + np.asarray(obj['default_pos'])
    return np.stack((vertices.min(axis=0), vertices.max(axis=0)))


@lru_cache(maxsize=None)
def _stl_vertices(path):
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    return np.frombuffer(Path(path).read_bytes(),dtype=dtype,offset=84)['vertices'].reshape(-1,3)


def _tianji_home_boxes(robot):
    """Actual configured CAD links, including fingers over tabletop clutter."""
    from xml.etree import ElementTree as ET
    from scipy.spatial.transform import Rotation
    from versalscope.tianji_description import origin
    from .robot_geometry import matrix,points_in
    path=Path(robot.urdf_path);root=ET.parse(path).getroot();cfg=robot.SceneCfg
    frames={robot.base_link:matrix([*cfg.init_state.pos,*cfg.init_state.rot])}
    pending=list(root.findall('joint'))
    while pending:
        available=[j for j in pending if j.find('parent').get('link') in frames]
        if not available:raise ValueError('Disconnected configured Tianji URDF')
        for joint in available:
            motion=np.eye(4);kind=joint.get('type');value=cfg.init_state.joint_pos.get(joint.get('name'),0.)
            if kind in ('revolute','continuous','prismatic'):
                axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
                if kind=='prismatic':motion[:3,3]=axis*value
                else:motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
            frames[joint.find('child').get('link')]=(
                frames[joint.find('parent').get('link')]@origin(joint.find('origin'))@motion)
            pending.remove(joint)
    boxes=[]
    for link in root.findall('link'):
        for collision in link.findall('collision'):
            mesh=collision.find('geometry/mesh')
            if mesh is None:continue
            vertices=_stl_vertices(str(path.parent/mesh.get('filename')))
            vertices=vertices*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            vertices=points_in(vertices,frames[link.get('name')]@origin(collision.find('origin')))
            boxes.append(np.stack((vertices.min(0),vertices.max(0))))
    return boxes


def _base_boxes(env, env_idx):
    """Read configured assets before the first simulator/scene reset exists."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from transforms3d.quaternions import quat2mat
    boxes = []
    for robot in env.robot_manager.robot_list:
        if robot.type != 'target':
            continue
        if robot.robot_name.startswith('tianji_'):
            boxes.extend(_tianji_home_boxes(robot))
        # TaskEnv creates RobotManager and SceneCfg before BaseEnv launches
        # physics. These are already the selected body's final spawn settings.
        cfg = robot.SceneCfg
        stage = Usd.Stage.Open(str(cfg.spawn.usd_path))
        root = stage.GetDefaultPrim()
        if not root:
            continue
        bases = [p for p in Usd.PrimRange(root)
                 if p.GetName() == robot.base_link and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bases) != 1:
            continue
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render, UsdGeom.Tokens.proxy], useExtentsHint=False)
        scale = np.asarray(cfg.spawn.scale if cfg.spawn.scale is not None else [1., 1., 1.])
        rotation = quat2mat(cfg.init_state.rot)
        position = np.asarray(cfg.init_state.pos)
        base = bases[0]
        bounds = []
        for prim in Usd.PrimRange(base):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            owner = prim
            while owner and owner != base and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if owner != base:
                continue
            bound = cache.ComputeRelativeBound(prim, root).ComputeAlignedRange()
            if not bound.IsEmpty():
                lo, hi = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
                vertices = np.asarray([[x, y, z] for x in (lo[0], hi[0])
                                       for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                vertices = (vertices * scale) @ rotation.T + position
                bounds.append(np.stack((vertices.min(axis=0), vertices.max(axis=0))))
        if bounds:
            boxes.append(np.stack((np.min([b[0] for b in bounds], axis=0),
                                   np.max([b[1] for b in bounds], axis=0))))
    return boxes


def _overlaps(a, b, clearance=0.):
    return bool(np.all(a[1] + clearance > b[0]) and np.all(b[1] + clearance > a[0]))


def _without_orientation_conditions(value):
    """An upright/lying distractor keeps its identity after a translation."""
    if isinstance(value, dict):
        if value.get('kind') == 'extension_horizontal':
            return {}
        return {k: _without_orientation_conditions(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_orientation_conditions(v) for v in value]
    return value


def _adapt_clutter(scene, card, env, *, env_idx, seed, layout):
    """Deterministic body/layout placement; no policy action or simulator setter."""
    embodiment = card.get('initialization', {}).get('embodiment')
    if embodiment not in EMBODIMENTS:
        return scene, None
    bases = _base_boxes(env, env_idx)
    if not bases:
        return scene, None
    from .runtime import object_labels
    # A source handoff can mention a distractor only to distinguish standing
    # from lying objects. Preserve its orientation, but allow it to clear a
    # replacement robot's fingers. Task targets, spatial references, ranking
    # relations and all action constraints remain protected by the full card.
    spatial_card = dict(card, handoff_contract=_without_orientation_conditions(
        card.get('handoff_contract', {})))
    protected=set(object_labels(spatial_card))|set(card.get('judge_contact_labels',[]))
    orientation_only=set(object_labels(card))-protected
    # A support carrying another asset must not move without that dependent
    # asset. Task goals, fixtures, references and held objects remain fixed.
    for kind in ('Rigid','Geometry','Articulation','Garment','Fluid'):
        for instances in scene.get(kind,{}).values():
            protected.update(str(o.get('relative_plane','')).split('/')[0] for o in instances)
    objects = []
    for kind in ('Rigid', 'Geometry', 'Articulation', 'Garment'):
        for category, instances in scene.get(kind, {}).items():
            for ordinal, obj in enumerate(instances):
                try:
                    box = _object_box(kind, category, obj)
                except (KeyError, FileNotFoundError):
                    # Unknown occupied geometry is not an available parking area.
                    return scene, None
                movable = (kind == 'Rigid' and obj.get('label') not in protected
                           and str(obj.get('relative_plane', '')).lower() == 'table')
                objects.append(dict(kind=kind, category=category, ordinal=ordinal,
                    obj=obj, box=box, blocked=movable and any(_overlaps(box, base) for base in bases)))
    blocked = [item for item in objects if item['blocked']]
    if not blocked:
        return scene, None
    table = scene['Table']
    center = np.asarray(table['default_pos'], dtype=float)
    half = np.asarray(table['scale'], dtype=float) / 2
    current_boxes = {(item['kind'], item['category'], item['ordinal']): item['box']
                     for item in objects}
    result = deepcopy(scene)
    moves = []
    unresolved = []
    # A fixed grid and nearest-first ordering make all models share this layout.
    xs = np.arange(center[0] - half[0], center[0] + half[0] + .001, .025)
    ys = np.arange(center[1] - half[1], center[1] + half[1] + .001, .025)
    for item in sorted(blocked, key=lambda x: (x['category'], x['ordinal'])):
        obj, box = item['obj'], item['box']
        key = (item['kind'], item['category'], item['ordinal'])
        occupied = bases + [other for other_key, other in current_boxes.items() if other_key != key]
        source = np.asarray(obj['default_pos'], dtype=float)
        candidates = sorted(((float(x), float(y)) for x in xs for y in ys),
                            key=lambda p: ((p[0]-source[0])**2 + (p[1]-source[1])**2, p))
        chosen = None
        for x, y in candidates:
            delta = np.asarray([x-source[0], y-source[1], 0.])
            proposed = box + delta
            if (np.any(proposed[0, :2] < center[:2] - half[:2] + .01)
                    or np.any(proposed[1, :2] > center[:2] + half[:2] - .01)
                    or any(_overlaps(proposed, other, clearance=.01) for other in occupied)):
                continue
            chosen = source + delta
            current_boxes[key] = proposed
            break
        quaternion = list(obj['default_ori'])
        if chosen is None and obj.get('label') not in orientation_only:
            # Wide clutter can fit after an in-plane rotation even when no
            # translation of its original footprint fits. Keep its support
            # height and roll/pitch; subtask objects are never moved.
            from transforms3d.quaternions import qmult
            for degrees in (15,-15,30,-30,45,-45,60,-60,75,-75,90,-90):
                angle=np.deg2rad(degrees)/2
                rotated=dict(obj,default_ori=qmult(
                    [np.cos(angle),0.,0.,np.sin(angle)],obj['default_ori']).tolist())
                rotated_box=_object_box(item['kind'],item['category'],rotated)
                for x,y in candidates:
                    delta=np.array([x-source[0],y-source[1],0.])
                    proposed=rotated_box+delta
                    if (np.any(proposed[0,:2]<center[:2]-half[:2]+.01)
                            or np.any(proposed[1,:2]>center[:2]+half[:2]-.01)
                            or any(_overlaps(proposed,other,clearance=.01) for other in occupied)):
                        continue
                    chosen=source+delta;quaternion=rotated['default_ori']
                    current_boxes[key]=proposed
                    break
                if chosen is not None:break
        identity = dict(kind=item['kind'], category=item['category'],
                        category_idx=obj['category_idx'], category_ordinal=item['ordinal'],
                        label=obj.get('label'))
        if chosen is None:
            unresolved.append(identity)
            continue
        result[item['kind']][item['category']][item['ordinal']]['default_pos'] = chosen.tolist()
        result[item['kind']][item['category']][item['ordinal']]['default_ori'] = quaternion
        moves.append(dict(**identity, source_position=source.tolist(), position=chosen.tolist(),
                          source_quaternion=list(obj['default_ori']),quaternion=quaternion))
    receipt = dict(version='fixed_base_clutter_reset_v1', embodiment=embodiment,
                   seed=int(seed), layout=int(layout), moves=moves, unresolved=unresolved)
    print('[EmbodimentLayout] ' + json.dumps(receipt, allow_nan=False), flush=True)
    return result, receipt


def adapt_layout(scene,card,env,*,env_idx,seed,layout):
    scene,receipt=_adapt_clutter(scene,card,env,env_idx=env_idx,seed=seed,layout=layout)
    body=card.get('initialization',{}).get('embodiment')
    if body in EMBODIMENTS:
        from .embodiment_preparation import nodes
        init=card['initialization'];conditions=list(nodes(init.get('postconditions',[])))
        hanging={n['label'] for n,positive in conditions if positive and
                 n.get('kind')=='behavior_functional_match' and n.get('mode')=='mug'}
        settled={n['label'] for n,positive in conditions if positive and n.get('kind')=='object_settled'}
        fixtures={entry['label'] for entry in init.get('scene_fixture',{}).get(
            'by_identity',{}).get(f'{seed}:{layout}',[])}
        for category in scene.get('Rigid',{}).values():
            for obj in category:
                if obj.get('label') in hanging&settled&fixtures:
                    # A hanging mug settles by swinging about its peg. Its
                    # authored pose is not a tabletop rest orientation. Keep
                    # the source's actual hanging + settled handoff conditions,
                    # not the generic displacement-from-spawn rejection.
                    obj['need_check_stable']=False
    if body not in EMBODIMENTS or card['task'].removesuffix('_random')!='pour_liquid_into_cup':
        return scene,receipt
    bottles=[o for o in scene.get('Rigid',{}).get('wuliangye',[])
             if o.get('label')=='bottle']
    fluids=[o for o in scene.get('Fluid',{}).get('wuliangye',[])
            if o.get('label')=='wine' and o['category_idx']==0]
    if len(bottles)!=1 or len(fluids)!=1:return scene,receipt
    bottle,fluid=bottles[0],fluids[0]
    if any(not np.array_equal(o.get('scale',[1.,1.,1.]),[1.,1.,1.])
           for o in (bottle,fluid)):
        return scene,receipt
    if (fluid['default_pos']==bottle['default_pos'] and
            fluid['default_ori']==bottle['default_ori']):return scene,receipt
    # Reuse the source project's tilt-without-pour-birth-clearance fixture:
    # this exact 6072-particle native volume clears the bottle's 112 cooked
    # hulls at its local origin. The old +25.8 mm placement reaches the neck.
    # Random variants change the bottle appearance, not its collision shape.
    # Pose-only initialization: no CCD/particle/count/material changes and
    # no state setters after physics or policy execution begins.
    result=deepcopy(scene)
    target=next(o for o in result['Fluid']['wuliangye'] if o.get('label')=='wine')
    target['default_pos']=deepcopy(bottle['default_pos'])
    target['default_ori']=deepcopy(bottle['default_ori'])
    move=dict(label='wine',reference='bottle',source_position=fluid['default_pos'],
        position=target['default_pos'],quaternion=target['default_ori'],
        repair='native_wuliangye_birth_volume_at_bottle_origin')
    receipt=dict(receipt or dict(version='embodiment_reset_v1',embodiment=body,
                 seed=int(seed),layout=int(layout)),fluid_birth=[move])
    print('[EmbodimentLayout] '+json.dumps(receipt),flush=True)
    return result,receipt
