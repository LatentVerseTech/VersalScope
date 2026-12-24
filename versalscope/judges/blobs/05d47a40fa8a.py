"""Frozen initial scenes, applied BEFORE native scene construction.

Version1 changes poses only. Version2 additionally declares an explicit native
particle CCD option for numerical diagnostics. Neither is a policy-time setter;
a fixture definition is not physical admission.
"""
from copy import deepcopy
import math
import re


def canonical_pose(source_scene, target_scene, label):
    """Propose one shared operating pose, retaining each layout's other objects.

    Only identical assets may use this non-random target pose. This is not a
    physical qualification or a claim of target-position generalization.
    """
    def find(scene):
        found = [(kind, obj) for kind in ('Rigid', 'Geometry', 'Articulation')
                 for group in scene.get(kind, {}).values() for obj in group
                 if obj.get('label') == label]
        if len(found) != 1:
            raise ValueError('Canonical fixture needs one exact native object')
        return found[0]
    kind, obj = find(source_scene)
    other_kind, other = find(target_scene)
    keys = ('category', 'category_idx', 'scale', 'physics', 'visual', 'qpos')
    if kind != other_kind or any(obj.get(k) != other.get(k) for k in keys):
        raise ValueError('Canonical fixture requires identical asset, scale and physics')
    return dict(label=label, position=deepcopy(obj['default_pos']),
                quaternion=deepcopy(obj['default_ori']))


def anchored_proposal(source_scene, target_scene, source_pose, anchor):
    """Offline pose proposal in the NEW native anchor frame, not admission.

    Instance IDs may change within the same metric category/physics contract.
    That is recorded explicitly, never interpreted as collision equivalence.
    Every new identity still requires native settling and holding checks.
    """
    import numpy as np
    from .retarget_recording import transform, pose_vector, rigid_signature
    label = source_pose['label']
    if label == anchor or set(source_pose) != {'label', 'position', 'quaternion'}:
        raise ValueError('One movable fixture and a distinct unchanged anchor required')
    changes = []
    for name in (label, anchor):
        sk, sv = rigid_signature(source_scene, name)
        tk, tv = rigid_signature(target_scene, name)
        if sk != tk or any(sv[k] != tv[k] for k in ('category', 'scale', 'physics')):
            raise ValueError('Anchored proposal requires the same metric category/physics contract')
        if sv['category_idx'] != tv['category_idx']:
            changes.append(dict(label=name, source=sv['category_idx'], target=tv['category_idx']))
    def pose(scene):
        matches = [o for kind in ('Rigid', 'Geometry') for group in scene.get(kind, {}).values()
                   for o in group if o.get('label') == anchor]
        if len(matches) != 1:
            raise ValueError('One exact native anchor required')
        return dict(position=matches[0]['default_pos'], quaternion=matches[0]['default_ori'])
    relative = np.linalg.inv(transform(pose(source_scene))) @ transform(source_pose)
    vector = pose_vector(transform(pose(target_scene)) @ relative)
    return (dict(label=label, position=vector[:3], quaternion=vector[3:]),
            dict(anchor=anchor, fixture=label, asset_instance_changes=changes,
                 relative_transform=relative.tolist(), physical_validated=False,
                 scope='offline_pose_proposal_requires_native_settling_and_holding'))


def validate(card):
    fixture = card.get('initialization', {}).get('scene_fixture')
    if fixture is None:
        return
    init = card['initialization']
    settle = init.get('scene_settle_steps', 0)
    if type(settle) is not int or not 0 <= settle <= 2000:
        raise ValueError('Initial scene settling must be a bounded number of native physics steps')
    if fixture.get('version') == 3:
        if (card.get('score_scope')!='custom_subtask' or init.get('kind') not in ('native_reset','native_prefix','native_checkpoint','synthesized')
                or set(fixture)!={'version','provenance','by_identity'} or not fixture.get('provenance')
                or not fixture.get('by_identity')):
            raise ValueError('Appearance fixture requires explicit native identities and custom scope')
        if init['kind']=='native_prefix' and set(fixture['by_identity'])!=set(init.get('by_identity',{})):
            raise ValueError('Appearance and preparation identities must match')
        for identity,appearance in fixture['by_identity'].items():
            if (not re.fullmatch(r'\d+:\d+',identity) or set(appearance)!={'room','table','source'}
                    or not re.fullmatch(r'Simple_Room_[A-Za-z0-9_]+',appearance['room'])
                    or not re.fullmatch(r'material_\d{4}',appearance['table'])):
                raise ValueError('Appearance fixture changes room/table defaults only')
            source=appearance['source']
            if (set(source)!={'task','seed','layout'} or not re.fullmatch(r'[A-Za-z0-9_]+_random',source['task'])
                    or any(type(source[k]) is not int or source[k]<0 for k in ('seed','layout'))):
                raise ValueError('Explicit original random donor identity required')
        return
    if (card.get('score_scope') != 'custom_subtask'
            or init.get('kind') not in ('native_prefix', 'native_reset', 'native_checkpoint', 'synthesized')
            or not (True if init.get('kind') == 'native_checkpoint' else
                    init.get('postconditions') if init.get('kind') != 'native_reset'
                    else card.get('handoff_contract', {}).get('required'))
            or not fixture.get('provenance')):
        raise ValueError('Scene fixture requires custom scope, native preparation and admission checks')
    required = {'version', 'provenance', 'by_identity'}
    version = fixture.get('version')
    if version == 2:
        required.add('particle_ccd')
        ccd = fixture.get('particle_ccd')
        if (not isinstance(ccd, dict) or not ccd or
                any(not isinstance(k, str) or not k or type(v) is not bool for k,v in ccd.items())):
            raise ValueError('Explicit fluid-label to boolean CCD mapping required')
    if set(fixture) != required or version not in (1, 2):
        raise ValueError('Unknown scene fixture contract')
    if init['kind'] == 'native_prefix':
        expected_identities = set(init.get('by_identity', {}))
    elif init['kind'] == 'native_checkpoint' and 'layout_ids_by_seed' not in card:
        # A measured synthesis checkpoint is bound to its source task/layout
        # by restore(), not a benchmark layout sweep. Keep its fixture keys;
        # apply_layout() still selects the exact requested seed/layout below.
        expected_identities = set(fixture['by_identity'])
    else:
        expected_identities = {f'{seed}:{layout}' for seed, layouts in card['layout_ids_by_seed'].items()
                               for layout in layouts}
    if not fixture['by_identity'] or set(fixture['by_identity']) != expected_identities:
        raise ValueError('Fixture and preparation identities must match exactly')
    for identity, poses in fixture['by_identity'].items():
        if not re.fullmatch(r'\d+:\d+', identity) or not isinstance(poses, list) or not poses:
            raise ValueError('Explicit seed/layout and nonempty fixture poses required')
        labels = set()
        for pose in poses:
            if set(pose) != {'label', 'position', 'quaternion'}:
                raise ValueError('Fixtures may change poses only, not assets, physics or joints')
            label = pose['label']
            if not isinstance(label, str) or not label or label in labels:
                raise ValueError('Unique fixture object labels required')
            labels.add(label)
            p, q = pose['position'], pose['quaternion']
            if (not isinstance(p, list) or not isinstance(q, list) or len(p) != 3 or len(q) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in p+q)
                    or abs(sum(v*v for v in q)-1) > 1e-5):
                raise ValueError('Finite metric positions and unit wxyz quaternion required')


def apply_layout(scene, card, *, task, seed, layout):
    fixture = card.get('initialization', {}).get('scene_fixture')
    if fixture is None:
        return scene
    validate(card)
    if card['task'] != task:
        raise ValueError('Scene fixture task mismatch')
    identity = f'{seed}:{layout}'
    if identity not in fixture['by_identity']:
        raise ValueError('No fixture for this exact seed/layout')
    result = deepcopy(scene)
    if fixture['version']==3:
        appearance=fixture['by_identity'][identity]
        # Original assets are referenced before native scene construction. No
        # object/pose/physics or runtime state setter is involved.
        result['Room']['default']=appearance['room']
        result['Table']['default']=appearance['table']
        return result
    objects = {}; kinds = {}
    for kind in ('Rigid', 'Geometry', 'Articulation', 'Fluid', 'Garment'):
        for instances in result.get(kind, {}).values():
            for obj in instances:
                label = obj.get('label')
                if not label:
                    continue  # Unlabelled native random clutter stays untouched.
                if label in objects:
                    raise ValueError('Ambiguous scene object label')
                objects[label] = obj
                kinds[label] = kind
    for pose in fixture['by_identity'][identity]:
        if pose['label'] not in objects:
            raise ValueError('Fixture requires an existing native scene object')
    # Parent transforms preserve a fluid's relative pose unless that fluid has
    # its own explicit initial-volume pose. Apply that override last, independent
    # of JSON list order. No particle data exist at this construction stage.
    for pose in sorted(fixture['by_identity'][identity],key=lambda p:kinds[p['label']]=='Fluid'):
        obj = objects[pose['label']]
        # Native fluids store an explicit supporting parent and an initial root
        # transform. Preserve that relative transform BEFORE particles exist.
        # No particle positions or fluid parameters are changed at runtime.
        children = [child for group in result.get('Fluid', {}).values() for child in group
                    if child.get('relative_plane') == pose['label']]
        if children:
            import numpy as np
            from .temporal import rotation
            from .engine import qmul, qnorm
            old_q = qnorm(obj['default_ori'])
            dq = qmul(pose['quaternion'], [old_q[0], *(-old_q[1:])])
            matrix = rotation(dq)
            for child in children:
                child['default_pos'] = (np.asarray(pose['position']) + matrix @ (
                    np.asarray(child['default_pos']) - np.asarray(obj['default_pos']))).tolist()
                child['default_ori'] = qmul(dq, child['default_ori']).tolist()
        # Garment fixtures change only the asset's root BEFORE construction.
        # The mesh starts in its native unfolded rest shape; all subsequent
        # folds must be produced by real arm/contact physics. No vertex or
        # simulation-state setter is used here.
        obj['default_pos'] = list(pose['position'])
        obj['default_ori'] = list(pose['quaternion'])
        # This declared reset may legitimately be below the tabletop (e.g.
        # bottles already inside the floor-standing bin). Preserve the native
        # 5 cm fall margin, but reference that declared height, not the table.
        # This is private reset bookkeeping, not a physics or policy override.
        obj['_capability_initial_height_m'] = float(pose['position'][2])
    for label, enabled in fixture.get('particle_ccd', {}).items():
        if kinds.get(label) != 'Fluid':
            raise ValueError('Particle CCD can only target a named native Fluid object')
        objects[label].setdefault('physics', {}).setdefault('particle_system', {})['enable_ccd'] = enabled
    return result
