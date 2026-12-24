"""Read-only cloth material observations, including open-finger interaction.

Keep nearby native faces, not the whole moving mesh. Material co-motion is
geometric evidence, never a claimed particle-contact force measurement.
"""
from collections import deque
import numpy as np

from .temporal import rotation

VERSION = 'native_cloth_material_observation_v2'
LEGACY_VERSION = 'native_cloth_material_observation_v1'
JAW_BOUNDS = [[.07, .17], [-.02, .02], [-.04, .04]]
MAX_OPEN = .30
MAX_DRIFT_M = .015


def intersecting_faces(vertices, triangles, bounds):
    """Native triangle/box intersection; a face need not fit inside a pad."""
    faces = vertices[triangles]
    candidate = np.flatnonzero(((faces.max(1) >= bounds[:, 0]) &
                               (faces.min(1) <= bounds[:, 1])).all(1))
    if not len(candidate):
        return candidate
    faces = faces[candidate] - bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2
    edges = np.roll(faces, -1, axis=1) - faces
    axes = np.concatenate((np.cross(edges[:, 0], edges[:, 1])[:, None],
        np.cross(edges[:, :, None], np.eye(3)[None, None]).reshape(-1, 9, 3)), axis=1)
    projection = np.einsum('nvi,nai->nav', faces, axes)
    radius = np.abs(axes) @ half
    return candidate[~((projection.min(2) > radius) |
                       (projection.max(2) < -radius)).any(1)]


def material_landmarks(vertex_count, triangles, functional, weld_ids=None):
    """Associate material with native named anchors along mesh connectivity.

    No world-space nearest-point reassignment when the shirt deforms. Ties
    retain both native anchors. These are observation identities, not added
    task-success constraints or prescribed grasp positions.
    """
    anchors = {tag: item['id'] for tag, item in functional.items()
               if item.get('id') and all(type(i) is int and 0 <= i < vertex_count
                                         for i in item['id'])}
    if not anchors:
        raise ValueError('Missing native cloth material landmark identities')
    neighbours = [set() for _ in range(vertex_count)]
    for a, b, c in triangles:
        neighbours[a].update((int(b), int(c)))
        neighbours[b].update((int(a), int(c)))
        neighbours[c].update((int(a), int(b)))
    if weld_ids is not None:
        representatives = {}
        for vertex, particle in enumerate(weld_ids):
            other = representatives.setdefault(int(particle), vertex)
            if other != vertex:
                neighbours[vertex].add(other)
                neighbours[other].add(vertex)
    tags, distances = [], []
    for tag, ids in sorted(anchors.items()):
        distance = np.full(vertex_count, np.inf)
        distance[ids] = 0
        queue = deque(ids)
        while queue:
            a = queue.popleft()
            for b in neighbours[a]:
                if distance[b] > distance[a]+1:
                    distance[b] = distance[a]+1
                    queue.append(b)
        tags.append(tag)
        distances.append(distance[triangles].mean(1))
    distances = np.asarray(distances)
    nearest = distances.min(0)
    if not np.isfinite(nearest).all():
        raise ValueError('Unlabelled disconnected native cloth component')
    return {tag: (distance == nearest) for tag, distance in zip(tags, distances)}


def coordinates(relative, rows, side):
    # Same pad-frame conversion as the existing material-following observer;
    # self-contained so old frozen judge packages need no other code updates.
    bounds = np.broadcast_to(JAW_BOUNDS, (len(rows), 3, 2)).copy()
    regions = [r['arms'][side].get('instruction_jaw_region') or
               r['arms'][side].get('installed_jaw_region') for r in rows]
    if all(r is not None for r in regions):
        relative = np.asarray([(p-np.asarray(r['center'])) @ np.asarray(r['rotation'])
                               for p, r in zip(relative, regions)])
        for i, region in enumerate(regions):
            bounds[i, 0] = region['approach_bounds']
            bounds[i, 1] = region['closing_bounds']
    return relative, bounds


def capture(points, triangles, arms, landmarks=None):
    """Preserve native material at measured jaws, irrespective of aperture."""
    points, triangles = np.asarray(points, float), np.asarray(triangles, int)
    if (points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all()
            or triangles.ndim != 2 or triangles.shape[1:] != (3,) or not len(triangles)
            or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError('Missing native material geometry')
    hands = {}
    for side, arm in arms.items():
        if not np.isfinite(arm['open']):
            raise ValueError('Missing measured gripper aperture')
        relative = (points-np.asarray(arm['position'])) @ rotation(arm['quaternion'])
        local, bounds = coordinates(relative[None], [dict(arms=arms)], side)
        selected = intersecting_faces(local[0], triangles, bounds[0])
        faces = triangles[selected]
        ids = np.unique(faces)
        hands[side] = dict(triangles=faces.tolist(), vertex_ids=ids.tolist(),
                           vertices=points[ids].tolist(),
                           landmark_faces={tag: np.flatnonzero(mask[selected]).tolist()
                                           for tag, mask in (landmarks or {}).items()})
    return dict(version=VERSION, hands=hands, landmarks_recorded=landmarks is not None,
                evidence_scope='native_face_jaw_intersection_and_material_comotion_not_contact_force')


def read_object(obj, points, arms, functional=None):
    from .garment_measurements import mesh_triangles
    triangles = getattr(obj, '_instruction_material_triangles', None)
    if triangles is None:
        triangles = mesh_triangles(obj)
        obj._instruction_material_triangles = triangles
    landmarks = getattr(obj, '_instruction_material_landmarks', None)
    if landmarks is None and functional is not None:
        from .garment_measurements import plain
        # Render meshes duplicate vertices at UV/material seams. Particle
        # indexing can be identity (CPU/native imports), so it does not define
        # the garment's material connectivity. Join exact coincident REST
        # vertices for semantic labels only; never weld the live simulation.
        rest = plain(obj.initial_points_positions)
        if rest.shape != (len(points), 3):
            raise ValueError('Native rest mesh differs from observed cloth topology')
        _, weld = np.unique(rest, axis=0, return_inverse=True)
        landmarks = material_landmarks(len(points), triangles, functional,
                                      weld)
        obj._instruction_material_landmarks = landmarks
    return capture(points, triangles, arms, landmarks)



def read(layout, label, state, env_idx=0):
    """Read native cloth without changing physics or adding a policy input."""
    from .garment_measurements import plain
    name = layout.get_instance_name(label=label, env_idx=env_idx)
    if name is None or layout.instance_type_by_env[env_idx].get(name) != 'garment':
        raise ValueError('Expected native garment: '+label)
    obj = layout.get_scene_object(inst_name=name, env_idx=env_idx)
    vertices, *_ = obj.sample_mesh_vertices()
    origin = plain(layout.scene_manager.env_origins[env_idx]).reshape(3)
    functional = layout.get_instance_metadata(inst_name=name, env_idx=env_idx)['passive']['functional']
    return read_object(obj, plain(vertices)-origin, state['arms'], functional)


def observation(state, label):
    return (state.get('instruction_cloth_material', {}).get(label) or
            state.get('garments', {}).get(label, {}).get('instruction_material'))


def matches_landmark(tags, requested):
    # Native top-long assets name both edges of a cuff, e.g. left_sleeve and
    # left_sleeve_below. Both belong to that sleeve; chest/other sleeve do not.
    return any(tag == point or tag == point+'_below' for tag in tags for point in requested)


def finger_carried(local, before, after, side):
    """Predict material carried by the actual moving pad, including aperture.

    Closing a finger can push fabric with a stationary EEF. Do not require
    wrist translation for that operation.
    """
    p, old_bounds = coordinates(local[None], [dict(arms={side: before})], side)
    _, new_bounds = coordinates(local[None], [dict(arms={side: after})], side)
    p = p[0].copy()
    edge = (p[:, 1] >= 0).astype(int)
    p[:, 1] += new_bounds[0, 1, edge]-old_bounds[0, 1, edge]
    region = after.get('instruction_jaw_region') or after.get('installed_jaw_region')
    return p @ np.asarray(region['rotation']).T + region['center'] if region else p


class MaterialTracker:
    """Continuous native-face tracking, independent of action speed/chunks.

    Accumulate displacement while the SAME material remains at a hand. A
    slow interaction is not discarded every four frames. Drop tracks on
    absence or excessive relative drift; never stitch disjoint grasps.
    """
    def __init__(self, label, resolution_m):
        self.label, self.resolution = label, resolution_m
        self.tracks = {}

    def update(self, step, state):
        value = observation(state, self.label)
        if not value or value.get('version') not in (VERSION, LEGACY_VERSION):
            self.tracks.clear()
            return []
        live, best = {}, {}
        for side, arm in state['arms'].items():
            sample = value['hands'][side]
            if value['version'] == LEGACY_VERSION and arm['open'] > MAX_OPEN:
                continue
            vertices = np.asarray(sample['vertices'], float).reshape(-1, 3)
            if not np.isfinite(vertices).all():
                raise ValueError('Nonfinite recorded cloth material')
            pos, rot = np.asarray(arm['position']), rotation(arm['quaternion'])
            local_vertices = (vertices-pos) @ rot
            local_ids = {v: i for i, v in enumerate(sample['vertex_ids'])}
            triangles = np.asarray([[local_ids[v] for v in face] for face in
                                    sample['triangles']], int).reshape(-1, 3)
            pad, bounds = coordinates(local_vertices[None], [state], side)
            selected = intersecting_faces(pad[0], triangles, bounds[0])
            parts = {}
            for tag, faces in sample.get('landmark_faces', {}).items():
                for index in faces:
                    parts.setdefault(index, []).append(tag)
            for index in selected:
                triangle = sample['triangles'][index]
                points, local = vertices[triangles[index]], local_vertices[triangles[index]]
                key = (side, tuple(triangle))
                old = self.tracks.get(key)
                carried_local = (finger_carried(old['local'], old['arm'], arm, side)
                                 if old is not None else local)
                drift = (min(np.linalg.norm(local-old['local'], axis=1).max(),
                             np.linalg.norm(local-carried_local, axis=1).max())
                         if old is not None else 0.)
                if old is None or old['last'] != step-1 or drift > MAX_DRIFT_M:
                    garment = state['garments'][self.label]
                    old = dict(start=step, local=local, points=points, frames=0,
                        arm=arm,
                        garment=dict(points=garment['points'], quaternion=garment['quaternion']))
                    carried_local, drift = local, 0.
                old = dict(old, last=step, frames=old['frames']+1)
                live[key] = old
                if old['frames'] < 3:
                    continue
                moved = points-old['points']
                motion = np.linalg.norm(moved, axis=1)
                predictions = [old['local'] @ rot.T + pos - old['points'],
                               carried_local @ rot.T + pos - old['points']]
                if not any(((motion >= self.resolution) &
                        (np.linalg.norm(carried, axis=1) >= self.resolution) &
                        ((moved*carried).sum(1) > 0)).all() for carried in predictions):
                    continue
                tags = tuple(sorted(parts.get(index, ())))
                identity = (side, tags)
                if identity not in best or old['start'] < best[identity]['control_step_start']:
                    best[identity] = dict(kind='native_cloth_material_comotion', label=self.label,
                        side=side, native_vertex_ids=list(triangle), material_landmarks=list(tags),
                        control_frames=old['frames'], control_step_start=old['start'],
                        control_step_end=step, step=step, material_motion_m=float(motion.min()),
                        material_relative_drift_m=float(drift),
                        garment_start=old['garment'],
                        garment_end={k: state['garments'][self.label][k] for k in ('points', 'quaternion')},
                        contact_force_measured=False)
        self.tracks = live
        return list(best.values())


def directed(spec, evidence, resolution):
    """Direction and named-material interaction belong to the SAME interval."""
    from .garment_measurements import scalars
    label = spec['args']['label']
    before, after = evidence['garment_start'], evidence['garment_end']
    a = scalars(spec, dict(garments={label: before}))
    b = scalars(spec, dict(garments={label: after}))
    if 'garment_axis_delta_m' in a:
        axis = 'xy'.index(spec['name'].split('_by_')[1][0])
        unit = rotation(before['quaternion'])[:, axis]
        point = spec['args']['point_A']
        # Moving the chest toward a stationary sleeve is not moving the
        # requested sleeve. Whole-shirt drift alone doesn't close the gap.
        delta = a['garment_axis_delta_m']
        sign = 1 if delta < a['garment_lower_m'] else -1 if delta > a['garment_upper_m'] else 0
        source = (np.asarray(after['points'][point])-before['points'][point]) @ unit
        return (a['garment_range_violation_m']-b['garment_range_violation_m'] >= resolution
                and sign*source >= resolution)
    if 'garment_line_angle_deg' in a:
        return a['garment_line_angle_deg']-b['garment_line_angle_deg'] >= resolution
    raise ValueError('Missing named cloth action direction')


def witnessed(history, label, *, resolution_m):
    """Compatibility reader; use the same continuous tracker as online scoring."""
    tracker = MaterialTracker(label, resolution_m)
    evidence = []
    for step, state in enumerate(history):
        evidence = tracker.update(step, state)
    return evidence[0] if evidence else None
