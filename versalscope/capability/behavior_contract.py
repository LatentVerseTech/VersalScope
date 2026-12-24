"""Judge-only, opt-in geometric contracts. Never change physics or policy input."""
import math
import numpy as np
from .temporal import rotation, contact_forces, required_window

KINDS = {'behavior_functional_match', 'behavior_turn', 'behavior_planar_motion',
         'behavior_left_of', 'behavior_robot_left', 'behavior_unheld',
         'behavior_orientation_still', 'behavior_orientation_change_required',
         'behavior_relative_xy', 'behavior_rod_crossing'}


def nodes(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from nodes(child)


def validate(spec):
    kind = spec['kind']
    if kind == 'behavior_robot_left':
        return
    if not isinstance(spec.get('label'), str) or not spec['label']:
        raise ValueError('Explicit behavior target required')
    if kind == 'behavior_unheld':
        return
    if kind in ('behavior_turn', 'behavior_functional_match', 'behavior_left_of',
                'behavior_relative_xy', 'behavior_rod_crossing',
                'behavior_orientation_change_required'):
        if not isinstance(spec.get('reference'), str) or spec['reference'] == spec['label']:
            raise ValueError('Distinct behavior reference required')
    if kind == 'behavior_functional_match':
        for key in ('source', 'destination'):
            point = spec[key]
            if (point.get('kind') not in ('functional', 'support') or
                    point.get('type') not in ('active', 'passive') or not point.get('tag')):
                raise ValueError('Explicit native functional/support frame required')
            if 'index' in point and (type(point['index']) is not int or point['index'] < 0):
                raise ValueError('A selected functional frame needs a nonnegative integer index')
        for key in ('distance_m', 'angle_deg'):
            if type(spec.get(key)) not in (int, float) or not math.isfinite(spec[key]) or spec[key] <= 0:
                raise ValueError('Finite positive matching tolerance required')
        if spec.get('mode') not in ('mug', 'plug'):
            raise ValueError('Unknown functional matching contract')
    elif kind == 'behavior_turn':
        if (spec.get('direction') not in (-1, 1) or
                not 0 < spec.get('min_degrees', 0) < spec.get('max_degrees', 0) < 180):
            raise ValueError('Explicit signed, bounded axial turn required')
    elif kind == 'behavior_planar_motion':
        if not 0 < spec.get('tolerance_m', 0) < 1:
            raise ValueError('Explicit planar tolerance required')
    elif kind == 'behavior_orientation_still':
        value = spec.get('tolerance_deg')
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 180:
            raise ValueError('Explicit root-orientation tolerance required')
    elif kind == 'behavior_orientation_change_required':
        axes = np.asarray(spec.get('axes'), float)
        if (axes.ndim != 2 or axes.shape[1:] != (3,) or not len(axes)
                or not np.isfinite(axes).all() or np.any(np.linalg.norm(axes, axis=1) <= 0)):
            raise ValueError('Finite nonzero matching axes required')
        value = spec.get('alignment_tolerance_deg')
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 180:
            raise ValueError('Explicit final axis-alignment tolerance required')
    elif kind == 'behavior_relative_xy':
        low, high = np.asarray(spec.get('min_m'),float), np.asarray(spec.get('max_m'),float)
        if (low.shape != (2,) or high.shape != (2,) or not np.isfinite(np.r_[low,high]).all()
                or np.any(low > high) or spec.get('axes','world') not in ('world','reference')):
            raise ValueError('Explicit finite planar relative bounds required')
    elif kind == 'behavior_left_of':
        if not 0 <= spec.get('clearance_m', -1) < 1:
            raise ValueError('Explicit left-edge clearance required')
        if type(spec.get('axis', 0)) is not int or spec.get('axis', 0) not in (0, 1):
            raise ValueError('A tabletop edge relation uses world X or Y')
        if type(spec.get('lateral_overlap', False)) is not bool:
            raise ValueError('Lateral overlap must be explicit boolean')
    elif kind == 'behavior_rod_crossing':
        for field in ('local_endpoints', 'reference_endpoints'):
            points = np.asarray(spec.get(field), float)
            if (points.shape != (2, 3) or not np.isfinite(points).all()
                    or np.linalg.norm(points[1]-points[0]) <= 0):
                raise ValueError('Two distinct native rod endpoints required')
        for field in ('label_interval', 'reference_interval'):
            interval = np.asarray(spec.get(field), float)
            if (interval.shape != (2,) or not np.isfinite(interval).all()
                    or not 0 <= interval[0] < interval[1] <= 1):
                raise ValueError('Explicit rod crossing interval required')
        for field in ('min_crossing_deg', 'max_tilt_deg'):
            value = spec.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 90:
                raise ValueError('Finite rod relationship angle required')


def frame_requests(card):
    result = set()
    for s in nodes(card):
        if s.get('kind') == 'behavior_functional_match':
            for label, key in ((s['label'], 'source'), (s['reference'], 'destination')):
                p = s[key]
                result.add((label, p['kind'], p['type'], p['tag']))
        if s.get('kind') == 'native':
            args = s.get('args', {})
            name = s.get('name')
            if name == 'is_functional_point_lower_than_root_point':
                result.add((args['label'], 'functional', args.get('point_type', 'passive'), args['point']))
            elif name == 'is_AB_xy_distance_within_threshold' and args.get('A_functional_point'):
                result.add((args['label_A'], 'functional', args.get('A_point_type', 'passive'), args['A_functional_point']))
            elif name == 'is_axis_aligned':
                for side in ('A', 'B'):
                    if args.get('functional_point_'+side):
                        result.add((args['label_'+side], 'functional',
                                    args.get('functional_point_'+side+'_type', 'passive'), args['functional_point_'+side]))
    return sorted(result)


def read_frames(layout, requests, env_idx=0):
    """Read the native transformed metadata frames, including ALL hooks."""
    result = {}
    for label, kind, role, tag in requests:
        name = layout.get_instance_name(label=label, env_idx=env_idx)
        if name is None:
            raise ValueError('Missing functional-frame object: ' + label)
        config = layout.get_instance_metadata(inst_name=name, env_idx=env_idx)
        values = getattr(layout, 'get_' + kind + '_points')(
            tag=tag, type=role, config=config, ret='list', obj_name=name, env_idx=env_idx)
        if kind == 'support':
            if values is None:
                raise ValueError('Malformed native support frames')
            values = values[0]
        arr = np.asarray(values, float)
        if arr.ndim != 2 or arr.shape[1:] != (7,) or not len(arr) or not np.isfinite(arr).all():
            raise ValueError(f'Missing finite native frames: {label}/{tag}')
        for pose in arr:
            rotation(pose[3:])
        result.setdefault(label, {})[f'{kind}/{role}/{tag}'] = arr.tolist()
    return result


def measure(spec, state, initial):
    kind = spec['kind']
    if kind == 'behavior_robot_left':
        delta = np.asarray(initial['arms']['left']['position']) - initial['arms']['right']['position']
        return bool(delta[0] < -.05), dict(left_minus_right_x_m=float(delta[0]))
    label = spec['label']
    if kind == 'behavior_rod_crossing':
        # Geometry only: callers separately require actual object-to-object
        # support. A projected crossing must never stand in for real contact.
        def segment(name, endpoints):
            obj = state['objects'][name]
            return np.asarray(endpoints, float) @ rotation(obj['quaternion']).T + obj['position']
        a = segment(label, spec['local_endpoints'])
        b = segment(spec['reference'], spec['reference_endpoints'])
        u, v = a[1]-a[0], b[1]-b[0]
        lengths = np.array([np.linalg.norm(u), np.linalg.norm(v)])
        tilts = np.degrees(np.arcsin(np.clip(np.abs([u[2], v[2]])/lengths, 0, 1)))
        projected = np.array([np.linalg.norm(u[:2]), np.linalg.norm(v[:2])])
        evidence = dict(tilt_deg=tilts.tolist(), evidence_scope='rod_segment_geometry_not_contact')
        if np.any(projected <= 1e-10):
            return False, dict(evidence, reason='vertical_rod')
        angle = math.degrees(math.acos(np.clip(abs(np.dot(u[:2], v[:2]))/np.prod(projected), 0, 1)))
        evidence['crossing_deg'] = angle
        if angle < spec['min_crossing_deg'] or np.any(tilts > spec['max_tilt_deg']):
            return False, evidence
        # a0 + t*u = b0 + s*v; fractions refer to each full native rod.
        fractions = np.linalg.solve(np.column_stack([u[:2], -v[:2]]), b[0, :2]-a[0, :2])
        limits = np.asarray([spec['label_interval'], spec['reference_interval']])
        passed = np.all(fractions >= limits[:, 0]) and np.all(fractions <= limits[:, 1])
        return bool(passed), dict(evidence, crossing_fractions=fractions.tolist())
    if kind == 'behavior_unheld':
        values = {side: float(contact_forces(state, side, label).min()) for side in ('left', 'right')}
        return all(v < .1 for v in values.values()), dict(bilateral_force_n=values)
    if kind == 'behavior_planar_motion':
        delta = np.asarray(state['objects'][label]['position']) - initial['objects'][label]['position']
        return bool(np.all(abs(delta[:2]) <= spec['tolerance_m'])), dict(xy_displacement_m=delta[:2].tolist())
    if kind == 'behavior_orientation_still':
        before = rotation(initial['objects'][label]['quaternion'])
        after = rotation(state['objects'][label]['quaternion'])
        degrees = float(np.degrees(np.arccos(np.clip((np.trace(before.T @ after)-1)/2, -1, 1))))
        return degrees <= spec['tolerance_deg'], dict(root_rotation_deg=degrees,
            evidence_scope='rigid_root_orientation_not_articulated_lid_joint')
    if kind == 'behavior_orientation_change_required':
        before = rotation(initial['objects'][label]['quaternion'])
        reference = rotation(initial['objects'][spec['reference']]['quaternion'])
        after = rotation(state['objects'][label]['quaternion'])
        axes = np.asarray(spec['axes'], float)
        axes = axes / np.linalg.norm(axes, axis=1)[:, None]
        initial_angles = np.degrees(np.arccos(np.clip(np.sum(
            (axes @ before.T) * (axes @ reference.T), axis=1), -1., 1.)))
        required = max(0., float(initial_angles.max()) - spec['alignment_tolerance_deg'])
        turned = float(np.degrees(np.arccos(np.clip((np.trace(before.T @ after)-1)/2, -1., 1.))))
        # This is the necessary target turn implied by the existing initial
        # mismatch and final matching tolerance, not a new fixed angle. The
        # reference may move; final alignment is a separate goal predicate.
        return turned + 1e-7 >= required, dict(root_rotation_deg=turned,
            initial_axis_mismatch_deg=initial_angles.tolist(), required_rotation_deg=required,
            evidence_scope='target_self_rotation_from_initial_mismatch_not_reference_immobility')
    if kind == 'behavior_relative_xy':
        delta = np.asarray(state['objects'][label]['position'])-state['objects'][spec['reference']]['position']
        if spec.get('axes','world') == 'reference':
            delta = rotation(state['objects'][spec['reference']]['quaternion']).T @ delta
        if not np.isfinite(delta).all():
            raise ValueError('Nonfinite relative object position')
        return bool(np.all(delta[:2] >= spec['min_m']) and np.all(delta[:2] <= spec['max_m'])), dict(
            delta_xy_m=delta[:2].tolist(),evidence_scope='planar_relation_without_hidden_height_ceiling')
    if kind == 'behavior_turn':
        def yaw(s):
            relative = rotation(s['objects'][spec['reference']]['quaternion']).T @ rotation(s['objects'][label]['quaternion'])
            v = relative[:, 0]
            if np.linalg.norm(v[:2]) < .5:
                raise ValueError('Turn axis projection is degenerate')
            return math.atan2(v[1], v[0])
        diff = yaw(state) - yaw(initial)
        signed = math.degrees(math.atan2(math.sin(diff), math.cos(diff)))
        progress = signed * spec['direction']
        return spec['min_degrees'] <= progress <= spec['max_degrees'], dict(signed_turn_deg=signed)
    if kind == 'behavior_left_of':
        def world_vertices(s, name):
            obj = s['objects'][name]
            points = np.asarray(s['native_rigid_bbox_vertices'][name], float)
            if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
                raise ValueError('Missing native bounding vertices')
            return points @ rotation(obj['quaternion']).T + obj['position']
        # Backwards-compatible default: native ARX left is -X. An explicit
        # axis=1 selects the robot-facing (-Y) side of a visible reference.
        # Optional lateral overlap distinguishes "directly in front" from
        # an object far away on a diagonal; no centre waypoint is prescribed.
        a = world_vertices(state, label)
        b = world_vertices(state, spec['reference'])
        axis = spec.get('axis', 0)
        gap = float(b[:, axis].min() - a[:, axis].max())
        ok = gap >= spec['clearance_m']
        evidence = {('left_edge_gap_m' if axis == 0 else 'front_edge_gap_m'): gap}
        if spec.get('lateral_overlap', False):
            other = 1 - axis
            overlap = float(min(a[:, other].max(), b[:, other].max())
                            - max(a[:, other].min(), b[:, other].min()))
            ok = ok and overlap >= 0
            evidence['lateral_overlap_m'] = overlap
        return ok, evidence
    if kind == 'behavior_functional_match':
        def frames(label, p):
            a = np.asarray(state['behavior_functional_frames'][label][f'{p["kind"]}/{p["type"]}/{p["tag"]}'], float)
            if a.ndim != 2 or a.shape[1:] != (7,) or not len(a) or not np.isfinite(a).all():
                raise ValueError('Missing functional-pair observations')
            if 'index' in p:
                index = p['index']
                if not 0 <= index < len(a):
                    raise ValueError('Selected functional frame is absent from the native asset')
                return [(index, a[index])]
            return list(enumerate(a))
        candidates = []
        for i, a in frames(label, spec['source']):
            ra = rotation(a[3:])
            for j, b in frames(spec['reference'], spec['destination']):
                rb = rotation(b[3:])
                delta = a[:3] - b[:3]
                # Plug insertion depth is a separate native condition. Test
                # the actual socket's lateral position, not the whole strip.
                distance = float(np.linalg.norm(delta[:2] if spec['mode'] == 'plug' else delta))
                # Both tests refer to THIS SAME hook/socket, never hook zero.
                cos_x = abs(float(ra[:, 0] @ rb[:, 0]))
                cos_z = float(ra[:, 2] @ rb[:, 2])
                if spec['mode'] == 'plug':
                    cos_z = abs(cos_z)  # Insertion frames may use opposing normals.
                angles = [math.degrees(math.acos(np.clip(v, -1, 1))) for v in (cos_x, cos_z)]
                passed = distance <= spec['distance_m'] and max(angles) <= spec['angle_deg']
                candidates.append(dict(source=i, destination=j, distance_m=distance,
                                       distance_axes='xy' if spec['mode'] == 'plug' else 'xyz',
                                       axis_angles_deg=angles, passed=bool(passed)))
        return any(x['passed'] for x in candidates), dict(pairs=candidates)
    raise ValueError('Unsupported behavior measurement')


class InvalidHandoff(ValueError):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__('invalid_initialization: explicit handoff requirements failed')


def validate_handoff(card, validator):
    spec = card.get('handoff_contract')
    if spec is None:
        return
    if (spec.get('version') != 1 or not isinstance(spec.get('required'), list) or
            not spec['required'] or not isinstance(spec.get('description'), str)):
        raise ValueError('Explicit, nonempty handoff contract required')
    for check in spec['required']:
        validator(check)
        # Initial checks cannot rely on an unobserved stability window or gain
        # credit from policy actions that have not happened yet.
        if required_window(check):
            raise ValueError('Handoff contract must use current-state predicates')


def check_handoff(card, initial, predicate, evaluator, history, preparation_initial=None):
    required = card['handoff_contract']['required']
    # A prepared pickup clears the support it rested on BEFORE preparation.
    # Other handoff predicates keep their policy-start reference; preparation
    # must not prefill the policy's history or displacement baseline.
    checks = [evaluator(c, initial,
                        preparation_initial if preparation_initial is not None and
                        c.get('kind') == 'extension_clear_of_initial_support' else initial,
                        predicate, history) for c in required]
    result = dict(scope='explicit_handoff_requirements_not_policy_credit', skipped=False,
                  description=card['handoff_contract']['description'], required_frames=1,
                  history_frames=len(history), child_passed=[bool(v) for v, _ in checks],
                  measured=[v for _, v in checks], passed=all(v for v, _ in checks))
    if not result['passed']:
        raise InvalidHandoff(result)
    return result
