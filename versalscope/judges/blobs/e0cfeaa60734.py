"""Opt-in, judge-only predicates for the generalization extension.

Installed only in the new suite's process/package snapshot. No simulator,
controller, observation-to-policy or currently running benchmark is modified.
"""
import math
from importlib import import_module
import numpy as np

KINDS = {'extension_push', 'extension_no_pinch', 'extension_no_hand_contact', 'extension_block_motion',
         'extension_inner_grip', 'extension_no_outer_pinch',
         'extension_bimanual_squeeze',
         'extension_downward_press', 'extension_right_end_raised',
         'extension_region', 'extension_size',
         'extension_table', 'extension_table_supported', 'extension_horizontal',
         'generalization_supported_by',
         'extension_clear_of_initial_support', 'extension_clear_of_table',
         'extension_clear_of_object',
         'extension_tool_contact_event', 'extension_turn', 'extension_object_still_history',
         'extension_under_support'}


def capability_module(name):
    # The native supervisor imports `capability`, while the simulator imports
    # `scripts.RoboDojo.capability`. Patch the package that actually loaded this
    # extension, not a second copy of engine that its caller never uses.
    package = (__package__ if __package__ == 'capability' or __package__.endswith('.capability')
               else 'versalscope.capability')
    return import_module(package + '.' + name)


def nodes(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from nodes(child)


def bounds(state, label):
    rotation = capability_module('temporal').rotation
    obj = state['objects'][label]
    vertices = np.asarray(state['native_rigid_bbox_vertices'][label], float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Missing finite native bounding geometry: ' + label)
    points = vertices @ rotation(obj['quaternion']).T + np.asarray(obj['position'])
    return points.min(axis=0), points.max(axis=0)


def validate(spec):
    kind = spec['kind']
    if kind == 'generalization_supported_by':
        return capability_module('physical_evidence').validate_supported(spec)
    if not isinstance(spec.get('label'), str) or not spec['label']:
        raise ValueError('Extension predicate requires a target label')
    numeric = []
    if kind == 'extension_no_hand_contact':
        if 'side' in spec and spec['side'] not in ('left', 'right'):
            raise ValueError('Contact side must name a native hand')
        numeric = ['contact_force_n']
    elif kind in ('extension_inner_grip', 'extension_no_outer_pinch', 'extension_bimanual_squeeze'):
        allowed_current = kind == 'extension_no_outer_pinch' and spec.get('window_steps') == 0
        if type(spec.get('window_steps')) is not int or not (allowed_current or 3 <= spec['window_steps'] <= 128):
            raise ValueError('Contact mode requires a bounded observation window')
        if kind != 'extension_bimanual_squeeze' and spec.get('side') not in ('left', 'right'):
            raise ValueError('Internal grip requires the named native X5 hand')
        numeric = ['contact_force_n']
    elif kind in ('extension_under_support', 'extension_downward_press'):
        if (not isinstance(spec.get('sides'), list) or not spec['sides'] or
                len(set(spec['sides'])) != len(spec['sides']) or
                not set(spec['sides']) <= {'left', 'right'}):
            raise ValueError('Under-support requires named robot hands')
        if type(spec.get('window_steps')) is not int or not 3 <= spec['window_steps'] <= 128:
            raise ValueError('Under-support requires a bounded support window')
        if 'require_current_contact' in spec and type(spec['require_current_contact']) is not bool:
            raise ValueError('Current support requirement must be an explicit boolean')
        numeric = ['min_upward_force_n' if kind == 'extension_under_support' else 'min_downward_force_n']
    elif kind == 'extension_right_end_raised':
        axis = np.asarray(spec.get('long_axis_local'), float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis),1.):
            raise ValueError('Raised end requires the native board longitudinal axis')
        if spec.get('direction', 1) not in (-1, 1):
            raise ValueError('Raised end direction must be +1 (right) or -1 (left)')
        numeric = ['min_tilt_deg']
    elif kind == 'extension_block_motion':
        if type(spec.get('window_steps')) is not int or not 3 <= spec['window_steps'] <= 128:
            raise ValueError('Blocking needs a bounded contact/stopping observation window')
        fraction = spec.get('min_contact_fraction')
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError('Blocking needs a finite observed contact fraction')
        numeric = ['contact_force_n', 'max_xy_drift_m']
    elif kind in ('extension_push', 'extension_no_pinch'):
        if spec.get('side') not in ('left', 'right'):
            raise ValueError('Explicit pushing arm required')
        # Native X5 joint7/joint8 translate along +/-Y of link6, which is the
        # measured EEF link. This suite does not generalize that frame to other robots.
        if spec.get('jaw_axis_eef') != [0, 1, 0]:
            raise ValueError('Explicit native ARX link6 jaw axis required')
        numeric = ['contact_force_n']
        if kind=='extension_no_pinch' and 'window_steps' in spec:
            if type(spec['window_steps']) is not int or not 3<=spec['window_steps']<=128:
                raise ValueError('Explicit bounded sustained-pinch window required')
        if kind == 'extension_push':
            if type(spec.get('window_steps')) is not int or not 3 <= spec['window_steps'] <= 128:
                raise ValueError('Explicit contact-motion window required')
            motion = spec.get('motion', 'translation')
            if motion in ('translation', 'rolling'):
                if 'min_contact_rotation_deg' in spec:
                    raise ValueError('Translation cannot contain an angular threshold')
                numeric += ['min_contact_motion_m', 'min_displacement_m']
                if motion == 'rolling':
                    axis = np.asarray(spec.get('roll_axis_local'), float)
                    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1.):
                        raise ValueError('Rolling needs the declared cylinder axis')
                    numeric += ['min_roll_deg']
            elif motion in ('planar_rotation', 'tilting'):
                if any(k in spec for k in ('min_contact_motion_m', 'min_displacement_m')):
                    raise ValueError('In-place rotation cannot require translation')
                numeric += ['min_contact_rotation_deg']
            else:
                raise ValueError('Unknown contact-associated pushing motion')
            if ('impulse_followup_steps' in spec and
                    (type(spec['impulse_followup_steps']) is not int or
                     not 0 <= spec['impulse_followup_steps'] <= spec['window_steps'])):
                raise ValueError('Post-contact evidence must fit the declared short observation window')
    elif kind == 'extension_region':
        if spec.get('mode') not in ('inside', 'beside') or not spec.get('reference'):
            raise ValueError('Explicit inside/beside receptacle required')
        numeric = ['margin_m', 'max_gap_m']
        if 'vertical_extent' in spec and (spec['mode']!='inside' or
                spec['vertical_extent']!='bottom_below_rim' or spec.get('approach')):
            raise ValueError('Open-container extent must explicitly require the bottom below its rim')
        if 'approach' in spec and type(spec['approach']) is not bool:
            raise ValueError('Approach-region flag must be explicit boolean')
        if 'object_geometry' in spec and (spec['mode']!='inside' or
                spec['object_geometry']!='collision_support_vertices'):
            raise ValueError('Explicit native collision geometry is supported for containment only')
        if 'opening_clearance_m' in spec:
            value=spec['opening_clearance_m']
            if (spec['mode']!='inside' or type(value) not in (int,float) or
                    not math.isfinite(value) or value<0):
                raise ValueError('Finite nonnegative explicit containment clearance required')
        if 'opening_polygon_xy' in spec:
            from scipy.spatial import ConvexHull
            polygon=np.asarray(spec['opening_polygon_xy'],float)
            if spec['mode']!='inside' or polygon.shape!=(4,2) or not np.isfinite(polygon).all():
                raise ValueError('Four finite native box-opening vertices required')
            if ConvexHull(polygon).volume<=0:
                raise ValueError('Nondegenerate native opening required')
    elif kind == 'extension_size':
        labels = spec.get('label_list', [])
        if len(labels) < 2 or len(set(labels)) != len(labels) or spec['label'] not in labels:
            raise ValueError('Unique size-comparison objects required')
        if spec.get('which') not in ('smallest', 'largest'):
            raise ValueError('Explicit size extreme required')
        numeric = ['min_height_difference_m']
        if 'exclude_initial_leftmost' in spec and type(spec['exclude_initial_leftmost']) is not bool:
            raise ValueError('Explicit frozen exclusion required')
    elif kind in ('extension_table', 'extension_object_still_history'):
        numeric = ['tolerance_m']
    elif kind == 'extension_table_supported':
        numeric = ['tolerance_m', 'min_upward_force_n']
        if (type(spec.get('window_steps')) is not int or
                not (spec['window_steps'] == 0 or 3 <= spec['window_steps'] <= 128)):
            raise ValueError('Table support needs current-frame 0 or a 3..128-step placement window')
    elif kind == 'extension_horizontal':
        numeric = ['tolerance_deg']
    elif kind in ('extension_clear_of_initial_support','extension_clear_of_table','extension_clear_of_object'):
        numeric = ['min_clearance_m']
        if kind=='extension_clear_of_object' and (not isinstance(spec.get('reference'),str)
                or not spec['reference'] or spec['reference']==spec['label']):
            raise ValueError('Named separation requires a distinct support object')
    elif kind == 'extension_tool_contact_event':
        capability_module('physical_evidence').validate_pair(spec)
        if 'contact_region' in spec:
            capability_module('contact_regions').validate(spec)
    elif kind == 'extension_turn':
        bounded = dict(spec,kind='behavior_turn')
        if spec.get('max_degrees', 0) is None:
            bounded['max_degrees'] = 179.
        capability_module('behavior_contract').validate(bounded)
    else:
        raise ValueError('Unknown extension predicate')
    for key in numeric:
        x = spec.get(key)
        if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
            raise ValueError('Positive finite threshold required: ' + key)


def finger_contact(spec, state):
    """Separate parallel pushing forces from opposing jaw-clamping forces.

    Uses native pair-force vectors and the measured link6 frame. Two contacts
    alone are not a pinch; tangential/common pushing force is not opposed.
    This remains force evidence at the recorded physics instant, not intent.
    """
    temporal = capability_module('temporal')
    magnitudes = temporal.contact_forces(state, spec['side'], spec['label'])
    forces = np.asarray(state['contacts']['pairs'][spec['side']][spec['label']], float)
    axis = temporal.rotation(state['arms'][spec['side']]['quaternion']) @ np.asarray(spec['jaw_axis_eef'])
    projected = forces @ axis
    threshold = spec['contact_force_n']
    opposing = bool(projected[0]*projected[1] < 0 and np.min(np.abs(projected)) >= threshold)
    return bool(np.max(magnitudes) >= threshold), opposing, dict(
        jaw_axis_force_n=projected.tolist(), opposing_jaw_contact=opposing)


def signed_jaw_forces(state, side, label):
    """X5 forces ON each finger, ordered by the actual body binding.

    Native joint7/link7 lies on +Y of link6; joint8/link8 on -Y. Outside
    pinching therefore produces (+, -), expansion against inner walls (-, +).
    Merely opposing forces cannot distinguish these two operations. Never
    infer the order from a dict or silently apply this convention to another
    robot. These are private judge readings, not additional policy inputs.
    """
    temporal = capability_module('temporal')
    temporal.contact_forces(state, side, label)
    paths = state['contacts'].get('bindings', {}).get(side, {}).get(label, {}).get('fingers', [])
    names = [p.rsplit('/', 1)[-1] for p in paths]
    if names != ['link7', 'link8']:
        raise ValueError('Signed grip mode requires native X5 link7/link8 contact order')
    axis = temporal.rotation(state['arms'][side]['quaternion'])[:, 1]
    return np.asarray(state['contacts']['pairs'][side][label], float) @ axis


def grip_mode(spec, state, history):
    count = spec['window_steps'] + 1
    exclusion = spec['kind'] == 'extension_no_outer_pinch'
    if not exclusion and (history is None or len(history) < count):
        return False, dict(required_frames=count, available_frames=len(history or []))
    label, threshold = spec['label'], spec['contact_force_n']
    window = (history or [state])[-count:]
    # A missing observer is an error, never evidence of an ungrasped object.
    if spec['kind'] in ('extension_inner_grip', 'extension_no_outer_pinch'):
        forces = np.asarray([signed_jaw_forces(row, spec['side'], label) for row in window])
        inside = (forces[:, 0] <= -threshold) & (forces[:, 1] >= threshold)
        outside = (forces[:, 0] >= threshold) & (forces[:, 1] <= -threshold)
        # Match the existing current-observation no-pinch contract. A brief
        # outside grasp must not be forgiven by a later internal grasp.
        passed = (bool(inside[-1]) and float(inside.mean()) >= .5) if not exclusion else not (
            bool(outside[-1]))
        return passed, dict(jaw_axis_force_n=forces[-1].tolist(),
            inner_contact_fraction=float(inside.mean()), outer_contact_fraction=float(outside.mean()),
            evidence_scope='signed_native_X5_finger_reactions_not_generic_bilateral_contact')
    inward = []
    temporal = capability_module('temporal')
    for row in window:
        # Measure opposing TARGET contact forces, not the wrist-to-wrist
        # direction: articulated fingers extend from the wrists, and a
        # valid approach need not put link6 on the line between contacts.
        # Upward support alone is not horizontal compression. Clearance is
        # checked separately and cannot be inferred from either force.
        forces = []
        for side in ('left', 'right'):
            temporal.contact_forces(row, side, label)
            on_object = -np.asarray(row['contacts']['pairs'][side][label], float).sum(axis=0)
            forces.append(on_object[:2])
        a, b = forces
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        dot = float(a @ b)
        inward.append([-dot/nb if nb > 1e-12 else 0.,
                       -dot/na if na > 1e-12 else 0.])
    inward = np.asarray(inward)
    simultaneous = (inward >= threshold).all(axis=1)
    passed = bool(simultaneous[-1]) and float(simultaneous.mean()) >= .5
    return passed, dict(min_inward_force_each_hand_n=inward.min(axis=0).tolist(),
        simultaneous_contact_fraction=float(simultaneous.mean()),
        evidence_scope='opposing_native_hand_target_contact_not_two_independent_jaw_grasps')


def measure(spec, state, initial, history):
    rotation = capability_module('temporal').rotation
    validate(spec)
    if spec['kind'] == 'extension_no_hand_contact':
        temporal = capability_module('temporal')
        sides = [spec['side']] if 'side' in spec else ('left', 'right')
        forces = {side: temporal.contact_forces(state, side, spec['label'])
                  for side in sides}
        maximum = max(float(np.max(value)) for value in forces.values())
        return maximum < spec['contact_force_n'], dict(max_finger_contact_force_n=maximum,
            evidence_scope='current_native_finger_contact_not_merely_no_bilateral_grasp')
    if spec['kind'] in ('extension_inner_grip', 'extension_no_outer_pinch', 'extension_bimanual_squeeze'):
        return grip_mode(spec, state, history)
    if spec['kind'] == 'generalization_supported_by':
        # The historical spelling reads the same native named-pair force.
        # Keep it executable in a fresh coherent package, including an
        # explicitly current-frame window, without requiring an old wrapper.
        return capability_module('physical_evidence').supported_by(spec, history)
    if spec['kind'] in ('extension_under_support', 'extension_downward_press'):
        count = spec['window_steps'] + 1
        if history is None or len(history) < count:
            return False, dict(required_frames=count, available_frames=len(history or []))
        temporal = capability_module('temporal')
        loads = []
        for row in history[-count:]:
            upward = 0.
            for side in spec['sides']:
                # RigidContactView measures force ON each finger. Its
                # opposite is the support force exerted on the object.
                temporal.contact_forces(row, side, spec['label'])
                forces = np.asarray(row['contacts']['pairs'][side][spec['label']], float)
                if forces.shape != (2, 3) or not np.isfinite(forces).all():
                    raise ValueError('Missing finite native finger-force vectors')
                upward -= float(forces[:, 2].sum())
            loads.append(upward)
        downward = spec['kind'] == 'extension_downward_press'
        if downward:
            loads = [-value for value in loads]
        threshold = spec['min_downward_force_n'] if downward else spec['min_upward_force_n']
        fraction = float(np.mean(np.asarray(loads) >= threshold))
        # Same intermittent-contact tolerance as existing native support.
        # Separate task clauses require clearance and forbid jaw pinching;
        # this predicate alone is not a lift or a grasp verdict.
        current_contact = loads[-1] >= threshold
        # A task ending "keep supported" cannot complete in free flight just
        # because contact occurred earlier in this window. Keep the historical
        # event semantics unless a new task explicitly requires current support.
        passed = fraction >= .5 and (current_contact or not spec.get('require_current_contact', False))
        return bool(passed), dict(contact_fraction=fraction, current_contact=bool(current_contact),
            **({'mean_downward_force_n':float(np.mean(loads))} if downward else
               {'upward_contact_fraction':fraction,'mean_upward_force_n':float(np.mean(loads))}),
            evidence_scope='native_finger_reaction_force_on_object_not_policy_input')
    kind, label = spec['kind'], spec['label']
    if kind == 'extension_right_end_raised':
        axis = rotation(state['objects'][label]['quaternion']) @ np.asarray(spec['long_axis_local'],float)
        # "Right" is visible world/robot-right, not a hidden local +X end.
        # Reversing yaw must not silently reverse the instruction's meaning.
        if abs(axis[0]) < 1e-9:
            return False, dict(reason='ends_have_no_left_right_order')
        axis *= 1. if axis[0] > 0 else -1.
        angle = math.degrees(math.atan2(axis[2],np.linalg.norm(axis[:2])))
        return angle * spec.get('direction', 1) >= spec['min_tilt_deg'], dict(right_end_tilt_deg=angle)
    if kind == 'extension_object_still_history':
        # A final entity choice must not forgive earlier displacement of a
        # different object merely because that object was subsequently put
        # back. install() retains the complete bounded policy history for
        # cards containing this predicate, including nested entity branches.
        # Match object_still's Euclidean root-position tolerance exactly:
        # no extra orientation or accumulated-path-length requirement.
        rows = history or []
        if not rows:
            return False, dict(history_frames=0, max_displacement_m=None,
                               evidence_scope='missing_policy_history')
        def position(row):
            value = np.asarray(row['objects'][label]['position'], float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('Nonfinite/malformed historical object position: '+label)
            return value
        origin = position(initial)
        # Normally state is rows[-1]. Include it independently so a caller
        # cannot accidentally omit the current observation from this check.
        maximum = max(float(np.linalg.norm(position(row)-origin)) for row in rows)
        maximum = max(maximum, float(np.linalg.norm(position(state)-origin)))
        return maximum <= spec['tolerance_m'], dict(
            max_displacement_m=maximum, history_frames=len(rows),
            evidence_scope='maximum_translation_from_handoff_at_policy_control_observations')
    if kind=='extension_clear_of_object':
        worlds=[];axes=[];uncertainty=0.
        for name in (label,spec['reference']):
            obj=state['objects'][name];r=rotation(obj['quaternion'])
            vertices=np.asarray(state['native_rigid_support_vertices'][name],float)
            if vertices.ndim!=2 or vertices.shape[1:]!=(3,) or len(vertices)<4 or not np.isfinite(vertices).all():
                raise ValueError('Missing native separation geometry: '+name)
            worlds.append(vertices@r.T+np.asarray(obj['position']))
            axes.extend(r.T)
            uncertainty+=capability_module('rigid_measurements').support_geometry_error(state,name)
        if uncertainty>=spec['min_clearance_m']:
            raise ValueError('Native geometry uncertainty exceeds separation threshold')
        # A gap on ANY unit axis proves disjoint collision envelopes. Testing
        # both object frames permits vertical and lateral removal. Failure
        # only means separation was not certified, not proven penetration.
        gaps=[]
        for axis in axes:
            project=capability_module('rigid_measurements').support_projection
            alo,ahi=project(state,label,[axis])
            blo,bhi=project(state,spec['reference'],[axis])
            gaps.append(float(max(alo[0]-bhi[0],blo[0]-ahi[0])))
        lower=max(gaps)-uncertainty
        return lower>=spec['min_clearance_m'],dict(separation_lower_bound_m=lower,
            support_geometry_error_m=uncertainty,
            evidence_scope='disjoint_native_collision_envelopes_on_body_axes_not_contact_force_absence')
    if kind == 'extension_turn':
        # An endpoint-only wrapped angle mistakes counterclockwise 270 degrees
        # for clockwise 90. Accumulate signed per-observation rotations using
        # the entire policy history. This does not require monotonic motion.
        def yaw(row):
            rel = rotation(row['objects'][spec['reference']]['quaternion']).T @ rotation(
                row['objects'][label]['quaternion'])
            v = rel[:, 0]
            if np.linalg.norm(v[:2]) < .5:
                return None
            return math.atan2(v[1],v[0])
        angles = [yaw(initial)] + [yaw(row) for row in history or []]
        if angles[0] is None:
            raise ValueError('Initial turn axis projection is degenerate')
        if any(angle is None for angle in angles[1:]):
            # A finite but tilted pose is an observed unmet turn, not a
            # simulator failure. Do not unwrap across an undefined yaw or
            # invent an angle; the existing insertion constraints still apply.
            return False, dict(signed_turn_deg=None, observed_frames=len(angles)-1,
                               reason='turn_axis_projection_degenerate',
                               evidence_scope='unwrapped_turn_not_established')
        differences = [math.atan2(math.sin(b-a),math.cos(b-a)) for a,b in zip(angles,angles[1:])]
        signed = math.degrees(sum(differences))
        progress = signed*spec['direction']
        maximum = spec['max_degrees']
        return (spec['min_degrees'] <= progress and (maximum is None or progress <= maximum)), dict(
            signed_turn_deg=signed, observed_frames=len(angles)-1,
            evidence_scope='unwrapped_signed_rotation_at_control_observations_not_hidden_substep_motion')
    if kind == 'extension_tool_contact_event':
        if 'contact_region' in spec:
            return capability_module('contact_regions').event(spec, history)
        # The tool/support name may be static; the observed target must be the
        # moving rigid body (xylophone -> mallet). A past hit elsewhere cannot
        # certify a later geometrical visit: require fresh AND current contact.
        if history is None or len(history)<2:
            return False, dict(required_frames=2,available_frames=len(history or []))
        key = spec['tool']+'>'+label
        observed=[]
        for row in history[-2:]:
            data=row.get('tool_contacts',{})
            if data.get('version')!=2 or data.get('sample')!='physics_substeps' or key not in data.get('pairs',{}):
                raise ValueError('Missing native tool contact observation: '+key)
            pair=data['pairs'][key]
            if pair.get('contact_force_n')!=spec['contact_force_n']:
                raise ValueError('Tool event acquisition differs from its frozen observer')
            if pair.get('tool_functional_tag') != spec.get('tool_functional_tag'):
                raise ValueError('Tool event contact link differs from its frozen observer')
            observed.append(pair)
        delta=observed[-1]['contact_observations']-observed[0]['contact_observations']
        load=observed[-1]['last_normal_load_n']
        if not math.isfinite(delta) or delta<0 or not math.isfinite(load) or load<0:
            raise ValueError('Invalid native tool contact counters or force')
        return delta>0 and load>=spec['contact_force_n'], dict(
            new_contact_observations=delta,current_normal_load_n=load,
            evidence_scope='fresh_current_pair_contact_with_same_frame_geometric_hit_region_not_impulse_estimate')
    if kind == 'extension_clear_of_table':
        obj=state['objects'][label]
        vertices=np.asarray(state['native_rigid_support_vertices'][label],float)
        if vertices.ndim!=2 or vertices.shape[1:]!=(3,) or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('Missing finite native collision support geometry: '+label)
        world=vertices@rotation(obj['quaternion']).T+np.asarray(obj['position'])
        height=state['native_table_surface']['height_m']
        if not math.isfinite(height):raise ValueError('Invalid native table height')
        error=capability_module('rigid_measurements').support_geometry_error(state,label)
        if error>=spec['min_clearance_m']:
            raise ValueError('Native support uncertainty exceeds table clearance: '+label)
        bottom=capability_module('rigid_measurements').support_projection(state,label,[[0,0,1]])[0][0]
        clearance=float(bottom-height-error)
        return clearance>=spec['min_clearance_m'], dict(conservative_clearance_m=clearance,
            support_geometry_error_m=error,min_clearance_m=spec['min_clearance_m'],
            evidence_scope='entire_native_collision_body_above_native_table_not_handoff_lift')
    if kind == 'extension_table_supported':
        # A low collision bottom alone can be a hovering or finger-supported
        # object. Require measured upward support from the native table, plus
        # the same collision geometry. Window 0 is an explicit per-observation
        # invariant; longer windows retain terminal placement semantics. This
        # never creates a simulation object or a policy-visible measurement.
        physical = capability_module('physical_evidence')
        geometric, geometry = measure(dict(kind='extension_table', label=label,
            tolerance_m=spec['tolerance_m']), state, initial, history)
        count = spec['window_steps']+1
        key = physical.TABLE_LABEL+'>'+label
        rows = (history or [])[-count:]
        for row in rows:
            observed = row.get('tool_contacts', {})
            if observed.get('version') != 2 or key not in observed.get('pairs', {}):
                raise ValueError('Missing native table support observation: '+key)
            if observed['pairs'][key].get('filter_reporting_enabled') is False:
                raise ValueError('Native table contact reporter is missing; not a model failure: '+key)
        supported, force = physical.supported_by(dict(kind='object_supported_by',
            reference=physical.TABLE_LABEL, label=label, window_steps=spec['window_steps'],
            min_upward_force_n=spec['min_upward_force_n']), history)
        return bool(geometric and supported), dict(geometry=geometry, support=force)
    if kind == 'extension_clear_of_initial_support':
        # A raised object origin does not prove that a long object's lower end
        # has left the surface. Use actual collision extrema at both measured
        # rotations. A negative gap (below the old surface) must NEVER count as
        # a lift, unlike negating an absolute-distance support check.
        _, evidence = capability_module('rigid_measurements').initial_support(
            dict(kind='object_bottom_at_initial_support', label=label,
                 tolerance_m=spec['min_clearance_m']), state, initial)
        lower_bound = evidence['support_height_gap_m']-evidence['support_geometry_error_m']
        evidence.update(min_clearance_m=spec['min_clearance_m'],
            conservative_clearance_m=lower_bound,
            evidence_scope='entire_native_collision_body_above_initial_support_height_not_grasp_proof')
        return lower_bound >= spec['min_clearance_m'], evidence
    if kind == 'extension_block_motion':
        # Blocking is the operation, not optional terminal settling. Observe
        # actual non-pinching contact and arrest of world-space translation
        # in the SAME recent interval; following a moving belt is not stopping.
        count = spec['window_steps'] + 1
        rows = (history or [])[-count:]
        if len(rows) < count:
            return False, dict(required_frames=count, available_frames=len(rows))
        positions = np.asarray([row['objects'][label]['position'][:2] for row in rows], float)
        if positions.shape != (count, 2) or not np.isfinite(positions).all():
            raise ValueError('Blocking requires finite observed object positions')
        touches, pinches = [], []
        for row in rows:
            contacts = [finger_contact(dict(spec, side=side, jaw_axis_eef=[0, 1, 0]), row)
                        for side in ('left', 'right')]
            touches.append(any(touch for touch, _, _ in contacts))
            pinches.append(any(pinch for _, pinch, _ in contacts))
        # The full recent envelope rejects a back-and-forth sweep whose net
        # displacement happens to be zero. It imposes no gripper trajectory.
        drift = float(np.linalg.norm(np.ptp(positions, axis=0)))
        fraction = float(np.mean(touches))
        return bool(touches[-1] and not any(pinches)
                    and fraction >= spec['min_contact_fraction']
                    and drift <= spec['max_xy_drift_m']), dict(
            xy_drift_m=drift, nonpinching_contact_fraction=fraction,
            current_contact=bool(touches[-1]), pinched_during_window=any(pinches),
            evidence_scope='same_recent_window_actual_gripper_block_and_world_motion_arrest')
    if kind == 'extension_no_pinch':
        _, opposing, evidence = finger_contact(spec, state)
        if 'window_steps' in spec:
            count=spec['window_steps']+1
            rows=(history or [])[-count:]
            persistent=(len(rows)==count and all(finger_contact(spec,row)[1] for row in rows))
            evidence.update(required_frames=count,observed_frames=len(rows),
                persistent_opposing_contact=persistent,
                evidence_scope='sustained_bilateral_compression_not_single_contact_or_intent')
            return not persistent,evidence
        return not opposing, evidence
    if kind == 'extension_push':
        count = spec['window_steps'] + 1
        if history is None or len(history) < count:
            return False, dict(required_frames=count, available_frames=len(history or []))
        # Accumulate contact-associated travel from policy handoff. A rolling
        # 12-step distance threshold silently imposes a minimum pushing speed:
        # a slow, correct 5-cm push would otherwise never count. window_steps
        # is a minimum evidence duration, NOT a deadline for the displacement.
        rows = history
        p = np.asarray([r['objects'][label]['position'] for r in rows], float)
        measured = [finger_contact(spec, r) for r in rows]
        # Either one or both fingers may push in the same direction. Reject
        # opposed force along the actual jaw-closing axis, not all dual contact.
        # This is contact-associated motion, not a claim of exclusive causality.
        contact = np.asarray([touching and not pinched for touching, pinched, _ in measured])
        motion = spec.get('motion', 'translation')
        angular = motion in ('planar_rotation', 'tilting')
        if motion == 'tilting':
            # A push-over/flip need not translate the object to a new spot.
            # Observe changes of its up axis, not yaw about that axis. The
            # authored final orientation remains a separate goal predicate.
            axes = np.asarray([rotation(r['objects'][label]['quaternion'])[:, 2] for r in rows])
            if not np.isfinite(axes).all():
                raise ValueError('Tilting needs finite object rotations')
            dots = np.sum(axes[1:]*axes[:-1],axis=1)
            length = np.degrees(np.arccos(np.clip(dots,-1.,1.)))
            stationary_threshold = .1
        elif angular:
            axes = np.asarray([rotation(r['objects'][label]['quaternion'])[:, 0] for r in rows])
            if not np.isfinite(axes).all() or np.any(np.linalg.norm(axes[:, :2], axis=1) < 1e-6):
                raise ValueError('Planar turning needs a finite, nonvertical object X axis')
            yaw = np.arctan2(axes[:, 1], axes[:, 0])
            delta = np.diff(yaw)
            length = np.degrees(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
            stationary_threshold = .1  # degrees, not the linear path's metres
        else:
            length = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
            stationary_threshold = .0001
        associated = contact[1:] | contact[:-1]
        # Contact sensors sample at control observations, not every collision
        # impulse. A legitimate nudge can continue sliding after separation.
        # Credit only short, uninterrupted post-contact motion: never earlier
        # motion, never unlimited later drift, and stop after three effectively
        # stationary observations. Old frozen specs retain their old behavior.
        horizon = spec.get('impulse_followup_steps', 0)
        last_contact, still = None, 0
        for i, distance in enumerate(length, start=1):
            if horizon and (measured[i][1] or measured[i-1][1]):
                associated[i-1]=False
                last_contact,still=None,0
                continue
            if contact[i] or contact[i-1]:
                last_contact, still = i, 0
            elif last_contact is not None:
                still = still+1 if distance < stationary_threshold else 0
                if still >= 3 or i-last_contact > horizon:
                    last_contact = None
                elif horizon:
                    associated[i-1] = True
        travel = float(length[associated].sum())
        if spec.get('motion') == 'rolling':
            # Translation and axial rotation must coexist in the SAME
            # contact-associated intervals. Sliding and a later in-place
            # spin cannot be combined into a claimed roll. This is not an
            # ideal no-slip/friction model and does not control the robot.
            from scipy.spatial.transform import Rotation
            matrices = np.asarray([rotation(r['objects'][label]['quaternion']) for r in rows])
            axes = matrices @ np.asarray(spec['roll_axis_local'])
            angular_delta = Rotation.from_matrix(matrices[1:] @ matrices[:-1].transpose(0, 2, 1)).as_rotvec()
            axis = axes[:-1] + axes[1:]
            norm = np.linalg.norm(axis, axis=1)
            axis = axis / np.maximum(norm[:, None], 1e-12)
            spin = np.sum(angular_delta * axis, axis=1)
            omega = axis * spin[:, None]
            direction = np.cross(omega, np.array([0., 0., 1.]))[:, :2]
            size = np.linalg.norm(direction, axis=1)
            direction /= np.maximum(size[:, None], 1e-12)
            forward = np.sum(np.diff(p[:, :2], axis=0) * direction, axis=1)
            axial = abs(spin) >= .7 * np.linalg.norm(angular_delta, axis=1)
            horizontal = (abs(axes[:-1, 2]) <= math.sin(math.radians(20))) & (abs(axes[1:, 2]) <= math.sin(math.radians(20)))
            rolling = associated & axial & horizontal & (norm > 1e-8) & (size > 1e-8) & (forward > 1e-5)
            degrees = float(np.degrees(abs(spin[rolling])).sum())
            distance = float(forward[rolling].sum())
            net = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
            return (degrees >= spec['min_roll_deg'] and distance >= spec['min_contact_motion_m']
                    and net >= spec['min_displacement_m']), dict(
                contact_roll_deg=degrees, rolling_translation_m=distance, displacement_m=net,
                rolling_intervals=int(rolling.sum()), observed_frames=len(rows),
                evidence_scope='same_interval_contact_associated_axial_roll_and_translation_not_ideal_no_slip')
        if angular:
            return travel >= spec['min_contact_rotation_deg'], dict(
                contact_rotation_deg=travel, nonpinching_contact_frames=int(contact.sum()),
                observed_frames=len(rows), post_contact_horizon_steps=horizon,
                evidence_scope=('observed_contact_and_bounded_continuous_tilt_not_exclusive_causality'
                                if motion=='tilting' else
                                'observed_contact_and_bounded_continuous_planar_rotation_not_exclusive_causality'))
        net = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
        return travel >= spec['min_contact_motion_m'] and net >= spec['min_displacement_m'], dict(
            contact_motion_m=travel, displacement_m=net, nonpinching_contact_frames=int(contact.sum()),
            observed_frames=len(rows), post_contact_horizon_steps=horizon,
            evidence_scope='observed_contact_and_bounded_continuous_sliding_not_exclusive_causality')
    if kind == 'extension_region':
        # Compare in the receptacle frame, NOT two world-axis bounding boxes:
        # rotated-box corners outside the real box must not count as inside.
        ref = state['objects'][spec['reference']]
        obj = state['objects'][label]
        geometry=('native_rigid_support_vertices' if spec.get('object_geometry')=='collision_support_vertices'
                  else 'native_rigid_bbox_vertices')
        vertices = np.asarray(state[geometry][label], float)
        if vertices.ndim!=2 or vertices.shape[1:]!=(3,) or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('Missing finite native containment geometry: '+label)
        world = vertices @ rotation(obj['quaternion']).T + np.asarray(obj['position'])
        local = (world - np.asarray(ref['position'])) @ rotation(ref['quaternion'])
        low, high = local.min(axis=0), local.max(axis=0)
        if geometry == 'native_rigid_support_vertices':
            project=capability_module('rigid_measurements').support_projection
            axes=rotation(ref['quaternion']).T
            low,high=project(state,label,axes)
            offset=np.asarray(ref['position'])@axes.T
            low,high=low-offset,high-offset
        box_vertices = np.asarray(state['native_rigid_bbox_vertices'][spec['reference']], float)
        blo, bhi = box_vertices.min(axis=0), box_vertices.max(axis=0)
        if not np.isfinite(np.r_[low,high,blo,bhi]).all():
            raise ValueError('Nonfinite receptacle geometry')
        if spec['mode'] == 'inside':
            # Full XY footprint in the receptacle frame. An open basket may
            # hold a tall toy: only its bottom must be below the rim, unlike
            # an explicitly whole-body enclosure. Named support/release/rest
            # remain separate required conditions; this alone cannot prove placement.
            clearance=spec.get('opening_clearance_m',spec['margin_m'])
            ok = np.all(low[:2] >= blo[:2]+clearance) and np.all(high[:2] <= bhi[:2]-clearance)
            opening_margin=None
            if 'opening_polygon_xy' in spec:
                from scipy.spatial import ConvexHull
                hull=ConvexHull(np.asarray(spec['opening_polygon_xy'],float))
                signed=local[:,:2]@hull.equations[:,:2].T+hull.equations[:,2]
                opening_margin=float(-signed.max())
                if geometry == 'native_rigid_support_vertices':
                    directions=np.c_[hull.equations[:,:2],np.zeros(len(hull.equations))]@rotation(ref['quaternion']).T
                    upper=project(state,label,directions)[1]-np.asarray(ref['position'])@directions.T
                    opening_margin=float(-(upper+hull.equations[:,2]).max())
                ok=ok and opening_margin>=clearance
            if spec.get('vertical_extent')=='bottom_below_rim':
                vertical=low[2] <= bhi[2]-spec['margin_m']
            else:
                ceiling = bhi[2] + (.20 if spec.get('approach') else spec['margin_m'])
                vertical=high[2] <= ceiling
            ok = ok and low[2] >= blo[2]-spec['margin_m'] and vertical
            evidence=dict(object_bounds=[low.tolist(), high.tolist()], box_bounds=[blo.tolist(), bhi.tolist()],
                          object_geometry=geometry,
                          vertical_extent=spec.get('vertical_extent','entire_body'))
            if geometry == 'native_rigid_support_vertices':
                proof = state.get('native_rigid_support_metadata', {}).get(label)
                if proof:
                    evidence['collision_geometry_proof'] = proof
            if opening_margin is not None:evidence['opening_margin_m']=opening_margin
            return bool(ok), evidence
        separation = np.maximum(blo[:2]-high[:2], low[:2]-bhi[:2])
        gap = float(np.linalg.norm(np.maximum(separation, 0)))
        return bool(np.any(separation >= spec['margin_m']) and gap <= spec['max_gap_m']), dict(edge_gap_m=gap)
    if kind == 'extension_size':
        heights = {x: float(np.ptp(np.asarray(initial['native_rigid_bbox_vertices'][x]), axis=0)[2])
                   for x in spec['label_list']}
        excluded = None
        if spec.get('exclude_initial_leftmost'):
            positions = sorted(spec['label_list'],key=lambda x:initial['objects'][x]['position'][0])
            if initial['objects'][positions[1]]['position'][0]-initial['objects'][positions[0]]['position'][0]<.005:
                raise ValueError('invalid_initialization: ambiguous leftmost size object')
            excluded=positions[0]
        ordered = sorted((x for x in heights if x!=excluded), key=heights.get)
        selected = ordered[0] if spec['which'] == 'smallest' else ordered[-1]
        neighbor = ordered[1] if spec['which'] == 'smallest' else ordered[-2]
        if abs(heights[selected]-heights[neighbor]) < spec['min_height_difference_m']:
            raise ValueError('invalid_initialization: ambiguous visible doll size')
        return label == selected, dict(selected_label=selected, excluded_label=excluded,height_m=heights)
    if kind == 'extension_horizontal':
        axis=rotation(state['objects'][label]['quaternion'])[:,2]
        angle=float(np.degrees(np.arcsin(np.clip(abs(axis[2]),0,1))))
        return angle<=spec['tolerance_deg'],dict(angle_from_horizontal_deg=angle)
    if kind == 'extension_table':
        # Runtime supplies the native table polygon through the existing private
        # table observer. Collision support vertices, not visual bounding corners.
        obj = state['objects'][label]
        vertices = np.asarray(state['native_rigid_support_vertices'][label], float)
        world = vertices @ rotation(obj['quaternion']).T + np.asarray(obj['position'])
        table = state['native_table_surface']
        polygon = np.asarray(table['polygon_xy'], float)
        from scipy.spatial import ConvexHull
        hull = ConvexHull(polygon)
        project=capability_module('rigid_measurements').support_projection
        directions=np.c_[hull.equations[:,:2],np.zeros(len(hull.equations))]
        inside = np.all(project(state,label,directions)[1] + hull.equations[:,2] <= spec['tolerance_m'])
        gap = float(project(state,label,[[0,0,1]])[0][0] - table['height_m'])
        uncertainty = capability_module('rigid_measurements').support_geometry_error(state, label)
        if uncertainty >= spec['tolerance_m']:
            raise ValueError('Native support geometry uncertainty exceeds table tolerance: '+label)
        evidence = dict(table_gap_m=gap, footprint_on_table=bool(inside),
                        support_geometry_error_m=uncertainty)
        proof = state.get('native_rigid_support_metadata', {}).get(label)
        if proof:
            evidence['collision_geometry_proof'] = proof
        return bool(inside and abs(gap)+uncertainty <= spec['tolerance_m']), evidence
    raise ValueError(kind)


def collision_support_with_cubes(body, native_reader, *, metadata=None):
    """One authoritative native reader for meshes, Cube and queried boxes.

    The live core already handles the T's authored Cube colliders. Keeping a
    second mesh implementation here would bypass completed-query/proof checks
    for a mixed Cube+boundingCube body, or transform queried boxes twice.
    """
    return native_reader(body, metadata=metadata)


def install():
    """Process-local adapter; call before importing Runtime/catalog consumers."""
    import sys
    engine, temporal, rigid_measurements, physical_evidence = (
        capability_module(name) for name in ('engine', 'temporal', 'rigid_measurements', 'physical_evidence'))
    package = engine.__package__
    if getattr(engine, '_generalization_extension_v1', False):
        return
    original_collision_support=rigid_measurements.collision_support_vertices
    rigid_measurements.collision_support_vertices=lambda body, **kwargs: collision_support_with_cubes(
        body, original_collision_support, **kwargs)
    original_condition, original_validate = engine.condition, engine.validate_condition
    def condition(spec, state, initial, predicate, history=None, bindings=None):
        if spec.get('kind')=='tool_contact_motion' and spec.get('require_tool_held'):
            return physical_evidence.contact_motion(spec,state,initial,history)
        if spec.get('kind') in KINDS:
            return measure(spec, state, initial, history)
        return original_condition(spec, state, initial, predicate, history, bindings)
    def check(spec):
        if spec.get('kind') in KINDS:
            return validate(spec)
        return original_validate(spec)
    engine.condition, engine.validate_condition = condition, check
    # Tools may already have imported aliases while compiling/reporting.
    for name in ('catalog', 'runtime'):
        module = sys.modules.get(package+'.'+name)
        if module is not None:
            if hasattr(module, 'condition'): module.condition = condition
            if hasattr(module, 'validate_condition'): module.validate_condition = check
    original_targets = rigid_measurements.targets
    def targets(value):
        yield from original_targets(value)
        for x in nodes(value):
            if x.get('kind') == 'extension_region':
                yield x['label']; yield x['reference']
            if x.get('kind') == 'extension_size':
                yield from x['label_list']
    rigid_measurements.targets = targets
    original_support = rigid_measurements.support_targets
    def support(value):
        yield from original_support(value)
        for x in nodes(value):
            if x.get('kind')=='extension_clear_of_object':
                yield x['label'];yield x['reference']
            if x.get('kind') in ('extension_table','extension_table_supported','extension_clear_of_table',
                                  'extension_clear_of_initial_support'):
                yield x['label']
            if x.get('kind') == 'extension_region' and x.get('object_geometry')=='collision_support_vertices':
                yield x['label']
    rigid_measurements.support_targets = support
    original_conditions = physical_evidence.conditions
    def conditions(value, kind):
        yield from original_conditions(value, kind)
        # Existing Runtime uses this query solely to enable the table observer.
        if kind == 'garment_on_table':
            yield from (x for x in nodes(value) if x.get('kind') in
                        ('extension_table','extension_table_supported','extension_clear_of_table'))
    physical_evidence.conditions = conditions
    original_pairs = physical_evidence.pair_specs
    def pairs(value):
        seen = set()
        for spec in original_pairs(value):
            seen.add((spec['tool'], spec['label']))
            yield spec
        for spec in nodes(value):
            if spec.get('kind') == 'extension_tool_contact_event':
                pair=(spec['tool'],spec['label']);force=spec['contact_force_n']
                if 'tool_functional_tag' in spec:
                    # Keep the selected native link in the observer contract.
                    # The probe rejects conflicting whole-object/link filters.
                    yield dict(tool=pair[0],label=pair[1],contact_force_n=force,
                               tool_functional_tag=spec['tool_functional_tag'])
                    seen.add(pair)
                    continue
                if 'contact_region' in spec:
                    # Keep all key-specific regions, even when aggregate
                    # tool/target force sensors are shared by paired judges.
                    yield dict(tool=pair[0],label=pair[1],contact_force_n=force,
                               contact_region=spec['contact_region'])
                    seen.add(pair)
                    continue
            elif spec.get('kind') == 'extension_table_supported':
                pair=(physical_evidence.TABLE_LABEL,spec['label']);force=spec['min_upward_force_n']
            elif spec.get('kind') == 'generalization_supported_by':
                pair=(spec['reference'],spec['label']);force=spec['min_upward_force_n']
            else:
                continue
            if pair not in seen:
                seen.add(pair)
                yield dict(tool=pair[0],label=pair[1],contact_force_n=force)
    physical_evidence.pair_specs = pairs
    original_contacts = temporal.contact_labels
    def contacts(value):
        yield from original_contacts(value)
        for x in nodes(value):
            if x.get('kind') in ('extension_push','extension_no_pinch','extension_no_hand_contact','extension_under_support',
                                  'extension_downward_press','extension_block_motion',
                                  'extension_inner_grip','extension_no_outer_pinch',
                                  'extension_bimanual_squeeze'):
                yield x['label']
    temporal.contact_labels = contacts
    original_window = temporal.required_window
    def window(value):
        push_windows = [x['window_steps'] for x in nodes(value) if x.get('kind')=='extension_push']
        block_windows = [x['window_steps'] for x in nodes(value)
                         if x.get('kind') == 'extension_block_motion']
        pinch_windows=[x['window_steps'] for x in nodes(value)
                       if x.get('kind')=='extension_no_pinch' and 'window_steps' in x]
        support_windows=[x['window_steps'] for x in nodes(value)
                         if x.get('kind') in ('extension_table_supported','extension_under_support',
                                              'extension_downward_press',
                                              'extension_inner_grip','extension_no_outer_pinch',
                                              'extension_bimanual_squeeze',
                                              'generalization_supported_by')]
        # TrialScorer asks once with the complete card; retain its bounded
        # policy history. Calls for individual phase lists still report the
        # minimum observation requirement, not an artificial 200-step delay.
        track_history=any(x.get('kind') in ('extension_turn','extension_object_still_history')
                          or (x.get('kind')=='tool_contact_motion' and x.get('require_tool_held'))
                          for x in nodes(value))
        horizon = (value.get('control_steps', 0) if isinstance(value, dict) and (push_windows or track_history) else 0)
        return max([original_window(value), horizon]+push_windows+block_windows+pinch_windows+support_windows)
    temporal.required_window = window
    runtime_module=sys.modules.get(package+'.runtime')
    if runtime_module is not None:
        # The authoring supervisor can install after importing Runtime. Its
        # from-import aliases must use the same history/contact registration
        # as a fresh frozen-package import.
        runtime_module.required_window=window
        runtime_module.contact_labels=contacts
    contact_module=sys.modules.get(package+'.contact_probe')
    if contact_module is not None: contact_module.contact_labels=contacts
    engine._generalization_extension_v1 = True
