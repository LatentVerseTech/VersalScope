"""Pure, simulator-independent task verdicts. No controller or language planner."""
from copy import deepcopy
import math
import numpy as np
from . import temporal

OBJECT_ENVELOPE_SUPPORTED = True
GOAL_WORLD_Z_FLOOR_SUPPORTED = True
GRIPPER_SUPPORT_SUPPORTED = True

PREDICATES = {"is_lift", "is_A_in_B", "is_A_bbox_in_B_bbox", "is_A_depth_in_B",
              "is_axis_up", "is_axis_aligned", "is_stacked", "is_AB_xy_distance_within_threshold",
              "is_qpos_close", "is_all_gripper_open", "all_robot_back_to_origin",
              "is_A_covered_by_any_of_B", "is_A_not_covered_by_any_of_B",
              "is_joint_position_below_ratio", "is_joint_position_above_ratio", "is_A_fluid_in_B",
              "is_A_on_B_left", "is_not_lift", "is_all_A_in_B_support_circle",
              "is_all_pointA_in_B_functional_bbox"}
# Existing read-only native checks used by isolated keyboard, headset and pen
# operations. Their implementation/units remain in the original func_parser.
PREDICATES |= {"is_A_bbox_cover_rect_region",
               "is_A_up_B",
               "is_in_line",
               "is_pointA_in_B_functional_bbox",
               "is_A_point_above_B_point_by_z_range",
               "is_A_functional_point_close_to_B_functional_point",
               "is_A_functional_point_higher_than_z",
               "is_functional_point_lower_than_root_point"}
PREDICATES |= {"is_A_functional_point_in_B_bbox", "is_A_in_B_support_circle",
               "is_labels_axis_difference_in_range", "is_A_xy_distance_close_to_pos",
               "is_A_xy_close_to_B_support_point"}
from .garment_measurements import PREDICATES as GARMENT_PREDICATES
PREDICATES |= GARMENT_PREDICATES


def qnorm(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Invalid measured quaternion")
    return q / np.linalg.norm(q)


def qmul(a, b):
    a, b = qnorm(a), qnorm(b)
    return np.r_[a[0]*b[0]-np.dot(a[1:], b[1:]), a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:], b[1:])]


def angle(a, b):
    return float(np.degrees(2*np.arccos(np.clip(abs(np.dot(qnorm(a), qnorm(b))), 0, 1))))


def delta_quaternion(degrees):
    vector = np.deg2rad(np.asarray(degrees, float))
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Rotation must be a finite world-frame rotation vector")
    theta = np.linalg.norm(vector)
    return np.r_[math.cos(theta/2), vector*(math.sin(theta/2)/theta if theta else .5)]


def relative_eef_goal(spec, side, initial, state):
    """A geometric target shared by synthesis control and the read-only judge."""
    goal = _relative_eef_goal(spec, side, initial, state)
    if 'world_z_min_m' in spec:
        # An explicitly authored fixed support does not descend with a
        # settling object/material landmark. This changes only the requested
        # wrist pose; neither physics nor task outcomes are clamped.
        goal[2] = max(goal[2], spec['world_z_min_m'])
    return goal


def _relative_eef_goal(spec, side, initial, state):
    if spec['frame'] == 'world':
        return np.r_[np.asarray(spec['xyz_m'])+np.asarray(spec.get('world_offset_m',[0.,0.,0.])), qnorm(spec['quaternion_wxyz'])]
    if spec['frame'] == 'garment':
        measured = state if spec.get('update') == 'track' else initial
        point = measured['garments'][spec['label']]['points'][spec['landmark']]
        # A deforming material point has a position, not a rigid orientation.
        # Both offsets and the authored wrist orientation use environment axes.
        return np.r_[np.asarray(point)+np.asarray(spec.get('xyz_m',[0.,0.,0.]))+
                     np.asarray(spec.get('world_offset_m',[0.,0.,0.])), qnorm(spec['quaternion_wxyz'])]
    if spec['frame'] == 'held_object':
        # Preserve the *measured* object-to-gripper transform, not a weld or
        # object pose write. Desired object geometry becomes a wrist command;
        # contact retention and the resulting object pose are judged separately.
        measured = state if spec.get('grasp_update') == 'track' else initial
        obj, arm = measured['objects'][spec['label']], measured['arms'][side]
        reference = (state if spec.get('update') == 'track' else initial)['objects'][spec['reference']]
        old_q = qnorm(obj['quaternion'])
        relative_q = spec.get('target_relative_quaternion_wxyz')
        new_q = (qmul(reference['quaternion'],qnorm(relative_q)) if relative_q is not None else
                 qnorm(spec.get('target_quaternion_wxyz') or initial['objects'][spec['label']]['quaternion']))
        change = qmul(new_q, np.r_[old_q[0], -old_q[1:]])
        offset_goal = np.asarray(spec['xyz_m'], float)
        if spec.get('offset_axes', 'anchor') == 'anchor':
            offset_goal = temporal.rotation(reference['quaternion'])@offset_goal
        position = np.asarray(reference['position'])+offset_goal+np.asarray(spec.get('world_offset_m',[0.,0.,0.]))
        offset = np.asarray(arm['position'])-obj['position']
        return np.r_[position+temporal.rotation(change)@offset, qmul(change, arm['quaternion'])]
    anchor = (initial['arms'][side] if spec['frame'] == 'initial_eef' else
              (state if spec.get('update') == 'track' else initial)['objects'][spec['label']])
    offset = np.asarray(spec.get('xyz_m', [0., 0., 0.]), float)
    dq = delta_quaternion(spec.get('rotation_deg', [0., 0., 0.]))
    world = spec.get('offset_axes', 'anchor') == 'world'
    return np.r_[np.asarray(anchor['position'])+(offset if world else temporal.rotation(anchor['quaternion'])@offset)+np.asarray(spec.get('world_offset_m',[0.,0.,0.])),
                 qmul(dq, anchor['quaternion']) if world else qmul(anchor['quaternion'], dq)]


def condition(spec, state, initial, predicate, history=None, bindings=None):
    kind = spec["kind"]
    from .behavior_contract import KINDS as BEHAVIOR_KINDS, measure as behavior_measure
    if kind in BEHAVIOR_KINDS:
        return behavior_measure(spec, state, initial)
    if kind == 'native_task_state':
        measured=state.get('native_task_state')
        if measured is None:raise ValueError('Missing native preparation-stage observation')
        expected={k:v for k,v in spec.items() if k!='kind'}
        return all(measured.get(k)==v for k,v in expected.items()),dict(expected=expected,observed=measured)
    if kind == 'initial_native':
        value=initial.get('native_snapshot_checks',{}).get(spec['name'])
        if type(value) is not bool:raise ValueError('Missing retained native handoff check: '+spec['name'])
        return value,dict(reference='policy_handoff',passed=value)
    if kind == 'object_axis_direction':
        axis=temporal.rotation(state['objects'][spec['label']]['quaternion'])@np.asarray(spec['local_axis'],float)
        target=np.asarray(spec['world_axis'],float)
        degrees=float(np.degrees(np.arccos(np.clip(np.dot(axis,target)/
                      (np.linalg.norm(axis)*np.linalg.norm(target)),-1,1))))
        return degrees<=spec['tolerance_deg'],dict(angle_deg=degrees)
    if kind == 'object_at_reference_pose':
        target = state['reference_objects'][spec['reference']]
        obj = state['objects'][spec['label']]
        distance = float(np.linalg.norm(np.asarray(obj['position'])[:2]-np.asarray(target['position'])[:2]))
        degrees = angle(obj['quaternion'], target['quaternion'])
        return distance <= spec['xy_tolerance_m'] and degrees <= spec['rotation_tolerance_deg'], dict(
            xy_error_m=distance, rotation_error_deg=degrees)
    if kind == 'eef_pose':
        target = relative_eef_goal(spec['goal'], spec['side'], initial, state)
        actual = state['arms'][spec['side']]
        distance = float(np.linalg.norm(np.asarray(actual['position'])-target[:3]))
        degrees = angle(actual['quaternion'], target[3:])
        return (distance <= spec['position_tolerance_m'] and degrees <= spec['rotation_tolerance_deg']), dict(
            position_error_m=distance, rotation_error_deg=degrees)
    if kind == 'tool_contact_motion':
        from .physical_evidence import contact_motion
        return contact_motion(spec, state, initial)
    if kind == 'garment_on_table':
        from .physical_evidence import garment_on_table
        return garment_on_table(spec, history)
    if kind == 'object_group_still':
        # Runtime binds all native labels matching this prefix before observing
        # state. Select from the frozen initial set, not surviving live objects.
        labels=sorted(x for x in initial['objects']
                      if x.startswith(spec['prefix']) and x not in spec['exclude'])
        if not labels:
            raise ValueError('Empty declared non-target group')
        checks=[condition(dict(kind='object_still',label=x,tolerance_m=spec['tolerance_m']),
                          state,initial,predicate,history,bindings) for x in labels]
        return all(ok for ok,_ in checks),dict(labels=labels,
            max_displacement_m=max(v['displacement_m'] for _,v in checks),
            children=[v for _,v in checks],child_passed=[bool(ok) for ok,_ in checks])
    if kind == 'garment_released':
        from .garment_measurements import released
        return released(spec, state)
    if kind == 'garment_spread':
        from .garment_measurements import spread
        return spread(spec, state, initial)
    if kind == 'garment_heading':
        from .garment_measurements import heading
        return heading(spec, state)
    if kind == 'garment_local_rest':
        from .garment_measurements import local_rest
        return local_rest(spec,history)
    if kind == 'garment_patch_rest':
        from .garment_measurements import patch_rest
        return patch_rest(spec,history)
    if kind == 'garment_follows_gripper':
        from .garment_measurements import following
        return following(spec,history)
    if kind == 'tool_object_proximity':
        from .rigid_measurements import proximity
        return proximity(spec, state)
    if kind == 'tool_above_object':
        from .rigid_measurements import above
        return above(spec, state)
    if kind == 'tool_outside_object':
        from .rigid_measurements import outside
        return outside(spec, state)
    if kind == 'fluid_retained':
        from .fluid_measurements import retained, window_retained
        return window_retained(spec, history) if 'window_steps' in spec else retained(spec, state, initial)
    if kind == 'fluid_outflow':
        from .fluid_measurements import window_outflow
        return window_outflow(spec, history)
    if kind == 'fluid_initial_contents':
        from .fluid_measurements import contents_fraction
        return contents_fraction(spec, state, initial)
    if kind == 'initial_condition':
        passed, measured = condition(spec['condition'], initial, initial, None)
        return passed, dict(reference='policy_handoff', evidence=measured)
    if kind in ('bind_entity', 'bound_entity'):
        entities = list(spec['entities'])
        checks = [condition(spec['entities'][entity], state, initial, predicate, history, bindings)
                  for entity in entities]
        eligible = set(entities if kind == 'bind_entity' else (bindings or {}).get(spec['binding'], []))
        matched = [entity for entity, (ok, _) in zip(entities, checks) if ok and entity in eligible]
        return bool(matched), dict(matched_entities=matched, eligible_entities=sorted(eligible),
            entities=entities, children=[e for _, e in checks], child_passed=[ok for ok, _ in checks])
    if kind == 'object_bottom_at_initial_support':
        from .rigid_measurements import initial_support
        return initial_support(spec, state, initial)
    if kind == 'object_on_native_support':
        from .physical_evidence import object_on_support
        return object_on_support(spec, state)
    if kind == 'object_supported_by':
        from .physical_evidence import supported_by
        return supported_by(spec, history)
    if kind in ("object_follows_gripper", "object_received"):
        return temporal.following(spec, history, initial)
    if kind == 'object_grasp_retained':
        return temporal.retained(spec, state, initial)
    if kind == "object_settled":
        return temporal.settled(spec, history)
    if kind == 'object_axial_motion':
        from .axis_motion import measure
        return measure(spec, history)
    if kind == 'no_bilateral_gripper_contact':
        return temporal.no_bilateral_contact(spec,history)
    if kind == 'gripper_support':
        return temporal.gripper_support(spec, history)
    if kind == "initial_rank":
        labels = spec["label_list"]
        positions = np.asarray([initial["objects"][label]["position"] for label in labels], float)
        axis = spec["axis"]
        if positions.shape != (len(labels), 3) or not np.isfinite(positions).all():
            raise ValueError("Invalid initial object geometry")
        order = np.argsort(positions[:, axis], kind="stable")
        gaps = np.diff(positions[order, axis])
        if spec.get('selected_rank_only', False):
            rank = spec['rank']
            gaps = gaps[max(0, rank-1):min(len(gaps), rank+1)]
        if np.any(gaps < spec["min_separation_m"]):
            raise ValueError("Ambiguous initial object order")
        if np.any(np.ptp(np.delete(positions, axis, axis=1), axis=0) > spec["row_tolerance_m"]):
            raise ValueError("Objects do not form the declared initial row")
        selected = labels[int(order[spec["rank"]])]
        return selected == spec["label"], dict(selected_label=selected, reference="policy_initial_state")
    if kind == "initial_if":
        # Only initial geometry is legal here. Native predicates read live sim state.
        branch = "then" if condition(spec["test"], initial, initial, None, bindings=bindings)[0] else "else"
        passed, evidence = condition(spec[branch], state, initial, predicate, history, bindings)
        return passed, dict(branch=branch, evidence=evidence)
    if kind in ("all", "any", "not", "count"):
        checks = [condition(s, state, initial, predicate, history, bindings) for s in spec["conditions"]]
        count = sum(ok for ok, _ in checks)
        passed = (count == len(checks) if kind == "all" else count > 0 if kind == "any" else
                  count == 0 if kind == "not" else spec["min"] <= count <= spec["max"])
        return passed, dict(matched=count, total=len(checks), children=[v for _, v in checks],
                            child_passed=[bool(ok) for ok, _ in checks])
    if kind == 'joint_group':
        measured = np.asarray(state['joint_groups'][spec['group']]['position'], float)
        target, tolerance = np.asarray(spec['target'], float), np.asarray(spec['tolerance'], float)
        if measured.shape != target.shape or not np.isfinite(measured).all():
            raise ValueError('Invalid measured joint group')
        error = np.abs(measured-target)
        return bool(np.all(error <= tolerance)), dict(position=measured.tolist(), error=error.tolist())
    if kind == "native":
        if spec["name"] not in PREDICATES:
            raise ValueError("Predicate is not on the read-only allowlist")
        value = float(predicate(spec["name"], deepcopy(spec.get("args", {}))))
        if not math.isfinite(value):
            raise ValueError("Nonfinite simulator predicate")
        return value >= .999, {"value": value}
    if kind in ("object_motion", "object_still", "object_relative"):
        label = spec["label"]
        current = np.asarray(state["objects"][label]["position"], float)
        reference = np.asarray(state["objects"][spec["reference"]]["position"] if kind == "object_relative"
                               else initial["objects"][label]["position"], float)
        delta = current-reference
        if kind == 'object_relative' and spec.get('axes','world') == 'reference':
            delta = temporal.rotation(state['objects'][spec['reference']]['quaternion']).T@delta
        if kind == 'object_relative' and spec.get('relative_to_initial', False):
            origin = (np.asarray(initial['objects'][label]['position'], float)
                      - np.asarray(initial['objects'][spec['reference']]['position'], float))
            if spec.get('axes','world') == 'reference':
                origin=temporal.rotation(initial['objects'][spec['reference']]['quaternion']).T@origin
            delta -= origin
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite object measurement")
        if kind == "object_still":
            error = float(np.linalg.norm(delta))
            return error <= spec["tolerance_m"], dict(displacement_m=error)
        if 'local_points_m' in spec:
            # A release corridor constrains the current physical envelope,
            # not a nominal root pose plus an unrelated exact orientation.
            points = np.asarray(spec['local_points_m'], float)
            points = points @ temporal.rotation(state['objects'][label]['quaternion']).T
            if spec.get('axes', 'world') == 'reference':
                points = points @ temporal.rotation(state['objects'][spec['reference']]['quaternion'])
            points += delta
            low, high = points.min(axis=0), points.max(axis=0)
            return bool(np.all(low >= spec['min_m']) and np.all(high <= spec['max_m'])), dict(
                delta_m=delta.tolist(), envelope_min_m=low.tolist(), envelope_max_m=high.tolist())
        return bool(np.all(delta >= spec["min_m"]) and np.all(delta <= spec["max_m"])), dict(delta_m=delta.tolist())
    side = spec.get("side")
    if side not in ("left", "right"):
        raise ValueError("Explicit arm required")
    current, origin = state["arms"][side], initial["arms"][side]
    if kind == 'arm_orientation':
        error = angle(current['quaternion'], origin['quaternion'])
        return error <= spec['rotation_tolerance_deg'], dict(rotation_error_deg=error)
    if kind in ("eef_delta", "arm_still"):
        target = np.asarray(origin["position"]) + np.asarray(spec.get("xyz_m", [0, 0, 0]))
        pos_error = float(np.linalg.norm(np.asarray(current["position"])-target))
        desired_q = qmul(delta_quaternion(spec.get("rotation_deg", [0, 0, 0])), origin["quaternion"])
        rot_error = angle(current["quaternion"], desired_q)
        return (pos_error <= spec.get("position_tolerance_m", .01) and
                rot_error <= spec.get("rotation_tolerance_deg", 8)), dict(position_error_m=pos_error, rotation_error_deg=rot_error)
    if kind in ("gripper", "gripper_still"):
        target = origin["open"] if kind == "gripper_still" else spec["open"]
        requested=target
        if kind=='gripper' and current.get('gripper_contract'):
            from .gripper_contract import target as attainable_target
            target=attainable_target(target,current['gripper_contract'])
        error = abs(float(current["open"])-float(target))
        measured={"opening_error":error}
        if kind=='gripper' and current.get('gripper_contract'):
            measured.update(native_requested_open=float(requested),attainable_target_open=float(target))
        return error <= spec.get("tolerance", .1), measured
    raise ValueError(f"Unsupported condition {kind}")


def validate_condition(spec):
    kind = spec.get("kind")
    if kind == 'object_at_reference_pose':
        if (not isinstance(spec.get('label'), str) or not isinstance(spec.get('reference'), str)
                or not 0 < spec.get('xy_tolerance_m', 0) < 1
                or not 0 < spec.get('rotation_tolerance_deg', 0) < 180):
            raise ValueError('Reference placement needs named objects and native pose tolerances')
        return
    if kind == 'initial_native':
        if not isinstance(spec.get('name'),str) or not spec['name'] or not spec.get('conditions'):
            raise ValueError('Named handoff measurement required')
        def native_only(value):
            return value.get('kind')=='native' or value.get('kind') in ('all','any','not') and all(
                native_only(x) for x in value.get('conditions',[]))
        for check in spec['conditions']:
            if not native_only(check):raise ValueError('Handoff snapshot uses read-only native predicates only')
            validate_condition(check)
        return
    if kind == 'native_task_state':
        allowed={'kind','task','pending_checks','query_counts','support_turns','support_idle','native_valid','discard_label'}
        if set(spec)-allowed or not isinstance(spec.get('task'),str) or len(spec)<3:
            raise ValueError('Explicit native preparation state required')
        for key in ('pending_checks','support_turns'):
            if key in spec and (type(spec[key]) is not int or spec[key]<0):
                raise ValueError('Native preparation counters must be nonnegative integers')
        if 'query_counts' in spec and (not isinstance(spec['query_counts'],list) or
                any(type(x) is not int or x<0 for x in spec['query_counts'])):
            raise ValueError('Native query counts must be explicit integers')
        for key in ('support_idle','native_valid'):
            if key in spec and type(spec[key]) is not bool:raise ValueError('Native stage flag must be boolean')
        if 'discard_label' in spec and not isinstance(spec['discard_label'],str):
            raise ValueError('Native discard must be an explicit object label')
        return
    if kind == 'object_axis_direction':
        if not isinstance(spec.get('label'),str) or not spec['label']:
            raise ValueError('Measured object axis needs a label')
        for key in ('local_axis','world_axis'):
            v=np.asarray(spec.get(key),float)
            if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-9:
                raise ValueError('Measured object axis must be finite and nonzero')
        if type(spec.get('tolerance_deg')) not in (int,float) or not 0<spec['tolerance_deg']<180:
            raise ValueError('Explicit angular tolerance required')
        return
    from .behavior_contract import KINDS as BEHAVIOR_KINDS, validate as validate_behavior
    if kind in BEHAVIOR_KINDS:
        validate_behavior(spec)
        return
    if kind == 'eef_pose':
        goal = spec['goal']
        if 'world_z_min_m' in goal and not math.isfinite(goal['world_z_min_m']):
            raise ValueError('EEF goal floor must be finite')
        if 'xyz_candidates_m' in goal or 'pose_candidates' in goal:
            raise ValueError('Judge an authored goal region by its object outcome, not one nominal EEF pose')
        if spec.get('side') not in ('left', 'right') or goal.get('frame') not in ('world', 'initial_eef', 'object', 'held_object', 'garment'):
            raise ValueError('EEF pose needs an arm and a judge-observable reference frame')
        if goal.get('offset_axes', 'anchor') not in ('world', 'anchor'):
            raise ValueError('Unknown offset axes')
        if goal['frame'] == 'object' and (not goal.get('label') or goal.get('update') not in ('initial', 'track')):
            raise ValueError('Judge object anchor must be initial or current, never an implicit stage snapshot')
        for key in ('xyz_m', 'rotation_deg', 'world_offset_m'):
            value = np.asarray(goal.get(key, [0.,0.,0.]), float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('Invalid EEF goal vector')
        if goal['frame'] == 'world':
            qnorm(goal['quaternion_wxyz'])
        if goal['frame'] == 'garment':
            from .garment_measurements import validate_goal
            validate_goal(goal, updates=('initial', 'track'))
        if goal['frame'] == 'held_object':
            if goal.get('grasp_update', 'initial') not in ('initial', 'track'):
                raise ValueError('Held-object grasp update must be initial or track')
            if (not goal.get('label') or not goal.get('reference') or goal['label'] == goal['reference']
                    or goal.get('update', 'initial') not in ('initial', 'track')):
                raise ValueError('Held-object goal needs a separate visible reference')
            if goal.get('target_quaternion_wxyz') is not None:
                qnorm(goal['target_quaternion_wxyz'])
            if goal.get('target_relative_quaternion_wxyz') is not None:
                qnorm(goal['target_relative_quaternion_wxyz'])
                if goal.get('target_quaternion_wxyz') is not None:
                    raise ValueError('Choose reference-relative or world object orientation')
        for key in ('position_tolerance_m', 'rotation_tolerance_deg'):
            if type(spec.get(key)) not in (int, float) or not math.isfinite(spec[key]) or spec[key] <= 0:
                raise ValueError('EEF pose needs finite positive tolerances')
        return
    if kind == 'object_group_still':
        excluded=spec.get('exclude');prefix=spec.get('prefix');tolerance=spec.get('tolerance_m')
        if (not isinstance(prefix,str) or not prefix or not isinstance(excluded,list)
                or any(not isinstance(x,str) or not x.startswith(prefix) for x in excluded)
                or len(set(excluded))!=len(excluded)
                or type(tolerance) not in (int,float) or not math.isfinite(tolerance) or tolerance<=0):
            raise ValueError('Explicit native non-target group and finite displacement bound required')
        return
    if kind == 'tool_contact_motion':
        from .physical_evidence import validate_contact
        validate_contact(spec)
    elif kind == 'garment_on_table':
        from .physical_evidence import validate_surface
        validate_surface(spec)
    elif kind in ('fluid_retained', 'fluid_outflow', 'fluid_initial_contents'):
        from .fluid_measurements import validate
        validate(spec)
        if kind == 'fluid_outflow' and 'window_steps' not in spec:
            raise ValueError('Outflow requires an explicit observation window')
    elif kind == 'initial_condition':
        if spec.get('condition',{}).get('kind') not in ('object_grasp_retained','object_relative','object_axis_direction'):
            raise ValueError('Initial condition must use frozen handoff geometry, not a live predicate')
        validate_condition(spec['condition'])
    elif kind in ('bind_entity', 'bound_entity'):
        entities = spec.get('entities')
        if 'allow_later_acquisition' in spec and (kind != 'bind_entity' or type(spec['allow_later_acquisition']) is not bool):
            raise ValueError('Later acquisition is an explicit boolean on a binding declaration')
        if (not isinstance(spec.get('binding'), str) or not spec['binding'] or
                not isinstance(entities, dict) or not entities or
                any(not isinstance(k, str) or not k or '/' in k for k in entities)):
            raise ValueError('Explicit binding name and unique entity conditions required')
        for check in entities.values():
            validate_condition(check)
    elif kind == 'garment_released':
        from .garment_measurements import validate_released
        validate_released(spec)
    elif kind == 'garment_spread':
        from .garment_measurements import validate_spread
        validate_spread(spec)
    elif kind == 'garment_heading':
        from .garment_measurements import validate_heading
        validate_heading(spec)
    elif kind == 'garment_local_rest':
        from .garment_measurements import validate_rest
        validate_rest(spec)
    elif kind == 'garment_patch_rest':
        from .garment_measurements import validate_patch
        validate_patch(spec)
    elif kind == 'garment_follows_gripper':
        from .garment_measurements import validate_following
        validate_following(spec)
    elif kind == 'tool_object_proximity':
        from .rigid_measurements import validate_proximity
        validate_proximity(spec)
    elif kind == 'tool_outside_object':
        from .rigid_measurements import validate_outside
        validate_outside(spec)
    elif kind == 'tool_above_object':
        from .rigid_measurements import validate_above
        validate_above(spec)
    elif kind == 'object_bottom_at_initial_support':
        tolerance = spec.get('tolerance_m')
        if (not isinstance(spec.get('label'), str) or not spec['label']
                or type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0):
            raise ValueError('Explicit object label and positive finite support tolerance required')
        if 'reference_label' in spec and (not isinstance(spec['reference_label'], str) or not spec['reference_label']):
            raise ValueError('Explicit nonempty reference support label required')
    elif kind == 'object_on_native_support':
        from .physical_evidence import validate_support
        validate_support(spec)
    elif kind == 'object_supported_by':
        from .physical_evidence import validate_supported
        validate_supported(spec)
    elif kind in ("object_follows_gripper", "object_received"):
        temporal.validate(spec)
    elif kind == 'object_grasp_retained':
        temporal.validate_retention(spec)
    elif kind == "object_settled":
        temporal.validate_settled(spec)
    elif kind == 'object_axial_motion':
        from .axis_motion import validate
        validate(spec)
    elif kind == 'no_bilateral_gripper_contact':
        temporal.validate_no_bilateral_contact(spec)
    elif kind == 'gripper_support':
        temporal.validate_gripper_support(spec)
    elif kind == "initial_rank":
        labels = spec.get("label_list", [])
        if 'selected_rank_only' in spec and type(spec['selected_rank_only']) is not bool:
            raise ValueError('Selected-rank uniqueness must be an explicit boolean')
        if (not isinstance(labels, list) or len(labels) < 2 or
                any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != len(labels)
                or spec.get("label") not in labels or type(spec.get("axis")) is not int or spec["axis"] not in (0, 1, 2)
                or type(spec.get("rank")) is not int or not 0 <= spec["rank"] < len(labels)):
            raise ValueError("Invalid initial rank selector")
        for key in ("min_separation_m", "row_tolerance_m"):
            if not math.isfinite(spec.get(key, -1)) or spec.get(key, -1) <= 0:
                raise ValueError("Explicit finite row tolerances required")
    elif kind == "initial_if":
        if spec.get("test", {}).get("kind") != "initial_rank":
            raise ValueError("Conditional branch must use frozen initial geometry, not live simulator truth")
        for key in ("test", "then", "else"):
            validate_condition(spec[key])
    elif kind in ("all", "any", "not", "count"):
        children = spec.get("conditions")
        if not isinstance(children, list) or not children or (kind == "not" and len(children) != 1):
            raise ValueError("Boolean/count conditions require a nonempty list; not takes exactly one")
        for child in children:
            validate_condition(child)
        if kind == "count" and not (type(spec.get("min")) is int and type(spec.get("max")) is int
                                    and 0 <= spec["min"] <= spec["max"] <= len(children)):
            raise ValueError("Invalid count bounds")
    elif kind in ("object_motion", "object_still", "object_relative"):
        if 'axes' in spec and (kind!='object_relative' or spec['axes'] not in ('world','reference')):
            raise ValueError('Object relation axes must be world or reference')
        if not isinstance(spec.get("label"), str) or not spec["label"]:
            raise ValueError("Object label required")
        if kind == "object_relative" and not isinstance(spec.get("reference"), str):
            raise ValueError("Relative object reference required")
        if 'relative_to_initial' in spec and (kind != 'object_relative' or type(spec['relative_to_initial']) is not bool):
            raise ValueError('Initial-relative displacement is an explicit boolean on object_relative')
        if 'local_points_m' in spec:
            points = np.asarray(spec['local_points_m'], float)
            if (kind != 'object_relative' or spec.get('relative_to_initial', False)
                    or points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
                    or not np.isfinite(points).all()):
                raise ValueError('An object envelope needs finite local points in a current relative region')
        if kind == "object_still":
            if not math.isfinite(spec.get("tolerance_m", -1)) or spec.get("tolerance_m", -1) <= 0:
                raise ValueError("Explicit positive object tolerance required")
        else:
            low, high = np.asarray(spec.get("min_m"), float), np.asarray(spec.get("max_m"), float)
            if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all() or np.any(low > high):
                raise ValueError("Explicit finite object bounds required")
    elif kind == 'joint_group':
        target, tolerance = np.asarray(spec.get('target'), float), np.asarray(spec.get('tolerance'), float)
        if (not isinstance(spec.get('group'), str) or not spec['group'] or target.ndim != 1
                or not target.size or target.shape != tolerance.shape
                or not np.isfinite([target, tolerance]).all() or np.any(tolerance <= 0)):
            raise ValueError('Joint group needs finite target and positive matching tolerances')
    elif kind == "native":
        if spec.get("name") not in PREDICATES or not isinstance(spec.get("args", {}), dict):
            raise ValueError("Unsupported predicate")
        from .native_groups import descriptors
        list(descriptors(spec))
        if spec['name'] == 'is_A_fluid_in_B':
            args = spec.get('args', {})
            if any(not isinstance(args.get(k), str) or not args[k] for k in ('label_A', 'label_B')):
                raise ValueError('Fluid condition requires explicit source/container labels')
            ratio = args.get('percentage_threshold')
            if type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 < ratio <= 1:
                raise ValueError('Fluid condition requires explicit finite fraction in (0,1]')
            for key in ('B_buffer', 'C_buffer'):
                if key in args and (type(args[key]) not in (int, float) or not math.isfinite(args[key]) or args[key] < 0):
                    raise ValueError('Fluid condition requires nonnegative finite buffer')
    elif kind == 'arm_orientation':
        tolerance = spec.get('rotation_tolerance_deg')
        if (set(spec) != {'kind', 'side', 'rotation_tolerance_deg'}
                or spec.get('side') not in ('left', 'right')
                or type(tolerance) not in (int, float) or not math.isfinite(tolerance)
                or not 0 < tolerance < 180):
            raise ValueError('Orientation hold needs an explicit arm and finite angle tolerance')
    elif kind in ("eef_delta", "arm_still", "gripper", "gripper_still"):
        if spec.get("side") not in ("left", "right"):
            raise ValueError("Invalid arm")
        for key in ("position_tolerance_m", "rotation_tolerance_deg", "tolerance"):
            if key in spec and (not math.isfinite(spec[key]) or spec[key] <= 0):
                raise ValueError("Tolerance must be positive and finite")
        if kind == "gripper" and not 0 <= spec.get("open", -1) <= 1:
            raise ValueError("Native opening must be in [0,1]")
        for key in ("xyz_m", "rotation_deg"):
            value = np.asarray(spec.get(key, [0, 0, 0]), float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("Invalid target vector")
    else:
        raise ValueError(f"Unknown condition {kind!r}; boolean groups use all/any/not with conditions")


def validate_entity_bindings(card):
    """Bindings are judge-only, top-level phase goals; references follow them."""
    def nodes(value):
        if isinstance(value, dict):
            if value.get('kind') in ('bind_entity', 'bound_entity'):
                yield value
            for child in value.values():
                yield from nodes(child)
        elif isinstance(value, list):
            for child in value:
                yield from nodes(child)
    declared = {}
    if list(nodes(card.get('initialization', {}))) or list(nodes(card.get('constraints', []))) or list(nodes(card.get('forbidden', []))):
        raise ValueError('Entity bindings belong to ordered phases, not initialization/global constraints')
    for index, phase in enumerate(card['phases']):
        current = {}
        for item in nodes(phase + card.get('phase_constraints', [[] for _ in card['phases']])[index]):
            name, choices = item['binding'], set(item['entities'])
            if item['kind'] == 'bind_entity':
                if not any(item is root for root in phase) or name in declared or name in current:
                    raise ValueError('Entity can only be bound once as a top-level phase goal')
                if item.get('allow_later_acquisition') and (len(phase) != 1 or
                        card.get('phase_constraints', [[] for _ in card['phases']])[index]):
                    raise ValueError('Later acquisition requires an independent unconstrained acquisition phase')
                current[name] = choices
            elif name not in declared or choices != declared[name]:
                raise ValueError('Bound entity must reference identical choices in a completed earlier phase')
        declared.update(current)
    return set(declared)


def phase_hold_steps(card):
    """Optional phase durations; old cards retain their uniform hold time."""
    durations = card.get('phase_hold_steps', [int(card.get('hold_steps', 3))] * len(card['phases']))
    if (not isinstance(durations, list) or len(durations) != len(card['phases'])
            or any(type(value) is not int or value < 1 for value in durations)):
        raise ValueError('Phase hold durations must be positive integers, one per phase')
    return list(durations)


class TrialScorer:
    def __init__(self, card, initial, predicate, preparation_history=None, preparation_initial=None):
        self.card = deepcopy(card)
        self.initial = deepcopy(initial)
        self.history = [deepcopy(initial)]
        self.history_limit = max(2, temporal.required_window(card)+1)
        self.phases = card["phases"]
        self.bindings = {}
        self.binding_streak = {}
        self.binding_names = validate_entity_bindings(card)
        self.acquisition_streaks = {}
        self.acquisition_steps = {}
        self.completed_bindings = {}
        self.constraints = card.get("constraints", []) + [dict(kind="not", conditions=[c]) for c in card.get("forbidden", [])]
        self.phase_constraints = card.get("phase_constraints", [[] for _ in self.phases])
        if len(self.phase_constraints) != len(self.phases):
            raise ValueError("Phase constraints must align with all phases")
        if not self.phases or any(not p for p in self.phases):
            raise ValueError("A trial needs nonempty phase predicates")
        for p in self.phases + [self.constraints] + self.phase_constraints:
            for item in p:
                validate_condition(item)
        self.hold = int(card.get("hold_steps", 3))
        self.phase_holds = phase_hold_steps(card)
        self.limit = int(card["control_steps"])
        self.minimum = int(card.get("min_steps", 1))
        self.completion_minimum = card.get('completion_min_steps', 1)
        if (type(self.completion_minimum) is not int or
                not 1 <= self.completion_minimum <= self.limit):
            raise ValueError('Invalid final observation horizon')
        if self.hold < 1 or not 1 <= self.minimum <= self.limit:
            raise ValueError("Invalid trial timing")
        self.phase = self.streak = 0
        self.last_step = 0
        self.phase_steps = []
        self.violations = []
        self.done = False
        self.result = None
        self._validate_state(initial)
        # This condition includes an immutable requirement on the handoff.
        # If unmet, no future action can make this a valid scored episode.
        # Reject at the existing preparation boundary, not as a policy failure.
        from .fluid_measurements import initial_baseline_failures
        failures = initial_baseline_failures(card, initial)
        if failures:
            raise ValueError('invalid_initialization: fluid retention baseline: ' + str(failures))
        # Use REAL preparation frames only for rejecting an already completed
        # start. Never prefill policy history/streak or award preparation credit.
        admission_history=preparation_history if preparation_history is not None else self.history
        if preparation_history is not None and (not admission_history or admission_history[-1]!=initial):
            raise ValueError('Preparation history must end at the exact policy handoff')
        initial_checks=[condition(x,initial,initial,predicate,admission_history)
                        for x in self.phases[0]] if (not card.get('allow_initial_goal',False)
                        and card.get('handoff_contract') is None) else []
        self.initial_goal_check=dict(history_frames=len(admission_history),
            skipped=bool(card.get('allow_initial_goal',False)),
            required_frames=temporal.required_window(self.phases[0])+1,
            child_passed=[bool(ok) for ok,_ in initial_checks],
            measured=[e for _,e in initial_checks],
            scope='handoff_admission_only_not_policy_credit')
        if card.get('handoff_contract') is not None:
            from .behavior_contract import validate_handoff, check_handoff
            validate_handoff(card, validate_condition)
            self.initial_goal_check = check_handoff(card, initial, predicate, condition, admission_history,
                                                   preparation_initial=preparation_initial)
        elif not card.get("allow_initial_goal", False) and all(ok for ok,_ in initial_checks):
            raise ValueError("invalid_initialization: first goal already satisfied")
        self.diagnostic_observer = None
        if card.get('diagnostics'):
            from .diagnostics import Observer
            self.diagnostic_observer = Observer(card, initial, predicate,
                                                preparation_history=admission_history,
                                                preparation_initial=preparation_initial)

    @staticmethod
    def _validate_state(state):
        for arm in state["arms"].values():
            values = np.r_[arm["position"], arm["quaternion"], arm["open"]]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite physical robot state")
            qnorm(arm["quaternion"])
        for obj in state.get("objects", {}).values():
            if np.asarray(obj["position"]).shape != (3,) or not np.isfinite(obj["position"]).all():
                raise ValueError("Nonfinite/malformed object state")
            qnorm(obj["quaternion"])

    def update(self, step, state, predicate, *, completion_ready=True):
        step = int(step)
        self._validate_state(state)
        if step < self.last_step:
            raise ValueError("Control step went backwards")
        if self.done or step == self.last_step:
            return self.result
        if step != self.last_step+1:
            raise ValueError("Missing control-step observation: cannot verify constraints/hold")
        self.last_step = step
        # These local-space asset vertices are bound once at reset and never
        # mutated by the observer or predicates. Copy dynamic measurements,
        # but do not duplicate the same mesh for every frame and shadow judge.
        static_geometry = {id(state[key]): state[key] for key in
                           ("native_rigid_bbox_vertices", "native_rigid_support_vertices")
                           if key in state}
        self.history.append(deepcopy(state, static_geometry))
        self.history = self.history[-self.history_limit:]
        phase_before = self.phase
        constraint_specs = self.constraints + self.phase_constraints[self.phase]
        constraint_checks = [condition(spec, state, self.initial, predicate, self.history, self.bindings) for spec in constraint_specs]
        for index, (ok, evidence) in enumerate(constraint_checks):
            if not ok:
                self.violations.append(dict(step=step, constraint=index, evidence=evidence))
        checks = [condition(x, state, self.initial, predicate, self.history, self.bindings) for x in self.phases[self.phase]]
        candidates = {spec['binding']: set(value['matched_entities'])
            for spec, (_, value) in zip(self.phases[self.phase], checks)
            if spec['kind'] in ('bind_entity', 'bound_entity')}
        if all(x[0] for x in checks):
            overlap = {key: values & self.binding_streak.get(key, values) for key, values in candidates.items()}
            continuous = all(overlap.values())
            self.streak = self.streak+1 if continuous else 1
            self.binding_streak = overlap if continuous else candidates
        else:
            self.streak = 0
            self.binding_streak = {}
        final_ready = self.phase < len(self.phases)-1 or (step >= self.completion_minimum and completion_ready)
        if self.streak >= self.phase_holds[self.phase] and step >= self.minimum and final_ready:
            for spec in self.phases[self.phase]:
                if spec['kind'] == 'bind_entity':
                    self.bindings[spec['binding']] = sorted(self.binding_streak[spec['binding']])
                elif spec['kind'] == 'bound_entity':
                    self.completed_bindings[spec['binding']] = sorted(self.binding_streak[spec['binding']])
            self.binding_streak = {}
            self.phase_steps.append(step)
            self.phase += 1
            self.streak = 0
        # The caption may permit abandoning A and completing the same chain on B.
        # Certify B independently, never infer its acquisition from A's phase.
        # Commit after evaluating the current goal: acquisition must precede it.
        for index, phase in enumerate(self.phases):
            if index > phase_before:
                break
            for spec in phase:
                if spec['kind'] != 'bind_entity' or not spec.get('allow_later_acquisition'):
                    continue
                name = spec['binding']
                counts = self.acquisition_streaks.setdefault(name, {})
                certified = self.acquisition_steps.setdefault(name, {})
                for entity, check in spec['entities'].items():
                    ok, _ = condition(check, state, self.initial, predicate, self.history, self.bindings)
                    counts[entity] = counts.get(entity, 0)+1 if ok else 0
                    if counts[entity] >= self.phase_holds[index] and step >= self.minimum:
                        certified.setdefault(entity, step)
                if index < self.phase:
                    self.bindings[name] = sorted(set(self.bindings.get(name, [])) | set(certified))
        self.done = self.phase == len(self.phases) or step >= self.limit
        self.result = dict(done=self.done, success=self.phase == len(self.phases) and not self.violations,
                           goal_achieved=self.phase == len(self.phases), constraints_satisfied=not self.violations,
                           stages_completed=self.phase, stages_total=len(self.phases),
                           phase_completion_steps=self.phase_steps.copy(), control_steps=step,
                           violation_count=len(self.violations), first_violation=self.violations[0] if self.violations else None,
                           terminal_reason=("constraint_violation" if self.violations else "goal") if self.phase == len(self.phases) else "timeout" if self.done else None,
                           measured_checks=[x[1] for x in checks])
        if self.binding_names:
            self.result['entity_bindings'] = deepcopy(self.bindings)
            self.result['completed_entity_bindings'] = deepcopy(self.completed_bindings)
            if self.acquisition_steps:
                self.result['entity_acquisition_steps'] = deepcopy(self.acquisition_steps)
        if self.diagnostic_observer is not None:
            self.diagnostic_observer.observe(step, state, predicate, phase_before, self.phases[phase_before],
                                             checks, constraint_specs, constraint_checks)
            if self.done:
                self.result['diagnostics'] = self.diagnostic_observer.result(self.result)
        return self.result
