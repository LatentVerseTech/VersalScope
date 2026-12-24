"""Read-only grasp and motion predicates; no controller or scene mutation."""
import math
import numpy as np


def motion_spec(label, side, *, max_gripper_open=None):
    """Declared motion evidence, not contact proof or an aperture-independent grasp classifier."""
    result = dict(kind="object_follows_gripper", label=label, side=side, window_steps=12,
                  max_relative_translation_m=.012, max_relative_rotation_deg=20,
                  min_gripper_travel_m=.02, min_object_lift_m=.04, max_object_distance_m=.35)
    if max_gripper_open is not None:
        result["max_gripper_open"] = max_gripper_open
    return result


def grasp_spec(label, side, *, allow_stationary=False, retention_mode='contact_continuity'):
    """Certify bilateral holding; action cards separately require actual clearance.

    Contact holding permits a tool to roll or slide between contacting jaws.
    A rigid grasp can still be requested explicitly with the legacy bounds.
    Zero lift/travel fields keep older constructors compatible without adding
    an origin-height requirement to a card's collision-geometry clearance.
    """
    result = dict(motion_spec(label, side), min_bilateral_contact_force_n=.1)
    result['retention_mode'] = retention_mode
    if retention_mode == 'contact_continuity':
        result.update(min_object_lift_m=0., min_gripper_travel_m=0.)
    if allow_stationary:
        result['min_gripper_travel_m'] = 0.
    return result


def retention_spec(label, side, *, retention_mode='contact_continuity'):
    """Maintenance AFTER certified acquisition, not a standalone grasp detector."""
    return dict(kind='object_grasp_retained', label=label, side=side,
                max_relative_translation_m=.012, max_relative_rotation_deg=20,
                max_object_distance_m=.35, min_bilateral_contact_force_n=.1,
                retention_mode=retention_mode)


def contact_labels(value):
    if isinstance(value, dict):
        if value.get('kind') in ('no_bilateral_gripper_contact', 'behavior_unheld', 'gripper_support'):
            yield value['label']
        if value.get('kind') in ('object_follows_gripper', 'object_received', 'object_grasp_retained') and 'min_bilateral_contact_force_n' in value:
            yield value['label']
        if value.get('kind') == 'tool_contact_motion' and value.get('require_tool_held'):
            yield value['tool']
        for child in value.values():
            yield from contact_labels(child)
    elif isinstance(value, list):
        for child in value:
            yield from contact_labels(child)


def rotation(q):
    q = np.asarray(q, float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Invalid measured quaternion")
    w,x,y,z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def contact_forces(state, side, label):
    contacts = state.get('contacts', {})
    if contacts.get('unit') != 'N' or contacts.get('processing_disabled') is not False:
        raise ValueError('Missing or disabled native contact observations; no grasp score')
    pair = np.asarray(contacts.get('pairs', {}).get(side, {}).get(label, []), float)
    if pair.shape != (2, 3) or not np.isfinite(pair).all():
        raise ValueError('Invalid bilateral target contact observations; no grasp score')
    return np.linalg.norm(pair, axis=1)


def validate_no_bilateral_contact(spec):
    if spec.get('side') not in ('left','right') or not isinstance(spec.get('label'),str) or not spec['label']:
        raise ValueError('Explicit target and gripper required')
    if (type(spec.get('window_steps')) is not int
            or not (spec['window_steps'] == 0 or 3 <= spec['window_steps'] <= 128)):
        raise ValueError('Contact exclusion needs explicit current-frame 0 or 3..128 consecutive steps')
    force=spec.get('contact_force_n')
    if type(force) not in (int,float) or not math.isfinite(force) or force<=0:
        raise ValueError('Explicit positive contact threshold required')


def no_bilateral_contact(spec,history):
    validate_no_bilateral_contact(spec)
    count=spec['window_steps']+1
    if history is None or len(history)<count:
        return False,dict(required_frames=count,available_frames=len(history or []))
    window=history[-count:]
    # A newly installed observer has no historical readings. Missing old
    # readings mean "not observed yet", never zero force or a crashed worker.
    # Still validate the current sensor and any readings actually present.
    current=contact_forces(window[-1],spec['side'],spec['label'])
    if any(spec['label'] not in s.get('contacts',{}).get('pairs',{}).get(spec['side'],{})
           for s in window[:-1]):
        return False,dict(reason='insufficient_contact_observation_window',required_frames=count)
    forces=np.asarray([contact_forces(s,spec['side'],spec['label']) for s in window[:-1]]+[current])
    bilateral=np.min(forces,axis=1)
    return bool(np.all(bilateral<spec['contact_force_n'])),dict(
        max_bilateral_contact_force_n=float(bilateral.max()),window_steps=spec['window_steps'],
        evidence_scope=('current_frame_no_bilateral_contact_not_support_or_pose_certification'
                        if spec['window_steps'] == 0 else
                        'no_sustained_parallel_jaw_pinch_not_support_or_pose_certification'))


def validate_gripper_support(spec):
    validate_no_bilateral_contact(dict(spec, contact_force_n=spec.get('min_upward_force_n')))


def gripper_support(spec, history):
    """Upward load on the object from either/both fingers, not a bilateral pinch.

    The existing probe observes forces ON each finger. Their opposite sum is
    the force on the target; one loaded finger can support a tilted object.
    Shape and other support relations remain separate task conditions.
    """
    validate_gripper_support(spec)
    count = spec['window_steps']+1
    if history is None or len(history) < count:
        return False, dict(required_frames=count, available_frames=len(history or []))
    side, label = spec['side'], spec['label']
    contact_forces(history[-1], side, label)
    if any(label not in s.get('contacts', {}).get('pairs', {}).get(side, {})
           for s in history[-count:]):
        return False, dict(reason='insufficient_contact_observation_window', required_frames=count)
    upward = []
    for state in history[-count:]:
        contact_forces(state, side, label)
        upward.append(-np.asarray(state['contacts']['pairs'][side][label], float)[:, 2].sum())
    fraction = float(np.mean(np.asarray(upward) >= spec['min_upward_force_n']))
    return fraction >= .5, dict(upward_contact_fraction=fraction,
        mean_upward_force_n=float(np.mean(upward)),
        evidence_scope='native_target_upward_load_from_fingers_not_bilateral_grasp')


def validate_retention(spec):
    if spec.get('retention_mode','rigid') not in ('rigid','contact_continuity'):
        raise ValueError('Unknown declared grasp-retention mode')
    if spec.get('side') not in ('left', 'right') or not isinstance(spec.get('label'), str) or not spec['label']:
        raise ValueError('Retention requires explicit object and arm')
    keys = ('min_bilateral_contact_force_n',)
    if spec.get('retention_mode', 'rigid') == 'rigid':
        keys += ('max_relative_translation_m', 'max_relative_rotation_deg', 'max_object_distance_m')
    for key in keys:
        value = spec.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Explicit positive retention threshold required: ' + key)


def retained(spec, state, initial):
    """No warm-up: reference is the already validated preparation handoff."""
    validate_retention(spec)
    side, label = spec['side'], spec['label']
    local, orientation, distances = [], [], []
    for observation in (initial, state):
        arm, obj = observation['arms'][side], observation['objects'][label]
        delta = np.asarray(obj['position'], float) - np.asarray(arm['position'], float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError('Nonfinite/invalid retention geometry')
        inverse = rotation(arm['quaternion']).T
        local.append(inverse @ delta)
        orientation.append(inverse @ rotation(obj['quaternion']))
        distances.append(float(np.linalg.norm(delta)))
    forces = np.minimum(contact_forces(initial, side, label), contact_forces(state, side, label))
    evidence = dict(relative_translation_m=float(np.linalg.norm(local[1]-local[0])),
        relative_rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(orientation[0].T@orientation[1])-1)/2, -1, 1)))),
        max_object_distance_m=max(distances), min_finger_contact_force_n=forces.tolist(),
        evidence_scope='maintenance_relative_to_validated_handoff_not_acquisition')
    mode=spec.get('retention_mode','rigid')
    # Continuous holding permits sliding/rolling between still contacting jaws.
    # A rigid-grasp task additionally constrains object-to-gripper displacement.
    # Initial AND current bilateral contact retain the acquired hand identity;
    # TrialScorer checks every control step, so release/regrasp cannot pass.
    evidence['retention_mode']=mode
    evidence['evidence_scope']=('continuous_bilateral_contact_from_validated_handoff_not_rigid_attachment'
                                if mode=='contact_continuity' else evidence['evidence_scope'])
    rigid_ok = mode == 'contact_continuity' or (
        evidence['relative_translation_m'] <= spec['max_relative_translation_m'] and
        evidence['relative_rotation_deg'] <= spec['max_relative_rotation_deg'] and
        max(distances) <= spec['max_object_distance_m'])
    passed = (rigid_ok and
              bool(np.all(forces >= spec['min_bilateral_contact_force_n'])))
    return bool(passed), evidence


def validate(spec):
    if spec.get('retention_mode', 'rigid') not in ('rigid', 'contact_continuity'):
        raise ValueError('Unknown declared grasp-retention mode')
    if spec.get("side") not in ("left", "right") or not isinstance(spec.get("label"), str) or not spec["label"]:
        raise ValueError("Temporal grasp evidence requires object and arm")
    if type(spec.get("window_steps")) is not int or not 3 <= spec["window_steps"] <= 128:
        raise ValueError("Temporal evidence needs 3..128 consecutive steps")
    received = spec.get('kind') == 'object_received'
    contact_hold = spec.get('retention_mode', 'rigid') == 'contact_continuity'
    if (received or contact_hold) and 'min_bilateral_contact_force_n' not in spec:
        raise ValueError('Receiving/contact holding requires bilateral target contact')
    keys = () if contact_hold else (
        'max_relative_translation_m', 'max_relative_rotation_deg', 'max_object_distance_m')
    if not received and not contact_hold:
        keys += ('min_object_lift_m',)
        travel = spec.get('min_gripper_travel_m', -1)
        if (isinstance(travel, bool) or not math.isfinite(travel) or travel < 0
                or travel == 0 and 'min_bilateral_contact_force_n' not in spec):
            raise ValueError('Zero travel is only valid with bilateral grasp contact')
    for key in keys:
        if not math.isfinite(spec.get(key, -1)) or spec.get(key, -1) <= 0:
            raise ValueError("Explicit positive temporal threshold required: " + key)
    if contact_hold and not received and 'min_object_lift_m' in spec:
        lift = spec['min_object_lift_m']
        if type(lift) not in (int, float) or not math.isfinite(lift) or lift < 0:
            raise ValueError('Optional contact-hold lift threshold must be nonnegative')
    if "max_gripper_open" in spec and not 0 < spec["max_gripper_open"] < 1:
        raise ValueError("Explicit closed-gripper bound required")
    if 'min_bilateral_contact_force_n' in spec:
        force = spec['min_bilateral_contact_force_n']
        if isinstance(force, bool) or not math.isfinite(force) or force <= 0:
            raise ValueError('Explicit positive bilateral force threshold required')


def following(spec, history, initial):
    validate(spec)
    count = spec["window_steps"] + 1
    if history is None or len(history) < count:
        return False, dict(reason="insufficient_observation_window", required_frames=count,
                           available_frames=len(history or []))
    window = history[-count:]
    side, label = spec["side"], spec["label"]
    # Live play can introduce an object observer after the replay prefix.
    # Missing old readings are not measured motion; let real frames replace
    # them in the existing window instead of crashing or padding the history.
    if any(label not in s["objects"] for s in window):
        return False, dict(reason="insufficient_object_observation_window",
                           label=label, required_frames=count)
    arms = [s["arms"][side] for s in window]
    objects = [s["objects"][label] for s in window]
    ap = np.asarray([a["position"] for a in arms], float)
    op = np.asarray([o["position"] for o in objects], float)
    opening = np.asarray([a["open"] for a in arms], float)
    if not np.isfinite(np.r_[ap.ravel(), op.ravel(), opening]).all():
        raise ValueError("Nonfinite measured motion")
    ar = np.asarray([rotation(a["quaternion"]) for a in arms])
    obr = np.asarray([rotation(o["quaternion"]) for o in objects])
    # Robot and objects use the same env-relative world frame in RoboDojo.
    local = np.einsum("nij,nj->ni", ar.transpose(0,2,1), op-ap)
    local_r = ar.transpose(0,2,1) @ obr
    relative_rotation = local_r[0].T @ local_r
    angles = np.rad2deg(np.arccos(np.clip((np.trace(relative_rotation,axis1=1,axis2=2)-1)/2,-1,1)))
    evidence = dict(relative_translation_m=float(np.linalg.norm(local-local[0],axis=1).max()),
                    relative_rotation_deg=float(angles.max()),
                    gripper_travel_m=float(np.linalg.norm(ap-ap[0],axis=1).max()),
                    min_object_lift_m=float((op[:,2]-initial["objects"][label]["position"][2]).min()),
                    max_gripper_open=float(opening.max()),
                    max_object_distance_m=float(np.linalg.norm(op-ap,axis=1).max()),
                    window_steps=spec["window_steps"],
                    opening_filter_applied="max_gripper_open" in spec,
                    evidence_scope="motion_consistency_only_not_contact_certification")
    received = spec.get('kind') == 'object_received'
    contact_hold = (spec.get('retention_mode') == 'contact_continuity'
                    and 'min_bilateral_contact_force_n' in spec)
    lift = spec.get('min_object_lift_m', 0.) if contact_hold else spec.get('min_object_lift_m')
    height_required = not received and (not contact_hold or lift > 0)
    height_ok = not height_required or evidence['min_object_lift_m'] >= lift
    rigid_motion = contact_hold or (evidence["relative_translation_m"] <= spec["max_relative_translation_m"] and
              evidence["relative_rotation_deg"] <= spec["max_relative_rotation_deg"] and
              (received or evidence["gripper_travel_m"] >= spec["min_gripper_travel_m"]) and
              evidence["max_object_distance_m"] <= spec["max_object_distance_m"])
    passed = (rigid_motion and height_ok and
              ("max_gripper_open" not in spec or evidence["max_gripper_open"] <= spec["max_gripper_open"]))
    if 'min_bilateral_contact_force_n' in spec:
        current = contact_forces(window[-1], side, label)
        if any(label not in s.get('contacts',{}).get('pairs',{}).get(side,{})
               for s in window[:-1]):
            return False, dict(evidence, reason='insufficient_contact_observation_window',
                               required_frames=count)
        forces = [contact_forces(state, side, label) for state in window[:-1]] + [current]
        minimum = np.min(forces, axis=0)
        contact_ok = bool(np.all(minimum >= spec['min_bilateral_contact_force_n']))
        evidence.update(evidence_scope=('bilateral_target_contact_with_separately_declared_clearance_not_rigid_attachment'
                                       if contact_hold else 'lifted_motion_retention_and_bilateral_target_contact'),
                        retention_mode=spec.get('retention_mode', 'rigid'),
                        origin_lift_requirement_applied=height_required,
                        min_finger_contact_force_n=minimum.tolist(), bilateral_contact_passed=contact_ok)
        passed = passed and contact_ok
    if received and not contact_hold:
        evidence['evidence_scope'] = 'receiver_relative_stability_and_contact_not_support_or_prior_drop_certification'
    return bool(passed), evidence


def required_window(value):
    if isinstance(value, dict):
        own = value.get("window_steps", 0) if value.get("kind") in ("object_follows_gripper", "object_received", "object_settled", "object_supported_by", "gripper_support", "no_bilateral_gripper_contact", "object_axial_motion", "garment_local_rest", "garment_patch_rest", "garment_follows_gripper", "garment_on_table", "fluid_retained", "fluid_outflow") else 0
        # These evaluators explicitly use one current observation when their
        # stability requirement is disabled (handoff/following geometry).
        if (value.get('kind') in ('garment_local_rest', 'garment_patch_rest',
                'garment_follows_gripper', 'garment_on_table')
                and value.get('require_stable') is False):
            own = 0
        return max([own]+[required_window(v) for v in value.values()])
    if isinstance(value, list):
        return max([0]+[required_window(v) for v in value])
    return 0


def validate_settled(spec):
    if not isinstance(spec.get("label"), str) or not spec["label"]:
        raise ValueError("Settling evidence requires an object")
    if type(spec.get("window_steps")) is not int or not 3 <= spec["window_steps"] <= 128:
        raise ValueError("Settling evidence needs 3..128 consecutive steps")
    for key in ("max_translation_m", "max_rotation_deg"):
        if not math.isfinite(spec.get(key, -1)) or spec.get(key, -1) <= 0:
            raise ValueError("Explicit positive settling threshold required")


def settled(spec, history):
    validate_settled(spec)
    n = spec["window_steps"]+1
    if history is None or len(history) < n:
        return False, dict(reason="insufficient_observation_window")
    if any(spec["label"] not in s["objects"] for s in history[-n:]):
        return False, dict(reason="insufficient_object_observation_window",
                           label=spec["label"], required_frames=n)
    objects = [s["objects"][spec["label"]] for s in history[-n:]]
    p = np.asarray([o["position"] for o in objects], float)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite object position")
    r = np.asarray([rotation(o["quaternion"]) for o in objects])
    angles = np.rad2deg(np.arccos(np.clip((np.trace(r[0].T@r,axis1=1,axis2=2)-1)/2,-1,1)))
    evidence = dict(translation_m=float(np.linalg.norm(p-p[0],axis=1).max()), rotation_deg=float(angles.max()))
    return evidence["translation_m"] <= spec["max_translation_m"] and evidence["rotation_deg"] <= spec["max_rotation_deg"], evidence
