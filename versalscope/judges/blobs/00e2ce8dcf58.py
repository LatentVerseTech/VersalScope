"""Read-only relative axial rotation/advance; no torque or thread-contact claim."""
import math
import numpy as np
from .temporal import rotation


def validate(spec):
    for key in ('label', 'reference'):
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError('Explicit rigid object and reference required')
    if spec['label'] == spec['reference'] or spec.get('axis') not in (0, 1, 2):
        raise ValueError('Distinct bodies and a reference-local axis required')
    if type(spec.get('window_steps')) is not int or not 2 <= spec['window_steps'] <= 1000:
        raise ValueError('Bounded rotation history required')
    if spec.get('direction') not in (-1, 0, 1):
        raise ValueError('Direction must be signed or explicitly either direction')
    for key in ('min_rotation_deg', 'min_advance_m', 'max_tilt_deg'):
        value = spec.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Explicit positive rotation, advance and tilt thresholds required')
    if spec['max_tilt_deg'] >= 90:
        raise ValueError('Axial rotation is undefined for a perpendicular body axis')


def measure(spec, history):
    if history is None or len(history) < 2:
        return False, {'reason': 'insufficient_observation_window'}
    states = history[-spec['window_steps']-1:]
    axis = spec['axis']; u, v = (axis+1) % 3, (axis+2) % 3
    angles, positions, tilts = [], [], []
    for state in states:
        obj, ref = (state['objects'][spec[k]] for k in ('label', 'reference'))
        inverse = rotation(ref['quaternion']).T
        relative = inverse @ rotation(obj['quaternion'])
        projected = relative[:, u]
        if np.linalg.norm(projected[[u, v]]) < 1e-8:
            return False, {'reason': 'undefined_axial_projection'}
        angles.append(math.atan2(projected[v], projected[u]))
        positions.append((inverse @ (np.asarray(obj['position'])-np.asarray(ref['position'])))[axis])
        tilts.append(math.degrees(math.acos(np.clip(relative[axis, axis], -1, 1))))
    unwrapped = np.unwrap(angles)
    signed = float(np.degrees(unwrapped[-1]-unwrapped[0]))
    progress = abs(signed) if spec['direction'] == 0 else signed*spec['direction']
    advance = float(positions[0]-positions[-1])
    evidence = dict(signed_rotation_deg=signed, net_rotation_deg=progress,
        axial_advance_m=advance, maximum_axis_tilt_deg=max(tilts),
        max_sample_rotation_deg=float(np.degrees(abs(np.diff(unwrapped))).max()))
    passed = (progress >= spec['min_rotation_deg'] and advance >= spec['min_advance_m']
              and max(tilts) <= spec['max_tilt_deg'])
    return bool(passed), evidence
