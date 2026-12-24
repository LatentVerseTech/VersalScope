"""Read-only native functional-joint ratios; no rewards or control commands.

The native predicates use ANY parent joint and strict inequalities. Keep the
same ratios without clipping; raw position units are not guessed as metres.
"""
import math

PREDICATES = {'is_joint_position_below_ratio', 'is_joint_position_above_ratio'}


def targets(value):
    if isinstance(value, dict):
        if value.get('kind') == 'native' and value.get('name') in PREDICATES:
            args = value['args']
            yield args['label'], args.get('tag')
        for child in value.values():
            yield from targets(child)
    elif isinstance(value, list):
        for child in value:
            yield from targets(child)


class JointRatios:
    def __init__(self, layout, requested, env_idx=0):
        self.bindings = []
        for label, tag in sorted(set(requested)):
            name = layout.get_instance_name(label=label, env_idx=env_idx)
            metadata = layout.get_instance_metadata(inst_name=name, env_idx=env_idx)
            functional = metadata.get('passive', {}).get('functional', {})
            joints = functional.get(tag, {}).get('parent_joint', [])
            if isinstance(joints, str):
                joints = [joints]
            if not isinstance(tag, str) or not tag or not joints:
                raise ValueError('Missing declared native functional joint: '+str((label, tag)))
            obj = layout.get_scene_object(inst_name=name, env_idx=env_idx)
            self.bindings.append((label, tag, obj, tuple(dict.fromkeys(joints))))

    def read(self):
        result = {}
        for label, tag, obj, joints in self.bindings:
            measured = {}
            for joint in joints:
                info = obj.get_joint_info(joint)
                try:
                    position, lower, upper = (float(info[k]) for k in ('position', 'lower', 'upper'))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError('Missing native functional-joint measurement') from exc
                if not all(math.isfinite(v) for v in (position, lower, upper)) or upper <= lower:
                    raise ValueError('Invalid native functional-joint range/position')
                measured[joint] = dict(position=position, lower=lower, upper=upper,
                    ratio=(position-lower)/(upper-lower), raw_unit='native_joint_unit_unspecified')
            result.setdefault(label, {})[tag] = measured
        return result


def scalars(spec, state):
    if spec.get('kind') != 'native' or spec.get('name') not in PREDICATES:
        return {}
    if 'native_joint_ratios' not in state:
        return {}  # Legacy traces stay missing, not reconstructed or set to zero.
    args = spec['args']
    measured = state['native_joint_ratios'][args['label']][args['tag']]
    ratios = [j['ratio'] for j in measured.values()]
    if not ratios or not all(math.isfinite(v) for v in ratios):
        raise ValueError('Missing/nonfinite joint ratio diagnostic')
    threshold = args['percentage']
    margins = [threshold-r if spec['name']=='is_joint_position_below_ratio' else r-threshold for r in ratios]
    return dict(joint_ratio_min=min(ratios), joint_ratio_max=max(ratios),
        joint_threshold_ratio=float(threshold), joint_threshold_best_margin=max(margins))
