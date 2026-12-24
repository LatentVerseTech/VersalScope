"""An unconstrained-target stacking skill, using existing native predicates.

Internal object names may differ across layouts. This card asks for ANY pair;
it must not be presented as a specified-object language or whole-task score.
"""
from copy import deepcopy
from itertools import permutations

from .catalog import native, validate
from .temporal import grasp_spec


def card(initialization, labels=('bowl0', 'bowl1', 'bowl2')):
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError('Distinct stackable object labels required')
    if initialization.get('kind') != 'native_prefix':
        raise ValueError('This isolated operation requires a held-object start')
    pairs = []
    for bottom, top in permutations(labels, 2):
        pairs.append(dict(kind='all', conditions=[
            native('is_stacked', label_list=[bottom, top], xy_threshold=.04, in_order=True),
            native('is_axis_up', label=bottom, axis=[0, 0, 1], threshold=7),
            native('is_axis_up', label=top, axis=[0, 0, 1], threshold=45),
            *[dict(kind='object_settled', label=label, window_steps=12,
                   max_translation_m=.005, max_rotation_deg=5) for label in (bottom, top)]]))
    init = deepcopy(initialization)
    # A real stable right-hand grasp, not an assumption based on closed fingers.
    init['postconditions'] = [dict(kind='count', min=1, max=1,
        conditions=[grasp_spec(label, 'right') for label in labels]),
        dict(kind='not', conditions=[dict(kind='any', conditions=[
            native('is_stacked', label_list=list(pair), xy_threshold=.04, in_order=True)
            for pair in permutations(labels, 2)])])]
    result = dict(id='stack-two-bowls-held', task='stack_bowls', layer='execution',
        skill='stack_pair', score_scope='custom_subtask', initialization=init,
        caption='Stack any two bowls together, then release them and leave the stack stable.',
        phases=[[dict(kind='any', conditions=pairs), native('is_all_gripper_open', open_threshold=.8)]],
        # Preserve the native 800-step total ceiling, including the longest
        # preparation. A short arbitrary budget had truncated the source tail.
        control_steps=800 - int(init['max_steps']), hold_steps=3, readiness='implemented_unvalidated',
        split='development_exposure_unknown', negative_controls=['goal_not_achieved'],
        capabilities=dict(execution=['stack', 'place_release']), instruction_regime='fixed_subtask',
        outcome_note='Any two bowls, not prescribed identity and not official three-bowl completion. '
            'Preparation labels differ by layout; no runtime privileged policy input. '
            'Layout11 construction uses an archived 80k development success; not model-independent held-out evidence.')
    validate(result, {'stack_bowls'})
    return result
