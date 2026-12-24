"""Opt-in, pure definitions for the visible recorded layout-6 T handoff.

The caller writes the returned tape into a NEW package and resolves the
relative tape name there. This module never reads, writes, or replays a file.
"""
from copy import deepcopy


SOURCE_EPISODE = (
    'outputs/astra_play/incoming/quota_resume_20261013_003/native/branch-00006/'
    'attempt_00000/play/decision_0000/episode')
SOURCE_TAPE = (
    'outputs/dojoscope-atomic-budgets-v1/modules/dojoscope-recovery-t-piece-v1/'
    'tapes/push_T-s0-l6.json')
TAPE_RELATIVE = 'preparations/reviewed-push-t-s0-l6-f440.json'
SOURCE_FRAME = 440
PREVIEW_VIEWS = (0, 1, 2)


def reviewed_t_tape_data(source_tape, recorded_actions):
    """Return the original executed prefix, stopped at recorded frame 440.

    ``recorded_actions`` is the existing episode's executed_action sequence
    (expert_action only for legacy rows without that field). Recorder frame
    n precedes command n, so the requested observation is actions[:440].
    The old 300-command tape has no additional ancestor commands.
    """
    if (source_tape.get('task'), source_tape.get('seed'), source_tape.get('layout')) != ('push_T', 0, 6):
        raise ValueError('Expected the recorded native push_T seed-0 layout-6 tape')
    if len(recorded_actions) < SOURCE_FRAME:
        raise ValueError('The existing recording does not reach the selected handoff')
    result = deepcopy(source_tape)
    result.update(actions=deepcopy(recorded_actions[:SOURCE_FRAME]), source_frame=SOURCE_FRAME,
                  preparation_only=True, model_score_inherited=False)
    return result


def repair_reviewed_t_start(card, layout):
    """Return a new card sharing the visible frame-440 start at layout 6.

    All counterfactual goals that inherit this recording use the same start.
    Their handoff/grasp requirements and goals are not relaxed. Other layouts
    and recordings are unchanged. TAPE_RELATIVE must be materialized and made
    package-relative/absolute by the caller before freezing or evaluation.
    """
    result = deepcopy(card)
    if layout != 6 or result.get('task') != 'push_T':
        return result
    variant = result.get('layout_variants', {}).get('0:6')
    if variant is not None:
        result['layout_variants']['0:6'] = repair_reviewed_t_start(variant, layout)
        return result
    initialization = result.get('initialization', {})
    path = initialization.get('by_identity', {}).get('0:6', '')
    if (result.get('source_start_frame') == SOURCE_FRAME
            and path.endswith('/' + TAPE_RELATIVE)):
        # Reusing this immutable recorded prefix is not a changed initial state.
        return result
    same_recording = result.get('source_episode_start', '').endswith(SOURCE_EPISODE)
    if (initialization.get('kind') != 'native_prefix' or not (
            path.endswith('/push_T-s0-l6.json') or path == TAPE_RELATIVE
            or same_recording and result.get('source_start_frame') in (300, SOURCE_FRAME))):
        return result
    initialization['by_identity']['0:6'] = TAPE_RELATIVE
    initialization['max_steps'] = SOURCE_FRAME
    result['source_start_frame'] = SOURCE_FRAME
    handoff = result.get('handoff_contract', {})
    if isinstance(handoff.get('description'), str):
        handoff['description'] = handoff['description'].replace('第 300 帧', '第 440 帧')
    return result
