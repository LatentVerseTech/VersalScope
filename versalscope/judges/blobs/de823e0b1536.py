"""Strengthen a NEW placement card: aperture is not proof of release."""
from copy import deepcopy


def upgrade(card):
    if card.get('skill')!='place_release' or len(card.get('phases',[]))!=1:
        raise ValueError('One prepared placement goal required')
    initial=card.get('initialization',{})
    grasps=[p for p in initial.get('postconditions',[]) if p.get('kind')=='object_follows_gripper']
    if initial.get('kind')!='native_prefix' or len(grasps)!=1:
        raise ValueError('Placement must start with one certified held object')
    g=grasps[0]
    if 'min_bilateral_contact_force_n' not in g:raise ValueError('Contact-certified start required')
    result=deepcopy(card);result['id']=card['id']+'-contact'
    result['phases'][0].append(dict(kind='no_bilateral_gripper_contact',label=g['label'],side=g['side'],
        window_steps=12,contact_force_n=g['min_bilateral_contact_force_n']))
    result['release_measurement_contract']='support_height_settled_open_and_no_parallel_jaw_pinch'
    result['outcome_note']='Requires measured release in addition to original height/settling goals; not precise XY placement or upright orientation.'
    return result


def cover_release(card):
    """Finalize cup placement in every cover phase, not merely XY occlusion.

    New definitions only. The native coverage geometry and all original
    ordering, prohibition, layout and budget semantics remain unchanged.
    """
    if card.get('task')!='cover_blocks' or not card.get('id','').startswith('cover-'):
        raise ValueError('An explicit cover subtask is required')
    if card.get('release_measurement_contract'):
        raise ValueError('Do not apply the release contract twice')
    def cup_lists(value):
        if isinstance(value,dict):
            if value.get('kind')=='native' and value.get('name') in (
                    'is_A_covered_by_any_of_B','is_A_not_covered_by_any_of_B'):
                yield tuple(value['args']['label_B_list'])
            for v in value.values():yield from cup_lists(v)
        elif isinstance(value,list):
            for v in value:yield from cup_lists(v)
    groups=list(cup_lists(card['phases']))
    if not groups or any(g!=groups[0] for g in groups) or len(set(groups[0]))!=len(groups[0]):
        raise ValueError('One consistent explicit cup set required')
    result=deepcopy(card);result.pop('diagnostics',None)
    for phase in result['phases']:
        for cup in groups[0]:
            phase.append(dict(kind='object_settled',label=cup,window_steps=12,
                max_translation_m=.005,max_rotation_deg=5))
            for side in ('left','right'):
                phase.append(dict(kind='no_bilateral_gripper_contact',label=cup,side=side,
                    window_steps=12,contact_force_n=.1))
    result['caption']+=' When placing each cup, release it and let it settle before continuing.'
    result['negative_controls']=list(dict.fromkeys(card.get('negative_controls',['goal_not_achieved'])+['not_released']))
    result['release_measurement_contract']='cover_native_geometry_settled_no_bilateral_pinch_v1'
    return result
