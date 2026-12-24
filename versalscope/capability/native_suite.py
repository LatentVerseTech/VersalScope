"""Additional isolated skills and COMPLETE native system-task coverage.

All native-reset starts and caption grounding still require physical review.
No grasp-plus-insertion case is labelled an already-held insertion test.
"""
from copy import deepcopy


def expand(cards, tasks):
    from .catalog import native
    from .temporal import grasp_spec
    available={t['task']:t for t in tasks}
    # Current complete suite expands only the planner track, not whole-caption
    # evaluation of models trained on current subtask text.
    existing={c['id']:c for c in cards}
    for task in tasks:
        name=task['task']; source=deepcopy(existing['whole-'+name])
        source.update(id='luna-'+name,layer='luna',skill='planner_system',
                      instruction_regime='planner_current_subtask',measurement_scope='integrated_official_task')
        if source['id'] in existing:
            old=existing[source['id']];old.clear();old.update(source)
        else: cards.append(source)
    for card in cards:
        if 'instruction_regime' not in card:
            card['instruction_regime']=('metric_language_challenge' if card.get('family','').startswith('metric_')
                else 'semantic_language_challenge' if card['layer']=='language'
                else 'unreviewed_caption' if card['score_scope']=='custom_subtask' else 'planner_current_subtask')

    def add(identifier,task,skill,caption,phases,capabilities,**kw):
        if task not in available: return
        value=dict(id=identifier,task=task,layer='execution',skill=skill,caption=caption,
            score_scope='custom_subtask',phases=phases,initialization={'kind':'native_reset'},
            readiness='implemented_unvalidated',split='development_exposure_unknown',control_steps=200,
            hold_steps=1,capabilities=capabilities,instruction_regime='training_style_adaptation',
            measurement_scope='isolated_operation_not_official_full_task',
            caption_provenance={'style':'third-person current segment; not claimed verbatim or IID',
                                'semantic_review':'pending_public_RGB'})
        value.update(kw)
        cards.append(value)
    for task,label,noun in [('general_pickup','target','<target>'),('deposit_coin','coin0','coin'),
                            ('plug_in_charger','charger','charger'),('insert_key','key','key')]:
        goal={'kind':'any','conditions':[grasp_spec(label,side,allow_stationary=True) for side in ('left','right')]}
        add('grasp-native-'+task,task,'grasp_following',
            f'From a fixed external view, the robot gripper grasps and lifts the {noun} off the table.',
            [[goal]],{'execution':['stable_grasp']},negative_controls=['goal_not_achieved','empty_grasp'])
    for task in ('push_T','push_T_random'):
        add('push-align-'+task,task,'push_alignment',
            'From a fixed external overhead view, the robot gripper pushes and rotates the T-shaped block on the table until it aligns with the gray T-shaped pad.',
            [[native('is_qpos_close',label_A='t',label_B='target_t',dis_threshold=7),
              native('is_AB_xy_distance_within_threshold',label_A='t',label_B='target_t',threshold=.007)]],
            {'execution':['push'],'generalization':['layout','appearance']},
            forbidden=[native('is_lift',label='t',z_threshold=.01)],
            pair='isolated-push-T',pair_kind='standard_random',variant='random' if task.endswith('_random') else 'standard')
    for side,label,color in [('blue','button2','blue'),('red-left','button0','left red'),('red-right','button1','right red')]:
        add('press-release-'+side,'press_by_number','press_release',
            f'From a fixed external view, the robot gripper presses the {color} button once and withdraws, allowing the button to return to its raised position.',
            [[native('is_joint_position_below_ratio',label=label,percentage=.5,tag='press')],
             [native('is_joint_position_above_ratio',label=label,percentage=.9,tag='press')]],
            {'execution':['rotate_articulate'],'instruction':['object_identity','quantity']},
            constraints=[native('is_joint_position_above_ratio',label=x,percentage=.9,tag='press') for x in ('button0','button1','button2') if x!=label],
            pair='press-target',pair_kind='counterfactual',
            initialization={'kind':'native_reset','preconditions':[
                native('is_joint_position_above_ratio',label=x,percentage=.9,tag='press')
                for x in ('button0','button1','button2')]})
    if "press_by_number" in available:
        initial = next(c["initialization"] for c in cards if c["id"] == "press-release-red-left")
        cards.extend(order_cards(initial))
        cards.extend(count_cards(initial))
    return cards


def button(label, raised):
    return dict(kind='native', name='is_joint_position_above_ratio' if raised else
                'is_joint_position_below_ratio', args=dict(label=label,
                percentage=.9 if raised else .5, tag='press'))


def count_cards(initialization):
    """Exact counts need a common full observation horizon, not prefix success."""
    cards=[]
    for count,word in ((1,'once'),(2,'twice')):
        phases=([[button('button0',False)],[button('button0',True)]]*count
                + [[button('button0',True)]])
        cards.append(dict(id=f'press-count-{count}', task='press_by_number', layer='language',
            skill='press_release', score_scope='custom_subtask',
            caption=f'The robot gripper presses and releases the left red button exactly {word}, '
                    'then leaves it released without pressing it again or pressing any other button.',
            phases=deepcopy(phases), phase_constraints=[[] for _ in range(2*count)]+[[button('button0',True)]],
            constraints=[button('button1',True),button('button2',True)], initialization=deepcopy(initialization),
            control_steps=200, completion_min_steps=200, hold_steps=1,
            pair='left-red-exact-count', pair_kind='counterfactual',
            negative_controls=['goal_not_achieved','wrong_count'],
            capabilities=dict(execution=['rotate_articulate'],instruction=['quantity']),
            readiness='implemented_unvalidated',split='development_exposure_unknown',
            instruction_regime='training_style_adaptation',
            measurement_scope='isolated_sequence_not_official_full_task',
            caption_provenance=dict(style='third-person action segment; not claimed verbatim or IID',
                                    semantic_review='pending_public_RGB')))
    return cards


def order_cards(initialization):
    cards=[]
    for order, labels, words in [('left-right', ('button0','button1'), ('left','right')),
                                  ('right-left', ('button1','button0'), ('right','left'))]:
        first,second=labels
        cards.append(dict(id='press-order-'+order, task='press_by_number', layer='language',
            skill='press_release', score_scope='custom_subtask',
            caption=f'The robot gripper presses and releases the {words[0]} red button, then presses '
                    f'and releases the {words[1]} red button, without pressing the blue button or repeating the first button.',
            phases=[[button(first,False)],[button(first,True)],
                    [button(second,False)],[button(second,True)]],
            phase_constraints=[[button(second,True)],[button(second,True)],
                               [button(first,True)],[button(first,True)]],
            constraints=[button('button2',True)], initialization=deepcopy(initialization),
            control_steps=200, hold_steps=1, pair='red-button-order', pair_kind='counterfactual',
            negative_controls=['goal_not_achieved','wrong_order'],
            capabilities=dict(execution=['rotate_articulate'],instruction=['order']),
            readiness='implemented_unvalidated', split='development_exposure_unknown',
            instruction_regime='training_style_adaptation',
            measurement_scope='isolated_sequence_not_official_full_task',
            caption_provenance=dict(style='third-person action segment; not claimed verbatim or IID',
                                    semantic_review='pending_public_RGB')))
    return cards
