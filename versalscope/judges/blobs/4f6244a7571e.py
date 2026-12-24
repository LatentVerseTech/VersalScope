"""Correct reviewed training references; never infer exposure from model scores."""
from copy import deepcopy
from pathlib import Path
import sqlite3


def repair_reviewed_exposure(card, exposure, project):
    value = deepcopy(exposure)
    key = card.get('semantic_key', '').removesuffix('-random')
    identifier = card['id']
    refs = None
    status = value.get('status')
    reason = None
    if key == 't-place-beside-pad':
        status, refs = 'iid', [(2635, 0), (2604, 3), (2681, 0)]
        reason = '训练明确包含红T放在灰T左侧/旁边并释放；不再把垫外放置误算未见要求。'
    elif key in ('tic-remove-o', 'tic-remove-x'):
        status, refs = 'iid', [(2196, 11), (2111, 11)]
        reason = '训练已有从棋盘撤下O至右侧及撤下X放桌面的要求；本组按已见撤子保守归IID，不把目的地方位细化冒充新动作。'
    elif key == 'mug-sideways':
        status, refs = 'iid', [(1006, 0)]
        reason = '1006/0明确记载持杯侧放桌面并释放，之后重新抓起；片段后续重抓不抹去已出现的侧放要求。'
    elif key == 'recover-bottle-upright-table':
        status, refs = 'instruction_ood', [(2705, 7), (2793, 7), (2776, 5), (2795, 5)]
        reason = '与bottle-beside-bin采用同一目标划分：已有抓侧倒瓶扶正、交接时放桌及横放，未覆盖竖直释放到桶外右旁的目的地要求；不是把扶正动作本身算未见。'
    elif 'plugged-charger-change-hand' in identifier:
        status, refs = 'instruction_ood', [(2237, 3), (2265, 2), (2288, 2)]
        reason = '初态已插入，要求拔离后交给另一手；同场景445条标注核对结果与charger-unplug一致，交接已见不能覆盖尚未见的已插好起点拔出要求。'
    elif 'fold-right-after-left' in identifier:
        refs, reason = [(900, 1)], '900/1明确是右袖折到衣身；替换误引的900/0左袖，IID判定不变。'
    elif 'swap-confirm-' in identifier:
        refs, reason = [(3393, 5)], '训练3393/5明确按下并松开橙色按钮；替换误引抓块/移块片段。'
    elif 'random-dustpan-after-handover' in identifier:
        refs, reason = [(3402, 2)], '3402/2明确右手持刷、左手抓持移动簸箕；不再引用后续扫入片段。'
    elif key == 'pack-shoe-after-1':
        refs, reason = [(1800, 7), (1802, 7)], '训练包含鞋子放入敞开纸箱，使用对应对象标注，不借玩具车片段代替。'
    elif key == 'pack-hammer-after-2':
        refs, reason = [(1800, 9), (1802, 9)], '训练包含锤子放入敞开纸箱，使用对应对象标注。'
    elif key == 'pack-electric_toothbrush-after-3':
        refs, reason = [(1801, 13), (1802, 5)], '训练包含电动牙刷放入敞开纸箱，使用对应对象标注。'
    if refs is not None:
        path = Path(project) / value.get('database',
            'outputs/dojoscope_training_exposure_20261007_saved_keys/subtasks.sqlite')
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            rows = [db.execute('SELECT episode,segment,task,concise,detail FROM segments '
                'WHERE source=? AND episode=? AND segment=?', ('robodojo_3500', ep, seg)).fetchone()
                for ep, seg in refs]
        if any(row is None for row in rows):
            raise ValueError('Missing previously reviewed annotation: ' + identifier)
        value.update(status=status, database=str(path), evidence=[dict(row) for row in rows], reason=reason,
            evidence_role='positive_seen_requirement' if status == 'iid' else 'related_seen_contrast',
            ood_kind=None if status == 'iid' else 'scene_object_action_goal_transfer')
    return value
