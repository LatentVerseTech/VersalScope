"""Instruction requirements observed in a trajectory, not task completion.

The original four20 comparison has twenty frozen instruction profiles which
separate object selection, operation and destination/direction. Object
interaction establishes agency, but earns no points on its own. Operation and
destination/direction have equal weight when both apply. A full score means the requirements
were observed, not that the final physical result was stable or precise.
No success Boolean is used to assign points. Original judges remain intact.
"""
from copy import deepcopy
import numpy as np

from .instruction_behavior import (Observer, MissingEvidence, nodes, key, position, points as functional_points, local_vertices,
    rotation, vertices, contact_forces, TRANSLATION_RESOLUTION_M as MOVE,
    ROTATION_RESOLUTION_DEG as TURN, REVISION as BEHAVIOR_REVISION)

VERSION = 'instruction_requirements_v1'
REVISION = 15

# Keep the calibrated four20 profiles, including their cached scores. Other
# authored cards use the existing directed-behavior interpreter below; they
# must not be cached forever as "No component profile" after queue expansion.
PROFILE_IDS = frozenset((
    'r4-gx-select-largest-random-concise', 'r4-bv-moving-target-concise',
    'r4-v2-g15-concise', 'r4-bv-insert-charger-concise',
    'r4-bv-turn-key-concise', 'r4-bv-strike-leftmost-concise',
    'recovery-bowl-support-random-concise', 'native-middle-held-mug-hang-random-concise',
    'r4-v2-b05-random-concise', 'r4-ax-red-left-once-concise',
    'r4-gx-t-carry-random-concise', 'scene-mode-tube-roll-beside-stand-concise',
    'scene-natural-t-push-beside-pad-random-concise', 'choice-charger-braced-unplug-concise',
    'choice-hammer-push-shoe-random-concise', 'cloth-operation-cloth-cuff-handover-random-concise',
    'choice-held-mug-invert-concise', 'choice-box-tip-unload-without-grasp-concise',
    'scene-dynamic-language-red-to-black-concise', 'choice-blue-nut-on-pink-bolt-concise',
))


def required_revision(card):
    cid = card['id'].split('--')[0]
    if cid not in PROFILE_IDS:
        if any(s.get('name') == 'is_A_bbox_cover_rect_region' for s in nodes(card['phases'])):
            return 15
        return 14
    return 13 if cid == 'r4-bv-strike-leftmost-concise' else 12


def allof(*specs):
    return dict(kind='all', conditions=list(specs))


def anyof(*specs):
    return dict(kind='any', conditions=list(specs))


def custom(mode, **args):
    return dict(kind='instruction_component', mode=mode, **args)


def profile(card, observer):
    """Authored once per instruction; never selected by model or result."""
    cid = card['id'].split('--')[0]
    specs = list(nodes(card['phases']))
    def find(kind=None, name=None, **fields):
        found = [s for s in specs if (kind is None or s['kind'] == kind)
                 and (name is None or s.get('name') == name)
                 and all(s.get(k) == v for k, v in fields.items())]
        if not found:
            raise ValueError('Instruction predicate absent: '+str((kind, name, fields)))
        return deepcopy(found[0])
    def movement(label):
        return custom('interaction', label=label)
    def held(label, side=None):
        return custom('held_motion', label=label, side=side)
    def descent(label):
        return custom('held_motion', label=label, direction='down')
    def rise(label):
        return custom('held_motion', label=label, direction='up')
    def exact(spec):
        return custom('actual', spec=spec)
    def directed(spec):
        return custom('directed', spec=spec)
    def footprint(label, reference, choices=()):
        return custom('footprint', label=label, reference=reference, choices=list(choices))
    def contact(label, reference):
        return custom('destination_contact',label=label,reference=reference)
    def release(label):
        return custom('release', label=label)
    def holding(label):
        return custom('holding',label=label)
    def placing(label, destination, method=None):
        # Release at the named location and subsequent physical contact are
        # one placement. Contact need not occur in the exact opening frame.
        parts=destination['conditions']
        support=[s for s in parts if s.get('mode')=='destination_contact']
        location=allof(*[s for s in parts if s.get('mode')!='destination_contact'])
        return result(label, (method or [[holding(label)]])+[[release(label)]],
                      [[custom('placed_release',label=label,location=location,support=allof(*support))]])
    def result(label, action, target=None, description=None):
        return dict(object=[[movement(label)]], action=action,
                    **({'target':target} if target else {})), description or {}

    if cid in ('r4-gx-select-largest-random-concise', 'r4-bv-moving-target-concise'):
        if cid.startswith('r4-gx'):
            labels = {s['label'] for s in specs if s['kind'] == 'extension_size'
                      and observer.actual(s, observer.initial)[0]}
            if len(labels) != 1:
                raise MissingEvidence('Largest object is not uniquely identified at handoff')
            label = labels.pop()
        else:
            label = find('object_follows_gripper')['label']
        def selected_grasp(value):
            if value.get('kind') in ('all','any'):
                children=[v for c in value['conditions'] if (v:=selected_grasp(c)) is not None]
                return dict(kind=value['kind'],conditions=children) if children else None
            if value.get('label')==label and value['kind'] in (
                    'object_follows_gripper','extension_clear_of_table','extension_clear_of_initial_support'):
                return exact(value)
            return None
        grasp=[v for s in card['phases'][0] if (v:=selected_grasp(s)) is not None]
        return result(label, [grasp], description={'action':'实际抓持并离开支撑面，不把碰倒造成的中心上移当成抓起'})
    if cid == 'r4-v2-g15-concise':
        labels = {s['condition']['label'] for s in specs if s['kind'] == 'initial_condition'
                  and observer.actual(s, observer.initial)[0]}
        if len(labels) != 1:
            raise MissingEvidence('Held object is not uniquely identified at handoff')
        label = labels.pop()
        baskets=[k for k in observer.initial['objects'] if k.startswith('basket')]
        return placing(label,allof(footprint(label,'basket0',baskets),contact(label,'basket0')))
    if cid == 'r4-bv-insert-charger-concise':
        pair = find('behavior_functional_match')
        return result('charger', [[descent('charger'), custom('functional_region', spec=pair,
                      any_destination=True)]], [[descent('charger'),
            custom('functional_region', spec=pair)]])
    if cid == 'r4-bv-turn-key-concise':
        turn = find('extension_turn')
        context = [exact(s) for s in card['phase_constraints'][0]]
        # Rotation itself and the instructed clockwise sign are distinct.
        return result('key', [[held('key'), custom('rotation', label='key',min_degrees=turn['min_degrees']), *context]],
                      [[directed(turn), *context]])
    if cid == 'r4-bv-strike-leftmost-concise':
        hit = find('extension_tool_contact_event')
        any_hit = deepcopy(hit)
        any_hit.pop('contact_region', None)
        clearance=find(name='is_A_point_above_B_point_by_z_range')
        return result('mallet', [[held('mallet'), exact(any_hit)],
                      [holding('mallet'),custom('mallet_head_clearance',spec=clearance)]],
                      [[held('mallet'), exact(hit)]])
    if cid == 'recovery-bowl-support-random-concise':
        pairs = find('bind_entity')['entities']
        selected = [k for k,v in pairs.items() if all(observer.actual(s, observer.initial)[0]
                    for s in nodes(v) if s['kind'] == 'initial_condition')]
        if len(selected) != 1:
            raise MissingEvidence('Initial upper bowl pair is ambiguous')
        _, label, target = selected[0].split('|')
        return placing(label,allof(footprint(label,target,
                       [k for k in observer.initial['objects'] if k.startswith('bowl') and k!=label]),contact(label,target)),
                       [[rise(label)],[holding(label)]])
    if cid == 'native-middle-held-mug-hang-random-concise':
        pair = find('behavior_functional_match')
        label=pair['label'];target=allof(custom('functional_region',spec=pair),contact(label,pair['reference']))
        return placing(label,target,[[holding(label),custom('functional_region',spec=pair,any_destination=True)]])
    if cid == 'r4-v2-b05-random-concise':
        axes = [s for s in specs if s.get('name','').startswith('is_garment_pointA_close')]
        obj = custom('cloth_interaction', label='target', point='left_sleeve')
        # Both axis changes describe the same material patch, in the same frame.
        return dict(object=[[obj]], action=[[obj, custom('cloth_fold', specs=axes)],
                    [exact(find('garment_released'))]],
                    target=[[obj, *[exact(s) for s in axes]],
                            [exact(find('garment_released')), *[exact(s) for s in axes],
                             custom('cloth_height',spec=find('garment_local_rest'))]]), {}
    if cid == 'r4-ax-red-left-once-concise':
        down = find(name='is_joint_position_below_ratio')
        up = find(name='is_joint_position_above_ratio')
        return dict(object=[[custom('joint_interaction', spec=down)]],
                    action=[[exact(down)], [directed(up)]]), {}
    if cid == 'r4-gx-t-carry-random-concise':
        return placing('t',allof(footprint('t','target_t'),contact('t','__native_table__'),custom('alignment',
                       spec=find(name='is_qpos_close'))),[[rise('t')],[holding('t')]])
    if cid in ('scene-mode-tube-roll-beside-stand-concise',
               'scene-natural-t-push-beside-pad-random-concise'):
        push = [custom('method', spec=s) for s in specs if s['kind'] == 'extension_push']
        label = find('extension_push')['label']
        # Side is a semantic choice: require actually being on that side, not
        # a 3 mm improvement while still heading to the wrong destination.
        target = find('behavior_left_of')
        region = find('extension_region')
        return result(label, [[anyof(*push)]], [[movement(label), exact(target), exact(region)]])
    if cid == 'choice-charger-braced-unplug-concise':
        # Both hands must act simultaneously; either arm can be the brace.
        branches = []
        for side, other in [('left','right'), ('right','left')]:
            branches.append(allof(held('charger', other), custom('held_motion', label='charger',
                side=other, direction='up'), exact(dict(kind='not',conditions=[
                    find('extension_no_hand_contact',label='socket',side=side)])),
                    exact(find('extension_object_still_history',label='socket'))))
        return result('charger', [[anyof(*branches)]],
                      [[held('charger'), exact(find('extension_clear_of_object', label='charger'))]])
    if cid == 'choice-hammer-push-shoe-random-concise':
        method = custom('method', spec=find('tool_contact_motion'))
        return dict(object=[[held('hammer')], [movement('shoe')]], action=[[method]],
                    target=[[movement('shoe'), exact(find('behavior_left_of')),
                             exact(find('extension_region'))]]), {}
    if cid == 'cloth-operation-cloth-cuff-handover-random-concise':
        hands = [deepcopy(s) for s in card['phases'][0]]
        for s in hands:
            s.update(require_stable=False, min_lift_m=0.)
        received = deepcopy(card['phases'][1][0])
        received.update(require_stable=False, min_lift_m=0.)
        return dict(object=[[custom('cloth_interaction', label='target', point='left_sleeve')]],
                    action=[[exact(s) for s in hands]],
                    target=[[exact(received), exact(card['phases'][1][1])]]), {}
    if cid == 'choice-held-mug-invert-concise':
        axis=find(name='is_axis_up');label=axis['args']['label']
        return placing(label,allof(custom('axis_hemisphere',spec=axis),contact(label,'__native_table__')),
                       [[held(label),custom('axis_hemisphere',spec=axis)],[holding(label)]])
    if cid == 'choice-box-tip-unload-without-grasp-concise':
        pushes = [custom('method', spec=s) for s in specs if s['kind']=='extension_push']
        return result('box', [[anyof(*pushes)]], [[custom('unloading', label='box',
                      contents=['car','shoe','hammer'])]])
    if cid == 'scene-dynamic-language-red-to-black-concise':
        fluid = find(name='is_A_fluid_in_B')
        return result('bottle_0', [[custom('rotation', label='bottle_0')],
                                  [holding('bottle_0'),custom('outflow', spec=fluid, label='bottle_0')],
                                  [custom('upright_held',label='bottle_0')]],
                      [[holding('bottle_0'), directed(fluid)]])
    if cid == 'choice-blue-nut-on-pink-bolt-concise':
        return placing('nut0',allof(footprint('nut0','bolt1',['bolt0','bolt1']),contact('nut0','bolt1')),
                       [[descent('nut0'),anyof(footprint('nut0','bolt0'),footprint('nut0','bolt1'))]])
    raise ValueError('No component profile for frozen instruction '+cid)


class Components(Observer):
    def __init__(self, card, initial, condition):
        super().__init__(card, initial, condition)
        self.components = None  # initial native observations are loaded first
        self.achieved = {}
        self.component_missing = {}
        self.component_stage = {}
        self.component_reference = {}
        self.component_earned = {}
        self.component_evidence = {}
        self.pending_placements = {}
        self.last_verdict = None
        self.global_violations = []
        self.constraint_missing = set()
        self.turn_net = 0.
        self.turn_previous = None
        self.turn_observed = False
        self.controlled_turn_net = 0.
        self.press_count = 0
        self.press_armed = True
        self.track_turn = next((s for s in self.requirements if s['kind']=='extension_turn'),None)
        self.track_press = (next((s for s in self.requirements if s.get('name')=='is_joint_position_below_ratio'),None)
                            if card['id'].startswith('r4-ax-red-left-once-concise') else None)
        self.track_pour = (next((s for s in self.requirements if s.get('name')=='is_A_fluid_in_B'),None)
                           if card['id'].startswith('scene-dynamic-language-red-to-black-concise') else None)
        if self.track_turn:
            self.turn_previous=self.yaw(initial,self.track_turn)

    @staticmethod
    def yaw(state,spec):
        relative=rotation(state['objects'][spec['reference']]['quaternion']).T@rotation(state['objects'][spec['label']]['quaternion'])
        v=relative[:,0]
        return float(np.arctan2(v[1],v[0])) if np.linalg.norm(v[:2])>=.5 else None

    def actual(self,spec,state):
        if spec.get('kind')=='native' and spec.get('name') in (
                'is_joint_position_above_ratio','is_joint_position_below_ratio',
                'is_A_depth_in_B','is_AB_xy_distance_within_threshold','is_axis_up',
                'is_garment_pointA_close_to_pointB_by_x_range',
                'is_garment_pointA_close_to_pointB_by_y_range'):
            error,_=self.measurement(spec,state)
            return error<=0,dict(error=error)
        return super().actual(spec,state)

    def configure(self):
        self.components, self.descriptions = profile(self.card, self)
        for name in self.components:
            self.component_stage[name] = 0
            self.component_reference[name] = self.initial
            self.component_earned[name] = set()
            self.component_evidence[name] = []
            self.component_missing[name] = set()

    def touching(self, label, state, side=None):
        sides = [side] if side else list(state['arms'])
        return any(max(contact_forces(state, s, label)) >= .1 for s in sides)

    def held_now(self, label, state, side=None):
        sides = [side] if side else list(state['arms'])
        return any(min(contact_forces(state, s, label)) >= .1 for s in sides)

    def intentional_release(self,label,state):
        if self.held_now(label,state): return False,{}
        hands=[]
        for side,arm in state['arms'].items():
            for past in list(self.history)[-16:]:
                if not self.held_now(label,past,side): continue
                previous=past['arms'][side]
                opening=(arm['open']>previous['open']+.02 or
                         arm.get('native_gripper_target') is True and
                         previous.get('native_gripper_target') is False)
                if opening: hands.append(side);break
        return bool(hands),dict(label=label,opened_hands=hands)

    def controlled_motion(self, label, state, held=False, side=None, direction=None):
        frames = list(self.history)[-16:]
        # Motion and contact must belong to this segment, not a free-falling
        # object which happened to be touched earlier in the episode.
        segments=[]
        for hand in ([side] if side else list(state['arms'])):
            run=[]
            for sample in frames:
                if (self.held_now(label,sample,hand) if held else self.touching(label,sample,hand)):
                    run.append(sample)
                else:
                    run=[]
            # Do not join separate touches, swap arms, or count motion after
            # contact was lost. Reuse the observer's three-frame evidence span.
            if len(run)>=self.window: segments.append((hand,run))
        if not held and not segments:
            # The intended object may be moved through a held tool. Reuse the
            # recorded object/tool contact, not just their spatial proximity.
            for tool in self.requirements:
                if tool['kind']=='tool_contact_motion' and tool.get('label')==label:
                    if self.actual(tool,state)[0]: segments.append(('held_tool',frames)); break
        if not segments:
            return False, {}
        evidence={}
        for hand,active in segments:
            first,last=active[0],active[-1]
            delta=position(last,label)-position(first,label)
            r=rotation(last['objects'][label]['quaternion'])@rotation(first['objects'][label]['quaternion']).T
            degrees=float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
            moved=(delta[2]>=MOVE if direction=='up' else -delta[2]>=MOVE if direction=='down'
                   else float(np.linalg.norm(delta))>=MOVE or degrees>=TURN)
            evidence=dict(label=label,side=hand,contact_frames=len(active),delta_m=delta.tolist(),rotation_deg=degrees)
            if moved:return True,evidence
        return False,evidence

    def component_leaf(self, spec, state):
        mode = spec['mode']
        label = spec.get('label')
        if mode in ('interaction','held_motion'):
            if mode=='interaction':
                released,evidence=self.intentional_release(label,state)
                if released:return True,evidence
            return self.controlled_motion(label, state, mode=='held_motion', spec.get('side'), spec.get('direction'))
        if mode == 'holding':
            return self.held_now(label,state),dict(label=label)
        if mode == 'touch':
            return self.touching(label, state, spec.get('side')), dict(label=label, side=spec.get('side'))
        if mode == 'release':
            return self.intentional_release(label,state)
        if mode == 'placed_release':
            signature=key(spec)
            if self.held_now(label,state):
                self.pending_placements.pop(signature,None)
                return False,{}
            location,_,where=self.evaluate(spec['location'],state)
            released,opening=self.intentional_release(label,state)
            if released and location and signature not in self.pending_placements:
                self.pending_placements[signature]=dict(release_step=self.step,opening=opening,location=where)
            pending=self.pending_placements.get(signature)
            if pending is None:return False,{}
            supported,_,contact=self.evaluate(spec['support'],state)
            return bool(location and supported),dict(**pending,contact_step=self.step,contact=contact)
        if mode == 'actual':
            return self.actual(spec['spec'], state)
        if mode == 'mallet_head_clearance':
            # The frozen native card spells these fields *_functional_tag;
            # its native reader ignores that spelling and uses object roots.
            # Instruction evidence must use the actual named mallet head.
            a=spec['spec']['args']
            head=functional_points(state,a['label_A'],a['A_functional_tag'],'active')
            bar=functional_points(state,a['label_B'],a['B_functional_tag'],'passive')
            at_hit=functional_points(self.phase_initial,a['label_A'],a['A_functional_tag'],'active')
            gap=float(head[:,2].min()-bar[:,2].max())
            lift=float(head[:,2].min()-at_hit[:,2].min())
            # The instruction asks to lift clear after striking, not an exact
            # 4 cm height. Use observed head motion and actual separation.
            return gap>=MOVE and lift>=MOVE,dict(head_clearance_m=gap,head_lift_since_hit_m=lift,
                head_tag=a['A_functional_tag'],bar_tag=a['B_functional_tag'])
        if mode == 'directed':
            if spec['spec']['kind']=='extension_turn':
                return bool(self.turn_observed and self.turn_net*spec['spec'].get('direction',1)>=TURN),dict(net_turn_deg=self.turn_net)
            ok, active, evidence = super().leaf(spec['spec'], state)
            # Initially satisfied context never earns a direction component.
            return bool(ok and active), dict(observations=evidence)
        if mode == 'rotation':
            if self.track_turn and label==self.track_turn['label']:
                return abs(self.controlled_turn_net)>=spec.get('min_degrees',TURN),dict(
                    controlled_net_turn_deg=self.controlled_turn_net)
            _,evidence=self.controlled_motion(label,state,held=True)
            return evidence.get('rotation_deg',0)>=spec.get('min_degrees',TURN),evidence
        if mode == 'upright_held':
            axis=rotation(state['objects'][label]['quaternion'])[:,2]
            return bool(axis[2]>np.linalg.norm(axis[:2]) and self.held_now(label,state)),dict(axis_world=axis.tolist())
        if mode == 'method':
            # Keep the authored evidence of pushing/rolling/tipping. Sensor
            # resolution (3 mm / 2 degrees) is not an operation-size criterion.
            return self.actual(spec['spec'],state)
        if mode == 'destination_contact':
            ref=spec['reference'];pair=ref+'>'+label
            authored=[s for s in self.requirements if s.get('label')==label and
                      (s['kind']=='object_supported_by' and s.get('reference')==ref or
                       s['kind']=='extension_table_supported' and ref=='__native_table__')]
            if not authored: raise MissingEvidence('No authored destination contact for '+pair)
            minimum=min(s['min_upward_force_n'] for s in authored)
            values=[]
            for frame in list(self.history)[-self.window:]:
                entry=frame.get('tool_contacts',{}).get('pairs',{}).get(pair)
                if entry is None or entry.get('filter_reporting_enabled') is False:
                    raise MissingEvidence('Unrecorded destination contact '+pair)
                values.append(float(np.linalg.norm(entry['last_force_n'])))
            # Contact proves a local physical attempt; no settling, support
            # duration or successful final insertion is required here.
            return any(v>=minimum for v in values),dict(pair=pair,contact_force_n=values)
        if mode == 'footprint':
            ref = spec['reference']
            p = position(state,label)[:2]
            bbox = vertices(state,ref)[:,:2]
            inside = bool(np.all(p>=bbox.min(0)) and np.all(p<=bbox.max(0)))
            distances = {r:float(np.linalg.norm(position(state,r)[:2]-p)) for r in spec['choices']}
            nearest = not distances or all(distances[ref] < d for r,d in distances.items() if r!=ref)
            return inside and nearest, dict(label=label, reference=ref, inside_xy=inside, distances_m=distances)
        if mode == 'functional_region':
            s = spec['spec']; src = s['source']; dst = s['destination']
            frames = {k:dict(v) for k,v in state.get('instruction_functional_frames',{}).items()}
            for k,v in state.get('behavior_functional_frames',{}).items():
                frames.setdefault(k,{}).update(v)
            a = np.asarray(frames[s['label']][f"{src['kind']}/{src['type']}/{src['tag']}"])
            if 'index' in src: a=a[[src['index']]]
            entries = frames[s['reference']]
            # Compare all openings/hooks of the same native functional type.
            prefix = f"{dst['kind']}/{dst['type']}/"
            family=dst['tag'].split('/')[0]
            tagged = [(tag, i, np.asarray(v)[:3]) for tag,values in entries.items()
                      if tag.startswith(prefix) and tag[len(prefix):].split('/')[0]==family
                      for i,v in enumerate(values)]
            target_key = f"{prefix}{dst['tag']}"
            axes = slice(0,3)
            candidates = []
            for tag,i,b in tagged:
                d = float(np.linalg.norm(a[:,axes]-b[axes],axis=1).min())
                candidates.append((d,tag,i,b))
            if not candidates: raise MissingEvidence('No named destination geometry')
            d,tag,i,b = min(candidates,key=lambda v:v[0])
            nearest = spec.get('any_destination') or (tag==target_key and ('index' not in dst or i==dst['index']))
            separations = [float(np.linalg.norm(b[axes]-q[3][axes])) for q in candidates
                           if (q[1],q[2])!=(tag,i)]
            # Voronoi identity plus a local region: distant approach is not
            # evidence of selecting a hole/hook. Region comes from asset spacing.
            radius = min((x/2 for x in separations if x>MOVE), default=s['distance_m'])
            radius = max(s['distance_m'], radius)
            aligned=True
            if s['mode']=='plug':
                source=a[int(np.argmin(np.linalg.norm(a[:,:3]-b,axis=1)))]
                dest=np.asarray(entries[tag][i])
                relative=rotation(dest[3:]).T@rotation(source[3:])
                aligned=all(abs(relative[j,j])>max(abs(relative[k,j]) for k in range(3) if k!=j)
                            for j in (0,2))
            return bool(nearest and d<=radius and aligned), dict(distance_m=d, region_m=radius,
                nearest=[tag,i],matching_axis_directions=aligned,distance_axes='xyz')
        if mode == 'axis_hemisphere':
            s=spec['spec']; a=s['args']; label=a['label']
            axis=rotation(state['objects'][label]['quaternion'])@np.asarray(a['axis'])
            start=rotation(self.initial['objects'][label]['quaternion'])@np.asarray(a['axis'])
            return bool(axis[2]>np.linalg.norm(axis[:2]) and axis[2]>start[2]), dict(target_axis_world=axis.tolist())
        if mode == 'alignment':
            args=spec['spec']['args']
            relative=rotation(state['objects'][args['label_B']]['quaternion']).T@rotation(state['objects'][args['label_A']]['quaternion'])
            matches=[relative[j,j]>max(abs(relative[k,j]) for k in range(3) if k!=j) for j in range(3)]
            return all(matches),dict(matching_axis_directions=[bool(v) for v in matches])
        if mode == 'joint_interaction':
            s=spec['spec']; before,res=self.measurement(s,self.initial); now,_=self.measurement(s,state)
            moved=abs(before-now)>=res
            return bool(moved and self.effect_interaction(s,state)), dict(initial=before, current=now)
        if mode == 'cloth_interaction':
            if not self.cloth_trackers:
                # Handover cards already log named material patch grasping.
                holds=[s for s in self.requirements if s['kind']=='garment_follows_gripper'
                       and s.get('anchor')==spec['point'] and s.get('side')=='right']
                for s in holds:
                    ok,evidence=self.actual(s,state)
                    if ok: return True,evidence
                return False,{}
            ok=self.engaged([label],state,cloth_points=[spec['point']])
            return bool(ok), dict(material=self.material_witness)
        if mode == 'cloth_fold':
            changes=[]
            for s in spec['specs']:
                before,res=self.measurement(s,self.initial); now,_=self.measurement(s,state)
                changes.append((before,now,res))
            ok=any(a-b>=r for a,b,r in changes) and all(b<=a+r for a,b,r in changes)
            return bool(ok), dict(axis_errors=changes)
        if mode == 'cloth_height':
            s=spec['spec'];points=state['garments'][s['label']]['points']
            z=[points[p][2] for p in s['points']]
            gap=float(max(z)-min(z))
            return gap<=s['max_height_gap_m'],dict(height_gap_m=gap,authored_max_gap_m=s['max_height_gap_m'])
        if mode == 'unloading':
            moved=[];outside=[]
            box=vertices(state,label)
            for item in spec['contents']:
                a=position(self.initial,item)-position(self.initial,label)
                b=position(state,item)-position(state,label)
                moved.append(float(np.linalg.norm(b-a)))
                obj=vertices(state,item)
                outside.append(bool(np.any(obj[:,:2].min(0)>box[:,:2].max(0)) or
                                    np.any(obj[:,:2].max(0)<box[:,:2].min(0))))
            on_table=[]
            for item in spec['contents']:
                ok,_=self.component_leaf(custom('destination_contact',label=item,reference='__native_table__'),state)
                on_table.append(ok)
            return all(v>=MOVE and out and table for v,out,table in zip(moved,outside,on_table)) and self.engaged([label],state), dict(relative_changes_m=moved,outside=outside,on_table=on_table)
        if mode == 'outflow':
            from .fluid_measurements import window_outflow
            fluid=spec['spec']['args']['label_A']
            # Track particles leaving the recorded bottle opening. Leaking
            # through its side/bottom is not a pouring operation.
            frames=[dict(s,native_rigid_bbox_vertices={**s.get('instruction_native_bbox_vertices',{}),
                    **s.get('native_rigid_bbox_vertices',{})}) for s in self.history]
            ok,evidence=window_outflow(dict(kind='fluid_outflow',label_A=fluid,label_B=label,
                    window_steps=3,min_initial_fraction=.01),frames)
            return bool(ok and self.held_now(label,state)),evidence
        raise ValueError('Unknown instruction component '+mode)

    def leaf(self, spec, state):
        if spec['kind'] != 'instruction_component':
            return super().leaf(spec,state)
        ok,evidence=self.component_leaf(spec,state)
        return bool(ok),bool(ok),([dict(kind=spec['mode'], step=self.step,
            predicate_key=key(spec.get('spec',spec)), measurement=evidence)] if ok else [])

    def _update_observation(self, step, state, verdict):
        self.step=step; self.history.append(state); self.last_verdict=verdict
        phase=verdict['stages_completed']
        if verdict.get('phase_completion_steps',[])[-1:]==[step]: phase-=1
        phase=min(phase,len(self.card['phases'])-1)
        self.observed=self.load_observations(self.card['phases'][phase],verdict['measured_checks'])
        if self.track_turn:
            yaw=self.yaw(state,self.track_turn)
            if yaw is not None and self.turn_previous is not None:
                delta=float(np.degrees(np.arctan2(np.sin(yaw-self.turn_previous),np.cos(yaw-self.turn_previous))))
                # Accumulate all observed turns; contact establishes agency,
                # but reversing later cannot preserve an earlier best sign.
                self.turn_net+=delta
                if abs(delta)>0 and self.touching(self.track_turn['label'],state):self.turn_observed=True
                label=self.track_turn['label']
                if any(self.held_now(label,state,side) and self.held_now(label,self.history[-2],side)
                       for side in state['arms']):
                    self.controlled_turn_net+=delta
            self.turn_previous=yaw
        if self.track_press:
            if self.actual(self.track_press,state)[0] and self.press_armed:
                self.press_count+=1;self.press_armed=False
            up=deepcopy(self.track_press);up['name']='is_joint_position_above_ratio';up['args']['percentage']=.9
            if self.actual(up,state)[0]:self.press_armed=True
        if not self.global_violations:
            for spec in self.card.get('constraints',[]):
                try:
                    passed,evidence=self.actual(spec,state)
                    if not passed:
                        self.global_violations.append(dict(step=step,predicate=spec,evidence=evidence))
                except (MissingEvidence,KeyError,ValueError,TypeError) as exc:
                    self.constraint_missing.add(str(exc))
        for name,stages in self.components.items():
            index=self.component_stage[name]
            if index==len(stages): continue
            self.earned=self.component_earned[name]
            self.phase_initial=self.component_reference[name]
            try:
                ok,active,evidence=self.evaluate(allof(*stages[index]),state)
                if ok and active:
                    self.component_stage[name]+=1
                    self.component_reference[name]=state
                    self.component_evidence[name].extend(evidence)
                    self.earned.update(e['predicate_key'] for e in evidence if 'predicate_key' in e)
                    self.component_missing[name].clear()
            except (MissingEvidence,KeyError,ValueError,TypeError) as exc:
                self.component_missing[name].add(str(exc))

    def result(self, audit):
        while self.pending_observations:
            self._update_observation(*self.pending_observations.popleft())
        components={}
        for name,stages in self.components.items():
            observed=self.component_stage[name]==len(stages)
            missing=[] if observed else sorted(self.component_missing[name])
            components[name]=dict(score=100 if observed else None if missing else 0,
                evidence=self.component_evidence[name],missing=missing,
                description=self.descriptions.get(name))
        # Explicit global prohibitions belong to the operation requirement.
        # Do not turn settling/depth error into a language/method violation.
        if self.global_violations:
            components['action'].update(score=0,missing=[],violations=self.global_violations)
        elif self.constraint_missing and components['action']['score']!=0:
            components['action'].update(score=None,missing=sorted(self.constraint_missing))
        if self.track_press and self.press_count>1:
            components['action'].update(score=0,missing=[],observed_presses=self.press_count)
        if self.track_turn:
            final=self.history[-1]
            context=all(self.actual(s,final)[0] for s in self.card.get('phase_constraints',[[]])[0])
            components['target'].update(score=100 if (self.turn_observed and context and
                self.turn_previous is not None and self.turn_net*self.track_turn.get('direction',1)>=TURN) else 0,
                missing=[],net_turn_deg=self.turn_net)
        if self.track_pour and components['target']['score']==100:
            # A few early drops in the right bowl must not preserve full
            # destination credit after most of the pour goes elsewhere.
            source=self.native_pouring_source(self.track_pour['args']['label_A'])
            if source is None:raise MissingEvidence('Unrecorded pouring source')
            args=self.track_pour['args'];fluid=args['label_A'];target=args['label_B']
            first=np.asarray(self.initial['fluids'][fluid]['positions'],float)
            final=self.history[-1];now=np.asarray(final['fluids'][fluid]['positions'],float)
            if first.shape!=now.shape:raise MissingEvidence('Fluid particle identity changed')
            def inside(points,state,label,buffer=0.,bottom=0.):
                local=(points-position(state,label))@rotation(state['objects'][label]['quaternion'])
                bounds=local_vertices(state,label);lo=bounds.min(0)-buffer;hi=bounds.max(0)+buffer
                return np.all((local>=lo)&(local<=hi),axis=1)&(local[:,2]-lo[2]>=bottom)
            initial=inside(first,self.initial,source)
            departed=initial&~inside(now,final,source)
            delivered=departed&inside(now,final,target,args.get('B_buffer',.005),args.get('B_z_threshold',0.))
            n=int(departed.sum());m=int(delivered.sum())
            components['target']['delivered_of_departed']=dict(delivered=m,departed=n)
            if not n or m<=n/2:components['target']['score']=0
        # Merely moving/touching the named object is not 1/3 or 1/2 of
        # following an instruction. Keep it visible as agency evidence.
        scored_names=[name for name in components if name!='object']
        scores=[components[name]['score'] for name in scored_names]
        missing=[f'{k}: {m}' for k,v in components.items() for m in v['missing']]
        total=None if missing else (sum(scores)/len(scores) if components['object']['score']==100 else 0.)
        return dict(version=VERSION,revision=REVISION,status='missing_evidence' if missing else 'scored',
            score=total,components=components,missing=missing,
            success_rule_unchanged=True,scope='observed_instruction_requirements_not_internal_understanding',
            aggregation='object_agency_required_equal_weight_operation_destination',scored_components=scored_names)


class DirectedRequirements(Observer):
    """Reuse authored behavior requirements for cards outside four20.

    Preserve AND/OR, selected-entity binding, temporal order and explicit
    constraints. Observer already separates directed action from settling and
    final tolerances. Do not turn reaching a success endpoint, touching the
    object, or completing only a prerequisite into instruction-following.
    These cards have one joint operation/target requirement (0 or 100), rather
    than inventing independently scored subcomponents from predicate counts.
    """
    def configure(self):
        pass

    def result(self, audit):
        while self.pending_observations:
            self._update_observation(*self.pending_observations.popleft())
        violation = (audit.get('first_violation')
                     if audit.get('constraints_satisfied') is False else None)
        followed = bool(self.witnesses and self.phases and
                        self.phase == len(self.phases) and audit['constraints_satisfied'])
        missing = [] if followed or violation is not None else sorted(self.missing)
        score = 100 if followed else None if missing else 0
        evidence = list(self.witnesses)
        if violation is not None:
            evidence.append(dict(kind='recorded_required_constraint_violation', observation=violation))
        return dict(version=VERSION, revision=REVISION, score=score,
            status='missing_evidence' if missing else 'scored', missing=missing,
            components=dict(action=dict(score=score, evidence=evidence, missing=missing,
                description='按题目已有条件观察指定操作、对象及方向；不要求最终稳定或精确到位')),
            operation_steps=self.steps, success_rule_unchanged=True,
            scope='observed_instruction_requirements_not_internal_understanding',
            aggregation='joint_authored_operation_and_target', scored_components=['action'],
            profile='authored_directed_behavior', behavior_revision=BEHAVIOR_REVISION)


def analyze(card,audit,trace,condition,state_transform=None):
    from .trace_io import open_rows
    transform=state_transform or (lambda x:x)
    cls = Components if card['id'].split('--')[0] in PROFILE_IDS else DirectedRequirements
    observer=cls(card,transform(audit['initial_robot_state']),condition)
    if audit.get('initial_goal_check',{}).get('measured'):
        initial_specs=(card['handoff_contract']['required'] if card.get('handoff_contract') is not None
                       else card['phases'][0])
        observer.initial_observed=observer.load_observations(initial_specs,audit['initial_goal_check']['measured'])
    observer.configure()
    step=0; final=None
    with open_rows(trace) as rows:
        for frame in rows:
            if frame.get('stage')!='policy' or not frame.get('verdict'): continue
            current=frame['policy_step']
            if current==step: continue
            if current!=step+1: raise MissingEvidence('Missing policy control frame')
            step=current; final=frame['verdict']
            observer.update(step,transform(frame['state']),final)
    if step!=audit['control_steps'] or final is None or final['success']!=audit['success']:
        raise MissingEvidence('Trace does not reach committed terminal observation')
    return observer.result(audit)
