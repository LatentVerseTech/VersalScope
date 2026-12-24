"""Prepare the selected intermediate starts using the installed robot.

The source fixture and handoff predicates are preserved. Only reset execution
is replaced: mesh grasps, object-relative moves and native joint commands.
This is private environment preparation, never a policy or a trajectory replay.
"""
from copy import deepcopy
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .engine import condition
from .robot_geometry import matrix, pose
from .synthetic_geometry import collision_triangles, contact_geometry, grasp_frame
from .temporal import required_window, rotation


def nodes(value, positive=True):
    """Walk Boolean conditions without mistaking a negated hold for a hold."""
    if isinstance(value, list):
        for child in value:
            yield from nodes(child, positive)
    elif isinstance(value, dict):
        yield value, positive
        for child in value.get('conditions', []):
            yield from nodes(child, not positive if value.get('kind') == 'not' else positive)


def held_choices(checks):
    choices = []
    for node, positive in nodes(checks):
        kind = node.get('kind')
        if not positive and kind == 'behavior_unheld':
            # A held-object start need not prescribe which hand. Use the
            # installed robot's existing reachable-grasp selection.
            for side in ('left', 'right'):
                item = dict(side=side, label=node['label'])
                if item not in choices:
                    choices.append(item)
        if ((positive and kind in ('object_received', 'object_follows_gripper')) or
                (not positive and kind == 'no_bilateral_gripper_contact')):
            item = dict(side=node['side'], label=node['label'])
            if item not in choices:
                choices.append(item)
    return choices


def descriptor(card, embodiment, seed, layout):
    """Compile one exact source card; never open its recorded prefix paths."""
    from .synthetic_start import VERSION, GRASPS
    source = card['initialization']
    family = card['id'].split('--')[0]
    for suffix in ('-concise', '-detailed'):
        family = family.removesuffix(suffix)
    base = family.removesuffix('-random')
    checks = deepcopy(source['postconditions'])
    program = dict(actions=[])
    if source['kind'] == 'synthesized':
        recipe = source['recipe']
        if recipe == 'held_rigid_object':
            grasp = source['grasp']
            operation = dict(op='grasp', choices=[{k: grasp[k] for k in ('side', 'label')}])
            if grasp.get('functional_point'):
                operation['functional_point'] = grasp['functional_point']
            program['actions'].append(operation)
        elif recipe in GRASPS:
            for side, labels in GRASPS[recipe]:
                program['actions'].append(dict(op='grasp', choices=[
                    dict(side=side, label=label) for label in labels]))
        else:
            program['scene_recipe'] = recipe
    elif base in ('r4-v2-g13', 'r4-v2-g14'):
        program['scene_recipe'] = {'r4-v2-g13': 'closed_lid', 'r4-v2-g14': 'covered_block'}[base]
    elif base == 'r4-v2-g03':
        program['actions'] = [dict(op='insert_tube', label='tube2', reference='slot', side='left')]
    elif base == 'r4-v2-g05':
        pairs=[list(reversed(n['args']['label_list'])) for n,p in nodes(checks) if p
               and n.get('kind')=='native' and n.get('name')=='is_stacked']
        # Native is_stacked lists bottom first; the carry operation lists the
        # carried (upper) bowl first. A declared stacked-scene fixture already
        # supplies this arrangement and only needs its normal settling. Do not
        # grasp the lower bowl and destroy that initial state.
        if not source.get('scene_fixture'):
            program['actions'] = [dict(op='stack_bowl', pairs=pairs)]
    elif base == 'recover-release-left-red':
        program['actions'] = [dict(op='press', label='button0', side='left')]
    elif any(n.get('kind') == 'garment_follows_gripper' and positive for n, positive in nodes(checks)):
        spec = next(n for n, p in nodes(checks) if p and n.get('kind') == 'garment_follows_gripper')
        program['actions'] = [dict(op='fold_cuff', side=spec['side'], label=spec['label'],
                                   anchor=spec['anchor'], destination='right_chest')]
    else:
        choices = held_choices(checks)
        if choices:
            operation = dict(op='grasp', choices=choices)
            retained={n.get('label') for n,p in nodes(checks) if p and n.get('kind') in
                      ('object_received','object_follows_gripper','extension_clear_of_initial_support')}
            loaded={n['args']['label_B'] for n,p in nodes(checks) if p
                    and n.get('name')=='is_A_depth_in_B'}
            if (all(item['label'] in loaded-retained for item in choices) or
                    base in ('recover-straightedge-release-table','recovery-pen-out-of-holder')):
                # A hand bracing a container can keep it on its support. An
                # unrequested lift can spill the contents needed at handoff.
                operation['lift_m'] = 0.
            program['actions'].append(operation)
        if not source.get('scene_fixture'):
            # Contents resting inside a supported vessel are a reset fixture,
            # not an extra manipulation task. The robot must still acquire
            # the vessel through real contact after ordinary settling.
            contents=[]
            for node,positive in nodes(checks):
                if not positive or node.get('name')!='is_A_depth_in_B':continue
                args=node['args']
                holder=next((item for item in choices if item['label']==args['label_B']),None)
                if holder is None:continue
                item=dict(label=args['label_A'],reference=args['label_B'])
                if item not in contents:contents.append(item)
            if contents:program['supported_contents']=contents
        if base == 'r4-v2-g07':
            program['actions'].append(dict(op='pour_to_handoff', label='bottle', reference='cup'))
        if not program['actions'] and not source.get('scene_fixture'):
            passive = (source.get('handoff_when_ready') and checks and
                       all(positive and node.get('kind') in ('all', 'behavior_unheld', 'object_relative')
                           for node, positive in nodes(checks)))
            if passive:
                # Conveyor arrivals advance in native physics while this
                # embodiment holds its own home; never replay X5 poses.
                program['actions'].append(dict(op='wait_for_handoff', max_steps=source['max_steps']))
            else:
                raise ValueError('No source fixture or physical preparation recipe: ' + family)
    if program['actions'] and program['actions'][0]['op'] in ('grasp','insert_tube','insert_pen','stack_bowl'):
        program['robot_start']='open_grasp'
    if (embodiment=='dual_tianji_marvin' and program['actions']
            and program['actions'][0]['op']=='fold_cuff'):
        program['robot_start']='open_grasp'
    init = dict(kind='synthesized', version=VERSION, recipe='embodiment_program',
                max_steps=3000, settle_steps=32, postconditions=checks,
                embodiment=embodiment, program=program)
    for key in ('preconditions', 'scene_settle_steps', 'scene_fixture'):
        if key in source:
            init[key] = deepcopy(source[key])
    if 'scene_fixture' in init:
        identity = f'{seed}:{layout}'
        init['scene_fixture']['by_identity'] = {
            identity: init['scene_fixture']['by_identity'][identity]}
    return init


def validate(init):
    program = init.get('program', {})
    if set(program) - {'actions', 'scene_recipe', 'robot_start', 'supported_contents'} or not isinstance(program.get('actions'), list):
        raise ValueError('Expected a declared reset program')
    if program.get('robot_start') not in (None,'open_grasp'):
        raise ValueError('Unknown robot initial pose')
    allowed = {'grasp', 'insert_tube', 'insert_pen', 'stack_bowl', 'press', 'fold_cuff',
               'pour_to_handoff', 'wait_for_handoff'}
    if any(a.get('op') not in allowed for a in program['actions']):
        raise ValueError('Unknown reset operation')
    if program.get('scene_recipe'):
        from .synthetic_start import NATIVE_INTERMEDIATE_RECIPES
        if program['scene_recipe'] not in NATIVE_INTERMEDIATE_RECIPES | {'closed_lid','open_lid','covered_block'}:
            raise ValueError('Reset program must reuse an existing source scene recipe')


def labels(init):
    found = set()
    for item in init['program'].get('supported_contents',[]):
        found.update((item['label'],item['reference']))
    for op in init['program']['actions']:
        found.update(op[k] for k in ('label', 'reference') if k in op)
        found.update(c['label'] for c in op.get('choices', []))
        found.update(label for pair in op.get('pairs',[]) for label in pair)
    scene = init['program'].get('scene_recipe')
    if scene:
        from .synthetic_start import labels as scene_labels
        found.update(scene_labels(dict(recipe=scene)))
    return sorted(found)


def checks(composer):
    return [condition(spec, composer.history[-1], composer.rt.native_initial,
                      composer.rt.predicate, composer.history) for spec in composer.init['postconditions']]


def choose_grasp(c, op, *, reset_only=False):
    choices = op['choices']
    if op.get('functional_point'):
        c.init['grasp'] = dict(functional_point=op['functional_point'])
    pouring={a['label'] for a in c.init['program']['actions'] if a['op']=='pour_to_handoff'}
    pouring.update(n['args']['label_B'] for n,p in nodes(c.init['postconditions']) if p
                   and n.get('name')=='is_A_fluid_in_B')
    openings={a['reference'] for a in c.init['program']['actions'] if a['op']=='insert_pen'}
    openings.update(n['args']['label_B'] for n,p in nodes(c.init['postconditions']) if p
                    and n.get('name')=='is_A_depth_in_B')
    openings.update(n['args']['label_B'] for n,p in nodes(c.init['postconditions']) if p
                    and n.get('name')=='is_A_bbox_in_B_bbox')
    openings.update(n['args']['label_B'] for n,_ in nodes(c.rt.card.get('phases',[]))
                    if n.get('name')=='is_A_depth_in_B')
    if pouring or any(item['label'] in openings for item in choices):
        # Leave a held container's mouth accessible to the other arm.
        c.init.setdefault('grasp',{})['side_entry']=True
        if not pouring:c.init['grasp']['opening_access']=True
    try:
        sides = list(dict.fromkeys(item['side'] for item in choices))
        sides.sort(key=lambda side:min(np.linalg.norm(
            np.asarray(c.home['arms'][side]['position'])[:2]-
            np.asarray(c.history[-1]['objects'][item['label']]['position'])[:2])
            for item in choices if item['side']==side))
        for side in sides:
            step = c.count
            try:
                labels=[item['label'] for item in choices if item['side'] == side]
                focus=None
                if len(labels)==1 and labels[0] in pouring:
                    vertices=bounds(c,labels[0]);focus=(vertices.min(0)+vertices.max(0))/2
                    focus[2]=vertices[:,2].min()+.35*np.ptp(vertices[:,2])
                elif len(labels)==1 and labels[0] in openings:
                    # Hold the upper sidewall. A low side grip leaves a long
                    # wrist at table height even when the fingers fit.
                    vertices=bounds(c,labels[0]);focus=(vertices.min(0)+vertices.max(0))/2
                    focus[2]=vertices[:,2].min()+.75*np.ptp(vertices[:,2])
                elif c.rt.card['task'] == 'play_Xylophone' and 'mallet' in labels:
                    # Use the handle just beyond the head. The far tail lets
                    # this low-friction mallet pivot back onto its support.
                    current=object_pose(c,'mallet');vertices=bounds(c,'mallet')
                    local=(vertices-current[:3,3])@current[:3,:3]
                    point=(local.min(0)+local.max(0))/2
                    point[1]=local[:,1].min()+2*np.ptp(local[:,[0,2]],axis=0).max()
                    focus=current[:3,:3]@point+current[:3,3]
                elif c.rt.card['task'].removesuffix('_random')=='make_toast' and len(labels)==1:
                    vertices=bounds(c,labels[0]);focus=(vertices.min(0)+vertices.max(0))/2
                    # Seat both pads on the exposed face, not on the rounded
                    # crust. The source names the rack the slice must leave;
                    # its actual top defines the available gripping strip.
                    supports=[n for n,p in nodes(c.init['postconditions']) if p
                        and n.get('kind')=='extension_clear_of_object'
                        and n.get('label')==labels[0]]
                    bottom=max([vertices[:,2].min()]+[
                        bounds(c,n['reference'])[:,2].max()+n.get('min_clearance_m',0.)
                        for n in supports])
                    focus[2]=(bottom+vertices[:,2].max())/2
                continuation=None
                if c.rt.card['task'].removesuffix('_random')=='stack_bowls':
                    def continuation(label,closed,width):
                        current=object_pose(c,label)
                        robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
                        aperture=float(np.interp(width,c.widths,c.openings))
                        pad=np.array([np.interp(aperture,c.openings,c.centers[:,i]) for i in range(3)])
                        hand=matrix(closed);point=hand[:3,3]+hand[:3,:3]@pad
                        destinations=bowl_lift_targets(c,label,point,op.get('lift_m',.10))
                        if not destinations:return False
                        relative=np.linalg.inv(current)@hand
                        return all(c.solve_pose(robot,pose(target@relative).tolist())['status']=='Success'
                                   for target in destinations[9::10])
                c.grasp(side,labels,focus=focus,lift_m=op.get('lift_m', .10),reset_only=reset_only,
                        continuation=continuation)
                if not reset_only:align_held_axis(c,side)
                return
            except ValueError:
                # Only try another IK proposal before any physical action.
                if c.count != step or side == sides[-1]:
                    raise
    finally:
        c.init.pop('grasp', None)


def object_pose(c, label):
    obj = c.history[-1]['objects'][label]
    return matrix(obj['position'] + obj['quaternion'])


def align_held_axis(c,side):
    """Correct an explicitly required upright held pose without releasing it."""
    label=c.held.get(side)
    axes=[np.asarray(n['args']['axis'],float) for n,p in nodes(c.init['postconditions'])
          if p and n.get('name')=='is_axis_up' and n['args'].get('label')==label]
    for axis in axes:
        for _ in range(2):
            current=object_pose(c,label);direction=current[:3,:3]@axis
            turn,_=Rotation.align_vectors([[0.,0.,1.]],[direction])
            if turn.magnitude()<np.deg2rad(1):break
            target=current.copy();target[:3,:3]=turn.as_matrix()@current[:3,:3]
            move_object(c,side,label,target)


def move_object(c, side, label, destination):
    """Carry by the measured grasp transform, not a guessed EEF offset."""
    if contact_lost(c,side,label):
        raise GraspLost('Carried object left the fingers: '+label)
    arm = c.history[-1]['arms'][side]
    current=object_pose(c,label)
    relative = np.linalg.inv(current) @ matrix(arm['position'] + arm['quaternion'])
    execute_object_path(c,side,object_path(c,side,current,[destination],relative),carried_label=label)


def object_path(c,side,start,destinations,relative,*,waypoint_ends=None,joint_seed=None):
    """Plan the carried object's motion, preserving the measured grasp offset.

    Straight EEF interpolation can swing a long object down into the table.
    Interpolate its own frame and resolve the whole short route before acting.
    """
    robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    seed=np.asarray(c.env.robot_manager.get_joint(robot,[c.env_idx])[c.env_idx]
                    if joint_seed is None else joint_seed);path=[]
    def append_segment(previous,frame,depth=0):
        nonlocal seed
        target=pose(frame@relative).tolist()
        result=c.solve_pose(robot,target,seed)
        if result['status']=='Success':
            seed=np.asarray(result['joint_value']);path.append((target,seed.tolist()))
            return
        if depth>=6:
            raise ValueError('No continuous native IK route for the carried object')
        midpoint=np.eye(4);midpoint[:3,3]=(previous[:3,3]+frame[:3,3])/2
        midpoint[:3,:3]=Slerp([0,1],Rotation.from_matrix(
            np.stack([previous[:3,:3],frame[:3,:3]])))(.5).as_matrix()
        append_segment(previous,midpoint,depth+1)
        append_segment(midpoint,frame,depth+1)
    for destination in destinations:
        rotations=Rotation.from_matrix(np.stack([start[:3,:3],destination[:3,:3]]))
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        n=max(1,int(np.ceil(np.linalg.norm(destination[:3,3]-start[:3,3])/.003)),
              int(np.ceil(angle/.035)))
        slerp=Slerp([0,1],rotations)
        previous=start
        for i in range(1,n+1):
            f=i/n;frame=np.eye(4);frame[:3,3]=start[:3,3]*(1-f)+destination[:3,3]*f
            frame[:3,:3]=slerp(f).as_matrix()
            append_segment(previous,frame);previous=frame
        start=destination
        if waypoint_ends is not None:waypoint_ends.append(len(path))
    return path


class GraspLost(ValueError):
    pass


def contact_lost(c,side,label):
    return all(not any(np.linalg.norm(force)>=.1 for force in
        state.get('contacts',{}).get('pairs',{}).get(side,{}).get(label,[]))
        for state in c.history[-6:])


def execute_object_path(c,side,path,opening=None,*,stop_when=None,carried_label=None):
    if opening is None:opening=c.holding_openings.get(side,0.)
    for target,joints in path:
        c.action[side+'_ee_pose']=deepcopy(target)
        c.action[side+'_ee_joint_state']=[opening]
        c.ik_targets[side]=(deepcopy(target),joints)
        c.tick()
        if stop_when is not None and stop_when():return True
        if carried_label is not None and contact_lost(c,side,carried_label):
            raise GraspLost('Carried object left the fingers: '+carried_label)
    c.move(side,path[-1][0],opening)
    if carried_label is not None and contact_lost(c,side,carried_label):
        raise GraspLost('Carried object left the fingers: '+carried_label)
    return stop_when is not None and stop_when()


def bounds(c, label):
    return collision_triangles(c.obj(label)[1], c.origin).reshape(-1, 3)


def functional(c, label, tag, kind='passive'):
    name, _ = c.obj(label)
    meta = c.layout.get_instance_metadata(inst_name=name, env_idx=c.env_idx)
    return np.asarray(c.layout.get_functional_points(
        tag=tag, type=kind, config=meta, ret='list', obj_name=name, env_idx=c.env_idx), float)


def bowl_lift_targets(c,label,grasp_point,lift_m):
    """Bring the actual center of mass below the grip, clearing the table."""
    # Candidate selection does not step physics. Reuse that exact object's
    # geometry across candidate apertures/directions, then refresh after a
    # physical action. Linear height extrema need only convex-hull vertices.
    cache=getattr(c,'bowl_lift_geometry',{})
    if cache.get('step')!=c.count:
        cache={'step':c.count,'objects':{}};c.bowl_lift_geometry=cache
    if label not in cache['objects']:
        from scipy.spatial import ConvexHull
        current=object_pose(c,label)
        vertices=np.unique(bounds(c,label),axis=0)
        vertices=vertices[ConvexHull(vertices).vertices]
        local=(vertices-current[:3,3])@current[:3,:3]
        com=c.obj(label)[1]._rigid_prim_view.get_coms()[0]
        if hasattr(com,'detach'):com=com.detach().cpu().numpy()
        com=np.asarray(com).reshape(-1,3)[0]
        cache['objects'][label]=(current,local,com)
    current,local,com=cache['objects'][label]
    lever=current[:3,3]+current[:3,:3]@com-grasp_point
    if np.linalg.norm(lever)<.01:return []
    turn,_=Rotation.align_vectors([[0.,0.,-1.]],[lever/np.linalg.norm(lever)])
    table=c.layout.table_info[c.env_idx]['height'];destinations=[]
    for fraction in np.linspace(0.,1.,41)[1:]:
        target=current.copy()
        target[:3,:3]=Rotation.from_rotvec(turn.as_rotvec()*fraction).as_matrix()@current[:3,:3]
        bottom=(local@target[:3,:3].T)[:,2].min()
        target[2,3]=max(current[2,3]+lift_m*fraction,table+.004-bottom)
        destinations.append(target)
    return destinations


def bowl_contact_point(c,side,label):
    """Midpoint of the two measured contact patches, in task coordinates."""
    pads=[]
    for binding in c.rt.contact_probe.views[side,label]:
        # Released judges have one view per object; newer judges share a
        # filter matrix. Read either representation without replacing it.
        if isinstance(binding,tuple):view,indices=binding
        else:view,indices=binding,range(binding.num_filters)
        force,points,_,_,counts,starts=view._physics_view.get_contact_data(c.rt.contact_probe.dt)
        force,points,counts,starts=[np.asarray(v.detach().cpu().numpy() if hasattr(v,'detach') else v)
                                   for v in (force,points,counts,starts)]
        selected=np.concatenate([np.arange(int(starts[row,i]),int(starts[row,i]+counts[row,i]))
                                 for row in range(counts.shape[0]) for i in indices])
        if not len(selected):return None
        weights=np.abs(force.reshape(-1)[selected])
        if weights.sum()==0:return None
        pads.append(np.average(points[selected],axis=0,weights=weights))
    return np.mean(pads,axis=0)-c.origin


def supported_bowl_lift(c,side,label,lift_m):
    """Lift about the real contact patches, then correct any grip movement."""
    moved=False
    for attempt in range(3):
        contact=bowl_contact_point(c,side,label)
        if contact is None:return moved
        current=object_pose(c,label);arm=c.history[-1]['arms'][side]
        destinations=bowl_lift_targets(c,label,contact,lift_m if not moved else 0.)
        if not destinations:return moved
        angle=Rotation.from_matrix(current[:3,:3].T@destinations[-1][:3,:3]).magnitude()
        if moved and angle<np.deg2rad(5):break
        relative=np.linalg.inv(current)@matrix(arm['position']+arm['quaternion'])
        try:path=object_path(c,side,current,destinations,relative)
        except ValueError:return moved
        execute_object_path(c,side,path)
        moved=True
    return moved


def stack_choices(c,op):
    """Source-permitted pairs, preferring arms without a lost grasp."""
    candidates=[]
    missed=getattr(c,'missed_grasps',{})
    for label,support in op['pairs']:
        for side in ('left','right'):
            home=np.asarray(c.home['arms'][side]['position'])[:2]
            pick=object_pose(c,label)[:2,3];place=object_pose(c,support)[:2,3]
            failures=sum(len(v) for (arm,_),v in missed.items() if arm==side)
            # Match the existing right-hand held-bowl preparation first;
            # either arm remains available after a physical grasp loss.
            candidates.append((failures,int(side!='right'),
                np.linalg.norm(home-pick)+np.linalg.norm(pick-place),side,label,support))
    return [(side,label,support) for _,_,_,side,label,support in sorted(candidates)]


def stack_grasp(c,side,choices,*,reset_only=False):
    # Seat the wall along the fingers before carrying. The normal-aligned
    # point pinch can be useful for holding a thin bowl, but turns this
    # loaded rim onto the tips during a long stack transfer.
    previous=c.init.get('grasp')
    c.init['grasp']={**(previous or {}),'vertical_entry':True}
    try:c.grasp(side,choices,reset_only=reset_only)
    finally:
        if previous is None:c.init.pop('grasp',None)
        else:c.init['grasp']=previous


def reset_stack_grasp(c,op):
    if c.init.get('embodiment')=='dual_tianji_marvin':
        from .bimanual_preparation import reset_stack
        return reset_stack(c,op)
    # The source asks for exactly one stacked pair among the three bowls;
    # it does not require bowl0 or the original X5 preparation arm.
    for side,label,support in stack_choices(c,op):
        try:
            stack_grasp(c,side,[label],reset_only=True)
        except ValueError:
            continue
        c.stack_choice=(side,label,support)
        return
    raise ValueError('No reachable grasp for any source-permitted stacked pair')


def stack_bowl(c, op):
    if c.init.get('embodiment')=='dual_tianji_marvin':
        from .bimanual_preparation import stack
        return stack(c,op)
    for attempt in range(3):
        try:
            return carry_stack_bowl(c,op)
        except GraspLost:
            if attempt==2:raise
            side,_,_=c.stack_choice
            label,point=c.latest_grasps[side]
            if not hasattr(c,'missed_grasps'):c.missed_grasps={}
            missed=c.missed_grasps.setdefault((side,label),[])
            if not any(np.array_equal(point,old) for old in missed):missed.append(point.copy())
            c.move(side,c.action[side+'_ee_pose'],1.);c.held.pop(side,None)
            c.events.append(dict(kind='regrasp_after_carry_slip',side=side,label=label))
            home=c.home['arms'][side]
            c.move(side,home['position']+home['quaternion'],1.)
            c.stack_choice=stack_choices(c,op)[0]


def carry_stack_bowl(c, op):
    side, label, support = c.stack_choice
    # The reset selects a reachable first pair; it must not permanently bind
    # retries to that bowl after a real loss. All these pairs are permitted by
    # the source's one-stacked-pair handoff condition.
    labels=list(dict.fromkeys([label]+[a for a,_ in op['pairs']]))
    stack_grasp(c,side,labels)
    label=c.held[side]
    supports=[b for a,b in op['pairs'] if a==label]
    if support not in supports:
        support=min(supports,key=lambda b:np.linalg.norm(object_pose(c,b)[:3,3]-object_pose(c,label)[:3,3]))
    c.stack_choice=(side,label,support)
    current = object_pose(c, label)
    local=(bounds(c,label)-current[:3,3])@current[:3,:3]
    arm=c.history[-1]['arms'][side]
    relative=np.linalg.inv(current)@matrix(arm['position']+arm['quaternion'])
    rm=c.env.robot_manager;robot=rm.get_robot_by_arm_name(side+'_arm')
    level,_=Rotation.align_vectors([[0.,0.,1.]],[current[:3,2]])
    upright=level.as_matrix()@current[:3,:3];candidates=[]
    supports=[support]+[b for a,b in op['pairs'] if a==label and b!=support]
    for other_label in dict.fromkeys(supports):
        top=bounds(c,other_label)[:,2].max()
        # First keep the real, load-bearing grasp orientation. An upright
        # bowl need not be forced level while hanging from a rim pinch:
        # lower it over the receiving bowl and let their physical contact
        # settle the placement. Levelled alternatives remain for IK limits.
        orientations=[current[:3,:3]]+[
            Rotation.from_euler('z',degrees,degrees=True).as_matrix()@upright
            for degrees in range(0,360,30)]
        for orientation in orientations:
            destination=current.copy()
            destination[:3,:3]=orientation
            destination[:2,3]=object_pose(c,other_label)[:2,3]
            destination[2,3]=top+.03-(local@destination[:3,:3].T)[:,2].min()
            lower=destination.copy();lower[2,3]-=.025
            # Bowl yaw is free. Prefer a short carry with little rotation;
            # minimizing wrist-to-base distance alone made a rim pinch turn
            # across the table and lose its load.
            score=(np.linalg.norm(destination[:3,3]-current[:3,3])+
                   .2*Rotation.from_matrix(current[:3,:3].T@destination[:3,:3]).magnitude())
            candidates.append((score,destination,lower,top))
    selected=None
    for _,above,lower,top in sorted(candidates,key=lambda item:item[0]):
        if rm.solve_ik(pose(lower@relative).tolist(),c.env_idx,robot,trans='world')['status']!='Success':continue
        # Level the hanging bowl over the table before carrying it over the
        # support. Raising its entire tilted silhouette above the other rim
        # first unnecessarily drives the long wrist into its reach limit.
        rotations=Rotation.from_matrix(np.stack([current[:3,:3],above[:3,:3]]))
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        sweep=Slerp([0,1],rotations)(np.linspace(0.,1.,max(2,int(np.ceil(angle/.035))+1))).as_matrix()
        bottom=np.einsum('vi,ni->nv',local,sweep[:,2,:]).min()
        raised=current.copy()
        raised[2,3]=max(current[2,3],c.layout.table_info[c.env_idx]['height']+.01-bottom)
        level=raised.copy();level[:3,:3]=above[:3,:3]
        transit=level.copy();transit[2,3]=max(level[2,3],above[2,3])
        try:
            ends=[];path=object_path(c,side,current,[raised,level,transit,above,lower],relative,waypoint_ends=ends)
        except ValueError:continue
        selected=path,ends,lower;break
    if selected is None:raise ValueError('No reachable stack placement for the held bowl')
    path,ends,lower=selected
    execute_object_path(c,side,path[:ends[3]],carried_label=label)
    # Re-measure the real grip after the free-yaw turn before lowering.
    move_object(c,side,label,lower)
    c.move(side, c.action[side+'_ee_pose'], 1.)
    c.held.pop(side)
    retreat = deepcopy(c.action[side+'_ee_pose']); retreat[2] += .1
    c.move(side, retreat, 1.)


def tube_grasp_focus(c,label,axis=1):
    original = object_pose(c, label)
    vertices = bounds(c, label)
    local = (vertices-original[:3, 3]) @ original[:3, :3]
    # Leave the lower shaft exposed for insertion. Native tubes use +Y up.
    focus_local = (local.min(0)+local.max(0))/2
    focus_local[axis] = local[:, axis].min() + .82*np.ptp(local[:, axis])
    return original[:3, :3]@focus_local+original[:3, 3]


def insertion_targets(c, op):
    """The same geometric destinations inform grasp selection and execution."""
    side, label, slot = op['side'], op['label'], op['reference']
    axis=2 if op['op']=='insert_pen' else 1
    current = object_pose(c, label)
    local = (bounds(c,label)-current[:3,3]) @ current[:3,:3]
    rotate, _ = Rotation.align_vectors([[0., 0., 1.]], [current[:3, axis]])
    destination = current.copy(); destination[:3, :3] = rotate.as_matrix() @ current[:3, :3]
    target = bounds(c, slot)
    destination[2, 3] = target[:, 2].max() - local[:, axis].min() + .015
    lower = destination.copy()
    lower[2, 3] = target[:, 2].min() - local[:, axis].min() + .004
    depths=[n['args']['z_threshold'] for n,p in nodes(c.init['postconditions']) if p
            and n.get('name')=='is_A_depth_in_B' and n.get('args',{}).get('label_A')==label]
    if depths:
        lower[2,3]=max(lower[2,3],target[:,2].max()-max(depths)-.004-local[:,axis].min())
    # Upright tubes have a free yaw. Choose that yaw using the installed
    # arm's IK before moving, instead of inheriting an arbitrary rack-facing
    # wrist orientation that the original X5 happened to reach.
    name,_=c.obj(slot);metadata=c.layout.get_instance_metadata(inst_name=name,env_idx=c.env_idx)
    holes=[]
    if op['op']=='insert_pen':
        holes=[(target.min(0)+target.max(0))/2]
    else:
        for tag in metadata.get('passive',{}).get('support',{}):
            frames,radii=c.layout.get_support_points(tag=tag,type='passive',config=metadata,
                ret='list',obj_name=name,env_idx=c.env_idx)
            holes.extend(np.asarray(p[:3]) for p,r in zip(frames,radii) if r>0.)
    if not holes:
        raise ValueError('The native tube rack has no declared insertion holes')
    candidates=[]
    for centre in holes:
        for yaw in np.linspace(-np.pi,np.pi,24,endpoint=False):
            above=destination.copy();below=lower.copy()
            # The rack origin lies on the solid bar between its two rows.
            # Native support centers identify actual holes in every layout.
            above[:2,3]=below[:2,3]=centre[:2]
            above[:3,:3]=Rotation.from_rotvec([0.,0.,yaw]).as_matrix()@destination[:3,:3]
            below[:3,:3]=above[:3,:3]
            cost=(np.linalg.norm(centre[:2]-current[:2,3])+
                  .1*Rotation.from_matrix(current[:3,:3].T@above[:3,:3]).magnitude())
            if op['op']=='insert_pen':
                # The source allows a pen within 45 degrees of upright. Lean
                # its upper end toward the inserting arm instead of forcing
                # the long wrist vertically above the opposite-hand holder.
                tip=(functional(c,label,'check')[0,:3]-current[:3,3])@current[:3,:3]
                robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
                toward=np.r_[np.asarray(robot.entity_origin_pose[:2])-centre[:2],0.]
                toward/=np.linalg.norm(toward)
                axis_tilt=np.cross([0.,0.,1.],toward)
                for degrees in (0.,15.,30.):
                    a,b=above.copy(),below.copy()
                    a[:3,:3]=Rotation.from_rotvec(axis_tilt*np.deg2rad(degrees)).as_matrix()@above[:3,:3]
                    b[:3,:3]=a[:3,:3]
                    a[:3,3]=np.r_[centre[:2],target[:,2].max()+.015]-a[:3,:3]@tip
                    bottom=max(target[:,2].min()+.004,target[:,2].max()-max(depths)-.004)
                    b[:3,3]=np.r_[centre[:2],bottom]-b[:3,:3]@tip
                    candidates.append((cost+.001*degrees,a,b))
            else:
                candidates.append((cost,above,below))
    return local,target,sorted(candidates,key=lambda item:item[0])


def insertion_grasp(c,op,*,reset_only=False):
    """Pick a grip that also leaves the tool clear and reachable at insertion."""
    from itertools import product
    from .synthetic_geometry import open_finger_boxes
    side,label=op['side'],op['label']
    axis=2 if op['op']=='insert_pen' else 1
    robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    _,_,candidates=insertion_targets(c,op)
    table=c.layout.table_info[c.env_idx]['height']
    frame=grasp_frame(robot)
    def continuation(selected,closed,width):
        relative=np.linalg.inv(object_pose(c,selected))@matrix(closed)
        aperture=float(np.interp(width,c.widths,c.openings))
        boxes=open_finger_boxes(robot,aperture,np.zeros(3))
        vertices=np.concatenate([np.array(list(product(*zip(lo,hi)))) for lo,hi in boxes])@frame.T
        for _,above,below in candidates:
            destination=below@relative
            # A grip can lift a shaft yet put its palm through the table when
            # that shaft becomes upright. Reject that geometry before IK or
            # physical closure, using the installed tool at contact aperture.
            if (vertices@destination[:3,:3].T+destination[:3,3])[:,2].min()<table+.001:
                continue
            if all(c.env.robot_manager.solve_ik(pose(p@relative).tolist(),c.env_idx,robot,
                    trans='world')['status']=='Success' for p in (above,below)):
                return True
        return False
    c.grasp(side,[label],focus=tube_grasp_focus(c,label,axis),reset_only=reset_only,
            continuation=continuation)


def insert_tube(c, op):
    side,label=op['side'],op['label']
    insertion_grasp(c,op)
    current=object_pose(c,label)
    local,target,candidates=insertion_targets(c,op)
    arm=c.history[-1]['arms'][side]
    relative=np.linalg.inv(current)@matrix(arm['position']+arm['quaternion'])
    selected=None
    from itertools import product
    corners=np.array(list(product(*zip(local.min(0),local.max(0)))))
    for _,above,below in sorted(candidates,key=lambda item:item[0]):
        robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
        if any(c.env.robot_manager.solve_ik(pose(p@relative).tolist(),c.env_idx,robot,
                    trans='world')['status']!='Success' for p in (above,below)):
            continue
        # Bring a peripheral grasp inward before turning if its upright wrist
        # pose is outside the arm's workspace. Plan the whole route first.
        rotations=Rotation.from_matrix(np.stack([current[:3,:3],above[:3,:3]]))
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        swept=Slerp([0,1],rotations)(np.linspace(0.,1.,max(2,int(np.ceil(angle/.035))+1))).as_matrix()
        swept_corners=np.einsum('vj,nij->nvi',corners,swept).reshape(-1,3)
        lowest=swept_corners[:,2].min()
        # Only lift enough for the actual rotation sweep. Using the entire
        # shaft length as a downward radius raised the wrist to the shoulder
        # limit even when this turn keeps the shaft pointing upward.
        table=c.layout.table_info[c.env_idx]['height']
        positions=[current[:2,3]*(1-f)+above[:2,3]*f for f in (0.,.5,1.)]
        lo,hi=target.min(0),target.max(0)
        # Turn beside the rack when turning above it would require lifting
        # beyond the arm's workspace. Geometry, not layout IDs, defines these
        # staging positions; the same requested insertion remains unchanged.
        for axis_xy in (0,1):
            for edge,extent,sign in ((lo[axis_xy],swept_corners[:,axis_xy].max(),-1),
                                     (hi[axis_xy],swept_corners[:,axis_xy].min(),1)):
                xy=current[:2,3].copy();xy[axis_xy]=edge-extent+sign*.02
                positions.append(xy)
        for xy in positions:
            overlaps=np.all(xy+swept_corners[:,:2].max(0)>lo[:2]) and np.all(xy+swept_corners[:,:2].min(0)<hi[:2])
            clearance=hi[2] if overlaps else table
            raised=current.copy()
            travel_low=(corners@current[:3,:3].T)[:,2].min()
            raised[2,3]=max(current[2,3],clearance-lowest+.02,hi[2]-travel_low+.02)
            staging=raised.copy();staging[:2,3]=xy
            upright=staging.copy();upright[:3,:3]=above[:3,:3]
            elevated=upright.copy();elevated[2,3]=max(upright[2,3],above[2,3])
            waypoints=[raised,staging,upright,elevated,above,below]
            try:
                ends=[]
                path=object_path(c,side,current,waypoints,relative,waypoint_ends=ends)
            except ValueError:
                continue
            selected=above,below,path,ends
            break
        if selected is not None:break
    if selected is None:raise ValueError('No reachable upright insertion route for the held tube')
    above,below,path,ends=selected
    execute_object_path(c,side,path[:ends[3]])
    # A round shaft can roll slightly between real fingers while turning.
    # Re-measure that grasp before centering over the hole, then maintain
    # the object pose during descent instead of carrying the old offset.
    move_object(c,side,label,above)
    n=max(1,int(np.ceil(abs(above[2,3]-below[2,3])/.008)))
    for fraction in np.linspace(0.,1.,n+1):
        destination=above.copy();destination[2,3]=above[2,3]*(1-fraction)+below[2,3]*fraction
        move_object(c,side,label,destination)
    if op['op']=='insert_pen':
        c.move(side,c.action[side+'_ee_pose'],1.);c.held.pop(side)
        # Retrace the already planned approach with the empty, open hand.
        # The other arm can then grasp the holder without wrist collisions.
        c.move(side,pose(above@relative).tolist(),1.)
        execute_object_path(c,side,list(reversed(path[:ends[3]])),1.)


def press(c, op):
    from .synthetic_start import vector
    side = op['side']; robot = c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    _, tips, _ = contact_geometry(robot, reference='tip')
    orient = np.column_stack(([0., 0., -1.], [0., 1., 0.], [1., 0., 0.])) @ grasp_frame(robot).T
    point = functional(c, op['label'], 'press')[0, :3]
    target = vector(point - orient@tips[0], orient)
    above = target.copy(); above[2] += .08
    c.move(side, above, 0.)
    c.move(side, target, 0.)
    for _ in range(40):
        if all(ok for ok, _ in checks(c)):
            return
        c.action[side+'_ee_pose'][2] -= .001
        c.tick()


def reset_cuff_grasp(c,op):
    """Choose an open robot start with a complete supported-cuff route."""
    side,label=op['side'],op['label'];rm=c.env.robot_manager
    robot=rm.get_robot_by_arm_name(side+'_arm');frame=grasp_frame(robot)
    _,tips,_=contact_geometry(robot,reference='tip')
    garment=c.history[-1]['garments'][label];points=garment['points']
    patch=np.asarray(garment['patches'][op['anchor']]['vertices'])
    point=patch.mean(0);direction=np.asarray(points[op['anchor'].replace('sleeve','chest')])-point
    direction[2]=0.;direction/=np.linalg.norm(direction)
    approach=np.array([0.,0.,-1.]);closing=np.cross(approach,direction)
    point[2]=max(c.layout.table_info[c.env_idx]['height']+.0025,point[2]-.006)
    destination=np.asarray(points[op['destination']]).copy()
    # Choose an interior point of the source's permitted folded region.
    # Exact coincidence with the chest landmark is not part of that task.
    for node,positive in nodes(c.init['postconditions']):
        args=node.get('args',{})
        if not positive or args.get('point_A')!=op['anchor'] or args.get('point_B')!=op['destination']:continue
        for index,axis in enumerate(('x','y')):
            if node.get('name')==f'is_garment_pointA_close_to_pointB_by_{axis}_range':
                lo,hi=args[axis+'_lower'],args[axis+'_upper'];margin=(hi-lo)/4
                destination[index]+=np.clip(points[op['anchor']][index]-destination[index],lo+margin,hi-margin)
    shift=destination[:2]-np.asarray(points[op['anchor']])[:2]
    home=np.asarray(rm.get_joint(robot,[c.env_idx])[c.env_idx])
    for yaw in (0.,180.,30.,-30.,150.,210.):
        closure=Rotation.from_euler('z',yaw,degrees=True).apply(closing)
        grasp=np.eye(4);grasp[:3,3]=point
        grasp[:3,:3]=np.column_stack((approach,closure,np.cross(approach,closure)))@frame.T
        relative=np.eye(4);relative[:3,3]=-tips[0]
        start=grasp.copy();start[2,3]=max(point[2]+.03,patch[:,2].max()+.015)
        initial=pose(start@relative).tolist()
        solved=rm.solve_ik(initial,c.env_idx,robot,trans='world',return_seeds=32)
        if solved['status']!='Success':continue
        candidates=np.asarray(solved.get('joint_candidates',[solved['joint_value']]))
        candidates=candidates[np.argsort(np.linalg.norm(candidates-home,axis=1))]
        raised=grasp.copy();raised[2,3]+=.08
        for degrees in (0.,30.,-30.,45.,-45.,70.,-70.):
            tilted=raised.copy()
            axis=(grasp[:3,:3]@frame)[:,2]
            tilted[:3,:3]=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()@grasp[:3,:3]
            folded=tilted.copy();folded[:2,3]+=shift;folded[2,3]+=.02
            following=folded.copy();following[2,3]+=.06
            if rm.solve_ik(pose(following@relative).tolist(),c.env_idx,robot,trans='world')['status']!='Success':
                continue
            tried=[]
            for joints in candidates:
                if any(np.max(np.abs(joints-old))<.05 for old in tried):continue
                tried.append(joints);ends=[]
                try:
                    path=object_path(c,side,start,[grasp,raised,tilted,folded,following],relative,
                                     joint_seed=joints,waypoint_ends=ends)
                except ValueError:
                    continue
                c.reset_robot_pose(side,initial,joints,1.)
                c.cuff_route=(path,ends)
                c.events.append(dict(kind='open_cuff_robot_reset',side=side,label=label,
                    object_pose_written=False,attachment=False))
                return
    raise ValueError('No continuous native IK route for the supported cuff fold')


def fold_cuff(c, op):
    from .synthetic_start import vector
    side, label = op['side'], op['label']
    robot = c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    if robot.robot_name.startswith('tianji_'):
        path,ends=c.cuff_route
        execute_object_path(c,side,path[:ends[0]],1.)
        for opening in np.linspace(1.,0.,41)[1:]:
            c.action[side+'_ee_joint_state']=[float(opening)];c.tick()
        c.held[side]=label
        # This is a live held-sleeve start. The fold itself already supplies
        # the source's material co-motion interval; an extra upward probe
        # after folding pulled a correctly held sleeve out of the fingers.
        return execute_object_path(c,side,path[ends[0]:ends[3]],
            stop_when=lambda:all(ok for ok,_ in checks(c)))
    openings, tips, _ = contact_geometry(robot)
    orient = np.column_stack(([0., 0., -1.], [0., 1., 0.], [1., 0., 0.])) @ grasp_frame(robot).T
    garment=c.history[-1]['garments'][label]
    point = np.asarray(garment['points'][op['anchor']]).copy()
    point[2]+=.002
    target = vector(point-orient@tips[-1], orient)
    above = target.copy(); above[2] += .08
    c.move(side, above, 1.); c.move(side, target, 1.)
    for opening in np.linspace(1., 0., 41)[1:]:
        pad = np.array([np.interp(opening, openings, tips[:, i]) for i in range(3)])
        c.action[side+'_ee_pose'] = vector(point-orient@pad, orient)
        c.action[side+'_ee_joint_state'] = [float(opening)]
        c.tick()
    raised = deepcopy(c.action[side+'_ee_pose']); raised[2] += .10
    c.move(side, raised, 0.)
    points = c.history[-1]['garments'][label]['points']
    shift = np.asarray(points[op['destination']]) - points[op['anchor']]
    target = deepcopy(c.action[side+'_ee_pose'])
    target[:2] = (np.asarray(target[:2]) + shift[:2]).tolist()
    c.move(side, target, 0.)
    c.held[side] = label


class PourRouteBlocked(ValueError):
    pass


def pour_to_handoff(c, op):
    for attempt in range(3):
        try:
            return carry_pour(c,op)
        except PourRouteBlocked:
            if attempt==2:raise
            # The bottle remains held, but slip changed the reachable EEF
            # path. Replan from the measured grip, allowing a different tilt
            # direction. No reset, attachment or handoff predicate changes.
            c.events.append(dict(kind='replan_pour_from_live_grip',label=op['label']))
        except GraspLost:
            if attempt==2:raise
            label=op['label'];side=next(s for s,held in c.held.items() if held==label)
            _,point=c.latest_grasps[side]
            if not hasattr(c,'missed_grasps'):c.missed_grasps={}
            c.missed_grasps.setdefault((side,label),[]).append(point.copy())
            c.move(side,c.action[side+'_ee_pose'],1.);c.held.pop(side)
            c.events.append(dict(kind='regrasp_after_pour_slip',side=side,label=label))
            grasp=next(a for a in c.init['program']['actions'] if a['op']=='grasp')
            choose_grasp(c,grasp)


def carry_pour(c, op):
    label = op['label']; side = next(s for s, held in c.held.items() if held == label)
    target = bounds(c, op['reference'])
    current = object_pose(c, label)
    local = (bounds(c, label)-current[:3, 3]) @ current[:3, :3]
    mouth = np.array([0., 0., local[:, 2].max()])
    pivot = (target.min(0)+target.max(0))/2
    # Pick the pouring direction using this arm's reachable workspace. A
    # fixed world-Y rotation can force the wrist through its joint limit.
    # Approach the cup while tilting. Carrying an upright bottle directly
    # above the cup first unnecessarily raises the wrist to its reach limit.
    rm=c.env.robot_manager;robot=rm.get_robot_by_arm_name(side+'_arm')
    arm=c.history[-1]['arms'][side]
    relative=np.linalg.inv(current)@matrix(arm['position']+arm['quaternion'])
    outward=pivot[:2]-np.asarray(robot.entity_origin_pose[:2])
    preferred=np.arctan2(outward[1],outward[0]);path=None
    original_lip=current[:3,:3]@mouth+current[:3,3]
    closing=rotation(arm['quaternion'])@grasp_frame(robot)[:,1]
    # Rotating about the line between the two fingertips rolls a bottle in
    # a pinch. Prefer the perpendicular tilt axis, where the two contacts can
    # oppose the load torque, then resolve reachability with native IK.
    directions=sorted((0,30,-30,60,-60,90,-90,120,-120,150,-150,180),
        key=lambda a:abs(np.array([-np.sin(preferred+np.deg2rad(a)),
                                   np.cos(preferred+np.deg2rad(a)),0.])@closing))
    # Once inverted, the wrist lies below the bottle mouth. Search free lip
    # height as well as azimuth so the native arm can stay above the table.
    for extra,offset in ((h,a) for h in (0.,.06,.12,.18,.24) for a in directions):
        yaw=preferred+np.deg2rad(offset)
        axis=np.array([-np.sin(yaw),np.cos(yaw),0.]);destinations=[]
        for degrees in range(10,141,10):
            destination=current.copy()
            destination[:3,:3]=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()@current[:3,:3]
            f=min(1.,degrees/90.)
            lip=original_lip*(1-f)+pivot*f
            relative_vertices=(local-mouth)@destination[:3,:3].T
            triangles=relative_vertices.reshape(-1,3,3)
            xy=triangles[:,:,:2]+lip[:2]
            overlap=(np.all(xy.min(1)<=target[:,:2].max(0),axis=1)&
                     np.all(xy.max(1)>=target[:,:2].min(0),axis=1))
            clearance=c.layout.table_info[c.env_idx]['height']+.015-relative_vertices[:,2].min()
            if overlap.any():clearance=max(clearance,target[:,2].max()+.015-triangles[overlap,:,2].min())
            lip[2]=max(clearance,original_lip[2]*(1-f)+(target[:,2].max()+.03)*f)+extra*f
            destination[:3,3]=lip-destination[:3,:3]@mouth
            destinations.append(destination)
        if any(rm.solve_ik(pose(d@relative).tolist(),c.env_idx,robot,trans='world')['status']!='Success'
               for d in (destinations[0],destinations[8],destinations[-1])):
            continue
        try:path=object_path(c,side,current,destinations,relative)
        except ValueError:continue
        break
    if path is None:raise GraspLost('No reachable native pour direction and height')
    # The feasible route is planned before motion, but its grasp transform is
    # not rigid: update it from the real bottle after each short turn.
    height_bias=0.
    for destination in destinations:
        for _ in range(3):
            # A real pinch shifts during the turn. Keep the mouth over the
            # cup but use its free height to retain a feasible native IK path
            # after measuring that shift; preserve the same collision margins.
            for delta in (0.,.03,-.03,.06,-.06,.09):
                goal=destination.copy();goal[2,3]+=height_bias+delta
                world=(local@goal[:3,:3].T+goal[:3,3]).reshape(-1,3,3)
                overlap=(np.all(world[:,:,:2].min(1)<=target[:,:2].max(0),axis=1)&
                         np.all(world[:,:,:2].max(1)>=target[:,:2].min(0),axis=1))
                if world[:,:,2].min()<c.layout.table_info[c.env_idx]['height']+.015:continue
                if overlap.any() and world[overlap,:,2].min()<target[:,2].max()+.015:continue
                try:move_object(c,side,label,goal)
                except ValueError as error:
                    if str(error)!='No continuous native IK route for the carried object':raise
                    continue
                height_bias+=delta
                break
            else:raise PourRouteBlocked('No reachable clear pour height after measuring the live grip')
            actual=object_pose(c,label)
            error=Rotation.from_matrix(actual[:3,:3].T@destination[:3,:3]).magnitude()
            if error<np.deg2rad(8):break
        for _ in range(required_window(c.init)+1):
            c.tick()
            if all(ok for ok,_ in checks(c)):return True
    return False


def regrasp_cuff(c,op):
    """Reacquire the already folded sleeve at its CURRENT material surface."""
    from .synthetic_start import vector
    side,label=op['side'],op['label']
    robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    _,tips,_=contact_geometry(robot,reference='tip')
    garment=c.history[-1]['garments'][label];patch=garment['patches'][op['anchor']]
    faces=np.asarray(patch['vertices'])[np.asarray(patch['triangles'])]
    centers=faces.mean(1);anchor=np.asarray(garment['points'][op['anchor']])
    point=centers[np.argmin(np.linalg.norm(centers-anchor,axis=1))]
    orient=rotation(c.history[-1]['arms'][side]['quaternion'])
    target=vector(point-orient@tips[0],orient)
    above=target.copy();above[:3]=(np.asarray(target[:3])-.04*(orient@grasp_frame(robot))[:,0]).tolist()
    c.move(side,c.action[side+'_ee_pose'],.2)
    c.move(side,above,.2);c.move(side,target,.2);c.move(side,target,0.)
    lift=target.copy();lift[2]+=.06;c.move(side,lift,0.)
    c.events.append(dict(kind='regrasp_folded_cuff',side=side,label=label,attachment=False))


def configure_preparation_world(c):
    """Include the installed camera mast in Tianji's existing native IK world."""
    if c.init.get('embodiment')!='dual_tianji_marvin':return
    from pxr import Usd,UsdGeom,UsdPhysics
    from curobo.scene import Scene
    _,fixture=c.obj('camera_stand');cache=UsdGeom.XformCache()
    mast=next(p for p in Usd.PrimRange(fixture.prim)
              if p.GetName()=='mast' and p.IsA(UsdGeom.Cube) and p.HasAPI(UsdPhysics.CollisionAPI))
    transform=np.asarray(cache.GetLocalToWorldTransform(mast)).T
    dims=np.linalg.norm(transform[:3,:3],axis=0)*float(UsdGeom.Cube(mast).GetSizeAttr().Get())
    transform[:3,:3]/=np.linalg.norm(transform[:3,:3],axis=0)
    transform[:3,3]-=c.origin
    for side in ('left','right'):
        robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
        planner=c.env.robot_manager.planner[robot.robot_name]
        world=deepcopy(planner.scene_model)
        local=np.linalg.inv(matrix(robot.entity_origin_pose))@transform
        world.setdefault('cuboid',{})['preparation_camera_mast']=dict(dims=dims.tolist(),pose=pose(local).tolist())
        scene=Scene.create(world)
        for solver in (planner.motion_planner,planner.ik_solver,getattr(planner,'_step_ik_solver',None)):
            if solver is not None:solver.update_world(scene)
        planner.scene_model=world


def wait_for_handoff(c, op):
    for _ in range(op['max_steps']):
        c.tick()
        if all(ok for ok, _ in checks(c)):
            return True
    raise ValueError('Source handoff state did not arrive within its preparation budget')


def reset_supported_contents(c):
    """Place unheld contents above the real inner floor, before any action."""
    if c.count:raise RuntimeError('Supported contents can only be configured at reset')
    for item in c.init['program'].get('supported_contents',[]):
        label,reference=item['label'],item['reference']
        current=object_pose(c,label)
        point=functional(c,label,'check')[0]
        turn,_=Rotation.align_vectors([[0.,0.,1.]],[matrix(point)[:3,2]])
        orient=turn.as_matrix()@current[:3,:3]
        local=(bounds(c,label)-current[:3,3])@current[:3,:3]
        triangles=collision_triangles(c.obj(reference)[1],c.origin)
        vertices=triangles.reshape(-1,3);centre=(vertices.min(0)+vertices.max(0))/2
        # Vertical ray through the opening: the highest intersected collision
        # face is the interior support, not the container's outer box bottom.
        a=triangles[:,0];e1=triangles[:,1]-a;e2=triangles[:,2]-a
        delta=centre[:2]-a[:,:2];den=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
        valid=np.abs(den)>1e-12;inv=np.zeros_like(den);inv[valid]=1/den[valid]
        u=(delta[:,0]*e2[:,1]-delta[:,1]*e2[:,0])*inv
        v=(e1[:,0]*delta[:,1]-e1[:,1]*delta[:,0])*inv
        valid&=(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
        floor=np.max((a[:,2]+u*e1[:,2]+v*e2[:,2])[valid])
        tip_local=current[:3,:3].T@(point[:3]-current[:3,3])
        position=centre.copy();position[:2]-=(orient@tip_local)[:2]
        position[2]=floor+.002-(local@orient.T)[:,2].min()
        target=np.eye(4);target[:3,:3]=orient;target[:3,3]=position
        quaternion=pose(target)[3:]
        _,obj=c.obj(label)
        obj.set_world_pose(position=position+c.origin,orientation=quaternion)
        obj.set_linear_velocity(obj.get_linear_velocity()*0)
        obj.set_angular_velocity(obj.get_angular_velocity()*0)
        c.history[-1]['objects'][label]=dict(position=position.tolist(),quaternion=quaternion.tolist())
        c.events.append(dict(kind='reset_supported_contents',**item,
            attachment=False,previous_action_execution_claimed=False))


def execute(c):
    for spec in c.init.get('preconditions', []):
        ok, measured = condition(spec, c.history[-1], c.rt.native_initial, c.rt.predicate, c.history)
        if not ok:
            raise ValueError('Source reset precondition failed: '+str(measured))
    c.configure_scene()
    reset_supported_contents(c)
    configure_preparation_world(c)
    if c.init['program'].get('robot_start')=='open_grasp':
        first=c.init['program']['actions'][0]
        if first['op']=='grasp':
            choose_grasp(c,first,reset_only=True)
        elif first['op'] in ('insert_tube','insert_pen'):
            insertion_grasp(c,first,reset_only=True)
        elif first['op']=='stack_bowl':
            reset_stack_grasp(c,first)
        elif first['op']=='fold_cuff':
            reset_cuff_grasp(c,first)
        for op in c.init['program']['actions'][1:]:
            if op['op']=='insert_pen':
                insertion_grasp(c,op,reset_only=True)
    c.hold(c.init['settle_steps'])
    live_handoff = False
    operations = dict(grasp=choose_grasp, stack_bowl=stack_bowl, insert_tube=insert_tube, insert_pen=insert_tube,
                      press=press, fold_cuff=fold_cuff, pour_to_handoff=pour_to_handoff,
                      wait_for_handoff=wait_for_handoff)
    for op in c.init['program']['actions']:
        live_handoff = bool(operations[op['op']](c, op))
        c.events.append(dict(kind='native_reset_operation', **op))
    if not c.init['program']['actions'] and c.init.get('scene_fixture'):
        # Passive hanging/placed fixtures may still be settling after reset.
        # Wait only for their already-declared source handoff conditions.
        for _ in range(300):
            if all(ok for ok,_ in checks(c)):break
            c.tick()
    settle_handoff(c,live_handoff)
    verdict = checks(c)
    actions=c.init['program']['actions']
    if len(actions)==1 and actions[0]['op']=='grasp':
        # A pinch can survive the first lift and slip during the source's
        # observation interval. Recover from that real final failure too.
        for _ in range(2):
            if all(ok for ok,_ in verdict):break
            side=next(iter(c.held));label,point=c.latest_grasps[side]
            holding=[condition(n,c.history[-1],c.rt.native_initial,c.rt.predicate,c.history)[0]==p
                     for n,p in nodes(c.init['postconditions']) if
                     ((p and n.get('kind') in ('object_follows_gripper','object_received')) or
                      (not p and n.get('kind')=='no_bilateral_gripper_contact')) and
                     n.get('side')==side and n.get('label')==label]
            if holding and all(holding):break
            if c.remember_failed_grasp(side)>=3:break
            c.move(side,c.action[side+'_ee_pose'],1.);c.held.pop(side)
            c.events.append(dict(kind='regrasp_after_handoff_slip',side=side,label=label))
            choose_grasp(c,actions[0]);settle_handoff(c,False)
            verdict=checks(c)
    elif len(actions)==1 and actions[0]['op']=='fold_cuff':
        for _ in range(2):
            if all(ok for ok,_ in verdict):break
            if not all(ok for spec,(ok,_) in zip(c.init['postconditions'],verdict)
                       if spec.get('kind')!='garment_follows_gripper'):break
            regrasp_cuff(c,actions[0]);settle_handoff(c,False)
            verdict=checks(c)
    c.rt.preparation_checks.extend(dict(passed=bool(ok), measured=measured) for ok, measured in verdict)
    (c.rt.directory/'synthetic_start.json').write_text(json.dumps(
        dict(version=c.init['version'], recipe=c.init['recipe'], program=c.init['program'],
             steps=c.count, events=c.events, policy_or_trajectory_reads=False), indent=2))
    if not all(ok for ok, _ in verdict):
        from .runtime import PreparationRejected
        raise PreparationRejected('Prepared state did not meet the source handoff conditions')
    c.rt.initial = deepcopy(c.history[-1])
    c.rt.preparation_history = c.history
    c.rt.policy_start = c.env.take_action_cnt[0]
    c.rt.trace('policy_start', c.rt.initial)


def settle_handoff(c,live_handoff):
    if not live_handoff:
        c.hold(max(c.init['settle_steps'], required_window(c.init)+1))
        moving = {n['side']: n for n, p in nodes(c.init['postconditions']) if p and
                  n.get('kind') in ('object_follows_gripper', 'garment_follows_gripper')
                  and n.get('min_gripper_travel_m', 0) > 0 and n['side'] in c.held}
        if moving:
            # Supply the source's short co-motion interval, not an extra test.
            start = deepcopy(c.action)
            paths={}
            for side in moving:
                robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
                toward=np.asarray(robot.entity_origin_pose[:3])-np.asarray(start[side+'_ee_pose'][:3])
                toward[2]=0.;toward/=max(np.linalg.norm(toward),1e-9)
                lateral=np.cross([0.,0.,1.],toward)
                for direction in (np.array([0.,0.,1.]),toward,-toward,lateral,-lateral):
                    path=[];seed=c.ik_targets[side][1]
                    for i in range(1,25):
                        target=deepcopy(start[side+'_ee_pose'])
                        target[:3]=(np.asarray(target[:3])+direction*.0025*i).tolist()
                        solved=c.solve_pose(robot,target,seed)
                        if solved['status']!='Success':break
                        seed=solved['joint_value'];path.append((target,seed))
                    if len(path)==24:paths[side]=path;break
                if side not in paths:raise ValueError('No reachable source co-motion interval: '+side)
            for i in range(24):
                for side in moving:
                    target,joints=paths[side][i]
                    c.action[side+'_ee_pose']=deepcopy(target)
                    c.ik_targets[side]=(deepcopy(target),joints)
                c.tick()
            for side in moving:
                arm = c.history[-1]['arms'][side]
                c.action[side+'_ee_pose'] = arm['position']+arm['quaternion']
            c.hold(3)
