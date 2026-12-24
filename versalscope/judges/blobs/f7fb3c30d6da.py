"""Physical two-hand transport for a wide bowl with a narrow rim.

Only the open robot starts are reset. Both jaws close, carry and release
through the ordinary native joint controller; no payload attachment is used.
"""
from copy import deepcopy
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .robot_geometry import matrix, pose
from .temporal import rotation
from .embodiment_preparation import bounds, object_pose, contact_lost, GraspLost, move_object


SIDES=('left','right')


def interpolate_frame(a,b,f):
    value=np.eye(4);value[:3,3]=(1-f)*a[:3,3]+f*b[:3,3]
    value[:3,:3]=Slerp([0,1],Rotation.from_matrix(
        np.stack([a[:3,:3],b[:3,:3]])))(f).as_matrix()
    return value


def path(c, destinations):
    """Resolve both hands on one shared time grid before moving either."""
    rm=c.env.robot_manager
    robots={s:rm.get_robot_by_arm_name(s+'_arm') for s in SIDES}
    seeds={s:np.asarray(rm.get_joint(robots[s],[c.env_idx])[c.env_idx]) for s in SIDES}
    start={s:matrix(c.history[-1]['arms'][s]['position']+
                    c.history[-1]['arms'][s]['quaternion']) for s in SIDES}
    planned=[]

    def interpolate(a,b,f):
        return {side:interpolate_frame(a[side],b[side],f) for side in SIDES}

    def append(a,b,depth=0):
        targets={s:pose(b[s]).tolist() for s in SIDES}
        results={s:c.solve_pose(robots[s],targets[s],seeds[s]) for s in SIDES}
        if all(r['status']=='Success' for r in results.values()):
            joints={s:results[s]['joint_value'] for s in SIDES}
            seeds.update(joints);planned.append((targets,joints));return
        if depth==6:
            failed={s:r for s,r in results.items() if r['status']!='Success'}
            raise ValueError('No continuous native route for both hands: '+str(failed))
        mid=interpolate(a,b,.5);append(a,mid,depth+1);append(mid,b,depth+1)

    for destination in destinations:
        n=1
        for side in SIDES:
            distance=np.linalg.norm(destination[side][:3,3]-start[side][:3,3])
            angle=Rotation.from_matrix(start[side][:3,:3].T@destination[side][:3,:3]).magnitude()
            n=max(n,int(np.ceil(distance/.002)),int(np.ceil(angle/.025)))
        previous=start
        for i in range(1,n+1):
            frame=interpolate(start,destination,i/n);append(previous,frame);previous=frame
        start=destination
    return planned


def carry_path(c,start,destinations,relative):
    """Move one rigid payload frame; keep the two grasp frames together."""
    frames=[]
    for destination in destinations:
        angle=Rotation.from_matrix(start[:3,:3].T@destination[:3,:3]).magnitude()
        n=max(1,int(np.ceil(np.linalg.norm(destination[:3,3]-start[:3,3])/.002)),
              int(np.ceil(angle/.02)))
        for i in range(1,n+1):
            frame=interpolate_frame(start,destination,i/n)
            frames.append({s:frame@relative[s] for s in SIDES})
        start=destination
    return path(c,frames)


def execute(c, planned, openings, label=None):
    if not planned:return
    rm=c.env.robot_manager
    robots={s:rm.get_robot_by_arm_name(s+'_arm') for s in SIDES}
    if label is not None and not hasattr(c,'bimanual_bias'):
        c.bimanual_bias={}
        for side in SIDES:
            actual=c.history[-1]['arms'][side]
            observed=matrix(actual['position']+actual['quaternion'])
            commanded=matrix(c.action[side+'_ee_pose'])
            c.bimanual_bias[side]=[commanded[:3,3]-observed[:3,3],
                                  commanded[:3,:3]@observed[:3,:3].T]
    # Keep the same servo running during deceleration and the loaded hold.
    sequence=planned+([planned[-1]]*12 if label is not None else [])
    for reference,joints in sequence:
        commands=deepcopy(reference)
        if label is not None:
            for side in SIDES:
                frame=matrix(reference[side]);translation,orientation=c.bimanual_bias[side]
                frame[:3,3]+=translation;frame[:3,:3]=orientation@frame[:3,:3]
                commands[side]=pose(frame).tolist()
            solved={s:c.solve_pose(robots[s],commands[s],c.ik_targets[s][1]) for s in SIDES}
            if all(value['status']=='Success' for value in solved.values()):
                steps=[(commands,{s:solved[s]['joint_value'] for s in SIDES})]
            else:
                steps=path(c,[{s:matrix(commands[s]) for s in SIDES}])
        else:steps=[(commands,joints)]
        for targets,values in steps:
            for side in SIDES:
                c.action[side+'_ee_pose']=deepcopy(targets[side])
                c.action[side+'_ee_joint_state']=[float(openings[side])]
                c.ik_targets[side]=(deepcopy(targets[side]),values[side])
            c.tick()
            if label is not None and any(contact_lost(c,s,label) for s in SIDES):
                raise GraspLost('Lost one side of the two-hand bowl grasp: '+label)
        if label is not None:
            for side in SIDES:
                arm=c.history[-1]['arms'][side]
                actual=matrix(arm['position']+arm['quaternion']);wanted=matrix(reference[side])
                translation,orientation=c.bimanual_bias[side]
                translation+=.3*(wanted[:3,3]-actual[:3,3])
                translation*=min(1.,.025/max(np.linalg.norm(translation),1e-9))
                error=Rotation.from_matrix(wanted[:3,:3]@actual[:3,:3].T).as_rotvec()
                correction=Rotation.from_matrix(Rotation.from_rotvec(.3*error).as_matrix()@orientation).as_rotvec()
                correction*=min(1.,.10/max(np.linalg.norm(correction),1e-9))
                c.bimanual_bias[side]=[translation,Rotation.from_rotvec(correction).as_matrix()]


def retreat(c,side,distance=.05):
    from .synthetic_geometry import grasp_frame
    arm=c.history[-1]['arms'][side]
    frame=matrix(arm['position']+arm['quaternion'])
    robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    frame[:3,3]-=distance*(frame[:3,:3]@grasp_frame(robot))[:,0]
    return frame


def grasp_transforms(c,label):
    current=object_pose(c,label)
    relative={s:np.linalg.inv(current)@matrix(c.history[-1]['arms'][s]['position']+
        c.history[-1]['arms'][s]['quaternion']) for s in SIDES}
    return current,relative


def payload_points(c,label,current,relative):
    """Carried object AND installed tools, including the opening sweep."""
    from .synthetic_geometry import open_finger_boxes,grasp_frame
    parts=[(bounds(c,label)-current[:3,3])@current[:3,:3]]
    for side in SIDES:
        robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
        for opening in (0.,1.):
            boxes=open_finger_boxes(robot,opening,np.zeros(3))
            corners=np.concatenate([np.asarray(list(product(*zip(lo,hi)))) for lo,hi in boxes])
            native=corners@grasp_frame(robot).T
            parts.append(native@relative[side][:3,:3].T+relative[side][:3,3])
    return np.concatenate(parts)


def reset_stack(c,op):
    if c.count:raise RuntimeError('Two-hand robot reset is closed after stepping')
    home=deepcopy(c.ik_targets);openings={s:c.action[s+'_ee_joint_state'][0] for s in SIDES}
    center=np.mean([c.home['arms'][s]['position'] for s in SIDES],axis=0)
    axis=np.asarray(c.home['arms']['right']['position'])-np.asarray(c.home['arms']['left']['position'])
    axis[2]=0.;axis/=np.linalg.norm(axis)
    labels=sorted({a for a,_ in op['pairs']},
        key=lambda label:np.linalg.norm(object_pose(c,label)[:2,3]-center[:2]))
    previous=c.init.get('grasp');c.init['grasp']={**(previous or {}),'normal_entry':True}
    try:
        for label in labels:
            vertices=bounds(c,label);middle=(vertices.min(0)+vertices.max(0))/2
            radius=np.ptp(vertices@axis)/2
            try:
                for side,sign in (('left',-1.),('right',1.)):
                    focus=middle+sign*.9*radius*axis
                    focus[2]=vertices[:,2].min()+.75*np.ptp(vertices[:,2])
                    c.grasp(side,[label],focus=focus,reset_only=True)
                object_frame=object_pose(c,label)
                points={s:object_frame[:3,:3]@c.open_grasp_starts[s][0]+object_frame[:3,3]
                        for s in SIDES}
                if (points['left']-middle)@axis>=0 or (points['right']-middle)@axis<=0:
                    raise ValueError('The two reachable grasps are not on opposing sides')
                c.stack_bimanual_label=label
                c.events.append(dict(kind='two_hand_open_bowl_reset',label=label,attachment=False))
                return
            except ValueError:
                for side in SIDES:c.reset_robot_pose(side,*home[side],openings[side])
                c.open_grasp_starts={}
    finally:
        if previous is None:c.init.pop('grasp',None)
        else:c.init['grasp']=previous
    raise ValueError('No bowl has a reachable opposed two-hand grasp')


def position_support(c,op,label,records):
    """Slide a receiving bowl into the shared workspace before lifting.

    A rim grasp need not support the bowl's weight during this table move.
    Neither object state nor robot joints are reset here.
    """
    current=object_pose(c,label);relative={};robots={}
    for side,record in records.items():
        local,R,width,_,_,_,pads,widths=record
        aperture=float(np.interp(width,widths,c.openings))
        pad=np.array([np.interp(aperture,c.openings,pads[:,i]) for i in range(3)])
        relative[side]=np.eye(4);relative[side][:3,:3]=R
        relative[side][:3,3]=local-R@pad
        robots[side]=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
    carried=payload_points(c,label,current,relative)
    carried_floor=(carried@current[:3,:3].T)[:,2].min()
    candidates=[]
    for support in {b for a,b in op['pairs'] if a==label}:
        support_frame=object_pose(c,support);vertices=bounds(c,support)
        radius=np.linalg.norm(vertices[:,:2]-support_frame[:2,3],axis=1).max()
        object_vertices=bounds(c,label)
        separation=radius+np.linalg.norm(object_vertices[:,:2]-current[:2,3],axis=1).max()+.025
        for angle in (0,30,-30,60,-60):
            destination=support_frame.copy()
            destination[:2,3]=current[:2,3]+separation*np.array(
                [np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))])
            lower=current.copy();lower[:2,3]=destination[:2,3]
            lower[2,3]=vertices[:,2].max()+.015-carried_floor
            if all(c.solve_pose(robots[s],pose(lower@relative[s]).tolist())['status']=='Success'
                   for s in SIDES):
                candidates.append((np.linalg.norm(destination[:2,3]-support_frame[:2,3]),
                                   support,destination))
    if not candidates:raise ValueError('No shared workspace for a supported bowl stack')
    _,support,destination=min(candidates,key=lambda item:item[0])
    side=min(SIDES,key=lambda s:np.linalg.norm(object_pose(c,support)[:2,3]-
        np.asarray(c.home['arms'][s]['position'])[:2]))
    pregrasp=deepcopy(c.action[side+'_ee_pose'])
    previous=c.init.get('grasp');c.init['grasp']={**(previous or {}),'vertical_entry':True}
    try:c.grasp(side,[support],lift_m=0.)
    finally:
        if previous is None:c.init.pop('grasp',None)
        else:c.init['grasp']=previous
    # Preserve the actual seated height and orientation while sliding.
    actual=object_pose(c,support);actual[:2,3]=destination[:2,3]
    move_object(c,side,support,actual)
    c.move(side,c.action[side+'_ee_pose'],1.);c.held.pop(side,None)
    c.move(side,pose(retreat(c,side)).tolist(),1.);c.move(side,pregrasp,1.)
    c.events.append(dict(kind='slide_stack_support',label=support,attachment=False))


def stack(c,op):
    label=c.stack_bimanual_label;records={s:c.open_grasp_starts.pop(s) for s in SIDES}
    position_support(c,op,label,records)
    targets={};centers={};orientations={};openings={}
    from .synthetic_geometry import grasp_frame,tabletop_orientation
    for _ in range(2):
        obj=c.history[-1]['objects'][label];world=rotation(obj['quaternion'])
        for side,record in records.items():
            local,R,width,_,_,opening,pads,widths=record
            centers[side]=np.asarray(obj['position'])+world@local
            robot=c.env.robot_manager.get_robot_by_arm_name(side+'_arm')
            frame=grasp_frame(robot)
            orientations[side]=(tabletop_orientation(world@R,frame)
                if abs((R@frame)[2,0])>.999 else world@R)
            openings[side]=opening
            pad=np.array([np.interp(opening,c.openings,pads[:,i]) for i in range(3)])
            target=np.eye(4);target[:3,:3]=orientations[side]
            target[:3,3]=centers[side]-orientations[side]@pad;targets[side]=target
        execute(c,path(c,[targets]),openings);c.hold(12)
    # Freeze both contact frames during closure; following a jaw-induced
    # bowl tilt would turn a balanced pinch into positive feedback.
    n=max(2,int(np.ceil(max(openings.values())/.025)))
    for i in range(1,n+1):
        for side,record in records.items():
            _,_,width,_,_,opening,pads,widths=record
            aperture=opening*(1-i/n);contact=float(np.interp(width,widths,c.openings))
            pad=np.array([np.interp(max(aperture,contact),c.openings,pads[:,j]) for j in range(3)])
            target=targets[side].copy();target[:3,3]=centers[side]-orientations[side]@pad
            c.action[side+'_ee_pose']=pose(target).tolist()
            c.action[side+'_ee_joint_state']=[float(aperture)]
        c.tick()
    c.hold(24)
    current,relative=grasp_transforms(c,label)
    local=payload_points(c,label,current,relative)
    supports=sorted({b for a,b in op['pairs'] if a==label},
        key=lambda other:np.linalg.norm(object_pose(c,other)[:2,3]-current[:2,3]))
    selected=None;last_error=None
    robots={s:c.env.robot_manager.get_robot_by_arm_name(s+'_arm') for s in SIDES}
    for support in supports:
        for degrees in (0,30,-30,60,-60,90,-90,120,-120,180):
            lower=current.copy();lower[:2,3]=object_pose(c,support)[:2,3]
            lower[:3,:3]=Rotation.from_euler('z',degrees,degrees=True).as_matrix()@current[:3,:3]
            lower[2,3]=bounds(c,support)[:,2].max()+.015-(local@lower[:3,:3].T)[:,2].min()
            # Bowl yaw is free. Discard unreachable destinations before the
            # continuous joint-limited search, without moving either hand.
            if any(c.solve_pose(robots[s],pose(lower@relative[s]).tolist())['status']!='Success'
                   for s in SIDES):continue
            for clearance in (.01,.025,.04):
                raised=current.copy();raised[2,3]=lower[2,3]+clearance
                above=lower.copy();above[2,3]=raised[2,3]
                try:
                    carry_path(c,current,(raised,above,lower),relative)
                    selected=(raised,above,lower)
                except ValueError as error:last_error=error;continue
                break
            if selected is not None:break
        if selected is not None:break
    if selected is None:
        raise ValueError('No receiving bowl is reachable with both hands: '+str(last_error))
    raised,above,lower=selected
    execute(c,carry_path(c,current,[raised],relative),dict.fromkeys(SIDES,0.),label)
    # Joint servo lag under load is observable. Finish the actual lift before
    # changing direction, and preserve measured grasp offsets at each phase.
    for _ in range(2):
        current,relative=grasp_transforms(c,label)
        if current[2,3]>=raised[2,3]-.002:break
        corrected=current.copy();corrected[2,3]=raised[2,3]+.002
        execute(c,carry_path(c,current,[corrected],relative),dict.fromkeys(SIDES,0.),label)
    current,relative=grasp_transforms(c,label)
    above[2,3]=max(above[2,3],current[2,3])
    execute(c,carry_path(c,current,[above],relative),dict.fromkeys(SIDES,0.),label)
    current,relative=grasp_transforms(c,label)
    lower[:3,:3]=current[:3,:3]
    local=payload_points(c,label,current,relative)
    lower[2,3]=bounds(c,support)[:,2].max()+.015-(local@lower[:3,:3].T)[:,2].min()
    execute(c,carry_path(c,current,[lower],relative),dict.fromkeys(SIDES,0.),label)
    for i in range(1,41):
        for side in SIDES:c.action[side+'_ee_joint_state']=[i/40.]
        c.tick()
    # The release pose already clears the receiving bowl with fully open
    # tools. The original settled-stack handoff decides completion below.
    c.events.append(dict(kind='two_hand_bowl_stack',label=label,support=support,attachment=False))
