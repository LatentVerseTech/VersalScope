"""Task-defined initial states, synthesized inside reset; never replay policies.

Setters are confined to reset before settling. Held objects are acquired through
normal EEF/gripper commands and gravity/contact physics, never attachments.
"""
from copy import deepcopy
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .engine import condition
from .temporal import required_window, rotation
from .synthetic_geometry import collision_triangles, pinch_candidates, contact_geometry, grasp_frame, tabletop_orientation

VERSION='synthetic_initial_state_v1'


class PoseUnreachable(ValueError):
    """A preparation target has no continuous native IK route."""


RECIPES={'B01':'pen_and_holder','G01':'pen_and_holder','B03':'held_bowl',
         'G06':'held_bowl','G11':'held_broom','G13':'closed_lid',
         'G14':'covered_block','G15':'held_category','B07':'open_lid'}
GRASPS={'pen_and_holder':[('left',['target2']),('right',['pen_holder'])],
        'held_bowl':[('right',['bowl0','bowl1','bowl2'])],
        'held_broom':[('left',['broom'])], 'held_category':[('left',['cat1_0','cat1_1'])],
        'conveyor_basket_and_target':[('right',['basket']),('left',['target'])],
        'conveyor_basket_and_target_reachable':[('right',['basket']),('left',['target'])]}
# Authorized dedicated initial scenes. No grasp controller is used by these
# recipes: native assets are configured once at reset, then physically settled.
NATIVE_INTERMEDIATE_RECIPES={'closed_laptop','toaster_one_slice','toaster_two_slices',
                             'language_pour_after_first','language_pour_after_second',
                             'swap_t_first_aside','swap_t_second_placed'}


def descriptor(card):
    scope=card['generalization_evidence']['scope_id']
    if scope not in RECIPES:raise ValueError('No declared synthesized initial state for '+scope)
    old=card['initialization'];checks=deepcopy(old.get('postconditions',old.get('preconditions',[])))
    return dict(kind='synthesized',version=VERSION,recipe=RECIPES[scope],max_steps=1800,
                settle_steps=32,postconditions=checks,embodiment=card['evaluation_condition']['env_cfg_type'])


def labels(init):
    recipe=init['recipe']
    if recipe=='embodiment_program':
        from .embodiment_preparation import labels as program_labels
        return program_labels(init)
    if recipe=='held_rigid_object':return [init['grasp']['label']]
    if recipe.startswith('swap_t_'):return ['t0','t1']
    if recipe=='closed_laptop':return ['laptop']
    if recipe.startswith('toaster_'):return ['toaster','bread_0','bread_1']
    if recipe.startswith('language_pour_'):
        return [f'{kind}_{i}' for i in range(3) for kind in ('wine','bottle','bowl')]
    if recipe in GRASPS:return [label for _,items in GRASPS[recipe] for label in items]
    if recipe.endswith('lid'):return ['egg_holder']
    return ['red','cup0','cup1','cup2']


def validate(init):
    expected={'kind','version','recipe','max_steps','settle_steps','postconditions','embodiment'}
    if init.get('recipe')=='embodiment_program':
        from .embodiment_preparation import validate as validate_program
        validate_program(init)
        expected.add('program')
        expected.update(set(init)&{'scene_fixture','scene_settle_steps','preconditions'})
    if init.get('recipe')=='held_rigid_object':
        expected.add('grasp')
        grasp=init.get('grasp',{})
        if (not {'side','label'}<=set(grasp) or set(grasp)-{'side','label','functional_point','check_transit','nearest_joint_branch'} or grasp['side'] not in ('left','right')
                or not isinstance(grasp['label'],str) or not grasp['label']):
            raise ValueError('Held-object preparation needs a named object and a robot arm')
        if 'functional_point' in grasp and (not isinstance(grasp['functional_point'],str) or not grasp['functional_point']):
            raise ValueError('Initial grasp focus must name a native functional point')
        if 'check_transit' in grasp and type(grasp['check_transit']) is not bool:
            raise ValueError('Initial transit checking must be explicit')
        if 'nearest_joint_branch' in grasp and (type(grasp['nearest_joint_branch']) is not bool or not grasp.get('check_transit')):
            raise ValueError('Initial branch selection requires checked transit')
    if set(init)!=expected:
        raise ValueError('Synthetic reset cannot contain files, recorded actions, or undeclared fields')
    if init['version']!=VERSION or init['recipe'] not in set(RECIPES.values())|set(GRASPS)|NATIVE_INTERMEDIATE_RECIPES|{'held_rigid_object','embodiment_program'}:raise ValueError('Unknown synthetic reset')
    if not 24<=init['settle_steps']<=128 or not 1<=init['max_steps']<=3000 or not init['postconditions']:
        raise ValueError('Bounded settling and semantic initial conditions required')


def command(state):
    return {k:v for side,a in state['arms'].items() for k,v in
            ((side+'_ee_pose',a['position']+a['quaternion']),(side+'_ee_joint_state',[a['open']]))}


def vector(position,R):
    return [*map(float,position),*np.roll(Rotation.from_matrix(R).as_quat(),1).tolist()]


def toaster_support_height(toaster, bread_points, origin):
    """Highest real toaster surface under the placed slice's XY footprint.

    The 00004 wire carriers sit above the static chamber floor. Read each
    live PhysX link pose, preserving its authored collider geometry, and clip
    its triangles to the slice's horizontal projection. A carrier's upper
    rim is outside that projection; taking a whole-link bounding-box maximum
    would incorrectly balance the slice above the slot instead.
    """
    from types import SimpleNamespace
    from pxr import Usd, UsdPhysics
    from scipy.spatial import ConvexHull
    equations=ConvexHull(np.unique(bread_points[:,:2],axis=0)).equations
    view=toaster._articulation_view._physics_view
    if view is None or len(view.link_paths)!=1:
        raise ValueError('Expected one live toaster articulation')
    raw=view.get_link_transforms()
    poses=np.asarray(raw.detach().cpu().numpy() if hasattr(raw,'detach') else raw,float)
    stage=toaster.prim.GetStage();height=-np.inf
    for index,path in enumerate(view.link_paths[0]):
        body=stage.GetPrimAtPath(str(path))
        if not any(p.HasAPI(UsdPhysics.CollisionAPI) and
                   UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                   for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies())):
            continue
        pose=poses[0,index]
        link=SimpleNamespace(prim=body,
            get_world_pose=lambda pose=pose:(pose[:3],pose[[6,3,4,5]]))
        triangles=collision_triangles(link,origin)
        # Discard triangles wholly outside any footprint edge before clipping.
        distances=triangles[:,:,:2]@equations[:,:2].T+equations[:,2]
        triangles=triangles[np.all(distances.min(axis=1)<=1e-10,axis=1)]
        for triangle in triangles:
            polygon=list(triangle)
            for edge in equations:
                if not polygon:break
                clipped=[]
                for a,b in zip(polygon,[*polygon[1:],polygon[0]]):
                    da=a[:2]@edge[:2]+edge[2];db=b[:2]@edge[:2]+edge[2]
                    if da<=0:clipped.append(a)
                    if (da<0)!=(db<0):clipped.append(a+(b-a)*da/(da-db))
                polygon=clipped
            if polygon:height=max(height,max(p[2] for p in polygon))
    if not np.isfinite(height):raise ValueError('Missing toaster support under slice')
    return float(height)


def focused_pinches(triangles,focus,minimum_width,maximum_width):
    """Antipodal surface proposals near a named initial-grasp region.

    Headbands can lie below the generic upper-height slices. Probe the actual
    nearby collision faces instead; never replace the object with its box or
    infer a successful grip from this proposal. Closure/retention stay physical.
    """
    from .synthetic_geometry import surface_pinch,shaft_axis
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths=np.linalg.norm(normals,axis=1);centers=triangles.mean(axis=1)
    candidates=[];shaft=shaft_axis(triangles)
    # The nearest surface faces provide interior probes on either winding;
    # the original intersection helper still requires two opposing surfaces.
    eligible=np.flatnonzero(lengths>1e-10)
    if shaft is not None:
        horizontal=normals[eligible].copy();horizontal[:,2]=0.
        sizes=np.linalg.norm(horizontal,axis=1)
        eligible=eligible[(sizes>.7*lengths[eligible])&
                          (np.abs(horizontal@shaft)<=.5*sizes)]
    # A long shaft may have only two triangles per side. Their centroids
    # miss a requested handle region even though that region lies ON the
    # face. Probe the closest point on each real triangle instead.
    unit=normals/np.maximum(lengths[:,None],1e-15)
    probes=focus-np.einsum('ij,ij->i',focus-triangles[:,0],unit)[:,None]*unit
    edges=np.roll(triangles,-1,axis=1)-triangles
    signs=np.einsum('ijk,ik->ij',np.cross(edges,probes[:,None]-triangles),unit)
    inside=(signs>=-1e-10).all(1)
    fractions=np.einsum('ijk,ijk->ij',focus-triangles,edges)/np.maximum(
        np.einsum('ijk,ijk->ij',edges,edges),1e-15)
    edge_points=triangles+np.clip(fractions,0.,1.)[:,:,None]*edges
    closest=np.linalg.norm(edge_points-focus,axis=2).argmin(1)
    probes[~inside]=edge_points[np.arange(len(triangles)),closest][~inside]
    nearest=eligible[np.argsort(np.linalg.norm(probes[eligible]-focus,axis=1))[:128]]
    for index in nearest:
        if lengths[index]<1e-10:continue
        axis=normals[index]/lengths[index]
        # Use a vertical tabletop entry here too. Projecting the approach
        # around a sloping surface normal tilted the fingers into the table
        # and rolled a lying tube away before closure.
        axis[2]=0.
        if np.linalg.norm(axis)<.7:continue
        axis/=np.linalg.norm(axis)
        # Pinch across a long shaft. End-cap faces can otherwise produce a
        # short, well-scored axial chord which slides off during lifting.
        if shaft is not None and abs(axis@shaft)>.5:continue
        approach=np.array([0.,0.,-1.])
        R=np.column_stack((approach,axis,np.cross(approach,axis)))
        for sign in (-1.,1.):
            for exterior in (False,True):
                result=surface_pinch(triangles,probes[index]+sign*.001*axis,axis,exterior=exterior)
                if result is None:continue
                center,width,alignment=result
                if not minimum_width<=width<=maximum_width:continue
                score=float(np.linalg.norm(center-focus)+.1*(1-alignment))
                candidates.append((score,center,R,width))
    return sorted(candidates,key=lambda candidate:candidate[0])


class Composer:
    def __init__(self,runtime):
        self.rt=runtime;self.env=runtime.env;self.init=runtime.card['initialization'];validate(self.init)
        # Released single-environment judges predate the batched runtime field.
        self.env_idx=getattr(runtime,'env_idx',0)
        self.layout=self.env.scene_manager.layout_manager
        self.origin=self.env.scene_manager.env_origins[self.env_idx].detach().cpu().numpy()
        self.home=deepcopy(runtime.initial);self.action=command(self.home)
        self.history=[deepcopy(self.home)];self.count=0;self.held={};self.targets={};self.events=[]
        self.holding_openings={}
        # The measured reset pose already has a known joint solution. Holding
        # it must not launch a fresh redundant IK search for the idle arm.
        rm=self.env.robot_manager
        self.ik_targets={side:(deepcopy(self.action[side+'_ee_pose']),
            np.asarray(rm.get_joint(rm.get_robot_by_arm_name(side+'_arm'),[self.env_idx])[self.env_idx],float).tolist())
            for side in ('left','right')}
        if self.init['recipe'] in GRASPS or self.init['recipe']=='held_rigid_object':
            self.openings,self.centers,self.widths=contact_geometry(
                self.env.robot_manager.get_robot_by_arm_name('left_arm'))

    def obj(self,label):
        name=self.layout.get_instance_name(label=label,env_idx=self.env_idx)
        if name is None:raise ValueError('Missing reset object '+label)
        return name,self.layout.get_scene_object(inst_name=name,env_idx=self.env_idx)

    def reset_robot_pose(self,side,target,joints,opening):
        """Set an open robot start before stepping; objects are untouched."""
        if self.count:raise RuntimeError('Robot reset is closed after stepping')
        import torch
        from env.robot_manager.gripper import reset_joint_positions
        rm=self.env.robot_manager;robot=rm.get_robot_by_arm_name(side+'_arm')
        key=rm.robot_key[rm.robot_list.index(robot)]
        rows=torch.tensor(rm.articulation_indices(key,[self.env_idx]),device=key.device,dtype=torch.long)
        q=key.data.joint_pos[rows].clone();velocity=key.data.joint_vel[rows].clone()*0
        q[0,robot.arm_joint_indices]=torch.as_tensor(joints,device=q.device,dtype=q.dtype)
        low,high=robot.gripper_scale
        driven=low+(high-low)*(opening if robot.gripper_move['sign']==1 else 1-opening)
        for name,value in reset_joint_positions(robot,driven).items():
            q[0,key.joint_names.index(name)]=value
        key.write_joint_state_to_sim(q,velocity,env_ids=rows)
        key.set_joint_position_target(q,env_ids=rows);key.set_joint_velocity_target(velocity,env_ids=rows)
        self.action[side+'_ee_pose']=deepcopy(target);self.action[side+'_ee_joint_state']=[opening]
        self.ik_targets[side]=(deepcopy(target),list(joints))

    def solve_pose(self,robot,target,seed=None):
        rm=self.env.robot_manager
        continuous=self.init['recipe']=='embodiment_program' and seed is not None
        result=rm.solve_ik(target,self.env_idx,robot,trans='world',seed_joint_pos=seed,
                           return_seeds=32 if continuous else 1,
                           control_dt=1./self.env.obs_manager.collect_freq if continuous else None)
        if continuous and result['status']=='Success':
            # Pose accuracy alone can rank a different elbow/wrist branch first.
            # Use the nearest of the native solver's feasible solutions during
            # a Cartesian move; all candidates retain native collision/IK limits.
            candidates=np.asarray(result.get('joint_candidates',[result['joint_value']]),float)
            distance=np.linalg.norm(candidates-np.asarray(seed),axis=1)
            result=dict(result,joint_value=candidates[int(distance.argmin())].tolist())
        if result['status']!='Success' or not self.init.get('grasp',{}).get('nearest_joint_branch'):
            return result
        if robot.robot_name!='x5':raise ValueError('Initial periodic normalization is bound to native X5 revolute arms')
        body=rm.robot_key[rm.robot_list.index(robot)];indices=robot.arm_joint_indices
        row=rm.articulation_index(body,self.env_idx)
        current=(body.data.joint_pos[row,indices].detach().cpu().numpy() if seed is None else np.asarray(seed,float))
        limits=body.data.soft_joint_pos_limits[row,indices].detach().cpu().numpy()
        q=np.asarray(result['joint_value'],float);turn=2*np.pi
        # Same nearest-periodic-solution rule as synthesis/dual_arm.py, using
        # actual articulation limits. Do not command extra full revolutions
        # just because the permissive IK URDF returned q +/- 2*pi.
        lower=np.ceil((limits[:,0]-q)/turn);upper=np.floor((limits[:,1]-q)/turn)
        q=q+turn*np.clip(np.round((current-q)/turn),lower,upper)
        if np.any(lower>upper) or not np.isfinite(q).all() or np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
            return dict(status='Fail',reason='No equivalent initial IK solution inside native joint limits')
        return dict(result,joint_value=q.tolist())

    def tick(self,action=None,*,_subdivision=0):
        if self.count>=self.init['max_steps']:raise ValueError('Synthetic initial-state budget exhausted')
        desired=deepcopy(self.action if action is None else action)
        # Resolve exactly the native EEF frame used by take_action's EE path.
        # Execute that solution once through the ordinary joint controller:
        # failed IK must not silently omit an arm, and holding a target must
        # not repeatedly select different redundant IK solutions.
        rm=self.env.robot_manager;applied={};targets={}
        for side in ('left','right'):
            target=desired[side+'_ee_pose'];robot=rm.get_robot_by_arm_name(side+'_arm')
            cached=self.ik_targets.get(side)
            if cached is None or cached[0]!=target:
                nearest=self.init.get('grasp',{}).get('nearest_joint_branch',False)
                seed=cached[1] if cached is not None else None
                result=self.solve_pose(robot,target,seed)
                if result['status']!='Success':
                    if (self.init['recipe']=='embodiment_program' and cached is not None
                            and _subdivision<6):
                        # Near singularities the same Cartesian increment may
                        # need more time. Execute smaller feasible increments
                        # instead of changing elbow branch or relaxing IK.
                        previous=np.asarray(cached[0]);goal=np.asarray(target)
                        rotations=Rotation.from_quat(np.roll(
                            np.array([previous[3:],goal[3:]]),-1,axis=1))
                        if (np.linalg.norm(goal[:3]-previous[:3])>1e-5 or
                                (rotations[0].inv()*rotations[1]).magnitude()>1e-4):
                            midpoint={}
                            for arm in ('left','right'):
                                midpoint[arm+'_ee_pose']=deepcopy(self.ik_targets[arm][0])
                                midpoint[arm+'_ee_joint_state']=[self.history[-1]['arms'][arm]['open']]
                            midpoint[side+'_ee_pose']=vector((previous[:3]+goal[:3])/2,
                                Slerp([0,1],rotations)(.5).as_matrix())
                            self.tick(midpoint,_subdivision=_subdivision+1)
                            return self.tick(desired,_subdivision=_subdivision+1)
                    raise PoseUnreachable(f'Synthetic IK failed: {side}, target={target}, reason={result}')
                if nearest and seed is not None and np.max(np.abs(np.asarray(result['joint_value'])-seed))>.25:
                    raise ValueError('Initial IK departed from its continuous checked branch')
                cached=(deepcopy(target),np.asarray(result['joint_value'],float).tolist())
            targets[side]=cached
            applied[rm.process_name(robot.arm_name)]=cached[1]
            applied[rm.process_name(robot.gripper_name)]=desired[side+'_ee_joint_state']
        self.action=desired;self.ik_targets.update(targets)
        self.env.validate_action_dict(applied)
        self.rt.record_requested_action(applied)
        self.env.take_action(deepcopy(applied));obs=self.env.get_obs();self.count+=1
        if self.rt.preparation_observer is not None:self.rt.preparation_observer(obs,applied,applied)
        state=self.rt.state();self.rt.check_physical_validity()
        self.history.append(deepcopy(state));self.history=self.history[-max(64,required_window(self.rt.card)+1):]
        self.rt.trace('preparation',state,dict(commanded_ee=self.action))
        return state

    def hold(self,steps):
        for _ in range(steps):self.tick()

    def move(self,side,target,opening=None):
        measured=self.history[-1]['arms'][side]
        start=np.asarray(measured['position']+measured['quaternion']);target=np.asarray(target)
        rotations=Rotation.from_quat(np.roll(np.array([start[3:],target[3:]]),-1,axis=1))
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        n=max(1,int(np.ceil(np.linalg.norm(target[:3]-start[:3])/.003)),int(np.ceil(angle/.035)))
        grip0=self.action[side+'_ee_joint_state'][0];grip=grip0 if opening is None else opening
        n=max(n,int(np.ceil(abs(grip-grip0)/.025)))
        if self.init['recipe']=='embodiment_program':
            from .embodiment_preparation import object_path
            from .robot_geometry import matrix
            # Start from the last realizable motor reference. A contact-
            # deflected measured EEF is feedback, not a new IK command branch.
            reference,joints=self.ik_targets[side]
            if np.array_equal(target,reference):
                path=[(list(reference),list(joints))]
            else:
                try:
                    path=object_path(self,side,matrix(reference),[matrix(target)],
                                     np.eye(4),joint_seed=joints)
                except ValueError as exc:
                    if str(exc)!='No continuous native IK route for the carried object':raise
                    raise PoseUnreachable(str(exc)) from exc
            steps=max(len(path),int(np.ceil(abs(grip-grip0)/.025)),1)
            for i in range(1,steps+1):
                pose,joints=path[min(len(path)-1,(i*len(path)-1)//steps)]
                self.action[side+'_ee_pose']=deepcopy(pose)
                self.action[side+'_ee_joint_state']=[float(grip0+(grip-grip0)*i/steps)]
                self.ik_targets[side]=(deepcopy(pose),list(joints))
                self.tick()
        else:
            slerp=Slerp([0,1],rotations)
            for i in range(1,n+1):
                f=i/n;a=deepcopy(self.action)
                a[side+'_ee_pose']=vector(start[:3]*(1-f)+target[:3]*f,slerp(f).as_matrix())
                a[side+'_ee_joint_state']=[float(grip0*(1-f)+grip*f)];self.tick(a)
        # Finish the bounded servo move. Contact can stop an insertion short
        # of its nominal EEF target; the original task predicates determine
        # whether that is the correct handoff, not a separate 3 mm gate.
        stable=0;bias=np.zeros(3);correction_limited=False
        for wait in range(65):
            actual=self.history[-1]['arms'][side]
            destination=target[:3]
            distance=np.linalg.norm(np.asarray(actual['position'])-destination)
            angle=np.rad2deg((Rotation.from_matrix(rotation(actual['quaternion'])).inv()*rotations[1]).magnitude())
            stable=stable+1 if distance<=.003 and angle<=2 else 0
            if stable>=3:break
            if wait==64:
                robot=self.env.robot_manager.get_robot_by_arm_name(side+'_arm')
                self.events.append(dict(kind='servo_settled_at_contact',side=side,
                    position_error_m=float(distance),rotation_error_deg=float(angle),
                    requested_joints=self.ik_targets[side][1],
                    measured_joints=np.asarray(self.env.robot_manager.get_joint(robot,[self.env_idx])[self.env_idx]).tolist()))
                break
            # Constant payload force leaves a static PD error even after
            # velocities settle. Correct it with a bounded outer position
            # loop, not by weakening the arrival or grasp contract.
            if wait>=16 and wait%4==0 and distance>.003 and not correction_limited:
                correction=.5*(destination-np.asarray(actual['position']))
                correction*=min(1.,.001/max(np.linalg.norm(correction),1e-12))
                proposed=bias+correction
                if np.linalg.norm(proposed)>.012:
                    proposed*=.012/np.linalg.norm(proposed)
                robot=self.env.robot_manager.get_robot_by_arm_name(side+'_arm')
                command=deepcopy(self.action[side+'_ee_pose']);command[:3]=(destination+proposed).tolist()
                result=self.solve_pose(robot,command,self.ik_targets[side][1])
                if result['status']=='Success':
                    bias=proposed
                    self.action[side+'_ee_pose']=command
                    self.ik_targets[side]=(deepcopy(command),list(result['joint_value']))
                else:
                    # Keep the already valid motor reference. The source
                    # handoff still rejects an unfinished grasp or placement.
                    correction_limited=True
                    self.events.append(dict(kind='settle_correction_unreachable',side=side))
            self.tick()
        self.targets[side]=target.tolist()

    def configure_scene(self):
        # These are initialization setters, called ONCE before any dynamic action.
        if self.count:raise RuntimeError('Scene reset is closed after settling begins')
        recipe=self.init.get('program',{}).get('scene_recipe',self.init['recipe'])
        if recipe.startswith('swap_t_'):
            if self.rt.reference_objects is None:
                raise ValueError('Swap intermediate needs this layout\'s native object poses')
            original=self.rt.card.get('native_stage_context',{}).get(
                'native_layout_poses_by_identity',{}).get(f'0:{self.rt.layout}',self.rt.reference_objects)
            # Freeze the same per-layout native poses for preparation and its
            # private postconditions; no historical image reaches the policy.
            self.rt.reference_objects=deepcopy(original)
            self.rt.native_initial['reference_objects']=deepcopy(original)
            first=original['t0'];p=np.asarray(first['position'],float).copy()
            # A natural temporary parking place beside the original pair,
            # within the same table and arm workspace. No attachment/grasp is
            # fabricated: these two local trials begin with blocks on the table.
            p[0]-=.18
            table=self.layout.table_info[self.env_idx];lo=np.asarray(table['pos'][:2])+np.asarray(table['size'][:2])
            hi=np.asarray(table['pos'][:2])+np.asarray(table['size'][2:])
            name,obj=self.obj('t0')
            vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,self.env_idx))@rotation(first['quaternion']).T+p
            if np.any(vertices[:,:2].min(0)<lo+.02) or np.any(vertices[:,:2].max(0)>hi-.02):
                raise ValueError('Temporary T-block position is outside the native table')
            moves=[('t0',p,first['quaternion'])]
            if recipe=='swap_t_second_placed':moves.append(('t1',first['position'],first['quaternion']))
            for label,position,quaternion in moves:
                _,obj=self.obj(label)
                obj.set_world_pose(position=np.asarray(position)+self.origin,orientation=np.asarray(quaternion))
                obj.set_linear_velocity(obj.get_linear_velocity()*0)
                obj.set_angular_velocity(obj.get_angular_velocity()*0)
                self.events.append(dict(kind='reset_intermediate_placement',label=label,
                    real_initial_reference_captured=True,previous_action_execution_claimed=False))
        elif recipe.endswith('lid') or recipe=='closed_laptop':
            label='laptop' if recipe=='closed_laptop' else 'egg_holder'
            tag='laptop_hinge' if recipe=='closed_laptop' else 'GetParentLink'
            name,obj=self.obj(label);meta=self.layout.get_instance_metadata(inst_name=name,env_idx=self.env_idx)
            joints=meta['passive']['functional'][tag]['parent_joint']
            joints=[joints] if isinstance(joints,str) else joints
            raw=obj.get_current_joint_positions()
            # Isaac's velocity setters do not perform backend conversion.
            # Preserve the getter's tensor type/device for all reset writes.
            q=raw.clone() if hasattr(raw,'clone') else raw.copy()
            for joint in joints:
                info=obj.get_joint_info(joint);q[info['index']]=info['lower'] if recipe=='open_lid' else info['upper']
            obj.set_current_joint_positions(q);obj.set_joint_velocities(obj.get_joint_velocities()*0)
            self.events.append(dict(kind='reset_articulation',label=label,state=recipe))
        elif recipe.startswith('toaster_'):
            name,toaster=self.obj('toaster')
            meta=self.layout.get_instance_metadata(inst_name=name,env_idx=self.env_idx)
            count=1 if recipe=='toaster_one_slice' else 2
            for i in range(count):
                # Articulation functional frames are relative to a named link,
                # NOT the asset root. Resolve the actual link pose via the
                # native layout API instead of guessing a base-link offset.
                frames=np.asarray(self.layout.get_functional_points(
                    tag=f'toast_slot{i+1}',type='passive',config=meta,
                    ret='list',obj_name=name,env_idx=self.env_idx),float)
                if frames.shape!=(4,7):raise ValueError('Missing native toaster slot corners')
                # Corner order differs between native toaster assets. The
                # longest horizontal principal axis is the slot's long axis;
                # a fixed corner pair can instead select its narrow width.
                xy=frames[:,:2]-frames[:,:2].mean(axis=0)
                values,axes=np.linalg.eigh(xy.T@xy)
                if values[-1]<=1e-12:raise ValueError('Degenerate toaster slot')
                long=np.r_[axes[:,-1],0.]
                up=np.array([0.,0.,1.]);R=np.column_stack((long,up,np.cross(long,up)))
                # Preserve the existing placement for other toaster assets.
                p=frames[:,:3].mean(axis=0)+np.array([0.,0.,.045])
                label=f'bread_{i}';_,obj=self.obj(label)
                if meta.get('model_name')=='toaster' and meta.get('model_id')==4:
                    from .rigid_measurements import collision_support_vertices
                    local_vertices=np.asarray(collision_support_vertices(obj.prim),float)
                    vertices=local_vertices@R.T
                    # The bread root lies on one broad face, not halfway
                    # through its thickness. Center the actual collider in
                    # the opening, independent of the PCA axis's sign.
                    center=R@((local_vertices.min(axis=0)+local_vertices.max(axis=0))/2)
                    p[:2]-=center[:2]
                    # The movable wire carrier, not the deeper static floor,
                    # supports the bread. Starting at that floor intersects
                    # the carrier's bottom bars and can eject/tip the slice.
                    support=toaster_support_height(toaster,vertices+p,self.origin)
                    p[2]=support-vertices[:,2].min()+.001
                    self.events.append(dict(kind='reset_slot_support',label=label,
                        support_height_m=support,collision_bottom_m=p[2]+vertices[:,2].min(),
                        source='live_native_link_collider_under_slice_projection'))
                obj.set_world_pose(position=p+self.origin,orientation=np.asarray(vector(p,R)[3:]))
                obj.set_linear_velocity(obj.get_linear_velocity()*0)
                obj.set_angular_velocity(obj.get_angular_velocity()*0)
                self.events.append(dict(kind='reset_slot',label=label,slot=f'toast_slot{i+1}'))
        elif recipe.startswith('language_pour_'):
            # A dedicated *initial* scene, not a claimed execution of earlier
            # pours. Keep every native particle (and its spacing/material),
            # translate the whole cloud above its receiving bowl once, then
            # let gravity and the unchanged native fluid solver settle it.
            # No particle writes are permitted after configure_scene returns.
            # The native fluid-in-bowl postconditions must pass after settling;
            # a spilling/unstable preparation is rejected, never scored as a
            # model failure or silently reduced to a different liquid amount.
            from pxr import UsdGeom, Vt
            number=1 if recipe=='language_pour_after_first' else 2
            for i in range(number):
                name,_=self.obj(f'bowl_{i}');_,fluid=self.obj(f'wine_{i}')
                positions=np.asarray(fluid.get_particle_positions()[0],dtype=float)
                if positions.ndim!=2 or positions.shape[1]!=3 or not len(positions) or not np.isfinite(positions).all():
                    raise ValueError('Missing original fluid particles')
                matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
                    fluid.point_instancer.GetPrim()),dtype=float)
                world=positions@matrix[:3,:3]+matrix[3,:3]
                pos,quat=self.layout.get_instance_pose(inst_name=name,env_idx=self.env_idx)
                vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,self.env_idx),dtype=float)
                bowl_world=vertices@rotation(quat).T+np.asarray(pos)+self.origin
                lower,upper=bowl_world.min(axis=0),bowl_world.max(axis=0)
                cloud_low,cloud_high=world.min(axis=0),world.max(axis=0)
                if np.any(cloud_high[:2]-cloud_low[:2]>=upper[:2]-lower[:2]-.012):
                    raise ValueError('Original fluid cloud does not clear receiving bowl opening')
                delta=np.r_[(lower[:2]+upper[:2]-cloud_low[:2]-cloud_high[:2])/2,
                            upper[2]+.012-cloud_low[2]]
                shifted=positions+delta@np.linalg.inv(matrix[:3,:3])
                fluid.set_particle_positions(shifted)
                fluid.point_instancer.GetVelocitiesAttr().Set(
                    Vt.Vec3fArray.FromNumpy(np.zeros_like(positions,dtype=np.float32)))
                self.events.append(dict(kind='reset_fluid_above_bowl',label=f'wine_{i}',
                    bowl=f'bowl_{i}',particle_count=len(positions),
                    unchanged_particle_count=True,previous_action_execution_claimed=False))
        elif recipe=='covered_block':
            name,obj=self.obj('cup0');state=self.rt.state();red=state['objects']['red'];cup=state['objects']['cup0']
            q=rotation(cup['quaternion'])
            if q[2,2]>0:q=Rotation.from_rotvec([np.pi,0,0]).as_matrix()@q
            vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,self.env_idx))
            old_bottom=(vertices@rotation(cup['quaternion']).T+cup['position'])[:,2].min()
            p=np.array(red['position']);p[2]=old_bottom-(vertices@q.T)[:,2].min()+.002
            obj.set_world_pose(position=p+self.origin,orientation=np.asarray(vector(p,q)[3:]))
            obj.set_linear_velocity(obj.get_linear_velocity()*0)
            obj.set_angular_velocity(obj.get_angular_velocity()*0)
            self.events.append(dict(kind='reset_cover',label='cup0',reference='red'))

    def remember_failed_grasp(self,side):
        label,point=self.latest_grasps[side]
        if not hasattr(self,'missed_grasps'):self.missed_grasps={}
        self.missed_grasps.setdefault((side,label),[]).append(point.copy())
        if not hasattr(self,'missed_grasp_frames'):self.missed_grasp_frames={}
        self.missed_grasp_frames.setdefault((side,label),[]).append(
            (point.copy(),self.latest_grasp_rotations[side].copy()))
        return sum(len(v) for (arm,_),v in self.missed_grasps.items() if arm==side)

    def grasp(self,side,choices,*,lift_m=.10,focus=None,reset_only=False,continuation=None):
        rm=self.env.robot_manager;robot=rm.get_robot_by_arm_name(side+'_arm');options=[]
        self.openings,self.centers,self.widths=contact_geometry(robot)
        pad_centers,pad_widths=self.centers.copy(),self.widths.copy()
        _,tip_centers,tip_widths=contact_geometry(robot,reference='tip')
        tapered=robot.robot_name.startswith('tianji_')
        if tapered:self.widths=tip_widths
        frame=grasp_frame(robot)
        prepared=getattr(self,'open_grasp_starts',{}).pop(side,None)
        if prepared is not None:
            local_center,orientation,width,label,candidate_count,opening,centers,widths=prepared
            self.centers,self.widths=centers,widths
            obj=self.history[-1]['objects'][label];world=rotation(obj['quaternion'])
            center=np.asarray(obj['position'])+world@local_center
            orientation=world@orientation
            if abs((orientation@frame)[2,0])>.999:
                orientation=tabletop_orientation(orientation,frame)
            return self.close_grasp(side,center,orientation,width,label,(),
                                    candidate_count,lift_m,opening,choices=choices,continuation=continuation)
        if reset_only and self.count:
            raise RuntimeError('Robot initial pose can only be set before preparation steps')
        check_transit=self.init.get('grasp',{}).get('check_transit',False)
        object_surfaces={}
        for label in choices:
            name,obj=self.obj(label);triangles=collision_triangles(obj,self.origin)
            object_surfaces[label]=triangles
            tag=self.init.get('grasp',{}).get('functional_point')
            if focus is not None:
                proposals=focused_pinches(triangles,np.asarray(focus),self.widths[0]+.0005,
                                           self.widths[-1])
                # A useful handle region is a preference, not the only IK
                # location. Keep other physical surface pinches available if
                # every nearby proposal is unreachable for this embodiment.
                alternatives=pinch_candidates(triangles,focus,maximum_width=self.widths[-1],
                                               minimum_width=self.widths[0]+.0005,
                                               align_surfaces=self.init['recipe']=='embodiment_program')
                proposals += [(score+float(np.linalg.norm(center-focus)),center,R,width)
                              for score,center,R,width in alternatives]
            elif tag:
                meta=self.layout.get_instance_metadata(inst_name=name,env_idx=self.env_idx)
                points=np.asarray(self.layout.get_functional_points(
                    tag=tag,type='active',config=meta,ret='list',obj_name=name,env_idx=self.env_idx),float)
                if points.shape!=(1,7):raise ValueError('Expected one native initial-grasp focus: '+tag)
                proposals=focused_pinches(triangles,points[0,:3],self.widths[0]+.0005,
                                           self.widths[-1])
            else:
                proposals=pinch_candidates(triangles,self.home['arms'][side]['position'],
                    maximum_width=self.widths[-1],minimum_width=self.widths[0]+.0005,
                    align_surfaces=self.init['recipe']=='embodiment_program')
            for candidate in proposals:
                options.append((*candidate,label))
        # When the source permits several objects, a physical slip should
        # also change the object/reach configuration, not spend every retry
        # on neighboring points of the same failed grasp.
        missed=getattr(self,'missed_grasps',{})
        vertical=self.init.get('grasp',{}).get('vertical_entry',False)
        normal=self.init.get('grasp',{}).get('normal_entry',False)
        options.sort(key=lambda x:(len(missed.get((side,x[-1]),[])),
            int(vertical and abs(x[2][2,0])<.999),
            int(normal and abs(x[2][2,0])>.999),x[0]));chosen=None
        def reachable_transit(route,*,start=None,seed=None):
            measured=self.history[-1]['arms'][side]
            start=np.asarray(measured['position']+measured['quaternion'] if start is None else start)
            nearest=self.init.get('grasp',{}).get('nearest_joint_branch',False)
            if seed is None and nearest:
                seed=np.asarray(rm.get_joint(robot,env_idx_list=[self.env_idx])[self.env_idx],float)
            for target in route:
                target=np.asarray(target)
                rotations=Rotation.from_quat(np.roll(np.array([start[3:],target[3:]]),-1,axis=1))
                n=max(1,int(np.ceil(np.linalg.norm(target[:3]-start[:3])/.003)),
                    int(np.ceil((rotations[0].inv()*rotations[1]).magnitude()/.035)))
                slerp=Slerp([0,1],rotations)
                for i in range(1,n+1):
                    f=i/n;p=vector(start[:3]*(1-f)+target[:3]*f,slerp(f).as_matrix())
                    result=self.solve_pose(robot,p,seed)
                    if result['status']!='Success':return False
                    if seed is not None:
                        q=np.asarray(result['joint_value'],float)
                        if nearest and np.max(np.abs(q-seed))>.25:return False
                        seed=q
                start=target
            return True
        for _,center,R,width,label in options:
            rotations=(R,R@np.diag([1.,-1.,-1.])) if check_transit or reset_only else (R,)
            if self.init['recipe']=='embodiment_program':
                # A tall vessel's neck can block a top-down body grasp.
                # Keep the same opposing surfaces, rotate the approach around
                # their closing axis, and use the actual tool sweep below.
                angles=(np.pi/2,-np.pi/2,np.pi/4,-np.pi/4,0.) if self.init.get('grasp',{}).get('side_entry') else (0.,np.pi/2,-np.pi/2,np.pi/4,-np.pi/4)
                if self.init.get('grasp',{}).get('opening_access'):
                    # Clear the container mouth while keeping the wrist above
                    # the table, rather than placing it at pad/contact height.
                    angles=(np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,0.)
                rotations=tuple(R@Rotation.from_rotvec([0.,angle,0.]).as_matrix() for angle in angles)
                if reset_only or check_transit:
                    rotations=tuple(v for r in rotations for v in (r,r@np.diag([1.,-1.,-1.])))
            for approach in rotations:
                orient=approach@frame.T
                if self.init['recipe']=='embodiment_program':
                    obj_state=self.history[-1]['objects'][label];world=rotation(obj_state['quaternion'])
                    local_center=world.T@(center-np.asarray(obj_state['position']))
                    local_rotation=world.T@orient
                    # An unreachable approach does not invalidate the same
                    # surface from another wrist direction, especially on a
                    # thin slice or handle with few distinct contact points.
                    if any(np.linalg.norm(local_center-old)<.02 and
                           Rotation.from_matrix(old_R.T@local_rotation).magnitude()<np.deg2rad(20)
                           for old,old_R in getattr(self,'missed_grasp_frames',{}).get((side,label),[])):
                        continue
                    # Select an actual cross-section of the installed finger.
                    # Its tip must stay above the table, and a thin wall must
                    # fit between the closed jaws at that insertion depth.
                    depth=float((tip_centers[0]-pad_centers[0])@frame[:,0])
                    room=max(0.,center[2]-self.layout.table_info[self.env_idx]['height']-.0025)
                    # A tapered jaw must have closure travel left after first
                    # contact. Merely fitting a thin bowl wall with 0.5 mm
                    # clearance left almost no spring force to carry it.
                    closed_width=.5*width if tapered else width-.0005
                    alpha=min(1.,room/max(depth,1e-9),
                              max(0.,(closed_width-tip_widths[0])/max(pad_widths[0]-tip_widths[0],1e-9)))
                    self.centers=tip_centers+alpha*(pad_centers-tip_centers)
                    self.widths=tip_widths+alpha*(pad_widths-tip_widths)
                minimum=float(np.interp(width+.010,self.widths,self.openings))
                # A curved bowl needs more entry clearance than its final wall
                # thickness. Pick the smallest collision-free aperture; narrow
                # objects such as adjacent toast slices keep their narrow entry.
                apertures=np.unique(np.linspace(minimum,1.,4)) if self.init['recipe']=='embodiment_program' else [1.]
                entries=[(gap,opening) for gap in ((.08,.05,.03) if check_transit else (.12,))
                         for opening in apertures]
                continuation_ok=None
                for clearance,opening in entries:
                    opening=float(opening)
                    pad=np.array([np.interp(opening,self.openings,self.centers[:,i]) for i in range(3)])
                    if self.init['recipe']=='embodiment_program':
                        from .synthetic_geometry import open_finger_boxes,clear_finger_entry
                        boxes=open_finger_boxes(robot,opening,pad)
                        if not clear_finger_entry(object_surfaces[label],center,approach,boxes):continue
                        # Tilted vessel grasps must clear the real table with
                        # the whole open tool, including its lower outer jaw.
                        from itertools import product
                        corners=np.concatenate([np.asarray(list(product(*zip(lo,hi)))) for lo,hi in boxes])
                        if (corners@approach.T+center)[:,2].min()<self.layout.table_info[self.env_idx]['height']+.001:
                            continue
                    target=vector(center-orient@pad,orient)
                    if self.init['recipe']=='embodiment_program':
                        object_front=((object_surfaces[label].reshape(-1,3)-center)@approach)[:,0].min()
                        clearance=max(.02,corners[:,0].max()-object_front+.015)
                    aperture=float(np.interp(width,self.widths,self.openings))
                    closed_pad=np.array([np.interp(aperture,self.openings,self.centers[:,i]) for i in range(3)])
                    closed=vector(center-orient@closed_pad,orient)
                    lifted=deepcopy(closed);lifted[2]+=lift_m
                    if continuation is not None:
                        # Closure and the carried pose do not depend on the
                        # open entry aperture. Do not solve the same future
                        # route again for each alternative opening.
                        if continuation_ok is None:
                            continuation_ok=continuation(label,closed,width)
                        if not continuation_ok:continue
                    if reset_only:
                        start=deepcopy(target);start[:3]=(np.asarray(target[:3])-approach[:,0]*.02).tolist()
                        if self.init['recipe']=='embodiment_program':
                            # The open tool at target has already cleared the
                            # complete object sweep and the actual table. Use
                            # that collision-free PREGRASP as the robot reset.
                            # A long approach is not part of a held-start task
                            # and can push lightweight objects out of reach.
                            # Objects remain untouched; closure/lift are real.
                            start=deepcopy(target)
                            result=rm.solve_ik(start,self.env_idx,robot,trans='world',return_seeds=32)
                            if result['status']!='Success':continue
                            home=np.asarray(rm.get_joint(robot,[self.env_idx])[self.env_idx])
                            candidates=np.asarray(result.get('joint_candidates',[result['joint_value']]))
                            if any(rm.solve_ik(p,self.env_idx,robot,trans='world')['status']!='Success'
                                   for p in (closed,lifted)):
                                continue
                            tried=[]
                            for index in np.argsort(np.linalg.norm(candidates-home,axis=1)):
                                joints=candidates[index]
                                if any(np.max(np.abs(joints-old))<.05 for old in tried):continue
                                tried.append(joints)
                                if reachable_transit((target,closed,lifted),start=start,seed=joints):
                                    result=dict(result,joint_value=joints.tolist())
                                    chosen=(center,orient,width,label,(),start,result,opening)
                                    break
                            if chosen is not None:break
                            continue
                        result=self.solve_pose(robot,start)
                        if result['status']=='Success':
                            chosen=(center,orient,width,label,(),start,result,opening);break
                        continue
                    above=vector(np.asarray(target[:3])-approach[:,0]*clearance,orient)
                    measured=self.history[-1]['arms'][side]
                    high=measured['position']+measured['quaternion']
                    high[2]=max(high[2],above[2]+.02)
                    bridge=above.copy();bridge[2]=high[2]
                    routes=[(high,bridge,above,target)]
                    if self.init['recipe']=='embodiment_program':
                        # An empty hand can descend toward the clear entry.
                        # Forcing every transit to remain at a high home pose
                        # rejects reachable grasps near the shoulder limit.
                        routes.insert(0,(above,target))
                    for route in routes:
                        if not all(self.solve_pose(robot,p)['status']=='Success' for p in route):continue
                        # Plan the actual closing-pad pose, not the open-pad
                        # pose translated upward: Robotiq pads move on closure.
                        if self.init['recipe']=='embodiment_program':
                            cached=self.ik_targets[side]
                            if not reachable_transit((*route,closed,lifted),start=cached[0],seed=cached[1]):continue
                        elif check_transit and not reachable_transit((*route,lifted)):continue
                        chosen=(center,orient,width,label,route,opening);break
                    if chosen is not None:break
                if chosen is not None:break
            if chosen is not None:break
        if chosen is None:raise ValueError(f'No mesh/IK grasp candidate for {side}: {choices} ({len(options)} surface proposals)')
        if reset_only:
            center,R,width,label,_,target,result,opening=chosen
            # This is the declared robot RESET, before any preparation action.
            # Objects stay supported at their source poses; closure/lift below
            # establish the actual grasp through ordinary contact physics.
            self.reset_robot_pose(side,target,result['joint_value'],opening)
            obj=self.history[-1]['objects'][label];world=rotation(obj['quaternion'])
            if not hasattr(self,'open_grasp_starts'):self.open_grasp_starts={}
            self.open_grasp_starts[side]=(world.T@(center-np.asarray(obj['position'])),world.T@R,
                                          width,label,len(options),opening,self.centers.copy(),self.widths.copy())
            self.events.append(dict(kind='open_grasp_robot_reset',side=side,label=label,
                width_m=float(width),object_pose_written=False,attachment=False))
            return
        center,R,width,label,route,opening=chosen
        return self.close_grasp(side,center,R,width,label,route,len(options),lift_m,opening,
                                choices=choices,continuation=continuation)

    def close_grasp(self,side,center,R,width,label,route,candidate_count,lift_m,opening=1.,*,choices=None,continuation=None):
        robot=self.env.robot_manager.get_robot_by_arm_name(side+'_arm')
        frame=grasp_frame(robot)
        reference=self.history[-1]['objects'][label]
        reference_R=rotation(reference['quaternion'])
        local_center=reference_R.T@(center-np.asarray(reference['position']))
        local_rotation=reference_R.T@R
        if not hasattr(self,'latest_grasps'):self.latest_grasps={}
        self.latest_grasps[side]=(label,local_center.copy())
        if not hasattr(self,'latest_grasp_rotations'):self.latest_grasp_rotations={}
        self.latest_grasp_rotations[side]=local_rotation.copy()
        vertical_entry=abs((R@frame)[2,0])>.999
        def live_grasp():
            obj=self.history[-1]['objects'][label];world=rotation(obj['quaternion'])
            orient=world@local_rotation
            if self.init['recipe']=='embodiment_program' and vertical_entry:
                orient=tabletop_orientation(orient,frame)
            return np.asarray(obj['position'])+world@local_center,orient
        contact_opening=float(np.interp(width,self.widths,self.openings))
        # The open approach can displace a light rod by several millimetres.
        # Keep the selected grasp in the object's frame instead of closing at
        # its obsolete pre-approach world coordinate.
        pad=np.array([np.interp(opening,self.openings,self.centers[:,i]) for i in range(3)])
        try:
            for waypoint in route:self.move(side,waypoint,opening)
            for _ in range(2):
                center,R=live_grasp()
                self.move(side,vector(center-R@pad,R),opening)
            if self.init['recipe']=='embodiment_program':
                # Close from the last realizable motor reference. An object
                # nudged by an open finger is not a new wrist orientation:
                # adopting its rotation here can jump off the IK branch.
                R=rotation(self.action[side+'_ee_pose'][3:])
                center=np.asarray(self.action[side+'_ee_pose'][:3])+R@pad
                self.close_at_contact(side,label,center,R,opening,contact_opening)
        except PoseUnreachable:
            if self.init['recipe']!='embodiment_program' or self.remember_failed_grasp(side)>=3:raise
            self.events.append(dict(kind='replan_open_grasp',side=side,label=label))
            return self.grasp(side,choices or [label],lift_m=lift_m,continuation=continuation)
        # Compensate actual pad motion as aperture closes (linear on X5).
        # Freeze the grasp frame during contact. Chasing the object's rotation
        # here creates positive feedback: a jaw tips it, then tips with it.
        if self.init['recipe']!='embodiment_program':
            center,R=live_grasp()
            for aperture in np.linspace(opening,0.,max(2,int(np.ceil(opening/.025))+1))[1:]:
                offset=np.array([np.interp(max(aperture,contact_opening),self.openings,self.centers[:,i]) for i in range(3)])
                a=deepcopy(self.action);a[side+'_ee_pose']=vector(center-R@offset,R)
                a[side+'_ee_joint_state']=[float(aperture)];self.tick(a)
        hold_opening=self.holding_openings.get(side,0.)
        self.hold(24)
        if lift_m:
            supported=False
            actions=self.init.get('program',{}).get('actions',[])
            if (self.init['recipe']=='embodiment_program' and len(actions)==1
                    and actions[0]['op']=='grasp'
                    and self.rt.card['task'].removesuffix('_random')=='stack_bowls'):
                from .embodiment_preparation import supported_bowl_lift
                supported=supported_bowl_lift(self,side,label,lift_m)
            if not supported:
                lift=deepcopy(self.action[side+'_ee_pose']);lift[2]+=lift_m
                self.move(side,lift,hold_opening)
            self.hold(24)
        if self.init['recipe']=='embodiment_program':
            # Use the existing contact observations to recover from an empty
            # or slipped grasp before starting a carry. This is controller
            # feedback; the source handoff predicates still decide readiness.
            retained=True
            for state in self.history[-6:]:
                forces=state.get('contacts',{}).get('pairs',{}).get(side,{}).get(label,[])
                lifted=not lift_m or state['objects'][label]['position'][2]-reference['position'][2]>.008
                if not (len(forces)==2 and min(np.linalg.norm(forces,axis=1))>=.1 and lifted):
                    retained=False;break
            if not retained:
                failures=self.remember_failed_grasp(side)
                self.events.append(dict(kind='regrasp_after_slip',side=side,label=label))
                if failures>=3:
                    from .embodiment_preparation import GraspLost
                    raise GraspLost('Object slipped from three distinct physical grasps: '+label)
                self.move(side,self.action[side+'_ee_pose'],1.)
                return self.grasp(side,choices or [label],lift_m=lift_m,continuation=continuation)
            if lift_m:
                from .embodiment_preparation import nodes
                required=max((float(n.get('min_object_lift_m',0.)) for n,positive in
                    nodes(self.init['postconditions']) if positive and n.get('label')==label
                    and n.get('side')==side),default=0.)
                # A long tool can pivot in a real pinch: lifting the wrist
                # 10 cm does not lift its center 10 cm. Complete the source's
                # object-lift requirement using the measured object position.
                original=self.rt.native_initial['objects'][label]['position'][2]
                for _ in range(3 if required else 0):
                    deficit=original+required+.005-self.history[-1]['objects'][label]['position'][2]
                    if deficit<=0:break
                    lift=deepcopy(self.action[side+'_ee_pose']);lift[2]+=deficit
                    from .embodiment_preparation import object_path,execute_object_path
                    from .robot_geometry import matrix
                    start=matrix(self.action[side+'_ee_pose'])
                    outward=np.asarray(lift[:3])-np.asarray(robot.entity_origin_pose[:3])
                    outward[2]=0.;outward/=max(np.linalg.norm(outward),1e-9)
                    sideways=np.cross([0.,0.,1.],outward)
                    offsets=[np.zeros(3)]+[distance*direction for distance in (.04,.08)
                        for direction in (outward,-outward,sideways,-sideways)]
                    for offset in offsets:
                        target=matrix(lift);target[:3,3]+=offset
                        try:path=object_path(self,side,start,[target],np.eye(4))
                        except ValueError:continue
                        execute_object_path(self,side,path);break
                    else:raise ValueError('No reachable lift for the actually held object: '+label)
                    self.hold(24)
        self.held[side]=label
        self.events.append(dict(kind='mesh_pinch',side=side,label=label,width_m=float(width),candidate_count=candidate_count))

    def close_at_contact(self,side,label,center,R,opening,contact_opening):
        """Plan closure first and retain a motor target that supplies preload.

        The legacy stiff Robotiq drive latched first contact to avoid its
        unstable mimic linkage. With the repaired compliant drive, latching
        that opening removes the preload as soon as the vessel shifts. Finish
        effort-limited closure instead; contact physically sets the aperture.
        The source predicates still decide whether the object is held.
        """
        robot=self.env.robot_manager.get_robot_by_arm_name(side+'_arm')
        previous,seed=self.ik_targets[side];planned=[]
        for aperture in np.linspace(opening,0.,max(2,int(np.ceil(opening/.015))+1))[1:]:
            offset=np.array([np.interp(max(aperture,contact_opening),self.openings,self.centers[:,i]) for i in range(3)])
            target=vector(center-R@offset,R)
            if target!=previous:
                solved=self.solve_pose(robot,target,seed)
                if solved['status']!='Success':
                    raise PoseUnreachable('No continuous native IK route for gripper closure')
                seed=solved['joint_value']
            previous=target;planned.append((target,seed,float(aperture)))
        touching=0
        for target,joints,aperture in planned:
            self.action[side+'_ee_pose']=deepcopy(target)
            self.action[side+'_ee_joint_state']=[aperture]
            self.ik_targets[side]=(deepcopy(target),list(joints));state=self.tick()
            forces=state.get('contacts',{}).get('pairs',{}).get(side,{}).get(label,[])
            touching=touching+1 if len(forces)==2 and min(np.linalg.norm(forces,axis=1))>=2. else 0
            # The Robotiq linkage needs a contact-aperture target to avoid
            # overdriving its coupled joints. Marvin's independent prismatic
            # fingers instead need their full, effort-limited closure: a
            # latched partial gap loses preload when a thin rim pivots.
            if (touching>=2 and robot.robot_name=='franka_robotiq'
                    and os.environ.get('ROBODOJO_FRANKA_MIMIC_VELOCITY_FROM_ASSET')!='1'):break
        self.holding_openings[side]=aperture
        self.events.append(dict(kind='contact_closure',side=side,label=label,opening=aperture))

    def conveyor_pair(self):
        """Authorized dedicated pregrasp reset, then real closure and lift.

        A moving belt carries a basket out of reach during a serial approach.
        Prepare both open hands around supported objects before stepping.
        All object/joint setters end here; closure/lift use native commands.
        There is no attachment, changed mass/friction, or stopped conveyor.
        """
        if self.count:raise RuntimeError('Dedicated reset is closed after stepping')
        rm=self.env.robot_manager;selected={}
        reachable=self.init['recipe']=='conveyor_basket_and_target_reachable'
        # New layouts may contain tall objects. Check the whole lift before
        # choosing a pinch, not merely the initial grasp pose. Preserve the
        # original recipe for the original layout and its retained evidence.
        lift={'left':.060,'right':.100} if reachable else {'left':.120,'right':.120}
        for side,label in (('left','target'),('right','basket')):
            robot=rm.get_robot_by_arm_name(side+'_arm')
            if robot.robot_name!='x5':raise ValueError('Dedicated conveyor handoff uses native X5')
            _,obj=self.obj(label);original=self.home['objects'][label]
            # Both remain on the original belt support. Keep native height
            # and orientation; change only the dedicated reset XY positions.
            position=np.asarray(original['position']).copy()
            position[:2]=[-.28 if side=='left' else .28,-.04]
            orientation=np.asarray(original['quaternion'])
            obj.set_world_pose(position=position+self.origin,orientation=orientation)
            obj.set_linear_velocity(obj.get_linear_velocity()*0)
            obj.set_angular_velocity(obj.get_angular_velocity()*0)
            triangles=collision_triangles(obj,self.origin)
            proposals=[]
            for score,center,R,width in pinch_candidates(triangles,self.home['arms'][side]['position'],
                    maximum_width=self.widths[-1]-.002,minimum_width=self.widths[0]+.0005):
                # Turn around the pinch normal without changing the two
                # contacting surfaces. This permits a front-oblique approach
                # with the short native arm; it is not a policy pose lock.
                for degrees in (0,30,-30,60,-60):
                    orientation=R@Rotation.from_euler('y',degrees,degrees=True).as_matrix()
                    if orientation[2,0]>-.25:continue
                    # The low can needs a near-vertical entry so the broad
                    # fingers stay above the belt; the tall handle does not.
                    if label=='target' and orientation[2,0]>-.95:continue
                    wrist=center-orientation@self.centers[-1]
                    cost=float(np.linalg.norm(wrist-self.home['arms'][side]['position']))
                    proposals.append((cost,vector(wrist,orientation),width))
            proposals.sort(key=lambda p:p[0]);chosen=None
            for _,target,width in proposals:
                ik=rm.solve_ik(target,self.env_idx,robot,trans='world')
                if ik['status']!='Success':continue
                if reachable:
                    clear=True
                    for dz in np.linspace(.01,lift[side]+.03,7):
                        raised=deepcopy(target);raised[2]+=float(dz)
                        if rm.solve_ik(raised,self.env_idx,robot,trans='world')['status']!='Success':
                            clear=False;break
                    if not clear:continue
                chosen=(target,width,ik);break
            if chosen is None:raise ValueError(f'No reachable dedicated {side}/{label} pinch ({len(proposals)} poses)')
            target,width,ik=chosen
            opening=(float(np.interp(width+.004,self.widths,self.openings)) if label=='target' else 1.)
            # Native full-close supplies holding force; a geometric aperture
            # just below the can width leaves too little preload for its mass.
            closing=0.
            key=rm.robot_key[rm.robot_list.index(robot)]
            import torch
            rows=torch.tensor(rm.articulation_indices(key,[self.env_idx]),device=key.device,dtype=torch.long)
            joints=key.data.joint_pos[rows].clone();velocity=key.data.joint_vel[rows].clone()*0
            joints[0,robot.arm_joint_indices]=torch.as_tensor(ik['joint_value'],device=joints.device,dtype=joints.dtype)
            lo,hi=robot.gripper_scale
            joints[0,robot.gripper_joint_indices]=lo+opening*(hi-lo)
            key.write_joint_state_to_sim(joints,velocity,env_ids=rows)
            key.set_joint_position_target(joints,env_ids=rows);key.set_joint_velocity_target(velocity,env_ids=rows)
            self.action[side+'_ee_pose']=target;self.action[side+'_ee_joint_state']=[opening]
            selected[side]=(label,position,target,opening,closing)
            self.events.append(dict(kind='dedicated_open_pregrasp_reset',side=side,label=label,
                width_m=float(width),object_pose_writes_before_physics_only=True,attachment=False,
                initial_opening=opening,holding_opening=closing))
        # Close both real jaws together while following the belt's measured
        # displacement during closure; the belt itself is never commanded.
        from .temporal import contact_forces
        acquired={}
        for i in range(1,17):
            a=deepcopy(self.action)
            for side,(label,position,target,opening,closing) in selected.items():
                shift=(np.zeros(3) if i==1 else np.asarray(self.history[-1]['objects'][label]['position'])-position)
                a[side+'_ee_pose']=deepcopy(target)
                a[side+'_ee_pose'][:3]=(np.asarray(target[:3])+shift).tolist()
                if label=='target' and i>1:
                    if side not in acquired and contact_forces(self.history[-1],side,label).min()>=.1:
                        acquired[side]=(i,deepcopy(self.action[side+'_ee_pose']))
                    if side in acquired:
                        step,pose=acquired[side];a[side+'_ee_pose']=deepcopy(pose)
                        a[side+'_ee_pose'][2]+=.002*(i-step+1)
                a[side+'_ee_joint_state']=[opening*(1.-i/16.)+closing*i/16.]
            self.tick(a)
        # Once closed, lift through physics. An empty/slipping grip will fail
        # the existing contact/lift handoff predicates, never be attached.
        start=deepcopy(self.action)
        for i in range(1,int(round(max(lift.values())/.002))+1):
            a=deepcopy(start)
            for side in selected:a[side+'_ee_pose'][2]+=min(.002*i,lift[side])
            self.tick(a)
        for side,(label,_,_,_,_) in selected.items():
            self.held[side]=label;self.targets[side]=deepcopy(self.action[side+'_ee_pose'])

    def finish(self):
        if self.init['recipe']=='embodiment_program':
            from .embodiment_preparation import execute
            execute(self)
            return
        if self.init['recipe'] in ('conveyor_basket_and_target','conveyor_basket_and_target_reachable'):
            self.conveyor_pair()
        else:
            self.configure_scene();self.hold(self.init['settle_steps'])
            for side,choices in GRASPS.get(self.init['recipe'],[]):self.grasp(side,choices)
            if self.init['recipe']=='held_rigid_object':
                # Parameterize the existing native-action grasp routine. No
                # object pose setter or attachment is used for this recipe.
                grasp=self.init['grasp'];self.grasp(grasp['side'],[grasp['label']])
        self.hold(self.init['settle_steps'])
        # Real probe motion only where inherited holding predicates require it.
        from .temporal import contact_forces
        def nodes(v):
            if isinstance(v,dict):
                yield v
                for x in v.values():yield from nodes(x)
            elif isinstance(v,list):
                for x in v:yield from nodes(x)
        moving={v['side'] for v in nodes(self.init['postconditions'])
                if v.get('kind')=='object_follows_gripper' and v.get('min_gripper_travel_m',0)>0}
        if moving:
            start=deepcopy(self.action)
            for i in range(1,25):
                a=deepcopy(start)
                for side in moving:a[side+'_ee_pose'][2]+=.0025*i
                self.tick(a)
            # Stop at the measured pose after the motion-evidence probe,
            # rather than hand the policy an unfinished moving setpoint.
            # Keep the preceding real motion in the 12-step evidence window.
            measured=self.rt.state()
            for side in moving:
                arm=measured['arms'][side];pose=arm['position']+arm['quaternion']
                self.action[side+'_ee_pose']=pose;self.targets[side]=deepcopy(pose)
            self.hold(3)
        # tick() already measured this physical instant. Contact observers
        # accumulate readings, so sampling again without stepping changes the
        # handoff record. Reuse the actual final frame, as native_prefix does.
        state=deepcopy(self.history[-1]);details=[]
        for side in ('left','right'):
            desired=self.targets.get(side,self.home['arms'][side]['position']+self.home['arms'][side]['quaternion'])
            error=float(np.linalg.norm(np.array(state['arms'][side]['position'])-desired[:3]))
            angle=float(np.rad2deg(Rotation.from_matrix(rotation(state['arms'][side]['quaternion']).T@rotation(desired[3:])).magnitude()))
            ok=error<=.012 and angle<=8
            if side not in self.held:ok=ok and state['arms'][side]['open']>=.9
            else:ok=ok and float(contact_forces(state,side,self.held[side]).min())>=.1
            details.append(dict(side=side,held=self.held.get(side),position_error_m=error,rotation_error_deg=angle,passed=bool(ok)))
        self.rt.preparation_checks.extend(details)
        for check in self.init['postconditions']:
            passed,measured=condition(check,state,self.rt.native_initial,self.rt.predicate,self.history)
            self.rt.preparation_checks.append(dict(passed=bool(passed),measured=measured))
        (self.rt.directory/'synthetic_start.json').write_text(json.dumps(dict(version=VERSION,recipe=self.init['recipe'],
            steps=self.count,events=self.events,arm_checks=details,policy_or_trajectory_reads=False),indent=2))
        if not all(v['passed'] for v in self.rt.preparation_checks):raise ValueError('Synthesized handoff did not meet full initial-state contract')
        self.rt.initial=state;self.rt.preparation_history=self.history
        self.rt.policy_start=self.env.take_action_cnt[0];self.rt.trace('policy_start',state)


def prepare(runtime):
    runtime.preparing=True
    try:Composer(runtime).finish()
    finally:runtime.preparing=False
