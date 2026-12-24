"""Task-defined initial states, synthesized inside reset; never replay policies.

Setters are confined to reset before settling. Held objects are acquired through
normal EEF/gripper commands and gravity/contact physics, never attachments.
"""
from copy import deepcopy
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .engine import condition
from .temporal import required_window, rotation
from .synthetic_geometry import collision_triangles, pinch_candidates, contact_geometry

VERSION='synthetic_initial_state_v1'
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
    if init['version']!=VERSION or init['recipe'] not in set(RECIPES.values())|set(GRASPS)|NATIVE_INTERMEDIATE_RECIPES|{'held_rigid_object'}:raise ValueError('Unknown synthetic reset')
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
    from .synthetic_geometry import surface_pinch
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths=np.linalg.norm(normals,axis=1);centers=triangles.mean(axis=1)
    candidates=[]
    # The nearest surface faces provide interior probes on either winding;
    # the original intersection helper still requires two opposing surfaces.
    for index in np.argsort(np.linalg.norm(centers-focus,axis=1))[:128]:
        if lengths[index]<1e-10:continue
        axis=normals[index]/lengths[index]
        approach=np.array([0.,0.,-1.]);approach-=axis*(approach@axis)
        if np.linalg.norm(approach)<.5:continue
        approach/=np.linalg.norm(approach)
        R=np.column_stack((approach,axis,np.cross(approach,axis)))
        for sign in (-1.,1.):
            result=surface_pinch(triangles,centers[index]+sign*.001*axis,axis)
            if result is None:continue
            center,width,alignment=result
            if not minimum_width<=width<=maximum_width:continue
            score=float(np.linalg.norm(center-focus)+.1*(1-alignment))
            candidates.append((score,center,R,width))
    return sorted(candidates,key=lambda candidate:candidate[0])


class Composer:
    def __init__(self,runtime):
        self.rt=runtime;self.env=runtime.env;self.init=runtime.card['initialization'];validate(self.init)
        self.layout=self.env.scene_manager.layout_manager
        self.origin=self.env.scene_manager.env_origins[0].detach().cpu().numpy()
        self.home=deepcopy(runtime.initial);self.action=command(self.home)
        self.history=[deepcopy(self.home)];self.count=0;self.held={};self.targets={};self.events=[]
        self.ik_targets={}
        if self.init['recipe'] in GRASPS or self.init['recipe']=='held_rigid_object':
            self.openings,self.centers,self.widths=contact_geometry(
                self.env.robot_manager.get_robot_by_arm_name('left_arm'))

    def obj(self,label):
        name=self.layout.get_instance_name(label=label,env_idx=0)
        if name is None:raise ValueError('Missing reset object '+label)
        return name,self.layout.get_scene_object(inst_name=name,env_idx=0)

    def solve_pose(self,robot,target,seed=None):
        rm=self.env.robot_manager
        result=rm.solve_ik(target,0,robot,trans='world',seed_joint_pos=seed)
        if result['status']!='Success' or not self.init.get('grasp',{}).get('nearest_joint_branch'):
            return result
        if robot.robot_name!='x5':raise ValueError('Initial periodic normalization is bound to native X5 revolute arms')
        body=rm.robot_key[rm.robot_list.index(robot)];indices=robot.arm_joint_indices
        current=(body.data.joint_pos[0,indices].detach().cpu().numpy() if seed is None else np.asarray(seed,float))
        limits=body.data.soft_joint_pos_limits[0,indices].detach().cpu().numpy()
        q=np.asarray(result['joint_value'],float);turn=2*np.pi
        # Same nearest-periodic-solution rule as synthesis/dual_arm.py, using
        # actual articulation limits. Do not command extra full revolutions
        # just because the permissive IK URDF returned q +/- 2*pi.
        lower=np.ceil((limits[:,0]-q)/turn);upper=np.floor((limits[:,1]-q)/turn)
        q=q+turn*np.clip(np.round((current-q)/turn),lower,upper)
        if np.any(lower>upper) or not np.isfinite(q).all() or np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
            return dict(status='Fail',reason='No equivalent initial IK solution inside native joint limits')
        return dict(result,joint_value=q.tolist())

    def tick(self,action=None):
        if self.count>=self.init['max_steps']:raise ValueError('Synthetic initial-state budget exhausted')
        if action is not None:self.action=deepcopy(action)
        # Resolve exactly the native EEF frame used by take_action's EE path.
        # Execute that solution once through the ordinary joint controller:
        # failed IK must not silently omit an arm, and holding a target must
        # not repeatedly select different redundant IK solutions.
        rm=self.env.robot_manager;applied={}
        for side in ('left','right'):
            target=self.action[side+'_ee_pose'];robot=rm.get_robot_by_arm_name(side+'_arm')
            cached=self.ik_targets.get(side)
            if cached is None or cached[0]!=target:
                nearest=self.init.get('grasp',{}).get('nearest_joint_branch',False)
                seed=cached[1] if nearest and cached is not None else None
                result=self.solve_pose(robot,target,seed)
                if result['status']!='Success':
                    raise ValueError(f'Synthetic IK failed: {side}, target={target}')
                if seed is not None and np.max(np.abs(np.asarray(result['joint_value'])-seed))>.25:
                    raise ValueError('Initial IK departed from its continuous checked branch')
                cached=(deepcopy(target),np.asarray(result['joint_value'],float).tolist())
                self.ik_targets[side]=cached
            applied[rm.process_name(robot.arm_name)]=cached[1]
            applied[rm.process_name(robot.gripper_name)]=self.action[side+'_ee_joint_state']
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
        slerp=Slerp([0,1],rotations)
        for i in range(1,n+1):
            f=i/n;a=deepcopy(self.action)
            a[side+'_ee_pose']=vector(start[:3]*(1-f)+target[:3]*f,slerp(f).as_matrix())
            a[side+'_ee_joint_state']=[float(grip0*(1-f)+grip*f)];self.tick(a)
        # Sending the last waypoint is not arrival. Allow the native physical
        # servo to converge, with a stricter tolerance than the handoff judge.
        stable=0;bias=np.zeros(3)
        for wait in range(65):
            actual=self.history[-1]['arms'][side]
            destination=target[:3]
            distance=np.linalg.norm(np.asarray(actual['position'])-destination)
            angle=np.rad2deg((Rotation.from_matrix(rotation(actual['quaternion'])).inv()*rotations[1]).magnitude())
            stable=stable+1 if distance<=.003 and angle<=2 else 0
            if stable>=3:break
            if wait==64:
                raise ValueError(f'Synthetic EEF did not converge: {side}, {distance:.4f} m, {angle:.1f} deg after {wait} hold steps')
            # Constant payload force leaves a static PD error even after
            # velocities settle. Correct it with a bounded outer position
            # loop, not by weakening the arrival or grasp contract.
            if wait>=16 and wait%4==0 and distance>.003:
                correction=.5*(destination-np.asarray(actual['position']))
                correction*=min(1.,.001/max(np.linalg.norm(correction),1e-12))
                bias+=correction
                if np.linalg.norm(bias)>.012:
                    raise ValueError('Synthetic payload compensation exceeded 12 mm bound')
            self.action[side+'_ee_pose'][:3]=(destination+bias).tolist()
            self.tick()
        self.targets[side]=target.tolist()

    def configure_scene(self):
        # These are initialization setters, called ONCE before any dynamic action.
        if self.count:raise RuntimeError('Scene reset is closed after settling begins')
        recipe=self.init['recipe']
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
            table=self.layout.table_info[0];lo=np.asarray(table['pos'][:2])+np.asarray(table['size'][:2])
            hi=np.asarray(table['pos'][:2])+np.asarray(table['size'][2:])
            name,obj=self.obj('t0')
            vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,0))@rotation(first['quaternion']).T+p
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
            name,obj=self.obj(label);meta=self.layout.get_instance_metadata(inst_name=name,env_idx=0)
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
            meta=self.layout.get_instance_metadata(inst_name=name,env_idx=0)
            count=1 if recipe=='toaster_one_slice' else 2
            for i in range(count):
                # Articulation functional frames are relative to a named link,
                # NOT the asset root. Resolve the actual link pose via the
                # native layout API instead of guessing a base-link offset.
                frames=np.asarray(self.layout.get_functional_points(
                    tag=f'toast_slot{i+1}',type='passive',config=meta,
                    ret='list',obj_name=name,env_idx=0),float)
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
                pos,quat=self.layout.get_instance_pose(inst_name=name,env_idx=0)
                vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,0),dtype=float)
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
            vertices=np.asarray(self.layout.get_instance_bbox_vertices(name,0))
            old_bottom=(vertices@rotation(cup['quaternion']).T+cup['position'])[:,2].min()
            p=np.array(red['position']);p[2]=old_bottom-(vertices@q.T)[:,2].min()+.002
            obj.set_world_pose(position=p+self.origin,orientation=np.asarray(vector(p,q)[3:]))
            obj.set_linear_velocity(obj.get_linear_velocity()*0)
            obj.set_angular_velocity(obj.get_angular_velocity()*0)
            self.events.append(dict(kind='reset_cover',label='cup0',reference='red'))

    def grasp(self,side,choices):
        rm=self.env.robot_manager;robot=rm.get_robot_by_arm_name(side+'_arm');options=[]
        check_transit=self.init.get('grasp',{}).get('check_transit',False)
        for label in choices:
            name,obj=self.obj(label);triangles=collision_triangles(obj,self.origin)
            tag=self.init.get('grasp',{}).get('functional_point')
            if tag:
                meta=self.layout.get_instance_metadata(inst_name=name,env_idx=0)
                points=np.asarray(self.layout.get_functional_points(
                    tag=tag,type='active',config=meta,ret='list',obj_name=name,env_idx=0),float)
                if points.shape!=(1,7):raise ValueError('Expected one native initial-grasp focus: '+tag)
                proposals=focused_pinches(triangles,points[0,:3],self.widths[0]+.0005,
                                           min(.075,self.widths[-1]-.01))
            else:
                proposals=pinch_candidates(triangles,self.home['arms'][side]['position'],
                    maximum_width=min(.075,self.widths[-1]-.01),minimum_width=self.widths[0]+.0005)
            for candidate in proposals:
                options.append((*candidate,label))
        options.sort(key=lambda x:x[0]);chosen=None
        def reachable_transit(route):
            measured=self.history[-1]['arms'][side]
            start=np.asarray(measured['position']+measured['quaternion'])
            nearest=self.init.get('grasp',{}).get('nearest_joint_branch',False)
            seed=np.asarray(rm.get_joint(robot,env_idx_list=[0])[0],float) if nearest else None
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
                    if nearest:
                        q=np.asarray(result['joint_value'],float)
                        if np.max(np.abs(q-seed))>.25:return False
                        seed=q
                start=target
            return True
        for _,center,R,width,label in options[:64]:
            rotations=(R,R@np.diag([1.,-1.,-1.])) if check_transit else (R,)
            for orient in rotations:
                for clearance in ((.08,.05,.03) if check_transit else (.12,)):
                    pad=self.centers[-1];target=vector(center-orient@pad,orient)
                    above=vector(np.asarray(target[:3])-orient[:,0]*clearance,orient)
                    measured=self.history[-1]['arms'][side]
                    high=measured['position']+measured['quaternion']
                    high[2]=max(high[2],above[2])+(.02 if check_transit else .04)
                    bridge=above.copy();bridge[2]=high[2];route=(high,bridge,above,target)
                    if not all(self.solve_pose(robot,p)['status']=='Success' for p in route):continue
                    # Corners can be reachable while the high, rotating
                    # intermediate wrist poses leave the native IK workspace.
                    # Check the same Cartesian/SLERP samples before stepping.
                    lifted=deepcopy(target);lifted[2]+=.075
                    if check_transit and not reachable_transit((*route,lifted)):continue
                    chosen=(center,orient,width,label,route);break
                if chosen is not None:break
            if chosen is not None:break
        if chosen is None:raise ValueError(f'No mesh/IK grasp candidate for {side}: {choices} ({len(options)} surface proposals)')
        center,R,width,label,route=chosen
        contact_opening=float(np.interp(width,self.widths,self.openings))
        for waypoint in route:self.move(side,waypoint,1.)
        # Compensate actual pad motion as aperture closes (linear on X5).
        for opening in np.linspace(1.,0.,41)[1:]:
            offset=np.array([np.interp(max(opening,contact_opening),self.openings,self.centers[:,i]) for i in range(3)])
            a=deepcopy(self.action);a[side+'_ee_pose']=vector(center-R@offset,R)
            a[side+'_ee_joint_state']=[float(opening)];self.tick(a)
        self.hold(24);lift=deepcopy(self.action[side+'_ee_pose']);lift[2]+=.075
        self.move(side,lift,0.);self.hold(24);self.held[side]=label
        self.events.append(dict(kind='mesh_pinch',side=side,label=label,width_m=float(width),candidate_count=len(options)))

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
                ik=rm.solve_ik(target,0,robot,trans='world')
                if ik['status']!='Success':continue
                if reachable:
                    clear=True
                    for dz in np.linspace(.01,lift[side]+.03,7):
                        raised=deepcopy(target);raised[2]+=float(dz)
                        if rm.solve_ik(raised,0,robot,trans='world')['status']!='Success':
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
            joints=key.data.joint_pos.clone();velocity=key.data.joint_vel.clone()*0
            import torch
            joints[0,robot.arm_joint_indices]=torch.as_tensor(ik['joint_value'],device=joints.device,dtype=joints.dtype)
            lo,hi=robot.gripper_scale
            joints[0,robot.gripper_joint_indices]=lo+opening*(hi-lo)
            key.write_joint_state_to_sim(joints,velocity)
            key.set_joint_position_target(joints);key.set_joint_velocity_target(velocity)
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
