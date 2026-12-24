"""Private deforming garment landmarks in the ORIGINAL native predicate frame."""
from collections import defaultdict
import numpy as np
from .temporal import rotation

AXES={f'is_garment_pointA_close_to_pointB_by_{a}_range':a for a in 'xy'}
ANGLE='is_garment_line_intersection_angle_less_than_threshold'
PREDICATES=set(AXES)|{ANGLE}


def validate_goal(goal, updates=('initial', 'stage', 'track')):
    from .engine import qnorm
    if any(not isinstance(goal.get(k), str) or not goal[k] for k in ('label', 'landmark')):
        raise ValueError('Cloth target needs a garment label and named material landmark')
    if goal.get('update') not in updates or goal.get('offset_axes', 'world') != 'world':
        raise ValueError('Cloth point offsets use world axes and an explicit observation time')
    qnorm(goal['quaternion_wxyz'])


def targets(value):
    if isinstance(value,dict):
        if value.get('op')=='fold_cuff':
            # Preparation needs the sleeve's body-side direction as well as
            # the two landmarks mentioned by the task's handoff predicate.
            yield value['label'],(value['anchor'],value['anchor'].replace('sleeve','chest'),
                                  value['destination']),False
        if value.get('frame') == 'garment':
            yield value['label'], (value['landmark'],), False
        if value.get('kind') == 'garment_released':
            if 'anchor' in value:
                # An explicitly local release must not forbid holding some
                # other panel of the same shirt with the assisting hand.
                yield value['label'], (value['anchor'],), False, value['radius_m']
            else:
                # Legacy whole-shirt release keeps its original scope.
                yield value['label'], (), False, None, value
        if value.get('kind') == 'garment_heading':
            yield value['label'], tuple(value['front_points'] + value['back_points']), False
        if value.get('kind') == 'garment_spread':
            yield value['label'], tuple(value['points']), False
        if value.get('kind')=='garment_local_rest':
            yield value['label'],tuple(value['points']),False
        if value.get('kind')=='garment_follows_gripper':
            yield value['label'],(value['anchor'],),False,value['radius_m']
        if value.get('kind') in ('garment_patch_rest','garment_on_table'):
            yield value['label'],(value['anchor'],),False,value['radius_m']
            if value.get('reference_landmark'):
                yield value['label'],(value['reference_landmark'],),False
        name=value.get('name')
        if value.get('kind')=='native' and name in PREDICATES:
            a=value['args']
            yield a['label'],tuple(a['line_A']+a['line_B'] if name==ANGLE else
                                  [a['point_A'],a['point_B']]),name==ANGLE
        for child in value.values():yield from targets(child)
    elif isinstance(value,list):
        for child in value:yield from targets(child)


def validate_rest(spec):
    points=spec.get('points');window=spec.get('window_steps')
    if (not isinstance(spec.get('label'),str) or not spec['label']
            or not isinstance(points,list) or len(points)!=2 or len(set(points))!=2
            or any(not isinstance(p,str) or not p for p in points)
            or type(window) is not int or not 3<=window<=128
            or any(type(spec.get(k)) not in (int,float) or not np.isfinite(spec[k]) or spec[k]<=0
                   for k in ('max_motion_m','max_height_gap_m'))):
        raise ValueError('Two garment landmarks and explicit finite rest bounds required')
    if type(spec.get('require_stable', True)) is not bool:
        raise ValueError('Garment stability flag must be boolean')
    if 'upper_point' in spec and spec['upper_point'] not in points:
        raise ValueError('The upper material landmark must belong to the pair')


def local_rest(spec,history):
    count=spec['window_steps']+1 if spec.get('require_stable', True) else 1
    if history is None or len(history)<count:
        return False,dict(history_frames=len(history or []),required_frames=count)
    positions=np.asarray([[s['garments'][spec['label']]['points'][p] for p in spec['points']]
                          for s in history[-count:]],dtype=float)
    if positions.shape!=(count,2,3) or not np.isfinite(positions).all():
        raise ValueError('Missing/nonfinite native cloth landmark history')
    motion=float(np.linalg.norm(positions-positions[0],axis=-1).max())
    gap=float(abs(positions[-1,0,2]-positions[-1,1,2]))
    passed=motion<=spec['max_motion_m'] and gap<=spec['max_height_gap_m']
    measured=dict(
        garment_rest_motion_m=motion,garment_height_gap_m=gap,
        evidence_scope='two_native_cloth_landmarks_not_root_pose_or_whole_garment_quality')
    if 'upper_point' in spec:
        upper=spec['points'].index(spec['upper_point'])
        signed=float(positions[-1,upper,2]-positions[-1,1-upper,2])
        measured['garment_upper_minus_lower_m']=signed
        # Material layering is the requested final relation, not a mandated
        # trajectory. The existing absolute gap bound remains unchanged.
        passed=passed and signed>=0.
    return bool(passed),measured


def plain(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value,'detach') else value,dtype=float)


def validate_heading(spec):
    for key in ('front_points', 'back_points'):
        if (not isinstance(spec.get(key), list) or len(spec[key]) != 2
                or any(not isinstance(x, str) or not x for x in spec[key])):
            raise ValueError('Two named cloth landmarks per end required')
    if len(set(spec['front_points'] + spec['back_points'])) != 4:
        raise ValueError('Distinct cloth heading landmarks required')
    axis = np.asarray(spec.get('world_axis'), float)
    if (not isinstance(spec.get('label'), str) or axis.shape != (2,)
            or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0
            or not 0 < spec.get('tolerance_deg', 0) < 90):
        raise ValueError('Finite world-table heading and angular tolerance required')


def heading(spec, state):
    # World-space cloth landmarks, NOT the unchanged root quaternion of a
    # deforming mesh. The neck end is identified by its two shoulder anchors.
    points = state['garments'][spec['label']]['points']
    front = np.mean([points[p] for p in spec['front_points']], axis=0)[:2]
    back = np.mean([points[p] for p in spec['back_points']], axis=0)[:2]
    delta = front - back
    axis = np.asarray(spec['world_axis'], float)
    if not np.isfinite(np.r_[front, back]).all():
        raise ValueError('Nonfinite cloth heading landmarks')
    length = np.linalg.norm(delta)
    cosine = float(delta @ axis / (length * np.linalg.norm(axis))) if length > 1e-8 else -1.
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    return angle <= spec['tolerance_deg'], dict(heading_error_deg=angle,
        evidence_scope='current_world_neck_to_hem_landmarks_not_mesh_root_rotation')


def validate_spread(spec):
    points = spec.get('points')
    if (not isinstance(spec.get('label'), str) or not isinstance(points, list)
            or len(points) < 4 or len(set(points)) != len(points)
            or any(not isinstance(p, str) or not p for p in points)
            or not 0 < spec.get('max_contraction_m', 0) < 1):
        raise ValueError('Whole-garment material landmarks and contraction tolerance required')


def spread(spec, state, initial):
    def positions(snapshot):
        values = np.asarray([snapshot['garments'][spec['label']]['points'][p]
                             for p in spec['points']], float)
        if values.shape != (len(spec['points']), 3) or not np.isfinite(values).all():
            raise ValueError('Missing/nonfinite whole-garment landmarks')
        return values[:, :2]
    before, after = positions(initial), positions(state)
    def distances(p):
        return np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    contraction = float(np.maximum(distances(before)-distances(after), 0.).max())
    return contraction <= spec['max_contraction_m'], dict(
        outline_contraction_m=contraction,
        evidence_scope='pairwise_material_outline_extent_not_rigid_mesh_root_or_single_cuff')


def validate_patch(spec):
    if type(spec.get('require_stable', True)) is not bool:
        raise ValueError('Garment stability flag must be boolean')
    if spec.get('shape_mode','symmetric') not in ('symmetric','unfolded','local_flat'):
        raise ValueError('Unknown garment patch shape mode')
    if 'max_folded_material_area_m2' in spec:
        value=spec['max_folded_material_area_m2']
        if (spec.get('shape_mode')!='unfolded' or type(value) not in (int,float)
                or not np.isfinite(value) or value<0):
            raise ValueError('Finite nonnegative unfolded material-area tolerance required')
    if (not isinstance(spec.get('label'),str) or not spec['label']
            or not isinstance(spec.get('anchor'),str) or not spec['anchor']
            or type(spec.get('window_steps')) is not int or not 3<=spec['window_steps']<=128):
        raise ValueError('Explicit garment patch, native anchor and stable window required')
    for key in ('radius_m','max_motion_m','max_height_range_m',
                'max_height_above_reference_m','max_pair_distance_error_m'):
        if type(spec.get(key)) not in (int,float) or not np.isfinite(spec[key]) or spec[key]<=0:
            raise ValueError('Explicit positive finite patch bound required: '+key)
    if 'min_normal_alignment' in spec:
        v=spec['min_normal_alignment']
        if type(v) not in (int,float) or not np.isfinite(v) or not 0<v<=1:
            raise ValueError('Material normal alignment must be in (0,1]')
    if 'normal_direction' in spec:
        if (type(spec['normal_direction']) is not int or spec['normal_direction'] not in (-1, 1)
                or 'min_normal_alignment' not in spec):
            raise ValueError('Material face direction requires signed orientation and alignment')
    if 'reference_landmark' in spec or 'max_centroid_relative_error_m' in spec:
        v=spec.get('max_centroid_relative_error_m');landmark=spec.get('reference_landmark')
        if (not isinstance(landmark,str) or not landmark or landmark==spec['anchor']
                or type(v) not in (int,float) or not np.isfinite(v) or v<=0):
            raise ValueError('Distinct native reference landmark and finite centroid tolerance required')


def mesh_triangles(obj):
    """Read native connectivity only; never create or alter cloth geometry."""
    from pxr import UsdGeom
    mesh=UsdGeom.Mesh(obj.stage.GetPrimAtPath(obj.mesh_prim_path))
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int)
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
    if not len(counts) or np.any(counts!=3) or len(indices)!=3*len(counts):
        raise ValueError('Explicit native triangular cloth topology required')
    return indices.reshape(-1,3)


def patch_vertices(points, triangles, seeds, radius):
    """One fixed material patch from native-start geodesic distance, in metres."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    points=np.asarray(points,float);triangles=np.asarray(triangles,int)
    if (points.ndim!=2 or points.shape[1:]!=(3,) or not np.isfinite(points).all()
            or triangles.ndim!=2 or triangles.shape[1:]!=(3,) or not len(triangles)
            or triangles.min()<0 or triangles.max()>=len(points)
            or not seeds or min(seeds)<0 or max(seeds)>=len(points)
            or not np.isfinite(radius) or radius<=0):
        raise ValueError('Invalid native patch mesh, anchors or radius')
    edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    lengths=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    graph=coo_matrix((np.r_[lengths,lengths],
        (np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(points),len(points))).tocsr()
    distance=dijkstra(graph,directed=False,indices=seeds,limit=radius,min_only=True)
    ids=np.flatnonzero(distance<=radius)
    if len(ids)<3 or np.linalg.matrix_rank(points[ids,:2]-points[ids[0],:2])<2:
        raise ValueError('Native patch lacks a nondegenerate horizontal reference')
    return ids.tolist()


def patch_key(anchor, radius):
    return f'{anchor}@{float(radius):.17g}'


def material_patch(spec, state, *, required=True):
    """Select the requested fixed patch, including legacy single-radius traces."""
    patches = state.get('garments', {}).get(spec['label'], {}).get('patches', {})
    patch = patches.get(patch_key(spec['anchor'], spec['radius_m']))
    if patch is None:
        patch = patches.get(spec['anchor'])
    if patch is None or patch.get('radius_m') != spec['radius_m']:
        if required:
            raise ValueError('Missing or mismatched native material patch')
        return None
    return patch


def material_history(spec, history):
    """Use the contiguous observations of the current native material binding.

    A continuation may rebind a patch at the same physical tick. Its old vertex
    IDs/reference cannot be stacked with the new ones or count as new evidence.
    Motion and timing stay untouched; collect the existing requested window
    from actual subsequent observations instead of padding the missing frames.
    """
    if not history:
        return []
    current = material_patch(spec, history[-1])
    fields = ('native_vertex_ids', 'reference_vertices', 'triangles', 'radius_m')
    # Adding an unrelated observed landmark does not rebind this material.
    landmarks = {spec['anchor']}
    if 'reference_landmark' in spec:
        landmarks.add(spec['reference_landmark'])
    first = len(history)
    for state in reversed(history):
        patch = material_patch(spec, state, required=False)
        if (patch is None or any(patch.get(k) != current.get(k) for k in fields)
                or any(patch['reference_points'].get(k) != current['reference_points'].get(k)
                       for k in landmarks)):
            break
        first -= 1
    return history[first:]


def patch_rest(spec, history):
    count=spec['window_steps']+1 if spec.get('require_stable', True) else 1
    history=material_history(spec, (history or [])[-count:])
    if history is None or len(history)<count:
        return False,dict(history_frames=len(history or []),required_frames=count)
    patches=[material_patch(spec, s) for s in history[-count:]]
    reference=np.asarray(patches[0]['reference_vertices'],float)
    positions=np.asarray([p['vertices'] for p in patches],float)
    if (reference.ndim!=2 or reference.shape[1:]!=(3,) or len(reference)<3
            or positions.shape!=(count,*reference.shape) or not np.isfinite(positions).all()
            or not np.isfinite(reference).all()
            or any(p['native_vertex_ids']!=patches[0]['native_vertex_ids'] or
                   p['reference_vertices']!=patches[0]['reference_vertices'] or
                   p['radius_m']!=spec['radius_m'] for p in patches)):
        raise ValueError('Missing, changed or nonfinite native material patch')
    current=positions[-1]
    def pair_distances(p):return np.linalg.norm(p[:,None,:2]-p[None,:,:2],axis=-1)
    distance_change=pair_distances(current)-pair_distances(reference)
    measured=dict(patch_motion_m=float(np.linalg.norm(positions-positions[0],axis=-1).max()),
        patch_height_range_m=float(np.ptp(current[:,2])),
        patch_height_above_reference_m=float(current[:,2].max()-reference[:,2].min()),
        patch_pair_distance_error_m=float(np.abs(distance_change).max()),
        patch_pair_contraction_m=float(np.maximum(-distance_change,0).max()),
        patch_pair_expansion_m=float(np.maximum(distance_change,0).max()),
        patch_vertex_count=len(reference),
        evidence_scope='fixed_native_material_patch_shape_and_rest_not_full_shirt_wrinkles_or_contact_force')
    # A declared centimetre-scale local-flat task grades projected material
    # contraction, not natural spreading or mesh-resolution micro-wrinkles.
    # Height, signed global normal, relative location and rest still apply.
    shape_error=(measured['patch_pair_contraction_m'] if spec.get('shape_mode')=='local_flat'
                 else measured['patch_pair_distance_error_m'])
    faces_unfolded=True
    if spec.get('shape_mode','symmetric')=='unfolded':
        # Native cloth can stretch in-plane. Expansion is not a fold. Reject
        # remaining contractions AND reversed/collapsed material faces instead
        # of accepting a three-point normal for the entire patch.
        faces=np.asarray(patches[0].get('triangles',[]),int)
        if (faces.ndim!=2 or faces.shape[1:]!=(3,) or not len(faces)
                or faces.min()<0 or faces.max()>=len(reference)
                or any(p.get('triangles')!=patches[0]['triangles'] for p in patches)):
            raise ValueError('Unfolded patch requires immutable native triangle connectivity')
        def normals(p):
            return np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]])
        baseline=normals(reference);areas=np.linalg.norm(baseline,axis=1)
        if not np.isfinite(areas).all() or not (areas>0).all():
            raise ValueError('Degenerate native reference material face')
        flipped=np.einsum('ij,ij->i',normals(current),baseline)<=0
        measured['patch_folded_material_fraction']=float(areas[flipped].sum()/areas.sum())
        measured['patch_folded_material_area_m2']=float(.5*areas[flipped].sum())
        measured['patch_native_triangle_count']=len(faces)
        # Default remains the exact historical rule. A declared resolution
        # allowance is in native material area, never fitted to model results.
        faces_unfolded=measured['patch_folded_material_area_m2']<=spec.get('max_folded_material_area_m2',0.)
        shape_error=measured['patch_pair_contraction_m']
    measured['patch_shape_mode']=spec.get('shape_mode','symmetric')
    passed=(faces_unfolded and measured['patch_motion_m']<=spec['max_motion_m'] and
        measured['patch_height_range_m']<=spec['max_height_range_m'] and
        abs(measured['patch_height_above_reference_m'])<=spec['max_height_above_reference_m'] and
        shape_error<=spec['max_pair_distance_error_m'])
    if 'min_normal_alignment' in spec:
        # Choose well-spread ORIGINAL material points once from the native
        # reference. Do not refit unsigned normals independently at each frame:
        # that would make a flipped-over patch indistinguishable from unfolded.
        a=0;b=int(np.argmax(np.linalg.norm(reference-reference[a],axis=1)))
        area=np.cross(reference[b]-reference[a],reference-reference[a])
        c=int(np.argmax(np.linalg.norm(area,axis=1)));normal=area[c]
        norm=float(np.linalg.norm(normal))
        if norm<1e-10:raise ValueError('Degenerate native material reference')
        current_normal=np.cross(current[b]-current[a],current[c]-current[a])
        magnitude=float(np.linalg.norm(current_normal))
        alignment=float(np.clip(current_normal@normal/(magnitude*norm),-1,1)) if magnitude>1e-10 else 0.
        measured['patch_normal_alignment']=alignment
        # A side fold turns the specified body panel over. The normal is
        # signed in the SAME fixed material coordinates; translating or
        # bunching an unturned panel must not count as the requested fold.
        direction=spec.get('normal_direction',1)
        measured['patch_requested_normal_direction']=direction
        passed=passed and alignment*direction>=spec['min_normal_alignment']
    if 'reference_landmark' in spec:
        key=spec['reference_landmark']
        baseline=np.asarray(patches[0]['reference_points'][key],float)
        landmark=np.asarray(history[-1]['garments'][spec['label']]['points'][key],float)
        if (baseline.shape!=(3,) or landmark.shape!=(3,) or not np.isfinite([baseline,landmark]).all()
                or any(p['reference_points'][key]!=patches[0]['reference_points'][key] for p in patches)):
            raise ValueError('Changed or malformed native patch reference landmark')
        error=float(np.linalg.norm((current.mean(0)-landmark)-(reference.mean(0)-baseline)))
        measured['patch_centroid_relative_error_m']=error
        passed=passed and error<=spec['max_centroid_relative_error_m']
    return bool(passed),measured


def validate_following(spec):
    if type(spec.get('require_stable', True)) is not bool:
        raise ValueError('Garment holding-window flag must be boolean')
    if not spec.get('require_stable', True) and spec.get('min_gripper_travel_m') != 0:
        raise ValueError('Current cloth holding cannot establish material travel')
    if spec.get('material_tracking','landmark') not in ('landmark','patch'):
        raise ValueError('Unknown cloth material tracking mode')
    if spec.get('material_tracking')=='patch':
        bounds=np.asarray(spec.get('grasp_local_bounds_m',[]),float)
        if bounds.shape!=(3,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
            raise ValueError('Explicit native EEF-frame grasp volume required')
    if (spec.get('side') not in ('left','right')
            or any(not isinstance(spec.get(k),str) or not spec[k] for k in ('label','anchor'))
            or type(spec.get('window_steps')) is not int or not 3<=spec['window_steps']<=128):
        raise ValueError('Explicit garment anchor, arm and observation window required')
    for key in ('radius_m','max_relative_motion_m','max_anchor_distance_m','max_gripper_open'):
        value=spec.get(key)
        if type(value) not in (int,float) or not np.isfinite(value) or value<=0:
            raise ValueError('Positive finite garment-following bound required: '+key)
    for key in ('min_gripper_travel_m','min_lift_m'):
        value=spec.get(key)
        if type(value) not in (int,float) or not np.isfinite(value) or value<0:
            raise ValueError('Nonnegative finite garment motion bound required: '+key)
    # Explicit null means the instruction imposes no maximum lift. Omission
    # is still an invalid contract; numeric frozen limits keep their meaning.
    if 'max_lift_m' not in spec:
        raise ValueError('Explicit maximum lift or null required')
    ceiling = spec['max_lift_m']
    if (ceiling is not None and (type(ceiling) not in (int,float)
            or not np.isfinite(ceiling) or ceiling <= spec['min_lift_m'])):
        raise ValueError('Invalid garment lift interval')
    if spec['max_gripper_open']>1:
        raise ValueError('Invalid garment lift/opening interval')


def following(spec,history, *, maintenance=False):
    """Measured material co-motion, not rigid-root/contact-force substitution.

    Positive motion/lift bounds reject a closed empty hand or stationary
    raised pile. Explicit zero motion is for retention after acquisition or
    the shared grip during transfer of an already held cuff. The optional
    current-frame transfer check preserves closed jaws and material geometry;
    the receiving hand's final hold still uses the full observation window.
    This is material evidence, not a cloth contact-force sensor.
    """
    required=spec['window_steps']+1 if spec.get('require_stable', True) else 1
    history=material_history(spec, (history or [])[-required:])
    # A newly bound observer cannot establish a past window. Maintenance of
    # an existing hold still checks every real sample available, including
    # current jaw occupancy, material drift, opening and lift. Acquisition and
    # task completion keep the declared full window; no frames are fabricated.
    count=(min(required,len(history)) if maintenance and spec['min_gripper_travel_m']==0
           else required)
    if not history or len(history)<count:
        return False,dict(history_frames=len(history),required_frames=required)
    if spec.get('material_tracking')=='patch':
        passed,measured=following_patch(spec,history[-count:])
        measured.update(history_frames=count,required_frames=required)
        return passed,measured
    rows=history[-count:]; label,anchor,side=spec['label'],spec['anchor'],spec['side']
    points=np.asarray([s['garments'][label]['points'][anchor] for s in rows],float)
    positions=np.asarray([s['arms'][side]['position'] for s in rows],float)
    apertures=np.asarray([s['arms'][side]['open'] for s in rows],float)
    references=[material_patch(spec, s)['reference_points'][anchor] for s in rows]
    if (points.shape!=(count,3) or positions.shape!=(count,3)
            or not np.isfinite(points).all() or not np.isfinite(positions).all()
            or not np.isfinite(apertures).all() or not np.isfinite(references).all()
            or any(r!=references[0] for r in references)):
        raise ValueError('Missing/nonfinite or changing material reference')
    relative=np.asarray([rotation(s['arms'][side]['quaternion']).T@(p-e)
                         for s,p,e in zip(rows,points,positions)])
    drift=float(np.linalg.norm(relative-relative[0],axis=1).max())
    travel=float(np.linalg.norm(positions-positions[0],axis=1).max())
    material_travel=float(np.linalg.norm(points-points[0],axis=1).max())
    lift=float(points[-1,2]-references[0][2])
    distance=float(np.linalg.norm(relative,axis=1).max())
    measured=dict(history_frames=count,required_frames=required,
        material_relative_motion_m=drift,gripper_travel_m=travel,
        material_travel_m=material_travel,
        material_signed_lift_m=lift,max_anchor_distance_m=distance,
        max_gripper_open=float(apertures.max()),
        evidence_scope='native_material_comotion_not_rigid_root_or_contact_force')
    return bool(drift<=spec['max_relative_motion_m'] and travel>=spec['min_gripper_travel_m']
        and material_travel>=spec['min_gripper_travel_m']
        and lift>=spec['min_lift_m'] and (spec['max_lift_m'] is None or lift<=spec['max_lift_m'])
        and distance<=spec['max_anchor_distance_m']
        and apertures.max()<=spec['max_gripper_open']),measured


def following_patch(spec,rows):
    """Require the SAME native material triangle to follow inside the jaws.

    A semantic landmark can average many free vertices of a deforming hem;
    that centroid is not a rigid grasp frame. Select retained native IDs over
    the whole observation window, never the nearest new vertices each frame.
    """
    label,anchor,side=spec['label'],spec['anchor'],spec['side']
    patches=[material_patch(spec, s) for s in rows]
    reference=np.asarray(patches[0]['reference_vertices'],float)
    points=np.asarray([p['vertices'] for p in patches],float)
    faces=np.asarray(patches[0]['triangles'],int)
    if (reference.ndim!=2 or reference.shape[1:]!=(3,) or len(reference)<3
            or points.shape!=(len(rows),*reference.shape) or not np.isfinite(points).all()
            or not np.isfinite(reference).all() or faces.ndim!=2 or faces.shape[1:]!=(3,)
            or not len(faces) or faces.min()<0 or faces.max()>=len(reference)
            or any(p['native_vertex_ids']!=patches[0]['native_vertex_ids']
                   or p['reference_vertices']!=patches[0]['reference_vertices']
                   or p['triangles']!=patches[0]['triangles'] for p in patches)):
        raise ValueError('Missing or changing fixed material-patch history')
    positions=np.asarray([s['arms'][side]['position'] for s in rows],float)
    rotations=np.asarray([rotation(s['arms'][side]['quaternion']) for s in rows])
    openings=np.asarray([s['arms'][side]['open'] for s in rows],float)
    if positions.shape!=(len(rows),3) or not np.isfinite(positions).all() or not np.isfinite(openings).all():
        raise ValueError('Missing/nonfinite measured gripper history')
    relative=np.einsum('tji,tnj->tni',rotations,points-positions[:,None,:])
    # An installed gripper's Link7/base_link is not X5's link6. Resolve
    # material occupancy in its real pad frame; retain the same material IDs,
    # movement, lift, aperture and temporal requirements.
    from .synthetic_geometry import installed_garment_coordinates
    relative,jaw_bounds=installed_garment_coordinates(relative,rows,side,spec['grasp_local_bounds_m'])
    drift=np.linalg.norm(relative-relative[0],axis=-1).max(0)
    travel=np.linalg.norm(points-points[0],axis=-1).max(0)
    lift=points[-1,:,2]-reference[:,2]
    in_jaws=((relative>=jaw_bounds[:,None,:,0])&(relative<=jaw_bounds[:,None,:,1])).all(axis=(0,2))
    retained=(in_jaws & (drift<=spec['max_relative_motion_m'])
        & (travel>=spec['min_gripper_travel_m']) & (lift>=spec['min_lift_m'])
        & (np.linalg.norm(relative,axis=-1).max(0)<=spec['max_anchor_distance_m']))
    if spec['max_lift_m'] is not None:
        retained &= lift<=spec['max_lift_m']
    from .synthetic_geometry import installed_material_triangles
    triangles=installed_material_triangles(spec,rows,relative,jaw_bounds,faces,drift,travel,lift)
    tool_travel=float(np.linalg.norm(positions-positions[0],axis=1).max())
    measured=dict(retained_material_vertices=int(retained.sum()),retained_material_triangles=triangles,
        retained_native_vertex_ids=np.asarray(patches[0]['native_vertex_ids'])[retained].tolist(),
        material_relative_motion_m=float(drift[retained].max()) if retained.any() else None,
        material_signed_lift_m=float(lift[retained].min()) if retained.any() else None,
        gripper_travel_m=tool_travel,max_gripper_open=float(openings.max()),
        evidence_scope='same_material_triangle_comotion_inside_native_jaws_not_rigid_landmark_centroid')
    return bool(triangles>=1 and tool_travel>=spec['min_gripper_travel_m']
                and openings.max()<=spec['max_gripper_open']),measured


def validate_released(spec):
    if 'side' in spec and spec['side'] not in ('left', 'right'):
        raise ValueError('Garment release side must be left or right')
    bounds = np.asarray(spec.get('grasp_local_bounds_m', []), float)
    threshold = spec.get('open_threshold')
    if (not isinstance(spec.get('label'), str) or not spec['label']
            or bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or type(threshold) not in (int, float) or not 0 < threshold <= 1):
        raise ValueError('Explicit garment, native jaw region and opening threshold required')
    if 'anchor' in spec or 'radius_m' in spec:
        radius = spec.get('radius_m')
        if (not isinstance(spec.get('anchor'), str) or not spec['anchor']
                or type(radius) not in (int, float) or not np.isfinite(radius) or radius <= 0):
            raise ValueError('A local release needs an explicit fixed material patch')


def triangles_in_box(vertices, triangles, bounds):
    """Count cloth faces intersecting a jaw region, including crossing edges.

    A vertex-only query can miss a face passing through the jaws. Use the
    triangle/box separating axes on the native mesh, without contact forces
    (rigid-body contact probes do not measure this particle cloth).
    """
    faces = np.asarray(vertices, float)[triangles]
    bounds = np.asarray(bounds, float)
    nearby = ((faces.max(1) >= bounds[:, 0]) & (faces.min(1) <= bounds[:, 1])).all(1)
    faces = faces[nearby] - bounds.mean(1)
    if not len(faces):
        return 0
    half = (bounds[:, 1] - bounds[:, 0]) / 2
    edges = np.roll(faces, -1, axis=1) - faces
    normal = np.cross(edges[:, 0], edges[:, 1])[:, None, :]
    edge_axes = np.cross(edges[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate([normal, edge_axes], axis=1)
    projections = np.einsum('nvi,nai->nav', faces, axes)
    radius = np.abs(axes) @ half
    separated = ((projections.min(2) > radius) | (projections.max(2) < -radius)).any(1)
    return int((~separated).sum())


def released(spec, state):
    """Release does not require a remote, empty gripper to be open.

    Opening a hand OR clearing its grasp region of the actual cloth suffices
    for that hand. This is geometric release evidence, not a force sensor or
    a claim that every near-cloth closed hand is necessarily holding fabric.
    An explicit side selects one hand; omitting it retains both-hand release.
    """
    sides = (spec['side'],) if 'side' in spec else ('left', 'right')
    if 'anchor' in spec:
        patch = material_patch(spec, state)
        vertices = np.asarray(patch['vertices'], float)
        faces = np.asarray(patch['triangles'], int)
        if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
                or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1:] != (3,)
                or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError('Missing finite native release-patch triangles')
        counts = {}
        for side in sides:
            arm = state['arms'][side]
            local = (vertices-np.asarray(arm['position'])) @ rotation(arm['quaternion'])
            # Match the real pad frame used for material retention.
            from .synthetic_geometry import installed_garment_coordinates
            local, bounds = installed_garment_coordinates(
                local[None], [state], side, spec['grasp_local_bounds_m'])
            counts[side] = triangles_in_box(local[0], faces, bounds[0])
        observed = dict(triangle_counts=counts, grasp_local_bounds_m=spec['grasp_local_bounds_m'],
                        evidence_scope='fixed_native_material_patch_triangle_jaw_intersection')
    else:
        observed = state['garments'][spec['label']].get('jaw_regions')
    if (not observed or observed.get('grasp_local_bounds_m') != spec['grasp_local_bounds_m']
            or observed.get('evidence_scope') != ('fixed_native_material_patch_triangle_jaw_intersection'
                if 'anchor' in spec else 'whole_native_cloth_triangle_jaw_intersection')):
        raise ValueError('Missing or mismatched native cloth jaw observation')
    passed = True
    measured = {}
    for side in sides:
        count = observed['triangle_counts'][side]
        opening = state['arms'][side]['open']
        if type(count) is not int or count < 0 or not np.isfinite(opening):
            raise ValueError('Invalid cloth/jaw observation')
        clear = opening >= spec['open_threshold'] or count == 0
        measured[side] = dict(open=opening, material_triangles_in_jaws=count, released=bool(clear))
        passed = passed and clear
    return bool(passed), dict(hands=measured, evidence_scope=observed['evidence_scope'])


class GarmentLandmarks:
    def __init__(self,layout,origin,requested, *, previous=None, env_idx=0):
        self.origin=plain(origin).reshape(-1)
        if self.origin.shape!=(3,) or not np.isfinite(self.origin).all():
            raise ValueError('Invalid native environment origin')
        # Same-world play adds observations without resetting the cloth.
        # Keep its original material reference, not the currently folded mesh.
        self.material_references = (dict(getattr(previous,'material_references',{}))
            if previous is not None and np.array_equal(previous.origin,self.origin) else {})
        points=defaultdict(set);needs_qpos=defaultdict(set);patches=defaultdict(dict)
        self.release_specs = {}
        self.release_triangles = {}
        for request in requested:
            label,tags,line=request[:3]
            points[label].update(tags)
            if line:needs_qpos[label].update(tags)
            if len(request) == 5:
                spec = request[4]
                validate_released(spec)
                # Different goals may use the same measured jaw region with
                # different opening thresholds. Thresholds belong to released(),
                # not to this shared geometry observer.
                if (label in self.release_specs and
                        self.release_specs[label]['grasp_local_bounds_m'] != spec['grasp_local_bounds_m']):
                    raise ValueError('One consistent whole-cloth release observation per garment required')
                self.release_specs[label] = spec
            if len(request)==4:
                if len(tags)!=1:
                    raise ValueError('One anchor per material patch request required')
                # Table support and grip retention can legitimately observe
                # different neighbourhoods around the same native landmark.
                patches[label].setdefault(tags[0], set()).add(request[3])
        self.bindings=[]
        self.patches={}
        for label,tags in sorted(points.items()):
            name=layout.get_instance_name(label=label,env_idx=env_idx)
            if name is None or layout.instance_type_by_env[env_idx].get(name)!='garment':
                raise ValueError('Expected a native deformable garment: '+label)
            functional=layout.get_instance_metadata(inst_name=name,env_idx=env_idx)['passive']['functional']
            bound={}
            for tag in sorted(tags):
                item=functional.get(tag,{})
                ids=item.get('id',[])
                if (not ids or any(type(i) is not int or i<0 for i in ids) or
                        tag in needs_qpos[label] and not item.get('qpos')):
                    raise ValueError('Missing native garment landmark metadata: '+str((label,tag)))
                bound[tag]=ids
            obj=layout.get_scene_object(inst_name=name,env_idx=env_idx)
            saved=self.material_references.get(label)
            if saved is not None and saved[0] is obj:
                _,reference,triangles=saved
            else:
                world,*_=obj.sample_mesh_vertices();reference=plain(world)-self.origin
                triangles=None
                self.material_references[label]=(obj,reference,triangles)
            if triangles is None and (patches[label] or label in self.release_specs):
                triangles=mesh_triangles(obj)
                self.material_references[label]=(obj,reference,triangles)
            if label in self.release_specs:
                self.release_triangles[label] = triangles
            if patches[label]:
                self.patches[label]={}
                requested_patches = [(anchor, radius, len(radii))
                    for anchor, radii in sorted(patches[label].items()) for radius in sorted(radii)]
                for anchor,radius,radius_count in requested_patches:
                    ids=patch_vertices(reference,triangles,bound[anchor],radius)
                    local={vertex:index for index,vertex in enumerate(ids)}
                    faces=[[local[int(v)] for v in face] for face in triangles
                           if all(int(v) in local for v in face)]
                    key = anchor if radius_count == 1 else patch_key(anchor, radius)
                    self.patches[label][key]=dict(native_vertex_ids=ids,
                        triangles=faces,
                        reference_vertices=reference[ids].tolist(),radius_m=radius,
                        reference_points={tag:reference[indices].mean(0).tolist() for tag,indices in bound.items()})
            self.bindings.append((label,obj,bound))

    def read(self, arms=None):
        result={}
        for label,obj,bound in self.bindings:
            world,_,_,quaternion=obj.sample_mesh_vertices()
            points=plain(world);q=plain(quaternion).reshape(-1)
            if (points.ndim!=2 or points.shape[1:]!=(3,) or not len(points) or
                    not np.isfinite(points).all() or q.shape!=(4,) or not np.isfinite(q).all() or
                    np.linalg.norm(q)<1e-8 or any(max(ids)>=len(points) for ids in bound.values())):
                raise ValueError('Missing/nonfinite native garment vertices or orientation: '+label)
            # Native predicates use transformed world vertices MINUS env_origin.
            centres={tag:np.mean(points[ids]-self.origin,axis=0).tolist() for tag,ids in bound.items()}
            result[label]=dict(frame='env',points=centres,quaternion=q.tolist(),vertex_count=len(points))
            if label in self.release_specs:
                if arms is None:
                    raise ValueError('Whole-cloth release observation needs measured robot poses')
                spec = self.release_specs[label]
                counts = {}
                for side in ('left', 'right'):
                    arm = arms[side]
                    local = (points-self.origin-np.asarray(arm['position'])) @ rotation(arm['quaternion'])
                    from .synthetic_geometry import installed_garment_coordinates
                    local, bounds = installed_garment_coordinates(
                        local[None], [dict(arms=arms)], side, spec['grasp_local_bounds_m'])
                    counts[side] = triangles_in_box(local[0], self.release_triangles[label], bounds[0])
                # Store two counts, not the full cloth mesh in every frame.
                result[label]['jaw_regions'] = dict(triangle_counts=counts,
                    grasp_local_bounds_m=spec['grasp_local_bounds_m'],
                    evidence_scope='whole_native_cloth_triangle_jaw_intersection')
            if label in self.patches:
                result[label]['patches']={anchor:dict(patch,
                    vertices=(points[patch['native_vertex_ids']]-self.origin).tolist())
                    for anchor,patch in self.patches[label].items()}
        return result


def scalars(spec,state):
    if spec.get('kind')!='native' or spec.get('name') not in PREDICATES:return {}
    if 'garments' not in state:return {}  # Legacy missing data is not zero.
    a=spec['args'];g=state['garments'][a['label']];points=g['points']
    if spec['name']==ANGLE:
        from utils.transformer import cal_two_axis_angle
        vectors=[np.asarray(points[line[1]])-points[line[0]] for line in (a['line_A'],a['line_B'])]
        for v in vectors:v[2]=0.
        angle=float(cal_two_axis_angle(*vectors))
        if not np.isfinite(angle):raise ValueError('Nonfinite garment line angle')
        return dict(garment_line_angle_deg=angle,garment_angle_margin_deg=float(a['angle_threshold'])-angle)
    axis=AXES[spec['name']];unit=rotation(g['quaternion'])[:, 'xyz'.index(axis)]
    unit=unit/(np.linalg.norm(unit)+1e-8)  # Match native strict-boundary projection.
    delta=np.asarray(points[a['point_A']])-points[a['point_B']]
    value=float(delta@unit);low,high=float(a[axis+'_lower']),float(a[axis+'_upper'])
    return dict(garment_axis_delta_m=value,garment_lower_m=low,garment_upper_m=high,
        garment_range_margin_m=min(value-low,high-value),
        garment_range_violation_m=max(low-value,value-high,0.),
        garment_landmark_distance_m=float(np.linalg.norm(delta)))
