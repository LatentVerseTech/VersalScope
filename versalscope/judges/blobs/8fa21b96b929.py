"""Opt-in private evidence for tool motion and actual tabletop placement.

No controls, pose writes, solver changes, or policy-visible observations.
Contact-associated motion is an operational tool-use check, not proof that no
other force contributed. Missing native measurements never become a zero score.
"""
from copy import deepcopy
import numpy as np

TABLE_LABEL = '__native_table__'


def conditions(value, kind):
    if isinstance(value, dict):
        if value.get('kind') == kind:
            yield value
        for child in value.values():
            yield from conditions(child, kind)
    elif isinstance(value, list):
        for child in value:
            yield from conditions(child, kind)


def pair_specs(card):
    """One native pair-force observer shared by tool use and placements."""
    tools = list(conditions(card, 'tool_contact_motion'))
    yield from tools
    seen = {(s['tool'], s['label']) for s in tools}
    for spec in conditions(card, 'object_supported_by'):
        pair = (spec['reference'], spec['label'])
        if pair not in seen:
            seen.add(pair)
            yield dict(tool=pair[0], label=pair[1], contact_force_n=spec['min_upward_force_n'])


def validate_supported(spec):
    if any(not isinstance(spec.get(k), str) or not spec[k] for k in ('label', 'reference')):
        raise ValueError('Supported placement needs a named rigid target and support')
    if spec['label'] == spec['reference']:
        raise ValueError('A body cannot support itself')
    if (type(spec.get('window_steps')) is not int or
            not (spec['window_steps'] == 0 or 3 <= spec['window_steps'] <= 128)):
        raise ValueError('Support needs explicit current-frame 0 or a 3..128-step placement window')
    force = spec.get('min_upward_force_n')
    if type(force) not in (int, float) or not np.isfinite(force) or force <= 0:
        raise ValueError('Positive native support-force threshold required')


def supported_by(spec, history):
    """Measured upward force from this support, not distance to its centre.

    The placement goal separately requires rest and release. A short window
    tolerates intermittent solver contacts, but not a historical touch before
    lift-off. Missing pair observations cannot be interpreted as support.
    """
    validate_supported(spec)
    count = spec['window_steps']+1
    if history is None or len(history) < count:
        return False, dict(required_frames=count, available_frames=len(history or []))
    key = spec['reference']+'>'+spec['label']
    current = history[-1].get('tool_contacts', {})
    if current.get('version') != 2 or key not in current.get('pairs', {}):
        raise ValueError('Missing current native support observation; not a model failure: '+key)
    if current['pairs'][key].get('filter_reporting_enabled') is False:
        raise ValueError('Native support reporter disabled; not a model failure: '+key)
    forces = []
    for state in history[-count:]:
        observed = state.get('tool_contacts', {})
        if observed.get('version') != 2 or key not in observed.get('pairs', {}):
            return False, dict(reason='missing_native_support_contact', pair=key)
        forces.append(observed['pairs'][key]['last_force_n'])
    forces = np.asarray(forces, float)
    if forces.shape != (count, 3) or not np.isfinite(forces).all():
        raise ValueError('Invalid native support force')
    upward = forces[:, 2]
    fraction = float(np.mean(upward >= spec['min_upward_force_n']))
    return fraction >= .5, dict(upward_contact_fraction=fraction,
        mean_upward_force_n=float(upward.mean()),
        evidence_scope=('current_control_observation_native_upward_support_force'
                        if spec['window_steps'] == 0 else
                        'native_normal_force_on_target_from_named_support'))


def validate_pair(spec):
    if any(not isinstance(spec.get(k), str) or not spec[k] for k in ('label', 'tool')):
        raise ValueError('Explicit rigid target and tool required')
    if spec['label'] == spec['tool']:
        raise ValueError('Tool and target must differ')
    if 'tool_functional_tag' in spec and (
            not isinstance(spec['tool_functional_tag'], str) or not spec['tool_functional_tag']):
        raise ValueError('A selected articulated contact link needs its native functional tag')
    for key in ('contact_force_n',):
        v = spec.get(key)
        if type(v) not in (int, float) or not np.isfinite(v) or v <= 0:
            raise ValueError('Positive finite tool-motion threshold required: '+key)


def validate_contact(spec):
    validate_pair(spec)
    if type(spec.get('require_tool_held',False)) is not bool:
        raise ValueError('Tool-holding requirement must be boolean')
    for key in ('min_contact_motion_m', 'min_target_displacement_m'):
        value = spec.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError('Positive finite tool-motion threshold required: '+key)


def contact_motion(spec, state, initial, history=None):
    validate_contact(spec)
    if spec.get('require_tool_held'):
        from .temporal import contact_forces
        # Cumulative native counters also include contacts BEFORE the tool
        # was acquired. Count only intervals whose endpoints both show the
        # tool held by a gripper. This is sampled grip evidence, not an
        # assertion of exclusive causality at every physics substep.
        rows=history or []
        if len(rows)<2:
            return False,dict(reason='insufficient_held_tool_history')
        def held(row):
            return any(np.min(contact_forces(row,side,spec['tool']))>=.1
                       for side in ('left','right'))
        contacts=[held(row) for row in rows]
        plain=dict(spec,require_tool_held=False)
        totals=dict(contact_samples=0,contact_motion_m=0.,motion_contact_impulse_ns=0.)
        intervals=0
        for i,(before,after) in enumerate(zip(rows,rows[1:])):
            if not (contacts[i] and contacts[i+1]):continue
            _,evidence=contact_motion(plain,after,before)
            if 'reason' in evidence:return False,evidence
            for key in totals:totals[key]+=evidence[key]
            intervals+=1
        displacement=float(np.linalg.norm(np.asarray(state['objects'][spec['label']]['position'])
                                           -initial['objects'][spec['label']]['position']))
        return bool(totals['contact_samples']>0 and
                    totals['contact_motion_m']>=spec['min_contact_motion_m'] and
                    displacement>=spec['min_target_displacement_m']),dict(**totals,
            target_displacement_m=displacement,held_intervals=intervals,
            evidence_scope='native_contact_motion_during_sampled_held_tool_intervals_not_exclusive_causality')
    key = spec['tool']+'>'+spec['label']
    snapshots = [s.get('tool_contacts', {}) for s in (initial, state)]
    if any(s.get('version') != 2 or s.get('sample') != 'physics_substeps' for s in snapshots):
        return False, dict(reason='missing_substep_contact_observations', pair=key)
    counters = []
    for snapshot in snapshots:
        pair = snapshot.get('pairs', {}).get(key, {})
        counter = next((s for s in pair.get('thresholded_motion', [pair])
                        if s.get('contact_force_n') == spec['contact_force_n']), None)
        if counter is None:
            return False, dict(reason='contact_threshold_not_observed_at_handoff', pair=key)
        counters.append(counter)
    before, after = counters
    delta = {k:after[k]-before[k] for k in ('contact_samples', 'contact_motion_m', 'motion_contact_impulse_ns')}
    if any(not np.isfinite(v) or v < 0 for v in delta.values()):
        raise ValueError('Nonfinite or decreasing native contact evidence')
    displacement = float(np.linalg.norm(np.asarray(state['objects'][spec['label']]['position'])
                                        -initial['objects'][spec['label']]['position']))
    measured = dict(**delta, target_displacement_m=displacement,
        evidence_scope='post_handoff_motion_during_actual_tool_contact_not_exclusive_causal_proof')
    return bool(delta['contact_samples'] > 0
                and delta['contact_motion_m'] >= spec['min_contact_motion_m']
                and displacement >= spec['min_target_displacement_m']), measured


def validate_surface(spec):
    if type(spec.get('require_stable', True)) is not bool:
        raise ValueError('Garment stability flag must be boolean')
    if (any(not isinstance(spec.get(k), str) or not spec[k] for k in ('label', 'anchor'))
            or type(spec.get('window_steps')) is not int or not 3 <= spec['window_steps'] <= 128):
        raise ValueError('Explicit material patch and stable observation window required')
    for key in ('radius_m', 'max_above_surface_m', 'max_below_surface_m'):
        v = spec.get(key)
        if type(v) not in (int, float) or not np.isfinite(v) or v <= 0:
            raise ValueError('Positive finite surface threshold required: '+key)
    if 'flat_reference_allowance_m' in spec:
        value=spec['flat_reference_allowance_m']
        if type(value) not in (int,float) or not np.isfinite(value) or not 0 < value <= .01:
            raise ValueError('Explicit, bounded flat-material allowance required')


def garment_on_table(spec, history):
    validate_surface(spec)
    count = spec['window_steps']+1 if spec.get('require_stable', True) else 1
    from .garment_measurements import material_history
    history = material_history(spec, (history or [])[-count:])
    if history is None or len(history) < count:
        return False, dict(required_frames=count, available_frames=len(history or []))
    rows = history[-count:]
    surface = rows[0]['native_table_surface']
    if any(s['native_table_surface'] != surface for s in rows):
        raise ValueError('Table surface changed during placement')
    polygon = np.asarray(surface['polygon_xy'], float)
    height = surface['height_m']
    patches = [s['garments'][spec['label']]['patches'][spec['anchor']] for s in rows]
    points = np.asarray([p['vertices'] for p in patches], float)
    if (polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3
            or points.ndim != 3 or points.shape[0] != count or points.shape[2] != 3
            or not points.shape[1] or not np.isfinite(points).all()
            or not np.isfinite(polygon).all() or not np.isfinite(height)
            or any(p['native_vertex_ids'] != patches[0]['native_vertex_ids']
                   or p['radius_m'] != spec['radius_m'] for p in patches)):
        raise ValueError('Missing/changed native surface or material geometry')
    from shapely.geometry import Polygon, MultiPoint
    # Native convex top polygon, not its axis-aligned bounding rectangle.
    table = Polygon(polygon)
    if not table.is_valid or table.area <= 0:
        raise ValueError('Invalid table support polygon')
    inside = table.covers(MultiPoint(points[:,:,:2].reshape(-1,2)))
    below = float(height-points[:,:,2].min())
    above = float(points[:,:,2].max()-height)
    limit=spec['max_above_surface_m']
    reference_above=None
    if 'flat_reference_allowance_m' in spec:
        reference=np.asarray(patches[0]['reference_vertices'],float)
        if (reference.shape != points.shape[1:] or not np.isfinite(reference).all()
                or any(p['reference_vertices'] != patches[0]['reference_vertices'] for p in patches)):
            raise ValueError('Missing or changed native flat-material reference')
        reference_above=float(reference[:,2].max()-height)
        # A reference already suspended above the table cannot calibrate a
        # placement judge. No policy frame is used to fit this envelope.
        if reference[:,2].min()<height-spec['max_below_surface_m'] or not 0 < reference_above <= .03:
            raise ValueError('Native material reference is not a flat tabletop start')
        limit=min(limit,reference_above+spec['flat_reference_allowance_m'])
    measured = dict(material_above_table_m=above, material_below_table_m=below,
        material_within_table=float(inside), table_height_m=height,
        permitted_above_table_m=limit, native_flat_reference_above_table_m=reference_above,
        evidence_scope='actual_native_table_and_fixed_material_patch_not_inferred_chest_height')
    return bool(inside and above <= limit
                and below <= spec['max_below_surface_m']), measured


def validate_support(spec):
    if any(not isinstance(spec.get(k), str) or not spec[k]
           for k in ('label', 'reference_label', 'support_tag')):
        raise ValueError('Explicit native support identity required')
    if spec['label'] == spec['reference_label']:
        raise ValueError('An object cannot support itself')
    value = spec.get('tolerance_m')
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError('Positive finite support tolerance required')
    if spec.get('surface_source', 'authored_tag') not in ('authored_tag', 'collision_mesh_under_named_tag_v1'):
        raise ValueError('Unknown native support surface source')


def surface_hit(triangles, center, normal):
    """Intersect the named support's normal with authored collision triangles.

    Tags identify the tray region, not necessarily its physical floor height.
    No tolerance fitting or replacement collision geometry is involved.
    """
    triangles=np.asarray(triangles,float);center=np.asarray(center,float);normal=np.asarray(normal,float)
    if (triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not len(triangles)
            or not np.isfinite(triangles).all() or center.shape!=(3,) or normal.shape!=(3,)
            or not np.isfinite(center).all() or not np.isfinite(normal).all()
            or abs(np.linalg.norm(normal)-1)>1e-5):
        raise ValueError('Invalid collision surface ray')
    origin=center+.05*normal;direction=-normal
    a=triangles[:,0];e1=triangles[:,1]-a;e2=triangles[:,2]-a
    h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h)
    valid=np.abs(det)>1e-12;inv=np.divide(1.,det,out=np.zeros_like(det),where=valid)
    s=origin-a;u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1)
    v=inv*(q@direction);t=inv*np.einsum('ij,ij->i',e2,q)
    face=np.cross(e1,e2);norm=np.linalg.norm(face,axis=1)
    alignment=np.divide(np.abs(face@normal),norm,out=np.zeros_like(norm),where=norm>0)
    valid &= (u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>=0)&(t<=.10)&(alignment>=.95)
    if not valid.any():raise ValueError('No physical collision floor under the named support')
    return origin+float(t[valid].min())*direction


def collision_triangles(body):
    """Authored collision faces in the metric, unrotated rigid-body frame."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    cache=UsdGeom.XformCache();transform=Gf.Transform(cache.GetLocalToWorldTransform(body))
    rigid=Gf.Matrix4d(1);rigid.SetRotate(transform.GetRotation());rigid.SetTranslateOnly(transform.GetTranslation())
    inverse=rigid.GetInverse();result=[]
    for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
        if prim!=body and prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Nested support body')
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        if not prim.IsA(UsdGeom.Mesh):raise ValueError('Explicit support collision mesh required')
        approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation not in (None,'none','convexDecomposition'):
            raise ValueError('A convex-hull proxy cannot certify a hollow tray floor')
        mesh=UsdGeom.Mesh(prim);matrix=cache.GetLocalToWorldTransform(prim)*inverse
        points=np.array([matrix.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()])
        indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());offset=0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face=indices[offset:offset+count];offset+=count
            if count<3:raise ValueError('Invalid collision face')
            result.extend(points[[face[0],face[i],face[i+1]]] for i in range(1,count-1))
        if offset!=len(indices):raise ValueError('Malformed collision topology')
    return np.asarray(result,float)


def native_supports(layout, specs):
    result = {}
    for spec in specs:
        validate_support(spec)
        label, tag = spec['reference_label'], spec['support_tag']
        key = label+'>'+tag
        if key in result:
            continue
        name = layout.get_instance_name(label=label, env_idx=0)
        frames, radii = layout.get_support_points(tag=tag, type='passive',
            config=layout.get_instance_metadata(inst_name=name, env_idx=0),
            ret='matrix', obj_name=name, env_idx=0)
        if len(frames) != 1 or len(radii) != 1:
            raise ValueError(f'Native support {key!r} resolves to {len(frames)} frames and '
                             f'{len(radii)} radii; name one existing support surface')
        matrix = np.asarray(frames[0], float)
        if matrix.shape != (4,4) or not np.isfinite(matrix).all():
            raise ValueError('Invalid native support transform')
        center, normal=matrix[:3,3],matrix[:3,2]
        item=dict(center=center.tolist(),normal=normal.tolist(),source='authored_tag')
        if spec.get('surface_source')=='collision_mesh_under_named_tag_v1':
            from .temporal import rotation
            obj=layout.get_scene_object(0,name)
            pose,quaternion,_=obj._get_object_transform()
            pose=np.asarray(pose.detach().cpu().numpy() if hasattr(pose,'detach') else pose,float)
            quaternion=np.asarray(quaternion.detach().cpu().numpy() if hasattr(quaternion,'detach') else quaternion,float)
            rot=rotation(quaternion)
            cache=getattr(obj,'_capability_support_floor_cache',{})
            if tag not in cache:
                body=obj.stage.GetPrimAtPath(obj._rigid_prim_view.prim_paths[0])
                local=surface_hit(collision_triangles(body),(center-pose)@rot,normal@rot)
                cache[tag]=local;obj._capability_support_floor_cache=cache
            physical=cache[tag]@rot.T+pose
            item.update(center=physical.tolist(),authored_tag_center=center.tolist(),
                source='collision_mesh_under_named_tag_v1')
        result[key]=item
    return result


def object_on_support(spec, state):
    validate_support(spec)
    from .temporal import rotation
    pose = state['objects'][spec['label']]
    vertices = np.asarray(state['native_rigid_support_vertices'][spec['label']], float)
    surface = state['native_support_surfaces'][spec['reference_label']+'>'+spec['support_tag']]
    if spec.get('surface_source','authored_tag') != surface.get('source','authored_tag'):
        raise ValueError('Recorded support source differs from frozen judge')
    center, normal = np.asarray(surface['center'], float), np.asarray(surface['normal'], float)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
            or center.shape != (3,) or normal.shape != (3,)
            or not np.isfinite(vertices).all() or not np.isfinite(center).all()
            or not np.isfinite(normal).all() or abs(np.linalg.norm(normal)-1.)>1e-5):
        raise ValueError('Missing/nonfinite native support geometry')
    world = vertices @ rotation(pose['quaternion']).T + np.asarray(pose['position'])
    from .rigid_measurements import support_projection
    gap = float(support_projection(state, spec['label'], [normal])[0][0]-center@normal)
    return abs(gap) <= spec['tolerance_m'], dict(support_gap_m=gap,
        surface_source=surface.get('source','authored_tag'),
        evidence_scope='native_collision_bottom_to_declared_support_surface_not_contact_force')


def table_surface(env):
    """Read the existing native static table's authored top in env metres."""
    from pxr import Usd, UsdGeom, Gf
    from scipy.spatial import ConvexHull
    table = env.scene_manager._tables[0]
    if not table.is_static:
        raise ValueError('The declared tabletop task requires a static native table')
    root = table.stage.GetPrimAtPath(table._prim_path)
    cache = UsdGeom.XformCache()
    origin = env.scene_manager.env_origins[0]
    origin = np.asarray(origin.detach().cpu().numpy() if hasattr(origin,'detach') else origin, float)
    all_points = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        # Do not silently flatten a tilted support plane into a horizontal one.
        up = np.asarray(matrix.TransformDir(Gf.Vec3d(0,0,1)), float)
        if np.linalg.norm(up) <= 0 or abs(up[2])/np.linalg.norm(up) < 1-1e-6:
            raise ValueError('Tilted table needs its own explicit surface contract')
        all_points.extend(matrix.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
    points = np.asarray(all_points, float)-origin
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all() or len(points)<4:
        raise ValueError('Missing native table mesh')
    height = float(points[:,2].max())
    top = np.unique(points[np.abs(points[:,2]-height)<1e-6,:2], axis=0)
    if len(top)<3:
        raise ValueError('Missing planar table top')
    return dict(height_m=height, polygon_xy=top[ConvexHull(top).vertices].tolist(),
                bounds_min_m=points.min(axis=0).tolist(), bounds_max_m=points.max(axis=0).tolist(),
                source='native_static_table_mesh', frame='env')


def contact_entity(layout, label, *, table=None, allow_empty_geometry=False):
    """Resolve existing physics identities, without creating/enabling colliders.

    Dynamic objects bind their native body; static geometry binds its enabled
    collision shapes; articulated supports bind their actual links. A visual
    Xform is never used as a substitute for a PhysX body or shape. An optional
    extra observer may explicitly request empty static geometry; real force
    predicates retain the default strict binding and cannot acquire fake zeros.
    """
    from pxr import Usd, UsdPhysics, PhysxSchema
    import omni.usd
    if label == TABLE_LABEL:
        if table is None or not table.is_static:
            raise ValueError('Native table contact observation requires a static table')
        obj, kind = table, 'geometry'
    else:
        name = layout.get_instance_name(env_idx=0, label=label)
        kind = layout.instance_type_by_env[0].get(name)
        obj = layout.get_scene_object(0, name)
    if kind not in ('rigid', 'geometry', 'articulation', 'dynamic'):
        raise ValueError('No rigid contact binding for '+label+': '+str(kind))
    if kind == 'rigid':
        view = obj._rigid_prim_view
        if view.count != 1 or len(view.prim_paths) != 1:
            raise ValueError('Ambiguous native rigid body: '+label)
        paths = [str(view.prim_paths[0])]
    else:
        stage = omni.usd.get_context().get_stage()
        # SingleArticulation.prim_path may resolve to the articulation's fixed
        # root JOINT (e.g. random toaster), which has no collider descendants.
        # ArticulationObject preserves the native asset root separately.
        root_path = (table._prim_path if label == TABLE_LABEL else
                     obj.usd_prim_path if kind in ('articulation', 'dynamic') else obj.prim_path)
        root = stage.GetPrimAtPath(root_path)
        paths = set()
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not (prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                continue
            # Multiple shapes owned by one link belong to ONE filter, avoiding
            # counting the same body's force multiple times. Disabled rigid
            # schemas on Geometry roots do not make them dynamic bodies.
            owner, parent = prim, prim
            while parent and parent.GetPath().HasPrefix(root.GetPath()):
                if (parent.HasAPI(UsdPhysics.RigidBodyAPI)
                        and UsdPhysics.RigidBodyAPI(parent).GetRigidBodyEnabledAttr().Get()):
                    owner = parent
                    break
                parent = parent.GetParent()
            paths.add(str(owner.GetPath()))
        paths = sorted(paths)
        if not paths and not (kind == 'geometry' and allow_empty_geometry):
            raise ValueError('No enabled native contact geometry for '+label)
    stage = omni.usd.get_context().get_stage()
    reports = [path for path in paths if stage.GetPrimAtPath(path).HasAPI(PhysxSchema.PhysxContactReportAPI)]
    return dict(object=obj, kind=kind, paths=paths, report_paths=reports)


def contact_bindings(env, specs):
    """Resolve a batch before committing its authored library; no sensor writes."""
    layout = env.scene_manager.layout_manager
    entities, result = {}, []
    for spec in specs:
        validate_pair(spec)
        for label in (spec['label'], spec['tool']):
            if label not in entities:
                entities[label] = contact_entity(layout, label, table=env.scene_manager._tables[0])
        target, tool = entities[spec['label']], entities[spec['tool']]
        if spec.get('tool_functional_tag') is not None:
            # A press must touch the moving button, not merely its base. Use
            # the same native functional link as the joint/pose metadata;
            # selecting its existing contact filter changes no physics.
            if tool['kind'] != 'articulation':
                raise ValueError('Functional contact link requires an articulated support')
            metadata = layout.get_instance_metadata(env_idx=0, label=spec['tool'])
            link = metadata['passive']['functional'][spec['tool_functional_tag']]['base_link']
            paths = [p for p in tool['paths'] if p.rsplit('/', 1)[-1] == link]
            if len(paths) != 1:
                raise ValueError('Native functional link is not a unique contact body: '+str(link))
            tool = dict(tool, paths=paths,
                        report_paths=[p for p in tool['report_paths'] if p in paths])
        if target['kind'] != 'rigid':
            raise ValueError('Pair-force target must be a native rigid object: '+spec['label'])
        # Observe on each moving target whenever reporting is available. This
        # measures the required force directly and keeps separate objects out
        # of one tool's multi-filter sensor. Static/articulated supports use
        # the same binding. A reporting rigid tool is the fallback only.
        reverse = not target['report_paths'] and tool['kind'] == 'rigid' and bool(tool['report_paths'])
        observer = tool if reverse else target
        if not observer['report_paths']:
            raise ValueError('No pre-physics contact reporter on either rigid observer for '
                             +spec['tool']+'>'+spec['label'])
        result.append(dict(spec=spec, object=target['object'],
            sensor=observer['report_paths'][0],
            filters=(target if reverse else tool)['paths'],
            filter_reporting_enabled=set((target if reverse else tool)['paths']).issubset(
                (target if reverse else tool)['report_paths']), sign=-1 if reverse else 1))
    return result


class ToolContactProbe:
    """Observe every native physics interval, including brief sweeping contacts.

    Isaac's callback runs before a step: it reads the previous completed step.
    read() additionally collects the last completed step at the control boundary.
    Repeated samples cannot add motion because the last position is retained.
    Counters are lifetime totals; the judge subtracts the policy-handoff totals
    so preparation motion cannot earn credit.
    """
    def __init__(self, env, specs):
        self.sim = env.sim.sim
        self.dt = float(self.sim.get_physics_dt())
        if not np.isfinite(self.dt) or self.dt<=0:
            raise ValueError('Invalid physics dt')
        self.name = 'capability_tool_contact_'+str(id(self))
        self.entries = {}
        self.views = {}
        self.error = None
        self.localized_probe = None
        self.include(env, specs)

    def include(self, env, specs):
        """Extend same-world observations without clearing existing force views.

        Recreating a PhysX filter at a live handoff returns zero until another
        physics step. Existing pairs and lifetime counters must survive that
        boundary; newly requested pairs start with their own actual samples.
        """
        from isaacsim.core.api.sensors import RigidContactView
        from isaacsim.core.simulation_manager import SimulationManager
        from .contact_regions import Probe
        localized = None
        if any('contact_region' in s for s in specs):
            localized = Probe(env, specs)
            if self.localized_probe is not None:
                for pair, regions in localized.regions.items():
                    current = self.localized_probe.regions.get(pair, {})
                    for key, region in regions.items():
                        if key in current and current[key]['spec'] != region['spec']:
                            raise ValueError('Conflicting localized contact contracts')
        physics = SimulationManager.get_physics_sim_view()
        new_views, new_entries, new_thresholds = {}, {}, {}
        for binding in contact_bindings(env, specs):
            spec = binding['spec']
            key = spec['tool']+'>'+spec['label']
            existing = self.entries.get(key, new_entries.get(key))
            if existing is not None:
                if existing['data'].get('tool_functional_tag') != spec.get('tool_functional_tag'):
                    raise ValueError('Paired judges require the same native tool contact link')
                new_thresholds.setdefault(key, set()).add(spec['contact_force_n'])
                continue
            group = new_views.setdefault(binding['sensor'],
                dict(path=binding['sensor'], targets=[], pairs={}))
            indices = []
            for path in binding['filters']:
                if path not in group['targets']:
                    group['targets'].append(path)
                indices.append(group['targets'].index(path))
            group['pairs'][key] = (indices, binding['sign'])
            new_entries[key] = dict(object=binding['object'], last=None,
                data=dict(contact_force_n=spec['contact_force_n'],contact_samples=0,
                          contact_motion_m=0.,motion_contact_impulse_ns=0.,
                          last_force_n=[0.,0.,0.],peak_force_n=0.,contact_observations=0,
                          last_normal_load_n=0.,peak_normal_load_n=0.,
                          last_contact_points=0,peak_contact_points=0,
                          contact_acquisition='sum_absolute_normal_contact_forces',
                          force_observer=('tool_body_with_target_filters' if binding['sign'] == -1
                                          else 'target_body_with_support_filters'),
                          sensor_path=binding['sensor'], filter_paths=binding['filters'],
                          filter_reporting_enabled=binding['filter_reporting_enabled'],
                          force_on_target_sign=binding['sign']))
            if 'tool_functional_tag' in spec:
                new_entries[key]['data']['tool_functional_tag'] = spec['tool_functional_tag']
            new_entries[key]['thresholds'] = {spec['contact_force_n']:new_entries[key]['data']}
        # Share views by sensor body, not pair. Reporters must be prepared
        # before physics starts (including static filters in the v2 profile).
        # Never add schemas to static instance proxies at a live boundary.
        for group in new_views.values():
            # Isaac passes this only to the detailed-contact buffer allocator
            # (max_contact_data_count), not to the collision/solver settings.
            # A single native nut/support pair exceeded 128 contact points;
            # compound collision geometry needs headroom beyond simple cubes.
            # Keep a bounded 4096 points/filter (~128 KiB for four raw float32
            # buffers). Incomplete data below remains an error, never zero.
            sensor=RigidContactView(prim_paths_expr=group['path'],filter_paths_expr=group['targets'],
                prepare_contact_sensors=False,disable_stablization=False,
                max_contact_count=4096*len(group['targets']))
            sensor.initialize(physics_sim_view=physics)
            if (not sensor.is_physics_handle_valid() or sensor.num_filters!=len(group['targets'])
                    or sensor.num_shapes<1):
                raise ValueError('Native tool contact view did not initialize')
            group['sensor']=sensor
        # Commit only after every new native view initialized. An invalid new
        # request cannot corrupt observations already used by the live world.
        self.entries.update(new_entries)
        # The sensor measures a physical pair once. Each requested threshold
        # keeps its own counters; a later placement goal must not invalidate a
        # prior sweeping goal or reset its measured contact history.
        for key, thresholds in new_thresholds.items():
            entry = self.entries[key]
            for threshold in thresholds:
                entry['thresholds'].setdefault(threshold, dict(contact_force_n=threshold,
                    contact_observations=0, contact_samples=0, contact_motion_m=0.,
                    motion_contact_impulse_ns=0.))
        for group in new_views.values():
            self.views[len(self.views)] = group
        if localized is not None:
            if self.localized_probe is None:
                self.localized_probe = localized
            else:
                for pair, regions in localized.regions.items():
                    current = self.localized_probe.regions.setdefault(pair, {})
                    for key, region in regions.items():
                        current.setdefault(key, region)
        if not self.sim.physics_callback_exists(self.name):
            self.sim.add_physics_callback(self.name,self._callback)

    def _callback(self, dt):
        try:
            self._sample()
        except Exception as error:
            # Callback exceptions may only be logged by the engine. Surface the
            # failure at the next judge read instead of continuing with zeros.
            self.error = error

    def _sample(self):
        forces={}
        def array(value):
            return np.asarray(value.detach().cpu().numpy() if hasattr(value,'detach') else value)
        for group in self.views.values():
            raw=group['sensor'].get_contact_force_matrix(dt=self.dt)
            matrix=np.asarray(raw.detach().cpu().numpy() if hasattr(raw,'detach') else raw,float)
            if matrix.ndim!=3 or matrix.shape[1:]!=(len(group['targets']),3) or not np.isfinite(matrix).all():
                raise ValueError('Invalid native tool-filter contact matrix')
            # A vector resultant can vanish while opposing contacts remain
            # loaded. Acquire contact from the actual pair's normal impulses;
            # retain the signed resultant for support-direction measurements.
            normal, positions, _, _, counts, starts = group['sensor'].get_contact_force_data(dt=self.dt)
            normal, counts, starts = array(normal).reshape(-1), array(counts), array(starts)
            positions = array(positions)
            for key, (indices, sign) in group['pairs'].items():
                load, points, slices = 0., 0, []
                for count, start in zip(counts[:,indices].flat, starts[:,indices].flat):
                    count, start = int(count), int(start)
                    if count == 0:continue
                    if count < 0 or start < 0 or start+count > len(normal):
                        raise ValueError('Native pair contact buffer is incomplete: '
                            f'pair={key}, sensor={group["path"]}, start={start}, '
                            f'count={count}, capacity={len(normal)}')
                    load += float(np.abs(normal[start:start+count]).sum())
                    points += count
                    slices.extend(range(start,start+count))
                if not np.isfinite(load):raise ValueError('Nonfinite native normal contact load')
                if getattr(self,'localized_probe',None) is not None and key in self.localized_probe.regions:
                    self.localized_probe.sample(key,positions[slices],normal[slices],
                                                self.sim.current_time_step_index)
                forces[key] = (sign*matrix[:, indices, :].sum(axis=(0, 1)), load, points)
        for key,entry in self.entries.items():
            force, magnitude, points=forces[key]
            pose, _, _ = entry['object']._get_object_transform()
            position = np.asarray(pose.detach().cpu().numpy() if hasattr(pose,'detach') else pose,float)
            if position.shape!=(3,) or not np.isfinite(position).all():
                raise ValueError('Nonfinite native target motion')
            old = entry['last']; entry['last'] = position.copy()
            # Keep force-only observations separate from contact-associated
            # movement. A resting/sleeping target can have zero motion; that
            # must not be presented as evidence of no physical contact.
            # read() may repeat a callback sample, hence "observations", not
            # a claim that this count is a unique number of physics steps.
            entry['data']['last_force_n'] = force.tolist()
            entry['data']['peak_force_n'] = max(entry['data']['peak_force_n'], float(np.linalg.norm(force)))
            entry['data']['last_normal_load_n'] = magnitude
            entry['data']['peak_normal_load_n'] = max(entry['data']['peak_normal_load_n'], magnitude)
            entry['data']['last_contact_points'] = points
            entry['data']['peak_contact_points'] = max(entry['data']['peak_contact_points'], points)
            motion = float(np.linalg.norm(position-old)) if old is not None else 0.
            for threshold, counter in entry['thresholds'].items():
                if magnitude < threshold:
                    continue
                counter['contact_observations'] += 1
                # This API reports NORMAL contact force, not the full friction
                # force. Projecting displacement onto it would wrongly reject
                # tangential sweeping. Measure motion DURING actual contact;
                # do not claim exclusive causal work from a normal-only sensor.
                if motion>0:
                    counter['contact_samples'] += 1
                    counter['contact_motion_m'] += motion
                    counter['motion_contact_impulse_ns'] += magnitude*self.dt

    def read(self):
        if self.error is not None:
            raise ValueError('Native tool-contact observation failed') from self.error
        self._sample()
        pairs={k:deepcopy(v['data']) for k,v in self.entries.items()}
        for key, entry in self.entries.items():
            if len(entry['thresholds']) > 1:
                pairs[key]['thresholded_motion'] = [
                    {name:counter[name] for name in ('contact_force_n', 'contact_observations',
                        'contact_samples', 'contact_motion_m', 'motion_contact_impulse_ns')}
                    for counter in entry['thresholds'].values()]
        if getattr(self,'localized_probe',None) is not None:
            for key in self.localized_probe.regions:
                pairs[key]['localized_contacts']=self.localized_probe.read(key)
        return dict(version=2,sample='physics_substeps',physics_dt=self.dt,pairs=pairs)

    def close(self):
        if self.sim.physics_callback_exists(self.name):
            self.sim.remove_physics_callback(self.name)
