"""Private native rigid bounding geometry for continuous insertion diagnostics."""
import numpy as np
from .temporal import rotation


def targets(value):
    if isinstance(value,dict):
        if value.get('kind') == 'behavior_left_of':
            yield value['label']
            yield value['reference']
        if value.get('kind') in ('fluid_retained', 'fluid_outflow'):
            yield value['label_B']
        if value.get('kind') == 'fluid_initial_contents':
            yield value['label_B']
            yield value['label_C']
        if value.get('kind')=='native' and value.get('name')=='is_A_fluid_in_B':
            args=value.get('args',{})
            if args.get('ignore_scattered') is False and args.get('label_C') is None:
                yield args['label_B']
        if value.get('kind') == 'object_bottom_at_initial_support':
            yield value['label']
            if value.get('reference_label') is not None:
                yield value['reference_label']
        if value.get('kind')=='native' and value.get('name') in (
                'is_A_depth_in_B', 'is_A_cover_B',
                'is_A_covered_by_any_of_B', 'is_A_not_covered_by_any_of_B'):
            args = value['args']
            for label in [args['label_A'], *args.get('label_B_list', [args.get('label_B')])]:
                if not isinstance(label,str):raise ValueError('Native geometry evidence requires single rigid labels')
                yield label
        for child in value.values():yield from targets(child)
    elif isinstance(value,list):
        for child in value:yield from targets(child)


def clearance_targets(value):
    """Tool clearance can observe a moving articulated envelope as well."""
    if isinstance(value, dict):
        if value.get('kind') in ('tool_object_proximity', 'tool_above_object', 'tool_outside_object'):
            yield value['label']
        for child in value.values():
            yield from clearance_targets(child)
    elif isinstance(value, list):
        for child in value:
            yield from clearance_targets(child)


def bind(layout,requested,env_idx=0):
    result={}
    for label in sorted(set(requested)):
        name=layout.get_instance_name(label=label,env_idx=env_idx)
        if name is None or layout.instance_type_by_env[env_idx].get(name) not in ('rigid','geometry'):
            raise ValueError('Static native rigid bounding geometry required: '+label)
        vertices=np.asarray(layout.get_instance_bbox_vertices(inst_name=name,env_idx=env_idx),float)
        if vertices.ndim!=2 or vertices.shape[1:]!=(3,) or len(vertices)<4 or not np.isfinite(vertices).all():
            raise ValueError('Missing/nonfinite native bounding vertices: '+label)
        # Already the native judge's local geometry; do NOT apply scale again.
        result[label]=vertices.tolist()
    return result


def support_targets(value):
    if isinstance(value, dict):
        if value.get('kind') in ('object_bottom_at_initial_support', 'object_on_native_support'):
            yield value['label']
            if value.get('kind') == 'object_bottom_at_initial_support' and value.get('reference_label') is not None:
                yield value['reference_label']
        for child in value.values():yield from support_targets(child)
    elif isinstance(value, list):
        for child in value:yield from support_targets(child)


def support_extreme_vertices(vertices) -> list[list[float]]:
    """Exact linear support extrema without repeating mesh-interior vertices.

    This is judge-only geometry compression, NOT a replacement collision mesh.
    A rotated bottom is min(v dot direction); interior points cannot attain a
    smaller value than the convex-hull vertices. Keep original coordinates and
    retain degenerate meshes unchanged rather than perturbing them with QJ.
    Returns JSON-ready nested lists; use directly in a contract, or np.asarray
    for further numeric operations.
    """
    from scipy.spatial import ConvexHull, QhullError
    vertices = np.asarray(vertices, float)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4
            or not np.isfinite(vertices).all()):
        raise ValueError('Missing/nonfinite native collision support vertices')
    vertices = np.unique(vertices, axis=0)
    if len(vertices) > 64:
        try:
            vertices = vertices[ConvexHull(vertices).vertices]
        except QhullError:
            pass  # Lower-dimensional authored mesh: no guessed replacement.
    return vertices.tolist()


class SupportGeometry(dict):
    """Existing label->vertices interface, with separate private provenance."""
    def __init__(self):
        super().__init__()
        self.metadata = {}
        self.articulations = {}


def support_snapshot(binding):
    """Read articulated collider vertices in the current object-root frame.

    Rigid geometry stays shared and immutable. A hinged object's lid is not
    frozen at reset: its actual PhysX link transforms are read without stepping
    or writing the simulation. Return new lists so later reads cannot change
    an earlier handoff/trajectory snapshot.
    """
    articulated = getattr(binding, 'articulations', {})
    if not articulated:
        return binding
    result = dict(binding)
    plain = lambda x: np.asarray(x.detach().cpu().numpy() if hasattr(x, 'detach') else x, float)
    for label, (view, links) in articulated.items():
        roots = plain(view.get_root_transforms())
        poses = plain(view.get_link_transforms())
        if (roots.shape != (1, 7) or poses.ndim != 3 or poses.shape[0] != 1
                or poses.shape[2] != 7 or not np.isfinite(roots).all()
                or not np.isfinite(poses).all()):
            raise ValueError('Invalid native articulated support transforms: '+label)
        root = roots[0]
        root_rotation = rotation(root[[6, 3, 4, 5]])  # PhysX uses xyzw.
        pieces = []
        for index, vertices in links:
            pose = poses[0, index]
            world = vertices @ rotation(pose[[6, 3, 4, 5]]).T + pose[:3]
            pieces.append((world-root[:3]) @ root_rotation)
        result[label] = np.concatenate(pieces).tolist()
    return result


def _query_native_colliders(body, colliders):
    """Await native property-query completion without pumping Kit or physics.

    Local omni.usdphysics 107.3 has no Python BoxShapeDesc/report binding.
    The supported omni.physx query returns actual collider bounds and volume.
    Cached/primitive queries can complete inline; background callbacks may
    finish while Event.wait releases the GIL. If completion requires a Kit
    update, this synchronous observer FAILS CLOSED instead of stepping the
    simulator or reading a partial result. No query result is cached across
    resets or stage changes, and late callbacks cannot modify a bound result.
    """
    from threading import Event, Lock
    from pxr import UsdUtils, PhysicsSchemaTools
    from omni.physx import get_physx_property_query_interface
    from omni.physx.bindings._physx import PhysxPropertyQueryMode, PhysxPropertyQueryResult

    stage_id = UsdUtils.StageCache.Get().Insert(body.GetStage()).ToLongInt()
    body_path = str(body.GetPath())
    expected = {str(prim.GetPath()) for prim in colliders}
    done, lock = Event(), Lock()
    rows, errors, bodies = {}, [], []
    active = True

    def receive(info, *, rigid_body=False):
        with lock:
            if not active:
                return
            try:
                if info.result != PhysxPropertyQueryResult.VALID:
                    raise ValueError('native result '+str(info.result))
                path = str(PhysicsSchemaTools.intToSdfPath(info.path_id))
                if int(info.stage_id) != stage_id:
                    raise ValueError('native query stage mismatch')
                if rigid_body:
                    if path != body_path or bodies:
                        raise ValueError('native query rigid-body path/count mismatch')
                    bodies.append(path)
                    return
                if path not in expected or path in rows:
                    raise ValueError('native query collider path/count mismatch: '+path)
                rows[path] = dict(
                    aabb_local_min=list(info.aabb_local_min),
                    aabb_local_max=list(info.aabb_local_max),
                    local_pos=list(info.local_pos), local_rot_xyzw=list(info.local_rot),
                    volume=float(info.volume), path=path, stage_id=stage_id)
            except Exception as error:
                errors.append(str(error))

    def finished():
        with lock:
            if active:
                done.set()

    try:
        get_physx_property_query_interface().query_prim(
            stage_id=stage_id, prim_id=PhysicsSchemaTools.sdfPathToInt(body.GetPath()),
            query_mode=PhysxPropertyQueryMode.QUERY_RIGID_BODY_WITH_COLLIDERS,
            timeout_ms=1000, finished_fn=finished,
            rigid_body_fn=lambda info: receive(info, rigid_body=True), collider_fn=receive)
        if not done.wait(1.25):
            raise ValueError('Native collider query did not complete without a Kit/physics update: '+body_path)
        with lock:
            if errors or bodies != [body_path] or set(rows) != expected:
                raise ValueError('Incomplete/invalid native collider query for '+body_path+': '+
                                 '; '.join(errors or ['missing rigid-body/collider report']))
            return rows
    finally:
        with lock:
            active = False


def bounding_cube_vertices(prim, body, matrix, query):
    """Read the fitted PhysX box in its actual rigid-body frame.

    boundingCube bounds use the fitted BOX axes, not the authored mesh axes.
    Its native local pose includes the fitted centre and rotation. Query bounds
    exclude scale; the native local position already includes it. Apply the
    decomposed USD scale to those bounds once, then the native box pose.
    """
    from itertools import product
    from pxr import UsdGeom, UsdPhysics, Gf

    path = str(prim.GetPath())
    if (not prim.IsA(UsdGeom.Mesh) or
            UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != 'boundingCube' or
            not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
        raise ValueError('Native queried support requires an enabled boundingCube mesh: '+path)
    row = query[path]
    lo, hi = np.asarray(row['aabb_local_min'], float), np.asarray(row['aabb_local_max'], float)
    position = np.asarray(row['local_pos'], float)
    quaternion = np.asarray(row['local_rot_xyzw'], float)
    # PhysX decomposes the prim's global scale before fitting the box. Row
    # norms after removing the body's rotation misread nonuniform parent scale
    # (e.g. a rotated laptop lid). Gf uses the same S/R/T decomposition here.
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    scale = np.abs(np.asarray(Gf.Transform(transform).GetScale(), float))
    if (lo.shape != (3,) or hi.shape != (3,) or position.shape != (3,) or quaternion.shape != (4,)
            or not np.isfinite(np.r_[lo, hi, position, quaternion, scale]).all()
            or np.any(hi <= lo) or np.any(scale <= 0)):
        raise ValueError('Invalid finite native collider box query: '+path)
    native_rotation = rotation(quaternion[[3, 0, 1, 2]])
    local = np.asarray(list(product(*zip(lo, hi))))*scale
    corners = local @ native_rotation.T + position
    # Numerical representation error only. A fitted box is already a native
    # primitive: a mesh-centre/axis match or volume proof is not an admission
    # condition, and cannot reject the legitimate shifted/rotated box.
    support_error = float(8*np.finfo(np.float32).eps*(np.linalg.norm(position)+
                                                    np.linalg.norm(local, axis=1).max()))
    metadata = dict(source='physx_property_query_box_pose_v2', collider_path=path,
        body_path=str(body.GetPath()), stage_id=row['stage_id'],
        approximation='boundingCube', query_completed=True,
        frame='queried_box_axes_scaled_once_then_native_body_local_pose',
        aabb_local_min=lo.tolist(), aabb_local_max=hi.tolist(), global_scale=scale.tolist(),
        native_local_pos=position.tolist(), native_local_rot_xyzw=quaternion.tolist(),
        native_volume=row['volume'], transformed_aabb_volume=float(np.prod((hi-lo)*scale)),
        max_support_error_m=support_error,
        no_app_update_or_physics_step=True, physical_contact_proven=False)
    return corners.tolist(), metadata


def support_geometry_error(state, label):
    proof = state.get('native_rigid_support_metadata', {}).get(label, {})
    value = proof.get('max_support_error_m', 0.)
    if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
        raise ValueError('Invalid native support geometry error budget: '+label)
    return float(value)


def bounding_sphere_vertices(prim, body, query):
    """Read the fitted native sphere; keep its analytic support separately.

    Six surface points retain the existing vertex interface. They are NOT an
    approximation used for scoring: support_projection adds the exact sphere
    extremum in every requested direction, including after object rotation.
    """
    from pxr import UsdGeom, Gf
    path = str(prim.GetPath())
    row = query[path]
    lo, hi = np.asarray(row['aabb_local_min'], float), np.asarray(row['aabb_local_max'], float)
    position = np.asarray(row['local_pos'], float)
    quaternion = np.asarray(row['local_rot_xyzw'], float)
    scale = np.abs(np.asarray(Gf.Transform(
        UsdGeom.XformCache().GetLocalToWorldTransform(prim)).GetScale(), float))
    if (lo.shape != (3,) or hi.shape != (3,) or position.shape != (3,) or quaternion.shape != (4,)
            or not np.isfinite(np.r_[lo, hi, position, quaternion, scale]).all()
            or np.any(hi <= lo) or np.any(scale <= 0)):
        raise ValueError('Invalid native sphere query: '+path)
    half = (hi-lo)/2
    if not np.allclose(half, half[0], rtol=1e-4, atol=1e-8):
        raise ValueError('Native boundingSphere query is not spherical: '+path)
    center = ((lo+hi)/2*scale) @ rotation(quaternion[[3, 0, 1, 2]]).T + position
    radius = float(half.max()*scale.max())
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    error = float(8*np.finfo(np.float32).eps*(np.linalg.norm(center)+radius))
    proof = dict(source='physx_property_query_sphere_v1', collider_path=path,
        body_path=str(body.GetPath()), stage_id=row['stage_id'], approximation='boundingSphere',
        query_completed=True, center_body_m=center.tolist(), radius_m=radius,
        aabb_local_min=lo.tolist(), aabb_local_max=hi.tolist(), global_scale=scale.tolist(),
        native_local_pos=position.tolist(), native_volume=row['volume'],
        max_support_error_m=error, no_app_update_or_physics_step=True)
    return (center+radius*directions).tolist(), proof


def support_projection(state, label, directions):
    """Exact linear extrema of mesh vertices and queried spherical colliders.

    Directions are rows in world coordinates and need not be unit vectors.
    Non-spherical geometry follows the existing vertex calculation unchanged.
    """
    directions = np.asarray(directions, float).reshape(-1, 3)
    vertices = np.asarray(state['native_rigid_support_vertices'][label], float)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4
            or not np.isfinite(vertices).all() or not np.isfinite(directions).all()):
        raise ValueError('Missing finite native support geometry: '+label)
    obj = state['objects'][label]
    rot, position = rotation(obj['quaternion']), np.asarray(obj['position'], float)
    projected = (vertices@rot.T+position)@directions.T
    low, high = projected.min(axis=0), projected.max(axis=0)
    proof = state.get('native_rigid_support_metadata', {}).get(label, {})
    for collider in proof.get('colliders', []):
        if collider.get('source') != 'physx_property_query_sphere_v1':
            continue
        center = np.asarray(collider['center_body_m'], float)@rot.T+position
        radius = float(collider['radius_m'])
        if not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError('Invalid recorded sphere geometry: '+label)
        middle, extent = center@directions.T, radius*np.linalg.norm(directions, axis=1)
        low, high = np.minimum(low, middle-extent), np.maximum(high, middle+extent)
    return low, high


def collision_support_vertices(body, *, metadata=None):
    """Read authored mesh/cube colliders in the body's metric, unrotated frame.

    Bounding-box corners can lie outside the actual solid. Linear support
    extrema use mesh vertices, including descendant transforms and body scale.
    Authored primitives/surfaces use USD. boundingCube uses a completed native
    collider query with the fitted box pose, not the authored mesh envelope.
    Neither path edits physics. Contacts remain separate required evidence.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    cache = UsdGeom.XformCache()
    transform = Gf.Transform(cache.GetLocalToWorldTransform(body))
    rigid = Gf.Matrix4d(1)
    rigid.SetRotate(transform.GetRotation())
    rigid.SetTranslateOnly(transform.GetTranslation())
    inverse = rigid.GetInverse()
    points, colliders, proofs = [], [], []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if (prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()):
            raise ValueError('Nested rigid body is not one support geometry')
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        colliders.append(prim)
    query = None
    for prim in colliders:
        matrix = cache.GetLocalToWorldTransform(prim) * inverse
        if prim.IsA(UsdGeom.Cube):
            # These are the ACTUAL box collider's eight vertices, not the
            # bounding box of a mesh. The composed matrix includes child
            # translation, rotation and scale exactly once (e.g. key teeth).
            size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
            if not np.isfinite(size) or size <= 0:
                raise ValueError('Invalid native cube collider size: '+str(prim.GetPath()))
            from itertools import product
            points.extend(matrix.Transform(Gf.Vec3d(*p))
                          for p in product((-size/2, size/2), repeat=3))
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError('Unsupported support collider '+str(prim.GetTypeName())+
                             ' at '+str(prim.GetPath()))
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation=='boundingSphere':
            if query is None:
                query = _query_native_colliders(body, colliders)
            vertices, proof = bounding_sphere_vertices(prim, body, query)
            points.extend(vertices)
            proofs.append(proof)
            continue
        if approximation=='boundingCube':
            if query is None:
                query = _query_native_colliders(body, colliders)
            vertices, proof = bounding_cube_vertices(prim, body, matrix, query)
            points.extend(vertices)  # Already transformed exactly once.
            proofs.append(proof)
            continue
        # SDF is cooked FROM this authored surface. Read the same authored
        # geometry for the explicitly geometric height diagnostic; never
        # substitute a bounding box, change collision cooking, or claim this
        # is a force/contact measurement of the cooked SDF.
        # Static references can use triangle-mesh simplification (the native
        # coin holder does). These vertices define the authored surface
        # envelope for geometric clearance, not a force/contact measurement.
        if approximation not in (None, 'none', 'meshSimplification',
                                  'convexHull', 'convexDecomposition', 'sdf'):
            raise ValueError('Unsupported support collision approximation: ' + str(approximation))
        points.extend(matrix.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
    vertices = np.asarray(points, float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError('Missing/nonfinite native collision support vertices')
    if metadata is not None and proofs:
        metadata.update(version=1, colliders=proofs,
                        max_support_error_m=max(p['max_support_error_m'] for p in proofs))
    return support_extreme_vertices(vertices)


def bind_support(layout, requested, env_idx=0):
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    result = SupportGeometry()
    for label in sorted(set(requested)):
        name = layout.get_instance_name(label=label, env_idx=env_idx)
        kind = layout.instance_type_by_env[env_idx].get(name)
        if name is None or kind not in ('rigid', 'geometry', 'articulation'):
            raise ValueError('Native rigid, articulated or static geometry required for support: ' + label)
        obj = layout.get_scene_object(env_idx, name)
        if kind == 'articulation':
            from .physical_evidence import contact_entity
            paths = contact_entity(layout, label, env_idx=env_idx)['paths']
            view = obj._articulation_view._physics_view
            if view is None or len(view.link_paths) != 1:
                raise ValueError('Expected one live native articulation: '+label)
            indices = {str(path): i for i, path in enumerate(view.link_paths[0])}
            links, proofs = [], []
            for path in paths:
                if path not in indices:
                    raise ValueError('Collider owner is not a native articulation link: '+path)
                proof = {}
                vertices = collision_support_vertices(stage.GetPrimAtPath(path), metadata=proof)
                links.append((indices[path], np.asarray(vertices, float)))
                if proof:
                    proofs.append(dict(link=path, **proof))
            result.articulations[label] = (view, links)
            result[label] = []  # Materialized by support_snapshot, never serialized as a binding.
            if proofs:
                result.metadata[label] = dict(version=1, links=proofs,
                    max_support_error_m=max(p['max_support_error_m'] for p in proofs))
            continue
        if kind == 'rigid':
            view = obj._rigid_prim_view
            if view.count != 1 or len(view.prim_paths) != 1:
                raise ValueError('Expected one native support body: ' + label)
            path = view.prim_paths[0]
        else:
            # GeometryObject uses the same metric world pose as the recorded
            # state. Read its enabled colliders without enabling a rigid body
            # or substituting its visual bounding box (e.g. a coin stand).
            path = obj.prim_path
        proof = {}
        result[label] = collision_support_vertices(stage.GetPrimAtPath(path), metadata=proof)
        if proof:
            result.metadata[label] = proof
    return result


def initial_support(spec, state, initial):
    """Geometric support-height check, not a table-contact force measurement.

    Object origins move vertically when an object tips. Compare the bottom of
    the authored collision mesh after both measured rotations. Never substitute
    a box envelope for a non-box solid (e.g. a tipped hexagonal pen holder).
    Release, settling and prior grasp are separate required recovery checks.
    """
    label = spec['label']
    reference = spec.get('reference_label', label)
    bottoms = []
    for frame, measured_label in ((initial, reference), (state, label)):
        vertices = frame.get('native_rigid_support_vertices', {}).get(measured_label)
        if vertices is None:
            raise ValueError('Missing native collision support geometry: ' + measured_label)
        vertices = np.asarray(vertices, float)
        pose = frame['objects'][measured_label]
        if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4
                or not np.isfinite(vertices).all()):
            raise ValueError('Invalid native support bounding geometry: ' + label)
        points = vertices @ rotation(pose['quaternion']).T + np.asarray(pose['position'], float)
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite support measurement')
        bottoms.append(float(support_projection(frame, measured_label, [[0, 0, 1]])[0][0]))
    gap = bottoms[1] - bottoms[0]
    error = support_geometry_error(initial, reference)+support_geometry_error(state, label)
    if error >= spec['tolerance_m']:
        raise ValueError('Native support geometry uncertainty exceeds evaluation tolerance: '+label)
    return abs(gap)+error <= spec['tolerance_m'], dict(
        initial_collision_bottom_m=bottoms[0], current_collision_bottom_m=bottoms[1],
        support_height_gap_m=gap, tolerance_m=spec['tolerance_m'],
        support_geometry_error_m=error,
        evidence_scope='native_collision_geometry_support_height_not_contact_force')


def validate_proximity(spec):
    point = np.asarray(spec.get('tool_point_eef_m'), float)
    bounds = [spec.get('min_m'), spec.get('max_m')]
    if (spec.get('side') not in ('left', 'right')
            or not isinstance(spec.get('label'), str) or not spec['label']
            or point.shape != (3,) or not np.isfinite(point).all()
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in bounds)
            or not 0 <= bounds[0] < bounds[1]):
        raise ValueError('Explicit metric tool point, arm, target and distance interval required')


def proximity(spec, state):
    """Declared tool point to native object bounding box, NOT surface/contact.

    The point is expressed in the actual EEF link frame. A grasp, open fingers
    and an unmoved object must be judged separately; box inclusion proves none
    of those. This pure measurement requires no additional simulation probe.
    """
    arm = state['arms'][spec['side']]
    obj = state['objects'][spec['label']]
    vertices = np.asarray(state['native_rigid_bbox_vertices'][spec['label']], float)
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4
            or not np.isfinite(vertices).all()):
        raise ValueError('Finite native object bounding vertices required')
    point = np.asarray(arm['position']) + rotation(arm['quaternion']) @ np.asarray(spec['tool_point_eef_m'])
    local = (point - obj['position']) @ rotation(obj['quaternion'])
    displacement = np.maximum(vertices.min(0)-local, np.maximum(0, local-vertices.max(0)))
    distance = float(np.linalg.norm(displacement))
    if not np.isfinite(distance):
        raise ValueError('Nonfinite tool proximity')
    return spec['min_m'] <= distance <= spec['max_m'], dict(
        tool_to_bbox_distance_m=distance,
        distance_interval_error_m=max(spec['min_m']-distance, distance-spec['max_m'], 0.),
        evidence_scope='declared_tool_point_to_native_bbox_not_surface_or_grasp')


def validate_above(spec):
    point = np.asarray(spec.get('tool_point_eef_m'), float)
    values = [spec.get('min_height_m'), spec.get('max_height_m'), spec.get('xy_tolerance_m')]
    if (spec.get('side') not in ('left', 'right')
            or not isinstance(spec.get('label'), str) or not spec['label']
            or point.shape != (3,) or not np.isfinite(point).all()
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in values)
            or not 0 < values[0] < values[1] or values[2] <= 0):
        raise ValueError('Explicit tool point, target, positive world-height interval and XY tolerance required')


def tool_and_world_bounds(spec, state):
    """Judge/construction geometry only; never exposed to the learned policy."""
    arm, obj = state['arms'][spec['side']], state['objects'][spec['label']]
    vertices = np.asarray(state['native_rigid_bbox_vertices'][spec['label']], float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4:
        raise ValueError('Native object bounding vertices required')
    points = vertices @ rotation(obj['quaternion']).T + np.asarray(obj['position'])
    tool = np.asarray(arm['position']) + rotation(arm['quaternion']) @ np.asarray(spec['tool_point_eef_m'])
    if not np.isfinite(points).all() or not np.isfinite(tool).all():
        raise ValueError('Nonfinite tool/bounding geometry')
    return tool, points.min(0), points.max(0)


def above(spec, state):
    """Tool-point height above world bbox, not mesh distance or contact proof."""
    tool, lo, hi = tool_and_world_bounds(spec, state)
    xy = float(np.linalg.norm(tool[:2] - (lo[:2]+hi[:2])/2))
    height = float(tool[2]-hi[2])
    height_error = max(spec['min_height_m']-height, height-spec['max_height_m'], 0.)
    xy_error = max(xy-spec['xy_tolerance_m'], 0.)
    return height_error == 0. and xy_error == 0., dict(
        tool_height_above_bbox_m=height, tool_horizontal_center_error_m=xy,
        height_interval_error_m=height_error, horizontal_tolerance_error_m=xy_error,
        evidence_scope='declared_tool_point_above_world_bbox_not_surface_or_contact')


def validate_outside(spec):
    axis = np.asarray(spec.get('direction_world'), float)
    points = np.asarray(spec.get('tool_vertices_eef_m'), float)
    if (spec.get('side') not in ('left', 'right') or not spec.get('label')
            or axis.shape != (3,) or not np.isfinite(axis).all()
            or not np.isclose(np.linalg.norm(axis), 1.)
            or points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4
            or not np.isfinite(points).all()
            or not isinstance(spec.get('clearance_m'), (int, float))
            or not np.isfinite(spec['clearance_m']) or spec['clearance_m'] <= 0):
        raise ValueError('Directional clearance needs a unit world direction, actual tool envelope and positive margin')


def outside(spec, state):
    """Entire declared finger envelope beyond the object's bounding support plane.

    Vertical distance cannot satisfy a requested horizontal withdrawal. The
    native box is conservative; this is neither a contact nor a grasp claim.
    """
    arm, obj = state['arms'][spec['side']], state['objects'][spec['label']]
    fingers = (np.asarray(spec['tool_vertices_eef_m']) @ rotation(arm['quaternion']).T
               + arm['position'])
    bounds = (np.asarray(state['native_rigid_bbox_vertices'][spec['label']])
              @ rotation(obj['quaternion']).T + obj['position'])
    axis = np.asarray(spec['direction_world'])
    gap = float((fingers @ axis).min() - (bounds @ axis).max())
    return gap >= spec['clearance_m'], dict(directional_clearance_m=gap,
        clearance_error_m=max(0., spec['clearance_m']-gap),
        evidence_scope='whole_declared_tool_envelope_beyond_native_bbox_plane')


def scalars(spec,state):
    if spec.get('kind')!='native' or spec.get('name')!='is_A_depth_in_B':return {}
    if 'native_rigid_bbox_vertices' not in state:return {}  # Historical absence is not zero.
    args=spec['args'];extents=[]
    for key in ('label_A','label_B'):
        label=args[key];pose=state['objects'][label]
        points=np.asarray(state['native_rigid_bbox_vertices'][label],float)
        points=points@rotation(pose['quaternion']).T+np.asarray(pose['position'],float)
        if not np.isfinite(points).all():raise ValueError('Nonfinite native depth diagnostic')
        extents.append((float(points[:,2].min()),float(points[:,2].max())))
    depth=extents[1][1]-extents[0][0];threshold=float(args['z_threshold'])
    if not np.isfinite(threshold):raise ValueError('Nonfinite depth threshold')
    return dict(insertion_depth_m=depth,insertion_threshold_m=threshold,insertion_margin_m=depth-threshold)
