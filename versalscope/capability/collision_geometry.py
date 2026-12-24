"""Recorded native convex collision solids for enclosure diagnostics.

Read-only and task-driven: preserve separate wall pieces rather than replacing
a hollow asset by its bounding box/hull. No actor edits, extra simulation steps,
contact inference, or historical reconstruction from today's asset files.
"""
import numpy as np

from .behavior_contract import nodes
from .temporal import rotation


def enclosure_pairs(card):
    pairs = set()
    for spec in nodes(card):
        if spec.get('kind') != 'native':
            continue
        name, args = spec.get('name'), spec.get('args', {})
        if name == 'is_A_cover_B':
            pairs.add((args['label_B'], args['label_A']))
        elif name == 'is_A_depth_in_B':
            pairs.add((args['label_A'], args['label_B']))
        elif name in ('is_A_covered_by_any_of_B', 'is_A_not_covered_by_any_of_B'):
            pairs.update((args['label_A'], b) for b in args['label_B_list'])
    return sorted(pairs)


def _convexes(prim, mesh=None):
    # Isaac's own ConvexMeshDataDemo uses this synchronous read interface.
    # Coordinates are collider-local; apply the composed USD transform once.
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from pxr import UsdUtils, PhysicsSchemaTools
    if mesh is not None and mesh != prim:
        # PhysX accepts CollisionAPI on a mesh's Xform ancestor, but its
        # representation-query parser requires the API on a GPrim. Resolve
        # that same geometry/recipe in a disposable cooking stage, never edit
        # the live articulation or substitute a different approximation.
        from pxr import Usd, UsdGeom, Gf, Vt
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(prim.GetStage()))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(prim.GetStage()))
        shape = UsdGeom.Mesh.Define(stage, '/collider')
        stage.SetDefaultPrim(shape.GetPrim())
        source = UsdGeom.Mesh(mesh)
        cache = UsdGeom.XformCache()
        matrix = cache.GetLocalToWorldTransform(mesh)*cache.GetLocalToWorldTransform(prim).GetInverse()
        shape.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(matrix.Transform(Gf.Vec3d(*p)))
                                            for p in source.GetPointsAttr().Get()]))
        shape.CreateFaceVertexCountsAttr(source.GetFaceVertexCountsAttr().Get())
        shape.CreateFaceVertexIndicesAttr(source.GetFaceVertexIndicesAttr().Get())
        shape.CreateOrientationAttr(source.GetOrientationAttr().Get())
        proxy = shape.GetPrim()
        for schema in prim.GetAppliedSchemas():
            if 'CollisionAPI' in schema:
                proxy.AddAppliedSchema(schema)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith(('physics:', 'physx')) and attr.HasAuthoredValueOpinion():
                proxy.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
        try:
            return _convexes(proxy)
        finally:
            UsdUtils.StageCache.Get().Erase(stage)
    result = []

    def receive(status, meshes):
        if status != PhysxCollisionRepresentationResult.RESULT_VALID:
            result.append(dict(error=str(status)))
            return
        for mesh in meshes:
            indices = list(mesh.indices)
            result.append(dict(vertices=[list(v) for v in mesh.vertices],
                faces=[indices[p.index_base:p.index_base+p.num_vertices] for p in mesh.polygons]))

    get_physx_cooking_interface().request_convex_collision_representation(
        stage_id=UsdUtils.StageCache.Get().Insert(prim.GetStage()).ToLongInt(),
        collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
        run_asynchronously=False, on_result=receive)
    if not result or any('error' in row for row in result):
        reason = ', '.join(row['error'] for row in result if 'error' in row) or 'no convex meshes returned'
        raise ValueError('Native convex representation unavailable: '+str(prim.GetPath())+'; '+reason)
    return result


def _body_frame(layout, label, env_idx=0):
    """Actual body frame with scale retained after removing its rigid pose."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    name = layout.get_instance_name(label=label, env_idx=env_idx)
    if layout.instance_type_by_env[env_idx].get(name) != 'rigid':
        raise ValueError('Single native rigid body required')
    view = layout.get_scene_object(env_idx, name)._rigid_prim_view
    if view.count != 1 or len(view.prim_paths) != 1:
        raise ValueError('Single native body pose required')
    body = stage.GetPrimAtPath(view.prim_paths[0])
    if any(prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI)
           for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies())):
        raise ValueError('Nested native rigid body has an independent pose')
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1., rtol=0, atol=1e-12):
        raise ValueError('Metre-denominated stage required')
    cache = UsdGeom.XformCache()
    transform = Gf.Transform(cache.GetLocalToWorldTransform(body))
    rigid = Gf.Matrix4d(1)
    rigid.SetRotate(transform.GetRotation())
    rigid.SetTranslateOnly(transform.GetTranslation())
    return name, body, cache, rigid.GetInverse()


def _vertices(value):
    points = np.asarray(value, float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4
            or not np.isfinite(points).all()
            or np.linalg.matrix_rank(points-points[0]) != 3):
        raise ValueError('Finite three-dimensional target bounding vertices required')
    return points


def bind_target_bounds(layout, requested, native_bounds, env_idx=0):
    """Record metric targets separately; native predicates keep their raw bbox.

    LayoutManager returns asset metadata without the instance's extra scale.
    Confirm that source explicitly, then apply the composed body transform once,
    just as for the container solids. Never infer a missing scale to be one.
    """
    from pxr import Gf
    result = {}
    for label in sorted(set(requested)):
        entry = result[label] = dict(status='unavailable', missing=[],
            frame='metric_unrotated_body', source='native_metadata_bbox_with_body_transform_v1')
        try:
            name, body, cache, inverse = _body_frame(layout, label, env_idx)
            metadata = layout.get_instance_metadata(inst_name=name, env_idx=env_idx)
            raw = _vertices(np.asarray(metadata['geometry']['oriented_bbox']['vertices'], float).reshape(-1, 3))
            if not np.array_equal(raw, _vertices(native_bounds[label])):
                raise ValueError('Native bbox does not match the unscaled asset metadata')
            matrix = cache.GetLocalToWorldTransform(body) * inverse
            points = _vertices([matrix.Transform(Gf.Vec3d(*v)) for v in raw])
            entry.update(status='available', vertices=points.tolist(),
                body_path=str(body.GetPath()),
                metadata_to_metric_body_matrix=np.asarray(matrix, float).tolist())
        except (KeyError, TypeError, ValueError, RuntimeError, AttributeError) as error:
            entry['missing'].append(dict(reason=str(error)))
    return result


def _target_bounds(state, target, recorded_scene, scene_evidence):
    recorded = state.get('native_rigid_collision_target_bounds', {})
    if target in recorded:
        entry = recorded[target]
        if entry.get('status') != 'available' or entry.get('frame') != 'metric_unrotated_body':
            raise ValueError('Recorded metric target bounds unavailable: '+str(entry.get('missing')))
        return _vertices(entry['vertices']), dict(source=entry['source'],
            body_path=entry['body_path'],
            metadata_to_metric_body_matrix=entry['metadata_to_metric_body_matrix'])
    # Legacy traces may have a frozen campaign scene, but no live scale reading.
    # The caller must match that historical attempt to this recording. No asset
    # reads, default scale, filename inference, or alteration of the old trace.
    if not isinstance(recorded_scene, dict) or not isinstance(scene_evidence, str) or not scene_evidence:
        raise ValueError('No recorded metric target bounds or explicit historical scene scale')
    matches = [obj for group in recorded_scene.get('Rigid', {}).values() for obj in group
               if obj.get('label') == target]
    if len(matches) != 1 or 'scale' not in matches[0]:
        raise ValueError('Historical rigid target needs one explicit instance scale')
    scale = np.asarray(matches[0]['scale'], float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid historical rigid target scale')
    points = _vertices(state['native_rigid_bbox_vertices'][target]) * scale
    return _vertices(points), dict(source='frozen_recorded_scene_instance_scale_v1',
        scene_evidence=scene_evidence, instance_scale=scale.tolist())


def bind(layout, requested, env_idx=0):
    from itertools import product
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    result = {}
    for label in sorted(set(requested)):
        entry = result[label] = dict(status='unavailable', pieces=[], missing=[],
            frame='metric_unrotated_body', source='native_convex_collision_representation',
            scope='collision solids; not contact forces or semantic cavity certification')
        try:
            _, body, cache, inverse = _body_frame(layout, label, env_idx)
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if (not prim.HasAPI(UsdPhysics.CollisionAPI) or
                        not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                    continue
                path = str(prim.GetPath())
                matrix = cache.GetLocalToWorldTransform(prim) * inverse
                if prim.IsA(UsdGeom.Cube):
                    half = float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
                    meshes = [dict(vertices=list(product((-half, half), repeat=3)), faces=[])]
                    approximation = 'native_cube'
                elif prim.IsA(UsdGeom.Mesh):
                    approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                    if approximation not in ('convexHull', 'convexDecomposition'):
                        entry['missing'].append(dict(path=path, reason='unsupported collision approximation',
                                                     approximation=approximation))
                        continue  # Never call an authored SDF surface its cooked solid.
                    meshes = _convexes(prim)
                else:
                    entry['missing'].append(dict(path=path, reason='unsupported collider',
                                                 type=str(prim.GetTypeName())))
                    continue
                for mesh in meshes:
                    points = np.asarray([matrix.Transform(Gf.Vec3d(*v)) for v in mesh['vertices']], float)
                    if points.ndim != 2 or points.shape[1:] != (3,) or len(points)<4 or not np.isfinite(points).all():
                        raise ValueError('Invalid native convex vertices: '+path)
                    entry['pieces'].append(dict(path=path, approximation=approximation,
                        vertices=points.tolist(), faces=mesh['faces']))
            entry['status'] = ('available' if entry['pieces'] and not entry['missing'] else 'unavailable')
        except (ValueError, RuntimeError, AttributeError) as error:
            entry['missing'].append(dict(reason=str(error)))
    return result


def relation(state, target, container, *, recorded_scene=None, scene_evidence=None):
    """Conservative recorded box/solid geometry, never a new success predicate.

    SAT tests the entire target bounding polytope against each convex solid,
    including edge-cross-edge axes. Positive separation proves disjoint boxes
    and solids; an overlap may be an empty corner of a non-box target. Being in
    the outer envelope alone does not identify the semantic inner cavity (e.g.
    a cup handle). The reviewer must still use actual shape, RGB and task goals.
    Legacy target bounds require the caller's matched frozen recorded_scene
    and its exact scene_evidence source; no historical files are modified.
    """
    from scipy.spatial import ConvexHull, QhullError
    entry = state.get('native_rigid_collision_geometry', {}).get(container, {})
    if entry.get('status') != 'available':
        return dict(status='unavailable', target=target, container=container,
                    reason=entry.get('missing', 'no recorded collision solids'))
    try:
        box, target_evidence = _target_bounds(state, target, recorded_scene, scene_evidence)
        obj, cover = state['objects'][target], state['objects'][container]
        box = (box @ rotation(obj['quaternion']).T + obj['position'] - np.asarray(cover['position'])) @ rotation(cover['quaternion'])
        target_hull = ConvexHull(box)
    except (KeyError, TypeError, ValueError, QhullError) as error:
        return dict(status='unavailable', target=target, container=container, reason=str(error))

    def edges(points, hull):
        triangles = points[hull.simplices]
        return np.concatenate([triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,1],
                               triangles[:,0]-triangles[:,2]])

    target_edges = edges(box, target_hull)
    gaps, clouds = [], []
    for piece in entry['pieces']:
        points = np.asarray(piece['vertices'], float)
        hull = ConvexHull(points)
        cross = np.cross(target_edges[:,None,:], edges(points,hull)[None,:,:]).reshape(-1,3)
        axes = np.concatenate([target_hull.equations[:,:3], hull.equations[:,:3], cross])
        norms = np.linalg.norm(axes, axis=1)
        axes = axes[norms>1e-12]/norms[norms>1e-12,None]
        a, b = box @ axes.T, points @ axes.T
        gaps.append(float(np.maximum(a.min(0)-b.max(0), b.min(0)-a.max(0)).max()))
        clouds.append(points)
    envelope = ConvexHull(np.concatenate(clouds))
    margin = -float((box @ envelope.equations[:,:3].T + envelope.equations[:,3]).max())
    return dict(status='measured', target=target, container=container,
        target_bbox_evidence=target_evidence,
        bbox_margin_inside_outer_convex_envelope_m=margin,
        bbox_to_solid_separation_lower_bound_m=min(gaps), convex_pieces=len(gaps),
        scope='Signed geometric diagnostics only; envelope containment is not semantic cavity membership; '
              'negative separation is bounding-polytope overlap, not proof of actual penetration.')
