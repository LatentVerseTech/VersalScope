"""Non-destructive physics overlay for the imported DROID asset.

The source is an exported running scene with tiny authored Panda inertias
and nonzero velocities, rather than a clean reset model.
Keep meshes, masses, joint frames, limits and mimic gear ratios. Ask PhysX
to compute Panda inertias from collision geometry, as the native Panda asset
does. Mimic compliance fields are custom USD attributes supported by the
installed PhysX bindings, even though absent from the generated USD schema.
Keep the selected source asset's compliance; run-local repairs use an explicit
asset overlay so unrelated evaluations retain their own physical settings.
"""
from pathlib import Path
import os


def prepare_asset(source, initial_arm_joints=None, instance=None):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from versalscope.paths import cache_dir
    directory = cache_dir() / 'franka_robotiq'
    directory.mkdir(parents=True, exist_ok=True)
    suffix = '' if initial_arm_joints is None else f'-arm{int(instance)}'
    path = directory / f'physics-{os.getpid()}-{Path(source).stem}{suffix}.usda'
    if path.exists():
        return path
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateNew(str(path))
    root = stage.DefinePrim('/panda', 'Xform')
    root.GetReferences().AddReference(str(source), original.GetDefaultPrim().GetPath())
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # The exported scene calls its unconstrained D6 joint `rootJoint`.
    # IsaacLab identifies any world joint as a fixed base without checking
    # its schema. Author a real fixed joint, matching native Panda assets;
    # otherwise the controller and PhysX disagree about the root's DOFs.
    anchor = UsdPhysics.FixedJoint.Define(stage, '/panda/rootJoint')
    anchor.CreateBody0Rel().SetTargets([])
    anchor.CreateBody1Rel().SetTargets(['/panda/panda_link0'])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(0.))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0.))
    anchor.CreateLocalRot0Attr(Gf.Quatf(1.))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1.))
    anchor.CreateJointEnabledAttr(True)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            body.CreateVelocityAttr(Gf.Vec3f(0.))
            body.CreateAngularVelocityAttr(Gf.Vec3f(0.))
            if prim.GetName() in {f'panda_link{i}' for i in range(8)}:
                mass = UsdPhysics.MassAPI(prim)
                # USD's zero inertia / unset COM sentinels request geometry
                # computation; this does NOT assign a zero physical inertia.
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.))
                mass.CreateCenterOfMassAttr(Gf.Vec3f(float('-inf')))
                mass.CreatePrincipalAxesAttr(Gf.Quatf(0., 0., 0., 0.))
        if not prim.IsA(UsdPhysics.Joint):
            continue
        velocity = prim.GetAttribute('state:angular:physics:velocity')
        if velocity:
            velocity.Set(0.)
        if prim.GetName().startswith('panda_joint') and prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI(prim, 'angular')
            drive.GetStiffnessAttr().Set(400.)
            drive.GetDampingAttr().Set(80.)
            drive.GetMaxForceAttr().Set(87. if int(prim.GetName()[-1]) <= 4 else 12.)
        mimic_attrs = [a for a in prim.GetAttributes() if a.GetName().startswith('physxMimicJoint:')]
        if mimic_attrs:
            # Passive followers are constrained by mimic, not an independent
            # servo/brake fighting that constraint.
            drive = UsdPhysics.DriveAPI(prim, 'angular')
            if drive:
                drive.GetStiffnessAttr().Set(0.)
                drive.GetDampingAttr().Set(0.)
    if initial_arm_joints is not None:
        _set_initial_pose(stage, initial_arm_joints)
    stage.GetRootLayer().customLayerData = dict(
        source=str(source), adaptation='Fixed root joint; Panda geometry-derived inertia; zero reset velocities; passive mimic followers',
        calibrated_hardware_dynamics=False)
    stage.GetRootLayer().Save()
    return path


def _set_initial_pose(stage, arm_joints):
    """Author a consistent rest state before PhysX creates the articulation.

    IsaacLab init_state alone sets reset targets after physics starts. Imported
    USD has baked body poses AND JointStateAPI values, both of which must agree
    with the requested arm home during that first physics step.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def transform(p, q):
        value = np.eye(4)
        value[:3, 3] = p
        value[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        return value

    root = stage.GetPrimAtPath('/panda/panda_link0')
    poses = {str(root.GetPath()): np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T}
    pending = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parents or not children:
            continue
        motion = np.eye(4)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            angle = float(arm_joints.get(prim.GetName(), 0.))
            axis = np.eye(3)['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())]
            motion[:3, :3] = Rotation.from_rotvec(axis*angle).as_matrix()
            state = prim.GetAttribute('state:angular:physics:position')
            if state:
                state.Set(float(np.rad2deg(angle)))
            drive = UsdPhysics.DriveAPI(prim, 'angular')
            if drive:
                drive.CreateTargetPositionAttr(float(np.rad2deg(angle)))
                drive.CreateTargetVelocityAttr(0.)
        elif not prim.IsA(UsdPhysics.FixedJoint):
            raise ValueError(f'Unsupported initial-pose joint: {prim.GetPath()}')
        a = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        b = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        pending.append((str(parents[0]), str(children[0]), a@motion@np.linalg.inv(b)))
    while pending:
        rest = []
        for parent, child, relative in pending:
            if parent not in poses:
                rest.append((parent, child, relative))
                continue
            poses[child] = poses[parent]@relative
        if len(rest) == len(pending):
            raise ValueError('Disconnected imported articulation joint graph')
        pending = rest
    for path, world in sorted(poses.items(), key=lambda item: item[0].count('/')):
        body = stage.GetPrimAtPath(path)
        parent = np.asarray(UsdGeom.Xformable(body.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        local = world.T@np.linalg.inv(parent)
        UsdGeom.Xformable(body).MakeMatrixXform().Set(Gf.Matrix4d(local.tolist()))
