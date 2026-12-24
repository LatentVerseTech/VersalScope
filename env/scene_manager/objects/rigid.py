import random
from contextlib import contextmanager
from contextvars import ContextVar

from isaacsim.core.api.materials.physics_material import PhysicsMaterial
from isaacsim.core.prims import SingleGeometryPrim, SingleRigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.string import find_unique_string_name
import numpy as np
from omegaconf import DictConfig
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
import torch

from env.scene_manager.layout_manager import LayoutManager


_pose_read = ContextVar("robodojo_native_pose_read", default=None)
_pose_binding = None
_pose_generation = 0


@contextmanager
def native_pose_snapshot():
    """Share measured body poses only within a synchronous read-only call.

    Nested observers reuse the same snapshot. Nothing survives the outer
    call, so a reset, checkpoint restore or direct pose write between reads
    cannot reuse an earlier pose even when the physics clock has not advanced.
    This scope must not enclose simulation writes or application updates.
    """
    if _pose_read.get() is not None:
        yield
        return
    token = _pose_read.set({})
    try:
        yield
    finally:
        _pose_read.reset(token)


def clear_native_pose_snapshot():
    """Drop shared bindings when scene topology is reloaded or closed."""
    global _pose_binding, _pose_generation
    _pose_binding = None
    _pose_generation += 1
    current = _pose_read.get()
    if current is not None:
        current.clear()


def _snapshot_body_pose(path):
    global _pose_binding
    current = _pose_read.get()
    # Both native tensor readback backends expose this batched body view.
    # GPU physics can use CPU readback; falling back here made
    # every object allocate/query SDK pose tensors separately in each slot.
    if current is None:
        return None
    physics = SimulationManager.get_physics_sim_view()
    if physics is None:
        return None
    stamp = (physics, SimulationManager.get_num_physics_steps(),
             SimulationManager.get_simulation_time(), _pose_generation)
    if current.get("stamp") != stamp:
        binding = _pose_binding
        if (binding is None or binding[0] is not physics
                or path not in binding[2] or not binding[1].check()):
            # PhysX wildcard views do not recursively match nested USD paths.
            # Bind the real body paths once, including articulation links and
            # rigid bodies beneath referenced asset roots.
            stage = omni.usd.get_context().get_stage()
            paths = [str(prim.GetPath()) for prim in
                     Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
                     if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                     and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()]
            view = physics.create_rigid_body_view(paths)
            if not view.check():
                _pose_binding = None
                raise RuntimeError("Could not bind current native body poses")
            binding = physics, view, {p: i for i, p in enumerate(view.prim_paths)}
            _pose_binding = binding
        if path not in binding[2]:
            raise RuntimeError("Native body is absent from the live pose view: " + path)
        poses = binding[1].get_transforms()
        poses = poses.detach().cpu().numpy() if hasattr(poses, "detach") else np.asarray(poses)
        current.update(stamp=stamp, poses=poses.copy(), indices=binding[2])
    if path not in current["indices"]:
        # All declared callers are read-only. A new body within one scope
        # means its topology changed unexpectedly; never return another body.
        raise RuntimeError("Native scene topology changed during pose read: " + path)
    return current["poses"][current["indices"][path]]


def _body_pose_matrix(pose, *, normalize=False):
    matrix = Gf.Matrix4d(1.0)
    quat = Gf.Quatd(float(pose[6]), Gf.Vec3d(*map(float, pose[3:6])))
    matrix.SetRotate(quat.GetNormalized() if normalize else quat)
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))
    return matrix


def snapshot_rigid_local_pose(obj):
    """CPU equivalent of SingleRigidPrim.get_local_pose inside a read scope.

    Use the exact native body path and its authored parent frame, as the SDK
    does. Articulation roots have different path/frame semantics and retain
    their native getter.
    """
    if not obj._rigid_prim_view.is_physics_handle_valid():
        return None  # Match the SDK's pre-initialization USD fallback.
    pose = _snapshot_body_pose(obj._rigid_prim_view.prim_paths[0])
    if pose is None:
        return None
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(obj.prim.GetParent())
    # The SDK normalizes its world quaternion through scipy Rotation before
    # composing with the parent inverse; use the same rigid rotation here.
    world = _body_pose_matrix(pose, normalize=True)
    local = Gf.Transform(world * parent.GetInverse())
    quat = local.GetRotation().GetQuat()
    return (torch.tensor(list(local.GetTranslation()), dtype=torch.float32),
            torch.tensor([quat.GetReal(), *quat.GetImaginary()], dtype=torch.float32))


def native_world_transform(owner, prim):
    """Read a moving prim from PhysX while retaining its authored local geometry.

    Fabric does not write live body poses back to USD. Meshes and camera
    frames still have fixed transforms relative to their nearest rigid body;
    remove that body's USD rigid pose and apply its measured PhysX pose.
    Both USD transforms come from the same snapshot, preserving asset scale.
    """
    cache = UsdGeom.XformCache()
    authored = cache.GetLocalToWorldTransform(prim)
    if not str(SimulationManager.get_physics_sim_device()).startswith("cuda"):
        return authored
    physics = SimulationManager.get_physics_sim_view()
    if physics is None:
        return authored  # Asset construction, before native physics initialization.
    body = prim
    while body and not body.IsPseudoRoot():
        if body.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get():
            break
        body = body.GetParent()
    if not body or body.IsPseudoRoot():
        return authored  # Static head camera, fixture, or other fixed geometry.
    path = str(body.GetPath())
    pose = _snapshot_body_pose(path)
    if pose is None:
        # Unscoped callers remain live reads, including reset-time placement.
        views = getattr(owner, "_world_transform_views", None)
        if views is None:
            views = owner._world_transform_views = {}
        binding = views.get(path)
        if binding is None or binding[0] is not physics or not binding[1].check():
            view = physics.create_rigid_body_view(path)
            if not view.check():
                raise RuntimeError("Could not bind native body pose: " + path)
            views[path] = physics, view
        else:
            view = binding[1]
        pose = view.get_transforms()[0]
        pose = pose.detach().cpu().numpy() if hasattr(pose, "detach") else np.asarray(pose)
    measured = _body_pose_matrix(pose)
    body_pose = cache.GetLocalToWorldTransform(body).RemoveScaleShear()
    return authored * body_pose.GetInverse() * measured


class RigidObject(SingleRigidPrim, SingleGeometryPrim):
    """Rigid body object with physical properties and collision detection.
    Combines geometry (visual/collision) and rigid body dynamics.
    """

    def __init__(
        self,
        prim_path: str,
        usd_path: str,
        inst_config: DictConfig,
        env_origin: torch.Tensor,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
    ):
        if usd_path:
            prim = add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        else:
            prim = get_prim_at_path(prim_path)
        if not prim or not prim.IsValid():
            error_message = (
                f"Failed to load USD from {usd_path} to {prim_path}"
                if usd_path
                else f"Failed to find an existing prim at path {prim_path}"
            )
            raise RuntimeError(error_message)

        """Initialize a rigid body object with geometry and physics properties."""
        self.stage = prim.GetStage()
        self._prim_path = prim_path
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)

        self.instance_config = inst_config
        self.visual_config = self.instance_config.get("visual", {})
        self.physics_config = self.instance_config.get("physics", {})

        self.env_origin = env_origin
        if isinstance(self.env_origin, torch.Tensor):
            self.env_origin = self.env_origin.cpu().numpy().tolist()
        self.usd_path = usd_path
        self.usd_prim_path = prim_path
        self.default_pos = default_pos
        self.default_ori = default_ori
        self.scale = scale
        self.mass = min(self.physics_config.get("mass", 0.5), 0.5)
        self.visible = self.visual_config.get("visible", True)

        self.physics_material_path = find_unique_string_name(
            prim_path + "/physics_material",
            lambda x: not is_prim_path_valid(x),
        )
        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            static_friction=self.physics_config.get("static_friction", 0.6),
            dynamic_friction=self.physics_config.get("dynamic_friction", 1.5),
            restitution=self.physics_config.get("restitution", 0.0),
        )

        # Prepare before SingleRigidPrim authors a parent body: its constructor
        # may already trigger native parsing. Old/native cases remain untouched.
        from versalscope.capability.rigid_asset_contract import apply_case_contract
        from versalscope.native_rigid_import import apply_native_contract
        apply_native_contract(prim)
        apply_case_contract(prim)

        # New frozen judge packages opt in before a native constructor can
        # parse this body. Older packages retain their historical setup.
        import os
        if os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH'):
            from versalscope.capability import contact_probe
            prepare=getattr(contact_probe,'prepare_spawned_reports',None)
            if prepare is not None:
                prepare(prim)

        SingleGeometryPrim.__init__(
            self,
            prim_path=prim_path,
            name=self.instance_name,
            scale=self.scale,
            visible=self.visible,
            collision=False,
            track_contact_forces=False,
        )

        SingleRigidPrim.__init__(
            self,
            prim_path=prim_path,
            name=self.instance_name,
            translation=self.default_pos,
            orientation=self.default_ori,
            scale=self.scale,
        )
        self._default_linear_velocity = [0.0, 0.0, 0.0]
        self._default_angular_velocity = [0.0, 0.0, 0.0]

        self._setup_physics()

    def _get_object_transform(self, device=None):
        """
        Get Pose and Orientation Matrix

        Returns:
            Tuple of (obj_pos, obj_quat, device)
        """
        obj_translation, obj_orientation = self.get_local_pose()

        if device is None:
            if isinstance(obj_translation, torch.Tensor):
                device = obj_translation.device
            elif isinstance(obj_orientation, torch.Tensor):
                device = obj_orientation.device
            else:
                device = "cpu"

        if isinstance(obj_translation, torch.Tensor):
            obj_pos = obj_translation.to(dtype=torch.float32, device=device).squeeze()[:3]
        else:
            obj_pos = torch.tensor(obj_translation, dtype=torch.float32, device=device)[:3]

        if isinstance(obj_orientation, torch.Tensor):
            obj_quat = obj_orientation.to(dtype=torch.float32, device=device).squeeze()[:4]
        else:
            obj_quat = torch.tensor(obj_orientation, dtype=torch.float32, device=device)[:4]

        return obj_pos, obj_quat, device

    def _find_first_mesh_in_hierarchy(self, prim_path: str) -> str:
        start_prim = get_prim_at_path(prim_path)
        if not start_prim:
            return None
        for prim in Usd.PrimRange(start_prim):
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString
        return None

    def sample_mesh_vertices(self):
        """
        Get current mesh vertex positions for this rigid object.

        Returns (points_world, points_local, pos_world, ori_world).
        """
        mesh_path = self._find_first_mesh_in_hierarchy(self._prim_path)
        if mesh_path is None:
            return np.array([]), np.array([]), None, None

        mesh_prim = UsdGeom.Mesh.Get(self.stage, mesh_path)
        points_local = np.array(mesh_prim.GetPointsAttr().Get(), dtype=np.float32)
        world_tf = native_world_transform(self, mesh_prim.GetPrim())

        points_world = np.array(
            [list(world_tf.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))) for p in points_local],
            dtype=np.float32,
        )

        rot_quat = world_tf.ExtractRotationQuat()
        pos_world = np.array(world_tf.ExtractTranslation(), dtype=np.float32)
        ori_world = np.array([rot_quat.GetReal(), *rot_quat.GetImaginary()], dtype=np.float32)

        return points_world, points_local, pos_world, ori_world

    def get_bbox(self, is_relative=True):
        points_world, points_local, pos_world, ori_world = self.sample_mesh_vertices()

        if is_relative:
            pos = np.subtract(pos_world, self.env_origin)
        else:
            pos = pos_world
        ori = ori_world
        bbox = np.concatenate([points_local.min(axis=0), points_local.max(axis=0)])
        return pos, ori, bbox

    def hide_prim(self, prim_path: str):
        """
        Hide a prim by setting its visibility to invisible.
        This will make the prim and all its children invisible and ignored by physics.

        Args:
            prim_path: The prim path to hide
        """
        try:
            path = Sdf.Path(prim_path)
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                print(f"Warning: Invalid prim path {prim_path}")
                return

            # Set visibility to invisible
            visibility_attribute = prim.GetAttribute("visibility")
            if visibility_attribute is None:
                # Create the visibility attribute if it doesn't exist
                imageable = UsdGeom.Imageable(prim)
                if imageable:
                    imageable.MakeInvisible()
            else:
                visibility_attribute.Set("invisible")

        except Exception as e:
            print(f"Warning: Failed to hide prim {prim_path}: {e}")

    def _setup_physics(self):
        """Configure physics properties (rigid type, mass) from instance config."""
        if self.mass <= 0:
            self.mass = 0.05
        self.set_mass(self.mass)

        if self._default_linear_velocity is not None or self._default_angular_velocity is not None:
            self.set_default_state(
                linear_velocity=self._default_linear_velocity,
                angular_velocity=self._default_angular_velocity,
            )
        if self.physics_material is not None:
            self.apply_physics_material(physics_material=self.physics_material)

    def apply_saved_pose(self):
        """Apply the saved eval-layout pose and clear velocities."""
        self.set_local_pose(translation=self.default_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))
        self._apply_default_velocities()

    def relocate_offscreen(self):
        """Move this object far away so stale prims do not affect the next layout."""
        _FAR_CENTER = (100000.0, 100000.0, 100000)
        _FAR_JITTER = 1000.0
        far_pos = (
            _FAR_CENTER[0] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[1] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[2] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
        )
        self.set_local_pose(translation=far_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))
        self._apply_default_velocities()

    def initialize(self):
        self.physics_sim_view = SimulationManager.get_physics_sim_view()
        self._world_transform_views = {}
        super().initialize(physics_sim_view=self.physics_sim_view)

    def _apply_default_velocities(self):
        """Re-apply default linear/angular velocity if configured."""
        if str(self._device).startswith('cuda'):
            view = self._rigid_prim_view
            velocity = view.get_velocities().clone()
            for section, value in ((slice(0, 3), self._default_linear_velocity),
                                   (slice(3, 6), self._default_angular_velocity)):
                if value is not None:
                    velocity[:, section] = torch.as_tensor(value, device=velocity.device)
            view.set_velocities(velocity)
            return
        if self._default_linear_velocity is not None:
            self.set_linear_velocity(torch.tensor(self._default_linear_velocity))
        if self._default_angular_velocity is not None:
            self.set_angular_velocity(torch.tensor(self._default_angular_velocity))

    def destroy(self):
        self._rigid_prim_view.disable_gravities()
        self._geometry_prim_view.disable_collision()
        self._rigid_prim_view.set_visibilities([False])
        self._geometry_prim_view.set_visibilities([False])
        self.hide_prim(self._prim_path)
