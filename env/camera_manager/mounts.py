"""Apply local camera offsets together with explicitly bound camera housings.

Bindings name camera housings, never task targets or articulated robot links.
Keep the pole/robot fixed; move the optical housing with its sensor instead of
leaving the old opaque housing in front of the relocated optical centre.
"""
import numpy as np
import transforms3d as t3d
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

from env.camera_manager.installation import pose_array


class CameraMounts:
    def __init__(self, env, names, env_id=None):
        if env_id is None and not hasattr(env, 'env_index') and env.num_envs != 1:
            raise ValueError('Camera mounts require an explicit environment slot or env_id')
        self.env_id = int(getattr(env, 'env_index', 0) if env_id is None else env_id)
        env = getattr(env, 'native_env', env)
        self.manager = env.camera_manager
        self.stage = env.stage
        self.mounts = {}
        self.nominal_shapes = []
        layout = env.scene_manager.layout_manager
        for name in names:
            index = self.manager.camera_names[self.env_id].index(name)
            camera = self.manager.cameras_xform[self.env_id][index]
            p, q = (pose_array(value).copy() for value in camera.get_local_pose())
            prim = self.stage.GetPrimAtPath(self.manager.cameras_xform_path[self.env_id][index])
            world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            visuals = []
            binding = self.manager.camera_config_by_env[self.env_id][name].camera.get('visual_mount', None)
            if binding:
                if binding.get('mount_relative', False):
                    # These meshes stay children of the original wrist link;
                    # PhysX continues to carry them with the arm.
                    root = str(prim.GetParent().GetPath())
                else:
                    instance = layout.get_instance_name(self.env_id, binding['scene_label'])
                    obj = layout.get_scene_object(self.env_id, instance) if instance else None
                    if obj is None:
                        raise ValueError(f'Missing camera fixture: {binding["scene_label"]}')
                    root = obj.usd_prim_path
                for relative in binding['prims']:
                    visual = self.stage.GetPrimAtPath(root + '/' + relative)
                    if not visual:
                        raise ValueError(f'Missing camera housing: {relative}')
                    # Housing shapes may move relative to their parent body;
                    # never move a rigid link or edit articulation joint frames.
                    for child in Usd.PrimRange(visual):
                        if child.HasAPI(UsdPhysics.RigidBodyAPI):
                            raise ValueError('Camera visual binding cannot move rigid bodies')
                    visuals.append((visual, UsdGeom.Xformable(visual).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
                    self.nominal_shapes.append((visual, UsdGeom.Xformable(visual).GetLocalTransformation()))
            self.mounts[name] = (index, camera, prim, p, q, world, visuals)

    def restore(self):
        """Undo installation edits before the next episode begins settling."""
        for visual, local in self.nominal_shapes:
            if visual.IsValid():
                UsdGeom.Xformable(visual).MakeMatrixXform().Set(local)
        for index, camera, prim, p, q, _, _ in self.mounts.values():
            if prim.IsValid():
                camera.set_local_pose(p, q)
                self.manager.camera_poses[self.env_id][index] = tuple(pose_array(v) for v in camera.get_local_pose())

    def apply(self, deltas):
        records = {}
        for name, (index, camera, prim, p, q, old_world, visuals) in self.mounts.items():
            delta = deltas.get(name, dict(translation_m=[0., 0., 0.], rotation_vector_deg=[0., 0., 0.]))
            r = t3d.quaternions.quat2mat(q)
            new_p = p + r @ np.asarray(delta['translation_m'])
            new_q = t3d.quaternions.mat2quat(r @ Rotation.from_rotvec(np.deg2rad(delta['rotation_vector_deg'])).as_matrix())
            camera.set_local_pose(new_p, new_q)
            self.manager.camera_poses[self.env_id][index] = tuple(pose_array(v) for v in camera.get_local_pose())
            new_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            # USD/Gf uses row-vector transforms.
            world_delta = old_world.GetInverse() * new_world
            for visual, nominal_world in visuals:
                parent_world = UsdGeom.Xformable(visual.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                local = nominal_world * world_delta * parent_world.GetInverse()
                UsdGeom.Xformable(visual).MakeMatrixXform().Set(local)
            records[name] = dict(nominal_local_pose=[*p.tolist(), *q.tolist()],
                applied_local_pose=[*new_p.tolist(), *new_q.tolist()], delta=delta,
                visual_mounts=[str(v.GetPath()) for v, _ in visuals])
        return records
