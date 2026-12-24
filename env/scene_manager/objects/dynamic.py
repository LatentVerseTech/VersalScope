import random

from isaacsim.core.prims.impl.single_prim_wrapper import _SinglePrimWrapper
from isaacsim.core.prims.impl.xform_prim import XFormPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.prims import get_prim_at_path
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
import numpy as np
from omegaconf import DictConfig
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom
import torch

from env.scene_manager.layout_manager import LayoutManager


class DynamicObject(_SinglePrimWrapper):
    """USD wrapper that keeps the asset untouched apart from root xform placement."""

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
        if not usd_path:
            raise ValueError("DynamicObject requires a valid usd_path.")

        # A headless AppLauncher does not enable every asset's OmniGraph nodes.
        # Load the native family dependency BEFORE composing its USD graph;
        # otherwise IsaacConveyor is an unresolved node and the belt is still.
        if prim_path.split('/')[-2] == 'conveyor':
            from isaacsim.core.utils.extensions import enable_extension
            enable_extension('isaacsim.asset.gen.conveyor')
            enable_extension('isaacsim.core.nodes')

        prim = add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Failed to load USD from {usd_path} to {prim_path}")

        # Physics-only preparation deliberately skips rendering. A conveyor's
        # playback/render tick is therefore not its simulation clock. Reuse
        # NVIDIA's physics tick and conveyor nodes, leaving the authored belt
        # velocity, direction, collider and material unchanged.
        if prim_path.split('/')[-2] == 'conveyor':
            self._bind_conveyor_physics(prim)

        self.stage = get_current_stage()
        self._prim_path = prim_path
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        try:
            self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)
        except Exception:
            self.model_name, self.model_id = self.instance_name, None

        self.instance_config = inst_config
        self.visual_config = self.instance_config.get("visual", {})
        self.physics_config = self.instance_config.get("physics", {})
        self.env_origin = env_origin
        if isinstance(self.env_origin, torch.Tensor):
            self.env_origin = self.env_origin.detach().cpu().numpy().tolist()

        self.usd_path = usd_path
        self.usd_prim_path = prim_path
        self.default_pos = default_pos
        self.default_ori = default_ori
        self.scale = scale
        self.visible = self.visual_config.get("visible", None)

        self._backend = SimulationManager.get_backend()
        self._device = SimulationManager.get_physics_sim_device()
        self._backend_utils = SimulationManager._get_backend_utils()

        translation = self._backend_utils.expand_dims(self._backend_utils.convert(self.default_pos, self._device), 0)
        orientation = self._backend_utils.expand_dims(self._backend_utils.convert(self.default_ori, self._device), 0)
        local_scale = self._backend_utils.expand_dims(self._backend_utils.convert(self.scale, self._device), 0)
        self._xform_prim_view = XFormPrim(
            prim_paths_expr=prim_path,
            name=self.instance_name,
            translations=translation,
            orientations=orientation,
            scales=local_scale,
            reset_xform_properties=True,
        )
        super().__init__(view=self._xform_prim_view)

    @staticmethod
    def _bind_conveyor_physics(root):
        stage = root.GetStage()
        for node in Usd.PrimRange(root):
            kind = node.GetAttribute('node:type')
            if not kind or kind.Get() != 'isaacsim.asset.gen.conveyor.IsaacConveyor':
                continue
            trigger = node.GetAttribute('inputs:onStep')
            connections = trigger.GetConnections()
            if not any(stage.GetPrimAtPath(p.GetPrimPath()).GetAttribute('node:type').Get()
                       == 'omni.graph.action.OnPlaybackTick' for p in connections):
                continue  # Already driven by physics (or a custom explicit trigger).
            graph = node.GetParent().GetPath()
            clock = graph.AppendChild('ConveyorPhysicsStep')
            # Author the same USD node schema shipped with Isaac. At asset
            # composition time Kit has not instantiated its runtime graph yet.
            # Editing that graph through Controller.edit here races the parser.
            tick = stage.DefinePrim(clock, 'OmniGraphNode')
            tick.CreateAttribute('node:type', Sdf.ValueTypeNames.Token).Set(
                'isaacsim.core.nodes.OnPhysicsStep')
            tick.CreateAttribute('node:typeVersion', Sdf.ValueTypeNames.Int).Set(1)
            tick.CreateAttribute('outputs:step', Sdf.ValueTypeNames.UInt)
            tick.CreateAttribute('outputs:deltaSimulationTime', Sdf.ValueTypeNames.Double)
            tick.CreateAttribute('outputs:deltaSystemTime', Sdf.ValueTypeNames.Double)
            for name, output in (('onStep', 'step'), ('delta', 'deltaSimulationTime')):
                attribute = node.GetAttribute('inputs:'+name)
                attribute.SetConnections([clock.AppendProperty('outputs:'+output)])

    def initialize(self):
        self.physics_sim_view = SimulationManager.get_physics_sim_view()
        self._world_transform_views = {}
        super().initialize(physics_sim_view=self.physics_sim_view)

    def _find_first_mesh_in_hierarchy(self, prim_path: str) -> str | None:
        start_prim = get_prim_at_path(prim_path)
        if not start_prim:
            return None
        for prim in Usd.PrimRange(start_prim):
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString
        return None

    def sample_mesh_vertices(self):
        mesh_path = self._find_first_mesh_in_hierarchy(self._prim_path)
        if mesh_path is None:
            return np.array([]), np.array([]), None, None

        mesh_prim = UsdGeom.Mesh.Get(self.stage, mesh_path)
        points_local = np.array(mesh_prim.GetPointsAttr().Get(), dtype=np.float32)
        from env.scene_manager.objects.rigid import native_world_transform
        world_tf = native_world_transform(self, mesh_prim.GetPrim())
        points_world = np.array(
            [list(world_tf.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))) for p in points_local],
            dtype=np.float32,
        )

        rot_quat = world_tf.ExtractRotationQuat()
        pos_world = np.array(world_tf.ExtractTranslation(), dtype=np.float32)
        ori_world = np.array([rot_quat.GetReal(), *rot_quat.GetImaginary()], dtype=np.float32)

        return points_world, points_local, pos_world, ori_world

    def get_bbox(self, is_relative: bool = True):
        points_world, points_local, pos_world, ori_world = self.sample_mesh_vertices()
        if pos_world is None or ori_world is None or points_local.size == 0:
            pos_world, ori_world = self.get_world_pose()
            if isinstance(pos_world, torch.Tensor):
                pos_world = pos_world.detach().cpu().numpy()
            if isinstance(ori_world, torch.Tensor):
                ori_world = ori_world.detach().cpu().numpy()
            pos_world = np.array(pos_world, dtype=np.float32)
            ori_world = np.array(ori_world, dtype=np.float32)
            bbox = np.zeros(6, dtype=np.float32)
        else:
            bbox = np.concatenate([points_local.min(axis=0), points_local.max(axis=0)])

        pos = np.subtract(pos_world, self.env_origin) if is_relative else pos_world
        return pos, ori_world, bbox

    def apply_saved_pose(self):
        self.set_local_pose(translation=self.default_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))

    def relocate_offscreen(self):
        _FAR_CENTER = (100000.0, 100000.0, 100000.0)
        _FAR_JITTER = 1000.0
        far_pos = (
            _FAR_CENTER[0] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[1] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[2] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
        )
        self.set_local_pose(translation=far_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))
