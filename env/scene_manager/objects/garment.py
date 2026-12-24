from isaacsim.core.api.materials.particle_material import ParticleMaterial
from isaacsim.core.api.materials.preview_surface import PreviewSurface
from isaacsim.core.prims import SingleClothPrim, SingleParticleSystem
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.utils.prims as prims_utils
from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.string import find_unique_string_name
import numpy as np
from omegaconf import DictConfig
import omni.kit.commands
from pxr import Usd, UsdGeom, UsdShade, Vt
import torch


class GarmentObject(SingleClothPrim):
    """
    GarmentObject class that wraps the Isaac Sim SingleCloth prim functionality.
    This class inherits from the Isaac Sim SingleClothPrim class and can be extended
    to add custom garment-specific behaviors.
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
        primitive_type: str = None,
    ):
        """
        Initialize the GarmentObject with position, orientation, and configuration.

        Args:
            prim_path: Path to the prim in the stage
            usd_path: Path to the USD asset file for this object
            inst_config: Configuration dictionary containing object properties
            env_origin: Origin position of the environment
            primitive_type: Type of primitive (only 'Plane' is supported)
        """
        if primitive_type is not None and primitive_type != "Plane":
            raise ValueError(
                f"GarmentObject '{prim_path}' only supports the 'Plane' primitive type, but received '{primitive_type}'"
            )

        # Parse prim path components
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        self.env_name = prim_path_parts[-4]

        # Configuration setup
        self.primitive_type = primitive_type
        self.instance_config = inst_config
        self.stage = get_current_stage()
        self._current_color = None

        self.visual_cfg = self.instance_config.get("visual", {})
        self.physics_cfg = self.instance_config.get("physics", {})

        # Component-specific configurations
        self.inst_garment_cfg = self.physics_cfg.get("garment_config", {})
        self.inst_particle_material_cfg = self.physics_cfg.get("particle_material", {})
        self.inst_particle_system_cfg = self.physics_cfg.get("particle_system", {})

        # USD path configurations
        self.usd_prim_path = prim_path
        self.usd_path = usd_path

        # Initial pose calculation
        self.env_origin = env_origin.detach().cpu().numpy()
        env_id = self._extract_env_id_from_prim_path()
        if env_id is None:
            raise ValueError(f"Could not extract env_id from prim path: {self.usd_prim_path}")
        self.init_pos = default_pos
        self.init_ori = default_ori
        self.init_scale = scale

        if usd_path:
            add_reference_to_stage(usd_path=usd_path, prim_path=self.usd_prim_path)
            self.mesh_prim_path = self._find_first_mesh_in_hierarchy(self.usd_prim_path)
            if self.mesh_prim_path is None:
                raise RuntimeError(
                    f"Could not find a UsdGeom.Mesh prim under the referenced asset at {self.usd_prim_path}"
                )
        else:
            self.mesh_prim_path = self.usd_prim_path

        # Setup particle system
        interaction_flag = self.instance_config.get("interaction_with_fluid", False)
        if interaction_flag:
            self.particle_system_path = f"/Particle_Attribute/{self.env_name}/particle_system"
        else:
            self.particle_system_path = f"/Particle_Attribute/{self.env_name}/garment_particle_system"

        # Initialize or reuse particle system
        if is_prim_path_valid(self.particle_system_path):
            self.particle_system = SingleParticleSystem(prim_path=self.particle_system_path)
        else:
            self.particle_system = SingleParticleSystem(
                prim_path=self.particle_system_path,
                particle_system_enabled=self.inst_particle_system_cfg.get("particle_system_enabled", True),
                enable_ccd=self.inst_particle_system_cfg.get("enable_ccd", True),
                solver_position_iteration_count=self.inst_particle_system_cfg.get(
                    "solver_position_iteration_count", 16
                ),
                max_depenetration_velocity=self.inst_particle_system_cfg.get("max_depenetration_velocity", None),
                global_self_collision_enabled=self.inst_particle_system_cfg.get("global_self_collision_enabled", True),
                non_particle_collision_enabled=self.inst_particle_system_cfg.get(
                    "non_particle_collision_enabled", True
                ),
                contact_offset=self.inst_particle_system_cfg.get("contact_offset", 0.01),
                rest_offset=self.inst_particle_system_cfg.get("rest_offset", 0.0075),
                particle_contact_offset=self.inst_particle_system_cfg.get("particle_contact_offset", 0.01),
                fluid_rest_offset=self.inst_particle_system_cfg.get("fluid_rest_offset", 0.0075),
                solid_rest_offset=self.inst_particle_system_cfg.get("solid_rest_offset", 0.0075),
                wind=self.inst_particle_system_cfg.get("wind", None),
                max_neighborhood=self.inst_particle_system_cfg.get("max_neighborhood", None),
                max_velocity=self.inst_particle_system_cfg.get("max_velocity", None),
            )

        # Setup particle material
        self.particle_material_path = find_unique_string_name(
            self.usd_prim_path + "/particle_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        self.particle_material = ParticleMaterial(
            prim_path=self.particle_material_path,
            adhesion=self.inst_particle_material_cfg.get("adhesion", 0.1),
            adhesion_offset_scale=self.inst_particle_material_cfg.get("adhesion_offset_scale", 0.0),
            cohesion=self.inst_particle_material_cfg.get("cohesion", 0.0),
            particle_adhesion_scale=self.inst_particle_material_cfg.get("particle_adhesion_scale", 0.5),
            particle_friction_scale=self.inst_particle_material_cfg.get("particle_friction_scale", 0.5),
            drag=self.inst_particle_material_cfg.get("drag", 0.0),
            lift=self.inst_particle_material_cfg.get("lift", 0.0),
            friction=self.inst_particle_material_cfg.get("friction", 10.0),
            damping=self.inst_particle_material_cfg.get("damping", 0.0),
            gravity_scale=self.inst_particle_material_cfg.get("gravity_scale", 1.0),
            viscosity=self.inst_particle_material_cfg.get("viscosity", None),
            vorticity_confinement=self.inst_particle_material_cfg.get("vorticity_confinement", None),
            surface_tension=self.inst_particle_material_cfg.get("surface_tension", None),
        )
        super().__init__(
            name=self.usd_prim_path,
            scale=self.init_scale,
            prim_path=self.mesh_prim_path,
            particle_system=self.particle_system,
            particle_material=self.particle_material,
            particle_mass=float(self.inst_garment_cfg.get("particle_mass", 1e-2)),
            self_collision=self.inst_garment_cfg.get("self_collision", True),
            self_collision_filter=self.inst_garment_cfg.get("self_collision_filter", True),
            stretch_stiffness=float(self.inst_garment_cfg.get("stretch_stiffness", 1e8)),
            bend_stiffness=float(self.inst_garment_cfg.get("bend_stiffness", 1000.0)),
            shear_stiffness=float(self.inst_garment_cfg.get("shear_stiffness", 1000.0)),
            spring_damping=float(self.inst_garment_cfg.get("spring_damping", 10.0)),
        )

        # --- Visual Material and Visibility Setup ---
        # Set visibility based on config. self.prim is available from SingleClothPrim.
        visible = self.visual_cfg.get("visible", True)
        if not visible:
            imageable = UsdGeom.Imageable(self.prim)
            imageable.MakeInvisible()

        self._current_color = self.visual_cfg.get("color", None)
        if self._current_color is not None:
            self._apply_color_material(self._current_color)
        else:
            self.visual_usd_path = self.visual_cfg.get("visual_usd_path", None)
            if self.visual_usd_path:
                self._apply_visual_material(self.visual_usd_path)

        # Set initial pose
        self.set_world_pose(position=self.init_pos, orientation=self.init_ori)
        if str(self._device).startswith('cuda'):
            # Preserve the authored material shape before the first physics
            # tick; a later initialize() must not redefine a folded rest shape.
            self.initial_points_positions = self._local_mesh_points()
            self._create_gpu_render_mesh()

    def _create_gpu_render_mesh(self):
        """Display measured GPU cloth without authoring into its solver mesh.

        PhysX direct-GPU mode does not write PBD cloth vertices back to USD.
        A child mesh shares the original transform, material and UVs, but has
        no physics API. Only this display mesh receives measured vertices.
        """
        source = self._prim
        mesh = UsdGeom.Mesh.Define(self.stage, source.GetPath().AppendChild('particle_visual'))
        visual = mesh.GetPrim()
        names = set(UsdGeom.Mesh.GetSchemaAttributeNames(False)) | {'doubleSided', 'orientation'}
        for attr in source.GetAttributes():
            if attr.GetName() not in names and not attr.GetName().startswith('primvars:'):
                continue
            value = attr.Get()
            if value is None:
                continue
            target = visual.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=False)
            target.Set(value)
            for field in ('interpolation', 'elementSize'):
                if attr.HasMetadata(field):
                    target.SetMetadata(field, attr.GetMetadata(field))
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(source)):
            child = UsdGeom.Subset.Define(self.stage, visual.GetPath().AppendChild(subset.GetPrim().GetName()))
            for attr in subset.GetPrim().GetAttributes():
                value = attr.Get()
                if value is not None:
                    child.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=False).Set(value)
            material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            if material:
                UsdShade.MaterialBindingAPI.Apply(child.GetPrim()).Bind(material)
        # Keep the physics mesh and its APIs intact. Purpose affects drawing,
        # not collisions; the child explicitly opts back into camera rendering.
        UsdGeom.Imageable(source).CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.render)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(self.initial_points_positions))
        self._render_mesh = mesh

    def sync_render_mesh(self):
        """One measured snapshot per physics tick, shared with observations."""
        mesh = getattr(self, '_render_mesh', None)
        if mesh is None or not self._cloth_prim_view.is_physics_handle_valid():
            return
        sample = self.sample_mesh_vertices()
        if getattr(self, '_render_sample', None) is sample:
            return
        points = np.asarray(sample[1], dtype=np.float32)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.stack((points.min(axis=0), points.max(axis=0)))))
        self._render_sample = sample

    def _apply_color_material(self, color):
        """Creates or updates the PreviewSurface material with the specified color."""
        material_path = find_unique_string_name(
            initial_name=f"{self.usd_prim_path}/Looks/color_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        material_prim = get_prim_at_path(material_path)
        if not material_prim:
            material = PreviewSurface(
                prim_path=material_path, color=torch.tensor(color),
                roughness=self.visual_cfg.get("roughness", None),
            )
            # Bind the new material to the geometry prim and its submeshes
            omni.kit.commands.execute(
                "BindMaterialCommand",
                prim_path=self.mesh_prim_path,  # Bind to the mesh prim
                material_path=material_path,
                strength=UsdShade.Tokens.strongerThanDescendants,
            )
            # Also bind to submeshes if they exist
            mesh_prim_to_bind = prims_utils.get_prim_at_path(self.mesh_prim_path)
            if mesh_prim_to_bind:
                garment_submesh = prims_utils.get_prim_children(mesh_prim_to_bind)
                if len(garment_submesh) > 0:
                    for sub_prim in garment_submesh:
                        if sub_prim.IsA(UsdGeom.Gprim):
                            omni.kit.commands.execute(
                                "BindMaterialCommand",
                                prim_path=sub_prim.GetPath(),
                                material_path=material_path,
                                strength=UsdShade.Tokens.strongerThanDescendants,
                            )
        else:
            material = PreviewSurface(prim_path=material_path)
            material.set_color(np.array(color))

    def _find_first_mesh_in_hierarchy(self, prim_path: str) -> str:
        """Recursively searches for the first prim of type UsdGeom.Mesh under the given path."""
        start_prim = get_prim_at_path(prim_path)
        if not start_prim:
            return None

        for prim in Usd.PrimRange(start_prim):
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString

        return None

    def initialize(self):
        """
        Initialize the object by capturing initial particle information
        and setting up initial state.
        """
        self._get_initial_info()

    def reset(self):
        """
        Perform reset by restoring initial particle positions and setting new pose using LayoutManager.

        Args:
            soft: If True, use alternate reset ranges; otherwise use initial ranges
        """
        self._mesh_sample = None
        # Reset particle positions first
        if self._device == "cpu":
            self._prim.GetAttribute("points").Set(Vt.Vec3fArray.FromNumpy(self.initial_points_positions))
        else:
            points = self.transform_points(self._initial_particle_positions,
                np.asarray(self.init_pos)+self.env_origin, np.asarray(self.init_ori), np.asarray(self.init_scale))
            positions = torch.as_tensor(points, dtype=torch.float32, device=self._device).unsqueeze(0)
            self._cloth_prim_view.set_world_positions(positions)
            self._cloth_prim_view.set_velocities(torch.zeros_like(positions))

    def apply_saved_pose(self):
        position = self.init_pos
        orientation = self.init_ori
        scale = self.init_scale

        position = np.array(position, dtype=np.float32) + self.env_origin
        self.set_world_pose(position, orientation)
        if hasattr(self, "set_local_scale"):
            self.set_local_scale(scale)
        self.reset()

    def set_world_pose(self, *args, **kwargs):
        self._mesh_sample = None
        return super().set_world_pose(*args, **kwargs)

    def set_local_pose(self, *args, **kwargs):
        self._mesh_sample = None
        return super().set_local_pose(*args, **kwargs)

    def set_local_scale(self, *args, **kwargs):
        self._mesh_sample = None
        return super().set_local_scale(*args, **kwargs)

    def _local_mesh_points(self):
        """Read the USD array in bulk; avoid torch.tensor(Vt.Vec3fArray)."""
        points = self._prim.GetAttribute("points").Get()
        if points is None:
            raise ValueError(f"The prim {self.name} does not have points attribute.")
        return np.asarray(points, dtype=np.float32).copy()

    def sample_mesh_vertices(self):
        """Share one measured mesh snapshot within the same physics step."""
        stamp = (SimulationManager.get_num_physics_steps(), SimulationManager.get_simulation_time())
        cached = getattr(self, "_mesh_sample", None)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        if self._device == "cpu":
            pos_world, ori_world = self.get_world_pose()
            scale_world = self.get_world_scale()
            mesh_points = self._local_mesh_points()
            transformed_mesh_points = self.transform_points(
                mesh_points,
                pos_world.detach().cpu().numpy(),
                ori_world.detach().cpu().numpy(),
                scale_world.detach().cpu().numpy(),
            )
        else:
            particles = self._cloth_prim_view.get_world_positions().squeeze(0)
            # Functional landmark IDs refer to authored mesh vertices, not
            # the welded particle indices used by the PhysX tensor API.
            transformed_mesh_points = particles[self._mesh_to_particle].detach().cpu().numpy()
            # Native landmark predicates still project against the garment's
            # authored root axes; GPU particle positions do not replace them.
            pos_world, ori_world = self.get_world_pose()
            mesh_points = ((transformed_mesh_points - pos_world.detach().cpu().numpy())
                           @ quat_to_rot_matrix(ori_world.detach().cpu().numpy())
                           / self.get_world_scale().detach().cpu().numpy())

        result = transformed_mesh_points, mesh_points, pos_world, ori_world
        self._mesh_sample = (stamp, result)
        return result

    def _apply_visual_material(self, material_path: str):
        """Apply a visual material to the garment mesh."""
        self.visual_material_path = find_unique_string_name(
            self.usd_prim_path + "/Looks/visual_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )

        add_reference_to_stage(usd_path=material_path, prim_path=self.visual_material_path)

        self.visual_material_prim = prims_utils.get_prim_at_path(self.visual_material_path)
        # Check if visual_material_prim is valid and has children
        if not self.visual_material_prim or not self.visual_material_prim.IsValid():
            print(f"Warning: Could not get valid prim at {self.visual_material_path}")
            return
        children = prims_utils.get_prim_children(self.visual_material_prim)
        if not children:
            print(f"Warning: Material prim at {self.visual_material_path} has no children.")
            return

        self.material_prim = children[0]
        self.material_prim_path = self.material_prim.GetPath()
        self.visual_material = PreviewSurface(self.material_prim_path)

        mesh_prim_to_bind = prims_utils.get_prim_at_path(self.mesh_prim_path)
        if not mesh_prim_to_bind:
            print(f"Warning: Could not find mesh prim at {self.mesh_prim_path} to bind material.")
            return

        # Apply material to main mesh with strongerThanDescendants
        omni.kit.commands.execute(
            "BindMaterialCommand",
            prim_path=self.mesh_prim_path,
            material_path=self.material_prim_path,
            strength=UsdShade.Tokens.strongerThanDescendants,
        )

        # Apply material to submeshes if any, also with strongerThanDescendants
        garment_submesh = prims_utils.get_prim_children(mesh_prim_to_bind)
        if len(garment_submesh) > 0:
            for prim in garment_submesh:
                if prim.IsA(UsdGeom.Gprim):
                    omni.kit.commands.execute(
                        "BindMaterialCommand",
                        prim_path=prim.GetPath(),
                        material_path=self.material_prim_path,
                        strength=UsdShade.Tokens.strongerThanDescendants,
                    )

    def _extract_env_id_from_prim_path(self):
        """get env_id from prim_path"""
        try:
            parts = self.usd_prim_path.split("/")
            for part in parts:
                if part.startswith("env_"):
                    return int(part.split("_")[1])
        except (ValueError, IndexError):
            pass
        return None

    def _get_initial_info(self):
        """Capture initial particle positions for reset functionality."""
        self._mesh_sample = None
        self._render_sample = None
        if self._device == "cpu":
            self.initial_points_positions = self._local_mesh_points()
        else:
            self.physics_sim_view = SimulationManager.get_physics_sim_view()
            self._cloth_prim_view.initialize(self.physics_sim_view)
            # Cooking welds coincident mesh vertices. Use its exact mapping in
            # both directions; do not truncate particles, disable welding, or
            # use an already deformed simulation state as the reset shape.
            to_orig = self._prim.GetAttribute("physxParticle:weldedVerticesRemapToOrig").Get()
            to_weld = self._prim.GetAttribute("physxParticle:weldedVerticesRemapToWeld").Get()
            if to_orig is not None and len(to_orig):
                self._initial_particle_positions = self.initial_points_positions[np.asarray(to_orig)]
                self._mesh_to_particle = torch.as_tensor(np.asarray(to_weld, dtype=np.int64).copy(),
                                                        device=self._device)
            else:
                self._initial_particle_positions = self.initial_points_positions
                self._mesh_to_particle = torch.arange(len(self.initial_points_positions), device=self._device)

    def transform_points(self, points, pos, ori, scale):
        """
        Transform local points to world space using position, orientation, and scale.

        Args:
            points: (N, 3) array of local points
            pos: (3,) position vector
            ori: (4,) quaternion orientation
            scale: Scale factor (numpy array)

        Returns:
            (N, 3) array of transformed points in world space
        """
        ori_matrix = quat_to_rot_matrix(ori)  # Expects numpy array, returns numpy array
        scaled_points = points * scale  # element-wise multiplication if scale is numpy array
        transformed_points = scaled_points @ ori_matrix.T + pos
        return transformed_points

    def get_state(self, is_relative: bool = False) -> dict[str, torch.Tensor]:
        """Return root pose [pos(3), quat(4)] for layout/reward queries."""
        try:
            pos_world, ori_world = self.get_world_pose()

            # Convert to tensors
            if isinstance(pos_world, np.ndarray):
                pos_tensor = torch.tensor(pos_world, dtype=torch.float32)
            elif isinstance(pos_world, torch.Tensor):
                pos_tensor = pos_world.clone().detach().to(dtype=torch.float32)
            else:
                pos_tensor = torch.tensor(pos_world, dtype=torch.float32)

            if isinstance(ori_world, np.ndarray):
                ori_tensor = torch.tensor(ori_world, dtype=torch.float32)
            elif isinstance(ori_world, torch.Tensor):
                ori_tensor = ori_world.clone().detach().to(dtype=torch.float32)
            else:
                ori_tensor = torch.tensor(ori_world, dtype=torch.float32)

            # Ensure correct shapes
            if pos_tensor.ndim == 0:
                pos_tensor = pos_tensor.unsqueeze(0)
            if pos_tensor.shape[0] < 3:
                pos_tensor = torch.cat(
                    [
                        pos_tensor,
                        torch.zeros(3 - pos_tensor.shape[0], dtype=torch.float32),
                    ]
                )
            pos_tensor = pos_tensor[:3]  # Take only first 3 elements

            if ori_tensor.ndim == 0:
                ori_tensor = ori_tensor.unsqueeze(0)
            if ori_tensor.shape[0] < 4:
                ori_tensor = torch.cat(
                    [
                        ori_tensor,
                        torch.zeros(4 - ori_tensor.shape[0], dtype=torch.float32),
                    ]
                )
            ori_tensor = ori_tensor[:4]  # Take only first 4 elements

            # Combine position and orientation into root_pose [pos(3), quat(4)]
            root_pose = torch.cat([pos_tensor, ori_tensor])

            # Apply relative transformation if needed
            if is_relative and hasattr(self, "env_origin"):
                env_origin_tensor = (
                    torch.tensor(self.env_origin, dtype=torch.float32, device=root_pose.device)
                    if isinstance(self.env_origin, np.ndarray)
                    else self.env_origin
                )
                if env_origin_tensor.dim() == 0:
                    env_origin_tensor = env_origin_tensor.unsqueeze(0)
                if env_origin_tensor.shape[0] < 3:
                    env_origin_tensor = torch.cat(
                        [
                            env_origin_tensor,
                            torch.zeros(
                                3 - env_origin_tensor.shape[0],
                                device=env_origin_tensor.device,
                                dtype=torch.float32,
                            ),
                        ]
                    )
                root_pose[:3] -= env_origin_tensor[:3]
        except (AttributeError, RuntimeError, Exception):
            # If get_world_pose fails, return zeros
            root_pose = torch.zeros(7, dtype=torch.float32)

        return {"root_pose": root_pose}
