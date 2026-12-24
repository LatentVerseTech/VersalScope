"""Appearance-only fixes for the composed Rizon4 + WUJI articulation."""
from __future__ import annotations


def apply_rizon_wuji_materials(stage, robot_root: str) -> dict[str, int]:
    """Bind on visual geometry; leave colliders, drives and physics materials intact.

    The URDF importer gives STL meshes a white descendant DefaultMaterial,
    overriding WUJI's inline URDF palette. Rizon OBJ material subsets retain
    the vendor's cover/robot split. Only visual instances are expanded when
    their subset bindings need an override.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    root = stage.GetPrimAtPath(robot_root)
    if not root.IsValid():
        raise ValueError(f"Robot root missing: {robot_root}")
    palette = {
        # Linear RGB, with metal/plastic/rubber distinguished by reflectance.
        "arm_cover": ((0.62, 0.64, 0.66), 0.05, 0.40),
        "arm_metal": ((0.24, 0.26, 0.29), 0.75, 0.32),
        "arm_ring": ((0.025, 0.028, 0.032), 0.0, 0.55),
        "hand_metal": ((0.28, 0.30, 0.33), 0.80, 0.33),
        "hand_joint": ((0.025, 0.030, 0.035), 0.15, 0.48),
        "hand_pad": ((0.012, 0.015, 0.019), 0.0, 0.85),
    }
    materials = {}
    for name, (rgb, metallic, roughness) in palette.items():
        path = f"/World/Looks/rizon_wuji/{name}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material

    counts = {name: 0 for name in palette}

    def bind(prim, name):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            materials[name], bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
        counts[name] += 1

    for link in root.GetChildren():
        visual = link.GetChild("visuals")
        if not visual.IsValid():
            continue
        name = link.GetName()
        if name.startswith(("l_", "r_")):
            if name.endswith("tip_sensor_frame"):
                material_name = "hand_pad"
            elif name.endswith(("mount", "proximal_abd")):
                material_name = "hand_joint"
            else:
                material_name = "hand_metal"
            bind(visual, material_name)
            continue
        # Material subsets live beneath the visual instance. Expand only this
        # branch so they can be rebound without touching collision instances.
        visual.SetInstanceable(False)
        for prim in list(Usd.PrimRange(visual)):
            if prim.IsInstance():
                prim.SetInstanceable(False)
        for prim in Usd.PrimRange(visual):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                continue
            old = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if not old:
                continue  # multi-material mesh: preserve its subset split
            material_name = "arm_cover" if old.GetPrim().GetName() == "cover" else "arm_metal"
            if "/ring/" in str(prim.GetPath()):
                material_name = "arm_ring"
            bind(prim, material_name)
    return counts
