"""Apply authored USD visual materials to imported Tianji Marvin articulations."""

from __future__ import annotations


def surface(name, rgb, metallic, roughness):
    return f'''def Material "{name}" {{
 token outputs:surface.connect = <{name}/Shader.outputs:surface>
 def Shader "Shader" {{
  uniform token info:id = "UsdPreviewSurface"
  color3f inputs:diffuseColor = {tuple(float(v) for v in rgb)}
  float inputs:metallic = {metallic}
  float inputs:roughness = {roughness}
  token outputs:surface
 }}
}}\n'''


def apply_visuals(stage, robot_root, side):
    """Replace only visual descendants after fixed-link merging."""
    from pxr import Usd, UsdGeom, UsdShade
    from versalscope.tianji_description import description

    records = description()["arms"][side]["visuals"]
    root = stage.GetPrimAtPath(robot_root)
    for link in root.GetChildren():
        visual = link.GetChild("visuals")
        if visual:
            visual.SetInstanceable(False)
            for prim in Usd.PrimRange(visual):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
    replaced = []
    for prim in list(Usd.PrimRange(root)):
        path = str(prim.GetPath())
        if "/visuals/" not in path or prim.GetName() not in records:
            continue
        if any(path.startswith(parent + "/") for parent in replaced):
            continue
        ancestor = prim
        while ancestor and (
            "/visuals/" in str(ancestor.GetPath()) or ancestor.GetName() == "visuals"
        ):
            UsdShade.MaterialBindingAPI(ancestor).UnbindAllBindings()
            ancestor = ancestor.GetParent()
        for child in prim.GetChildren():
            if child.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(child).MakeInvisible()
        material = stage.DefinePrim(path + "/authored_materials", "Xform")
        material.GetReferences().AddReference(records[prim.GetName()])
        replaced.append(path)
