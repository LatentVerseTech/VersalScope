"""Opt-in startup audit of static contact settings, never object state."""
import os
import math
from pathlib import Path


def json_setting(value):
    # PhysX schemas use +/-inf sentinels for some automatic defaults.
    # Keep them explicit, without emitting invalid JSON or treating them as 0.
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


def write_runtime_settings(stage):
    output = os.environ.get("ROBODOJO_WUJI_SETTINGS_AUDIT")
    if not output or Path(output).exists():
        return
    from pxr import Usd, UsdPhysics, UsdShade
    from utils.wuji_control_receipt import atomic_json

    records = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        pad = "tip_sensor_frame" in path and prim.HasAPI(UsdPhysics.CollisionAPI)
        table = "table" in path.lower() and prim.HasAPI(UsdPhysics.CollisionAPI)
        particle = "garment_particle_system" in path or path.endswith("/particle_material")
        if not (pad or table or particle):
            continue
        attributes = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if (name.startswith(("physx", "physics:")) or (particle and name in {
                "contactOffset", "restOffset", "particleContactOffset", "solidRestOffset", "fluidRestOffset",
                "solverPositionIterationCount", "enableCCD", "particleSystemEnabled",
                "nonParticleCollisionEnabled", "globalSelfCollisionEnabled", "maxVelocity"})) and name not in {
                "physxParticle:particleGroup", "physxParticle:simulationPoints"}:
                value = attr.Get()
                # No transforms, positions, particle arrays, velocities or contacts.
                if isinstance(value, (str, int, float, bool)) or value is None:
                    attributes[name] = json_setting(value)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")
        material_values = {}
        if material:
            for attr in material.GetPrim().GetAttributes():
                if attr.GetName().startswith(("physx", "physics:")):
                    value = attr.Get()
                    if isinstance(value, (str, int, float, bool)) or value is None:
                        material_values[attr.GetName()] = json_setting(value)
        records.append({"path": path, "kind": "pad" if pad else "table" if table else "particle",
                        "attributes": attributes, "physics_material": str(material.GetPath()) if material else None,
                        "material_attributes": material_values})
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, {"scope": "Startup composed-stage static settings only; no cloth/object state, forces, reward or camera calibration. Defaults may be unresolved without an authored PhysX API.",
                         "records": records})
