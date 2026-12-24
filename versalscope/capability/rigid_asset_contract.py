"""Explicit single-rigid import contract; never edits source USD assets.

Isaac's bundled USD parser retains a disabled child's collider ownership.
Remove the duplicate child body schema in the composed stage instead; only
a declared rigid object with no independent/jointed child motion qualifies.
"""
import json
import os
from pathlib import Path


CONTRACT = 'single_root_v2'
COMPOSITE_CONTRACT = 'declared_rigid_v3'


def normalize_single_root(root, contract=CONTRACT):
    """Prepare a declared wrapper BEFORE its constructor authors the root body."""
    from pxr import Usd, UsdGeom, UsdPhysics, Vt
    if contract not in (CONTRACT, COMPOSITE_CONTRACT):
        raise ValueError('Unknown declared rigid import contract')
    composite = contract == COMPOSITE_CONTRACT
    body = UsdPhysics.RigidBodyAPI(root)
    if body and not body.GetRigidBodyEnabledAttr().Get():
        raise ValueError('Single-root contract refuses an explicitly disabled wrapper body')
    prims = list(Usd.PrimRange(root))
    if composite:
        # An external joint can target a child even when no Joint is authored
        # beneath this reference. Never silently freeze that degree of freedom.
        for prim in root.GetStage().TraverseAll():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            targets = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
            if prim.GetPath().HasPrefix(root.GetPath()) or any(p.HasPrefix(root.GetPath()) for p in targets):
                raise ValueError('Declared-rigid contract refuses internal or external joints')
    # Refuse to turn an intentionally independent assembly into a rigid solid.
    for prim in prims:
        if prim.IsA(UsdPhysics.Joint) or (not composite and prim.HasAPI(UsdPhysics.ArticulationRootAPI)):
            raise ValueError('Single-root contract refuses jointed/articulated assets')
        xform = UsdGeom.Xformable(prim)
        if prim != root and xform and xform.GetResetXformStack():
            raise ValueError('Single-root contract refuses independent reset-xform subtrees')
        if composite and (prim.IsInstanceProxy() or any(a.GetNumTimeSamples() for a in prim.GetAttributes())):
            raise ValueError('Declared-rigid contract refuses instance-proxy or animated subtrees')
    nested = [p for p in prims if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(nested) > 1 and not composite:
        raise ValueError('Single-root contract requires at most one imported child body')
    orphan_roots = [p for p in prims if composite and p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not nested and not orphan_roots:
        return []
    changed = [str(p.GetPath()) for p in nested]
    for prim in nested:
        if not prim.RemoveAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('Cannot remove duplicate imported body schema')
    for prim in orphan_roots:
        if not prim.RemoveAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError('Cannot remove orphan articulation schema')
    key = 'declaredRigidV3' if composite else 'singleRootV2'
    root.SetCustomDataByKey('dojoscope:' + key, Vt.StringArray(changed))
    if orphan_roots:
        root.SetCustomDataByKey('dojoscope:removedOrphanArticulations',
                               Vt.StringArray([str(p.GetPath()) for p in orphan_roots]))
    return changed


def apply_collision_overlay(root, card):
    """Explicit, separately admitted asset repair; native USD remains intact."""
    repair = card.get('collision_asset_repair')
    if repair is None:
        return
    if repair.get('version') != 'native_convex_partition_v1':
        raise ValueError('Unknown collision repair contract')
    from versalscope.assets import materialize_cereal_receipt
    source, path, expected_text, receipt = materialize_cereal_receipt(repair['receipt'])
    overlay = receipt['candidate_overlay']
    if (path == source or path.read_text(encoding='utf-8') != expected_text
            or not 0 < overlay['authorized_bound_m'] <= .000123
            or overlay['measured_max_difference_m'] > overlay['authorized_bound_m']
            or receipt['status'] != 'static_asset_queries_only'
            or not receipt['assets'] or not all(a['static_compatible'] for a in receipt['assets'])):
        raise ValueError('Missing, changed or incompatible collision repair')
    if not receipt.get('runtime_collision_certified'):
        import yaml
        policy_path = os.environ.get('ROBODOJO_POLICY_CONFIG_PATH')
        cfg = yaml.safe_load(Path(policy_path).read_text()) if policy_path else {}
        if (cfg.get('policy_name') not in ('BenchmarkReplayWitness','BenchmarkHemWitness') or
                cfg.get('evaluation_role') != 'benchmark_qualification_witness_not_model'):
            raise ValueError('Unqualified collision repair cannot enter a learned-model evaluation')
    authored = root.GetMetadata('references')
    references = list(authored.GetAddedOrExplicitItems()) if authored else []
    matches = [r for r in references if r.assetPath and Path(r.assetPath).resolve() == source]
    if not matches:
        return
    if len(references) != 1 or len(matches) != 1:
        raise ValueError('Refuse ambiguous layered rigid references')
    from pxr import Sdf
    original = matches[0]
    root.GetReferences().SetReferences([Sdf.Reference(str(path), original.primPath, original.layerOffset)])
    print('[DojoScope collision repair] ' + json.dumps(dict(
        version=repair['version'], wrapper=str(root.GetPath()), source=str(source),
        overlay=str(path), receipt=str(receipt_path),
        max_difference_m=overlay['measured_max_difference_m'], native_asset_modified=False)), flush=True)


def apply_case_contract(root):
    path = os.environ.get('ROBODOJO_CAPABILITY_CASE_PATH')
    if not path:
        return
    card = json.loads(Path(path).read_text())
    apply_collision_overlay(root, card)
    contract = card.get('rigid_body_contract', 'strict')
    if contract == 'strict':
        return
    if contract not in (CONTRACT, COMPOSITE_CONTRACT):
        raise ValueError('Unknown benchmark rigid-body contract: ' + str(contract))
    changed = normalize_single_root(root, contract)
    if changed:
        print('[DojoScope ' + contract + '] ' + json.dumps(dict(
            wrapper=str(root.GetPath()), removed_imported_body_schemas=changed,
            removed_orphan_articulations=list(root.GetCustomDataByKey('dojoscope:removedOrphanArticulations') or []),
            source_assets_unchanged=True)), flush=True)
