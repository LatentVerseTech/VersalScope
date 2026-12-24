"""Run-local rigid collision import repair for GPU cloth/particle compatibility."""

from __future__ import annotations

import json
import os
from pathlib import Path

from versalscope.assets import default_clutter_collision_map, materialize_cereal_receipt


def _case_repair_source() -> str | None:
    case_path = os.environ.get("ROBODOJO_CAPABILITY_CASE_PATH")
    if not case_path:
        return None
    try:
        card = json.loads(Path(case_path).read_text(encoding="utf-8"))
        repair = card.get("collision_asset_repair")
        if not repair or not repair.get("receipt"):
            return None
        source, _, _, _ = materialize_cereal_receipt(repair["receipt"])
        return str(source.resolve())
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def apply_collision_replacement(root) -> None:
    """Load repaired GPU-compatible convex-hull collision overlays before body creation."""
    replacements = default_clutter_collision_map()
    raw = os.environ.get("ROBODOJO_RIGID_COLLISION_ASSETS")
    explicit = json.loads(raw) if raw else {}
    replacements.update(
        {str(Path(k).resolve()): str(Path(v).resolve()) for k, v in explicit.items()}
    )
    if not replacements:
        return
    authored = root.GetMetadata("references")
    references = list(authored.GetAddedOrExplicitItems()) if authored else []
    matches = [
        r
        for r in references
        if r.assetPath and str(Path(r.assetPath).resolve()) in replacements
    ]
    if not matches:
        return
    if len(references) != 1 or len(matches) != 1:
        raise ValueError("Ambiguous rigid collision replacement")
    from pxr import Sdf

    reference = matches[0]
    source = str(Path(reference.assetPath).resolve())
    if source not in explicit and source == _case_repair_source():
        return
    replacement = Path(replacements[source]).resolve()
    if not replacement.is_file():
        raise ValueError(f"Missing run-local collision asset: {replacement}")
    root.GetReferences().SetReferences(
        [Sdf.Reference(str(replacement), reference.primPath, reference.layerOffset)]
    )
    print(
        "[VersalScope rigid collision replacement] "
        + json.dumps(
            dict(wrapper=str(root.GetPath()), source=source, replacement=str(replacement))
        ),
        flush=True,
    )


def apply_native_contract(root) -> None:
    apply_collision_replacement(root)
    raw = os.environ.get("ROBODOJO_NATIVE_RIGID_CONTRACT")
    if not raw:
        return
    profile = json.loads(raw)
    if root.GetParent().GetName() not in profile["categories"]:
        return
    from versalscope.capability.rigid_asset_contract import normalize_single_root

    changed = normalize_single_root(root, profile["contract"])
    if changed:
        print(
            "[VersalScope native rigid repair] "
            + json.dumps(
                dict(
                    revision=profile["revision"],
                    wrapper=str(root.GetPath()),
                    removed_imported_body_schemas=changed,
                    source_assets_unchanged=True,
                )
            ),
            flush=True,
        )
