"""Portable simulator asset profile resolver and USDA overlay renderer.

Large external robot/object binaries (RoboDojo Assets, Franka Robotiq 2F-85 USD,
Tianji Marvin USD) are stored outside git. Lightweight USDA physics overlays
ship as templates inside each suite and are materialized into VERSALSCOPE_CACHE_DIR
pointing at the user's configured asset directories.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from versalscope.paths import (
    assets_dir,
    cache_dir,
    franka_robotiq_usd,
    resolve_suite_file,
    suites_dir,
    tianji_asset_dir,
)


def _write_if_changed(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.pending")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return path


def _template_tokens(
    *,
    assets_root: Path | None = None,
    franka_usd: Path | None = None,
    tianji_dir: Path | None = None,
) -> dict[str, str]:
    a_root = (assets_root or assets_dir()).resolve()
    f_usd = (franka_usd or franka_robotiq_usd()).resolve()
    t_dir = (tianji_dir or tianji_asset_dir()).resolve()
    return {
        "${ASSETS_DIR}": str(a_root),
        "${FRANKA_ROBOTIQ_USD}": str(f_usd),
        "${TIANJI_ASSET_DIR}": str(t_dir),
        "${TIANJI_BASE_USD_LEFT}": str(t_dir / "usd" / "left" / "tianji_marvin.usd"),
        "${TIANJI_BASE_USD_RIGHT}": str(t_dir / "usd" / "right" / "tianji_marvin.usd"),
    }


def render_template_text(
    template_text: str,
    *,
    assets_root: Path | None = None,
    franka_usd: Path | None = None,
    tianji_dir: Path | None = None,
) -> str:
    text = template_text
    for token, value in _template_tokens(
        assets_root=assets_root, franka_usd=franka_usd, tianji_dir=tianji_dir
    ).items():
        text = text.replace(token, value)
    return text


def render_usda_template(
    template_path: Path,
    *,
    output_name: str | None = None,
    assets_root: Path | None = None,
    franka_usd: Path | None = None,
    tianji_dir: Path | None = None,
) -> Path:
    """Render a `.usda.tmpl` into the local cache directory and return its path."""
    template_path = Path(template_path).resolve()
    rendered = render_template_text(
        template_path.read_text(encoding="utf-8"),
        assets_root=assets_root,
        franka_usd=franka_usd,
        tianji_dir=tianji_dir,
    )
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]
    name = output_name or template_path.name.removesuffix(".tmpl")
    dest = cache_dir() / "overlays" / digest / name
    return _write_if_changed(dest, rendered)


def default_clutter_collision_map(suite_dir: Path | None = None) -> dict[str, str]:
    """Return `{resolved_source_usdz: rendered_partitioned_usda}` for repaired clutter."""
    s_dir = (suite_dir or (suites_dir() / "versalscope")).resolve()
    mapping_path = s_dir / "assets_overlays" / "clutter_partitioned" / "mapping.json"
    if not mapping_path.is_file():
        return {}
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    a_root = assets_dir().resolve()
    result: dict[str, str] = {}
    for rel_source, rel_tmpl in raw.items():
        source_str = rel_source
        if source_str.startswith("Assets/"):
            source_path = (a_root / source_str[len("Assets/") :]).resolve()
        else:
            source_path = (a_root / source_str).resolve()
        tmpl_path = (mapping_path.parent / rel_tmpl).resolve()
        if tmpl_path.is_file():
            rendered = render_usda_template(tmpl_path, assets_root=a_root)
            result[str(source_path)] = str(rendered)
    return result


def materialize_tianji_tcp_overlay(
    suite_dir: Path,
    *,
    tianji_dir: Path | None = None,
) -> Path:
    """Create a cached Tianji asset dir with the microscopic TCP marker collider disabled."""
    base_dir = (tianji_dir or tianji_asset_dir()).resolve()
    overlays_dir = suite_dir / "assets_overlays"
    left_tmpl = overlays_dir / "tianji_tcp_marker_v1_left.usda.tmpl"
    right_tmpl = overlays_dir / "tianji_tcp_marker_v1_right.usda.tmpl"
    digest = hashlib.sha256(
        (str(base_dir) + left_tmpl.read_text(encoding="utf-8") + right_tmpl.read_text(encoding="utf-8")).encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    dest = cache_dir() / "overlays" / f"tianji_tcp_marker_v1_{digest}"
    dest.mkdir(parents=True, exist_ok=True)
    if base_dir.is_dir():
        for entry in base_dir.iterdir():
            if entry.name == "usd":
                continue
            target = dest / entry.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(entry, target_is_directory=entry.is_dir())
    for side, tmpl in (("left", left_tmpl), ("right", right_tmpl)):
        rendered = render_template_text(
            tmpl.read_text(encoding="utf-8"),
            tianji_dir=base_dir,
        )
        # OpenUSD auto-detects ASCII `#usda 1.0` headers inside `.usd` filenames.
        _write_if_changed(dest / "usd" / side / "tianji_marvin.usd", rendered)
    return dest


def materialize_cereal_receipt(receipt_path: Path | str) -> tuple[Path, Path, str, dict[str, Any]]:
    """Resolve and render the portable cereal GPU convex-hull overlay receipt."""
    r_path = resolve_suite_file(receipt_path)
    receipt = json.loads(r_path.read_text(encoding="utf-8"))
    overlay = receipt["candidate_overlay"]
    a_root = assets_dir().resolve()
    source_spec = overlay["source"]
    if source_spec.startswith("${ASSETS_DIR}/"):
        source = (a_root / source_spec[len("${ASSETS_DIR}/") :]).resolve()
    elif source_spec.startswith("Assets/"):
        source = (a_root / source_spec[len("Assets/") :]).resolve()
    else:
        source = Path(render_template_text(source_spec, assets_root=a_root)).resolve()

    expected_text = render_template_text(overlay["expected_overlay_text"], assets_root=a_root)
    tmpl_spec = overlay["path"]
    tmpl_path = (r_path.parent / tmpl_spec).resolve() if not Path(tmpl_spec).is_absolute() else Path(tmpl_spec)
    if tmpl_path.is_file():
        rendered_path = render_usda_template(
            tmpl_path,
            output_name="cereal_gpu_collision_overlay.usda",
            assets_root=a_root,
        )
    else:
        digest = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()[:12]
        rendered_path = _write_if_changed(
            cache_dir() / "overlays" / digest / "cereal_gpu_collision_overlay.usda",
            expected_text,
        )
    return source, rendered_path, expected_text, receipt


def resolve_job_simulator_env(
    suite_dir: Path,
    job_id: str,
    embodiment: str,
    *,
    materialize_overlays: bool = True,
) -> dict[str, str]:
    """Resolve per-job simulator asset overlays and PhysX flags into env vars."""
    spec_path = suite_dir / "assets_overlays" / "simulator_assets.json"
    if not spec_path.is_file():
        return {}
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    profile = dict(spec.get("default", {}).get(embodiment) or {})
    override = (spec.get("overrides", {}).get(job_id) or {}).get(embodiment)
    if override:
        profile.update(override)
    if not profile:
        return {}

    env_updates: dict[str, str] = {}
    asset_kind = profile.get("asset_overlay")
    if materialize_overlays:
        if embodiment == "dual_franka_robotiq" and asset_kind:
            tmpl = (suite_dir / asset_kind).resolve()
            env_updates["ROBODOJO_FRANKA_ROBOTIQ_USD"] = str(render_usda_template(tmpl))
            env_updates["VERSALSCOPE_FRANKA_ROBOTIQ_USD"] = env_updates["ROBODOJO_FRANKA_ROBOTIQ_USD"]
        elif embodiment == "dual_tianji_marvin" and asset_kind == "tianji_tcp_marker_v1":
            overlay_dir = materialize_tianji_tcp_overlay(suite_dir)
            env_updates["ROBODOJO_TIANJI_ASSET_DIR"] = str(overlay_dir)
            env_updates["VERSALSCOPE_TIANJI_ASSET_DIR"] = str(overlay_dir)
        if profile.get("rigid_assets_preset") == "clutter_partitioned":
            cmap = default_clutter_collision_map(suite_dir)
            if cmap:
                env_updates["ROBODOJO_RIGID_COLLISION_ASSETS"] = json.dumps(cmap)

    if profile.get("physics_substeps") is not None:
        env_updates["ROBODOJO_PHYSICS_SUBSTEPS"] = str(int(profile["physics_substeps"]))
    if profile.get("solver_type") is not None:
        env_updates["ROBODOJO_PHYSX_SOLVER_TYPE"] = str(int(profile["solver_type"]))
    if profile.get("contact_last") is not None:
        env_updates["ROBODOJO_PHYSX_CONTACT_LAST"] = "1" if profile["contact_last"] else "0"
    if profile.get("mimic_velocity_from_asset") is not None:
        env_updates["ROBODOJO_FRANKA_MIMIC_VELOCITY_FROM_ASSET"] = (
            "1" if profile["mimic_velocity_from_asset"] else "0"
        )
    if profile.get("disable_sleeping") is not None:
        env_updates["ROBODOJO_PHYSX_DISABLE_SLEEPING"] = (
            "1" if profile["disable_sleeping"] else "0"
        )
    return env_updates


def check_external_assets() -> dict[str, dict[str, Any]]:
    """Inspect whether external simulator binary assets are present."""
    a_dir = assets_dir()
    f_usd = franka_robotiq_usd()
    t_dir = tianji_asset_dir()
    return {
        "robodojo_assets": {
            "path": str(a_dir),
            "present": (a_dir / "Object" / "RoboDojo").is_dir() and (a_dir / "Robots").is_dir(),
            "env_var": "VERSALSCOPE_ASSETS_DIR",
        },
        "franka_robotiq_2f85": {
            "path": str(f_usd),
            "present": f_usd.is_file(),
            "env_var": "VERSALSCOPE_FRANKA_ROBOTIQ_USD",
        },
        "tianji_marvin": {
            "path": str(t_dir),
            "present": (t_dir / "configuration.json").is_file()
            and (t_dir / "usd" / "left" / "tianji_marvin.usd").is_file()
            and (t_dir / "usd" / "right" / "tianji_marvin.usd").is_file(),
            "env_var": "VERSALSCOPE_TIANJI_ASSET_DIR",
        },
    }
