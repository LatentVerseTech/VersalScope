"""Static repository integrity, leak audit, benchmark resolution, and judge materialization tests."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import py_compile
import re
import subprocess
import sys

from versalscope.assets import (
    default_clutter_collision_map,
    materialize_cereal_receipt,
    render_usda_template,
    resolve_job_simulator_env,
)
from versalscope.judges.loader import list_packages, load_manifest, materialize_judge
from versalscope.paths import franka_robotiq_usd, repo_root, suites_dir, tianji_asset_dir
from versalscope.runner import run_benchmark
from versalscope.suites import (
    canonical_embodiment,
    job_env_cfg_type,
    load_benchmark,
    resolve_controller_profile,
    resolve_job_case,
)

FORBIDDEN_PATTERNS = (
    re.compile(r"/pfs/"),
    re.compile(r"/pfs2/"),
    re.compile(r"codex-reports"),
    re.compile(r"xiaoyadesk"),
    re.compile(r"latentversetech"),
    re.compile(r"RoboLab/assets/robots"),
    re.compile(r"from scripts\.RoboDojo"),
)


def test_zero_local_paths_or_internal_leaks() -> None:
    root = repo_root()
    hits: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(
            part in {".git", ".cache", "__pycache__", ".pytest_cache", "Assets", "external", "outputs", "runs"}
            for part in rel.parts
        ):
            continue
        if path.name == "test_repo_integrity.py":
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".usd", ".usdz", ".pyc", ".stl", ".glb", ".obj"}:
            continue
        if path.suffix == ".gz":
            text = gzip.open(path, "rt", encoding="utf-8", errors="ignore").read()
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(text):
                hits.append(f"{rel}: matched {pat.pattern}")
    assert not hits, "Found forbidden local paths/leaks:\n" + "\n".join(hits[:20])


def test_all_python_files_compile() -> None:
    root = repo_root()
    errors: list[str] = []
    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root)
        if any(part in {".git", ".cache", "__pycache__", "Assets", "external"} for part in rel.parts):
            continue
        try:
            py_compile.compile(str(py), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel}: {exc}")
    assert not errors, "Python syntax errors:\n" + "\n".join(errors[:20])


def test_benchmark_and_all_1800_trials_resolve() -> None:
    full = load_benchmark()
    assert full["trials"] == 1800
    assert full["embodiments"] == {"arx": 1080, "franka": 360, "tianji": 360}
    assert full["splits"] == {"iid": 900, "ood": 900}

    assert load_benchmark(embodiment="arx")["trials"] == 1080
    assert load_benchmark(embodiment="franka")["trials"] == 360
    assert load_benchmark(embodiment="tianji")["trials"] == 360
    assert load_benchmark(embodiment="arx", split="iid")["trials"] == 540
    assert load_benchmark(embodiment="arx", split="ood")["trials"] == 540
    assert load_benchmark(embodiment="franka", split="iid")["trials"] == 180
    assert load_benchmark(embodiment="tianji", split="ood")["trials"] == 180

    b_dir = Path(full["benchmark_dir"])
    manifest = load_manifest()
    checked_preps: set[str] = set()
    for job in full["jobs"]:
        assert job["judge_package"] in manifest
        cp = resolve_controller_profile(job, b_dir)
        if canonical_embodiment(job) == "arx":
            assert cp is not None and cp.is_file()
        card = resolve_job_case(job, b_dir)
        by_id = card.get("initialization", {}).get("by_identity") or {}
        for val in by_id.values():
            p = Path(val if isinstance(val, str) else val["path"])
            assert p.is_file(), f"Missing prep fixture {p} for {job['id']}"
            checked_preps.add(str(p))
        repair = card.get("collision_asset_repair")
        if repair and repair.get("receipt"):
            assert Path(repair["receipt"]).is_file()
    assert len(checked_preps) == 282
    assert franka_robotiq_usd().is_file(), "Bundled Franka Robotiq USD missing"
    assert (tianji_asset_dir() / "configuration.json").is_file(), "Bundled Tianji config missing"


def test_all_judge_packages_materialize_and_overlays_render(tmp_path: Path) -> None:
    pkgs = list_packages()
    assert len(pkgs) >= 50
    runtime_modules = (
        "catalog",
        "engine",
        "temporal",
        "trace_io",
        "robustness",
        "instruction_behavior",
        "rigid_asset_contract",
        "embodiment_layout",
        "physics_admission",
        "scene_fixtures",
        "runtime",
    )
    for pkg_id in pkgs:
        mat = materialize_judge(pkg_id, cache_root=tmp_path)
        assert (mat / "__init__.py").is_file()
        assert (mat / "runtime.py").is_file()
        assert (mat / "protocol.json").is_file()
        mod_key = f"_test_vs_{pkg_id}"
        spec = importlib.util.spec_from_file_location(
            mod_key,
            str(mat / "__init__.py"),
            submodule_search_locations=[str(mat)],
        )
        assert spec and spec.loader
        pkg_mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_key] = pkg_mod
        spec.loader.exec_module(pkg_mod)
        for sub in runtime_modules:
            if (mat / f"{sub}.py").is_file():
                importlib.import_module(f"{mod_key}.{sub}")

    b_dir = suites_dir() / "versalscope"
    rendered_franka = render_usda_template(
        b_dir / "assets_overlays" / "robotiq_drive_v2.usda.tmpl"
    )
    assert rendered_franka.is_file()
    assert "${FRANKA_ROBOTIQ_USD}" not in rendered_franka.read_text(encoding="utf-8")

    cmap = default_clutter_collision_map(b_dir)
    assert len(cmap) == 5

    src, overlay_path, expected_text, receipt = materialize_cereal_receipt(
        b_dir / "assets_overlays" / "cereal_overlay_runtime_receipt.json"
    )
    assert overlay_path.is_file()
    assert overlay_path.read_text(encoding="utf-8") == expected_text
    assert receipt["runtime_collision_certified"] is True
    assert str(src).endswith("Clutter/cereal/00000/object.usdz")

    full = load_benchmark()
    for emb_target in ("arx_x5_codex", "dual_franka_robotiq", "dual_tianji_marvin"):
        sample = next(j for j in full["jobs"] if job_env_cfg_type(j) == emb_target)
        env_map = resolve_job_simulator_env(b_dir, sample["id"], emb_target)
        if emb_target == "dual_franka_robotiq":
            assert "ROBODOJO_FRANKA_ROBOTIQ_USD" in env_map
        elif emb_target == "dual_tianji_marvin":
            assert "ROBODOJO_TIANJI_ASSET_DIR" in env_map


def test_cli_and_dry_run(tmp_path: Path) -> None:
    root = repo_root()
    for args in (["info"], ["info", "--json"]):
        proc = subprocess.run(
            [sys.executable, "-m", "versalscope", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip()

    res = run_benchmark(
        output_dir=tmp_path / "dry_run",
        limit=4,
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert res["trials_planned"] == 4
    plan = json.loads(Path(res["plan_path"]).read_text(encoding="utf-8"))
    assert len(plan) == 4
    for item in plan:
        assert Path(item["case_path"]).is_file()
        assert Path(item["judge_dir"]).is_dir()
