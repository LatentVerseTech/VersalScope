# Simulator & Robot Assets Guide

VersalScope bundles all benchmark manifests, frozen physical judges, initial-state preparation tapes, USDA physics overlays, **and** the sanitized multi-embodiment robot assets (Dual Franka Robotiq 2F-85 and Dual Tianji Marvin) directly inside git (`robot_assets/`).

Only the upstream **RoboDojo `Assets/`** pack (shared objects, scenes, materials, layouts, and ARX X5) needs to be downloaded externally.

## Asset Locations

| Asset Pack | Status | Default Path | Environment Override |
|---|---|---|---|
| **Dual Franka + Robotiq 2F-85 USD** (`14.2 MB`) | **Bundled in git** | `./robot_assets/franka_robotiq/franka_robotiq_2f_85_flattened.usd` | `VERSALSCOPE_FRANKA_ROBOTIQ_USD` |
| **Dual Tianji Marvin Pack** (`315 MB`, 22 STL meshes + URDF/cuRobo/USD/visuals) | **Bundled in git** | `./robot_assets/tianji_marvin_ready` | `VERSALSCOPE_TIANJI_ASSET_DIR` |
| **RoboDojo Base `Assets/`** (`Object/`, `Robots/`, `Scene/`, `Material/`, `Layout/`) | External download | `./Assets` | `VERSALSCOPE_ASSETS_DIR` |

> At runtime, VersalScope automatically renders portable USDA physics overlays (`robotiq_drive_v2.usda.tmpl`, `tianji-tcp-marker-v1`, and GPU-compatible clutter convex-hull overlays) into `VERSALSCOPE_CACHE_DIR` pointing at your configured asset paths.

## Setup & Verification

1. Download **RoboDojo `Assets/`** following the official [RoboDojo Installation & Download Guide](https://robodojo-benchmark.com/doc/usage/install-and-download/).
2. Link it into the repository (git-ignored) or export `VERSALSCOPE_ASSETS_DIR`:

```bash
python scripts/setup_assets.py --assets-dir /path/to/RoboDojo/Assets
python -m versalscope verify-assets
```

Or without symlinks:
```bash
export VERSALSCOPE_ASSETS_DIR=/path/to/RoboDojo/Assets
export VERSALSCOPE_CACHE_DIR=/path/to/writable/cache
python -m versalscope verify-assets
```
