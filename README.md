# VersalScope

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)](https://latentversetech.com/blog/versal.html)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF-b4533c.svg)](https://latentversetech.com/assets/docs/versal_technical_report.pdf)
[![Versal API](https://img.shields.io/badge/API-Versal-1f6feb.svg)](https://versal.latentversetech.com)
[![Versal GitHub](https://img.shields.io/badge/Code-LatentVerseTech%2FVersal-black.svg)](https://github.com/LatentVerseTech/Versal)

**A Diagnostic Simulation Benchmark for Atomic Instruction Following and Zero-Shot Cross-Embodiment Transfer**

[English](README.md) | [中文](README_zh.md)

<p align="center">
  <img src="docs/assets/versal_overview.png" alt="Versal Overview" width="100%" />
</p>

Existing simulation benchmarks often bind long-horizon memory, fixed single-instruction layouts, and single-robot evaluation together—allowing fine-tuned policies to score high via episode memorization or visual shortcuts without following novel instructions or transferring across robots.

**VersalScope** decomposes all **42 RoboDojo scenes** (54 native variants, including all 12 `random` layouts) into **360 memory-free atomic subtasks** evaluated zero-shot across **three dual-arm embodiments** (**1,800 trials per model**, 3 layouts per subtask):

- **ARX X5**: all **360 subtasks × 3 layouts = 1,080 trials** (**180 IID / 180 Instruction-OOD**), spanning **18 primary actions**, **47 error-recovery starts**, **31 same-scene counterfactual pairs**, and **4 multi-label language axes** (*Object & Cue*, *Target Destination*, *Manner & Rules*, *Outcome & State*).
- **Franka 2F-85** (Panda + Robotiq 2F-85): balanced **120 shared subtasks × 3 layouts = 360 trials** (**60 IID / 60 OOD** covering all 42 scenes and 18 actions).
- **Tianji Marvin** (M6S-Lite + Marvin gripper): the same **120 shared subtasks × 3 layouts = 360 trials** (**60 IID / 60 OOD**).

Every trial is scored by independent simulator-side physical judges (zero privileged state enters policy observations) on two metrics:
- **Instruction Following (IF, 0–100)**: trajectory-level behavior score checking contacts and object motion against the requested object, manner, direction, and prohibitions.
- **Task Success Rate (SR, %)**: strict programmatic physical completion across rigid, articulated, fluid, and cloth tasks.

---

## Zero-Shot Results (1,800 Trials per Model)

### Instruction Following (IF, 0–100)

| Model | Action / Regime | ARX IID | ARX OOD | ARX All | Franka IID | Franka OOD | Franka All | Tianji IID | Tianji OOD | Tianji All |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WorldScape 2.5-Preview | Joint (RoboDojo fine-tuned) | **34.6** | 11.0 | 22.8 | — | — | — | — | — | — |
| Motubrain 2.0 | Joint (RoboDojo fine-tuned) | 32.0 | 8.9 | 20.4 | — | — | — | — | — | — |
| VPP2 | EEF (RoboDojo fine-tuned) | 32.2 | 9.0 | 20.6 | 12.8 | 6.9 | 9.9 | 9.7 | 5.3 | 7.5 |
| WALL-OSS-1.0-lite | EEF (RoboDojo fine-tuned) | 30.5 | 11.4 | 20.9 | 12.2 | 7.8 | 10.0 | 12.8 | 11.4 | 12.1 |
| Era0 | EEF (RoboDojo fine-tuned) | 19.2 | 6.4 | 12.8 | 6.4 | 6.4 | 6.4 | 7.2 | 2.8 | 5.0 |
| Dream-1-Beta | EEF (API) | 5.0 | 3.1 | 4.1 | 3.6 | 2.8 | 3.2 | 4.4 | 5.0 | 4.7 |
| **Versal (Ours)** | EEF (Pretrained) | 31.7 | **14.4** | **23.0** | **22.8** | **10.9** | **16.9** | **21.1** | **13.1** | **17.1** |

### Task Success Rate (SR, %)

| Model | Action / Regime | ARX IID | ARX OOD | ARX All | Franka IID | Franka OOD | Franka All | Tianji IID | Tianji OOD | Tianji All |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WorldScape 2.5-Preview | Joint (RoboDojo fine-tuned) | **24.8** | 6.5 | 15.6 | — | — | — | — | — | — |
| Motubrain 2.0 | Joint (RoboDojo fine-tuned) | 24.6 | 4.6 | 14.6 | — | — | — | — | — | — |
| VPP2 | EEF (RoboDojo fine-tuned) | 24.1 | 5.9 | 15.0 | 4.4 | 0.6 | 2.5 | 4.4 | 1.7 | 3.1 |
| WALL-OSS-1.0-lite | EEF (RoboDojo fine-tuned) | 20.6 | 6.3 | 13.4 | 5.6 | 2.8 | 4.2 | 6.7 | 3.9 | 5.3 |
| Era0 | EEF (RoboDojo fine-tuned) | 13.7 | 2.2 | 8.0 | 2.8 | 1.7 | 2.2 | 3.9 | 2.8 | 3.3 |
| Dream-1-Beta | EEF (API) | 4.1 | 1.9 | 3.0 | 1.1 | 0.6 | 0.8 | 2.2 | 1.7 | 1.9 |
| **Versal (Ours)** | EEF (Pretrained) | 23.0 | **9.3** | **16.1** | **14.4** | **3.3** | **8.9** | **9.4** | **5.6** | **7.5** |

---

## Action Coverage (360 Subtasks)

The 360 atomic subtasks span **18 primary actions** grouped into **5 disjoint physical families** (**180 IID / 180 Instruction-OOD**):

| Action Family | Subtasks | IID / OOD | Primary Actions Covered |
|---|---:|---:|---|
| **Pick & Place** | 140 | 95 / 45 | Place & relocate (76), Grasp & pick up (60), Hang (4) |
| **Assembly & Pouring** | 77 | 42 / 35 | Insert, fit & slot (27), Stack, build & cover (22), Pour & stop pouring (15), Unplug & disassemble (13) |
| **Bimanual & Tool** | 54 | 20 / 34 | Tool pushing & striking (21), Bimanual handover (21), Bimanual support & coordination (6), Dynamic catch & stop (6) |
| **Push & Roll** | 50 | 3 / 47 | Push & pivot (43), Tip & push off (5), Roll (2) |
| **Articulated & Cloth** | 39 | 20 / 19 | Flip & pose placement (14), Press & release (10), Local cloth manipulation (8), Open, close & rotate in place (7) |

<details>
<summary>Full 18-action breakdown (IID / OOD)</summary>

| # | Primary Action | Family | Total | IID | OOD |
|---:|---|---|---:|---:|---:|
| 1 | Place & relocate | Pick & Place | 76 | 50 | 26 |
| 2 | Grasp & pick up | Pick & Place | 60 | 41 | 19 |
| 3 | Push & pivot | Push & Roll | 43 | 3 | 40 |
| 4 | Insert, fit & slot | Assembly & Pouring | 27 | 18 | 9 |
| 5 | Stack, build & cover | Assembly & Pouring | 22 | 11 | 11 |
| 6 | Tool pushing & striking | Bimanual & Tool | 21 | 6 | 15 |
| 7 | Bimanual handover | Bimanual & Tool | 21 | 10 | 11 |
| 8 | Pour & stop pouring | Assembly & Pouring | 15 | 6 | 9 |
| 9 | Flip & pose placement | Articulated & Cloth | 14 | 2 | 12 |
| 10 | Unplug & disassemble | Assembly & Pouring | 13 | 7 | 6 |
| 11 | Press & release | Articulated & Cloth | 10 | 7 | 3 |
| 12 | Local cloth manipulation | Articulated & Cloth | 8 | 4 | 4 |
| 13 | Open, close & rotate in place | Articulated & Cloth | 7 | 7 | 0 |
| 14 | Bimanual support & coordination | Bimanual & Tool | 6 | 2 | 4 |
| 15 | Dynamic catch & stop | Bimanual & Tool | 6 | 2 | 4 |
| 16 | Tip & push off | Push & Roll | 5 | 0 | 5 |
| 17 | Hang | Pick & Place | 4 | 4 | 0 |
| 18 | Roll | Push & Roll | 2 | 0 | 2 |

</details>

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/LatentVerseTech/VersalScope.git
cd VersalScope
pip install -e ".[server]"
```
Live rollouts require an Isaac Sim + IsaacLab + cuRobo Python environment (same runtime stack as [RoboDojo](https://robodojo-benchmark.com/doc/usage/install-and-download/)).

### 2. Mount Base RoboDojo Assets
Franka 2F-85 and Tianji Marvin robot assets are **bundled directly in `robot_assets/`** (ready out of the box). Download upstream **RoboDojo `Assets/`** (scenes, objects, materials, and ARX X5) following the [RoboDojo download guide](https://robodojo-benchmark.com/doc/usage/install-and-download/), then link and verify:

```bash
python scripts/setup_assets.py --assets-dir /path/to/RoboDojo/Assets
python -m versalscope verify-assets
python -m versalscope info
```

### 3. Evaluate & Score a Policy
Implement [`VersalScopePolicy`](docs/POLICY_INTERFACE.md) (`reset`, `update_obs`, `get_action`) and serve it over WebSocket (25 Hz, E16 chunks), or test your setup with the built-in `HoldCurrentPolicy`:

```bash
# Terminal 1: start policy server
python -m versalscope serve-demo --mode hold --host 127.0.0.1 --port 8765

# Terminal 2: run all 1,800 trials (or filter via --embodiment arx|franka|tianji, --split iid|ood)
python -m versalscope eval \
  --policy-url ws://127.0.0.1:8765 \
  --gpus 0 \
  --sim-python /path/to/isaac-sim-env/bin/python \
  --output ./runs/my_model

# Print Instruction Following (IF) and Task Success Rate (SR) summary table
python -m versalscope score --input ./runs/my_model --rescore-instruction
```

---

## Documentation

- [`docs/ASSETS.md`](docs/ASSETS.md) — Bundled robot assets, RoboDojo `Assets/` setup, and physics overlays.
- [`docs/POLICY_INTERFACE.md`](docs/POLICY_INTERFACE.md) — Observation schema, E16 action format, and WebSocket server integration.
- [`suites/versalscope/tasks_360.csv`](suites/versalscope/tasks_360.csv) — Full 360-subtask catalog across all 42 scenes.

## Acknowledgements & License

Built upon [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), Isaac Sim, IsaacLab, and cuRobo. Released under the [MIT License](LICENSE).
