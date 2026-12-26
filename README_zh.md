# VersalScope

[![Blog](https://img.shields.io/badge/Blog-Versal_Release-0e5c47.svg)](https://latentversetech.com/blog/versal.html)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF-b4533c.svg)](https://latentversetech.com/assets/docs/versal_technical_report.pdf)
[![Versal API](https://img.shields.io/badge/API-Versal-1f6feb.svg)](https://versal.latentversetech.com)
[![Versal GitHub](https://img.shields.io/badge/Code-LatentVerseTech%2FVersal-black.svg)](https://github.com/LatentVerseTech/Versal)

**面向原子指令遵循与零样本跨本体迁移的诊断仿真基准**

[English](README.md) | [中文](README_zh.md)

<p align="center">
  <img src="docs/assets/versal_overview.png" alt="Versal Overview" width="100%" />
</p>

现有仿真基准往往把长程序列记忆、固定单指令布局与单一本体评测绑在一起，使得针对固定任务微调过的策略可以靠死记流程或视觉走捷径拿高分，却难以检验真正的语言可控性与跨本体泛化能力。

**VersalScope** 将原版 RoboDojo 的全部 **42 类场景**（54 个原生变体，含全部 12 类 `random` 随机场景）重构为 **360 道无记忆原子子任务**，并在**三款双臂本体**上开展统一零样本评测（**每模型 1,800 局**，每题 3 种布局）：

- **ARX X5**：全部 **360 道子任务 × 3 布局 = 1,080 局**（**180 IID / 180 指令 OOD**），覆盖 **18 类主要动作**、**47 道错误恢复初态**、**31 组同画面反事实题对**，以及 **4 个多标签语言维度**（对象与线索、目标位置、操作方式与规则、终态与状态保持）。
- **Franka 2F-85**（Panda + Robotiq 2F-85）：均衡抽取的 **120 道共享子任务 × 3 布局 = 360 局**（**60 IID / 60 OOD**，覆盖全部 42 类场景与 18 类动作）。
- **天机 Marvin**（M6S-Lite + Marvin 夹爪）：同一 **120 道共享子任务 × 3 布局 = 360 局**（**60 IID / 60 OOD**）。

每局由仿真端独立物理裁判打分（零特权状态进入策略观测），报告两项指标：
- **指令遵循度（IF，0–100）**：基于物理轨迹检查接触与物体运动，检验策略是否作用于指令指定对象并遵守方式、方向与禁止项要求。
- **任务成功率（SR，%）**：覆盖刚体、铰接体、流体与布料任务的严格物理完成判定。

---

## 零样本评测结果（每模型 1,800 局）

### 指令遵循度（IF，0–100）

| 模型 | 动作空间 / 训练状态 | ARX IID | ARX OOD | ARX All | Franka IID | Franka OOD | Franka All | 天机 IID | 天机 OOD | 天机 All |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WorldScape 2.5-Preview | Joint（RoboDojo 微调） | **34.6** | 11.0 | 22.8 | — | — | — | — | — | — |
| Motubrain 2.0 | Joint（RoboDojo 微调） | 32.0 | 8.9 | 20.4 | — | — | — | — | — | — |
| VPP2 | EEF（RoboDojo 微调） | 32.2 | 9.0 | 20.6 | 12.8 | 6.9 | 9.9 | 9.7 | 5.3 | 7.5 |
| WALL-OSS-1.0-lite | EEF（RoboDojo 微调） | 30.5 | 11.4 | 20.9 | 12.2 | 7.8 | 10.0 | 12.8 | 11.4 | 12.1 |
| Era0 | EEF（RoboDojo 微调） | 19.2 | 6.4 | 12.8 | 6.4 | 6.4 | 6.4 | 7.2 | 2.8 | 5.0 |
| Dream-1-Beta | EEF（API） | 5.0 | 3.1 | 4.1 | 3.6 | 2.8 | 3.2 | 4.4 | 5.0 | 4.7 |
| **Versal (Ours)** | EEF（预训练权重） | 31.7 | **14.4** | **23.0** | **22.8** | **10.9** | **16.9** | **21.1** | **13.1** | **17.1** |

### 任务成功率（SR，%）

| 模型 | 动作空间 / 训练状态 | ARX IID | ARX OOD | ARX All | Franka IID | Franka OOD | Franka All | 天机 IID | 天机 OOD | 天机 All |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WorldScape 2.5-Preview | Joint（RoboDojo 微调） | **24.8** | 6.5 | 15.6 | — | — | — | — | — | — |
| Motubrain 2.0 | Joint（RoboDojo 微调） | 24.6 | 4.6 | 14.6 | — | — | — | — | — | — |
| VPP2 | EEF（RoboDojo 微调） | 24.1 | 5.9 | 15.0 | 4.4 | 0.6 | 2.5 | 4.4 | 1.7 | 3.1 |
| WALL-OSS-1.0-lite | EEF（RoboDojo 微调） | 20.6 | 6.3 | 13.4 | 5.6 | 2.8 | 4.2 | 6.7 | 3.9 | 5.3 |
| Era0 | EEF（RoboDojo 微调） | 13.7 | 2.2 | 8.0 | 2.8 | 1.7 | 2.2 | 3.9 | 2.8 | 3.3 |
| Dream-1-Beta | EEF（API） | 4.1 | 1.9 | 3.0 | 1.1 | 0.6 | 0.8 | 2.2 | 1.7 | 1.9 |
| **Versal (Ours)** | EEF（预训练权重） | 23.0 | **9.3** | **16.1** | **14.4** | **3.3** | **8.9** | **9.4** | **5.6** | **7.5** |

---

## 动作覆盖（360 道子任务）

全部 360 道原子子任务覆盖 **18 类主要动作**，归为 **5 个互不重叠的物理动作簇**（**180 IID / 180 指令 OOD**）：

| 动作簇 | 题数 | IID / OOD | 包含的主要动作 |
|---|---:|---:|---|
| **抓取与搬放** | 140 | 95 / 45 | 搬放与归位 (76)、抓取与摘取 (60)、挂放 (4) |
| **装配与倾倒** | 77 | 42 / 35 | 插接、套入与归槽 (27)、叠放、搭建与覆盖 (22)、倾倒与停止倾倒 (15)、拔出与拆卸 (13) |
| **双臂与工具** | 54 | 20 / 34 | 工具移物与敲击 (21)、双臂交接 (21)、承托与双臂配合 (6)、动态抓取与拦停 (6) |
| **推移与滚动** | 50 | 3 / 47 | 推移与推转 (43)、推倒与推落 (5)、滚动 (2) |
| **铰接、姿态与布料** | 39 | 20 / 19 | 翻面与姿态放置 (14)、按压与松开 (10)、布料局部操作 (8)、开合与原位旋转 (7) |

<details>
<summary>展开查看全部 18 类动作明细（IID / OOD）</summary>

| # | 主要动作 | 所属动作簇 | 总计 | IID | OOD |
|---:|---|---|---:|---:|---:|
| 1 | 搬放与归位 | 抓取与搬放 | 76 | 50 | 26 |
| 2 | 抓取与摘取 | 抓取与搬放 | 60 | 41 | 19 |
| 3 | 推移与推转 | 推移与滚动 | 43 | 3 | 40 |
| 4 | 插接、套入与归槽 | 装配与倾倒 | 27 | 18 | 9 |
| 5 | 叠放、搭建与覆盖 | 装配与倾倒 | 22 | 11 | 11 |
| 6 | 工具移物与敲击 | 双臂与工具 | 21 | 6 | 15 |
| 7 | 双臂交接 | 双臂与工具 | 21 | 10 | 11 |
| 8 | 倾倒与停止倾倒 | 装配与倾倒 | 15 | 6 | 9 |
| 9 | 翻面与姿态放置 | 铰接、姿态与布料 | 14 | 2 | 12 |
| 10 | 拔出与拆卸 | 装配与倾倒 | 13 | 7 | 6 |
| 11 | 按压与松开 | 铰接、姿态与布料 | 10 | 7 | 3 |
| 12 | 布料局部操作 | 铰接、姿态与布料 | 8 | 4 | 4 |
| 13 | 开合与原位旋转 | 铰接、姿态与布料 | 7 | 7 | 0 |
| 14 | 承托与双臂配合 | 双臂与工具 | 6 | 2 | 4 |
| 15 | 动态抓取与拦停 | 双臂与工具 | 6 | 2 | 4 |
| 16 | 推倒与推落 | 推移与滚动 | 5 | 0 | 5 |
| 17 | 挂放 | 抓取与搬放 | 4 | 4 | 0 |
| 18 | 滚动 | 推移与滚动 | 2 | 0 | 2 |

</details>

---

## 快速开始

### 1. 安装
```bash
git clone https://github.com/LatentVerseTech/VersalScope.git
cd VersalScope
pip install -e ".[server]"
```
运行实景仿真评测需准备 Isaac Sim + IsaacLab + cuRobo 环境（运行栈与 [RoboDojo](https://robodojo-benchmark.com/doc/usage/install-and-download/) 一致）。

### 2. 挂载基础 RoboDojo 资产
Franka 2F-85 与天机 Marvin 机器人资产已**直接内置在 `robot_assets/` 中**（克隆即用）。仅需按上游 [RoboDojo 下载说明](https://robodojo-benchmark.com/doc/usage/install-and-download/) 获取基础 `Assets/`（场景、物体、材质与 ARX X5）并挂载验证：

```bash
python scripts/setup_assets.py --assets-dir /path/to/RoboDojo/Assets
python -m versalscope verify-assets
python -m versalscope info
```

### 3. 评测与打分
实现 [`VersalScopePolicy`](docs/POLICY_INTERFACE.md)（`reset`、`update_obs`、`get_action`）并通过 WebSocket 提供服务（25 Hz，E16 动作块），或先用内置 `HoldCurrentPolicy` 验证环境通路：

```bash
# 终端 1：启动策略服务端
python -m versalscope serve-demo --mode hold --host 127.0.0.1 --port 8765

# 终端 2：跑全量 1,800 局（也可用 --embodiment arx|franka|tianji 或 --split iid|ood 筛选）
python -m versalscope eval \
  --policy-url ws://127.0.0.1:8765 \
  --gpus 0 \
  --sim-python /path/to/isaac-sim-env/bin/python \
  --output ./runs/my_model

# 输出指令遵循度（IF）与任务成功率（SR）汇总表
python -m versalscope score --input ./runs/my_model --rescore-instruction
```

---

## 文档

- [`docs/ASSETS.md`](docs/ASSETS.md) — 内置机器人资产、RoboDojo `Assets/` 挂载方式与物理修复 overlay 说明。
- [`docs/POLICY_INTERFACE.md`](docs/POLICY_INTERFACE.md) — 观测格式、E16 动作契约与 WebSocket 服务端接入方式。
- [`suites/versalscope/tasks_360.csv`](suites/versalscope/tasks_360.csv) — 全量 42 场景 360 道子任务目录。

## 致谢与协议

基于 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)、[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)、Isaac Sim、IsaacLab 与 cuRobo 构建，采用 [MIT 协议](LICENSE)开源。
