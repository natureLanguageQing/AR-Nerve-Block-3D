# AR-Nerve-Block-3D

**AR 眼镜下 3D 视角神经阻滞导航与拓扑异常防呆系统（开源原型）**

🚀 **在线直接体验（免安装、免本地运行，纯浏览器引擎）**：👉 **[https://natureLanguageQing.github.io/AR-Nerve-Block-3D/](https://natureLanguageQing.github.io/AR-Nerve-Block-3D/)**

> [!CAUTION]
> **临床安全与合规声明（Research & Simulation Only）**
> 本项目目前仅用于 **科研验证、医学教育与体模（Phantom）仿真测试**，非获批临床医疗器械，**严禁直接用于人体临床穿刺决策**。

![AR-Nerve-Block-3D Live OOD Lockout & Millimeter Safety Demo](docs/assets/demo_ood_lockout.png)

### 🎬 实机演示动图与核心画面说明（v0.2+ 预览）

![AR-Nerve-Block-3D v0.2 Demo Preview](docs/assets/demo_v02_preview.gif)

上述演示动图浓缩展示了系统在浏览器零后端引擎下的 4 个核心临床交互状态：
1. **2D 超声实时针体强回声 + 拓扑 OOD 拦截**：右侧实时 B-mode + 彩色多普勒视窗呈现青白色高回声针体亮线与彗尾伪影；一旦遇及“血管穿行神经干”变异，品红冲突区立刻高亮并触发 `OOD_LOCKOUT` 与毫米级防误扎红灯（参考上方静态高清截图 [demo_ood_lockout.png](docs/assets/demo_ood_lockout.png)）。
2. **EKF 细针弯曲补偿与陡峭进针置信锥**：当进针俯角 `> 45°` 引起声波衰减时，系统自动切入 `6DoF_FALLBACK` 并在 3D 针尖展开琥珀色置信度包络锥提示精度边界。
3. **主刀 / 对侧助手双医生 6DoF 同屏同步**：一键开启双视口同步渲染，两位术者在床旁对侧站位共享同一 `WorldAnchor` 世界坐标系，无错位直视靶区与进针路径。
4. **PlusLibData 真实 6DoF 超声回放与本地视频导入**：内置真实 6DoF 追踪超声序列（`.igs.mha` 导出帧）与 3D 重建体素点云，支持直接导入本地脱敏 PNG/MP4 实时剥离彩色多普勒（完整 1080p 讲解视频生成脚本见 [docs/video/build_v02_video.py](docs/video/build_v02_video.py)）。

## 项目简介

`AR-Nerve-Block-3D` 面向超声引导区域神经阻滞（UGRA），直击两大临床痛点：
1. **传统 2D 超声缺乏三维空间感**：术者需在脑中将 2D 切面与穿刺针空间位置对齐，主刀、助手、带教不同站位视角割裂；
2. **纯统计 AI 在长尾解剖变异（OOD）下易漏检误判**：面对**血管穿行神经干**、**神经异位漂浮**等罕见变异，纯统计分割模型容易输出“高置信度错误”。

### 核心技术亮点
- **实时徒手超声 2D-to-3D 重建**：端-边解耦架构（稳态边缘推理延迟 `3.76 ms`），增量式 3D 体素点云 + 3D SDF（有符号距离场），同步叠加实时 2D 超声斜切面以供目视校验。
- **彩色多普勒物理强约束（Hard Veto）**：结合探头运动门控与 3D 时序 Log-Odds 累积过滤闪烁伪影，物理确认血流强制覆写为 `VESSEL_NO_GO`，杜绝 AI 先验压制真实血管信号。
- **拓扑异常主动预警（Topological OOD）**：基于解剖先验图（APG）实时监测跨模态冲突、血管穿行神经包络、神经异位漂浮与认知不确定性，触发三级安全降级状态机（`NORMAL` → `CAUTION_REVIEW` → `OOD_LOCKOUT`）。
- **WebGL / WebXR 6DoF 多视角同步与毫米级预警**：覆盖**肌间沟臂丛**、**股神经 NAVEL**、**锁骨上臂丛（含肺胸膜防气胸）**三大阻滞部位，支持皮肤 Cutaway 深度视窗、针尖前瞻 8 mm 外推距离及 `< 1.5 mm` 声光防误扎预警。

---

## 核心任务拆解、开源数据集、SOTA 模型与算法架构优化路线

我们将整套产品拆解为 **5 个可独立迭代的算法与工程子任务**，每个任务均明确对应的公开数据集、学术/工业界 SOTA 基线，以及本项目接下来的核心优化方向：

### 全景总览表

| 子任务 | 核心临床目标 | 代表开源数据集 | 代表 SOTA 模型 / 方法 | 延迟目标 |
| :--- | :--- | :--- | :--- | :---: |
| **T1. 超声解剖实时分割** | 精准识别神经干、动静脉、筋膜与肺胸膜 | Kaggle Nerve US、US-43d、RadImageNet、BUSI | nnU-Net v2、MedSAM2、MemSAM、U-Mamba、SegFormer-B0 | `< 10 ms` |
| **T2. 徒手 2D-to-3D 重建** | 将连续 2D 切片实时融合为可测距 3D 体素/网格 | MICCAI TUS-REC 2024、SlicerIGT-PLUS、Ultra-NeRF | DCL-Net、MoNet、FiMA/RecON、Ultra-NeRF、3DGS-US | `< 15 ms` |
| **T3. 多普勒约束与拓扑 OOD** | 拦截血管穿行神经干、神经异位漂浮等长尾变异 | MICCAI MOOD、OpenOOD + 自建搏动变异体模集 | Deep Ensembles、EDL、clDice、Persistent Homology | `< 5 ms` |
| **T4. 穿刺针 3D 轨迹与防误扎** | 平面内/外针尖追踪、细针弯曲补偿与毫米级预警 | US-Needle、PLUS/OpenIGTLink 针尖体模集 | YOLOv11-Pose、Needle-UNet、Radon + EKF 融合 | `< 5 ms` |
| **T5. AR 6DoF 多视角配准渲染** | 多医生同屏无错位直视皮下靶区，消除深度错觉 | TUM RGB-D、EuRoC（SLAM 基准）+ WebXR/OpenXR | AprilTag PnP + VIO 闭环、Cutaway Portal 遮罩渲染 | `< 16 ms` |

---

### 分任务详细拆解与我们的优化任务

#### T1. 2D 超声解剖结构实时语义分割（B-mode Segmentation）
- **开源数据集**：
  - **Kaggle Ultrasound Nerve Segmentation**（5,635 张颈部臂丛神经 B-mode 标注，快速建基线）
  - **US-43d / RadImageNet（超声子集）**（大规模多中心多器官预训练，提升跨超声机型域泛化）
  - **CAMUS / EchoNet-Dynamic / BUSI**（超声散斑特征与低回声管腔边界迁移预训练）
- **SOTA 模型**：
  - 教师上限模型：**nnU-Net v2**、**MedSAM / MedSAM2**（强零样本泛化）、**MemSAM**（面向超声视频时序一致性的记忆增强 SAM）
  - 边缘实时模型：**U-Mamba / LightM-UNet**、**SegFormer-B0**、**MobileSAM**（TensorRT FP16 量化后 `< 10 ms`）
- **我们的后续优化任务**：
  - **教师-学生知识蒸馏**：用 `MedSAM2 + nnU-Net v2` 生成高质量伪标签，蒸馏至轻量双头学生网络（主分割头 + 认知不确定性头）；
  - **时序记忆融合（Temporal ConvGRU / 光流对齐）**：抑制超声单帧散斑闪烁，降低神经边界抖动。

#### T2. 实时徒手超声 2D-to-3D 重建（Freehand 3D Ultrasound）
- **开源数据集**：
  - **MICCAI TUS-REC 2024 Challenge**（UCL 开源，含真实光学追踪 6DoF 位姿的大规模徒手超声 3D 重建基准）
  - **SlicerIGT / PLUS Toolkit**（标准 N-wire 标定与 3D 血管体模扫描序列）
  - **Ultra-NeRF 开源 3D 超声体模与脊柱序列**
- **SOTA 模型**：
  - 弱传感器/无传感器轨迹估计：**DCL-Net**（利用相邻帧散斑去相关估计面外位移）、**MoNet**、**FiMA / RecON**（TUS-REC 2024 时序 Transformer 架构）
  - 3D 表示与渲染：**Ultra-NeRF**（声波衰减物理神经辐射场）、**3DGS-US / UltraGS**（3D Gaussian Splatting 超声体渲染）、以及临床实时首选的 **GPU 增量式 Distance-Weighted Voxel Grid + 3D SDF**
- **我们的后续优化任务**：
  - **追踪器 + 散斑弱传感混合容错**：正常由光学/EM/AprilTag 追踪主导，手部短暂遮挡 Marker 时自动切入轻量时序网络短时补帧（`< 1 s`）；
  - **GPU (CUDA/Taichi) 增量 Marching Cubes + `0.5 mm` SDF 引擎**：仅对变更体素 Chunk 做 `Int16` 定点量化并通过 WebRTC DataChannel 增量推送。

#### T3. 彩色多普勒物理强约束与拓扑 OOD 异常检测（核心护城河）
- **开源数据集**：
  - **MICCAI MOOD Challenge** & **OpenOOD**（医学影像 OOD 检测标准评测框架：AUROC / FPR@95TPR / AUPR）
  - **自建与社区共建变异体模集**：全球缺乏“血管穿行神经干 / 神经异位漂浮”公开多普勒集，我们通过 [体模制作手册](docs/PHANTOM_AND_CALIBRATION_GUIDE.md) 推动低成本琼脂搏动变异体模开源基准共建
- **SOTA 模型与方法**：
  - 不确定性与 OOD：**Deep Ensembles**、**Evidential Deep Learning (EDL)**（单次前向输出认知不确定性，适合实时边缘推理）、**Mahalanobis Distance OOD**、**Energy-based OOD**
  - 拓扑约束：**clDice Loss (CVPR 2021)**（管状中心线连通性保持）、**Persistent Homology / Betti Number Loss**（显式约束连通分量与穿孔拓扑）
- **我们的后续优化任务**：
  - **训练期 `clDice` 拓扑正则 + 推理期物理 Hard Veto**：提升细小变异血管召回率，同时保证物理多普勒永远高于统计 AI 先验；
  - **3D 多普勒搏动频谱分类**：对体素时序做轻量 FFT/自相关分析，精准区分 `1.0–1.8 Hz` 动脉搏动与低频探头晃动伪影；
  - **扩充临床解剖先验库（`configs/priors/`）**：在现有肌间沟、股神经、锁骨上基础上继续扩展腋路、收肌管、坐骨神经、竖脊肌平面。

#### T4. 穿刺针 3D 轨迹追踪与防误扎毫米级预警
- **开源数据集**：
  - **US-Needle / Needle-in-Ultrasound**（平面内 In-plane 与平面外 Out-of-plane 针尖体模/离体组织超声数据集）
  - **PLUS / OpenIGTLink**（针尖 Pivot 标定与 6DoF 追踪开源测试集）
- **SOTA 模型与方法**：
  - 图像检测：**YOLOv11-Pose**（端到端关键点针尖+针轴回归，`< 5 ms`）、**Needle-UNet / W-Net**、**Radon/Hough + 局部光流**（平面外针尖微动检测）
  - 多模态融合：**Extended Kalman Filter (EKF) / Factor Graph**
- **我们的后续优化任务**：
  - **双模态 EKF 细针弯曲补偿**：以针尾外部 6DoF 预测为先验、超声实测针尖为观测，在线估计 21G/22G 细针穿入筋膜后的弯曲残差 $\Delta \mathbf{p}_{\text{bend}}$；
  - **陡峭进针（> 45°）声波丢失平滑接管**：自动提高外部 6DoF 权重并在 AR HUD 显示置信度包络锥。

#### T5. AR 眼镜 6DoF 多视角同步与非遮挡交互渲染
- **开源数据集与框架**：**TUM RGB-D / EuRoC MAV**（视觉-惯性 SLAM 漂移基准）+ **WebXR / OpenXR / Three.js / WebGPU / AprilTag 36h11**
- **SOTA 方法**：床旁刚体多面靶标 PnP + 眼镜端 VIO 紧耦合低通平滑闭环校正；医学 AR **Cutaway Portal 皮肤开窗深度遮罩** + 垂线/标尺/靶区十字准星多线索深度渲染
- **我们的后续优化任务**：
  - **WebRTC 二进制低延迟推流**：以 `WebRTC DataChannel (FlatBuffers) + H.264 VideoTrack` 替代 JSON/WebSocket，支持多副 AR 眼镜并发 `60–90 FPS`；
  - **床旁 `WorldAnchor` 低频抗漂移闭环**：解决消费级 AR 眼镜 10 分钟后 SLAM 漂移问题，维持多医生站位 `< 1.5 mm` 长期对齐。

### 后续算法架构演进优先级

- **P0（近期）**：接入轻量 **ONNX/TensorRT 超声分割 + Evidential 不确定性头** 替代仿真 AI 掩码，并在自制琼脂搏动体模上跑通真实 USB 超声采集卡闭环。
- **P1（中期）**：升级 **GPU 增量 3D 重建 + WebRTC 二进制低延迟推流 + EKF 针尖弯曲融合**，完成体模综合配准误差 `TRE < 2.0 mm` 定量评测。
- **P2（长期）**：联合临床麻醉科共建 **脱敏长尾解剖变异 OOD 基准集** 与全身体表神经阻滞 `APG` 先验生态。

> 详细展开版另存一份于 [docs/TASKS_DATASETS_SOTA.md](docs/TASKS_DATASETS_SOTA.md)，社区认领任务列表见 [docs/ROADMAP.md](docs/ROADMAP.md)。

---

## 仓库目录结构

```text
AR-Nerve-Block-3D/
├── configs/priors/           # 各阻滞部位解剖先验图 (肌间沟 / 股神经 NAVEL / 锁骨上防气胸)
├── proto/                    # 端-边统一通信协议 Schema
├── edge/                     # Python 边缘计算引擎
│   ├── adapters/             # 硬件抽象层（仿真器 / USB视频采集HSV多普勒 / AprilTag 6DoF）
│   ├── calibration/          # 三大标定解算器（N-wire 空间标定 / Pivot 针尖 / 互相关时间同步）
│   ├── safety/               # 多普勒 Hard Veto + 拓扑 OOD 状态机 + 3D SDF 防误扎引擎
│   └── tests/                # 标定精度与 OOD 安全引擎自动化测试
├── ml/                       # PyTorch 轻量 Attention U-Net + soft-clDice 训练与 ONNX 导出链路
│   ├── data/                 # Kaggle BP 超声神经数据集加载与 Subject-ID 防泄漏划分
│   ├── losses/               # Shit et al. (CVPR 2021) soft-clDice 拓扑损失函数
│   ├── models/               # 轻量 Attention U-Net 与像素级预测熵 H 计算
│   └── tests/                # 零数据依赖 synthetic smoke test (前向/clDice/ONNX校验)
├── webxr/                    # TypeScript + Three.js + WebXR 3D 导航前端
├── hardware/                 # 开源 3D 打印图纸 (.scad) 与百元级体模 BOM/装配指南 (BOM_AND_ASSEMBLY.md)
└── docs/                     # 架构设计、体模标定手册、任务与 SOTA 路线、开源发布包
```

---

## 快速启动（M0 零硬件闭环原型）

```bash
# 安装依赖
make install

# 一键同时启动边缘计算引擎 (8765) 与 WebGL/WebXR 前端 (5173)
make demo
```

运行自动化单元测试与前端构建校验：

```bash
make test
make ml-test
make build
```

浏览器打开 `http://localhost:5173`，即可体验：
- 一键切换 5 种临床解剖与 OOD 压测场景（肌间沟常规/血管穿行/异位漂浮、股神经 NAVEL 旋股动脉穿支、锁骨上臂丛胸膜防气胸）；
- 对比 **纯统计 AI 模式** vs **多普勒 Hard Veto + 拓扑 OOD 护航模式**；
- 交互式扫查超声探头实时刷出 2D-to-3D 重建体素点云、推进穿刺针观察毫米级 SDF 防误扎预警，并切换多医生视角或点击 **Enter AR（WebXR）**。

---

## 🛠️ 百元级开源硬件与搏动体模复现入口

想用真实临床线阵超声 + 开源 6DoF 追踪跑通全链路标定与“血管穿行神经干”物理测试？请按以下入口直接复现（全套耗材约 **¥95–¥130**）：

- **物料清单、3D 打印参数与完整装配步骤**：👉 **[hardware/BOM_AND_ASSEMBLY.md](hardware/BOM_AND_ASSEMBLY.md)**
- **三大标定原理与体模实操手册**：👉 **[docs/PHANTOM_AND_CALIBRATION_GUIDE.md](docs/PHANTOM_AND_CALIBRATION_GUIDE.md)** · **[docs/EP03_CALIBRATION_WALKTHROUGH.md](docs/EP03_CALIBRATION_WALKTHROUGH.md)**
- **参数化 OpenSCAD 开源图纸（CERN-OHL-S v2）**：
  - [`hardware/n_wire_calibration_tank.scad`](hardware/n_wire_calibration_tank.scad)（双层 6 线 N-Wire 空间标定水槽 + AprilTag 法兰）
  - [`hardware/world_anchor_rig.scad`](hardware/world_anchor_rig.scad)（三面 120° 床旁 `WorldAnchor` 多视角 AprilTag 参考架）

### 一键导出 `.stl` 3D 打印文件

本仓库仅托管轻量 `.scad` 参数源码；安装 OpenSCAD 后（macOS: `brew install --cask openscad` / Ubuntu: `sudo apt-get install -y openscad`），在仓库根目录执行以下命令即可一键导出两套打印文件至 `hardware/stl/`：

```bash
mkdir -p hardware/stl && \
OPENSCAD_BIN=$(command -v openscad || echo "/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD") && \
"$OPENSCAD_BIN" -o hardware/stl/n_wire_calibration_tank.stl hardware/n_wire_calibration_tank.scad && \
"$OPENSCAD_BIN" -o hardware/stl/world_anchor_rig.stl hardware/world_anchor_rig.scad
```

## 开源共建（License）
- 软件代码采用 **Apache-2.0** 协议，3D 打印硬件图纸采用 **CERN-OHL-S v2** 协议。
- 详见 [CONTRIBUTING.md](CONTRIBUTING.md)，欢迎医学影像、计算机视觉、XR 开发者与临床麻醉医生共同参与共建！
