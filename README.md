# AR-Nerve-Block-3D

**AR 眼镜下 3D 视角神经阻滞导航与拓扑异常防呆系统（开源原型）**

> [!CAUTION]
> **临床安全与合规声明（Research & Simulation Only）**
> 本项目目前仅用于 **科研验证、医学教育与体模（Phantom）仿真测试**，非获批临床医疗器械，**严禁直接用于人体临床穿刺决策**。

## 项目简介

`AR-Nerve-Block-3D` 面向超声引导区域神经阻滞（UGRA），直击两大临床痛点：
1. **传统 2D 超声缺乏三维空间感**：术者需在脑中将 2D 切面与穿刺针空间位置对齐，不同站位（主刀/助手/带教）视角割裂；
2. **纯统计 AI 在长尾解剖变异（OOD）下易漏检误判**：面对**血管穿行神经干**、**神经异位漂浮**等罕见变异，纯统计分割模型容易输出“高置信度错误”。

### 核心技术亮点
- **实时徒手超声 2D-to-3D 重建**：端-边解耦架构，增量式 3D 体素网格 + 3D SDF（有符号距离场），同步叠加实时 2D 超声切面以供目视校验。
- **彩色多普勒物理强约束（Hard Veto）**：结合探头运动门控与 3D 时序 Log-Odds 累积去闪烁伪影，物理确认血流强制覆写为 `VESSEL_NO_GO`，杜绝 AI 先验压制真实血管信号。
- **拓扑异常主动预警（Topological OOD）**：基于解剖先验图（APG）实时监测跨模态冲突、血管穿行包络、神经异位漂浮与认知不确定性，触发三级安全降级状态机（`NORMAL` → `CAUTION_REVIEW` → `OOD_LOCKOUT`）。
- **WebGL / WebXR 6DoF 多视角同步与毫米级预警**：支持多视角同步（主刀/对侧助手/正交/WebXR AR 模式）、皮肤 Cutaway 深度视窗、针尖前瞻外推距离 $d_{\text{pred}}$ 及 `< 1.5 mm` 声光防误扎预警。

---

## 技术任务拆解、开源数据集与 SOTA 路线

我们将系统拆解为 5 个可独立迭代与共建的算法/工程子任务，完整开源数据集、SOTA 模型选型及后续架构优化路线见 **[docs/TASKS_DATASETS_SOTA.md](docs/TASKS_DATASETS_SOTA.md)**：

| 子任务 | 核心开源数据集 | 代表 SOTA 模型 / 方法 | 后续架构优化重点 |
| :--- | :--- | :--- | :--- |
| **T1. 超声解剖实时分割** | Kaggle Nerve US、US-43d、RadImageNet | nnU-Net v2、MedSAM2、MemSAM、U-Mamba | 教师-学生蒸馏 + 时序记忆去散斑闪烁（`< 10 ms`） |
| **T2. 徒手 2D-to-3D 重建** | MICCAI TUS-REC 2024、SlicerIGT-PLUS、Ultra-NeRF | DCL-Net、MoNet、FiMA/RecON、3DGS-US | 追踪器+散斑弱传感混合容错 + GPU 增量 SDF |
| **T3. 多普勒约束与拓扑 OOD** | MICCAI MOOD、OpenOOD + 自建变异体模集 | Deep Ensembles、EDL、clDice、Persistent Homology | 训练期 clDice 拓扑约束 + 3D 搏动频谱去伪影 |
| **T4. 穿刺针 3D 轨迹追踪** | US-Needle、PLUS/OpenIGTLink 体模集 | YOLOv11-Pose、Needle-UNet、Radon + EKF | 外部 6DoF 与图像 EKF 融合 + 细针弯曲补偿 |
| **T5. AR 6DoF 多视角同步** | TUM RGB-D、EuRoC（SLAM 基准）+ WebXR | AprilTag PnP + VIO 闭环、Cutaway 遮罩 | WebRTC 二进制流 + 多副 AR 眼镜低频抗漂移重对齐 |

---

## 仓库目录结构

```text
AR-Nerve-Block-3D/
├── configs/priors/           # 各阻滞部位解剖先验图 (APG YAML)
├── proto/                    # 端-边统一通信协议 Schema
├── edge/                     # Python 边缘计算引擎
│   ├── adapters/             # 硬件抽象层（仿真器 / USB视频采集HSV多普勒 / AprilTag 6DoF）
│   ├── calibration/          # 三大标定解算器（N-wire 空间标定 / Pivot 针尖 / 互相关时间同步）
│   ├── safety/               # 多普勒 Hard Veto + 拓扑 OOD 状态机 + 3D SDF 防误扎引擎
│   └── tests/                # 标定精度与 OOD 安全引擎自动化测试
└── webxr/                    # TypeScript + Three.js + WebXR 3D 导航前端
```

### 运行自动化单元测试（标定 + OOD 安全引擎）

```bash
cd edge
python3 -m unittest discover -s tests -v
```

---

## 快速启动（M0 零硬件闭环原型）

### 1. 启动边缘计算引擎（Edge Server）

```bash
cd edge
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8765
```

### 2. 启动 WebGL / WebXR 3D 前端

```bash
cd webxr
npm install
npm run dev
```

浏览器打开 `http://localhost:5173`，即可体验：
- 一键切换 3 种临床解剖场景：**常规肌间沟臂丛**、**血管穿行神经干（OOD）**、**神经异位漂浮（OOD）**；
- 对比 **纯统计 AI 模式** vs **多普勒 Hard Veto + 拓扑 OOD 护航模式**；
- 交互式扫查超声探头、推进/调整穿刺针角度，实时观察 3D 切面、毫米级 SDF 距离与防误扎声光预警；
- 切换多医生视角或点击 **Enter AR（WebXR）** 进入空间视图。

## 开源共建（License）
- 代码采用 **Apache-2.0** 协议开源。
- 欢迎医学影像、计算机视觉、WebXR 开发者与临床麻醉医生共同参与共建！
