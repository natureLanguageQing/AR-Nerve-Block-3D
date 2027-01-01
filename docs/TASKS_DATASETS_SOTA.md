# 任务拆解、开源数据集、SOTA 模型与算法架构优化路线

本文将 `AR-Nerve-Block-3D` 拆解为 **5 个核心技术子任务**，梳理每个任务对应的**主流开源数据集**、**学术/工业界 SOTA 模型**，以及本项目下一阶段的**算法与工程架构优化路线**，方便医学影像、CV、XR 开发者和临床研究者快速切入共建。

---

## 一、 核心任务全景总览

| 任务模块 | 核心临床目标 | 代表开源数据集 | 代表 SOTA 模型 / 方法 | 延迟目标 |
| :--- | :--- | :--- | :--- | :---: |
| **T1. 超声解剖实时分割** | 精准识别神经干、动静脉、筋膜与肺胸膜 | Kaggle Nerve US / RadImageNet / US-43d / BUSI | nnU-Net v2、MedSAM2、MemSAM、U-Mamba、SegFormer-B0 | `< 10 ms` |
| **T2. 徒手 2D-to-3D 重建** | 将连续 2D 切片实时融合为可测距 3D 体素/网格 | MICCAI TUS-REC 2024 / SlicerIGT-PLUS / Ultra-NeRF | DCL-Net、MoNet、FiMA/RecON、Ultra-NeRF、3DGS-US | `< 15 ms` |
| **T3. 多普勒强约束与拓扑 OOD** | 拦截血管穿行神经干、神经异位漂浮等长尾变异 | MICCAI MOOD / OpenOOD + 自建变异体模基准 | Deep Ensembles、EDL、clDice、Persistent Homology | `< 5 ms` |
| **T4. 穿刺针 3D 轨迹与防误扎** | 平面内/外针尖追踪、细针弯曲补偿与毫米级预警 | US-Needle / PLUS-OpenIGTLink 针尖体模集 | YOLOv11-Pose、Needle-UNet、Radon+EKF 融合 | `< 5 ms` |
| **T5. AR 6DoF 多视角配准渲染** | 多医生同屏无错位直视皮下靶区，消除深度错觉 | TUM RGB-D / EuRoC（SLAM 基准）+ WebXR/OpenXR | AprilTag PnP + VIO 闭环、Cutaway Portal 遮罩渲染 | `< 16 ms` |

---

## 二、 分任务详细拆解（数据集 + SOTA + 优化方向）

### T1. 2D 超声解剖结构实时语义分割（B-mode Segmentation）

- **开源数据集**：
  - **Kaggle Ultrasound Nerve Segmentation**：经典颈部臂丛神经 B-mode 分割数据集（5,635 张训练图像），适合快速建立肌间沟臂丛基线。
  - **US-43d / RadImageNet（超声子集）**：大规模多中心、多器官超声预训练数据集，用于提升跨超声机型（飞利浦/GE/迈瑞/掌超）的域泛化能力。
  - **CAMUS / EchoNet-Dynamic / BUSI**：辅助进行超声散斑特征预训练与低回声管腔/边界特征迁移。
- **SOTA 模型**：
  - **精度上限教师模型**：**nnU-Net v2**（医学分割自适应标杆）、**MedSAM / MedSAM2**（强零样本泛化）、**MemSAM**（引入时序记忆机制，专门解决超声视频帧间闪烁）。
  - **边缘实时学生模型**：**U-Mamba / LightM-UNet**（长距离上下文建模）、**SegFormer-B0**、**MobileSAM**（经 TensorRT FP16 / ONNX Runtime 量化后可跑 `< 10 ms`）。
- **我们的算法与架构优化任务**：
  1. **教师-学生知识蒸馏**：用 `MedSAM2` + `nnU-Net v2` 在多部位超声上生成高质量伪标签，蒸馏至轻量双头网络（主分割头 + 认知不确定性头）。
  2. **时序记忆融合（Temporal ConvGRU / Optical Flow Warping）**：利用探头连续扫查的帧间相关性抑制单帧散斑抖动，降低假阳性。

---

### T2. 实时徒手超声 2D-to-3D 重建（Freehand 3D Ultrasound）

- **开源数据集**：
  - **MICCAI TUS-REC 2024 Challenge Dataset**（UCL 开源）：目前最权威的大规模徒手超声 3D 重建基准，包含真实光学追踪 6DoF 位姿与前臂连续扫查序列。
  - **SlicerIGT / PLUS Toolkit 开源体模集**：含标准 N-wire 标定序列与 3D 血管体模扫描数据，可直接验证标定与体素重建 TRE。
  - **Ultra-NeRF 开源脊柱/体模 3D 超声数据**：用于对比隐式神经表示与传统体素重建的画质与速度。
- **SOTA 模型**：
  - **弱传感器/无传感器轨迹估计**：**DCL-Net**（Deep Contextual Learning，挖掘相邻帧散斑去相关估计面外位移）、**MoNet**、**FiMA / RecON**（TUS-REC 2024 时序 Transformer 架构）。
  - **3D 几何与渲染表示**：**Ultra-NeRF**（融合声波衰减物理模型的神经辐射场）、**3DGS-US / UltraGS**（3D Gaussian Splatting 超声体渲染）、以及临床实时首选的 **GPU 增量式 Distance-Weighted Voxel Grid + 3D SDF**。
- **我们的算法与架构优化任务**：
  1. **混合位姿容错（Tracker + Sensorless Fallback）**：正常由光学/EM/AprilTag 追踪器主导；当术者手部短暂遮挡 Marker 时，自动切入轻量时序散斑网络短时补帧（< 1 s），避免重建断层。
  2. **GPU (CUDA/Taichi) 增量 Marching Cubes + SDF 引擎**：将当前 Python/NumPy 粗网格升级为 `0.5 mm` 分辨率 GPU 增量重建，仅对变化 Chunk 做 `Int16` 顶点量化并通过 WebRTC DataChannel 推送。

---

### T3. 彩色多普勒物理强约束与拓扑 OOD 异常主动预警（核心差异化模块）

- **开源数据集**：
  - **MICCAI MOOD Challenge** & **OpenOOD**：提供标准的医学影像 OOD 检测评测协议（AUROC / FPR@95TPR / AUPR）。
  - **临床长尾空白与共建基准**：目前全球缺乏公开的“血管穿行神经干 / 神经异位漂浮”多普勒标注集。本项目通过 `docs/PHANTOM_AND_CALIBRATION_GUIDE.md` 推动社区共建 **低成本搏动体模 OOD 基准集**，并结合物理仿真合成变异数据。
- **SOTA 模型与方法**：
  - **不确定性与 OOD 检测**：**Deep Ensembles**（公认校准最优的认知不确定性基线）、**Evidential Deep Learning (EDL)**（单次前向即可输出不确定性，适合实时边缘推理）、**Mahalanobis Distance OOD**、**Energy-based OOD**。
  - **拓扑约束方法**：**clDice Loss (CVPR 2021)**（保持血管/神经管状中心线连通性）、**Persistent Homology / Betti Number Loss**（显式约束连通分量数与穿孔拓扑）。
- **我们的算法与架构优化任务**：
  1. **训练期拓扑正则 + 推理期物理硬否决**：训练分割网络时加入 `clDice` 提升细小变异血管召回率；推理期保留 **运动门控 + 3D 多普勒 Log-Odds Hard Veto**，确保物理信号永远高于统计先验。
  2. **多普勒搏动频谱分类（动脉 vs 静脉 vs 伪影）**：在 3D 体素时间序列上做轻量 FFT/自相关分析，精确区分搏动小动脉（`1.0–1.8 Hz`）与探头低频晃动伪影。
  3. **可扩展解剖先验图（APG）DSL**：继续扩充锁骨下、腋路、收肌管、坐骨神经、竖脊肌平面等 `configs/priors/*.yaml` 先验库。

---

### T4. 穿刺针 3D 轨迹追踪与防误扎毫米级预警

- **开源数据集**：
  - **US-Needle / Needle-in-Ultrasound 公开体模与离体组织数据集**（含平面内 In-plane 与平面外 Out-of-plane 针尖标注）。
  - **PLUS / OpenIGTLink 针尖标定与追踪开源数据**。
- **SOTA 模型与方法**：
  - **超声图像针尖检测**：**Needle-UNet / W-Net**、**YOLOv11-Pose**（直接回归针尖关键点与针轴方向向量，端到端 `< 5 ms`）、**Radon/Hough 变换 + 局部光流**（捕获平面外针尖推挤组织的微位移）。
  - **多模态融合**：**Extended Kalman Filter (EKF) / Factor Graph** 融合针尾外部 6DoF 位姿与图像实测针尖。
- **我们的算法与架构优化任务**：
  1. **细针弯曲在线补偿（Needle Deflection EKF）**：利用外部追踪预测针尖位置作为先验，B-mode 图像实测针尖作为观测，在线估计 21G/22G 细针穿入筋膜后的弯曲残差 $\Delta \mathbf{p}_{\text{bend}}$。
  2. **陡峭进针（> 45°）声波丢失平滑接管**：当超声图像针体回声信噪比骤降时，自动提升外部 6DoF 观测权重并在 AR HUD 显示置信度包络锥（Uncertainty Cone）。

---

### T5. AR 眼镜 6DoF 多视角同步与临床防深度错觉渲染

- **开源数据集与框架**：
  - **TUM RGB-D / EuRoC MAV**（用于评测视觉-惯性 SLAM 与重定位漂移误差）。
  - **OpenXR / WebXR Device API / Three.js / WebGPU / AprilTag 36h11**。
- **SOTA 方法**：
  - **空间锚点与抗漂移**：床旁刚体多面靶标 PnP + 眼镜端 VIO 紧耦合低通平滑闭环校正（借鉴 ORB-SLAM3 / OpenVINS 闭环思想）。
  - **医学 AR 深度感知可视化**：**Cutaway Portal Occlusion**（皮肤开窗深度缓冲遮罩）+ **多线索深度标尺**（垂线投影、毫米刻度、靶区十字准星、非遮挡空间音频）。
- **我们的算法与架构优化任务**：
  1. **传输协议升级**：将边缘-前端的增量网格与实时 2D 切面从 WebSocket JSON 升级为 **WebRTC DataChannel（二进制 FlatBuffers）+ WebRTC VideoTrack（H.264 低延迟视频流）**，支撑多副 AR 眼镜并发 `60–90 FPS`。
  2. **多端共享空间锚点自动重对齐**：在 WebXR 端接入 `XRAnchor` + 相机 AprilTag 周期性检测，实现主刀/助手/带教多站位 `< 1.5 mm` 长期无漂移同步。

---

## 三、 后续算法架构演进优先级（工程落地顺序）

1. **P0（近期）**：接入轻量 **ONNX/TensorRT 超声分割 + Evidential 不确定性头**（替代仿真 AI 掩码），并在自制琼脂搏动体模上跑通真实 USB 采集卡闭环。
2. **P1（中期）**：升级 **GPU 增量 3D 重建 + WebRTC 二进制低延迟推流**，叠加 **EKF 针尖弯曲融合**，完成体模 TRE `< 2.0 mm` 定量评测报告。
3. **P2（长期）**：联合多中心麻醉科共建 **脱敏长尾解剖变异 OOD 基准集** 与多部位 `APG` 先验生态，推动开源社区标准化评测。
