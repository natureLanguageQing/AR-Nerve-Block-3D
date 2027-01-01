# AR-Nerve-Block-3D 系统架构设计（Architecture）

> 维护单位：**贝能达医养康研究院**  
> 适用范围：科研教学与体模（Phantom）仿真验证（非获批临床医疗器械）

## 1. 设计原则：端-边-渲染解耦

WebXR AR 眼镜受限于移动端算力、显存与主线程帧率预算，**不直接承担超声采集、AI 分割、3D 体素重建与 SDF 计算**。系统采用三层解耦架构：

```text
[超声采集卡 / 位姿追踪器] (或零硬件仿真器 edge/adapters/simulator.py)
            │
            ▼
┌──────────────────────────────────────────────────────────┐
│  Edge Compute Node (edge/server.py · Python + FastAPI)   │
│  1. B-mode + Color Doppler 切面合成/采集 & 时间戳对齐     │
│  2. 探头运动门控 + 3D 体素 Log-Odds 多普勒 Hard Veto      │
│  3. 解剖先验图 (APG) 四类拓扑 OOD 检测 & 安全降级状态机    │
│  4. 穿刺针 3D 轨迹与 SDF 当前/前瞻 8 mm 防误扎预警        │
└──────────────────────────────────────────────────────────┘
            │ WebSocket (高频状态轨 + 实时 2D 切面)
            ▼
┌──────────────────────────────────────────────────────────┐
│  WebGL / WebXR Client (webxr/src/main.ts · Three.js)     │
│  皮肤 Cutaway 深度视窗 · 多医生 6DoF 视角同步 · 声光预警   │
└──────────────────────────────────────────────────────────┘
```

## 2. 统一坐标树（WorldAnchor `W`）

- **世界原点 $W$**：贴近穿刺区/床旁的刚体参考靶标（`WorldAnchor`），所有坐标系统一挂在 $W$ 下。
- **超声像素到世界系**：
  $$\mathbf{p}_W = T_W^P(t) \cdot T_P^I \cdot \operatorname{diag}(s_x, s_y, 1, 1) \cdot [u, v, 0, 1]^T$$
- **多副 AR 眼镜同步**：边缘端只广播 $W$ 系数据，各眼镜通过识别同一锚点求得 $T_{H_i}^W = (T_W^{H_i})^{-1}$ 各自渲染。

## 3. 核心护城河：多普勒 Hard Veto + 拓扑 OOD 状态机

| 防线 | 实现位置 | 触发条件 / 行为 |
| :--- | :--- | :--- |
| **运动门控** | `edge/safety/engine.py` | 探头速度 `‖v‖ > 30 mm/s` 或闪烁伪影时暂停累积多普勒 Log-Odds |
| **Hard Veto 硬否决** | `edge/safety/engine.py` | 物理确认血流（`P ≥ 0.75` 且 `hits ≥ 3`）强制覆写 `VESSEL_NO_GO` |
| **四类 OOD 触发器** | `configs/priors/*.yaml` | `CONFLICT_VESSEL_IN_NERVE`、`TOPO_VESSEL_PIERCING`、`TOPO_ECTOPIC_NERVE`（`D² > 11.34`）、`AI_LOW_CONFIDENCE`（`H > 0.42`） |
| **Fail-Safe 状态机** | `edge/safety/engine.py` | `NORMAL` → `CAUTION_REVIEW`（线框警示）→ `OOD_LOCKOUT`（隐藏推荐路径 + 置顶 2D 切面） |

## 4. 毫米级误差预算（RMS）

| 误差来源 | 目标预算 (RMS) | 控制手段 |
| :--- | :---: | :--- |
| 追踪器硬件误差 | `0.4 mm` | 光学红外 / EM / 多面 AprilTag + IMU |
| 探头空间标定 $T_P^I$ | `0.6 mm` | N-Wire 3D 打印体模闭式标定（对齐 PLUS Toolkit） |
| 时间同步残差 $\Delta t_{\text{sync}}$ | `0.2 mm` | 互相关标定 + 位姿缓冲 SLERP 插值 |
| 针尖 Pivot 与弯曲残差 | `0.6 mm` | Pivot Calibration + 卡尔曼残差校正 |
| 软组织形变 | `1.0 mm` | 3D 中叠加实时 2D 切面目视复核 |
| **综合 TRE 预算** | **`≈ 1.4 mm`** | **与 `1.5 mm` SDF 红灯防误扎阈值严格匹配** |

## 5. 参考论文与开源基准

- **PLUS Toolkit**: Lasso et al., *IEEE TBME*, 2014 (`DOI: 10.1109/TBME.2014.2322864`)
- **Trackerless 3D US**: Prévost et al., *Medical Image Analysis*, 2018
- **DCL-Net**: Guo et al., *MICCAI*, 2020
- **TUS-REC 2024 Dataset**: *MICCAI 2024* (100 volunteers, 2,400 scans, 1.2M optical-tracked frames)
- **nnU-Net**: Isensee et al., *Nature Methods*, 2021
- **clDice Topological Loss**: Shit et al., *CVPR*, 2021
- **Brachial Plexus Dataset**: Kaggle Ultrasound Nerve Segmentation Challenge
