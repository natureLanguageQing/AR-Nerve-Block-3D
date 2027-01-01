# AR-Nerve-Block-3D 系统架构设计

## 1. 端-边-渲染解耦架构

为满足临床手眼协调所需的 `< 50–80 ms` 端到端延迟，同时避免移动端 AR 眼镜算力过载，系统采用 **边缘计算节点（Edge）+ 多端 WebXR 轻量渲染（Client）** 架构：

```text
[超声采集卡/探头流 + 6DoF 追踪器]  (或 M0 零硬件解剖变异仿真器)
                 │
                 ▼
┌──────────────────────────────────────────────────────────┐
│  Edge Compute Node (edge/)                               │
│  1. PoseRingBuffer SLERP + 互相关时间同步 Δt_sync         │
│  2. 3D 增量体素融合 + 运动门控彩色多普勒 Hard Veto        │
│  3. 解剖先验图 (APG) 四类拓扑 OOD 检测 + 安全降级状态机   │
│  4. 3D SDF 针尖实时距离 d_curr & 8mm 前瞻距离 d_pred      │
└──────────────────────────────────────────────────────────┘
                 │ WebSocket (ws://host:8765/ws)
                 ▼
┌──────────────────────────────────────────────────────────┐
│  Multi-Client WebGL / WebXR (webxr/)                     │
│  - 皮肤 Cutaway 深度视窗 + 实时 2D 斜切面投影             │
│  - 3D 神经/血管脉动渲染 + 针轨与最近血管垂线              │
│  - 多医生 6DoF 视角同步 + WebXR AR + 空间音频防误扎预警   │
└──────────────────────────────────────────────────────────┘
```

## 2. 物理强约束与拓扑 OOD 防呆机制

- **彩色多普勒 Hard Veto**：探头高速移动/晃动帧由运动门控拦截（防止闪烁伪影污染 3D 地图）；稳定帧经 3D Log-Odds 时序累积确认为 `VESSEL_NO_GO` 后拥有最高优先级，强制覆写任何统计 AI 预测。
- **四类 OOD 触发器**：
  1. `CONFLICT_VESSEL_IN_NERVE`：物理确认血管与 AI 预测神经在 3D 体素中发生交叠；
  2. `TOPO_VESSEL_PIERCING`：血管中心线穿透神经干 3D 包络；
  3. `TOPO_ECTOPIC_NERVE`：神经相对主干动脉的 3D 马氏距离平方 $D_M^2 > 11.34$；
  4. `AI_LOW_CONFIDENCE`：靶区预测熵超过阈值。
- **三级安全降级状态机**：`NORMAL` → `CAUTION_REVIEW`（黄灯线框复核）→ `OOD_LOCKOUT`（红灯锁定推荐路径、高亮冲突体素并强提示切回原始 2D 多普勒切面）。

## 3. 统一坐标链与毫米级误差预算（TRE < 2.0 mm）

所有设备统一注册到床旁/体表刚体参考架 `WorldAnchor`（世界系 $W$）：
- 超声像素映射：$\mathbf{p}_W = T_W^P(t) \cdot T_P^I \cdot \operatorname{diag}(s_x, s_y, 1, 1) \cdot [u, v, 0, 1]^T$
- 穿刺针尖映射：$\mathbf{p}_{\text{tip}, W} = T_W^N(t) \cdot [\mathbf{t}_{\text{pivot}}, 1]^T + \Delta \mathbf{p}_{\text{bend}}(t)$

| 误差项 | 目标 RMS 预算 | 对应模块 |
| :--- | :---: | :--- |
| 追踪器测量误差 | `0.4 mm` | `edge/adapters/tracker_apriltag.py` |
| 探头空间标定 $T_P^I$ | `0.6 mm` | `edge/calibration/n_wire.py` |
| 时间同步插值残差 | `0.2 mm` | `edge/calibration/temporal.py` |
| 针尖标定与弯曲残差 | `0.6 mm` | `edge/calibration/pivot.py` |
| 软组织按压/呼吸形变 | `1.0 mm` | 3D 叠加实时 2D 切面校验 + `1.5 mm` SDF 安全裕度 |
| **综合 TRE** | **`≈ 1.4 mm`** | **满足 `< 2.0 mm` 临床实用红线** |
