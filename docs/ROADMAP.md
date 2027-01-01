# AR-Nerve-Block-3D Roadmap & Good First Issues

## 已完成里程碑

- [x] **M0 零硬件闭环原型**：3D 肌间沟/股神经仿真器、多普勒 Hard Veto、四类拓扑 OOD 状态机、WebGL/WebXR 实时 3D 导航与空间音频防误扎预警
- [x] **M1 标定与开源硬件底座**：Pivot 针尖标定、互相关时间同步 + SLERP 环形缓冲、N-wire 空间标定、UVC 视频采集 HSV 多普勒提取、AprilTag `WorldAnchor` 接口、OpenSCAD 3D 打印图纸与低成本体模教程
- [x] **边缘推理性能优化**：向量化切片 SDF 与增量体素冲突统计（稳态单帧延迟 `3.76 ms`）
- [x] **开源工程化**：Apache-2.0 / CERN-OHL-S 许可、GitHub Actions CI、中英双语发布包

---

## 欢迎认领的下一阶段任务（Good First Issues）

### M2：真实体模与多副 AR 眼镜 6DoF 同步
- [ ] **Issue #1（CV / 超声分割）**：接入轻量 ONNX / TensorRT B-mode 神经血管实时分割模型（支持 2-3 头 Deep Ensemble 认知不确定性输出）
- [ ] **Issue #2（WebXR 多端同步）**：在 Quest 3 透视 / Magic Leap 2 / XREAL 上实现基于 `world_anchor_rig.scad` 的低频抗漂移重对齐
- [ ] **Issue #3（实时 3D 网格传输）**：在 `edge/reconstruction/` 中接入增量 Marching Cubes + Int16 顶点量化，通过 WebSocket 二进制帧推送到 Three.js
- [ ] **Issue #4（硬件实测报告）**：按 `PHANTOM_AND_CALIBRATION_GUIDE.md` 制作琼脂搏动体模并提交实测 TRE 与 OOD 检出率报告

### M3：多部位解剖先验库与开放基准
- [ ] **Issue #5（临床麻醉先验）**：新增 `configs/priors/supraclavicular_brachial_plexus.yaml`（锁骨上臂丛，新增胸膜 `PLEURA_NO_GO` 防气胸约束）
- [ ] **Issue #6（临床麻醉先验）**：新增 `configs/priors/adductor_canal.yaml`（收肌管隐神经阻滞）
- [ ] **Issue #7（公开 OOD 评测集）**：构建去标识化体模超声+多普勒 OOD 长尾变异基准集
