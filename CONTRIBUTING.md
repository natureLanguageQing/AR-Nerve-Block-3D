# 参与共建指南 (Contributing to AR-Nerve-Block-3D)

欢迎医学影像、计算机视觉、WebXR 开发者、硬件极客以及临床麻醉医生共同参与 `AR-Nerve-Block-3D` 的开源共建！

## 欢迎贡献的四个方向

1. **临床麻醉医生**：
   - 在 `configs/priors/` 中补充更多阻滞部位（如锁骨上、腋路、股神经、收肌管、坐骨神经）的解剖先验配置与罕见变异案例描述；
   - 评审 AR HUD 交互与防误扎告警阈值，确保临床视角下的非遮挡与低认知负荷。
2. **医学影像与 CV 算法开发者**：
   - 接入轻量实时 B-mode 神经/血管分割权重（ONNX / TensorRT）与不确定性估计头；
   - 优化 2D-to-3D 增量重建（体素插值、Marching Cubes 网格平滑）与细针弯曲图像追踪。
3. **WebGL / WebXR 前端开发者**：
   - 优化皮肤 Cutaway 深度遮罩与多副 AR 眼镜（Quest 3 / Magic Leap 2 / XREAL 等）WebXR Spatial Anchor 同步体验；
   - 探索 WebRTC DataChannel 低延迟二进制定点网格传输。
4. **硬件与体模开发者**：
   - 贡献开源 3D 打印 STL（N-wire 标定水槽、超声探头/穿刺针刚体 AprilTag 夹具、床旁 `WorldAnchor`）；
   - 编写低成本琼脂/硅胶搏动管体模制作与 TRE 实测报告。

## 提交 PR 前本地检查

```bash
# 1. 运行 Python 边缘引擎与标定单元测试
cd edge && python3 -m unittest discover -s tests -v

# 2. 运行 WebXR 前端 TypeScript 严格检查与构建
cd ../webxr && npm ci && npm run build
```

> **安全红线**：本项目严禁上传任何包含患者个人隐私信息（PHI / 未去标识化 DICOM）的影像数据。
