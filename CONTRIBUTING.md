# 参与共建指南（Contributing Guide）

欢迎医学影像、计算机视觉、WebXR 开发者与临床麻醉医生加入 **AR-Nerve-Block-3D** 开源共建！

## 1. 新手友好任务（Good First Issues）

1. **新增阻滞部位解剖先验图**：参考 `configs/priors/interscalene_brachial_plexus.yaml`，新增：
   - `supraclavicular_brachial_plexus.yaml`（锁骨上臂丛）
   - `femoral_nerve.yaml`（股神经）
   - `adductor_canal.yaml`（收肌管）
2. **新增硬件适配器**：在 `edge/adapters/` 下实现 USB/HDMI 超声采集卡或 AprilTag/IMU 追踪器适配，遵循统一时间戳输出契约。
3. **补齐 M1 标定工具**：在 `edge/calibration/` 下实现 N-Wire 空间标定、Pivot 针尖标定与互相关时间同步脚本。
4. **WebXR 体验优化**：增强皮肤 Cutaway 深度遮罩、标尺刻度与多语言提示。

## 2. 本地验证要求（提交 PR 前必跑）

### Python 边缘引擎测试
```bash
cd edge
python3 -m unittest discover -s tests -v
```

### WebXR 前端编译与构建
```bash
cd webxr
npm ci && npm run build
```

## 3. 安全与合规要求

- 所有数据与示例体模必须经过 **去标识化**，严禁提交包含患者隐私的影像。
- 所有新增功能不得绕过或弱化 `Hard Veto` 安全降级状态机。
- 提交代码即表示同意以 **Apache-2.0** 协议授权开源，并遵守“仅用于科研教学与体模仿真验证”的免责声明。
