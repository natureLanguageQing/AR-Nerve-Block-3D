# AR-Nerve-Block-3D v0.1.0 开源发布宣传包

> 包含：GitHub Release Notes（中英双语）、技术社区/公众号首发长文、60 秒实操演示脚本。

---

## 一、 GitHub Release Notes (`v0.1.0-alpha`)

### 🩺 AR-Nerve-Block-3D v0.1.0-alpha — Open-Source 3D/AR Ultrasound Nerve Block Navigation & Topological OOD Safety

> **Disclaimer**: For research, education, and phantom simulation only. Not a certified clinical medical device.

**Highlights**
- **Zero-Hardware M0 WebGL/WebXR Prototype**: Clone and run in 2 minutes with a built-in 3D ultrasound + Color Doppler phantom simulator supporting 4 clinical scenarios:
  - Interscalene Brachial Plexus (Normal / Aberrant Piercing Artery OOD / Ectopic Floating Nerve OOD)
  - Femoral Nerve Block — NAVEL layout (Aberrant LCFA Branch Piercing OOD)
- **Color Doppler Physical Hard Veto + Topological OOD Engine**:
  - Motion-gated 3D Log-Odds Doppler accumulation to reject probe-shake flash artifacts.
  - Physical `VESSEL_NO_GO` hard override prevents overconfident statistical AI from suppressing real blood flow.
  - Fail-Safe State Machine (`NORMAL` → `CAUTION_REVIEW` → `OOD_LOCKOUT`) with real-time 3D SDF needle proximity & 8 mm forward lookahead alerts (`< 1.5 mm` DANGER).
- **M1 Calibration & Hardware Adapter Suite**:
  - Needle Pivot Calibration (robust MAD outlier rejection), Cross-Correlation Temporal Sync + SLERP `PoseRingBuffer`, and N-Wire Spatial Calibration ($T_P^I$ via Kabsch SVD).
  - Pluggable UVC/HDMI capture-card adapter (HSV Color Doppler separation) & AprilTag `WorldAnchor` 6DoF interface.
- **Performance**: Vectorized slice SDF & incremental voxel conflict tracking achieving `3.76 ms` steady-state edge latency.

---

## 二、 技术社区 / 公众号 / 知乎首发长文草稿

### 标题备选
1. 《开源｜当神经阻滞遇上 AR 眼镜与拓扑防呆：我们做了一套能拦截“血管穿行神经干”的 3D 超声导航原型》
2. 《别让 AI 在罕见解剖变异上“自信误判”：AR-Nerve-Block-3D 开源全链路 3D 超声神经阻滞与多普勒硬约束系统》

### 正文结构

**1. 为什么做这件事？（临床真实痛点）**
在超声引导区域神经阻滞（UGRA）中，麻醉医生面临两道绕不开的坎：
- **空间割裂**：传统 2D 超声只是薄薄一张灰阶切面，术者要在脑中把 2D 切面、3D 神经血管走行和手里的穿刺针拼在一起；主刀、助手、带教站在床旁不同方位，看到的画面完全脱节。
- **纯统计 AI 的长尾盲区（OOD）**：常规解剖下分割模型很准，但一旦遇到罕见变异——比如**变异小动脉直接穿行神经干**、或**神经根异位漂浮**——纯统计模型往往会被训练先验“带偏”，不仅漏检血管，还会输出极高的虚假置信度。

**2. AR-Nerve-Block-3D 的核心设计：物理硬约束 + 拓扑防呆**
我们没有把项目做成“又一个超声分割 + 3D 展示”，而是从临床安全底线出发，设计了三层护城河：
- **彩色多普勒物理强约束（Hard Veto）**：结合探头运动门控过滤闪烁伪影，在 3D 体素空间累积多普勒血流置信度。只要物理多普勒确认存在血流，拥有最高否决权，**强制覆写为 `VESSEL_NO_GO`**，绝不允许统计 AI 压制真实血流信号。
- **解剖先验图（APG）+ 拓扑 OOD 状态机**：实时监测“物理-AI 跨模态冲突”、“血管穿行神经包络”、“相对动脉马氏距离异常”与“预测熵骤升”。一旦检出穿行变异，立即进入 **`OOD_LOCKOUT`** 红灯防呆状态：锁定推荐进针路径、高亮品红冲突区，并强制置顶原始 2D B-mode + 多普勒切面交由医生复核。
- **WebGL / WebXR 6DoF 多视角同步与毫米级预警**：端-边解耦架构（稳态边缘推理延迟 `< 4 ms`），支持皮肤 Cutaway 深度视窗、3D 实时斜切面叠加、多医生视角一键同步，以及基于 3D SDF 的针尖前瞻 8 mm 防误扎声光预警（`< 1.5 mm` 触发红灯报警）。

**3. 零硬件门槛，2 分钟在浏览器里跑通**
为了方便医学影像、CV、WebXR 开发者和临床医生一起共建，我们内置了零硬件解剖变异仿真器（覆盖肌间沟臂丛与股神经 NAVEL），同时开源了 N-wire 探头空间标定、Pivot 针尖标定、互相关时间同步与 USB 采集卡/AprilTag 适配器全链路代码。

**4. 诚邀共建**
项目采用 **Apache-2.0** 协议开源（明确仅限科研与体模仿真验证），欢迎提交更多阻滞部位的解剖先验 YAML、轻量化分割权重、3D 打印标定件与体模实测数据！

---

## 三、 60 秒实操演示录屏脚本（B站 / 抖音 / GitHub Demo GIF）

| 时间 | 画面操作 | 旁白/字幕要点 |
| :---: | :--- | :--- |
| **0–12 s** | 打开 `http://localhost:5173/`，展示「肌间沟 · 常规解剖」3D 视口与右侧 2D 超声图 | “传统 2D 超声全靠脑补立体结构。这是开源的 AR-Nerve-Block-3D：实时把 2D 超声切面与 3D 神经血管、穿刺针统一在同一空间坐标系。” |
| **12–28 s** | 点击 **「肌间沟 · 血管穿行神经干」**，推针至 `24 mm` | “遇到罕见变异——小动脉直接穿行 C6 神经干！系统通过彩色多普勒 Hard Veto 捕获物理-AI 冲突，立刻触发红灯 `OOD_LOCKOUT` 并给出 1.6 mm 防误扎预警。” |
| **28–42 s** | **取消勾选**「多普勒 Hard Veto」对比，再重新勾选 | “关掉物理硬约束看看纯统计 AI：它直接漏掉了这根穿行血管，还提示 `SAFE`！重新开启护航，高危禁区立刻无所遁形。” |
| **42–52 s** | 切换 **「股神经 NAVEL · 旋股动脉穿支」** + 底部切换「对侧助手视角 / 正交俯视」 | “支持按部位动态加载解剖先验，也支持多副 AR 眼镜不同站位 6DoF 视角实时同步。” |
| **52–60 s** | 展示 GitHub 仓库结构与 Apache-2.0 标识 | “从底层标定、防呆引擎到 WebXR 前端全链路开源，欢迎算法、XR 开发者和麻醉医生一起共建！” |
