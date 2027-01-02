# AR-Nerve-Block-3D 期末实训验收表与评分 Rubric

> **贝能达医养康研究院** · 《AR 3D 神经阻滞导航与拓扑异常防呆系统》课程考核标准  
> **适用范围**：医学影像 AI / 生物医学工程 / XR 交互方向高校实训与开源共建营结业验收  
> **在线仿真平台**：[https://natureLanguageQing.github.io/AR-Nerve-Block-3D/](https://natureLanguageQing.github.io/AR-Nerve-Block-3D/)  
> **安全与合规红线**：本实训所有数据、体模与代码仅用于科研教学与体模（Phantom）仿真验证，非获批临床医疗器械，严禁直接用于人体临床穿刺决策。

---

## 一、 总评权重与及格硬门槛（100 分制）

| 考核模块 | 权重 | 对应课程周次 | 关键验收凭证 | 核心一票否决/红线项 |
| :--- | :---: | :---: | :--- | :--- |
| **1. M0 仿真实验与安全防呆验证** | **20%** | Week 1 | `make test` 全绿 + Hard Veto 对照报告 | 未跑通闭环或混淆 Hard Veto 开关后果 |
| **2. nnU-Net + clDice 分割与熵** | **25%** | Week 2 | 训练/验证曲线 + clDice 对比 + 熵热图 | **按帧随机划分导致受试者数据泄漏（直接 0 分）** |
| **3. 体模制作与 TRE < 2.0 mm 标定** | **30%** | Week 3 | 搏动变异体模实扫 + 三大标定输出日志 | **综合配准误差 `TRE >= 2.0 mm` 不予通过** |
| **4. WebXR 演示与结课答辩** | **25%** | Week 4 | 现场/录屏 6DoF 演示 + 源码答辩 + PR/报告 | 缺失“非临床医疗器械”声明或答辩无法定位核心源码 |

- **优秀（90–100 分）**：四项全部达到“卓越”档，能独立扩展至少 1 个 `configs/priors/*.yaml` 新阻滞部位并提交高质量 PR 或体模基准数据包。
- **良好（75–89 分）**：四项稳定达标，`TRE < 2.0 mm`，清晰解释 Hard Veto、clDice 与时间同步原理。
- **及格（60–74 分）**：完成全部基本实验并满足硬门槛，部分定量指标接近边界。
- **不及格（< 60 分或触发红线）**：存在数据泄漏、`TRE >= 2.0 mm`、或核心自动化测试失败。

---

## 二、 分模块详细验收表与评分 Rubric

### 模块一：M0 零硬件仿真实验与安全防呆验证（20 分）

**验收目标**：独立完成端-边解耦环境搭建（或纯浏览器引擎对比），验证彩色多普勒 Hard Veto、运动门控、拓扑 OOD 状态机与 3D SDF 毫米级预警的因果逻辑。

| 评分维度 | 分值 | 卓越（85–100% 分值） | 达标（65–84% 分值） | 待改进（< 65% 分值） |
| :--- | :---: | :--- | :--- | :--- |
| **1.1 端-边链路与自动化测试** | **6** | 成功执行 `make demo` 启动 `edge` (8765) 与 `webxr` (5173)，`cd edge && python3 -m unittest discover -s tests -v` **11/11 全部通过**，并完成 `cd webxr && npm run build` 无报错。 | 能跑通本地 `make demo` 或在线页面，核心单元测试通过。 | 无法启动服务或单元测试报错未修复。 |
| **1.2 Hard Veto 开/关对照实验** | **8** | 在 `vessel_piercing`（进针 `24 mm`，角度 `36°`）和 `femoral_vessel_piercing` 场景下，完整记录 **Hard Veto 开 vs 关** 的遥测对比：`OOD_LOCKOUT` + `DANGER` (`d_pred < 0`) vs 纯统计 AI 误报 `NORMAL` + `SAFE`，附带截图与原因分析。 | 完成 `vessel_piercing` 单场景开/关对比截图，能说出 `ai_visible` 被忽略的原因。 | 仅口头描述，无实验数据对比或无法说明为何纯统计 AI 漏检。 |
| **1.3 运动门控与多场景验证** | **6** | 实测触发 **闪烁伪影（Flash Artifact）** 按钮或高速拖曳探头（`‖v‖ > 30 mm/s`），验证 `motion_gated = true` 拦截伪影且不误报 `OOD_LOCKOUT`；验证 `ectopic_nerve`（`D_M^2 > 11.34` → `CAUTION_REVIEW`）与 `supraclavicular_pleura`（胸膜防气胸预警）。 | 验证 `ectopic_nerve` 与 `flash_artifact` 其中至少 2 项状态转换。 | 仅停留在默认 `normal` 场景，未验证边界异常触发器。 |

> **现场核验命令**：
> ```bash
> cd edge && python3 -m unittest discover -s tests -v
> cd ../webxr && npm run build
> ```

---

### 模块二：nnU-Net + clDice 神经血管分割与不确定性熵（25 分）

**验收目标**：在公开超声神经数据集（如 **Kaggle Ultrasound Nerve Segmentation** `580×420` / **BPUS**）上，构建具备拓扑连通性保持与认知不确定性输出的分割基线。

| 评分维度 | 分值 | 卓越（85–100% 分值） | 达标（65–84% 分值） | 待改进（< 65% 分值） |
| :--- | :---: | :--- | :--- | :--- |
| **2.1 数据划分规范性（红线项）** | **5** | 严格按 **受试者 ID（Subject ID）** 划分 Train / Val / Test（`subject_id` 零重叠），脚本显式断言无跨集泄漏，处理空白负样本策略清晰。 | 按 Subject ID 划分无泄漏，有基本预处理说明。 | **按图像帧随机划分（Shuffle Split）** → **本模块直接判 0 分**。 |
| **2.2 nnU-Net 基线与 clDice 拓扑提升** | **10** | 完整跑通 **nnU-Net（或轻量 U-Net 教师-学生）** 基线，并与引入 **clDice Loss（CVPR 2021）** 后的模型做定量消融对比：报告 `Dice`、`clDice`、连通分量误差（Betti-0 断裂率）及边缘推理延迟。 | 跑通基准模型与 clDice 对比实验，给出 `Dice` 与 `clDice` 指标表。 | 仅有单一模型或缺失 clDice 连通性对比实验。 |
| **2.3 预测熵 / EDL 不确定性输出** | **10** | 实现逐像素预测熵 $H = -\sum_c p_c \log p_c$（或 Evidential Deep Learning 认知不确定性头），定量验证在模糊散斑/伪影/OOD 帧上 $H > 0.42$（对应 `entropy_caution_threshold`）触发 `AI_LOW_CONFIDENCE` 并与 `CAUTION_REVIEW` 联动。 | 正确计算预测熵热图，并对比清晰帧与模糊帧的均值熵差异。 | 未输出不确定性度量，或无法解释熵与 `OOD` 状态机的关系。 |

---

### 模块三：体模制作与 TRE < 2.0 mm 标定实操（30 分）

**验收目标**：搭建低成本琼脂/硅胶搏动变异体模，在 3D 打印 N-Wire 水槽与标定凹坑上完成时间同步、探头空间标定与针尖 Pivot 标定，确保综合目标配准误差 **`TRE < 2.0 mm`**。

| 评分维度 | 分值 | 卓越（85–100% 分值） | 达标（65–84% 分值） | 待改进（< 65% 分值） |
| :--- | :---: | :--- | :--- | :--- |
| **3.1 搏动变异体模制作质量** | **6** | 按 [PHANTOM_AND_CALIBRATION_GUIDE.md](PHANTOM_AND_CALIBRATION_GUIDE.md) 制作琼脂散斑基质 + 硅胶主干血管 + `2.5 mm` 细管斜穿神经模拟束，接入蠕动泵脉冲水流（~70 次/分）与淀粉混悬液，在超声下同时清晰呈现 B-mode 边界与彩色多普勒穿行血流。 | 成功制作含神经与搏动血管的琼脂体模，B-mode 与多普勒信号可辨识。 | 气泡过多遮挡声窗、无搏动水流信号或未能复现穿行/相邻关系。 |
| **3.2 时间同步标定（`temporal.py`）** | **6** | 采集 ≥ `500 ms` 上下往复水槽回声与追踪器 Z 轴轨迹，调用 `solve_temporal_offset_ms()` 求得采集延迟 $\Delta t_{\text{sync}}$（互相关峰值 `peak_corr > 0.90`），误差预算 `<= 0.3 mm`，并验证 `PoseRingBuffer` SLERP 插值稳定性。 | 完成时间同步标定，`peak_corr > 0.85`，能说明为何延迟 `30–80 ms` 会引发高速拖影。 | 未做时间同步或相关性过低导致空间对齐错位。 |
| **3.3 N-Wire 探头空间标定（`n_wire.py`）** | **8** | 使用 `hardware/n_wire_calibration_tank.scad` 水槽扫查 ≥ 15 帧有效 N 形共线亮点 `(p1, p2, p3)`，调用 `solve_nwire_spatial_calibration()` 闭式求解 $T_P^I$，实测 **`rms_tre_mm <= 0.8 mm`**（预算 `0.6 mm`）。 | 采集 ≥ 6 帧完成 Kabsch SVD 求解，`rms_tre_mm < 1.2 mm`。 | `rms_tre_mm >= 1.2 mm` 或出现镜像翻转未校验 `det(R)`。 |
| **3.4 Pivot 针尖标定（`pivot.py`）** | **5** | 采集 ≥ 30 帧旋转位姿，调用 `solve_pivot_calibration()`（含 MAD `2.5σ` 外点剔除）求解 $\mathbf{t}_{\text{tip}}$，实测 **`rms_error_mm <= 0.6 mm`**，并评估深穿刺时的弯曲补偿思路（EKF）。 | 采集 ≥ 10 帧完成最小二乘标定，`rms_error_mm < 1.0 mm`。 | `rms_error_mm >= 1.0 mm` 或帧数不足/手抖外点未剔除。 |
| **3.5 综合 TRE 验证与安全裕度（红线项）** | **5** | 合成误差预算 $TRE = \sqrt{\sigma_{\text{tracker}}^2 + \sigma_{\text{nwire}}^2 + \sigma_{\text{sync}}^2 + \sigma_{\text{pivot}}^2 + \sigma_{\text{tissue}}^2}$ 并通过独立验证点实测 **`TRE < 2.0 mm`**（目标 `≈ 1.4 mm`），结合实际 TRE 论证为何红灯危险阈值设 `1.5 mm`。 | 提供完整误差预算分解表，综合实测 `TRE < 2.0 mm`。 | **实测 `TRE >= 2.0 mm` 或缺失验证点实测数据 → 本模块不予通过**。 |

---

### 模块四：WebXR 6DoF 演示与结课答辩（25 分）

**验收目标**：完成多视角 6DoF AR/WebGL 交互演示，阐明前端可视化安全机制与后端解耦架构，并形成可复用的开源资产。

| 评分维度 | 分值 | 卓越（85–100% 分值） | 达标（65–84% 分值） | 待改进（< 65% 分值） |
| :--- | :---: | :--- | :--- | :--- |
| **4.1 6DoF 交互与 Cutaway 深度渲染** | **8** | 流畅演示皮肤 Cutaway 深度视窗（`THREE.Shape` 挖空参照）、实时 2D 斜切面同步、增量多普勒/冲突体素点云、双医生分屏 6DoF 视角（`splitScreenSync`）或真实头显 WebXR 透视对齐。 | 能在桌面浏览器/头显流畅演示 3D 渲染、视角切换与 2D 切面投影。 | 视角错位、卡顿严重或未实现任何深度参考与切面同步。 |
| **4.2 Fail-Safe 视觉联动与 EKF 展示** | **7** | 演示触发 `OOD_LOCKOUT` 时前瞻推荐射线 `lookaheadLine` 自动隐藏、红/橙/绿 `needleTip` 变色、最近血管垂距虚线 `dropLine` 实时刷新，以及 EKF 针尖弯曲幽灵球（`rigidGhostTip`）与不确定性锥体（`uncertaintyCone`）。 | 演示针尖距离预警（`< 1.5 mm` `DANGER`）与 `OOD_LOCKOUT` 界面联动。 | 安全状态切换时前端无视觉降级或误导性显示推荐路径。 |
| **4.3 源码答辩与工程规范** | **10** | 10 分钟内清晰串讲端-边数据流，准确回答评委针对 `edge/safety/engine.py`、`edge/calibration/` 与 `webxr/src/main.ts` 的随机提问；提交 1 份完整结题报告及至少 1 个新解剖先验 YAML（参考 `configs/priors/adductor_canal.yaml`）或代码/体模 PR，且所有材料显著标注**非临床医疗器械声明**。 | 流畅完成演示并回答基础原理问题，提交完整结题材料与安全声明。 | 无法定位关键代码逻辑，或违反开源/临床安全声明规范。 |

---

## 三、 结课提交材料清单（GitHub / 课程平台）

1. **实验报告（Markdown / PDF）**：包含 M0 对照截图、nnU-Net + clDice 消融指标表、预测熵可视化、体模照片与 TRE 误差分解表。
2. **代码与配置资产**：
   - 运行通过的 `unittest` 截图或 CI 日志；
   - （加分项）新增 `configs/priors/<region>.yaml` 解剖先验配置文件或开源 PR 链接。
3. **3 分钟演示视频（1080p MP4）**：依次展示 `常规正常场景 → 血管穿行 OOD 拦截 → 关闭 Hard Veto 对比 → 体模实扫/真数据回放 → 多视角 6DoF / WebXR 演示`。

---

## 四、 导师/助教现场验收签字表（模板）

| 项目 | 记录值 / 状态 | 核验人签字 |
| :--- | :--- | :---: |
| `make test` 单元测试结果 | `___ / 11` 通过 | |
| 分割消融：`Dice` / `clDice`（无数据泄漏） | `Dice = ___` / `clDice = ___` | |
| N-Wire 标定 `rms_tre_mm`（要求 `< 0.8 mm`） | `___ mm` | |
| Pivot 标定 `rms_error_mm`（要求 `< 0.6 mm`） | `___ mm` | |
| 时间同步 `delay_ms` / `peak_corr` | `___ ms` / `___` | |
| **综合实测 TRE（硬门槛 `< 2.0 mm`）** | **`___ mm`**（☐ 通过 / ☐ 不通过） | |
| WebXR / 6DoF 答辩与合规声明核查 | ☐ 已标注非临床声明 · 得分：`___ / 25` | |
| **最终总评成绩** | **`___ / 100`** | |
