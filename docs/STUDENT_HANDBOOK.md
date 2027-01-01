# AR-Nerve-Block-3D 学生实战配套讲义

> **贝能达医养康研究院** · 开源医学 XR + AI 教学系列  
> 配套视频：B站 `BV1cu2BzyEFB`（贝能达医养康研究院｜AR-Nerve-Block-3D：手把手搭建AR 3D神经阻滞导航与防呆系统）  
> **安全声明**：本讲义及配套代码仅用于科研、教学与体模（Phantom）仿真验证，非获批临床医疗器械，严禁直接用于人体临床穿刺决策。

---

## 一、 核心模块、论文、数据集与落地算法对照表

| 模块 | 解决什么痛点 | 核心参考论文 / 开源工具 | 推荐开源数据集 | 工程落地算法 |
| :--- | :--- | :--- | :--- | :--- |
| **总体架构与流传输** | AR 眼镜算力有限，端-边必须解耦 | **PLUS Toolkit**（Lasso et al., *IEEE TBME*, 2014, DOI: `10.1109/TBME.2014.2322864`） | 内置 `edge/adapters/simulator.py` | FastAPI + WebSocket 双轨流（高频状态 `<1 KB` + 低频增量网格），延迟 `50–80 ms` |
| **模块一：2D-to-3D 重建** | 徒手扫查缺乏 3D 空间结构 | **Prévost et al., *MedIA*, 2018**；**DCL-Net**（Guo et al., *MICCAI*, 2020）；**PlaneInVol** | **TUS-REC 2024**（*MICCAI 2024*，100 人 / 2,400 序列 / 120 万光学真值帧） | 光学/EM 或 AprilTag+IMU 位姿 + 增量体素网格（DW/PNN）+ Marching Cubes + 实时 2D 切面校验 |
| **模块二：神经血管分割** | 散斑噪声强、边界模糊、管状易断裂 | **nnU-Net**（Isensee et al., *Nature Methods*, 2021）；**clDice**（Shit et al., *CVPR*, 2021） | **Kaggle Ultrasound Nerve Segmentation**（BP, `580×420 .tif`）；**BPUS** | nnU-Net 教师模型 + clDice 拓扑损失 → 蒸馏轻量 Attention U-Net → ONNX/TensorRT（同时输出预测熵） |
| **模块三：物理防呆与 OOD** | 纯统计 AI 在罕见变异下高置信度漏检 | **clDice 骨架约束** + 熵不确定性 + **Conformal Prediction（保形预测）** | 自建带“血管穿行神经干”变异体模 + `simulator.py` 三场景 | 运动门控（`‖v‖ > 30 mm/s` 拦伪影）+ 3D Log-Odds Hard Veto + APG 四类触发器 + 三级降级状态机 |
| **模块四：6DoF 标定同步** | 空间错位 > 2 mm 或多视角不一致 | **PLUS Toolkit / fCal** 标准标定流程 | 3D 打印 N-Wire 水槽自采 | N-Wire 闭式空间标定（`0.6 mm`）+ Pivot 针尖标定（`0.6 mm`）+ 互相关时间同步 SLERP 插值（`0.2 mm`）→ **综合 TRE ≈ 1.4 mm** |
| **模块五：穿刺针追踪预警** | 陡峭/平面外进针丢帧、误扎血管 | 双模态融合 + 卡尔曼弯曲补偿 | 自制琼脂/硅胶搏动管体模 | 外部 6DoF 先验 + 超声图像残差校正 + 3D SDF `O(1)` 查询（`d_curr` & 前瞻 `8 mm` `d_pred`）+ `1.5 mm` 声光预警 |

---

## 二、 4 周手把手作业打卡清单

### Week 1 · M0 零硬件跑通全链路
- [ ] 拉取仓库并启动 `edge`（`uvicorn server:app --port 8765`）与 `webxr`（`npm run dev`）
- [ ] 在浏览器 `http://localhost:5173` 中切换三大场景：`normal` / `vessel_piercing` / `ectopic_nerve`
- [ ] **实验记录**：在 `vessel_piercing` 场景下，进针至 `24 mm`，截图对比 **Hard Veto 开 vs 关** 的状态机与 `d_curr` / `d_pred` 差异
- [ ] 运行 `cd edge && python3 -m unittest discover -s tests -v`，确保 **10/10 测试通过**

### Week 2 · 复现神经分割与不确定性输出
- [ ] 下载 **Kaggle Ultrasound Nerve Segmentation** 数据集，按 **受试者 ID（Subject ID）** 划分训练/验证集（严禁按帧随机划分导致数据泄漏）
- [ ] 跑通 **nnU-Net** 基线，对比加入 **clDice** 损失前后的连通性指标
- [ ] 实现预测熵 $H = -\sum p_c \log p_c$ 输出，记录在模糊/伪影帧上的不确定性变化

### Week 3 · M1 低成本体模与三大标定
- [ ] 使用明胶/琼脂 + 硅胶管（接水泵模拟搏动水流）制作含“血管穿行神经干”的变异体模
- [ ] 运行 `edge/calibration/` 下的 N-Wire 空间标定、Pivot 针尖标定与时间同步脚本，将实测 **TRE 控制在 `< 2.0 mm`**

### Week 4 · WebXR 多视角与开源贡献（PR）
- [ ] 参考 `configs/priors/interscalene_brachial_plexus.yaml`，为新部位（锁骨上/股神经/收肌管）补充或调优先验参数
- [ ] 在支持 WebXR 的头显浏览器中测试床旁 `WorldAnchor` 共享视角
- [ ] 提交至少 1 个符合 `CONTRIBUTING.md` 规范的 Pull Request 或体模复现报告

---

## 三、 常见踩坑 FAQ

1. **为什么不用纯视频流做无传感器 3D 重建？**  
   长距离徒手扫查存在累积漂移，**目前不宜单独用于毫米级穿刺导航**；推荐用光学/EM 或 AprilTag+IMU 做主位姿，AI 帧间估计仅用于短时补帧。
2. **为什么红灯危险阈值设 `1.5 mm` 而不是 `0.5 mm`？**  
   误差预算表合成的综合配准误差为 `TRE ≈ 1.4 mm`，只有设置 `≥ 1.5 mm` 的缓冲带才能吸收标定、时间同步与软组织形变误差。
3. **为什么多普勒不能直接逐帧覆写血管？**  
   探头快速晃动会产生大片 **闪烁伪影（Flash Artifact）**，必须经过 **速度门控 + 跨帧 Log-Odds 累积** 后才能触发 Hard Veto。
