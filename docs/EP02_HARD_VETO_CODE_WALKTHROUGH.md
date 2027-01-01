# EP02：Hard Veto 与拓扑 OOD 源码逐行精讲

> **贝能达医养康研究院** · `AR-Nerve-Block-3D` 教学系列第 2 期（配套代码：[edge/safety/engine.py](../edge/safety/engine.py)）  
> **安全声明**：仅用于科研教学与体模（Phantom）仿真验证，非获批临床医疗器械。

---

## 本期目标

带学生逐行读懂 `NerveBlockSafetyEngine`（共 403 行）的 **5 个核心安全机制**，搞清楚为什么把 `hard_veto_enabled` 从 `True` 改成 `False`，系统行为会从 `OOD_LOCKOUT` 退化成危险的误报 `SAFE`。

---

## 1. 状态初始化与 3D 局部体素网格（`L34–L67`）

- 体素网格覆盖 `70 × 40 × 70 mm`（`roi_min = [-35, -40, -35]`），分辨率 `1.0 mm`（M0 实时演示平衡速度与显存）。
- 同时维护 5 张体素状态表：
  - `doppler_log_odds`（初始 `-1.5`，代表弱先验“无血流”）
  - `doppler_hits`（有效多普勒命中次数，防单帧闪烁）
  - `ai_nerve_acc`（B-mode AI 神经置信度最大值累积）
  - `confirmed_vessel_mask`（经 Hard Veto 裁决的物理血管禁区）
  - `conflict_mask`（物理血流 **且** AI 判为神经的冲突体素）

> **工程优化亮点**：`L178–L192` 仅对当前切片触及的体素 `ix, iy, iz` 做增量更新（复杂度 `O(slice)`），而不是每帧遍历整个 3D 体素网格 `O(volume)`。

---

## 2. 第一道防线：运动门控 + 3D 时序 Log-Odds（`L157–L177` & `L360–L368`）

```python
speed_mm_s = abs(self.probe_z_mm - self.prev_probe_z_mm) / dt
flash = t0 < self.flash_artifact_until
motion_gated = speed_mm_s > 30.0 or flash
```

- 当探头移动速度 `> 30 mm/s` 或检测到晃动闪烁伪影（`flash`）时，直接跳过多普勒更新，避免运动伪影污染 3D 血管禁区。
- 仅在稳定帧中按 Log-Odds 累积（命中 `+1.35`，未命中 `-0.35`，截断在 `[-3.0, 5.0]`）。
- 只有当后验概率 `P >= 0.75`（`veto_logit = log(0.75 / 0.25) ≈ 1.0986`）**且** `doppler_hits >= 3` 时，体素才被确认为 **物理血管 `VESSEL_NO_GO`**。

---

## 3. 第二道防线：Hard Veto 与四类 OOD 触发器（`L283–L350`）

1. **`CONFLICT_VESSEL_IN_NERVE`**（跨模态物理冲突）：`conflict_voxels >= conflict_volume_mm3`（默认 `1.5`）。
2. **`TOPO_VESSEL_PIERCING`**（拓扑穿行）：在 `set_scenario()`（`L85–L98`）中检测血管中心线到神经干的最短距离是否 `< n.radius_mm + v.radius_mm * 0.6`。
3. **`TOPO_ECTOPIC_NERVE`**（空间异位漂浮）：计算神经质心相对动脉质心偏移向量的马氏距离平方：
   ```python
   maha_sq = float(np.sum(((rel - mean_rel) / std_rel) ** 2))
   ```
   超过 3D 卡方分布 `p=0.01` 阈值 `11.34` 时立即触发。
4. **`AI_LOW_CONFIDENCE`**（认知不确定性骤升）：当 `ai_entropy > 0.42` 时提示模型置信度下降。

### 三级安全降级状态机（`L330–L341`）

- **`OOD_LOCKOUT`**（红灯锁定）：命中 `CONFLICT_VESSEL_IN_NERVE` 或 `TOPO_VESSEL_PIERCING` → 前端自动隐藏推荐路径、脉冲告警并置顶原始 2D 多普勒切面。
- **`CAUTION_REVIEW`**（黄灯复核）：命中 `TOPO_ECTOPIC_NERVE` 或 `AI_LOW_CONFIDENCE` → 神经网格降级为线框材质，提醒医生结合 2D 切面复核。
- **`NORMAL`**（常规导航）：全部约束满足，正常显示 3D 导航与 SDF 距离。

---

## 4. 第三道防线：针尖 3D SDF 当前与前瞻预警（`L219–L281`）

- `active_vessels` 的关键开关（`L234–L238`）：
  ```python
  active_vessels = [
      p for p in self.simulator.primitives
      if p.kind in ("artery", "vein", "aberrant_artery", "pleura")
      and (self.hard_veto_enabled or p.ai_visible)
  ]
  ```
  - 当 `hard_veto_enabled = False`（纯统计 AI 对比模式）时，`ai_visible = False` 的罕见变异穿行血管会被直接忽略，从而精确复现 **“误报 SAFE（14.7 mm）”** 的致命隐患。
  - 当 `hard_veto_enabled = True` 时，同时计算当前距离 `d_curr` 与沿进针方向前瞻 `8 mm`（16 个采样点）的最小预测距离 `d_pred`：
    - `d_curr < 1.5 mm` 或 `d_pred < 0.6 mm` → **`DANGER`**
    - `d_curr < 3.0 mm` 或 `d_pred < 1.5 mm` → **`WARN`**
    - 否则 → **`SAFE`**

---

## 5. 课后动手实验（10 分钟验证）

```bash
cd edge
python3 -m unittest tests/test_safety_engine.py -v
```

试着修改 `configs/priors/interscalene_brachial_plexus.yaml` 中的 `doppler_veto_prob` 或 `mahalanobis_sq_threshold`，观察 5 项安全单元测试的断言变化！
