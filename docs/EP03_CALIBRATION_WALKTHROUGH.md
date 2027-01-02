# EP03：N-Wire 空间标定、Pivot 针尖标定与时间同步实战

> **贝能达医养康研究院** · `AR-Nerve-Block-3D` 教学系列第 3 期  
> 配套代码：[n_wire.py](../edge/calibration/n_wire.py) · [pivot.py](../edge/calibration/pivot.py) · [temporal.py](../edge/calibration/temporal.py)  
> 工程标准：**PLUS Toolkit**（Lasso et al., *IEEE TBME*, 2014）

---

## 本期目标

回答临床导航里最硬核的问题：**怎么把综合目标配准误差（TRE）稳定压到 `2.0 mm` 红线以内（目标 `≈ 1.4 mm`）？**  
关键就在三大标定模块：

| 标定模块 | 解决什么问题 | 核心数学方法 | 误差预算 (RMS) |
| :--- | :--- | :--- | :---: |
| **1. N-Wire 空间标定** (`n_wire.py`) | 超声 2D 像素到探头 3D 坐标系 $T_P^I$ | 相似比 `alpha = ||p2-p1|| / ||p3-p1||` + Kabsch/SVD 刚体配准 | `0.6 mm` |
| **2. Pivot 针尖标定** (`pivot.py`) | 针尖相对针尾追踪器的固定偏移 $\mathbf{t}_{\text{tip}}$ | 最小二乘 `R_k t_tip + p_k = p_divot` + MAD 鲁棒外点剔除 (`2.5σ`) | `0.6 mm` |
| **3. 时间同步标定** (`temporal.py`) | 视频采集卡比追踪器慢 `30–80 ms` | 归一化互相关求 `delay_ms` + `PoseRingBuffer` 线性/SLERP 插值 | `0.2 mm` |

---

## 1. N-Wire 空间标定（`n_wire.py`）

- 3D 打印水槽嵌入 N 形尼龙线（两条平行线 `A→B`、`C→D`，中间一条斜线 `B→C`）。
- 任意 2D 超声切面穿过三根线产生共线交点 `(p1, p2, p3)`，用像素距离比值直接算出斜线交点在体模坐标系下的精确 3D 坐标：
  ```python
  alpha = np.clip(d12 / d13, 0.0, 1.0)
  p_3d = (1.0 - alpha) * diag_start_3d + alpha * diag_end_3d
  ```
- 采集 ≥ 6 帧后，将体模点通过 `inv(T_phantom^probe)` 变换到探头系，再调用 `solve_kabsch_rigid()`（SVD + 防镜像翻转 `det(R) < 0` 修正）闭式求解 $T_P^I$。

## 2. Pivot 针尖标定（`pivot.py`）

- 将针尖顶住无菌标定凹坑旋转采集 ≥ 10 帧（建议 ≥ 20 帧开启外点剔除），对每一帧满足：
  ```text
  R_k @ t_tip + p_k = p_divot
  ```
- 拼接 `3M × 6` 线性方程组用 `np.linalg.lstsq` 求解，并利用 **MAD（中位数绝对偏差）** 剔除 `> med + 2.5 * 1.4826 * mad` 的手抖外点后二次精拟合。

## 3. 时间同步与 SLERP 位姿缓冲（`temporal.py`）

- 探头在水槽底面上下往复运动 ≥ `500 ms`，将追踪器 Z 轴位移与图像槽底回声线 Y 坐标重采样到 `2 ms` 均匀时间网格，零均值单位方差归一化后做 **归一化互相关**，峰值即采集延迟 `delay_ms`。
- 运行时 `PoseRingBuffer`（默认保留 `256` 帧）收到超声时间戳 `t_img` 时，查询 `t_img - delay_ms`，位置做线性插值、姿态四元数做 `_quat_slerp()`（含半球符号对齐 `dot < 0` 与小角度退化保护）。

---

## 课后验证命令

```bash
cd edge
python3 -m unittest tests/test_pipeline.py -v
```
