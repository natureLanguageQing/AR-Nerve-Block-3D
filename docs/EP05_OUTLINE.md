# EP05（水彩版）：从零训练 nnU-Net + clDice 并导出 ONNX + 预测熵

> **贝能达医养康研究院** · `AR-Nerve-Block-3D` 教学系列第 5 期（水彩版）  
> **配套文档**：[STUDENT_HANDBOOK.md](STUDENT_HANDBOOK.md)（Week 2）· [TASKS_DATASETS_SOTA.md](TASKS_DATASETS_SOTA.md)（T1 / T3）· [edge/safety/engine.py](../edge/safety/engine.py)  
> **开源仓库**：`https://github.com/natureLanguageQing/AR-Nerve-Block-3D`  
> **安全声明**：本期代码与算法仅用于科研教学与体模（Phantom）仿真验证，非获批临床医疗器械，**严禁直接用于人体临床穿刺决策**。

---

## 一、 本期定位与“水彩版”视觉设计

- **建议成片时长**：`8–9 分钟`（1080p 16:9 横屏主片 + 3:4 竖屏知识点切片）
- **目标受众**：医学影像/CV 初学者、准备认领仓库 `ROADMAP.md` Issue #1 的开源贡献者、麻醉科教研组学生
- **“水彩版”美术与动效规范**：
  - **底图材质**：米白冷压水彩纸纹理（`#F7F3EA`）+ 柔和墨线手绘边框，缓解密集数学公式与代码带来的视觉疲劳；
  - **统一语义色盘（与 3D 导航引擎对齐）**：
    - 神经干 & 解剖先验：**暖金赭 / 琥珀色**（`#E6A23C`）
    - 动脉 & 多普勒 Hard Veto：**朱砂红**（`#E04F3E`）
    - 静脉血流：**钴蓝**（`#3A7BD5`）
    - 拓扑骨架（clDice Skeleton）：**深墨绿实线**（`#1F6E5C`）
    - 预测熵不确定性热力晕染：**紫红–琥珀渐变水彩晕染**（低熵清透 / 高熵浓墨警示）
  - **板书动画**：公式推导采用手写墨迹逐笔显现 + 水彩块高亮对比。

---

## 二、 本期解决的三个核心问题

1. **防泄漏红线**：为什么 Kaggle 臂丛超声数据集绝不能用 `train_test_split` 随机切帧？（必须按 `Subject ID` 分组划分）
2. **拓扑不断裂**：为什么纯 Dice 训练容易把细小神经或变异血管“分断”，而加入 **clDice**（Shit et al., *CVPR*, 2021）能保住管状中心线连通性？
3. **让模型“知道自己不知道”**：如何同步输出像素级 **预测熵** $H = -\sum_c p_c \log p_c$，并打包为轻量 **ONNX** 模型对接 `edge/safety/engine.py` 中的 `AI_LOW_CONFIDENCE`（阈值 `0.42`）？

---

## 三、 分镜脚本大纲（Storyboard & Narration）

| 时段 | 章节与水彩画面设计 | 屏幕核心公式 / 代码要素 | 口播与教学要点 |
| :--- | :--- | :--- | :--- |
| **00:00 – 00:50** | **Scene 01 · 开场引入：从仿真掩码到真实 AI 分割**<br>水彩转场回顾 EP02–EP04（Hard Veto / 标定 / Cutaway），镜头聚焦 M0 仿真器 `ai_nerve_prob` 占位框，墨线展开“Week 2 真实分割链路”路线图。 | `ROADMAP.md` Issue #1<br>目标推理预算：`< 10 ms` | “前四期我们跑通了多普勒硬约束、三大标定和 WebXR 视窗。今天进入最关键的 AI 底座升级：从零训练 `nnU-Net + clDice`，把真实分割和预测熵塞进 ONNX，接入安全引擎！” |
| **00:50 – 02:10** | **Scene 02 · 数据集与防泄漏铁律（Kaggle Nerve US）**<br>水彩胶片动画：同一个受试者的连续超声视频帧排成一列，对比“随机切帧（相邻帧同时进训练和验证）”vs“按 Subject ID 整组切分”。 | `GroupKFold(n_splits=5)`<br>图像尺寸：`580×420 .tif`<br>目录：`DatasetXXX_BrachialPlexus` | 强调超声视频帧间高度相似，随机切帧会导致验证集 Dice 虚高、一上新体模就崩盘；示范按 `subject` 列做 `GroupKFold` 并转为 nnU-Net 标准目录结构。 |
| **02:10 – 04:15** | **Scene 03 · nnU-Net 底座 + clDice 拓扑损失**<br>水彩分屏对比：<br>左：纯 Dice 对细小穿行支断掉 2 个像素惩罚极微；<br>右：`Soft-Skeletonize` 抽出墨绿中心线，算 `Tprec` 与 `Tsens`，断枝立刻触发高额拓扑惩罚。 | $\mathcal{L}_{\text{total}} = (1-\alpha)\mathcal{L}_{\text{Dice+CE}} + \alpha\mathcal{L}_{\text{clDice}}$<br>`clDice = 2 * Tprec * Tsens / (Tprec + Tsens)` | 引用 **nnU-Net**（Isensee et al., *Nature Methods*, 2021）自适应配置指纹，以及 **clDice**（Shit et al., *CVPR*, 2021）软骨架迭代池化原理，演示在自定义 `nnUNetTrainer` 中挂载拓扑损失。 |
| **04:15 – 06:00** | **Scene 04 · 预测熵输出与认知不确定性联动**<br>水彩热力晕染演示：<br>清晰神经干中心呈现清透浅蓝（低熵）；散斑模糊边界或异位结构出现浓重琥珀/紫红晕染（高熵）。右侧同步弹出 `edge/safety/engine.py` 状态机跳转 `CAUTION_REVIEW`。 | $H(\mathbf{x}) = -\sum_{c=1}^{C} p_c \log(p_c + \epsilon)$<br>$\tilde{H} = H / \log C \in [0, 1]$<br>`entropy_caution_threshold: 0.42` | 讲解如何从 Softmax 概率直接算归一化预测熵，对接 `engine.py` 的 `AI_LOW_CONFIDENCE` 与 v0.3 的不确定性热力图。**关键升华**：OOD 场景下纯统计模型仍可能“低熵自信犯错”，所以必须叠加 **Color Doppler Hard Veto**！ |
| **06:00 – 07:45** | **Scene 05 · 导出轻量化 ONNX 与推理校验**<br>水彩管道流程图：`PyTorch Checkpoint` →（可选教师-学生蒸馏至轻量 U-Net / SegFormer-B0）→ `torch.onnx.export` → `onnxruntime` 校验 → `AR-Nerve-Block-3D` Edge Node。 | `torch.onnx.export(..., output_names=["probs", "entropy"])`<br>`opset_version=17`<br>数值对齐：`max_abs_diff < 1e-4` | 演示导出包含概率与熵的双输出 ONNX 计算图（避免边缘端重复手写算子），用 `onnxruntime` 跑通单帧前向，记录本地待测延迟 `[TODO: 实测 ms]`，说明如何替换 `simulator.py` 的 `ai_nerve_prob`。 |
| **07:45 – 08:30** | **Scene 06 · Week 2 作业打卡与下期预告**<br>水彩手账 checklist 逐条打勾，画面切回 GitHub 仓库主页与合规提示卡片。 | `STUDENT_HANDBOOK.md` Week 2<br>下期预告：EP06 琼脂搏动体模实拍与 USB 采集卡闭环 | 布置 Week 2 实验任务（对比加/不加 `clDice` 的连通性、记录模糊帧预测熵变化），欢迎提交 PR 到 `ROADMAP.md` Issue #1；重申仅限科研教学与体模验证。 |

---

## 四、 视频配套核心代码骨架（出镜片段参考）

> 说明：以下为视频板书与教学展示用最小代码骨架；实际训练指标与延迟数据须在完成本地数据集实验后如实记录，**严禁在未实测前填写虚构分数**。

### 1. 按受试者 ID 防泄漏划分（Kaggle Nerve US）

```python
import pandas as pd
from sklearn.model_selection import GroupKFold

# metadata.csv 包含 image_path, mask_path, subject_id
df = pd.read_csv("metadata.csv")
gkf = GroupKFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["subject_id"])):
    train_subjects = set(df.iloc[train_idx]["subject_id"])
    val_subjects = set(df.iloc[val_idx]["subject_id"])
    assert train_subjects.isdisjoint(val_subjects), "Subject leakage detected!"
```

### 2. Soft-clDice 拓扑损失与归一化预测熵封装

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_skel(img: torch.Tensor, iter_: int = 5) -> torch.Tensor:
    img1 = F.max_pool2d(soft_erode(img), 3, 1, 1)
    skel = F.relu(img - img1)
    for _ in range(iter_ - 1):
        img = soft_erode(img)
        img1 = F.max_pool2d(soft_erode(img), 3, 1, 1)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def predictive_entropy(probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """probs: (B, C, H, W) -> normalized entropy in [0, 1]."""
    num_classes = probs.shape[1]
    p = torch.clamp(probs, min=eps, max=1.0)
    h = -torch.sum(p * torch.log(p), dim=1, keepdim=True)
    return h / math.log(num_classes)
```

### 3. 双输出（`probs` + `entropy`）ONNX 导出与一致性校验

```python
class SegWithEntropyWrapper(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.backbone(x)
        probs = torch.softmax(logits, dim=1)
        entropy = predictive_entropy(probs)
        return probs, entropy


# 导出 ONNX 并用 onnxruntime 验证数值一致性
dummy = torch.randn(1, 1, 256, 256)
torch.onnx.export(
    wrapper.eval(),
    dummy,
    "nerve_seg_entropy.onnx",
    input_names=["bmode"],
    output_names=["probs", "entropy"],
    dynamic_axes={"bmode": {0: "batch"}, "probs": {0: "batch"}, "entropy": {0: "batch"}},
    opset_version=17,
)
```

---

## 五、 实测记录模板（供学生与实验记录填写）

| 实验组 | 验证集划分 | Dice (%) | clDice (%) | 模糊/伪影帧平均熵 $\bar{H}$ | ONNX 单帧延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline (`nnU-Net` Dice+CE) | 5-Fold Subject Split | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `+ clDice` ($\alpha = 0.3$) | 5-Fold Subject Split | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| 轻量蒸馏学生模型（ONNX FP16） | 5-Fold Subject Split | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 六、 封面与置顶区配套要点（水彩版制作清单）

- **16:9 横屏封面**：米白水彩底图，左侧手绘臂丛神经（暖金）与穿越小动脉（朱红）拓扑骨架墨线；右侧简洁大字 `EP05｜nnU-Net + clDice + 预测熵 ONNX 实战`，左下角标注 `贝能达医养康研究院 · 水彩手绘版`。
- **3:4 竖屏封面**：突出「防泄漏 Subject Split + clDice 骨架 + 熵阈值 `0.42`」三行要点徽章，底部保留科研/体模合规提示。
- **置顶评论**：附上 Kaggle Nerve US 防泄漏提示、Shit et al. (*CVPR* 2021) & Isensee et al. (*Nature Methods* 2021) 原论文名及 `docs/STUDENT_HANDBOOK.md` Week 2 打卡链接。
