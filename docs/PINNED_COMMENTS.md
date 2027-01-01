# 三端评论区置顶文案包

## 1. B站置顶评论（BV1cu2BzyEFB）

```text
【置顶｜配套论文、数据集与 4 周复现清单】
感谢同学们观看！视频里讲到的核心资源整理如下，照着顺序就能搭出一套自己的原型：

📚 必读核心论文（按模块）：
1. 架构与标定：PLUS Toolkit (Lasso et al., IEEE TBME 2014)
2. 无追踪器 3D 重建：Prévost et al. (MedIA 2018) / DCL-Net (Guo et al., MICCAI 2020)
3. 神经血管分割：nnU-Net (Isensee et al., Nature Methods 2021) / clDice (Shit et al., CVPR 2021)
4. 拓扑防呆与拒识：clDice 骨架约束 + 预测熵不确定性 + Conformal Prediction（保形预测）

🗂️ 推荐开源数据集：
- TUS-REC 2024（MICCAI 2024，100 人 / 120 万光学追踪真值帧）
- Kaggle Ultrasound Nerve Segmentation（臂丛神经 BP 入门基准）

🛠️ 4 周手把手路线：
Week 1：跑通 M0 零硬件仿真闭环（FastAPI Edge + Three.js WebXR）
Week 2：复现 nnU-Net + clDice + 预测熵输出
Week 3：3D 打印 N-Wire 水槽 + 琼脂硅胶搏动管体模，实测 TRE < 2.0 mm
Week 4：接入 WebXR 头显并提交新阻滞部位 priors/*.yaml

⚠️ 声明：本项目仅用于科研教学与体模仿真验证，非获批临床医疗器械。
想看哪一模块的代码逐行精讲（例如 Hard Veto / N-Wire 标定 / WebXR Cutaway 遮罩）？评论区扣出来，下期安排！
```

## 2. 抖音置顶评论

```text
同学要的论文+数据集清单放这了👇
1️⃣ 重建：Prévost 2018 / DCL-Net (MICCAI 2020) + TUS-REC 2024 数据集（120万帧光学真值）
2️⃣ 分割：nnU-Net (Nature Methods 2021) + clDice (CVPR 2021) + Kaggle 臂丛神经数据集
3️⃣ 标定与流传输：PLUS Toolkit (IEEE TBME 2014)
4️⃣ 防呆核心：运动门控 + 多普勒 Hard Veto + 拓扑 OOD 锁定 + 1.5mm SDF 预警

⚠️ 仅用于科研教学与体模仿真，非临床医疗器械。想跟做复现的同学评论区打「学习路线」，下期逐行拆代码！
```

## 3. 快手置顶评论

```text
【贝能达医养康研究院｜学习清单】
核心论文：PLUS Toolkit (2014)、Prévost (2018)、DCL-Net (2020)、nnU-Net (2021)、clDice (2021)
开源数据：TUS-REC 2024（120万帧）、Kaggle 臂丛神经数据集
4周路线：零硬件仿真 → 分割与熵 → 琼脂体模标定(TRE<2mm) → WebXR眼镜同步
⚠️ 仅用于科研教学与体模仿真，非临床器械。欢迎在评论区留言你想深挖的模块！
```
