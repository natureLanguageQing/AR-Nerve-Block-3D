# EP04（水彩版）：WebXR 6DoF 多视角同步与 Cutaway 深度视窗

> **贝能达医养康研究院** · `AR-Nerve-Block-3D` 教学系列第 4 期  
> 配套代码：[webxr/src/main.ts](../webxr/src/main.ts)

---

## 本期目标

拆解 WebGL / WebXR 前端如何在浏览器和 AR 眼镜里把毫米级世界坐标变成 **无错位、不飘浮、关键时刻能保命** 的 3D 手术视窗：

1. **WebXR 会话与物理尺度映射（`L22–L64`）**：`ARButton.createButton` 启用透视 AR；进入 XR 会话时清空背景色并将毫米系缩放 `0.0025` 映射为真实空间米制。
2. **皮肤 Cutaway 深度视窗（`L66–L104`）**：用 `THREE.Shape` 挖开中央矩形 `hole`，构建“皮下窗口”遮挡参照，缓解光学透视 AR 的浮空深度错觉。
3. **增量多普勒体素点云 & 实时 2D 纹理（`L125–L180`）**：红（确认血管）/ 品红（Hard Veto 冲突）顶点着色点云 + `THREE.CanvasTexture` 实时映射 2D 超声斜切面。
4. **Fail-Safe 视觉联动（`L362–L400`）**：`OOD_LOCKOUT` 时自动隐藏前瞻推荐射线 `lookaheadLine`，同步绘制针尖到最近血管的虚线垂距 `dropLine` 并置顶高亮 2D 切面。
