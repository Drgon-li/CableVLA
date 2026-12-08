# CableVLA

**面向线缆布线的仿真特权监督全局–局部表征学习**

[项目网站](https://drgon-li.github.io/CableVLA/) | [CableVLA 仓库](https://github.com/Drgon-li/CableVLA) | [TacSense 仓库](https://github.com/Drgon-li/TacSense) | [English](../README.md)

CableVLA 是面向机器人线缆布线的多模态视觉–语言–动作框架。它利用仿真特权监督学习全局线缆拓扑与局部触觉表征，结合视觉上下文和接触反馈，引导机器人完成线缆操作。

[![MuJoCo 专家示教：机械臂抓取线缆，依次绕过三根柱子](media/mujoco-three-post-routing.gif)](media/mujoco-three-post-routing.mp4)

MuJoCo 专家示教，8 倍速预览。撤手后，线缆在三根柱子处均保持目标绕线关系。 [观看原速视频（90 秒）](media/mujoco-three-post-routing.mp4)

- **CableVLA**：结合拓扑条件化的动作生成与接触门控的力–触觉动作修正，实现机器人线缆布线。
- **TopoHead**：通过特权物理监督与教师–学生蒸馏学习时序线缆拓扑表征，从视觉观测中提取全局上下文。
- **TacSense**：通过双分支触觉编码器，联合建模阵列整体的时序变化与触觉单元的局部动态，学习接触、载荷和滑移表征。

使用 [MuJoCo 数据采集工作区](../CableVLA_MuJoCo_collection/docs/README_zh.md) 可生成三柱绕线示教。每条成功样本包含双视角 RGB 视频、双指触觉、腕部六维力和线缆状态。

TacSense 已开源，代码和使用示例见 [TacSense 独立仓库](https://github.com/Drgon-li/TacSense)。
