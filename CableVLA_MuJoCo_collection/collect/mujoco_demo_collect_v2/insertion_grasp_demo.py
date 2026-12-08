#!/usr/bin/env python3
"""Arm inverse kinematics and gripper controllers for the MuJoCo workcell."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np

# RM75-6F URDF physical joint limits. MuJoCo's joint limits are soft
# constraints, so keep the commanded trajectory a small distance inside them
# to absorb servo/contact overshoot in qpos.
RM75_JOINT_LIMIT_RAD = np.array(
    [3.107, 2.269, 3.107, 2.356, 3.107, 2.234, 6.283],
    dtype=float,
)
JOINT_LIMIT_GUARD_RAD = float(os.getenv("WIRE_JOINT_LIMIT_GUARD_RAD", "0.005"))
if JOINT_LIMIT_GUARD_RAD < 0.0:
    raise ValueError("WIRE_JOINT_LIMIT_GUARD_RAD must be non-negative")

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SCENE = REPO_ROOT / "scenes" / "insertion_factory.xml"

# ------- 抓取目标（lila 可达性 harness 标定）-------
TARGET_PEG = "peg_cross_large"   # 右侧边缘大 peg，邻居仅在 -X 侧，避碰最好
ACTIVE_ARM = "r"                 # 右臂
# lila 验证过的右臂关节路点（pinch site 目标点，误差 <0.5mm，离限位 margin >0.73rad）：
Q_PRE_HIGH = [0.140647, 1.439021, -0.388183, 0.567839, -0.210458, 0.560162, 0.0]  # pinch z=0.900
Q_PRE_LOW  = [0.072693, 1.470179, -0.421895, 0.550875, -0.225296, 0.520202, 0.0]  # pinch z=0.850
Q_GRASP    = [0.027030, 1.492659, -0.440366, 0.535758, -0.233576, 0.488305, 0.0]  # pinch z=0.820

# ------- 右臂插入目标（lila 可达性 harness 标定）-------
# 目标孔 = cross/large，世界中心 (0.136,-0.235,0.7325)，hole_axis +Z；peg 已竖直 → 纯竖直插入。
HOLE_XY = np.array([0.136, -0.235])
# 右臂插入路点关节 seed（pinch xy≈[0.1318,-0.2279]，err<0.01mm，离限位 margin>1.0rad）：
Q_ABOVE_HIGH = [0.346449, 1.152954, -0.365834, 0.987276, -0.187632, 1.070334, 0.0]  # peg z=0.895
Q_ABOVE_LOW  = [0.294555, 1.186033, -0.405941, 0.981884, -0.212809, 1.043836, 0.0]  # peg z=0.850
Q_ENTRY      = [0.243913, 1.219541, -0.441325, 0.971960, -0.235028, 1.011939, 0.0]  # peg z=0.8095 (tip≈board top)
Q_DEEP       = [0.204377, 1.245783, -0.466488, 0.961536, -0.250774, 0.984048, 0.0]  # peg z=0.780 (seated)

TARGET_PEG_L = "peg_circle_large"
HOLE_XY_L = np.array([-0.136, -0.235])
# 左臂抓取路点关节 seed（l_pinch 对准 circle_large 抓取点 x=-0.136,y=-0.01，err<0.001mm）：
L_PRE_HIGH = [-0.144312, 1.437986, 0.392286, 0.572700, 0.212274, 0.558199, 0.0]
L_PRE_LOW  = [-0.075859, 1.427750, 0.417002, 0.679623, 0.241835, 0.393954, 0.0]
L_GRASP    = [-0.026349, 1.492936, 0.438301, 0.530647, 0.233358, 0.495600, 0.0]
# 插入路点（above/descend）由 6D-IK 锁抓取瞬间捕获的工具姿态在运行时实解，无需预存 seed。
# ---------------------------------------------------


def arm_joint_names(arm: str) -> list[str]:
    return [f"{arm}_joint{i}" for i in range(1, 8)]


def name2id(model, objtype, name):
    return mujoco.mj_name2id(model, objtype, name)


class ArmIK:
    """对单只 7DoF 臂做位置(+可选姿态) DLS 逆运动学，输出目标关节角。"""

    def __init__(self, model, arm: str):
        self.model = model
        self.arm = arm
        self.site_id = name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_pinch")
        self.jnt_ids = [name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joint_names(arm)]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jnt_ids])
        self.dofadr = np.array([model.jnt_dofadr[j] for j in self.jnt_ids])
        self.qrange = np.array([model.jnt_range[j] for j in self.jnt_ids])
        for k, j in enumerate(self.jnt_ids):
            for a in range(model.nu):
                if (model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                        and model.actuator_trnid[a, 0] == j and model.actuator_ctrllimited[a]):
                    lo, hi = model.actuator_ctrlrange[a]
                    self.qrange[k, 0] = max(self.qrange[k, 0], lo)
                    self.qrange[k, 1] = min(self.qrange[k, 1], hi)
        # Leave the same inward guard used by the position servo. This keeps
        # IK from deliberately handing move_arm_to a target on the boundary.
        self.qrange[:, 0] += JOINT_LIMIT_GUARD_RAD
        self.qrange[:, 1] -= JOINT_LIMIT_GUARD_RAD
        if np.any(self.qrange[:, 0] >= self.qrange[:, 1]):
            raise ValueError("joint limits leave no room for safety guard")

    def solve(self, data, target_pos, q_seed=None, target_quat=None,
              iters=200, tol=1e-4, damping=0.08, max_step=0.05, rot_weight=0.5):
        """返回 7 维关节角，使 pinch site 逼近 target_pos（+可选 target_quat 姿态）。

        target_quat=None → 纯位置 3D DLS；给定 → 位置+姿态 6D DLS（保持工具朝向，
        让被夹 peg 不在 lift/transit 中滚转/倾斜）。在临时 MjData 上迭代，不污染仿真。
        """
        m = self.model
        # IK 只用运动学：mj_kinematics + mj_comPos 已经填好 site_xpos/xmat 和 cdof，
        # 足够 mj_jacSite 用。mj_forward 会连碰撞检测和约束求解一起算 —— 在这个
        # 带 64 段 cable 的场景里那是 IK 的全部开销来源（快 ~50×）。MjData 也复用。
        if getattr(self, "_work", None) is None:
            self._work = mujoco.MjData(m)
        work = self._work
        work.qpos[:] = data.qpos
        if q_seed is not None:
            work.qpos[self.qadr] = q_seed
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        quat_cur = np.zeros(4)
        quat_inv = np.zeros(4)
        quat_err = np.zeros(4)
        rerr = np.zeros(3)
        for _ in range(iters):
            mujoco.mj_kinematics(m, work)
            mujoco.mj_comPos(m, work)
            perr = target_pos - work.site_xpos[self.site_id]
            if target_quat is None:
                err = perr
                mujoco.mj_jacSite(m, work, jacp, None, self.site_id)
                J = jacp[:, self.dofadr]                       # 3x7
            else:
                # 姿态误差必须在【世界系】下表达，才能匹配 mj_jacSite 的世界系 jacr：
                #   q_err = q_target ⊗ q_cur⁻¹  →  旋转矢量
                mujoco.mju_mat2Quat(quat_cur, work.site_xmat[self.site_id])
                mujoco.mju_negQuat(quat_inv, quat_cur)
                mujoco.mju_mulQuat(quat_err, target_quat, quat_inv)
                mujoco.mju_quat2Vel(rerr, quat_err, 1.0)
                err = np.concatenate([perr, rot_weight * rerr])
                mujoco.mj_jacSite(m, work, jacp, jacr, self.site_id)
                J = np.concatenate([jacp[:, self.dofadr], rot_weight * jacr[:, self.dofadr]], axis=0)  # 6x7
            if np.linalg.norm(perr) < tol and (target_quat is None or np.linalg.norm(rerr) < 1e-3):
                break
            JJt = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(JJt, err)
            # 每步限幅：不限幅的话 6D 误差里的姿态项(rad)会碾压位置项(m)，dq 一步迈过头，
            # 关节全撞限位卡死 —— 表现为 IK 误差几十到上千 mm 且 limit_margin=0。
            step = np.linalg.norm(dq)
            if step > max_step:
                dq *= max_step / step
            q = work.qpos[self.qadr] + dq
            q = np.clip(q, self.qrange[:, 0], self.qrange[:, 1])
            work.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, work)
        final_err = np.linalg.norm(target_pos - work.site_xpos[self.site_id])
        return work.qpos[self.qadr].copy(), final_err


def ease(t: float) -> float:
    """smoothstep，t∈[0,1] → 平滑 0→1，避免 ctrl 阶跃猛冲。"""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


MAX_JOINT_SPEED = 4.5


class GraspController:
    """关节空间 position 伺服 + gripper 斜坡，纯 data.ctrl + mj_step 驱动。"""

    def __init__(self, model, data, arm: str):
        self.m = model
        self.d = data
        self.arm = arm
        self.ik = ArmIK(model, arm)
        # 活动臂的 7 个 position 执行器 ctrl 下标
        self.arm_act = [name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_joint{i}_actuator")
                        for i in range(1, 8)]
        self.grip_act = name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_fingers_actuator")
        self.dt = float(model.opt.timestep)
        self._isync = 0            # viewer sync 抽帧计数（物理步不抽，仅渲染抽帧）
        self.sync_every = 8

    def move_arm_to(self, q_goal, duration, settle=0.0, viewer=None, linear=False,
                    on_step=None):
        """在 duration 秒内把活动臂 ctrl 从当前值平滑插值到 q_goal，每步 mj_step。

        超过 MAX_JOINT_SPEED 的段自动延长时长（见该常量注释）。
        """
        q_start = np.array([self.d.ctrl[a] for a in self.arm_act], dtype=float)
        q_goal = np.asarray(q_goal, dtype=float)
        # ctrlrange alone does not protect qpos: the position servo can push a
        # few mrad through MuJoCo's soft joint-limit constraint. Clip both
        # endpoints to the guarded IK range before interpolation.
        q_start = np.clip(q_start, self.ik.qrange[:, 0], self.ik.qrange[:, 1])
        q_goal = np.clip(q_goal, self.ik.qrange[:, 0], self.ik.qrange[:, 1])
        span = float(np.max(np.abs(q_goal - q_start)))
        peak = (1.0 if linear else 1.5) * span / max(duration, 1e-9)   # ease() 峰值是均速的 1.5 倍
        if peak > MAX_JOINT_SPEED:
            duration *= peak / MAX_JOINT_SPEED
        n = max(1, int(duration / self.dt))
        for k in range(n):
            s = (k + 1) / n
            if not linear:
                s = ease(s)
            q = q_start + s * (q_goal - q_start)
            for a, qi in zip(self.arm_act, q):
                self.d.ctrl[a] = qi
            mujoco.mj_step(self.m, self.d)
            self._sync(viewer)
            if on_step is not None:
                on_step(k)
        self._hold(settle, viewer)

    def set_gripper(self, value, duration, viewer=None):
        """gripper ctrl 斜坡到 value（0 开 / 255 合），每步 mj_step。"""
        start = self.d.ctrl[self.grip_act]
        n = max(1, int(duration / self.dt))
        for k in range(n):
            s = ease((k + 1) / n)
            self.d.ctrl[self.grip_act] = start + s * (value - start)
            mujoco.mj_step(self.m, self.d)
            self._sync(viewer)

    def _hold(self, duration, viewer=None):
        for _ in range(int(duration / self.dt)):
            mujoco.mj_step(self.m, self.d)
            self._sync(viewer)

    def _sync(self, viewer):
        if viewer is None:
            return
        self._isync += 1
        if self._isync % self.sync_every == 0:   # 抽帧渲染，物理仍每步 mj_step
            viewer.sync()


def lift_solution(model, data, ik, q_grasp, lift_dz=0.14):
    """抬起路点：以抓取处 pinch site 世界位置为基准 +lift_dz（竖直），seed=抓取解。"""
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[ik.qadr] = q_grasp
    mujoco.mj_forward(model, work)
    target = work.site_xpos[ik.site_id].copy()
    target[2] += lift_dz
    q, e = ik.solve(data, target, q_seed=q_grasp)
    print(f"[ik] lift: err={e*1000:.1f}mm")
    return q


def seed_pinch_z(model, data, ik, q_seed):
    """对一个关节 seed 做 FK，取其 pinch site 的世界 z（下探目标高度）。"""
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[ik.qadr] = q_seed
    mujoco.mj_forward(model, work)
    return float(work.site_xpos[ik.site_id][2])


def grasp_sequence(ctrl, q_lift, viewer=None):
    """抓取 + 抬起（与 run_grasp 同），返回控制器，供插入阶段续用。"""
    ctrl.set_gripper(0, 0.05, viewer)                                  # 确保张开
    ctrl.move_arm_to(Q_PRE_HIGH, 1.2, settle=0.1, viewer=viewer)       # → 预抓取(高)
    ctrl.move_arm_to(Q_PRE_LOW,  0.5, settle=0.05, viewer=viewer)      # 竖直下探(中)
    ctrl.move_arm_to(Q_GRASP,    0.5, settle=0.1, viewer=viewer)       # 竖直下探(到位)
    ctrl.set_gripper(255, 0.6, viewer)                                 # 斜坡闭合夹住
    ctrl._hold(0.2, viewer)
    ctrl.move_arm_to(q_lift,     1.0, settle=0.4, viewer=viewer)       # 抬起


def tool_quat(data, ik):
    """当前 pinch site 的世界姿态四元数。"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, data.site_xmat[ik.site_id])
    return q


def peg_yaw_tilt(quat):
    """peg 四元数 → (yaw_deg 绕 z, tilt_deg 与竖直夹角)，仅供日志/验收。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat))
    R = R.reshape(3, 3)
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    return yaw, tilt


def run_pick_and_insert(model, data, viewer=None):
    """完整 pick → insert → release：把抓起的 peg 插入对应孔位并松爪留住。

    关键：抓住后捕获工具姿态 Q_tool0（此刻 peg 与孔同向、竖直）与夹持偏移 offset，
    之后全程用 6D-IK(位置+姿态) 保持 Q_tool0，使被夹 peg 不在 lift/transit 中滚转/倾斜；
    并以 peg 目标位 = 指令直接定位（pinch = peg_target + offset），自动对准孔心。
    圆轴落入方形 pocket、十字头搁壁顶就位，松爪后稳留。全程 data.ctrl+mj_step，无 qpos。
    """
    arm = ACTIVE_ARM
    ctrl = GraspController(model, data, arm)
    ik = ctrl.ik
    pid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_PEG)
    peg0 = data.xpos[pid].copy()
    q_lift = lift_solution(model, data, ik, np.array(Q_GRASP))

    ctrl.set_gripper(0, 0.05, viewer)
    ctrl.move_arm_to(Q_PRE_HIGH, 1.2, settle=0.1, viewer=viewer)
    ctrl.move_arm_to(Q_PRE_LOW, 0.5, settle=0.05, viewer=viewer)
    ctrl.move_arm_to(Q_GRASP, 0.5, settle=0.1, viewer=viewer)
    ctrl.set_gripper(255, 0.6, viewer)
    ctrl._hold(0.2, viewer)

    # ---- 2) 捕获对齐工具姿态 + 夹持偏移（此刻 peg yaw≈0 tilt≈0）----
    q_tool0 = tool_quat(data, ik)
    offset = (data.site_xpos[ik.site_id] - data.xpos[pid]).copy()
    yaw0, tilt0 = peg_yaw_tilt(data.xquat[pid])
    print(f"[grasp] peg yaw={yaw0:.2f} tilt={tilt0:.2f}  grip offset(pinch-peg)="
          f"({offset[0]:.4f},{offset[1]:.4f},{offset[2]:.4f})")

    def move_peg_to(peg_target, duration, settle=0.15):
        """6D-IK：令 peg 到达 peg_target、工具保持 q_tool0；ctrl 插值 + mj_step 驱动。"""
        pinch_target = np.asarray(peg_target, dtype=float) + offset
        q, e = ik.solve(data, pinch_target, q_seed=None, target_quat=q_tool0)
        ctrl.move_arm_to(q, duration, settle=settle, viewer=viewer)
        return e

    # ---- 3) 竖直抬起（保持姿态，消除 lift 倾斜）----
    pegc = data.xpos[pid].copy()
    move_peg_to([pegc[0], pegc[1], pegc[2] + 0.13], 1.0)
    print(f"[lift]  peg z={data.xpos[pid][2]:.3f}")

    # ---- 4) 平移到孔正上方（peg 直接对准孔心 xy）----
    move_peg_to([HOLE_XY[0], HOLE_XY[1], 0.90], 1.4)

    # ---- 5) 阶梯竖直下探：圆轴入方形 pocket，十字头降到壁顶就位 ----
    for peg_z, dur in [(0.86, 0.6), (0.82, 0.6), (0.79, 0.6), (0.782, 0.7)]:
        e = move_peg_to([HOLE_XY[0], HOLE_XY[1], peg_z], dur)
        p = data.xpos[pid]
        yw, tl = peg_yaw_tilt(data.xquat[pid])
        print(f"[descend] peg=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) yaw={yw:.2f} tilt={tl:.2f} "
              f"xy_err={np.linalg.norm(p[:2]-HOLE_XY)*1000:.1f}mm ik_err={e*1000:.2f}mm")

    # ---- 6) 松爪：peg 落入 socket，圆轴入孔、十字头搁壁顶稳住 ----
    ctrl.set_gripper(0, 0.6, viewer)
    ctrl._hold(0.5, viewer)
    p = data.xpos[pid]
    yw, tl = peg_yaw_tilt(data.xquat[pid])
    print(f"[release] peg=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) yaw={yw:.2f} tilt={tl:.2f}")

    # ---- 7) 竖直抬退空爪，不带走 peg ----
    pinch_up = data.site_xpos[ik.site_id].copy() + np.array([0.0, 0.0, 0.12])
    q_up, _ = ik.solve(data, pinch_up, q_seed=None, target_quat=q_tool0)
    ctrl.move_arm_to(q_up, 1.2, settle=0.3, viewer=viewer)

    # ---- 验收量 ----
    pf = data.xpos[pid].copy()
    yw, tl = peg_yaw_tilt(data.xquat[pid])
    xy_err = float(np.linalg.norm(pf[:2] - HOLE_XY))
    print(f"[result] peg final=({pf[0]:.4f},{pf[1]:.4f},{pf[2]:.4f}) "
          f"hole_xy_err={xy_err*1000:.1f}mm yaw={yw:.2f} tilt={tl:.2f}  "
          f"z={pf[2]:.3f} (start z={peg0[2]:.3f}) max|qvel|={np.abs(data.qvel).max():.4f}")
    return xy_err, pf


class DualArmController:
    """双臂协调位置伺服：在【同一个】 mj_step 循环里把两臂 7 关节 + 两夹爪 ctrl
    从当前值平滑插值到各自目标，实现两臂同步运动。纯 data.ctrl+mj_step，无 qpos 瞬移。"""

    def __init__(self, model, data, viewer=None):
        self.m = model
        self.d = data
        self.viewer = viewer
        self.dt = float(model.opt.timestep)
        self.r_act = [name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"r_joint{i}_actuator") for i in range(1, 8)]
        self.l_act = [name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"l_joint{i}_actuator") for i in range(1, 8)]
        self.r_grip = name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "r_fingers_actuator")
        self.l_grip = name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "l_fingers_actuator")
        self._isync = 0
        self.sync_every = 8

    def ramp(self, duration, settle=0.0, r_arm=None, l_arm=None, r_grip=None, l_grip=None):
        """duration 秒内把给定的 ctrl 组从当前值平滑插值到目标，每步 mj_step；
        未给定的组保持当前 ctrl（原地伺服）。settle 秒末端保持收敛。"""
        segs = []

        def add(idxs, goal):
            if goal is None:
                return
            goal = np.atleast_1d(np.asarray(goal, dtype=float))
            start = np.array([self.d.ctrl[i] for i in idxs])
            segs.append((idxs, start, goal))

        add(self.r_act, r_arm)
        add(self.l_act, l_arm)
        add([self.r_grip], None if r_grip is None else [r_grip])
        add([self.l_grip], None if l_grip is None else [l_grip])
        n = max(1, int(duration / self.dt))
        for k in range(n):
            s = ease((k + 1) / n)
            for idxs, start, goal in segs:
                for i, a in enumerate(idxs):
                    self.d.ctrl[a] = start[i] + s * (goal[i] - start[i])
            mujoco.mj_step(self.m, self.d)
            self._sync()
        self.hold(settle)

    def hold(self, duration):
        for _ in range(int(duration / self.dt)):
            mujoco.mj_step(self.m, self.d)
            self._sync()

    def _sync(self):
        if self.viewer is None:
            return
        self._isync += 1
        if self._isync % self.sync_every == 0:
            self.viewer.sync()


class ArmInsertContext:
    """单臂插入上下文：IK + 目标 peg/孔 + 抓取瞬间捕获的工具姿态 q_tool0 与夹持偏移 offset；
    把 peg 目标位经 6D-IK（锁 q_tool0 保竖直）解算成 7 关节角。"""

    def __init__(self, model, arm, peg_name, hole_xy, grasp_seeds, half_h=0.0645):
        self.ik = ArmIK(model, arm)
        self.arm = arm
        self.pid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, peg_name)
        self.peg_name = peg_name
        self.hole = np.asarray(hole_xy, dtype=float)
        self.PRE_HIGH, self.PRE_LOW, self.GRASP = grasp_seeds
        self.half_h = half_h          # peg 半高，用于算 shaft 末端(tip)位置做对准
        self.q_tool0 = None
        self.offset = None

    def tip_xy(self, data):
        """shaft 末端(peg 底端)世界 xy —— 插入真正要对准孔心的是这个点，而非 peg 形心。"""
        R = data.xmat[self.pid].reshape(3, 3)
        return (data.xpos[self.pid] + R @ np.array([0.0, 0.0, -self.half_h]))[:2]

    def capture(self, data):
        """抓住瞬间（peg 竖直对齐）捕获工具姿态与夹持偏移。"""
        self.q_tool0 = tool_quat(data, self.ik)
        self.offset = (data.site_xpos[self.ik.site_id] - data.xpos[self.pid]).copy()
        yaw, tilt = peg_yaw_tilt(data.xquat[self.pid])
        print(f"[grasp:{self.arm}] {self.peg_name} yaw={yaw:.2f} tilt={tilt:.2f} "
              f"offset=({self.offset[0]:.4f},{self.offset[1]:.4f},{self.offset[2]:.4f})")

    def peg_pos(self, data):
        return data.xpos[self.pid].copy()

    def center_for_close(self, data):
        """闭合前【对中】：把 pinch 的 xy 精确移到 peg 形心（保持当前夹爪朝向与高度），
        让两指对称落在 peg 两侧，避免单侧 pad 先触发导致 4-bar 外翻/把 peg 夹歪。"""
        q_now = tool_quat(data, self.ik)
        peg = data.xpos[self.pid]
        pinch = data.site_xpos[self.ik.site_id]
        target = np.array([peg[0], peg[1], pinch[2]])
        off = float(np.linalg.norm((pinch - peg)[:2]))
        q, e = self.ik.solve(data, target, q_seed=None, target_quat=q_now)
        print(f"[center:{self.arm}] pre-close pinch-vs-peg xy off={off*1000:.2f}mm -> recenter ik_err={e*1000:.2f}mm")
        return q

    def goal_for_peg(self, data, peg_target):
        """6D-IK：求使 peg 到 peg_target、工具保持 q_tool0 的 7 关节角。"""
        pinch_target = np.asarray(peg_target, dtype=float) + self.offset
        return self.ik.solve(data, pinch_target, q_seed=None, target_quat=self.q_tool0)

    def log(self, data, tag):
        p = data.xpos[self.pid]
        yw, tl = peg_yaw_tilt(data.xquat[self.pid])
        print(f"[{tag}:{self.arm}] peg=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) yaw={yw:.2f} tilt={tl:.2f} "
              f"xy_err={np.linalg.norm(p[:2]-self.hole)*1000:.1f}mm")


def run_dual_insert(model, data, viewer=None):
    """双臂【同时】 pick→insert→release：右臂插 cross_large、左臂插 circle_large。

    抓取/抬起/平移/阶梯下探/松爪/退出每阶段都在同一 mj_step 循环并行插值两臂 ctrl，
    实现真正同步。各臂抓住瞬间捕获工具姿态，全程 6D-IK 锁姿态保竖直。无 qpos 瞬移。
    """
    R = ArmInsertContext(model, "r", TARGET_PEG, HOLE_XY, (Q_PRE_HIGH, Q_PRE_LOW, Q_GRASP))
    L = ArmInsertContext(model, "l", TARGET_PEG_L, HOLE_XY_L, (L_PRE_HIGH, L_PRE_LOW, L_GRASP))
    dual = DualArmController(model, data, viewer=viewer)
    r0 = R.peg_pos(data)
    l0 = L.peg_pos(data)

    # ---- 1) 双臂同步抓取（关节 seed）----
    dual.ramp(0.05, r_grip=0, l_grip=0)
    dual.ramp(1.2, settle=0.1, r_arm=R.PRE_HIGH, l_arm=L.PRE_HIGH)
    dual.ramp(0.5, settle=0.05, r_arm=R.PRE_LOW, l_arm=L.PRE_LOW)
    dual.ramp(0.5, settle=0.1, r_arm=R.GRASP, l_arm=L.GRASP)
    # 闭合前对中：把两臂 pinch xy 移到各自 peg 形心，两指对称闭合（消除左臂 4-bar 外翻/夹歪）
    qr_c = R.center_for_close(data)
    ql_c = L.center_for_close(data)
    dual.ramp(0.3, settle=0.05, r_arm=qr_c, l_arm=ql_c)
    dual.ramp(0.6, r_grip=255, l_grip=255)
    dual.hold(0.2)

    return insert_after_grasp(R, L, dual, data, r0, l0, viewer=viewer)


def insert_after_grasp(R, L, dual, data, r0, l0, viewer=None):
    """抓住之后的【同步插入尾段】（捕获姿态→抬起→平移→tip 对准→阶梯下探→松爪→抬退→验收）。
    供 run_dual_insert（关节 seed 抓取）与 demo2（朝向对齐 6D-IK 抓取）共用。"""
    # ---- 各臂捕获对齐工具姿态 + 夹持偏移 ----
    R.capture(data)
    L.capture(data)

    def dual_descend(zr, zl, duration, settle=0.15, tag=None, steer=False):
        """两臂同步下探。steer=True 时做 shaft-tip 对准闭环：测当前 tip 相对孔心的 xy 误差，
        把 peg 形心目标反向偏置同等量，使【末端】摆回孔心（利用夹持柔顺让 tip 穿进 aperture）。"""
        def peg_target(ctx, z):
            xy = ctx.hole.copy()
            if steer:
                xy = xy - (ctx.tip_xy(data) - ctx.hole)   # 让 tip→孔心
            return [xy[0], xy[1], z]
        qr, er = R.goal_for_peg(data, peg_target(R, zr))
        ql, el = L.goal_for_peg(data, peg_target(L, zl))
        dual.ramp(duration, settle=settle, r_arm=qr, l_arm=ql)
        if tag:
            for ctx in (R, L):
                t = ctx.tip_xy(data)
                ctx.log(data, tag)
                print(f"         {ctx.arm} tip_xy_err={np.linalg.norm(t-ctx.hole)*1000:.1f}mm")
        return er, el

    # ---- 双臂竖直抬起（保持姿态，消除 lift 倾斜）----
    rp = R.peg_pos(data)
    lp = L.peg_pos(data)
    qr, _ = R.goal_for_peg(data, [rp[0], rp[1], rp[2] + 0.13])
    ql, _ = L.goal_for_peg(data, [lp[0], lp[1], lp[2] + 0.13])
    dual.ramp(1.0, settle=0.2, r_arm=qr, l_arm=ql)
    print(f"[lift] r peg z={R.peg_pos(data)[2]:.3f}  l peg z={L.peg_pos(data)[2]:.3f}")

    # ---- 双臂平移到各自孔正上方 + tip 对准 ----
    dual_descend(0.90, 0.90, 1.4, tag="above")
    dual_descend(0.88, 0.88, 0.8, tag="align", steer=True)

    # ---- 双臂同步阶梯竖直下探（全程 shaft-tip 对准闭环）----
    for z, dur in [(0.84, 0.6), (0.81, 0.6), (0.79, 0.6), (0.782, 0.7)]:
        dual_descend(z, z, dur, tag="descend", steer=True)

    # ---- 双臂同步松爪 ----
    dual.ramp(0.6, r_grip=0, l_grip=0)
    dual.hold(0.5)
    R.log(data, "release")
    L.log(data, "release")

    # ---- 双臂竖直抬退空爪 ----
    rpinch = data.site_xpos[R.ik.site_id].copy() + np.array([0.0, 0.0, 0.12])
    lpinch = data.site_xpos[L.ik.site_id].copy() + np.array([0.0, 0.0, 0.12])
    qr, _ = R.ik.solve(data, rpinch, q_seed=None, target_quat=R.q_tool0)
    ql, _ = L.ik.solve(data, lpinch, q_seed=None, target_quat=L.q_tool0)
    dual.ramp(1.2, settle=0.3, r_arm=qr, l_arm=ql)

    # ---- 验收量 ----
    out = {}
    for ctx, start in ((R, r0), (L, l0)):
        pf = ctx.peg_pos(data)
        yw, tl = peg_yaw_tilt(data.xquat[ctx.pid])
        xy = float(np.linalg.norm(pf[:2] - ctx.hole))
        print(f"[result:{ctx.arm}] {ctx.peg_name} final=({pf[0]:.4f},{pf[1]:.4f},{pf[2]:.4f}) "
              f"hole_xy_err={xy*1000:.1f}mm yaw={yw:.2f} tilt={tl:.2f} z={pf[2]:.3f} (start {start[2]:.3f})")
        out[ctx.arm] = (xy, pf)
    print(f"[result] max|qvel|={np.abs(data.qvel).max():.4f}")
    return out


def init_keyframe(model, data):
    if model.nkey <= 0:
        return
    mujoco.mj_resetDataKeyframe(model, data, 0)
    if model.nu > 0:
        data.ctrl[:] = model.key_ctrl[0]
    mujoco.mj_forward(model, data)


def run_grasp(model, data, viewer=None):
    arm = ACTIVE_ARM
    ctrl = GraspController(model, data, arm)
    pid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_PEG)
    peg0 = data.xpos[pid].copy()
    q_lift = lift_solution(model, data, ctrl.ik, np.array(Q_GRASP))
    # 抓取序列（全部 data.ctrl + mj_step 驱动，无 qpos 瞬移）：
    ctrl.set_gripper(0, 0.05, viewer)                                  # 确保张开
    ctrl.move_arm_to(Q_PRE_HIGH, 1.2, settle=0.1, viewer=viewer)       # → 预抓取(高)
    ctrl.move_arm_to(Q_PRE_LOW,  0.5, settle=0.05, viewer=viewer)      # 竖直下探(中)
    ctrl.move_arm_to(Q_GRASP,    0.5, settle=0.1, viewer=viewer)       # 竖直下探(到位)
    ctrl.set_gripper(255, 0.6, viewer)                                 # 斜坡闭合夹住
    ctrl._hold(0.2, viewer)
    ctrl.move_arm_to(q_lift,     1.0, settle=0.4, viewer=viewer)       # 抬起
    dz = data.xpos[pid][2] - peg0[2]
    print(f"[result] target peg lifted dz={dz*1000:.1f}mm")
    return dz


def parse_args():
    p = argparse.ArgumentParser(description="Dual-arm peg pick→insert demo (control-driven).")
    p.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--grasp-only", action="store_true",
                   help="只跑右臂抓取+抬起，不做插入")
    p.add_argument("--right-only", action="store_true",
                   help="只跑右臂单臂 pick→insert，不带左臂")
    return p.parse_args()


def main():
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene.expanduser().resolve()))
    data = mujoco.MjData(model)
    init_keyframe(model, data)
    print(f"[info] mujoco={mujoco.mj_versionString()} timestep={model.opt.timestep}")
    if args.grasp_only:
        run = run_grasp
    elif args.right_only:
        run = run_pick_and_insert
    else:
        run = run_dual_insert
    if args.headless:
        run(model, data, viewer=None)
    else:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as viewer:
            run(model, data, viewer=viewer)
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
