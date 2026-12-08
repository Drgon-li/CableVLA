#!/usr/bin/env python3
"""把绳子按【蛇形】整理到三根柱子的外侧。

关键几何：柱位、半径和锚点从场景 XML 读取；绳轴为两接头连线，
按世界 x 升序的三柱外侧为 -y/+y/-y，绳子蛇形绕过。
固定左→中→右施工。每根：抓绳 → 抬升 → 状态闭环绕柱 → 清除挂绳 → 放下。

用法:
    MUJOCO_GL=egl python collect/mujoco_demo_collect_v2/flip_wire_outside.py --video out.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import collections
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO.parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wire_harness_demo as W
from insertion_grasp_demo import GraspController

# ROUTE/POST_RADIUS 从场景 XML 现算，不再写死柱位和柱半径。
# 按世界 x 升序的蛇形外侧为 -y/+y/-y；绳轴可随两接头刚体变换。
OUT_MARGIN = 0.0545  # 柱心到外侧目标的绳轴法向距离
ANCHOR_INSET = 0.041  # 接头中心到绳锚点的轴向距离


def _scene_geometry():
    scene = Path(__file__).resolve().parent / "scenes" / "wire_harness_demo.xml"
    root = ET.parse(scene).getroot()
    posts = {}
    radii = set()
    connectors = {}
    for geom in root.iter("geom"):
        name = geom.get("name", "")
        if not name.startswith("post_") or geom.get("type") != "cylinder":
            continue
        pos = np.fromstring(geom.get("pos", ""), sep=" ")
        size = np.fromstring(geom.get("size", ""), sep=" ")
        if pos.size < 2 or size.size < 1:
            raise ValueError(f"invalid post geom in {scene}: {name}")
        posts[name] = pos[:2]
        radii.add(float(size[0]))
    for body in root.iter("body"):
        name = body.get("name", "")
        if name not in ("left_connector", "right_connector"):
            continue
        pos = np.fromstring(body.get("pos", ""), sep=" ")
        if pos.size < 2:
            raise ValueError(f"invalid connector body in {scene}: {name}")
        connectors[name] = pos[:2]
    if len(posts) != 3 or len(radii) != 1 or len(connectors) != 2:
        raise ValueError(f"expected 3 equal post geoms in {scene}, got {posts}")
    left = connectors["left_connector"]
    right = connectors["right_connector"]
    axis_delta = right - left
    axis = axis_delta / max(np.linalg.norm(axis_delta), 1e-9)
    anchor_l = left + ANCHOR_INSET * axis
    anchor_r = right - ANCHOR_INSET * axis
    origin = (anchor_l + anchor_r) / 2.0
    normal = np.array([-axis[1], axis[0]])
    return posts, radii.pop(), origin, normal, anchor_l, anchor_r


def _route_from_scene():
    posts, post_radius, origin, normal, anchor_l, anchor_r = _scene_geometry()
    names = ("左柱", "中柱", "右柱")
    ordered = [p for _, p in sorted(posts.items(), key=lambda kv: kv[1][0])]
    pattern = np.array([-1.0 if i % 2 == 0 else 1.0 for i in range(len(ordered))])
    sides = np.sign(np.array([(p - origin) @ normal for p in ordered]))
    sides = np.where(np.abs(sides) > 0.0, sides, pattern)
    # The current unrotated intermediate scene puts all posts on one side of
    # the axis; preserve its already-validated snake ordering until the final
    # rigidly transformed scene arrives.
    if np.all(sides == sides[0]):
        sides = pattern
    route = [
        (names[i], post_xy.copy(), float((post_xy + sides[i] * OUT_MARGIN * normal)[1]))
        for i, post_xy in enumerate(ordered)
    ]
    return route, post_radius, anchor_l, anchor_r


ROUTE, POST_RADIUS, _ANCHOR_L, _ANCHOR_R = _route_from_scene()
ALL_POSTS = [r[1] for r in ROUTE]
_task_polyline = np.array([_ANCHOR_L.tolist()] +
                          [[float(p[0]), float(y)] for _, p, y in sorted(ROUTE, key=lambda r: r[1][0])] +
                          [_ANCHOR_R.tolist()])
MIN_TASK_ARC = float(np.linalg.norm(np.diff(_task_polyline, axis=0), axis=1).sum() + 0.06)
_HUG_POLYLINE = np.array(
    [_ANCHOR_L[:2].tolist()]
    + [[float(p[0]), float(p[1] + np.sign(y - p[1]) * (POST_RADIUS + 0.005))]
       for _, p, y in ROUTE]
    + [_ANCHOR_R[:2].tolist()])
_HUG_ARC = np.concatenate(
    ([0.0], np.cumsum(np.linalg.norm(np.diff(_HUG_POLYLINE, axis=0), axis=1))))
ROUTED_NEED = {name: (float(_HUG_ARC[i + 1]), float(_HUG_ARC[-1] - _HUG_ARC[i + 1]))
               for i, (name, _, _) in enumerate(ROUTE)}
# 柱顶高度：桌面 0.725 + 6cm 柱高（与 compute_advantage.POST_TOP_Z 同步）。
POST_TOP_Z = 0.785
# 横移高度：高过柱顶 35mm（沿用柱高 4cm 时验证过的余量）。
CROSS_Z = float(os.getenv("WIRE_CROSS_Z", f"{POST_TOP_Z + 0.035:.3f}"))
# 右柱只需低空翻越；保留环境变量作为实物净空标定旋钮。
RIGHT_CROSS_Z = float(os.getenv("WIRE_RIGHT_CROSS_Z", f"{POST_TOP_Z + 0.015:.3f}"))
POST_CLEAR = 0.035 + POST_RADIUS + 0.005
GRASP_Z_OFFSET = 0.018   # 目标先抬高；实际高度还会在闭合前按指垫底反馈修正
PREGRASP_LIFT_DZ = float(os.getenv("WIRE_PREGRASP_LIFT_DZ", "0.040"))
TABLE_CLEAR_Z = 0.728    # 工作垫顶 0.725；指垫底实际至少留 3mm 间隙
GRASP_TABLE_CLEAR_Z = 0.7265  # 边夹边下降的指垫底硬下限(离桌面1.5mm)
GRIP_HOLD_CTRL = 175     # 触觉闭环后用于提绳的最小位置指令；保留作仿真接触标定旋钮
# 生产闭环只读 pad↔wire 的 taxel 阵列；100N 是新信号的保守标定起点。
GRIP_TARGET_N = float(os.getenv("WIRE_GRIP_TARGET_N", "100"))
GRIP_LIMIT_N = float(os.getenv("WIRE_GRIP_LIMIT_N", "150"))
CARRY_TACTILE_HZ = 30.0
CARRY_CONTROL_REF_HZ = 200.0  # 保持原 200Hz 闭环的每秒收紧/卸力速率
CARRY_MOVE_SECONDS = float(os.getenv("WIRE_CARRY_MOVE_SECONDS", "0.6"))
WRAP_MOVE_SECONDS = float(os.getenv("WIRE_WRAP_MOVE_SECONDS", "0.2"))
GRIP_PRESENT_N = 0.5     # 单侧最小真实接触；低于此视为没夹住
MAX_GRIP_CONTACT_N = 250.0  # 单侧接触过载上限，防数值爆炸误当夹持
MAX_SINK_JOINT_DELTA = 0.08  # 0.5mm 下沉不应切换 IK 解支
PREGRASP_IK_TOL = 0.005
GRASP_IK_TOL = 0.005
JOINT_MARGIN_MIN = 0.05
GRASP_WIRE_CLEARANCE = float(os.getenv("WIRE_GRASP_CLEARANCE", "0.022"))
GRASP_REAIM_MAX = float(os.getenv("WIRE_GRASP_REAIM_MAX", "0.010"))
LOCAL_PLACEMENT_SETTLE_S = float(os.getenv("WIRE_LOCAL_PLACEMENT_SETTLE_S", "2.5"))
RELEASE_RETREAT_M = float(os.getenv("WIRE_RELEASE_RETREAT_MM", "0")) / 1000.0
# 松手后静置多久再判断/逃逸，让绳子先稳定下来。
RELEASE_SETTLE_S = float(os.getenv("WIRE_RELEASE_SETTLE_S", "0.5"))
RELEASE_RAMP_S = float(os.getenv("WIRE_RELEASE_RAMP_S", "0.3"))
RELEASE_RELAX_STEPS = int(os.getenv("WIRE_RELEASE_RELAX_STEPS", "0"))
RELEASE_RELAX_STEP_M = float(os.getenv("WIRE_RELEASE_RELAX_STEP_MM", "1.5")) / 1000.0
RELEASE_RELAX_TOL_N = float(os.getenv("WIRE_RELEASE_RELAX_TOL_N", "0.05"))
# 逃逸搜索：在"转腕 + 径向 + 切向"的组合里找一个夹爪与绳子完全脱开的位姿。
WITHDRAW_SECONDS = 0.8
ACCEPT_SETTLE_S = float(os.getenv("WIRE_ACCEPT_SETTLE_S", "2.5"))
RELEASE_ESCAPE = os.getenv("WIRE_RELEASE_ESCAPE", "1") not in ("0", "false", "")
VLIFT_STEPS = int(os.getenv("WIRE_VLIFT_STEPS", "150"))
# 绳子跟随比例超过这个值就算被勾住(相对末端同期位移)。
VLIFT_FOLLOW_RATIO = float(os.getenv("WIRE_VLIFT_FOLLOW_RATIO", "0.25"))
FINGER_GUARD_BASE = {
    "link1": (0.0246940, 0.0037500, 0.0090000),
    "link2": (0.0167500, 0.0105963, 0.0090000),
    "link3": (0.0246940, 0.0037500, 0.0090000),
    "link4": (0.0167500, 0.0105963, 0.0090000),
}
DEFAULT_GRIPPER_STANDOFF = 0.004
ADAPTIVE_STANDOFFS = (0.004, 0.002, 0.0)
ADAPTIVE_MIN_CANDIDATES = 2
# 只在已标定的前侧方位和开口轴附近筛；其余方位仍交给完整 IK，避免误杀未知布局。
REACH_RADIAL_ANGLE_DEG = np.array([55.0, 70.0, 85.0, 100.0, 115.0])
REACH_RADIAL_MAX_MM = np.array([449.4, 439.5, 433.0, 429.7, 423.1])
REACH_OPENING_DEG = 45.0
REACH_OPENING_TOL_DEG = float(os.getenv("WIRE_REACH_OPENING_TOL_DEG", "20.0"))
REACH_PREFILTER_TOL_MM = float(os.getenv("WIRE_REACH_PREFILTER_TOL_MM", "5.0"))
REACH_PREFILTER = os.getenv("WIRE_REACH_PREFILTER", "1") != "0"
if not 0 < GRIP_TARGET_N < GRIP_LIMIT_N:
    raise ValueError("WIRE_GRIP_TARGET_N must be positive and below WIRE_GRIP_LIMIT_N")
DROP_Z = 0.748           # pinch 比绳心高约18mm；落下后绳心≈0.730，不压进0.725桌垫
SLACK_MARGIN = float(os.getenv("WIRE_SLACK_MARGIN", "0.002"))
SLACK_TARGET = float(os.getenv("WIRE_SLACK_TARGET", "0.050"))
NEAR_WINDOW = float(os.getenv("WIRE_NEAR_WINDOW", "0.040"))
# 兜底选点时"富裕度算同一档"的容差：先取富裕度最好的一档，再在档内取离柱最近的。
SLACK_TIE = float(os.getenv("WIRE_SLACK_TIE", "0.010"))
# 兜底选点允许比"最近候选"再远多少。40mm(原 NEAR_WINDOW)太窄、常退化成窗口里
# 只剩一个候选；完全无上限又会跑到柱间去撞邻柱。取 90mm。
PICK_MAX_D = float(os.getenv("WIRE_PICK_MAX_D_MM", "90")) / 1000.0
ROUTED_PICK = os.getenv("WIRE_ROUTED_PICK", "1") != "0"
ROUTED_TARGET = float(os.getenv("WIRE_ROUTED_TARGET_MM", "70")) / 1000.0
POST_LOCAL_R = 0.060     # 同伦判据：柱邻域半径(判绳底高度只看这圈内的绳段)
                         # POST_TOP_Z 见文件上方(柱顶=桌面+柱高)；绳底须低于它才算落位
WIRE_RADIUS = 0.0045     # 绳半径(算绳底=绳心z - 半径)
PREFIX_LENGTH = 0.060
SEATED_THRESHOLD = 0.95
SIDE_MARGIN = 0.003
FLIP_STEP = np.deg2rad(5.0)
CROWN_LIFT = 0.020
PULL_STRETCH_LIMIT = 1.08
MAX_BILATERAL_CORRECTIONS = 64
WRAP_RHO_MIN = POST_RADIUS + WIRE_RADIUS + 0.0035  # 柱半径 + 绳半径 + 3.5mm间隙
GRIPPER_WRAP_RHO_MIN = float(os.getenv("WIRE_GRIPPER_WRAP_RHO_MIN", "0.040"))
GRIPPER_WRAP_RHO_MAX = float(os.getenv("WIRE_GRIPPER_WRAP_RHO_MAX", "0.065"))
if not WRAP_RHO_MIN <= GRIPPER_WRAP_RHO_MIN < GRIPPER_WRAP_RHO_MAX:
    raise ValueError(
        f"绕柱半径扫描区间非法: [{GRIPPER_WRAP_RHO_MIN}, {GRIPPER_WRAP_RHO_MAX}] "
        f"必须满足 WRAP_RHO_MIN({WRAP_RHO_MIN}) <= 下界 < 上界")
CROWN_CLEARANCE_MIN = float(os.getenv("WIRE_CROWN_CLEARANCE_MIN", "0.005"))
if not SIDE_MARGIN < CROWN_CLEARANCE_MIN <= WRAP_RHO_MIN:
    raise ValueError("WIRE_CROWN_CLEARANCE_MIN must be above SIDE_MARGIN and at most WRAP_RHO_MIN")


def _phase(viewer, value: str) -> None:
    if viewer is not None and hasattr(viewer, "phase"):
        viewer.phase = value


def _accept_sink_ik(q_sink, ctrl_now, error) -> bool:
    return error < 0.002 and np.max(np.abs(q_sink - ctrl_now)) <= MAX_SINK_JOINT_DELTA


def set_gripper_standoff(model, data, standoff: float) -> None:
    """Set all four guard half-extents without rebuilding the MuJoCo model."""
    if not 0.0 <= standoff <= 0.050:
        raise ValueError(f"gripper standoff out of range: {standoff}")
    for link, base in FINGER_GUARD_BASE.items():
        gid = W.name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"r_body_guard_{link}")
        if gid < 0:
            raise ValueError(f"missing finger guard: r_body_guard_{link}")
        model.geom_size[gid, :] = np.asarray(base, dtype=float) + standoff
    mujoco.mj_forward(model, data)


def choose_gripper_standoff(
    model, data, ctrl, name, post_xy, out_y, *,
    min_candidates: int = ADAPTIVE_MIN_CANDIDATES,
) -> tuple[float, int]:
    """Pick the largest collision margin that preserves feasible grasp choices."""
    tested = []
    chosen = None
    for standoff in ADAPTIVE_STANDOFFS:
        set_gripper_standoff(model, data, standoff)
        candidates, _, _, _ = find_route_candidates(
            model, data, ctrl, name, post_xy, out_y)
        count = len(candidates)
        tested.append((standoff, count))
        if count >= min_candidates:
            chosen = (standoff, count)
            break
    if chosen is None:
        # Keep the safest setting among the tested margins with the best
        # remaining choice count; zero candidates still fails closed below.
        chosen = max(tested, key=lambda item: (item[1], item[0]))
    standoff, count = chosen
    set_gripper_standoff(model, data, standoff)
    history = getattr(ctrl, "gripper_standoff_history", [])
    history.append({
        "post": name,
        "standoff_mm": standoff * 1000.0,
        "candidate_count": count,
        "tested": [{"standoff_mm": s * 1000.0, "candidate_count": n}
                   for s, n in tested],
    })
    ctrl.gripper_standoff_history = history
    ctrl.gripper_standoff_by_post = getattr(ctrl, "gripper_standoff_by_post", {})
    ctrl.gripper_standoff_by_post[name] = standoff
    print(f"[standoff] {name}: adaptive={standoff * 1000:.0f}mm "
          f"candidates={count} tested="
          + ",".join(f"{s * 1000:.0f}:{n}" for s, n in tested))
    return standoff, count


def _endpoint_slack(pts, arc, seg, targets):
    """候选抓点沿给定路点运动时，左右端各自最小剩余绳长。"""
    need_left = float(np.max(np.linalg.norm(targets - pts[0], axis=1)))
    need_right = float(np.max(np.linalg.norm(targets - pts[-1], axis=1)))
    return float(arc[seg] - need_left), float(arc[-1] - arc[seg] - need_right)


def _pick_slack(c):
    """候选排序用的富裕量(见 ROUTED_PICK)。"""
    return c[9] if ROUTED_PICK else min(c[5], c[6])


def _routed_slack(arc, seg, name):
    """抓 seg 绕 name 柱后，整条任务路由还剩多少绳（两侧取小）。

    `_endpoint_slack` 量的是"走这趟路点够不够"，它把左右两侧都当成从锚点拉出来的
    直线，因此完全不知道绳子最后还得绕开其余两根柱子。右柱那侧直线 408mm、实际
    贴柱走法 502mm，差出近 100mm —— 这就是选点一路偏高、右柱贴着 0 富裕跑的原因。
    两个 need 都是场景常数，所以本函数的富裕量只由 seg 序号决定，与绳子怎么摆无关。
    """
    need_left, need_right = ROUTED_NEED[name]
    return min(float(arc[seg]) - need_left,
               float(arc[-1] - arc[seg]) - need_right)


def _preflip_path(grasp_pos, post_xy, rho=WRAP_RHO_MIN, low_transport=False):
    """候选预筛和实际执行共用的运输、抬升、对跖翻越路点。"""
    radial = grasp_pos[:2] - post_xy
    direction = radial / max(np.linalg.norm(radial), 1e-9)
    cross_z = RIGHT_CROSS_Z if low_transport else CROSS_Z
    lift_heights = (POST_TOP_Z - 0.005, POST_TOP_Z + 0.015, cross_z)
    source = np.r_[post_xy + rho * direction, cross_z]
    targets, phases = [], []
    if low_transport:
        stage_xy = post_xy + POST_CLEAR * direction
        carry_z = max(float(grasp_pos[2]), 0.734)
        n = max(1, int(np.ceil(
            np.linalg.norm(stage_xy - grasp_pos[:2]) / 0.025)))
        targets.extend([
            np.r_[grasp_pos[:2] + (stage_xy - grasp_pos[:2]) * i / n, carry_z]
            for i in range(1, n + 1)
        ])
        phases.extend(["low_transport"] * n)
        targets.extend([np.r_[stage_xy, z] for z in lift_heights])
        phases.extend(["lift_near_post"] * len(lift_heights))
        targets.extend([
            np.r_[stage_xy + f * (source[:2] - stage_xy), cross_z]
            for f in (0.5, 1.0)
        ])
    else:
        targets.extend([np.r_[grasp_pos[:2], z] for z in lift_heights])
        phases.extend(["lift"] * len(lift_heights))
        targets.extend([
            np.r_[grasp_pos[:2] + f * (source[:2] - grasp_pos[:2]), cross_z]
            for f in (0.5, 1.0)
        ])
    phases.extend(["approach", "approach"])
    crown = np.array([
        np.r_[
            post_xy + rho * np.cos(np.pi * u) * direction,
            cross_z + CROWN_LIFT * np.sin(np.pi * u),
        ]
        for u in np.linspace(0.125, 1.0, 8)
    ])
    targets.extend(crown)
    phases.extend(["crown_flip"] * len(crown))
    descent = np.r_[crown[-1, :2], DROP_Z][None, :]
    targets.extend(descent)
    phases.append("nominal_descent")
    return np.asarray(targets), phases


def _post_force(m, d, detail=None) -> float:
    """夹爪顶柱子的总力(N)。>0 说明撞柱被顶住。

    detail 传入 list 时，把每个接触对 (名字, 力N, 穿深mm) 追加进去 —— 只报总力
    没法回答"到底哪个零件撞了哪根柱"，而这正是判断预筛为什么漏掉它的唯一线索。
    """
    tot = 0.0; f = np.zeros(6)
    for i in range(d.ncon):
        cc = d.contact[i]
        n1 = W.contact_object_name(m, cc, 0)
        n2 = W.contact_object_name(m, cc, 1)
        if "r_" in n1 + n2 and "post" in n1 + n2:
            mujoco.mj_contactForce(m, d, i, f)
            mag = float(np.linalg.norm(f[:3])); tot += mag
            if detail is not None:
                detail.append(f"{n1}<->{n2} {mag:.0f}N dist={cc.dist * 1000:.2f}mm")
    return tot


def _opening_yaw_deg(m, d, quat) -> float:
    """目标四元数对应的夹爪开口轴方位(无向轴，取 modulo 180°)。"""
    _, opening_tool = W.gripper_axes(m, d, W.WIRE_GRASP_ARM)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    opening = mat.reshape(3, 3) @ opening_tool
    return float(np.degrees(np.arctan2(opening[1], opening[0])))


GRASP_YAWS_DEG = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0)


def _yawed_grasp_frame(m, d, seg, yaw_deg=0.0):
    """原抓姿左乘世界 Z yaw；竖直进爪方向不变。"""
    pos, quat = W.wire_grasp_frame(m, d, seg)
    if yaw_deg:
        spin = np.zeros(4)
        mujoco.mju_axisAngle2Quat(
            spin, np.array([0.0, 0.0, 1.0]), float(np.radians(yaw_deg)))
        yawed = np.zeros(4)
        mujoco.mju_mulQuat(yawed, spin, quat)
        quat = yawed
    return pos, quat


def _yaw_limited_reach_reject(m, d, pos, quat) -> bool:
    """筛掉已标定方位上明显越过姿态受限可达边界的抓点。"""
    if not REACH_PREFILTER:
        return False
    opening_yaw = _opening_yaw_deg(m, d, quat)
    yaw_delta = ((opening_yaw - REACH_OPENING_DEG + 90.0) % 180.0) - 90.0
    if abs(yaw_delta) > REACH_OPENING_TOL_DEG:
        return False
    base_id = W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_robot_base")
    base_xy = d.xpos[base_id][:2]
    delta = pos[:2] - base_xy
    radial_deg = abs(float(np.degrees(np.arctan2(delta[1], delta[0]))))
    if not (REACH_RADIAL_ANGLE_DEG[0] <= radial_deg <= REACH_RADIAL_ANGLE_DEG[-1]):
        return False
    radius_mm = float(np.linalg.norm(delta) * 1000.0)
    limit_mm = float(np.interp(radial_deg, REACH_RADIAL_ANGLE_DEG, REACH_RADIAL_MAX_MM))
    return radius_mm > limit_mm + REACH_PREFILTER_TOL_MM


def graspable(m, d, ik, kw, seg, aggressive=False, yaw_deg=0.0):
    """纯运动学判断一个抓点能不能抓(全 mj_forward，不真抓)。返回 (可抓?, grasp_z, 离柱mm)。

    默认保守预筛；aggressive 仅跳过局部翘曲和悬空高度两项，
    其余 IK、柱距、精确碰撞、指垫几何检查仍是硬约束。
    """
    pos, quat = _yawed_grasp_frame(m, d, seg, yaw_deg)
    if not aggressive:
        local = np.array([d.xpos[W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")]
                          for i in range(max(0, seg - 2), min(W.WIRE_COUNT_SEG, seg + 3))])
        if np.ptp(local[:, 2]) > 0.006:
            return False, 0.0, 0.0, "local_shape", None
        if pos[2] > 0.732:
            return False, 0.0, 0.0, "off_table", None
    dmin = min(np.linalg.norm(pos[:2] - p) for p in ALL_POSTS)
    if _yaw_limited_reach_reject(m, d, pos, quat):
        return False, 0.0, dmin * 1000, "yaw_reach", None
    seed = d.qpos[ik.qadr].copy()
    reason = "no_vertical_window"
    for z_offset in (GRASP_Z_OFFSET, 0.016, 0.014, 0.012):
        target = pos.copy(); target[2] += z_offset
        q, e = ik.solve(d, target, q_seed=seed, target_quat=quat, **kw)
        if e >= GRASP_IK_TOL:
            reason = "ik"; continue
        pre = target.copy(); pre[2] += PREGRASP_LIFT_DZ
        q_pre, e_pre = ik.solve(d, pre, q_seed=q, target_quat=quat, **kw)
        if e_pre >= PREGRASP_IK_TOL:
            reason = "pregrasp_ik"; continue
        pre_hit = W.gripper_collides(m, d, ik, q_pre)
        if pre_hit is not None:
            reason = "pregrasp_collision:" + pre_hit.split()[0]; continue
        marg = np.min(np.abs(q[:, None] - ik.qrange), axis=1).min() if ik.qrange.ndim == 2 else 1.0
        if marg < JOINT_MARGIN_MIN:
            reason = "joint_margin"; continue
        hit = W.gripper_collides(m, d, ik, q)
        if hit is not None:
            reason = "collision:" + hit.split()[0]; continue
        work = mujoco.MjData(m); work.qpos[:] = d.qpos; work.qpos[ik.qadr] = q
        mujoco.mj_forward(m, work)
        padz = W.gripper_pad_bottom_z(m, work)
        if max(padz, TABLE_CLEAR_Z) <= pos[2] + 0.0045:
            descent_hit = _grasp_descent_collision(m, d, ik, kw, q, quat)
            if descent_hit is not None:
                reason = "descent_collision:" + descent_hit.split()[0]
                continue
            return True, pos[2], dmin * 1000, "ok", z_offset
    return False, 0.0, dmin * 1000, reason, None


def _grasp_descent_collision(m, d, ik, kw, q, quat):
    """静态扫过真实抓取还会追加的逐毫米下降，返回首个碰撞。"""
    work = mujoco.MjData(m)
    work.qpos[:] = d.qpos
    work.qpos[ik.qadr] = q
    mujoco.mj_forward(m, work)
    q_seed = q
    for _ in range(40):
        remaining = W.gripper_pad_bottom_z(m, work) - GRASP_TABLE_CLEAR_Z
        if remaining <= 0.0005:
            return None
        target = work.site_xpos[ik.site_id].copy()
        target[2] -= min(0.001, remaining)
        q_seed, e = ik.solve(
            work, target, q_seed=q_seed, target_quat=quat, **kw)
        if e >= 0.002:
            return f"descent_ik_error={e * 1000:.1f}mm"
        hit = W.gripper_collides(m, work, ik, q_seed)
        if hit is not None:
            return hit
        work.qpos[ik.qadr] = q_seed
        mujoco.mj_forward(m, work)
    return "descent_budget"


def graspable_with_yaw(m, d, ik, kw, seg, aggressive=False, accept_yaw=None):
    """优先原姿态，仅在硬门失败时逐级使用 ±30° 旋转余量。"""
    first = None
    blocked = None
    for yaw_deg in GRASP_YAWS_DEG:
        result = graspable(m, d, ik, kw, seg, aggressive, yaw_deg)
        first = result if first is None else first
        if result[0]:
            if accept_yaw is None or accept_yaw(yaw_deg, result[4]):
                return (*result, yaw_deg)
            blocked = result
    if blocked is not None:
        return False, blocked[1], blocked[2], "transport_yaw_collision", blocked[4], 0.0
    return (*first, 0.0)


def firm_grasp(m, d, ctrl, sensors, seg, z_offset, yaw_deg=0.0, viewer=None) -> bool:
    """抓取，分步、每步【等到位再进行下一步】(不靠猜时长)：
        1. 移到预抓取位(绳上方约4cm)         等到位
        2. 竖直下降到抓取高度               等到位；下降中撞柱则放弃
        3. 合爪                            等力稳
        4. 验证夹住(力>1N)                 没夹住→报失败
    """
    ik = ctrl.ik
    kw = dict(iters=4000, tol=1e-5, damping=0.02, max_step=0.05, rot_weight=0.5)
    # 先解最终抓姿，再以它为 seed 反解正上方预抓姿：同一解支竖直下降，避免斜扫把绳推开。
    pos, quat = _yawed_grasp_frame(m, d, seg, yaw_deg)
    target = pos.copy(); target[2] += z_offset
    q_grasp, _ = ik.solve(d, target,
                          q_seed=d.qpos[ik.qadr].copy(), target_quat=quat, **kw)
    pre = target.copy(); pre[2] += PREGRASP_LIFT_DZ
    q_pre, e_pre = ik.solve(d, pre, q_seed=q_grasp, target_quat=quat, **kw)
    if e_pre >= PREGRASP_IK_TOL:
        print(f"    [grasp] seg{seg} 预抓位不可达 {e_pre*1000:.1f}mm"); return False
    ctrl.set_gripper(W.PREGRASP_GRIP, 0.3, viewer)
    ctrl.move_arm_to(q_pre, 0.8, settle=0.1, viewer=viewer)
    ctrl.move_arm_to(q_grasp, 0.8, settle=0.6, viewer=viewer)
    descend_budget = min(40, 4 + int(np.ceil(
        max(0.0, W.gripper_pad_bottom_z(m, d) - GRASP_TABLE_CLEAR_Z) / 0.001)))
    for descend_step in range(descend_budget):
        pad_bottom = W.gripper_pad_bottom_z(m, d)
        wire_center = W.wire_grasp_frame(m, d, seg)[0]
        dz = max(0.0, pad_bottom - GRASP_TABLE_CLEAR_Z)
        # 到达下端桌面安全距离后宁可保留亚毫米 XY 误差，也不能再往下挤。
        if pad_bottom <= GRASP_TABLE_CLEAR_Z + 0.0005:
            break
        aim = wire_center[:2].copy()
        off = aim - pos[:2]
        off_norm = float(np.linalg.norm(off))
        if off_norm > GRASP_REAIM_MAX:
            aim = pos[:2] + off * (GRASP_REAIM_MAX / off_norm)
        target[:2] = aim
        corrected = d.site_xpos[ik.site_id].copy()
        corrected[:2] = target[:2]
        corrected[2] -= min(0.001, dz)
        q_grasp, e_raise = ik.solve(d, corrected, q_seed=d.qpos[ik.qadr].copy(),
                                    target_quat=quat, **kw)
        print(f"    [grasp-descend] step={descend_step} pad={pad_bottom:.4f} "
              f"wire={wire_center[2]:.4f} "
              f"reaim={np.linalg.norm(target[:2] - pos[:2])*1000:.1f}mm "
              f"xyerr={np.linalg.norm(d.site_xpos[ik.site_id, :2] - target[:2])*1000:.1f}mm "
              f"ik={e_raise*1000:.1f}mm")
        if e_raise >= 0.002:
            print(f"    [grasp] seg{seg} 末段下降不可达 {e_raise*1000:.1f}mm"); return False
        ctrl.move_arm_to(q_grasp, 0.20, settle=0.05, viewer=viewer)
    else:
        print(f"    [grasp] seg{seg} 末段下降未到位(预算 {descend_budget} 步)"); return False
    hits = []
    pf = _post_force(m, d, hits)
    pre_wire = W.wire_grasp_frame(m, d, seg)[0]
    pre_xyerr = np.linalg.norm(d.site_xpos[ik.site_id, :2] - pre_wire[:2])
    target_xyerr = np.linalg.norm(d.site_xpos[ik.site_id, :2] - target[:2])
    wire_shift = np.linalg.norm(pre_wire[:2] - pos[:2])
    qerr = np.max(np.abs(d.qpos[ik.qadr] - q_grasp))
    if pf > 5.0:                                       # 下爪撞柱 → 放弃(上层换点)
        # 预筛用的是同一个 gripper_collides；这里回问一遍它在"现在这个位姿"上怎么说。
        # 它说 None 而实际有 pf N 的接触 => 漏检不是选点选歪，是判据本身看不见。
        verdict = W.gripper_collides(m, d, ik, d.qpos[ik.qadr].copy())
        print(f"    [grasp] seg{seg} 撞柱 {pf:.0f}N  " + "; ".join(hits)
              + f"  | gripper_collides={verdict}")
        return False
    def sink(k):
        if k % 10:
            return
        pad_bottom = W.gripper_pad_bottom_z(m, d)
        if pad_bottom <= GRASP_TABLE_CLEAR_Z + 0.0002:
            return
        tgt = d.site_xpos[ik.site_id].copy()
        tgt[:2] = target[:2]                    # 合爪期间 XY 同样锁死在抓点
        tgt[2] -= min(0.0005, pad_bottom - GRASP_TABLE_CLEAR_Z)
        q_sink, e_sink = ik.solve(d, tgt, q_seed=d.qpos[ik.qadr].copy(),
                                  target_quat=quat, iters=200, tol=1e-5,
                                  damping=0.02, max_step=0.05, rot_weight=0.5)
        ctrl_now = np.array([d.ctrl[a] for a in ctrl.arm_act])
        if _accept_sink_ik(q_sink, ctrl_now, e_sink):
            for act, qq in zip(ctrl.arm_act, q_sink):
                d.ctrl[act] = qq

    if not sensors:
        raise RuntimeError("FLEX production grasp requires tactile sensors")
    closed_force, _ = W.tactile_close(
        ctrl, m, d, sensors, viewer=viewer,
        target=GRIP_TARGET_N, limit=GRIP_LIMIT_N, max_time=2.0, on_step=sink)
    if closed_force < 1.0:
        print(f"    [grasp] seg{seg} 触觉接触较弱 {closed_force:.2f}N，进入运输档后再验夹持")
    # 保持闭环得到的命令，不再做第二次闭合。
    W.hold_steps(m, d, 0.3, viewer=viewer)
    gf, tactile_sides = W.tactile_wire_force(m, d, sensors)
    split = {"L": 0.0, "R": 0.0}
    contact_force = np.zeros(6)
    for ci in range(d.ncon):
        cc = d.contact[ci]
        pair = W.contact_object_name(m, cc, 0) + "|" + W.contact_object_name(m, cc, 1)
        for side in split:
            if (f"r_pad_flex_{side}" in pair or f"r_padbox_{side}" in pair
                    or f"r_padsph_{side}" in pair
                    or f"r_grip_{side}" in pair) and "wire_c" in pair:
                mujoco.mj_contactForce(m, d, ci, contact_force)
                split[side] += float(np.linalg.norm(contact_force[:3]))
    pinz = float(d.site_xpos[ik.site_id][2])
    pad_bottom = W.gripper_pad_bottom_z(m, d)
    wire_pos = W.wire_grasp_frame(m, d, seg)[0]
    xyerr = np.linalg.norm(d.site_xpos[ik.site_id, :2] - wire_pos[:2])
    # 【合爪后】复验指垫跨没跨过绳心。graspable 那条"指垫底<=绳顶"是合爪【前】用张开的
    # 夹爪算的，合爪抬 3.5mm 之后就不成立了。跨心是夹住圆柱的必要条件。
    straddle = pad_bottom - wire_pos[2]
    print(f"    [grasp] seg{seg} post={pf:.1f}N pinch_z={pinz:.4f} "
          f"pad_bottom={pad_bottom:.4f} wire_center={wire_pos[2]:.4f} "
          f"指垫底-绳心={straddle*1000:+.1f}mm(须<0) "
          f"xyerr={pre_xyerr*1000:.1f}->{xyerr*1000:.1f}mm "
          f"target_xyerr={target_xyerr*1000:.1f}mm wire_shift={wire_shift*1000:.1f}mm "
          f"qerr={qerr:.3f}rad grip={gf:.1f}N split={split}")
    overload = max(tactile_sides) > MAX_GRIP_CONTACT_N
    grasped = (closed_force >= 1.0 and min(tactile_sides) > GRIP_PRESENT_N
               and not overload and straddle < 0.0)
    if not grasped:
        if straddle >= 0.0:
            print(f"    [grasp] seg{seg} 指垫底在绳心之上 {straddle*1000:+.1f}mm，"
                  f"合爪会把绳往下挤而不是夹住，拒绝起升")
        if overload:
            print(f"    [grasp] seg{seg} 单侧taxel过载 {max(tactile_sides):.1f}N，拒绝起升")
        print(f"    [grasp] seg{seg} 夹空: 命令={target[2]:.4f} 差={(pinz-target[2])*1000:+.0f}mm")
        # 夹空后就地张开会把更宽的手指怼向刚失败的东西；退到 PREGRASP_GRIP 即可松开绳子。
        ctrl.set_gripper(W.PREGRASP_GRIP, 0.2, viewer)
        ctrl.move_arm_to(q_pre, 0.5, settle=0.3, viewer=viewer)
    return grasped


def recover_after_failure(m, d, ctrl, viewer=None) -> None:
    """A failed grasp must not retry from a loaded flex-contact state.

    Retract to q_reset FIRST, THEN release the gripper -- not the other way
    round. Opening while still parked at the failed candidate's position
    serves no purpose (nothing needs the gripper open there, firm_grasp resets
    it to PREGRASP_GRIP itself at the start of the next attempt) and, worse,
    widens the fingers right next to whatever the grasp just failed against
    (e.g. a post), producing a second, avoidable contact on top of the first.
    """
    _phase(viewer, "recover")
    ctrl.move_arm_to(ctrl.q_reset, 1.2, settle=0.8, viewer=viewer)
    ctrl.set_gripper(W.PREGRASP_GRIP, 0.3, viewer)
    W.hold_steps(m, d, 0.6, viewer=viewer)


def _wire_points(m, d):
    return np.array([
        d.xpos[W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")].copy()
        for i in range(W.WIRE_COUNT_SEG)
    ])


def _polyline_top_hang(points, post_xy):
    """绳中心线同时位于柱顶圆盘内、柱顶上方的精确弧长。"""
    hang = 0.0
    radius = POST_RADIUS + WIRE_RADIUS + 0.004
    z_min = POST_TOP_Z + WIRE_RADIUS - 0.002
    for a, b in zip(points[:-1], points[1:]):
        edge = b - a
        edge_len = float(np.linalg.norm(edge))
        q = a[:2] - post_xy
        aa = float(edge[:2] @ edge[:2])
        bb = 2.0 * float(q @ edge[:2])
        cc = float(q @ q) - radius * radius
        if aa < 1e-12:
            if cc >= 0.0:
                continue
            lo, hi = 0.0, 1.0
        else:
            disc = bb * bb - 4.0 * aa * cc
            if disc <= 0.0:
                continue
            root = np.sqrt(disc)
            lo = max(0.0, (-bb - root) / (2.0 * aa))
            hi = min(1.0, (-bb + root) / (2.0 * aa))
        dz = float(edge[2])
        if abs(dz) < 1e-12:
            if a[2] <= z_min:
                continue
        elif dz > 0.0:
            lo = max(lo, (z_min - a[2]) / dz)
        else:
            hi = min(hi, (z_min - a[2]) / dz)
        if hi > lo:
            hang += (hi - lo) * edge_len
    return hang


def _branch_state(points, post_xy, target_sign):
    """从抓点向一侧连续进入目标侧的前沿比例，以及该侧全部柱顶挂绳长度。"""
    front = traversed = 0.0
    advancing = True
    for a, b in zip(points[:-1], points[1:]):
        edge = b - a
        edge_len = float(np.linalg.norm(edge))
        if edge_len < 1e-9 or traversed >= PREFIX_LENGTH:
            continue
        used = min(edge_len, PREFIX_LENGTH - traversed)
        t_end = used / edge_len
        bb = a + t_end * edge
        da = target_sign * (a[1] - post_xy[1]) - SIDE_MARGIN
        db = target_sign * (bb[1] - post_xy[1]) - SIDE_MARGIN
        if advancing and da > 0:
            if db > 0:
                front += used
            else:
                front += used * da / max(da - db, 1e-9)
                advancing = False
        else:
            advancing = False

        traversed += used
    return (front / max(min(PREFIX_LENGTH, traversed), 1e-9),
            _polyline_top_hang(points, post_xy))


def _bilateral_state(m, d, seg, post_xy, out_y):
    pts = _wire_points(m, d)
    target_sign = float(np.sign(out_y - post_xy[1]))
    left = pts[:seg + 1][::-1]
    right = pts[seg:]
    left_ratio, left_hang = _branch_state(left, post_xy, target_sign)
    right_ratio, right_hang = _branch_state(right, post_xy, target_sign)
    return left_ratio, right_ratio, left_hang, right_hang


def _all_top_hang_length(m, d, post_xy):
    """整条绳与当前柱顶圆盘相交的总绳长。"""
    return _polyline_top_hang(_wire_points(m, d), post_xy)


def _wire_edge_lengths(m, d):
    return np.linalg.norm(np.diff(_wire_points(m, d), axis=0), axis=1)


def find_route_candidates(m, d, ctrl, name, post_xy, out_y, first_moving_seg=None):
    """静态计算指定柱的可行抓点；不执行抓取或改变绳子状态。"""
    ik = ctrl.ik
    kw = dict(iters=4000, tol=1e-5, damping=0.02, max_step=0.05, rot_weight=0.5)
    pts = np.array([d.xpos[W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")].copy()
                    for i in range(W.WIRE_COUNT_SEG)])
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    if first_moving_seg is None:
        completed = [segments[-1] for segments in ctrl.grasp_segments.values() if segments]
        first_moving_seg = max(completed, default=5) + 1
    cands, rejected, aggressive = [], {}, False
    for aggressive in (False, True):
        rejected = {}
        for seg in range(first_moving_seg, W.WIRE_COUNT_SEG - 2):
            accept_yaw = None
            if name == "右柱":
                accept_yaw = lambda yaw, z_offset: _low_transport_yaw_clear(
                    m, d, ik, kw, seg, z_offset, yaw, post_xy)
            ok, z, clear, reason, z_offset, yaw_deg = graspable_with_yaw(
                m, d, ik, kw, seg, aggressive=aggressive, accept_yaw=accept_yaw)
            rejected[reason] = rejected.get(reason, 0) + (not ok)
            if ok:
                if clear < POST_CLEAR * 1000.0:
                    rejected["post_clearance"] = rejected.get("post_clearance", 0) + 1
                    continue
                pos, _ = W.wire_grasp_frame(m, d, seg)
                nonlocal_pts = pts[np.abs(np.arange(len(pts)) - seg) > 4]
                wire_clearance = float(np.min(np.linalg.norm(
                    nonlocal_pts[:, :2] - pos[:2], axis=1)))
                if wire_clearance < GRASP_WIRE_CLEARANCE:
                    rejected["wire_clutter"] = rejected.get("wire_clutter", 0) + 1
                    continue
                grasp_rel = pos[:2] - post_xy
                grasp_r = float(np.linalg.norm(grasp_rel))
                target_sign = float(np.sign(out_y - post_xy[1]))
                if (grasp_r < 1e-6
                        or target_sign * (-grasp_rel[1] / grasp_r)
                        <= SIDE_MARGIN / WRAP_RHO_MIN):
                    rejected["antipode_not_target_side"] = (
                        rejected.get("antipode_not_target_side", 0) + 1)
                    continue
                crown_clearance = float(
                    WRAP_RHO_MIN * target_sign * (-grasp_rel[1] / grasp_r))
                if crown_clearance < CROWN_CLEARANCE_MIN:
                    rejected["crown_clearance"] = rejected.get("crown_clearance", 0) + 1
                    continue
                planned_targets, _ = _preflip_path(
                    pos, post_xy, low_transport=(name == "右柱"))
                slack_left, slack_right = _endpoint_slack(
                    pts, arc, seg, planned_targets)
                if min(slack_left, slack_right) < SLACK_MARGIN:
                    rejected["slack_path"] = rejected.get("slack_path", 0) + 1
                    continue
                dist_to_target = float(np.linalg.norm(pos[:2] - post_xy))
                other_post_distance = min(
                    float(np.linalg.norm(pos[:2] - other_post))
                    for other_post in ALL_POSTS
                    if np.linalg.norm(other_post - post_xy) > 1e-6)
                cands.append((seg, dist_to_target, z, clear, z_offset,
                              slack_left, slack_right, crown_clearance, wire_clearance,
                              _routed_slack(arc, seg, name), yaw_deg,
                              other_post_distance))
        if cands:
            break
    # 升序：cands[0] 是下游 reach 窗口和两处 assert 的参照点，别动。
    # 真正的选择偏好放在 pool 的排序键上(见 execute() 里的中位选择)。
    cands.sort(key=lambda c: c[1])
    return cands, rejected, aggressive, pts


def _low_transport_yaw_clear(m, d, ik, kw, seg, z_offset, yaw_deg, post_xy):
    """用实际径向外扩规则预检右柱低空运输；不改变真实状态。"""
    pos, quat = _yawed_grasp_frame(m, d, seg, yaw_deg)
    start = pos.copy()
    start[2] += z_offset
    q_seed, e = ik.solve(
        d, start, q_seed=d.qpos[ik.qadr].copy(), target_quat=quat, **kw)
    if e >= 0.01:
        return False
    targets, phases = _preflip_path(start, post_xy, low_transport=True)
    for target, phase in zip(targets, phases):
        if phase != "low_transport":
            break
        radial = target[:2] - post_xy
        radius = float(np.linalg.norm(radial))
        for extra in np.arange(0.0, 0.031, 0.002):
            point = target.copy()
            point[:2] = post_xy + (radius + extra) * radial / max(radius, 1e-9)
            q, e = ik.solve(d, point, q_seed=q_seed, target_quat=quat, **kw)
            if e < 0.01 and W.gripper_collides(m, d, ik, q) is None:
                q_seed = q
                break
        else:
            return False
    return True


def _wire_internal_force(m, d, seg):
    """绳段通过关节受到的内力(世界系, N)。cfrc_int 需要 mj_rnePostConstraint 先填。"""
    mujoco.mj_rnePostConstraint(m, d)
    bid = W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{int(seg):03d}")
    return np.asarray(d.cfrc_int[bid][3:6], dtype=np.float64)


def _rope_follows_lift(m, d, ctrl, q_goal, wire_bodies, steps):
    """虚拟抬升：按真实速率把臂驱向 q_goal 走 steps 步，返回(绳子抬升量, 末端抬升量) 单位 m。

    完整拷贝 qpos/qvel/act/ctrl/time —— 只拷 qpos 会丢掉绳子当前的速度，判据就不准。
    线性插值(不用 ease)：ease 起步太慢，150 步内末端几乎不动，测不出东西。
    """
    work = mujoco.MjData(m)
    work.qpos[:] = d.qpos
    work.qvel[:] = d.qvel
    if m.na:
        work.act[:] = d.act
    work.ctrl[:] = d.ctrl
    work.time = d.time
    mujoco.mj_forward(m, work)
    site = ctrl.ik.site_id
    ee0 = work.site_xpos[site].copy()
    before = np.array([work.xpos[b].copy() for b in wire_bodies])
    near = np.linalg.norm(before - ee0, axis=1) < 0.10
    if not near.any():
        return 0.0, 0.0
    q_start = np.array([work.ctrl[a] for a in ctrl.arm_act])
    q_goal = np.asarray(q_goal, dtype=float)
    n_full = max(1, int(WITHDRAW_SECONDS / ctrl.dt))
    for k in range(min(int(steps), n_full)):
        q = q_start + (k + 1) / n_full * (q_goal - q_start)
        for act, qi in zip(ctrl.arm_act, q):
            work.ctrl[act] = qi
        mujoco.mj_step(m, work)
    after = np.array([work.xpos[b].copy() for b in wire_bodies])
    return float(np.max((after - before)[near][:, 2])), \
        float(work.site_xpos[site][2] - ee0[2])


def route_one(m, d, ctrl, name, post_xy, out_y, viewer=None, rng=None,
              adaptive_standoff: bool = False) -> bool:
    """从近柱可行候选中取一点，完成一次状态闭环绕柱。"""
    ik = ctrl.ik
    ctrl.failure_reason = ""
    kw = dict(iters=4000, tol=1e-5, damping=0.02, max_step=0.05, rot_weight=0.5)
    sensors = W.build_tactile_sensors(m, d, W.TACTILE_CONFIGS)
    if adaptive_standoff:
        by_post = getattr(ctrl, "gripper_standoff_by_post", {})
        if name in by_post:
            set_gripper_standoff(m, d, by_post[name])
        else:
            choose_gripper_standoff(m, d, ctrl, name, post_xy, out_y)
    _phase(viewer, f"{name}:prepare")
    ctrl.set_gripper(W.PREGRASP_GRIP, 0.3, viewer)
    _phase(viewer, f"{name}:settle")
    W.hold_steps(m, d, 0.6, viewer=viewer)
    cands, rejected, aggressive, pts = find_route_candidates(
        m, d, ctrl, name, post_xy, out_y)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    if not cands:
        zs = pts[:, 2]
        print(f"[route] {name}: 预筛后无可抓点 reject={rejected} "
              f"wire_z(min/med/max)={zs.min():.4f}/{np.median(zs):.4f}/{zs.max():.4f} "
              f"桌面下={int(np.sum(zs < 0.725))}/{len(zs)}")
        ctrl.failure_reason = "no_feasible_grasp"; return False
    if aggressive:
        print(f"[route] {name}: 严格候选为空，启用激进候选（仅放宽高度，IK/碰撞/柱距/松弛仍检查）")
    print(f"[route] {name}: 候选 " + ", ".join(
        f"seg{c[0]} z={c[2]:.4f} d={c[1]*1000:.0f}mm dz={c[4]*1000:.0f}mm "
        f"slack={c[5]*1000:.0f}/{c[6]*1000:.0f}mm routed={c[9]*1000:.0f}mm "
        f"crown={c[7]*1000:.1f}mm wire_clear={c[8]*1000:.0f}mm "
        f"other_post={c[11]*1000:.0f}mm"
        for c in cands[:6]))
    seg = None
    near = [c for c in cands if c[1] <= cands[0][1] + NEAR_WINDOW]
    target = ROUTED_TARGET if ROUTED_PICK else SLACK_TARGET
    good = [c for c in near if _pick_slack(c) >= target]
    if good:
        eligible = good
    else:
        # 没有候选够得上目标富裕：退回原行为(窗口内按富裕排序)，保底不比改前差
        print(f"[route] {name}: 无候选达到目标富裕 {target*1000:.0f}mm，"
              f"最好 {max(_pick_slack(c) for c in cands)*1000:.0f}mm")
        reach = [c for c in cands if c[1] <= cands[0][1] + PICK_MAX_D] or cands[:1]
        eligible = reach
    best_slack = max(_pick_slack(c) for c in eligible)
    top = [c for c in eligible if _pick_slack(c) >= best_slack - SLACK_TIE]
    # 档内不再按 c[1] 升序(=最贴柱)。POST_CLEAR(57mm) 只是下限,升序会把选择顶到
    # 下限上;叠加 gripper_collides 对 guard 的 0.3mm 容差(注释自述"漏检确实存在"),
    # 右柱这种姿态余量最小的位置就撞:1747 条已采数据 122 条力越限,右柱 78/左柱 0。
    # 但取最远同样极端 —— 会丢绕柱几何、更容易顶到可达边界(上面注释记过离柱 218mm
    # 直接撞中柱、成功率 52%->4%)。改成取中位,失败时由中间向两侧退让。
    _tier_d = sorted(c[1] for c in top)
    _median_d = _tier_d[len(_tier_d) // 2]
    pool = sorted(top, key=lambda c: (-c[11], abs(c[1] - _median_d), c[1], -c[8]))
    # VTLA 只收单次专家动作：物理执行失败后换点重抓会把失败动作混进同一视频。
    # “脱手但拓扑已形成”的例外由 run_expert.execute() 在柱级判定并记录 warning。
    trials = pool[:1]
    # good 分支仍限制在近窗口内；兜底分支按富裕度优先，允许走出窗口(见上方注释)。
    assert not good or trials[0][1] <= cands[0][1] + NEAR_WINDOW + 1e-9
    assert _pick_slack(trials[0]) >= best_slack - SLACK_TIE - 1e-9
    for cand in trials:
        trial = cand[0]
        yaw_deg = cand[10]
        ok, _, _, _, z_offset = graspable(
            m, d, ik, kw, trial, aggressive=aggressive,
            yaw_deg=yaw_deg)  # 上一次试抓可能轻推了绳，重新检查当前状态
        if not ok:
            continue
        print(f"[route] {name}: 试抓 seg{trial} z={cand[2]:.4f} "
              f"离柱={cand[1]*1000:.0f}mm "
              f"离其他柱={cand[11]*1000:.0f}mm "
              f"双侧富裕={min(cand[5], cand[6])*1000:.0f}mm "
              f"routed富裕={cand[9]*1000:.0f}mm yaw={yaw_deg:+.0f}°")
        _phase(viewer, f"{name}:grasp")
        if firm_grasp(m, d, ctrl, sensors, trial, z_offset, yaw_deg, viewer):
            seg = trial
            break
        print(f"[route] {name} seg{trial}: 物理抓失败")
    if seg is None:
        ctrl.failure_reason = "grasp_failed"
        print(f"[route] {name}: 候选均未物理抓住"); return False
    ctrl.grasp_segments.setdefault(name, []).append(int(seg))
    wire_id = W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{seg:03d}")
    pull_reference_edges = _wire_edge_lengths(m, d)
    carry_quat = np.zeros(4)
    mujoco.mju_mat2Quat(carry_quat, d.site_xmat[ik.site_id])
    carry_force = [W.tactile_wire_force(m, d, sensors)[0]]
    carry_tactile_every = max(1, int(round(1.0 / (CARRY_TACTILE_HZ * ctrl.dt))))
    carry_rate_scale = CARRY_CONTROL_REF_HZ / CARRY_TACTILE_HZ
    avail_left = float(arc[seg])
    avail_right = float(arc[-1] - arc[seg])
    max_need_left = 0.0
    max_need_right = 0.0

    def maintain_grip(k):
        """运输中继续用 taxel 闭环，避免落绳时接触卸载后直接脱手。"""
        if k % carry_tactile_every:
            return
        raw = W.tactile_wire_force(m, d, sensors)[0]
        carry_force[0] = 0.8 * carry_force[0] + 0.2 * raw
        err = GRIP_TARGET_N - carry_force[0]
        step = (0.15 * carry_rate_scale if raw < 0.5 * GRIP_TARGET_N else
                -0.5 * carry_rate_scale if carry_force[0] > GRIP_LIMIT_N else
                float(np.clip(0.02 * err, -0.05, 0.05)) * carry_rate_scale)
        act = ctrl.grip_act
        d.ctrl[act] = float(np.clip(d.ctrl[act] + step, W.PREGRASP_GRIP, W.GRASP_GRIP))

    start_xyz = d.site_xpos[ik.site_id].copy()
    rel = start_xyz[:2] - post_xy
    grasp_direction = rel / max(np.linalg.norm(rel), 1e-9)
    def move_target(tgt, phase, collision_check=False, q_override=None):
        nonlocal max_need_left, max_need_right
        _phase(viewer, f"{name}:{phase}")
        # 只保留两个量：真实已执行路点中，分别离左右端点最远的距离。
        next_need_left = max(max_need_left, float(np.linalg.norm(tgt - pts[0])))
        next_need_right = max(max_need_right, float(np.linalg.norm(tgt - pts[-1])))
        slack_left = avail_left - next_need_left
        slack_right = avail_right - next_need_right
        if min(slack_left, slack_right) < SLACK_MARGIN:
            ctrl.failure_reason = "insufficient_path_slack"
            print(f"[route] {name}: {phase} 路点绳长不足 "
                  f"L/R={slack_left*1000:.0f}/{slack_right*1000:.0f}mm")
            return False
        if q_override is None:
            q, e = ik.solve(d, np.array(tgt), q_seed=d.qpos[ik.qadr].copy(),
                            target_quat=carry_quat, **kw)
        else:
            q, e = np.asarray(q_override), 0.0
        if e >= 0.01:
            ctrl.failure_reason = "waypoint_ik"
            print(f"[route] {name}: target={np.round(tgt, 3)} IK失败 {e*1000:.1f}mm")
            return False
        collision = W.gripper_collides(m, d, ik, q) if collision_check else None
        expanded = 0.0
        # 加 "transport"：waypoint_collision 23 条 100% 出在右柱的 low_transport 相位，
        # 其中 21 条是 post_right<->r_body_guard_link1(穿深 1.6~9.6mm) —— 撞的是目标柱
        # 自己，而这个相位偏偏不在自救白名单里，撞了就直接放弃，连躲都不躲。
        # 径向外扩的方向就是"离柱更远"，对这个相位安全。
        can_expand = q_override is None and any(
            token in phase for token in ("spiral", "pull_", "lower_", "transport"))
        while collision is not None and can_expand and expanded < 0.030:
            radial = tgt[:2] - post_xy
            radius = float(np.linalg.norm(radial))
            tgt[:2] = post_xy + (radius + 0.002) * radial / max(radius, 1e-9)
            expanded += 0.002
            next_need_left = max(
                max_need_left, float(np.linalg.norm(tgt - pts[0])))
            next_need_right = max(
                max_need_right, float(np.linalg.norm(tgt - pts[-1])))
            slack_left = avail_left - next_need_left
            slack_right = avail_right - next_need_right
            if min(slack_left, slack_right) < SLACK_MARGIN:
                ctrl.failure_reason = "insufficient_path_slack"
                return False
            q, e = ik.solve(
                d, np.array(tgt), q_seed=d.qpos[ik.qadr].copy(),
                target_quat=carry_quat, **kw)
            if e >= 0.01:
                ctrl.failure_reason = "waypoint_ik"
                return False
            collision = W.gripper_collides(m, d, ik, q)
        if collision is not None:
            ctrl.failure_reason = "waypoint_collision"
            print(f"[route] {name}: {phase} 碰撞 {collision}")
            return False
        if expanded:
            print(f"    [{phase}] collision radius +{expanded*1000:.0f}mm")
        move_seconds = (WRAP_MOVE_SECONDS if
                        "flip" in phase or "tangent" in phase or "spiral" in phase
                        else CARRY_MOVE_SECONDS)
        ctrl.move_arm_to(q, move_seconds, settle=0.0, viewer=viewer, linear=True,
                         on_step=maintain_grip)
        if W.tactile_wire_force(m, d, sensors)[0] <= 1.0:
            ctrl.failure_reason = "lost_grip"
            return False
        max_need_left, max_need_right = next_need_left, next_need_right
        return True

    # 找到源侧、目标侧都可达的最小半径；主动作在竖直平面翻过柱冠，
    # 不再要求先沿桌面水平绕出固定 winding。
    target_sign = float(np.sign(out_y - post_xy[1]))
    target_h = 1 if out_y < post_xy[1] else -1
    rho = None
    for candidate_rho in np.arange(GRIPPER_WRAP_RHO_MIN, GRIPPER_WRAP_RHO_MAX + 0.001, 0.002):
        candidates = tuple(
            np.r_[post_xy + sign * candidate_rho * grasp_direction, z]
            for z in (CROSS_Z, DROP_Z) for sign in (1.0, -1.0)
        )
        feasible = True
        for candidate in candidates:
            q, e = ik.solve(d, candidate, q_seed=d.qpos[ik.qadr].copy(),
                            target_quat=carry_quat, **kw)
            if e >= 0.01 or W.gripper_collides(m, d, ik, q) is not None:
                feasible = False
                break
        if feasible:
            rho = float(candidate_rho)
            break
    if rho is None:
        ctrl.failure_reason = "no_collision_free_flip_radius"
        return False
    print(f"    [crown-flip] radius={rho*1000:.0f}mm antipode")
    preflip_targets, preflip_phases = _preflip_path(
        start_xyz, post_xy, rho, low_transport=(name == "右柱"))
    for target, phase in zip(preflip_targets[:-1], preflip_phases[:-1]):
        if not move_target(
                target, phase,
                collision_check=phase in ("low_transport", "crown_flip")):
            return False
    left_pass, right_pass, left_hang, right_hang = _bilateral_state(
        m, d, seg, post_xy, out_y)
    grasp_side = target_sign * (d.xpos[wire_id, 1] - post_xy[1])
    turn_now = _continuous_turn(_wire_points(m, d)[:, :2], post_xy)
    print(f"    [crown-flip] grasp_side={grasp_side*1000:.0f}mm "
          f"L/R={left_pass:.2f}/{right_pass:.2f} "
          f"hang={left_hang*1000:.0f}/{right_hang*1000:.0f}mm "
          f"turn={turn_now:+.2f}/{target_h:+d}")
    if grasp_side <= SIDE_MARGIN:
        ctrl.failure_reason = "direct_flip_not_crossed"
        return False

    # 翻过柱冠后先下降、再按左右绳支状态处理；高位不做固定外拉或 winding 恢复。
    outward = np.array([0.0, target_sign, 0.0])
    max_outward_distance = abs(out_y - post_xy[1]) + 0.030

    # 搜索并保存整条 5mm 连续下降轨迹；执行时复用同一组 IK 解，避免端点虽可达、
    # 中间重求 IK 却切到碰撞解支。
    descent_candidates = []
    rel = target[:2] - post_xy
    base_angle = np.arctan2(rel[1], rel[0])
    blocked = collections.Counter()          # 下降搜索为什么没解：slack / ik / 碰撞
    for radial_extra in np.arange(0.0, 0.031, 0.005):
        for angle_step in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            angle = base_angle + target_sign * angle_step * FLIP_STEP
            high = target.copy()
            high[:2] = post_xy + (np.linalg.norm(rel) + radial_extra) * np.array(
                [np.cos(angle), np.sin(angle)])
            if target_sign * (high[1] - post_xy[1]) > max_outward_distance:
                blocked["outward_cap"] += 1
                continue
            shift_steps = max(
                1, int(np.ceil(np.linalg.norm(high - target) / 0.005)))
            path = [
                target + (high - target) * (i / shift_steps)
                for i in range(1, shift_steps + 1)
            ]
            while path[-1][2] > DROP_Z + 1e-6:
                point = path[-1].copy()
                point[2] = max(DROP_Z, point[2] - 0.005)
                path.append(point)
            q_seed = d.qpos[ik.qadr].copy()
            qs, feasible = [], True
            need_left, need_right = max_need_left, max_need_right
            for point in path:
                need_left = max(need_left, float(np.linalg.norm(point - pts[0])))
                need_right = max(need_right, float(np.linalg.norm(point - pts[-1])))
                if min(avail_left - need_left, avail_right - need_right) < SLACK_MARGIN:
                    blocked["slack"] += 1
                    feasible = False
                    break
                q, e = ik.solve(
                    d, point, q_seed=q_seed, target_quat=carry_quat, **kw)
                if e >= 0.01:
                    blocked["ik"] += 1
                    feasible = False
                    break
                if W.gripper_collides(m, d, ik, q) is not None:
                    blocked["collide"] += 1
                    feasible = False
                    break
                qs.append(q.copy())
                q_seed = q
            if feasible:
                descent_candidates.append((
                    float(np.linalg.norm(high[:2] - target[:2])), path, qs))
    if not descent_candidates:
        # 三个 break 来源分别计数：按错误的那一个去修会把失败挪个名字而已。
        print(f"    [descent-search] 无解 blocked={dict(blocked)} "
              f"avail=({avail_left * 1000:.0f},{avail_right * 1000:.0f})mm "
              f"d_to_post={np.linalg.norm(target[:2] - post_xy) * 1000:.0f}mm")
        ctrl.failure_reason = "no_collision_free_descent"
        return False
    shift, descent_path, descent_qs = min(
        descent_candidates, key=lambda item: item[0])
    assert len(descent_path) == len(descent_qs)
    print(f"    [descent-search] shift={shift*1000:.0f}mm "
          f"waypoints={len(descent_path)}")
    for i, (point, q) in enumerate(zip(descent_path, descent_qs)):
        action = "descent_clearance" if i == 0 else "lower_prechecked"
        if not move_target(point.copy(), action, q_override=q):
            return False
    target = descent_path[-1].copy()

    # 低位闭环：挂顶优先连续绕柱剥离；无挂顶但某一绳支未过时才向外牵引。
    seated = False
    for _ in range(MAX_BILATERAL_CORRECTIONS):
        left_pass, right_pass, left_hang, right_hang = _bilateral_state(
            m, d, seg, post_xy, out_y)
        all_hang = _all_top_hang_length(m, d, post_xy)
        turn_now = _continuous_turn(_wire_points(m, d)[:, :2], post_xy)
        topology_ok = int(round(turn_now)) == target_h
        if (min(left_pass, right_pass) > SEATED_THRESHOLD
                and all_hang < 0.003 and topology_ok):
            seated = True
            break
        if not topology_ok or all_hang >= 0.003:
            blocked = "left" if left_hang >= right_hang else "right"
            rel = target[:2] - post_xy
            angle = np.arctan2(rel[1], rel[0]) + target_sign * FLIP_STEP
            target[:2] = post_xy + np.linalg.norm(rel) * np.array(
                [np.cos(angle), np.sin(angle)])
            action = (f"spiral_peel_{blocked}" if topology_ok
                      else "spiral_form_wrap")
        elif target_sign * (target[1] - post_xy[1]) + 0.005 <= max_outward_distance:
            target += 0.005 * outward
            action = ("pull_left_branch" if left_pass <= right_pass
                      else "pull_right_branch")
        else:
            blocked = "left" if left_pass <= right_pass else "right"
            rel = target[:2] - post_xy
            angle = np.arctan2(rel[1], rel[0]) + target_sign * FLIP_STEP
            target[:2] = post_xy + np.linalg.norm(rel) * np.array(
                [np.cos(angle), np.sin(angle)])
            action = f"spiral_limit_{blocked}"
        if not move_target(target, action, collision_check=True):
            return False
        left_pass, right_pass, left_hang, right_hang = _bilateral_state(
            m, d, seg, post_xy, out_y)
        all_hang = _all_top_hang_length(m, d, post_xy)
        turn_now = _continuous_turn(_wire_points(m, d)[:, :2], post_xy)
        print(f"    [{action}] L/R={left_pass:.2f}/{right_pass:.2f} "
              f"hang={left_hang*1000:.0f}/{right_hang*1000:.0f}mm "
              f"turn={turn_now:+.2f}/{target_h:+d}")
        stretch = float(np.max(
            _wire_edge_lengths(m, d) / np.maximum(pull_reference_edges, 1e-6)))
        if stretch > PULL_STRETCH_LIMIT:
            ctrl.failure_reason = "pull_overstrain"
            return False
    if not seated:
        ctrl.failure_reason = "moving_leg_not_seated"
        return False
    stable = 0
    for _ in range(50):
        W.hold_steps(m, d, 0.02, viewer=viewer)
        left_pass, right_pass, left_hang, right_hang = _bilateral_state(
            m, d, seg, post_xy, out_y)
        all_hang = _all_top_hang_length(m, d, post_xy)
        turn_now = _continuous_turn(_wire_points(m, d)[:, :2], post_xy)
        stable = stable + 1 if (
            min(left_pass, right_pass) > SEATED_THRESHOLD
            and all_hang < 0.003
            and int(round(turn_now)) == target_h) else 0
        if stable >= 10:
            break
    if stable < 10:
        ctrl.failure_reason = "moving_leg_not_seated"
        return False

    _phase(viewer, f"{name}:release")
    if RELEASE_RELAX_STEPS > 0 and seg is not None:
        kw_relax = dict(iters=600, tol=1e-5, damping=0.02,
                        max_step=0.05, rot_weight=0.5)
        f0 = float(np.linalg.norm(_wire_internal_force(m, d, seg)[:2]))
        moved = 0.0
        for _ in range(RELEASE_RELAX_STEPS):
            f_vec = _wire_internal_force(m, d, seg)
            # 只在 XY 平面泄能：往 z 让位等于把绳子抬起来，正是要避免的动作；
            # 往下让又会把绳子压进桌垫。所以把方向投影到水平面。
            f_xy = np.array([f_vec[0], f_vec[1], 0.0])
            mag = float(np.linalg.norm(f_xy))
            if mag < RELEASE_RELAX_TOL_N:
                break
            unit = f_xy / mag
            here = d.site_xpos[ik.site_id].copy()
            q_home = d.qpos[ik.qadr].copy()
            best = None
            for sign in (1.0, -1.0):
                tgt = here + sign * unit * RELEASE_RELAX_STEP_M
                q_try, e_try = ik.solve(d, tgt, q_seed=q_home,
                                        target_quat=carry_quat, **kw_relax)
                if e_try >= 0.01 or W.gripper_collides(m, d, ik, q_try) is not None:
                    continue
                # 真走一步再量：绳子必须真的响应，静态 forward 量不出松弛
                ctrl.move_arm_to(q_try, 0.12, settle=0.05, viewer=viewer)
                after = float(np.linalg.norm(_wire_internal_force(m, d, seg)[:2]))
                if best is None or after < best[0]:
                    best = (after, sign)
                if after < mag:
                    break                       # 这个方向就是泄能方向，不用再试反向
                ctrl.move_arm_to(q_home, 0.12, settle=0.05, viewer=viewer)  # 退回
            if best is None or best[0] >= mag:
                break                           # 两个方向都不降，已到局部最松
            moved += RELEASE_RELAX_STEP_M
        f1 = float(np.linalg.norm(_wire_internal_force(m, d, seg)[:2]))
        print(f"    [relax] 松手前泄能(仅XY): 内力 {f0:.3f}N -> {f1:.3f}N "
              f"(让位 {moved * 1000:.1f}mm)")
    ctrl.set_gripper(W.PREGRASP_GRIP, RELEASE_RAMP_S, viewer)
    # 松手后先静置让绳子稳定，再用虚拟抬升逐个试候选位姿：第一个候选就是"原地直接抬升"，
    # 绝大多数成功件在这里就通过，只付一次 ~1.7s。真被勾住的才继续搜。
    if RELEASE_ESCAPE:
        W.hold_steps(m, d, RELEASE_SETTLE_S, viewer=viewer)
        wire_bodies = [W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")
                       for i in range(W.WIRE_COUNT_SEG)]
        here = d.site_xpos[ik.site_id].copy()
        radial = here[:2] - post_xy
        radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
        tangent = np.array([-radial[1], radial[0]])
        kw_fast = dict(iters=800, tol=1e-5, damping=0.02,
                       max_step=0.05, rot_weight=0.5)
        withdraw_z0 = RIGHT_CROSS_Z if name == "右柱" else CROSS_Z
        # (转腕度, 径向mm, 切向mm)，按动作幅度从小到大
        cands = [(0.0, 0.0, 0.0), (15.0, 0.0, 0.0), (-15.0, 0.0, 0.0),
                 (0.0, 10.0, 0.0), (30.0, 8.0, 0.0), (-30.0, 8.0, 0.0)]
        picked = None
        for idx, (yaw_deg, dr_mm, dt_mm) in enumerate(cands):
            spin = np.zeros(4)
            mujoco.mju_axisAngle2Quat(spin, np.array([0.0, 0.0, 1.0]),
                                      float(np.radians(yaw_deg)))
            quat_try = np.zeros(4)
            mujoco.mju_mulQuat(quat_try, spin, carry_quat)
            base = here.copy()
            base[:2] = here[:2] + radial * (dr_mm / 1000.0) + tangent * (dt_mm / 1000.0)
            goal = np.r_[base[:2], withdraw_z0]
            q_try, e_try = ik.solve(d, goal, q_seed=d.qpos[ik.qadr].copy(),
                                    target_quat=quat_try, **kw_fast)
            if e_try >= 0.01 or W.gripper_collides(m, d, ik, q_try) is not None:
                continue
            rope_dz, ee_dz = _rope_follows_lift(m, d, ctrl, q_try,
                                                wire_bodies, VLIFT_STEPS)
            follow = rope_dz / ee_dz if ee_dz > 1e-4 else 0.0
            tag = f"转腕{yaw_deg:+.0f}° 径向{dr_mm:+.0f} 切向{dt_mm:+.0f}"
            print(f"    [vlift] {tag}: 末端+{ee_dz * 1000:.1f}mm 绳+{rope_dz * 1000:.1f}mm "
                  f"跟随{follow:.2f}")
            if follow < VLIFT_FOLLOW_RATIO:
                picked = (idx, q_try, tag, follow)
                break
        if picked is None:
            print("    [release] 所有候选绳子都跟着走，原地抬升")
        elif picked[0] == 0:
            print(f"    [release] 原地抬升即可 (跟随{picked[3]:.2f})")
        else:
            ctrl.move_arm_to(picked[1], 0.5, settle=0.2, viewer=viewer)
            print(f"    [release] 逃逸到 {picked[2]} (跟随{picked[3]:.2f}) 再抬升")
    if RELEASE_RETREAT_M > 0.0:
        here = d.site_xpos[ik.site_id].copy()
        radial = here[:2] - post_xy
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm > 1e-6:
            back = here.copy()
            back[:2] = here[:2] + radial / radial_norm * RELEASE_RETREAT_M
            q_back, e_back = ik.solve(d, back, q_seed=d.qpos[ik.qadr].copy(),
                                      target_quat=carry_quat, **kw)
            if e_back < 0.01 and W.gripper_collides(m, d, ik, q_back) is None:
                ctrl.move_arm_to(q_back, 0.4, settle=0.15, viewer=viewer)
                print(f"    [release] 径向外撤 {RELEASE_RETREAT_M * 1000:.0f}mm 再抬升")
            else:
                print(f"    [release] 径向外撤不可行(e={e_back * 1000:.1f}mm)，直接抬升")
    # 只原地抬离当前柱；下一柱直接从这里规划真实抓点，不去固定中转位。
    withdraw_z = RIGHT_CROSS_Z if name == "右柱" else CROSS_Z
    straight_up = np.array([*d.site_xpos[ik.site_id][:2], withdraw_z])
    q_up, e = ik.solve(d, straight_up, q_seed=d.qpos[ik.qadr].copy(),
                       target_quat=carry_quat, **kw)
    hit = W.gripper_collides(m, d, ik, q_up) if e < 0.01 else "unreachable"
    if hit is not None:
        ctrl.failure_reason = "withdraw_ik"
        print(f"[route] {name}: 原地撤手失败 ({hit})"); return False
    ctrl.move_arm_to(q_up, 0.8, settle=0.2, viewer=viewer)
    # 判据必须和最终判定同条件：绳子松开后要时间松弛到位，不静置就判会出假阴性。
    if LOCAL_PLACEMENT_SETTLE_S > 0.0:
        early = wire_side_of_post(m, d, post_xy, out_y)
        W.hold_steps(m, d, LOCAL_PLACEMENT_SETTLE_S, viewer=viewer)
        good = wire_side_of_post(m, d, post_xy, out_y)
        if good != early:
            print(f"    [place] {name} 静置 {LOCAL_PLACEMENT_SETTLE_S:.1f}s 后判定翻转 "
                  f"{early} -> {good}")
    else:
        good = wire_side_of_post(m, d, post_xy, out_y)
    if not good:
        ctrl.failure_reason = "local_placement"
    print(f"[route] {name} seg{seg}: {'已到外侧 ✓' if good else '动作完成但绳未到外侧 ✗'}")
    return good


def _continuous_turn(pts_xy, post_xy) -> float:
    """绳中心线绕柱心的【连续净转角/2π】——同伦签名的连续值。"""
    r = pts_xy - post_xy
    cross = r[:-1, 0] * r[1:, 1] - r[:-1, 1] * r[1:, 0]
    dot = r[:-1, 0] * r[1:, 0] + r[:-1, 1] * r[1:, 1]
    sweep = float(np.sum(np.arctan2(cross, dot)))
    end = float(np.arctan2(r[0, 0] * r[-1, 1] - r[0, 1] * r[-1, 0],
                           r[0, 0] * r[-1, 0] + r[0, 1] * r[-1, 1]))
    return (sweep - end) / (2.0 * np.pi)


def _winding(pts_xy, post_xy) -> int:
    return int(round(_continuous_turn(pts_xy, post_xy)))


def _post_state(m, d, post_xy, out_y):
    """绕柱终态的两个量：同伦签名(h/目标) 和 柱邻域绳底高度。"""
    xyz = np.array([d.xpos[W.name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")]
                    for i in range(W.WIRE_COUNT_SEG)])
    pts = xyz[:, :2]
    target = 1 if out_y < post_xy[1] else -1
    near = np.linalg.norm(pts - post_xy, axis=1) < POST_LOCAL_R
    local_max_z = float(np.max(xyz[near, 2])) if np.any(near) else -np.inf
    return _winding(pts, post_xy), target, local_max_z - WIRE_RADIUS


def wire_side_of_post(m, d, post_xy, out_y, debug=False) -> bool:
    """Check the winding direction and cable height at the post."""
    h, target, local_bottom = _post_state(m, d, post_xy, out_y)
    good = h == target and local_bottom < POST_TOP_Z
    if debug:
        print(f"    [homotopy] h={h:+d}/{target:+d} "
              f"local_bottom={local_bottom:.4f}(柱顶={POST_TOP_Z:.3f})")
    return good


def setup_expert(m, d):
    """初始化单右臂到固定高位中性姿态；柱间保持连续腕部状态。"""
    W.initialize_wire_route(m, d); W.set_initial_arm_pose(m, d)
    ctrl = GraspController(m, d, "r")
    ctrl.grasp_segments = {}
    q_reset = np.array([0.789301, 1.483738, 0.823256, -1.398641,
                        1.620388, -2.218546, 0.983308])
    d.qpos[ctrl.ik.qadr] = q_reset
    for act, q in zip(ctrl.arm_act, q_reset):
        d.ctrl[act] = q
    ctrl.q_reset = q_reset.copy()
    mujoco.mj_forward(m, d)
    ctrl.set_gripper(W.PREGRASP_GRIP, 0.3)
    for _ in range(int(1.6 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return ctrl


def run_expert(m, d, ctrl, viewer=None, seed=None, posts=None,
               adaptive_standoff: bool = False) -> dict:
    """只处理当前未满足的柱；最终复验并补做被后续动作破坏的柱。

    posts: optional iterable of {"left","right","mid"} to restrict which
    posts the expert attempts at all (e.g. posts=("mid",) for a mid-post-only
    collection run) -- default None means all three, unchanged behavior.
    """
    key_of = {"左柱": "left", "右柱": "right", "中柱": "mid"}
    failed_post = ""
    rng = np.random.default_rng(seed) if seed is not None else None
    # Collection v1 follows the declared left -> mid -> right construction order.
    routes = list(ROUTE)
    if posts is not None:
        routes = [r for r in routes if key_of[r[0]] in set(posts)]
    print("[order] proposed " + " → ".join(name for name, _, _ in routes))
    ctrl.grasp_segments = {}
    ctrl.route_warnings = []

    def evaluate() -> dict:
        return {key_of[name]: bool(wire_side_of_post(m, d, post_xy, out_y))
                for name, post_xy, out_y in ROUTE}

    def execute(route) -> bool:
        name, post_xy, out_y = route
        if route_one(m, d, ctrl, name, post_xy, out_y, viewer=viewer, rng=rng,
                     adaptive_standoff=adaptive_standoff):
            return True
        reason = getattr(ctrl, "failure_reason", "") or "route_failed"
        topology_exception = reason in {"lost_grip", "local_placement"}
        if topology_exception and ACCEPT_SETTLE_S > 0.0:
            early = wire_side_of_post(m, d, post_xy, out_y)
            W.hold_steps(m, d, ACCEPT_SETTLE_S, viewer=viewer)
            if wire_side_of_post(m, d, post_xy, out_y) != early:
                print(f"    [accept] {name} 静置 {ACCEPT_SETTLE_S:.1f}s 后判定翻转 "
                      f"{early} -> {not early}")
        ok_before_release = topology_exception and wire_side_of_post(
            m, d, post_xy, out_y)
        recover_after_failure(m, d, ctrl, viewer)
        ok = ok_before_release
        if topology_exception and not ok and ACCEPT_SETTLE_S > 0.0:
            W.hold_steps(m, d, ACCEPT_SETTLE_S, viewer=viewer)
            ok = wire_side_of_post(m, d, post_xy, out_y)
        if ok:
            ctrl.route_warnings.append({
                "post": key_of[name],
                "reason": reason,
                "accepted_by_topology": True,
                "accepted_after_release": not ok_before_release,
            })
            ctrl.failure_reason = ""
            print(f"[route] {name}: interrupted ({reason}); topology already valid")
        return ok

    initial_results = evaluate()
    remaining = list(routes)
    executed_routes = []
    already_ok = [route[0] for route in routes if initial_results[key_of[route[0]]]]
    if already_ok:
        print(f"[reject] 初始已满足，剔除整条episode: {'、'.join(already_ok)}")
        failed_post = key_of[already_ok[0]]
        ctrl.failure_reason = "initial_already_satisfied"
    else:
        for route in remaining:
            if failed_post:
                break
            name = route[0]
            if execute(route):
                executed_routes.append(route)
                regressed = [
                    previous[0] for previous in executed_routes
                    if not wire_side_of_post(
                        m, d, previous[1], previous[2])
                ]
                if regressed:
                    failed_post = key_of[regressed[0]]
                    ctrl.failure_reason = "completed_post_regressed"
                    print(f"[route] {name}: 已完成柱回退 {'、'.join(regressed)}")
                    break
            else:
                failed_post = key_of[name]

    # Retract to q_reset BEFORE opening -- same reasoning as recover_after_failure():
    # opening in place, right where the last (possibly failed-near-a-post) attempt
    # left the arm, can slam the now-wider fingers into whatever it just failed
    # against. This was the actual site of the video's visible second collision on
    # a failed mid-post attempt (recover_after_failure() is only called on a
    # different branch -- a route that ended up outside despite an interrupted
    # action -- and never fires for a plain grasp failure like this one).
    _phase(viewer, "final_settle")
    ctrl.move_arm_to(ctrl.q_reset, 1.2, settle=0.4, viewer=viewer)
    ctrl.set_gripper(W.PREGRASP_GRIP, 0.3, viewer)
    W.hold_steps(m, d, 2.5, viewer=viewer)
    results = evaluate()

    print("[result] 撤手静置后 各柱外侧达成情况:")
    for name, _, out_y in ROUTE:
        good = results[key_of[name]]
        print(f"    {name} 外侧{'+y' if out_y > 0 else '-y'}: {'✓在外侧' if good else '✗还在内侧'}")
    results["outside_count"] = sum(results.values())
    results.update({f"initial_{key}": value for key, value in initial_results.items()})
    results["initial_outside_count"] = sum(initial_results.values())
    required_keys = tuple(key_of[name] for name, _, _ in routes)
    results["success"] = all(results[key] for key in required_keys)
    results["failure_posts"] = ",".join(key for key in required_keys if not results[key])
    results["failure_post"] = failed_post
    results["failure_reason"] = ("" if results["success"] else
                                 getattr(ctrl, "failure_reason", "") if failed_post else
                                 "final_relaxation")
    results["grasp_history"] = ";".join(
        f"{key_of[name]}:" + ",".join(map(str, ctrl.grasp_segments.get(name, [])))
        for name, _, _ in ROUTE)
    results["route_order"] = ",".join(key_of[name] for name, _, _ in executed_routes)
    results["route_warnings"] = ctrl.route_warnings
    print(f"[result] {results['outside_count']}/3 根柱子绳子在正确外侧 "
          f"{'✓蛇形完成' if results['success'] else ''}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--camera", choices=W.FREE_CAMERA_PRESETS, default="topdown")
    ap.add_argument("--timestep", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.timestep <= 0:
        ap.error("--timestep must be positive")

    m = W.load_model(W.DEFAULT_SCENE); d = mujoco.MjData(m); m.opt.timestep = args.timestep
    ctrl = setup_expert(m, d)

    viewer = W.VideoRecorder(m, d, args.camera, args.video, 30) if args.video else None
    try:
        run_expert(m, d, ctrl, viewer, seed=args.seed)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
