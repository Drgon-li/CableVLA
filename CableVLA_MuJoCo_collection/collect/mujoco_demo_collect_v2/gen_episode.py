#!/usr/bin/env python3
"""生成一条单右臂、三柱固定流程的专家轨迹。"""
from __future__ import annotations

import argparse
import os
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO.parents[1] / "scripts"))
from sensor_error_runtime import add_sensor_error_args, build_sensor_error_model
sys.path.insert(0, str(Path(__file__).resolve().parent))

POSTS = {"left": np.array([-0.16, -0.02]), "mid": np.array([0.0, 0.055]),
         "right": np.array([0.16, -0.025])}
MAX_RECORDED_JOINT_STEP = 0.3
FORCE_SAMPLE_HZ = float(os.environ.get("WIRE_FORCE_HZ", "100"))
if FORCE_SAMPLE_HZ <= 0:
    raise ValueError("WIRE_FORCE_HZ must be positive")
WIRE_Y_BOUND = float(os.environ.get("WIRE_Y_BOUND", "0.15"))
ARC_TOLERANCE = 0.010
LAYOUT_X_OVERSHOOT = float(os.environ.get("WIRE_LAYOUT_X_OVERSHOOT", "0.020"))
LAYOUT_MAX_TURN_DEG = float(os.environ.get("WIRE_LAYOUT_MAX_TURN_DEG", "30.0"))
LAYOUT_MAX_ATTEMPTS = int(os.environ.get("WIRE_LAYOUT_MAX_ATTEMPTS", "2000"))
if LAYOUT_MAX_ATTEMPTS <= 0:
    raise ValueError("WIRE_LAYOUT_MAX_ATTEMPTS must be positive")
GRIPPER_PAD_RADIUS = float(os.environ.get("WIRE_GRIPPER_PAD_RADIUS", "0.023"))
# 绳形横向振幅倍率（乘在随机控制点的 y 上）。默认 1.0。
# 调大它是为了让 1m 绳有地方去、不必贴着柱子走——但 +y 侧鼓太大会把绳推出机械臂可达圈，
# 所以必须和 WIRE_Y_BOUND 一起扫，别单独调。
LAYOUT_AMP_SCALE = float(os.environ.get("WIRE_LAYOUT_AMP_SCALE", "1.0"))
LAYOUT_POST_MARGIN = float(os.environ.get("WIRE_LAYOUT_POST_MARGIN", "0.005"))
PHASE_PROMPTS = {
    "中柱": "Route the rope outside the middle post.",
    "左柱": "Route the rope outside the left post.",
    "右柱": "Route the rope outside the right post.",
}
PILLAR_IDS = {"左柱": "left", "中柱": "mid", "右柱": "right"}
ACTION_PROMPTS = {
    "reset": "Move the gripper to the neutral reset pose.",
    "settle": "Wait for the rope to settle.",
    "grasp": "Grasp the selected rope segment.",
    "lift": "Lift the grasped rope vertically.",
    "low_transport": "Translate the grasped rope toward the post at low height.",
    "lift_near_post": "Lift the grasped rope beside the post.",
    "approach": "Approach the near side of the post.",
    "crown_flip": "Flip the grasped rope over the post crown to the antipodal side.",
    "descent_clearance": "Move to a collision-free descent pose.",
    "lower_prechecked": "Lower the grasped rope along the prechecked path.",
    "spiral_form_wrap": "Move tangentially to form the target wrap.",
    "spiral_peel_left": "Move tangentially to peel the left rope branch off the post top.",
    "spiral_peel_right": "Move tangentially to peel the right rope branch off the post top.",
    "spiral_limit_left": "Continue tangential motion for the blocked left rope branch.",
    "spiral_limit_right": "Continue tangential motion for the blocked right rope branch.",
    "pull_left_branch": "Pull until the left rope branch passes the post.",
    "pull_right_branch": "Pull until the right rope branch passes the post.",
    "release": "Release the rope after stable seating.",
    "recover": "Withdraw the gripper after a failed action.",
    "final_settle": "Wait for the final rope state to settle.",
}


def _annotate_frame_semantics(frames) -> None:
    for frame in frames:
        raw = str(frame["phase"])
        pillar_cn, action = raw.split(":", 1) if ":" in raw else ("", raw)
        pillar = PILLAR_IDS.get(pillar_cn, "none")
        action_prompt = ACTION_PROMPTS.get(
            action, f"Execute the {action.replace('_', ' ')} phase.")
        task_prompt = PHASE_PROMPTS.get(
            pillar_cn, "Route the rope outside all three posts.")
        frame["target_pillar"] = pillar
        frame["action_phase"] = action
        frame["semantic_instruction"] = f"{task_prompt} {action_prompt}"


def _max_recorded_steps(frames) -> tuple[float, float]:
    if len(frames) < 2:
        return 0.0, 0.0
    qpos = np.stack([f["qpos"] for f in frames])
    ctrl = np.stack([f["ctrl_arm"] for f in frames])
    return float(np.max(np.abs(np.diff(qpos, axis=0)))), float(np.max(np.abs(np.diff(ctrl, axis=0))))


class Fanout:
    """让同一次确定性 rollout 同时写状态和视频。"""
    def __init__(self, *views):
        self.views = views

    @property
    def phase(self):
        return self.views[0].phase

    @phase.setter
    def phase(self, value):
        for view in self.views:
            if hasattr(view, "phase"):
                view.phase = value

    def sync(self):
        for view in self.views:
            view.sync()


def _box_pad_geoms(side: str) -> str:
    sign = 1 if side == "L" else -1
    geoms = []
    for row in range(6):
        for col in range(4):
            x = 0.0274 - 0.0024 * row if side == "L" else -(0.0154 + 0.0024 * row)
            z = 0.0096 - 0.0024 * col if side == "L" else -(0.0024 + 0.0024 * col)
            geoms.append(
                f'<geom name="r_padbox_{side}_r{row:02d}_c{col:02d}" type="box" '
                f'pos="{x:.7f} 0.01770 {z:.7f}" size="0.0012 0.0010 0.0012" '
                'contype="2" conaffinity="3" condim="4" friction="1.15 0.06 0.004" '
                'solref="0.003 1" solimp="0.95 0.99 0.001" '
                'rgba="0.03 0.03 0.03 1"/>'
            )
    return "\n                              ".join(geoms)


SPHERE_PAD_RADIUS = 0.0005
SPHERE_PAD_PITCH = 0.0012
SPHERE_PAD_ROWS, SPHERE_PAD_COLS = 12, 8
SPHERE_PAD_PROTRUSION = 0.0003
SPHERE_CONTACT_PLANE_Y = 0.01870
SPHERE_BACKING_HALF_THICKNESS = 0.0010
SPHERE_BACKING_CENTER_Y = (
    SPHERE_CONTACT_PLANE_Y - SPHERE_PAD_PROTRUSION - SPHERE_BACKING_HALF_THICKNESS
)
SPHERE_SPRING_RANGE = (-0.00030, 0.00005)
SPHERE_SPRING_STIFFNESS = 350.0
SPHERE_SPRING_DAMPING = 0.67
SPHERE_SPRING_ARMATURE = 0.0005
SPHERE_SPRING_MASS = 0.0002


def _sphere_pad_geoms(side: str) -> str:
    """96 球/指，球尖位于 y=0.01870，且比无碰撞背板突出 0.3mm"""
    sign = 1.0 if side == "L" else -1.0
    center_y = SPHERE_CONTACT_PLANE_Y - SPHERE_PAD_RADIUS
    geoms = []
    for row in range(SPHERE_PAD_ROWS):
        x = sign * 0.0214 + (row - 0.5 * (SPHERE_PAD_ROWS - 1)) * SPHERE_PAD_PITCH
        for col in range(SPHERE_PAD_COLS):
            z = sign * 0.006 + (col - 0.5 * (SPHERE_PAD_COLS - 1)) * SPHERE_PAD_PITCH
            geoms.append(
                f'<geom name="r_padsph_{side}_r{row:02d}_c{col:02d}" type="sphere" '
                f'pos="{x:.7f} {center_y:.7f} {z:.7f}" size="{SPHERE_PAD_RADIUS:.7f}" '
                'contype="2" conaffinity="0" condim="4" friction="1.15 0.06 0.004" '
                'solref="0.003 1" solimp="0.95 0.99 0.001" '
                'rgba="0.03 0.03 0.03 1"/>'
            )
    return "\n                              ".join(geoms)


def _sphere_spring_pad_bodies(side: str) -> str:
    """96 hard contact spheres, each supported by one normal slide spring."""
    sign = 1.0 if side == "L" else -1.0
    center_y = SPHERE_CONTACT_PLANE_Y - SPHERE_PAD_RADIUS
    bodies = []
    for row in range(SPHERE_PAD_ROWS):
        x = sign * 0.0214 + (row - 0.5 * (SPHERE_PAD_ROWS - 1)) * SPHERE_PAD_PITCH
        for col in range(SPHERE_PAD_COLS):
            z = sign * 0.006 + (col - 0.5 * (SPHERE_PAD_COLS - 1)) * SPHERE_PAD_PITCH
            bodies.extend([
                f'<body name="r_padsph_body_{side}_r{row:02d}_c{col:02d}" '
                f'pos="{x:.7f} {center_y:.7f} {z:.7f}">',
                f'  <joint name="r_padsph_slide_{side}_r{row:02d}_c{col:02d}" '
                'type="slide" axis="0 1 0" limited="true" '
                f'range="{SPHERE_SPRING_RANGE[0]:.7f} {SPHERE_SPRING_RANGE[1]:.7f}" '
                f'stiffness="{SPHERE_SPRING_STIFFNESS:.7f}" springref="0" '
                f'damping="{SPHERE_SPRING_DAMPING:.7f}" '
                f'armature="{SPHERE_SPRING_ARMATURE:.7f}" '
                'solreflimit="0.001 1" '
                'solimplimit="0.99 0.999 0.0001"/>',
                f'  <geom name="r_padsph_{side}_r{row:02d}_c{col:02d}" type="sphere" '
                f'size="{SPHERE_PAD_RADIUS:.7f}" mass="{SPHERE_SPRING_MASS:.7f}" '
                'contype="2" conaffinity="0" condim="4" friction="1.15 0.06 0.004" '
                'solref="0.003 1" solimp="0.95 0.99 0.001" '
                'rgba="0.03 0.03 0.03 1"/>',
                '</body>',
            ])
    return "\n                              ".join(bodies)


def _replace_flex_pads(xml: str, pad_geoms) -> str:
    """把两片 flexcomp 软垫换成刚性 taxel 阵列(box 或 sphere)"""
    import re
    for side in ("L", "R"):
        sign = "" if side == "L" else "-"
        xml = re.sub(
            rf'(<geom name="r_grip_{side}" type="box" pos=")[^"]+(")',
            rf'\g<1>{sign}0.0214 0.01770 {sign}0.006\2', xml, count=1,
        )
        xml = re.sub(
            rf'(<site name="r_touch_face_{side}" pos=")[^"]+(")',
            rf'\g<1>{sign}0.0214 0.01950 {sign}0.006\2', xml, count=1,
        )
        pattern = rf'\s*<flexcomp name="r_pad_flex_{side}".*?</flexcomp>'
        xml, count = re.subn(
            pattern, "\n                              " + pad_geoms(side), xml,
            count=1, flags=re.DOTALL,
        )
        if count != 1:
            raise ValueError(f"flex pad not found exactly once: {side}")
    return xml


LIGHT_DIR_JITTER_DEG = 12.0    # 光源方向抖动（真正改变投影与自阴影，最有效的一维）
LIGHT_INTENSITY_RANGE = (0.55, 1.6)    # 每盏灯 diffuse 整体缩放
LIGHT_CT_RANGE = (0.88, 1.14)  # 色温：R 与 B 通道反向缩放
LIGHT_SPEC_RANGE = (0.4, 1.8)  # specular
HEADLIGHT_RANGE = (0.3, 3.0)   # 环境光 vs 定向光的比例（模拟阴天/晴天、开关顶灯）
LIGHT_DROP_P = 0.35            # 以此概率随机关掉 1 盏定向灯（模拟单侧光）
SHADOW_TOGGLE_P = 0.30         # 以此概率翻转某盏灯的 castshadow


def _rot_dir(v, rng, max_deg):
    """把方向向量在随机轴上转一个小角度。"""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return v
    v = v / n
    ax = rng.normal(size=3)
    ax -= ax.dot(v) * v
    an = np.linalg.norm(ax)
    if an < 1e-9:
        return v * n
    ax /= an
    th = np.radians(rng.uniform(-max_deg, max_deg))
    out = v * np.cos(th) + np.cross(ax, v) * np.sin(th)
    return out * n


def randomize_lights(xml: str, seed: int) -> str:
    """按 seed 扰动场景光照。opt-in，不调用则场景一字不变"""
    import re

    rng = np.random.default_rng(seed)

    # headlight：控制"均匀环境光 vs 定向光"的比例
    hk = float(rng.uniform(*HEADLIGHT_RANGE))

    def _hl(m):
        amb = [float(v) * hk for v in m.group(2).split()]
        dif = [float(v) * hk for v in m.group(4).split()]
        return "%s%s%s%s%s" % (m.group(1), " ".join("%.4f" % v for v in amb),
                               m.group(3), " ".join("%.4f" % v for v in dif), m.group(5))

    xml = re.sub(r'(<headlight ambient=")([^"]+)(" diffuse=")([^"]+)(")', _hl, xml, count=1)

    names = re.findall(r'<light name="(\w+)"', xml)
    drop = None
    if names and rng.random() < LIGHT_DROP_P:
        drop = names[int(rng.integers(len(names)))]

    for nm in names:
        pat = re.compile(r'<light name="%s"[^>]*?/>' % nm)
        m = pat.search(xml)
        if not m:
            continue
        tag = m.group(0)
        if nm == drop:
            tag2 = re.sub(r'(diffuse=")[^"]+(")', r'\g<1>0 0 0\2', tag)
            tag2 = re.sub(r'(specular=")[^"]+(")', r'\g<1>0 0 0\2', tag2)
            xml = xml[:m.start()] + tag2 + xml[m.end():]
            continue
        k = float(rng.uniform(*LIGHT_INTENSITY_RANGE))
        ct = float(rng.uniform(*LIGHT_CT_RANGE))
        sp = float(rng.uniform(*LIGHT_SPEC_RANGE))
        tag2 = tag

        dm = re.search(r'diffuse="([^"]+)"', tag2)
        if dm:
            d = [float(v) for v in dm.group(1).split()]
            d = [d[0] * k * ct, d[1] * k, d[2] * k / ct]
            tag2 = tag2[:dm.start(1)] + " ".join("%.4f" % v for v in d) + tag2[dm.end(1):]

        sm = re.search(r'specular="([^"]+)"', tag2)
        if sm:
            s = [float(v) * sp for v in sm.group(1).split()]
            tag2 = tag2[:sm.start(1)] + " ".join("%.4f" % v for v in s) + tag2[sm.end(1):]

        vm = re.search(r'\bdir="([^"]+)"', tag2)
        if vm:
            v = _rot_dir([float(q) for q in vm.group(1).split()], rng, LIGHT_DIR_JITTER_DEG)
            tag2 = tag2[:vm.start(1)] + " ".join("%.4f" % q for q in v) + tag2[vm.end(1):]

        cm = re.search(r'castshadow="(true|false)"', tag2)
        if cm and rng.random() < SHADOW_TOGGLE_P:
            tag2 = tag2[:cm.start(1)] + ("false" if cm.group(1) == "true" else "true") + tag2[cm.end(1):]

        xml = xml[:m.start()] + tag2 + xml[m.end():]
    return xml


ROPE_FAMILIES = {
    "industrial": {            # 工业线束：PVC/橡胶护套，【黑色】、亮面
        "rgb": ((0.015, 0.30), (0.018, 0.30), (0.020, 0.32)),   # 上界抬到 0.22：0.11 时渲染亮度只到 25.5，真机 37.5
        "spec": (0.20, 0.60),
        "shine": (0.35, 0.75),
        "tint": ((0.90, 1.10), (0.90, 1.10), (0.92, 1.18)),     # 极轻微冷调
    },
    "hemp": {
        "rgb": ((0.020, 0.34), (0.020, 0.32), (0.018, 0.30)),   # 同上；麻绳漫反射更强，上界略高
        "spec": (0.01, 0.12),
        "shine": (0.02, 0.20),
        "tint": ((0.95, 1.12), (0.93, 1.08), (0.88, 1.02)),     # 极轻微暖调(纤维)
    },
}
ROPE_FAMILY_P = {"industrial": 0.5, "hemp": 0.5}   # 两族等概率；改这里可调配比
ROPE_RADIUS_JITTER = 0.15
                             #   评测要控变量时传 radius=0 关掉


def randomize_rope(xml: str, seed: int, family: str = None, radius: float = None) -> str:
    """按 seed 采样绳子材质族并扰动外观。opt-in，不调用则一字不变。

    family 传 "industrial"/"hemp" 可强制指定；不传则按 ROPE_FAMILY_P 采样。
    radius 传 0 关闭粗细随机（评测控变量时用）。
    """
    import re

    rng = np.random.default_rng(seed ^ 0x5EED)
    if family is None:
        names = list(ROPE_FAMILIES)
        p = np.array([ROPE_FAMILY_P[n] for n in names], dtype=float)
        family = names[int(rng.choice(len(names), p=p / p.sum()))]
    F = ROPE_FAMILIES[family]
    radius = ROPE_RADIUS_JITTER if radius is None else radius

    m = re.search(r'<material name="wire_jacket_mat"[^/]*/>', xml)
    if not m:
        return xml
    tag = m.group(0)

    lo = min(F["rgb"][i][0] for i in range(3))
    hi = max(F["rgb"][i][1] for i in range(3))
    v = float(rng.uniform(lo, hi))
    rgb = [float(np.clip(v * rng.uniform(*F["tint"][i]), 0.0, 1.0)) for i in range(3)]
    rm = re.search(r'rgba="([^"]+)"', tag)
    if rm:
        a = rm.group(1).split()
        alpha = a[3] if len(a) > 3 else "1"
        tag = tag[:rm.start(1)] + "%.4f %.4f %.4f %s" % (*rgb, alpha) + tag[rm.end(1):]
    sm = re.search(r'specular="([\d.]+)"', tag)
    if sm:
        tag = tag[:sm.start(1)] + "%.3f" % rng.uniform(*F["spec"]) + tag[sm.end(1):]
    hm = re.search(r'shininess="([\d.]+)"', tag)
    if hm:
        tag = tag[:hm.start(1)] + "%.3f" % rng.uniform(*F["shine"]) + tag[hm.end(1):]
    xml = xml[:m.start()] + tag + xml[m.end():]

    if radius > 0:
        f = float(rng.uniform(1 - radius, 1 + radius))
        xml = re.sub(r'(<geom name="wire_c\d+"[^>]*?size=")([\d.]+)(")',
                     lambda mm: "%s%.5f%s" % (mm.group(1), float(mm.group(2)) * f, mm.group(3)), xml)
        xml = re.sub(r'(<geom name="wire_tip_g"[^>]*?size=")([\d.]+)(")',
                     lambda mm: "%s%.5f%s" % (mm.group(1), float(mm.group(2)) * f, mm.group(3)), xml)
        # 质量按 r^2 跟着变，保持【密度恒定】。否则质量锁死而半径 ±15% =
        # 密度隐式变化 0.57x~1.36x，粗绳子反而更轻，物理上不自洽。
        xml = re.sub(r'(<geom name="wire_(?:c\d+|tip_g)"[^>]*?mass=")([\d.eE+-]+)(")',
                     lambda mm: "%s%.7f%s" % (mm.group(1), float(mm.group(2)) * f * f, mm.group(3)), xml)
    return xml


def _replace_flex_pads_with_boxes(xml: str) -> str:
    return _replace_flex_pads(xml, _box_pad_geoms)


def _replace_flex_pads_with_spheres(xml: str, pad_builder=_sphere_pad_geoms) -> str:
    """Install a sphere backend and make the legacy slab a non-contact backing.

    The source 4B4C sphere scene treats sphere_backing_* as visual/structural
    support (contype=conaffinity=0).  Its front face is recessed 0.3mm behind
    the sphere tips.  Keeping r_grip_* collision-active and coplanar would make
    MuJoCo solve object-sphere and object-backing contacts simultaneously.
    """
    import re

    xml = _replace_flex_pads(xml, pad_builder)
    for side in ("L", "R"):
        sign = "" if side == "L" else "-"
        pattern = rf'<geom name="r_grip_{side}"[^>]*/>'

        def configure_backing(match):
            tag = match.group(0)
            tag = re.sub(
                r'pos="[^"]+"',
                f'pos="{sign}0.0214 {SPHERE_BACKING_CENTER_Y:.5f} {sign}0.006"',
                tag, count=1,
            )
            tag = re.sub(r'contype="[^"]+"', 'contype="0"', tag, count=1)
            tag = re.sub(r'conaffinity="[^"]+"', 'conaffinity="0"', tag, count=1)
            return tag

        xml, count = re.subn(pattern, configure_backing, xml, count=1, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"sphere backing not found exactly once: {side}")
    return xml


def _replace_flex_pads_with_spring_spheres(xml: str) -> str:
    """Install the optional per-sphere normal slide-spring backend."""
    return _replace_flex_pads_with_spheres(xml, _sphere_spring_pad_bodies)


def _initial_winding(xy, posts) -> list[int]:
    """绳中心线相对每根柱子的初始绕数（2D 净转角/2pi，与 flip_wire_outside._winding 同源）。

    全 0 表示初始一根柱子都没绕过——只有这样的布局才值得采：绕柱目标初始就满足的
    episode 会被 run_expert 判 initial_already_satisfied 整条剔除。
    """
    out = []
    for post in posts:
        rel = xy - np.asarray(post)
        cross = rel[:-1, 0] * rel[1:, 1] - rel[:-1, 1] * rel[1:, 0]
        dot = rel[:-1, 0] * rel[1:, 0] + rel[:-1, 1] * rel[1:, 1]
        sweep = float(np.sum(np.arctan2(cross, dot)))
        end = float(np.arctan2(
            rel[0, 0] * rel[-1, 1] - rel[0, 1] * rel[-1, 0],
            rel[0, 0] * rel[-1, 0] + rel[0, 1] * rel[-1, 1]))
        out.append(int(round((sweep - end) / (2.0 * np.pi))))
    return out


def _random_layout_path(g, arc_target: float, seed: int, clearance: float):
    """平滑随机参数曲线；固定端点和长度，允许宽缓回摆但不自交。"""
    seed_block, seed_offset = divmod(seed, 10000)
    mirrored = bool(seed_block % 2)
    pair_seed = (seed_block - seed_block % 2) * 10000 + seed_offset
    rng = np.random.default_rng(pair_seed)
    t = np.linspace(0.0, 1.0, 3000)
    baseline = np.column_stack((
        g.X_L + (g.X_R - g.X_L) * t, np.zeros_like(t)))

    for attempt in range(LAYOUT_MAX_ATTEMPTS):
        # 参数顺序与 x 独立：中间控制点保留回摆，因此同一 x 可以对应多个 y。
        controls = np.array([
            [g.X_L, 0.0],
            [-0.20, 0.10],
            [-0.045, -0.095],
            [0.095, -0.085],
            [0.005, 0.103],
            [0.17, 0.095],
            [g.X_R, 0.0],
        ])
        controls[1:-1, 0] += rng.uniform(-0.05, 0.05, len(controls) - 2)
        controls[1:-1, 1] = LAYOUT_AMP_SCALE * (
            controls[1:-1, 1] + rng.uniform(-0.07, 0.07, len(controls) - 2))
        source_knots = np.array([g.X_L, -0.205, 0.015, 0.085, g.X_R])
        target_knots = np.array([
            g.X_L,
            rng.uniform(-0.255, -0.145),
            rng.uniform(-0.075, 0.075),
            rng.uniform(0.035, 0.165),
            g.X_R,
        ])
        # 先移动控制点再平滑，避免对成品曲线做分段 x 映射留下硬拐角。
        controls[:, 0] = np.interp(controls[:, 0], source_knots, target_knots)
        smooth = controls
        for _ in range(4):
            q = 0.75 * smooth[:-1] + 0.25 * smooth[1:]
            r = 0.25 * smooth[:-1] + 0.75 * smooth[1:]
            smooth = np.vstack((
                smooth[0], np.column_stack((q, r)).reshape(-1, 2), smooth[-1]))
        u = np.linspace(0.0, 1.0, len(smooth))
        raw = np.column_stack((
            np.interp(t, u, smooth[:, 0]),
            np.interp(t, u, smooth[:, 1]),
        ))
        delta = raw - baseline

        def scaled(scale):
            xy = baseline + scale * delta
            length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
            return xy, length

        lo, hi = 0.0, 1.0
        _, length = scaled(hi)
        while length < arc_target and hi < 3.0:
            hi *= 1.2
            _, length = scaled(hi)
        if length < arc_target:
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            _, length = scaled(mid)
            if length < arc_target:
                lo = mid
            else:
                hi = mid
        xy, _ = scaled(hi)
        def scale_y(scale):
            candidate = xy.copy()
            candidate[:, 1] *= scale
            candidate_length = float(
                np.linalg.norm(np.diff(candidate, axis=0), axis=1).sum())
            return candidate, candidate_length

        lo, hi = 0.0, 1.0
        _, length = scale_y(hi)
        while length < arc_target and hi < 2.0:
            hi *= 1.15
            _, length = scale_y(hi)
        if length < arc_target:
            continue
        for _ in range(36):
            mid = (lo + hi) / 2
            _, length = scale_y(mid)
            if length < arc_target:
                lo = mid
            else:
                hi = mid
        xy, length = scale_y(hi)

        mirrored_xy = xy[::-1].copy()
        mirrored_xy[:, 0] = g.X_L + g.X_R - mirrored_xy[:, 0]

        def validate(candidate):
            if (candidate[:, 0].min() < g.X_L - LAYOUT_X_OVERSHOOT
                    or candidate[:, 0].max() > g.X_R + LAYOUT_X_OVERSHOOT
                    or np.abs(candidate[:, 1]).max() > WIRE_Y_BOUND):
                return None
            dx = np.diff(candidate[:, 0])
            if float(-dx[dx < 0].sum()) < 0.005:
                return None
            sampled = candidate[np.linspace(
                0, len(candidate) - 1,
                max(48, int(round(arc_target / 0.0115)))).astype(int)]
            edges = np.diff(sampled, axis=0)
            turns = np.degrees(np.arccos(np.clip(
                np.sum(edges[:-1] * edges[1:], axis=1)
                / (np.linalg.norm(edges[:-1], axis=1)
                   * np.linalg.norm(edges[1:], axis=1)),
                -1.0, 1.0,
            )))
            max_turn = float(np.max(turns))
            if max_turn > LAYOUT_MAX_TURN_DEG:
                return None
            pairwise = np.linalg.norm(
                sampled[:, None, :] - sampled[None, :, :], axis=2)
            nonlocal_mask = np.abs(
                np.arange(len(sampled))[:, None]
                - np.arange(len(sampled))[None, :]
            ) > 8
            self_clearance = float(np.min(pairwise[nonlocal_mask]))
            if self_clearance < 0.014:
                return None
            world = np.column_stack(g.to_world(candidate[:, 0], candidate[:, 1]))
            post_clearance = min(
                float(np.linalg.norm(world - np.asarray(post), axis=1).min())
                for post in g.POSTS.values())
            # clearance 传进来的是"柱半径+绳半径"(不穿模)；真正要求的是夹爪进得去。
            if post_clearance < max(clearance + 0.003,
                                    GRIPPER_PAD_RADIUS + g.POST_R + LAYOUT_POST_MARGIN):
                return None
            initial_winding = _initial_winding(world, g.POSTS.values())
            if any(initial_winding):
                return None
            return max_turn, self_clearance, post_clearance, initial_winding

        pair_metrics = (validate(xy), validate(mirrored_xy))
        if any(metrics is None for metrics in pair_metrics):
            continue
        xy = mirrored_xy if mirrored else xy
        max_turn, self_clearance, post_clearance, initial_winding = (
            pair_metrics[int(mirrored)])

        def path(query_t):
            return g.to_world(np.interp(query_t, t, xy[:, 0]),
                              np.interp(query_t, t, xy[:, 1]))

        return path, {"layout_attempt": attempt + 1,
                      "layout_style": int(mirrored),
                      "layout_mirrored": mirrored,
                      "layout_pair_seed": pair_seed,
                      "layout_wave_x_mm": np.round(target_knots[1:4] * 1000, 3).tolist(),
                      "layout_control_points": len(controls),
                      "layout_x_backtrack_mm": round(
                          max(0.0, -np.diff(xy[:, 0]).min() * 1000), 3),
                      "layout_total_x_backtrack_mm": round(
                          float(-np.diff(xy[:, 0])[np.diff(xy[:, 0]) < 0].sum() * 1000), 3),
                      "layout_self_clearance_mm": round(self_clearance * 1000, 3),
                      "layout_max_turn_deg": round(max_turn, 3),
                      "layout_post_clearance_mm": round(post_clearance * 1000, 3),
                      "layout_initial_winding": initial_winding,
                      "layout_arc_error_mm": round(abs(length - arc_target) * 1000, 6)}
    raise ValueError(f"seed {seed}: no feasible random parametric rope layout")


def regen_wire(
    arc_target: float, tag: str, seed: int = 0, gripper_sensor: str = "sphere",
    jitter_seed: int | None = None, position_jitter_mm: float = 0.0,
    random_shape_pool: bool = False, random_layout: bool = False,
    light_seed: int | None = None, rope_seed: int | None = None,
) -> tuple:
    """按目标弧长重生成绳子，写到【独立】场景 XML（端点不变，只调蛇形密度）。
    独立文件是为了并行：多进程共写一个 XML 会互相覆盖。"""
    spec = importlib.util.spec_from_file_location(
        "g", Path(__file__).resolve().parent / "gen_wire_chain.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    clr = g.POST_R + g.RADIUS                                  # 中心线需离柱心 >= clr
    t = np.linspace(0, 1, 3000)
    feasible, fallback = [], None                            # (|err|,amp,waves,bias,phase)
    for amp in np.arange(0.03, 0.30, 0.002):   # 上限从0.135放宽到0.20：原范围下waves=1.5
                                                 # 在|y|<=0.12内最多到0.849m，够不到批量生产
                                                 # 的硬下限(0.881m)；放宽amp后waves=1.5能到0.927m
        for waves in np.arange(0.5, 6.1, 0.5):  # 下限从2.0松开：真实工业线缆直、波少
            for bias in np.arange(-0.02, 0.095, 0.01):
                for phase in (0.0, float(np.pi)):
                    g.AMP, g.WAVES, g.BIAS, g.PHASE = float(amp), float(waves), float(bias), phase
                    x, y = g.path(t)
                    if float(np.max(np.abs(g.to_local(x, y)[1]))) > WIRE_Y_BOUND:
                        continue
                    L = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
                    err = abs(L - arc_target)
                    cand = (err, float(amp), float(waves), float(bias), phase)
                    if fallback is None or err < fallback[0]:
                        fallback = cand
                    cl = min(float(np.min(np.hypot(x - px, y - py))) - clr
                             for px, py in g.POSTS.values())
                    if cl < 0.003:
                        continue
                    # 初始就绕过某根柱子的布局会被 run_expert 整条剔除，别搜出来再浪费一次仿真
                    if any(_initial_winding(np.column_stack((x, y)), g.POSTS.values())):
                        continue
                    feasible.append(cand)
    if feasible:
        feasible.sort()
        len_pool = [c for c in feasible if c[0] <= feasible[0][0] + 0.003]
        if random_shape_pool:
            pool = len_pool
        else:
            min_waves = min(c[2] for c in len_pool)
            pool = [c for c in len_pool if c[2] == min_waves]
        chosen = pool[seed % len(pool)]                       # 同波数同长度内随 seed 换初始绳形
    else:
        chosen = fallback
    _, g.AMP, g.WAVES, g.BIAS, g.PHASE = chosen
    layout_info = {}
    if random_layout:
        g.path, layout_info = _random_layout_path(g, arc_target, seed, clr)
        g.AMP = g.WAVES = g.BIAS = g.PHASE = 0.0
    jitter_y = 0.0
    if position_jitter_mm:
        jitter_y = float(np.random.default_rng(jitter_seed).uniform(-position_jitter_mm, position_jitter_mm) / 1000)
        base_path = g.path
        def jittered_path(t):
            x, y = base_path(t)
            return x, y + jitter_y * np.sin(np.pi * t)
        g.path = jittered_path
    x, y = g.path(t)
    L = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    if abs(L - arc_target) > ARC_TOLERANCE:
        raise ValueError(f"无法生成目标绳长 {arc_target:.3f}m；最近可行长度为 {L:.3f}m")
    g.N_SEG = max(48, int(round(L / 0.0115)))                 # 段长目标 ~11.5mm（落在 10.5~12.5mm）
    chain, excludes, wire_end, info = g.build()
    info.update(amp=g.AMP, waves=g.WAVES, bias=g.BIAS, phase=g.PHASE, seed=seed,
                position_jitter_y_mm=round(jitter_y * 1000, 3), **layout_info)
    import re
    _scene_dir = Path(__file__).resolve().parent / "scenes"
    base = (_scene_dir / "wire_harness_demo.xml").read_text()
    if gripper_sensor == "box":
        base = _replace_flex_pads_with_boxes(base)
    elif gripper_sensor == "sphere":
        base = _replace_flex_pads_with_spheres(base)
    elif gripper_sensor == "sphere_spring":
        base = _replace_flex_pads_with_spring_spheres(base)
    if light_seed is not None:
        base = randomize_lights(base, light_seed)
    if rope_seed is not None:
        base = randomize_rope(base, rope_seed)
    xml = _scene_dir / f"_ep_{tag}.xml"   # 独立 XML，与 mesh 同目录
    s = base
    a = s.index('      <body name="wire_seg_000"'); b = s.index('\n    </body>', a)
    s = s[:a] + chain + s[b:]
    ea = s.index('    <exclude body1="wire_seg_000"'); eb = s.index('<exclude body1="wire_tip"', ea)
    s = s[:ea] + excludes + '\n    ' + s[eb:]
    s = re.sub(r'<body name="wire_end" pos="[^"]*">', f'<body name="wire_end" pos="{wire_end}">', s)
    xml.write_text(s)
    return info, g.N_SEG, xml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=float, default=0.85, help="绳子弧长(m)")
    ap.add_argument("--seed", type=int, default=0, help="行为随机种子(抓取顺序/细节，run_expert)")
    ap.add_argument("--shape-seed", type=int, default=None,
                    help="绳形选择种子(regen_wire)；不传则沿用 --seed（向后兼容），"
                         "传了则可以固定同一绳形、只让 --seed 变化行为")
    ap.add_argument("--rope-seed", type=int, default=None,
                    help="绳子外观随机化种子；不传=不随机。只动 specular/shininess/明度，不碰颜色与半径（半径会改物理）。")
    ap.add_argument("--light-seed", type=int, default=None,
                    help="光照随机化种子；不传=不随机（默认）。"
                         "幅度目前是 provisional，真机光照分布尚未实测。")
    ap.add_argument("--gripper-sensor",
                    choices=("flex", "box", "sphere", "sphere_spring"), default="sphere",
                    help="指垫接触模型；sphere=固定硬球阵列(默认)，sphere_spring=逐球法向弹簧，"
                         "box更快，flex是连续软垫；四者夹爪/动作接口相同")
    ap.add_argument("--position-jitter-mm", type=float, default=0.0,
                    help="固定端点的横向线材轻微扰动幅度(mm)")
    ap.add_argument("--position-jitter-seed", type=int, default=None,
                    help="固定位置扰动的 seed；不传时沿用 --seed")
    ap.add_argument("--random-shape", action="store_true",
                    help="从全部满足长度、边界和柱净空约束的波形中按 shape seed 选择")
    ap.add_argument("--random-layout", action="store_true",
                    help="生成 x/y 独立的随机参数曲线；允许同一 x 对应多个 y")
    ap.add_argument("--require-initial-left-grasp", action="store_true",
                    help="正式执行前静态要求初始状态的左柱至少有一个可行抓点")
    ap.add_argument("--adaptive-standoff", action="store_true",
                    help="按当前柱子的可行抓点数量自适应选择指节防穿柱余量")
    ap.add_argument("--tactile-tare-samples", type=int, default=8,
                    help="首个动作前空载触觉 tare 的采样帧数；0 关闭 tare")
    ap.add_argument("--wrench-tare-samples", type=int, default=8,
                    help="empty-pose wrist F/T tare samples; 0 disables")
    ap.add_argument("--timestep", type=float, default=5e-4)
    ap.add_argument("--out", type=Path, required=True, help="输出 npz 路径(不含后缀)")
    ap.add_argument("--record-mode", choices=("none", "state", "tactile"), default="tactile")
    add_sensor_error_args(ap)
    ap.set_defaults(sensor_error_cfg='{"mode": "component", "full_scale": 10.0}')
    ap.add_argument("--video", type=Path, help="可选：确定性重放时同时导出 mp4")
    ap.add_argument("--video-camera",
                    choices=("overview", "closeup", "topdown", "wrist",
                             "orbbec_335l_external", "orbbec_305_wrist"),
                    default="overview")
    ap.add_argument("--posts", default=None, help="comma-separated subset of left,mid,right to restrict the expert to (default: all three)")
    ap.add_argument("--topdown-video", type=Path, help="可选：同步导出固定俯视相机 mp4")
    ap.add_argument("--video-only", action="store_true",
                    help="只重放并导出视频，不重写已有 npz/json（补相机视角用）")
    args = ap.parse_args()
    if args.arc <= 0 or args.timestep <= 0:
        ap.error("--arc and --timestep must be positive")
    if args.random_layout and (args.random_shape or args.position_jitter_mm):
        ap.error("--random-layout cannot be combined with --random-shape or --position-jitter-mm")
    if args.video_only and not (args.video or args.topdown_video):
        ap.error("--video-only requires --video or --topdown-video")
    if args.tactile_tare_samples < 0 or args.wrench_tare_samples < 0:
        ap.error("tare sample counts must be non-negative")

    args.out = args.out.expanduser().resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import importlib.util as _ilu
    def _load_port(name):
        spec = _ilu.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        mod = _ilu.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    # Load wire_harness_demo (and its GraspController dep) BEFORE
    # flip_wire_outside, so flip_wire_outside's own internal
    # `import wire_harness_demo as W` finds this exact module already
    # registered in sys.modules and reuses it, instead of creating a second,
    # divergent instance whose WIRE_COUNT_SEG never gets updated below.
    W = _load_port("wire_harness_demo")
    _load_port("insertion_grasp_demo")
    F = _load_port("flip_wire_outside")
    if args.arc < F.MIN_TASK_ARC:
        ap.error(f"--arc {args.arc:.3f}m 不足以完成固定三柱路线；最小可生产长度为 "
                 f"{F.MIN_TASK_ARC:.3f}m（含60mm动态余量）")
    shape_seed = args.shape_seed if args.shape_seed is not None else args.seed
    position_jitter_seed = (args.position_jitter_seed
                            if args.position_jitter_seed is not None else args.seed)
    tag = f"{args.out.name}_{shape_seed}"
    xml_path = None
    sidecar = args.out.with_suffix(".json")
    videos = []
    info, nseg, xml_path = regen_wire(
        args.arc, tag, shape_seed, gripper_sensor=args.gripper_sensor,
        jitter_seed=position_jitter_seed, position_jitter_mm=args.position_jitter_mm,
        random_shape_pool=args.random_shape, random_layout=args.random_layout, light_seed=args.light_seed, rope_seed=args.rope_seed,
    )
    W.WIRE_COUNT_SEG = nseg          # 不同弧长段数不同(0.80m→69, 0.90m→78)；
    try:
        m = W.load_model(xml_path); m.opt.timestep = args.timestep; d = mujoco.MjData(m)
        wire_model_meta = W.wire_model_metadata(m, nseg)
        base_scene_path = (
            Path(__file__).resolve().parent / "scenes" / "wire_harness_demo.xml")
        generator_path = Path(__file__).resolve().parent / "gen_wire_chain.py"
        xml_model_hash = hashlib.sha256(xml_path.read_bytes()).hexdigest()
        base_scene_xml_hash = hashlib.sha256(base_scene_path.read_bytes()).hexdigest()
        wire_generator_hash = hashlib.sha256(
            generator_path.read_bytes()).hexdigest()
        ctrl = F.setup_expert(m, d)
        if args.adaptive_standoff:
            name, post_xy, out_y = F.ROUTE[0]
            F.choose_gripper_standoff(m, d, ctrl, name, post_xy, out_y)
        if args.require_initial_left_grasp:
            name, post_xy, out_y = F.ROUTE[0]
            left_cands, _, _, _ = F.find_route_candidates(
                m, d, ctrl, name, post_xy, out_y, first_moving_seg=6)
            if not left_cands:
                print("[reject] no static initial-left grasp candidate")
                raise SystemExit(3)
            print(f"[precheck] initial-left candidates={len(left_cands)} "
                  f"example_seg={int(left_cands[0][0])}")
        sensors = (W.build_tactile_sensors(m, d, W.TACTILE_CONFIGS)
                   if not args.video_only and args.record_mode == "tactile" else None)
        sensor_error_model, sensor_error_seed = build_sensor_error_model(args, sensors or [])
        sensor_error_dt = 1.0 / 30.0 if sensors else None
        sensor_error_params = (
            json.dumps(sensor_error_model.sampled_params(), ensure_ascii=False)
            if sensor_error_model is not None else "")
        rec = None if args.video_only or args.record_mode == "none" else W.EpisodeRecorder(
            m, d, sensors=sensors, force_sample_hz=FORCE_SAMPLE_HZ,
            sensor_error_model=sensor_error_model,
            sensor_error_dt=sensor_error_dt,
            sensor_error_seed=sensor_error_seed)
        if rec is not None and args.wrench_tare_samples:
            rec.tare_wrench(args.wrench_tare_samples)
        if rec is not None and args.tactile_tare_samples:
            rec.tare_tactile(args.tactile_tare_samples)
        if args.video:
            # 与 305/335L 的 640x480 实机标定内参保持一致。
            videos.append(W.VideoRecorder(m, d, args.video_camera, args.video.expanduser().resolve(),
                                          30, width=640, height=480))
        if args.topdown_video:
            videos.append(W.VideoRecorder(m, d, "topdown", args.topdown_video.expanduser().resolve(),
                                          30, width=640, height=480,
                                          renderer=videos[0].renderer if videos else None))
        views = ([rec] if rec is not None else []) + videos
        viewer = Fanout(*views) if views else None
        posts = args.posts.split(",") if args.posts else None
        result = F.run_expert(
            m, d, ctrl, viewer=viewer, seed=args.seed, posts=posts,
            adaptive_standoff=args.adaptive_standoff)
        max_joint_step, max_action_step = _max_recorded_steps(rec.frames if rec is not None else [])
        has_joint_jump = max(max_joint_step, max_action_step) > MAX_RECORDED_JOINT_STEP
        if has_joint_jump:
            result["success"] = False
            result["failure_reason"] = "joint_jump"
            print(f"[reject] joint jump: state={max_joint_step:.3f} action={max_action_step:.3f} rad/frame")
        meta = dict(arc_target=args.arc, arc_actual=info["arc_len"], seed=args.seed,
                    shape_seed=shape_seed, behavior_seed=args.seed,
                    position_jitter_seed=position_jitter_seed,
                    random_shape_pool=args.random_shape,
                    random_layout=args.random_layout,
                    tactile_sensor_errors=bool(sensor_error_model is not None),
                    ee_wrench_tare_enabled=bool(
                        rec is not None and rec.ee_wrench_tare is not None),
                    ee_wrench_tare_samples=(
                        rec.ee_wrench_tare_samples if rec is not None else 0),
                    ee_wrench_tare=(
                        rec.ee_wrench_tare.tolist()
                        if rec is not None and rec.ee_wrench_tare is not None else []),
                    ee_wrench_ext_tare=(
                        rec.ee_wrench_ext_tare.tolist()
                        if rec is not None and rec.ee_wrench_ext_tare is not None else []),
                    sensor_error_seed=sensor_error_seed,
                    sensor_error_dt=sensor_error_dt,
                    sensor_error_params=sensor_error_params,
                    require_initial_left_grasp=args.require_initial_left_grasp,
                    layout_attempt=info.get("layout_attempt", 0),
                    layout_style=info.get("layout_style", -1),
                    layout_mirrored=info.get("layout_mirrored", False),
                    layout_pair_seed=info.get("layout_pair_seed", -1),
                    layout_wave_x_mm=info.get("layout_wave_x_mm", []),
                    layout_control_points=info.get("layout_control_points", 0),
                    layout_x_backtrack_mm=info.get("layout_x_backtrack_mm", 0.0),
                    layout_total_x_backtrack_mm=info.get("layout_total_x_backtrack_mm", 0.0),
                    layout_self_clearance_mm=info.get("layout_self_clearance_mm", 0.0),
                    layout_max_turn_deg=info.get("layout_max_turn_deg", 0.0),
                    layout_post_clearance_mm=info.get("layout_post_clearance_mm", 0.0),
                    layout_initial_winding=info.get("layout_initial_winding", []),
                    layout_arc_error_mm=info.get("layout_arc_error_mm", 0.0),
                    gripper_sensor=args.gripper_sensor,
                    adaptive_standoff=args.adaptive_standoff,
                    gripper_standoff_history=getattr(
                        ctrl, "gripper_standoff_history", []),
                    sphere_spring_enabled=(args.gripper_sensor == "sphere_spring"),
                    sphere_spring_stiffness_n_per_m=(
                        SPHERE_SPRING_STIFFNESS if args.gripper_sensor == "sphere_spring" else 0.0),
                    sphere_spring_damping_n_s_per_m=(
                        SPHERE_SPRING_DAMPING if args.gripper_sensor == "sphere_spring" else 0.0),
                    sphere_spring_range_m=(
                        list(SPHERE_SPRING_RANGE) if args.gripper_sensor == "sphere_spring" else []),
                    nseg=nseg, amp=info["amp"], waves=info["waves"], bias=info["bias"],
                    phase=info["phase"], timestep=args.timestep, arm="r",
                    position_jitter_y_mm=info["position_jitter_y_mm"],
                    language_instruction=("Route the rope outside the middle post."
                                          if posts == ["mid"] else
                                          "Route the rope outside all three posts."),
                    phase_prompt_map=PHASE_PROMPTS,
                    action_prompt_map=ACTION_PROMPTS,
                    semantic_schema_version="rope_route_v2",
                    schema_version=W.DATASET_SCHEMA_VERSION,
                    wire_topology_raw_schema_version=(
                        W.WIRE_TOPOLOGY_RAW_SCHEMA_VERSION),
                    wire_segment_count=nseg,
                    wire_segment_order=wire_model_meta["segment_order"],
                    wire_segment_body_ids=wire_model_meta["segment_body_ids"],
                    wire_segment_geom_ids=wire_model_meta["segment_geom_ids"],
                    wire_segment_joint_ids=wire_model_meta["segment_joint_ids"],
                    wire_segments=wire_model_meta["segments"],
                    wire_connections=wire_model_meta["connections"],
                    wire_model_hash=wire_model_meta["wire_model_hash"],
                    xml_model_hash=xml_model_hash,
                    base_scene_xml_hash=base_scene_xml_hash,
                    wire_generator_hash=wire_generator_hash,
                    fixed_scene_geometry_binding=(
                        "xml_model_hash uniquely binds the generated XML, "
                        "including fixed pillar geometry; pillar poses are not "
                        "duplicated per frame or episode"),
                    wire_topology_raw_fields={
                        "wire_xyz": "[T,wire_segment_count,3]",
                        "wire_quat": "[T,wire_segment_count,4]",
                        "wire_internal_wrench": "[T,wire_segment_count,6]",
                        "wire_external_wrench": "[T,wire_segment_count,6]",
                    },
                    wire_pose_source="data.xpos and data.xquat indexed by wire_segment_body_ids",
                    wire_pose_frame="MuJoCo world frame",
                    wire_quat_order="w,x,y,z (MuJoCo native xquat order)",
                    wire_wrench_source=(
                        "data.cfrc_int/data.cfrc_ext after explicit "
                        "mujoco.mj_rnePostConstraint"),
                    wire_wrench_components="Fx,Fy,Fz,Tx,Ty,Tz",
                    wire_wrench_native_components="Tx,Ty,Tz,Fx,Fy,Fz",
                    wire_wrench_units="N,N,N,Nm,Nm,Nm",
                    wire_wrench_frame=(
                        "MuJoCo c-frame: world-aligned axes, origin at "
                        "subtree_com[body_rootid[wire_body_id]]"),
                    wire_internal_wrench_semantics=(
                        "raw cfrc_int body-parent interaction spatial wrench; "
                        "for this nested articulated wire it contains subtree "
                        "support and is not a local tension label"),
                    wire_external_wrench_semantics=(
                        "raw cfrc_ext external spatial wrench on each wire body; "
                        "not a tension label"),
                    wire_contact_storage="flattened ragged CSR indexed by state frame",
                    wire_contact_frame_ptr_key="wire_contact_frame_ptr",
                    wire_contact_frame_index_key="wire_contact_frame_index",
                    wire_contact_timestamp_key="wire_contact_timestamp",
                    wire_contact_fields=[
                        "wire_contact_contact_index",
                        "wire_contact_wire_segment_id", "wire_contact_wire_body_id",
                        "wire_contact_wire_geom_id",
                        "wire_contact_other_wire_segment_id",
                        "wire_contact_other_body_id", "wire_contact_other_geom_id",
                        "wire_contact_geom1_id", "wire_contact_geom2_id",
                        "wire_contact_wire_is_geom2", "wire_contact_position",
                        "wire_contact_force", "wire_contact_torque",
                        "wire_contact_frame", "wire_contact_dist",
                        "wire_contact_dim", "wire_contact_efc_address",
                    ],
                    wire_contact_force_source="mujoco.mj_contactForce",
                    wire_contact_components="force_xyz,torque_xyz",
                    wire_contact_units="N,N,N,Nm,Nm,Nm",
                    wire_contact_frame_semantics=(
                        "original MuJoCo contact frame, axes stored as rows in "
                        "world coordinates; world_vector=contact_frame.T@vector"),
                    wire_contact_wrench_semantics=(
                        "force/torque acting on wire_geom_id in the saved "
                        "contact frame; mj_contactForce sign is negated when "
                        "the selected wire is original geom1"),
                    wire_contact_position_frame="MuJoCo world frame",
                    wire_contact_state_frame_count=(
                        len(rec.wire_contact_frames) if rec is not None else 0),
                    wire_contact_total_count=(
                        sum(len(c["wire_segment_id"])
                            for c in rec.wire_contact_frames)
                        if rec is not None else 0),
                    per_frame_semantic_fields=[
                        "target_pillar", "action_phase", "semantic_instruction"],
                    planned_route_order="left,mid,right",
                    record_hz=(rec.sample_hz if rec is not None else 0),
                    tactile_hz=(rec.sample_hz if rec is not None and rec.sensors else 0),
                    force_hz=(rec.force_sample_hz if rec is not None else 0),
                    carry_tactile_hz=F.CARRY_TACTILE_HZ,
                    tactile_shape=[2, 8, 12, 3],
                    tactile_order="finger(L,R),col,row,local_xyz",
                    video_fps=30 if videos else 0,
                    video_width=640 if videos else 0,
                    video_height=480 if videos else 0,
                    video_cameras=([args.video_camera] if args.video else []) +
                                  (["topdown"] if args.topdown_video else []),
                    max_joint_step=max_joint_step, max_action_step=max_action_step,
                    has_joint_jump=has_joint_jump,
                    **result)
        if rec is not None:
            _annotate_frame_semantics(rec.frames)
            rec.save(args.out.with_suffix(".npz"), meta)
        if not args.video_only:
            sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        print(f"[episode] seed={args.seed} arc={args.arc:.3f} "
              f"outside={result['outside_count']}/3 success={int(result['success'])}")
    finally:
        for video in videos:
            video.close()
        if xml_path is not None:
            xml_path.unlink(missing_ok=True)

    npz_path = args.out.with_suffix(".npz")
    video_paths = [v for v in (args.video, args.topdown_video) if v]
    ok_videos = all(p.expanduser().resolve().exists() and
                     p.expanduser().resolve().stat().st_size > 0 for p in video_paths)
    if result.get("success") and not ok_videos:
        result["success"] = False
        result["failure_reason"] = "missing_or_empty_video"
        if not args.video_only:
            meta["success"] = False
            meta["failure_reason"] = "missing_or_empty_video"
            sidecar.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        print(f"[reject] success but video missing/empty: {video_paths}")
    pass


if __name__ == "__main__":
    main()
