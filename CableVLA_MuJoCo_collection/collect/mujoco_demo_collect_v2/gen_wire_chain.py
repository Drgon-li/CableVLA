#!/usr/bin/env python3
"""Generate a ball-joint cable chain between the connectors in the base scene."""
from __future__ import annotations

import argparse
import numpy as np

# 线束在世界系中的几何锚点（与场景中的接头位置对应）
LZ = 0.7295                              # 缆线在垫面上的静止中心高度（垫顶 0.725 + 半径 0.0045）
def _connectors_from_scene():
    import re
    from pathlib import Path
    xml = (Path(__file__).resolve().parent / "scenes" / "wire_harness_demo.xml").read_text()
    out = {}
    for m in re.finditer(r'<body name="(left|right)_connector" pos="([^"]+)"(?: euler="([^"]+)")?', xml):
        pos = np.array([float(v) for v in m.group(2).split()])
        out[m.group(1)] = (pos, float(m.group(3).split()[2]) if m.group(3) else 0.0)
    return out


_CONN = _connectors_from_scene()
LEFT_CONNECTOR, CONN_TH = _CONN["left"][0], _CONN["left"][1]
RIGHT_CONNECTOR = _CONN["right"][0]
INSET = 0.041                            # 锚点(接头针脚)在接头本体 +x 方向 41mm 处
_AX = np.array([np.cos(CONN_TH), np.sin(CONN_TH)])
A_L = LEFT_CONNECTOR[:2] + INSET * _AX   # 左锚点世界 xy
A_R = RIGHT_CONNECTOR[:2] - INSET * _AX
X_L, X_R = -np.linalg.norm(A_R - A_L) / 2, np.linalg.norm(A_R - A_L) / 2   # 本地系端点 x
ORIGIN = (A_L + A_R) / 2                 # 本地系原点 = 两锚点中点


def to_world(x, y):
    """本地系(x 轴=两接头连线，原点=连线中点) -> 世界系。绳形一律在本地系里生成。"""
    c, sn = np.cos(CONN_TH), np.sin(CONN_TH)
    return c * x - sn * y + ORIGIN[0], sn * x + c * y + ORIGIN[1]

# 松弛蛇形路径参数（经搜索：弧长 ~0.78 m、|y|≤0.12 在垫内、三柱净空 ≥0）
# 波形外包 sin(pi*t) 保证两端 y=0（端点固定），故 WAVES/PHASE 可自由搜索而不动端点。
AMP, WAVES, BIAS, PHASE = 0.055, 3.5, 0.05, np.pi
N_SEG = 64                               # 段数（胶囊体数）；体数 = N_SEG + 1（含 wire_tip）
RADIUS = 0.0045
TOTAL_MASS = 0.070

def _posts_from_scene(scene: str = "scenes/wire_harness_demo.xml"):
    """Read post positions and radii from the scene, ordered by world x."""
    import os, xml.etree.ElementTree as ET
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), scene)
    found = []
    for g in ET.parse(path).getroot().iter("geom"):
        if (g.get("name") or "").startswith("post_"):
            xy = [float(v) for v in g.get("pos").split()[:2]]
            found.append((xy[0], tuple(xy), float(g.get("size").split()[0])))
    found.sort()
    return ({k: xy for k, (_, xy, _) in zip(("left", "mid", "right"), found)},
            found[0][2])


POSTS, POST_R = _posts_from_scene()


def path(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """蛇形路径：x 端到端线性；y = sin(pi*t) 外包 *（多波+偏置）。
    外包窗在 t=0/1 处为 0，故任意 WAVES/PHASE/BIAS 下两端 y 恒为 0（端点固定）。"""
    x = X_L + (X_R - X_L) * t
    y = np.sin(np.pi * t) * (AMP * np.sin(2 * np.pi * WAVES * t + PHASE) + BIAS)
    return to_world(x, y)


def to_local(x, y):
    """世界系 -> 本地系（to_world 的逆）。"""
    c, sn = np.cos(CONN_TH), np.sin(CONN_TH)
    dx, dy = x - ORIGIN[0], y - ORIGIN[1]
    return c * dx + sn * dy, -sn * dx + c * dy


def sample_equal_arclength(n_samples: int) -> tuple[np.ndarray, np.ndarray, float]:
    t = np.linspace(0, 1, 8000)
    x, y = path(t)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    length = float(s[-1])
    su = np.linspace(0, length, n_samples)
    return np.interp(su, s, x), np.interp(su, s, y), length


def build() -> tuple[str, str, str, dict]:
    xs, ys, length = sample_equal_arclength(N_SEG + 1)
    seg = length / N_SEG
    theta = np.arctan2(np.diff(ys), np.diff(xs))              # 各段方向（世界系，弧度）
    mass = TOTAL_MASS / N_SEG
    ind = "      "

    def pad(depth: int) -> str:
        return ind + "  " * depth

    joint = ('<joint name="wire_b{0:03d}" type="ball" damping="0.035" '
             'stiffness="0.03" armature="0.0008"/>')
    geom = ('<geom name="wire_c{0:03d}" type="capsule" fromto="0 0 0 {1:.6f} 0 0" '
            'size="{3:.4f}" mass="{2:.7f}" material="wire_jacket_mat" condim="3" '
            'friction="1.15 0.06 0.004" solref="0.01 0.9" solimp="0.95 0.99 0.0001"/>')

    lines: list[str] = []
    _c, _sn = np.cos(-CONN_TH), np.sin(-CONN_TH)                  # 世界 -> 接头本体系
    _d = np.array([xs[0] - LEFT_CONNECTOR[0], ys[0] - LEFT_CONNECTOR[1]])
    p0 = np.array([_c * _d[0] - _sn * _d[1], _sn * _d[0] + _c * _d[1], LZ - LEFT_CONNECTOR[2]])
    lines.append(f'{ind}<body name="wire_seg_000" pos="{p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}" '
                 f'euler="0 0 {theta[0] - CONN_TH:.4f}" childclass="wire">')
    lines.append(f'{pad(1)}  ' + joint.format(0))
    lines.append(f'{pad(1)}  ' + geom.format(0, seg, mass, RADIUS))
    for k in range(1, N_SEG):
        depth = k + 1
        lines.append(f'{pad(depth - 1)}<body name="wire_seg_{k:03d}" pos="{seg:.6f} 0 0" '
                     f'euler="0 0 {theta[k] - theta[k - 1]:.4f}">')
        lines.append(f'{pad(depth)}' + joint.format(k))
        lines.append(f'{pad(depth)}' + geom.format(k, seg, mass, RADIUS))
    # 末端 wire_tip（无关节，weld 到右接头）
    tip_depth = N_SEG
    lines.append(f'{pad(tip_depth)}<body name="wire_tip" pos="{seg:.6f} 0 0">')
    lines.append(f'{pad(tip_depth)}  <geom name="wire_tip_g" type="sphere" size="{RADIUS:.4f}" '
                 f'material="wire_jacket_mat" contype="0" conaffinity="0"/>')
    lines.append(f'{pad(tip_depth)}</body>')
    # 关闭 N_SEG 个 wire_seg 体（wire_tip 已自闭合）
    for depth in range(N_SEG, 0, -1):
        lines.append(pad(depth - 1) + "</body>")
    chain = "\n".join(lines)

    excludes = "\n".join(
        f'    <exclude body1="wire_seg_{k:03d}" body2="wire_seg_{k + 1:03d}"/>'
        for k in range(N_SEG - 1)
    ) + f'\n    <exclude body1="wire_seg_{N_SEG - 1:03d}" body2="wire_tip"/>'

    _d = np.array([xs[-1] - RIGHT_CONNECTOR[0], ys[-1] - RIGHT_CONNECTOR[1]])
    we = np.array([_c * _d[0] - _sn * _d[1], _sn * _d[0] + _c * _d[1], LZ - RIGHT_CONNECTOR[2]])
    wire_end = f'{we[0]:.6f} {we[1]:.6f} {we[2]:.6f}'

    clear = {k: float(np.min(np.hypot(xs - px, ys - py)) - POST_R - RADIUS)
             for k, (px, py) in POSTS.items()}
    info = {"arc_len": length, "seg_mm": seg * 1000, "n_bodies": N_SEG + 1,
            "clearance_mm": {k: round(v * 1000, 1) for k, v in clear.items()}}
    return chain, excludes, wire_end, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="目录：另存 wire_chain.txt / wire_excludes.txt / wire_end.txt")
    args = ap.parse_args()
    chain, excludes, wire_end, info = build()
    print(f"# arc_len={info['arc_len']:.3f} m  seg={info['seg_mm']:.2f} mm  "
          f"bodies={info['n_bodies']}  post_clearance(mm)={info['clearance_mm']}")
    if args.out:
        import os
        open(os.path.join(args.out, "wire_chain.txt"), "w").write(chain)
        open(os.path.join(args.out, "wire_excludes.txt"), "w").write(excludes)
        open(os.path.join(args.out, "wire_end.txt"), "w").write(wire_end)
        print(f"# wrote chain/excludes/wire_end to {args.out}  (wire_end local pos = {wire_end})")
    else:
        print(chain)


if __name__ == "__main__":
    main()
