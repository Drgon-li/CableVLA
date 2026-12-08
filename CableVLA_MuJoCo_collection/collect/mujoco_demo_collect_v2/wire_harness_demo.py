#!/usr/bin/env python3
"""Wire-routing simulation, contact sensing, and synchronized episode recording."""
from __future__ import annotations

import argparse
import os
import hashlib
import sys
import time
from pathlib import Path

from PIL import Image

import mujoco
import json
import numpy as np

from insertion_grasp_demo import (
    ArmIK, GraspController, RM75_JOINT_LIMIT_RAD, name2id)



REPO_ROOT = Path(__file__).resolve().parent
_SCRIPTS = REPO_ROOT.parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from tactile_sensor import (  # noqa: E402
    TactileSensorConfig,
    build_tactile_sensors as build_rigid_tactile_sensors,
    compute_all_tactile_vectors_single_pass as compute_rigid_tactile_vectors_single_pass,
)
from flex_tactile_sensor import (  # noqa: E402
    build_flex_tactile_sensors,
    compute_flex_tactile_vectors_single_pass,
)

DEFAULT_SCENE = REPO_ROOT / "scenes" / "wire_harness_demo.xml"
WIRE_NAME = "wire"
WIRE_COUNT = 49
WIRE_COUNT_SEG = 80          # 高保真 cable 场景的 wire_seg_XXX 段数
WRIST_CAMERAS = ("r_wrist_rgbd", "l_wrist_rgbd")
WIRE_GRASP_ARM = "r"
_EE_WRENCH_ADR: dict[int, tuple[int, int]] = {}
_GRIPPER_SUBTREE_BODIES: dict[int, np.ndarray] = {}
_SPHERE_PAD_GEOM_IDS: dict[int, frozenset[int]] = {}
_SPHERE_PAD_SLIDE_JOINT_IDS: dict[int, frozenset[int]] = {}
WIRE_TOPOLOGY_RAW_SCHEMA_VERSION = "wire_topology_raw_v1"
DATASET_SCHEMA_VERSION = "wire_collect_v3"
WIRE_TOPOLOGY_RAW_REQUIRED_FIELDS = (
    "wire_xyz",
    "wire_quat",
    "wire_internal_wrench",
    "wire_external_wrench",
    "wire_contact_frame_ptr",
    "wire_contact_frame_index",
    "wire_contact_timestamp",
    "wire_contact_wire_segment_id",
    "wire_contact_wire_body_id",
    "wire_contact_wire_geom_id",
    "wire_contact_other_body_id",
    "wire_contact_other_geom_id",
    "wire_contact_position",
    "wire_contact_force",
    "wire_contact_torque",
    "wire_contact_frame",
    "wire_contact_dist",
)


def inspect_wire_topology_raw_schema(npz) -> dict:
    """Identify legacy episodes or fail fast on incomplete topology raw data.

    This helper never synthesizes missing arrays.  Existing consumers that do
    not read topology remain compatible; a topology consumer should call this
    immediately after np.load.
    """
    keys = set(npz.files if hasattr(npz, "files") else npz.keys())
    version_key = "meta_wire_topology_raw_schema_version"
    if version_key not in keys:
        return {
            "available": False,
            "schema_version": "legacy_without_wire_topology_raw",
            "missing_fields": sorted(set(WIRE_TOPOLOGY_RAW_REQUIRED_FIELDS) - keys),
        }
    version = str(np.asarray(npz[version_key]).item())
    if version != WIRE_TOPOLOGY_RAW_SCHEMA_VERSION:
        raise ValueError(f"unsupported wire topology raw schema: {version}")
    missing = sorted(set(WIRE_TOPOLOGY_RAW_REQUIRED_FIELDS) - keys)
    if missing:
        raise KeyError(
            f"{version} episode is missing required raw fields: {missing}")
    return {"available": True, "schema_version": version, "missing_fields": []}


class JointLimitViolation(RuntimeError):
    pass


class ContactForceViolation(RuntimeError):
    pass


CTRL_LIMIT_TOL_RAD = 1e-9
QPOS_LIMIT_TOL_RAD = 1e-3   # 322mm 力臂上 = 0.32mm

EE_WRENCH_LIMIT_N = 200.0
GRIP_FORCE_LIMIT_N = 500.0


def assert_within_hardware_limits(arrs, path) -> None:
    """逐帧检查 qpos[:7] / ctrl_arm[:7]，任一越 RM75 硬限位就抛错并报清楚是哪一帧哪个关节。"""
    for key, tol in (("qpos", QPOS_LIMIT_TOL_RAD), ("ctrl_arm", CTRL_LIMIT_TOL_RAD)):
        if key not in arrs:
            raise JointLimitViolation(f"{path}: 存盘数组缺少 {key}，无法校验关节限位")
        a = np.asarray(arrs[key], dtype=np.float64)
        if a.ndim != 2 or a.shape[1] < 7:
            raise JointLimitViolation(f"{path}: {key} 形状 {a.shape} 不是 (T,>=7)")
        excess = np.abs(a[:, :7]) - RM75_JOINT_LIMIT_RAD
        bad = excess > tol
        if bad.any():
            f, j = (int(x) for x in np.argwhere(bad)[0])
            lim = RM75_JOINT_LIMIT_RAD[j]
            raise JointLimitViolation(
                f"episode={path} 越 RM75 硬限位: {key} frame={f} joint=J{j+1} "
                f"value={a[f, j]:.6f} lower={-lim:.6f} upper={lim:.6f} "
                f"最大越限={excess.max():.3e}rad tol={tol:.0e} "
                f"(共 {int(bad.any(axis=1).sum())}/{a.shape[0]} 帧越限)"
            )
        print(f"[limits] {key}: 最大越限 {excess.max():+.3e} rad (tol {tol:.0e}) ✓")

    # 接触力：撞柱/穿模会在单帧打出上千牛，整条 episode 作废，不落盘。
    for key, limit in (("ee_wrench", EE_WRENCH_LIMIT_N),
                       ("grip_force", GRIP_FORCE_LIMIT_N)):
        if key not in arrs:
            continue
        a = np.abs(np.asarray(arrs[key], dtype=np.float64))
        if a.size == 0:
            continue
        peak = float(a.max())
        if peak > limit:
            f = int(np.unravel_index(a.argmax(), a.shape)[0])
            phase = ""
            if "phase" in arrs:
                try:
                    phase = f" phase={np.asarray(arrs['phase'])[f]}"
                except Exception:
                    pass
            raise ContactForceViolation(
                f"episode={path} 接触力越限: {key} frame={f}{phase} "
                f"peak={peak:.1f}N limit={limit:.0f}N "
                f"(超限帧数 {int((a > limit).any(axis=tuple(range(1, a.ndim))).sum()) if a.ndim > 1 else int((a > limit).sum())}"
                f"/{a.shape[0]}) —— 多为夹爪撞立柱,该 episode 不录用"
            )
        print(f"[limits] {key}: 峰值 {peak:.1f}N (limit {limit:.0f}N) ✓")
# 右臂基座在 world (0.478, 0.061)，抓点内移(x 变小)= 离机器人更远、不被夹爪/立柱遮挡。
WIRE_GRASP_SEG = 34      # 绳中段、居中臂可达、离三柱>50mm
WIRE_GRASP_BODY = f"wire_seg_{WIRE_GRASP_SEG:03d}"
# 接近时不把夹爪张满：张满(ctrl=0)开口 93mm、单指伸出 47mm，会甩进 post_right 里。
# 绳子才 9mm 粗，窄开口足够，手指伸出量骤降 → 立柱碰撞消失，且不必再靠倾斜去躲。
PREGRASP_GRIP = 120      # 指面间隙 33mm(容得下 9mm 的绳)，单指伸出仅 20.7mm → 不会甩进立柱
GRASP_GRIP = 216
TACTILE_TARGET_N = 1.5   # 仅作起始试探力；真正的力由滑移检测决定
TACTILE_MAX_N = 4.0      # 超过就是在压变形了，回退
CTRL_CONTACT = 175       # 低于此值一律匀速合拢，忽略力读数
TACTILE_CONFIGS = tuple(
    TactileSensorConfig(sensor_name=f"r_pad_flex_{side}_tactile", site_name=f"r_touch_face_{side}",
                        cols=8, rows=12, interval=0.0012, hertz_interval_reference=0.0012,
                        hertz_force_reference=1.1, hertz_radius_scale=1.1,
                        hertz_radius_min_scale=0.7, hertz_radius_max_scale=2.8)
    for side in ("L", "R")
)


def _uses_flex_pads(model: mujoco.MjModel) -> bool:
    return mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_FLEX, "r_pad_flex_L"
    ) >= 0


def _sphere_pad_geom_ids(model: mujoco.MjModel) -> frozenset[int]:
    """Return the exact physical sphere contact geoms for this compiled model."""
    key = id(model)
    if key not in _SPHERE_PAD_GEOM_IDS:
        ids = frozenset(
            geom_id for geom_id in range(model.ngeom)
            if (mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            ) or "").startswith("r_padsph_")
        )
        if ids and len(ids) != 2 * 8 * 12:
            raise RuntimeError(
                f"sphere tactile backend has {len(ids)} pad spheres; expected 192"
            )
        _SPHERE_PAD_GEOM_IDS[key] = ids
    return _SPHERE_PAD_GEOM_IDS[key]


def _sphere_pad_slide_joint_ids(model: mujoco.MjModel) -> frozenset[int]:
    """Return the optional one-normal-slide-joint-per-sphere spring backend."""
    key = id(model)
    if key not in _SPHERE_PAD_SLIDE_JOINT_IDS:
        ids = frozenset(
            joint_id for joint_id in range(model.njnt)
            if (mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ) or "").startswith("r_padsph_slide_")
        )
        if ids and len(ids) != 2 * 8 * 12:
            raise RuntimeError(
                f"spring sphere backend has {len(ids)} slide joints; expected 192"
            )
        _SPHERE_PAD_SLIDE_JOINT_IDS[key] = ids
    return _SPHERE_PAD_SLIDE_JOINT_IDS[key]


def _sphere_only_contact_filter(model, inherited_filter=None):
    """Accept only contacts whose physical sensor-side geom is a pad sphere."""
    sphere_ids = _sphere_pad_geom_ids(model)
    if not sphere_ids:
        return inherited_filter

    def accept(contact):
        is_sphere_contact = (
            int(contact.geom1) in sphere_ids or int(contact.geom2) in sphere_ids
        )
        return is_sphere_contact and (
            inherited_filter is None or inherited_filter(contact)
        )

    return accept


def _validate_sphere_backend(model: mujoco.MjModel) -> None:
    """Fail closed unless sphere, backing and BOX modes are physically separate."""
    sphere_ids = _sphere_pad_geom_ids(model)
    if not sphere_ids:
        return
    slide_joint_ids = _sphere_pad_slide_joint_ids(model)
    padbox_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        for geom_id in range(model.ngeom)
        if (mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        ) or "").startswith("r_padbox_")
    ]
    if padbox_names:
        raise RuntimeError(
            f"sphere tactile backend also contains {len(padbox_names)} multi-BOX geoms"
        )
    if slide_joint_ids:
        expected_range = np.array([-0.00030, 0.00005])
        for joint_id in slide_joint_ids:
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ) or f"joint_{joint_id}"
            dof_id = int(model.jnt_dofadr[joint_id])
            if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
                raise RuntimeError(f"spring sphere joint {name} is not a slide joint")
            if not np.allclose(model.jnt_axis[joint_id], [0.0, 1.0, 0.0], atol=1e-9):
                raise RuntimeError(f"spring sphere joint {name} axis is not local +Y")
            if not np.allclose(model.jnt_range[joint_id], expected_range, atol=1e-9):
                raise RuntimeError(f"spring sphere joint {name} has wrong travel range")
            if not np.isclose(float(model.jnt_stiffness[joint_id]), 350.0):
                raise RuntimeError(f"spring sphere joint {name} has wrong stiffness")
            if not np.isclose(float(model.dof_damping[dof_id]), 0.67):
                raise RuntimeError(f"spring sphere joint {name} has wrong damping")
            if not np.isclose(float(model.dof_armature[dof_id]), 0.0005):
                raise RuntimeError(f"spring sphere joint {name} has wrong armature")
            if not np.allclose(model.jnt_solref[joint_id], [0.001, 1.0], atol=1e-12):
                raise RuntimeError(f"spring sphere joint {name} has wrong limit solref")
            if not np.allclose(
                    model.jnt_solimp[joint_id, :3], [0.99, 0.999, 0.0001], atol=1e-12):
                raise RuntimeError(f"spring sphere joint {name} has wrong limit solimp")
    for side in ("L", "R"):
        backing_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"r_grip_{side}"
        )
        if backing_id < 0:
            raise RuntimeError(f"sphere tactile backend is missing r_grip_{side} backing")
        if (int(model.geom_contype[backing_id]) != 0
                or int(model.geom_conaffinity[backing_id]) != 0):
            raise RuntimeError(
                f"sphere backing r_grip_{side} must be collision-disabled"
            )
        side_ids = [
            geom_id for geom_id in sphere_ids
            if (mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
            ) or "").startswith(f"r_padsph_{side}_")
        ]
        if len(side_ids) != 8 * 12:
            raise RuntimeError(
                f"sphere tactile side {side} has {len(side_ids)} spheres; expected 96"
            )
        side_slide_ids = [
            joint_id for joint_id in slide_joint_ids
            if (mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ) or "").startswith(f"r_padsph_slide_{side}_")
        ]
        if slide_joint_ids and len(side_slide_ids) != 8 * 12:
            raise RuntimeError(
                f"spring sphere side {side} has {len(side_slide_ids)} joints; expected 96"
            )
        for geom_id in side_ids:
            body_id = int(model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or ""
            if slide_joint_ids and not body_name.startswith(f"r_padsph_body_{side}_"):
                raise RuntimeError(
                    f"spring sphere geom is not owned by a compliant body: {body_name}"
                )
        backing_front = (
            float(model.geom_pos[backing_id, 1])
            + float(model.geom_size[backing_id, 1])
        )

        def sphere_tip_y(geom_id: int) -> float:
            geom_y = float(model.geom_pos[geom_id, 1])
            body_id = int(model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or ""
            # Fixed geoms share the backing's parent frame. Spring geoms are
            # at the origin of their own child body, whose pos is expressed
            # in that same parent frame.
            if body_name.startswith(f"r_padsph_body_{side}_"):
                geom_y += float(model.body_pos[body_id, 1])
            return geom_y + float(model.geom_size[geom_id, 0])

        sphere_tip = min(
            sphere_tip_y(geom_id) for geom_id in side_ids
        )
        if sphere_tip - backing_front < 0.00029:
            raise RuntimeError(
                f"sphere side {side} protrusion is only "
                f"{(sphere_tip - backing_front) * 1000:.3f}mm; expected at least 0.3mm"
            )


def build_tactile_sensors(model, data, configs):
    if _uses_flex_pads(model):
        return build_flex_tactile_sensors(model, data, configs)
    _validate_sphere_backend(model)
    return build_rigid_tactile_sensors(model, data, configs)


def _compute_spring_sphere_tactile_vectors(
    model, data, sensors, output_3d=True, contact_filter=None
):
    """Feed jointed sphere contacts into their parent fingertip sensor.

    Generic rigid tactile ownership uses body_weldid. A slide-jointed sphere
    intentionally has a different weld island from the fixed sensor site, so
    it must be associated by its exact r_padsph_{L,R}_ geom name. Force
    transformation and Hertz spatial diffusion remain unchanged.
    """
    side_sensors = {}
    for sensor in sensors:
        site_name = sensor.config.site_name
        for side in ("L", "R"):
            if site_name.endswith(f"_{side}"):
                side_sensors[side] = sensor
                break
    if set(side_sensors) != {"L", "R"}:
        raise RuntimeError("spring sphere backend requires L/R fingertip sensors")

    for sensor in sensors:
        sensor.begin_step(output_3d=output_3d)
    force6 = np.zeros(6, dtype=np.float64)
    sphere_ids = _sphere_pad_geom_ids(model)
    for contact_idx in range(int(data.ncon)):
        contact = data.contact[contact_idx]
        if contact_filter is not None and not contact_filter(contact):
            continue
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        sphere_geom = geom1 if geom1 in sphere_ids else geom2 if geom2 in sphere_ids else -1
        if sphere_geom < 0:
            continue
        sphere_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, sphere_geom
        ) or ""
        side = "L" if sphere_name.startswith("r_padsph_L_") else (
            "R" if sphere_name.startswith("r_padsph_R_") else ""
        )
        if not side:
            raise RuntimeError(f"unowned spring sphere geom: {sphere_name}")
        sensor = side_sensors[side]
        weld1 = int(model.body_weldid[int(model.geom_bodyid[geom1])])
        weld2 = int(model.body_weldid[int(model.geom_bodyid[geom2])])
        if sphere_geom == geom1:
            weld1 = sensor.site_body_weldid
        else:
            weld2 = sensor.site_body_weldid
        mujoco.mj_contactForce(model, data, contact_idx, force6)
        sensor.accumulate_contact(contact, weld1, weld2, force6)

    vectors = []
    for sensor in sensors:
        sensor_data = sensor.finish_step()
        vectors.append(
            sensor.last_force_xyz.copy() if output_3d
            else sensor_data[:sensor.sensor_total_num].copy()
        )
    return vectors


def compute_all_tactile_vectors_single_pass(
    model, data, sensors, output_3d=True, contact_filter=None
):
    if _uses_flex_pads(model):
        return compute_flex_tactile_vectors_single_pass(
            model, data, sensors, output_3d=output_3d, contact_filter=contact_filter
        )
    contact_filter = _sphere_only_contact_filter(model, contact_filter)
    if _sphere_pad_slide_joint_ids(model):
        return _compute_spring_sphere_tactile_vectors(
            model, data, sensors, output_3d=output_3d,
            contact_filter=contact_filter,
        )
    return compute_rigid_tactile_vectors_single_pass(
        model, data, sensors, output_3d=output_3d, contact_filter=contact_filter
    )
GRASP_TOL = 0.002      # 抓取点对准容差(m)：绳子半径才 4.5mm
LIFT_TOL = 0.005
WIRE_PRE_Z = 0.880
WIRE_LIFT_Z = 0.850      # 绳子跟到 ~0.83，高出截短后的柱顶(0.765) 65mm，平移不会被挡
WIRE_GRASP_XY = np.array([0.2150, 0.0500], dtype=np.float64)
WIRE_GRASP_Z = 0.744
# 抓稳后不需要外力：0.5N 向上力足以托起 51g，而整根绳只有 70g —— 那是隐形吊绳，不是抓取。
WIRE_GRASP_ASSIST_FORCE = 0.0
WIRE_SETTLE_MAX = 1.5    # 静置上限(s)：落爪前会重新测绳子位置，不必等它彻底停(它也停不下来)
WIRE_SETTLE_VEL = 0.02   # 绳子所有 dof 速度都低于此值才算停稳
# 绕柱放置：post_right 在 (0.16, -0.025) r=0.018，柱面 x=0.178，
# 故从 x=0.21 的通道横移到 -y 侧即绕过外圈，无需越过柱顶。
POST_RIGHT = np.array([0.16, -0.025])   # 柱心，半径 0.018，柱身 z=0.725~0.805
ROUTE_Y = -0.095         # 柱子外侧(-y)：绳子要被拖到这里
CROSS_Z = 0.850          # 平移到柱侧时的高度：必须让绳子高过柱顶 0.765
DRAG_Z = 0.742           # 贴着桌面拖/放的高度
OUTSIDE_Y = -0.11        # 扫到这个 y：越过所有柱子(y∈[-0.025,0.055])到 -y 外侧
OUTSIDE_LINE = -0.06     # 判定"在外侧"的界线：柱子最负 y(-0.025) 再往外

# 前倾预抓姿态：缩短第一抓路径，并避免腕部相机正对机器人底座。
INITIAL_ARM_JOINTS = {
    "r_joint1": 0.543398654,
    "r_joint2": 1.337653799,
    "r_joint3": 0.998397855,
    "r_joint4": -0.663154754,
    "r_joint5": 1.842107788,
    "r_joint6": -2.009129853,
    "r_joint7": 1.481188419,
}

FREE_CAMERA_PRESETS = {
    "overview": {"lookat": (0.08, 0.00, 0.88), "distance": 1.35, "azimuth": 90.0, "elevation": -18.0},
    "closeup": {"lookat": (0.08, 0.00, 0.82), "distance": 0.78, "azimuth": 90.0, "elevation": -24.0},
    "topdown": {"lookat": (0.02, 0.00, 0.76), "distance": 1.05, "azimuth": -90.0, "elevation": -60.0},
}


def ee_wrench(model, data) -> np.ndarray:
    """Return flange-site wrist F/T as [Fx, Fy, Fz, Tx, Ty, Tz]."""
    key = id(model)
    if key not in _EE_WRENCH_ADR:
        force_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "r_ee_force")
        torque_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "r_ee_torque")
        if force_id < 0 or torque_id < 0:
            raise RuntimeError("collect_v2 scene is missing r_ee_force/r_ee_torque")
        _EE_WRENCH_ADR[key] = (
            int(model.sensor_adr[force_id]), int(model.sensor_adr[torque_id])
        )
    force_adr, torque_adr = _EE_WRENCH_ADR[key]
    return np.concatenate((
        data.sensordata[force_adr:force_adr + 3],
        data.sensordata[torque_adr:torque_adr + 3],
    )).copy()


def _gripper_subtree_bodies(model: mujoco.MjModel) -> np.ndarray:
    """Body ids of the 4B4C gripper subtree (root included)."""
    key = id(model)
    if key not in _GRIPPER_SUBTREE_BODIES:
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_4b4c_base")
        if root < 0:
            raise RuntimeError("collect_v2 scene is missing body r_4b4c_base")
        ids = [root]
        for body_id in range(root + 1, model.nbody):      # children always follow parents
            if int(model.body_parentid[body_id]) in ids:
                ids.append(body_id)
        _GRIPPER_SUBTREE_BODIES[key] = np.array(ids, dtype=np.int32)
    return _GRIPPER_SUBTREE_BODIES[key]


def ee_wrench_ext(model, data) -> np.ndarray:
    """External contact wrench on the gripper, at the r_ft site, in site frame.

    `ee_wrench()` reads MuJoCo's site force/torque sensor, which reports the
    *total* load carried through the flange — gripper weight and inertial terms
    included.  That is what a raw F/T cell measures, not what the wire does to
    the fingers.  This is the gravity/inertia-free half: sum `cfrc_ext` (contact
    and applied forces only — verified: gravity is absent) over the gripper
    subtree, so internal linkage/equality forces cancel pairwise.

    cfrc_ext is [torque, force], world-aligned, about subtree_com of the
    kinematic root; both are rotated into the site frame and the moment is
    shifted to the site origin.
    """
    mujoco.mj_rnePostConstraint(model, data)                  # fills cfrc_ext
    bodies = _gripper_subtree_bodies(model)
    w = data.cfrc_ext[bodies].sum(axis=0)
    torque_w, force_w = w[:3], w[3:]
    com = data.subtree_com[int(model.body_rootid[bodies[0]])]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_ft")
    if site < 0:
        raise RuntimeError("collect_v2 scene is missing site r_ft")
    p = data.site_xpos[site]
    torque_at_site = torque_w + np.cross(com - p, force_w)
    rot = data.site_xmat[site].reshape(3, 3)                  # site->world
    return np.concatenate((rot.T @ force_w, rot.T @ torque_at_site))


def _wire_segment_mapping(
    model: mujoco.MjModel, nseg: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve and validate the canonical wire_seg_000.. ordering."""
    body_ids, geom_ids, joint_ids = [], [], []
    for segment_id in range(int(nseg)):
        body_name = f"wire_seg_{segment_id:03d}"
        geom_name = f"wire_c{segment_id:03d}"
        joint_name = f"wire_b{segment_id:03d}"
        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if min(body_id, geom_id, joint_id) < 0:
            raise RuntimeError(
                f"wire segment mapping incomplete at segment {segment_id}: "
                f"body={body_id} geom={geom_id} joint={joint_id}")
        if int(model.geom_bodyid[geom_id]) != body_id:
            raise RuntimeError(f"{geom_name} is not owned by {body_name}")
        if int(model.jnt_bodyid[joint_id]) != body_id:
            raise RuntimeError(f"{joint_name} is not owned by {body_name}")
        body_ids.append(body_id)
        geom_ids.append(geom_id)
        joint_ids.append(joint_id)
    return (
        np.asarray(body_ids, dtype=np.int32),
        np.asarray(geom_ids, dtype=np.int32),
        np.asarray(joint_ids, dtype=np.int32),
    )


def _joint_type_name(joint_type: int) -> str:
    names = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }
    return names.get(int(joint_type), f"unknown_{int(joint_type)}")


def wire_model_metadata(model: mujoco.MjModel, nseg: int) -> dict:
    """Return JSON-safe compiled wire mapping and physical parameters."""
    body_ids, geom_ids, joint_ids = _wire_segment_mapping(model, nseg)
    body_to_segment = {
        int(body_id): int(segment_id)
        for segment_id, body_id in enumerate(body_ids)
    }
    segments, connections = [], []
    for segment_id, (body_id, geom_id, joint_id) in enumerate(
            zip(body_ids, geom_ids, joint_ids, strict=True)):
        body_id, geom_id, joint_id = int(body_id), int(geom_id), int(joint_id)
        parent_body_id = int(model.body_parentid[body_id])
        joint_type = int(model.jnt_type[joint_id])
        dof_adr = int(model.jnt_dofadr[joint_id])
        dof_count = 3 if joint_type == int(mujoco.mjtJoint.mjJNT_BALL) else (
            6 if joint_type == int(mujoco.mjtJoint.mjJNT_FREE) else 1)
        size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
        if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            raise RuntimeError(
                f"wire segment {segment_id} geom is not a capsule")
        parent_segment_id = body_to_segment.get(parent_body_id, -1)
        segment = {
            "segment_id": int(segment_id),
            "body_id": body_id,
            "body_name": f"wire_seg_{segment_id:03d}",
            "geom_id": geom_id,
            "geom_name": f"wire_c{segment_id:03d}",
            "geom_type": "capsule",
            "length_m": float(2.0 * size[1]),
            "capsule_total_length_m": float(2.0 * (size[1] + size[0])),
            "radius_m": float(size[0]),
            "geom_size": size.tolist(),
            "mass_kg": float(model.body_mass[body_id]),
            "parent_segment_id": int(parent_segment_id),
            "parent_body_id": parent_body_id,
            "parent_body_name": (
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, parent_body_id) or ""),
            "kinematic_root_body_id": int(model.body_rootid[body_id]),
            "joint_id": joint_id,
            "joint_name": f"wire_b{segment_id:03d}",
            "joint_type": _joint_type_name(joint_type),
            "joint_stiffness": float(model.jnt_stiffness[joint_id]),
            "joint_damping": np.asarray(
                model.dof_damping[dof_adr:dof_adr + dof_count],
                dtype=np.float64).tolist(),
            "joint_armature": np.asarray(
                model.dof_armature[dof_adr:dof_adr + dof_count],
                dtype=np.float64).tolist(),
            "joint_solref": np.asarray(
                model.jnt_solref[joint_id], dtype=np.float64).tolist(),
            "joint_solimp": np.asarray(
                model.jnt_solimp[joint_id], dtype=np.float64).tolist(),
            "contact_condim": int(model.geom_condim[geom_id]),
            "contact_friction": np.asarray(
                model.geom_friction[geom_id], dtype=np.float64).tolist(),
            "contact_solref": np.asarray(
                model.geom_solref[geom_id], dtype=np.float64).tolist(),
            "contact_solimp": np.asarray(
                model.geom_solimp[geom_id], dtype=np.float64).tolist(),
            "contact_margin_m": float(model.geom_margin[geom_id]),
            "contact_gap_m": float(model.geom_gap[geom_id]),
            "contact_contype": int(model.geom_contype[geom_id]),
            "contact_conaffinity": int(model.geom_conaffinity[geom_id]),
        }
        segments.append(segment)
        connections.append({
            "child_segment_id": int(segment_id),
            "parent_segment_id": int(parent_segment_id),
            "parent_body_id": parent_body_id,
            "joint_id": joint_id,
            "joint_type": segment["joint_type"],
        })
    canonical = {
        "segment_order": [f"wire_seg_{i:03d}" for i in range(int(nseg))],
        "segments": segments,
        "connections": connections,
    }
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        **canonical,
        "segment_body_ids": body_ids.tolist(),
        "segment_geom_ids": geom_ids.tolist(),
        "segment_joint_ids": joint_ids.tolist(),
        "wire_model_hash": hashlib.sha256(encoded).hexdigest(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wire harness flex scene viewer (scene-only).")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--headless", action="store_true", help="不弹窗，仅加载并步进校验场景。")
    parser.add_argument("--duration", type=float, default=1.0,
                        help="headless 校验或 viewer 空步进的时长(s)。")
    parser.add_argument("--camera", default="overview",
                        help="初始相机名（overview / closeup / topdown）。")
    parser.add_argument("--straight", action="store_true", help="保留 XML 默认直线，不初始化为 S 形。")
    parser.add_argument("--scene-only", action="store_true", help="兼容旧命令；当前脚本始终只加载场景。")
    parser.add_argument("--save-rgbd", type=Path, default=None,
                        help="保存左右腕部相机 RGBD 到指定目录后退出。")
    parser.add_argument("--rgbd-width", type=int, default=640, help="RGBD 图像宽度。")
    parser.add_argument("--rgbd-height", type=int, default=480, help="RGBD 图像高度。")
    parser.add_argument("--grasp-wire", action="store_true",
                        help="执行右臂从上到下竖直抓取线束并抬起的 demo。")
    parser.add_argument("--video", type=Path, default=None,
                        help="离屏录制 mp4（自动 headless）。")
    parser.add_argument("--video-fps", type=int, default=30, help="录制帧率。")
    parser.add_argument("--lift-z", type=float, default=None,
                        help=f"抬起后腕部目标高度(m)，默认 {WIRE_LIFT_Z}。")
    parser.add_argument("--timestep", type=float, default=None,
                        help="覆盖场景 timestep(s)。场景默认 1e-4；5e-4 快 2.7 倍，1e-3 快 5 倍。")
    parser.add_argument("--grasp-seg", type=int, default=WIRE_GRASP_SEG,
                        help=f"抓取的绳段索引(0..63)，越小越远离右臂，默认 {WIRE_GRASP_SEG}。")
    parser.add_argument("--route-outside", action="store_true",
                        help="抓起后把线束绕到 post_right 外侧(-y)放下。")
    return parser.parse_args()


class VideoRecorder:
    """鸭子类型替代 viewer：每次 sync() 抓一帧离屏图像。"""

    def __init__(self, model, data, camera: str, path: Path, fps: int,
                 width: int = 640, height: int = 480, renderer=None):
        self.model, self.data, self.path, self.fps = model, data, path, fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        import imageio.v2 as imageio
        self.writer = imageio.get_writer(str(self.path), fps=fps)
        self.renderer = renderer or mujoco.Renderer(model, height=height, width=width)
        self._owns_renderer = renderer is None
        self.cam = mujoco.MjvCamera()
        name = {"wrist": "orbbec_305_wrist", "topdown": "orbbec_335l_external"}.get(camera, camera)
        camid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if camid >= 0:
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = camid
        else:
            preset = FREE_CAMERA_PRESETS.get(camera, FREE_CAMERA_PRESETS["overview"])
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.cam.lookat[:] = preset["lookat"]
            self.cam.distance = preset["distance"]
            self.cam.azimuth = preset["azimuth"]
            self.cam.elevation = preset["elevation"]
        self.frame_count = 0
        self._next_t = 0.0

    def sync(self) -> None:
        if self.data.time + 1e-12 < self._next_t:
            return
        self._next_t += 1.0 / self.fps
        if self._next_t <= self.data.time:
            self._next_t = float(self.data.time) + 1.0 / self.fps
        self.renderer.update_scene(self.data, camera=self.cam)
        self.writer.append_data(self.renderer.render())
        self.frame_count += 1

    def close(self) -> None:
        if self._owns_renderer:
            self.renderer.close()
        self.writer.close()
        print(f"[video] {self.path} frames={self.frame_count} fps={self.fps}")



class EpisodeRecorder:
    """Record 30 Hz state/tactile frames and an independent 100 Hz force stream.

    接入方式和录视频完全一样——viewer 这个参数已贯穿 run_wire_grasp→route→move_arm_to，
    不用改任何控制逻辑。每 8 个物理步触发一次(≈250Hz @ 5e-4)，可后期降采样。
    """

    def __init__(self, model, data, arm: str = WIRE_GRASP_ARM, sensors=None,
                 sample_hz: float = 30.0, force_sample_hz: float = 100.0,
                 sensor_error_model=None, sensor_error_dt: float | None = None,
                 sensor_error_seed: int | None = None):
        self.model, self.data = model, data
        self.qadr = np.array([name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_joint{i}")
                              for i in range(1, 8)])
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.qadr])
        self.dofadr = np.array([model.jnt_dofadr[name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                f"{arm}_joint{i}")] for i in range(1, 8)])
        self.arm_act = [name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_joint{i}_actuator")
                        for i in range(1, 8)]
        self.grip_act = name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_fingers_actuator")
        self.site = name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_pinch")
        self.sensors = sensors
        self.sensor_error_model = sensor_error_model
        self.sensor_error_dt = sensor_error_dt
        self.sensor_error_seed = sensor_error_seed
        self.sensor_errors_enabled = (
            sensor_error_model is not None and sensor_error_dt is not None)
        if self.sensor_errors_enabled and float(sensor_error_dt) <= 0.0:
            raise ValueError("sensor_error_dt must be positive when sensor_error_model is set")
        self.nseg = WIRE_COUNT_SEG
        (self.wire_body_ids,
         self.wire_geom_ids,
         self.wire_joint_ids) = _wire_segment_mapping(model, self.nseg)
        self._wire_geom_to_segment = {
            int(geom_id): int(i) for i, geom_id in enumerate(self.wire_geom_ids)}
        self.wire_contact_frames: list[dict[str, np.ndarray]] = []
        self.frames: list[dict] = []
        self.force_frames: list[dict] = []
        self.phase = "init"                                   # 阶段标签，外部按需改写
        if sample_hz <= 0:
            raise ValueError("sample_hz must be positive")
        self.sample_hz = float(sample_hz)
        self._next_t = 0.0
        if force_sample_hz <= 0:
            raise ValueError("force_sample_hz must be positive")
        self.force_sample_hz = float(force_sample_hz)
        self._next_force_t = 0.0
        self.gap_events: list[dict] = []
        self.force_gap_events: list[dict] = []
        self.tactile_tare: list[np.ndarray] | None = None
        self.tactile_tare_samples = 0
        self.tactile_tare_clean_peak = 0.0
        self.ee_wrench_tare: np.ndarray | None = None
        self.ee_wrench_ext_tare: np.ndarray | None = None
        self.ee_wrench_tare_samples = 0

    def tare_wrench(self, samples: int = 8) -> None:
        """Zero both wrist F/T streams at the empty initial pose."""
        if samples <= 0:
            raise ValueError("wrench tare samples must be positive")
        raw = np.zeros(6, dtype=np.float64)
        ext = np.zeros(6, dtype=np.float64)
        for _ in range(int(samples)):
            raw += ee_wrench(self.model, self.data)
            ext += ee_wrench_ext(self.model, self.data)
        self.ee_wrench_tare = raw / float(samples)
        self.ee_wrench_ext_tare = ext / float(samples)
        self.ee_wrench_tare_samples = int(samples)
        print(f"[wrench] tare samples={samples} baseline="
              f"{np.array2string(self.ee_wrench_tare, precision=6)}")

    def _read_wrenches(self) -> tuple[np.ndarray, np.ndarray]:
        raw = ee_wrench(self.model, self.data)
        ext = ee_wrench_ext(self.model, self.data)
        if self.ee_wrench_tare is not None:
            raw = raw - self.ee_wrench_tare
            ext = ext - self.ee_wrench_ext_tare
        return raw, ext

    def _wire_state_snapshot(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read body poses and post-constraint body wrenches for every segment."""
        m, d = self.model, self.data
        # cfrc_int/cfrc_ext are populated by mj_rnePostConstraint.  Calling it
        # explicitly here makes this schema independent of which sensors happen
        # to be present in the XML and prevents stale body-wrench snapshots.
        mujoco.mj_rnePostConstraint(m, d)
        internal_native = np.asarray(
            d.cfrc_int[self.wire_body_ids], dtype=np.float64)
        external_native = np.asarray(
            d.cfrc_ext[self.wire_body_ids], dtype=np.float64)
        # MuJoCo native cfrc order is torque:force.  The saved dataset uses the
        # project-wide force:torque convention without changing coordinates.
        internal = np.concatenate(
            (internal_native[:, 3:6], internal_native[:, 0:3]), axis=1)
        external = np.concatenate(
            (external_native[:, 3:6], external_native[:, 0:3]), axis=1)
        return (
            d.xpos[self.wire_body_ids].copy(),
            d.xquat[self.wire_body_ids].copy(),
            internal.copy(),
            external.copy(),
        )

    def _wire_contact_snapshot(self) -> dict[str, np.ndarray]:
        """Extract every current contact with at least one wire segment geom.

        mj_contactForce returns force:torque on geom2 in the original MuJoCo
        contact frame.  Stored force/torque is always the wrench on
        wire_geom_id; when the selected wire geom is geom1 the sign is flipped.
        The original geom ordering and wire_is_geom2 flag are retained.
        """
        m, d = self.model, self.data
        values: dict[str, list] = {
            "timestamp": [],
            "contact_index": [],
            "wire_segment_id": [],
            "wire_body_id": [],
            "wire_geom_id": [],
            "other_wire_segment_id": [],
            "other_body_id": [],
            "other_geom_id": [],
            "geom1_id": [],
            "geom2_id": [],
            "wire_is_geom2": [],
            "position": [],
            "force": [],
            "torque": [],
            "frame": [],
            "dist": [],
            "dim": [],
            "efc_address": [],
        }
        force6 = np.zeros(6, dtype=np.float64)
        for contact_index in range(int(d.ncon)):
            contact = d.contact[contact_index]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            seg1 = self._wire_geom_to_segment.get(geom1, -1)
            seg2 = self._wire_geom_to_segment.get(geom2, -1)
            if seg1 < 0 and seg2 < 0:
                continue
            # Prefer geom2 whenever it is a wire geom.  This keeps
            # mj_contactForce's native "force on geom2" sign for wire-wire
            # contacts and records the geom1 wire as other_wire_segment_id.
            wire_is_geom2 = seg2 >= 0
            if wire_is_geom2:
                wire_segment_id, wire_geom_id = seg2, geom2
                other_wire_segment_id, other_geom_id = seg1, geom1
            else:
                wire_segment_id, wire_geom_id = seg1, geom1
                other_wire_segment_id, other_geom_id = -1, geom2
            force6.fill(0.0)
            mujoco.mj_contactForce(m, d, contact_index, force6)
            wrench_on_wire = force6.copy()
            if not wire_is_geom2:
                wrench_on_wire *= -1.0
            values["timestamp"].append(float(d.time))
            values["contact_index"].append(contact_index)
            values["wire_segment_id"].append(wire_segment_id)
            values["wire_body_id"].append(int(m.geom_bodyid[wire_geom_id]))
            values["wire_geom_id"].append(wire_geom_id)
            values["other_wire_segment_id"].append(other_wire_segment_id)
            values["other_body_id"].append(int(m.geom_bodyid[other_geom_id]))
            values["other_geom_id"].append(other_geom_id)
            values["geom1_id"].append(geom1)
            values["geom2_id"].append(geom2)
            values["wire_is_geom2"].append(int(wire_is_geom2))
            values["position"].append(np.asarray(contact.pos).copy())
            values["force"].append(wrench_on_wire[:3].copy())
            values["torque"].append(wrench_on_wire[3:].copy())
            values["frame"].append(
                np.asarray(contact.frame).reshape(3, 3).copy())
            values["dist"].append(float(contact.dist))
            values["dim"].append(int(contact.dim))
            values["efc_address"].append(int(contact.efc_address))

        count = len(values["wire_segment_id"])
        scalar_int = (
            "contact_index", "wire_segment_id", "wire_body_id", "wire_geom_id",
            "other_wire_segment_id", "other_body_id", "other_geom_id",
            "geom1_id", "geom2_id", "dim", "efc_address",
        )
        out = {
            key: np.asarray(values[key], dtype=np.int32)
            for key in scalar_int
        }
        out["wire_is_geom2"] = np.asarray(
            values["wire_is_geom2"], dtype=np.int8)
        out["timestamp"] = np.asarray(values["timestamp"], dtype=np.float64)
        out["dist"] = np.asarray(values["dist"], dtype=np.float64)
        for key in ("position", "force", "torque"):
            out[key] = np.asarray(
                values[key], dtype=np.float64).reshape(count, 3)
        out["frame"] = np.asarray(
            values["frame"], dtype=np.float64).reshape(count, 3, 3)
        return out

    def _flatten_wire_contacts(self) -> dict[str, np.ndarray]:
        if len(self.wire_contact_frames) != len(self.frames):
            raise RuntimeError(
                "wire contact snapshots are not aligned with state frames: "
                f"{len(self.wire_contact_frames)} vs {len(self.frames)}")
        counts = np.asarray(
            [len(frame["wire_segment_id"]) for frame in self.wire_contact_frames],
            dtype=np.int32)
        frame_ptr = np.zeros(len(counts) + 1, dtype=np.int64)
        frame_ptr[1:] = np.cumsum(counts, dtype=np.int64)
        total = int(frame_ptr[-1])
        out = {
            "wire_contact_frame_ptr": frame_ptr,
            "wire_contact_count": counts,
            "wire_contact_frame_index": np.repeat(
                np.arange(len(counts), dtype=np.int32), counts),
        }
        specs = {
            "timestamp": ((), np.float64),
            "contact_index": ((), np.int32),
            "wire_segment_id": ((), np.int32),
            "wire_body_id": ((), np.int32),
            "wire_geom_id": ((), np.int32),
            "other_wire_segment_id": ((), np.int32),
            "other_body_id": ((), np.int32),
            "other_geom_id": ((), np.int32),
            "geom1_id": ((), np.int32),
            "geom2_id": ((), np.int32),
            "wire_is_geom2": ((), np.int8),
            "position": ((3,), np.float64),
            "force": ((3,), np.float64),
            "torque": ((3,), np.float64),
            "frame": ((3, 3), np.float64),
            "dist": ((), np.float64),
            "dim": ((), np.int32),
            "efc_address": ((), np.int32),
        }
        for key, (tail, dtype) in specs.items():
            dst = f"wire_contact_{key}"
            if total:
                out[dst] = np.concatenate(
                    [frame[key] for frame in self.wire_contact_frames], axis=0)
            else:
                out[dst] = np.empty((0, *tail), dtype=dtype)
        return out

    def tare_tactile(self, samples: int = 8, max_clean_force: float = 0.05) -> None:
        """采集空载基线并从后续 tactile 读数扣除"""
        if self.sensors is None:
            return
        if samples <= 0:
            raise ValueError("tactile tare samples must be positive")
        if max_clean_force < 0.0:
            raise ValueError("max_clean_force must be non-negative")
        accum = [np.zeros((sensor.sensor_total_num, 3), dtype=np.float64)
                 for sensor in self.sensors]
        clean_peak = 0.0
        for _ in range(int(samples)):
            clean = compute_all_tactile_vectors_single_pass(
                self.model, self.data, self.sensors, output_3d=True)
            clean_peak = max(
                clean_peak,
                max((float(np.linalg.norm(v, axis=1).max()) for v in clean), default=0.0),
            )
            if clean_peak > max_clean_force:
                raise RuntimeError(
                    f"tactile tare requires no contact: clean peak "
                    f"{clean_peak:.6f}N > {max_clean_force:.6f}N"
                )
            measured = (
                self.sensor_error_model.apply_frame(clean, float(self.sensor_error_dt))
                if self.sensor_errors_enabled else clean
            )
            for dst, src in zip(accum, measured, strict=True):
                dst += src
        self.tactile_tare = [value / float(samples) for value in accum]
        self.tactile_tare_samples = int(samples)
        self.tactile_tare_clean_peak = clean_peak
        print(f"[tactile] tare samples={samples} clean_peak={clean_peak:.6f}N")

    def _force_snapshot(self) -> dict:
        d, m = self.data, self.model
        wrench, wrench_ext = self._read_wrenches()
        return {
            "t": float(d.time),
            "phase": self.phase,
            "qfrc_actuator": d.qfrc_actuator[self.dofadr].copy(),
            "qfrc_constraint": d.qfrc_constraint[self.dofadr].copy(),
            "qfrc_passive": d.qfrc_passive[self.dofadr].copy(),
            "qfrc_bias": d.qfrc_bias[self.dofadr].copy(),
            "qfrc_applied": d.qfrc_applied[self.dofadr].copy(),
            "qfrc_smooth": d.qfrc_smooth[self.dofadr].copy(),
            "actuator_force_arm": d.actuator_force[self.arm_act].copy(),
            "actuator_force_grip": float(d.actuator_force[self.grip_act]),
            "grip_force": grip_force_on_wire(m, d),
            "ee_wrench": wrench,
            "ee_wrench_ext": wrench_ext,
        }

    def sync(self) -> None:
        d, m = self.data, self.model
        force_nominal_dt = 1.0 / self.force_sample_hz
        if d.time + 1e-12 >= self._next_force_t:
            self._next_force_t += force_nominal_dt
            if self._next_force_t <= d.time:
                gap_s = float(d.time) - (self._next_force_t - force_nominal_dt)
                if self.force_frames and gap_s > 3 * force_nominal_dt:
                    self.force_gap_events.append({
                        "frame_index": len(self.force_frames),
                        "t": float(d.time), "gap_s": gap_s, "phase": self.phase,
                    })
                self._next_force_t = float(d.time) + force_nominal_dt
            self.force_frames.append(self._force_snapshot())
        # 按仿真时间抽样：外层每 8 物理步调一次 sync()，这里再按 1/sample_hz 秒去重，
        # 使实际帧率恒为 sample_hz（上限=外层调用率），不随 timestep/sync_every 漂移。
        if d.time + 1e-12 < self._next_t:
            return
        nominal_dt = 1.0 / self.sample_hz
        self._next_t += nominal_dt
        if self._next_t <= d.time:
            gap_s = float(d.time) - (self._next_t - nominal_dt)
            if self.frames and gap_s > 3 * nominal_dt:
                self.gap_events.append({"frame_index": len(self.frames), "t": float(d.time),
                                        "gap_s": gap_s, "phase": self.phase})
            self._next_t = float(d.time) + nominal_dt
        wrench, wrench_ext = self._read_wrenches()
        wire_xyz, wire_quat, wire_internal, wire_external = self._wire_state_snapshot()
        f = {
            "t": float(d.time),
            "phase": self.phase,
            "qpos": d.qpos[self.qadr].copy(),                 # 7 关节角（观测）
            "qvel": d.qvel[self.dofadr].copy(),
            "ctrl_arm": np.array([d.ctrl[a] for a in self.arm_act]),   # 动作：关节位置指令
            "ctrl_grip": float(d.ctrl[self.grip_act]),                 # 动作：夹爪指令
            "ee_pos": d.site_xpos[self.site].copy(),          # EE 位姿（观测）
            "ee_mat": d.site_xmat[self.site].copy(),
            "grip_force": grip_force_on_wire(m, d),           # 触觉：夹绳力
            "ee_wrench": wrench,                            # tared wrist F/T
            "ee_wrench_ext": wrench_ext,
            "qfrc_actuator": d.qfrc_actuator[self.dofadr].copy(),
            "qfrc_constraint": d.qfrc_constraint[self.dofadr].copy(),
            "qfrc_passive": d.qfrc_passive[self.dofadr].copy(),
            "qfrc_bias": d.qfrc_bias[self.dofadr].copy(),
            "qfrc_applied": d.qfrc_applied[self.dofadr].copy(),
            "qfrc_smooth": d.qfrc_smooth[self.dofadr].copy(),
            "actuator_force_arm": d.actuator_force[self.arm_act].copy(),
            "actuator_force_grip": float(d.actuator_force[self.grip_act]),
            "wire_xyz": wire_xyz,
            "wire_quat": wire_quat,
            "wire_internal_wrench": wire_internal,
            "wire_external_wrench": wire_external,
        }
        if self.sensors is not None:                          # 两指每个 taxel 的局部 Fx/Fy/Fz
            vecs = compute_all_tactile_vectors_single_pass(m, d, self.sensors, output_3d=True)
            if self.sensor_errors_enabled:
                f["tactile_clean"] = np.concatenate([v.ravel() for v in vecs])
                vecs = self.sensor_error_model.apply_frame(
                    vecs, float(self.sensor_error_dt))
            if self.tactile_tare is not None:
                vecs = [v - base for v, base in zip(
                    vecs, self.tactile_tare, strict=True)]
            f["tactile"] = np.concatenate([v.ravel() for v in vecs])
        self.wire_contact_frames.append(self._wire_contact_snapshot())
        self.frames.append(f)

    def save(self, path: Path, meta: dict) -> None:
        if not self.frames:
            raise ValueError("EpisodeRecorder.save: 无任何帧（sync() 从未记录），拒绝写空 npz")
        keys = self.frames[0].keys()
        arrs = {k: np.array([fr[k] for fr in self.frames]) for k in keys}
        if self.force_frames:
            force_keys = self.force_frames[0].keys()
            arrs.update({f"force_{k}": np.array([fr[k] for fr in self.force_frames])
                         for k in force_keys})
        arrs.update(self._flatten_wire_contacts())
        if self.tactile_tare is not None:
            arrs["tactile_tare"] = np.asarray(self.tactile_tare)
        if self.ee_wrench_tare is not None:
            arrs["ee_wrench_tare"] = self.ee_wrench_tare.copy()
            arrs["ee_wrench_ext_tare"] = self.ee_wrench_ext_tare.copy()
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(meta)
        meta["tactile_sensor_errors"] = bool(self.sensor_errors_enabled)
        meta["sensor_error_seed"] = self.sensor_error_seed
        meta["sensor_error_dt"] = self.sensor_error_dt
        meta["tactile_tare_enabled"] = self.tactile_tare is not None
        meta["tactile_tare_samples"] = self.tactile_tare_samples
        meta["tactile_tare_clean_peak_n"] = self.tactile_tare_clean_peak
        meta["tactile_tare_semantics"] = (
            "tactile is sensor-error output minus the empty-gripper baseline; "
            "tactile_clean remains pre-error clean contact force"
        )
        if self.sensor_errors_enabled:
            sampled = (self.sensor_error_model.sampled_params()
                       if hasattr(self.sensor_error_model, "sampled_params") else {})
            meta["sensor_error_params"] = json.dumps(sampled, ensure_ascii=False)
        meta["schema_version"] = DATASET_SCHEMA_VERSION
        meta["wire_topology_raw_schema_version"] = WIRE_TOPOLOGY_RAW_SCHEMA_VERSION
        meta["wire_contact_state_frame_count"] = len(self.wire_contact_frames)
        meta["wire_contact_total_count"] = int(
            arrs["wire_contact_frame_ptr"][-1])
        meta["has_recording_gap"] = bool(self.gap_events)
        meta["recording_gap_events"] = json.dumps(self.gap_events)
        meta["force_schema_version"] = "mujoco_qfrc_v2"
        meta["force_hz"] = self.force_sample_hz
        meta["force_frame_count"] = len(self.force_frames)
        meta["force_time_key"] = "force_t"
        meta["force_phase_key"] = "force_phase"
        meta["force_has_recording_gap"] = bool(self.force_gap_events)
        meta["force_recording_gap_events"] = json.dumps(self.force_gap_events)
        meta["ee_wrench_schema_version"] = "mujoco_site_local_tared_v2"
        meta["ee_wrench_tare_enabled"] = self.ee_wrench_tare is not None
        meta["ee_wrench_tare_samples"] = self.ee_wrench_tare_samples
        meta["ee_wrench_tare_semantics"] = (
            "ee_wrench and ee_wrench_ext subtract the empty initial-pose baseline"
        )
        meta["ee_wrench_components"] = "Fx,Fy,Fz,Tx,Ty,Tz"
        meta["ee_wrench_frame"] = "r_ft site at r_4b4c_base origin"
        meta["ee_wrench_units"] = "N,N,N,Nm,Nm,Nm"
        meta["ee_wrench_hz"] = self.sample_hz
        meta["ee_wrench_key"] = "ee_wrench"
        meta["force_ee_wrench_key"] = "force_ee_wrench"
        meta["ee_wrench_ext_key"] = "ee_wrench_ext"
        meta["ee_wrench_ext_frame"] = "same r_ft site frame as ee_wrench"
        meta["ee_wrench_ext_semantics"] = (
            "external contact wrench on the r_4b4c_base subtree "
            "(cfrc_ext sum); gripper weight/inertia excluded")
        meta["force_fields"] = [
            "force_qfrc_actuator", "force_qfrc_constraint", "force_qfrc_passive",
            "force_qfrc_bias", "force_qfrc_applied", "force_qfrc_smooth",
            "force_actuator_force_arm", "force_actuator_force_grip", "force_grip_force",
            "force_ee_wrench",
            "force_ee_wrench_ext",
        ]
        assert_within_hardware_limits(arrs, path)
        np.savez_compressed(path, **arrs, **{f"meta_{k}": v for k, v in meta.items()})
        print(f"[dataset] {path} state_frames={len(self.frames)} "
              f"force_frames={len(self.force_frames)} force_hz={self.force_sample_hz:g} "
              f"字段={list(arrs)}")


def load_model(scene_path: Path) -> mujoco.MjModel:
    scene_path = scene_path.expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"Scene XML not found: {scene_path}")
    return mujoco.MjModel.from_xml_path(str(scene_path))


def make_route_points(count: int) -> np.ndarray:
    """Return an S-shaped tabletop routing path with nearly equal segment spacing."""
    # Amplitude chosen so the path length is close to (count - 1) * 0.014 m.
    t = np.linspace(0.0, 1.0, count)
    x = -0.318 + 0.636 * t
    y = 0.052 * np.sin(2.0 * np.pi * t)
    z = np.full_like(x, 0.745)
    return np.column_stack([x, y, z])


def set_body_xyz(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, xyz: np.ndarray) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body not found: {body_name}")
    joint_adr = int(model.body_jntadr[body_id])
    joint_num = int(model.body_jntnum[body_id])
    if joint_num < 3:
        raise ValueError(f"Body {body_name} does not expose the 3 slide joints expected for flexcomp.")
    qadr = int(model.jnt_qposadr[joint_adr])
    # Flexcomp grid nodes are generated as bodies with three slide joints. The qpos values
    # are offsets from the generated body frame, not absolute world coordinates.
    data.qpos[qadr:qadr + 3] = xyz - model.body_pos[body_id]


def has_flexcomp_wire(model: mujoco.MjModel) -> bool:
    """True only for the flexcomp scene (wire_harness_demo.xml), whose grid nodes
    are exposed as bodies ``wire_0 .. wire_{N-1}`` with three slide joints."""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{WIRE_NAME}_0") >= 0


def initialize_wire_route(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if not has_flexcomp_wire(model):
        # High-fidelity cable scene (wire_harness_highfidelity.xml): the native
        # cable is already laid out in its final form by the XML, so there are no
        # flexcomp grid nodes to reposition. Just settle the state.
        mujoco.mj_forward(model, data)
        return
    points = make_route_points(WIRE_COUNT)
    for i, point in enumerate(points):
        set_body_xyz(model, data, f"{WIRE_NAME}_{i}", point)
    mujoco.mj_forward(model, data)



def set_initial_arm_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Apply a static folded arm pose for scene inspection; this is not a trajectory."""
    for joint_name, value in INITIAL_ARM_JOINTS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            continue
        data.qpos[int(model.jnt_qposadr[joint_id])] = value
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{joint_name}_actuator")
        if actuator_id >= 0:
            data.ctrl[actuator_id] = value
    mujoco.mj_forward(model, data)


def downward_tool_quat() -> np.ndarray:
    mat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat.reshape(-1))
    return quat


def gripper_axes(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """从模型量出夹爪在【工具系】下的两个轴，不靠手写四元数猜约定。

    工具系 z 链：腕部 2f85_base 在 -0.149，指垫在 -0.033，pinch site 在 0 —— site 在最前端，
    所以 approach = 腕部 → site 的方向（+z），即夹爪"指向"的方向。
    opening = 右指垫 → 左指垫，两指张合的方向。
    """
    sid = name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_pinch")
    R = data.site_xmat[sid].reshape(3, 3)
    wrist = name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_4b4c_base")
    approach = R.T @ (data.site_xpos[sid] - data.xpos[wrist])          # 工具系
    approach /= np.linalg.norm(approach)

    def pad(name: str) -> np.ndarray:
        gid = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return R.T @ (data.geom_xpos[gid] - data.site_xpos[sid])
    opening = pad(f"{arm}_grip_R") - pad(f"{arm}_grip_L")
    opening /= np.linalg.norm(opening)
    return approach, opening


def contact_object_name(model: mujoco.MjModel, contact, side: int) -> str:
    """Return a contact-side name for either a rigid geom or a flexcomp."""
    geom_id = int(contact.geom[side])
    if geom_id >= 0:
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
    flex_id = int(contact.flex[side])
    if flex_id >= 0:
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex_id) or ""
    return ""


def gripper_pad_bottom_z(model: mujoco.MjModel, data: mujoco.MjData, arm: str = "r") -> float:
    """Lowest point of the deformable pad, or its rigid fallback."""
    bottoms = []
    for side in ("L", "R"):
        flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, f"{arm}_pad_flex_{side}")
        if flex_id >= 0:
            first = int(model.flex_vertadr[flex_id])
            count = int(model.flex_vertnum[flex_id])
            bottoms.append(float(np.min(data.flexvert_xpos[first:first + count, 2])))
        else:
            geom_id = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_grip_{side}")
            z_extent = np.abs(data.geom_xmat[geom_id].reshape(3, 3)[2]) @ model.geom_size[geom_id]
            bottoms.append(float(data.geom_xpos[geom_id, 2] - z_extent))
    return min(bottoms)


def quat_from_axes(approach_tool: np.ndarray, opening_tool: np.ndarray,
                   approach_world: np.ndarray, opening_world: np.ndarray) -> np.ndarray:
    """求 R 使 R·approach_tool = approach_world 且 R·opening_tool = opening_world。"""
    def triad(a: np.ndarray, o: np.ndarray) -> np.ndarray:
        a = a / np.linalg.norm(a)
        o = o - np.dot(o, a) * a
        o = o / np.linalg.norm(o)
        return np.column_stack([a, o, np.cross(a, o)])
    R = triad(approach_world, opening_world) @ triad(approach_tool, opening_tool).T
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.reshape(-1))
    return quat


def wire_grasp_frame(model: mujoco.MjModel, data: mujoco.MjData,
                     seg: int) -> tuple[np.ndarray, np.ndarray]:
    """从绳子【当前】位姿取抓取点，解出"两指跨过绳子"的工具姿态"""
    def seg_xyz(i: int) -> np.ndarray:
        bid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")
        if bid < 0:
            raise ValueError(f"Wire body not found: wire_seg_{i:03d}")
        return data.xpos[bid].copy()

    pos = seg_xyz(seg)
    tan = seg_xyz(min(seg + 2, WIRE_COUNT_SEG - 1)) - seg_xyz(max(seg - 2, 0))
    tan[2] = 0.0
    tan /= np.linalg.norm(tan)
    opening_world = np.array([-tan[1], tan[0], 0.0])            # ⊥ 绳轴
    approach_world = np.array([0.0, 0.0, -1.0])                 # 竖直向下
    approach_tool, opening_tool = gripper_axes(model, data, WIRE_GRASP_ARM)
    quat = quat_from_axes(approach_tool, opening_tool, approach_world, opening_world)
    return pos, quat


# guard 与柱子的穿模容差(m)。0.3mm 能挡住实跑中 −0.40mm/51N 的撞柱，
# 又保留一个小的数值接触余量；仍可用环境变量现场校准。
GUARD_TOL_M = float(os.getenv("WIRE_GUARD_TOL_MM", "0.3")) / 1000.0


def gripper_collides(model: mujoco.MjModel, data: mujoco.MjData, ik, q: np.ndarray) -> str | None:
    """把臂摆到 q，检查夹爪是否插进立柱/桌面。返回第一个碰撞对，没有则 None"""
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[ik.qadr] = q
    mujoco.mj_forward(model, work)
    arm = ik.arm
    for i in range(work.ncon):
        c = work.contact[i]
        n1 = contact_object_name(model, c, 0)
        n2 = contact_object_name(model, c, 1)
        if not (n1.startswith(f"{arm}_") or n2.startswith(f"{arm}_")):
            continue
        other = n2 if n1.startswith(f"{arm}_") else n1
        if other.startswith("wire_"):          # 碰到绳子是目的，不是碰撞
            continue
        # 指尖碰桌会在闭合时被摩擦卡住，侧视实跑已确认最终无法夹住绳子。
        if ("table" in other or "mat" in other) and c.dist < 0.0:
            return f"{n1}<->{n2} dist={c.dist * 1000:.1f}mm"
        if "_guard_" in n1 + n2 and c.dist < -GUARD_TOL_M:
            return f"{n1}<->{n2} dist={c.dist * 1000:.2f}mm"
        if c.dist < -0.001:
            return f"{n1}<->{n2} dist={c.dist * 1000:.1f}mm"
    return None


def gripper_touches_wire(model: mujoco.MjModel, data: mujoco.MjData,
                         ik, q: np.ndarray) -> int:
    """把臂摆到 q(绳子留在原处)，数夹爪与绳子的接触对数"""
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[ik.qadr] = q
    mujoco.mj_forward(model, work)
    arm = ik.arm
    touching = 0
    for i in range(work.ncon):
        c = work.contact[i]
        n1 = contact_object_name(model, c, 0)
        n2 = contact_object_name(model, c, 1)
        first = n1.startswith(f"{arm}_")
        if first == n2.startswith(f"{arm}_"):
            continue
        if (n2 if first else n1).startswith("wire_"):
            touching += 1
    return touching


def solve_wire_grasp_waypoints(model: mujoco.MjModel, data: mujoco.MjData,
                               seg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """解 pre / grasp / lift 三个路点（纯竖直下抓）。"""
    ik = ArmIK(model, WIRE_GRASP_ARM)
    kw = dict(iters=4000, tol=1e-5, damping=0.02, max_step=0.05, rot_weight=0.5)

    pos, quat = wire_grasp_frame(model, data, seg)
    seed = data.qpos[ik.qadr].copy()
    q_pre, e_pre = ik.solve(data, np.array([pos[0], pos[1], pos[2] + 0.10]),
                            q_seed=seed, target_quat=quat, **kw)

    cand = None
    for dz in np.arange(0.0, 0.024, 0.002):
        q_try, e_try = ik.solve(data, np.array([pos[0], pos[1], pos[2] + dz]),
                                q_seed=q_pre, target_quat=quat, **kw)
        h = gripper_collides(model, data, ik, q_try)
        key = (h is not None, e_try)
        if cand is None or key < cand[0]:
            cand = (key, q_try, e_try, h, pos[2] + dz)
        if h is None and e_try < GRASP_TOL:
            break
    _, q_grasp, e_grasp, hit, grasp_z = cand
    if hit is not None:
        print(f"[warn] seg={seg} 夹爪撞到 {hit} —— 换 --grasp-seg（抓点离柱心要 >=50mm）")
    if e_grasp > GRASP_TOL:
        print(f"[warn] seg={seg} 抓取点只解到 {e_grasp * 1000:.1f}mm（>{GRASP_TOL * 1000:.0f}mm），"
              f"够不到 —— 换 --grasp-seg 或把基座再往前挪")

    # 抬升【放开姿态约束】：锁着竖直只能抬到 0.78(绳子 0.762 < 柱顶 0.765，正好被挡)；
    # 放开后能到 0.88+。绳子此时已被指面真正咬住(摩擦 25)，缓慢改变腕部朝向不会甩掉。
    lift_z = WIRE_LIFT_Z
    q_lift, e_lift = q_grasp, 9.9        # 抬升目标低于起点时 while 不执行，先给默认值
    while lift_z > pos[2] + 0.05:
        q_lift, e_lift = ik.solve(data, np.array([pos[0], pos[1], lift_z]),
                                  q_seed=q_grasp, target_quat=None, **kw)
        if e_lift < LIFT_TOL and gripper_collides(model, data, ik, q_lift) is None:
            break
        lift_z -= 0.01
    print(f"[ik] seg={seg} pos={np.round(pos, 4)} grasp_z={grasp_z:.4f} "
          f"err(mm): pre={e_pre * 1000:.2f} grasp={e_grasp * 1000:.2f} "
          f"lift={e_lift * 1000:.2f} @z={lift_z:.3f} (要求 {WIRE_LIFT_Z:.3f})")
    return q_pre, q_grasp, q_lift, quat, lift_z


def hold_steps(model: mujoco.MjModel, data: mujoco.MjData, duration: float, viewer=None) -> None:
    n = max(0, int(duration / float(model.opt.timestep)))
    for i in range(n):
        mujoco.mj_step(model, data)
        if viewer is not None and i % 8 == 0:
            viewer.sync()



def print_wire_contacts(model: mujoco.MjModel, data: mujoco.MjData, wire_body: str) -> None:
    wire_geom = wire_body.replace("wire_seg_", "wire_c")
    pairs = []
    for i in range(data.ncon):
        con = data.contact[i]
        n1 = contact_object_name(model, con, 0)
        n2 = contact_object_name(model, con, 1)
        if n1 != wire_geom and n2 != wire_geom:
            continue
        pairs.append(f"{n1}<->{n2}")
    if pairs:
        print(f"[contact] {wire_body}: " + "; ".join(pairs[:12]))
    else:
        print(f"[contact] {wire_body}: none")


def move_arm_to_with_wire_assist(
    ctrl: GraspController,
    q_goal: np.ndarray,
    wire_id: int,
    assist_force: float,
    duration: float,
    settle: float = 0.0,
    viewer=None,
    attach_site: int | None = None,
) -> None:
    q_start = np.array([ctrl.d.ctrl[a] for a in ctrl.arm_act])
    q_goal = np.asarray(q_goal)
    n = max(1, int(duration / ctrl.dt))
    for k in range(n):
        s = min(max((k + 1) / n, 0.0), 1.0)
        s = s * s * (3.0 - 2.0 * s)
        q = q_start + s * (q_goal - q_start)
        for a, qi in zip(ctrl.arm_act, q):
            ctrl.d.ctrl[a] = qi
        ctrl.d.xfrc_applied[wire_id, :] = 0.0
        ctrl.d.xfrc_applied[wire_id, 2] = assist_force
        if attach_site is not None:
            ctrl.d.xfrc_applied[wire_id, :3] += 80.0 * (ctrl.d.site_xpos[attach_site] - ctrl.d.xpos[wire_id])
        mujoco.mj_step(ctrl.m, ctrl.d)
        ctrl._sync(viewer)
    for _ in range(int(settle / ctrl.dt)):
        ctrl.d.xfrc_applied[wire_id, :] = 0.0
        ctrl.d.xfrc_applied[wire_id, 2] = assist_force
        if attach_site is not None:
            ctrl.d.xfrc_applied[wire_id, :3] += 80.0 * (ctrl.d.site_xpos[attach_site] - ctrl.d.xpos[wire_id])
        mujoco.mj_step(ctrl.m, ctrl.d)
        ctrl._sync(viewer)
    ctrl.d.xfrc_applied[wire_id, :] = 0.0


def tactile_total_force(model, data, sensors) -> tuple[float, int]:
    """整个 taxel 阵列的读数（传感器输出）。注意：竖直下抓时指垫压在桌垫上，
    桌面反力有几十牛，会把夹绳子的零点几牛完全淹没 —— 所以【不能】拿它做闭环判据。"""
    vecs = compute_all_tactile_vectors_single_pass(model, data, sensors, output_3d=False)
    total = float(sum(float(np.abs(v).sum()) for v in vecs))
    active = int(sum(int((np.abs(v) > 1e-6).sum()) for v in vecs))
    return total, active


def tactile_wire_force(model, data, sensors) -> tuple[float, tuple[float, ...]]:
    """Taxel-only pad↔wire force; table contacts never enter the feedback signal."""
    def is_wire(contact) -> bool:
        return any(
            int(contact.geom[side]) >= 0
            and model.geom(int(contact.geom[side])).name.startswith("wire_c")
            for side in (0, 1)
        )
    vecs = compute_all_tactile_vectors_single_pass(
        model, data, sensors, output_3d=False, contact_filter=is_wire,
    )
    sides = tuple(float(np.abs(v).sum()) for v in vecs)
    return float(sum(sides)), sides


def grip_force_on_wire(model, data, arm: str = WIRE_GRASP_ARM) -> float:
    """指垫【压在绳子上】的接触力(N) —— 触觉闭环的控制信号。

    真实触觉传感器有空间分辨率：绳子只压在少数几个 taxel 上，桌面压在指垫下缘另一批上。
    整个阵列求和会被桌面反力(~50N)淹没，所以按接触对分离，只取 pad↔wire 那部分。
    """
    total = 0.0
    f = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        n1 = contact_object_name(model, c, 0)
        n2 = contact_object_name(model, c, 1)
        pair = n1 + "|" + n2
        if (f"{arm}_pad_flex_" in pair or f"{arm}_padbox_" in pair
                or f"{arm}_padsph_" in pair          # 球阵列指垫
                or f"{arm}_grip_" in pair) and "wire_c" in pair:
            mujoco.mj_contactForce(model, data, i, f)
            total += float(np.linalg.norm(f[:3]))
    return total


def tactile_close(ctrl: GraspController, model, data, sensors, viewer=None,
                  target: float = TACTILE_TARGET_N, limit: float = TACTILE_MAX_N,
                  max_time: float = 2.5, on_step=None) -> tuple[float, int]:
    """【触觉闭环】比例控制器：把指垫压在绳子上的力稳定到 target"""
    act = ctrl.grip_act
    cmd = float(data.ctrl[act])
    lo = float(PREGRASP_GRIP)                 # 抓取过程中夹爪只许收紧，不许反向张开
    sphere_backend = bool(_sphere_pad_geom_ids(model))
    # Sphere pads protrude only 0.3 mm beyond the collision-disabled backing.
    # Use rates in ctrl-units/s below: fixed per-step increments change the
    # physical closing speed whenever the collection timestep changes.
    if sphere_backend:
        max_time = max(max_time, 4.0)
    steps = max(1, int(max_time / ctrl.dt))
    filt, hold, need = 0.0, 0, int(0.1 / ctrl.dt)
    clamped = False                           # 是否已经真正夹住（不是"蹭"到）
    sphere_bilateral_hold = 0
    sphere_contact_lost = 0
    sphere_bilateral_need = max(1, int(0.02 / ctrl.dt))
    sphere_lost_need = max(1, int(0.02 / ctrl.dt))
    for k in range(steps):
        if on_step is not None:
            on_step(k)
        raw, sides = tactile_wire_force(model, data, sensors)
        alpha = (1.0 - float(np.exp(-ctrl.dt / 0.01))) if sphere_backend else 0.02
        filt = (1.0 - alpha) * filt + alpha * raw
        err = target - filt
        bilateral_sphere_contact = (
            sphere_backend and len(sides) >= 2
            and min(sides) > 0.02 and raw > 0.50 * target
        )
        sphere_bilateral_hold = (
            sphere_bilateral_hold + 1 if bilateral_sphere_contact else 0
        )
        if (sphere_backend and sphere_bilateral_hold >= sphere_bilateral_need) or (
                not sphere_backend and cmd >= CTRL_CONTACT
                and filt > 0.5 * target):
            clamped = True                    # 确认咬住 → 解除几何地板，允许回退调力
        if sphere_backend and clamped:
            sphere_contact_lost = (
                0 if bilateral_sphere_contact else sphere_contact_lost + 1
            )
            if sphere_contact_lost >= sphere_lost_need:
                clamped = False
                sphere_bilateral_hold = 0
                sphere_contact_lost = 0
                hold = 0
        if sphere_backend and not clamped:
            # The backing cannot be used as a geometric contact proxy in
            # sphere-only mode.  Keep seeking until bilateral contact has
            # persisted for a physical-time window; a transient touch is not
            # allowed to latch the controller forever.
            peak_side = max(sides, default=0.0)
            if peak_side <= 0.02:
                search_rate = 50.0
            elif peak_side <= limit:
                search_rate = 5.0
            else:
                search_rate = 1.0
            step = search_rate * ctrl.dt
        elif not clamped and cmd < CTRL_CONTACT:
            step = 0.15                       # 还没合到能夹住的开口，力读数是"蹭"不是"夹"
        elif filt > limit:
            step = (-20.0 * ctrl.dt) if sphere_backend else -0.5
        else:
            if sphere_backend:
                step = float(np.clip(6.0 * err, -20.0, 20.0) * ctrl.dt)
            else:
                # 力-位置曲线极陡(执行器+接触都很硬)，1.5N 的平衡点就在 174~175 之间 → 细步长
                step = float(np.clip(0.02 * err, -0.05, 0.05))
        lo_now = lo if not clamped else max(lo, CTRL_CONTACT - 15.0)
        cmd = float(np.clip(cmd + step, lo_now if clamped else lo, GRASP_GRIP))
        data.ctrl[act] = cmd
        mujoco.mj_step(model, data)
        ctrl._sync(viewer)
        hold_ok = clamped and abs(err) < 0.10 * target
        if sphere_backend:
            hold_ok = hold_ok and bilateral_sphere_contact
        hold = hold + 1 if hold_ok else 0
        if hold >= need:                      # 连续 0.1s 稳在容差内才算收敛
            break
    tac, sides = tactile_wire_force(model, data, sensors)
    status = "稳定" if hold >= need else "超时未收敛"
    print(f"[tactile] 闭环{status}: ctrl={cmd:.0f} 夹绳力={filt:.2f}N (目标 {target}N) "
          f"| taxel绳接触={tac:.1f}N 左右={tuple(round(x, 1) for x in sides)}")
    return filt, int(sum(x > 1e-6 for x in sides))



def grip_adapt_on_slip(ctrl: GraspController, model, data, wire_id: int, viewer=None,
                       probe: float = 0.03, max_rounds: int = 8) -> float:
    """【滑移自适应】试提一小段，绳子在指间打滑就加力，直到不滑为止"""
    act = ctrl.grip_act
    site = ctrl.ik.site_id
    for r in range(max_rounds):
        rel0 = data.xpos[wire_id] - data.site_xpos[site]
        q0 = np.array([data.ctrl[a] for a in ctrl.arm_act])
        q_up, _ = ctrl.ik.solve(data, data.site_xpos[site] + np.array([0, 0, probe]),
                                q_seed=data.qpos[ctrl.ik.qadr].copy(), target_quat=None,
                                iters=2000, tol=1e-4, damping=0.03)
        ctrl.move_arm_to(q_up, 0.4, settle=0.15, viewer=viewer)
        slip = float(np.linalg.norm((data.xpos[wire_id] - data.site_xpos[site]) - rel0))
        force = grip_force_on_wire(model, data)
        print(f"[tactile] 滑移试探 #{r + 1}: 夹绳力={force:5.1f}N 滑移={slip * 1000:5.1f}mm"
              f"{' → 打滑，加力' if slip > 0.004 else ' → 抓稳'}")
        ctrl.move_arm_to(q0, 0.4, settle=0.1, viewer=viewer)      # 放回去
        if slip <= 0.004:
            return force
        data.ctrl[act] = min(float(GRASP_GRIP), float(data.ctrl[act]) + 12.0)  # 打滑 → 加力再试
        hold_steps(model, data, 0.2, viewer=viewer)
    return grip_force_on_wire(model, data)


def run_route_outside(
    model: mujoco.MjModel, data: mujoco.MjData, ctrl: GraspController,
    wire_id: int, viewer=None, tool_quat=None,
) -> None:
    """把抓住的绳段【翻到三根柱子的 -y 外侧】(远离夹线器轴线那侧)。

    "外侧"= 两个夹线器(y≈+0.15)连线为轴，柱子远离轴线的一侧 = -y。
    抓绳中段 → 抬过矮柱(顶 0.765) → 扫到 -y 越过整排柱子 → 放下。两端固定，
    整根绳子会被带到柱列的 -y 外沿。
    """
    ik = ArmIK(model, WIRE_GRASP_ARM)
    q_seed = data.qpos[ik.qadr].copy()
    kw = dict(iters=3000, tol=1e-5, damping=0.02, max_step=0.05, rot_weight=0.5)
    x = float(data.site_xpos[ik.site_id][0])

    waypoints = (
        ("抬过柱顶", np.array([x, data.site_xpos[ik.site_id][1], CROSS_Z]), 1.2),
        ("扫到-y外侧", np.array([x, OUTSIDE_Y, CROSS_Z]), 1.8),
        ("放到桌面", np.array([x, OUTSIDE_Y, DRAG_Z]), 1.0),
    )
    for name, target, duration in waypoints:
        q, err = ik.solve(data, target, q_seed=q_seed, target_quat=None, **kw)
        q_seed = q.copy()
        hit = gripper_collides(model, data, ik, q)
        print(f"[route] {name} target={np.round(target, 3)} ik_err={err * 1000:.2f}mm "
              f"collision={hit or 'OK'}")
        ctrl.move_arm_to(q, duration, settle=0.2, viewer=viewer)

    ctrl.set_gripper(0, 0.5, viewer)
    q_away, _ = ik.solve(data, np.array([x, OUTSIDE_Y - 0.05, 0.90]), q_seed=q_seed,
                         target_quat=None, **kw)
    ctrl.move_arm_to(q_away, 1.3, settle=0.3, viewer=viewer)
    hold_steps(model, data, 1.5, viewer=viewer)

    # 验收：撤手静置后，有几段绳子翻到了柱列的 -y 外侧(y < OUTSIDE_LINE)？
    ys = [float(data.xpos[name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}"), 1])
          for i in range(WIRE_COUNT_SEG)]
    outside = [i for i, y in enumerate(ys) if y < OUTSIDE_LINE]
    print(f"[wrap] 撤手后 翻到-y外侧的绳段={len(outside)}/{WIRE_COUNT_SEG} "
          f"y范围=[{min(ys):.3f},{max(ys):.3f}] (外侧线 y<{OUTSIDE_LINE})")


def run_wire_grasp(model: mujoco.MjModel, data: mujoco.MjData, viewer=None, hold_time: float = 0.8,
                   route_outside: bool = False, seg: int = WIRE_GRASP_SEG) -> None:
    ctrl = GraspController(model, data, WIRE_GRASP_ARM)
    grasp_body = f"wire_seg_{seg:03d}"
    wire_id = name2id(model, mujoco.mjtObj.mjOBJ_BODY, grasp_body)
    if wire_id < 0:
        raise ValueError(f"Wire body not found: {grasp_body}")
    p0 = data.xpos[wire_id].copy()
    ctrl.set_gripper(PREGRASP_GRIP, 0.3, viewer)     # 先收窄，再规划：碰撞检查才看得到窄手指
    wire_dofs = []
    for i in range(WIRE_COUNT_SEG):
        bid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{i:03d}")
        adr, n = int(model.body_dofadr[bid]), int(model.body_dofnum[bid])
        wire_dofs.extend(range(adr, adr + n))
    t0, vmax = data.time, 9.9
    while data.time - t0 < WIRE_SETTLE_MAX:
        hold_steps(model, data, 0.1, viewer=viewer)
        vmax = float(np.abs(data.qvel[wire_dofs]).max())
        if vmax < WIRE_SETTLE_VEL:
            break
    print(f"[settle] {data.time - t0:.1f}s vmax={vmax:.4f}: {grasp_body} {np.round(p0, 4)} -> "
          f"{np.round(data.xpos[wire_id], 4)} (drift={np.linalg.norm(data.xpos[wire_id] - p0) * 1000:.1f}mm)")
    z0 = float(data.xpos[wire_id, 2])
    q_pre, q_grasp, q_lift, tool_quat, lift_z = solve_wire_grasp_waypoints(model, data, seg)

    ctrl.move_arm_to(q_pre, 1.4, settle=0.2, viewer=viewer)
    print(f"[grasp] above wire pinch={np.round(data.site_xpos[ctrl.ik.site_id], 4)} wire={np.round(data.xpos[wire_id], 4)}")

    # 到了预备位【重新看一眼绳子在哪】再下爪：这根绳子软(ball joint damping=0.08)，
    # 6s 都停不下来(vmax 仍 0.04)，规划到落爪有 2.6s，绳子必然爬走 → 一直抓空。
    # 预备位到抓取只有 0.9s，这时重解，漂移就小到可以忽略。
    p_pre = data.xpos[wire_id].copy()
    q_grasp2, q_lift2, tool_quat2, lift_z2 = solve_wire_grasp_waypoints(model, data, seg)[1:]
    print(f"[grasp] 落爪前重解: 绳子又漂了 {np.linalg.norm(data.xpos[wire_id] - p0) * 1000:.1f}mm "
          f"(规划时 {np.round(p0[:2], 4)} → 现在 {np.round(p_pre[:2], 4)})")
    q_grasp, q_lift, tool_quat = q_grasp2, q_lift2, tool_quat2
    ctrl.move_arm_to(q_grasp, 0.9, settle=0.25, viewer=viewer)
    print(f"[grasp] at wire pinch={np.round(data.site_xpos[ctrl.ik.site_id], 4)} wire={np.round(data.xpos[wire_id], 4)} ncon={data.ncon}")
    sensors = build_tactile_sensors(model, data, TACTILE_CONFIGS)
    tactile_close(ctrl, model, data, sensors, viewer=viewer)
    grip_adapt_on_slip(ctrl, model, data, wire_id, viewer=viewer)
    print(f"[grasp] closed wire={np.round(data.xpos[wire_id], 4)} ncon={data.ncon}")
    print_wire_contacts(model, data, grasp_body)
    move_arm_to_with_wire_assist(ctrl, q_lift, wire_id, WIRE_GRASP_ASSIST_FORCE, 1.2,
                                 settle=hold_time, viewer=viewer)

    dz = float(data.xpos[wire_id, 2] - z0)
    geom_name = grasp_body.replace("wire_seg_", "wire_c")
    geom_id = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    geom_z = float(data.geom_xpos[geom_id, 2]) if geom_id >= 0 else float("nan")
    nearby_z = []
    try:
        idx = int(grasp_body.rsplit("_", 1)[1])
        for j in range(max(0, idx - 3), min(64, idx + 4)):
            bid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"wire_seg_{j:03d}")
            if bid >= 0:
                nearby_z.append(float(data.xpos[bid, 2]))
    except ValueError:
        pass
    max_nearby_z = max(nearby_z) if nearby_z else float("nan")
    print(
        f"[result] {grasp_body} dz={dz * 1000:.1f}mm "
        f"body={np.round(data.xpos[wire_id], 4)} geom_z={geom_z:.4f} "
        f"nearby_max_z={max_nearby_z:.4f} ncon={data.ncon}"
    )

    if route_outside:
        run_route_outside(model, data, ctrl, wire_id, viewer=viewer, tool_quat=tool_quat)


def flex_stats(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    nflex = int(getattr(model, "nflex", 0))
    if nflex <= 0:
        return "nflex=0"
    zmin = float(np.min(data.flexvert_xpos[:, 2]))
    zmax = float(np.max(data.flexvert_xpos[:, 2]))
    return f"nflex={nflex} nflexvert={model.nflexvert} flex_z=[{zmin:.4f}, {zmax:.4f}]"


def save_rgbd_images(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    output_dir: Path,
    width: int,
    height: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for camera_name in WRIST_CAMERAS:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            if cam_id < 0:
                print(f"[warn] camera {camera_name!r} not found; skipping.")
                continue

            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=camera_name)
            rgb = renderer.render()

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera_name)
            depth = renderer.render().astype(np.float32)

            rgb_path = output_dir / f"{camera_name}_rgb.png"
            depth_npy_path = output_dir / f"{camera_name}_depth_m.npy"
            depth_png_path = output_dir / f"{camera_name}_depth_vis.png"

            Image.fromarray(rgb).save(rgb_path)
            np.save(depth_npy_path, depth)

            finite = np.isfinite(depth)
            if np.any(finite):
                near = float(np.percentile(depth[finite], 2.0))
                far = float(np.percentile(depth[finite], 98.0))
                if far <= near:
                    far = near + 1e-6
                depth_vis = np.clip((depth - near) / (far - near), 0.0, 1.0)
                depth_vis = (255.0 * (1.0 - depth_vis)).astype(np.uint8)
            else:
                depth_vis = np.zeros(depth.shape, dtype=np.uint8)
            Image.fromarray(depth_vis).save(depth_png_path)

            print(
                f"[rgbd] {camera_name}: rgb={rgb_path} depth={depth_npy_path} "
                f"depth_vis={depth_png_path} depth_range=[{float(np.nanmin(depth)):.4f}, {float(np.nanmax(depth)):.4f}]"
            )
    finally:
        renderer.close()


def run_headless(model: mujoco.MjModel, data: mujoco.MjData, duration: float,
                 grasp_wire: bool = False, route_outside: bool = False,
                 seg: int = WIRE_GRASP_SEG) -> None:
    if grasp_wire:
        run_wire_grasp(model, data, viewer=None, hold_time=duration, route_outside=route_outside, seg=seg)
        return
    if duration <= 0.0:
        mujoco.mj_forward(model, data)
        print(f"[info] forward OK. {flex_stats(model, data)} nbody={model.nbody} ngeom={model.ngeom}")
        return
    max_ncon = 0
    while data.time < duration:
        mujoco.mj_step(model, data)
        max_ncon = max(max_ncon, int(data.ncon))
    print(f"[info] stepped to t={data.time:.3f}s OK. max_ncon={max_ncon} {flex_stats(model, data)}")


def set_viewer_camera(model: mujoco.MjModel, viewer, camera: str | None) -> None:
    if camera is None:
        return
    preset = FREE_CAMERA_PRESETS.get(camera)
    if preset is None:
        print(f"[warn] camera {camera!r} not found; using default free camera.")
        return
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = preset["lookat"]
    viewer.cam.distance = preset["distance"]
    viewer.cam.azimuth = preset["azimuth"]
    viewer.cam.elevation = preset["elevation"]


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData, camera: str | None, grasp_wire: bool = False) -> None:
    import mujoco.viewer

    timestep = float(model.opt.timestep)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        set_viewer_camera(model, viewer, camera)
        if grasp_wire:
            run_wire_grasp(model, data, viewer=viewer, hold_time=0.8)
        while viewer.is_running():
            start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            remaining = timestep - (time.perf_counter() - start)
            if remaining > 0.0:
                time.sleep(remaining)


def main() -> None:
    global WIRE_LIFT_Z
    args = parse_args()
    if args.lift_z is not None:
        WIRE_LIFT_Z = args.lift_z
    model = load_model(args.scene)
    if args.timestep is not None:
        model.opt.timestep = args.timestep
    data = mujoco.MjData(model)
    if not args.straight:
        initialize_wire_route(model, data)
    else:
        mujoco.mj_forward(model, data)
    set_initial_arm_pose(model, data)

    print(f"[info] scene={args.scene.expanduser().resolve()}")
    print(f"[info] mujoco={mujoco.mj_versionString()}")
    print(f"[info] nbody={model.nbody} ngeom={model.ngeom} ncam={model.ncam} nlight={model.nlight}")
    print(f"[info] {flex_stats(model, data)}")

    if args.save_rgbd is not None:
        save_rgbd_images(model, data, args.save_rgbd, args.rgbd_width, args.rgbd_height)
        return

    if args.video is not None:
        rec = VideoRecorder(model, data, args.camera, args.video, args.video_fps)
        try:
            if args.grasp_wire:
                run_wire_grasp(model, data, viewer=rec, hold_time=max(args.duration, 0.8),
                               route_outside=args.route_outside, seg=args.grasp_seg)
            else:
                hold_steps(model, data, max(args.duration, 1.0), viewer=rec)
        finally:
            rec.close()
        return

    if args.headless:
        run_headless(model, data, args.duration, grasp_wire=args.grasp_wire,
                     route_outside=args.route_outside, seg=args.grasp_seg)
    else:
        run_viewer(model, data, args.camera, grasp_wire=args.grasp_wire)


if __name__ == "__main__":
    main()
