from __future__ import annotations

from dataclasses import dataclass
import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any, TextIO

import mujoco
import numpy as np


@dataclass(slots=True)
class TactileSensorConfig:
    sensor_name: str
    site_name: str
    cols: int
    rows: int
    interval: float
    diffusion_mode: str = "hertz"
    diffusion_sigma_scale: float = 1.0
    diffusion_cutoff_scale: float = 2.5
    hertz_force_reference: float = 1.0
    hertz_interval_reference: float = 0.0
    hertz_radius_scale: float = 1.2
    hertz_radius_min_scale: float = 0.6
    hertz_radius_max_scale: float = 3.0
    noise_mean: float = 0.0
    noise_std: float = 0.0
    enable_relevance_filter: bool = True
    relevance_margin_scale: float = 1.5
    contact_plane_tolerance_scale: float = 4.0
    contact_plane_tolerance_min: float = 0.002
    pixel_mirror_x: bool = False
    pixel_mirror_y: bool = False

    @property
    def sensor_total_num(self) -> int:
        return self.cols * self.rows


@dataclass(slots=True)
class TactileStats:
    name: str
    peak: float
    active: int
    sum_abs: float


def sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in name)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


DEFAULT_TACTILE_CONFIGS: tuple[TactileSensorConfig, ...] = (
    TactileSensorConfig(
        sensor_name="zhangxin_tactile_sensor",
        site_name="zhangxin_touch_face",
        cols=8,
        rows=14,
        interval=0.0042,
        hertz_interval_reference=0.0042,
        hertz_force_reference=3.2,
        hertz_radius_scale=1.50,
        hertz_radius_min_scale=1.00,
        hertz_radius_max_scale=4.20,
        relevance_margin_scale=2.0,
    ),
    TactileSensorConfig(
        sensor_name="sz_zf_tactile_sensor",
        site_name="sz_zf_touch_face",
        cols=8,
        rows=10,
        interval=0.0017,
        hertz_interval_reference=0.0017,
        hertz_force_reference=1.35,
        hertz_radius_scale=1.20,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="sz_zj_tactile_sensor",
        site_name="sz_zj_touch_face",
        cols=8,
        rows=12,
        interval=0.0012,
        hertz_interval_reference=0.0012,
        hertz_force_reference=1.10,
        hertz_radius_scale=1.10,
        hertz_radius_min_scale=0.70,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="sz_zd_tactile_sensor",
        site_name="sz_zd_touch_face",
        cols=3,
        rows=3,
        interval=0.0018,
        hertz_interval_reference=0.0018,
        hertz_force_reference=0.75,
        hertz_radius_scale=0.95,
        hertz_radius_min_scale=0.55,
        hertz_radius_max_scale=2.20,
        relevance_margin_scale=1.2,
    ),
    TactileSensorConfig(
        sensor_name="zz_zf_tactile_sensor",
        site_name="zz_zf_touch_face",
        cols=8,
        rows=10,
        interval=0.0017,
        hertz_interval_reference=0.0017,
        hertz_force_reference=1.35,
        hertz_radius_scale=1.20,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="zz_zj_tactile_sensor",
        site_name="zz_zj_touch_face",
        cols=8,
        rows=12,
        interval=0.0012,
        hertz_interval_reference=0.0012,
        hertz_force_reference=1.10,
        hertz_radius_scale=1.10,
        hertz_radius_min_scale=0.70,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="zz_zd_tactile_sensor",
        site_name="zz_zd_touch_face",
        cols=3,
        rows=3,
        interval=0.0018,
        hertz_interval_reference=0.0018,
        hertz_force_reference=0.75,
        hertz_radius_scale=0.95,
        hertz_radius_min_scale=0.55,
        hertz_radius_max_scale=2.20,
        relevance_margin_scale=1.2,
    ),
    TactileSensorConfig(
        sensor_name="wmz_zf_tactile_sensor",
        site_name="wmz_zf_touch_face",
        cols=8,
        rows=10,
        interval=0.0017,
        hertz_interval_reference=0.0017,
        hertz_force_reference=1.35,
        hertz_radius_scale=1.20,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="wmz_zj_tactile_sensor",
        site_name="wmz_zj_touch_face",
        cols=8,
        rows=12,
        interval=0.0012,
        hertz_interval_reference=0.0012,
        hertz_force_reference=1.10,
        hertz_radius_scale=1.10,
        hertz_radius_min_scale=0.70,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="wmz_zd_tactile_sensor",
        site_name="wmz_zd_touch_face",
        cols=3,
        rows=3,
        interval=0.0018,
        hertz_interval_reference=0.0018,
        hertz_force_reference=0.75,
        hertz_radius_scale=0.95,
        hertz_radius_min_scale=0.55,
        hertz_radius_max_scale=2.20,
        relevance_margin_scale=1.2,
    ),
    TactileSensorConfig(
        sensor_name="xmz_zf_tactile_sensor",
        site_name="xmz_zf_touch_face",
        cols=8,
        rows=10,
        interval=0.0017,
        hertz_interval_reference=0.0017,
        hertz_force_reference=1.35,
        hertz_radius_scale=1.20,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="xmz_zj_tactile_sensor",
        site_name="xmz_zj_touch_face",
        cols=8,
        rows=12,
        interval=0.0012,
        hertz_interval_reference=0.0012,
        hertz_force_reference=1.10,
        hertz_radius_scale=1.10,
        hertz_radius_min_scale=0.70,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="xmz_zd_tactile_sensor",
        site_name="xmz_zd_touch_face",
        cols=3,
        rows=3,
        interval=0.0018,
        hertz_interval_reference=0.0018,
        hertz_force_reference=0.75,
        hertz_radius_scale=0.95,
        hertz_radius_min_scale=0.55,
        hertz_radius_max_scale=2.20,
        relevance_margin_scale=1.2,
    ),
    TactileSensorConfig(
        sensor_name="dmz_jd_tactile_sensor",
        site_name="dmz_jd_touch_face",
        cols=8,
        rows=12,
        interval=0.0014,
        hertz_interval_reference=0.0014,
        hertz_force_reference=1.40,
        hertz_radius_scale=1.15,
        hertz_radius_min_scale=0.70,
        hertz_radius_max_scale=3.00,
        relevance_margin_scale=1.5,
    ),
    TactileSensorConfig(
        sensor_name="dmz_zf_tactile_sensor",
        site_name="dmz_zf_touch_face",
        cols=8,
        rows=12,
        interval=0.0013,
        hertz_interval_reference=0.0013,
        hertz_force_reference=1.20,
        hertz_radius_scale=1.10,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.80,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="dmz_zj_tactile_sensor",
        site_name="dmz_zj_touch_face",
        cols=8,
        rows=12,
        interval=0.0013,
        hertz_interval_reference=0.0013,
        hertz_force_reference=1.00,
        hertz_radius_scale=1.05,
        hertz_radius_min_scale=0.65,
        hertz_radius_max_scale=2.60,
        relevance_margin_scale=1.4,
    ),
    TactileSensorConfig(
        sensor_name="dmz_zd_tactile_sensor",
        site_name="dmz_zd_touch_face",
        cols=3,
        rows=3,
        interval=0.0018,
        hertz_interval_reference=0.0018,
        hertz_force_reference=0.75,
        hertz_radius_scale=0.90,
        hertz_radius_min_scale=0.55,
        hertz_radius_max_scale=2.20,
        relevance_margin_scale=1.2,
    ),
)


class TactileSensor:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: TactileSensorConfig) -> None:
        self.model = model
        self.data = data
        self.config = config
        self.sensor_total_num = config.sensor_total_num
        self.sensor_dim = 7 * self.sensor_total_num

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config.site_name)
        if self.site_id < 0:
            raise ValueError(f"site not found for tactile sensor {config.sensor_name}: {config.site_name}")
        self.site_bodyid = int(model.site_bodyid[self.site_id])
        self.site_body_weldid = int(model.body_weldid[self.site_bodyid])

        self.sensor_pos_list = np.zeros((self.sensor_total_num, 3), dtype=np.float64)
        self.sensor_normal_list = np.zeros((self.sensor_total_num, 3), dtype=np.float64)
        self._build_sensor_grid()
        self.sensor_xy = self.sensor_pos_list[:, :2]

        self.diffusion_mode = config.diffusion_mode.lower().strip()
        if self.diffusion_mode not in {"center_spread", "nearest", "hertz"}:
            raise ValueError("diffusion_mode must be one of: hertz, center_spread, nearest")
        self.diffusion_sigma = config.interval * config.diffusion_sigma_scale
        self.diffusion_cutoff = config.interval * config.diffusion_cutoff_scale
        base_interval = config.hertz_interval_reference if config.hertz_interval_reference > 0.0 else config.interval
        self.hertz_interval_reference = max(base_interval, 1.0e-6)
        self.hertz_force_reference = max(config.hertz_force_reference, 1.0e-9)
        self.hertz_radius_scale = max(config.hertz_radius_scale, 1.0e-6)
        self.hertz_radius_min_scale = max(config.hertz_radius_min_scale, 1.0e-6)
        self.hertz_radius_max_scale = max(config.hertz_radius_max_scale, self.hertz_radius_min_scale)
        self.grid_half_extent_x = 0.5 * max(0, config.cols - 1) * config.interval
        self.grid_half_extent_y = 0.5 * max(0, config.rows - 1) * config.interval
        self.relevance_base_margin = max(config.relevance_margin_scale * config.interval, 0.0)
        self.contact_plane_tolerance = max(
            config.contact_plane_tolerance_scale * config.interval,
            config.contact_plane_tolerance_min,
            1.0e-6,
        )
        self.rng = np.random.default_rng()
        self.last_sensordata = np.zeros(self.sensor_dim, dtype=np.float64)
        self.last_force_xyz = np.zeros((self.sensor_total_num, 3), dtype=np.float64)
        self._frame_sensordata: np.ndarray | None = None
        self._frame_forces: np.ndarray | None = None
        self._frame_forces_xyz: np.ndarray | None = None

    def _build_sensor_grid(self) -> None:
        for col in range(self.config.cols):
            for row in range(self.config.rows):
                idx = col * self.config.rows + row
                x = (col - 0.5 * (self.config.cols - 1)) * self.config.interval
                y = (row - 0.5 * (self.config.rows - 1)) * self.config.interval
                self.sensor_pos_list[idx] = (
                    -x if self.config.pixel_mirror_x else x,
                    -y if self.config.pixel_mirror_y else y,
                    0.0,
                )
                self.sensor_normal_list[idx] = (0.0, 0.0, 1.0)

    def begin_step(self, output_3d: bool = True) -> None:
        self._frame_sensordata = np.zeros(self.sensor_dim, dtype=np.float64)
        self._frame_forces = self._frame_sensordata[: self.sensor_total_num]
        self._frame_forces_xyz = np.zeros((self.sensor_total_num, 3), dtype=np.float64) if output_3d else None

    def _estimate_hertz_contact_radius(self, support_force: float | None) -> float:
        force_mag = float(abs(support_force)) if support_force is not None else 0.0
        if force_mag <= 1.0e-15:
            radius_scale = self.hertz_radius_min_scale
        else:
            radius_scale = self.hertz_radius_scale * np.cbrt(force_mag / self.hertz_force_reference)
            radius_scale = float(np.clip(radius_scale, self.hertz_radius_min_scale, self.hertz_radius_max_scale))
        return self.hertz_interval_reference * radius_scale

    def _estimate_support_radius(self, support_force: float | None) -> float:
        if self.diffusion_mode == "hertz":
            return self._estimate_hertz_contact_radius(support_force)
        if self.diffusion_mode == "nearest":
            return 0.5 * self.config.interval
        if self.diffusion_cutoff > 0.0:
            return self.diffusion_cutoff
        if self.diffusion_sigma > 0.0:
            return 2.5 * self.diffusion_sigma
        return 0.5 * self.config.interval

    def _is_contact_relevant_to_site(self, contact_pos_site: np.ndarray, support_force: float | None) -> bool:
        if not self.config.enable_relevance_filter:
            return True
        if abs(float(contact_pos_site[2])) > self.contact_plane_tolerance:
            return False
        margin = self.relevance_base_margin + self._estimate_support_radius(support_force)
        return (
            abs(float(contact_pos_site[0])) <= self.grid_half_extent_x + margin
            and abs(float(contact_pos_site[1])) <= self.grid_half_extent_y + margin
        )

    def _distribute_contact_force(
        self,
        contact_pos_site: np.ndarray,
        scalar_force: float,
        force_channels: np.ndarray,
        support_force: float | None = None,
    ) -> None:
        if self.diffusion_mode == "hertz":
            self._distribute_hertz(contact_pos_site, scalar_force, force_channels, support_force)
            return

        dxy = self.sensor_xy - contact_pos_site[:2]
        dist2 = np.sum(dxy * dxy, axis=1)
        if self.diffusion_mode == "nearest" or self.diffusion_sigma <= 0.0:
            force_channels[int(np.argmin(dist2))] += scalar_force
            return

        mask = dist2 <= self.diffusion_cutoff * self.diffusion_cutoff if self.diffusion_cutoff > 0.0 else None
        if mask is not None and not np.any(mask):
            force_channels[int(np.argmin(dist2))] += scalar_force
            return

        active_idx = np.nonzero(mask)[0] if mask is not None else np.arange(self.sensor_total_num)
        active_dist2 = dist2[active_idx]
        weights = np.exp(-0.5 * active_dist2 / (self.diffusion_sigma * self.diffusion_sigma))
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1.0e-18:
            force_channels[int(np.argmin(dist2))] += scalar_force
            return
        force_channels[active_idx] += scalar_force * (weights / weight_sum)

    def _distribute_hertz(
        self,
        contact_pos_site: np.ndarray,
        scalar_force: float,
        force_channels: np.ndarray,
        support_force: float | None,
    ) -> None:
        force_mag = abs(float(support_force if support_force is not None else scalar_force))
        if force_mag <= 1.0e-15:
            return
        radius = self._estimate_hertz_contact_radius(force_mag)
        dxy = self.sensor_xy - contact_pos_site[:2]
        dist2 = np.sum(dxy * dxy, axis=1)
        dist = np.sqrt(dist2)
        active = dist <= radius
        if not np.any(active):
            force_channels[int(np.argmin(dist2))] += scalar_force
            return
        active_idx = np.nonzero(active)[0]
        norm_r = dist[active] / max(radius, 1.0e-12)
        weights = np.sqrt(np.maximum(0.0, 1.0 - norm_r * norm_r))
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1.0e-18:
            force_channels[int(np.argmin(dist2))] += scalar_force
            return
        force_channels[active_idx] += scalar_force * (weights / weight_sum)

    def accumulate_contact(
        self,
        contact,
        contact_body_weldid1: int,
        contact_body_weldid2: int,
        force6: np.ndarray,
    ) -> None:
        if self._frame_forces is None:
            raise RuntimeError("begin_step() must be called before accumulate_contact()")
        if contact_body_weldid1 != self.site_body_weldid and contact_body_weldid2 != self.site_body_weldid:
            return

        site_pos = self.data.site_xpos[self.site_id]
        site_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        contact_pos = site_mat.T @ (contact.pos - site_pos)

        force3 = contact.frame.reshape(3, 3).T @ force6[:3]
        force3 = site_mat.T @ force3
        if self.site_body_weldid == contact_body_weldid1:
            force3 = -force3

        normal_force_raw = float(force3[2])
        if not self._is_contact_relevant_to_site(contact_pos, support_force=normal_force_raw):
            return

        normal_force = normal_force_raw
        if self.config.noise_std > 0.0 or self.config.noise_mean != 0.0:
            normal_force += float(self.rng.normal(self.config.noise_mean, self.config.noise_std))
        self._distribute_contact_force(contact_pos, normal_force, self._frame_forces)

        if self._frame_forces_xyz is not None:
            self._distribute_contact_force(contact_pos, float(force3[0]), self._frame_forces_xyz[:, 0], normal_force)
            self._distribute_contact_force(contact_pos, float(force3[1]), self._frame_forces_xyz[:, 1], normal_force)
            self._distribute_contact_force(contact_pos, float(force3[2]), self._frame_forces_xyz[:, 2], normal_force)

    def finish_step(self) -> np.ndarray:
        if self._frame_sensordata is None:
            self.begin_step()
        assert self._frame_sensordata is not None
        sensordata = self._frame_sensordata
        sensordata[self.sensor_total_num : 4 * self.sensor_total_num] = self.sensor_pos_list.reshape(-1)
        sensordata[4 * self.sensor_total_num :] = self.sensor_normal_list.reshape(-1)
        self.last_sensordata = sensordata
        if self._frame_forces_xyz is None:
            self.last_force_xyz.fill(0.0)
            self.last_force_xyz[:, 2] = sensordata[: self.sensor_total_num]
        else:
            self.last_force_xyz = self._frame_forces_xyz.copy()
        self._frame_sensordata = None
        self._frame_forces = None
        self._frame_forces_xyz = None
        return self.last_sensordata

    def visualize(self, viewer, clear_scene: bool = True) -> None:
        user_scn = viewer.user_scn
        if clear_scene:
            user_scn.ngeom = 0

        force_data = self.last_sensordata[: self.sensor_total_num]
        force_max = float(np.max(np.abs(force_data))) if force_data.size else 0.0
        if force_max <= 0.0:
            return

        site_pos = self.data.site_xpos[self.site_id]
        site_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        max_geoms = len(user_scn.geoms)

        for sensor_idx in range(self.sensor_total_num):
            if user_scn.ngeom >= max_geoms:
                break
            value = force_data[sensor_idx]
            if abs(float(value)) <= 1.0e-12:
                continue
            ratio = min(1.0, abs(float(value)) / force_max)
            rgba = np.array([1.0, 1.0 - 0.85 * ratio, 1.0 - 0.85 * ratio, 0.65], dtype=np.float32)
            pos = site_mat @ self.sensor_pos_list[sensor_idx] + site_pos
            size = np.array([self.config.interval / 2.0, self.config.interval / 2.0, 1.0e-5], dtype=np.float64)
            geom = user_scn.geoms[user_scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_BOX,
                size,
                pos,
                site_mat.reshape(-1),
                rgba,
            )
            geom.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
            geom.objid = -1
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            geom.segid = user_scn.ngeom
            user_scn.ngeom += 1


def build_tactile_sensors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    configs: tuple[TactileSensorConfig, ...] = DEFAULT_TACTILE_CONFIGS,
) -> list[TactileSensor]:
    return [TactileSensor(model, data, cfg) for cfg in configs]


def compute_all_tactile_vectors_single_pass(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tactile_sensors: list[TactileSensor],
    output_3d: bool = True,
    contact_filter=None,
) -> list[np.ndarray]:
    for sensor in tactile_sensors:
        sensor.begin_step(output_3d=output_3d)

    force6 = np.zeros(6, dtype=np.float64)
    for contact_idx in range(int(data.ncon)):
        contact = data.contact[contact_idx]
        if contact_filter is not None and not contact_filter(contact):
            continue
        bodyid1 = int(model.geom_bodyid[contact.geom1])
        weldid1 = int(model.body_weldid[bodyid1])
        bodyid2 = int(model.geom_bodyid[contact.geom2])
        weldid2 = int(model.body_weldid[bodyid2])
        mujoco.mj_contactForce(model, data, contact_idx, force6)
        for sensor in tactile_sensors:
            sensor.accumulate_contact(contact, weldid1, weldid2, force6)

    vectors: list[np.ndarray] = []
    for sensor in tactile_sensors:
        sensor_data = sensor.finish_step()
        vectors.append(sensor.last_force_xyz.copy() if output_3d else sensor_data[: sensor.sensor_total_num].copy())
    return vectors


def compute_tactile_stats(
    tactile_sensors: list[TactileSensor],
    force_vectors: list[np.ndarray],
    force_threshold: float,
) -> list[TactileStats]:
    stats: list[TactileStats] = []
    for sensor, force in zip(tactile_sensors, force_vectors, strict=True):
        scalar = np.linalg.norm(force, axis=1) if force.ndim == 2 else np.abs(force)
        peak = float(np.max(scalar)) if scalar.size else 0.0
        stats.append(
            TactileStats(
                name=sensor.config.sensor_name,
                peak=peak,
                active=int(np.count_nonzero(scalar > force_threshold)),
                sum_abs=float(np.sum(scalar)),
            )
        )
    return stats


class TactileCsvRecorder:
    def __init__(self, path: Path, tactile_sensors: list[TactileSensor], save_taxels: bool = False) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tactile_sensors = tactile_sensors
        self.save_taxels = save_taxels
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._header())
        self.row_count = 0

    def _header(self) -> list[str]:
        header = ["step", "time", "ncon"]
        for sensor in self.tactile_sensors:
            name = sensor.config.sensor_name
            header.extend([f"{name}__peak", f"{name}__active", f"{name}__sum_abs"])
            if self.save_taxels:
                header.extend(f"{name}__taxel_{idx:03d}" for idx in range(sensor.sensor_total_num))
        return header

    def write(
        self,
        step: int,
        sim_time: float,
        ncon: int,
        force_vectors: list[np.ndarray],
        force_threshold: float,
    ) -> None:
        stats = compute_tactile_stats(self.tactile_sensors, force_vectors, force_threshold)
        row: list[str | int] = [step, f"{sim_time:.9f}", ncon]
        for stat, force in zip(stats, force_vectors, strict=True):
            row.extend([f"{stat.peak:.9f}", stat.active, f"{stat.sum_abs:.9f}"])
            if self.save_taxels:
                scalar = np.linalg.norm(force, axis=1) if force.ndim == 2 else np.abs(force)
                row.extend(f"{value:.9f}" for value in scalar)
        self._writer.writerow(row)
        self.row_count += 1
        if self.row_count % 200 == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


class TacWorldTactileRecorder:
    def __init__(
        self,
        output_root: Path,
        tactile_sensors: list[TactileSensor],
        run_name: str = "pinch_demo",
        force_threshold: float = 1.0e-6,
        save_force_channels: bool = False,
        save_array_csv: bool = True,
        export_normal_csv: bool = False,
        contact_pairs: bool = True,
        max_contact_pairs_per_step: int = 64,
        sensor_error_model: Any | None = None,
        sensor_error_dt: float | None = None,
        sensor_error_seed: int | None = None,
    ) -> None:
        self.output_root = output_root.expanduser().resolve()
        if self.output_root.name != "tactile":
            self.tactile_dir = self.output_root / "tactile"
        else:
            self.tactile_dir = self.output_root
        self.tactile_dir.mkdir(parents=True, exist_ok=True)

        self.tactile_sensors = tactile_sensors
        self.run_name = sanitize_name(run_name)
        self.force_threshold = force_threshold
        self.save_force_channels = save_force_channels
        self.save_array_csv = save_array_csv
        self.export_normal_csv = export_normal_csv
        self.sensor_error_model = sensor_error_model
        self.sensor_error_dt = sensor_error_dt
        self.sensor_error_seed = sensor_error_seed
        self.sensor_errors_enabled = sensor_error_model is not None and sensor_error_dt is not None
        if self.sensor_errors_enabled and float(sensor_error_dt) <= 0.0:
            raise ValueError("sensor_error_dt must be positive when sensor_error_model is set")

        self.summary_path = self.tactile_dir / f"{self.run_name}.csv"
        self._summary_file = self.summary_path.open("w", newline="", encoding="utf-8")
        self._summary_writer = csv.writer(self._summary_file)
        self._summary_writer.writerow(self._summary_header())

        self._array_files: dict[str, TextIO] = {}
        self._array_writers: dict[str, csv.writer] = {}
        self.array_paths: dict[str, Path] = {}
        self._noisy_array_files: dict[str, TextIO] = {}
        self._noisy_array_writers: dict[str, csv.writer] = {}
        self.noisy_array_paths: dict[str, Path] = {}
        self._normal_files: dict[str, TextIO] = {}
        self._normal_writers: dict[str, csv.writer] = {}
        self.normal_paths: dict[str, Path] = {}
        if self.save_array_csv:
            self._open_array_files()

        self.contact_pair_recorder = (
            ContactPairRecorder(
                self.tactile_dir / f"{self.run_name}__contact_pairs.csv",
                max_pairs_per_step=max_contact_pairs_per_step,
            )
            if contact_pairs
            else None
        )
        self.row_count = 0

    @classmethod
    def default_output_root(cls, base_dir: Path, run_name: str = "pinch_demo") -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return base_dir.expanduser().resolve() / "outputs" / f"{sanitize_name(run_name)}_{stamp}"

    def _summary_header(self) -> list[str]:
        header = ["step", "time", "ncon", "global_peak", "total_active_taxels"]
        for sensor in self.tactile_sensors:
            safe = sanitize_name(sensor.config.sensor_name)
            header.extend([f"{safe}__peak", f"{safe}__active", f"{safe}__sum_abs"])
            if self.save_force_channels:
                header.extend(f"{safe}__f_{idx:03d}" for idx in range(sensor.sensor_total_num))
        if self.sensor_errors_enabled:
            header.extend(["noisy_global_peak", "total_active_noisy"])
            for sensor in self.tactile_sensors:
                safe = sanitize_name(sensor.config.sensor_name)
                header.extend([
                    f"{safe}__peak_noisy",
                    f"{safe}__active_noisy",
                    f"{safe}__sum_abs_noisy",
                ])
        return header

    def _open_array_files(self) -> None:
        for sensor in self.tactile_sensors:
            name = sensor.config.sensor_name
            safe = sanitize_name(name)
            path = self.tactile_dir / f"{self.run_name}__{safe}.csv"
            f = path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(f)
            header = ["step", "time", "rows", "cols"]
            for idx in range(sensor.sensor_total_num):
                header.extend([f"fx_{idx:03d}", f"fy_{idx:03d}", f"fz_{idx:03d}"])
            writer.writerow(header)
            self._array_files[name] = f
            self._array_writers[name] = writer
            self.array_paths[name] = path

            if self.sensor_errors_enabled:
                noisy_path = self.tactile_dir / f"{self.run_name}__{safe}__noisy.csv"
                noisy_f = noisy_path.open("w", newline="", encoding="utf-8")
                noisy_writer = csv.writer(noisy_f)
                noisy_writer.writerow(header)
                self._noisy_array_files[name] = noisy_f
                self._noisy_array_writers[name] = noisy_writer
                self.noisy_array_paths[name] = noisy_path

            if self.export_normal_csv:
                normal_path = self.tactile_dir / f"{self.run_name}__{safe}__normal.csv"
                nf = normal_path.open("w", newline="", encoding="utf-8")
                nwriter = csv.writer(nf)
                nheader = ["step", "time", "rows", "cols"]
                nheader.extend(f"f_{idx:03d}" for idx in range(sensor.sensor_total_num))
                nwriter.writerow(nheader)
                self._normal_files[name] = nf
                self._normal_writers[name] = nwriter
                self.normal_paths[name] = normal_path

    def write(
        self,
        step: int,
        sim_time: float,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        force_vectors: list[np.ndarray],
    ) -> None:
        stats = compute_tactile_stats(self.tactile_sensors, force_vectors, self.force_threshold)
        noisy_vectors: list[np.ndarray] | None = None
        noisy_stats: list[TactileStats] = []
        if self.sensor_errors_enabled:
            noisy_vectors = self.sensor_error_model.apply_frame(force_vectors, float(self.sensor_error_dt))
            noisy_stats = compute_tactile_stats(self.tactile_sensors, noisy_vectors, self.force_threshold)
        global_peak = max((stat.peak for stat in stats), default=0.0)
        total_active = sum(stat.active for stat in stats)
        row: list[str | int] = [
            step,
            f"{sim_time:.9f}",
            int(data.ncon),
            f"{global_peak:.9f}",
            total_active,
        ]
        for stat, force in zip(stats, force_vectors, strict=True):
            row.extend([f"{stat.peak:.9f}", stat.active, f"{stat.sum_abs:.9f}"])
            if self.save_force_channels:
                scalar = np.linalg.norm(force, axis=1) if force.ndim == 2 else np.abs(force)
                row.extend(f"{value:.9f}" for value in scalar)
        if noisy_vectors is not None:
            noisy_global_peak = max((stat.peak for stat in noisy_stats), default=0.0)
            noisy_total_active = sum(stat.active for stat in noisy_stats)
            row.extend([f"{noisy_global_peak:.9f}", noisy_total_active])
            for stat in noisy_stats:
                row.extend([f"{stat.peak:.9f}", stat.active, f"{stat.sum_abs:.9f}"])
        self._summary_writer.writerow(row)

        if self.save_array_csv:
            self._write_array_rows(step, sim_time, force_vectors)
            if noisy_vectors is not None:
                self._write_array_rows(step, sim_time, noisy_vectors, noisy=True)
        if self.contact_pair_recorder is not None:
            self.contact_pair_recorder.write(step, sim_time, model, data)

        self.row_count += 1
        if self.row_count % 200 == 0:
            self.flush()

    def _write_array_rows(
        self,
        step: int,
        sim_time: float,
        force_vectors: list[np.ndarray],
        *,
        noisy: bool = False,
    ) -> None:
        for sensor, force in zip(self.tactile_sensors, force_vectors, strict=True):
            writers = self._noisy_array_writers if noisy else self._array_writers
            writer = writers.get(sensor.config.sensor_name)
            if writer is None:
                continue
            if force.ndim != 2 or force.shape != (sensor.sensor_total_num, 3):
                raise ValueError(
                    f"expected force shape ({sensor.sensor_total_num}, 3) for {sensor.config.sensor_name}, "
                    f"got {force.shape}"
                )
            row: list[str | int] = [
                step,
                f"{sim_time:.9f}",
                sensor.config.rows,
                sensor.config.cols,
            ]
            for idx in range(sensor.sensor_total_num):
                row.extend([f"{force[idx, 0]:.9f}", f"{force[idx, 1]:.9f}", f"{force[idx, 2]:.9f}"])
            writer.writerow(row)

            normal_writer = self._normal_writers.get(sensor.config.sensor_name)
            if normal_writer is not None:
                normal_row: list[str | int] = [
                    step,
                    f"{sim_time:.9f}",
                    sensor.config.rows,
                    sensor.config.cols,
                ]
                normal_row.extend(f"{force[idx, 2]:.9f}" for idx in range(sensor.sensor_total_num))
                normal_writer.writerow(normal_row)

    def flush(self) -> None:
        self._summary_file.flush()
        for f in self._array_files.values():
            f.flush()
        for f in self._noisy_array_files.values():
            f.flush()
        for f in self._normal_files.values():
            f.flush()
        if self.contact_pair_recorder is not None:
            self.contact_pair_recorder.flush()

    def close(self) -> None:
        self.flush()
        self._write_sensor_error_params()
        self._summary_file.close()
        for f in self._array_files.values():
            f.close()
        for f in self._noisy_array_files.values():
            f.close()
        for f in self._normal_files.values():
            f.close()
        if self.contact_pair_recorder is not None:
            self.contact_pair_recorder.close()

    def _write_sensor_error_params(self) -> None:
        if not self.sensor_errors_enabled:
            return
        cfg = getattr(self.sensor_error_model, "cfg", None)
        cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else None
        sampled = (
            self.sensor_error_model.sampled_params()
            if hasattr(self.sensor_error_model, "sampled_params")
            else {}
        )
        payload = {
            "seed": self.sensor_error_seed,
            "config": _json_safe(cfg_dict),
            "sampled_params": _json_safe(sampled),
            "run_name": self.run_name,
            "sensor_error_dt": self.sensor_error_dt,
            "summary_csv": str(self.summary_path),
            "clean_array_csv": {k: str(v) for k, v in self.array_paths.items()},
            "noisy_array_csv": {k: str(v) for k, v in self.noisy_array_paths.items()},
        }
        params_path = self.output_root / "sensor_error_params.json"
        params_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class ContactPairRecorder:
    def __init__(self, csv_path: Path, max_pairs_per_step: int = 64) -> None:
        self.csv_path = csv_path.expanduser().resolve()
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_pairs_per_step = max(1, int(max_pairs_per_step))
        self.row_count = 0
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(
            [
                "step",
                "time",
                "contact_index",
                "geom1",
                "geom2",
                "body1",
                "body2",
                "pos_x",
                "pos_y",
                "pos_z",
                "normal_x",
                "normal_y",
                "normal_z",
                "dist",
                "normal_force",
                "tangent_force_1",
                "tangent_force_2",
                "torsion_force",
                "rolling_force_1",
                "rolling_force_2",
                "hand_collision_geom",
                "object_geom",
                "hand_table_geom",
                "support_geom",
            ]
        )

    @staticmethod
    def _name(model: mujoco.MjModel, obj_type: mujoco.mjtObj, obj_id: int, fallback: str) -> str:
        name = mujoco.mj_id2name(model, obj_type, int(obj_id))
        return name if name is not None else fallback

    @staticmethod
    def _is_hand_collision(name: str) -> bool:
        return name not in {"cube_geom", "floor"} and bool(name)

    @staticmethod
    def _is_object_geom(name: str) -> bool:
        return name == "cube_geom" or "palm_object" in name or "grasp_object" in name or name.startswith("obj_")

    @staticmethod
    def _is_support_geom(name: str) -> bool:
        return name == "floor" or "table" in name.lower() or "counter" in name.lower()

    def write(self, step: int, sim_time: float, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        force6 = np.zeros(6, dtype=np.float64)
        hand_object_rows: list[list[str | int]] = []
        hand_table_rows: list[list[str | int]] = []
        other_rows: list[list[str | int]] = []
        for contact_idx in range(int(data.ncon)):
            contact = data.contact[contact_idx]
            geom1_id = int(contact.geom1)
            geom2_id = int(contact.geom2)
            body1_id = int(model.geom_bodyid[geom1_id])
            body2_id = int(model.geom_bodyid[geom2_id])
            geom1 = self._name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_id, f"geom_{geom1_id}")
            geom2 = self._name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_id, f"geom_{geom2_id}")
            body1 = self._name(model, mujoco.mjtObj.mjOBJ_BODY, body1_id, f"body_{body1_id}")
            body2 = self._name(model, mujoco.mjtObj.mjOBJ_BODY, body2_id, f"body_{body2_id}")
            mujoco.mj_contactForce(model, data, contact_idx, force6)
            normal = np.asarray(contact.frame[:3], dtype=np.float64)
            pos = np.asarray(contact.pos, dtype=np.float64)
            hand_geom = geom1 if self._is_hand_collision(geom1) else geom2 if self._is_hand_collision(geom2) else ""
            object_geom = geom1 if self._is_object_geom(geom1) else geom2 if self._is_object_geom(geom2) else ""
            support_geom = geom1 if self._is_support_geom(geom1) else geom2 if self._is_support_geom(geom2) else ""
            hand_table_geom = hand_geom if hand_geom and support_geom else ""
            row = [
                step,
                f"{sim_time:.9f}",
                contact_idx,
                geom1,
                geom2,
                body1,
                body2,
                f"{float(pos[0]):.9f}",
                f"{float(pos[1]):.9f}",
                f"{float(pos[2]):.9f}",
                f"{float(normal[0]):.9f}",
                f"{float(normal[1]):.9f}",
                f"{float(normal[2]):.9f}",
                f"{float(contact.dist):.9f}",
                f"{float(force6[0]):.9f}",
                f"{float(force6[1]):.9f}",
                f"{float(force6[2]):.9f}",
                f"{float(force6[3]):.9f}",
                f"{float(force6[4]):.9f}",
                f"{float(force6[5]):.9f}",
                hand_geom,
                object_geom,
                hand_table_geom,
                support_geom,
            ]
            if hand_geom and object_geom:
                hand_object_rows.append(row)
            elif hand_table_geom and support_geom:
                hand_table_rows.append(row)
            else:
                other_rows.append(row)
        for row in (hand_object_rows + hand_table_rows + other_rows)[: self.max_pairs_per_step]:
            self._writer.writerow(row)
            self.row_count += 1
        if self.row_count % 2000 == 0:
            self.flush()

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self.flush()
        self._file.close()
