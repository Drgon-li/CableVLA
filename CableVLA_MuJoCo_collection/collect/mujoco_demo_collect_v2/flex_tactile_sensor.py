"""TacSense adapter for the 4B4C gripper's deformable flexcomp pads."""
from __future__ import annotations

import mujoco
import numpy as np

from tactile_sensor import TactileSensor, TactileSensorConfig


class FlexAwareTactileSensor(TactileSensor):
    """Read only contacts on the flexible skin pinned to this sensor's finger."""

    def __init__(self, model, data, config):
        super().__init__(model, data, config)
        self._flex_welds: list[set[int]] = []
        for flex_id in range(model.nflex):
            first = int(model.flex_vertadr[flex_id])
            count = int(model.flex_vertnum[flex_id])
            welds = set()
            for vertex in range(first, first + count):
                body = int(model.flex_vertbodyid[vertex])
                if body >= 0:
                    welds.add(int(model.body_weldid[body]))
            self._flex_welds.append(welds)

    def flex_belongs_to_sensor(self, flex_id: int) -> bool:
        return 0 <= flex_id < len(self._flex_welds) and self.site_body_weldid in self._flex_welds[flex_id]

    def accumulate_flex_contact(self, contact, force6: np.ndarray) -> None:
        if self._frame_forces is None:
            raise RuntimeError("begin_step() must be called before accumulating contacts")

        flex_id = -1
        for side in (0, 1):
            if int(contact.geom[side]) == -1 and int(contact.flex[side]) >= 0:
                flex_id = int(contact.flex[side])
                break
        if not self.flex_belongs_to_sensor(flex_id):
            return

        site_pos = self.data.site_xpos[self.site_id]
        site_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        contact_pos = site_mat.T @ (contact.pos - site_pos)
        force_site = site_mat.T @ (contact.frame.reshape(3, 3).T @ force6[:3])
        normal_force = abs(float(force_site[2]))
        if not self._is_contact_relevant_to_site(contact_pos, normal_force):
            return
        if self.config.noise_std > 0.0 or self.config.noise_mean != 0.0:
            normal_force += float(self.rng.normal(self.config.noise_mean, self.config.noise_std))
        self._distribute_contact_force(contact_pos, normal_force, self._frame_forces, normal_force)

        if self._frame_forces_xyz is not None:
            for axis in range(3):
                value = normal_force if axis == 2 else float(force_site[axis])
                self._distribute_contact_force(
                    contact_pos, value, self._frame_forces_xyz[:, axis], normal_force
                )


def build_flex_tactile_sensors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    configs: tuple[TactileSensorConfig, ...],
) -> list[FlexAwareTactileSensor]:
    return [FlexAwareTactileSensor(model, data, cfg) for cfg in configs]


def compute_flex_tactile_vectors_single_pass(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tactile_sensors: list[FlexAwareTactileSensor],
    output_3d: bool = True,
    contact_filter=None,
) -> list[np.ndarray]:
    for sensor in tactile_sensors:
        sensor.begin_step(output_3d=output_3d)

    force6 = np.zeros(6, dtype=np.float64)
    for contact_idx in range(int(data.ncon)):
        contact = data.contact[contact_idx]
        if not any(int(contact.geom[s]) == -1 and int(contact.flex[s]) >= 0 for s in (0, 1)):
            continue
        if contact_filter is not None and not contact_filter(contact):
            continue
        mujoco.mj_contactForce(model, data, contact_idx, force6)
        for sensor in tactile_sensors:
            sensor.accumulate_flex_contact(contact, force6)

    vectors = []
    for sensor in tactile_sensors:
        sensor_data = sensor.finish_step()
        vectors.append(
            sensor.last_force_xyz.copy()
            if output_3d
            else sensor_data[: sensor.sensor_total_num].copy()
        )
    return vectors
