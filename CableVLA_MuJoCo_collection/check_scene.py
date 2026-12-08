"""Load the canonical scene and sample the collector locally in a temporary episode."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mujoco
import numpy as np

source = Path(__file__).resolve().parent / "collect/mujoco_demo_collect_v2"
sys.path.insert(0, str(source))
import gen_episode as episode
import flip_wire_outside as expert
import wire_harness_demo as wire


def main():
    wire.load_model(wire.DEFAULT_SCENE)
    _, nseg, scene = episode.regen_wire(
        0.89, uuid4().hex, 5200000, gripper_sensor="sphere_spring", random_layout=True
    )
    try:
        model = wire.load_model(scene)
        wire.WIRE_COUNT_SEG = nseg
        model.opt.timestep = 0.0005
        data = mujoco.MjData(model)
        expert.setup_expert(model, data)
        sensors = wire.build_tactile_sensors(model, data, wire.TACTILE_CONFIGS)
        recorder = wire.EpisodeRecorder(model, data, sensors=sensors)
        for _ in range(20):
            mujoco.mj_step(model, data, nstep=8)
            recorder.sync()
        with TemporaryDirectory() as output:
            path = Path(output) / "check.npz"
            recorder.save(path, {})
            with np.load(path, allow_pickle=False) as arrays:
                for key in ("tactile", "ee_wrench", "wire_xyz", "force_ee_wrench"):
                    a = arrays[key]
                    if not a.size or not np.isfinite(a).all():
                        raise ValueError(f"Invalid data for {key}")
                    print(key, a.shape)
        for cam in ("orbbec_305_wrist", "orbbec_335l_external"):
            print(cam, model.camera(cam).id)
    finally:
        scene.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
