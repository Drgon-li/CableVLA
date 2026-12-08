# CableVLA · MuJoCo data collection

[中文说明](docs/README_zh.md) · [CableVLA project](https://drgon-li.github.io/CableVLA/)

Collect robot demonstrations of routing a flexible cable around three posts. A scripted expert chooses grasp points and moves the cable. Each successful episode includes synchronized arm and gripper state, tactile measurements from both fingers, wrist force and torque, cable geometry and contacts, and two RGB videos.

## Quick start

From this directory on Linux, create a Python environment. The reference collector uses Python 3.12 and MuJoCo 3.6. Batch collection also needs Bash, jq and a working EGL renderer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_scene.py
bash collect/mujoco_demo_collect_v2/collect_random_layout_batches.sh --output-dir outputs/run_001
```

The check loads the scene, generates a random cable layout, steps the simulation and reads back a short NPZ recording. The batch command attempts one episode using a 0.89 m cable and spring-mounted tactile elements. To collect more, set `WORKERS` (parallel slots per batch) and `BATCH_COUNT`. Use a fresh output directory for each independent run. The collector writes temporary episode XML files alongside the [base scene](collect/mujoco_demo_collect_v2/scenes/wire_harness_demo.xml), so keep that directory writable.

## Reading a run

Open `outputs/run_001/batch_000000/summary.json` for the successful episode count. Each accepted slot produces a JSON metadata file, an NPZ recording, a log, and two MP4 files. The wrist camera is `orbbec_305_wrist`; the external view is `orbbec_335l_external`. Rejected attempts are listed in `skipped.tsv`. A completed batch can contain zero accepted episodes.

The NPZ stores state and tactile frames at a nominal 30 Hz and wrist force/torque at 100 Hz. Use `t` and `force_t` as the respective time axes. For per-episode seeds, layouts, camera selection and tactile options, run:

```bash
python collect/mujoco_demo_collect_v2/gen_episode.py --help
```

[File provenance and asset inventory](docs/PROVENANCE.md)
