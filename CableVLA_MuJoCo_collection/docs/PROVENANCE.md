# Collector and assets

The workspace packages the MuJoCo wire-routing collector from the TacSense_hand project, under `collect/mujoco_demo_collect_v2/`, with its tactile modules from `scripts/`. The base MJCF resolves all 16 mesh files and seven textures relative to its own directory.

| Asset group | Location under the collector |
| --- | --- |
| Robot links | `assets/dual_arm_platform/meshes/` |
| Gripper links | `assets/4b4c_gripper/` |
| Camera and flange meshes | `assets/gemini305/`, `assets/gemini335L_base.stl`, `assets/flange_assembly_full.stl` |
| Workcell textures | `assets/insertion_factory/` |

The [upstream checksums](UPSTREAM.sha256) identify the source snapshot. Run `sha256sum -c FILES.sha256` from the workspace root to verify the distributed files. The collection launcher defaults to one worker and one attempt.

The source asset directories supplied no license notices. Asset names in this inventory identify the files and do not establish redistribution terms.
