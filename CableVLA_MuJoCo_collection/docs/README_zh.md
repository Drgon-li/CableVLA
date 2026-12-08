# CableVLA · MuJoCo 线缆布线数据采集

[English](../README.md)

脚本控制机械臂抓取柔性线缆并绕过三根柱子。每条成功示教包含双指触觉、腕部六维力、机械臂和夹爪状态、线缆几何与接触信息，以及腕部和外部两个视角的视频。

## 安装和运行

在工作区根目录执行以下命令。参考环境为 Linux、Python 3.12 和 MuJoCo 3.6。批采需要 Bash、jq 和可用的 EGL 离屏渲染环境。程序会在基础 XML 旁写入临时场景，因此该目录需要可写。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_scene.py
bash collect/mujoco_demo_collect_v2/collect_random_layout_batches.sh --output-dir outputs/run_001
```

检查脚本会加载场景、生成随机绳形、推进仿真并读回短段 NPZ。批采默认使用 0.89 m 线缆和弹簧触觉阵列，尝试一条示教。扩大规模时，用 `WORKERS` 指定每批并行槽数，用 `BATCH_COUNT` 指定批数。每次独立运行请使用新输出目录。

## 查看输出

在 `outputs/run_001/batch_000000/summary.json` 查看成功条数。每条成功样本包含 JSON、NPZ、日志、腕部和外部相机的 MP4。腕部相机为 `orbbec_305_wrist`，外部相机为 `orbbec_335l_external`。拒绝记录在 `skipped.tsv`，一次批采可能成功零条。

NPZ 中状态和触觉的标称采样率为 30 Hz，腕部力流为 100 Hz，对应时间戳为 `t`、`force_t`。运行 `python collect/mujoco_demo_collect_v2/gen_episode.py --help` 可查看种子、场景布局、相机和触觉参数。

[基础场景](../collect/mujoco_demo_collect_v2/scenes/wire_harness_demo.xml) · [文件来源与资产清单](PROVENANCE.md)
