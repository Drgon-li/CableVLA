from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np


def add_sensor_error_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-sensor-errors",
        action="store_true",
        help="Disable the default tactile sensor error chain; clean tactile data is still recorded.",
    )
    parser.add_argument(
        "--sensor-error-cfg",
        type=str,
        default="",
        help="JSON string overriding SensorErrorConfig defaults.",
    )
    parser.add_argument(
        "--sensor-error-full-scale",
        type=float,
        default=0.0,
        help="Per-taxel full scale in N. Every error term (noise/offset/hysteresis/deadzone) "
             "is a fraction of it, so it sets the whole error budget. 0 = keep the config default. "
             "MUST be calibrated against the real taxel range; the model default is a placeholder.",
    )
    parser.add_argument(
        "--sensor-error-seed",
        type=int,
        default=-1,
        help="RNG seed for sensor error sampling. -1 uses the demo seed when available, otherwise 0.",
    )


def _resolve_seed(args: argparse.Namespace) -> int:
    seed = int(getattr(args, "sensor_error_seed", -1))
    if seed >= 0:
        return seed
    demo_seed = int(getattr(args, "seed", -1))
    return demo_seed if demo_seed >= 0 else 0


def build_sensor_error_model(
    args: argparse.Namespace,
    tactile_sensors: list[Any],
    *,
    seed_override: int | None = None,
) -> tuple[Any | None, int | None]:
    if getattr(args, "no_sensor_errors", False) or not tactile_sensors:
        return None, None
    try:
        from sensor_error_model import SensorErrorConfig, TactileErrorModel
    except ImportError as exc:
        raise RuntimeError(
            "Sensor errors are enabled by default, but scripts/sensor_error_model.py is not available. "
            "Use --no-sensor-errors to run without the sensor error chain."
        ) from exc

    cfg_text = getattr(args, "sensor_error_cfg", "")
    if cfg_text:
        try:
            cfg = SensorErrorConfig.from_json(cfg_text)
        except AttributeError:
            cfg = SensorErrorConfig.from_dict(json.loads(cfg_text))
    else:
        cfg = SensorErrorConfig()
    full_scale = float(getattr(args, "sensor_error_full_scale", 0.0) or 0.0)
    if full_scale > 0:                     # 显式给的旋钮优先于 cfg 里的值
        cfg.full_scale = full_scale
    if not getattr(cfg, "enabled", True):
        return None, None

    seed = _resolve_seed(args) if seed_override is None else int(seed_override)
    rng = np.random.default_rng(seed)
    sensor_specs = [
        (sensor.config.sensor_name, sensor.config.rows, sensor.config.cols)
        for sensor in tactile_sensors
    ]
    return TactileErrorModel(sensor_specs, cfg, rng), seed
