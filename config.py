"""Configuration loading with defaults.

A partial ``config.json`` is fine: anything missing is filled from ``DEFAULTS``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
        "fps": 30,
        "backend": "dshow",
        "mirror": True,
    },
    "models": {
        "pose": "models/pose_landmarker_lite.task",
        "hand": "models/hand_landmarker.task",
        "pose_confidence": 0.5,
        "hand_confidence": 0.4,
        "delegate": "cpu",
        "inference_width": 0,
        "hand_interval": 2,
    },
    "tracking": {
        "arm": "auto",
        "grip": True,
        "min_visibility": 0.5,
    },
    "mapping": {
        "mode": "hand",
        "base_gain": 120.0,
        "limits": {
            # Measured on the actual arm, relative to the startup pose
            # (base centre, elbow default, gripper open). See README §7.
            "base_deg": [-85.0, 65.0],
            "shoulder_deg": [-75.0, 70.0],
            "grip_pct": [0.0, 100.0],
        },
        "smoothing": {"min_cutoff": 1.2, "beta": 0.02, "d_cutoff": 1.0},
        "deadband_deg": 0.15,
        "max_rate_deg_s": 400.0,
    },
    "output": {
        "path": "arm_state.json",
        "write_hz": 15.0,
        "heartbeat_s": 1.0,
        "pretty": False,
    },
    "calibration": {
        "path": "calibration.json",
        "prep_s": 2.0,
        "sweep_s": 4.0,
    },
    "learning": {
        "enabled": True,
        "data": "training_data.json",
        "model": "arm_model.json",
        "degree": {"base_deg": 3, "shoulder_deg": 3, "grip_pct": 2},
        "ridge": 0.0001,
        "min_samples": 6,
        "auto_capture": True,
        "auto_train": True,
        "samples_per_sweep": 24,
        "merge_tol_deg": 4.0,
        "max_samples_per_joint": 160,
    },
    "servo": {
        # Motor degrees are relative to the startup pose (ZERO_AT_START=True).
        "base": {"port": "E", "min_deg": -85.0, "max_deg": 65.0, "invert": False, "home_deg": 0.0},
        "elbow": {"port": "C", "min_deg": -75.0, "max_deg": 70.0, "invert": False, "home_deg": 0.0},
        "gripper": {"port": "A", "min_deg": -148.0, "max_deg": 0.0, "invert": False, "home_deg": 0.0},
    },
    "controller": {
        "state_path": "arm_state.json",
        "hub_script": "hub_main.py",
        "hub_name": None,
        "rate_hz": 20.0,
        "stale_ms": 1000,
        "hold_on_lost": True,
        "home_on_start": False,
        "speed_deg_s": 400.0,
        "home_speed_deg_s": 200.0,
        "max_step_deg": 25.0,
        "scan_timeout_s": 10.0,
        "reconnect": True,
        "reconnect_delay_s": 3.0,
    },
    "display": {"enabled": True, "show_fps": True},
}

VALID_ARMS = ("auto", "left", "right")
VALID_MODES = ("hand", "arm")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        user = json.load(fh)
    return deep_merge(cfg, user)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of human-readable problems (empty means OK)."""
    problems: list[str] = []
    if str(cfg["tracking"]["arm"]).lower() not in VALID_ARMS:
        problems.append(f"tracking.arm must be one of {VALID_ARMS}")
    if str(cfg["mapping"]["mode"]).lower() not in VALID_MODES:
        problems.append(f"mapping.mode must be one of {VALID_MODES}")

    limits = cfg["mapping"]["limits"]
    for name in ("base_deg", "shoulder_deg", "grip_pct"):
        lo, hi = limits[name]
        if float(lo) >= float(hi):
            problems.append(f"mapping.limits.{name} must be [min, max] with min < max")
    if not 1 <= int(cfg["camera"]["width"]) <= 7680:
        problems.append("camera.width looks invalid")
    if not 1 <= int(cfg["camera"]["height"]) <= 4320:
        problems.append("camera.height looks invalid")
    if float(cfg["output"]["write_hz"]) <= 0:
        problems.append("output.write_hz must be > 0")
    if str(cfg["models"]["delegate"]).strip().lower() not in ("auto", "gpu", "cpu"):
        problems.append("models.delegate must be one of auto, gpu, cpu")
    if int(cfg["models"]["inference_width"]) < 0:
        problems.append("models.inference_width must be >= 0 (0 = native size)")

    if float(cfg["controller"]["rate_hz"]) <= 0:
        problems.append("controller.rate_hz must be > 0")
    if float(cfg["controller"]["speed_deg_s"]) <= 0:
        problems.append("controller.speed_deg_s must be > 0")
    if float(cfg["controller"]["max_step_deg"]) < 0:
        problems.append("controller.max_step_deg must be >= 0")
    for key, deg in cfg["learning"]["degree"].items():
        if not 1 <= int(deg) <= 6:
            problems.append(f"learning.degree.{key} must be between 1 and 6")
    for name, servo in cfg["servo"].items():
        if float(servo["min_deg"]) >= float(servo["max_deg"]):
            problems.append(f"servo.{name} must have min_deg < max_deg")
        if str(servo.get("port", "")).upper() not in ("A", "B", "C", "D", "E", "F"):
            problems.append(f"servo.{name}.port must be one of A..F")
    if not 1 <= int(cfg["learning"]["samples_per_sweep"]) <= 500:
        problems.append("learning.samples_per_sweep looks invalid")
    return problems
