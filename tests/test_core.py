"""Unit tests for the camera-side pipeline (no camera or models needed).

Run from the project root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm_mapper import (  # noqa: E402
    Calibration,
    HandFrame,
    Joints,
    OneEuroFilter,
    PoseFrame,
    SIDES,
    _deadband,
    _grip_ratio,
    _rate_limit,
    map_range,
    ArmMapper,
)
from config import load_config, validate_config  # noqa: E402
from state_writer import StateWriter  # noqa: E402


def make_cfg(**overrides):
    cfg = load_config(None)
    cfg["camera"]["mirror"] = False
    cfg["tracking"]["arm"] = "right"
    for key, value in overrides.items():
        cfg[key] = value
    return cfg


def make_pose(wrist_x=0.75, wrist_y=0.55, elbow=(0.72, 0.68), visible=0.9) -> PoseFrame:
    xy = np.zeros((33, 2), dtype=np.float32)
    vis = np.full(33, 0.1, dtype=np.float32)
    xy[11] = (0.35, 0.30)  # left shoulder
    xy[12] = (0.65, 0.30)  # right shoulder
    xy[13] = elbow        # left elbow
    xy[14] = elbow        # right elbow
    xy[15] = (0.30, 0.55)  # left wrist
    xy[16] = (wrist_x, wrist_y)  # right wrist
    vis[[11, 12, 13, 14, 15, 16]] = visible
    return PoseFrame(xy=xy, z=np.zeros(33, dtype=np.float32), vis=vis)


def make_hand(wrist=(0.75, 0.55), openness=1.0) -> HandFrame:
    xy = np.zeros((21, 2), dtype=np.float32)
    xy[0] = wrist          # wrist
    xy[9] = (wrist[0], wrist[1] - 0.10)  # middle MCP -> palm length 0.10
    # thumb tip and finger tips spread around the palm
    xy[4] = (wrist[0] - 0.10 * openness, wrist[1] - 0.05)
    xy[8] = (wrist[0] + 0.10 * openness, wrist[1] - 0.08)
    xy[12] = (wrist[0] + 0.08 * openness, wrist[1] - 0.12)
    xy[16] = (wrist[0] + 0.02 * openness, wrist[1] - 0.14)
    xy[20] = (wrist[0] - 0.05 * openness, wrist[1] - 0.14)
    return HandFrame(xy=xy, z=np.zeros(21, dtype=np.float32), score=0.95, handedness="Right")


class TestMath(unittest.TestCase):
    def test_map_range_endpoints_and_clamp(self):
        self.assertAlmostEqual(map_range(-10, 0, 100, -90, 90), -90)
        self.assertAlmostEqual(map_range(0, 0, 100, -90, 90), -90)
        self.assertAlmostEqual(map_range(50, 0, 100, -90, 90), 0)
        self.assertAlmostEqual(map_range(100, 0, 100, -90, 90), 90)
        self.assertAlmostEqual(map_range(150, 0, 100, -90, 90), 90)

    def test_one_euro_converges(self):
        f = OneEuroFilter(min_cutoff=2.0, beta=0.0)
        for _ in range(120):
            out = f.filter(10.0, 1 / 30)
        self.assertAlmostEqual(out, 10.0, places=3)

    def test_rate_limit_and_deadband(self):
        self.assertAlmostEqual(_rate_limit(0.0, 100.0, 5.0), 5.0)
        self.assertAlmostEqual(_rate_limit(0.0, 2.0, 5.0), 2.0)
        self.assertEqual(_deadband(10.0, 10.1, 0.5), 10.0)
        self.assertEqual(_deadband(10.0, 10.6, 0.5), 10.6)


class TestMapper(unittest.TestCase):
    def test_detects_arm_and_maps_joints(self):
        cfg = make_cfg()
        mapper = ArmMapper(cfg, Calibration(Path(tempfile.mkdtemp()) / "cal.json"))
        result = mapper.update(make_pose(), [make_hand()], (720, 1280, 3), now=1.0)
        self.assertTrue(result.tracked)
        self.assertEqual(result.raw.side, "right")
        self.assertTrue(result.raw.grip_ok)
        self.assertGreater(result.joints.grip_pct, 10)
        self.assertGreater(result.joints.shoulder_deg, -90)

    def test_hand_right_of_shoulder_positive_base(self):
        cfg = make_cfg()
        mapper = ArmMapper(cfg, Calibration(Path(tempfile.mkdtemp()) / "cal.json"))
        right = mapper.update(make_pose(wrist_x=0.80), [], (720, 1280, 3), now=1.0).joints.base_deg
        mapper.reset()
        left = mapper.update(make_pose(wrist_x=0.50), [], (720, 1280, 3), now=2.0).joints.base_deg
        self.assertGreater(right, 0)
        self.assertLess(left, 0)

    def test_low_visibility_is_not_tracked(self):
        cfg = make_cfg()
        mapper = ArmMapper(cfg, Calibration(Path(tempfile.mkdtemp()) / "cal.json"))
        result = mapper.update(make_pose(visible=0.1), [], (720, 1280, 3), now=1.0)
        self.assertFalse(result.tracked)
        self.assertEqual(result.raw.reason, "low visibility")

    def test_grip_open_vs_closed(self):
        wide, _ = _grip_ratio([make_hand(openness=1.0)], np.array([0.75, 0.55]), 16 / 9)
        narrow, _ = _grip_ratio([make_hand(openness=0.2)], np.array([0.75, 0.55]), 16 / 9)
        self.assertGreater(wide, narrow)

    def test_limits_are_respected(self):
        cfg = make_cfg()
        mapper = ArmMapper(cfg, Calibration(Path(tempfile.mkdtemp()) / "cal.json"))
        mapper._limits = {"base_deg": [-10, 10], "shoulder_deg": [-10, 10], "grip_pct": [0, 100]}
        for i in range(60):
            result = mapper.update(make_pose(wrist_x=0.95), [make_hand()], (720, 1280, 3), now=1 + i / 30)
        j = result.joints
        self.assertLessEqual(j.base_deg, 10)
        self.assertGreaterEqual(j.base_deg, -10)
        self.assertLessEqual(abs(j.shoulder_deg), 10)


class TestCalibration(unittest.TestCase):
    def test_save_and_reload(self):
        tmp = Path(tempfile.mkdtemp()) / "cal.json"
        cal = Calibration(tmp)
        cal.set_range("hand", "base_in", -20, 40)
        cal.set_grip_range(0.4, 1.8)
        cal.save()
        self.assertTrue(tmp.exists())

        cal2 = Calibration(tmp)
        self.assertEqual(cal2.profile("hand")["base_in"], [-20.0, 40.0])
        self.assertEqual(cal2.data["grip"], {"closed": 0.4, "open": 1.8})

    def test_mapping_and_inversion(self):
        tmp = Path(tempfile.mkdtemp()) / "cal.json"
        cal = Calibration(tmp)
        cal.set_range("hand", "base_in", -50, 50)
        limits = {"base_deg": [-90, 90], "shoulder_deg": [-30, 90], "grip_pct": [0, 100]}
        out = cal.map_joints("hand", Joints(base_deg=25, shoulder_deg=0, grip_pct=0.55), limits)
        self.assertAlmostEqual(out.base_deg, 45.0)
        cal.toggle_invert("base")
        out2 = cal.map_joints("hand", Joints(base_deg=25, shoulder_deg=0, grip_pct=0.55), limits)
        self.assertAlmostEqual(out2.base_deg, -45.0)


class TestConfigAndWriter(unittest.TestCase):
    def test_default_config_is_valid(self):
        self.assertEqual(validate_config(load_config(None)), [])

    def test_state_file_is_replaced_atomically(self):
        tmp = Path(tempfile.mkdtemp()) / "arm_state.json"
        writer = StateWriter(tmp, write_hz=100)
        writer.write({"seq": 1, "joints": {"base_deg": 1.0}})
        writer.write({"seq": 2, "joints": {"base_deg": 2.0}}, force=True)
        data = json.loads(tmp.read_text(encoding="utf-8"))
        self.assertEqual(data["seq"], 2)
        self.assertFalse((tmp.parent / (tmp.name + ".tmp")).exists())
        self.assertEqual(len(list(tmp.parent.glob("arm_state*.json"))), 1)

    def test_write_throttle_and_force(self):
        tmp = Path(tempfile.mkdtemp()) / "arm_state.json"
        writer = StateWriter(tmp, write_hz=1)
        self.assertTrue(writer.write({"seq": 1}))
        self.assertFalse(writer.write({"seq": 2}))
        self.assertTrue(writer.write({"seq": 3}, force=True))
        self.assertEqual(json.loads(tmp.read_text())["seq"], 3)


if __name__ == "__main__":
    unittest.main()
