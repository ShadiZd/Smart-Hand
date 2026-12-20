"""Tests for the learned mapping and the laptop -> hub bridge.

Run from the project root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm_mapper import ArmMapper, Calibration, Joints  # noqa: E402
from config import load_config  # noqa: E402
from controller import (  # noqa: E402
    Bridge,
    _scan_row,
    check_servo,
    clamp,
    format_command,
    home_servo,
    hub_limits,
    is_gatt_busy,
    load_state,
    map_joints_to_servo,
    sort_scan_rows,
    write_command,
)
from learning import ArmModel, Dataset, evenly_spaced, fit_joint  # noqa: E402

# A neutral 1:1 mapping for testing the math, independent of the real arm.
IDENTITY_SERVO = {
    "base": {"min_deg": -90.0, "max_deg": 90.0, "invert": False, "home_deg": 0.0},
    "elbow": {"min_deg": -90.0, "max_deg": 90.0, "invert": False, "home_deg": 0.0},
    "gripper": {"min_deg": 0.0, "max_deg": 100.0, "invert": False, "home_deg": 0.0},
}
IDENTITY_LIMITS = {
    "base_deg": [-90.0, 90.0],
    "shoulder_deg": [-90.0, 90.0],
    "grip_pct": [0.0, 100.0],
}


def state(**overrides):
    doc = {
        "schema": "smart_hand/1",
        "alive": True,
        "tracked": True,
        "paused": False,
        "calibrating": False,
        "stale_ms": 0,
        "joints": {"base_deg": 0.0, "shoulder_deg": 0.0, "grip_pct": 0.0},
    }
    doc.update(overrides)
    return doc


class TestServoMapping(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None)
        self.servo = self.cfg["servo"]
        self.limits = self.cfg["mapping"]["limits"]

    def test_identity_defaults(self):
        out = map_joints_to_servo(
            {"base_deg": 0.0, "shoulder_deg": 30.0, "grip_pct": 50.0},
            IDENTITY_SERVO,
            IDENTITY_LIMITS,
        )
        self.assertAlmostEqual(out["base"], 0.0)
        self.assertAlmostEqual(out["elbow"], 30.0)
        self.assertAlmostEqual(out["gripper"], 50.0)

    def test_scaling_inversion_and_clamping(self):
        servo = {
            "base": {"min_deg": -10.0, "max_deg": 10.0, "invert": True, "home_deg": 0.0},
            "elbow": {"min_deg": 0.0, "max_deg": 50.0, "invert": False, "home_deg": 0.0},
            "gripper": {"min_deg": 0.0, "max_deg": 50.0, "invert": False, "home_deg": 0.0},
        }
        limits = {
            "base_deg": [-1.0, 1.0],
            "shoulder_deg": [0.0, 100.0],
            "grip_pct": [0.0, 100.0],
        }
        out = map_joints_to_servo(
            {"base_deg": 1.0, "shoulder_deg": 100.0, "grip_pct": 50.0}, servo, limits
        )
        self.assertAlmostEqual(out["base"], -10.0)
        self.assertAlmostEqual(out["elbow"], 50.0)
        self.assertAlmostEqual(out["gripper"], 25.0)

        # Values outside the logical range are clamped, never extrapolated.
        out = map_joints_to_servo(
            {"base_deg": 99.0, "shoulder_deg": -99.0, "grip_pct": 500.0}, servo, limits
        )
        self.assertAlmostEqual(out["base"], -10.0)
        self.assertAlmostEqual(out["elbow"], 0.0)
        self.assertAlmostEqual(out["gripper"], 50.0)

    def test_home_and_command(self):
        home = home_servo(self.servo)
        self.assertEqual(home, {"base": 0.0, "elbow": 0.0, "gripper": 0.0})
        self.assertEqual(
            format_command({"base": 1.0, "elbow": -2.5, "gripper": 3.0}, 400.0),
            "J,1,-2,3,400",
        )
        # The longest possible line must fit in one 19-byte BLE payload.
        longest = format_command(
            {"base": -85.0, "elbow": -45.0, "gripper": -148.0}, 900.0
        )
        self.assertLessEqual(len(longest), 18)
        self.assertAlmostEqual(clamp(5, 0, 3), 3.0)


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.bridge = Bridge(
            IDENTITY_SERVO,
            IDENTITY_LIMITS,
            stale_ms=1000,
            hold_last=True,
            speed_deg_s=400,
            max_step_deg=25,
        )

    def test_tracks_and_rate_limits(self):
        self.bridge.seed({"base": 0.0, "elbow": 0.0, "gripper": 0.0})
        doc = state(joints={"base_deg": 90.0, "shoulder_deg": 85.0, "grip_pct": 100.0})
        step = self.bridge.step(doc, 20)
        self.assertTrue(step.tracked)
        self.assertEqual(step.command, "J,25,25,25,400")
        for _ in range(10):
            step = self.bridge.step(doc, 20)
        self.assertEqual(step.command, "J,90,85,100,400")

    def test_hold_when_arm_lost(self):
        tracked = self.bridge.step(
            state(joints={"base_deg": 10.0, "shoulder_deg": 20.0, "grip_pct": 30.0}), 20
        )
        held = self.bridge.step(state(tracked=False, stale_ms=300), 40)
        self.assertFalse(held.tracked)
        self.assertIn("holding", held.reason)
        self.assertEqual(held.command, tracked.command)

    def test_paused_and_calibrating_hold(self):
        self.bridge.step(state(joints={"base_deg": 10.0}), 10)
        self.assertIn("paused", self.bridge.step(state(paused=True), 20).reason)
        self.assertIn("calibrating", self.bridge.step(state(calibrating=True), 20).reason)

    def test_stale_alive_and_missing(self):
        self.assertIsNone(self.bridge.step(None, 5000).command)
        self.assertIsNone(self.bridge.step(state(alive=False), 20).command)
        self.assertIsNone(self.bridge.step(state(), 2000).command)

    def test_seed_makes_first_move_relative_to_actual(self):
        self.bridge.seed({"base": 40.0, "elbow": 20.0, "gripper": 10.0})
        step = self.bridge.step(
            state(joints={"base_deg": 90.0, "shoulder_deg": 85.0, "grip_pct": 100.0}), 5
        )
        self.assertEqual(step.command, "J,65,45,35,400")

    def test_load_state_reports_age(self):
        tmp = Path(tempfile.mkdtemp()) / "arm_state.json"
        tmp.write_text(json.dumps(state()), encoding="utf-8")
        doc, age = load_state(tmp)
        self.assertEqual(doc["schema"], "smart_hand/1")
        self.assertLess(age, 2000)
        self.assertIsNone(load_state(tmp.parent / "missing.json")[0])


class TestBleWrites(unittest.TestCase):
    class Busy(Exception):
        pass

    class FakeHub:
        def __init__(self, failures: int = 0, code: int = 0x81) -> None:
            self.failures = failures
            self.code = code
            self.lines: list[str] = []

        async def write_line(self, line: str) -> None:
            if self.failures:
                self.failures -= 1
                raise TestBleWrites.Busy(self.code, "GATT Protocol Error")
            self.lines.append(line)

    def test_busy_detection(self):
        self.assertTrue(is_gatt_busy(self.Busy(0x81, "busy")))
        self.assertFalse(is_gatt_busy(self.Busy(0x13, "not allowed")))
        self.assertFalse(is_gatt_busy(RuntimeError("plain")))

    def test_retries_transient_busy(self):
        hub = self.FakeHub(failures=2)
        self.assertTrue(asyncio.run(write_command(hub, "J,0,0,0,150")))
        self.assertEqual(hub.lines, ["J,0,0,0,150"])

    def test_busy_that_never_clears_is_dropped_not_fatal(self):
        # A hub that stopped reading stdin fills its buffer: every write is
        # BUSY.  The bridge must skip the frame and keep the connection.
        hub = self.FakeHub(failures=99)
        self.assertFalse(asyncio.run(write_command(hub, "J,0,0,0,150")))
        self.assertEqual(hub.lines, [])

    def test_other_gatt_errors_are_not_retried(self):
        hub = self.FakeHub(failures=2, code=0x13)
        with self.assertRaises(self.Busy):
            asyncio.run(write_command(hub, "J,0,0,0,150"))
        self.assertEqual(hub.failures, 1)

    def test_rejects_lines_that_would_be_split(self):
        with self.assertRaises(ValueError):
            asyncio.run(write_command(self.FakeHub(), "J," + "9" * 20))


class TestLearning(unittest.TestCase):
    def test_least_squares_recovers_a_curve(self):
        rng = np.random.default_rng(7)
        samples = []
        for raw in np.linspace(-5, 5, 50):
            target = 5.0 + 2.5 * raw - 0.4 * raw**2
            samples.append({"raw": float(raw), "target": float(target), "n": 1})
        fit = fit_joint(samples, degree=2, ridge=0.0)
        self.assertIsNotNone(fit)
        self.assertLess(fit.rmse, 1e-6)
        self.assertAlmostEqual(fit.predict(0.0), 5.0, places=4)
        self.assertAlmostEqual(fit.predict(2.0), 5.0 + 5.0 - 1.6, places=4)

    def test_dataset_merges_and_persists(self):
        tmp = Path(tempfile.mkdtemp()) / "training_data.json"
        ds = Dataset(tmp)
        self.assertEqual(ds.add("base_deg", 10.0, 20.0), "added")
        self.assertEqual(ds.add("base_deg", 12.0, 20.5), "updated")
        self.assertEqual(len(ds.samples["base_deg"]), 1)
        self.assertEqual(ds.samples["base_deg"][0]["n"], 2)
        self.assertAlmostEqual(ds.samples["base_deg"][0]["raw"], 11.0)
        ds.save()

        again = Dataset(tmp)
        self.assertEqual(len(again.samples["base_deg"]), 1)
        self.assertEqual(again.samples["base_deg"][0]["n"], 2)
        self.assertEqual(again.total(), 1)

    def test_sweep_capture_is_bounded(self):
        ds = Dataset(Path(tempfile.mkdtemp()) / "d.json")
        values = list(np.linspace(-40, 40, 300))
        added = ds.add_sweep(
            "base_deg", values, lambda v: v, count=20, tol=4.0, max_samples=12
        )
        self.assertEqual(added, 20)
        self.assertLessEqual(len(ds.samples["base_deg"]), 12)
        picked = evenly_spaced(values, 20)
        self.assertEqual(len(picked), 20)
        self.assertLess(picked[0], picked[-1])

    def test_model_predicts_and_round_trips(self):
        tmp = Path(tempfile.mkdtemp()) / "arm_model.json"
        ds = Dataset(tmp.parent / "data.json")
        for i in range(24):
            raw = -3.0 + 6.0 * i / 23.0
            ds.add("base_deg", raw, 2.0 * raw, tol=0.01)
        model = ArmModel(tmp)
        report = model.train_and_save(ds, min_samples=6, ridge=0.0)
        self.assertTrue(report["base_deg"]["trained"])
        self.assertAlmostEqual(model.predict("base_deg", 1.5), 3.0, places=3)

        loaded = ArmModel(tmp)
        self.assertTrue(loaded.has("base_deg"))
        self.assertAlmostEqual(loaded.predict("base_deg", -2.0), -4.0, places=3)


class TestMapperModel(unittest.TestCase):
    def test_model_overrides_calibration(self):
        class FakeModel:
            def predict(self, key, raw):
                return {"base_deg": 11.0, "shoulder_deg": 22.0, "grip_pct": 33.0}[key]

        cfg = load_config(None)
        cfg["camera"]["mirror"] = False
        cfg["tracking"]["arm"] = "right"
        mapper = ArmMapper(cfg, Calibration(Path(tempfile.mkdtemp()) / "cal.json"), FakeModel())
        out = mapper.map_raw(Joints(base_deg=0.0, shoulder_deg=0.0, grip_pct=0.0))
        self.assertAlmostEqual(out.base_deg, 11.0)
        self.assertAlmostEqual(out.shoulder_deg, 22.0)
        self.assertAlmostEqual(out.grip_pct, 33.0)

    def test_invert_is_applied_after_the_model(self):
        class FakeModel:
            def predict(self, key, raw):
                return 30.0 if key == "base_deg" else None

        cfg = load_config(None)
        limits = cfg["mapping"]["limits"]
        cal = Calibration(Path(tempfile.mkdtemp()) / "cal.json")
        cal.data["invert"]["base"] = True
        mapper = ArmMapper(cfg, cal, FakeModel())
        out = mapper.map_raw(Joints(base_deg=0.0, shoulder_deg=0.0, grip_pct=0.0))
        lo, hi = limits["base_deg"]
        self.assertAlmostEqual(out.base_deg, lo + hi - 30.0)

        # Training samples are stored un-inverted, so the curve never bakes in
        # a direction that the invert key would then flip twice.
        raw = Joints(base_deg=-60.0, shoulder_deg=0.0, grip_pct=0.0)
        plain = cal.map_joints("hand", raw, limits, apply_invert=False)
        mirrored = cal.map_joints("hand", raw, limits)
        self.assertAlmostEqual(plain.base_deg, limits["base_deg"][0])
        self.assertAlmostEqual(mirrored.base_deg, limits["base_deg"][1])


class TestHubProgram(unittest.TestCase):
    """Static checks on hub_main.py: it runs on Pybricks, not on CPython."""

    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / "hub_main.py"
        self.tree = ast.parse(self.path.read_text(encoding="utf-8"))

    def test_reads_bytes_the_pybricks_way(self):
        names = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names.add(alias.name)
            elif isinstance(node, ast.Name):
                names.add(node.id)
        # Pybricks firmware has no sys.stdin; input arrives byte-by-byte.
        self.assertIn("read_input_byte", names)
        self.assertNotIn("stdin", names)
        self.assertFalse(any(getattr(n, "module", "") == "sys" for n in ast.walk(self.tree) if isinstance(n, ast.ImportFrom)))

    def test_stopwatch_is_not_started_manually(self):
        # StopWatch has no start() method in Pybricks.  Calling it killed the
        # hub program at startup, so stdin was never drained and every BLE
        # write eventually failed with BUSY (0x81).
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotEqual(node.func.attr, "start", "use StopWatch() directly")

    def test_never_calls_bytes_decode(self):
        # This Pybricks build has no bytes.decode(), so the reader builds each
        # command with chr() and never converts a byte buffer back to text.
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotEqual(node.func.attr, "decode")

    def test_hard_limits_cover_the_configured_servo_ranges(self):

        cfg = load_config(None)
        found = hub_limits(self.path)
        self.assertEqual(set(found), {"base", "elbow", "gripper"})
        for motor, _joint, _limit in (
            ("base", "base_deg", "base_deg"),
            ("elbow", "shoulder_deg", "shoulder_deg"),
            ("gripper", "grip_pct", "grip_pct"),
        ):
            servo = cfg["servo"][motor]
            lo, hi = found[motor]
            self.assertLessEqual(lo, float(servo["min_deg"]), motor)
            self.assertGreaterEqual(hi, float(servo["max_deg"]), motor)

    def test_check_servo_passes_with_defaults(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_servo(load_config(None), self.path)
        self.assertEqual(code, 0)
        self.assertIn("OK: config and hub clamps agree", buf.getvalue())

    def test_check_servo_flags_a_narrow_hub_clamp(self):
        cfg = load_config(None)
        cfg["servo"]["base"]["max_deg"] = 140.0
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_servo(cfg, self.path)
        self.assertEqual(code, 1)
        self.assertIn("TOO NARROW", buf.getvalue())


class TestBluetoothScan(unittest.TestCase):
    UUID = "c5f50001-8280-46da-89f4-6d8051e4aeef"

    def test_rows_put_hubs_first_then_strongest(self):
        rows = [
            {"name": "phone", "address": "AA", "rssi": -40, "hub": False},
            {"name": "far", "address": "BB", "rssi": -80, "hub": True},
            {"name": "near", "address": "CC", "rssi": -20, "hub": True},
        ]
        self.assertEqual(
            [row["address"] for row in sort_scan_rows(rows)],
            ["CC", "BB", "AA"],
        )

    def test_row_detects_the_pybricks_service(self):
        adv = SimpleNamespace(local_name="Chicken", rssi=-22, service_uuids=[self.UUID.upper()])
        device = SimpleNamespace(name="ignored", address="D2:2C:9B:82:49:48")
        row = _scan_row("D2:2C:9B:82:49:48", device, adv, self.UUID)
        self.assertTrue(row["hub"])
        self.assertEqual(row["name"], "Chicken")
        self.assertEqual(row["rssi"], -22)

    def test_row_falls_back_to_device_name_and_handles_no_rssi(self):
        adv = SimpleNamespace(local_name=None, rssi=None, service_uuids=[])
        device = SimpleNamespace(name="Phone")
        row = _scan_row("AA", device, adv, self.UUID)
        self.assertFalse(row["hub"])
        self.assertEqual(row["name"], "Phone")
        self.assertEqual(row["rssi"], -999)


if __name__ == "__main__":
    unittest.main()
