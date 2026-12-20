"""Delegate selection tests -- no camera, no real landmarker.

The interesting case is the one that actually happens on Windows: MediaPipe
wheels are built without GPU support, so a GPU request must degrade to CPU
instead of crashing the teleoperation loop.
"""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config, validate_config  # noqa: E402
from pose_tracker import (  # noqa: E402
    DELEGATE_MODES,
    _delegate,
    _open_landmarker,
    delegate_banner,
    describe_delegate_failure,
    gpu_status,
    normalise_delegate,
    reset_delegate_cache,
)


class FakeLandmarker:
    def __init__(self, device: str) -> None:
        self.device = device


def fake_build(calls: list[str], gpu_error: Exception | None = None):
    def build(device: str) -> FakeLandmarker:
        calls.append(device)
        if device == "GPU" and gpu_error is not None:
            raise gpu_error
        return FakeLandmarker(device)

    return build


class TestDelegateSelection(unittest.TestCase):
    def setUp(self) -> None:
        reset_delegate_cache()
        self.err = io.StringIO()
        self._stderr = contextlib.redirect_stderr(self.err)
        self._stderr.__enter__()

    def tearDown(self) -> None:
        self._stderr.__exit__(None, None, None)
        reset_delegate_cache()

    def test_accepts_only_known_modes(self):
        self.assertEqual(DELEGATE_MODES, ("auto", "gpu", "cpu"))
        for raw, want in (("GPU", "gpu"), ("Cpu", "cpu"), ("auto", "auto"), ("", "auto")):
            self.assertEqual(normalise_delegate(raw), want)
        with self.assertRaises(ValueError):
            normalise_delegate("tpu")

    def test_cpu_mode_never_touches_the_gpu(self):
        calls: list[str] = []
        obj, used = _open_landmarker("cpu", "pose", fake_build(calls))
        self.assertEqual(used, "CPU")
        self.assertEqual(obj.device, "CPU")
        self.assertEqual(calls, ["CPU"])
        self.assertIsNone(gpu_status()[0])

    def test_gpu_success_sticks(self):
        calls: list[str] = []
        obj, used = _open_landmarker("auto", "pose", fake_build(calls))
        self.assertEqual((used, obj.device), ("GPU", "GPU"))
        self.assertEqual(calls, ["GPU"])
        self.assertTrue(gpu_status()[0])

    def test_unsupported_gpu_falls_back_and_is_remembered(self):
        calls: list[str] = []
        build = fake_build(
            calls,
            NotImplementedError(
                "ValidatedGraphConfig Initialization failed.\n"
                "InferenceCalculatorLiteRt was built without GPU support. "
                "Request the CPU accelerator instead."
            ),
        )

        obj, used = _open_landmarker("gpu", "pose", build)
        self.assertEqual((used, obj.device), ("CPU", "CPU"))
        self.assertEqual(calls, ["GPU", "CPU"])
        self.assertFalse(gpu_status()[0])
        self.assertIn("without GPU support", gpu_status()[1])
        self.assertIn("falling back to CPU", self.err.getvalue())

        # The hand tracker must reuse the cached answer, not retry the GPU.
        obj, used = _open_landmarker("auto", "hand", build)
        self.assertEqual((used, obj.device), ("CPU", "CPU"))
        self.assertEqual(calls, ["GPU", "CPU", "CPU"])
        self.assertEqual(self.err.getvalue().count("falling back"), 1)

    def test_banner_names_the_effective_device(self):
        calls: list[str] = []
        build = fake_build(calls, NotImplementedError("built without GPU support"))
        pose, _ = _open_landmarker("auto", "pose", build)
        hand, _ = _open_landmarker("auto", "hand", build)
        banner = delegate_banner(pose, hand)
        self.assertIn("delegate CPU", banner)
        self.assertIn("without GPU support", banner)

    def test_failure_text_is_one_line(self):
        reason = describe_delegate_failure(NotImplementedError("a.\nb.\nc."))
        self.assertNotIn("\n", reason)
        self.assertTrue(reason.startswith("GPU init failed"))

    def test_delegate_enum_mapping(self):
        self.assertEqual(_delegate("gpu").name, "GPU")
        self.assertEqual(_delegate("cpu").name, "CPU")

    def test_config_validation_catches_typos(self):
        cfg = load_config(None)
        cfg["models"]["delegate"] = "cuda"
        problems = validate_config(cfg)
        self.assertTrue(any("delegate" in p for p in problems))
        cfg["models"]["delegate"] = "auto"
        self.assertFalse(any("delegate" in p for p in validate_config(cfg)))


if __name__ == "__main__":
    unittest.main()
