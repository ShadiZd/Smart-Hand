"""Thin wrappers around the MediaPipe Tasks pose + hand landmarkers.

Only the *tasks* API is used (``mediapipe.tasks.python.vision``), because that
is what the current ``mediapipe`` wheels ship on all Python versions.

The rest of the project works with plain numpy arrays:

* ``PoseFrame.xy``  -- (33, 2) normalized image coordinates (0..1)
* ``PoseFrame.z``   -- (33,)   relative depth
* ``PoseFrame.vis`` -- (33,)   landmark visibility 0..1
* ``HandFrame.xy``  -- (21, 2) normalized image coordinates
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------------------------
# Pose landmark indices (MediaPipe BlazePose, 33 points)
# ---------------------------------------------------------------------------
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_HIP, R_HIP = 23, 24

# ---------------------------------------------------------------------------
# Hand landmark indices (MediaPipe Hands, 21 points)
# ---------------------------------------------------------------------------
H_WRIST = 0
H_THUMB_TIP = 4
H_INDEX_TIP = 8
H_MIDDLE_TIP = 12
H_MIDDLE_MCP = 9
H_PINKY_MCP = 17


@dataclass
class PoseFrame:
    xy: np.ndarray
    z: np.ndarray
    vis: np.ndarray

    def __len__(self) -> int:
        return int(self.xy.shape[0])


@dataclass
class HandFrame:
    xy: np.ndarray
    z: np.ndarray
    score: float
    handedness: str

    def __len__(self) -> int:
        return int(self.xy.shape[0])


def _to_arrays(landmarks: Sequence[object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = np.array([[float(lm.x), float(lm.y)] for lm in landmarks], dtype=np.float32)
    z = np.array([float(getattr(lm, "z", 0.0) or 0.0) for lm in landmarks], dtype=np.float32)
    vis = np.array(
        [float(getattr(lm, "visibility", 0.0) or 0.0) for lm in landmarks],
        dtype=np.float32,
    )
    return xy, z, vis


class PoseTracker:
    """One-person pose landmarker running in VIDEO mode."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence: float = 0.5,
        delegate: str = "auto",
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Pose model not found: {model_path}\n"
                "Run: python download_models.py"
            )

        def build(device: str) -> object:
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=_delegate(device),
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=float(confidence),
                min_pose_presence_confidence=float(confidence),
                min_tracking_confidence=float(confidence),
            )
            return vision.PoseLandmarker.create_from_options(options)

        self._landmarker, self.delegate = _open_landmarker(delegate, "pose", build)
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> PoseFrame | None:
        timestamp_ms = self._monotonic_ts(timestamp_ms)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        try:
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        except RuntimeError:
            # Very rare: MediaPipe can reject a frame (e.g. after a mode change).
            return None
        if not result.pose_landmarks:
            return None
        xy, z, vis = _to_arrays(result.pose_landmarks[0])
        return PoseFrame(xy=xy, z=z, vis=vis)

    def _monotonic_ts(self, ts: int) -> int:
        ts = int(ts)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class HandTracker:
    """One-or-two hand landmarker running in VIDEO mode."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        confidence: float = 0.4,
        delegate: str = "auto",
        num_hands: int = 2,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand model not found: {model_path}\n"
                "Run: python download_models.py"
            )

        def build(device: str) -> object:
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=_delegate(device),
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=int(num_hands),
                min_hand_detection_confidence=float(confidence),
                min_hand_presence_confidence=float(confidence),
                min_tracking_confidence=float(confidence),
            )
            return vision.HandLandmarker.create_from_options(options)

        self._landmarker, self.delegate = _open_landmarker(delegate, "hand", build)
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[HandFrame]:
        timestamp_ms = self._monotonic_ts(timestamp_ms)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        try:
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        except RuntimeError:
            return []
        hands: list[HandFrame] = []
        for i, landmarks in enumerate(result.hand_landmarks or []):
            xy, z, _ = _to_arrays(landmarks)
            score, label = 0.0, ""
            try:
                category = result.handedness[i][0]
                score = float(category.score)
                label = str(category.category_name)
            except (IndexError, AttributeError):
                pass
            hands.append(HandFrame(xy=xy, z=z, score=score, handedness=label))
        return hands

    def _monotonic_ts(self, ts: int) -> int:
        ts = int(ts)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


DELEGATE_MODES = ("auto", "gpu", "cpu")

# GPU support is a property of the MediaPipe build, not of the project, so
# probe it once per process and remember the answer.
_gpu_state: bool | None = None
_gpu_reason = ""
_announced: set[str] = set()


def normalise_delegate(name: str) -> str:
    mode = str(name or "auto").strip().lower()
    if mode not in DELEGATE_MODES:
        raise ValueError(
            f"models.delegate must be one of {', '.join(DELEGATE_MODES)} "
            f"(got {name!r})"
        )
    return mode


def describe_delegate_failure(exc: BaseException) -> str:
    """One readable line for why the GPU delegate could not be created."""
    text = " ".join(str(exc).split())
    if "without GPU support" in text or "GPU processing is disabled" in text:
        return "this MediaPipe build was compiled without GPU support"
    first = text.split(".")[0].strip()
    detail = first or type(exc).__name__
    return f"GPU init failed ({detail})"


def gpu_status() -> tuple[bool | None, str]:
    """``(True, "")`` works, ``(False, reason)`` failed, ``(None, "")`` untried."""
    return _gpu_state, _gpu_reason


def reset_delegate_cache() -> None:
    """Forget the GPU probe (tests, or after switching graphics drivers)."""
    global _gpu_state, _gpu_reason
    _gpu_state, _gpu_reason = None, ""
    _announced.clear()


def _delegate(name: str) -> mp_python.BaseOptions.Delegate:
    return (
        mp_python.BaseOptions.Delegate.GPU
        if str(name).upper() == "GPU"
        else mp_python.BaseOptions.Delegate.CPU
    )


def _open_landmarker(
    requested: str,
    label: str,
    build: Callable[[str], object],
) -> tuple[object, str]:
    """Create a landmarker on GPU when possible, otherwise on CPU.

    ``build`` receives ``"GPU"`` or ``"CPU"`` and returns the landmarker.
    A GPU failure is never fatal: MediaPipe wheels on Windows are routinely
    compiled without GPU support, and teleoperation must still start.
    """
    global _gpu_state, _gpu_reason
    mode = normalise_delegate(requested)

    if mode != "cpu" and _gpu_state is not False:
        try:
            landmarker = build("GPU")
        except Exception as exc:  # noqa: BLE001 - any init failure means "no GPU"
            _gpu_state = False
            _gpu_reason = describe_delegate_failure(exc)
            if _gpu_reason not in _announced:
                _announced.add(_gpu_reason)
                print(
                    f"smart_hand: MediaPipe {label}: {_gpu_reason}; "
                    "falling back to CPU",
                    file=sys.stderr,
                )
        else:
            _gpu_state = True
            if "gpu" not in _announced:
                _announced.add("gpu")
                print(f"smart_hand: MediaPipe delegate: GPU ({label})")
            return landmarker, "GPU"

    return build("CPU"), "CPU"


def delegate_banner(*trackers: object) -> str:
    """Short status line, e.g. ``delegate CPU (GPU unavailable: ...)``."""
    used = sorted({str(getattr(t, "delegate", "CPU")) for t in trackers if t is not None})
    text = "/".join(used) if used else "CPU"
    if "CPU" in used and _gpu_state is False:
        return f"delegate {text} ({_gpu_reason})"
    return f"delegate {text}"



# ---------------------------------------------------------------------------
# Small geometry helpers shared by the mapper
# ---------------------------------------------------------------------------
def dist(a: Iterable[float], b: Iterable[float], aspect: float = 1.0) -> float:
    """Distance between two normalized points, corrected for image aspect."""
    ax, ay = a
    bx, by = b
    dx = (float(ax) - float(bx)) * float(aspect)
    dy = float(ay) - float(by)
    return float(np.hypot(dx, dy))


def midpoint(a: Iterable[float], b: Iterable[float]) -> np.ndarray:
    return (np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)) * 0.5


def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle between two 2D/3D vectors in degrees (0..180)."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def landmark_age_ms(ts_ms: float) -> float:
    return max(0.0, time.monotonic() * 1000.0 - float(ts_ms))
