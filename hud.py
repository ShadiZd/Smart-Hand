"""OpenCV overlay: tracked arm skeleton, joint read-outs, calibration prompts."""

from __future__ import annotations

import cv2
import numpy as np

from arm_mapper import MappingResult, SIDES

GREEN = (80, 220, 120)
AMBER = (0, 190, 255)
RED = (70, 70, 255)
GRAY = (150, 150, 150)
DARK = (28, 28, 28)
WHITE = (240, 240, 240)

_POSE_LINKS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
]
_HAND_LINKS = [(15, 17), (15, 19), (15, 21), (17, 19), (19, 21)]


def draw(
    frame: np.ndarray,
    result: MappingResult,
    *,
    fps: float,
    requested_arm: str,
    paused: bool = False,
    grip_enabled: bool = True,
    calib: object | None = None,
    toast: str = "",
    show_help: bool = True,
    limits: dict | None = None,
) -> np.ndarray:
    h, w = frame.shape[:2]
    s = max(0.55, min(1.6, h / 720.0))

    _draw_skeleton(frame, result, s)
    _draw_panel(frame, result, fps, requested_arm, paused, grip_enabled, s, limits)

    if calib is not None and getattr(calib, "active", False):
        _draw_calibration(frame, calib, s)
    elif calib is not None and getattr(calib, "finished", False) and getattr(calib, "messages", None):
        _draw_messages(frame, calib.messages, s)

    if toast:
        _draw_toast(frame, toast, s)

    if show_help:
        _draw_help(frame, s)
    return frame


# ---------------------------------------------------------------------------
# skeleton
# ---------------------------------------------------------------------------
def _px(xy: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int]:
    h, w = shape[0], shape[1]
    return int(round(float(xy[0]) * w)), int(round(float(xy[1]) * h))


def _draw_skeleton(frame: np.ndarray, result: MappingResult, s: float) -> None:
    pose = result.raw
    if not pose.valid:
        return
    landmarks = result.pose_xy
    vis = result.pose_vis
    if landmarks is None:
        return

    def ok(i: int) -> bool:
        return vis is None or float(vis[i]) >= 0.35

    shape = frame.shape
    for a, b in _POSE_LINKS:
        if ok(a) and ok(b):
            cv2.line(frame, _px(landmarks[a], shape), _px(landmarks[b], shape), (90, 90, 90), int(2 * s))

    # tracked arm highlighted
    sh, el, wr = SIDES.get(pose.mp_side, (-1, -1, -1))
    track_color = AMBER if not result.tracked else GREEN
    for a, b in ((sh, el), (el, wr)):
        if a >= 0 and ok(a) and ok(b):
            cv2.line(frame, _px(landmarks[a], shape), _px(landmarks[b], shape), track_color, int(4 * s))
    for i in (sh, el, wr):
        if i >= 0 and ok(i):
            cv2.circle(frame, _px(landmarks[i], shape), int(7 * s), track_color, -1)
            cv2.circle(frame, _px(landmarks[i], shape), int(7 * s), DARK, int(1 * s))

    for a, b in _HAND_LINKS:
        if ok(a) and ok(b):
            cv2.line(frame, _px(landmarks[a], shape), _px(landmarks[b], shape), track_color, int(2 * s))


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------
def _text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def _panel_rect(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.62) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 70, 70), 1)


def _draw_panel(
    frame: np.ndarray,
    result: MappingResult,
    fps: float,
    requested_arm: str,
    paused: bool,
    grip_enabled: bool,
    s: float,
    limits: dict | None = None,
) -> None:
    limits = limits or {
        "base_deg": (-90.0, 90.0),
        "shoulder_deg": (-90.0, 90.0),
        "grip_pct": (0.0, 100.0),
    }
    j = result.joints
    pad = int(14 * s)
    x, y = pad, pad
    pw, ph = int(360 * s), int(196 * s)
    _panel_rect(frame, x, y, pw, ph)

    _text(frame, "SMART HAND", (x + pad, y + int(24 * s)), 0.62 * s, GREEN, 2)
    _text(frame, f"{fps:4.1f} FPS", (x + pw - int(100 * s), y + int(24 * s)), 0.5 * s, GRAY)

    status = "PAUSED" if paused else ("TRACKED" if result.tracked else "NO ARM")
    color = AMBER if paused else (GREEN if result.tracked else RED)
    _text(frame, status, (x + pad, y + int(50 * s)), 0.6 * s, color, 2)
    if not result.tracked and result.stale_ms:
        _text(
            frame,
            f"hold {result.stale_ms / 1000.0:4.1f}s",
            (x + pad + int(110 * s), y + int(50 * s)),
            0.45 * s,
            GRAY,
        )

    info = f"arm {requested_arm}  mode {result.mode}  conf {result.raw.confidence:0.2f}"
    _text(frame, info, (x + pad, y + int(72 * s)), 0.42 * s, GRAY)

    rows = [
        ("BASE °", j.base_deg, *limits["base_deg"], GREEN),
        ("UP/DN°", j.shoulder_deg, *limits["shoulder_deg"], AMBER),
        ("GRIP %", j.grip_pct, *limits["grip_pct"], GREEN if result.raw.grip_ok else GRAY),
    ]
    ry = y + int(92 * s)
    bar_x = x + int(170 * s)
    bar_w = pw - int(190 * s)
    bar_h = int(12 * s)
    for label, value, lo, hi, color in rows:
        _text(frame, label, (x + pad, ry + int(12 * s)), 0.46 * s, WHITE)
        value_txt = "--" if (label == "GRIP %" and not result.raw.grip_ok) else f"{value:+7.1f}"
        _text(frame, value_txt, (x + int(72 * s), ry + int(12 * s)), 0.46 * s, color)
        frac = (float(value) - lo) / (hi - lo)
        frac = max(0.0, min(1.0, frac))
        cv2.rectangle(frame, (bar_x, ry), (bar_x + bar_w, ry + bar_h), (55, 55, 55), -1)
        cv2.rectangle(
            frame, (bar_x, ry), (bar_x + int(bar_w * frac), ry + bar_h), color, -1
        )
        ry += int(30 * s)

    hint = "grip: show your hand" if (grip_enabled and not result.raw.grip_ok) else ""
    if hint:
        _text(frame, hint, (x + pad, y + ph - int(8 * s)), 0.38 * s, GRAY)


def _draw_help(frame: np.ndarray, s: float) -> None:
    h, w = frame.shape[:2]
    text = "c calibrate   m mode   a arm   p pause   r reset   t train   i invert base   o invert up/down   q quit"
    _text(frame, text, (int(14 * s), h - int(14 * s)), 0.4 * s, GRAY)


def _draw_toast(frame: np.ndarray, message: str, s: float) -> None:
    h, w = frame.shape[:2]
    tw = int(len(message) * 11 * s) + int(30 * s)
    x = max(8, (w - tw) // 2)
    y = int(70 * s)
    _panel_rect(frame, x, y, tw, int(40 * s), 0.75)
    _text(frame, message, (x + int(14 * s), y + int(27 * s)), 0.55 * s, WHITE, 2)


def _draw_calibration(frame: np.ndarray, calib: object, s: float) -> None:
    h, w = frame.shape[:2]
    bw, bh = int(620 * s), int(190 * s)
    x, y = (w - bw) // 2, int(h * 0.16)
    _panel_rect(frame, x, y, bw, bh, 0.82)

    title = getattr(calib, "title", "CALIBRATION")
    prompt = getattr(calib, "prompt", "")
    left = float(getattr(calib, "phase_left", 0.0))
    progress = float(getattr(calib, "progress", 0.0))
    samples = int(getattr(calib, "sample_count", 0))

    _text(frame, title, (x + int(20 * s), y + int(36 * s)), 0.7 * s, AMBER, 2)
    _text(frame, prompt, (x + int(20 * s), y + int(70 * s)), 0.52 * s, WHITE)
    _text(
        frame,
        f"{left:4.1f}s   samples {samples}",
        (x + int(20 * s), y + int(98 * s)),
        0.44 * s,
        GRAY,
    )
    bx, by = x + int(20 * s), y + int(118 * s)
    bwi, bhi = bw - int(40 * s), int(16 * s)
    cv2.rectangle(frame, (bx, by), (bx + bwi, by + bhi), (55, 55, 55), -1)
    cv2.rectangle(
        frame, (bx, by), (bx + int(bwi * max(0.0, min(1.0, progress))), by + bhi), AMBER, -1
    )
    _text(
        frame,
        "Move slowly. You will do: base sweep, up/down sweep, hand open/close.",
        (x + int(20 * s), y + bh - int(18 * s)),
        0.4 * s,
        GRAY,
    )


def _draw_messages(frame: np.ndarray, messages: list[str], s: float) -> None:
    h, w = frame.shape[:2]
    bw = int(620 * s)
    bh = int((34 + 20 * len(messages)) * s)
    x, y = (w - bw) // 2, int(h * 0.16)
    _panel_rect(frame, x, y, bw, bh, 0.82)
    for i, line in enumerate(messages):
        _text(frame, line, (x + int(16 * s), y + int((30 + 20 * i) * s)), 0.45 * s, WHITE)
