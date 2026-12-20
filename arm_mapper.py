"""Turn pose/hand landmarks into the three joint values of the LEGO arm.

Coordinate conventions
----------------------
MediaPipe returns normalized image coordinates (x right, y down, 0..1).
All horizontal distances are multiplied by ``width / height`` so that x and y
use the same unit (this is the ``aspect`` argument below).

Joint values
------------
* ``base_deg``     -- rotation of the arm base, negative = one side, positive = other
* ``shoulder_deg`` -- the up/down joint, -90 = straight down, +90 = straight up
* ``grip_pct``     -- hand openness, 0 = closed fist, 100 = open hand

Two mapping modes are available:

``hand``
    The wrist follows the hand: horizontal wrist offset from the shoulder drives
    the base, wrist elevation drives the up/down joint. Most intuitive.

``arm``
    The elbow drives the base instead (upper-arm swing), wrist still drives the
    up/down joint. Useful when you want to keep your forearm free.

Calibration rescales the raw values so that *your* comfortable range of motion
maps onto the configured joint limits.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from pose_tracker import (
    H_MIDDLE_MCP,
    H_THUMB_TIP,
    H_WRIST,
    L_ELBOW,
    L_SHOULDER,
    L_WRIST,
    R_ELBOW,
    R_SHOULDER,
    R_WRIST,
    HandFrame,
    PoseFrame,
    dist,
)

SIDES: dict[str, tuple[int, int, int]] = {
    "left": (L_SHOULDER, L_ELBOW, L_WRIST),
    "right": (R_SHOULDER, R_ELBOW, R_WRIST),
}

HAND_TIP_INDICES = (8, 12, 16, 20)  # index, middle, ring, pinky tips


@dataclass
class Joints:
    base_deg: float = 0.0
    shoulder_deg: float = 0.0
    grip_pct: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "base_deg": round(float(self.base_deg), 2),
            "shoulder_deg": round(float(self.shoulder_deg), 2),
            "grip_pct": round(float(self.grip_pct), 2),
        }


@dataclass
class RawResult:
    joints: Joints
    mp_side: str
    side: str
    confidence: float
    grip_ok: bool
    valid: bool
    reason: str


@dataclass
class MappingResult:
    joints: Joints
    raw: RawResult
    tracked: bool
    stale_ms: int
    mode: str
    fps: float = 0.0
    pose_xy: np.ndarray | None = None
    pose_vis: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
class OneEuroFilter:
    """One-euro filter (Casiez et al.) -- smooth when slow, responsive when fast."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x: float | None = None
        self._dx = 0.0

    def reset(self, value: float | None = None) -> None:
        self._x = value
        self._dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, value: float, dt: float) -> float:
        if self._x is None:
            self._x = float(value)
            return self._x
        dt = max(float(dt), 1e-3)
        dx = (float(value) - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * float(value) + (1.0 - a) * self._x
        return self._x


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
DEFAULT_CALIBRATION: dict[str, Any] = {
    "v": 1,
    "created": None,
    "grip": {"closed": 0.55, "open": 1.45},
    "modes": {
        "hand": {"base_in": [-60.0, 60.0], "elbow_in": [-20.0, 70.0]},
        "arm": {"base_in": [-45.0, 45.0], "elbow_in": [-20.0, 70.0]},
    },
    "invert": {"base": False, "shoulder": False},
}


class Calibration:
    """Two-point linear calibration per mode, stored as JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = _load_calibration(self.path)

    def reload(self) -> None:
        self.data = _load_calibration(self.path)

    def save(self) -> None:
        self.data["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2)
            fh.write("\n")
        tmp.replace(self.path)

    def profile(self, mode: str) -> dict[str, list[float]]:
        default = DEFAULT_CALIBRATION["modes"].get(mode, DEFAULT_CALIBRATION["modes"]["hand"])
        return self.data["modes"].setdefault(mode, dict(default))

    def set_range(self, mode: str, axis: str, lo: float, hi: float) -> None:
        if hi < lo:
            lo, hi = hi, lo
        self.profile(mode)[axis] = [float(lo), float(hi)]

    def set_grip_range(self, closed: float, open_: float) -> None:
        if open_ < closed:
            closed, open_ = open_, closed
        self.data["grip"] = {"closed": float(closed), "open": float(open_)}

    def invert(self, axis: str) -> bool:
        return bool(self.data["invert"].get(axis, False))

    def toggle_invert(self, axis: str) -> bool:
        self.data["invert"][axis] = not self.invert(axis)
        self.save()
        return self.invert(axis)

    def invert_joint(
        self, key: str, value: float, limits: dict[str, Iterable[float]]
    ) -> float:
        """Mirror a joint value if its direction is inverted (self-inverse)."""
        axis = {"base_deg": "base", "shoulder_deg": "shoulder"}.get(key)
        if axis is None or not self.invert(axis):
            return float(value)
        lo, hi = (float(v) for v in limits[key])
        return lo + hi - float(value)

    def map_joints(
        self,
        mode: str,
        raw: Joints,
        limits: dict[str, Iterable[float]],
        apply_invert: bool = True,
    ) -> Joints:
        prof = self.profile(mode)
        b_lo, b_hi = limits["base_deg"]
        s_lo, s_hi = limits["shoulder_deg"]
        g_lo, g_hi = limits["grip_pct"]
        base = map_range(raw.base_deg, *prof["base_in"], b_lo, b_hi)
        shoulder = map_range(raw.shoulder_deg, *prof["elbow_in"], s_lo, s_hi)
        if apply_invert:
            base = self.invert_joint("base_deg", base, limits)
            shoulder = self.invert_joint("shoulder_deg", shoulder, limits)
        grip = map_range(
            raw.grip_pct,
            self.data["grip"]["closed"],
            self.data["grip"]["open"],
            g_lo,
            g_hi,
        )
        return Joints(base_deg=base, shoulder_deg=shoulder, grip_pct=grip)


def _load_calibration(path: Path) -> dict[str, Any]:
    base = json.loads(json.dumps(DEFAULT_CALIBRATION))
    if not path.exists():
        return base
    try:
        with open(path, "r", encoding="utf-8") as fh:
            user = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return base
    base.update({k: v for k, v in user.items() if k != "modes" and k != "grip" and k != "invert"})
    for mode in ("hand", "arm"):
        prof = dict(base["modes"][mode])
        prof.update((user.get("modes") or {}).get(mode) or {})
        base["modes"][mode] = prof
    base["grip"] = {**base["grip"], **(user.get("grip") or {})}
    base["invert"] = {**base["invert"], **(user.get("invert") or {})}
    return base


def map_range(value: float, in_lo: float, in_hi: float, out_lo: float, out_hi: float) -> float:
    if in_hi <= in_lo:
        return float(out_lo)
    frac = (float(value) - in_lo) / (in_hi - in_lo)
    frac = min(1.0, max(0.0, frac))
    return float(out_lo) + frac * (float(out_hi) - float(out_lo))


# ---------------------------------------------------------------------------
# Mapper
# ---------------------------------------------------------------------------
class ArmMapper:
    def __init__(
        self,
        cfg: dict[str, Any],
        calibration: Calibration,
        model: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.cal = calibration
        self.model = model
        self.mode = str(cfg["mapping"]["mode"]).lower()
        self.requested_arm = str(cfg["tracking"]["arm"]).lower()
        self.min_vis = float(cfg["tracking"]["min_visibility"])
        self.mirror = bool(cfg["camera"]["mirror"])
        self.use_grip = bool(cfg["tracking"]["grip"])

        sm = cfg["mapping"]["smoothing"]
        self._f_base = OneEuroFilter(sm["min_cutoff"], sm["beta"], sm["d_cutoff"])
        self._f_shoulder = OneEuroFilter(sm["min_cutoff"], sm["beta"], sm["d_cutoff"])
        self._f_grip = OneEuroFilter(sm["min_cutoff"] * 0.8, sm["beta"], sm["d_cutoff"])
        self._deadband = float(cfg["mapping"]["deadband_deg"])
        self._max_rate = float(cfg["mapping"]["max_rate_deg_s"])
        self._limits = cfg["mapping"]["limits"]

        self._mp_side: str | None = None
        self._last_out = Joints()
        self._last_update: float | None = None
        self._last_seen: float | None = None
        self._grip_hold: float | None = None

    # -- runtime switches ---------------------------------------------------
    def toggle_mode(self) -> str:
        self.mode = "arm" if self.mode == "hand" else "hand"
        self.reset()
        return self.mode

    def cycle_arm(self) -> str:
        order = ("auto", "left", "right")
        self.requested_arm = order[(order.index(self.requested_arm) + 1) % len(order)]
        self._mp_side = None
        return self.requested_arm

    def reset(self) -> None:
        self._f_base.reset()
        self._f_shoulder.reset()
        self._f_grip.reset()
        self._last_update = None
        self._last_seen = None

    def set_model(self, model: Any | None) -> None:
        """Swap the learned mapping (``None`` = use the 2-point calibration)."""
        self.model = model
        self.reset()

    def map_raw(self, raw: Joints, grip_ok: bool = True) -> Joints:
        """Calibration/polynomial mapping, before smoothing and rate limits."""
        out = self.cal.map_joints(self.mode, raw, self._limits)
        if self.model is not None:
            # The model is trained in un-inverted space; direction is applied
            # afterwards so the invert keys keep working with a learned model.
            for key, value in (("base_deg", raw.base_deg), ("shoulder_deg", raw.shoulder_deg)):
                pred = self.model.predict(key, value)
                if pred is not None:
                    setattr(out, key, self.cal.invert_joint(key, pred, self._limits))
            if grip_ok:
                pred = self.model.predict("grip_pct", raw.grip_pct)
                if pred is not None:
                    out.grip_pct = float(pred)
        return out

    # -- raw landmark math --------------------------------------------------
    def raw(
        self,
        pose: PoseFrame | None,
        hands: list[HandFrame] | None,
        frame_shape: tuple[int, ...],
        *,
        mode: str | None = None,
        requested_arm: str | None = None,
    ) -> RawResult:
        mode = mode or self.mode
        requested = (requested_arm or self.requested_arm).lower()
        invalid = RawResult(
            joints=Joints(),
            mp_side=self._mp_side or "right",
            side=self._user_side(self._mp_side or "right"),
            confidence=0.0,
            grip_ok=False,
            valid=False,
            reason="no pose",
        )
        if pose is None:
            return invalid

        height, width = frame_shape[0], frame_shape[1]
        aspect = float(width) / float(max(height, 1))

        requested_mp = self._user_side(requested) if requested in SIDES else requested
        mp_side = self._pick_side(pose, requested_mp)
        if mp_side is None:
            return replace(invalid, reason="arm not visible")

        sh_i, el_i, wr_i = SIDES[mp_side]
        sh, el, wr = pose.xy[sh_i], pose.xy[el_i], pose.xy[wr_i]
        vis = float(np.mean(pose.vis[[sh_i, el_i, wr_i]]))
        if vis < self.min_vis:
            return replace(invalid, mp_side=mp_side, side=self._user_side(mp_side),
                           confidence=vis, reason="low visibility")
        if not all(-0.05 <= p[0] <= 1.05 and -0.05 <= p[1] <= 1.05 for p in (sh, el, wr)):
            return replace(invalid, mp_side=mp_side, side=self._user_side(mp_side),
                           confidence=vis, reason="arm outside frame")

        shoulder_w = abs(float(pose.xy[R_SHOULDER][0]) - float(pose.xy[L_SHOULDER][0]))
        shoulder_w = max(shoulder_w, 0.12)
        gain = float(self.cfg["mapping"]["base_gain"])

        if mode == "arm":
            base_raw = (float(el[0]) - float(sh[0])) / shoulder_w * gain * 1.7
        else:
            base_raw = (float(wr[0]) - float(sh[0])) / shoulder_w * gain

        dx = (float(wr[0]) - float(sh[0])) * aspect
        dy = float(wr[1]) - float(sh[1])
        shoulder_raw = math.degrees(math.atan2(-dy, abs(dx) + 1e-6))

        grip_raw, grip_ok = (None, False)
        if self.use_grip and hands:
            grip_raw, grip_ok = _grip_ratio(hands, wr, aspect)

        joints = Joints(
            base_deg=base_raw,
            shoulder_deg=shoulder_raw,
            grip_pct=grip_raw if grip_raw is not None else 0.0,
        )
        return RawResult(
            joints=joints,
            mp_side=mp_side,
            side=self._user_side(mp_side),
            confidence=vis,
            grip_ok=grip_ok,
            valid=True,
            reason="ok",
        )

    def update(
        self,
        pose: PoseFrame | None,
        hands: list[HandFrame] | None,
        frame_shape: tuple[int, ...],
        now: float | None = None,
        fps: float = 0.0,
    ) -> MappingResult:
        now = time.monotonic() if now is None else float(now)
        raw = self.raw(pose, hands, frame_shape)
        if not raw.valid:
            stale = 0 if self._last_seen is None else int((now - self._last_seen) * 1000)
            return MappingResult(
                joints=self._last_out,
                raw=raw,
                tracked=False,
                stale_ms=max(0, stale),
                mode=self.mode,
                fps=fps,
                pose_xy=pose.xy if pose is not None else None,
                pose_vis=pose.vis if pose is not None else None,
            )

        self._last_seen = now
        mapped = self.map_raw(raw.joints, grip_ok=raw.grip_ok)
        if not raw.grip_ok:
            # Keep the last grip instead of jumping to the "no hand" value.
            mapped.grip_pct = self._last_out.grip_pct

        dt = 0.0 if self._last_update is None else max(1e-3, now - self._last_update)
        self._last_update = now
        if dt == 0.0:
            # First frame after reset: seed the filters, no jump-in animation.
            self._f_base.reset(mapped.base_deg)
            self._f_shoulder.reset(mapped.shoulder_deg)
            if raw.grip_ok:
                self._f_grip.reset(mapped.grip_pct)
            self._last_out = Joints(
                base_deg=_clamp(mapped.base_deg, *self._limits["base_deg"]),
                shoulder_deg=_clamp(mapped.shoulder_deg, *self._limits["shoulder_deg"]),
                grip_pct=_clamp(mapped.grip_pct, *self._limits["grip_pct"]),
            )
        else:
            base = self._f_base.filter(mapped.base_deg, dt)
            shoulder = self._f_shoulder.filter(mapped.shoulder_deg, dt)
            if raw.grip_ok:
                self._grip_hold = self._f_grip.filter(mapped.grip_pct, dt)
            grip = self._grip_hold if self._grip_hold is not None else self._last_out.grip_pct

            base = _rate_limit(self._last_out.base_deg, base, self._max_rate * dt)
            shoulder = _rate_limit(self._last_out.shoulder_deg, shoulder, self._max_rate * dt)
            base = _deadband(self._last_out.base_deg, base, self._deadband)
            shoulder = _deadband(self._last_out.shoulder_deg, shoulder, self._deadband)
            grip = _deadband(self._last_out.grip_pct, grip, 0.3)

            self._last_out = Joints(
                base_deg=_clamp(base, *self._limits["base_deg"]),
                shoulder_deg=_clamp(shoulder, *self._limits["shoulder_deg"]),
                grip_pct=_clamp(grip, *self._limits["grip_pct"]),
            )

        return MappingResult(
            joints=self._last_out,
            raw=raw,
            tracked=True,
            stale_ms=0,
            mode=self.mode,
            fps=fps,
            pose_xy=pose.xy if pose is not None else None,
            pose_vis=pose.vis if pose is not None else None,
        )

    # -- helpers ------------------------------------------------------------
    def _pick_side(self, pose: PoseFrame, requested: str) -> str | None:
        candidates: dict[str, float] = {}
        for side, (sh, el, wr) in SIDES.items():
            vis = float(np.mean(pose.vis[[sh, el, wr]]))
            inside = all(
                -0.05 <= pose.xy[i][0] <= 1.05 and -0.05 <= pose.xy[i][1] <= 1.05
                for i in (sh, el, wr)
            )
            candidates[side] = vis if inside else 0.0

        if requested in SIDES:
            return requested

        best = max(candidates, key=candidates.get)
        if candidates[best] < self.min_vis:
            return None
        # Hysteresis: keep the current side while it is roughly as good.
        if self._mp_side and candidates.get(self._mp_side, 0.0) >= candidates[best] - 0.12:
            best = self._mp_side
        self._mp_side = best
        return best

    def _user_side(self, mp_side: str) -> str:
        if not self.mirror:
            return mp_side
        return "left" if mp_side == "right" else "right"

    def user_side_to_mp(self, user_side: str) -> str:
        return self._user_side(user_side)


def _grip_ratio(
    hands: list[HandFrame], wrist_xy: np.ndarray, aspect: float
) -> tuple[float | None, bool]:
    """Pick the hand at the tracked wrist and measure its openness."""
    best: HandFrame | None = None
    best_d = 1e9
    for hand in hands:
        if hand.score and hand.score < 0.25:
            continue
        d = dist(hand.xy[H_WRIST], wrist_xy, aspect)
        if d < best_d:
            best, best_d = hand, d
    if best is None or best_d > 0.32:
        return None, False

    palm = dist(best.xy[H_WRIST], best.xy[H_MIDDLE_MCP], aspect)
    if palm < 1e-4:
        return None, False
    thumb = best.xy[H_THUMB_TIP]
    spread = float(np.mean([dist(best.xy[i], thumb, aspect) for i in HAND_TIP_INDICES]))
    ratio = spread / palm
    if not math.isfinite(ratio):
        return None, False
    return float(ratio), True


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(min(float(hi), max(float(lo), float(value))))


def _rate_limit(previous: float, target: float, max_delta: float) -> float:
    if max_delta <= 0:
        return target
    delta = target - previous
    if abs(delta) <= max_delta:
        return target
    return previous + math.copysign(max_delta, delta)


def _deadband(previous: float, target: float, band: float) -> float:
    if band > 0 and abs(target - previous) < band:
        return previous
    return target
