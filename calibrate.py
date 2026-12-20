"""Interactive 3-step calibration ("follow the prompts") state machine.

The app feeds raw landmarks into :meth:`Calibrator.update` every frame.  The
calibrator gathers the raw base / shoulder / grip values while the user sweeps
through their range of motion, then writes a two-point mapping into
``calibration.json`` so the robot uses *your* comfortable range.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from arm_mapper import Calibration, RawResult

PREP = "prep"
BASE = "base"
SHOULDER = "shoulder"
GRIP = "grip"
DONE = "done"


@dataclass
class CalibStatus:
    active: bool
    finished: bool
    phase: str
    title: str
    prompt: str
    phase_left: float
    progress: float
    sample_count: int
    messages: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class _Step:
    phase: str
    duration: float
    title: str
    prompt: str


class Calibrator:
    def __init__(self, prep_s: float = 2.0, sweep_s: float = 4.0) -> None:
        self._steps = [
            _Step(PREP, prep_s, "GET READY", "Stand so the camera sees your whole arm"),
            _Step(BASE, sweep_s, "BASE", "Sweep your hand slowly LEFT -> RIGHT -> LEFT"),
            _Step(PREP, max(1.0, prep_s * 0.7), "GET READY", "Bring your hand back to the middle"),
            _Step(SHOULDER, sweep_s, "UP / DOWN", "Move your hand slowly DOWN -> UP -> DOWN"),
            _Step(PREP, max(1.0, prep_s * 0.7), "GET READY", "Relax your hand"),
            _Step(GRIP, sweep_s, "GRIP", "Open and close your hand slowly"),
        ]
        self.active = False
        self.finished = False
        self._index = 0
        self._phase_start = 0.0
        self._samples: dict[str, list[float]] = {BASE: [], SHOULDER: [], GRIP: []}
        self._messages: list[str] = []
        self._error: str | None = None

    # -- lifecycle ----------------------------------------------------------
    def start(self, now: float) -> None:
        self.active = True
        self.finished = False
        self._index = 0
        self._phase_start = now
        self._samples = {BASE: [], SHOULDER: [], GRIP: []}
        self._messages = []
        self._error = None

    def cancel(self) -> None:
        self.active = False
        self.finished = False
        self._messages = ["Calibration cancelled"]

    # -- per-frame ----------------------------------------------------------
    def update(self, now: float, raw: RawResult) -> CalibStatus:
        if not self.active:
            return self._status(now, 0.0)

        step = self._steps[self._index]
        elapsed = now - self._phase_start

        # Collect while the current sweep is running.
        if raw.valid:
            if step.phase == BASE:
                self._samples[BASE].append(raw.joints.base_deg)
            elif step.phase == SHOULDER:
                self._samples[SHOULDER].append(raw.joints.shoulder_deg)
            elif step.phase == GRIP and raw.grip_ok:
                self._samples[GRIP].append(raw.joints.grip_pct)

        if elapsed >= step.duration:
            self._index += 1
            self._phase_start = now
            if self._index >= len(self._steps):
                self.active = False
                self.finished = True
                self._messages = ["Calibration captured"]
                return self._status(now, 1.0)
            step = self._steps[self._index]
            elapsed = 0.0

        return self._status(now, elapsed / max(step.duration, 1e-6), step)

    # -- results ------------------------------------------------------------
    def apply(self, calibration: Calibration, mode: str) -> tuple[bool, list[str]]:
        """Write captured ranges into ``calibration``; returns (ok, messages)."""
        msgs: list[str] = []
        ok = True

        base_range = _robust_range(self._samples[BASE], min_span=10.0)
        elbow_range = _robust_range(self._samples[SHOULDER], min_span=10.0)
        grip_range = _robust_range(self._samples[GRIP], min_span=0.15)

        if base_range:
            calibration.set_range(mode, "base_in", *base_range)
            msgs.append(f"base range: {base_range[0]:.1f} .. {base_range[1]:.1f}")
        else:
            ok = False
            msgs.append("base: not enough movement captured - keeping old mapping")

        if elbow_range:
            calibration.set_range(mode, "elbow_in", *elbow_range)
            msgs.append(f"up/down range: {elbow_range[0]:.1f} .. {elbow_range[1]:.1f}")
        else:
            ok = False
            msgs.append("up/down: not enough movement captured - keeping old mapping")

        if grip_range:
            calibration.set_grip_range(*grip_range)
            msgs.append(f"grip range: {grip_range[0]:.2f} .. {grip_range[1]:.2f}")
        else:
            msgs.append("grip: not enough movement captured - keeping old mapping")

        if ok:
            calibration.save()
            msgs.append(f"Saved to {calibration.path}")
        else:
            self._error = "Calibration incomplete"
        self._messages = msgs
        return ok, msgs

    def sample_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._samples.items()}

    def samples(self) -> dict[str, list[float]]:
        """Copy of the raw values gathered during the sweeps (for training)."""
        return {k: list(v) for k, v in self._samples.items()}

    # -- internals ----------------------------------------------------------
    def _status(
        self, now: float, phase_progress: float, step: _Step | None = None
    ) -> CalibStatus:
        if step is None:
            step = self._steps[min(self._index, len(self._steps) - 1)]
        total = len(self._steps)
        overall = (self._index + min(1.0, max(0.0, phase_progress))) / total
        if self.finished:
            overall = 1.0
        return CalibStatus(
            active=self.active,
            finished=self.finished,
            phase=step.phase,
            title=step.title,
            prompt=step.prompt,
            phase_left=max(0.0, step.duration - (now - self._phase_start)) if self.active else 0.0,
            progress=overall,
            sample_count=sum(len(v) for v in self._samples.values()),
            messages=list(self._messages),
            error=self._error,
        )


def _robust_range(values: list[float], min_span: float) -> tuple[float, float] | None:
    if len(values) < 10:
        return None
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = np.percentile(arr, [5, 95])
    if not (np.isfinite(lo) and np.isfinite(hi)) or (hi - lo) < min_span:
        return None
    pad = float(hi - lo) * 0.05
    return float(lo - pad), float(hi + pad)
