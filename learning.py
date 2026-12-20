"""Learn the raw-pose -> joint mapping from demonstrated samples.

The 2-point calibration is a good default, but it can only draw a straight
line.  This module fits a small polynomial per joint to every sample you teach,
so the mapping gets better the more you train:

    raw feature (from the camera)  ->  joint value (deg / %)

Training is plain least squares with a tiny ridge term (the "error cost" is the
squared error), so adding data pulls the curve towards the demonstrated points.

Files
-----
``training_data.json``
    Every taught sample, grouped per joint.  Repeated teaching of the same
    target averages the raw values, which reduces camera noise.
``arm_model.json``
    The fitted polynomial coefficients + RMSE per joint.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

JOINT_KEYS = ("base_deg", "shoulder_deg", "grip_pct")
DEFAULT_DEGREE = {"base_deg": 3, "shoulder_deg": 3, "grip_pct": 2}
MIN_SAMPLES = 6


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class Dataset:
    """Accumulating list of (raw feature -> target joint value) samples."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.samples: dict[str, list[dict[str, Any]]] = {k: [] for k in JOINT_KEYS}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return
        for key in JOINT_KEYS:
            for item in (data.get("samples") or {}).get(key, []):
                try:
                    raw = float(item["raw"])
                    target = float(item["target"])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(raw) and math.isfinite(target):
                    self.samples[key].append(
                        {
                            "raw": raw,
                            "target": target,
                            "t": str(item.get("t", "")),
                            "n": max(1, int(item.get("n", 1))),
                        }
                    )

    def save(self) -> None:
        payload = {
            "schema": "smart_hand/train/1",
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "samples": self.samples,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        tmp.replace(self.path)

    def add(self, key: str, raw: float, target: float, tol: float = 1.0) -> str:
        """Add a sample; returns ``added`` or ``updated`` (same target taught again).

        ``tol`` is the target distance (in joint units) under which two samples
        are considered the same demonstration.  Re-teaching the same target
        averages the raw values, so repeated training denoises the camera.
        """
        raw, target = float(raw), float(target)
        if not (math.isfinite(raw) and math.isfinite(target)):
            raise ValueError("sample values must be finite")
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        bucket = self.samples.setdefault(key, [])

        for item in bucket:
            if abs(item["target"] - target) <= max(0.0, float(tol)):
                n = int(item.get("n", 1))
                item["raw"] = (item["raw"] * n + raw) / (n + 1)
                item["target"] = (item["target"] * n + target) / (n + 1)
                item["n"] = n + 1
                item["t"] = now
                return "updated"

        bucket.append({"raw": raw, "target": target, "t": now, "n": 1})
        bucket.sort(key=lambda s: s["target"])
        return "added"

    def add_sweep(
        self,
        key: str,
        values: Iterable[float],
        target_fn: Callable[[float], float],
        count: int = 24,
        tol: float = 4.0,
        max_samples: int = 0,
    ) -> int:
        """Teach a whole calibration sweep in one call.

        ``values`` are raw camera readings gathered while the user swept through
        their range.  We keep ``count`` evenly spaced readings across that sweep
        and pair each one with the joint value the *saved calibration* says it
        should produce.  Running calibration again therefore adds denoised
        samples instead of throwing the old ones away.
        """
        raw_values = [float(v) for v in values if math.isfinite(float(v))]
        picked = evenly_spaced(raw_values, count)
        added = 0
        for raw in picked:
            target = float(target_fn(raw))
            if not math.isfinite(target):
                continue
            self.add(key, raw, target, tol=tol)
            added += 1
        if max_samples > 0:
            self.prune(key, max_samples)
        return added

    def prune(self, key: str, max_samples: int) -> int:
        """Merge the closest pair of targets until ``max_samples`` remain."""
        bucket = self.samples.setdefault(key, [])
        removed = 0
        while len(bucket) > max(2, int(max_samples)):
            bucket.sort(key=lambda s: s["target"])
            best_i, best_gap = 0, math.inf
            for i in range(len(bucket) - 1):
                gap = float(bucket[i + 1]["target"]) - float(bucket[i]["target"])
                if gap < best_gap:
                    best_i, best_gap = i, gap
            a, b = bucket[best_i], bucket[best_i + 1]
            na, nb = int(a.get("n", 1)), int(b.get("n", 1))
            total = na + nb
            a["raw"] = (a["raw"] * na + b["raw"] * nb) / total
            a["target"] = (a["target"] * na + b["target"] * nb) / total
            a["n"] = total
            a["t"] = max(str(a.get("t", "")), str(b.get("t", "")))
            del bucket[best_i + 1]
            removed += 1
        return removed

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.samples.items()}

    def total(self) -> int:
        return sum(len(v) for v in self.samples.values())


def evenly_spaced(values: Iterable[float], count: int) -> list[float]:
    """Return at most ``count`` values spread evenly across the sorted input."""
    arr = np.asarray(sorted(float(v) for v in values if math.isfinite(float(v))))
    count = max(1, int(count))
    if arr.size == 0:
        return []
    if arr.size <= count:
        return [float(v) for v in arr]
    idx = np.linspace(0, arr.size - 1, count).astype(int)
    return [float(arr[i]) for i in idx]


# ---------------------------------------------------------------------------
# One polynomial fit
# ---------------------------------------------------------------------------
@dataclass
class JointFit:
    mean: float
    scale: float
    z_min: float
    z_max: float
    coef: list[float]
    rmse: float
    n: int
    targets: int

    def predict(self, raw: float) -> float:
        z = (float(raw) - self.mean) / self.scale
        # Don't extrapolate far beyond the demonstrated range.
        pad = 0.25 * max(1e-6, self.z_max - self.z_min)
        z = min(self.z_max + pad, max(self.z_min - pad, z))
        out = 0.0
        for power, c in enumerate(self.coef):
            out += c * (z ** power)
        return float(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "scale": self.scale,
            "z_min": self.z_min,
            "z_max": self.z_max,
            "coef": self.coef,
            "rmse": self.rmse,
            "n": self.n,
            "targets": self.targets,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JointFit":
        return cls(
            mean=float(data["mean"]),
            scale=float(data["scale"]),
            z_min=float(data["z_min"]),
            z_max=float(data["z_max"]),
            coef=[float(c) for c in data["coef"]],
            rmse=float(data.get("rmse", 0.0)),
            n=int(data.get("n", 0)),
            targets=int(data.get("targets", 0)),
        )


def fit_joint(samples: Iterable[dict[str, Any]], degree: int, ridge: float) -> JointFit | None:
    rows = [s for s in samples if math.isfinite(float(s["raw"]))]
    n = len(rows)
    degree = max(1, int(degree))
    if n < max(4, degree + 2):
        return None
    x = np.asarray([float(s["raw"]) for s in rows], dtype=np.float64)
    y = np.asarray([float(s["target"]) for s in rows], dtype=np.float64)
    if float(np.ptp(x)) < 1e-6:
        return None
    if len({round(float(s["target"]), 1) for s in rows}) < 3:
        return None

    mean = float(x.mean())
    scale = float(max(x.std(), 1e-3))
    z = (x - mean) / scale
    X = np.vander(z, degree + 1, increasing=True)

    # Ridge on all coefficients except the intercept.
    penalty = np.eye(degree + 1) * max(0.0, float(ridge))
    penalty[0, 0] = 0.0
    A = np.vstack([X, np.sqrt(penalty)])
    b = np.concatenate([y, np.zeros(degree + 1)])
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)

    pred = X @ coef
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    return JointFit(
        mean=mean,
        scale=scale,
        z_min=float(z.min()),
        z_max=float(z.max()),
        coef=[float(c) for c in coef],
        rmse=rmse,
        n=n,
        targets=len({round(float(v), 1) for v in y}),
    )


# ---------------------------------------------------------------------------
# Whole-arm model
# ---------------------------------------------------------------------------
class ArmModel:
    """Fitted models for all three joints (some may be missing)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.fits: dict[str, JointFit] = {}
        self.degree: dict[str, int] = dict(DEFAULT_DEGREE)
        self.ridge = 1e-4
        self.created: str | None = None
        if self.path:
            self.load()

    # -- training -----------------------------------------------------------
    def fit(
        self,
        dataset: Dataset,
        ridge: float = 1e-4,
        degree: dict[str, int] | None = None,
        min_samples: int = MIN_SAMPLES,
    ) -> dict[str, Any]:
        self.ridge = float(ridge)
        if degree:
            self.degree = {**self.degree, **{k: int(v) for k, v in degree.items()}}
        report: dict[str, Any] = {}
        for key in JOINT_KEYS:
            samples = dataset.samples.get(key, [])
            if len(samples) < min_samples:
                self.fits.pop(key, None)
                report[key] = {"n": len(samples), "trained": False, "reason": "not enough samples"}
                continue
            fit = fit_joint(samples, self.degree[key], ridge)
            if fit is None:
                self.fits.pop(key, None)
                report[key] = {"n": len(samples), "trained": False, "reason": "not enough spread"}
                continue
            self.fits[key] = fit
            report[key] = {
                "n": fit.n,
                "trained": True,
                "rmse": round(fit.rmse, 3),
                "targets": fit.targets,
            }
        self.created = time.strftime("%Y-%m-%dT%H:%M:%S")
        return report

    # -- inference ----------------------------------------------------------
    def has(self, key: str) -> bool:
        return key in self.fits

    def predict(self, key: str, raw: float) -> float | None:
        fit = self.fits.get(key)
        return None if fit is None else fit.predict(raw)

    def rmse(self) -> dict[str, float]:
        return {k: round(f.rmse, 2) for k, f in self.fits.items()}

    def active(self) -> bool:
        return bool(self.fits)

    def status(self) -> dict[str, Any]:
        """Compact summary for the state file / console."""
        return {
            "active": self.active(),
            "created": self.created,
            "rmse": self.rmse(),
        }

    def train_and_save(
        self,
        dataset: Dataset,
        ridge: float = 1e-4,
        degree: dict[str, int] | None = None,
        min_samples: int = MIN_SAMPLES,
    ) -> dict[str, Any]:
        report = self.fit(dataset, ridge=ridge, degree=degree, min_samples=min_samples)
        self.save()
        return report

    # -- persistence --------------------------------------------------------
    def save(self) -> None:
        if self.path is None:
            return
        payload = {
            "schema": "smart_hand/model/1",
            "created": self.created,
            "degree": self.degree,
            "ridge": self.ridge,
            "joints": {k: f.to_dict() for k, f in self.fits.items()},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        tmp.replace(self.path)

    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return False
        self.degree = {**self.degree, **{k: int(v) for k, v in (data.get("degree") or {}).items()}}
        self.ridge = float(data.get("ridge", 1e-4))
        self.created = data.get("created")
        for key, blob in (data.get("joints") or {}).items():
            if key not in JOINT_KEYS:
                continue
            try:
                self.fits[key] = JointFit.from_dict(blob)
            except (KeyError, TypeError, ValueError):
                continue
        return True
