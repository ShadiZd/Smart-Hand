"""Atomic writer for the single live state file.

The hub bridge only ever reads *one* file (``arm_state.json`` by default).
Every update replaces it in one step, so a reader never sees a half-written
JSON document and no old state files accumulate on disk.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping


class StateWriter:
    """Write one JSON document, replacing the previous one atomically."""

    def __init__(
        self,
        path: str | Path,
        write_hz: float = 15.0,
        pretty: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval = 1.0 / max(1.0, float(write_hz))
        self.pretty = bool(pretty)
        self.writes = 0
        self._last_write = 0.0
        self._tmp = self.path.with_name(self.path.name + ".tmp")

    def write(self, payload: Mapping[str, Any], force: bool = False) -> bool:
        """Write ``payload`` if the throttle allows it. Returns True if written."""
        now = time.monotonic()
        if not force and (now - self._last_write) < self.min_interval:
            return False

        text = (
            json.dumps(payload, indent=2, default=_json_default)
            if self.pretty
            else json.dumps(payload, separators=(",", ":"), default=_json_default)
        )
        with open(self._tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.write("\n")
            fh.flush()

        # os.replace is atomic on Windows and POSIX for files on one volume.
        # On Windows another process (the bridge reader, OneDrive, antivirus)
        # can briefly hold the destination open, which makes the replace fail.
        # A few short retries make this invisible at 15-30 Hz.
        for attempt in range(12):
            try:
                os.replace(self._tmp, self.path)
                break
            except PermissionError:
                if attempt == 11:
                    # Keep the temp file for the next attempt; the bridge will
                    # hold position because the state goes stale.
                    return False
                time.sleep(0.002 * (attempt + 1))

        self._last_write = now
        self.writes += 1
        return True

    def clear(self) -> None:
        """Remove the state file (e.g. when the tracker stops)."""
        for p in (self.path, self._tmp):
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def _json_default(value: Any) -> Any:
    # numpy scalars / arrays sneak in through landmark math
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
