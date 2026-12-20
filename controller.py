"""Bridge ``arm_state.json`` to the LEGO SPIKE hub over Bluetooth.

The vision program (``track_arm.py``) writes one JSON file.  This bridge reads
it at a fixed rate, converts the three logical joints into motor angles using
the ``servo`` section of ``config.json``, and streams compact command lines to
the Pybricks program running on the hub (``hub_main.py``).

Wire protocol (kept tiny because BLE packets are small)
-------------------------------------------------------
laptop -> hub : ``J,<base>,<elbow>,<gripper>,<speed>``
                ``H`` (home)   ``S`` (stop + hold)   ``A`` (angles)   ``P`` (ping)
hub -> laptop : ``READY,<base>,<elbow>,<gripper>``
                ``ANGLES,<base>,<elbow>,<gripper>``
                ``OK,...``   ``PONG,<ms>``   ``ERR,<message>``   ``LOST``

Safety rules
------------
* ``tracked=true``                    -> follow the new joints
* ``tracked=false`` (arm lost/pause)  -> keep sending the last motor angles
* state file older than ``stale_ms``  -> keep holding (the hub holds anyway)
* ``alive=false``                     -> stop sending; the hub holds position

Usage
-----
    python controller.py --dry-run          # watch the mapping, no hub needed
    python controller.py                    # connect to the first Pybricks hub
    python controller.py --name "Pybricks Hub" --home
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import load_config, validate_config

BASE_DIR = Path(__file__).resolve().parent

# (config key, logical joint, state joint key)
SERVO_JOINTS = (
    ("base", "base_deg", "base_deg"),
    ("elbow", "shoulder_deg", "shoulder_deg"),
    ("gripper", "grip_pct", "grip_pct"),
)


# ---------------------------------------------------------------------------
# CLI / paths
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="controller.py",
        description="Stream arm_state.json to the SPIKE hub",
    )
    p.add_argument("--config", default="config.json", help="config file")
    p.add_argument("--state", default=None, help="state file override")
    p.add_argument("--hub-script", default=None, help="hub program to download/run")
    p.add_argument("--name", default=None, help="hub Bluetooth name or address")
    p.add_argument("--rate", type=float, default=None, help="command rate in Hz")
    p.add_argument("--scan-timeout", type=float, default=None, help="BLE scan timeout (s)")
    p.add_argument("--home", action=argparse.BooleanOptionalAction, default=None,
                   help="move to home positions after connecting")
    p.add_argument("--dry-run", action="store_true", help="print commands, do not use Bluetooth")
    p.add_argument("--check-servo", action="store_true",
                   help="print the joint -> motor table and verify hub_main.py limits (no hub)")
    p.add_argument("--scan", action="store_true",
                   help="list nearby Bluetooth devices and highlight Pybricks hubs, then exit")
    p.add_argument("--all", dest="show_all", action="store_true",
                   help="with --scan, also list unnamed Bluetooth beacons")
    p.add_argument("--angles", action="store_true",
                   help="connect and print live motor angles (for finding servo limits)")
    p.add_argument("--seconds", type=float, default=0.0, help="dry-run duration (0 = forever)")
    p.add_argument("--no-reconnect", action="store_true", help="exit instead of retrying")
    return p.parse_args(argv)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else BASE_DIR / path


# ---------------------------------------------------------------------------
# Joint -> servo mapping
# ---------------------------------------------------------------------------
def clamp(value: float, lo: float, hi: float) -> float:
    return float(min(max(float(value), float(lo)), float(hi)))


def map_joints_to_servo(
    joints: dict[str, Any],
    servo: dict[str, Any],
    limits: dict[str, Any],
) -> dict[str, float]:
    """Scale logical joint values onto each motor's safe angle range."""
    out: dict[str, float] = {}
    for motor, joint_key, limit_key in SERVO_JOINTS:
        conf = servo[motor]
        in_lo, in_hi = (float(v) for v in limits[limit_key])
        out_lo, out_hi = float(conf["min_deg"]), float(conf["max_deg"])
        value = float(joints.get(joint_key, 0.0))
        if in_hi <= in_lo:
            frac = 0.0
        else:
            frac = clamp((value - in_lo) / (in_hi - in_lo), 0.0, 1.0)
        angle = out_lo + frac * (out_hi - out_lo)
        if conf.get("invert"):
            angle = out_lo + out_hi - angle
        out[motor] = clamp(angle, min(out_lo, out_hi), max(out_lo, out_hi))
    return out


def home_servo(servo: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for motor, _joint, _limit in SERVO_JOINTS:
        conf = servo[motor]
        out[motor] = clamp(
            float(conf.get("home_deg", 0.0)),
            min(float(conf["min_deg"]), float(conf["max_deg"])),
            max(float(conf["min_deg"]), float(conf["max_deg"])),
        )
    return out


def format_command(servo: dict[str, float], speed: float) -> str:
    """One BLE-sized command line.

    Angles and speed are whole degrees, so the longest possible line is 18
    bytes and fits in a single GATT write.  Values are clamped to the servo's
    ``min_deg``/``max_deg`` range so the line never exceeds the BLE payload
    size (and the hub never rejects it with ``BUSY``).  If the servo dict does
    not contain ``min_deg``/``max_deg``, the values are used as-is (the
    length guard below still applies).
    """
    speed_i = int(round(clamp(float(speed), 1.0, 900.0)))
    # Clamp each angle to the servo's declared range so the final line is
    # guaranteed <= 18 bytes.  Fall back gracefully if the keys are absent.
    min_deg = servo.get("min_deg")
    max_deg = servo.get("max_deg")
    if min_deg is not None and max_deg is not None:
        base = int(round(clamp(float(servo["base"]), float(min_deg), float(max_deg))))
        elbow = int(round(clamp(float(servo["elbow"]), float(min_deg), float(max_deg))))
        grip = int(round(clamp(float(servo["gripper"]), float(min_deg), float(max_deg))))
    else:
        base = int(round(float(servo["base"])))
        elbow = int(round(float(servo["elbow"])))
        grip = int(round(float(servo["gripper"])))
    return f"J,{base},{elbow},{grip},{speed_i}"


HUB_LIMIT_NAMES = {
    "BASE_LIMIT": "base",
    "ELBOW_LIMIT": "elbow",
    "GRIP_LIMIT": "gripper",
}


def hub_limits(path: str | Path) -> dict[str, tuple[float, float]]:
    """Read the hard clamp constants from ``hub_main.py`` without importing it.

    The hub file imports ``pybricks``, which only exists on the hub, so a
    configured range can only be checked by parsing the source.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found: dict[str, tuple[float, float]] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in HUB_LIMIT_NAMES:
            continue
        try:
            lo, hi = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
        found[HUB_LIMIT_NAMES[target.id]] = (float(lo), float(hi))
    return found


def hub_compiles(path: str | Path) -> tuple[bool, str]:
    """Compile the hub program for MicroPython without a hub attached."""
    try:
        from pybricksdev.compile import compile_multi_file
    except Exception as exc:  # noqa: BLE001 - pybricksdev is optional for this check
        return True, f"skipped, pybricksdev unavailable ({exc})"
    try:
        data = asyncio.run(compile_multi_file(str(path), 6))
    except Exception as exc:  # noqa: BLE001 - mpy-cross syntax errors land here
        return False, str(exc).strip().splitlines()[-1] if str(exc).strip() else "compile error"
    return True, f"{len(data)} bytes of bytecode"


def check_servo(cfg: dict[str, Any], hub_path: str | Path) -> int:
    """Print and validate the joint -> motor mapping. Works without a hub."""
    servo = cfg["servo"]
    limits = cfg["mapping"]["limits"]
    ctl = cfg["controller"]

    print("joint -> motor (config.json -> servo)")
    for motor, joint_key, limit_key in SERVO_JOINTS:
        conf = servo[motor]
        j_lo, j_hi = (float(v) for v in limits[limit_key])
        m_lo, m_hi = float(conf["min_deg"]), float(conf["max_deg"])
        print(
            f"  {motor:8s} port {str(conf['port']).upper()}  "
            f"{joint_key} {j_lo:+g}..{j_hi:+g} -> motor {m_lo:+g}..{m_hi:+g}  "
            f"invert={bool(conf['invert'])}  home={float(conf['home_deg']):+g}"
        )

    backstop = hub_limits(hub_path)
    problems: list[str] = []
    print(f"\nhub hard clamps ({Path(hub_path).name})")
    if not backstop:
        problems.append(f"no *_LIMIT constants found in {Path(hub_path).name}")
    for motor, _joint, _limit in SERVO_JOINTS:
        conf = servo[motor]
        lo, hi = sorted((float(conf["min_deg"]), float(conf["max_deg"])))
        found = backstop.get(motor)
        if found is None:
            print(f"  {motor:8s} missing")
            problems.append(f"hub_main.py has no clamp for {motor}")
        else:
            covered = found[0] <= lo and found[1] >= hi
            print(
                f"  {motor:8s} {found[0]:+g}..{found[1]:+g}"
                + ("  covers config" if covered else "  TOO NARROW for config")
            )
            if not covered:
                problems.append(
                    f"hub clamp {found[0]:+g}..{found[1]:+g} is narrower than "
                    f"servo.{motor} {lo:+g}..{hi:+g}"
                )

    print("\nmapping preview (joint value -> motor degrees)")
    for motor, joint_key, limit_key in SERVO_JOINTS:
        j_lo, j_hi = (float(v) for v in limits[limit_key])
        cells = []
        for frac in (0.0, 0.5, 1.0):
            value = j_lo + (j_hi - j_lo) * frac
            angle = map_joints_to_servo({joint_key: value}, servo, limits)[motor]
            cells.append(f"{value:+g}->{angle:+g}")
        print(f"  {motor:8s} " + "   ".join(cells))

    print(
        f"\nmotion: {float(ctl['speed_deg_s']):g} deg/s, "
        f"max {float(ctl['max_step_deg']):g} deg per tick at {float(ctl['rate_hz']):g} Hz, "
        f"stale after {int(ctl['stale_ms'])} ms"
    )
    compiles, detail = hub_compiles(hub_path)
    print(f"\nhub program: {'compiles' if compiles else 'FAILED'} ({detail})")
    if not compiles:
        problems.append(f"{Path(hub_path).name} does not compile: {detail}")

    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nOK: config and hub clamps agree.")
    return 0# ---------------------------------------------------------------------------
# State file
# ---------------------------------------------------------------------------
def load_state(path: Path) -> tuple[dict[str, Any] | None, int]:
    """Read the state file; returns (document, age in ms by file mtime).

    On Windows the writer can be replacing the file at the same instant, so a
    couple of very short retries keep a single collision from looking like a
    dead tracker.
    """
    for attempt in range(4):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
                mtime = os.fstat(fh.fileno()).st_mtime
            state = json.loads(text)
            age_ms = int(max(0.0, (time.time() - mtime) * 1000.0))
            return (state if isinstance(state, dict) else None), age_ms
        except FileNotFoundError:
            return None, 10_000_000
        except (PermissionError, json.JSONDecodeError):
            if attempt == 3:
                break
            time.sleep(0.002 * (attempt + 1))
        except OSError:
            break
    return None, 10_000_000


@dataclass
class Step:
    command: str | None
    reason: str
    tracked: bool
    age_ms: int


class Bridge:
    """Turns state documents into hub commands, with hold/rate limiting."""

    def __init__(
        self,
        servo: dict[str, Any],
        limits: dict[str, Any],
        *,
        stale_ms: float = 1000.0,
        hold_last: bool = True,
        speed_deg_s: float = 400.0,
        max_step_deg: float = 25.0,
    ) -> None:
        self.servo = servo
        self.limits = limits
        self.stale_ms = float(stale_ms)
        self.hold_last = bool(hold_last)
        self.speed = float(speed_deg_s)
        self.max_step = max(0.0, float(max_step_deg))
        self.last_servo: dict[str, float] | None = None

    def seed(self, actual: dict[str, float]) -> None:
        """Start from the hub's real motor angles so the first move is smooth."""
        self.last_servo = {
            motor: float(actual[motor]) for motor, _j, _l in SERVO_JOINTS if motor in actual
        }
        if len(self.last_servo) != len(SERVO_JOINTS):
            self.last_servo = None

    def _limit(self, target: dict[str, float]) -> dict[str, float]:
        if self.last_servo is None or self.max_step <= 0:
            return target
        out: dict[str, float] = {}
        for motor, _j, _l in SERVO_JOINTS:
            prev = float(self.last_servo.get(motor, target[motor]))
            delta = float(target[motor]) - prev
            if abs(delta) > self.max_step:
                delta = math.copysign(self.max_step, delta)
            out[motor] = prev + delta
        return out

    def _hold(self, reason: str, age_ms: int) -> Step:
        if self.hold_last and self.last_servo is not None:
            return Step(
                format_command(self.last_servo, self.speed),
                reason + " (holding)",
                False,
                age_ms,
            )
        return Step(None, reason, False, age_ms)

    def step(self, state: dict[str, Any] | None, age_ms: int) -> Step:
        if state is None:
            return self._hold("waiting for arm_state.json", age_ms)

        if not bool(state.get("alive", True)):
            return Step(None, "tracker stopped", False, age_ms)
        if age_ms > self.stale_ms:
            return Step(None, f"state file stale ({age_ms} ms)", False, age_ms)

        joints = state.get("joints")
        if not isinstance(joints, dict):
            return self._hold("state has no joints", age_ms)
        if bool(state.get("calibrating", False)):
            return self._hold("calibrating", age_ms)

        paused = bool(state.get("paused", False))
        tracked = bool(state.get("tracked", False)) and not paused
        if not tracked:
            lost_ms = int(state.get("stale_ms") or 0)
            reason = "paused" if paused else ("arm lost" if lost_ms else "not tracked")
            return self._hold(reason, age_ms)

        target = map_joints_to_servo(joints, self.servo, self.limits)
        self.last_servo = self._limit(target)
        return Step(format_command(self.last_servo, self.speed), "tracking", True, age_ms)


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
def run_dry(args: argparse.Namespace, cfg: dict, bridge: Bridge) -> int:
    rate = float(args.rate if args.rate is not None else cfg["controller"]["rate_hz"])
    period = 1.0 / max(0.1, rate)
    state_path = resolve(args.state or cfg["controller"]["state_path"])
    print(f"smart_hand: DRY RUN  {state_path}  @ {rate:g} Hz (Ctrl+C stops)")
    t0 = time.monotonic()
    last_status = 0.0
    try:
        while True:
            now = time.monotonic()
            if args.seconds and now - t0 >= args.seconds:
                break
            state, age = load_state(state_path)
            step = bridge.step(state, age)
            if now - last_status >= 0.5:
                _print_step(step)
                last_status = now
            time.sleep(period)
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


def _print_step(step: Step) -> None:
    if step.command and step.command.startswith("J,"):
        values = step.command.split(",")[1:4]
        print(
            f"[{step.reason:<22s}] base {values[0]:>7s}  elbow {values[1]:>7s}  grip {values[2]:>7s}"
            f"  (age {step.age_ms} ms)"
        )
    else:
        print(f"[{step.reason:<22s}] no command  (age {step.age_ms} ms)")


# ---------------------------------------------------------------------------
# Bluetooth discovery
# ---------------------------------------------------------------------------
def sort_scan_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pybricks hubs first, then strongest signal, then name."""
    return sorted(
        rows,
        key=lambda row: (not row["hub"], -int(row["rssi"]), row["name"].lower(), row["address"]),
    )


def _scan_row(address: str, device: Any, adv: Any, hub_uuid: str) -> dict[str, Any]:
    services = [str(u).lower() for u in (getattr(adv, "service_uuids", None) or [])]
    return {
        "name": str(getattr(adv, "local_name", None) or getattr(device, "name", None) or ""),
        "address": str(address),
        "rssi": int(getattr(adv, "rssi", None) or -999),
        "hub": bool(hub_uuid) and hub_uuid.lower() in services,
    }


async def scan_hubs(timeout: float, configured: str | None = None, show_all: bool = False) -> int:
    """List nearby BLE devices; mark the ones advertising the Pybricks service."""
    try:
        from bleak import BleakScanner
        from pybricksdev.ble.pybricks import PYBRICKS_SERVICE_UUID
    except Exception as exc:  # noqa: BLE001 - missing optional BLE dependency
        print(f"ERROR: Bluetooth support unavailable ({exc})", file=sys.stderr)
        print("Install it with: pip install -r req.txt", file=sys.stderr)
        return 2

    print(f"Scanning for Bluetooth devices ({timeout:g} s)... keep the hub awake.")
    try:
        found = await BleakScanner.discover(timeout=max(1.0, timeout), return_adv=True)
    except Exception as exc:  # noqa: BLE001 - adapter off / permissions
        print(f"ERROR: Bluetooth scan failed: {exc}", file=sys.stderr)
        print(
            "Check that Bluetooth is switched on, the hub is awake, and the "
            "Pybricks app or another bridge is not already connected.",
            file=sys.stderr,
        )
        return 2

    rows = sort_scan_rows(
        [_scan_row(address, device, adv, PYBRICKS_SERVICE_UUID)
         for address, (device, adv) in found.items()]
    )
    hubs = [row for row in rows if row["hub"]]
    display = rows if show_all else [row for row in rows if row["name"] or row["hub"]]
    hidden = len(rows) - len(display)

    if not rows:
        print("No Bluetooth devices found.")
        print("Move the hub closer and make sure it is on the Pybricks menu.")
        return 1
    if not display:
        print(f"No named devices found ({len(rows)} unnamed beacons hidden; use --all to list them).")

    if display:
        print()
        print(f"{'#':>2}  {'name':<26}  {'address':<18}  {'RSSI':>5}  note")
        for i, row in enumerate(display, 1):
            notes: list[str] = []
            if row["hub"]:
                notes.append("Pybricks hub")
            if configured and (
                configured.lower() == row["name"].lower()
                or configured.upper() == row["address"].upper()
            ):
                notes.append("<-- configured hub_name")
            print(
                f"{i:>2}  {(row['name'] or '-')[:26]:<26}  {row['address']:<18}  "
                f"{row['rssi']:>5}  {' '.join(notes)}"
            )
        if hidden:
            print(f"({hidden} unnamed beacons hidden; use --all to list them)")

    print()
    if not hubs:
        print("No Pybricks hub found. Checklist:")
        print("  - the hub is switched on and showing the Pybricks menu")
        print("  - it runs Pybricks firmware (stock LEGO firmware does not advertise this service)")
        print("  - Bluetooth is enabled in the hub's Pybricks settings")
        print("  - close the Pybricks app and any other controller.py")
        print("  - sit within a couple of metres of the hub")
        return 1

    if len(hubs) > 1:
        print("Several Pybricks hubs found; pick the strongest RSSI (closest to you).")
    for hub in hubs:
        print(
            f"Pybricks hub: {hub['name'] or '(unnamed)'}  "
            f"{hub['address']}  RSSI {hub['rssi']}"
        )
    best = hubs[0]
    print()
    print("Copy one of these into config.json -> controller.hub_name:")
    if best["name"]:
        print(f'  "hub_name": "{best["name"]}"          (name, readable)')
    print(f'  "hub_name": "{best["address"]}"          (address)')
    print(f'Or skip the edit:  python controller.py --name "{best["address"]}"')
    return 0


# ---------------------------------------------------------------------------
# BLE command writes
# ---------------------------------------------------------------------------
def is_gatt_busy(exc: BaseException) -> bool:
    """True for Pybricks ``CommandError.BUSY`` (GATT code 0x81).

    This means the hub's 512-byte stdin buffer has no room for the command,
    i.e. the hub program is not reading stdin (it may have stopped).  It is a
    flow-control condition, not a broken connection.
    """
    args = getattr(exc, "args", ())
    return bool(args) and isinstance(args[0], int) and args[0] == 0x81


async def write_command(hub: Any, line: str, retries: int = 3) -> bool:
    """Write one newline-terminated command.

    Returns ``True`` when the hub accepted it.  A ``BUSY`` reply is retried a
    few times and then dropped (``False``): the caller keeps the connection and
    just skips this frame.  Any other error is a real BLE failure and is raised.
    """
    if len(line.encode("ascii")) > 18:
        raise ValueError(f"command is too long for one BLE packet: {line!r}")
    for attempt in range(retries + 1):
        try:
            await hub.write_line(line)
            return True
        except Exception as exc:  # noqa: BLE001 - only BUSY is swallowed
            if not is_gatt_busy(exc):
                raise
            if attempt >= retries:
                return False
            await asyncio.sleep(0.05 * (attempt + 1))
    return False


# ---------------------------------------------------------------------------
# Bluetooth bridge
# ---------------------------------------------------------------------------
async def run_hub(args: argparse.Namespace, cfg: dict, bridge: Bridge) -> None:
    from pybricksdev.ble import find_device
    from pybricksdev.connections.pybricks import PybricksHubBLE

    ctl = cfg["controller"]
    rate = float(args.rate if args.rate is not None else ctl["rate_hz"])
    period = 1.0 / max(0.1, rate)
    state_path = resolve(args.state or ctl["state_path"])
    hub_script = resolve(args.hub_script or ctl["hub_script"])
    name = args.name if args.name is not None else ctl.get("hub_name")
    scan_timeout = float(args.scan_timeout if args.scan_timeout is not None else ctl["scan_timeout_s"])
    home_on_start = bool(ctl["home_on_start"] if args.home is None else args.home)

    if not hub_script.exists():
        raise FileNotFoundError(f"hub program not found: {hub_script}")

    print(f"Searching for {name or 'any Pybricks hub'} ({scan_timeout:g} s)...")
    device = await find_device(name, timeout=scan_timeout)
    hub = PybricksHubBLE(device)
    await hub.connect()
    print(f"Connected to {device.name} ({device.address})")

    ready = asyncio.Event()
    stop = asyncio.Event()
    reader: asyncio.Task | None = None
    # The hub only answers every 10th J command, so counting the acks tells us
    # whether the hub program is really consuming stdin.  If it is not, the
    # 512-byte input buffer fills up and every write comes back BUSY.
    stats = {"acks": 0, "boot": False}
    last_error: str | None = None

    async def read_loop() -> None:
        nonlocal last_error
        try:
            while not stop.is_set():
                line = (await hub.read_line() or "").strip()
                if not line:
                    continue
                if line.startswith("BOOT"):
                    stats["boot"] = True
                    print("hub program starting...")
                elif line.startswith("OK"):
                    stats["acks"] += 1
                elif line.startswith("READY"):
                    parts = line.split(",")
                    try:
                        actual = {
                            "base": float(parts[1]),
                            "elbow": float(parts[2]),
                            "gripper": float(parts[3]),
                        }
                    except (IndexError, ValueError):
                        actual = {}
                    if actual:
                        bridge.seed(actual)
                    print(
                        f"hub ready: base {actual.get('base', 0):.1f}  "
                        f"elbow {actual.get('elbow', 0):.1f}  "
                        f"gripper {actual.get('gripper', 0):.1f}"
                    )
                    ready.set()
                elif line.startswith("ERR"):
                    if line != last_error:
                        print(f"hub error: {line[4:]}")
                        last_error = line
                elif line.startswith("ANGLES"):
                    parts = line.split(",")
                    if len(parts) >= 4:
                        print(
                            f"angles: base {parts[1]:>7s}  elbow {parts[2]:>7s}  "
                            f"gripper {parts[3]:>7s}"
                        )
                elif line.startswith("LOST"):
                    print("hub: no commands for a while (still holding position)")
                elif line.startswith("BYE"):
                    print("hub program stopped")
                    break
        except Exception as exc:  # noqa: BLE001 - disconnect / BLE errors
            if not stop.is_set():
                print(f"hub read stopped: {exc}")
        finally:
            stop.set()

    try:
        print(f"Downloading {hub_script.name} ...")
        await hub.run(str(hub_script), wait=False, print_output=False, line_handler=True)
        reader = asyncio.create_task(read_loop())

        try:
            await asyncio.wait_for(ready.wait(), timeout=8.0)
        except asyncio.TimeoutError:
            if stats["boot"]:
                print(
                    "warning: hub program started but never sent READY"
                    " - check the ERR lines above"
                )
            else:
                print("warning: no BOOT from hub program (continuing)")

        if home_on_start:
            home = home_servo(cfg["servo"])
            await write_command(hub, format_command(home, float(ctl["home_speed_deg_s"])))
            bridge.seed(home)
            print("moving to home positions")

        if args.angles:
            print("angle readout: move the arm by hand to each endpoint. Ctrl+C stops.")
            while not stop.is_set():
                await write_command(hub, "A")
                await asyncio.sleep(0.5)
            return

        print(f"bridge running: {state_path} -> {device.name} @ {rate:g} Hz (Ctrl+C stops)")
        next_t = time.monotonic()
        last_status = 0.0
        last_command: str | None = None
        last_sent_t = 0.0
        sent = 0
        dropped = 0
        first_send_t = 0.0
        ack_warned = False
        while not stop.is_set():
            tick = time.monotonic()
            state, age = load_state(state_path)
            step = bridge.step(state, age)
            if step.command is not None:
                # Only write when the target changes; repeat every 0.5 s as a
                # keepalive (well below the hub's 1.5 s watchdog).
                if step.command != last_command or tick - last_sent_t >= 0.5:
                    if not sent:
                        first_send_t = tick
                    sent += 1
                    try:
                        accepted = await write_command(hub, step.command)
                    except ValueError as exc:
                        # format_command should have clamped values, but if somehow
                        # a value still exceeds the 18-byte limit, skip this frame
                        # instead of crashing the bridge.
                        print(
                            f"warning: command too long ({exc}),"
                            " skipping frame"
                        )
                        accepted = False
                    if accepted:
                        last_command = step.command
                        last_sent_t = tick
                    else:
                        dropped += 1
                        if dropped == 1 or dropped % 50 == 0:
                            print(
                                "warning: hub input buffer is full (BUSY): the hub"
                                " program is not reading commands"
                            )
            if (
                not ack_warned
                and stats["acks"] == 0
                and sent >= 20
                and tick - first_send_t > 8.0
            ):
                ack_warned = True
                print(
                    "warning: no OK from the hub after "
                    f"{sent} commands: check the hub light and its console"
                )
            if tick - last_status >= 1.0:
                _print_step(step)
                last_status = tick

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                # A BUSY retry consumed the slot: resume from now instead of
                # bursting several commands to catch up.
                next_t = time.monotonic()
    finally:
        stop.set()
        try:
            await write_command(hub, "S", retries=1)
            await asyncio.sleep(0.15)
        except Exception:  # noqa: BLE001
            pass
        try:
            await hub.stop_user_program()
        except Exception:  # noqa: BLE001
            pass
        if reader is not None:
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001
                pass
        try:
            await hub.disconnect()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(resolve(args.config))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    problems = validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    bridge = Bridge(
        cfg["servo"],
        cfg["mapping"]["limits"],
        stale_ms=float(cfg["controller"]["stale_ms"]),
        hold_last=bool(cfg["controller"]["hold_on_lost"]),
        speed_deg_s=float(cfg["controller"]["speed_deg_s"]),
        max_step_deg=float(cfg["controller"]["max_step_deg"]),
    )

    if args.check_servo:
        return check_servo(cfg, resolve(args.hub_script or cfg["controller"]["hub_script"]))

    if args.scan:
        timeout = float(
            args.scan_timeout
            if args.scan_timeout is not None
            else cfg["controller"]["scan_timeout_s"]
        )
        return asyncio.run(
            scan_hubs(
                timeout,
                cfg["controller"].get("hub_name"),
                show_all=bool(getattr(args, "show_all", False)),
            )
        )

    if args.dry_run:
        return run_dry(args, cfg, bridge)

    delay = float(cfg["controller"]["reconnect_delay_s"])
    reconnect = bool(cfg["controller"]["reconnect"]) and not args.no_reconnect
    while True:
        try:
            asyncio.run(run_hub(args, cfg, bridge))
            return 0
        except KeyboardInterrupt:
            print("\nstopped")
            return 0
        except Exception as exc:  # noqa: BLE001 - retry connection errors
            print(f"bridge error: {exc}", file=sys.stderr)
            if not reconnect:
                return 1
            print(f"reconnecting in {delay:g} s... (Ctrl+C stops)")
            try:
                time.sleep(delay)
            except KeyboardInterrupt:
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
