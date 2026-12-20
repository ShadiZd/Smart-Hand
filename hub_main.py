"""hub_main.py -- runs on the LEGO SPIKE Prime hub with Pybricks.

Download it from the laptop with ``controller.py`` (the bridge does this
automatically) or run it from the Pybricks IDE:

    python controller.py              # downloads + starts this file over BLE
    pybricksdev run ble hub_main.py   # or run it yourself

Ports
-----
    A = gripper
    C = elbow
    E = base

The laptop streams compact ASCII lines (see ``controller.py``):

    J,<base>,<elbow>,<gripper>,<speed>   move to servo angles
    H                                    go to HOME
    S                                    stop and actively hold position
    A                                    report the current angles
    P                                    ping -> PONG,<ms>

This program answers:

    BOOT                                 first line, before anything else can fail
    READY,<base>,<elbow>,<gripper>       actual angles right after start
    OK,<count>                           acknowledgement every 10 commands
    ANGLES,<base>,<elbow>,<gripper>      reply to A
    PONG,<ms>                            ping reply
    ERR,<message>                        bad command / setup problem
    LOST                                 no commands for WATCHDOG_MS
    BYE                                  program is stopping

Start it with the arm in the **startup pose**: base centred, elbow at its
default height, gripper **open**.  By default ``ZERO_AT_START`` resets all
motor angles to 0 there, which makes the servo numbers in ``config.json`` easy
to reason about.  Set ``ZERO_AT_START = False`` to keep the motor's stored
absolute angle instead (the limits above would then need the absolute values
185/270/335, 35/115/145 and 212/360).

If the laptop goes silent the program does **not** release the motors: it keeps
holding the last target, so losing the camera or Bluetooth cannot make the arm
fall.  Only ``S`` / ``H`` / the end of the program change that.
"""

from pybricks.hubs import PrimeHub
from pybricks.parameters import Color, Direction, Port
from pybricks.pupdevices import Motor
from pybricks.tools import StopWatch, read_input_byte, wait

# ===========================================================================
# User settings -- keep these in sync with the "servo" section of config.json
# ===========================================================================
ZERO_AT_START = True          # current pose becomes angle 0 (see docstring)

# Measured mechanical endpoints in the zeroed frame.  Start the arm with the
# base centred, the elbow at its default height and the gripper OPEN so these
# match the physical arm.  Measured values:
#   base   left 185, centre 270, right 335  ->  -85 .. +65
#   elbow  down 105, default 180, up   250   ->  -75 .. +70
#   grip   close 212, open   360            -> -148 ..   0
BASE_LIMIT = (-85.0, 65.0)    # Port E, degrees
ELBOW_LIMIT = (-75.0, 70.0)   # Port C, degrees
GRIP_LIMIT = (-148.0, 0.0)    # Port A, degrees

HOME = (0.0, 0.0, 0.0)        # base, elbow, gripper servo angles (startup pose)
HOME_SPEED = 200              # deg/s while homing
DEFAULT_SPEED = 300           # deg/s if the laptop omits a speed
MAX_SPEED = 900               # never go faster than this

# Gear direction: if a joint turns the wrong way, invert it here OR set
# "invert": true for that motor in config.json (the bridge does the same math).
BASE_REVERSED = False
ELBOW_REVERSED = False
GRIP_REVERSED = False

DEADBAND_DEG = 0.3            # ignore target changes smaller than this
WATCHDOG_MS = 1500            # silence from the laptop -> report LOST once
LINE_MAX_BYTES = 96           # longest accepted command line
LOOP_MS = 1                   # cooperative yield in the main loop
# ===========================================================================

print("BOOT")
hub = PrimeHub()

# StopWatch starts running when it is created; there is no start() method.
watch = StopWatch()
last_input = StopWatch()


def clamp(value, lo, hi):
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def make_motor(port, label, reversed_):
    direction = Direction.COUNTERCLOCKWISE if reversed_ else Direction.CLOCKWISE
    try:
        return Motor(port, positive_direction=direction, reset_angle=ZERO_AT_START)
    except Exception as exc:  # noqa: BLE001 - best effort diagnostics
        raise RuntimeError(label + ": " + str(exc)) from exc


motors = []
try:
    base = make_motor(Port.E, "base on E", BASE_REVERSED)
    elbow = make_motor(Port.C, "elbow on C", ELBOW_REVERSED)
    gripper = make_motor(Port.A, "gripper on A", GRIP_REVERSED)
    motors = [base, elbow, gripper]
except Exception as exc:  # noqa: BLE001 - keep the loop alive so we can report it
    print("ERR,motor setup failed: " + str(exc))
    print("ERR,check motors on A (gripper), C (elbow) and E (base)")

LIMITS = (BASE_LIMIT, ELBOW_LIMIT, GRIP_LIMIT)
last_sent = [None, None, None]
accepted = 0
lost_reported = False


def actual_angles():
    if len(motors) != 3:
        return (0.0, 0.0, 0.0)
    return (motors[0].angle(), motors[1].angle(), motors[2].angle())


def report_ready():
    b, e, g = actual_angles()
    print("READY,{:.1f},{:.1f},{:.1f}".format(b, e, g))


def apply_targets(base_deg, elbow_deg, grip_deg, speed):
    if len(motors) != 3:
        return
    targets = []
    for i, value in enumerate((base_deg, elbow_deg, grip_deg)):
        lo, hi = LIMITS[i]
        targets.append(clamp(float(value), lo, hi))

    speed = clamp(float(speed), 1.0, MAX_SPEED)
    for i, motor in enumerate(motors):
        target = targets[i]
        previous = last_sent[i]
        if previous is None or abs(target - previous) >= DEADBAND_DEG:
            motor.run_target(speed, target, wait=False)
            last_sent[i] = target


def hold_all():
    for motor in motors:
        try:
            motor.hold()          # active hold: an arm with gravity stays put
        except Exception:  # noqa: BLE001
            pass


def go_home():
    apply_targets(HOME[0], HOME[1], HOME[2], HOME_SPEED)


def handle_line(text):
    global accepted, lost_reported
    lost_reported = False
    parts = text.split(",")
    command = parts[0].strip().upper()

    if command == "J":
        if len(parts) < 4:
            print("ERR,J needs base,elbow,grip[,speed]")
            return
        try:
            base_deg = float(parts[1])
            elbow_deg = float(parts[2])
            grip_deg = float(parts[3])
            speed = float(parts[4]) if len(parts) >= 5 else DEFAULT_SPEED
        except ValueError:
            print("ERR,numbers expected")
            return
        apply_targets(base_deg, elbow_deg, grip_deg, speed)
        accepted += 1
        if accepted % 10 == 1:
            print("OK," + str(accepted))

    elif command == "H":
        go_home()
        print("OK,home")

    elif command == "S":
        hold_all()
        last_sent[:] = [None, None, None]  # next J re-applies from scratch
        print("OK,stop")

    elif command == "A":
        b, e, g = actual_angles()
        print("ANGLES,{:.1f},{:.1f},{:.1f}".format(b, e, g))

    elif command == "P":
        print("PONG," + str(watch.time()))

    elif command == "":
        pass

    else:
        print("ERR,unknown command " + command)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
try:
    hub.light.on(Color.GREEN)
except Exception:  # noqa: BLE001 - a light must never stop the arm
    pass
if len(motors) == 3:
    try:
        report_ready()
    except Exception as exc:  # noqa: BLE001 - keep draining input regardless
        print("ERR,could not read motor angles: " + str(exc))
else:
    # No READY on purpose: the laptop must not stream commands to a hub that
    # cannot move.  The loop below still drains stdin so the buffer never fills.
    print("ERR,arm not ready - motors missing")

line = []
running = True
while running:
    # 1. Drain every byte the laptop has sent, without blocking.
    try:
        while True:
            byte = read_input_byte()
            if byte is None:
                break
            if byte == 10 or byte == 13:      # \n or \r ends a command
                if line:
                    try:
                        handle_line("".join(line))
                    except Exception as exc:  # noqa: BLE001 - never stop reading
                        print("ERR," + str(exc))
                    line = []
                    last_input.reset()
            elif len(line) < LINE_MAX_BYTES:
                # ASCII only, so chr() is enough.  This firmware's MicroPython
                # build has no bytes.decode(), so never decode a buffer.
                line.append(chr(byte))

        # 2. Watchdog: silence is not an emergency (the motors are already
        #    holding), but say so once so the operator sees it.
        if not lost_reported and last_input.time() > WATCHDOG_MS:
            print("LOST")
            lost_reported = True
    except OSError:
        running = False
    except Exception as exc:  # noqa: BLE001 - keep draining no matter what
        line = []
        try:
            print("ERR," + str(exc))
        except Exception:  # noqa: BLE001
            pass
        wait(100)                 # don't flood stdout if this keeps failing

    if running:
        wait(LOOP_MS)

# ---------------------------------------------------------------------------
# Shutdown: keep holding the last pose instead of letting the arm drop.
# ---------------------------------------------------------------------------
try:
    print("BYE")
except Exception:  # noqa: BLE001 - link may already be gone
    pass
hold_all()
while True:
    hold_all()
    wait(200)
