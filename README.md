# smart_hand

3-DOF LEGO SPIKE robotic arm teleoperation.

A webcam watches **your** arm. OpenCV + MediaPipe turn the pose into three joint
values, a learned/calibrated mapping scales them, and a single JSON file is
overwritten many times per second. A small bridge reads that file and streams
the positions to the SPIKE hub over Bluetooth, where a Pybricks program moves
the motors.

```
webcam ─► MediaPipe pose + hand ─► calibration / learned model / smoothing ─► arm_state.json
                                                                                   │
                                                        controller.py (BLE bridge) ─┴─► SPIKE hub
                                                                                        hub_main.py
                                                                                        A = gripper
                                                                                        C = elbow
                                                                                        E = base
```

| JSON field     | Joint            | Default range |
| -------------- | ---------------- | ------------- |
| `base_deg`     | base rotation    | -85 … +65     |
| `shoulder_deg` | up/down (elbow)  | -80 … +30     |
| `grip_pct`     | hand open/close  | 0 … 100       |

`base_deg` follows your hand left/right, `shoulder_deg` follows your hand
up/down, `grip_pct` follows your thumb-to-fingers distance.

---

## 1. One-time setup

Python **3.10 – 3.12 is the safest choice** for MediaPipe. On Python 3.13/3.14
the requirements pin `mediapipe>=1.3.0`, which ships working wheels; older
0.10.x wheels crash on Python 3.14.

```powershell
cd smart_hand
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r req.txt
python download_models.py
```

`download_models.py` fetches two Google models into `models/` (about 13 MB):

- `pose_landmarker_lite.task` – body / arm landmarks
- `hand_landmarker.task` – 21 hand points for the gripper

The bridge needs two extra packages (already in `req.txt`):

```powershell
pip install pybricksdev bleak
```

Flash your SPIKE Prime hub with **Pybricks firmware** from
<https://pybricks.com>. The stock LEGO firmware cannot run `hub_main.py`.

## 2. Quick start

Run the vision and the bridge in two terminals:

```powershell
# terminal 1 -- vision (writes arm_state.json)
python track_arm.py --calibrate

# terminal 2 -- test the mapping first, no robot needed
python controller.py --dry-run

# terminal 2 again -- real bridge (downloads hub_main.py and connects)
python controller.py --name "Pybricks Hub"
```

The hub name is whatever your hub advertises (often `Pybricks Hub`). With
`--name` omitted, the bridge takes the first hub advertising the Pybricks
service. Keep the vision program running while the bridge is running.

Other useful commands:

```powershell
python track_arm.py --no-display      # headless, JSON only
python track_arm.py --simulate        # synthetic joints, test the bridge
python track_arm.py --video clip.mp4 --no-display --frames 300
python controller.py --check-servo    # print/verify the joint -> motor table (no hub)
python controller.py --home           # move to the configured home angles
python controller.py --angles         # live motor-angle readout (servo setup)
```

### Test without the hub

Everything except the Bluetooth link runs on the laptop, so you can validate
the whole chain while the hub is away:

```powershell
# terminal 1 -- pretend to be the camera
python track_arm.py --simulate --seconds 30

# terminal 2 -- watch the exact commands the hub would receive
python controller.py --dry-run --rate 12

# terminal 2 again -- check your servo numbers against the hub program
python controller.py --check-servo
```

`--dry-run` prints `tracking`, `arm lost (holding)`, `paused`, `state file
stale` and `tracker stopped` as they happen, which is also how you confirm the
safety behavior before any motor moves.

## 3. Vision tracking

### Preview window keys

| Key | Action |
| --- | --- |
| `c` | Start / cancel the 3-step calibration |
| `m` | Toggle mapping mode: `hand` ⇄ `arm` |
| `a` | Cycle tracked arm: `auto` → `left` → `right` |
| `p` | Pause the output (values are held, `tracked=false`) |
| `r` | Reset smoothing filters |
| `t` | Re-train the learned model from saved samples |
| `i` | Invert base direction (calibration path only) |
| `o` | Invert up/down direction (calibration path only) |
| `q` / `Esc` | Quit |

### Mapping modes

- **hand** (default): the wrist follows your hand. Moving your hand left/right
  rotates the base; raising/lowering your hand moves the up/down joint.
- **arm**: the elbow drives the base instead, so you can keep your forearm
  free. Up/down and grip are unchanged.

If a direction feels backwards, press `i` / `o`, or set
`"invert": {"base": true, ...}` in `calibration.json`. Inversion is applied
*after* the mapping, so the keys work the same whether the linear calibration
or a learned model is producing the value. `servo.<motor>.invert` is the
separate, robot-side flip.

## 4. Calibration (recommended once)

Press `c` and follow the on-screen prompts:

1. Sweep your hand **left ↔ right** (base range)
2. Move your hand **down ↔ up** (up/down range)
3. **Open ↔ close** your hand (grip range)

The app keeps the 5th–95th percentile of each sweep and writes
`calibration.json`, then maps *your* range onto the configured joint limits.
Without calibration the built-in defaults are used. Re-calibrate whenever you
change camera position, distance, or the tracked arm.

> Calibration is per mapping mode. If you switch between `hand` and `arm`,
> calibrate each one.

## 5. Trainable mapping (gets better every time)

The 2-point calibration can only draw a straight line. `learning.py` fits a
small polynomial per joint to **every sample you teach**, using least squares:
the cost is the sum of squared errors, so the reported **RMSE** is a direct
measure of how well the mapping fits. More/better samples → lower error.

Two ways to feed it:

**A. Automatic from calibration** (`learning.auto_capture`, on by default)

Each calibration sweep is turned into `learning.samples_per_sweep` evenly
spaced samples (raw camera value → the joint value the calibration says it
should produce). Re-teaching the same target within `merge_tol_deg` averages the
raw values, which denoises the camera. The dataset is capped at
`max_samples_per_joint`, so repeated training stays fast. Calibrating again
then re-fits the curve automatically (`learning.auto_train`).

**B. Supervised teaching** (`train_model.py`)

```powershell
python train_model.py              # live camera teaching
python train_model.py --joint grip # start on the gripper
python train_model.py --list       # show samples + RMSE
python train_model.py --fit        # re-fit from saved samples only
```

In the trainer window:

| Key | Action |
| --- | --- |
| `1` / `2` / `3` | Select base / up-down / gripper |
| `s` | Capture the current pose, then type the target value in the console |
| `t` | Re-fit the model now |
| `q` / `Esc` | Quit (samples are saved and the model is re-fitted) |

For example: hold your hand where it should make the robot's base point
straight ahead, press `s`, then type `0`. Repeat at the left and right ends.
The more varied poses and targets you teach, the better the fit. The model is
re-fitted after every sample once `learning.min_samples` is reached, so you can
watch the RMSE fall as you teach.

Files:

| File | Contents |
| --- | --- |
| `training_data.json` | every taught sample (`raw`, `target`, weight `n`) |
| `arm_model.json` | polynomial coefficients, normalization, RMSE per joint |

The learned model replaces the linear calibration for any joint it covers.
Joints without enough data fall back to `calibration.json` automatically.
Delete `arm_model.json` (or run `track_arm.py --no-learning`) to go back to the
linear mapping. Keep the camera in roughly the same place between sessions;
raw camera values are only comparable under the same geometry.

## 6. The output file

`arm_state.json` is the **only** state file. Every update is written to a
temporary file and atomically renamed, so a reader never sees a partial
document and no old frames pile up. On Windows the rename is retried briefly if
another process (bridge, OneDrive, antivirus) is holding the file.

```json
{
  "schema": "smart_hand/1",
  "seq": 123,
  "time": {"unix": 1796913370.963, "mono_ms": 1375858},
  "source": "camera",
  "alive": true,
  "tracked": true,
  "paused": false,
  "calibrating": false,
  "stale_ms": 0,
  "arm": {"side": "right", "requested": "auto", "mode": "hand"},
  "joints": {"base_deg": 55.38, "shoulder_deg": 46.61, "grip_pct": 69.4},
  "raw": {
    "base_deg": 48.0, "shoulder_deg": 41.2, "grip_pct": 69.4,
    "confidence": 0.94, "grip_ok": true
  },
  "limits": {
    "base_deg": [-90.0, 90.0],
    "shoulder_deg": [-25.0, 85.0],
    "grip_pct": [0.0, 100.0]
  },
  "learning": {"active": true, "created": "2026-12-11T10:22:03", "rmse": {"base_deg": 1.84}},
  "fps": 29.8
}
```

Field notes for the bridge:

- `joints` are **calibrated/learned, smoothed and clamped** – send these.
- `raw` is the unprocessed value before mapping, for debugging/training.
- `tracked=false` means the arm was lost, output was paused, or the app is
  shutting down. The previous `joints` stay in the file — the bridge holds
  position.
- `stale_ms` grows while no arm is visible; the bridge holds. If the whole file
  stops updating (`time`/mtime old) or `alive=false`, the bridge stops sending
  and the hub keeps holding.
- `limits` is a copy of the config, so a reader can scale without the config.

## 7. The controller bridge

```powershell
python controller.py --dry-run          # print commands at 20 Hz, no BLE
python controller.py --scan             # find the hub's BLE name/address
python controller.py                    # BLE + download/run hub_main.py
python controller.py --name "Pybricks Hub" --home
python controller.py --rate 15
python controller.py --angles           # print live motor angles
```

Behavior:

- reads `arm_state.json` at `controller.rate_hz` (default 20 Hz);
- maps logical joints onto each motor's `servo` range, with optional inversion;
- rate-limits changes to `controller.max_step_deg` per tick (default 25°);
- holds the last motor angles when the arm is lost/paused;
- stops sending when the state file is older than `controller.stale_ms`
  (the hub holds its target anyway) or `alive=false`;
- on a clean exit sends `S` (stop and actively hold), stops the hub program
  and disconnects;
- reconnects after a BLE error unless `--no-reconnect` is given.

### Finding the hub

```powershell
python controller.py --scan
python controller.py --scan --all        # include unnamed beacons
```

The scan marks every device advertising the Pybricks service as
`Pybricks hub` and prints the strongest one. Copy either form into
`config.json` → `controller.hub_name`:

```json
"controller": { "hub_name": "Chicken" }
```

or the address:

```json
"controller": { "hub_name": "D2:2C:9B:82:49:48" }
```

Use the **address** if two hubs have the same name; use the **name** if the
address changes between power cycles. `python controller.py --name "<address>"`
does the same without editing the file. If the hub is missing: press its centre
button to wake it, leave it on the Pybricks menu, and close the Pybricks app or
any other `controller.py` (only one BLE connection is allowed).

### Servo mapping

`config.json` → `servo` (measured on this arm, relative to the startup pose):

```json
"servo": {
  "base":    {"port": "E", "min_deg": -85.0,  "max_deg": 65.0,  "invert": false, "home_deg": 0.0},
  "elbow":   {"port": "C", "min_deg": -80.0,  "max_deg": 30.0,  "invert": false, "home_deg": 0.0},
  "gripper": {"port": "A", "min_deg": -148.0, "max_deg": 0.0,   "invert": false, "home_deg": 0.0}
}
```

The numbers came from the hub's motor readout:

| joint | position | motor deg | relative |
| --- | --- | ---: | ---: |
| base E | max left | 185 | -85 |
| | centre | 270 | 0 |
| | max right | 335 | +65 |
| elbow C | max down | 105 | -75 |
| | default | 180 | 0 |
| | max up | 250 | +70 |
| grip A | closed | 212 | -148 |
| | open | 360 | 0 |

`ZERO_AT_START = True` in `hub_main.py` makes the pose at program start
angle 0, so the relative column is what `config.json` uses. **Before starting
`controller.py`, put the arm in the startup pose: base centred, elbow at its
default height, gripper fully open.** If it starts anywhere else, every limit
is shifted and the gripper can be driven past its mechanical stop.

The logical range comes from `mapping.limits`; the motor range comes from
`min_deg`/`max_deg`. Base and elbow now map 1:1, so a logical degree is a motor
degree. `invert` mirrors the motor direction.

### Finding the servo limits

The values above are already in `config.json` and `hub_main.py`. To re-measure
after changing the mechanics:

1. Start the hub program with the arm in the **startup pose** (base centred,
   elbow default, gripper open). `ZERO_AT_START = True` makes that pose 0.
2. Run `python controller.py --angles` and move each joint slowly by hand
   (the motors are passive in this mode). Note the angle at both mechanical
   endpoints.
3. Put those numbers in `config.json` → `servo.<motor>.min_deg/max_deg`, and
   set `hub_main.py` → `BASE_LIMIT` / `ELBOW_LIMIT` / `GRIP_LIMIT` at least as
   wide as a safety backstop.
4. Run `python controller.py --check-servo`. It prints the mapping table,
   compiles `hub_main.py` for the hub (catching MicroPython syntax errors
   offline), and fails if a hub clamp is narrower than the configured range —
   this catches almost every typo without touching the robot.
5. Run the bridge once without `--home`, at a low `controller.speed_deg_s`,
   and check the direction. Set `invert: true` (or `*_REVERSED` on the hub) if a
   joint moves the wrong way. In `track_arm.py`, `i` and `o` flip base and
   up/down while it runs.

See §8 for the hardware details of `hub_main.py`.

## 8. Hub program

`hub_main.py` runs on the hub and is downloaded automatically by the bridge.
Ports: **A = gripper, C = elbow, E = base**.

It reads the laptop's bytes with `read_input_byte()` — Pybricks firmware has no
`sys.stdin`, so this is the only supported way to receive commands. The main
loop never blocks: it drains input, runs the latest target, and yields every
millisecond.

Key settings at the top of `hub_main.py`:

| Setting | Meaning |
| --- | --- |
| `ZERO_AT_START` | Current pose becomes angle 0 at program start (start centred / elbow default / gripper open) |
| `BASE_LIMIT`, `ELBOW_LIMIT`, `GRIP_LIMIT` | Hard safety clamp per motor |
| `HOME` | Angles used by the `H` command / `--home` |
| `HOME_SPEED`, `DEFAULT_SPEED`, `MAX_SPEED` | Motor speeds (deg/s) |
| `*_REVERSED` | Flip a motor that turns the wrong way |
| `DEADBAND_DEG` | Ignore target changes smaller than this |
| `WATCHDOG_MS` | Silence from the laptop before printing `LOST` once |

### Wire protocol

Tiny ASCII lines (no JSON parser needed on the hub):

```
laptop -> hub   J,<base>,<elbow>,<gripper>,<speed>   whole degrees, one BLE packet
                H          home
                S          stop and actively hold
                A          report angles
                P          ping

hub -> laptop   BOOT                            first line, printed before anything can fail
                READY,<base>,<elbow>,<gripper>   actual angles at startup
                ANGLES,<base>,<elbow>,<gripper>
                OK,<count> / OK,home / OK,stop   <count> increments every 10 J commands
                PONG,<ms>
                ERR,<message>
                LOST
                BYE
```

The bridge seeds its rate limiter from `READY`, so the first command moves
smoothly from wherever the arm actually is. It also counts `OK` replies: lots of
commands with no `OK` means the hub program is not reading its input, and it
prints a warning instead of failing silently.

`run_target(..., wait=False)` keeps each motor heading for its last target, and
`S` switches to `motor.hold()` (active hold). So if the laptop, camera or
Bluetooth disappears, the arm stays where it is instead of dropping; only `S`,
`H` or the end of the program change that.

## 9. Project files

| File | Purpose |
| --- | --- |
| `track_arm.py` | vision loop, CLI, keys, calibration + learning wiring |
| `pose_tracker.py` | MediaPipe pose + hand wrappers (Tasks API) |
| `arm_mapper.py` | landmark → joint math, calibration, learned-model hook, smoothing |
| `calibrate.py` | 3-step calibration state machine |
| `learning.py` | sample dataset, polynomial least-squares fit, model persistence |
| `train_model.py` | live supervised teaching + re-fit CLI |
| `controller.py` | laptop bridge: state → servo angles → BLE commands |
| `hub_main.py` | Pybricks program that runs on the SPIKE hub |
| `state_writer.py` | atomic single-file JSON writer with Windows retries |
| `hud.py` | skeleton + HUD + calibration overlay |
| `config.py` | defaults, partial-config merging, validation |
| `download_models.py` | download the `.task` models |
| `tests/test_core.py` | vision/math/config/state tests |
| `tests/test_teleop.py` | servo mapping, bridge hold/stale logic, learning tests |
| `tests/test_delegate.py` | GPU/CPU delegate choice and fallback tests |

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

## 10. Tuning

Everything lives in `config.json`; missing keys fall back to the defaults.

- **Too sensitive / twitchy?** raise `mapping.smoothing.min_cutoff` (smoother,
  slower) or lower `beta`; raise `mapping.deadband_deg`.
- **Base saturates too early?** lower `mapping.base_gain` (default 120) or
  calibrate.
- **Only part of the range is used?** calibrate — this is what it fixes.

### GPU vs CPU inference

`models.delegate` chooses MediaPipe's inference device:

| value | behavior |
| --- | --- |
| `cpu` | never touch the GPU (default) |
| `auto` | try GPU, fall back to CPU with a one-line notice |
| `gpu` | same fallback, but `--check-gpu` exits with code 1 if the GPU is unusable |

Override per run with `--gpu`, `--cpu` or `--delegate {auto,gpu,cpu}`. Probe it
without opening the camera:

```powershell
python track_arm.py --check-gpu     # or: --check-gpu --gpu
```

A failed GPU request never stops the program — teleoperation falls back to CPU
and says why. **On Windows the answer is usually "unavailable":** the official
`mediapipe` wheels are compiled with GPU support disabled, even on a machine
with a discrete NVIDIA GPU and current drivers. I verified this here with
mediapipe 1.3.0 / Python 3.14 and 0.10.35 / Python 3.12; both fail with
`ImageCloneCalculator: GPU processing is disabled in build flags` and
`InferenceCalculatorLiteRt was built without GPU support`. There is no setting
that turns an unsupported wheel into a GPU one.

If you specifically need GPU inference, the realistic options are:

- run the vision side under **Linux** (native or WSL2), where MediaPipe ships
  the GPU delegate. Under WSL2 the webcam must be attached with `usbipd` and
  EGL/OpenGL must work, so it is not a drop-in change;
- replace the pose stage with a **CUDA model** (for example YOLO11-pose via
  `ultralytics`/PyTorch). That uses a different landmark set, so the mapping
  and calibration have to be redone — treat it as a port, not a flag.

For teleoperation, CPU tuning is normally enough (the loop already runs around
25–30 FPS):

- **Hand model slow?** raise `models.hand_interval` (2 = measure grip every
  second frame) or use `--no-grip`; grip then holds its last value.
- **Frame preprocessing?** `models.inference_width: 0` (native) is fastest in
  my measurements: MediaPipe already resizes to its own fixed input, so scaling
  frames first only adds work (about 3 ms/frame at 720p). Set ~960 only if you
  use a 4K camera and want to cap the copy cost.
- **Want fewer frames?** `--frames N` stops a file run; the live loop is
  already source-limited at `camera.fps`.
- **Arm lags behind you?** raise `controller.speed_deg_s` and
  `controller.max_step_deg`, or lower `controller.rate_hz` if BLE is saturated.
- **Arm too fast/jerky?** lower `controller.speed_deg_s` and
  hub `DEFAULT_SPEED`; raise `DEADBAND_DEG`.
- **Learned model overfits a noisy spot?** raise `learning.ridge` (more
  smoothing) or lower `learning.degree`; add more samples at that pose.
- **Learning makes it worse?** delete `arm_model.json` and recalibrate. A
  common cause is teaching samples with the camera in a different position.

## 11. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `could not open the camera/video` | try `--camera 1`; close other apps using the webcam |
| `Pose model not found` | run `python download_models.py` |
| `models.delegate: "GPU"` still says CPU | expected on Windows: MediaPipe's wheels have no GPU delegate. Run `python track_arm.py --check-gpu`; use `auto`/`--cpu`, or see the GPU options in section 10 |
| MediaPipe crash while loading a DLL | use a Python 3.10–3.12 venv and reinstall `req.txt` |
| `NO ARM` in the HUD | step back so shoulder+elbow+wrist are visible; check `arm` is `auto` or the correct side |
| Base moves the wrong way | press `i`; with a learned model use `servo.base.invert` |
| Up/down moves the wrong way | press `o`; with a learned model use `servo.elbow.invert` |
| `grip: show your hand` | hold the open hand near the tracked wrist, palm toward the camera |
| `Searching for ... hub` then timeout | hub awake? Pybricks firmware? use `--name` with the advertised name; close the Pybricks IDE (only one BLE connection) |
| `bridge error: ... 0x81` / `GATT ... BUSY` | the hub's 512-byte input buffer is full, i.e. the hub program is not reading its input. Earlier versions crashed at startup on `StopWatch.start()` (no such method), which caused exactly this; the hub now prints `BOOT` first. Re-run the bridge so `hub_main.py` is re-downloaded, then check `BOOT`/`READY`/`ERR` in the output |
| `hub error: 'bytes' object has no attribute 'decode'` | older `hub_main.py` decoded a `bytearray`; this firmware build has no `bytes.decode`. Fixed: the reader builds each command with `chr()`. Re-run the bridge so the program is re-downloaded |
| `warning: hub input buffer is full (BUSY)` | the hub program is not reading input. Check that you see `BOOT`/`READY` and no `ERR` in the bridge output; re-run the bridge to re-download `hub_main.py`; verify motors on A/C/E |
| `warning: no OK from the hub` | commands are being accepted but not processed: the hub program stopped. Restart the bridge; if it repeats, lower `controller.rate_hz` |
| `no READY message` | hub program failed before `report_ready()`: look for `BOOT`, `ERR` in the bridge output; verify motors on A/C/E and a charged hub |
| Motor error on the hub | a motor is missing from the named port or the cable is loose |
| Arm slumps after the bridge exits | a clean exit stops the hub program and releases the motors; support the arm or set a safe `home_deg` before stopping. An unexpected disconnect keeps holding |
| `PermissionError`/state not updating | the writer now retries; pause OneDrive sync or move the project out of a synced folder. You can also point `output.path` **and** `controller.state_path` at a local folder, e.g. `C:/Users/you/AppData/Local/Temp/smart_hand/arm_state.json` |
| Model RMSE stays high | add samples across the *whole* range, not one spot; keep the camera still |

## 12. Safety

- Start with a low `controller.speed_deg_s` (150–200) and a small
  `servo` range until the directions are confirmed.
- Keep the hub's `*_LIMIT` values as a second, independent clamp.
- The bridge holds the last position on `tracked=false` and stops on stale
  state; the hub also holds its last target, so a lost camera does not make the
  arm fall.
- Test everything with `controller.py --dry-run` before connecting the robot.
- Do not power-cycle the hub mid-motion; stop the bridge first (it sends `S`).


---------------------------------------------------------------------------------------------------------------------------------------------------------------------
![Application screenshot](pic/IMG_20261220_162706.jpg)
![Application screenshot](pic/IMG_20261220_162734.jpg)

