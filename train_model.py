"""Teach the raw-pose -> joint mapping with live samples.

The vision pipeline normally uses the 2-point calibration (a straight line).
This tool lets you *teach* arbitrary points instead:

    raw camera feature  ->  joint value you type in

Every sample is stored in ``training_data.json`` and the model is re-fitted
(least squares, i.e. the cost is the squared error).  The more samples you add,
the lower the reported RMSE, and the better the arm follows your intent.

Usage
-----
    python train_model.py                 # live camera, key-driven teaching
    python train_model.py --joint grip    # start on the gripper joint
    python train_model.py --fit           # just re-fit from saved samples
    python train_model.py --list          # show dataset / model status

Teaching keys (preview window)
------------------------------
    1 / 2 / 3   select base / up-down / gripper
    s           capture the current human pose, then type the target value
    t           re-fit the model now
    q / Esc     quit (samples are saved)
"""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import sys
import time
from pathlib import Path

import cv2

from arm_mapper import ArmMapper, Calibration
from config import load_config, validate_config
from hud import draw
from learning import JOINT_KEYS, ArmModel, Dataset
from pose_tracker import DELEGATE_MODES, HandFrame, HandTracker, PoseTracker
from track_arm import open_source, resolve

BASE_DIR = Path(__file__).resolve().parent

JOINTS = {
    "1": ("base_deg", "base", "base"),
    "2": ("shoulder_deg", "up/down", "shoulder"),
    "3": ("grip_pct", "grip", "grip"),
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="train_model.py",
        description="Teach and re-train the raw-pose -> joint mapping",
    )
    p.add_argument("--config", default="config.json", help="config file")
    p.add_argument("--camera", type=int, default=None, help="camera index override")
    p.add_argument("--joint", choices=("base", "shoulder", "grip"), default="base",
                   help="joint to teach first")
    p.add_argument("--list", action="store_true", help="show dataset/model status and exit")
    p.add_argument("--fit", action="store_true", help="re-fit from saved samples and exit")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--delegate", choices=DELEGATE_MODES, default=None,
                   help="MediaPipe inference device (default: config, usually cpu)")
    g.add_argument("--gpu", dest="delegate", action="store_const", const="gpu",
                   help="shortcut for --delegate gpu")
    g.add_argument("--cpu", dest="delegate", action="store_const", const="cpu",
                   help="shortcut for --delegate cpu")
    return p.parse_args(argv)


def _key_for(name: str) -> str:
    for key, (joint, _label, short) in JOINTS.items():
        if short == name or joint == name:
            return key
    return "1"


# ---------------------------------------------------------------------------
# Fit / status modes
# ---------------------------------------------------------------------------
def fit_now(cfg: dict, verbose: bool = True) -> str:
    learn = cfg["learning"]
    dataset = Dataset(resolve(learn["data"]))
    model = ArmModel(resolve(learn["model"]))
    report = model.train_and_save(
        dataset,
        ridge=float(learn["ridge"]),
        degree=learn["degree"],
        min_samples=int(learn["min_samples"]),
    )
    dataset.save()

    if verbose:
        print(f"samples: {dataset.counts()}  (total {dataset.total()})")
        for key in JOINT_KEYS:
            info = report.get(key, {})
            if info.get("trained"):
                print(f"  {key:14s} n={info['n']:3d}  rmse={info['rmse']:6.2f}  targets={info['targets']}")
            else:
                print(f"  {key:14s} n={info.get('n', 0):3d}  not trained ({info.get('reason', '?')})")
    trained = [k for k, v in report.items() if v.get("trained")]
    if not trained:
        return "not enough data to train"
    parts = [f"{k} {v['rmse']:.2f}" for k, v in report.items() if v.get("trained")]
    return "trained, RMSE " + ", ".join(parts)


def show_status(cfg: dict) -> int:
    learn = cfg["learning"]
    dataset = Dataset(resolve(learn["data"]))
    model = ArmModel(resolve(learn["model"]))
    print(f"data : {resolve(learn['data'])}")
    for key, count in dataset.counts().items():
        print(f"  {key:14s} {count:3d} samples")
    print(f"model: {resolve(learn['model'])}  ({'active' if model.active() else 'not trained'})")
    for key, value in model.rmse().items():
        n = model.fits[key].n
        print(f"  {key:14s} rmse={value:6.2f}  n={n}")
    return 0


# ---------------------------------------------------------------------------
# Live teaching
# ---------------------------------------------------------------------------
def run_live(args: argparse.Namespace, cfg: dict) -> int:
    learn = cfg["learning"]
    cam = cfg["camera"]
    mirror = bool(cam["mirror"])
    grip_enabled = bool(cfg["tracking"]["grip"])

    cam_args = argparse.Namespace(video=None, camera=args.camera, width=None, height=None)
    cap, _is_file, _fps = open_source(cam_args, cfg)
    if not cap.isOpened():
        cap.release()
        print("ERROR: could not open the camera. Try --camera 1", file=sys.stderr)
        return 2

    pose_tracker = PoseTracker(
        resolve(cfg["models"]["pose"]),
        confidence=float(cfg["models"]["pose_confidence"]),
        delegate=str(getattr(args, "delegate", None) or cfg["models"]["delegate"]),
    )
    hand_tracker = None
    if grip_enabled:
        hand_tracker = HandTracker(
            resolve(cfg["models"]["hand"]),
            confidence=float(cfg["models"]["hand_confidence"]),
            delegate=str(getattr(args, "delegate", None) or cfg["models"]["delegate"]),
        )

    dataset = Dataset(resolve(learn["data"]))
    model = ArmModel(resolve(learn["model"]))
    cal = Calibration(resolve(cfg["calibration"]["path"]))
    mapper = ArmMapper(cfg, cal, model)

    selected = _key_for(args.joint)
    inference_width = int(cfg["models"].get("inference_width", 0) or 0)
    hand_interval = max(1, int(cfg["models"].get("hand_interval", 1) or 1))
    last_hands: list[HandFrame] = []
    limits = cfg["mapping"]["limits"]

    print("smart_hand trainer")
    print(f"  samples: {dataset.counts()} (total {dataset.total()})")
    print(f"  model  : {'active' if model.active() else 'not trained'}")
    print("  1 base   2 up/down   3 grip   s capture   t train   q quit")

    cv2.namedWindow("smart_hand train", cv2.WINDOW_NORMAL)
    t_prev = time.monotonic()
    fps = 0.0
    toast = ""
    toast_until = 0.0
    frame_i = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("WARNING: empty camera frame", file=sys.stderr)
                time.sleep(0.05)
                continue
            now = time.monotonic()
            if mirror:
                frame = cv2.flip(frame, 1)

            infer = frame
            if inference_width and frame.shape[1] > inference_width:
                scale = inference_width / float(frame.shape[1])
                infer = cv2.resize(
                    frame,
                    (inference_width, max(1, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            rgb = cv2.cvtColor(infer, cv2.COLOR_BGR2RGB)
            ts = int(now * 1000)
            pose = pose_tracker.detect(rgb, ts)
            hands: list[HandFrame] = []
            if hand_tracker is not None and pose is not None:
                if frame_i % hand_interval == 0 or not last_hands:
                    hands = hand_tracker.detect(rgb, ts)
                    last_hands = hands
                else:
                    hands = last_hands

            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps else 1.0 / dt

            result = mapper.update(pose, hands, frame.shape, now=now, fps=fps)
            raw = mapper.raw(pose, hands, frame.shape)

            view = draw(
                frame,
                result,
                fps=fps,
                requested_arm=mapper.requested_arm,
                paused=False,
                grip_enabled=grip_enabled,
                show_help=False,
                limits=limits,
            )
            _draw_teacher(view, result, raw, dataset, selected, toast if now < toast_until else "")
            cv2.imshow("smart_hand train", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3")):
                selected = chr(key)
                toast, toast_until = f"Teaching {JOINTS[selected][1]}", now + 1.5
            elif key == ord("t"):
                message = fit_now(cfg, verbose=False)
                model = ArmModel(resolve(learn["model"]))
                mapper.set_model(model)
                toast, toast_until = message, now + 4.0
                print(message)
            elif key == ord("s"):
                message = _capture(dataset, model, mapper, raw, selected, limits, cfg)
                toast, toast_until = message, now + 4.0
                mapper.set_model(model)

            frame_i += 1
    except KeyboardInterrupt:
        print("\ntrainer stopped by user")
    finally:
        dataset.save()
        if dataset.total() > 0:
            message = fit_now(cfg, verbose=False)
            print("final:", message)
        cap.release()
        pose_tracker.close()
        if hand_tracker is not None:
            hand_tracker.close()
        cv2.destroyAllWindows()
    return 0


def _capture(
    dataset: Dataset,
    model: ArmModel,
    mapper: ArmMapper,
    raw,
    selected: str,
    limits: dict,
    cfg: dict,
) -> str:
    joint_key, label, _short = JOINTS[selected]
    if not raw.valid:
        return "No arm detected - step back so shoulder, elbow and wrist are visible"
    if joint_key == "grip_pct" and not raw.grip_ok:
        return "Grip not visible - hold your open hand near the tracked wrist"

    value = float(getattr(raw.joints, joint_key))
    lo, hi = (float(limits[joint_key][0]), float(limits[joint_key][1]))
    encoded = "ratio" if joint_key == "grip_pct" else "deg"
    print()
    print(f"[{label}] raw {value:+.3f} {encoded}")
    try:
        typed = input(f"  target {label} ({lo:g}..{hi:g}, Enter = cancel): ").strip()
    except EOFError:
        typed = ""
    if not typed:
        return "Capture cancelled"
    try:
        target = float(typed)
    except ValueError:
        return "Target must be a number"
    if not lo <= target <= hi:
        return f"Target must be inside {lo:g}..{hi:g}"

    # You type the value you want to see in the HUD ("out"). The model is
    # trained in un-inverted space, so mirror it back when invert is on.
    stored = mapper.cal.invert_joint(joint_key, target, limits)
    action = dataset.add(joint_key, value, stored, tol=1.0)
    dataset.save()
    counts = dataset.counts()
    print(f"  {action}: {joint_key} -> {stored:g}   (now {counts[joint_key]} samples)")
    if abs(stored - target) > 1e-6:
        print(f"  note: invert is on for {label}; storing the mirrored value {stored:g}")

    learn = cfg["learning"]
    if counts[joint_key] >= int(learn["min_samples"]):
        model.train_and_save(
            dataset,
            ridge=float(learn["ridge"]),
            degree=learn["degree"],
            min_samples=int(learn["min_samples"]),
        )
        mapper.set_model(model)
        rmse = model.rmse().get(joint_key)
        return f"Added {label} | RMSE {rmse}" if rmse is not None else f"Added {label}"
    return f"Added {label} sample ({counts[joint_key]}/{int(learn['min_samples'])})"


def _draw_teacher(frame, result, raw, dataset, selected: str, toast: str) -> None:
    h, w = frame.shape[:2]
    s = max(0.55, min(1.6, h / 720.0))

    def text(msg: str, x: int, y: int, scale: float, color: tuple[int, int, int]) -> None:
        cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    joint_key, label, _short = JOINTS[selected]
    value = float(getattr(result.joints, joint_key))
    raw_value = float(getattr(raw.joints, joint_key)) if raw.valid else float("nan")
    counts = dataset.counts()

    text(f"TEACH {label.upper()}", int(14 * s), int(34 * s), 0.7 * s, (80, 220, 120))
    text(f"out {value:+7.1f}   raw {raw_value:+.3f}", int(14 * s), int(62 * s), 0.5 * s, (240, 240, 240))
    text(
        f"samples  base {counts['base_deg']}  up/dn {counts['shoulder_deg']}  grip {counts['grip_pct']}",
        int(14 * s),
        int(86 * s),
        0.45 * s,
        (150, 150, 150),
    )
    text(
        "1 base   2 up/down   3 grip   s capture+teach   t retrain   q quit",
        int(14 * s),
        h - int(14 * s),
        0.42 * s,
        (150, 150, 150),
    )
    if toast:
        tw = int(len(toast) * 9 * s) + int(24 * s)
        x = max(8, (w - tw) // 2)
        y = int(112 * s)
        cv2.rectangle(frame, (x, y), (x + tw, y + int(34 * s)), (20, 20, 20), -1)
        text(toast, x + int(12 * s), y + int(24 * s), 0.5 * s, (255, 210, 80))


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
    if not cfg["learning"].get("enabled", True):
        print("ERROR: learning.enabled is false in config.json", file=sys.stderr)
        return 2
    if args.list:
        return show_status(cfg)
    if args.fit:
        print(fit_now(cfg))
        return 0
    return run_live(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
