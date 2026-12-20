"""smart_hand -- live arm tracking for the LEGO SPIKE teleoperation arm.

    python track_arm.py                 # webcam, live preview + arm_state.json
    python track_arm.py --calibrate     # start with the calibration prompts
    python track_arm.py --simulate      # no camera: fake joints, for testing the hub bridge
    python track_arm.py --video clip.mp4 --no-display --frames 300

Keys (preview window):
    c  calibrate           m  mapping mode (hand / arm)
    a  cycle arm (auto)     p  pause output
    r  reset filters        t  retrain the learned model
    i  invert base          o  invert up/down
    q  quit
"""

from __future__ import annotations

import os

# Quiet MediaPipe/LiteRT's C++ logging before it is imported (best effort).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import math
import sys
import time
from pathlib import Path

import cv2

from arm_mapper import ArmMapper, Calibration, Joints, MappingResult, RawResult
from calibrate import BASE, GRIP, SHOULDER, Calibrator
from config import load_config, validate_config
from hud import draw
from learning import ArmModel, Dataset
from pose_tracker import (
    DELEGATE_MODES,
    HandFrame,
    HandTracker,
    PoseTracker,
    delegate_banner,
    gpu_status,
    reset_delegate_cache,
)
from state_writer import StateWriter

BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="track_arm.py",
        description="Track your arm with OpenCV and write its position to arm_state.json",
    )
    p.add_argument("--config", default="config.json", help="config file (default: config.json)")
    p.add_argument("--camera", type=int, default=None, help="camera index (overrides config)")
    p.add_argument("--video", default=None, help="read a video file instead of the camera")
    p.add_argument("--width", type=int, default=None, help="capture width override")
    p.add_argument("--height", type=int, default=None, help="capture height override")
    p.add_argument("--out", default=None, help="state file path (overrides config)")
    p.add_argument("--pose-model", default=None, help="pose .task model path")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--delegate", choices=DELEGATE_MODES, default=None,
                   help="MediaPipe inference device (default: config, usually cpu)")
    g.add_argument("--gpu", dest="delegate", action="store_const", const="gpu",
                   help="shortcut for --delegate gpu")
    g.add_argument("--cpu", dest="delegate", action="store_const", const="cpu",
                   help="shortcut for --delegate cpu")
    p.add_argument("--check-gpu", action="store_true",
                   help="probe the GPU delegate and exit (no camera)")
    p.add_argument("--no-display", action="store_true", help="run without a preview window")
    p.add_argument("--no-grip", action="store_true", help="skip the hand model (grip stays 0)")
    p.add_argument("--calibrate", action="store_true", help="start calibration immediately")
    p.add_argument("--no-learning", action="store_true", help="ignore the trained model")
    p.add_argument("--simulate", action="store_true", help="write synthetic joints, no camera")
    p.add_argument("--seconds", type=float, default=30.0, help="simulate duration (default 30)")
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run forever)")
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                   help="mirror the camera image (selfie view)")
    return p.parse_args(argv)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else BASE_DIR / path


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def open_source(args: argparse.Namespace, cfg: dict) -> tuple[cv2.VideoCapture, bool, float]:
    cam = cfg["camera"]
    if args.video:
        cap = cv2.VideoCapture(str(resolve(args.video)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
        if fps > 240 or fps <= 1:
            fps = 30.0
        return cap, True, fps

    index = int(args.camera if args.camera is not None else cam["index"])
    backend = str(cam.get("backend", "dshow")).lower()
    api = cv2.CAP_DSHOW if (backend == "dshow" and sys.platform == "win32") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width or cam["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height or cam["height"]))
    cap.set(cv2.CAP_PROP_FPS, float(cam["fps"]))
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass
    return cap, False, float(cam["fps"])


# ---------------------------------------------------------------------------
# State document
# ---------------------------------------------------------------------------
def build_payload(
    result: MappingResult,
    seq: int,
    cfg: dict,
    *,
    source: str,
    paused: bool,
    calibrating: bool,
    alive: bool = True,
    learning: dict | None = None,
) -> dict:
    limits = cfg["mapping"]["limits"]
    raw = result.raw
    return {
        "schema": "smart_hand/1",
        "seq": int(seq),
        "time": {"unix": round(time.time(), 3), "mono_ms": int(time.monotonic() * 1000)},
        "source": source,
        "alive": bool(alive),
        "tracked": bool(result.tracked) and not paused and bool(alive),
        "paused": bool(paused),
        "calibrating": bool(calibrating),
        "stale_ms": int(result.stale_ms),
        "arm": {
            "side": raw.side,
            "requested": str(cfg["tracking"]["arm"]),
            "mode": result.mode,
        },
        "joints": result.joints.as_dict(),
        "raw": {
            **raw.joints.as_dict(),
            "confidence": round(float(raw.confidence), 3),
            "grip_ok": bool(raw.grip_ok),
        },
        "limits": {k: [float(v[0]), float(v[1])] for k, v in limits.items()},
        "learning": learning or {},
        "fps": round(float(result.fps), 1),
    }


# ---------------------------------------------------------------------------
# Live / video loop
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace, cfg: dict) -> int:
    cam = cfg["camera"]
    use_display = bool(cfg["display"]["enabled"]) and not args.no_display
    mirror = bool(cam["mirror"]) if args.mirror is None else bool(args.mirror)
    grip_enabled = bool(cfg["tracking"]["grip"]) and not args.no_grip

    cap, is_file, source_fps = open_source(args, cfg)
    if not cap.isOpened():
        cap.release()
        if args.video:
            print(f"ERROR: could not open video file: {resolve(args.video)}", file=sys.stderr)
        else:
            print("ERROR: could not open the camera.", file=sys.stderr)
            print("Try: python track_arm.py --camera 1", file=sys.stderr)
        return 2

    pose_model = resolve(args.pose_model or cfg["models"]["pose"])
    hand_model = resolve(cfg["models"]["hand"])
    delegate = str(getattr(args, "delegate", None) or cfg["models"]["delegate"])

    print(f"smart_hand: pose model  {pose_model}")
    pose_tracker = PoseTracker(
        pose_model,
        confidence=float(cfg["models"]["pose_confidence"]),
        delegate=delegate,
    )
    hand_tracker: HandTracker | None = None
    if grip_enabled:
        print(f"smart_hand: hand model  {hand_model}")
        hand_tracker = HandTracker(
            hand_model,
            confidence=float(cfg["models"]["hand_confidence"]),
            delegate=delegate,
        )
    print(f"smart_hand: {delegate_banner(pose_tracker, hand_tracker)}")

    cal = Calibration(resolve(cfg["calibration"]["path"]))
    learn_cfg = cfg["learning"]
    learning_enabled = bool(learn_cfg.get("enabled", True)) and not args.no_learning
    dataset: Dataset | None = None
    model: ArmModel | None = None
    if learning_enabled:
        dataset = Dataset(resolve(learn_cfg["data"]))
        model = ArmModel(resolve(learn_cfg["model"]))
    mapper = ArmMapper(cfg, cal, model)
    calibrator = Calibrator(
        prep_s=float(cfg["calibration"]["prep_s"]),
        sweep_s=float(cfg["calibration"]["sweep_s"]),
    )
    if args.calibrate:
        calibrator.start(time.monotonic())

    out_path = resolve(args.out or cfg["output"]["path"])
    writer = StateWriter(
        out_path,
        write_hz=float(cfg["output"]["write_hz"]),
        pretty=bool(cfg["output"]["pretty"]),
    )
    print(f"smart_hand: state file  {out_path}")
    print(f"smart_hand: mode={mapper.mode} arm={mapper.requested_arm} mirror={mirror} grip={grip_enabled}")
    if model is not None:
        state = "active" if model.active() else "not trained (using calibration)"
        print(f"smart_hand: model {state}  {resolve(learn_cfg['model'])}")

    source = "video" if is_file else "camera"
    t0 = time.monotonic()
    t_prev = t0
    frame_i = 0
    seq = 0
    fps = 0.0
    inference_width = int(cfg["models"].get("inference_width", 0) or 0)
    hand_interval = max(1, int(cfg["models"].get("hand_interval", 1) or 1))
    last_hands: list[HandFrame] = []
    fps_hist: list[float] = []
    paused = False
    toast = ""
    toast_until = 0.0
    message_until = 0.0
    calib_applied = False
    calib_status = None
    last_result = mapper.update(None, None, (720, 1280, 3), now=time.monotonic())

    if use_display:
        cv2.namedWindow("smart_hand", cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_file:
                    break
                print("WARNING: empty camera frame, retrying...", file=sys.stderr)
                time.sleep(0.05)
                continue

            now = time.monotonic()
            if mirror:
                frame = cv2.flip(frame, 1)

            if is_file:
                ts = int(frame_i * 1000.0 / max(source_fps, 1.0))
            else:
                ts = int((now - t0) * 1000.0)

            infer_frame = frame
            if inference_width and frame.shape[1] > inference_width:
                scale = inference_width / float(frame.shape[1])
                infer_frame = cv2.resize(
                    frame,
                    (inference_width, max(1, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
            pose = pose_tracker.detect(rgb, ts)
            hands: list[HandFrame] = []
            if hand_tracker and pose is not None:
                if frame_i % hand_interval == 0 or not last_hands:
                    hands = hand_tracker.detect(rgb, ts)
                    last_hands = hands
                else:
                    hands = last_hands

            # fps (smoothed over the last 30 frames)
            if frame_i > 0:
                dt = max(1e-4, now - t_prev)
                fps_hist.append(1.0 / dt)
                if len(fps_hist) > 30:
                    fps_hist.pop(0)
                fps = sum(fps_hist) / len(fps_hist)
            t_prev = now

            if paused:
                result = last_result
            else:
                result = mapper.update(pose, hands, frame.shape, now=now, fps=fps)
                last_result = result

            if calibrator.active:
                calib_applied = False
                raw = mapper.raw(pose, hands, frame.shape)
                calib_status = calibrator.update(now, raw)

            if calibrator.finished and not calib_applied:
                okey, messages = calibrator.apply(cal, mapper.mode)
                calib_applied = True
                print("calibration:", *messages, sep="\n  ")

                extra = ""
                if dataset is not None and model is not None and learn_cfg.get("auto_capture", True):
                    added = _capture_training_samples(dataset, calibrator, cal, mapper.mode, cfg)
                    if added:
                        dataset.save()
                        extra = f"  |  {added} samples"
                        if learn_cfg.get("auto_train", True):
                            extra += "  |  " + _train_model(dataset, model, cfg)
                            mapper.set_model(model)
                mapper.reset()
                message_until = now + 6.0
                toast = ("Calibration saved" if okey else "Calibration incomplete") + extra
                toast_until = now + 4.0

            seq += 1
            writer.write(
                build_payload(
                    result,
                    seq,
                    cfg,
                    source=source,
                    paused=paused,
                    calibrating=calibrator.active,
                    learning=model.status() if model is not None else None,
                )
            )

            if use_display:
                show_calib = calib_status if calibrator.active else (
                    calibrator if now < message_until else None
                )
                view = draw(
                    frame,
                    result,
                    fps=fps,
                    requested_arm=mapper.requested_arm,
                    paused=paused,
                    grip_enabled=grip_enabled,
                    calib=show_calib,
                    toast=toast if now < toast_until else "",
                    limits=cfg["mapping"]["limits"],
                )
                cv2.imshow("smart_hand", view)
                key = cv2.waitKey(1) & 0xFF
                if key != 0xFF:
                    if key == ord("p"):
                        paused = not paused
                        action = "Output paused" if paused else "Output running"
                    else:
                        action = _handle_key(
                            key, mapper, calibrator, cal, now, dataset, model, cfg
                        )
                        if action == "quit":
                            break
                    if action:
                        toast, toast_until = action, now + 2.5

            frame_i += 1
            if args.frames and frame_i >= args.frames:
                break

    except KeyboardInterrupt:
        print("\nsmart_hand: stopped by user")
    finally:
        try:
            final = build_payload(
                last_result,
                seq + 1,
                cfg,
                source=source,
                paused=paused,
                calibrating=False,
                alive=False,
                learning=model.status() if model is not None else None,
            )
            final["tracked"] = False
            writer.write(final, force=True)
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            print(f"warning: final state write failed: {exc}", file=sys.stderr)
        cap.release()
        pose_tracker.close()
        if hand_tracker:
            hand_tracker.close()
        if use_display:
            cv2.destroyAllWindows()

    print(f"smart_hand: {seq} frames, state -> {out_path}")
    return 0


def _capture_training_samples(
    dataset: Dataset,
    calibrator: Calibrator,
    cal: Calibration,
    mode: str,
    cfg: dict,
) -> int:
    """Turn the just-captured calibration sweeps into regression samples.

    The target for each raw reading comes from the *saved* calibration, with
    direction inversion left out: the model learns the plain curve and the
    invert keys are applied after prediction (see ``ArmMapper.map_raw``).
    """
    learn_cfg = cfg["learning"]
    limits = cfg["mapping"]["limits"]
    count = int(learn_cfg["samples_per_sweep"])
    tol = float(learn_cfg["merge_tol_deg"])
    cap = int(learn_cfg["max_samples_per_joint"])
    captured = calibrator.samples()

    def target_for(key: str, raw_value: float) -> float:
        probe = Joints()
        setattr(probe, key, float(raw_value))
        mapped = cal.map_joints(mode, probe, limits, apply_invert=False)
        return float(getattr(mapped, key))

    added = 0
    for key, phase in (("base_deg", BASE), ("shoulder_deg", SHOULDER), ("grip_pct", GRIP)):
        values = captured.get(phase, [])
        if len(values) < 10:
            continue
        added += dataset.add_sweep(
            key,
            values,
            lambda raw, k=key: target_for(k, raw),
            count=count,
            tol=tol,
            max_samples=cap,
        )
    return added


def _train_model(dataset: Dataset, model: ArmModel, cfg: dict) -> str:
    learn_cfg = cfg["learning"]
    report = model.train_and_save(
        dataset,
        ridge=float(learn_cfg["ridge"]),
        degree=learn_cfg["degree"],
        min_samples=int(learn_cfg["min_samples"]),
    )
    dataset.save()
    trained = {k: v for k, v in report.items() if v.get("trained")}
    if not trained:
        return "not enough spread to train yet"
    parts = [f"{k.replace('_deg', '').replace('_pct', '')} {v['rmse']:.1f}" for k, v in trained.items()]
    return "model trained, RMSE " + " / ".join(parts)


def _handle_key(
    key: int,
    mapper: ArmMapper,
    calibrator: Calibrator,
    cal: Calibration,
    now: float,
    dataset: Dataset | None = None,
    model: ArmModel | None = None,
    cfg: dict | None = None,
) -> str | None:
    if key in (ord("q"), 27):
        return "quit"
    if key == ord("c"):
        if calibrator.active:
            calibrator.cancel()
            return "Calibration cancelled"
        calibrator.start(now)
        mapper.reset()
        return "Calibration started"
    if key == ord("m"):
        return f"Mapping mode: {mapper.toggle_mode()}"
    if key == ord("a"):
        return f"Arm: {mapper.cycle_arm()}"
    if key == ord("r"):
        mapper.reset()
        return "Filters reset"
    if key == ord("i"):
        return f"Base inverted: {cal.toggle_invert('base')}"
    if key == ord("o"):
        return f"Up/down inverted: {cal.toggle_invert('shoulder')}"
    if key == ord("t"):
        if dataset is None or model is None or cfg is None:
            return "Learning is disabled"
        message = _train_model(dataset, model, cfg)
        mapper.set_model(model)
        return message
    return None


# ---------------------------------------------------------------------------
# Simulator (no camera, for testing the SPIKE bridge)
# ---------------------------------------------------------------------------
def run_sim(args: argparse.Namespace, cfg: dict) -> int:
    out_path = resolve(args.out or cfg["output"]["path"])
    writer = StateWriter(
        out_path,
        write_hz=float(cfg["output"]["write_hz"]),
        pretty=bool(cfg["output"]["pretty"]),
    )
    print(f"smart_hand: SIMULATED joints -> {out_path}")
    print("Ctrl+C to stop.")
    t0 = time.monotonic()
    seq = 0
    last_result: MappingResult | None = None
    try:
        while True:
            now = time.monotonic()
            t = now - t0
            if t >= args.seconds:
                break
            joints = Joints(
                base_deg=60.0 * math.sin(t * 0.6),
                shoulder_deg=30.0 + 45.0 * math.sin(t * 0.9 + 1.0),
                grip_pct=50.0 + 50.0 * math.sin(t * 1.4),
            )
            raw = RawResult(
                joints=joints,
                mp_side="right",
                side="right",
                confidence=1.0,
                grip_ok=True,
                valid=True,
                reason="simulated",
            )
            result = MappingResult(
                joints=joints, raw=raw, tracked=True, stale_ms=0, mode="sim", fps=30.0
            )
            seq += 1
            writer.write(
                build_payload(
                    result,
                    seq,
                    cfg,
                    source="simulate",
                    paused=False,
                    calibrating=False,
                )
            )
            last_result = result
            time.sleep(1.0 / max(1.0, float(cfg["output"]["write_hz"])))
    except KeyboardInterrupt:
        pass
    finally:
        if last_result is not None:
            writer.write(
                build_payload(
                    last_result,
                    seq + 1,
                    cfg,
                    source="simulate",
                    paused=False,
                    calibrating=False,
                    alive=False,
                ),
                force=True,
            )
    print(f"smart_hand: simulated {seq} updates")
    return 0


# ---------------------------------------------------------------------------
def check_gpu(cfg: dict, requested: str) -> int:
    """Probe MediaPipe's GPU delegate without opening the camera."""
    import mediapipe as mp

    pose_model = resolve(cfg["models"]["pose"])
    print(f"mediapipe {mp.__version__}")
    print(f"requested delegate: {requested}")

    reset_delegate_cache()
    try:
        tracker = PoseTracker(
            pose_model,
            confidence=float(cfg["models"]["pose_confidence"]),
            delegate="gpu",
        )
    except Exception as exc:  # noqa: BLE001 - diagnostic should always answer
        print(f"GPU delegate: FAILED - {exc}")
        return 1
    tracker.close()
    ok, reason = gpu_status()
    print("GPU delegate: available" if ok else f"GPU delegate: unavailable - {reason}")

    try:
        cpu = PoseTracker(
            pose_model,
            confidence=float(cfg["models"]["pose_confidence"]),
            delegate="cpu",
        )
        cpu.close()
    except Exception as exc:  # noqa: BLE001
        print(f"CPU delegate: FAILED - {exc}")
        return 1
    print("CPU delegate: available")

    if ok:
        print("\nRun with:  python track_arm.py --gpu")
        return 0
    if requested == "gpu":
        print("\nThis MediaPipe build cannot use the GPU. Use --cpu, or 'auto' to fall back silently.")
        return 1
    print(f"\n'{requested}' mode does not need the GPU; nothing to fix.")
    return 0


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
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    requested = str(getattr(args, "delegate", None) or cfg["models"]["delegate"])
    if args.check_gpu:
        return check_gpu(cfg, requested)

    if args.simulate:
        return run_sim(args, cfg)
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
