"""Download the MediaPipe .task models used by smart_hand.

    python download_models.py            # lite pose + hand (recommended)
    python download_models.py --pose full
    python download_models.py --force    # re-download

Models are stored in ./models/ and are ~5-8 MB each.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

POSE_MODELS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def download(url: str, dest: Path, force: bool = False) -> bool:
    if dest.exists() and not force:
        size = dest.stat().st_size
        if size > 1_000_000:
            print(f"  ok  {dest.name}  ({size / 1e6:.1f} MB, already present)")
            return True
        print(f"  ..  {dest.name} looks incomplete, re-downloading")

    print(f"  ->  {dest.name}")
    tmp = dest.with_name(dest.name + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "smart_hand/1"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r      {pct:5.1f}%  {done / 1e6:5.1f}/{total / 1e6:.1f} MB", end="")
        if total:
            print()
        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError("downloaded file is too small -- bad URL or no internet?")
        tmp.replace(dest)
        print(f"  ok  {dest.name}  ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"\n  !!  failed: {exc}")
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Download MediaPipe models for smart_hand")
    p.add_argument("--pose", choices=sorted(POSE_MODELS), default="lite")
    p.add_argument("--force", action="store_true", help="re-download even if present")
    args = p.parse_args(argv)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Models -> {MODEL_DIR}")

    ok = True
    ok &= download(POSE_MODELS[args.pose], MODEL_DIR / f"pose_landmarker_{args.pose}.task", args.force)
    ok &= download(HAND_URL, MODEL_DIR / "hand_landmarker.task", args.force)

    if not ok:
        print("\nSome downloads failed. Check your internet connection and retry.")
        return 1
    print("\nDone. Run: python track_arm.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
