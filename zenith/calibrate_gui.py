"""Run the existing camera calibration workflow for the desktop application."""

import argparse
from pathlib import Path
import sys

from .pose_recognition import GestureRecogniser


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    try:
        tracker = GestureRecogniser(args.model, args.camera)
        try:
            if not tracker.calibrate():
                print("Calibration cancelled; the existing file was not changed.")
                return 2
            tracker.save_calibration(args.calibration)
            print(f"Calibration saved to {args.calibration}")
        finally:
            tracker.close()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
