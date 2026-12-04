"""Command line JSON input and output."""

import argparse
import json
from pathlib import Path
import sys

from .solver import CalibrationError, calibrate


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit sensor extrinsics from matched measurements or a rectangular target")
    parser.add_argument("input", type=Path, help="JSON calibration request")
    parser.add_argument("-o", "--output", type=Path, help="write result JSON (default: stdout)")
    parser.add_argument("--display-pcd", action="store_true", help="inspect the calibrated target in Open3D")
    parser.add_argument("--display-image", action="store_true", help="inspect the rectified camera overlay in Open3D")
    parser.add_argument("--export-scene", type=Path, help="write Open3D point clouds and board edge sets as PLY")
    args = parser.parse_args(argv)
    try:
        scenes = []
        viewer = args.display_pcd or args.display_image or args.export_scene
        result = calibrate(json.loads(args.input.read_text()), base_dir=args.input.parent,
                           inspect_target=scenes.append if viewer else None)
        if viewer:
            from .viewer import inspect_scene
            inspect_scene(scenes[0], args.display_pcd, args.display_image, args.export_scene)
        serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(serialized)
        else:
            sys.stdout.write(serialized)
    except (OSError, ValueError, CalibrationError) as exc:
        parser.exit(2, f"calibrate-sensors: {exc}\n")
    return 0
