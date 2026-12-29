#!/usr/bin/env python3
"""Detects objects and follows the motion of the sensor on consecutive Boreas scans.

cmake --preset release -DVR_PYTHON=ON && cmake --build --preset release -j4
PYTHONPATH=build/release/python python3 demo/python_example.py scan.bin scan.bin ...
"""

import sys
from pathlib import Path

import numpy as np
import voxelrake


def main() -> None:
    paths = [Path(name) for name in sys.argv[1:]]
    if not paths:
        sys.exit(__doc__)
    detector = voxelrake.ObjectDetector()
    odometry = voxelrake.Odometry()
    for path in paths:
        # One record: x, y, z, intensity, laser number, time. The file name is the time in us.
        records = np.fromfile(path, np.float32).reshape(-1, 6)
        points, times = records[:, :4].copy(), records[:, 5].copy()
        objects = detector.run(points)
        motion = odometry.run(points, (int(path.stem) - int(paths[0].stem)) * 1e-6, times)
        x, y, z = motion["pose"][:3, 3]
        print(f"{path.stem}: {len(objects['boxes'])} boxes, position {x:.2f} {y:.2f} {z:.2f} m")


if __name__ == "__main__":
    main()
