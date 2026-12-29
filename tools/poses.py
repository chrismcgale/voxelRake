"""Reads the reference poses of a Boreas drive (applanix/lidar_poses.csv)."""

import csv
from pathlib import Path

import numpy as np


def rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """From the sensor to east, north, up: C1(roll) C2(pitch) C3(yaw), section 6 of the paper."""
    (cr, cp, cy), (sr, sp, sy) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    about_x = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    about_y = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    about_z = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    return about_x @ about_y @ about_z


def read_poses(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Time in microseconds to rotation and position. Rows that are not finite are left out."""
    poses = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            values = [
                float(row[k])
                for k in ("roll", "pitch", "heading", "easting", "northing", "altitude")
            ]
            if np.isfinite(values).all():
                poses[int(row["GPSTime"])] = (rotation(*values[:3]), np.array(values[3:]))
    return poses
