"""Height above the ground of the detector, as in src/common/ground_math.hpp."""

import numpy as np

RINGS, SECTORS, RING_WIDTH = 7, 16, 15.0


def ground_height(record: dict, points: np.ndarray) -> np.ndarray:
    """`record` is one line of `detect`; `points` has the shape (n, 3)."""
    plane = np.array(record["ground"])
    height = points @ plane[:3] + plane[3]
    if "patches" not in record:
        return height
    x, y = points[:, 0], points[:, 1]
    ring = np.minimum((np.hypot(x, y) / RING_WIDTH).astype(int), RINGS - 1)
    steep = np.abs(y) > np.abs(x)
    major, minor = np.maximum(np.abs(x), np.abs(y)), np.minimum(np.abs(x), np.abs(y))
    sector = (x < 0) + 2 * (y < 0) + 4 * steep + 8 * (minor > 0.41421356 * major)
    a, b, c = np.array(record["patches"])[ring * SECTORS + sector].T
    return height - (a * x + b * y + c)


def sensor_height(record: dict) -> float:
    """Height of the sensor. The inner patches meet there, and the result is their median."""
    height = record["ground"][3]
    if "patches" in record:
        height -= float(np.median(np.array(record["patches"])[:SECTORS, 2]))
    return height
