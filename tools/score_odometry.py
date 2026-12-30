#!/usr/bin/env python3
"""Compares the output of `odometry` with the reference poses of a Boreas drive.

    tools/score_odometry.py lidar_poses.csv result.jsonl [result.jsonl ...]

Relative error: for each pair of scans that are 10, 20 or 50 m apart on the reference path, the
difference between the two motions, as a share of the distance (translation) and in degrees for each
100 m (rotation). A drive of more than 100 m also gets the mean over all pairs that are 100, 200,
... 800 m apart, as in the KITTI benchmark. The data is not KITTI, so do not compare with its table.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from poses import read_poses

DISTANCES = (10, 20, 50)
LONG_DISTANCES = range(100, 801, 100)


def as_matrix(rotation: np.ndarray, position: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    return pose


def angle(rotation: np.ndarray) -> float:
    """Radians. The sine form stays accurate for small angles."""
    axis = rotation - rotation.T
    return float(np.arctan2(np.linalg.norm(axis) / np.sqrt(8), (np.trace(rotation) - 1) / 2))


def score(poses: dict, path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    found = [np.vstack([np.reshape(row["pose"], (3, 4)), [0, 0, 0, 1]]) for row in rows]
    truth = [as_matrix(*poses[int(row["scan"])]) for row in rows]
    steps = [np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(truth, truth[1:], strict=False)]
    along = np.concatenate([[0], np.cumsum(steps)])
    result = {
        "scans": len(rows),
        "distance_m": round(float(along[-1]), 1),
        "not_tracked": sum(not row["tracked"] for row in rows),
        "coarse": sum(row.get("coarse", False) for row in rows),
        "restarted": sum(row.get("restarted", False) for row in rows),
    }
    long_shifts, long_turns = [], []
    for distance in (*DISTANCES, *LONG_DISTANCES):
        shifts, turns = [], []
        for i in range(len(rows)):
            j = int(np.searchsorted(along, along[i] + distance))
            if j == len(rows):
                break
            error = np.linalg.inv(np.linalg.inv(truth[i]) @ truth[j]) @ (
                np.linalg.inv(found[i]) @ found[j]
            )
            length = along[j] - along[i]
            shifts.append(100 * np.linalg.norm(error[:3, 3]) / length)
            turns.append(np.degrees(angle(error[:3, :3])) / length * 100)
        if distance in LONG_DISTANCES:
            long_shifts += shifts
            long_turns += turns
        elif shifts:
            result[f"{distance}m"] = {
                "pairs": len(shifts),
                "shift_percent": round(float(np.mean(shifts)), 3),
                "turn_deg_per_100m": round(float(np.mean(turns)), 3),
            }
    if long_shifts:
        result["100_to_800m"] = {
            "pairs": len(long_shifts),
            "shift_percent": round(float(np.mean(long_shifts)), 3),
            "turn_deg_per_100m": round(float(np.mean(long_turns)), 3),
        }
    end = np.linalg.inv(np.linalg.inv(truth[0]) @ truth[-1]) @ (np.linalg.inv(found[0]) @ found[-1])
    result["end_error_m"] = round(float(np.linalg.norm(end[:3, 3])), 3)
    # Position error after each scan, when the first poses are put on each other.
    errors = [
        np.linalg.norm((np.linalg.inv(found[0]) @ f)[:3, 3] - (np.linalg.inv(truth[0]) @ t)[:3, 3])
        for f, t in zip(found, truth, strict=True)
    ]
    result["along_m"] = [round(float(a), 2) for a in along]
    result["error_m"] = [round(float(e), 4) for e in errors]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("poses", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    poses = read_poses(args.poses)
    for path in args.results:
        print(json.dumps({"file": path.name, **score(poses, path)}))


if __name__ == "__main__":
    main()
