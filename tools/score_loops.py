#!/usr/bin/env python3
"""Compares the output of the `slam` program with the reference poses of the Boreas drives.

    tools/score_loops.py out/ poses_of_drive_1.csv [poses_of_drive_2.csv ...] [--limits]

loops   A loop is wrong if its pose differs from the reference by more than 1 m or 3 degrees.
        `possible` is the number of keyframes with an earlier place within 10 m that the mapper can
        use as a loop.
path    The first scan of drive 1 goes on its reference pose. All scans of the first part are then
        compared with the reference.
between_drives   How well two drives agree at the same place. `before` uses only the odometry, with
        the first scan of each drive on its reference pose. `after` is the map of the mapper, which
        gets no reference pose.
--limits prints the correct and wrong loops for a grid of limits, from a run with --max-misfit 0. It
        also counts alignments that did not converge. The mapper does not use those.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from poses import read_poses

WRONG_DISTANCE = 1.0  # metres
WRONG_ANGLE = 3.0  # degrees
NEAR = 10.0  # metres
MIN_PATH = 50.0  # metres: the default of the mapper


def matrix(values) -> np.ndarray:
    return np.vstack([np.reshape(values, (3, 4)), [0, 0, 0, 1]])


def pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.linalg.inv(a) @ b
    cosine = np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)
    return float(np.linalg.norm(d[:3, 3])), float(np.degrees(np.arccos(cosine)))


def read(out: Path, references: list[Path]):
    scans = [json.loads(line) for line in (out / "poses.jsonl").read_text().splitlines()]
    tables = [read_poses(path) for path in references]
    truth = []
    for scan in scans:
        rotation, position = tables[scan["drive"]][int(scan["scan"])]
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, position
        truth.append(pose)
    loops = [json.loads(line) for line in (out / "loops.jsonl").read_text().splitlines()]
    for loop in loops:
        expected = np.linalg.inv(truth[loop["from"]]) @ truth[loop["to"]]
        loop["error"], loop["angle"] = pose_error(expected, matrix(loop["pose"]))
        loop["apart"] = float(np.linalg.norm(expected[:3, 3]))
        loop["wrong"] = loop["error"] > WRONG_DISTANCE or loop["angle"] > WRONG_ANGLE
    return scans, truth, loops


def possible_loops(scans, truth, every: float = 5.0) -> tuple[int, int]:
    """Keyframes of the reference path, and how many of them have an earlier near place."""
    position = np.array([t[:3, 3] for t in truth])
    drive = np.array([s["drive"] for s in scans])
    path = np.zeros(len(scans))
    keys = []
    last = 0.0
    for i in range(len(scans)):
        same = i > 0 and drive[i] == drive[i - 1]
        path[i] = path[i - 1] + np.linalg.norm(position[i] - position[i - 1]) if same else 0
        if not same or path[i] - last >= every:
            keys.append(i)
            last = path[i]
    keys = np.array(keys)
    found = 0
    for n, i in enumerate(keys):
        j = keys[:n]
        allowed = (drive[j] != drive[i]) | (path[i] - path[j] >= MIN_PATH)
        near = np.linalg.norm(position[j] - position[i], axis=1) < NEAR
        found += bool((allowed & near).any())
    return len(keys), found


def path_errors(scans, truth, key: str) -> dict[int, np.ndarray]:
    """Error of each scan in metres, by drive, for the scans in the part of the first scan."""
    start = truth[0] @ np.linalg.inv(matrix(scans[0][key]))
    errors: dict[int, list[float]] = {}
    for scan, expected in zip(scans, truth, strict=True):
        if scan["part"] == scans[0]["part"]:
            position = (start @ matrix(scan[key]))[:3, 3]
            errors.setdefault(scan["drive"], []).append(
                float(np.linalg.norm(position - expected[:3, 3]))
            )
    return {k: np.array(v) for k, v in errors.items()}


def odometry_poses(scans, truth) -> list[np.ndarray]:
    """The odometry, with the first scan of each drive on its reference pose."""
    start = {}
    for scan, expected in zip(scans, truth, strict=True):
        if scan["drive"] not in start:
            start[scan["drive"]] = expected @ np.linalg.inv(matrix(scan["odometry"]))
    return [start[s["drive"]] @ matrix(s["odometry"]) for s in scans]


def between_drives(scans, truth, poses, one: int, other: int) -> np.ndarray:
    """For each scan of `other`, the nearest scan of `one` gives a relative position, in `poses` and
    in the reference. The value is the distance between the two, in metres."""
    a = [i for i, s in enumerate(scans) if s["drive"] == one and s["part"] == scans[0]["part"]]
    b = [i for i, s in enumerate(scans) if s["drive"] == other and s["part"] == scans[0]["part"]]
    if not a or not b:
        return np.array([])
    places = np.array([truth[i][:3, 3] for i in a])
    out = []
    for i in b:
        distance = np.linalg.norm(places - truth[i][:3, 3], axis=1)
        j = a[int(distance.argmin())]
        if distance.min() < NEAR:
            expected = np.linalg.inv(truth[j]) @ truth[i]
            got = np.linalg.inv(poses[j]) @ poses[i]
            out.append(np.linalg.norm(got[:3, 3] - expected[:3, 3]))
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("references", type=Path, nargs="+")
    parser.add_argument("--limits", action="store_true")
    args = parser.parse_args()
    scans, truth, loops = read(args.out, args.references)
    if args.limits:
        for place in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 1.0):
            row = []
            for misfit in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 1.0):
                kept = [x for x in loops if x["place_distance"] <= place and x["misfit"] <= misfit]
                wrong = sum(x["wrong"] for x in kept)
                row.append(f"{len(kept) - wrong:4d}/{wrong:<4d}")
            print(f"{place:5.2f} ", " ".join(row))
        return
    keyframes, possible = possible_loops(scans, truth)
    used = [x for x in loops if x["used"]]
    drives = max(s["drive"] for s in scans) + 1
    result = {
        "scans": len(scans),
        "reference_keyframes": keyframes,
        "possible": possible,
        "checked": len(loops),
        "aligned": sum(x["aligned"] for x in loops),
        "aligned_wrong": sum(x["aligned"] and x["wrong"] for x in loops),
        "used": len(used),
        "used_wrong": sum(x["wrong"] for x in used),
        "used_wrong_with_weight": sum(x["wrong"] and x["weight"] > 0.1 for x in used),
        "keyframes_with_loop": len({x["to"] for x in used}),
        "worst_used_error_m": round(max((x["error"] for x in used), default=0), 3),
        "median_used_error_m": round(float(np.median([x["error"] for x in used] or [0])), 3),
        "scans_in_first_part": [
            sum(s["drive"] == d and s["part"] == scans[0]["part"] for s in scans)
            for d in range(drives)
        ],
        "path_error_m": {
            d: {"median": round(float(np.median(e)), 2), "end": round(float(e[-1]), 2)}
            for d, e in path_errors(scans, truth, "pose").items()
        },
        "between_drives_m": {},
    }
    maps = {"before": odometry_poses(scans, truth), "after": [matrix(x["pose"]) for x in scans]}
    for other in range(1, drives):
        for one in range(other):
            for name, poses in maps.items():
                e = between_drives(scans, truth, poses, one, other)
                if len(e):
                    result["between_drives_m"].setdefault(f"{one}-{other}", {})[name] = {
                        "median": round(float(np.median(e)), 2),
                        "max": round(float(e.max()), 2),
                        "scans": len(e),
                    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
