#!/usr/bin/env python3
"""Aligns pairs of consecutive scans with this library and with small_gicp (Koide, 2024).

    python3 -m venv venv && venv/bin/pip install numpy small_gicp
    venv/bin/python tools/compare_small_gicp.py lidar_poses.csv scan.bin scan.bin ... \\
        > docs/results/small_gicp.json

Both libraries get the same points, the same voxel sizes and the same first guess (no motion), and
no deskew. The reference has the motion between the times of the scans, so the distortion of the
scans is a common error of both libraries.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import small_gicp
from poses import read_poses
from score_odometry import angle, as_matrix

ROOT = Path(__file__).resolve().parent.parent
LEAF, MAP_LEAF = 0.5, 1.0  # metres, as in OdometryConfig
MIN_RANGE, MAX_RANGE = 2.5, 120.0


def read_points(path: Path) -> np.ndarray:
    points = np.fromfile(path, "<f4").reshape(-1, 6)[:, :3].astype(np.float64)
    distance = np.linalg.norm(points, axis=1)
    return points[(distance >= MIN_RANGE) & (distance <= MAX_RANGE)]


def align_small_gicp(target: np.ndarray, source: np.ndarray, threads: int) -> tuple:
    start = time.perf_counter()
    clouds = []
    for points in (target, source):
        cloud, _ = small_gicp.preprocess_points(
            points, downsampling_resolution=LEAF, num_threads=threads
        )
        clouds.append(cloud)
    prepared = time.perf_counter()
    voxels = small_gicp.GaussianVoxelMap(MAP_LEAF)
    voxels.insert(clouds[0])
    result = small_gicp.align(voxels, clouds[1], num_threads=threads, max_iterations=30)
    end = time.perf_counter()
    # One scan is prepared for each new pair in a real odometry.
    return result.T_target_source, bool(result.converged), 1000 * (end - (start + prepared) / 2)


def difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(a) @ b
    return float(np.linalg.norm(delta[:3, 3])), float(np.degrees(angle(delta[:3, :3])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("poses", type=Path)
    parser.add_argument("scans", type=Path, nargs="+")
    parser.add_argument("--program", type=Path, default=ROOT / "build/release/demo/odometry")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    poses = read_poses(args.poses)
    truth = [as_matrix(*poses[int(scan.stem)]) for scan in args.scans]
    rows, times, failed = [], [], [0, 0]
    for i in range(len(args.scans) - 1):
        pair = args.scans[i : i + 2]
        lines = subprocess.run(
            [args.program, "--no-deskew", *pair], check=True, capture_output=True, text=True
        ).stdout.splitlines()
        own = json.loads(lines[1])
        pose = np.vstack([np.reshape(own["pose"], (3, 4)), [0, 0, 0, 1]])
        other, converged, milliseconds = align_small_gicp(*map(read_points, pair), args.threads)
        failed[0] += not own["tracked"]
        failed[1] += not converged
        times.append(milliseconds)
        reference = np.linalg.inv(truth[i]) @ truth[i + 1]
        rows.append(
            [*difference(reference, pose), *difference(reference, other), *difference(pose, other)]
        )
    rows = np.array(rows)
    names = ("this library to reference", "small_gicp to reference", "this library to small_gicp")
    report = {"pairs": len(rows), "not_converged": dict(zip(names[:2], failed, strict=True))}
    for k, name in enumerate(names):
        shift, turn = rows[:, 2 * k], rows[:, 2 * k + 1]
        report[name] = {
            "shift_m_p50": round(float(np.median(shift)), 4),
            "shift_m_max": round(float(shift.max()), 4),
            "turn_deg_p50": round(float(np.median(turn)), 4),
            "turn_deg_max": round(float(turn.max()), 4),
            "shift_m": [round(float(s), 4) for s in shift],
        }
    report["small_gicp"] = {"threads": args.threads, "ms_p50": round(float(np.median(times)), 1)}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
