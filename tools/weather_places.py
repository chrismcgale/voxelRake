#!/usr/bin/env python3
"""Compares the drives of a weather report at the same places, and writes docs/results/weather.json.

    tools/weather.py run drives.txt out/ && tools/weather.py report out/
    tools/weather_places.py out/

A car that stands for 30 s gives 300 scans of one place, so a count of scans mixes the weather with
the traffic. Here each 10 m of the road that all drives share has the same weight. The file has no
times.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from plot_style import RESULTS
from poses import read_poses
from score_odometry import score
from weather import HEIGHT_LIMIT, analyse, repeated_share

PLACE = 10.0  # metres
SAME_ROAD = 15.0  # metres between the paths of two drives


def places(route: np.ndarray, path: np.ndarray) -> np.ndarray:
    """The number of the 10 m part of `route` for each position of `path`, or -1."""
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    distance = np.linalg.norm(path[:, None] - route[None], axis=2)
    place = (along[distance.argmin(axis=1)] / PLACE).astype(int)
    return np.where(distance.min(axis=1) < SAME_ROAD, place, -1)


def compare(folder: Path) -> dict:
    report = json.loads((folder / "summary.json").read_text())
    paths, drives = [], []
    for drive in json.loads((folder / "drives.json").read_text()):
        poses = read_poses(Path(drive["poses"]))
        lines = (folder / f"{drive['name']}.jsonl").read_text().splitlines()[1:]
        rows = analyse([json.loads(line) for line in lines], poses)
        paths.append(np.array([poses[r["time"]][1][:2] for r in rows]))
        drives.append((rows, score(poses, folder / f"{drive['name']}.odometry.jsonl")))
    found = [places(paths[0], path) for path in paths]
    common = sorted(set.intersection(*(set(f.tolist()) for f in found)) - {-1})
    for summary, place, (rows, motion) in zip(report["drives"], found, drives, strict=True):
        limit = report["reference"]["height"]
        wrong = np.array(
            [r["height"] is None or abs(r["height"] - limit) > HEIGHT_LIMIT for r in rows]
        )
        shares = np.array([np.nan if (s := repeated_share(r)) is None else s for r in rows])
        summary["same_places"] = {
            "places": len(common),
            "wrong_height": round(float(np.mean([wrong[place == p].mean() for p in common])), 3),
            "repeated_share": round(
                float(np.nanmean([np.nanmean(shares[place == p]) for p in common])), 3
            ),
        }
        step = 10
        summary["odometry"]["along_m"] = motion["along_m"][::step]
        summary["odometry"]["error_m"] = motion["error_m"][::step]
        summary["wrong_height_by_100_m"] = [
            round(float(np.mean([wrong[place == p].mean() for p in part])), 3) if part else None
            for start in range(0, max(common) + 1, 10)
            for part in [[p for p in common if start <= p < start + 10]]
        ]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "weather.json")
    args = parser.parse_args()
    report = compare(args.folder)
    if any("ms" in drive or "ms" in drive["odometry"] for drive in report["drives"]):
        raise SystemExit("the report has times: make it again without --times")
    args.out.write_text(json.dumps(report, indent=None) + "\n")
    for drive in report["drives"]:
        print(drive["condition"], drive["same_places"], drive["wrong_height_by_100_m"])


if __name__ == "__main__":
    main()
