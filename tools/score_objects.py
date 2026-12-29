#!/usr/bin/env python3
"""Scores the ground plane and the clusters against the labelled boxes of Boreas.

    scans=~/.cache/lidar-scans/boreas-objects
    tools/fetch_boreas.sh $scans tools/boreas_objects.txt
    mkdir points && build/release/demo/detect --points-dir points --out scans.jsonl $scans/*.bin
    tools/score_objects.py scans.jsonl points

The settings of the detector were selected on 14 of the 100 scans (DESIGN). The default is to score
the other 86. All scans come from one drive on one dry day.

An object is "found" if one cluster has a point IoU above 0.5 with the points in its labelled box:
|cluster and box| / |cluster or box|. The labels cover cars, pedestrians, cyclists and other
vehicles. Other clusters (poles, walls, trees) have no label, so this script gives no precision.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ply import positions, read_ply

DESIGN = range(0, 79, 6)  # positions in the sorted list of scans
MARGIN = 0.1  # metres; one voxel, because a centroid can be outside of a tight label
MIN_POINTS = 10  # voxels in the label; the detector drops smaller clusters
RINGS, SECTORS, RING_WIDTH = 7, 16, 15.0  # of the ground patches
RANGES = [(0, 20), (20, 40), (40, 60), (60, 80)]


def read_labels(path: Path) -> list[tuple[str, np.ndarray]]:
    """Type and [length, width, height, x, y, z, yaw] of each object."""
    rows = [line.split() for line in path.read_text().splitlines()]
    return [(r[1], np.array(r[2:9], dtype=float)) for r in rows if len(r) == 10]


def ground_height(record: dict, x: float, y: float, z: float) -> float:
    """Height above the ground of the detector, as in src/common/ground_math.hpp."""
    nx, ny, nz, d = record["ground"]
    height = nx * x + ny * y + nz * z + d
    if "patches" not in record:
        return height
    ring = min(int(np.hypot(x, y) / RING_WIDTH), RINGS - 1)
    steep = abs(y) > abs(x)
    major, minor = max(abs(x), abs(y)), min(abs(x), abs(y))
    sector = (x < 0) + 2 * (y < 0) + 4 * steep + 8 * (minor > 0.41421356 * major)
    a, b, c = record["patches"][ring * SECTORS + sector]
    return height - (a * x + b * y + c)


def in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    length, width, height, *centre, yaw = box
    d = points - centre
    along = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    across = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
    return (
        (np.abs(along) < length / 2 + MARGIN)
        & (np.abs(across) < width / 2 + MARGIN)
        & (np.abs(d[:, 2]) < height / 2 + MARGIN)
    )


def score_scan(record: dict, points_dir: Path) -> list[dict]:
    scan = Path(record["scan"])
    vertices = read_ply(points_dir / f"{scan.stem}.ply")
    points, labels = positions(vertices), vertices["label"]
    clustered = labels != 0xFFFFFFFF
    sizes = np.bincount(labels[clustered], minlength=len(record["boxes"]))
    rows = []
    for kind, box in read_labels(scan.with_suffix(".txt")):
        row = {"scan": scan.stem, "kind": kind, "range": float(np.hypot(box[3], box[4]))}
        # Height of the ground below the bottom of the box: positive if the ground is too low.
        bottom = box[5] - box[2] / 2
        row["ground_error"] = float(ground_height(record, box[3], box[4], bottom))
        inside = in_box(points, box)
        row["points"] = int(inside.sum())
        shared = np.bincount(labels[inside & clustered], minlength=len(sizes))
        best = int(shared.argmax()) if len(shared) else 0
        if row["points"] >= MIN_POINTS and len(shared) and shared[best]:
            row["iou"] = float(shared[best] / (inside.sum() + sizes[best] - shared[best]))
            row["recall"] = float(shared[best] / inside.sum())
            row["purity"] = float(shared[best] / sizes[best])
            turn = record["boxes"][best][6] - box[6]
            row["yaw_error"] = float(
                abs((np.degrees(turn) + 45) % 90 - 45)
            )  # the box has no front, and its sides can change places
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict:
    out = {}
    scored = [r for r in rows if r["points"] >= MIN_POINTS]
    for name, kinds in (
        ("all", None),
        ("Car", {"Car"}),
        ("Pedestrian", {"Pedestrian"}),
        ("Cyclist", {"Cyclist"}),
    ):
        group = [r for r in scored if kinds is None or r["kind"] in kinds]
        for low, high in [(0, 200), *RANGES]:
            part = [r for r in group if low <= r["range"] < high]
            if not part:
                continue
            found = [r for r in part if r.get("iou", 0) > 0.5]
            lost = [r for r in part if r.get("iou", 0) <= 0.5]
            merged = [r for r in lost if r.get("purity", 1) < 0.5 <= r.get("recall", 0)]
            split = [r for r in lost if r.get("recall", 0) < 0.5]
            out[f"{name} {low}-{high} m"] = {
                "objects": len(part),
                "found": round(len(found) / len(part), 3),
                "merged": round(len(merged) / len(part), 3),
                "split": round(len(split) / len(part), 3),
            }
    cars = [r for r in rows if r["kind"] == "Car"]
    for low, high in RANGES:
        errors = np.array([r["ground_error"] for r in cars if low <= r["range"] < high])
        out[f"ground error {low}-{high} m"] = {
            "cars": len(errors),
            "median": round(float(np.median(errors)), 3),
            "p10": round(float(np.quantile(errors, 0.1)), 3),
            "p90": round(float(np.quantile(errors, 0.9)), 3),
            "beyond 0.3 m": round(float(np.mean(np.abs(errors) > 0.3)), 3),
        }
    yaw = np.array([r["yaw_error"] for r in cars if r.get("iou", 0) > 0.5])
    out["yaw error of found cars [deg]"] = {
        "cars": len(yaw),
        "median": round(float(np.median(yaw)), 1),
        "p90": round(float(np.quantile(yaw, 0.9)), 1),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("points", type=Path)
    parser.add_argument("--set", choices=["report", "design"], default="report")
    parser.add_argument("--out", type=Path, help="write the summary as JSON")
    args = parser.parse_args()
    settings, *records = [json.loads(line) for line in args.results.read_text().splitlines()]
    if len(records) != 100 or any("error" in r for r in records):
        sys.exit("expected 100 complete scans")
    records.sort(key=lambda r: Path(r["scan"]).name)
    chosen = [r for i, r in enumerate(records) if (i in DESIGN) == (args.set == "design")]
    rows = [row for record in chosen for row in score_scan(record, args.points)]
    result = summary(rows)
    for name, values in result.items():
        print(f"{name:32s}", "  ".join(f"{k} {v}" for k, v in values.items()))
    if args.out:
        args.out.write_text(
            json.dumps(
                {"set": args.set, "scans": len(chosen), "settings": settings, **result}, indent=1
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
