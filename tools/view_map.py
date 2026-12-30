#!/usr/bin/env python3
"""Makes one HTML file that shows the map of the `slam` program in a browser.

    tools/view_map.py out/ map.html [--max-points 3000000]

The file needs no server, no network and no other file. It contains the points of out/map.ply, the
path of each drive and the loops. The browser needs WebGL 2.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from ply import positions, read_ply

PAGE = Path(__file__).resolve().parent / "viewer.html"


def pack(array: np.ndarray) -> str:
    return base64.b64encode(array.tobytes()).decode()


def above_path(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Height of each point above the sensor at the nearest place of the path, in metres."""
    out = np.empty(len(points), dtype=np.float32)
    for i in range(0, len(points), 20_000):
        part = points[i : i + 20_000]
        distance = ((part[:, None, :2] - path[None, :, :2]) ** 2).sum(axis=2)
        out[i : i + 20_000] = part[:, 2] - path[distance.argmin(axis=1), 2]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="the output directory of slam")
    parser.add_argument("html", type=Path)
    parser.add_argument("--max-points", type=int, default=3_000_000)
    args = parser.parse_args()

    points = positions(read_ply(args.out / "map.ply"))
    total = len(points)
    if total == 0:
        raise SystemExit("the map has no points")
    if total > args.max_points:
        chosen = np.random.default_rng(1).choice(total, args.max_points, replace=False)
        points = points[np.sort(chosen)]
    scans = [json.loads(line) for line in (args.out / "poses.jsonl").read_text().splitlines()]
    loops = [json.loads(line) for line in (args.out / "loops.jsonl").read_text().splitlines()]
    place = np.array([np.reshape(s["pose"], (3, 4))[:, 3] for s in scans])
    first = scans[0]["part"]
    drives = {s["drive"] for s in scans if s["part"] == first}
    paths = [
        place[[s["drive"] == d and s["part"] == first for s in scans]].round(2).tolist()
        for d in sorted(drives)
    ]
    lines = [
        [place[x["from"]].round(2).tolist(), place[x["to"]].round(2).tolist()]
        for x in loops
        if x["used"] and scans[x["from"]]["part"] == first
    ]
    # The colour shows the height above the path, so a hill does not change it.
    in_first = place[[s["part"] == first for s in scans]].astype(np.float32)
    height = above_path(points, in_first[:: max(1, len(in_first) // 400)])
    # 16 bits for each axis: the step is 3 cm for a map of 2 km.
    low = points.min(axis=0)
    step = max(float((points.max(axis=0) - low).max()) / 65535, 0.001)
    data = {
        "low": low.tolist(),
        "step": step,
        "count": len(points),
        "total": total,
        "points": pack(np.round((points - low) / step).astype("<u2")),
        # 0 to 255 from 2.5 m below the sensor to 10 m above it.
        "heights": pack(np.clip((height + 2.5) / 12.5 * 255, 0, 255).astype("u1")),
        "paths": paths,
        "loops": lines,
    }
    page = PAGE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    args.html.write_text(page)
    print(f"{args.html}: {len(points):,} of {total:,} points, {len(page) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
