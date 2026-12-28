#!/usr/bin/env python3
"""Renders the animation of the odometry: a map that grows while the car drives.

    tools/fetch_boreas.sh "" tools/boreas_scenes.txt
    tools/map_scene.py

Each frame is one scan. The poses come from the odometry program, and no GNSS position is used. This
script makes the cubes: they are a grid of the filtered points in the map frame. The map of the
odometry holds Gaussian distributions. The camera and the colours are presentation only.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from animate import OVERSAMPLE, Camera, draw_cubes, height_colour, load_font, save_webp
from PIL import Image, ImageDraw
from plot_style import IMAGES, ROOT
from ply import positions, read_ply
from scenes import listed_scans

LEAF = 0.5
FPS = 10
RADIUS = 40.0  # metres around the sensor: the points of each scan that go into the picture
MIN_SCANS = 2  # a cell appears when two scans have seen it, so moving cars leave fewer cubes
HOLD = 15  # frames at the end with the complete map
NEW = np.array([230, 159, 0.0])
PATH = (213, 94, 0)


def run_odometry(program: Path, scans: list[Path]) -> tuple[np.ndarray, list[np.ndarray]]:
    with tempfile.TemporaryDirectory() as folder:
        text = subprocess.run(
            [program, "--points-dir", folder, *scans], check=True, capture_output=True, text=True
        ).stdout
        rows = [json.loads(line) for line in text.splitlines()]
        points = [positions(read_ply(Path(folder) / f"{row['scan']}.ply")) for row in rows]
    if not all(row["tracked"] for row in rows):
        raise SystemExit("the odometry lost a scan")
    return np.array([np.reshape(row["pose"], (3, 4)) for row in rows]), points


def draw_path(image: Image.Image, camera: Camera, path: np.ndarray) -> None:
    pixel, _ = camera.project(path)
    draw = ImageDraw.Draw(image)
    if len(path) > 1:
        draw.line([tuple(p) for p in pixel], fill=PATH, width=4 * OVERSAMPLE, joint="curve")
    x, y = pixel[-1]
    r = 6 * OVERSAMPLE
    draw.ellipse((x - r, y - r, x + r, y + r), fill=PATH, outline="black", width=OVERSAMPLE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--program", type=Path, default=ROOT / "build/release/demo/odometry")
    parser.add_argument("--scans", type=Path, default=Path.home() / ".cache/lidar-scans/boreas")
    parser.add_argument("--preview", type=Path, help="write only the frame of scan 45")
    args = parser.parse_args()
    poses, clouds = run_odometry(args.program, listed_scans(args.scans)[:-2])
    path = poses[:, :, 3] - [0, 0, 1.5]
    middle = (path[0] + path[-1]) / 2
    travel = path[-1] - path[0]
    camera = Camera(
        np.arctan2(travel[1], travel[0]) + np.pi + 0.55,
        elevation=0.62,
        distance=118.0,
        target=(middle[0], middle[1], -4.0),
    )
    seen: dict[tuple, int] = {}
    born: dict[tuple, int] = {}
    frames = []
    distance = 0.0
    for i, (pose, points) in enumerate(zip(poses, clouds, strict=True)):
        near = points[np.linalg.norm(points[:, :2], axis=1) < RADIUS]
        world = near @ pose[:, :3].T + pose[:, 3]
        for cell in map(tuple, np.unique(np.floor(world / LEAF).astype(int), axis=0).tolist()):
            seen[cell] = seen.get(cell, 0) + 1
            if seen[cell] == MIN_SCANS:
                born[cell] = i
        if i > 0:
            distance += float(np.linalg.norm(poses[i, :, 3] - poses[i - 1, :, 3]))
        if args.preview and i != 45:
            continue
        cells = np.array(list(born) or np.empty((0, 3)), dtype=float).reshape(-1, 3)
        age = i - np.array(list(born.values()), dtype=float)
        centres = (cells + 0.5) * LEAF
        fresh = np.clip(1 - age / 5, 0, 1)[:, None]
        colour = height_colour(centres[:, 2])
        colour = colour + (NEW - colour) * 0.8 * fresh
        image = Image.new("RGB", (camera.width, camera.height), "white")
        draw_cubes(image, camera, centres, LEAF * 0.94, colour)
        draw_path(image, camera, path[: i + 1])
        size = (camera.width // OVERSAMPLE, camera.height // OVERSAMPLE)
        image = image.resize(size, Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        text = f"scan {i + 1} of {len(poses)}: {distance:.0f} m, {len(cells):,} voxels"
        draw.rectangle((0, 0, draw.textlength(text, font=load_font()) + 24, 33), fill="white")
        draw.text((14, 6), text, fill="black", font=load_font())
        frames.append(image)
    if args.preview:
        frames[0].save(args.preview)
        return
    first = frames[0].copy()
    frames += [frames[-1]] * HOLD
    for k, weight in enumerate((0.25, 0.5, 0.75), start=-3):
        frames[k] = Image.blend(frames[k], first, weight)
    save_webp(frames, IMAGES / "map.webp", FPS, quality=36)


if __name__ == "__main__":
    main()
