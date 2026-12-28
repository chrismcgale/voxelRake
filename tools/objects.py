#!/usr/bin/env python3
"""Renders the animation of the object detector on one labelled Boreas scan.

    tools/fetch_boreas.sh ~/.cache/lidar-scans/boreas-objects tools/boreas_objects.txt
    tools/objects.py <file.bin>

The cubes are the output of the demo program, and the clusters and the boxes are the output of the
detect program. The camera, the colours and the size limit for the coloured clusters are
presentation only.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from animate import (
    LEAF,
    OVERSAMPLE,
    Camera,
    draw_cubes,
    height_colour,
    load_font,
    save_webp,
    smooth,
)
from PIL import Image, ImageDraw
from plot_style import IMAGES, ROOT
from ply import positions, read_ply

FPS = 12
DURATION = 9.0
RADIUS = 36.0
MAX_LENGTH, MAX_WIDTH = 7.0, 3.0  # metres: larger clusters (walls, hedges) stay blue
MAX_BOTTOM = 1.0  # metres above the ground: parts of roofs and trees stay blue
COLOURS = np.array(
    [[230, 159, 0], [204, 121, 167], [213, 94, 0], [0, 158, 115], [170, 68, 153], [221, 170, 51]],
    dtype=float,
)
PALE = np.array([222, 230, 238.0])
EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def detect(programs: Path, scan: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """The record of the scan, the cells of the voxels, and the cluster of each cell (or -1)."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        subprocess.run(
            [programs / "demo", "--leaf", str(LEAF), "--scan", scan, "--out", folder / "v"],
            check=True,
        )
        subprocess.run(
            [programs / "detect", "--points-dir", folder, "--out", folder / "r", scan], check=True
        )
        record = json.loads((folder / "r").read_text().splitlines()[1])
        voxels = read_ply(folder / "v_voxels.ply")
        objects = read_ply(folder / f"{scan.stem}.ply")
    cells = np.stack([voxels["cx"], voxels["cy"], voxels["cz"]], axis=1)
    index = {tuple(c): i for i, c in enumerate(cells.tolist())}
    owner = np.full(len(cells), -1)
    for cell, label in zip(
        np.floor(positions(objects) / np.float32(LEAF)).astype(int).tolist(),
        objects["label"].tolist(),
        strict=True,
    ):
        if label != 0xFFFFFFFF and tuple(cell) in index:
            owner[index[tuple(cell)]] = label
    return record, cells, owner


def corners(box: list[float]) -> np.ndarray:
    x, y, z, length, width, height, yaw, _ = box
    along = np.array([np.cos(yaw), np.sin(yaw), 0]) * (length / 2 + 0.1)
    across = np.array([-np.sin(yaw), np.cos(yaw), 0]) * (width / 2 + 0.1)
    up = np.array([0, 0, height / 2 + 0.1])
    ring = [along + across, across - along, -along - across, along - across]
    return np.array([x, y, z]) + np.array([c - up for c in ring] + [c + up for c in ring])


def render(scene: dict, seconds: float) -> Image.Image:
    turn = 0.30 * np.sin(2 * np.pi * seconds / DURATION)
    camera = Camera(scene["azimuth"] + turn, elevation=0.52, distance=44.0, target=(0, 0, -1.0))
    colour_in = smooth((seconds - 1.4) / 1.0) * smooth((DURATION - 0.2 - seconds) / 0.9)
    boxes_in = smooth((seconds - 3.0) / 0.8) * smooth((DURATION - 1.0 - seconds) / 0.7)
    colour = scene["blue"] + (scene["object_colour"] - scene["blue"]) * colour_in
    image = Image.new("RGB", (camera.width, camera.height), "white")
    draw_cubes(image, camera, scene["centres"], LEAF * 0.92, colour)
    if boxes_in > 0:
        layer = image.copy()
        draw = ImageDraw.Draw(layer)
        for points in scene["boxes"]:
            pixel, depth = camera.project(points)
            if depth.min() > 1:
                for a, b in EDGES:
                    draw.line(
                        [tuple(pixel[a]), tuple(pixel[b])],
                        fill=(20, 20, 20),
                        width=2 * OVERSAMPLE - 1,
                    )
        image = Image.blend(image, layer, boxes_in)
    image = image.resize(
        (camera.width // OVERSAMPLE, camera.height // OVERSAMPLE), Image.Resampling.LANCZOS
    )
    text = "voxels of one scan" if colour_in < 0.5 else "clusters above the ground"
    if boxes_in > 0.5:
        text = f"{len(scene['boxes'])} boxes within {RADIUS:.0f} m"
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, draw.textlength(text, font=load_font()) + 24, 33), fill="white")
    draw.text((14, 6), text, fill="black", font=load_font())
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scan", type=Path)
    parser.add_argument("--azimuth", type=float, default=0.8)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/release/demo")
    parser.add_argument("--preview", type=Path, help="write one frame at 4.5 s and stop")
    args = parser.parse_args()
    record, cells, owner = detect(args.bin, args.scan)
    centres = (cells + 0.5) * LEAF
    near = np.linalg.norm(centres[:, :2], axis=1) < RADIUS
    centres, owner = centres[near], owner[near]
    boxes = np.array(record["boxes"])
    small = (boxes[:, 3] <= MAX_LENGTH) & (boxes[:, 4] <= MAX_WIDTH)
    plane = np.array(record["ground"])
    bottom = boxes[:, :3] @ plane[:3] + plane[3] - boxes[:, 5] / 2
    shown = small & (bottom < MAX_BOTTOM) & (np.linalg.norm(boxes[:, :2], axis=1) < RADIUS)
    ground = centres @ plane[:3] + plane[3] < 0.3 + LEAF / 2
    coloured = (owner >= 0) & shown[owner]
    object_colour = height_colour(centres[:, 2])
    object_colour[ground] = PALE
    object_colour[coloured] = COLOURS[owner[coloured] % len(COLOURS)]
    scene = {
        "azimuth": args.azimuth,
        "centres": centres,
        "blue": height_colour(centres[:, 2]),
        "object_colour": object_colour,
        "boxes": [corners(b) for b in boxes[shown].tolist()],
    }
    if args.preview:
        render(scene, 4.5).save(args.preview)
        return
    frames = [render(scene, i / FPS) for i in range(round(DURATION * FPS))]
    save_webp(frames, IMAGES / "objects.webp", FPS, quality=38)


if __name__ == "__main__":
    main()
