#!/usr/bin/env python3
"""Renders the main animation: the raw points of one scan become voxels.

    tools/animate.py <file.bin>    a Boreas scan
    tools/animate.py --synthetic   the synthetic scan; the frames then say "synthetic scan"

The points and the voxels are the output of the demo program. The camera, the colours and the motion
between the two states are presentation only. The renderer is a small painter's algorithm, so it
needs no display and no GPU.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plot_style import IMAGES, ROOT
from ply import positions, read_ply

WIDTH, HEIGHT = 960, 540
OVERSAMPLE = 2  # render larger, then reduce: smooth edges
FPS = 12
LEAF = 0.4  # metres; large enough to see single voxels in the image
RADIUS = 42.0  # metres of the scene to draw
LOW, HIGH = np.array([158, 202, 225.0]), np.array([8, 48, 107.0])  # height colours
SHADE = {"top": 1.0, "x": 0.80, "y": 0.62}


def run_demo(program: Path, scan: Path | None, folder: Path) -> tuple[np.ndarray, np.ndarray]:
    command = [program, "--leaf", str(LEAF), "--out", folder / "scan"]
    if scan is not None:
        command += ["--scan", scan]
    subprocess.run(command, check=True)
    return read_ply(folder / "scan_points.ply"), read_ply(folder / "scan_voxels.ply")


def height_colour(z: np.ndarray) -> np.ndarray:
    t = np.clip((z + 2.2) / 8.0, 0, 1)[:, None] ** 0.7
    return LOW + (HIGH - LOW) * t


class Camera:
    """Pinhole camera that looks at a fixed point near the sensor."""

    def __init__(self, azimuth: float, elevation: float = 0.50, distance: float = 46.0):
        forward = -np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
        self.position = np.array([0.0, 0.0, -1.0]) - distance * forward
        right = np.cross(forward, [0, 0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, forward)
        self.forward = forward
        self.focal = 1.15 * WIDTH * OVERSAMPLE

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        relative = points - self.position
        depth = relative @ self.forward
        scale = self.focal / np.maximum(depth, 0.1)
        x = WIDTH * OVERSAMPLE / 2 + scale * (relative @ self.right)
        y = HEIGHT * OVERSAMPLE / 2 - scale * (relative @ self.up)
        return np.stack([x, y], axis=-1), depth


def draw_points(
    image: np.ndarray, camera: Camera, points: np.ndarray, colour: np.ndarray, opacity: float
) -> None:
    pixel, depth = camera.project(points)
    order = np.argsort(-depth)
    column, row = np.round(pixel[order]).astype(int).T
    ink = colour[order]
    size = OVERSAMPLE + 1
    for dx in range(size):
        for dy in range(size):
            c, r = column + dx, row + dy
            ok = (c >= 0) & (c < image.shape[1]) & (r >= 0) & (r < image.shape[0])
            image[r[ok], c[ok]] = (1 - opacity) * image[r[ok], c[ok]] + opacity * ink[ok]


def draw_cubes(
    image: Image.Image, camera: Camera, centres: np.ndarray, size: float, colour: np.ndarray
) -> None:
    """Draws the three visible faces of each cube, from far to near."""
    half = size / 2
    toward = camera.position - centres
    sx, sy = np.where(toward[:, 0] > 0, half, -half), np.where(toward[:, 1] > 0, half, -half)
    h = np.full(len(centres), half)
    faces = {
        "top": [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)],
        "x": [(sx, -h, -h), (sx, h, -h), (sx, h, h), (sx, -h, h)],
        "y": [(-h, sy, -h), (h, sy, -h), (h, sy, h), (-h, sy, h)],
    }
    corners = {
        name: np.stack([camera.project(centres + np.stack(c, 1))[0] for c in face], 1)
        for name, face in faces.items()
    }
    draw = ImageDraw.Draw(image)
    order = np.argsort(-np.linalg.norm(toward, axis=1))
    shaded = {name: (colour * s).astype(int) for name, s in SHADE.items()}
    for i in order:
        for name in ("x", "y", "top"):
            polygon = [tuple(p) for p in corners[name][i]]
            draw.polygon(polygon, fill=tuple(shaded[name][i]))


def smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def timeline(seconds: float) -> float:
    """0: raw points. 1: voxels. The last second returns to the points, so the loop is clean."""
    if seconds < 5.5:
        return smooth((seconds - 1.8) / 1.7)
    return 1.0 - smooth((seconds - 6.8) / 1.0)


DURATION = 8.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("scan", type=Path, nargs="?")
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--demo", type=Path, default=ROOT / "build/release/demo/demo")
    parser.add_argument("--out", type=Path, default=IMAGES / "scan_to_voxels.webp")
    parser.add_argument("--frame", type=float, help="write only the frame at this time [s], as PNG")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        raw, voxels = run_demo(args.demo, args.scan, Path(folder))
    points, centroids = positions(raw), positions(voxels)
    cells = np.stack([voxels["cx"], voxels["cy"], voxels["cz"]], axis=1)

    # Find the voxel of each point with the rule of the library. Each point must have a voxel.
    lookup = {tuple(c): i for i, c in enumerate(cells.tolist())}
    point_cells = np.floor(points / np.float32(LEAF)).astype(np.int32)
    owner = np.array([lookup[tuple(c)] for c in point_cells.tolist()])
    if not np.array_equal(np.bincount(owner, minlength=len(cells)), voxels["count"]):
        raise SystemExit("the voxel counts do not agree with the points")

    near = np.linalg.norm(points[:, :2], axis=1) < RADIUS
    near_voxels = np.linalg.norm(centroids[:, :2], axis=1) < RADIUS
    centres = (cells + 0.5) * LEAF
    point_colour, voxel_colour = height_colour(points[:, 2]), height_colour(centres[:, 2])

    font_file = Path(matplotlib.get_data_path()) / "fonts/ttf/STIXGeneral.ttf"
    font = ImageFont.truetype(str(font_file), 25)
    name = "Synthetic scan" if args.synthetic else "Boreas scan"

    def render(seconds: float) -> Image.Image:
        blend = timeline(seconds)
        camera = Camera(-2.2 + 0.16 * np.sin(2 * np.pi * seconds / DURATION))
        canvas = np.full((HEIGHT * OVERSAMPLE, WIDTH * OVERSAMPLE, 3), 255.0)
        move = smooth(blend / 0.6)  # first the points go to the centroids, then the cubes grow
        grow = smooth((blend - 0.45) / 0.55)
        if grow < 1:
            moved = points + (centroids[owner] - points) * move
            draw_points(canvas, camera, moved[near], point_colour[near], 1.0)
        image = Image.fromarray(canvas.astype(np.uint8))
        if grow > 0:
            draw_cubes(
                image, camera, centres[near_voxels], LEAF * 0.92 * grow, voxel_colour[near_voxels]
            )
        image = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, 40), fill="white")
        text = (
            f"{name}: {len(points):,} points"
            if blend < 0.5
            else f"Voxel filter: {len(centroids):,} voxels of {LEAF} m"
        )
        draw.text((16, 8), text, fill="black", font=font)
        return image

    if args.frame is not None:
        render(args.frame).save(args.out.with_suffix(".png"))
        return
    frames = [render(i / FPS) for i in range(round(DURATION * FPS))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        quality=55,
        method=6,
    )
    print(args.out, f"{args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
