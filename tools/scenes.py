#!/usr/bin/env python3
"""Renders two more animations from Boreas scans, in the style of animate.py.

    tools/fetch_boreas.sh "" tools/boreas_scenes.txt
    tools/scenes.py drive      70 scans that follow each other, at their real speed
    tools/scenes.py seasons    one place in summer and in a snowfall

Each scan is filtered alone, in its sensor frame. The library has no odometry and builds no map.
The camera, the colours and the motion between points and voxels are presentation only.
"""

import argparse
from pathlib import Path

import numpy as np
from animate import LEAF, Camera, draw_scene, load_font, load_scene, save_webp, smooth
from PIL import Image, ImageDraw
from plot_style import IMAGES, ROOT

WIDTH, HEIGHT = 800, 450
LIST = ROOT / "tools" / "boreas_scenes.txt"
# Direction of travel in the sensor frame [rad]: the velocity direction plus the heading of the
# dataset poses (applanix/lidar_poses.csv) is 0.80 rad on the full summer drive.
FORWARD = 0.80


def listed_scans(folder: Path) -> list[Path]:
    """The files of boreas_scenes.txt, in the order of the list."""
    lines = LIST.read_text().splitlines()
    scans = [folder / Path(line.split()[2]).name for line in lines if not line.startswith("#")]
    missing = [s for s in scans if not s.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} scans are missing; see the first lines of this script")
    return scans


def title(image: Image.Image, text: str, x: int = 14) -> None:
    draw = ImageDraw.Draw(image)
    width = draw.textlength(text, font=load_font())
    draw.rectangle((x - 6, 4, x + width + 6, 33), fill="white")
    draw.text((x, 6), text, fill="black", font=load_font())


def drive(demo: Path, scans: list[Path]) -> None:
    fps = 10  # the scan rate, so the motion has its real speed
    ahead = (12 * np.cos(FORWARD), 12 * np.sin(FORWARD))
    camera = Camera(FORWARD + np.pi, elevation=0.42, distance=44.0, target=(*ahead, -1.0))
    count = len(scans)

    def render(i: int, scene) -> tuple[Image.Image, str]:
        seconds = i / fps
        # Points at the start and at the end, voxels between them.
        blend = smooth((seconds - 0.5) / 0.9) * smooth((count / fps - 0.6 - seconds) / 0.9)
        kind = (
            f"{len(scene.points):,} points"
            if blend < 0.5
            else f"{len(scene.centroids):,} voxels of {LEAF} m"
        )
        label = f"Boreas drive, scan {i + 1} of {count}: {kind}"
        return draw_scene(scene, camera, blend, ahead), label

    frames, labels = [], []
    for i, scan in enumerate(scans):
        image, label = render(i, load_scene(demo, scan))
        frames.append(image)
        labels.append(label)
    first = frames[0].copy()
    for k, weight in enumerate((0.2, 0.4, 0.6, 0.8), start=-4):  # fade into the first frame
        frames[k] = Image.blend(frames[k], first, weight)
    for image, label in zip(frames, labels, strict=True):
        title(image, label)
    save_webp(frames, IMAGES / "drive.webp", fps, 40)


def seasons(demo: Path, scans: list[Path]) -> None:
    fps, duration = 10, 8.0
    scenes = [load_scene(demo, scan) for scan in scans]
    panel = WIDTH // 2

    def render(seconds: float) -> Image.Image:
        if seconds < 5.5:
            blend = smooth((seconds - 1.8) / 1.7)
        else:
            blend = 1.0 - smooth((seconds - 6.8) / 1.0)
        camera = Camera(
            FORWARD + np.pi + 0.16 * np.sin(2 * np.pi * seconds / duration),
            elevation=0.75,
            distance=55.0,
            target=(6 * np.cos(FORWARD), 6 * np.sin(FORWARD), -1.0),
            size=(panel, HEIGHT),
            focal=0.72 * WIDTH,
        )
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        for column, (name, scene) in enumerate(zip(("Summer", "Snowfall"), scenes, strict=True)):
            image.paste(draw_scene(scene, camera, blend), (column * panel, 0))
            kind = (
                f"{len(scene.points):,} points"
                if blend < 0.5
                else f"{len(scene.centroids):,} voxels of {LEAF} m"
            )
            title(image, f"{name}: {kind}", column * panel + 14)
        ImageDraw.Draw(image).line((panel, 0, panel, HEIGHT), fill="black", width=1)
        return image

    frames = [render(i / fps) for i in range(round(duration * fps))]
    save_webp(frames, IMAGES / "seasons.webp", fps, 28)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene", choices=("drive", "seasons"))
    parser.add_argument("--demo", type=Path, default=ROOT / "build/release/demo/demo")
    parser.add_argument("--scans", type=Path, default=Path.home() / ".cache/lidar-scans/boreas")
    args = parser.parse_args()
    scans = listed_scans(args.scans)
    if args.scene == "drive":
        drive(args.demo, scans[:-2])
    else:
        seasons(args.demo, scans[-2:])


if __name__ == "__main__":
    main()
