#!/usr/bin/env python3
"""Draws one street from several drives, before and after the loops.

    tools/loop_figure.py out/ keyframes/ poses_1.csv [poses_2.csv ...] [--place scan] [--file f.png]

Before: only the odometry, with the first scan of each drive on its reference pose. After: the map
of the mapper, which gets no reference pose. Both views show the points from 1 m below to 3 m above
the sensor, from the keyframes within 40 m of the place.
"""

import argparse
from pathlib import Path

import numpy as np
from plot_style import IMAGES, PAGE, apply, plt
from ply import positions, read_ply
from score_loops import matrix, odometry_poses, read

COLOURS = ("#D55E00", "#0072B2", "#009E73")
NAMES = ("sun", "snow", "rain")
VIEW = 30.0  # metres from the middle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("keyframes", type=Path)
    parser.add_argument("references", type=Path, nargs="+")
    parser.add_argument("--place", type=int, default=1600, help="a scan of the first drive")
    parser.add_argument("--file", type=Path, default=IMAGES / "loops.png")
    args = parser.parse_args()
    scans, truth, _ = read(args.out, args.references)
    here = truth[args.place][:3, 3]
    keys = [
        i
        for i in sorted(int(p.stem) for p in args.keyframes.glob("*.ply"))
        if np.linalg.norm(truth[i][:3, 3] - here) < 40
    ]
    versions = {
        "Before: odometry only": odometry_poses(scans, truth),
        "After: with loops": [matrix(s["pose"]) for s in scans],
    }
    apply()
    figure, axes = plt.subplots(1, 2, figsize=(PAGE, PAGE / 2 + 0.25))
    for axis, (title, poses) in zip(axes, versions.items(), strict=True):
        to_place = np.linalg.inv(poses[args.place])
        for drive, colour in enumerate(COLOURS[: len(args.references)]):
            parts = []
            for i in (i for i in keys if scans[i]["drive"] == drive):
                points = positions(read_ply(args.keyframes / f"{i}.ply"))
                points = points[(points[:, 2] > -1) & (points[:, 2] < 3)]
                pose = to_place @ poses[i]
                parts.append(points @ pose[:3, :3].T + pose[:3, 3])
            x, y = np.concatenate(parts)[:, :2].T
            axis.scatter(
                x, y, s=0.35, color=colour, lw=0, alpha=0.6, label=NAMES[drive], rasterized=True
            )
        axis.set(xlim=(-VIEW, VIEW), ylim=(-VIEW, VIEW), aspect="equal", title=title)
        axis.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    legend = axes[1].legend(loc="upper right", markerscale=12, frameon=True)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    figure.tight_layout()
    figure.savefig(args.file, dpi=200)


if __name__ == "__main__":
    main()
