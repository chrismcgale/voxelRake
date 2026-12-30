#!/usr/bin/env python3
"""Draws the still figures of the README from docs/results/*.jsonl and from the demo program.

tools/figures.py                       all figures that need only docs/results
tools/figures.py --scan <file.bin>     also the figure of the leaf sizes
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plot_style
from matplotlib.patches import FancyBboxPatch
from plot_style import COLOUR, DARK_BLUE, GREY, LABEL, PAGE, RESULTS, ROOT, save
from ply import positions, read_ply

GRID_MS = 20.0  # period of the stalls


def load(study: str) -> list[dict]:
    with (RESULTS / f"{study}.jsonl").open() as file:
        return [json.loads(line) for line in file]


def pooled(rows: list[dict], case: str, column: str = "wall_samples_us") -> np.ndarray:
    return np.concatenate([row[column] for row in rows if row["case"] == case])


def legend_above(fig: plt.Figure, handles: list, height: float = 1.0) -> None:
    fig.legend(
        handles=handles, loc="lower center", ncols=len(handles), bbox_to_anchor=(0.5, height)
    )


def pipeline() -> None:
    """Which stages does each class have?"""
    fig, ax = plt.subplots(figsize=(PAGE, 1.75))
    ax.set(xlim=(-0.5, 100.5), ylim=(1, 25))
    ax.axis("off")
    width, height = 13.4, 7.6

    def box(x: float, y: float, text: str) -> None:
        style = {"boxstyle": "round,pad=0,rounding_size=0.7", "ec": "black", "lw": 0.9}
        ax.add_patch(FancyBboxPatch((x, y), width, height, fc="#e8e8e8", **style))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", linespacing=1.15)

    def arrow(start: tuple, end: tuple) -> None:
        props = {"arrowstyle": "-|>", "lw": 0.9, "color": "black", "shrinkA": 0, "shrinkB": 0}
        ax.annotate("", end, start, arrowprops={**props, "mutation_scale": 9})

    top, bottom = 14.0, 2.0
    middle = (top + bottom) / 2
    axis, fork = middle + height / 2, 21.0
    columns = (34.0, 51.3, 68.6, 85.9)
    box(0, middle, "Upload\n(pinned)")
    ax.plot([width, fork], [axis, axis], "k", lw=0.9)
    ax.plot([fork, fork], [bottom + height / 2, top + height / 2], "k", lw=0.9)
    motion = ("Deskew", "Voxel filter\n0.5 m", "Normals,\nVGICP", "Pose, map\nupdate")
    objects = ("Voxel filter\n0.1 m", "Ground\nplane", "Grid, graph,\nclusters", "Object\nboxes")
    for y, name, stages in ((top, "motion", motion), (bottom, "objects", objects)):
        for x, text in zip(columns, stages, strict=True):
            box(x, y, text)
        line = y + height / 2
        arrow((fork, line), (columns[0], line))
        for a, b in zip(columns, columns[1:], strict=False):
            arrow((a + width, line), (b, line))
        ax.text(fork + 5.8, line + 0.8, name, ha="center", va="bottom", style="italic")
    save(fig, "pipeline.svg")


def detector() -> None:
    """How long does each stage take, and which objects does the detector find?"""
    rows = [json.loads(line) for line in (RESULTS / "detector.jsonl").read_text().splitlines()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE, 2.5), width_ratios=(1, 1.15))
    stages = {
        "voxel": "voxel filter",
        "ground": "ground",
        "clusters": "clusters",
        "boxes": "boxes",
        "detect": "all, with\ntransfers",
    }
    for impl, shift in (("native", 0.19), ("cpu", -0.19)):
        medians = [
            [
                r["wall_us"]["p50"] / 1000
                for r in rows
                if r["case"] in (f"{s}/{impl}", f"{s}/{impl}/tight")
            ]
            for s in stages
        ]
        middle = np.array([np.median(m) for m in medians])
        y = -np.arange(len(stages)) + shift
        left.barh(y, middle, 0.36, color=COLOUR[impl], label=LABEL[impl], zorder=2)
        for position, value in zip(y, middle, strict=True):
            left.text(
                value * 1.12,
                position,
                f"{value:.2g}" if value < 10 else f"{value:.0f}",
                va="center",
                size=8,
            )
    left.set(
        xscale="log", xlim=(0.1, 700), xlabel="median time [ms]", yticks=-np.arange(len(stages))
    )
    left.set_yticklabels(stages.values())
    left.set_title("(a) Time of each stage, tight loop")
    left.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncols=2)

    scores = json.loads((RESULTS / "objects.json").read_text())
    groups = [
        (kind, span)
        for kind in ("Car", "Cyclist", "Pedestrian")
        for span in ("0-20", "20-40", "40-60")
    ]
    x = np.array([i + 0.7 * (i // 3) for i in range(len(groups))])
    base = np.zeros(len(groups))
    parts = (("found", "#56B4E9"), ("merged", "#E69F00"), ("split", "#CC79A7"))
    for part, colour in parts:
        share = np.array([100 * scores[f"{k} {s} m"][part] for k, s in groups])
        right.bar(x, share, 0.8, bottom=base, color=colour, label=part, zorder=2)
        base += share
    for i, (kind, span) in enumerate(groups):
        right.text(x[i], 102, scores[f"{kind} {span} m"]["objects"], ha="center", size=8)
    right.set(xticks=x, ylim=(0, 112), ylabel="labelled objects [%]", xlabel="distance [m]")
    right.set_xticklabels([span.replace("-", "\u2013") for _, span in groups], size=7)
    for i, kind in enumerate(("cars", "cyclists", "pedestrians")):
        right.text(x[3 * i + 1], 111, kind, ha="center", style="italic", size=9)
    right.set_title("(b) Clusters against labels, 86 scans", pad=9)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=3)
    fig.tight_layout()
    save(fig, "detector.svg")


def odometry() -> None:
    """How far does the pose drift, and does another library give the same motion?"""
    rows = {row["file"]: row for row in load("odometry")}
    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE, 2.3))
    for name, colour, label in (
        ("no_deskew", "#D55E00", "without deskew"),
        ("gpu", COLOUR["native"], "with deskew"),
    ):
        row = rows[f"{name}.jsonl"]
        left.plot(row["along_m"], row["error_m"], color=colour)
        end = (row["along_m"][-1], row["error_m"][-1])
        style = {"textcoords": "offset points", "ha": "right", "color": colour}
        left.annotate(label, end, xytext=(-12, 5), **style)
    left.set(xlim=(0, None), ylim=(0, 3.3), xlabel="distance [m]", ylabel="position error [m]")
    left.set_title("(a) Odometry of 70 scans")

    pairs = json.loads((RESULTS / "small_gicp.json").read_text())
    for name, colour, label in (
        ("this library to reference", COLOUR["native"], "this library to reference"),
        ("small_gicp to reference", GREY, "small_gicp to reference"),
        ("this library to small_gicp", "black", "between the libraries"),
    ):
        values = 1000 * np.sort(pairs[name]["shift_m"])
        share = 100 * np.arange(1, len(values) + 1) / len(values)
        right.step(values, share, where="post", color=colour, label=label)
    right.set(xlim=(0, 80), ylim=(0, 100), xlabel="difference [mm]", ylabel="pairs of scans [%]")
    right.set_title("(b) Registration of 69 pairs, without deskew")
    right.legend(loc="lower right", bbox_to_anchor=(1.02, 0.0), fontsize=8)
    fig.tight_layout()
    save(fig, "odometry.svg")


def weather() -> None:
    """Does rain or snow change the drift and the ground on the same road?"""
    drives = json.loads((RESULTS / "weather.json").read_text())["drives"]
    colours = {"sun": "#E69F00", "snow": "#0072B2", "rain": "black"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(PAGE, 2.4))
    for k, drive in enumerate(drives):
        name, motion = drive["condition"], drive["odometry"]
        colour = colours[name]
        left.plot(np.array(motion["along_m"]) / 1000, motion["error_m"], color=colour, label=name)
        shares = [np.nan if s is None else 100 * s for s in drive["wrong_height_by_100_m"]]
        x = (np.arange(len(shares)) + 0.5) / 10 + (k - 1) * 0.027
        right.bar(x, shares, 0.027, color=colour, label=name, zorder=2)
    left.set(xlim=(0, None), ylim=(0, None), xlabel="distance [km]", ylabel="position error [m]")
    left.set_title("(a) Odometry, 2,000 scans each")
    right.set(xlim=(0, 1.9), ylim=(0, 100), xlabel="place on the road [km]")
    right.set_ylabel("wrong ground height [%]")
    right.set_title("(b) Ground plane at the same places")
    left.legend()
    right.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "weather.svg")


def scaling() -> None:
    """At which input sizes does each implementation win?"""
    rows = load("scaling")
    panels = {
        "scan": "(a) inclusive scan",
        "reduce": "(b) sum",
        "compact": "(c) compaction, half kept",
        "sort32": "(d) sort, 32-bit key + value",
        "sort64": "(e) sort, 64-bit key + value",
    }
    fig, axes = plt.subplots(2, 3, figsize=(PAGE, 4.1), sharex=True, layout="constrained")
    flat = axes.ravel()
    for ax, (operation, title) in zip(flat, panels.items(), strict=False):
        for impl in ("cpu", "cub", "native"):
            sizes = sorted({r["n"] for r in rows})
            medians = [
                [
                    r["wall_us"]["p50"]
                    for r in rows
                    if (r["operation"], r["implementation"], r["n"]) == (operation, impl, n)
                ]
                for n in sizes
            ]
            middle = [np.median(m) for m in medians]
            low = np.subtract(middle, [min(m) for m in medians])
            high = np.subtract([max(m) for m in medians], middle)
            ax.errorbar(
                sizes, middle, (low, high), color=COLOUR[impl], marker="o", ms=2.6, elinewidth=0.6,
                capsize=1.5, ls="--" if impl == "cub" else "-",
            )  # fmt: skip
        ax.set(xscale="log", yscale="log", title=title)
        ax.axvline(211_000, color=GREY, lw=0.6, ls=":")
        ax.minorticks_off()
        ax.tick_params(labelbottom=True)
    ratio = flat[5]
    for operation, marker in zip(panels, "osD^v", strict=True):
        values = []
        sizes = sorted({r["n"] for r in rows})
        for n in sizes:
            m = {
                impl: np.median(
                    [
                        r["wall_us"]["p50"]
                        for r in rows
                        if (r["operation"], r["implementation"], r["n"]) == (operation, impl, n)
                    ]
                )
                for impl in ("native", "cub")
            }
            values.append(m["native"] / m["cub"])
        ratio.plot(
            sizes, values, color=COLOUR["native"], marker=marker, ms=3, mfc="white", label=operation
        )
    ratio.axhline(1, color="black", lw=0.6, ls="--")
    ratio.axvline(211_000, ymin=0.33, color=GREY, lw=0.6, ls=":")
    ratio.set(title="(f) native time / CUB time", xscale="log", ylim=(0, None))
    ratio.minorticks_off()
    ratio.legend(loc="lower center", ncols=3, fontsize=7.5, handlelength=1.4, columnspacing=1.0)
    for ax in axes[:, 0]:
        ax.set_ylabel("wall time [µs]")
    for ax in axes[1]:
        ax.set_xlabel("number of elements")
    handles = [
        plt.Line2D(
            [],
            [],
            color=COLOUR[i],
            marker="o",
            ms=3,
            ls="--" if i == "cub" else "-",
            label=LABEL[i],
        )
        for i in ("native", "cub", "cpu")
    ]
    handles.append(plt.Line2D([], [], color=GREY, lw=0.6, ls=":", label="one LiDAR scan"))
    legend_above(fig, handles)
    save(fig, "scaling.svg")


def latency() -> None:
    """What latency does a robot see at the sensor rate, compared with a tight loop?"""
    rows = load("latency")
    fig, axes = plt.subplots(
        1, 2, figsize=(PAGE, 2.5), sharey=True, sharex=True, layout="constrained"
    )
    for ax, mode, title in zip(
        axes, ("tight", "paced"), ("(a) tight loop", "(b) 10 Hz, as from a sensor"), strict=True
    ):
        for impl in ("cpu", "cub", "native"):
            samples = np.sort(pooled(rows, f"{mode}/{impl}")) / 1000
            above = 1 - np.arange(len(samples)) / len(samples)
            ax.step(
                samples, above, where="post", color=COLOUR[impl], ls="--" if impl == "cub" else "-"
            )
        ax.axhline(0.01, color=GREY, lw=0.6, ls=":")
        ax.set(xscale="log", yscale="log", title=title, xlabel="latency $t$ [ms]", ylim=(3e-4, 1.1))
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
    axes[0].set_ylabel("fraction of frames slower than $t$")
    axes[1].text(19, 0.0115, "p99", color=GREY, ha="right", va="bottom", fontsize=8)
    handles = [
        plt.Line2D([], [], color=COLOUR[i], ls="--" if i == "cub" else "-", label=LABEL[i])
        for i in ("native", "cub", "cpu")
    ]
    legend_above(fig, handles)
    save(fig, "latency.svg")


def stalls() -> None:
    """Where does the 10 Hz tail come from?"""
    rows = load("stalls")
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.35), layout="constrained")

    # (a) Stalls on the 20 ms grid, for the process with the most stalls.
    longest = max(rows, key=lambda r: len(r["stalls"]))
    data = np.array(longest["stalls"])
    start, length = data[:, 0], data[:, 1] / 1000
    end_phase = (start + length) % GRID_MS
    # The time origin is the process start, so only phase differences have a meaning. Put the
    # median end of the stalls at 0.
    centre = np.angle(np.mean(np.exp(2j * np.pi * end_phase / GRID_MS))) * GRID_MS / (2 * np.pi)
    end = (end_phase - centre + GRID_MS / 2) % GRID_MS - GRID_MS / 2
    axes[0].hlines(start / 1000, end - length, end, color=COLOUR["native"], lw=0.5)
    axes[0].set(
        xlim=(-10, 10),
        xlabel="time modulo 20 ms [ms]",
        ylabel="time in the run [s]",
        title="(a) each stall",
    )

    # (b) Probability of a stall against the pause before the run.
    for mean_pause, marker in ((4000, "o"), (20000, "s")):
        histogram = np.sum([r["histogram"] for r in rows if r["pause_us"] == mean_pause], axis=0)
        repeats = sum(r["pause_us"] == mean_pause for r in rows)
        runs, hits = histogram[:, 1], histogram[:, 2]
        width = 2 * mean_pause / 1000 / len(histogram)
        middle = histogram[:, 0] / repeats / 1000 + width / 2
        p = hits / runs
        error = np.sqrt(p * (1 - p) / runs)
        axes[1].errorbar(
            middle, 100 * p, 100 * error, color=COLOUR["native"], marker=marker, ms=2.6, lw=0.7,
            elinewidth=0.6, mfc="white" if marker == "s" else None,
            label=f"pause 0 to {2 * mean_pause // 1000} ms",
        )  # fmt: skip
    axes[1].set(xlabel="pause before the run [ms]", ylabel="runs with a stall [%]", ylim=(0, None))
    axes[1].set_title("(b) stall probability")
    axes[1].legend(loc="lower right", fontsize=7.5)

    # (c) The voxel filter at 10 Hz, with one changed condition for each row.
    tail = load("tail")
    names = {
        "baseline": "baseline",
        "no-jitter": "exact 100 ms period",
        "wait=block": "blocking wait",
        "gap=spin": "host does not sleep",
        "cpu-load": "all CPUs busy",
        "keepalive=10ms": "small kernel, 10 ms",
        "keepalive=1ms": "small kernel, 1 ms",
        "gap=spin,keepalive=1ms": "no sleep + kernel, 1 ms",
    }
    for row, case in enumerate(names):
        samples = pooled(tail, case) / 1000
        p50, p99 = np.percentile(samples, [50, 99], method="inverted_cdf")
        axes[2].plot([p50, p99], [row, row], color=COLOUR["native"], lw=0.9)
        axes[2].plot(p50, row, "o", color=COLOUR["native"], ms=3.4)
        axes[2].plot(p99, row, "o", color=COLOUR["native"], ms=3.4, mfc="white")
    axes[2].set_yticks(range(len(names)), names.values(), fontsize=7.5)
    axes[2].invert_yaxis()
    axes[2].set(xscale="log", xlabel="latency [ms]", title="(c) p50 (filled) and p99 (open)")
    axes[2].set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    axes[2].minorticks_off()
    save(fig, "stalls.svg")


def leaf_sizes(scan: Path, demo: Path) -> None:
    """How much detail does each leaf size keep? The same part of one scan, from above."""
    clouds = []
    with tempfile.TemporaryDirectory() as folder:
        for leaf in (0.1, 0.25, 0.5):
            prefix = Path(folder) / f"leaf{leaf}"
            subprocess.run([demo, "--scan", scan, "--leaf", str(leaf), "--out", prefix], check=True)
            if not clouds:
                clouds.append(("raw", read_ply(Path(f"{prefix}_points.ply"))))
            clouds.append((leaf, read_ply(Path(f"{prefix}_voxels.ply"))))
    fig, axes = plt.subplots(
        1, 4, figsize=(PAGE, 2.35), sharex=True, sharey=True, layout="constrained"
    )
    for ax, letter, (leaf, vertices) in zip(axes, "abcd", clouds, strict=True):
        p = positions(vertices)
        inside = (np.abs(p[:, 0] - VIEW[0]) < VIEW[2]) & (np.abs(p[:, 1] - VIEW[1]) < VIEW[2])
        p = p[inside][np.argsort(p[inside][:, 2])]
        name = "raw scan" if leaf == "raw" else f"{leaf} m"
        ax.scatter(
            p[:, 0], p[:, 1], s=1.6, c=p[:, 2], cmap=HEIGHT_MAP,
            vmin=-2.2, vmax=2.5, lw=0, rasterized=True,
        )  # fmt: skip
        ax.set(aspect="equal", title=f"({letter}) {name}: {len(vertices):,}", xlabel="$x$ [m]")
    axes[0].set_ylabel("$y$ [m]")
    save(fig, "leaf_sizes.png")


VIEW = (-17.0, 4.0, 6.0)  # centre x, centre y and half width of the view [m]
HEIGHT_MAP = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "height", ["#9ecae1", DARK_BLUE]
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scan", type=Path)
    parser.add_argument("--demo", type=Path, default=ROOT / "build/release/demo/demo")
    parser.add_argument(
        "--only",
        choices=(
            "pipeline",
            "detector",
            "odometry",
            "weather",
            "scaling",
            "latency",
            "stalls",
            "leaf_sizes",
        ),
    )
    args = parser.parse_args()
    plot_style.apply()
    figures = {
        "pipeline": pipeline,
        "detector": detector,
        "odometry": odometry,
        "weather": weather,
        "scaling": scaling,
        "latency": latency,
        "stalls": stalls,
    }
    for name, draw in figures.items():
        if args.only in (None, name):
            draw()
    if args.scan is not None and args.only in (None, "leaf_sizes"):
        leaf_sizes(args.scan, args.demo)


if __name__ == "__main__":
    main()
