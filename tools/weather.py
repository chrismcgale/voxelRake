#!/usr/bin/env python3
"""Runs the detector on complete Boreas drives and reports where each method fails.

    tools/weather.py run drives.txt out/      runs `detect` on each drive (GPU)
    tools/weather.py report out/              writes out/summary.json and out/failures.csv

drives.txt has one drive on each line: condition, name, directory of the scans, file of the poses
(applanix/lidar_poses.csv). Empty lines and lines with # are ignored.

These drives have no object labels, so the measures use only the scans and the poses:

ground   The sensor is fixed to the car, so its height above the road is constant. `height` is the
         distance from the sensor to the plane. A scan fails if there is no plane, if the height
         differs from the reference by more than 0.3 m, or if the plane turns more than 3 degrees
         from one scan to the next, after the rotation of the car is removed with the poses.
objects  A real object is still there 0.1 s later. A cluster is "repeated" if the next scan has a
         cluster with its centre within 0.5 m, after the motion of the car is removed. Snow, spray
         and unstable splits do not repeat. Trees, hedges and objects that move faster than 5 m/s
         also repeat badly on a dry day, so one value alone says little. A scan fails if its
         repeated share is below the 5th percentile of the reference drive.

The reference drive is the first drive in the list with the condition "sun". By this definition,
5 % of its own scans fail the test for objects.
"""

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HEIGHT_LIMIT = 0.3  # metres
TURN_LIMIT = 3.0  # degrees between two scans
REFERENCE_QUANTILE = 0.05
MATCH = 0.5  # metres between the centres of the boxes
MAX_GAP = 0.15  # seconds: a longer gap means that a scan is missing
RANGE = 30.0  # metres: clusters for the repeat test
REACH = 10.0  # metres: more range in the next scan, because the car moves (up to 240 km/h)
MAX_LENGTH = 7.0  # metres: longer clusters (walls, hedges) have no stable centre
MAX_BOTTOM = 1.0  # metres above the ground
NEAR = 15.0  # metres: the range where snow in the air gives most of its returns


@dataclass
class Drive:
    condition: str
    name: str
    scans: Path
    poses: Path


def read_drives(path: Path) -> list[Drive]:
    drives = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            condition, name, scans, poses = line.split()
            drives.append(
                Drive(condition, name, Path(scans).expanduser(), Path(poses).expanduser())
            )
    if len({d.name for d in drives}) != len(drives):
        raise SystemExit("two drives have the same name")
    return drives


def rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """From the sensor to east, north, up. The dataset uses negative angles in the order x, y, z.

    I selected this form among five with two scans that are 14 m apart: it gives the smallest
    distance between them.
    """
    (cr, cp, cy), (sr, sp, sy) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    about_x = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    about_y = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    about_z = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    return about_x @ about_y @ about_z


def read_poses(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Time in microseconds to rotation and position. Rows that are not finite are left out."""
    poses = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            values = [
                float(row[k])
                for k in ("roll", "pitch", "heading", "easting", "northing", "altitude")
            ]
            if np.isfinite(values).all():
                poses[int(row["GPSTime"])] = (rotation(*values[:3]), np.array(values[3:]))
    return poses


def run(drives: list[Drive], out: Path, program: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for drive in drives:
        scans = sorted(drive.scans.glob("*.bin"), key=lambda p: int(p.stem))
        if not scans:
            raise SystemExit(f"no scans in {drive.scans}")
        names = out / f"{drive.name}.txt"
        names.write_text("".join(f"{s}\n" for s in scans))
        result = out / f"{drive.name}.jsonl"
        code = subprocess.run([program, "--list", names, "--out", result]).returncode
        if code not in (0, 2):  # 2: some scans have an error line, and the report counts them
            raise SystemExit(f"detect failed on {drive.name}")
        print(f"{drive.name}: {len(scans)} scans")
    (out / "drives.json").write_text(
        json.dumps([{k: str(v) for k, v in vars(d).items()} for d in drives], indent=1) + "\n"
    )


def candidates(record: dict, reach: float) -> np.ndarray:
    """Centres of the clusters that a small object near the road could have."""
    boxes = np.array(record["boxes"]).reshape(-1, 8)
    plane = np.array(record["ground"])
    bottom = boxes[:, :3] @ plane[:3] + plane[3] - boxes[:, 5] / 2
    keep = (boxes[:, 3] <= MAX_LENGTH) & (bottom < MAX_BOTTOM)
    keep &= np.hypot(boxes[:, 0], boxes[:, 1]) < reach
    return boxes[keep, :3]


def analyse(records: list[dict], poses: dict) -> list[dict]:
    """One row for each scan. A value is None if it cannot be measured."""
    rows = []
    for i, record in enumerate(records):
        time = int(Path(record["scan"]).stem)
        row = {"time": time, "error": record.get("error"), "height": None, "inliers": None}
        row |= dict.fromkeys(("turn", "clusters", "repeated", "near", "near_single"))
        row["points"], row["ms"] = record.get("points"), record.get("ms")
        rows.append(row)
        if row["error"]:
            continue
        row["inliers"] = record["inliers"] / max(record["voxels"], 1)
        found = record["inliers"] > 0
        if found:
            row["height"] = record["ground"][3]
        following = records[i + 1] if i + 1 < len(records) else None
        if following is None or "error" in following or not found or following["inliers"] == 0:
            continue
        next_time = int(Path(following["scan"]).stem)
        if next_time - time > MAX_GAP * 1e6 or time not in poses or next_time not in poses:
            continue
        (r0, p0), (r1, p1) = poses[time], poses[next_time]
        normal, next_normal = r0 @ record["ground"][:3], r1 @ following["ground"][:3]
        # The length of the cross product keeps its accuracy for small angles; arccos does not.
        turn = np.arctan2(np.linalg.norm(np.cross(normal, next_normal)), normal @ next_normal)
        row["turn"] = float(np.degrees(turn))
        own, other = candidates(record, RANGE), candidates(following, RANGE + REACH)
        moved = (own @ r0.T + p0 - p1) @ r1  # in the frame of the next scan
        if len(own) and len(other):
            distance = np.linalg.norm(moved[:, None, :2] - other[None, :, :2], axis=2).min(axis=1)
            repeated = distance < MATCH
        else:
            repeated = np.zeros(len(own), dtype=bool)
        close = np.hypot(own[:, 0], own[:, 1]) < NEAR
        row["clusters"], row["repeated"] = len(own), int(repeated.sum())
        row["near"], row["near_single"] = int(close.sum()), int((close & ~repeated).sum())
    return rows


@dataclass
class Reference:
    height: float  # metres
    repeated_share: float  # a scan with a lower share fails


def repeated_share(row: dict) -> float | None:
    return row["repeated"] / row["clusters"] if row["clusters"] else None


def make_reference(rows: list[dict]) -> Reference:
    heights = [r["height"] for r in rows if r["height"] is not None]
    shares = [share for r in rows if (share := repeated_share(r)) is not None]
    if not heights or not shares:
        raise SystemExit("the reference drive has no consecutive scans with a ground plane")
    return Reference(float(np.median(heights)), float(np.quantile(shares, REFERENCE_QUANTILE)))


def failures(row: dict, reference: Reference) -> list[str]:
    if row["error"]:
        return [f"detector: {row['error']}"]
    if row["height"] is None:
        return ["ground: no plane"]
    out = []
    if abs(row["height"] - reference.height) > HEIGHT_LIMIT:
        out.append("ground: height")
    if row["turn"] is not None and row["turn"] > TURN_LIMIT:
        out.append("ground: turn")
    share = repeated_share(row)
    if share is not None and share < reference.repeated_share:
        out.append("objects: not repeated")
    return out


def spread(rows: list[dict], key: str) -> dict | None:
    values = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
    if len(values) == 0:
        return None
    p10, p50, p90 = np.quantile(values, [0.1, 0.5, 0.9])
    return {"scans": len(values), "p10": round(p10, 3), "p50": round(p50, 3), "p90": round(p90, 3)}


def summarise(drive: dict, rows: list[dict], reference: Reference) -> dict:
    reasons: dict[str, int] = {}
    for row in rows:
        for reason in failures(row, reference):
            reasons[reason] = reasons.get(reason, 0) + 1
    paired = [r for r in rows if r["clusters"]]
    total = sum(r["clusters"] for r in paired)
    return {
        "condition": drive["condition"],
        "name": drive["name"],
        "scans": len(rows),
        "scans_with_a_failure": sum(bool(failures(r, reference)) for r in rows),
        "failures": reasons,
        "height": spread(rows, "height"),
        "inlier_share": spread(rows, "inliers"),
        "turn_deg": spread(rows, "turn"),
        "repeated_share": round(sum(r["repeated"] for r in paired) / total, 3) if total else None,
        "clusters": spread(rows, "clusters"),
        "single_clusters_within_15_m": spread(rows, "near_single"),
        "ms": spread(rows, "ms"),
    }


def report(folder: Path) -> list[dict]:
    drives = json.loads((folder / "drives.json").read_text())
    analysed = []
    for drive in drives:
        lines = (folder / f"{drive['name']}.jsonl").read_text().splitlines()[1:]
        records = [json.loads(line) for line in lines]
        analysed.append((drive, analyse(records, read_poses(Path(drive["poses"])))))
    sunny = [rows for drive, rows in analysed if drive["condition"] == "sun"]
    if not sunny:
        raise SystemExit('the reference needs a drive with the condition "sun"')
    reference = make_reference(sunny[0])
    summary = [summarise(drive, rows, reference) for drive, rows in analysed]
    (folder / "summary.json").write_text(
        json.dumps({"reference": vars(reference), "drives": summary}, indent=1) + "\n"
    )
    with (folder / "failures.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["drive", "time_us", "reason", "height", "turn_deg", "clusters", "repeated"]
        )
        for drive, rows in analysed:
            for row in rows:
                for reason in failures(row, reference):
                    values = [row[k] for k in ("height", "turn", "clusters", "repeated")]
                    writer.writerow([drive["name"], row["time"], reason, *values])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("drives", type=Path)
    runner.add_argument("out", type=Path)
    runner.add_argument("--bin", type=Path, default=ROOT / "build/release/demo/detect")
    commands.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(read_drives(args.drives), args.out, args.bin)
    else:
        for drive in report(args.out):
            print(json.dumps(drive))


if __name__ == "__main__":
    main()
