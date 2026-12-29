#!/usr/bin/env python3
"""Downloads the scans of the weather benchmark from the public Boreas bucket (31 GB, no account).

    tools/fetch_weather.py ~/.cache/voxelrake-weather [--rate 8M]
    tools/weather.py run ~/.cache/voxelrake-weather/drives.txt out/

Each drive gives 2,000 consecutive scans. I selected the first scan with the poses only: the snow
part and the rain part each share 94 % or more of their road with the sun part, in the same
direction (within 10 m, 1.8 km of road).

The files are untrusted input. The script accepts only the names lidar/<time>.bin and
applanix/lidar_poses.csv, and keeps a file only if its size and its MD5 value agree with the bucket.
It writes downloaded.txt with the path of each file that it downloaded. A second run continues.

Data: Boreas Autonomous Driving Dataset, Burnett et al., CC BY 4.0.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path

BUCKET = "https://boreas.s3.amazonaws.com"
COUNT = 2000
# Condition, sequence, position of the first scan in the drive.
DRIVES = (
    ("sun", "2021-09-02-11-42", 6750),
    ("snow", "2021-01-26-11-22", 10000),
    ("rain", "2021-04-29-15-55", 6500),
)
BATCH = 40  # files for each curl process, which uses one connection
MIN_FREE = 60e9  # bytes: stop before the disk is full


def listing(sequence: str, part: str) -> list[tuple[str, int, str]]:
    """Path in the bucket, size and MD5 value, in the order of the names."""
    rows, token = [], ""
    while True:
        query = {"list-type": 2, "prefix": f"boreas-{sequence}/{part}", "max-keys": 1000}
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET}/?{urllib.parse.urlencode(query)}"
        text = subprocess.run(["curl", "-fsS", url], check=True, capture_output=True, text=True)
        for entry in re.findall(r"<Contents>(.*?)</Contents>", text.stdout, re.S):
            key = re.search(r"<Key>(.*?)</Key>", entry)[1]
            md5 = re.search(r"<ETag>(?:&quot;|\")([0-9a-f]{32})(?:&quot;|\")</ETag>", entry)
            name = rf"boreas-{sequence}/(lidar/\d{{16}}\.bin|applanix/lidar_poses\.csv)"
            if re.fullmatch(name, key) and md5:
                rows.append((key, int(re.search(r"<Size>(\d+)</Size>", entry)[1]), md5[1]))
        more = re.search(r"<NextContinuationToken>(.*?)</", text.stdout)
        if not more:
            return sorted(rows)
        token = more[1]


def correct(path: Path, size: int, md5: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == size
        and hashlib.md5(path.read_bytes()).hexdigest() == md5
    )


def fetch(folder: Path, rows: list[tuple[str, int, str]], rate: str) -> list[str]:
    """Returns the paths that are not correct after the download."""
    command = ["curl", "-sS", "--fail", "--limit-rate", rate, "--max-filesize", "20000000"]
    for key, _, _ in rows:
        command += ["-o", f"{folder / key}.part", f"{BUCKET}/{key}"]
    subprocess.run(command, check=False)
    bad = []
    for key, size, md5 in rows:
        part = Path(f"{folder / key}.part")
        if correct(part, size, md5):
            part.rename(folder / key)
            with (folder / "downloaded.txt").open("a") as record:
                record.write(f"{key}\n")
        else:
            part.unlink(missing_ok=True)
            bad.append(key)
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rate", default="8M", help="bytes for each second, as for curl")
    args = parser.parse_args()
    folder = args.folder.expanduser().resolve()
    wanted, lines = [], []
    for condition, sequence, first in DRIVES:
        scans = listing(sequence, "lidar/")[first : first + COUNT]
        poses = listing(sequence, "applanix/lidar_poses.csv")
        if len(scans) != COUNT or len(poses) != 1:
            raise SystemExit(f"the bucket does not have the expected files of {sequence}")
        wanted += poses + scans
        base = folder / f"boreas-{sequence}"
        lines.append(f"{condition} {sequence} {base}/lidar {base}/applanix/lidar_poses.csv\n")
        for part in ("lidar", "applanix"):
            (base / part).mkdir(parents=True, exist_ok=True)
    (folder / "drives.txt").write_text("".join(lines))
    print(f"{len(wanted)} files, {sum(row[1] for row in wanted) / 1e9:.1f} GB", flush=True)
    missing = [row for row in wanted if not correct(folder / row[0], row[1], row[2])]
    for attempt in range(3):
        bad = set()
        for i in range(0, len(missing), BATCH):
            if shutil.disk_usage(folder).free < MIN_FREE:
                raise SystemExit("stop: the disk has less than 60 GB free")
            bad.update(fetch(folder, missing[i : i + BATCH], args.rate))
            if i // BATCH % 10 == 0:
                print(f"attempt {attempt + 1}: {i + BATCH} of {len(missing)}", flush=True)
        missing = [row for row in missing if row[0] in bad]
        if not missing:
            print("complete: each size and each MD5 value is correct")
            return
        time.sleep(10)
    raise SystemExit(f"{len(missing)} files are not correct, for example {missing[0][0]}")


if __name__ == "__main__":
    main()
