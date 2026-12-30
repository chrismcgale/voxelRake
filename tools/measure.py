#!/usr/bin/env python3
"""Runs the benchmark program and stores each result as one JSON line in docs/results/.

    tools/measure.py scaling   native, CUB and CPU against the input size (approximately 5 min)
    tools/measure.py latency   the voxel filter in a tight loop and at 10 Hz (approximately 15 min)
    tools/measure.py detector  the object detector and its stages, GPU and CPU (approximately 8 min)
    tools/measure.py odometry  70 consecutive scans, GPU and CPU (approximately 2 min)
    tools/measure.py tail      one changed condition at a time, at 10 Hz (approximately 25 min)
    tools/measure.py stalls    small kernels after pauses of random length (approximately 15 min)

Each case runs in 5 separate processes. The order of all processes is random, so a slow change of
the machine (temperature, other jobs) cannot act on one case only. The seed of the order is fixed.
The script reads the machine state and changes no setting.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
SCANS = CACHE / "lidar-scans" / "boreas"
REPEATS = 5
# The random delay removes the constant phase between the frame clock and periodic work in the GPU
# driver. Without it, one process can meet that work often and the next process never.
JITTER = ["--jitter-ms", "20"]
PACED_LOCKED = ["--period-ms", "100", "--warmup", "10", "--runs", "300", "--samples"]
PACED = [*PACED_LOCKED, *JITTER]


def scaling_cases() -> list[dict]:
    cases = []
    for op in ("scan", "reduce", "compact", "sort32", "sort64"):
        for n in (1 << 10, 1 << 12, 1 << 14, 1 << 16, 211_000, 1 << 20, 1 << 22, 1 << 24):
            for impl in ("native", "cub", "cpu"):
                runs = 400 if n <= 1 << 20 else 100
                if impl == "cpu":
                    runs = max(5, min(400, 20_000_000 // n))
                args = ["--op", op, "--impl", impl, "--n", str(n)]
                args += ["--warmup", str(max(runs // 4, 2)), "--runs", str(runs)]
                cases.append({"case": f"{op}/{impl}/{n}", "args": args})
    return cases


def voxel(impl: str, *extra: str) -> list[str]:
    return on_scan("voxel", impl, *extra)


def on_scan(operation: str, impl: str, *extra: str) -> list[str]:
    # Always the first scan of the list: the folder can contain other scans.
    lines = (ROOT / "tools/boreas_scans.txt").read_text().splitlines()
    path = next(line.split()[2] for line in lines if not line.startswith("#"))
    scan = SCANS / Path(path).name
    if not scan.is_file():
        sys.exit("no scans: run tools/fetch_boreas.sh first")
    return ["--op", operation, "--impl", impl, "--scan", str(scan), *extra]


def latency_cases() -> list[dict]:
    cases = []
    for impl in ("native", "cub", "cpu"):
        for transfers in (False, True):
            if impl == "cpu" and transfers:
                continue  # the CPU filter has no transfer
            extra = ["--transfers"] if transfers else []
            name = f"{impl}{'/transfers' if transfers else ''}"
            tight = ["--warmup", "100", "--runs", "600", "--samples"]
            cases.append({"case": f"tight/{name}", "args": voxel(impl, *extra, *tight)})
            cases.append({"case": f"paced/{name}", "args": voxel(impl, *extra, *PACED)})
    return cases


def detector_cases() -> list[dict]:
    """Each stage alone in a tight loop, and the full detector in both load modes."""
    cases = []
    for impl, runs in (("native", ["--warmup", "100", "--runs", "600"]), ("cpu", ["--runs", "40"])):
        for op in ("voxel", "ground", "clusters", "boxes"):
            cases.append({"case": f"{op}/{impl}", "args": on_scan(op, impl, *runs)})
        transfers = ["--transfers"] if impl == "native" else []
        detect = on_scan("detect", impl, *transfers)
        cases.append({"case": f"detect/{impl}/tight", "args": [*detect, *runs, "--samples"]})
        cases.append({"case": f"detect/{impl}/paced", "args": [*detect, *PACED]})
    return cases


def tail_cases() -> list[dict]:
    """The baseline, and cases that each change one condition."""
    changes = {
        "baseline": [],
        "wait=block": ["--wait", "block"],
        "gap=spin": ["--gap", "spin"],
        "keepalive=10ms": ["--keepalive-ms", "10"],
        "keepalive=1ms": ["--keepalive-ms", "1"],
        "gap=spin,keepalive=1ms": ["--gap", "spin", "--keepalive-ms", "1"],
        "cpu-load": [],
        "probe": ["--probe"],
    }
    cases = [
        {"case": name, "args": voxel("native", *PACED, *args), "busy": name == "cpu-load"}
        for name, args in changes.items()
    ]
    cases.append({"case": "no-jitter", "args": voxel("native", *PACED_LOCKED)})
    return cases


def stall_cases() -> list[dict]:
    """Very small kernels at random times. The second value is the mean pause in microseconds."""
    return [
        {"case": f"pause={p}us", "args": ["40", str(p), "800"]} for p in (100, 1000, 4000, 20000)
    ]


def odometry_cases() -> list[dict]:
    """The scans of the drive in boreas_scenes.txt, one after the other without a pause."""
    lines = (ROOT / "tools/boreas_scenes.txt").read_text().splitlines()
    scans = [SCANS / Path(line.split()[2]).name for line in lines if not line.startswith("#")][:-2]
    if not all(scan.is_file() for scan in scans):
        sys.exit("no scans: see the first lines of tools/run_odometry.sh")
    return [
        {"case": impl, "args": ["--backend", backend, *map(str, scans)]}
        for impl, backend in (("native", "gpu"), ("cpu", "cpu"))
    ]


def summary_of_scans(lines: list[str]) -> dict:
    """The time of each scan. The first 10 scans are the warm-up, and the map is small there."""
    samples = [1000 * json.loads(line)["ms"] for line in lines][10:]
    return {
        "runs": len(samples),
        "transfers": True,
        "wall_us": {"p50": statistics.median(samples), "max": max(samples)},
        "wall_samples_us": samples,
        "load": {"load_average_1min": os.getloadavg()[0]},
    }


def run_case(program: Path, case: dict) -> dict:
    """Runs one process. A busy case also starts one busy loop for each logical CPU."""
    loops = []
    if case.get("busy"):
        command = [sys.executable, "-c", "while True: pass"]
        loops = [subprocess.Popen(command) for _ in range(os.cpu_count() or 1)]
    try:
        out = subprocess.run([program, *case["args"]], check=True, capture_output=True, text=True)
    finally:
        for loop in loops:
            loop.kill()
            loop.wait()
    lines = out.stdout.splitlines()
    result = summary_of_scans(lines) if program.name == "odometry" else json.loads(out.stdout)
    return {"case": case["case"], **result}


STUDIES = {
    "scaling": (scaling_cases, "bench"),
    "latency": (latency_cases, "bench"),
    "detector": (detector_cases, "bench"),
    "odometry": (odometry_cases, "../demo/odometry"),
    "tail": (tail_cases, "bench"),
    "stalls": (stall_cases, "stall_probe"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=tuple(STUDIES))
    parser.add_argument("--bin", type=Path, default=ROOT / "build/release/bench")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    make_cases, program = STUDIES[args.study]
    cases = make_cases()
    order = [(repeat, case) for case in cases for repeat in range(args.repeats)]
    random.Random(1).shuffle(order)
    args.out.mkdir(parents=True, exist_ok=True)
    # odometry.jsonl has the accuracy, from run_odometry.sh.
    name = "odometry_time" if args.study == "odometry" else args.study
    path = args.out / f"{name}.jsonl"
    with path.open("w") as file:
        for position, (repeat, case) in enumerate(order):
            result = {"position": position, "repeat": repeat, **run_case(args.bin / program, case)}
            file.write(json.dumps(result, separators=(",", ":")) + "\n")
            file.flush()
            print(f"{position + 1}/{len(order)} {case['case']}", flush=True)


if __name__ == "__main__":
    main()
