#!/usr/bin/env bash
# Runs the odometry on the 70 consecutive scans of boreas_scenes.txt, in several conditions, and
# writes docs/results/odometry.jsonl.
#
#   tools/fetch_boreas.sh "" tools/boreas_scenes.txt
#   tools/run_odometry.sh lidar_poses.csv        # applanix/lidar_poses.csv of the same drive
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
poses=$1
program=${2:-$root/build/release/demo/odometry}
folder=${XDG_CACHE_HOME:-$HOME/.cache}/lidar-scans/boreas
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mapfile -t scans < <(awk '!/^#/ {print $3}' "$root/tools/boreas_scenes.txt" | xargs -n1 basename |
    head -n -2 | sed "s|^|$folder/|")
"$program" "${scans[@]}" > "$work/gpu.jsonl"
"$program" --backend cpu "${scans[@]}" > "$work/cpu.jsonl"
"$program" --no-deskew "${scans[@]}" > "$work/no_deskew.jsonl"
for step in 2 3 4 5 6; do
    some=()
    for ((i = 0; i < ${#scans[@]}; i += step)); do
        some+=("${scans[i]}")
    done
    "$program" "${some[@]}" > "$work/each_scan_$step.jsonl"
done
echo "load average: $(cut -d' ' -f1 /proc/loadavg)"
python3 "$root/tools/score_odometry.py" "$poses" "$work"/*.jsonl > "$root/docs/results/odometry.jsonl"
