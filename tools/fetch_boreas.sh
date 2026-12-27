#!/usr/bin/env bash
# Downloads 20 LiDAR scans (approximately 100 MB) of the Boreas dataset from its public bucket.
# Usage: tools/fetch_boreas.sh [directory]
#
# Data: Boreas Autonomous Driving Dataset, Burnett et al., CC BY 4.0,
# https://registry.opendata.aws/boreas/. Keep this credit with the data and with each picture of it.
#
# The files are untrusted input. The script compares each size and MD5 value with the list in
# boreas_scans.txt, and keeps a file only if both are equal.
set -euo pipefail

target="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/lidar-scans/boreas}"
list="$(dirname "$(realpath "$0")")/boreas_scans.txt"
mkdir -p "$target"

grep -v '^#' "$list" | while read -r md5 bytes path; do
    file="$target/$(basename "$path")"
    if [[ -f "$file" ]] && echo "$md5  $file" | md5sum --check --status; then
        continue
    fi
    curl --fail --silent --show-error --max-filesize 20000000 --max-time 120 \
        --output "$file.part" "https://boreas.s3.amazonaws.com/$path"
    if [[ "$(stat -c %s "$file.part")" != "$bytes" ]] ||
        ! echo "$md5  $file.part" | md5sum --check --status; then
        rm -f "$file.part"
        echo "error: $path does not agree with the list" >&2
        exit 1
    fi
    mv "$file.part" "$file"
done
echo "$target"
