#!/usr/bin/env bash
# Copy the frames of every parallel cam2 attempt into the canonical
# renders/cam2_compare/<batch>/frames/ directory.
#
# The attempts are byte-identical (same camera, same model), so copying them
# over each other is harmless; the point is that the canonical directory ends
# up holding the full set of frames no matter which attempt won.
#
#   bash scripts/merge_cam2_frames.sh
set -uo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
cd "$REPO" || exit 1

for tag in 5f 1f 100f; do
    canon=renders/cam2_compare/$tag/frames
    mkdir -p "$canon"
    for src in renders/cam2_compare/${tag}__*/frames; do
        [ -d "$src" ] || continue
        n=$(ls "$src"/*.png 2>/dev/null | wc -l)
        echo "[merge] $tag <- $src  ($n frames)"
        cp -f "$src"/*.png "$canon"/ 2>/dev/null
    done
    total=$(ls "$canon"/*.png 2>/dev/null | wc -l)
    inrange=0
    for f in $(seq 910 1010); do
        [ -f "$canon/$(printf '%05d' $f).png" ] && inrange=$((inrange + 1))
    done
    echo "[merge] $tag: $total frames in $canon (910-1010 present: $inrange/101)"
done
