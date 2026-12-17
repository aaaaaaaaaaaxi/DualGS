#!/usr/bin/env bash
# Consolidate the parallel render attempts into the canonical output
# directories.
#
# The same render is queued in several partitions as a hedge (the cluster is
# heavily loaded), each attempt writing into its OWN directory:
#
#   renders/lilang_new_<tag>_front_1to1              (the whole-node attempt)
#   renders/lilang_new_<tag>_front_1to1__<partition> (the single-GPU attempts)
#
# This script picks the attempt that actually finished -- the one with the
# encoded mp4 and a complete frame sequence -- and moves it to the canonical
# path.  The other attempts are left in place (they are cheap to keep and
# make the provenance obvious); their frames are removed to save space.
set -uo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
EXPECT=2109

for tag in 1f 5f 100f; do
    CANON=$REPO/renders/lilang_new_${tag}_front_1to1
    echo "=== $tag ==="
    for d in "$REPO"/renders/lilang_new_${tag}_front_1to1*; do
        [ -d "$d" ] || continue
        n=$(ls "$d"/frames/*.png 2>/dev/null | wc -l)
        mp4=$(ls "$d"/*.mp4 2>/dev/null | head -1)
        printf "  %-60s frames=%-6s mp4=%s\n" "$(basename "$d")" "$n" "${mp4:+yes}"
    done

    # the winner: a complete frame sequence and an encoded mp4
    WIN=""
    for d in "$REPO"/renders/lilang_new_${tag}_front_1to1*; do
        [ -d "$d" ] || continue
        [ "$d" = "$CANON" ] && continue
        n=$(ls "$d"/frames/*.png 2>/dev/null | wc -l)
        [ "$n" -eq "$EXPECT" ] || continue
        ls "$d"/*.mp4 >/dev/null 2>&1 || continue
        WIN="$d"; break
    done

    if [ -n "$WIN" ]; then
        echo "  -> winner: $(basename "$WIN")"
        if [ -d "$CANON" ] && [ "$CANON" != "$WIN" ]; then
            rm -rf "$CANON"
        fi
        mv "$WIN" "$CANON"
        # the other attempts are useless now -> drop their frames, keep the logs
        for d in "$REPO"/renders/lilang_new_${tag}_front_1to1__*; do
            [ -d "$d" ] || continue
            rm -rf "$d/frames" "$d"/chunk_* 2>/dev/null
        done
    else
        echo "  -> NO COMPLETE ATTEMPT YET"
    fi
    ls -la "$CANON" 2>/dev/null | head -8
done
