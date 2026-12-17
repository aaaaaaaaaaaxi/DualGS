#!/usr/bin/env bash
# Render frames 910-1010 of the three collected batches with the rig's cam2.
#
#   bash scripts/submit_cam2_910_1010.sh [partition ...]
#
# Every attempt writes into its OWN directory (renders/cam2_compare/<batch>__<partition>)
# so that two parallel attempts never write the same PNG.  Afterwards
#
#   bash scripts/merge_cam2_frames.sh
#
# copies the frames into the canonical renders/cam2_compare/<batch>/frames/ .
#
# Output: 2048x1500 PNG (the native resolution of the rig cameras, scaled 1/2
# from the 4096x3000 photos), white background, frame number = %05d.png.
#
# The submission is retried on failure: the cluster's `root` account (both
# ntang745 and xzhu021 belong to it) periodically hits its submitted-job
# limit, and that rejection is transient.
set -uo pipefail

export SLURM_CONF=/tmp/slurm.conf
REPO=/hpc2hdd/home/ntang745/workspace/DualGS
ST=910
ED=1011            # exclusive -> frames 910..1010
FPS=30
MAX_TRY=${MAX_TRY:-40}        # submission attempts per job
RETRY_WAIT=${RETRY_WAIT:-60}  # seconds between attempts

PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(emergency_gpu i64m1tga800ue long_gpu)

submit_one() {
    # $1 partition  $2 batch tag  $3 model name
    local p=$1 tag=$2 model=$3
    local out="$REPO/renders/cam2_compare/${tag}__$p"
    local n=0
    while [ "$n" -lt "$MAX_TRY" ]; do
        n=$((n + 1))
        if sbatch \
            --partition="$p" \
            --export=ALL,MODEL=$REPO/trained_models/$model,TAG=cam2_910_1010_$tag,CAM_JSON=,OUT=$out,ST=$ST,ED=$ED,FPS=$FPS,CAM_MODE=dataset,CAM_IDX=2,WIDTH=2048,HEIGHT=1500,ENCODE=1 \
            "$REPO/scripts/render_square_batch.sbatch"; then
            echo "[submit] ok: $p $tag -> $out"
            return 0
        fi
        echo "[submit] attempt $n/$MAX_TRY failed ($p $tag) -- retry in ${RETRY_WAIT}s"
        sleep "$RETRY_WAIT"
    done
    echo "[submit] GIVE UP: $p $tag"
    return 1
}

for p in "${PARTS[@]}"; do
    for spec in "5f:lilang_new_5f" "1f:lilang_new_1f" "100f:lilang_new_100f"; do
        tag=${spec%%:*}
        model=${spec##*:}
        submit_one "$p" "$tag" "$model"
    done
done

echo "[submit] done -- watch with:  squeue -u \$USER"
