#!/usr/bin/env bash
# Submit the 1:1 square front-view renders of the two collected batches.
#
#   scripts/submit_render_square.sh [partition ...]
#
# Both jobs reuse the SAME camera (the union camera solved on the gaussians of
# both batches), so the two videos are directly comparable frame by frame.
#
# Every (model, partition) pair gets its OWN output directory: the cluster is
# heavily loaded, so the same render is queued in several partitions as a
# hedge and the first one that finishes wins.  Separate directories avoid two
# running jobs writing the same PNG file at the same time.
set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
REPO=/hpc2hdd/home/ntang745/workspace/DualGS
CAM_JSON=$REPO/renders/lilang_new_1f_100f_front_1to1/camera.json

PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(emergency_gpu i64m1tga800ue long_gpu)

for p in "${PARTS[@]}"; do
    for spec in "1f:lilang_new_1f" "100f:lilang_new_100f"; do
        tag=${spec%%:*}
        model=${spec##*:}
        OUT=$REPO/renders/lilang_new_${tag}_front_1to1__$p
        sbatch \
            --partition="$p" \
            --export=ALL,MODEL=$REPO/trained_models/$model,TAG=lilang_new_${tag}_front_1to1,CAM_JSON=$CAM_JSON,OUT=$OUT,ST=110,ED=2219,FPS=30 \
            "$REPO/scripts/render_square_batch.sbatch"
    done
done
