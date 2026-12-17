#!/usr/bin/env bash
# Probe: does the already delivered 1:1 square camera still frame the two new
# batches (lilang_new_1f, lilang_new_100f)?
#
# The reference camera was fitted on trained_models/lilang_new and fills the
# square frame almost exactly (worst_ndc = 0.95), so it has almost no
# headroom.  This job renders a spread of probe frames of BOTH new batches
# through that camera and reports the subject bbox / margins / clipping per
# frame.  If nothing is clipped the reference camera can be reused as is
# (bit-identical framing to the delivered lilang_new video); otherwise a new
# camera has to be fitted on the union of the two batches.
#
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=probe_square
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/probe_square_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

REF=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_all_front_1to1/camera.json
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/_probe_square_ref

echo "=== host: $(hostname) ==="
date

"$PY" scripts/probe_square_camera.py \
    --probe \
    --camera_json "$REF" \
    -m trained_models/lilang_new_1f trained_models/lilang_new_100f \
    --out "$OUT"

RC=$?
echo "[probe] exit code: $RC"
date
exit 0
