#!/usr/bin/env bash
# Render the turntable (orbit) views of one frame range of a DualGS model.
#
#   trained_models/<model>/ckt/point_cloud_<frame>.ply
#     -> <OUT>/frames/<frame>_<view>.png
#
# The camera is NOT solved here: it is solved once (CPU only) and written to
# <OUT>/camera.json, every job re-uses that exact file, so the orbit centre,
# the orbit radius and the camera height are bit-identical in every job and
# in every frame.
#
# The GPU handed out by the scheduler is not always usable (a node can hand
# out a GPU that another process still holds), so the job probes CUDA first
# and requeues itself if the GPU is not available.  The `scontrol` in the
# compute node PATH may be unusable (missing libreadline.so.7), so the Slurm
# client is called by absolute path and a failed requeue is a hard error.
#
#SBATCH --partition=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=render_orbit
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_orbit_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=${MODEL:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_5f}
OUT=${OUT:-/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_5f_orbit}
FRAME_ST=${FRAME_ST:-110}
FRAME_ED=${FRAME_ED:-2219}
MODE=${MODE:-sequence}
ANGLE_PER_FRAME=${ANGLE_PER_FRAME:-1.0}
ANGLE_ORIGIN=${ANGLE_ORIGIN:-110}
WIDTH=${WIDTH:-1536}
HEIGHT=${HEIGHT:-1536}
CAM_JSON=${CAM_JSON:-$OUT/camera.json}
# persistent across nodes (/tmp is node local!)
RETRY_FILE=${RETRY_FILE:-/hpc2hdd/home/ntang745/workspace/DualGS/logs/.render_orbit_retry}
MAX_RETRY=8

SCONTROL=""
for c in /opt/slurm/bin/scontrol /usr/bin/scontrol /usr/local/bin/scontrol \
         /opt/slurm/sbin/scontrol; do
    if [ -x "$c" ]; then SCONTROL="$c"; break; fi
done
if [ -z "$SCONTROL" ] && command -v scontrol >/dev/null 2>&1; then
    SCONTROL=$(command -v scontrol)
fi

requeue_self() {
    local why="$1"
    local n
    n=$(cat "$RETRY_FILE" 2>/dev/null || echo 0)
    n=$((n + 1))
    echo "$n" > "$RETRY_FILE"
    if [ "$n" -gt "$MAX_RETRY" ]; then
        echo "[retry] giving up after $n attempts ($why)"
        return 1
    fi
    echo "[retry] $why (attempt $n) -> requeue via ${SCONTROL:-<none>}"
    if [ -z "$SCONTROL" ]; then
        echo "[retry] no usable scontrol found"; return 1
    fi
    "$SCONTROL" requeue "$SLURM_JOB_ID" || { echo "[retry] requeue FAILED"; return 1; }
    sleep 10
    return 0
}

echo "=== host: $(hostname)  job: $SLURM_JOB_ID ==="
date
echo "=== frames $FRAME_ST..$((FRAME_ED - 1))  mode=$MODE  ${ANGLE_PER_FRAME} deg/frame  cam=$CAM_JSON ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f "$CAM_JSON" ]; then
    echo "[fatal] no solved camera at $CAM_JSON -- run the solver first"
    exit 1
fi

# ------------------------------------------------- is the GPU usable? ---
if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] torch.cuda.is_available() = False"
    requeue_self "CUDA not usable on this node" || exit 1
    exit 0
fi
echo "[ok] CUDA is usable"

"$PY" scripts/render_orbit.py \
    -m "$MODEL" \
    -st "$FRAME_ST" -e "$FRAME_ED" \
    --camera_json "$CAM_JSON" \
    --out "$OUT" \
    --mode "$MODE" \
    --angle_per_frame "$ANGLE_PER_FRAME" --angle_origin "$ANGLE_ORIGIN" \
    --width "$WIDTH" --height "$HEIGHT" || {
        requeue_self "render failed" || exit 1
        exit 0
    }

echo "=== done ==="
ls "$OUT/frames" | wc -l
date
