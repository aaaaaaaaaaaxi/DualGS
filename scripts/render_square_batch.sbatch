#!/usr/bin/env bash
# Render ONE collected batch as a 1:1 square front-view video and encode it.
#
# The script is parameterised through environment variables so that several
# models / frame ranges can be rendered by the very same job image:
#
#   MODEL    model directory (must contain ckt/point_cloud_<f>.ply)
#   TAG      short name used for the output file names
#   CAM_JSON camera.json to reuse (the same camera for every model -> the
#            videos are directly comparable)
#   OUT      output directory
#   ST / ED  frame range [ST, ED)
#   FPS      frames per second of the encoded video
#
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=render_square
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_square_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=${MODEL:?set MODEL}
TAG=${TAG:?set TAG}
CAM_JSON=${CAM_JSON:-}
OUT=${OUT:?set OUT}
ST=${ST:-110}
ED=${ED:-2219}
FPS=${FPS:-30}
# CAM_MODE=square  -> the fitted 1:1 camera from CAM_JSON
# CAM_MODE=dataset -> the rig's own camera CAM_IDX (the real capture viewpoint)
CAM_MODE=${CAM_MODE:-square}
CAM_IDX=${CAM_IDX:-1}
WIDTH=${WIDTH:-2048}
HEIGHT=${HEIGHT:-1500}
# ENCODE=1 also encodes the frames into an mp4 (dataset mode is frames-only by
# default, because the rig camera is usually rendered for a few frames)
ENCODE=${ENCODE:-0}
SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new

echo "=== host: $(hostname) ==="
date
echo "=== model: $MODEL ==="
echo "=== out:   $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# the GPU handed out by the scheduler is not always usable (a node can hand
# out a GPU another process still holds) -> requeue instead of failing
SCONTROL=""
for c in /opt/slurm/bin/scontrol /usr/bin/scontrol /usr/local/scontrol; do
    [ -x "$c" ] && { SCONTROL="$c"; break; }
done
RETRY_FILE=/hpc2hdd/home/ntang745/workspace/DualGS/logs/.render_square_retry_$TAG
MAX_RETRY=8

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
    [ -z "$SCONTROL" ] && return 1
    "$SCONTROL" requeue "$SLURM_JOB_ID" || return 1
    sleep 10
}

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] torch.cuda.is_available() = False"
    requeue_self "CUDA not usable on this node" || exit 1
    exit 0
fi
echo "[ok] CUDA is usable"

# the camera may still be being fitted when the job is already queued -> wait
# (only the synthetic square camera needs a json; the dataset camera does not)
if [ "$CAM_MODE" != "dataset" ]; then
    for i in $(seq 1 120); do
        [ -f "$CAM_JSON" ] && break
        [ "$i" -eq 1 ] && echo "[wait] waiting for the camera $CAM_JSON"
        sleep 30
    done
    if [ ! -f "$CAM_JSON" ]; then
        echo "[wait] camera never appeared -- giving up"
        exit 1
    fi
    echo "[ok] camera: $CAM_JSON"
fi

mkdir -p "$OUT"

# ----------------------------------------------------------------- render ---
# CAM_MODE=square   : the fitted 1:1 camera (--camera_json) -> every batch gets
#                     exactly the same framing
# CAM_MODE=dataset  : the rig's own camera (--cam_idx), i.e. the real capture
#                     viewpoint, pixel-aligned with the ground truth photos
if [ "$CAM_MODE" = "dataset" ]; then
    "$PY" scripts/render_front_video.py \
        -m "$MODEL" \
        -st "$ST" -e "$ED" \
        --cam dataset --cam_idx "$CAM_IDX" \
        --width "$WIDTH" --height "$HEIGHT" \
        --source_path "$SRC" \
        --out "$OUT" || { requeue_self "render failed" || exit 1; exit 0; }
else
    "$PY" scripts/render_front_video.py \
        -m "$MODEL" \
        -st "$ST" -e "$ED" \
        --cam square --cam_idx 1 \
        --camera_json "$CAM_JSON" \
        --width 1080 --height 1080 \
        --source_path "$SRC" \
        --out "$OUT" || { requeue_self "render failed" || exit 1; exit 0; }
fi

# ----------------------------------------------------------------- verify ---
# The framing check only makes sense for the synthetic 1:1 camera: with a rig
# camera the subject is cropped by design (cam3 is a tight close-up), so
# "clipped" and a missing hem are expected, not a defect.
if [ "$CAM_MODE" = "dataset" ]; then
    echo "[verify] skipped (dataset camera: the subject is cropped by design)"
else
    "$PY" scripts/verify_front_frames.py "$OUT/frames" | tee "$OUT/verify.txt"
    echo "[verify] exit code: ${PIPESTATUS[0]}"
fi

# ----------------------------------------------------------------- encode ---
if [ "$CAM_MODE" = "dataset" ] && [ "$ENCODE" != "1" ]; then
    echo "=== done (frames only) ==="
    ls -la "$OUT/frames" | head -5
    date
    exit 0
fi

bash scripts/encode_front_video.sh "$OUT/frames" "$OUT/$TAG.mp4" "$FPS" "$ST"
RC=$?
if [ "$RC" -ne 0 ]; then
    requeue_self "encode failed" || exit 1
    exit 0
fi

# ----------------------------------------------------------------- contact ---
"$PY" scripts/front_contact_sheet.py "$OUT/frames" "$OUT/contact_sheet.png" 4 2 360 || true

echo 0 > "$RETRY_FILE"
echo "=== done ==="
ls -la "$OUT"
date
