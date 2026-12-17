#!/usr/bin/env bash
# Render EVERY frame 110..200 of two models with the SAME 1:1 front camera and
# build the left/right comparison images.
#
#   left  : trained_models/lilang_new/ckt
#   right : trained_models/lilang_new_5f/ckt
#
# The camera is the one already solved and delivered for the 1:1 full video
# (renders/lilang_new_all_front_1to1/camera.json), so these frames are also
# pixel-comparable with that video.
#SBATCH --partition=emergency_gpua40
#SBATCH --qos=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=render_cmp_110_200
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_cmp_110_200_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

ROOT=/hpc2hdd/home/ntang745/workspace/DualGS
OUT=$ROOT/renders/compare_110_200_all
PULLBACK=1.1191504724634715
YAW=-0.5728125250571656
PITCH=-5.764700685907585
FOV=40

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] CUDA not usable on this node"
    exit 1
fi
echo "[ok] CUDA is usable"

for M in lilang_new lilang_new_5f; do
    echo "=================== $M ==================="
    "$PY" scripts/render_front_video.py \
        -m "$ROOT/trained_models/$M" \
        -st 110 -e 201 --frame_stride 1 \
        --cam square --cam_idx 1 \
        --width 1080 --height 1080 \
        --fov "$FOV" \
        --pullback "$PULLBACK" --yaw "$YAW" --pitch "$PITCH" \
        --out "$OUT/$M" || exit 1
    "$PY" scripts/verify_front_frames.py "$OUT/$M/frames" || exit 1
done

echo "=================== comparison ==================="
"$PY" scripts/make_compare_sheet.py \
    "$OUT/lilang_new/frames" "$OUT/lilang_new_5f/frames" "$OUT/compare" \
    "lilang_new" "lilang_new_5f"

# ------------------------------------- side-by-side video (left | right) ---
FFMPEG=$(command -v ffmpeg || true)
if [ -z "$FFMPEG" ]; then
    for c in /usr/bin/ffmpeg /usr/local/bin/ffmpeg /opt/slurm/bin/ffmpeg \
             /hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffmpeg; do
        [ -x "$c" ] && { FFMPEG=$c; break; }
    done
fi
if [ -n "$FFMPEG" ]; then
    echo "[sbs] using $FFMPEG"
    "$FFMPEG" -y -hide_banner -loglevel warning \
        -framerate 30 -start_number 110 -i "$OUT/lilang_new/frames/%05d.png" \
        -framerate 30 -start_number 110 -i "$OUT/lilang_new_5f/frames/%05d.png" \
        -filter_complex "[0:v][1:v]hstack=inputs=2" \
        -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart \
        "$OUT/compare_sbs_110_200.mp4" || exit 1
    ls -la "$OUT/compare_sbs_110_200.mp4"
else
    echo "[sbs] no ffmpeg found -- skipping the side-by-side video"
fi

echo "=== done ==="
ls -la "$OUT"
date
