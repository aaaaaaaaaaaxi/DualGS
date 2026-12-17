#!/usr/bin/env bash
# Render EVERY frame of trained_models/lilang_new/ckt (110-2218, 2109 frames)
# as a 1:1 square front-view video with a REAL TRANSPARENT BACKGROUND and
# encode it as a QuickTime .mov (Apple ProRes 4444, yuva444p10le).
#
# The picture is identical to the already delivered white-background video:
# the very same camera is reused (read back from the delivered camera.json,
# so it is bit-identical, not re-fitted) and the renderer is the same.
#
# How the alpha is obtained:
#   The rasteriser composites every pixel as  out = S + T * bg  (S = accumulated
#   colour, T = remaining transmittance).  The blending itself does not depend
#   on bg, so rendering the same gaussians twice (bg = white and bg = black)
#   gives  T = img_w - img_b,  alpha = 1 - T,  C = img_b / alpha.
#   The frames are written as straight (non-premultiplied) RGBA PNGs.
#
# The GPU handed out by the scheduler is not always usable (a node can give a
# GPU that another process still holds), so the job probes CUDA first and
# requeues itself if the GPU is not available.  NOTE: the `scontrol` in the
# compute node PATH may be unusable (missing libreadline.so.7), so the Slurm
# client is called by absolute path and a failed requeue is a hard error --
# otherwise the job would "complete" without having rendered anything.
#
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=render_all_alpha
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_all_alpha_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new
REF=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_all_front_1to1
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_all_front_1to1_alpha
FPS=30
# persistent across nodes (/tmp is node local!)
RETRY_FILE=/hpc2hdd/home/ntang745/workspace/DualGS/logs/.render_all_alpha_retry
MAX_RETRY=8

# the Slurm client that works on the compute nodes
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

echo "=== host: $(hostname) ==="
date
echo "=== scontrol: ${SCONTROL:-<none>} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ------------------------------------------------- is the GPU usable? ---
if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] torch.cuda.is_available() = False"
    requeue_self "CUDA not usable on this node" || exit 1
    exit 0
fi
echo "[ok] CUDA is usable"

mkdir -p "$OUT"

run_all() {
    # ------------------------------------------------------------ render ---
    # --camera_json reuses the camera of the delivered white-background render,
    # so the framing is identical down to the last bit.
    "$PY" scripts/render_front_video.py \
        -m "$MODEL" \
        -st 110 -e 2219 \
        --cam square --cam_idx 1 \
        --camera_json "$REF/camera.json" \
        --width 1080 --height 1080 \
        --fov 40 \
        --transparent \
        --out "$OUT" || return 1

    # ----------------------------------- verify framing / orientation ------
    "$PY" scripts/verify_front_frames.py "$OUT/frames" || return 1

    # --------------- the picture must be identical to the delivered one ----
    # (the transparent frame composited over white == the white-background frame)
    "$PY" scripts/check_alpha_frames.py "$OUT/frames" "$REF/frames" 4 || return 1

    # ------------------------------------------------------------- encode ---
    bash scripts/encode_front_video_alpha.sh \
        "$OUT/frames" "$OUT/lilang_new_all_front_1to1_alpha.mov" "$FPS" 110 || return 1

    # ------------------------- decode the mov back and check the alpha -----
    FF=/hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffmpeg
    "$FF" -y -hide_banner -loglevel error -i "$OUT/lilang_new_all_front_1to1_alpha.mov" \
        -frames:v 1 "$OUT/_decoded.png" || return 1
    "$PY" - "$OUT/_decoded.png" "$OUT/frames/00110.png" <<'EOF'
import sys
import numpy as np
from PIL import Image
d = np.array(Image.open(sys.argv[1])).astype(np.float64) / 255.0
s = np.array(Image.open(sys.argv[2])).astype(np.float64) / 255.0
print(f"[mov] decoded {d.shape} alpha[{d[...,3].min():.3f},{d[...,3].max():.3f}] "
      f"src alpha[{s[...,3].min():.3f},{s[...,3].max():.3f}]")
comp = d[..., :3] * d[..., 3:4] + (1 - d[..., 3:4])
mse = float(np.mean((comp - s[..., :3]) ** 2))
psnr = 10 * np.log10(1.0 / max(mse, 1e-15))
print(f"[mov] decoded-over-white vs source: PSNR={psnr:.2f} dB  "
      f"max|d|={np.abs(comp - s[..., :3]).max():.4f}")
EOF

    # ------------------------------------------------- preview / contact ---
    "$PY" scripts/front_contact_sheet.py \
        "$OUT/frames" "$OUT/contact_sheet_alpha.png" 4 2 360 checker || return 1
    return 0
}

if run_all; then
    echo 0 > "$RETRY_FILE"
    echo "=== done ==="
    ls -la "$OUT"
    date
    exit 0
fi

requeue_self "render/verify/encode step failed" || exit 1
exit 0
