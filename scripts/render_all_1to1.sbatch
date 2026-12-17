#!/usr/bin/env bash
# Render EVERY frame of trained_models/lilang_new/ckt (110-2218, 2109 frames)
# as a 1:1 square front-view video with a white background.
#
# Camera: the rig's own eye-level front camera (index 1) -- same viewpoint and
# perspective as the capture -- pulled back along its optical axis until the
# whole body fits the square frame and re-aimed (pan/tilt) so the subject sits
# in the middle of it.  The framing is solved from the real gaussian positions
# of every frame, so the silk sleeves are never clipped, and the camera is held
# fixed for all 2109 frames.
#
# The render script renders three probe frames first (first / widest sleeves /
# last) and aborts if the framing or the orientation is wrong.
#
# The GPU handed out by the scheduler is not always usable (a node can give a
# GPU that another process still holds), so the job probes CUDA first and
# requeues itself if the GPU is not available.  NOTE: the `scontrol` in the
# compute node PATH may be unusable (missing libreadline.so.7), so the Slurm
# client is called by absolute path and a failed requeue is a hard error --
# otherwise the job would "complete" without having rendered anything.
#SBATCH --partition=emergency_gpua40
#SBATCH --qos=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=render_all_1to1
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_all_1to1_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_all_front_1to1
CAM_IDX=1
FPS=30
FOV=40
# persistent across nodes (/tmp is node local!)
RETRY_FILE=/hpc2hdd/home/ntang745/workspace/DualGS/logs/.render_all_1to1_retry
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

run_all() {
    # ------------------------------------------------------------ render ---
    "$PY" scripts/render_front_video.py \
        -m "$MODEL" \
        -st 110 -e 2219 \
        --cam square --cam_idx "$CAM_IDX" \
        --width 1080 --height 1080 \
        --fov "$FOV" \
        --margin 0.95 \
        --out "$OUT" || return 1

    # ------------------------------------------------- sanity check vs GT ---
    # The square camera is pulled back, so it is NOT pixel-aligned with the
    # ground truth. Instead: render one frame through the rig's exact native
    # camera and compare against the GT image. That validates the PLY loader,
    # the rasteriser, the white background and the camera convention.
    "$PY" - "$MODEL" "$OUT" "$CAM_IDX" <<'EOF'
import sys, os, subprocess
import numpy as np
from PIL import Image

model, out, cam_idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = open(os.path.join(model, "cfg_args")).read().split("source_path='", 1)[1].split("'", 1)[0]

subprocess.run(
    ["/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python",
     "scripts/render_front_video.py", "-m", model, "-st", "110", "-e", "111",
     "--cam", "dataset", "--cam_idx", str(cam_idx),
     "--out", os.path.join(out, "_gtcheck")],
    check=True, cwd="/hpc2hdd/home/ntang745/workspace/DualGS")

gt = np.array(Image.open(os.path.join(src, "110", "%02d.png" % cam_idx)).convert("RGBA")).astype(np.float32)/255.0
rgb = gt[..., :3]*gt[..., 3:4] + (1.0 - gt[..., 3:4])
gt_img = Image.fromarray((rgb*255).astype(np.uint8))
pred = Image.open(os.path.join(out, "_gtcheck", "frames", "00110.png")).convert("RGB")
a = np.asarray(gt_img.resize(pred.size, Image.LANCZOS), dtype=np.float32)/255.0
b = np.asarray(pred, dtype=np.float32)/255.0
mse = float(np.mean((a-b)**2))
print(f"[check] rig-native render vs GT: {pred.size}  PSNR={10*np.log10(1.0/max(mse,1e-12)):.2f} dB")
EOF
    [ $? -eq 0 ] || return 1

    # ---------------------------------- verify every frame is fully visible ---
    "$PY" scripts/verify_front_frames.py "$OUT/frames" || return 1

    # ------------------------------------------------------------- encode ---
    bash scripts/encode_front_video.sh "$OUT/frames" "$OUT/lilang_new_all_front_1to1.mp4" "$FPS" 110 || return 1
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
