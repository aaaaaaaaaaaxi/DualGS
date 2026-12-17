#!/usr/bin/env bash
# Render the front view of lilang_new frames 870-1000 (white background) to PNGs,
# then encode to MP4.
#
# The first frame rendered is checked against the dataset's ground truth image
# for the same camera, so a bad render is caught immediately.
#SBATCH --partition=i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=render_front_870_1000
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_front_%j.log

set -euo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_front_870_1000
CAM_IDX=1     # eye-level front camera of the 32-camera rig
FPS=30

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---------------------------------------------------------------- render ---
"$PY" scripts/render_front_video.py \
    -m "$MODEL" \
    -st 870 -e 1001 \
    --cam dataset --cam_idx "$CAM_IDX" \
    --out "$OUT"

# ------------------------------------------------- sanity check vs. GT ---
"$PY" - "$MODEL" "$OUT" "$CAM_IDX" <<'EOF'
import sys, os
import numpy as np
from PIL import Image

model, out, cam_idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = open(os.path.join(model, "cfg_args")).read().split("source_path='", 1)[1].split("'", 1)[0]
gt_path = os.path.join(src, "870", "%02d.png" % cam_idx)
render_path = os.path.join(out, "frames", "00870.png")

gt = np.array(Image.open(gt_path).convert("RGBA")).astype(np.float32) / 255.0
rgb = gt[..., :3] * gt[..., 3:4] + (1.0 - gt[..., 3:4])
gt_img = Image.fromarray((rgb * 255).astype(np.uint8))
pred = Image.open(render_path).convert("RGB")
a = np.asarray(gt_img.resize(pred.size, Image.LANCZOS), dtype=np.float32) / 255.0
b = np.asarray(pred, dtype=np.float32) / 255.0
mse = float(np.mean((a - b) ** 2))
print(f"[check] frame 870 cam {cam_idx}: render {pred.size} vs GT {gt_img.size}")
print(f"[check] PSNR vs GT = {10 * np.log10(1.0 / max(mse, 1e-12)):.2f} dB (mse={mse:.5f})")
Image.fromarray((rgb[..., :3] * 255).astype(np.uint8)).resize(pred.size, Image.LANCZOS).save(
    os.path.join(out, "gt_00870.png")
)
EOF

# ------------------------------------------------------------- encode ---
bash scripts/encode_front_video.sh "$OUT/frames" "$OUT/lilang_new_front_870_1000.mp4" "$FPS" 870

echo "=== done ==="
ls -la "$OUT"
date
