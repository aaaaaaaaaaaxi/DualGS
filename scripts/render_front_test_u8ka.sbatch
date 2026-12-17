#!/usr/bin/env bash
# Smoke test: render 3 frames with the rig's front camera (index 1) and compare
# the first one against the dataset ground truth.
#SBATCH --partition=i64m1tga800u8ka
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=render_front_test
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_front_test_%j.log

set -euo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/_smoke

echo "=== host: $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" scripts/render_front_video.py \
    -m "$MODEL" \
    -st 870 -e 873 \
    --cam dataset --cam_idx 1 \
    --out "$OUT"

echo "=== rendered ==="
ls -la "$OUT"/frames/

# compare against ground truth for the same camera
"$PY" - "$MODEL" "$OUT" <<'EOF'
import sys, json, os
import numpy as np
from PIL import Image

model, out = sys.argv[1], sys.argv[2]
src = open(os.path.join(model, "cfg_args")).read()
src = src.split("source_path='", 1)[1].split("'", 1)[0]

for frame in (870, 871, 872):
    gt_path = os.path.join(src, str(frame), "01.png")
    render_path = os.path.join(out, "frames", f"{frame:05d}.png")
    if not (os.path.exists(gt_path) and os.path.exists(render_path)):
        print("missing", frame); continue
    gt = np.array(Image.open(gt_path).convert("RGBA")).astype(np.float32) / 255.0
    rgb = gt[..., :3] * gt[..., 3:4] + (1.0 - gt[..., 3:4])
    gt_img = Image.fromarray((rgb * 255).astype(np.uint8))
    pred = Image.open(render_path).convert("RGB")
    # resize GT to the render size
    gt_r = gt_img.resize(pred.size, Image.LANCZOS)
    a = np.asarray(gt_r, dtype=np.float32) / 255.0
    b = np.asarray(pred, dtype=np.float32) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
    print(f"frame {frame}: render {pred.size} vs GT {gt_img.size}  PSNR={psnr:.2f} dB")
    gt_r.save(os.path.join(out, f"gt_{frame}.png"))
EOF

echo "=== smoke test done ==="
