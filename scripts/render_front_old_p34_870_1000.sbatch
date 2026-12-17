#!/usr/bin/env bash
# Render the front view of the OLD batch (color_frames_lut) frames 870-1000
# (white background) as a PORTRAIT 3:4 1080x1440 video.
#
# This is the exact same pipeline as scripts/render_front_p34_870_1000.sbatch
# (which rendered the new lilang_new batch), only pointing at the old model:
#
#   MODEL = trained_models/lilang_new_old_lut/huangmeixi
#     ckt/point_cloud_<frame>.ply  covers frames 0-4 and 110-2218
#     cfg_args.source_path = .../Video_20260728_344_lilang/color_frames_lut
#
# Camera: the rig's own eye-level front camera (index 1) -- same viewpoint and
# perspective as the capture -- pulled back along its optical axis until the
# whole body fits the portrait frame (solved from the real gaussian positions
# of every frame, so the sleeves are never clipped).
#
# The camera is computed once and held fixed for all 131 frames.
#SBATCH --partition=i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=render_old_p34
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_old_p34_%j.log

set -euo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_old_lut/huangmeixi
# OUT / MP4 可用环境变量覆盖，方便同一渲染同时投到不同分区（避免输出冲突）
OUT=${OUT_DIR:-/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_old_lut_front_p34_870_1000}
MP4=${MP4_NAME:-lilang_new_old_lut_front_p34_870_1000.mp4}
CAM_IDX=1
FPS=30

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---------------------------------------------------------------- render ---
"$PY" scripts/render_front_video.py \
    -m "$MODEL" \
    -st 870 -e 1001 \
    --cam portrait --cam_idx "$CAM_IDX" \
    --width 1080 --height 1440 \
    --margin 0.95 \
    --out "$OUT"

# --------------------------------------------- sanity check vs. GT -------
# The portrait camera is pulled back, so it is NOT pixel-aligned with the
# ground truth. What we check instead: render the FIRST frame with the rig's
# exact native camera and compare against the GT image. That validates the
# PLY loader, the rasteriser, the white background and the camera convention.
"$PY" - "$MODEL" "$OUT" "$CAM_IDX" <<'EOF'
import sys, os, subprocess
import numpy as np
from PIL import Image

model, out, cam_idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
src = open(os.path.join(model, "cfg_args")).read().split("source_path='", 1)[1].split("'", 1)[0]

# render frame 870 through the rig's exact camera into a scratch dir
subprocess.run(
    ["/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python",
     "scripts/render_front_video.py", "-m", model, "-st", "870", "-e", "871",
     "--cam", "dataset", "--cam_idx", str(cam_idx),
     "--out", os.path.join(out, "_gtcheck")],
    check=True, cwd="/hpc2hdd/home/ntang745/workspace/DualGS")

gt = np.array(Image.open(os.path.join(src, "870", "%02d.png" % cam_idx)).convert("RGBA")).astype(np.float32)/255.0
rgb = gt[..., :3]*gt[..., 3:4] + (1.0 - gt[..., 3:4])
gt_img = Image.fromarray((rgb*255).astype(np.uint8))
pred = Image.open(os.path.join(out, "_gtcheck", "frames", "00870.png")).convert("RGB")
a = np.asarray(gt_img.resize(pred.size, Image.LANCZOS), dtype=np.float32)/255.0
b = np.asarray(pred, dtype=np.float32)/255.0
mse = float(np.mean((a-b)**2))
print(f"[check] rig-native render vs GT: {pred.size}  PSNR={10*np.log10(1.0/max(mse,1e-12)):.2f} dB")

# also report the subject bbox in the portrait render to confirm full body
for name in ("00870", "00935", "01000"):
    p = os.path.join(out, "frames", f"{name}.png")
    if not os.path.exists(p):
        continue
    im = np.array(Image.open(p).convert("RGB"))
    # non-white pixels = the rendered subject on the white background
    mask = (im.astype(np.int16).sum(axis=2) < 720)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        print(f"[check] {name}: empty"); continue
    H, W = im.shape[:2]
    print(f"[check] portrait {name}: subject bbox x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}] "
          f"of {W}x{H}  margins L{xs.min()} R{W-1-xs.max()} T{ys.min()} B{H-1-ys.max()}")
EOF

# ------------------------------------------------------------- encode ---
bash scripts/encode_front_video.sh "$OUT/frames" "$OUT/$MP4" "$FPS" 870

echo "=== done ==="
ls -la "$OUT"
date
