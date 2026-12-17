#!/usr/bin/env bash
# Small end-to-end test of the transparent pipeline:
#   render 3 frames with a real alpha channel -> check against the reference
#   white-background render -> encode a tiny ProRes 4444 .mov -> probe it.
#
#SBATCH --partition=emergency_gpua40
#SBATCH --qos=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=test_alpha
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/test_alpha_%j.log

set -uo pipefail
export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new
REF=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_all_front_1to1
OUT=/hpc2hdd/home/ntang745/workspace/DualGS/renders/_test_alpha

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=== host: $(hostname) ==="; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] CUDA not usable on this node"; exit 1
fi

# frames 110-111 plus the two widest-sleeve probe frames
"$PY" scripts/render_front_video.py \
    -m "$MODEL" -st 110 -e 112 \
    --cam square --cam_idx 1 \
    --camera_json "$REF/camera.json" \
    --width 1080 --height 1080 --fov 40 \
    --transparent \
    --out "$OUT" || exit 1

echo "=== rendered files ==="
ls -la "$OUT/frames/"

echo "=== alpha statistics ==="
"$PY" - "$OUT/frames" <<'EOF'
import sys, os, numpy as np
from PIL import Image
for f in sorted(os.listdir(sys.argv[1])):
    if not f.endswith(".png"): continue
    a = np.array(Image.open(os.path.join(sys.argv[1], f)))
    al = a[..., 3]
    print(f"{f}  mode=RGBA  alpha min={al.min()} max={al.max()}  "
          f"opaque%={100*(al>128).mean():.2f}  transparent%={100*(al==0).mean():.2f}  "
          f"partial%={100*((al>0)&(al<255)).mean():.2f}")
EOF

echo "=== compare against the reference white render ==="
"$PY" scripts/check_alpha_frames.py "$OUT/frames" "$REF/frames" || exit 1

echo "=== encode a test mov ==="
bash scripts/encode_front_video_alpha.sh "$OUT/frames" "$OUT/test.mov" 30 110 || exit 1

echo "=== decode the mov back and check the alpha survived ==="
FF=/hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffmpeg
$FF -y -hide_banner -loglevel error -i "$OUT/test.mov" -frames:v 1 "$OUT/decoded.png"
"$PY" - "$OUT/decoded.png" "$OUT/frames/00110.png" <<'EOF'
import sys, numpy as np
from PIL import Image
d = np.array(Image.open(sys.argv[1]))
s = np.array(Image.open(sys.argv[2]))
print("decoded:", d.shape, d.dtype, "alpha min/max", d[...,3].min(), d[...,3].max())
print("source :", s.shape, s.dtype, "alpha min/max", s[...,3].min(), s[...,3].max())
comp = d[...,:3].astype(np.float64)/255*d[...,3:4]/255 + (1-d[...,3:4]/255)
src  = s[...,:3].astype(np.float64)/255
mse = float(np.mean((comp-src)**2))
print(f"decoded-over-white vs source RGB: PSNR={10*np.log10(1.0/max(mse,1e-15)):.2f} dB")
EOF

echo "=== done ==="; date
