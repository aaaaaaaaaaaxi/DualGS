#!/usr/bin/env bash
# Render BOTH collected batches as 1:1 square front videos on ONE node with all
# 8 of its GPUs, in parallel chunks.
#
# The frames of every model are split into NCHUNK contiguous chunks; each
# chunk is rendered by its own process on its own GPU.  The chunks are merged
# afterwards and the sequence is verified and encoded.
#
# The camera is the union camera (fitted on the gaussians of both batches), so
# the two videos have exactly the same framing and can be compared frame by
# frame.
#
#SBATCH --partition=i64m1tga800u8ka
#SBATCH --gres=gpu:a800:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=render_sq_node
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_sq_node_%j.log

set -uo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
export PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
cd /hpc2hdd/home/ntang745/workspace/DualGS

CAM_JSON=/hpc2hdd/home/ntang745/workspace/DualGS/renders/lilang_new_1f_100f_front_1to1/camera.json
SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
ST=110
ED=2219
FPS=30
# distinct suffix per parallel attempt -> no two jobs write the same frames
OUT_SUFFIX=${OUT_SUFFIX:-}
NCHUNK=4
REPO=/hpc2hdd/home/ntang745/workspace/DualGS

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] torch.cuda.is_available() = False -- exiting"
    exit 1
fi
echo "[ok] CUDA is usable"

for i in $(seq 1 120); do
    [ -f "$CAM_JSON" ] && break
    echo "[wait] waiting for the camera $CAM_JSON"
    sleep 30
done
[ -f "$CAM_JSON" ] || { echo "[wait] camera never appeared"; exit 1; }

TOTAL=$((ED - ST))
PER=$(( (TOTAL + NCHUNK - 1) / NCHUNK ))
GPU=0

for spec in "1f:lilang_new_1f" "100f:lilang_new_100f"; do
    tag=${spec%%:*}
    model=${spec##*:}
    MODEL=$REPO/trained_models/$model
    OUT=$REPO/renders/lilang_new_${tag}_front_1to1${OUT_SUFFIX}
    mkdir -p "$OUT"
    for c in $(seq 0 $((NCHUNK - 1))); do
        cst=$((ST + c * PER))
        ced=$((cst + PER))
        [ "$ced" -gt "$ED" ] && ced=$ED
        [ "$cst" -ge "$ED" ] && continue
        echo "[chunk] $tag frames $cst..$((ced-1)) on GPU $GPU"
        CUDA_VISIBLE_DEVICES=$GPU "$PY" scripts/render_front_video.py \
            -m "$MODEL" \
            -st "$cst" -e "$ced" \
            --cam square --cam_idx 1 \
            --camera_json "$CAM_JSON" \
            --width 1080 --height 1080 \
            --source_path "$SRC" \
            --out "$OUT/chunk_${cst}_${ced}" > "$OUT/chunk_${cst}_${ced}.log" 2>&1 &
        GPU=$((GPU + 1))
    done
done

echo "[wait] waiting for the chunk renders ..."
wait
echo "[info] chunk renders done at $(date)"

for spec in "1f:lilang_new_1f" "100f:lilang_new_100f"; do
    tag=${spec%%:*}
    OUT=$REPO/renders/lilang_new_${tag}_front_1to1${OUT_SUFFIX}
    mkdir -p "$OUT/frames"
    for d in "$OUT"/chunk_*; do
        [ -d "$d/frames" ] || continue
        cp -f "$d"/frames/*.png "$OUT/frames"/ 2>/dev/null
    done
    N=$(ls "$OUT"/frames/*.png 2>/dev/null | wc -l)
    echo "[merge] $tag: $N frames in $OUT/frames"
    "$PY" scripts/verify_front_frames.py "$OUT/frames" | tee "$OUT/verify.txt"
    bash scripts/encode_front_video.sh "$OUT/frames" "$OUT/lilang_new_${tag}_front_1to1.mp4" "$FPS" "$ST"
    "$PY" scripts/front_contact_sheet.py "$OUT/frames" "$OUT/contact_sheet.png" 4 2 360 || true
done

echo "=== done ==="
date
