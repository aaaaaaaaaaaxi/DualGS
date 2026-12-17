#!/usr/bin/env bash
# Encode the rendered front-view PNG sequence into an MP4 (H.264, yuv420p).
# Usage: bash scripts/encode_front_video.sh <frames_dir> <out.mp4> [fps] [start_frame]
set -euo pipefail

FRAMES_DIR=${1:?frames dir}
OUT=${2:?output mp4}
FPS=${3:-30}
START=${4:-0}

COUNT=$(ls "$FRAMES_DIR"/*.png 2>/dev/null | wc -l)
echo "[encode] $COUNT frames in $FRAMES_DIR -> $OUT @ ${FPS}fps"

# 作业环境的 PATH 里可能没有 ffmpeg（之前就因此报过 command not found），
# 这里显式探测可执行文件路径，找不到再报错。
FFMPEG=$(command -v ffmpeg || true)
if [ -z "$FFMPEG" ]; then
  for c in /usr/bin/ffmpeg /usr/local/bin/ffmpeg /opt/slurm/bin/ffmpeg \
           /hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffmpeg \
           "$HOME"/.conda/envs/*/bin/ffmpeg; do
    [ -x "$c" ] && { FFMPEG=$c; break; }
  done
fi
FFPROBE=$(command -v ffprobe || true)
if [ -z "$FFPROBE" ]; then
  for c in /usr/bin/ffprobe /usr/local/bin/ffprobe \
           /hpc2hdd/home/ntang745/workspace/ffmpeg/ffmpeg-4.4-amd64-static/ffprobe; do
    [ -x "$c" ] && { FFPROBE=$c; break; }
  done
fi
FFPROBE=${FFPROBE:-/usr/bin/ffprobe}
[ -x "$FFMPEG" ] || { echo "[encode] 找不到 ffmpeg" >&2; exit 127; }
echo "[encode] using $FFMPEG"

"$FFMPEG" -y -hide_banner -loglevel warning \
    -framerate "$FPS" \
    -start_number "$START" \
    -i "$FRAMES_DIR/%05d.png" \
    -c:v libx264 -preset slow -crf 18 \
    -pix_fmt yuv420p \
    -movflags +faststart \
    "$OUT"

ls -la "$OUT"
"$FFPROBE" -v error -show_entries format=duration,size \
    -show_entries stream=width,height,nb_frames,r_frame_rate \
    -of default=noprint_wrappers=1 "$OUT"
