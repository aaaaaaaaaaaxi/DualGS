#!/usr/bin/env bash
# Encode a rendered RGBA PNG sequence into a QuickTime .mov that keeps a REAL
# alpha channel (Apple ProRes 4444 / yuva444p10le).
#
# H.264 cannot carry alpha, so a transparent .mov has to use one of the alpha
# capable codecs.  ProRes 4444 is the one every NLE / compositing tool reads.
#
# Usage: bash scripts/encode_front_video_alpha.sh <frames_dir> <out.mov> [fps] [start_frame]
set -euo pipefail

FRAMES_DIR=${1:?frames dir}
OUT=${2:?output mov}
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
    -c:v prores_ks -profile:v 4 \
    -pix_fmt yuva444p10le \
    -vendor apl0 \
    "$OUT"

ls -la "$OUT"
"$FFPROBE" -v error -select_streams v:0 -count_frames \
    -show_entries stream=codec_name,profile,width,height,nb_read_frames,r_frame_rate,pix_fmt \
    -show_entries format=duration,size \
    -of csv=p=0 "$OUT"
