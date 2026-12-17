#!/bin/bash
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:14:00
#SBATCH --job-name=render_eval
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/render_eval_%j.log
# 评估用渲染作业：渲染一批模型在【指定帧区间】上的 rig 原生机位渲染。
#
# 为什么要拆成短区间的小作业
# ------------------------
# 集群的 backfill 只回填"预计能在 15 分钟内结束"的作业（bf_max_time=900），
# 而 GPU 碎片化的现状下，长时限作业永远排在 FIFO 队尾抢不到卡。但渲染必须
# 完整跑完才能出结果，所以把 2109 帧切成若干小段，每段一个短时限作业，
# 就能走 backfill 通道抢碎片位并行推进。
#
# 口径与 5f 批次评估完全一致：rig 原生机位（--cam dataset --cam_idx 1）、
# 2048x1500、白底合成 GT。--cam dataset 是固定相机，与帧区间无关，
# 所以拆段渲染出来的帧与整批渲染逐像素一致。
#
# 环境变量：
#   MODEL      模型目录（trained_models/lilang_new_100f 等）
#   ST/ED      帧区间（闭区间，与 render_front_video.py 的 -e 独占语义不同）
#   OUT        渲染帧输出目录
#   W/H        分辨率
#
# 注意：#SBATCH 必须全部放在 shebang 之后、任何其它行之前 —— Slurm 只解析
# 第一个非注释非空行之前的 #SBATCH，写在 set -eo pipefail 后面会被整段忽略
# （表现为提交时报 "Invalid qos specification"，因为分区信息根本没传进去）。
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
DATASET=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new

: "${MODEL:?必须提供 MODEL}"
: "${ST:?必须提供 ST}"
: "${ED:?必须提供 ED}"
OUT=${OUT:-$REPO/renders/eval_datasetcam/$(basename "$MODEL")}
W=${W:-2048}
H=${H:-1500}
CAM_IDX=${CAM_IDX:-1}

cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

echo "=== host: $(hostname) job=$SLURM_JOB_ID ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正（与 train/eval 的 sbatch 一致）------------------------- #
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi

echo "[render] $MODEL  帧区间 [$ST, $ED]  -> $OUT"
# render_front_video.py 的 -e 是**独占**上界，这里传 ED+1
"$PY" scripts/render_front_video.py \
    -m "$MODEL" \
    -st "$ST" -e $((ED + 1)) \
    --cam dataset --cam_idx "$CAM_IDX" \
    --width "$W" --height "$H" \
    --out "$OUT"

NR=$(ls -1 "$OUT/frames" 2>/dev/null | wc -l)
echo "[render] 输出目录现有帧数 = $NR"
date
echo "=== done ==="
