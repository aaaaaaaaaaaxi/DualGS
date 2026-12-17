#!/bin/bash
# 单个 5 帧段的训练进程体。供两种作业共用：
#   1) train_huangmeixi_seg.sbatch —— 单卡作业（一段一个作业）
#   2) train_node8.sbatch          —— 整节点 8 卡作业（一个作业里 8 个进程并行）
#
# 输入(环境变量):
#   FRAME_ST / FRAME_ED  帧区间 [st, ed)，右开，与 train.py --frame_ed 语义一致
#   MODEL_NAME           输出模型目录（可带一层子目录，如 lilang_new_5f/huangmeixi_110_115）
#   EXPLICIT_GPU=1       调用方已经正确设置了 CUDA_VISIBLE_DEVICES，禁用自动修正
#
# 注意：这里不能用 set -u。conda 的 deactivate.d 脚本会引用未定义变量
# _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED，在 set -u 下会直接退出。
set -eo pipefail

: "${FRAME_ST:?必须提供 FRAME_ST}"
: "${FRAME_ED:?必须提供 FRAME_ED}"
: "${MODEL_NAME:?必须提供 MODEL_NAME}"

SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/${MODEL_NAME}

# MODEL_NAME 可以带一层子目录（如 lilang_new_5f/huangmeixi_110_115），
# 但日志文件名里不能带 / —— 扁平化后当 tag 用。
LOG_TAG=$(echo "$MODEL_NAME" | tr '/' '_')
LOG_DIR=/hpc2hdd/home/ntang745/workspace/DualGS/logs/$(dirname "$LOG_TAG")
mkdir -p "$LOG_DIR"

source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate dualgs

cd /hpc2hdd/home/ntang745/workspace/DualGS

# --- GPU 可见性 --------------------------------------------------------
# 单卡作业(gpu3-* A40)：作业 cgroup 只暴露分配到的那一张卡、驱动把它重编号为
# index 0，但 Slurm 仍把 CUDA_VISIBLE_DEVICES 设成节点物理索引(如 5)，于是
# torch 报 "No CUDA GPUs are available"（nvidia-smi 却看起来正常）。
# 修法：仅当 nvidia-smi 只看得到 1 张卡时强制 CUDA_VISIBLE_DEVICES=0。
#
# 整节点 8 卡作业：调用方把 CUDA_VISIBLE_DEVICES 设成 0..7 中的一个，
# 此时 nvidia-smi 同样只看得到 1 张卡，**不能**套用上面的修正，否则 8 个进程
# 会全部落到 GPU 0。用 EXPLICIT_GPU=1 区分这两种情况。
# --- 加载线程数 -------------------------------------------------------
# 留作可调旋钮。实测把整节点模式的加载线程从 12 降到 4 对速度没有影响
# （每帧 15.6 分钟 vs 15.7 分钟，GPU 利用率都是 55%），说明瓶颈不是线程超订，
# 因此这里保持默认 12（与已验证的 48 段一致）。
export DUALGS_LOAD_THREADS="${DUALGS_LOAD_THREADS:-12}"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "${EXPLICIT_GPU:-0}" != "1" ]; then
  if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
  fi
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# --- GPU 占用采样器 ----------------------------------------------------
# 集群策略：利用率需持续高于 20%，否则连续 9 小时后作业会被管理员结束。
# 作业内 nvidia-smi 只枚举出本进程可见的那张卡，不能用 -i 过滤。
# 整节点模式下 nvidia-smi 会列出节点上全部 8 张卡，传物理索引只采自己那张
SAMPLE_ARGS=("logs/gpu_usage_${LOG_TAG}.csv")
[ "${EXPLICIT_GPU:-0}" = "1" ] && SAMPLE_ARGS+=("${CUDA_VISIBLE_DEVICES}")
nohup bash scripts/gpu_sampler.sh "${SAMPLE_ARGS[@]}" > /dev/null 2>&1 &
SAMPLER_PID=$!
trap 'kill $SAMPLER_PID 2>/dev/null' EXIT

python train.py \
  -s "$SRC" \
  -m "$MODEL" \
  --frame_st "$FRAME_ST" --frame_ed "$FRAME_ED" \
  --iterations 30000 --subseq_iters 15000 \
  --training_mode 0 \
  --parallel_load \
  -r 2 > "logs/train_${LOG_TAG}.log" 2>&1
