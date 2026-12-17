#!/bin/bash
#SBATCH --job-name=dualgs_seg
#SBATCH --partition=i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/slurm_%j.out

# 分段训练通用脚本。通过 sbatch --export 传入变量：
#   FRAME_ST   起始帧（含）
#   FRAME_ED   结束帧（不含，与 run.sh 里 --frame_ed 语义一致）
#   MODEL_NAME 输出模型目录名
# 例：
#   sbatch --export=ALL,FRAME_ST=200,FRAME_ED=300,MODEL_NAME=huangmeixi_200_300 \
#          scripts/train_huangmeixi_seg.sbatch
# CPU/内存用命令行覆盖（优先级高于脚本里的 #SBATCH 指令）：
#   sbatch --cpus-per-task=6 --mem=64G --export=ALL,... scripts/train_huangmeixi_seg.sbatch
# 说明：parallel_load 用 12 线程加载图像，3 核明显欠配；同一分区不同节点实测
#       9.9~15.8 分钟/帧的差异就来自这类 CPU 争抢，节点空闲时应调大 --cpus-per-task。
# 注意：这里不能用 set -u。conda 的 deactivate.d 脚本会引用未定义变量
# _CONDA_PYTHON_SYSCONFIGDATA_NAME_USED，在 set -u 下会直接退出。
set -eo pipefail

: "${FRAME_ST:?必须提供 FRAME_ST}"
: "${FRAME_ED:?必须提供 FRAME_ED}"
: "${MODEL_NAME:?必须提供 MODEL_NAME}"

SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
MODEL=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/${MODEL_NAME}

# MODEL_NAME 可以带一层子目录（如 lilang_new_10f/huangmeixi_110_120），
# 但日志文件名里不能带 / —— 扁平化后当 tag 用。
LOG_TAG=$(echo "$MODEL_NAME" | tr '/' '_')
LOG_DIR=/hpc2hdd/home/ntang745/workspace/DualGS/logs/$(dirname "$LOG_TAG")
mkdir -p "$LOG_DIR"

source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate dualgs

cd /hpc2hdd/home/ntang745/workspace/DualGS

# --- GPU 可见性修正 -------------------------------------------------------
# 在 gpu3-* (A40) 上实测：作业 cgroup 只暴露分配到的那一张卡、驱动把它重编号为
# index 0，但 Slurm 仍把 CUDA_VISIBLE_DEVICES 设成节点物理索引，于是 torch 报
# "No CUDA GPUs are available"（nvidia-smi 却看起来正常）。
# gpu1-* (A800) 上 Slurm 的值本身就是对的，所以只在"只看得见 1 张卡"时才改写。
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, 原始 CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

# --- GPU 占用采样器 ---------------------------------------------------
# 集群策略：利用率需持续高于 20%，否则连续 9 小时后作业会被管理员结束。
# 作业内 nvidia-smi 只枚举出被分配的那一张卡（index 0），不能用 -i 过滤。
nohup bash scripts/gpu_sampler.sh "logs/gpu_usage_${LOG_TAG}.csv" > /dev/null 2>&1 &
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
