#!/bin/bash
#SBATCH --job-name=dualgs_node8
#SBATCH --partition=i64m1tga800u8ka
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH --time=6:00:00
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/slurm_node8_%j.out

# 整节点 8 卡作业：一次占满一个节点的 8 张卡，在节点内并行跑 8 个 5 帧段。
#
# 为什么用这个模式
# --------------
# 集群上 7 个常规分区的每个 QOS 对我都有独立配额，但它们的节点已经被别人占满，
# 我实测只能同时跑起 14 段。而 u8ka 系列分区 PriorityJobFactor=1（最低优先级），
# 反而没人抢：gpu1-23 整节点空闲（8×A800 + 64 核），一次占满能跑 8 个段，
# 相当于 8 个单卡作业，但只占 1 个 Slurm 作业槽位。
#
# QOS 限制：i64m1tga800u8ka 的 MaxTRESPU 是 gres/gpu=16、MaxCPUsPerUser=128，
# 所以同一时刻最多只能跑起 2 个这样的节点作业（2×8 卡 / 2×64 核）。
#
# 输入(环境变量):
#   SEGMENTS  必填，形如 "110:115 115:120"，每段 5 帧，最多 8 段（= 8 张卡）
#   MODEL_ROOT 输出根目录，默认 lilang_new_5f
#
# 注意：不能用 set -u（conda deactivate.d 会引用未定义变量）。
set -eo pipefail

: "${SEGMENTS:?必须提供 SEGMENTS，形如 '110:115 115:120'}"

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
MODEL_ROOT="${MODEL_ROOT:-lilang_new_5f}"
cd "$REPO"

source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate dualgs

echo "[node8] 作业 $SLURM_JOB_ID 节点 $(hostname) 分区 $SLURM_JOB_PARTITION"
echo "[node8] 段列表: $SEGMENTS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "[node8] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  nproc=$(nproc)"

PIDS=()
SLOT=0

wait_wave() {
  local rc=0 p
  for p in "${PIDS[@]}"; do
    if ! wait "$p"; then
      echo "[node8] !! 进程 $p 退出码非 0"
      rc=1
    fi
  done
  PIDS=()
  SLOT=0
  return $rc
}

for seg in $SEGMENTS; do
  st=${seg%%:*}
  ed=${seg##*:}
  model_name="${MODEL_ROOT}/huangmeixi_${st}_${ed}"
  flat=$(echo "$model_name" | tr '/' '_')
  echo "[node8] 启动 GPU$SLOT  段 ${st}-${ed}  -> ${model_name}"
  EXPLICIT_GPU=1 \
  CUDA_VISIBLE_DEVICES=$SLOT \
  FRAME_ST="$st" FRAME_ED="$ed" MODEL_NAME="$model_name" \
    bash scripts/train_seg_one.sh > "logs/node8_${flat}.out" 2>&1 &
  PIDS+=($!)
  SLOT=$((SLOT + 1))
  if [ "$SLOT" -ge 8 ]; then
    wait_wave || echo "[node8] 本轮有段失败，继续下一轮"
  fi
done

if [ "${#PIDS[@]}" -gt 0 ]; then
  wait_wave || echo "[node8] 最后一轮有段失败"
fi

echo "[node8] 作业 $SLURM_JOB_ID 结束"
