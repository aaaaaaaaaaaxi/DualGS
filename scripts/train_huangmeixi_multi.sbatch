#!/bin/bash
# 8 卡独占节点的多段并行训练脚本。
#
# 为什么需要
# ----------
# A800 池（gpu1-*）现在是碎片化状态：96 张卡里只用了 61 张，剩下 35 张散落在
# 11 个节点上（每节点空 2~5 张）。Slurm 的 backfill 抢这些 1 卡碎片时，
# 按 Priority（= 提交后等待时长）排序，队列里那批老作业优先，本账号的新作业
# 一直排不上 —— 实测 emergency_gpu 分区有 91 个 PENDING，其中 Reason=Priority
# 的只有本账号自己的 23 个（别人的都是 DependencyNeverSatisfied，永不调度），
# 空闲卡却分不到。
#
# i64m1tga800u8ka 分区强制整节点申请（他人作业写的是 gres:gpu:a800:8），
# 队列只有 16 个 PENDING，且调度器按整节点分配、不存在 1 卡碎片竞争，
# 是绕开碎片化最直接的通道。
#
# 用法
# ----
#   sbatch --export=ALL,SEG_LIST=110:111,112:113,... scripts/train_huangmeixi_multi.sbatch
#   SEG_LIST 是 "起始帧:结束帧" 的逗号分隔列表，每项一个段、一个 GPU。
#   段数不得超过实际拿到的卡数。
#
# 注意：这里不能用 set -u（conda 的 deactivate.d 脚本会引用未定义变量）。
set -eo pipefail

: "${SEG_LIST:?必须提供 SEG_LIST}"

SRC=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
REPO=/hpc2hdd/home/ntang745/workspace/DualGS
OUT_ROOT=${OUT_ROOT:-lilang_new_1f/segments}

source /opt/slurm/slurm_conf/bin/slurm_profile.sh 2>/dev/null || true
source /hpc2ssd/softwares/anaconda3/etc/profile.d/conda.sh
conda activate dualgs

cd "$REPO"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
echo "[multi] 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PIDS=()
TAGS=()
i=0
IFS=',' read -ra SEGS <<< "${SEG_LIST:-}"
if [ "${#SEGS[@]}" -eq 0 ] || [ -z "${SEGS[0]}" ]; then
    echo "[multi] SEG_LIST 为空，仅做环境自检（不训练）"
    python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
    exit 0
fi
for seg in "${SEGS[@]}"; do
    [ -z "$seg" ] && continue
    st="${seg%%:*}"
    ed="${seg##*:}"
    if [ "$i" -ge "$NGPU" ]; then
        echo "[multi] 段 $st-$ed 超出可用 GPU 数 ($NGPU)，跳过"
        continue
    fi
    MODEL_NAME="${OUT_ROOT}/huangmeixi_${st}_${ed}"
    LOG_TAG=$(echo "$MODEL_NAME" | tr '/' '_')
    mkdir -p "logs/$(dirname "$LOG_TAG")"
    echo "[multi] 启动 seg ${st}-${ed} -> GPU $i, 日志 logs/train_${LOG_TAG}.log"
    CUDA_VISIBLE_DEVICES=$i python train.py \
      -s "$SRC" \
      -m "$REPO/trained_models/${MODEL_NAME}" \
      --frame_st "$st" --frame_ed "$ed" \
      --iterations 30000 --subseq_iters 15000 \
      --training_mode 0 \
      --parallel_load \
      -r 2 > "logs/train_${LOG_TAG}.log" 2>&1 &
    PIDS+=($!)
    TAGS+=("${st}-${ed}")
    i=$((i+1))
done

echo "[multi] 共启动 ${#PIDS[@]} 个段，等待完成"
fail=0
for idx in "${!PIDS[@]}"; do
    if wait "${PIDS[$idx]}"; then
        echo "[multi] 段 ${TAGS[$idx]} 完成"
    else
        echo "[multi] 段 ${TAGS[$idx]} 失败/被杀"
        fail=1
    fi
done
echo "[multi] 全部结束 (fail=$fail)"
exit $fail
