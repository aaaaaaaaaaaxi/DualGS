#!/usr/bin/env bash
# 提交 32 机位 × 帧 910-1010 的三批评测作业（100f / 5f / 1f）。
#
#   bash scripts/submit_eval_32cam.sh [partition ...]
#
# 为什么需要重试：集群的 Account=root（ntang745 和 xzhu021 都在这个账号下）
# 经常把账号级"已提交作业数"打满，sbatch 会直接拒绝：
#     sbatch: error: AssocGrpSubmitJobsLimit
# 这个配额会随集群上其它作业跑完而释放，所以这里默认重试 40 次、每次隔 60 s。
#
# 换账号时注意：ntang745 与 xzhu021 **同属 Account=root**，换用户不一定能绕开
# 这个上限（只是换一个 Quota 计数）。提交前可用下面这行确认自己的账号：
#     scontrol show assoc | grep -A2 "UserName=$(whoami)"

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf
REPO=/hpc2hdd/home/ntang745/workspace/DualGS

MAX_TRY=${MAX_TRY:-40}        # 每个作业的提交尝试次数
RETRY_WAIT=${RETRY_WAIT:-60}  # 失败后等待秒数
ST=${ST:-910}
ED=${ED:-1010}                # 闭区间
NCAM=${NCAM:-32}
W=${W:-2048}
H=${H:-1500}
BATCHES=${BATCHES:-"lilang_new_100f lilang_new_5f lilang_new_1f"}

PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(emergency_gpua40 emergency_gpu long_gpu i64m1tga800ue)

submit_one() {
    local p=$1 tag=$2 model=$3
    local n=0
    while [ "$n" -lt "$MAX_TRY" ]; do
        n=$((n + 1))
        if sbatch \
            --partition="$p" \
            --job-name=eval32_${tag} \
            --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=08:00:00 \
            --export=ALL,ST=$ST,ED=$ED,NCAM=$NCAM,W=$W,H=$H,BATCHES="$model" \
            "$REPO/scripts/eval_metrics_32cam.sbatch"; then
            echo "[submit] ok: $p $tag (model=$model)"
            return 0
        fi
        echo "[submit] attempt $n/$MAX_TRY failed ($p $tag) -- retry in ${RETRY_WAIT}s"
        sleep "$RETRY_WAIT"
    done
    echo "[submit] GIVE UP: $p $tag"
    return 1
}

echo "[submit] 分区: ${PARTS[*]}"
echo "[submit] 批次: $BATCHES"
echo "[submit] 帧 $ST-$ED, 机位 0..$((NCAM-1))"

for p in "${PARTS[@]}"; do
    for model in $BATCHES; do
        tag=${model#lilang_new_}
        submit_one "$p" "$tag" "$model"
    done
done

echo "[submit] done -- watch with:  squeue -u \$USER"
