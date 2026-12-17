#!/bin/bash
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --job-name=eval_metrics
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/eval_metrics_%j.log
# 评估作业：对一个已完成渲染的批次跑原生 metrics.py，算 PSNR / SSIM / LPIPS。
#
# 口径与 5f 批次评估（11-28）**完全一致**，保证数值可直接横向比较：
#   - 渲染帧：rig 原生机位（--cam dataset --cam_idx 1），2048x1500
#   - GT：eval/gt_2048_1500/（RGBA 合成白底后 LANCZOS 降采样），已就绪
#   - 指标：SSIM(fused-ssim CUDA) / PSNR / LPIPS(VGG)，走仓库原生 metrics.py
#     （scripts/run_metrics_eval.py 只做两处数值等价的处理：关梯度 + 缓存 LPIPS）
#
# 环境变量：
#   BATCH   批次名（lilang_new_100f / lilang_new_1f）
#   ST/ED   帧范围（闭区间）
#   CHUNK   metrics.py 分块大小（200 帧/块，控制显存）
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python

: "${BATCH:?必须提供 BATCH}"
ST=${ST:-110}
ED=${ED:-2218}
CHUNK=${CHUNK:-200}
W=${W:-2048}
H=${H:-1500}
GTDIR=$REPO/eval/gt_${W}_${H}
RENDERS=$REPO/renders/eval_datasetcam/$BATCH
SCENE=$REPO/eval/$BATCH
NEED=$((ED - ST + 1))

cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

echo "=== host: $(hostname) job=$SLURM_JOB_ID batch=$BATCH ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正 --------------------------------------------------------- #
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi

# ---- 前置检查 ---- #
NR=$(ls -1 "$RENDERS/frames" 2>/dev/null | wc -l)
echo "[check] 渲染帧数 = $NR / 需要 $NEED"
if [ "$NR" -lt "$NEED" ]; then
    echo "[fail] 渲染帧不足，不评估"
    exit 1
fi
NG=$(ls -1 "$GTDIR" 2>/dev/null | wc -l)
echo "[check] GT 帧数 = $NG"
if [ "$NG" -lt "$NEED" ]; then
    echo "[fail] GT 不足，不评估"
    exit 1
fi

# ---- 1) 搭 scene（软链接，零额外磁盘）---- #
echo "[scene] 搭建 $SCENE (chunk=$CHUNK)"
rm -rf "$SCENE/train"
"$PY" scripts/build_eval_scene.py \
    --renders "$RENDERS/frames" --gt "$GTDIR" --out "$SCENE" \
    --st "$ST" --ed "$ED" --chunk "$CHUNK"

# ---- 2) 跑原生 metrics.py ---- #
echo "[eval] 跑原生 metrics.py"
"$PY" scripts/run_metrics_eval.py \
    -m "$SCENE" \
    --verify_cache \
    --agg_out "$SCENE/eval_summary.json"

echo
echo "=== 汇总 ==="
date
"$PY" -c "
import json
d = json.load(open('$SCENE/eval_summary.json'))['summary']
print('--- $BATCH ---')
for k in ('n_frames','PSNR_mean','PSNR_median','PSNR_min','PSNR_max',
          'SSIM_mean','SSIM_median','LPIPS_mean','LPIPS_median'):
    if k in d:
        print(f'  {k:<14}{d[k]}')
"
echo "=== done ==="
