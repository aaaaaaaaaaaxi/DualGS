#!/usr/bin/env bash
# 5 帧批 (lilang_new_5f) 的 VQ/GS 渲染评测 —— 用仓库原生 metrics.py。
#
# 为什么必须重渲染：已有的渲染用的是 `square` 相机（沿光轴拉远 1.12 m 并
# 重新瞄准 yaw/pitch），与 GT 原图**不是像素对齐**的，拿它算 PSNR 没有意义。
# 只有 `--cam dataset`（数据集真实内参外参）才与 GT 对齐。
#
# 流程：
#   1. 用 rig 原生机位渲染 5f 批 2109 帧（2048x1500 = GT 原分辨率的一半，
#      与 render_all_1to1.sbatch 里 _gtcheck 用的分辨率一致）
#   2. 准备 GT：RGBA 合成到白底 + LANCZOS 降到同分辨率
#   3. 按 200 帧分块搭出 metrics.py 要的 <scene>/train/<chunk>/{renders,gt}
#      （分块是为了绕开 readImages() 把全部图像一次性搬进 GPU 的显存问题）
#   4. 跑原生 metrics.py（通过 scripts/run_metrics_eval.py 包装：
#      关梯度 + 缓存 LPIPS criterion，数值等价）
#
# 顺序很重要：**先跑完 5f 主目标**，再跑第一轮基线；万一作业超时，
# 5f 的结果也已经落盘。

#SBATCH --partition=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=eval_metrics_5f
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/eval_metrics_5f_%j.log

set -eo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf

PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
REPO=/hpc2hdd/home/ntang745/workspace/DualGS
DATASET=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
RENDERS=$REPO/renders/eval_datasetcam
EVALDIR=$REPO/eval
# ST/ED/CHUNK/CAM_IDX/W/H 可用环境变量覆盖（冒烟测试用小区间）
ST=${ST:-110}
ED=${ED:-2218}
CAM_IDX=${CAM_IDX:-1}
W=${W:-2048}
H=${H:-1500}
CHUNK=${CHUNK:-200}
# 注意：GTDIR 必须在 W/H 赋值之后展开
GTDIR=$EVALDIR/gt_${W}_${H}
# 冒烟测试时只跑一个模型：ONLY_5F=1 跳过第一轮基线
ONLY_5F=${ONLY_5F:-0}

cd "$REPO"

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正（同 compress sbatch）------------------------------------ #
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

render_and_eval() {
    local NAME=$1        # 场景名，如 lilang_new_5f
    local MODEL=$2       # 模型目录
    local OUT=$RENDERS/$NAME

    echo ""
    echo "############################################################"
    echo "### $NAME  (model=$MODEL)"
    echo "############################################################"

    if [ ! -f "$MODEL/ckt/point_cloud_${ST}.ply" ]; then
        echo "[fail] $MODEL/ckt/point_cloud_${ST}.ply 不存在"
        return 1
    fi

    # ---------------- 1. 渲染（rig 原生机位）---------------- #
    if [ -d "$OUT/frames" ] && [ "$(ls -1 "$OUT/frames" 2>/dev/null | wc -l)" -ge $((ED-ST+1)) ]; then
        echo "[render] 已有 $((ED-ST+1)) 帧，跳过渲染"
    else
        echo "[render] $NAME -> $OUT"
        "$PY" scripts/render_front_video.py \
            -m "$MODEL" \
            -st $ST -e $((ED+1)) \
            --cam dataset --cam_idx $CAM_IDX \
            --width $W --height $H \
            --out "$OUT"
    fi
    local NR=$(ls -1 "$OUT/frames" 2>/dev/null | wc -l)
    echo "[render] $NAME 帧数 = $NR"
    if [ "$NR" -lt $((ED-ST+1)) ]; then
        echo "[fail] $NAME 渲染帧数不足 ($NR < $((ED-ST+1)))"
        return 1
    fi

    # ---------------- 2. GT ---------------- #
    if [ ! -d "$GTDIR" ] || [ "$(ls -1 "$GTDIR" 2>/dev/null | wc -l)" -lt $((ED-ST+1)) ]; then
        echo "[gt] 准备 GT ($W x $H, 白底合成)"
        "$PY" scripts/prepare_eval_gt.py \
            --src "$DATASET" --st $ST --ed $ED --cam_idx $CAM_IDX \
            --width $W --height $H --out "$GTDIR" --workers 8
    else
        echo "[gt] 已存在 $((ED-ST+1)) 张 GT，跳过"
    fi

    # ---------------- 3. 搭 scene ---------------- #
    local SCENE=$EVALDIR/$NAME
    echo "[scene] 搭建 $SCENE (chunk=$CHUNK)"
    rm -rf "$SCENE/train"
    "$PY" scripts/build_eval_scene.py \
        --renders "$OUT/frames" --gt "$GTDIR" --out "$SCENE" \
        --st $ST --ed $ED --chunk $CHUNK

    # ---------------- 4. 评测 ---------------- #
    echo "[eval] 跑原生 metrics.py"
    "$PY" scripts/run_metrics_eval.py \
        -m "$SCENE" \
        --verify_cache \
        --agg_out "$SCENE/eval_summary.json"
}

# ---- 主目标：5 帧批 ---- #
render_and_eval lilang_new_5f "$REPO/trained_models/lilang_new_5f"

# ---- 基线：第一轮 ---- #
if [ "$ONLY_5F" != "1" ]; then
    render_and_eval lilang_new "$REPO/trained_models/lilang_new"
fi

echo ""
echo "=== 汇总 ==="
date
for s in lilang_new_5f lilang_new; do
    if [ -f "$EVALDIR/$s/eval_summary.json" ]; then
        echo "--- $s ---"
        "$PY" -c "
import json,sys
d=json.load(open('$EVALDIR/$s/eval_summary.json'))['summary']
for k in ['n_frames','PSNR_mean','PSNR_median','SSIM_mean','SSIM_median','LPIPS_mean','LPIPS_median']:
    print(f'  {k:14s} {d.get(k)}')
"
    fi
done
echo "=== done ==="
ls -la "$EVALDIR"
date
