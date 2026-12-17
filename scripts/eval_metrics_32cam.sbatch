#!/usr/bin/env bash
# 32 机位 × 帧 910-1010 的三批对比评测（100f / 5f / 1f），用仓库原生 metrics.py。
#
# 与单视角评测的关键差别：
#   * 相机：遍历 --cam dataset 的 cam_idx 0..31（数据集 32 个真实机位），
#           每个机位单独一次渲染调用，输出到 cam_NN/frames/
#   * GT：每个机位一份（<帧>/<NN>.png 合成白底 + LANCZOS 降采样）
#   * metrics.py：每个 (batch, 机位) 一个 chunk（101 帧），
#           靠 metrics.py 自己的 for method in os.listdir(train/) 循环
#
# 分块原因同单视角版：metrics.py 的 readImages() 一次性把整个 method 的图像
# 搬进 GPU，101 帧 × 2 × 36.9MB ≈ 7.5 GB/块，安全。
#
# 参数可用环境变量覆盖（ST/ED/NCAM/BATCHES/W/H）以便做小规模冒烟测试。

#SBATCH --partition=emergency_gpua40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=eval_32cam
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/eval_32cam_%j.log

set -eo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf

# 换账号跑时 HOME 会变，torch hub 缓存路径也会变 -> 指向共享缓存，
# 否则 LPIPS 的 vgg.pth 会重新下载（需要外网）。目录对 tonggehuang_team 可读。
export TORCH_HOME=${TORCH_HOME:-/hpc2hdd/home/ntang745/.cache/torch}

PY=/hpc2hdd/home/ntang745/.conda/envs/dualgs/bin/python
REPO=/hpc2hdd/home/ntang745/workspace/DualGS
DATASET=/hpc2hdd/home/ntang745/workspace/HiFiHuman/huangmeixi/Video_20260728_344_lilang_new
RENDERS=$REPO/renders/eval32
EVALDIR=$REPO/eval

ST=${ST:-910}
ED=${ED:-1010}          # 闭区间
NCAM=${NCAM:-32}
W=${W:-2048}
H=${H:-1500}
BATCHES=${BATCHES:-"lilang_new_100f lilang_new_5f lilang_new_1f"}
GTDIR=$EVALDIR/gt32_${W}_${H}

cd "$REPO"

echo "=== host: $(hostname) ==="
date
echo "=== 参数: 帧 $ST-$ED | 机位 0..$((NCAM-1)) | $W x $H | 批次: $BATCHES ==="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正 ---- #
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi

# ---- GPU 可能被别人占住 -> 自动 requeue ---- #
SCONTROL=""
for c in /opt/slurm/bin/scontrol /usr/bin/scontrol /usr/local/bin/scontrol /opt/slurm/sbin/scontrol; do
    [ -x "$c" ] && { SCONTROL="$c"; break; }
done
RETRY_FILE=$REPO/logs/.eval_32cam_retry
MAX_RETRY=${MAX_RETRY:-8}

requeue_self() {
    local why=$1 n
    n=$(cat "$RETRY_FILE" 2>/dev/null || echo 0)
    n=$((n + 1))
    echo "$n" > "$RETRY_FILE"
    if [ "$n" -gt "$MAX_RETRY" ]; then
        echo "[retry] giving up after $n attempts ($why)"
        return 1
    fi
    echo "[retry] $why (attempt $n) -> requeue via ${SCONTROL:-<none>}"
    [ -z "$SCONTROL" ] && return 1
    "$SCONTROL" requeue "$SLURM_JOB_ID" || return 1
    sleep 10
}

if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[check] torch.cuda.is_available() = False"
    requeue_self "CUDA not usable on this node" || exit 1
    exit 0
fi
echo "[ok] CUDA is usable"
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

# ================= 1. GT（32 机位共用，与批次无关） ================= #
echo ""
echo "########## 准备 GT（$NCAM 机位 × $((ED-ST+1)) 帧） ##########"
for c in $(seq 0 $((NCAM-1))); do
    cn=$(printf "cam_%02d" "$c")
    have=$(ls -1 "$GTDIR/$cn" 2>/dev/null | wc -l)
    need=$((ED-ST+1))
    if [ "$have" -ge "$need" ]; then
        echo "[gt] $cn 已有 $have 张，跳过"
        continue
    fi
    echo "[gt] $cn -> $GTDIR/$cn"
    "$PY" scripts/prepare_eval_gt.py \
        --src "$DATASET" --st $ST --ed $ED --cam_idx "$c" \
        --width $W --height $H --out "$GTDIR/$cn" --workers 8
done

# ================= 2. 逐批：渲染 32 机位 → 建 scene → 评测 ================= #
for BATCH in $BATCHES; do
    MODEL=$REPO/trained_models/$BATCH
    echo ""
    echo "############################################################"
    echo "### 批次: $BATCH   (model=$MODEL)"
    echo "############################################################"
    if [ ! -f "$MODEL/ckt/point_cloud_${ST}.ply" ]; then
        echo "[fail] $MODEL/ckt/point_cloud_${ST}.ply 不存在，跳过该批次"
        continue
    fi

    # ---- 2.1 渲染 32 机位 ---- #
    for c in $(seq 0 $((NCAM-1))); do
        cn=$(printf "cam_%02d" "$c")
        OUT=$RENDERS/$BATCH/$cn
        have=$(ls -1 "$OUT/frames" 2>/dev/null | wc -l)
        need=$((ED-ST+1))
        if [ "$have" -ge "$need" ]; then
            echo "[render] $BATCH/$cn 已有 $have 帧，跳过"
            continue
        fi
        echo "[render] $BATCH/$cn (cam_idx=$c) -> $OUT"
        "$PY" scripts/render_front_video.py \
            -m "$MODEL" \
            -st $ST -e $((ED+1)) \
            --cam dataset --cam_idx "$c" \
            --width $W --height $H \
            --source_path "$DATASET" \
            --out "$OUT" || { requeue_self "render failed ($BATCH/$cn)" || exit 1; exit 0; }
        got=$(ls -1 "$OUT/frames" 2>/dev/null | wc -l)
        if [ "$got" -lt "$need" ]; then
            echo "[fail] $BATCH/$cn 渲染帧数不足 ($got < $need)"
            exit 1
        fi
    done

    # ---- 2.2 建 scene（每机位一个 chunk） ---- #
    SCENE=$EVALDIR/$BATCH
    echo "[scene] 搭建 $SCENE"
    rm -rf "$SCENE/train"
    "$PY" scripts/build_eval_scene.py \
        --renders "$RENDERS/$BATCH" --gt "$GTDIR" --out "$SCENE" \
        --st $ST --ed $ED --chunk $((ED-ST+1)) --cams "$NCAM"

    # ---- 2.3 评测 ---- #
    echo "[eval] 跑原生 metrics.py"
    "$PY" scripts/run_metrics_eval.py \
        -m "$SCENE" \
        --verify_cache \
        --agg_out "$SCENE/eval_summary.json"
done

# ================= 3. 汇总三批对比 ================= #
echo ""
echo "=== 三批对比（$NCAM 机位 × 帧 $ST-$ED）==="
"$PY" - "$EVALDIR" "$BATCHES" "$ST" "$ED" <<'EOF'
import json, os, sys
import numpy as np
evaldir, batches, st, ed = sys.argv[1], sys.argv[2].split(), int(sys.argv[3]), int(sys.argv[4])
print(f"{'批次':<20}{'PSNR均值':>10}{'PSNR中位':>10}{'SSIM均值':>10}{'LPIPS均值':>11}{'帧数':>8}")
print("-" * 69)
for b in batches:
    p = os.path.join(evaldir, b, "eval_summary.json")
    if not os.path.exists(p):
        print(f"{b:<20}{'(未完成)':>10}")
        continue
    d = json.load(open(p))
    s = d["summary"]; pv = d["per_view"]
    print(f"{b:<20}{s['PSNR_mean']:>10.4f}{s['PSNR_median']:>10.4f}"
          f"{s['SSIM_mean']:>10.4f}{s['LPIPS_mean']:>11.4f}{s['n_frames']:>8}")
    # 分机位
    per_cam = {}
    for k, v in pv["PSNR"].items():
        cam = k.split("|")[0] if "|" in k else k
        per_cam.setdefault(cam, []).append(v)
    if len(per_cam) > 1:
        vals = np.array([np.mean(v) for v in per_cam.values()])
        print(f"    分机位 PSNR: 均值 {vals.mean():.4f}  最低机位 {vals.min():.4f}  最高机位 {vals.max():.4f}  标准差 {vals.std():.4f}")
EOF
echo "=== done ==="
date
ls -la "$EVALDIR"
