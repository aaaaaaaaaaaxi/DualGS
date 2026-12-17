#!/usr/bin/env bash
# 压缩 5 帧批 (lilang_new_5f) 的 SkinGS 逐帧点云 —— 与第一轮
# scripts/compress_lilang_new_ckt.sbatch 同参数，只是换了数据源/输出目录。
#
#   data_path  : DualGS/trained_models/lilang_new_5f/ckt   (110-2218, 2109 帧, 118G)
#   output_path: .../lilang_new_5f/ckt_compressed_110_end
#   --st/--ed  : 闭区间 (脚本里是 range(st, ed+1))，正好覆盖全部 2109 帧
#   codebook_size 16385, len_block 10  -> 211 个 Block{N}.dgsblk
#
# 与第一轮一样的性质：
#   * 批作业里**前台运行**（不用 nohup ... &），作业生命周期 == 压缩进程生命周期
#   * compress.py 只删除输出目录 Data/ 里的中间文件，**不动源数据**
#     (源 ckt/ 是硬链接到各段目录的，即使删也不会丢数据，但脚本本身不删)
#   * 不加 set -u —— conda 的 deactivate.d 在 -u 下会报错导致作业秒退
#
# 支持用 OUT_DIR / LOG_FILE 覆盖输出，便于同内容投到不同分区抢卡（互不覆盖）。
#
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=compress_5f_ckt
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/compress_5f_ckt_%j.log

set -eo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf

PY=/hpc2hdd/home/ntang745/.conda/envs/compress/bin/python
COMPRESS_DIR=/hpc2hdd/home/ntang745/workspace/DynGsplat-unity/CompressScripts
DATA_PATH=${DATA_PATH:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_5f/ckt}
OUT_PATH=${OUT_DIR:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_5f/ckt_compressed_110_end}
LOG=${LOG_FILE:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new_5f/ckt_compressed_110_end.log}
DATA_NAME=${DATA_NAME:-lilang_new_5f}

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正 -------------------------------------------------------
# 本集群的作业 cgroup 只暴露分配到的那一张卡，驱动把它重新编号为 index 0，
# 但 Slurm 仍把 CUDA_VISIBLE_DEVICES 设成**节点物理索引**（实测 gpu3-6 上是 "5"），
# 于是 CUDA_VISIBLE_DEVICES 指向越界设备，torch 直接报 "No CUDA GPUs are available"
# （nvidia-smi 却看起来一切正常）。
# 修法：若 nvidia-smi 只看得到 1 张卡，说明 cgroup 已限定到唯一那张，
#       强制 CUDA_VISIBLE_DEVICES=0；若能看到多张卡，保留 Slurm 的原值。
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "[cuda-fix] nvidia-smi 可见 GPU 数 = $NGPU, 原始 CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES-<unset>}"
if [ "$NGPU" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES=0
    echo "[cuda-fix] 单卡可见(cgroup 限制)，强制 CUDA_VISIBLE_DEVICES=0"
fi

"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

cd "$COMPRESS_DIR"

echo "=== 源数据: $DATA_PATH ==="
echo "=== 输出:   $OUT_PATH ==="
echo "=== 日志:   $LOG ==="
ls "$DATA_PATH"/point_cloud_110.ply "$DATA_PATH"/point_cloud_2218.ply >/dev/null
echo "源文件边界帧存在"

mkdir -p "$(dirname "$LOG")"

# -u 关闭缓冲，日志实时可读；tee 同时写到 Slurm 输出文件和用户指定的日志路径
"$PY" -u compress.py \
  --data_path "$DATA_PATH" \
  --output_path "$OUT_PATH" \
  --st 110 \
  --ed 2218 \
  --codebook_size 16385 \
  --len_block 10 \
  --data_name "$DATA_NAME" \
  2>&1 | tee "$LOG"

rc=${PIPESTATUS[0]}
echo "=== compress.py exit code: $rc ==="
date
echo "=== 输出目录 ==="
ls -la "$OUT_PATH" 2>/dev/null || true
ls -la "$OUT_PATH/Data" 2>/dev/null | head -20 || true
echo "=== block 文件数 ==="
ls "$OUT_PATH"/Data/Block*.dgsblk 2>/dev/null | wc -l
exit $rc
