#!/usr/bin/env bash
# 压缩本批 (lilang_new) 的 SkinGS 逐帧点云 —— 与
# DynGsplat-unity/CompressScripts/run.sh 里 huangmeixi/ckt_low 那条命令同参数。
#
#   data_path  : DualGS/trained_models/lilang_new/ckt        (110-2218, 2109 帧)
#   output_path: .../lilang_new/ckt_compressed_110_end
#   --st/--ed  : 闭区间 (脚本里是 range(st, ed+1))，正好覆盖全部 2109 帧
#   codebook_size 16385, len_block 10  -> 211 个 Block{N}.dgsblk
#
# 与交互式 nohup 写法的唯一区别：在批作业里**前台运行**（不用 nohup ... &），
# 这样 sbatch 作业的生命周期 == 压缩进程的生命周期，不会出现作业已结束
# 而后台进程被连带杀掉的情况。日志路径与用户给的命令完全一致。
#
# 注意：不要加 set -u —— conda 的 deactivate.d 在 -u 下会报错并导致作业秒退。
#
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=compress_lilang_ckt
#SBATCH --output=/hpc2hdd/home/ntang745/workspace/DualGS/logs/compress_lilang_new_ckt_%j.log

set -eo pipefail

export SLURM_CONF=/hpc2hdd/home/ntang745/workspace/DualGS/slurm_client.conf

PY=/hpc2hdd/home/ntang745/.conda/envs/compress/bin/python
COMPRESS_DIR=/hpc2hdd/home/ntang745/workspace/DynGsplat-unity/CompressScripts
DATA_PATH=/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/ckt
# 输出目录 / 日志可用环境变量覆盖，方便同内容投到不同分区抢卡（避免互相覆盖）
OUT_PATH=${OUT_DIR:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/ckt_compressed_110_end}
LOG=${LOG_FILE:-/hpc2hdd/home/ntang745/workspace/DualGS/trained_models/lilang_new/ckt_compressed_110_end.log}

echo "=== host: $(hostname) ==="
date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# ---- CUDA 可见性修正 -------------------------------------------------------
# 本集群的作业 cgroup 只暴露分配到的那一张卡，驱动把它重新编号为 index 0，
# 但 Slurm 仍把 CUDA_VISIBLE_DEVICES 设成**节点物理索引**（实测 gpu3-6 上是
# "5"），于是 CUDA_VISIBLE_DEVICES 指向越界设备，torch 直接报
# "No CUDA GPUs are available"（nvidia-smi 却看起来一切正常）。
# 修法：若 nvidia-smi 只看得到 1 张卡，说明 cgroup 已限定到唯一那张，
#       强制 CUDA_VISIBLE_DEVICES=0；若能看到多张卡，保留 Slurm 的原值
#       （那种情况下 Slurm 的物理索引是正确的，强制 0 反而可能抢到别人的卡）。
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
  --data_name lilang_new \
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
