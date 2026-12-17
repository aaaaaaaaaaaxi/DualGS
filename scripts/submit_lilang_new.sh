#!/bin/bash
# 提交 lilang_new 全量训练（帧段之间无强依赖，全部独立作业）
#
# 背景一：帧段无强依赖
#   train.py 里每段的第一个帧会尝试加载 <model>/track/ckt/point_cloud_(frame_st-1).ply，
#   该文件在新建的模型目录里不存在 -> 走 "creating from scratch"，
#   所以 --frame_st/--frame_ed 划出的每一段都是自洽的，段与段之间没有 checkpoint 依赖。
#   -> 不需要 --dependency=afterok 串行链，队列可以完全打平。
#
# 背景二：分区选择看 PriorityJobFactor（实测教训）
#   四个 A800 分区共用同一批 gpu1-* 节点，Slurm 按分区权重决定共享节点先服务谁：
#
#     emergency_gpu    PriorityJobFactor=300  PriorityTier=300   近 24h 启动 25 个 GPU 作业
#     i64m1tga800ue    PriorityJobFactor=200  PriorityTier=200   近 24h 启动  4 个
#     long_gpu         PriorityJobFactor=100  PriorityTier=100   近 24h 启动  0 个  <- 饿死
#     i64m1tga800u     PriorityJobFactor=100  PriorityTier=100   近 24h 启动  0 个
#
#   分区权重不体现在作业的 Priority 数值里（两个同期提交的探针 Priority 只差 1），
#   但它决定了共享节点释放出的卡先给哪个分区的队列。首轮误投 long_gpu，
#   结果 24 小时内该分区一个 GPU 作业都没启动。改为按权重高低分流到两个分区，
#   拿两条服务流，且两边的帧段互不重叠，避免同段重复训练写坏同一目录。
#
# --time 收紧：
#   Slurm 只有在作业时限能塞进节点空闲窗口时才会 backfill。
#   按历史最差 15.85 分钟/帧 + 0.4h 开销逐段给定时限（留 30%+ 余量）。
#
# 提交顺序 = 优先级顺序（PriorityType=priority/basic，同分区内部 FIFO）：
#   先提交 10 帧短段，跑完立刻释放 GPU 给后面的 100 帧段，队列消化更快。
set -eo pipefail
export PATH=/opt/slurm/bin:$PATH

cd /hpc2hdd/home/ntang745/workspace/DualGS

SBATCH=scripts/train_huangmeixi_seg.sbatch
MANIFEST=.segplan/manifest.tsv
PRIMARY=${PRIMARY:-emergency_gpu}          # 权重 300，主力
SECONDARY=${SECONDARY:-i64m1tga800ue}     # 权重 200，第二条服务流

mkdir -p .segplan
: > "$MANIFEST"
echo -e "jobid\tframe_st\tframe_ed\tframes\tmodel_name\tpartition\ttime_limit" >> "$MANIFEST"

submit() {
  local part=$1 st=$2 ed=$3 tl=$4
  local name="huangmeixi_${st}_${ed}"
  local n=$((ed - st))
  local out
  out=$(sbatch \
      --partition="$part" \
      --job-name="seg_${st}_${ed}" \
      --cpus-per-task=8 \
      --mem=64G \
      --time="$tl" \
      --export=ALL,FRAME_ST=$st,FRAME_ED=$ed,MODEL_NAME=$name \
      "$SBATCH")
  local jid="${out##* }"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$jid" "$st" "$ed" "$n" "$name" "$part" "$tl" >> "$MANIFEST"
  echo "submitted $jid  $name  ($n frames, $part, --time=$tl)"
}

# --- 主分区：870-1000 区间的 10 帧短段（用户要求的粒度），最先跑 ---
for r in 880:890 890:900 900:910 910:920 920:930 930:940 \
         940:950 950:960 960:970 970:980 980:990 990:1000; do
  submit "$PRIMARY" "${r%%:*}" "${r##*:}" 5:00:00
done

# --- 主分区：末尾不足百帧的一段 ---
submit "$PRIMARY" 2200 2219 8:00:00

# --- 主分区：800-869 ---
submit "$PRIMARY" 800 870 26:00:00

# --- 主分区：1000-2218 的百帧段 ---
for st in 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100; do
  submit "$PRIMARY" "$st" "$((st + 100))" 36:00:00
done

# --- 第二分区：400-799 的百帧段（与主分区互不重叠）---
for st in 400 500 600 700; do
  submit "$SECONDARY" "$st" "$((st + 100))" 36:00:00
done

echo
echo "=== 提交完成，共 $(($(wc -l < "$MANIFEST") - 1)) 个作业，清单见 $MANIFEST ==="
