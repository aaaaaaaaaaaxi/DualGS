#!/bin/bash
# 在作业分配内持续采样本作业可见 GPU 的显存/利用率。
# 用法: gpu_sampler.sh <输出csv> [GPU物理索引]
#
# 两种模式：
#   1) 单卡作业（cgroup 只暴露一张卡）：作业内 nvidia-smi 只会枚举出那一张卡
#      （index 0），且不能带 -i 过滤，直接查询全部可见卡即可。
#   2) 整节点 8 卡作业（train_node8.sbatch）：作业内 nvidia-smi 会列出节点上
#      全部 8 张卡，不加索引的话每个进程都会把 8 张卡的数据写进自己的 csv。
#      这时传第二个参数（物理索引）即可只采自己那张卡。
OUT="${1:-logs/gpu_usage_huangmeixi_110_200.csv}"
GPU_IDX="${2:-}"
echo "timestamp,memory_used_MiB,memory_total_MiB,util_gpu_percent,job" > "$OUT"
while true; do
  printf "%s," "$(date +'%F %T')" >> "$OUT"
  if [ -n "$GPU_IDX" ]; then
    nvidia-smi -i "$GPU_IDX" --query-gpu=memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | tr '\n' ',' | sed 's/,$//' >> "$OUT"
  else
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | tr '\n' ',' | sed 's/,$//' >> "$OUT"
  fi
  printf ",%s\n" "${SLURM_JOB_ID}" >> "$OUT"
  sleep 60
done
