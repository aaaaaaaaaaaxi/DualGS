#!/bin/bash
# 1 帧批收尾：刷台账 -> 汇总产物 -> 核对帧数 -> 停看门狗 -> 打印结论。
#
# 用法: bash scripts/finalize_1f.sh [--keep-watchdog]
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

echo "===== 1) 刷新 GPU 时间台账 ====="
python3 scripts/gpu_time_ledger.py \
  --manifest .segplan/manifest_1f.tsv \
  --tsv .segplan/gpu_time_1f.tsv --md .segplan/gpu_time_1f.md

echo
echo "===== 2) 核对每一段的产出 ====="
INCOMPLETE=$(python3 scripts/check_batch_complete.py \
  --manifest .segplan/manifest_1f.tsv \
  --root trained_models/lilang_new_1f/segments || echo 0)
echo "产出不全的段数: $INCOMPLETE"

echo
echo "===== 3) 汇总产物 ====="
python3 scripts/collect_lilang_new.py --dest lilang_new_1f \
  --manifest .segplan/manifest_1f.tsv

echo
echo "===== 4) 队列与看门狗 ====="
squeue -u "$USER" -h -o "%T|%P" | sort | uniq -c || true
if [ "${1:-}" != "--keep-watchdog" ]; then
  for p in $(ps -eo pid,args --no-headers | grep "[w]atchdog_1f" | awk '{print $1}'); do
    kill "$p" 2>/dev/null || true
  done
  echo "看门狗已停止"
else
  echo "按要求保留看门狗"
fi

echo
echo "===== 5) 磁盘占用 ====="
du -sh trained_models/lilang_new_1f 2>/dev/null || true
