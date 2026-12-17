#!/bin/bash
# 5 帧重跑（lilang_new 110-2218）的看门狗。
#
# 每轮做四件事：
#   1) 核对每一段的产出，把失败/缺产出的段退回 DEFERRED
#   2) DEFERRED 的段重新投回标准队列（任一有空槽位的分区）
#   3) 高优先级分区（emergency_gpu / emergency_gpua40，PriorityJobFactor=300）
#      的槽位空出来了，就从低优先级分区搬段过去 —— 否则并发会一路掉下来
#   4) 节点路径（u8ka 整节点 8 卡）积压不足时补投节点作业
#
# 用 flock 保证同一时刻只有一轮在跑。
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
LOG=$REPO/logs/watchdog_5f.log
LOCK=$REPO/.segplan/.watchdog.lock
INTERVAL=${INTERVAL:-300}

cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

log() { echo "[$(date +'%F %T')] $*" >> "$LOG"; }

log "===== 看门狗启动 (pid $$) ====="

while true; do
  exec 9>"$LOCK"
  if flock -n 9; then
    log "--- 第 $((++N)) 轮 ---"
    {
      python3 scripts/reevaluate_5f.py
      python3 scripts/submit_lilang_new_5f.py --retry-failed
      # 高优先级槽位回填：从 factor<=200 的分区搬
      python3 scripts/move_pending.py --to emergency_gpu --count 50 --low-first \
        --from long_gpu,i64m1tga800u,i64m1tga40u,i64m1tga800ue,i64m1tga40ue
      python3 scripts/move_pending.py --to emergency_gpua40 --count 50 --low-first \
        --from long_gpu,i64m1tga800u,i64m1tga40u,i64m1tga800ue,i64m1tga40ue
      # 节点路径积压不足（待跑节点作业 < 3）时补投
      NODEN=$(squeue -u "$USER" -h -t PENDING -o "%P" | grep -c u8ka || true)
      DEFER=$(awk -F'\t' 'NR>1 && $7=="DEFERRED"' .segplan/manifest_5f.tsv | wc -l)
      if [ "$NODEN" -lt 3 ] && [ "$DEFER" -gt 0 ]; then
        python3 scripts/submit_node8.py --partition=i64m1tga800u8ka --jobs 3
      fi
    } >> "$LOG" 2>&1 || log "本轮有命令报错（继续）"
    flock -u 9
  else
    log "上一轮还在跑，跳过"
  fi
  exec 9>&-
  sleep "$INTERVAL"
done
