#!/bin/bash
# 1 帧批（lilang_new_1f，110-2218 每帧一段，共 2109 段）的看门狗。
#
# 每轮做五件事：
#   0) 等 100 帧批收工（用户要求"收工后"再跑 1 帧批）：
#      队列里还有 seg100 作业就等；队列空了还要核对产出，
#      有段没跑完就先补投它，保证"100 帧批收工后才开 1 帧批"
#   1) 核对每一段的产出，把失败/缺产出的段退回 DEFERRED
#   2) DEFERRED 的段重新投回队列（任一有空槽位、tier 高的分区优先）
#   3) 高 tier 分区（emergency_*，PriorityJobFactor=300）槽位空出来时，
#      从低 tier 分区把 PENDING 的段搬过去——否则并发一路掉下来
#   4) 刷新 1 帧批的 GPU 时间台账
#
# 注意：任何"跳过本轮"都必须走 if/else，不能用 continue —— continue 会跳过
# 循环末尾的 sleep，看门狗会退化成每秒轮询一次（实测踩过：几分钟就打出
# 上百轮日志）。同样，不能用 continue 跳过后面的 flock -u。
#
# 用 flock 保证同一时刻只有一轮在跑。
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
LOG=$REPO/logs/watchdog_1f.log
LOCK=$REPO/.segplan/.watchdog_1f.lock
INTERVAL=${INTERVAL:-300}

cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

log() { echo "[$(date +'%F %T')] $*" >> "$LOG"; }

log "===== 看门狗启动 (pid $$) interval=${INTERVAL}s ====="

N=0
while true; do
  exec 9>"$LOCK"
  if flock -n 9; then
    N=$((N + 1))
    log "--- 第 ${N} 轮 ---"
    {
      SEG100=$(squeue -u "$USER" -h -t RUNNING -o "%j" | grep -c "^seg100_" || true)
      SEG100P=$(squeue -u "$USER" -h -t PENDING -o "%j" | grep -c "^seg100_" || true)
      if [ "$SEG100" -gt 0 ] || [ "$SEG100P" -gt 0 ]; then
        echo "100 帧批还在跑（运行 $SEG100 / 排队 $SEG100P），本轮不投 1 帧段"
      else
        INCOMPLETE=$(python3 scripts/check_batch_complete.py \
                      --manifest .segplan/manifest_100f.tsv \
                      --root trained_models/lilang_new_100f/segments || echo 0)
        if [ -n "$INCOMPLETE" ] && [ "$INCOMPLETE" != "0" ]; then
          echo "100 帧批有 $INCOMPLETE 段产出不全，先补投"
          python3 scripts/submit_lilang_new_100f.py --retry-failed
        else
          echo "100 帧批已收工，开始 1 帧批"
          # 1) 核对产出，退回失败/缺产出的段
          python3 scripts/reevaluate_1f.py
          # 2) 补投 DEFERRED
          python3 scripts/submit_lilang_new_1f.py --retry-failed
          # 3) 不做分区搬迁。
          #    原因一：Slurm 会把节点"预留"给有 pending 作业的高优先级分区
          #    （Reason=Nodes_required_for_job_are_DOWN,_DRAINED_or_reserved_for_jobs
          #    _in_higher_priority_partitions），emergency_gpu 里只要有 pending 段，
          #    tier-200 的 i64m1tga800ue 就完全拿不到同一批节点。
          #    原因二：搬迁 = scancel + sbatch，会把作业 Priority 归零
          #    （Priority 按等待时长累计），而 backfill 按 Priority 排序回填，
          #    重投等于把自己重新排到队尾。
          #    策略：所有段集中在一个分区（当前是 i64m1tga800ue，CPU 配额 128 核），
          #    让它安静排队等 backfill。
          # 3c) 8 卡独占通道（i64m1tga800u8ka）已停用。
          #     该分区 3 台节点长期被别人的整节点作业占着（gpu1-1 DOWN+DRAIN、
          #     gpu1-42 wli577 4h+、gpu1-23 hwang201 5 天时限），multi8 要
          #     "整节点 8 卡 + 64 核 + 900G"，实测长期排不上。
          #     更糟的是 submit_multi_1f.py 会 scancel 掉正在 emergency_gpu
          #     队列里排队的段再打包进 multi8，等于把能跑的段搬进死区。
          #     尾段一律用 4 核单段作业抢碎片位。
          # 3d) 不做周期性重投：理由同 3)。让已排队的段安静等待，
          #     Priority 自然随等待时长上升，反而更容易被 backfill 选中。
          # 4) 刷新台账
          python3 scripts/gpu_time_ledger.py \
            --manifest .segplan/manifest_1f.tsv \
            --tsv .segplan/gpu_time_1f.tsv \
            --md .segplan/gpu_time_1f.md
        fi
      fi
    } >> "$LOG" 2>&1 || log "本轮有命令报错（继续）"
    flock -u 9
  else
    log "上一轮还在跑，跳过"
  fi
  exec 9>&-
  sleep "$INTERVAL"
done
