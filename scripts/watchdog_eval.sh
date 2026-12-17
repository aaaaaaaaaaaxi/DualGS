#!/bin/bash
# 评估渲染看门狗：盯住 lilang_new_100f / lilang_new_1f 的渲染进度，
# 渲染齐了就自动提交评估作业，评估出结果就汇总打印。
#
# 每轮：
#   1) 统计每批已渲染帧数
#   2) 某批渲染齐（2109 帧）且没有评估作业在跑 -> 提交 eval_metrics_batch.sbatch
#   3) 评估有结果 -> 打印四批对比表
#
# 用法: nohup bash scripts/watchdog_eval.sh > /dev/null 2>&1 &
set -eo pipefail

REPO=/hpc2hdd/home/ntang745/workspace/DualGS
LOG=$REPO/logs/watchdog_eval.log
INTERVAL=${INTERVAL:-180}
BATCHES="lilang_new_100f lilang_new_1f"
NEED=2109

cd "$REPO"
export PATH=/opt/slurm/bin:$PATH

log() { echo "[$(date +'%F %T')] $*" >> "$LOG"; }

log "===== 评估看门狗启动 (pid $$) interval=${INTERVAL}s ====="

while true; do
    {
        for b in $BATCHES; do
            NR=$(ls -1 "renders/eval_datasetcam/$b/frames" 2>/dev/null | wc -l)
            log "$b 渲染帧数 = $NR / $NEED"

            if [ "$NR" -ge "$NEED" ]; then
                # 该批已渲染齐 —— 确保有评估作业在跑。
                # 评估作业名统一是 eval_metrics，squeue 看不到它带的 BATCH，
                # 所以用"队列里还有没有 eval_metrics"来避免重复提交（两批串行评估）。
                EJ=$(squeue -u "$USER" -h -o "%j" | grep -c "^eval_metrics$" || true)
                if [ "$EJ" -eq 0 ] && [ ! -f "eval/$b/eval_summary.json" ]; then
                    log "$b 渲染齐，提交评估作业"
                    sbatch --export=ALL,BATCH=$b,ST=110,ED=2218 \
                        scripts/eval_metrics_batch.sbatch 2>&1 | tail -1
                fi
            fi
        done

        # 有结果就打印对比表
        READY=0
        for b in $BATCHES; do
            [ -f "eval/$b/eval_summary.json" ] && READY=1
        done
        if [ "$READY" -eq 1 ]; then
            python3 .segplan/eval_status.py 2>/dev/null || true
        fi
    } >> "$LOG" 2>&1 || log "本轮有命令报错（继续）"
    sleep "$INTERVAL"
done
