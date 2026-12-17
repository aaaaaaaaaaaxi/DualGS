#!/usr/bin/env python3
"""为某个批次批量提交评估渲染作业（按帧区间切段，短时限以走 backfill 通道）。

为什么切段
----------
集群 backfill 只回填"预计能在 15 分钟内结束"的作业（bf_max_time=900）。长时限
的渲染作业在 GPU 碎片化的集群里永远排在 FIFO 队尾抢不到卡，而渲染必须完整
跑完才有结果。切成小段后每段都能走 backfill 抢碎片位并行推进。

--cam dataset 是固定相机（从 transforms.json 读真实内参外参），与帧区间无关，
所以拆段渲染出来的帧与整批渲染逐像素一致，评估口径不受影响。

用法
----
  python3 scripts/submit_eval_render.py --batch lilang_new_100f --frames-per-job 100
  python3 scripts/submit_eval_render.py --batch lilang_new_1f --frames-per-job 100
  python3 scripts/submit_eval_render.py --batch lilang_new_100f --status   # 只看进度
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPO = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(REPO, "scripts", "render_eval_seg.sbatch")
RENDERS = os.path.join(REPO, "renders", "eval_datasetcam")
PLAN = os.path.join(REPO, ".segplan", "eval_render_plan.json")
BATCHES = ["lilang_new_100f", "lilang_new_1f"]
ST, ED = 110, 2218


def load_plan():
    if os.path.isfile(PLAN):
        return json.load(open(PLAN))
    return {}


def save_plan(p):
    tmp = PLAN + ".tmp"
    with open(tmp, "w") as f:
        json.dump(p, f, indent=2)
    os.replace(tmp, PLAN)


def rendered_frames(batch):
    d = os.path.join(RENDERS, batch, "frames")
    if not os.path.isdir(d):
        return set()
    out = set()
    for n in os.listdir(d):
        if n.endswith(".png"):
            try:
                out.add(int(n[:-4]))
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="", help="批次名；留空则处理全部待补批次")
    ap.add_argument("--frames-per-job", type=int, default=100)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", default="32G")
    ap.add_argument("--time", default="00:14:00")
    ap.add_argument("--partition", default="emergency_gpu")
    ap.add_argument("--max-submit", type=int, default=45,
                    help="单轮最多提交多少个作业（MaxSubmitJobsPU=50）")
    ap.add_argument("--status", action="store_true", help="只打印进度，不提交")
    args = ap.parse_args()

    plan = load_plan()
    batches = [args.batch] if args.batch else BATCHES
    if any(b not in BATCHES for b in batches):
        print(f"未知批次，支持: {BATCHES}")
        return 1

    for b in batches:
        done = rendered_frames(b)
        plan.setdefault(b, {})
        todo = []
        st = ST
        while st <= ED:
            ed = min(st + args.frames_per_job - 1, ED)
            key = f"{st}-{ed}"
            have = all(f in done for f in range(st, ed + 1))
            entry = plan[b].get(key, {})
            if have:
                st = ed + 1
                continue
            todo.append((key, st, ed, entry))
            st = ed + 1

        total = len(done)
        print(f"\n=== {b} ===")
        print(f"  已渲染 {total}/{ED-ST+1} 帧 | 待提交区间 {len(todo)} 段")
        for key, s, e, entry in todo[:60]:
            have = sum(1 for f in range(s, e + 1) if f in done)
            jid = entry.get("jobid", "-")
            print(f"    {key}: {have}/{e-s+1} 帧已渲染, job={jid} "
                  f"{entry.get('state','')}")
        if args.status:
            continue

        n = 0
        for key, s, e, entry in todo:
            if n >= args.max_submit:
                print(f"  (本轮已提交 {n} 个，余下留给下一轮)")
                break
            model = os.path.join(REPO, "trained_models", b)
            out = os.path.join(RENDERS, b)
            cmd = ["sbatch", f"--partition={args.partition}",
                   f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
                   f"--time={args.time}", "--job-name=render_eval",
                   f"--export=ALL,MODEL={model},ST={s},ED={e},OUT={out}",
                   SBATCH]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  !! {key} 提交失败: {(r.stderr or r.stdout).strip()}")
                break
            jid = r.stdout.split()[-1]
            plan[b][key] = {"jobid": jid, "st": s, "ed": e, "state": "PENDING",
                            "submit_time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            print(f"  提交 {key} -> {jid}")
            n += 1
            time.sleep(0.05)
        save_plan(plan)

    save_plan(plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
