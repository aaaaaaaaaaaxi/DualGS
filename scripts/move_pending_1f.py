#!/usr/bin/env python3
"""把 1 帧批里 PENDING 的作业搬到另一个分区的空槽位（提 tier 用）。

为什么
----
MaxSubmitJobsPU 按 QOS 独立计，统计 PENDING + RUNNING 全部作业。某个分区的
槽位跑完后释放出来，但排在该分区队列里的作业不会自动回流到空出来的分区，
并发就掉下去了。

而 PriorityJobFactor（tier）决定同一批节点上谁先拿到释放出来的 GPU：
    emergency_gpu / emergency_gpua40 = 300
    i64m1tga800ue / i64m1tga40ue      = 200
    long_gpu / i64m1tga800u / i64m1tga40u = 100
100 帧批实测：tier 100 的 9 段在 long_gpu 排了 35 小时零启动。

用法
----
  python3 scripts/move_pending_1f.py --to emergency_gpu --count 50 --low-first \
      --from long_gpu,i64m1tga800u,i64m1tga40u,i64m1tga800ue,i64m1tga40ue
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_1f.tsv")
MODEL_ROOT = "lilang_new_1f/segments"
HDR = ["jobid", "frame_st", "frame_ed", "frames", "model_name", "partition",
       "gpu", "time_limit", "submit_time", "status"]

PART_GPU = {
    "emergency_gpu": 8, "emergency_gpua40": 8,
    "i64m1tga800ue": 16, "i64m1tga40ue": 16,
    "long_gpu": 16, "i64m1tga800u": 16, "i64m1tga40u": 16,
}
SUBMIT_CAP = 50
GPU_TYPE = {"emergency_gpu": "a800", "emergency_gpua40": "a40",
            "i64m1tga800ue": "a800", "i64m1tga40ue": "a40",
            "long_gpu": "a800", "i64m1tga800u": "a800", "i64m1tga40u": "a40"}


def read_manifest():
    rows = []
    if not os.path.isfile(MANIFEST):
        return rows
    with open(MANIFEST) as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == len(HDR):
                rows.append(dict(zip(HDR, c)))
    return rows


def write_manifest(rows):
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as f:
        f.write("\t".join(HDR) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(h, "")) for h in HDR) + "\n")
    os.replace(tmp, MANIFEST)


def _submit_epoch(jobids):
    """用 sacct 查这些作业的提交时刻（epoch 秒）。

    squeue 的 %V / %S 对 PENDING 作业返回的是"预计开始时间"或时间戳字符串，
    都不是真实等待时长，所以必须回 sacct 取 Submit。
    """
    out = {}
    if not jobids:
        return out
    r = subprocess.run(["sacct", "-j", ",".join(jobids), "--format=JobID,Submit",
                        "-n", "-X", "-P"], capture_output=True, text=True)
    for line in r.stdout.strip().split("\n"):
        parts = line.split("|")
        if len(parts) < 2 or not parts[1].strip():
            continue
        try:
            out[parts[0].strip()] = datetime.strptime(
                parts[1].strip(), "%Y-%m-%dT%H:%M:%S").timestamp()
        except ValueError:
            continue
    return out


def my_jobs_by_partition():
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T %P"], capture_output=True, text=True)
    cnt = {}
    pend = {}
    segs = []
    pending_ids = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) != 4:
            continue
        cnt[p[3]] = cnt.get(p[3], 0) + 1
        if p[2] == "PENDING":
            pend[p[3]] = pend.get(p[3], 0) + 1
        if p[2] == "PENDING" and p[1].startswith("seg1_"):
            st, ed = p[1][len("seg1_"):].split("_")
            segs.append((int(st), int(ed), p[0], p[3]))
            pending_ids.append(p[0])
    sub = _submit_epoch(pending_ids)
    now = datetime.now().timestamp()
    segs = [(st, ed, jid, part, int(now - sub[jid]) if jid in sub else 0)
            for (st, ed, jid, part) in segs]
    return cnt, segs, pend


def submit_one(st, ed, part, cpus=8, mem="64G", tm="00:14:00"):
    model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
    cmd = ["sbatch", f"--partition={part}", f"--job-name=seg1_{st}_{ed}",
           "--gres=gpu:1", f"--cpus-per-task={cpus}", f"--mem={mem}", f"--time={tm}",
           f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
           SBATCH]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        return None, (msg[-1] if msg else "?")
    return r.stdout.split()[-1], "OK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="目标分区")
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--low-first", action="store_true", help="优先搬帧号小的段")
    ap.add_argument("--from", dest="src_only", default="", help="源分区白名单")
    ap.add_argument("--min-wait", type=int, default=0,
                    help="只搬已等待至少 N 秒的 PENDING 作业（对冲段超时不回流用）")
    ap.add_argument("--max-pending", type=int, default=0,
                    help="目标分区 PENDING 数达到该值就不再往里搬（保护排队位置）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.to not in PART_GPU:
        print(f"未知分区 {args.to}")
        return 1

    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}
    cnt, segs, pend = my_jobs_by_partition()

    # 目标分区已经堆了足够的段在等，就不要再往里搬。
    # 搬迁 = scancel + sbatch，会重置作业的 Priority（Priority 按提交后等待时长
    # 累计，重投归零），把已经排到队头的段挪到队尾反而更慢。
    if args.max_pending > 0 and pend.get(args.to, 0) >= args.max_pending:
        print(f"{args.to} 已积压 {pend.get(args.to,0)} 个 PENDING "
              f"(>= {args.max_pending})，不搬")
        return 0

    room = SUBMIT_CAP - cnt.get(args.to, 0)
    if room <= 0:
        print(f"{args.to} 已满 ({cnt.get(args.to,0)}/{SUBMIT_CAP})，无需搬")
        return 0

    src = [s for s in segs if s[3] != args.to]
    if args.src_only:
        allow = set(x.strip() for x in args.src_only.split(",") if x.strip())
        src = [s for s in src if s[3] in allow]
    if args.min_wait > 0:
        src = [s for s in src if s[4] >= args.min_wait]
    src.sort(key=lambda x: x[0] if args.low_first else -x[0])
    take = src[:min(args.count, room)]
    print(f"{args.to} 空位 {room}；源分区 PENDING 共 {len(src)}；本次搬 {len(take)} 段"
          + (f"（仅等待>={args.min_wait}s）" if args.min_wait else ""))

    if args.dry_run:
        for st, ed, jid, p, wait in take[:10]:
            print(f"  {jid} seg1_{st}_{ed}  ({p}, 已等 {wait}s)")
        return 0

    ok = 0
    for st, ed, jid, p, wait in take:
        subprocess.run(["scancel", jid], capture_output=True, text=True)
        time.sleep(0.05)
        newjid, msg = submit_one(st, ed, args.to)
        if not newjid:
            print(f"  !! {st}-{ed} 提交失败: {msg}")
            continue
        row = by_st.get(st)
        if row is not None:
            row["partition"] = args.to
            row["gpu"] = GPU_TYPE[args.to]
            row["jobid"] = newjid
            row["status"] = "OK"
        ok += 1
        time.sleep(0.08)
    write_manifest(rows)
    print(f"搬迁完成 {ok} 段 -> {args.to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
