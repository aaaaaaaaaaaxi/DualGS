#!/usr/bin/env python3
"""把清单里尚未提交的段，用**整节点 8 卡**作业跑掉。

背景
----
常规 7 个分区的节点已经被别人占满，实测只能同时跑起 14 个 5 帧段。而
u8ka 系列分区（PriorityJobFactor=1，最低优先级）反而没人抢：
    i64m1tga800u8ka -> gpu1-[1,23,42]  3×8 A800
    i64m1tga40u8ka  -> gpu3-10          1×8 A40
这些分区要求整节点申请（--gres=gpu:8），一次占满 8 张卡，节点内并行跑 8 个段，
相当于 8 个单卡作业但只占 1 个 Slurm 作业槽位。

QOS 限制：MaxTRESPU gres/gpu=16、MaxCPUsPerUser=128 => 同一时刻最多 2 个节点作业。

用法
----
python3 scripts/submit_node8.py --partition i64m1tga800u8ka --jobs 9
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_node8.sbatch")
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")
HDR = ["frame_st", "frame_ed", "frames", "partition", "gpu", "jobid", "status"]

# 每个节点作业跑几段（= 用几张卡）
PER_JOB = 8


def read_manifest():
    rows = []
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
            f.write("\t".join(str(r[h]) for h in HDR) + "\n")
    os.replace(tmp, MANIFEST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="i64m1tga800u8ka")
    ap.add_argument("--jobs", type=int, default=1, help="最多提交几个节点作业")
    ap.add_argument("--per-job", type=int, default=PER_JOB)
    ap.add_argument("--time", default="6:00:00")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_manifest()
    pending = [r for r in rows if r["status"] == "DEFERRED"]
    if not pending:
        print("清单里没有 DEFERRED 的段了")
        return 0

    groups = [pending[i:i + args.per_job] for i in range(0, len(pending), args.per_job)]
    groups = groups[:args.jobs]
    print(f"待补投 DEFERRED 共 {len(pending)} 段，本次用 {len(groups)} 个节点作业覆盖 "
          f"{sum(len(g) for g in groups)} 段 (每作业 {args.per_job} 段)")

    for gi, g in enumerate(groups):
        segs = " ".join(f"{r['frame_st']}:{r['frame_ed']}" for r in g)
        if args.dry_run:
            print(f"  [{gi}] SEGMENTS={segs}")
            continue
        cmd = [
            "sbatch", f"--partition={args.partition}",
            "--job-name=node8_5f",
            "--gres=gpu:8", "--cpus-per-task=64", "--mem=0",
            f"--time={args.time}",
            f"--export=ALL,SEGMENTS={segs}",
            SBATCH,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            msg = (r.stderr or r.stdout).strip().splitlines()
            print(f"  !! 提交失败: {msg[-1] if msg else '?'}")
            continue
        jid = r.stdout.split()[-1]
        for row in g:
            row["status"] = "NODE"
            row["partition"] = args.partition
            row["jobid"] = jid
        print(f"  [{gi}] 作业 {jid}  段: {segs}")
        time.sleep(0.2)

    if not args.dry_run:
        write_manifest(rows)
        left = sum(1 for r in rows if r["status"] == "DEFERRED")
        print(f"\n已标记 NODE; 仍 DEFERRED {left} 段")
    return 0


if __name__ == "__main__":
    sys.exit(main())
