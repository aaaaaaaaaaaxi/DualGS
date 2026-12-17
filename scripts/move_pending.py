#!/usr/bin/env python3
"""把标准队列里 PENDING 的段搬到另一个分区的空闲槽位。

为什么
----
MaxJobsPU 是**每个 QOS** 独立计的，而且统计的是 PENDING + RUNNING 全部作业。
第一轮提交时 7 个分区各填满 50 个槽位；跑完之后 emergency_gpu / emergency_gpua40
的槽位全空出来，而作业并不会自动回流 —— 于是标准队列的并发从 13 掉到 7，
GPU 白白闲置。

另外 PriorityJobFactor 决定同一批节点上谁先拿到释放出来的 GPU：
    emergency_gpu / emergency_gpua40 = 300
    i64m1tga800ue / i64m1tga40ue     = 200
    long_gpu / i64m1tga800u / i64m1tga40u = 100
所以把段挪到 factor=300 的分区，排队时优先级更高。

用法
----
python3 scripts/move_pending.py --to emergency_gpu --count 50
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")
HDR = ["frame_st", "frame_ed", "frames", "partition", "gpu", "jobid", "status"]
MODEL_ROOT = "lilang_new_5f"

# 各分区对我的单卡作业配额（MaxTRESPU 里的 gres/gpu）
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


def my_jobs_by_partition():
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T %P"], capture_output=True, text=True)
    cnt = {}
    segs = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) != 4:
            continue
        cnt[p[3]] = cnt.get(p[3], 0) + 1
        if p[2] == "PENDING" and p[1].startswith("seg5_"):
            st, ed = p[1][len("seg5_"):].split("_")
            segs.append((int(st), int(ed), p[0], p[3]))
    return cnt, segs


def submit_one(st, ed, part, cpus=8, mem="64G", tm="4:00:00"):
    cmd = ["sbatch", f"--partition={part}", f"--job-name=seg5_{st}_{ed}",
           "--gres=gpu:1", f"--cpus-per-task={cpus}", f"--mem={mem}", f"--time={tm}",
           f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},"
           f"MODEL_NAME={MODEL_ROOT}/huangmeixi_{st}_{ed}",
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
    ap.add_argument("--low-first", action="store_true",
                    help="优先搬帧号小的段（让高优先级分区先啃前面的帧）")
    ap.add_argument("--from", dest="src_only", default="",
                    help="逗号分隔的源分区白名单；为空表示任意分区。"
                         "用来避免两次搬迁互相把刚搬过去的段又搬回来。")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.to not in PART_GPU:
        print(f"未知分区 {args.to}")
        return 1

    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}
    cnt, segs = my_jobs_by_partition()

    room = SUBMIT_CAP - cnt.get(args.to, 0)
    if room <= 0:
        print(f"{args.to} 已满 ({cnt.get(args.to,0)}/{SUBMIT_CAP})，无需搬")
        return 0

    src = [s for s in segs if s[3] != args.to]
    if args.src_only:
        allow = set(x.strip() for x in args.src_only.split(",") if x.strip())
        src = [s for s in src if s[3] in allow]
    src.sort(key=lambda x: x[0] if args.low_first else -x[0])
    take = src[:min(args.count, room)]
    print(f"{args.to} 空位 {room}；源分区 PENDING 共 {len(src)}；本次搬 {len(take)} 段")

    if args.dry_run:
        for st, ed, jid, p in take[:10]:
            print(f"  {jid} seg5_{st}_{ed}  ({p})")
        return 0

    ok = 0
    for st, ed, jid, p in take:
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
        time.sleep(0.12)
    write_manifest(rows)
    print(f"搬迁完成 {ok} 段 -> {args.to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
