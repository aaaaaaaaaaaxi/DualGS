#!/usr/bin/env python3
"""把打包在 multi8 作业里的段拆回独立的单段作业。

背景：i64m1tga800u8ka 分区要求整节点 8 卡 + 64 核 + 900G，实测 3 台节点长期
被别人的整节点作业占着，multi8 始终排不上。而 submit_multi_1f.py 会把
emergency_gpu 队列里排队的段 scancel 掉再打包进 multi8 —— 相当于把本来
能跑的段搬进死区。

尾段实测真正有效的是「4 核 + 24G + 14 分钟时限」的单段作业：能挤进只空
4 核的碎片节点，且 14 分钟时限让它能进 backfill 通道。

用法: python3 scripts/unpack_multi_1f.py [--dry-run]
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_1f.tsv")
MODEL_ROOT = "lilang_new_1f/segments"
HDR = ["jobid", "frame_st", "frame_ed", "frames", "model_name", "partition",
       "gpu", "time_limit", "submit_time", "status"]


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
            f.write("\t".join(str(r.get(h, "")) for h in HDR) + "\n")
    os.replace(tmp, MANIFEST)


def multi_jobs():
    """队列里 job 名为 multi8 的作业 -> [(jobid, [frame_st...])]"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T"], capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) == 3 and p[1] == "multi8":
            out.append((p[0], p[2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="emergency_gpu")
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", default="24G")
    ap.add_argument("--time", default="00:14:00")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_manifest()
    mj = multi_jobs()
    if not mj:
        print("队列里没有 multi8 作业，无需拆包")
        return 0

    for jid, state in mj:
        victims = [r for r in rows if r["jobid"] == jid]
        print(f"multi8 作业 {jid} ({state}) 含 {len(victims)} 段: "
              f"{[r['frame_st'] for r in victims]}")
        if args.dry_run:
            continue
        subprocess.run(["scancel", jid], capture_output=True, text=True)
        time.sleep(0.3)
        for r in victims:
            st, ed = r["frame_st"], r["frame_ed"]
            model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
            cmd = ["sbatch", f"--partition={args.part}",
                   f"--job-name=seg1_{st}_{ed}", "--gres=gpu:1",
                   f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
                   f"--time={args.time}",
                   f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
                   SBATCH]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  !! {st}-{ed} 提交失败: {(res.stderr or res.stdout).strip()}")
                continue
            newjid = res.stdout.split()[-1]
            r["jobid"] = newjid
            r["partition"] = args.part
            r["gpu"] = "a800"
            r["time_limit"] = args.time
            print(f"  {st}-{ed} -> {newjid} ({args.part}, {args.cpus}核/{args.mem})")
            time.sleep(0.08)

    if not args.dry_run:
        write_manifest(rows)
        print("清单已更新")
    return 0


if __name__ == "__main__":
    sys.exit(main())
