#!/usr/bin/env python3
"""把若干待跑段交给 8 卡独占节点（i64m1tga800u8ka）并行训练。

背景：A800 池的空闲卡全落在 CPU 已占满的节点上，单卡小作业抢不到；
i64m1tga800u8ka 分区强制整节点申请（8 卡 + 64 核），绕开 1 卡碎片竞争，
一旦调度上就是 8 段并行。

用法:
  python3 scripts/submit_multi_1f.py --count 8 --dry-run
  python3 scripts/submit_multi_1f.py --count 8
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_multi.sbatch")
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_1f.tsv")
MODEL_ROOT = "lilang_new_1f/segments"
PART = "i64m1tga800u8ka"
HDR = ["jobid", "frame_st", "frame_ed", "frames", "model_name", "partition",
       "gpu", "time_limit", "submit_time", "status"]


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


def pending_segments():
    """squeue 里 PENDING 的 seg1_ 作业 -> [(jobid, st, ed)]"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T"], capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) != 3 or p[2] != "PENDING" or not p[1].startswith("seg1_"):
            continue
        st, ed = p[1][len("seg1_"):].split("_")
        out.append((p[0], int(st), int(ed)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个待跑段")
    ap.add_argument("--cpus", type=int, default=64)
    ap.add_argument("--mem", default="900G")
    ap.add_argument("--time", default="6-00:00:00")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}
    cands = pending_segments()[args.skip:args.skip + args.count]
    if not cands:
        print("没有待跑段")
        return 1

    seg_list = ",".join(f"{st}:{ed}" for _, st, ed in cands)
    print(f"8 卡独占批次（{len(cands)} 段）: {seg_list}")
    if args.dry_run:
        for jid, st, ed in cands:
            print(f"  {jid} seg1_{st}_{ed}")
        return 0

    # 先撤掉这些段的单卡作业，避免同段跑两遍
    for jid, _, _ in cands:
        subprocess.run(["scancel", jid], capture_output=True, text=True)
        time.sleep(0.05)

    cmd = ["sbatch", f"--partition={PART}", f"--gres=gpu:a800:8",
           f"--cpus-per-task={args.cpus}", f"--mem={args.mem}", f"--time={args.time}",
           "--job-name=multi8",
           f"--export=ALL,SEG_LIST={seg_list},OUT_ROOT={MODEL_ROOT}",
           SBATCH]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("提交失败:", (r.stderr or r.stdout).strip())
        return 1
    newjid = r.stdout.split()[-1]
    print(f"已提交 8 卡作业 {newjid}")

    for _, st, ed in cands:
        row = by_st.get(st)
        if row is not None:
            row["jobid"] = newjid
            row["partition"] = PART
            row["gpu"] = "a800"
            row["status"] = "OK"
    write_manifest(rows)
    print(f"清单已更新 {len(cands)} 段 -> jobid {newjid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
