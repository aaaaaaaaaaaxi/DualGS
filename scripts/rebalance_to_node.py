#!/usr/bin/env python3
"""把标准队列尾部的若干段改投到整节点 8 卡作业。

为什么要再平衡
--------------
标准队列（emergency_gpu / long_gpu / i64m1tga800ue / i64m1tga800u /
emergency_gpua40 / i64m1tga40ue / i64m1tga40u）受物理 GPU 供给限制，实测只能
同时跑起 13 段；而 u8ka 分区独占的 gpu1-23 整节点空闲，能再并行跑 8 段。
两路是**互不争抢的独立资源**，所以总吞吐 = 13/0.8h + 8/0.77h ≈ 26 段/小时。

最优切分：让两路同时收尾，即
    标准队列段数 / 13 = 节点段数 / 8
=> 节点路径约占总段数的 38.5%。

标准队列里 Slurm 按提交顺序（≈帧号升序）启动，所以应该把**帧号最大的尾部段**
挪到节点路径，标准队列继续啃前面的段，整体收尾时间最短。

用法
----
python3 scripts/rebalance_to_node.py --count 91
"""
import argparse
import os
import subprocess
import sys

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")
HDR = ["frame_st", "frame_ed", "frames", "partition", "gpu", "jobid", "status"]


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


def pending_standard_jobs():
    """标准队列里 PENDING 的 seg5_* 作业 -> [(frame_st, frame_ed, jobid), ...]"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T %P"],
                       capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) != 4 or not p[1].startswith("seg5_"):
            continue
        if p[2] != "PENDING":
            continue
        if p[3] in ("i64m1tga800u8ka", "i64m1tga40u8ka"):
            continue
        st, ed = p[1][len("seg5_"):].split("_")
        out.append((int(st), int(ed), p[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, required=True, help="要挪多少段到节点路径")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}

    pend = pending_standard_jobs()
    pend.sort(key=lambda x: -x[0])          # 帧号从大到小
    take = pend[:args.count]
    if not take:
        print("标准队列没有可挪的 PENDING 段")
        return 0
    print(f"标准队列 PENDING 段 {len(pend)} 个，本次挪 {len(take)} 个到节点路径")
    print(f"  帧范围 {min(t[0] for t in take)} - {max(t[1] for t in take)}")

    if args.dry_run:
        for st, ed, jid in take[:10]:
            print(f"  {jid}  seg5_{st}_{ed}")
        print("  ...")
        return 0

    jids = [t[2] for t in take]
    r = subprocess.run(["scancel"] + jids, capture_output=True, text=True)
    print(f"scancel {len(jids)} 个作业: {r.returncode}")

    n = 0
    for st, ed, _ in take:
        row = by_st.get(st)
        if row is None or int(row["frame_ed"]) != ed:
            print(f"  !! 清单里找不到 {st}-{ed}，跳过")
            continue
        row["status"] = "DEFERRED"
        row["jobid"] = ""
        row["partition"] = ""
        n += 1
    write_manifest(rows)
    print(f"清单已更新: {n} 段改为 DEFERRED（可由 submit_node8.py 认领）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
