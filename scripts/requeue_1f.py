#!/usr/bin/env python3
"""把 1 帧批里 PENDING 的段按新的资源请求重新提交（原地重投）。

为什么需要
----------
集群 SelectType=select/cons_tres、SelectTypeParameters=CR_CORE_MEMORY，
也就是说 CPU 核是第一选择维度、GRES(GPU) 只是普通 TRES 之一。实测 A800 池
120 张卡里有 34 张是空闲的，但这些空闲卡几乎全部落在 CPU 已 64/64 占满的
节点上（那些节点被别人的整节点作业占着 CPU）。

于是"申请 8 核 + 64G + 1 卡"的作业当下只有极少数节点放得下：
    gpu1-12 (CPU 剩 14, GPU 剩 3)、gpu1-38 (CPU 剩 23, GPU 剩 4)
而申请 4 核 + 32G 还能塞进 gpu1-11 (CPU 剩 4) 和 gpu1-41 (FreeMem 28G)。

尾段只剩几十段时，把 CPU 请求降一档换取并发度是划算的。

用法
----
  python3 scripts/requeue_1f.py --cpus 4 --mem 32G --count 1 --dry-run
  python3 scripts/requeue_1f.py --cpus 4 --mem 32G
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


def pending_jobs():
    """返回 [(jobid, st, ed, partition)]，取自 squeue 里 PENDING 的 seg1_ 作业。"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%i %j %T %P"], capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().split("\n"):
        p = line.split()
        if len(p) != 4 or p[2] != "PENDING" or not p[1].startswith("seg1_"):
            continue
        st, ed = p[1][len("seg1_"):].split("_")
        out.append((p[0], int(st), int(ed), p[3]))
    return out


def submit_epoch(jids):
    """sacct 取作业提交时刻（epoch 秒）。squeue 的 %V/%S 对 PENDING 返回的是
    预计开始时间，不是真实等待时长。"""
    out = {}
    if not jids:
        return out
    r = subprocess.run(["sacct", "-j", ",".join(jids), "--format=JobID,Submit",
                        "-n", "-X", "-P"], capture_output=True, text=True)
    for line in r.stdout.strip().split("\n"):
        f = line.split("|")
        if len(f) < 2 or not f[1].strip():
            continue
        try:
            out[f[0].strip()] = datetime.strptime(
                f[1].strip(), "%Y-%m-%dT%H:%M:%S").timestamp()
        except ValueError:
            continue
    return out


def submit_one(st, ed, part, cpus, mem, tm="4:00:00"):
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
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", default="32G")
    ap.add_argument("--time", default="00:14:00",
                    help="time limit；<=15:00 才能进 backfill 通道（bf_max_time=900）")
    ap.add_argument("--count", type=int, default=0, help="0 = 全部")
    ap.add_argument("--partitions", default="", help="只处理这些分区的 PENDING，留空=全部")
    ap.add_argument("--min-wait", type=int, default=0,
                    help="只重投已等待至少 N 秒的 PENDING 作业")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}
    jobs = pending_jobs()
    if args.partitions:
        allow = set(x.strip() for x in args.partitions.split(",") if x.strip())
        jobs = [j for j in jobs if j[3] in allow]
    if args.min_wait > 0:
        sub = submit_epoch([j[0] for j in jobs])
        now = datetime.now().timestamp()
        jobs = [j for j in jobs if j[0] in sub and now - sub[j[0]] >= args.min_wait]
    if args.count:
        jobs = jobs[:args.count]

    print(f"待重投 {len(jobs)} 段 -> {args.cpus} 核 / {args.mem} / {args.time}")
    if args.dry_run:
        for jid, st, ed, p in jobs[:10]:
            print(f"  {jid} seg1_{st}_{ed} ({p})")
        return 0

    ok = 0
    for jid, st, ed, p in jobs:
        subprocess.run(["scancel", jid], capture_output=True, text=True)
        time.sleep(0.05)
        newjid, msg = submit_one(st, ed, p, args.cpus, args.mem, args.time)
        if not newjid:
            print(f"  !! {st}-{ed} 提交失败: {msg}")
            continue
        row = by_st.get(st)
        if row is not None:
            row["jobid"] = newjid
            row["partition"] = p
            row["time_limit"] = args.time
            row["status"] = "OK"
        ok += 1
        time.sleep(0.08)
    write_manifest(rows)
    print(f"重投完成 {ok} 段")
    return 0


if __name__ == "__main__":
    sys.exit(main())
