#!/usr/bin/env python3
"""把 lilang_new 110-2218 按**每 1 帧一段**切成 2109 段，滚动提交训练。

和 100 帧批的关系
----------------
100 帧批（lilang_new_100f）跑完后，本批再把 110-2218 每帧单独训一遍，
每帧自成一段（--frame_st N --frame_ed N+1），互不继承上一帧的 motion。
输出在独立根目录 lilang_new_1f/，不覆盖任何已有结果。

分区与配额
----------
每个分区对我有独立的 QOS：每用户 GPU 配额 + **每用户待提交上限
MaxSubmitJobsPU = 50**（统计 PENDING + RUNNING，不是只算待提交）。
所以 2109 段不可能一次全投进去，必须边跑边投。

    分区               tier  我的GPU配额  待提交上限  GPU
    emergency_gpu       300       8          50       A800
    emergency_gpua40    300       8          50       A40
    i64m1tga800ue       200      16          50       A800
    i64m1tga40ue        200      16          50       A40
    long_gpu            100      16          50       A800
    i64m1tga800u        100      16          50       A800
    i64m1tga40u         100      16          50       A40

tier = 分区 PriorityJobFactor。这几个分区共用同一批节点，**tier 高的分区在
抢释放出来的卡时优先**——100 帧批实测：tier 200/300 的 12 段全部按时开跑，
tier 100 的 9 段在 long_gpu 排了 35 小时零启动。所以优先往高 tier 投。

已排除
------
  * i64m1tga800u8ka / i64m1tga40u8ka —— QOS 同时含 a40/a800，GRES 写法被拒
  * i64m1tga800ue 的 drain 节点（gpu3-13 维护）—— 节点级问题，分区仍可用
  * debug —— MaxTime 只有 30 分钟
  * slurm01_qos / czhangcn_rent —— AllowAccounts 限制，进不去

用法
----
  python3 scripts/submit_lilang_new_1f.py --fill     # 投满各分区槽位
  python3 scripts/submit_lilang_new_1f.py --retry-failed   # 补投 DEFERRED
  python3 scripts/submit_lilang_new_1f.py --dry-run
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MODEL_ROOT = "lilang_new_1f/segments"
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_1f.tsv")

# (分区, tier, GPU 类型) —— tier 高的优先
LAYOUT = [
    ("emergency_gpu",    300, "a800"),
    ("emergency_gpua40", 300, "a40"),
    ("i64m1tga800ue",    200, "a800"),
    ("i64m1tga40ue",     200, "a40"),
    ("long_gpu",         100, "a800"),
    ("i64m1tga800u",     100, "a800"),
    ("i64m1tga40u",      100, "a40"),
]
TIER = {p: t for p, t, _ in LAYOUT}
GPU_TYPE = {p: g for p, _, g in LAYOUT}
PART_GPU = {                       # QOS MaxTRESPerUser 里的 gres/gpu
    "emergency_gpu": 8, "emergency_gpua40": 8,
    "i64m1tga800ue": 16, "i64m1tga40ue": 16,
    "long_gpu": 16, "i64m1tga800u": 16, "i64m1tga40u": 16,
}
SUBMIT_CAP = 50                    # QOS MaxSubmitJobsPU

FRAME_ST, FRAME_ED = 110, 2219
STEP = 1

HDR = ["jobid", "frame_st", "frame_ed", "frames", "model_name", "partition",
       "gpu", "time_limit", "submit_time", "status"]


def build_segments():
    segs = []
    st = FRAME_ST
    while st < FRAME_ED:
        segs.append((st, st + STEP))
        st += STEP
    return segs


def my_jobs_per_partition():
    """我在各分区的作业数（PENDING + RUNNING）——MaxSubmitJobsPU 统计的就是这个。"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                        "-o", "%P %T"], capture_output=True, text=True)
    cnt = {}
    for line in r.stdout.split("\n"):
        p = line.strip().split()
        if len(p) == 2:
            cnt[p[0]] = cnt.get(p[0], 0) + 1
    return cnt


def submit_one(st, ed, part, args):
    model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
    cmd = [
        "sbatch", f"--partition={part}", f"--job-name=seg1_{st}_{ed}",
        "--gres=gpu:1", f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
        f"--time={args.time}",
        f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
        SBATCH,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        return None, (msg[-1] if msg else "?"), model_name
    return r.stdout.split()[-1], "OK", model_name


def read_manifest():
    rows = []
    if not os.path.isfile(MANIFEST):
        return rows
    with open(MANIFEST) as f:
        hdr = f.readline().strip().split("\t")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == len(hdr):
                rows.append(dict(zip(hdr, c)))
    return rows


def write_manifest(rows):
    tmp = MANIFEST + ".tmp"
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(tmp, "w") as f:
        f.write("\t".join(HDR) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(h, "")) for h in HDR) + "\n")
    os.replace(tmp, MANIFEST)


def productive_partitions():
    """有作业真正跑完的分区（说明这个分区拿得到卡）。

    实测（12-03）：i64m1tga40ue / long_gpu / i64m1tga800u / i64m1tga40u
    这 4 个分区从头到尾一个作业都没跑起来过（PriorityTier 太低，抢不到释放的卡），
    作业堆在那儿干等到天荒地老。所以新提交的段要**优先投给真正能跑起来的分区**，
    这些死分区只作为最后的兜底。
    """
    job2part = {}
    for r in read_manifest():
        if r.get("jobid"):
            job2part[r["jobid"]] = r.get("partition", "")
    if not job2part:
        return set()
    out = subprocess.run(["sacct", "-X", "-S", "2026-11-25",
                          "--format=JobIDRaw,State", "-n", "-P"],
                         capture_output=True, text=True).stdout
    prod = set()
    for line in out.splitlines():
        c = line.split("|")
        if len(c) >= 2 and c[0] in job2part and c[1].startswith("COMPLETED"):
            prod.add(job2part[c[0]])
    return prod


def pick_partition(cnt, exclude=(), prod=()):
    """挑一个还有提交额度的分区：tier 高优先，其次剩余 GPU 配额多优先。

    注意 MaxSubmitJobsPU 和每用户 GPU 配额是两回事：前者限制"作业条数"，
    后者限制"同时占几张卡"。两者都得满足。
    """
    cands = []
    for p, _, _ in LAYOUT:
        if p in exclude:
            continue
        if cnt.get(p, 0) >= SUBMIT_CAP:
            continue
        cands.append(p)
    if not cands:
        return None
    # 优先投给真正跑出过作业的分区（拿得到卡）；其次按 tier；再其次看负载
    if prod:
        good = [p for p in cands if p in prod]
        if not good:
            # 有产出的分区都满员 -> 本轮不投，等作业跑完腾出槽位再投。
            # 千万别回退到死分区：那些作业从头到尾抢不到卡，堆着也是白堆。
            return None
        pool = good
    else:
        pool = cands          # 冷启动：还没有任何分区出过活，先铺开
    return max(pool, key=lambda p: (TIER[p], -cnt.get(p, 0)))


def fill(args):
    """把还没投的段投进各分区槽位（受 SUBMIT_CAP 限制）。"""
    segs = build_segments()
    rows = read_manifest()
    by_st = {int(r["frame_st"]): r for r in rows}
    cnt = my_jobs_per_partition()
    prod = productive_partitions()
    if prod:
        print(f"能跑出作业的分区: {', '.join(sorted(prod))}")

    # 已投过的段不再投
    todo = [(s, e) for (s, e) in segs
            if by_st.get(s, {}).get("status") not in ("OK", "RUNNING", "DONE")]

    ok = defer = 0
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    for s, e in todo:
        part = pick_partition(cnt)
        if part is None:
            defer += 1
            by_st.setdefault(s, {"jobid": "", "frame_st": str(s), "frame_ed": str(e),
                                 "frames": str(e - s),
                                 "model_name": f"{MODEL_ROOT}/huangmeixi_{s}_{e}",
                                 "partition": "", "gpu": "", "time_limit": args.time,
                                 "submit_time": "", "status": "DEFERRED"})
            continue
        jid, msg, model_name = submit_one(s, e, part, args)
        if not jid:
            print(f"  !! 提交失败 {s}-{e} -> {part}: {msg[:120]}")
            defer += 1
            continue
        cnt[part] = cnt.get(part, 0) + 1
        ok += 1
        by_st[s] = {"jobid": jid, "frame_st": str(s), "frame_ed": str(e),
                    "frames": str(e - s), "model_name": model_name,
                    "partition": part, "gpu": GPU_TYPE[part],
                    "time_limit": args.time, "submit_time": now, "status": "OK"}
        time.sleep(0.08)

    # 保持帧序写回
    out = []
    for s, e in segs:
        if s in by_st:
            out.append(by_st[s])
    write_manifest(out)
    print(f"本轮提交 {ok} 段成功，{defer} 段仍待投；清单: {MANIFEST}")
    return 0


def retry_failed(args):
    """把清单里 DEFERRED / 失败的段重投到还有额度的分区。"""
    rows = read_manifest()
    if not rows:
        # 还没建过清单（首次运行）——直接走 fill
        print("清单为空，执行首次填充")
        return fill(args)
    todo = [r for r in rows if r["status"] not in ("OK", "RUNNING", "DONE")]
    if not todo:
        print("清单里没有待投的段")
        return 0
    cnt = my_jobs_per_partition()
    prod = productive_partitions()
    if prod:
        print(f"能跑出作业的分区: {', '.join(sorted(prod))}")
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    ok = 0
    for r in todo:
        st, ed = int(r["frame_st"]), int(r["frame_ed"])
        part = pick_partition(cnt, prod=prod)
        if part is None:
            continue
        jid, msg, model_name = submit_one(st, ed, part, args)
        if not jid:
            continue
        cnt[part] = cnt.get(part, 0) + 1
        r.update({"jobid": jid, "partition": part, "gpu": GPU_TYPE[part],
                  "model_name": model_name, "time_limit": args.time,
                  "submit_time": now, "status": "OK"})
        ok += 1
        time.sleep(0.08)
    write_manifest(rows)
    print(f"补投完成: {ok} 成功，{len(todo)-ok} 仍待投")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill", action="store_true", help="投满各分区槽位")
    ap.add_argument("--retry-failed", action="store_true", help="补投 DEFERRED 的段")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem", default="64G")
    ap.add_argument("--time", default="00:14:00",
                    help="time limit；<=15:00 才能进 backfill 通道"
                         "（集群 bf_max_time=900 秒），单段实测 P99=11.6 分钟")
    args = ap.parse_args()

    segs = build_segments()
    assert len(segs) == 2109
    assert sum(e - s for s, e in segs) == 2109
    print(f"分段: {len(segs)} 段 x {STEP} 帧, 共 {sum(e-s for s,e in segs)} 帧 ({FRAME_ST}-{FRAME_ED-1})")
    cap = len(LAYOUT) * SUBMIT_CAP
    print(f"提交上限: {len(LAYOUT)} 分区 x {SUBMIT_CAP} = {cap} 段/轮（跑完释放，需滚动补投）")
    for p, t, g in LAYOUT:
        print(f"  {p:<18} tier={t:<4} {g:<5} 每用户配额 {PART_GPU[p]} 卡")

    if args.dry_run:
        for s, e in segs[:6]:
            print(f"  seg1_{s}_{e}  MODEL_NAME={MODEL_ROOT}/huangmeixi_{s}_{e}")
        print("\n[dry-run] 未做任何改动")
        return 0
    if args.retry_failed:
        return retry_failed(args)
    return fill(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
