#!/usr/bin/env python3
"""把 lilang_new 110-2218 按每 5 帧一段切成 422 段，铺到 7 个 GPU 分区提交训练。

分区选择
--------
每个分区对我是独立 QOS，有独立的**每用户 GPU 配额**和**每用户待提交作业上限
(MaxSubmitJobsPU = 50)**。上一轮实测 GPU 利用率均值只有 55%（41% 样本 <50%），
瓶颈在 CPU/数据加载侧而非算力，所以**并发段数比单段速度更值钱** —— 把段铺到
多个分区，用各分区配额叠加，才能同时跑起更多段。

    分区               factor  我的GPU配额  待提交上限  GPU
    emergency_gpu       300       8          50        A800
    emergency_gpua40    300       8          50        A40
    i64m1tga800ue       200      16          50        A800
    i64m1tga40ue        200      16          50        A40
    long_gpu            100      16          50        A800
    i64m1tga800u        100      16          50        A800
    i64m1tga40u         100      16          50        A40

已排除：
  * i64m1tga800u8ka / i64m1tga40u8ka —— QOS 同时含 gres/gpu:a40 和 gres/gpu:a800，
    任何 GRES 写法提交都报 "Unspecified error"（QOS 配置坏了）
  * debug —— MaxTime 只有 30 分钟，装不下一个 5 帧段
  * slurm01_qos / czhangcn_rent —— AllowAccounts 限制，我的账号进不去
  * long_gpu 里 gpu1-38/41/43 是 DRAIN 节点，Slurm 会报
    "Nodes required for job are DOWN, DRAINED or reserved"

分配用平滑加权轮转（权重 = 各分区的 GPU 配额），保证每个分区拿到的段在整个帧
区间上均匀铺开；某分区一旦不服务，其余分区仍能均匀覆盖全区间。

提交受 MaxSubmitJobsPU=50 限制：7×50 = 350 < 422，所以本轮先提交 350 段，
剩下 72 段记进清单等槽位释放后补投（--retry-failed）。

输出目录用独立根目录 lilang_new_5f/，**不覆盖**上一轮已完成的 34 段结果。
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MODEL_ROOT = "lilang_new_5f"
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")

# (分区, GPU配额权重, GPU类型)
LAYOUT = [
    ("emergency_gpu",    8,  "a800"),
    ("long_gpu",        16,  "a800"),
    ("i64m1tga800ue",   16,  "a800"),
    ("i64m1tga800u",    16,  "a800"),
    ("emergency_gpua40", 8,  "a40"),
    ("i64m1tga40ue",    16,  "a40"),
    ("i64m1tga40u",     16,  "a40"),
]

# 每个 QOS 的 MaxSubmitJobsPU
SUBMIT_CAP = 50

FRAME_ST, FRAME_ED = 110, 2219
STEP = 5


def build_segments():
    segs = []
    st = FRAME_ST
    while st < FRAME_ED:
        ed = min(st + STEP, FRAME_ED)
        segs.append((st, ed))
        st = ed
    return segs


def assign(segs):
    """平滑加权轮转：cur[bi] -= total（SWRR 定义），减 1 会让小权重分区永远轮不到。"""
    weights = [(p, w, g) for p, w, g in LAYOUT]
    total = sum(w for _, w, _ in weights)
    cur = [0.0] * len(weights)
    out = []
    for _ in segs:
        best, bi = -1.0, 0
        for i, (_, w, _) in enumerate(weights):
            cur[i] += w
            if cur[i] > best:
                best, bi = cur[i], i
        cur[bi] -= total
        out.append(weights[bi])
    return out


def pending_per_partition():
    """各分区当前我的作业数（待提交 + 运行中）。

    注意：QOS 的 MaxSubmitJobsPU 统计的是该 QOS 下用户的**全部**作业
    （PENDING + RUNNING），不只是待提交的。实测 emergency_gpu 在 43 个
    PD + 8 个 R = 51 时，sbatch 直接报 QOSMaxSubmitJobPerUserLimit。
    所以额度要等作业**跑完**才释放，不是开始运行就释放。
    """
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""),
                        "-h", "-o", "%P %T"], capture_output=True, text=True)
    cnt = {}
    for line in r.stdout.split("\n"):
        parts = line.strip().split()
        if len(parts) == 2:
            cnt[parts[0]] = cnt.get(parts[0], 0) + 1
    return cnt


def submit_one(st, ed, part, args):
    model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
    cmd = [
        "sbatch", f"--partition={part}", f"--job-name=seg5_{st}_{ed}",
        "--gres=gpu:1", f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
        f"--time={args.time}",
        f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
        SBATCH,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        return None, (msg[-1] if msg else "?")
    parts = r.stdout.split()
    return (parts[-1] if parts else ""), "OK"


def write_manifest(rows, hdr):
    with open(MANIFEST, "w") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(str(r[h]) for h in hdr) + "\n")


HDR = ["frame_st", "frame_ed", "frames", "partition", "gpu", "jobid", "status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem", default="64G")
    ap.add_argument("--time", default="4:00:00")
    ap.add_argument("--retry-failed", action="store_true",
                    help="把清单里没提交成功的段重投到还有提交额度的分区")
    args = ap.parse_args()

    segs = build_segments()
    plan = assign(segs)
    assert len(segs) == len(plan) == 422
    assert sum(e - s for s, e in segs) == 2109

    print(f"分段: {len(segs)} 段, 共 {sum(e-s for s,e in segs)} 帧 (110-2218), 每段 {STEP} 帧")
    for p, w, g in LAYOUT:
        n = sum(1 for x in plan if x[0] == p)
        print(f"  {p:<16} {g}  配额{w:>3}  {n:>3} 段")
    cap = len(LAYOUT) * SUBMIT_CAP
    print(f"提交上限: {len(LAYOUT)} 个分区 x {SUBMIT_CAP} = {cap} 段/轮，本轮需 {len(segs)} 段")
    if cap < len(segs):
        print(f"  -> 预计 {len(segs)-cap} 段要等槽位释放后补投")
    print()

    if args.retry_failed:
        return retry_failed(args)

    if args.dry_run:
        for i in range(6):
            (s, e), (p, _, _) = segs[i], plan[i]
            print(f"  seg5_{s}_{e}  -> {p:<16} MODEL_NAME={MODEL_ROOT}/huangmeixi_{s}_{e}")
        print("\n[dry-run] 未做任何改动")
        return 0

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    pend = pending_per_partition()
    rows, ok, deferred = [], 0, 0
    for (s, e), (p, _, g) in zip(segs, plan):
        row = {"frame_st": s, "frame_ed": e, "frames": e - s, "partition": p,
               "gpu": g, "jobid": "", "status": ""}
        if pend.get(p, 0) >= SUBMIT_CAP:
            row["status"] = "DEFERRED"
            deferred += 1
            rows.append(row)
            continue
        jid, msg = submit_one(s, e, p, args)
        if jid:
            pend[p] = pend.get(p, 0) + 1
            row["jobid"] = jid
            row["status"] = "OK"
            ok += 1
        else:
            # 该分区额度满了 -> 换下一个还有额度的分区
            alt = None
            for q, _, _ in LAYOUT:
                if pend.get(q, 0) < SUBMIT_CAP:
                    jid2, _ = submit_one(s, e, q, args)
                    if jid2:
                        pend[q] = pend.get(q, 0) + 1
                        row["partition"] = q
                        row["jobid"] = jid2
                        row["status"] = "OK"
                        ok += 1
                        alt = q
                        break
            if alt is None:
                row["status"] = "DEFERRED"
                deferred += 1
        rows.append(row)
        time.sleep(0.12)

    write_manifest(rows, HDR)
    print(f"提交完成: {ok} 成功, {deferred} 段待补投")
    print(f"清单: {MANIFEST}")
    return 0


def retry_failed(args):
    if not os.path.isfile(MANIFEST):
        print("找不到清单", MANIFEST)
        return 1
    rows = []
    with open(MANIFEST) as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == len(HDR):
                rows.append(dict(zip(HDR, c)))
    # 只补投 DEFERRED 的段。status=NODE 的段已经被整节点 8 卡作业领走了
    # (见 scripts/submit_node8.py)，不能重复投。
    todo = [r for r in rows if r["status"] == "DEFERRED"]
    if not todo:
        print("清单里没有待补投的段")
        return 0

    pend = pending_per_partition()
    # 优先投到 PriorityJobFactor 高的分区：emergency_*(300) > i64m1tga*ue(200)
    # > long_gpu / i64m1tga800u / i64m1tga40u(100)。同一优先级内再按负载升序。
    rank = {"emergency_gpu": 0, "emergency_gpua40": 0,
            "i64m1tga800ue": 1, "i64m1tga40ue": 1,
            "long_gpu": 2, "i64m1tga800u": 2, "i64m1tga40u": 2}
    order = sorted([p for p, _, _ in LAYOUT],
                    key=lambda p: (rank.get(p, 9), pend.get(p, 0)))
    ok = 0
    for r in todo:
        st, ed = int(r["frame_st"]), int(r["frame_ed"])
        placed = False
        for p in order:
            if pend.get(p, 0) >= SUBMIT_CAP:
                continue
            jid, msg = submit_one(st, ed, p, args)
            if jid:
                pend[p] = pend.get(p, 0) + 1
                r["partition"] = p
                r["jobid"] = jid
                r["status"] = "OK"
                ok += 1
                placed = True
                print(f"  补投 {st}-{ed} -> {p:<16} 作业 {jid}")
                break
        if not placed:
            print(f"  !! 仍无法提交 {st}-{ed}：所有分区提交额度已满，稍后再试")
        time.sleep(0.12)
    write_manifest(rows, HDR)
    print(f"\n补投完成: {ok} 成功, {len(todo)-ok} 仍待补投")
    return 0


if __name__ == "__main__":
    sys.exit(main())
