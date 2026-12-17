#!/usr/bin/env python3
"""把 lilang_new 110-2218 按每 10 帧一段切成 211 段，铺到多个分区提交训练。

为什么铺多分区
--------------
集群上每个分区的 QOS 对我都有独立的每用户配额（cpu / GPU 上限），而物理卡
是全集群共享的。上轮实测 GPU 利用率均值只有 55%（41% 样本 <50%），说明瓶颈
在 CPU/数据加载侧而不是 GPU 算力，所以**并发段数比单段速度更重要** —— 用多个
分区的配额叠加，能同时跑起来的段数比只挤一个分区多。

分区分配按我每用户的 GPU 配额比例（加权平滑轮转，保证每个分区拿到的段在整个
帧区间上均匀铺开；某个分区一旦卡死，其余分区仍能均匀覆盖全区间）：

    emergency_gpu    8 卡  ->  26 段
    long_gpu        16 卡  ->  53 段
    i64m1tga800ue   16 卡  ->  53 段
    emergency_gpua40 8 卡  ->  26 段   (A40)
    i64m1tga40ue    16 卡  ->  53 段   (A40)
                              ------
                              211 段

每段参数与上一轮完全一致（--iterations 30000 --subseq_iters 15000
--training_mode 0 --parallel_load -r 2），只是分段粒度从 100 帧变成 10 帧。

输出目录用独立根目录 lilang_new_10f/，**不覆盖**上一轮已完成的 34 段结果
（其中 huangmeixi_870_880 / 880_890 ... 990_1000 这 13 个 10 帧段与新切分同名，
放同一个根目录会直接撞掉）。
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MODEL_ROOT = "lilang_new_10f"          # trained_models/ 下的独立根目录
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_10f.tsv")

# 分区 -> (份数, GPU 类型)
LAYOUT = [
    ("emergency_gpu",    26, "a800"),
    ("long_gpu",         53, "a800"),
    ("i64m1tga800ue",    53, "a800"),
    ("emergency_gpua40", 26, "a40"),
    ("i64m1tga40ue",     53, "a40"),
]

FRAME_ST, FRAME_ED = 110, 2219
STEP = 10


def build_segments():
    segs = []
    st = FRAME_ST
    while st < FRAME_ED:
        ed = min(st + STEP, FRAME_ED)
        segs.append((st, ed))
        st = ed
    return segs


def assign(segs):
    """平滑加权轮转：各分区的段在整个帧区间上均匀散开。

    注意是 cur[bi] -= total 而不是 -= 1：SWRR 的定义就是按权重比例分配，
    减 1 会让权重小的分区永远轮不到（实测 emergency_gpu 拿到 0 段）。
    """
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
    # 各分区拿到的段数必须等于它声明的份数
    for p, w, _ in LAYOUT:
        got = sum(1 for x in out if x[0] == p)
        assert got == w, f"分区 {p} 分配到 {got} 段，应为 {w}"
    return out


def submit_one(st, ed, part, args):
    model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
    cmd = [
        "sbatch", f"--partition={part}", f"--job-name=seg10_{st}_{ed}",
        "--gres=gpu:1", f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
        f"--time={args.time}",
        f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
        SBATCH,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "?"
    parts = r.stdout.split()
    return (parts[-1] if parts else ""), "OK"


def pending_per_partition():
    """各分区当前我的待提交作业数。"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-t", "PD",
                        "-h", "-o", "%P"], capture_output=True, text=True)
    cnt = {}
    for line in r.stdout.split("\n"):
        line = line.strip()
        if line:
            cnt[line] = cnt.get(line, 0) + 1
    return cnt


def retry_failed(args):
    """补投：把清单里 FAILED 的段重投到还有提交额度的分区。

    每个 QOS 的 MaxSubmitJobsPU = 50，pending 超过就被拒
    (QOSMaxSubmitJobPerUserLimit)。所以优先挑 pending 少的分区。
    """
    if not os.path.isfile(MANIFEST):
        print("找不到清单", MANIFEST)
        return 1
    rows = []
    with open(MANIFEST) as f:
        hdr = f.readline().strip().split("\t")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) == len(hdr):
                rows.append(dict(zip(hdr, c)))
    failed = [r for r in rows if r["status"] != "OK"]
    if not failed:
        print("清单里没有失败的段")
        return 0

    pend = pending_per_partition()
    # 按当前 pending 升序挑分区，容量不足再换下一个
    order = sorted([p for p, _, _ in LAYOUT], key=lambda p: pend.get(p, 0))
    ok, fail, done = 0, [], set()
    for r in failed:
        st, ed = int(r["frame_st"]), int(r["frame_ed"])
        placed = False
        for p in order:
            if pend.get(p, 0) >= 49:      # 留一个余量
                continue
            jid, msg = submit_one(st, ed, p, args)
            if jid:
                pend[p] = pend.get(p, 0) + 1
                ok += 1
                placed = True
                done.add(st)
                r["partition"] = p
                r["jobid"] = jid
                r["status"] = "OK"
                print(f"  补投 {st}-{ed} -> {p:<16} 作业 {jid}")
                break
        if not placed:
            fail.append((st, ed, r["partition"]))
            print(f"  !! 补投失败 {st}-{ed}: 所有分区提交额度已满")
        time.sleep(0.15)

    # 回写清单
    with open(MANIFEST, "w") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(r[h] for h in hdr) + "\n")

    print(f"\n补投完成: {ok} 成功, {len(fail)} 仍失败")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印不提交")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem", default="64G")
    ap.add_argument("--time", default="6:00:00")
    ap.add_argument("--retry-failed", action="store_true",
                    help="把清单里失败的段重投到还有提交额度的分区")
    args = ap.parse_args()

    if args.retry_failed:
        return retry_failed(args)

    segs = build_segments()
    plan = assign(segs)
    assert len(plan) == len(segs) == 211
    assert sum(e - s for s, e in segs) == 2109

    print(f"分段: {len(segs)} 段, 共 {sum(e-s for s,e in segs)} 帧 (110-2218)")
    for p, w, g in LAYOUT:
        n = sum(1 for x in plan if x[0] == p)
        print(f"  {p:<16} {g}  {n:>3} 段")
    print()

    if args.dry_run:
        for i, ((s, e), (p, _, g)) in enumerate(zip(segs, plan)):
            if i < 5 or i >= len(segs) - 3:
                print(f"  seg10_{s}_{e}  -> {p:<16} MODEL_NAME={MODEL_ROOT}/huangmeixi_{s}_{e}")
        print("\n[dry-run] 未做任何改动")
        return

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    rows = []
    for (s, e), (p, _, g) in zip(segs, plan):
        model_name = f"{MODEL_ROOT}/huangmeixi_{s}_{e}"
        cmd = [
            "sbatch", f"--partition={p}", f"--job-name=seg10_{s}_{e}",
            "--gres=gpu:1", f"--cpus-per-task={args.cpus}", f"--mem={args.mem}",
            f"--time={args.time}",
            f"--export=ALL,FRAME_ST={s},FRAME_ED={e},MODEL_NAME={model_name}",
            SBATCH,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        ok = r.returncode == 0
        jid = ""
        if ok:
            parts = r.stdout.split()
            jid = parts[-1] if parts else ""
        else:
            print(f"  !! 提交失败 {model_name} -> {p}: {r.stderr.strip()[:120]}")
        rows.append((s, e, e - s, p, g, jid, "OK" if ok else "FAIL"))
        time.sleep(0.12)          # 稍微限速，别把 slurmd 打爆

    with open(MANIFEST, "w") as f:
        f.write("frame_st\tframe_ed\tframes\tpartition\tgpu\tjobid\tstatus\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")

    ok = sum(1 for r in rows if r[6] == "OK")
    print(f"提交完成: {ok}/{len(rows)} 成功")
    print(f"清单: {MANIFEST}")


if __name__ == "__main__":
    main()
