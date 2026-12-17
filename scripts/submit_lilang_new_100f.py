#!/usr/bin/env python3
"""把 lilang_new 110-2218 按每 100 帧一段切成 22 段，铺到多个 GPU 分区提交训练。

为什么重新切分
--------------
上一轮已有一份完整重建（trained_models/lilang_new，34 段），但粒度是混的：
110-200(90 帧) / 200-300 / ... / 800-870(70 帧) / 870-990 之间 10 帧一段 /
1000-2200 每 100 帧一段 / 2200-2219(19 帧)。本次要求**统一每 100 帧一批**，
所以重新切：110-210, 210-310, ..., 2110-2219(109 帧)，共 22 段 / 2109 帧。

为什么不覆盖上一轮结果
----------------------
输出写到独立根目录 trained_models/lilang_new_100f/segments/，段名与旧批不同
（110_210 vs 110_200…），且 collect_lilang_new.py 只扫 trained_models 顶层的
huangmeixi_* 与 lilang_new/segments/，不会把新段混进旧汇总。

分区怎么分
----------
集群上每个分区的 QOS 对本用户有独立的每用户 GPU 配额（MaxTRESPerUser），
而这些分区共用同一批 gpu1-* A800 物理节点。把段摊到多个分区，等于把多个
配额的并发度叠加起来（这是 10 帧那轮总结出的经验）。

    分区                  段数  GPU  每用户配额  gres 限制
    long_gpu               8   a800    16      gpu:1 可用
    i64m1tga800ue          8   a800    16      gpu:1 可用
    emergency_gpu          4   a800     8      gpu:1 可用
    emergency_gpua40       1   a40      8      gpu:1 可用
    i64m1tga40ue           1   a40     16      gpu:1 可用
    -----------------------------------------------
                            22 段

注意 i64m1tga800u8ka **不能用**：该分区强制 --gres=gpu:8（整节点作业），
单卡作业会被拒（sbatch: Partition requires exactly '--gres=gpu:8'）。

耗时预估（上一轮同数据集同参数实测，100 帧段 ~26 GPU·h/段）：
22 段 × 26 h ≈ 570 GPU·h；实际以 scripts/gpu_time_ledger.py 的 sacct 统计为准。
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
SBATCH = os.path.join(ROOT, "scripts", "train_huangmeixi_seg.sbatch")
MODEL_ROOT = "lilang_new_100f/segments"     # trained_models/ 下的独立根目录
MANIFEST = os.path.join(ROOT, ".segplan", "manifest_100f.tsv")

# 分区 -> (份额, GPU 类型, 时间上限)
#
# 关键：这几个分区共用同一批 gpu1-* 节点，但 **PriorityTier 不同**，
# tier 高的分区的作业在共享节点上优先拿到释放出来的卡：
#     emergency_gpu  PriorityTier=300
#     i64m1tga800ue PriorityTier=200
#     long_gpu / i64m1tga800u PriorityTier=100
# 实证：第 2 轮里 tier 200/300 的 12 段全部按时开跑，而 tier 100 的 9 段
# 在 long_gpu 排了 35 小时一动没动（队列里只卡了 6 个作业，却抢不到卡）。
# 所以只用 tier >= 200 的分区，份额 emergency_gpu : i64m1tga800ue = 2 : 1。
LAYOUT = [
    ("emergency_gpu",    2, "a800", "2-00:00:00"),
    ("i64m1tga800ue",    1, "a800", "2-00:00:00"),
]

# 每个分区 QOS 对本用户的每用户 GPU 配额（MaxTRESPerUser）
QUOTA = {
    "emergency_gpu": 8,
    "i64m1tga800ue": 16,
    "long_gpu": 16,
    "i64m1tga800u": 16,
    "emergency_gpua40": 8,
    "i64m1tga40ue": 16,
}

# A40 分区（emergency_gpua40 / i64m1tga40ue）本轮不用：整池只有 5 个节点
# （gpu3-1/6/9/10/13），且每帧比 A800 慢约 30%，放这里会成为整条流水线的尾巴。
META = {p: (g, t) for p, _, g, t in LAYOUT}

FRAME_ST, FRAME_ED = 110, 2219
STEP = 100


def build_segments():
    segs = []
    st = FRAME_ST
    while st < FRAME_ED:
        ed = min(st + STEP, FRAME_ED)
        segs.append((st, ed))
        st = ed
    return segs


def assign(segs, used=None):
    """按份额轮转分配到各分区，且不超过每分区的每用户 GPU 配额。

    used: 各分区当前已占用的作业数（含在跑的），用于算剩余配额。
    """
    used = used or {}
    pool = []
    for p, share, _, _ in LAYOUT:
        room = QUOTA.get(p, 8) - used.get(p, 0)
        pool.extend([p] * max(0, min(share, room)))
    if not pool:
        raise SystemExit("所有分区都已超出每用户 GPU 配额，无法再投")
    out = []
    for i in range(len(segs)):
        p = pool[i % len(pool)]
        out.append(next(x for x in LAYOUT if x[0] == p))
    return out


def submit_one(st, ed, part, cpus, mem):
    gpu, tlimit = META[part]
    model_name = f"{MODEL_ROOT}/huangmeixi_{st}_{ed}"
    cmd = [
        "sbatch", f"--partition={part}", f"--job-name=seg100_{st}_{ed}",
        "--gres=gpu:1", f"--cpus-per-task={cpus}", f"--mem={mem}",
        f"--time={tlimit}",
        f"--export=ALL,FRAME_ST={st},FRAME_ED={ed},MODEL_NAME={model_name}",
        SBATCH,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None, (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "?"), model_name
    parts = r.stdout.split()
    return (parts[-1] if parts else ""), "OK", model_name


def squeue_count(partition, state):
    """我在某分区的作业数（state: R / PD）。"""
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-p", partition,
                        "-t", state, "-h", "-o", "%j"],
                       capture_output=True, text=True)
    return len([x for x in r.stdout.split("\n") if x.strip()])


def pending_per_partition():
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-t", "PD",
                        "-h", "-o", "%P"], capture_output=True, text=True)
    cnt = {}
    for line in r.stdout.split("\n"):
        line = line.strip()
        if line:
            cnt[line] = cnt.get(line, 0) + 1
    return cnt


def read_manifest():
    if not os.path.isfile(MANIFEST):
        return []
    with open(MANIFEST) as f:
        hdr = f.readline().strip().split("\t")
        rows = []
        for line in f:
            if not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) == len(hdr):
                rows.append(dict(zip(hdr, cols)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印不提交")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem", default="64G")
    ap.add_argument("--retry-failed", action="store_true",
                    help="只补投清单里失败的段（已成功的段不动）")
    ap.add_argument("--restart", action="store_true",
                    help="整批重投：忽略清单里的旧状态，22 段全部重新提交"
                         "（旧清单会存档到 manifest_100f.run<N>.tsv）")
    ap.add_argument("--clean", action="store_true",
                    help="配合 --restart：先删掉各段已有的输出目录，重跑不留残帧")
    args = ap.parse_args()

    segs = build_segments()
    assert len(segs) == 22
    assert sum(e - s for s, e in segs) == 2109

    print(f"分段: {len(segs)} 段, 共 {sum(e-s for s,e in segs)} 帧 (110-2218)")
    for p, share, g, t in LAYOUT:
        print(f"  {p:<18} {g:<5} 份额 {share}  time={t}  "
              f"(每用户配额 {QUOTA.get(p, '?')} 卡, tier "
              f"{'300' if p == 'emergency_gpu' else '200' if p == 'i64m1tga800ue' else '?'})")
    print()

    existing = {int(r["frame_st"]): r for r in read_manifest()}

    if args.restart:
        # 旧清单存档（保留上一轮的作业号备查），本轮从零开始
        if os.path.isfile(MANIFEST):
            n = 1
            while os.path.isfile(MANIFEST.replace(".tsv", f".run{n}.tsv")):
                n += 1
            arch = MANIFEST.replace(".tsv", f".run{n}.tsv")
            shutil.copy2(MANIFEST, arch)
            print(f"旧清单已存档: {os.path.basename(arch)}")
        existing = {}
        if args.clean:
            for (s0, e0) in segs:
                d = os.path.join(ROOT, "trained_models", MODEL_ROOT,
                                 f"huangmeixi_{s0}_{e0}")
                if os.path.isdir(d):
                    shutil.rmtree(d)
                    print(f"  已清理旧输出: {d}")
        print("--restart: 22 段全部重新提交\n")

    done_counts = {}
    for r in existing.values():
        if r.get("status") == "OK":
            done_counts[r["partition"]] = done_counts.get(r["partition"], 0) + 1

    # 待提交段：清单里没有、或状态不是 OK 的
    pos = {s: i for i, (s, e) in enumerate(segs)}   # 段 -> 在 segs 里的真实位置
    todo = [(s, e) for (s, e) in segs
            if existing.get(s, {}).get("status") != "OK"]
    done_n = sum(1 for r in existing.values() if r.get("status") == "OK")
    print(f"已提交 {done_n} 段，待提交 {len(todo)} 段"
          f"{'（--restart 整批重投）' if args.restart else ''}")
    if not todo:
        print("没有需要提交的段")
        return 0

    if args.dry_run:
        for s, e in todo:
            print(f"  seg100_{s}_{e}  -> 目标分区待定  "
                  f"MODEL_NAME={MODEL_ROOT}/huangmeixi_{s}_{e}")
        print("\n[dry-run] 未做任何改动")
        return 0

    # 各分区已占用的作业数（我自己的）= 在跑 + 排队，用来算配额剩余
    used = {}
    for p in QUOTA:
        used[p] = (squeue_count(p, "R") + squeue_count(p, "PD"))
    pend = pending_per_partition()
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    rows = {}
    for r in existing.values():
        rows[int(r["frame_st"])] = r

    ok = fail = 0
    for s, e in todo:
        i = pos[s]
        room = {p: QUOTA.get(p, 8) - used.get(p, 0) for p, _, _, _ in LAYOUT}
        cands = [p for p, _, _, _ in LAYOUT
                 if room[p] > 0 and pend.get(p, 0) < 49]
        if not cands:
            print(f"  !! {s}-{e}: 所有分区都已投满")
            fail += 1
            continue
        # 选分区：优先"剩余配额占比"高的（room/QUOTA），把段摊到各分区的
        # 每用户配额上；同分时看份额、再看该分区排队数。
        part = max(cands,
                   key=lambda p: (room[p] / QUOTA.get(p, 8),
                                  next(sh for pp, sh, _, _ in LAYOUT if pp == p),
                                  -pend.get(p, 0)))
        used[part] = used.get(part, 0) + 1
        pend[part] = pend.get(part, 0) + 1

        jid, msg, model_name = submit_one(s, e, part, args.cpus, args.mem)
        if not jid:
            print(f"  !! 提交失败 {model_name} -> {part}: {msg[:160]}")
            fail += 1
            continue
        ok += 1
        gpu, tlimit = META[part]
        rows[s] = {
            "jobid": jid, "frame_st": str(s), "frame_ed": str(e), "frames": str(e - s),
            "model_name": model_name, "partition": part, "gpu": gpu,
            "time_limit": tlimit, "submit_time": now, "status": "OK",
        }
        print(f"  提交 {s}-{e} -> {part:<18} 作业 {jid}")
        time.sleep(0.15)          # 稍微限速，别把 slurmd 打爆

    # 写回清单（保持段序）
    hdr = ["jobid", "frame_st", "frame_ed", "frames", "model_name", "partition",
           "gpu", "time_limit", "submit_time", "status"]
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, "w") as f:
        f.write("\t".join(hdr) + "\n")
        for (s, e) in segs:
            r = rows.get(s)
            if r is None:
                continue
            f.write("\t".join(str(r.get(h, "")) for h in hdr) + "\n")

    print(f"\n提交完成: {ok} 成功, {fail} 失败")
    print(f"清单: {MANIFEST}")
    print("下一步: python3 scripts/gpu_time_ledger.py  # GPU 时间台账")
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
