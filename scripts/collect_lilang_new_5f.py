#!/usr/bin/env python3
"""汇总 5 帧批（lilang_new 110-2218）的训练产物到 trained_models/lilang_new_5f/。

与第一轮 collect_lilang_new.py 的差别
-------------------------------------
第一轮的段在 trained_models/ 顶层和 lilang_new/segments/ 两处；5 帧批的段统一
放在 trained_models/lilang_new_5f/huangmeixi_<st>_<ed>/，**不做目录搬迁**
（避免训练中搬目录导致作业写不进去）。

产出结构（与第一轮 lilang_new/ 一致）：
    lilang_new_5f/
        ckt/          皮肤高斯 point_cloud_<fr>.ply     （硬链接）
        track/ckt/    运动先验 point_cloud_<fr>.ply       （硬链接）
        joint_opt/    joint_RT_<fr>.npz                  （硬链接）
        runs/         每段一个软链接 -> ../huangmeixi_<st>_<ed>
        cameras.json  cfg_args
        MANIFEST.tsv  每段的 ckt/track 帧数与状态
        README.md

硬链接而非复制：同一文件系统下不占额外磁盘（第一轮 116GB -> 0 额外）。
已存在的目标文件跳过，不覆盖 —— 脚本幂等，可反复跑。

用法
----
python3 scripts/collect_lilang_new_5f.py            # 汇总 + 核验
python3 scripts/collect_lilang_new_5f.py --verify   # 只核验，不改动
"""
import argparse
import glob
import os
import re
import sys
from collections import defaultdict

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
BASE = os.path.join(ROOT, "trained_models")
DEST = os.path.join(BASE, "lilang_new_5f")
PLAN = os.path.join(ROOT, ".segplan", "manifest_5f.tsv")
PLY_RE = re.compile(r"point_cloud_(\d+)\.ply$")
FRAME_ST, FRAME_ED = 110, 2219        # 右开


def link(src, dst):
    """硬链接 src -> dst；已存在则跳过。返回 new / skip / fail。"""
    if os.path.exists(dst):
        return "skip"
    try:
        os.link(src, dst)
        return "new"
    except OSError as e:
        print(f"    !! 链接失败 {src} -> {dst}: {e}")
        return "fail"


def planned_segments():
    """从 .segplan/manifest_5f.tsv 取全部 422 段（权威清单）。"""
    segs = []
    if not os.path.isfile(PLAN):
        return segs
    with open(PLAN) as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) >= 3:
                segs.append((int(c[0]), int(c[1])))
    return sorted(segs)


def seg_dirs():
    out = {}
    for st, ed in planned_segments():
        name = f"huangmeixi_{st}_{ed}"
        p = os.path.join(DEST, name)
        if os.path.isdir(p):
            out[name] = (st, ed, p)
    return out


def collect(dirs):
    for sub in ("ckt", os.path.join("track", "ckt"), "joint_opt", "runs"):
        os.makedirs(os.path.join(DEST, sub), exist_ok=True)

    stats = defaultdict(int)
    for name, (st, ed, p) in sorted(dirs.items()):
        # ckt / track 的 ply
        for sub, out in (("ckt", "ckt"), (os.path.join("track", "ckt"),
                                         os.path.join("track", "ckt"))):
            src_dir = os.path.join(p, sub)
            if not os.path.isdir(src_dir):
                continue
            for fn in sorted(os.listdir(src_dir)):
                if not PLY_RE.search(fn):
                    continue
                stats[link(os.path.join(src_dir, fn),
                           os.path.join(DEST, out, fn))] += 1
        # joint_opt 的 npz
        jo = os.path.join(p, "joint_opt")
        if os.path.isdir(jo):
            for fn in sorted(os.listdir(jo)):
                if fn.endswith(".npz"):
                    stats[link(os.path.join(jo, fn),
                               os.path.join(DEST, "joint_opt", fn))] += 1
        # runs/ 软链接
        link_target = os.path.join(DEST, "runs", name)
        rel = os.path.join("..", name)
        if not os.path.islink(link_target):
            if os.path.exists(link_target):
                print(f"    !! runs/{name} 已存在且不是软链接，跳过")
            else:
                try:
                    os.symlink(rel, link_target)
                    stats["new"] += 1
                except OSError as e:
                    print(f"    !! 软链接失败 {link_target}: {e}")
                    stats["fail"] += 1
        else:
            stats["skip"] += 1
        # cameras.json / cfg_args（各段一致，保留一份）
        for fn in ("cameras.json", "cfg_args"):
            s = os.path.join(p, fn)
            if os.path.isfile(s):
                stats[link(s, os.path.join(DEST, fn))] += 1

    print(f"硬链接统计: 新建 {stats['new']}，跳过已存在 {stats['skip']}，"
          f"失败 {stats['fail']}")


def verify(dirs):
    """逐段核对 ckt/track 帧数，并统计全局帧覆盖。"""
    rows = []
    all_ckt, all_trk = set(), set()
    bad = []
    for name, (st, ed, p) in sorted(dirs.items()):
        need = ed - st
        ckt = {int(PLY_RE.search(f).group(1))
               for f in os.listdir(os.path.join(p, "ckt"))
               if PLY_RE.search(f)} if os.path.isdir(os.path.join(p, "ckt")) else set()
        trk_dir = os.path.join(p, "track", "ckt")
        trk = {int(PLY_RE.search(f).group(1))
               for f in os.listdir(trk_dir)
               if PLY_RE.search(f)} if os.path.isdir(trk_dir) else set()
        jo = len(glob.glob(os.path.join(p, "joint_opt", "*.npz")))
        exp_c = set(range(st, ed))
        exp_t = set(range(st, ed))
        ok_c = ckt == exp_c
        ok_t = trk == exp_t
        status = "完整" if (ok_c and ok_t) else (
            "缺ckt" if not ok_c else "缺track" if not ok_t else "缺")
        rows.append((name, len(ckt), len(trk), need, jo, status))
        if not (ok_c and ok_t):
            bad.append((name, sorted(exp_c - ckt), sorted(exp_t - trk)))
        all_ckt |= ckt
        all_trk |= trk

    with open(os.path.join(DEST, "MANIFEST.tsv"), "w") as f:
        f.write("segment\tframes_ckt\tframes_track\tframes_expected\t"
                "frames_joint_opt\tstatus\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")

    expect = set(range(FRAME_ST, FRAME_ED))
    miss_c = sorted(expect - all_ckt)
    miss_t = sorted(expect - all_trk)
    print(f"\n段数 {len(rows)}，完整 {sum(1 for r in rows if r[5]=='完整')}，"
          f"不完整 {len(bad)}")
    print(f"ckt  帧覆盖 {len(all_ckt)}/{len(expect)}   缺 {len(miss_c)}")
    print(f"track 帧覆盖 {len(all_trk)}/{len(expect)}   缺 {len(miss_t)}")
    if miss_c:
        print("  ckt 缺:", _runs(miss_c))
    if miss_t:
        print("  track 缺:", _runs(miss_t))
    if bad:
        print("\n不完整段:")
        for name, mc, mt in bad[:20]:
            print(f"  {name}: ckt缺{mc} track缺{mt}")
    return len(bad) == 0 and not miss_c and not miss_t


def _runs(xs):
    out, a, b = [], xs[0], xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
        else:
            out.append(f"{a}-{b}" if a != b else f"{a}")
            a = b = x
    out.append(f"{a}-{b}" if a != b else f"{a}")
    return ", ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="只核验，不汇总")
    args = ap.parse_args()

    dirs = seg_dirs()
    planned = len(planned_segments())
    print(f"计划 {planned} 段，磁盘上存在 {len(dirs)} 个段目录")
    if not args.verify:
        collect(dirs)
    ok = verify(dirs)
    print("\n核验结果:", "通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
