#!/usr/bin/env python3
"""增量汇总 lilang_new 的训练产物到单一目录。

设计要点：
  * 训练是**逐帧落盘**的（train.py 里每帧结束就 save_ply），所以哪怕一个帧段被
    时限掐断或还在跑，已经完成的帧也已经有产物 -> 汇总脚本随时可跑，且幂等。
  * 用硬链接而不是复制：同一文件系统下不占额外磁盘（18GB/300帧 -> 0 额外）。
    已存在的目标文件跳过，不覆盖。
  * 只收 lilang_new 这一批（帧段 >= 110）。旧数据集 color_frames_lut 的结果放在
    trained_models/lilang_new_old_lut/ —— 收集只扫 BASE 和 lilang_new/segments/
    两处的**直接子目录**，不会进入该目录，所以旧批天然被隔离；此外还有
    cfg_args.source_path + manifest.tsv 双重校验，以及下面的 _lut 后缀兜底。
"""
import os
import re
import sys
from collections import defaultdict

BASE = "/hpc2hdd/home/ntang745/workspace/DualGS/trained_models"
DEST = os.path.join(BASE, "lilang_new")
EXCLUDE_DIRS = {"lilang_new", "lilang_new_old_lut", "lilang_new_100f",
                "caiyunzhuiyue", "huangmeixi"}
SKIP_SUFFIX = "_lut"          # 旧数据集(color_frames_lut)的历史命名，兜底跳过
PLY_RE = re.compile(r"point_cloud_(\d+)\.ply$")
DEFAULT_MANIFESTS = [os.path.normpath(os.path.join(BASE, "..", ".segplan", "manifest.tsv"))]

# 分段目录可能有两个位置：
#   1) trained_models/            —— 正在训练中的段（跑完再搬走）
#   2) trained_models/lilang_new/segments/  —— 已完成归档的段
SEG_ROOTS = [BASE, os.path.join(DEST, "segments")]


def link(src, dst):
    """硬链接 src -> dst；已存在则跳过。返回 'new' / 'skip' / 'fail'."""
    if os.path.exists(dst):
        return "skip"
    try:
        os.link(src, dst)
        return "new"
    except OSError as e:
        print(f"    !! 链接失败 {src} -> {dst}: {e}")
        return "fail"


def purge(dest=DEST):
    """清空汇总目录里的 ckt / track / joint_opt（只删硬链接，源文件不受影响）。

    用于修正误收的文件：只要 nlink>1 就说明还有别的目录引用着同一个 inode，
    unlink 汇总目录里的那份，源目录里的原件完好无损。
    """
    removed = 0
    skipped = 0
    for sub in ("ckt", os.path.join("track", "ckt"), "joint_opt"):
        d = os.path.join(dest, sub)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            p = os.path.join(d, fn)
            try:
                if os.stat(p).st_nlink > 1:
                    os.unlink(p)
                    removed += 1
                else:
                    skipped += 1
                    print(f"    !! 跳过非硬链接，不删除: {p}")
            except OSError as e:
                print(f"    !! 删除失败 {p}: {e}")
    print(f"已清空 {removed} 个硬链接（保留 {skipped} 个非硬链接文件）\n")


def collect(dest=DEST, manifests=None, seg_roots=None):
    if manifests is None:
        manifests = DEFAULT_MANIFESTS
    if seg_roots is None:
        seg_roots = [BASE, os.path.join(dest, "segments")]
    os.makedirs(os.path.join(dest, "ckt"), exist_ok=True)
    os.makedirs(os.path.join(dest, "track", "ckt"), exist_ok=True)
    os.makedirs(os.path.join(dest, "joint_opt"), exist_ok=True)

    stats = defaultdict(int)
    per_seg = {}
    frames_seen = {}          # frame -> segment
    conflicts = []

    # 分段目录可能已在 lilang_new/segments/ 下（已归档），也可能还在
    # trained_models/ 顶层（正在训练中）。两个位置都扫，按目录名去重。
    seg_paths = {}
    for root in seg_roots:
        if not os.path.isdir(root):
            continue
        for d in os.listdir(root):
            if not d.startswith("huangmeixi_") or d in EXCLUDE_DIRS:
                continue
            if d.endswith(SKIP_SUFFIX):
                continue
            p = os.path.join(root, d)
            if os.path.isdir(p) and d not in seg_paths:
                seg_paths[d] = p
    segs = sorted(seg_paths)

    # 只收在 lilang_new 上训出来的段。判定有两个来源：
    #   1) cfg_args 里的 source_path 含 lilang_new（训练完成后自动写出）
    #   2) .segplan/manifest.tsv 里登记过的段（刚启动、还没写 cfg_args 的新段）
    # 排除旧数据集(color_frames_lut)的段——huangmeixi_870_1000 / _final 等帧号
    # 区间与本批次重叠但像素内容不同，混进来就废了。
    known_new = set()
    for manifest in manifests:
        manifest = os.path.normpath(manifest)
        if not os.path.isfile(manifest):
            continue
        with open(manifest) as f:
            for line in f.readlines()[1:]:
                cols = line.strip().split("\t")
                if len(cols) >= 5 and cols[4]:
                    known_new.add(os.path.basename(cols[4]))

    def is_new_dataset(seg):
        seg_dir = seg_paths[seg]
        if seg in known_new:
            return True
        cfg = os.path.join(seg_dir, "cfg_args")
        if not os.path.isfile(cfg):
            return False
        try:
            with open(cfg) as f:
                return "lilang_new" in f.read()
        except OSError:
            return False

    rejected = []
    kept = []
    for seg in segs:
        if is_new_dataset(seg):
            kept.append(seg)
        else:
            rejected.append(seg)
    if rejected:
        print(f"[跳过非 lilang_new 段] {', '.join(rejected)}\n")
    segs = kept

    for seg in segs:
        seg_dir = seg_paths[seg]
        got = set()

        # --- ckt: 皮肤高斯 ---
        ckt_src = os.path.join(seg_dir, "ckt")
        if os.path.isdir(ckt_src):
            for fn in os.listdir(ckt_src):
                m = PLY_RE.search(fn)
                if not m:
                    continue
                fr = int(m.group(1))
                r = link(os.path.join(ckt_src, fn),
                         os.path.join(dest, "ckt", fn))
                stats[r] += 1
                if r == "new":
                    got.add(("ckt", fr))
                if fr in frames_seen and frames_seen[fr] != seg:
                    conflicts.append((fr, frames_seen[fr], seg))
                frames_seen[fr] = seg

        # --- track/ckt: 运动先验 ---
        trk_src = os.path.join(seg_dir, "track", "ckt")
        if os.path.isdir(trk_src):
            for fn in os.listdir(trk_src):
                m = PLY_RE.search(fn)
                if not m:
                    continue
                fr = int(m.group(1))
                r = link(os.path.join(trk_src, fn),
                         os.path.join(dest, "track", "ckt", fn))
                stats[r] += 1
                if r == "new":
                    got.add(("track", fr))

        # --- joint_opt: 每帧的联合优化参数 ---
        jo_src = os.path.join(seg_dir, "joint_opt")
        if os.path.isdir(jo_src):
            for fn in os.listdir(jo_src):
                if not fn.endswith(".npz"):
                    continue
                r = link(os.path.join(jo_src, fn),
                         os.path.join(dest, "joint_opt", fn))
                stats[r] += 1

        # --- 相机参数（所有段完全一致，只保留一份）---
        cam = os.path.join(seg_dir, "cameras.json")
        if os.path.isfile(cam):
            r = link(cam, os.path.join(DEST, "cameras.json"))
            stats[r] += 1

        if got:
            frs = sorted(f for t, f in got if t == "ckt")
            if frs:
                per_seg[seg] = (len(frs), frs[0], frs[-1])

    # --- 帧覆盖统计 ---
    all_frames = sorted(frames_seen)
    ckt_frames = set()
    trk_frames = set()
    for fn in os.listdir(os.path.join(dest, "ckt")):
        m = PLY_RE.search(fn)
        if m:
            ckt_frames.add(int(m.group(1)))
    for fn in os.listdir(os.path.join(dest, "track", "ckt")):
        m = PLY_RE.search(fn)
        if m:
            trk_frames.add(int(m.group(1)))

    def ranges(nums):
        nums = sorted(nums)
        out = []
        if not nums:
            return "无"
        s = p = nums[0]
        for n in nums[1:]:
            if n == p + 1:
                p = n
            else:
                out.append(f"{s}-{p}" if s != p else f"{s}")
                s = p = n
        out.append(f"{s}-{p}" if s != p else f"{s}")
        return ", ".join(out)

    print(f"帧段数: {len(segs)}")
    print(f"新增硬链接: {stats['new']}   已存在跳过: {stats['skip']}   失败: {stats['fail']}")
    print(f"汇总 ckt 帧数: {len(ckt_frames)}   track 帧数: {len(trk_frames)}")
    print(f"ckt 覆盖区间: {ranges(ckt_frames)}")
    if ckt_frames:
        print(f"  最小 {min(ckt_frames)}  最大 {max(ckt_frames)}")
    if conflicts:
        print(f"\n[警告] {len(conflicts)} 个帧出现在多个段中（后写入者被跳过）:")
        for fr, a, b in conflicts[:10]:
            print(f"  frame {fr}: {a} vs {b}")
    print("\n各段已落盘帧数:")
    for seg, (n, a, b) in sorted(per_seg.items(), key=lambda kv: kv[1][1]):
        print(f"  {seg:28s} {n:4d} 帧  [{a}-{b}]")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="汇总 lilang_new 训练产物（硬链接，不占额外磁盘）")
    ap.add_argument("--dest", default=DEST,
                    help=f"汇总目录，默认 {os.path.basename(DEST)}；"
                         f"100 帧批次用 lilang_new_100f")
    ap.add_argument("--manifest", action="append", default=None,
                    help="段清单（可多次指定），默认 .segplan/manifest.tsv")
    ap.add_argument("--purge", action="store_true",
                    help="先清空汇总目录里的硬链接再收集")
    a = ap.parse_args()

    dest = a.dest if os.path.isabs(a.dest) else os.path.join(BASE, a.dest)
    manifests = a.manifest if a.manifest else DEFAULT_MANIFESTS
    if a.purge:
        purge(dest)
    collect(dest=dest, manifests=manifests)
