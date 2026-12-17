#!/usr/bin/env python3
"""整理 trained_models：把同一批（lilang_new 数据集）的分段结果归到一个目录，
并把旧数据集（color_frames_lut）的历史结果单独归档，避免两批结果混淆。

现状问题：
  trained_models/ 顶层有 102 个目录，其中 46 个是 huangmeixi_*，但它们来自
  **两个不同的数据集**：
    * lilang_new        —— 本批（本次要整理的），cfg_args.source_path 指向
                            .../Video_20260728_344_lilang_new
    * color_frames_lut  —— 8 月的旧批，source_path 指向 .../color_frames_lut
  两批的帧号区间高度重叠（870-1000 两批都有），像素内容却不同。已经因此
  出过一次事故：收集脚本按目录名扫描，把旧批的 huangmeixi_870_1000 收进了
  lilang_new 汇总目录。

整理后：
  trained_models/
  ├── lilang_new/                    本批总目录
  │   ├── segments/                  34 个分段原始目录
  │   ├── ckt/ track/ckt/ joint_opt/ 合并后的逐帧产物（硬链接）
  │   ├── runs/                      软链接 -> ../segments/*
  │   └── cameras.json cfg_args README.md MANIFEST.tsv
  ├── lilang_new_old_lut/            旧批 color_frames_lut 的 13 个目录
  └── 其它数据集的目录原样保留

安全措施：
  * 正在被作业写入的段**不会**被移动（训练脚本用绝对路径 model_path 输出，
    移动会把它的产物劈成两半）。通过 squeue 判断哪些段是活动段。
  * 幂等：已移动过的目录会被跳过，可以随时重跑。
  * 只做同文件系统内的 rename/mv，不复制数据、不额外占磁盘。
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"
BASE = os.path.join(ROOT, "trained_models")
NEW_ROOT = os.path.join(BASE, "lilang_new")
SEG_DIR = os.path.join(NEW_ROOT, "segments")
OLD_ROOT = os.path.join(BASE, "lilang_new_old_lut")
RUNS_DIR = os.path.join(NEW_ROOT, "runs")

NEW_SRC_MARK = "Video_20260728_344_lilang_new"
OLD_SRC_MARK = "color_frames_lut"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def active_segments():
    """当前有作业在跑/排队的段名集合（这些段不能移动）。"""
    out = sh("squeue -h -u ntang745 -o '%j' 2>/dev/null")
    act = set()
    for line in out.strip().split("\n"):
        m = re.match(r"seg_(\d+)_(\d+)$", line.strip())
        if m:
            act.add(f"huangmeixi_{m.group(1)}_{m.group(2)}")
    return act


def segment_dir_name(st, ed):
    return f"huangmeixi_{st}_{ed}"


def read_source(name, root):
    cfg = os.path.join(root, name, "cfg_args")
    if not os.path.isfile(cfg):
        return None
    try:
        with open(cfg) as f:
            m = re.search(r"source_path='([^']*)'", f.read())
        return m.group(1) if m else None
    except OSError:
        return None


def fix_cfg_model_path(name, root):
    """移动后把 cfg_args 里的 model_path 改成新位置（cmdline 的 -m 会覆盖它，
    但保持文件自洽方便直接复用该段做渲染）。"""
    cfg = os.path.join(root, name, "cfg_args")
    if not os.path.isfile(cfg):
        return False
    try:
        with open(cfg) as f:
            txt = f.read()
        new = re.sub(r"model_path='[^']*'",
                     f"model_path='{os.path.join(root, name)}'", txt)
        if new != txt:
            with open(cfg, "w") as f:
                f.write(new)
            return True
    except OSError:
        pass
    return False


def move_dir(src, dst):
    """移动目录。必须用 os.rename（同一文件系统内是瞬时的 rename，不占额外
    空间、也不复制数据）。不要用 shutil.move —— 目标父目录不存在时它会
    回退成 copytree，把几十 GB 拷一遍。"""
    if not os.path.isdir(src):
        return False
    if os.path.exists(dst):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.rename(src, dst)          # 跨设备会抛 OSError，直接暴露问题
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印不执行")
    ap.add_argument("--skip-old", action="store_true", help="不移动旧批次目录")
    args = ap.parse_args()
    dry = args.dry_run

    act = active_segments()
    print(f"活动段（不移动）: {sorted(act) if act else '无'}")

    # 预建目标目录：os.rename 要求父目录存在，否则会失败
    os.makedirs(SEG_DIR, exist_ok=True)
    os.makedirs(OLD_ROOT, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    moved_new, moved_old, skipped = [], [], []

    # ---------------- 本批：lilang_new ----------------
    for name in sorted(os.listdir(BASE)):
        p = os.path.join(BASE, name)
        if not os.path.isdir(p):
            continue
        # 只处理 huangmeixi / huangmeixi_*；其余数据集的目录不动
        if not (name == "huangmeixi" or name.startswith("huangmeixi_")):
            continue
        if name in act:
            skipped.append(name)
            continue
        src = read_source(name, BASE)
        is_new = src is not None and NEW_SRC_MARK in src
        if not is_new and src is None:
            # 没有 cfg_args：可能是没写完的空段，也可能是旧批的诊断目录
            # （huangmeixi_870_1000_final / first_frame_diag）。
            # 有 ckt/track 产物但没 cfg_args 的，按旧批归档。
            has_out = os.path.isdir(os.path.join(p, "ckt")) or \
                      os.path.isdir(os.path.join(p, "track"))
            if has_out:
                if not args.skip_old:
                    dst = os.path.join(OLD_ROOT, name)
                    print(f"  [旧批] {name} -> lilang_new_old_lut/")
                    if not dry and move_dir(p, dst):
                        moved_old.append(name)
                else:
                    skipped.append(name)
            else:
                skipped.append(name)
            continue
        if not is_new:
            # color_frames_lut 的旧批（含 9 个 10 帧段与全量模型 huangmeixi）
            if args.skip_old:
                skipped.append(name)
                continue
            dst = os.path.join(OLD_ROOT, name)
            print(f"  [旧批] {name} -> lilang_new_old_lut/")
            if not dry and move_dir(p, dst):
                moved_old.append(name)
            continue
        # 本批
        dst = os.path.join(SEG_DIR, name)
        print(f"  [本批] {name} -> lilang_new/segments/")
        if not dry and move_dir(p, dst):
            moved_new.append(name)
            fix_cfg_model_path(name, SEG_DIR)

    # ---------------- 旧批里无 cfg_args 但带产物的目录 ----------------
    if not args.skip_old and os.path.isdir(OLD_ROOT):
        for name in sorted(os.listdir(OLD_ROOT)):
            p = os.path.join(OLD_ROOT, name)
            if os.path.isdir(p):
                fix_cfg_model_path(name, OLD_ROOT)

    # ---------------- runs/ 软链接刷新 ----------------
    if not dry:
        os.makedirs(RUNS_DIR, exist_ok=True)
        for name in sorted(os.listdir(SEG_DIR)) if os.path.isdir(SEG_DIR) else []:
            if not name.startswith("huangmeixi_"):
                continue
            link = os.path.join(RUNS_DIR, name)
            target = os.path.join("..", "segments", name)
            if os.path.islink(link):
                if os.readlink(link) != target:
                    os.unlink(link)
                    os.symlink(target, link)
            elif not os.path.exists(link):
                os.symlink(target, link)
        # 清理指向已移走目录的旧链接
        for name in os.listdir(RUNS_DIR):
            link = os.path.join(RUNS_DIR, name)
            if os.path.islink(link) and not os.path.exists(link):
                os.unlink(link)

    # ---------------- MANIFEST ----------------
    if not dry:
        segs = sorted(d for d in os.listdir(SEG_DIR)
                      if d.startswith("huangmeixi_") and
                      os.path.isdir(os.path.join(SEG_DIR, d)))
        with open(os.path.join(NEW_ROOT, "MANIFEST.tsv"), "w") as f:
            f.write("segment\tframes_ckt\tframes_track\tframes_expected\tstatus\n")
            for d in segs:
                c = len([x for x in os.listdir(os.path.join(SEG_DIR, d, "ckt"))
                         if x.endswith(".ply")]) if os.path.isdir(os.path.join(SEG_DIR, d, "ckt")) else 0
                t = len([x for x in os.listdir(os.path.join(SEG_DIR, d, "track", "ckt"))
                         if x.endswith(".ply")]) if os.path.isdir(os.path.join(SEG_DIR, d, "track", "ckt")) else 0
                m = re.match(r"huangmeixi_(\d+)_(\d+)$", d)
                exp = int(m.group(2)) - int(m.group(1)) if m else 0
                st = "完整" if c >= exp else ("进行中" if c else "未开始")
                f.write(f"{d}\t{c}\t{t}\t{exp}\t{st}\n")

    print()
    print(f"本批已移入 lilang_new/segments/: {len(moved_new)}")
    print(f"旧批已移入 lilang_new_old_lut/   : {len(moved_old)}")
    print(f"跳过（活动段/其它）              : {len(skipped)}")
    if skipped:
        print(f"   {', '.join(skipped)}")
    if dry:
        print("\n[dry-run] 未做任何改动")


if __name__ == "__main__":
    main()
