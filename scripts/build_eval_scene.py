#!/usr/bin/env python3
"""按 metrics.py 期望的目录结构搭建评测 scene，并**分块**以控制显存。

metrics.py 的约定（metrics.py:53-66）：
    <scene>/train/<method>/renders/<name>
    <scene>/train/<method>/gt/<name>
它会遍历 `train/` 下的每个子目录当成一个 "method" 分别评测 —— 所以**分块是
metrics.py 的原生能力**，不需要改它的代码。

为什么要分块：metrics.py 的 readImages() 把一个 method 下的**全部**图像一次
性搬进 GPU（2048x1500x3 float32 = 36.9 MB/张）。帧数一多就 OOM，所以按
--chunk 帧切块，每块单独占显存。

两种输入布局：
  1) 单机位：--renders <dir> --gt <dir>            -> train/chunk_0000/...
  2) 多机位：--renders <root> --gt <root> --cams N  -> train/cam_00/...
     其中渲染在 <root>/cam_NN/frames、GT 在 <root>/cam_NN（每机位一个子目录）

输出用**软链接**，不复制图像，零额外磁盘占用。
"""

import argparse
import os
import sys


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def build_one(renders_dir, gt_dir, out_dir, frames, name):
    cdir = os.path.join(out_dir, "train", name)
    rdir = os.path.join(cdir, "renders")
    gdir = os.path.join(cdir, "gt")
    os.makedirs(rdir, exist_ok=True)
    os.makedirs(gdir, exist_ok=True)
    n_r = n_g = 0
    for f in frames:
        r_src = os.path.abspath(os.path.join(renders_dir, f"{f:05d}.png"))
        g_src = os.path.abspath(os.path.join(gt_dir, f"{f:05d}.png"))
        if os.path.exists(r_src):
            link(r_src, os.path.join(rdir, f"{f:05d}.png"))
            n_r += 1
        if os.path.exists(g_src):
            link(g_src, os.path.join(gdir, f"{f:05d}.png"))
            n_g += 1
    return name, frames[0], frames[-1], n_r, n_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True, help="渲染根目录")
    ap.add_argument("--gt", required=True, help="GT 根目录")
    ap.add_argument("--out", required=True, help="scene 目录（会生成 <out>/train/...）")
    ap.add_argument("--st", type=int, default=110)
    ap.add_argument("--ed", type=int, default=2218, help="闭区间")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--prefix", default="chunk")
    ap.add_argument("--cams", type=int, default=0,
                    help=">0 时按多机位布局处理：每机位一个 chunk，"
                         "渲染在 <renders>/cam_NN/frames，GT 在 <gt>/cam_NN")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "train"), exist_ok=True)
    frames = list(range(args.st, args.ed + 1))
    chunks = [frames[i:i + args.chunk] for i in range(0, len(frames), args.chunk)]

    made = []
    if args.cams > 0:
        for c in range(args.cams):
            cn = f"cam_{c:02d}"
            rdir = os.path.join(args.renders, cn, "frames")
            gdir = os.path.join(args.gt, cn)
            if not os.path.isdir(rdir) or not os.path.isdir(gdir):
                print(f"[scene] 跳过 {cn}（渲染或 GT 目录不存在）")
                continue
            for ci, ch in enumerate(chunks):
                nm = cn if len(chunks) == 1 else f"{cn}_{ci:04d}"
                made.append(build_one(rdir, gdir, args.out, ch, nm))
    else:
        for ci, ch in enumerate(chunks):
            nm = f"{args.prefix}_{ci:04d}"
            made.append(build_one(args.renders, args.gt, args.out, ch, nm))

    print(f"[scene] {args.out}: {len(made)} chunks")
    bad = 0
    for name, s, e, n_r, n_g in made:
        expect = e - s + 1
        flag = "" if (n_r == n_g == expect) else "  <-- MISMATCH"
        if flag:
            bad += 1
        if bad <= 5 or not flag:
            print(f"   {name}: frames {s}-{e}  renders={n_r} gt={n_g}{flag}")
    if bad:
        print(f"[scene] WARNING {bad} 个 chunk 数量不匹配")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
