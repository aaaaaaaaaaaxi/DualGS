#!/usr/bin/env python3
"""准备评测用的 GT 图像（对齐到渲染分辨率、合成到白底）。

GT 原图是采集时的 RGBA（4096x3000，alpha 0-255），渲染是白底：
    rgb_white = rgb * a + (1 - a)
metrics.py 的 readImages 只取 [:3] 丢 alpha，所以**必须**先把 alpha 合成掉，
否则透明区会变成黑色，和白底渲染对比会系统性拉低 PSNR。

输出文件名与渲染一致：%05d.png（帧号补零 5 位）。
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

RESAMPLE = {
    "LANCZOS": Image.LANCZOS,
    "BILINEAR": Image.BILINEAR,
    "NEAREST": Image.NEAREST,
    "AREA": Image.BOX,
}


def composite_white(rgba: np.ndarray) -> np.ndarray:
    """RGBA -> 合成到白底的 RGB。

    RGB 是 0-255 域，alpha 是 0-1 域，所以 (1-a) 必须乘 255 才能回到 RGB 域，
    否则背景会变成接近黑色（1 而不是 255）。
    """
    if rgba.shape[-1] == 4:
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32) * a + (1.0 - a) * 255.0
        return np.clip(rgb, 0, 255).astype(np.uint8)
    return rgba[..., :3]


def _one(args_tuple):
    src_p, dst_p, w, h, resample_name = args_tuple
    if os.path.exists(dst_p):
        return True
    if not os.path.exists(src_p):
        return False
    rgba = np.array(Image.open(src_p).convert("RGBA"))
    rgb = composite_white(rgba)
    im = Image.fromarray(rgb)
    if im.size != (w, h):
        im = im.resize((w, h), RESAMPLE[resample_name])
    im.save(dst_p)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="数据集根目录（含 <帧号>/<cam>.png）")
    ap.add_argument("--st", type=int, default=110)
    ap.add_argument("--ed", type=int, default=2218, help="闭区间")
    ap.add_argument("--cam_idx", type=int, default=1)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--height", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resample", default="LANCZOS",
                    choices=["LANCZOS", "BILINEAR", "NEAREST", "AREA"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cam_file = f"{args.cam_idx:02d}.png"
    jobs = []
    missing = []
    for f in range(args.st, args.ed + 1):
        src_p = os.path.join(args.src, str(f), cam_file)
        dst_p = os.path.join(args.out, f"{f:05d}.png")
        if os.path.exists(dst_p):
            continue
        if not os.path.exists(src_p):
            missing.append(f)
            continue
        jobs.append((src_p, dst_p, args.width, args.height, args.resample))

    n_ok = len(jobs)
    if jobs:
        if args.workers > 1:
            from multiprocessing import Pool

            with Pool(args.workers) as pool:
                for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=8)):
                    if not r:
                        n_ok -= 1
                    if (i + 1) % 200 == 0:
                        print(f"[gt] {i + 1}/{len(jobs)}", flush=True)
        else:
            for i, j in enumerate(jobs):
                _one(j)
                if (i + 1) % 200 == 0:
                    print(f"[gt] {i + 1}/{len(jobs)}", flush=True)

    total = args.ed - args.st + 1
    n_files = len([f for f in os.listdir(args.out) if f.endswith(".png")])
    print(f"[gt] done: {n_files}/{total} images -> {args.out}")
    if missing:
        print(f"[gt] WARNING missing GT for {len(missing)} frames: {missing[:20]}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
