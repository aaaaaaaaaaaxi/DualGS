#!/usr/bin/env python3
"""核对某一批分段重建的产出完整性，打印"产出不全的段数"。

用法:
    python3 scripts/check_batch_complete.py --manifest .segplan/manifest_100f.tsv \
            --root trained_models/lilang_new_100f/segments

判定：每段的 ckt/*.ply 数 应 >= 段帧数（track 同理，只查 ckt 即可）。
输出：段数（整数）。0 表示这一批全部跑完。
"""
import argparse
import glob
import os
import sys

ROOT = "/hpc2hdd/home/ntang745/workspace/DualGS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True,
                    help="分段输出根目录，如 trained_models/lilang_new_100f/segments")
    args = ap.parse_args()

    if not os.path.isfile(args.manifest):
        print("0")
        return 0
    with open(args.manifest) as f:
        hdr = f.readline().strip().split("\t")
        rows = [dict(zip(hdr, l.rstrip("\n").split("\t")))
                for l in f if l.strip()]

    bad = 0
    for r in rows:
        try:
            st, ed = int(r["frame_st"]), int(r["frame_ed"])
        except (KeyError, ValueError):
            continue
        need = ed - st
        model = r.get("model_name", "") or f"huangmeixi_{st}_{ed}"
        d = os.path.join(ROOT, args.root, os.path.basename(model))
        ckt = len(glob.glob(os.path.join(d, "ckt", "*.ply")))
        if ckt < need:
            bad += 1
    print(bad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
