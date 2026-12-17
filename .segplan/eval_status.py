#!/usr/bin/env python3
"""汇总各批次已有的评估指标（PSNR / SSIM / LPIPS）。"""
import json
import os

BASE = "/hpc2hdd/home/ntang745/workspace/DualGS/eval"
BATCHES = ["lilang_new", "lilang_new_5f", "lilang_new_100f", "lilang_new_1f"]

print(f"{'批次':<18}{'帧数':>6}{'PSNR均值':>11}{'PSNR中位':>11}"
      f"{'SSIM均值':>10}{'LPIPS均值':>11}")
print("-" * 70)
for b in BATCHES:
    p = os.path.join(BASE, b, "eval_summary.json")
    if not os.path.isfile(p):
        print(f"{b:<18}{'—':>6}{'未评估':>11}")
        continue
    d = json.load(open(p))
    s = d["summary"]
    n = s.get("n_frames", d.get("n_frames", "?"))
    print(f"{b:<18}{str(n):>6}{s['PSNR_mean']:>11.4f}{s['PSNR_median']:>11.4f}"
          f"{s['SSIM_mean']:>10.4f}{s['LPIPS_mean']:>11.4f}")

print()
print("=== 各批次渲染帧状态 ===")
R = "/hpc2hdd/home/ntang745/workspace/DualGS/renders/eval_datasetcam"
for b in BATCHES:
    d = os.path.join(R, b, "frames")
    n = len(os.listdir(d)) if os.path.isdir(d) else 0
    print(f"  {b:<18} {n} 帧" + ("" if n else "  (未渲染)"))

print()
print("=== GT ===")
gt = os.path.join(BASE, "gt_2048_1500")
print(f"  {gt}: {len(os.listdir(gt))} 张 (2048x1500, 白底合成)")
