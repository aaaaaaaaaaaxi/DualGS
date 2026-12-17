#!/usr/bin/env python3
"""四批重建的逐帧配对指标对比。

用法:
  python3 .segplan/eval_compare.py                 # 对比所有已评估批次
  python3 .segplan/eval_compare.py --pair A B      # 指定两批做逐帧配对

逐帧数据从 eval/<batch>/per_view.json 取（按 chunk 组织，chunk 内是
{metric: {帧文件名: 值}}），合并后按帧名对齐。
"""
import argparse
import json
import os
import statistics as st

BASE = "/hpc2hdd/home/ntang745/workspace/DualGS/eval"
BATCHES = ["lilang_new", "lilang_new_5f", "lilang_new_100f", "lilang_new_1f"]
LABEL = {
    "lilang_new": "旧批(100+10混排段)",
    "lilang_new_5f": "5 帧批",
    "lilang_new_100f": "100 帧批",
    "lilang_new_1f": "1 帧批",
}


def load_summary(b):
    p = os.path.join(BASE, b, "eval_summary.json")
    if not os.path.isfile(p):
        return None
    return json.load(open(p))["summary"]


def load_per_view(b):
    p = os.path.join(BASE, b, "per_view.json")
    if not os.path.isfile(p):
        return None
    out = {"PSNR": {}, "SSIM": {}, "LPIPS": {}}
    for chunk, metrics in json.load(open(p)).items():
        for m, per_frame in metrics.items():
            if m in out:
                out[m].update(per_frame)
    return out


def fmt(v, n=4):
    return "—" if v is None else f"{v:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, default=None,
                    help="指定两批做逐帧配对，默认按批次顺序两两相邻配对")
    args = ap.parse_args()

    avail = [b for b in BATCHES if load_summary(b)]
    print("=" * 78)
    print(f"{'批次':<22}{'帧数':>6}{'PSNR均值':>11}{'PSNR中位':>11}"
          f"{'SSIM均值':>11}{'LPIPS均值':>11}")
    print("-" * 78)
    for b in BATCHES:
        s = load_summary(b)
        if not s:
            print(f"{LABEL[b]:<22}{'未评估':>6}")
            continue
        print(f"{LABEL[b]:<22}{s.get('n_frames', '?'):>6}"
              f"{fmt(s['PSNR_mean']):>11}{fmt(s['PSNR_median']):>11}"
              f"{fmt(s['SSIM_mean']):>11}{fmt(s['LPIPS_mean']):>11}")

    pairs = []
    if args.pair:
        pairs.append((args.pair[0], args.pair[1]))
    else:
        for i in range(len(avail) - 1):
            pairs.append((avail[i], avail[i + 1]))

    for a, b in pairs:
        pa, pb = load_per_view(a), load_per_view(b)
        if not pa or not pb:
            continue
        print()
        print("=" * 78)
        print(f"逐帧配对：{LABEL.get(a, a)}  vs  {LABEL.get(b, b)}")
        print("=" * 78)
        for metric in ("PSNR", "SSIM", "LPIPS"):
            common = sorted(set(pa[metric]) & set(pb[metric]))
            if not common:
                continue
            va = [pa[metric][f] for f in common]
            vb = [pb[metric][f] for f in common]
            diff = [x - y for x, y in zip(vb, va)]   # b - a
            better = (sum(1 for d in diff if d > 0) if metric != "LPIPS"
                      else sum(1 for d in diff if d < 0))
            mean = st.mean(diff)
            med = st.median(diff)
            tag = "b 优于 a" if (mean > 0) == (metric != "LPIPS") else "a 优于 b"
            print(f"  {metric:<6} n={len(common):<5} Δ均={mean:+.4f}  Δ中位={med:+.4f}  "
                  f"{LABEL.get(b, b)} 更优的帧: {better}/{len(common)} ({better/len(common)*100:.1f}%)  "
                  f"[{tag}]")
            print(f"         {LABEL.get(a,a)} 均值={st.mean(va):.4f}  "
                  f"{LABEL.get(b,b)} 均值={st.mean(vb):.4f}")


if __name__ == "__main__":
    main()
